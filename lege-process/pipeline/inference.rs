// Each LayoutEngine is single-flight (it owns activation and readback buffers), so
// the pool holds K sessions on the shared wgpu device and checks one out per page.

use crate::engine::{Detection, LayoutEngine, LayoutEngineConfig};
use crate::pipeline::config::PipelineConfig;
use anyhow::{Context, Result, anyhow};
use image::RgbImage;
use log::info;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::{Mutex, MutexGuard};
use tokio::sync::Semaphore;

const DEFAULT_GPU_SESSIONS: usize = 2;
const MIN_GPU_SESSIONS: usize = 1;
const MAX_GPU_SESSIONS: usize = 4;
const DEFAULT_VRAM_BUDGET_MB: usize = 2 * 1024;
// Conservative transient estimate per inference; resident session buffers are allocated at pool creation.
const SESSION_TRANSIENT_MB: usize = 384;

struct SessionPool {
    sessions: Mutex<Vec<LayoutEngine>>,
    available: Arc<Semaphore>,
    vram: Option<Arc<Semaphore>>,
    vram_budget_mb: usize,
    session_count: usize,
}

impl SessionPool {
    fn new(config: &PipelineConfig) -> Result<Self> {
        let engine_config = LayoutEngineConfig {
            confidence_threshold: config.confidence_threshold(),
            nms_threshold: config.nms_threshold(),
            iou_threshold: config.nms_threshold(),
            batch_size: 1,
        };

        let requested_sessions = std::env::var("LEGE_GPU_SESSIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(DEFAULT_GPU_SESSIONS);
        let vram_budget_mb = std::env::var("LEGE_VRAM_BUDGET_MB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(DEFAULT_VRAM_BUDGET_MB)
            .max(1);
        // Sessions beyond page concurrency can never be checked out at once.
        let policy_cap = config.max_parallel_pages().unwrap_or(4).max(1);
        let first = LayoutEngine::new(config.model_path(), engine_config)
            .context("failed to create the first layout inference session")?;
        let provider = first.provider_name().to_string();
        let hardware = lege_inference::vision::InferenceJob::process()?
            .selection()?
            .provider
            == lege_inference::vision::Provider::Wgpu;
        let session_count = if hardware {
            session_count_for(requested_sessions, vram_budget_mb, policy_cap)
        } else {
            lege_inference::vision::InferenceJob::process()?
                .cpu_sessions()
                .min(policy_cap)
        };
        let mut sessions = Vec::with_capacity(session_count);
        sessions.push(first);
        while sessions.len() < session_count {
            let sibling = sessions[0]
                .build_sibling()
                .with_context(|| format!("failed to create layout session {}", sessions.len()))?;
            sessions.push(sibling);
        }
        info!(
            "InferenceSessionPool: initialized {} {} session(s)",
            sessions.len(),
            provider
        );
        crate::runtime_stats::record_gpu_sessions(if hardware { sessions.len() } else { 0 });

        Ok(Self {
            sessions: Mutex::new(sessions),
            available: Arc::new(Semaphore::new(session_count)),
            vram: hardware.then(|| Arc::new(Semaphore::new(vram_budget_mb))),
            vram_budget_mb,
            session_count,
        })
    }

    fn transient_mb_for(image: &RgbImage) -> usize {
        let input_bytes = (image.width() as usize)
            .saturating_mul(image.height() as usize)
            .saturating_mul(3);
        SESSION_TRANSIENT_MB.saturating_add(input_bytes.div_ceil(1024 * 1024))
    }

    fn lock_sessions(&self) -> MutexGuard<'_, Vec<LayoutEngine>> {
        match self.sessions.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn run(&self, image: &RgbImage) -> Result<Vec<Detection>> {
        let Some(mut engine) = self.lock_sessions().pop() else {
            return Err(anyhow!(
                "layout session pool was empty despite a granted permit"
            ));
        };
        let result = catch_unwind(AssertUnwindSafe(|| engine.detect_single_blocking(image)))
            .unwrap_or_else(|payload| {
                Err(anyhow!(
                    "layout inference panicked: {}",
                    panic_payload_message(payload)
                ))
            });
        self.lock_sessions().push(engine);
        result
    }
}

#[derive(Clone)]
pub struct InferenceHandle {
    pool: Arc<SessionPool>,
}

struct InferenceAdmission {
    _vram: Option<tokio::sync::OwnedSemaphorePermit>,
    _session: tokio::sync::OwnedSemaphorePermit,
}

impl InferenceAdmission {
    async fn acquire(
        vram: impl Into<Option<Arc<Semaphore>>>,
        sessions: Arc<Semaphore>,
        requested_mb: u32,
    ) -> Result<Self> {
        let vram = match vram.into() {
            Some(permits) => Some(
                permits
                    .acquire_many_owned(requested_mb.max(1))
                    .await
                    .map_err(|_| anyhow!("layout VRAM admission semaphore closed"))?,
            ),
            None => None,
        };
        let session = sessions
            .acquire_owned()
            .await
            .map_err(|_| anyhow!("layout inference session pool closed"))?;
        Ok(Self {
            _vram: vram,
            _session: session,
        })
    }

    fn spawn<F, R>(self, work: F) -> tokio::task::JoinHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        crate::runtime_stats::spawn_blocking_stage(
            crate::runtime_stats::Stage::Inference,
            move || {
                let _admission = self;
                work()
            },
        )
    }
}

impl InferenceHandle {
    pub fn new(config: &PipelineConfig) -> Result<Self> {
        Ok(Self {
            pool: Arc::new(SessionPool::new(config)?),
        })
    }

    // Permit order: VRAM first, then session (global byte-before-GPU rule); changing it can deadlock.
    pub async fn detect(&self, page_index: usize, image: Arc<RgbImage>) -> Result<Vec<Detection>> {
        let requested_mb =
            SessionPool::transient_mb_for(&image).min(self.pool.vram_budget_mb) as u32;
        let admission = InferenceAdmission::acquire(
            self.pool.vram.clone(),
            Arc::clone(&self.pool.available),
            requested_mb,
        )
        .await?;

        let pool = Arc::clone(&self.pool);
        admission
            .spawn(move || {
                pool.run(&image)
                    .with_context(|| format!("layout inference failed on page {page_index}"))
            })
            .await
            .map_err(|error| anyhow!("layout inference worker panicked: {error}"))?
    }

    pub fn has_capacity(&self) -> bool {
        self.pool.available.available_permits() > 0
    }

    pub fn session_count(&self) -> usize {
        self.pool.session_count
    }
}

fn session_count_for(requested: usize, vram_budget_mb: usize, policy_cap: usize) -> usize {
    let requested = requested.clamp(MIN_GPU_SESSIONS, MAX_GPU_SESSIONS);
    let budget_sessions = (vram_budget_mb.max(1) / SESSION_TRANSIENT_MB).max(1);
    requested.min(budget_sessions).min(policy_cap.max(1)).max(1)
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

pub fn is_layout_software_adapter_error(error: &(dyn std::error::Error + 'static)) -> bool {
    lege_inference::vision::is_layout_software_adapter_error(error)
}

pub fn is_gpu_device_error(error: &(dyn std::error::Error + 'static)) -> bool {
    lege_inference::vision::is_layout_gpu_device_error(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_aborted_waiter_keeps_inference_admission_until_worker_exits() {
        let vram = Arc::new(Semaphore::new(2));
        let sessions = Arc::new(Semaphore::new(1));
        let admission = InferenceAdmission::acquire(vram.clone(), sessions.clone(), 2)
            .await
            .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let waiter = tokio::spawn(async move {
            admission
                .spawn(move || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                })
                .await
                .unwrap();
        });
        started_rx.await.unwrap();
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        assert_eq!(vram.available_permits(), 0);
        assert_eq!(sessions.available_permits(), 0);
        release_tx.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while sessions.available_permits() != 1 || vram.available_permits() != 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("worker must release both leases on exit");
    }

    #[test]
    fn session_count_is_clamped_by_request_policy_and_vram() {
        for (requested, vram_mb, usable, expected) in [
            (1, DEFAULT_VRAM_BUDGET_MB, 4, 1),
            (2, DEFAULT_VRAM_BUDGET_MB, 4, 2),
            (4, DEFAULT_VRAM_BUDGET_MB, 1, 1),
            (4, DEFAULT_VRAM_BUDGET_MB, 2, 2),
            (4, 100, 4, 1),
            (4, SESSION_TRANSIENT_MB * 3, 4, 3),
            (0, DEFAULT_VRAM_BUDGET_MB, 4, 1),
            (99, DEFAULT_VRAM_BUDGET_MB, 99, 4),
            (4, 0, 0, 1),
        ] {
            assert_eq!(
                session_count_for(requested, vram_mb, usable),
                expected,
                "requested={requested} vram_mb={vram_mb} usable={usable}"
            );
        }
    }
}
