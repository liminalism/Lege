use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::runtime::device::GpuContext;
use anyhow::{Result, bail, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    NativeCpu,
    Wgpu,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Self::NativeCpu => "native CPU",
            Self::Wgpu => "WGPU",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Unavailable {
    #[error("GPU disabled by request")]
    Disabled,
    #[error("no GPU adapters found")]
    Absent,
    #[error("no eligible hardware adapter: {0}")]
    Excluded(String),
    #[error("GPU initialization failed: {0}")]
    Probe(String),
    #[error("GPU device lost: {0}")]
    Lost(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub requested: Policy,
    pub provider: Provider,
    pub fallback: Option<Unavailable>,
}

#[derive(Debug, thiserror::Error)]
pub enum CpuError {
    #[error(
        "CPU inference needs an estimated {required} bytes, exceeding the host budget of {budget} bytes"
    )]
    Budget { required: u64, budget: u64 },
    #[error("CPU inference cancelled")]
    Cancelled,
}

pub(crate) struct Options {
    pub policy: Policy,
    pub adapter: Option<String>,
    pub skip: Vec<String>,
    pub integrated: bool,
    pub threads: usize,
    pub budget: u64,
    sessions: usize,
    reference: bool,
}

fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
}

fn policy(request: Policy, disabled: bool, strict: bool) -> Result<Policy> {
    let cpu = disabled || request == Policy::Cpu;
    let gpu = strict || request == Policy::Gpu;
    ensure!(
        !(cpu && gpu),
        "conflicting CPU and strict GPU requests (check LEGE_DISABLE_GPU and WGPU_REQUIRE_REAL_GPU)"
    );
    Ok(if cpu {
        Policy::Cpu
    } else if gpu {
        Policy::Gpu
    } else {
        Policy::Auto
    })
}

impl Options {
    fn read(request: Policy) -> Result<Self> {
        let policy = policy(
            request,
            flag("LEGE_DISABLE_GPU"),
            flag("WGPU_REQUIRE_REAL_GPU"),
        )?;
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = std::env::var("LEGE_CPU_THREADS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(available.min(6))
            .clamp(1, available);
        let mb = std::env::var("LEGE_CPU_BUDGET_MB")
            .ok()
            .map(|s| s.parse::<u64>())
            .transpose()?
            .unwrap_or(2048);
        Ok(Self {
            policy,
            adapter: std::env::var("WGPU_ADAPTER_NAME")
                .ok()
                .filter(|s| !s.is_empty()),
            skip: crate::wgpu_setup::adapter_skip_filters(),
            integrated: flag("WGPU_PREFER_INTEGRATED"),
            threads,
            reference: flag("LEGE_CPU_REFERENCE"),
            sessions: std::env::var("LEGE_CPU_SESSIONS")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(1)
                .clamp(1, threads.min(2)),
            budget: mb.saturating_mul(1024 * 1024),
        })
    }
}

type Discovery<T> = std::result::Result<T, Unavailable>;

fn discover<T: Clone>(
    policy: Policy,
    slot: &OnceLock<Discovery<T>>,
    probe: impl FnOnce() -> Discovery<T>,
) -> Discovery<T> {
    if policy == Policy::Cpu {
        return Err(Unavailable::Disabled);
    }
    slot.get_or_init(probe).clone()
}

#[derive(Default)]
struct Flight {
    count: usize,
    bytes: u64,
}

struct Permit<'a>(&'a State, u64);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut live = self.0.flight.lock().unwrap_or_else(|e| e.into_inner());
        live.count -= 1;
        live.bytes -= self.1;
        self.0.available.notify_all();
    }
}

struct State {
    options: Options,
    device: OnceLock<Discovery<GpuContext>>,
    probes: AtomicUsize,
    pool: OnceLock<Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>>,
    flight: std::sync::Mutex<Flight>,
    available: std::sync::Condvar,
    cancelled: AtomicBool,
}

/// One discovery result per job. A fresh job can try a previously rejected driver again.
#[derive(Clone)]
pub struct InferenceJob(Arc<State>);

static PROCESS: OnceLock<Result<InferenceJob, String>> = OnceLock::new();

impl InferenceJob {
    pub fn new(request: Policy) -> Result<Self> {
        Ok(Self(Arc::new(State {
            options: Options::read(request)?,
            device: OnceLock::new(),
            probes: AtomicUsize::new(0),
            pool: OnceLock::new(),
            flight: std::sync::Mutex::default(),
            available: std::sync::Condvar::new(),
            cancelled: AtomicBool::new(false),
        })))
    }

    /// Install before starting a single-job CLI or GUI worker's processing threads.
    pub fn configure_process(request: Policy) -> Result<&'static Self> {
        PROCESS
            .set(Ok(Self::new(request)?))
            .map_err(|_| anyhow::anyhow!("inference already configured"))?;
        Self::process()
    }

    pub fn process() -> Result<&'static Self> {
        PROCESS
            .get_or_init(|| Self::new(Policy::Auto).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|msg| anyhow::anyhow!("{msg}"))
    }

    pub fn policy(&self) -> Policy {
        self.0.options.policy
    }
    pub(crate) fn use_reference(&self) -> bool {
        self.0.options.reference
    }
    pub fn probe_count(&self) -> usize {
        self.0.probes.load(Ordering::Relaxed)
    }
    pub fn cpu_sessions(&self) -> usize {
        self.0.options.sessions
    }

    pub fn cancel(&self) {
        let _guard = self.0.flight.lock().unwrap_or_else(|e| e.into_inner());
        self.0.available.notify_all();
        self.0.cancelled.store(true, Ordering::Release);
    }

    pub(crate) fn gpu(&self) -> Discovery<GpuContext> {
        let ctx = discover(self.policy(), &self.0.device, || {
            self.0.probes.fetch_add(1, Ordering::Relaxed);
            pollster::block_on(GpuContext::discover(&self.0.options)).map_err(|err| {
                err.downcast::<Unavailable>()
                    .unwrap_or_else(|e| Unavailable::Probe(format!("{e:#}")))
            })
        })?;
        if ctx.is_lost() {
            return Err(Unavailable::Lost(
                ctx.device_loss_reason()
                    .as_deref()
                    .unwrap_or("unknown reason")
                    .into(),
            ));
        }
        Ok(ctx)
    }

    pub fn selection(&self) -> Result<Selection> {
        let requested = self.policy();
        let (provider, fallback) = match self.gpu() {
            Ok(_) => (Provider::Wgpu, None),
            Err(Unavailable::Disabled) => (Provider::NativeCpu, None),
            Err(e @ Unavailable::Lost(_)) => return Err(e.into()),
            Err(e) if requested == Policy::Gpu => bail!("strict GPU requested: {e}"),
            Err(e) => (Provider::NativeCpu, Some(e)),
        };
        Ok(Selection {
            requested,
            provider,
            fallback,
        })
    }

    pub(crate) fn check_cancelled(&self) -> Result<()> {
        if self.0.cancelled.load(Ordering::Acquire) {
            return Err(CpuError::Cancelled.into());
        }
        Ok(())
    }

    pub(crate) fn check_budget(&self, required: u64) -> Result<()> {
        let budget = self.0.options.budget;
        if required > budget {
            return Err(CpuError::Budget { required, budget }.into());
        }
        Ok(())
    }

    fn admit(&self, bytes: u64) -> Result<Permit<'_>> {
        self.check_budget(bytes)?;
        let mut live = self.0.flight.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            self.check_cancelled()?;
            if live.count < self.cpu_sessions() && bytes <= self.0.options.budget - live.bytes {
                live.count += 1;
                live.bytes += bytes;
                return Ok(Permit(&self.0, bytes));
            }
            live = self
                .0
                .available
                .wait(live)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(crate) fn execute<T: Send>(
        &self,
        bytes: u64,
        work: impl FnOnce() -> Result<T> + Send,
    ) -> Result<T> {
        let _permit = self.admit(bytes)?;
        let pool = self
            .0
            .pool
            .get_or_init(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(self.0.options.threads)
                    .thread_name(|i| format!("lege-cpu-{i}"))
                    .build()
            })
            .as_ref()
            .map_err(|e| anyhow::anyhow!("CPU inference threads: {e}"))?;
        let value = pool.install(work)?;
        self.check_cancelled()?;
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_ignores_cached_device_and_failure_is_job_local() {
        let cached = OnceLock::from(Ok(7));
        assert_eq!(
            discover(Policy::Cpu, &cached, || panic!()),
            Err(Unavailable::Disabled)
        );
        let failed = OnceLock::new();
        let probes = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    assert_eq!(
                        discover::<usize>(Policy::Auto, &failed, || {
                            probes.fetch_add(1, Ordering::Relaxed);
                            Err(Unavailable::Absent)
                        }),
                        Err(Unavailable::Absent)
                    )
                });
            }
        });
        assert_eq!(probes.load(Ordering::Relaxed), 1);
        assert_eq!(discover(Policy::Auto, &OnceLock::new(), || Ok(1)), Ok(1));
    }

    #[test]
    fn native_cpu_sessions_share_budget_and_release_after_cancellation() {
        let mut job = InferenceJob::new(Policy::Cpu).unwrap();
        let options = &mut Arc::get_mut(&mut job.0).unwrap().options;
        options.sessions = 2;
        options.budget = 100;
        assert!(matches!(
            job.admit(101).err().unwrap().downcast_ref::<CpuError>(),
            Some(CpuError::Budget { .. })
        ));
        let first = job.admit(65).unwrap();
        let second = job.admit(35).unwrap();
        assert_eq!(job.0.flight.lock().unwrap().count, 2);
        drop(second);
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| job.admit(60).err().unwrap());
            job.cancel();
            assert!(matches!(
                waiting.join().unwrap().downcast_ref::<CpuError>(),
                Some(CpuError::Cancelled)
            ));
        });
        drop(first);
        let live = job.0.flight.lock().unwrap();
        assert_eq!((live.count, live.bytes), (0, 0));
    }

    #[test]
    fn strict_never_accepts_cpu() {
        assert!(policy(Policy::Cpu, false, true).is_err());
        assert!(policy(Policy::Gpu, true, false).is_err());
        assert!(policy(Policy::Auto, true, true).is_err());
        assert_eq!(policy(Policy::Auto, false, true).unwrap(), Policy::Gpu);
    }
}
