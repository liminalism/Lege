//! wgpu device context and core GPU dispatch primitives.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::vision::backend::{InferenceJob, Options, Unavailable};
use anyhow::{Context, Result};

#[derive(Clone)]
struct GpuPoller {
    sender: std::sync::mpsc::Sender<PollRequest>,
}

struct PollRequest {
    submission: Option<crate::vision::wgpu::SubmissionIndex>,
    done: std::sync::mpsc::Sender<Result<(), String>>,
}

impl GpuPoller {
    fn new(device: Arc<crate::vision::wgpu::Device>) -> Result<Self> {
        let (sender, receiver) = std::sync::mpsc::channel::<PollRequest>();
        std::thread::Builder::new()
            .name("gpu-poll".to_string())
            .spawn(move || {
                while let Ok(request) = receiver.recv() {
                    let poll_type = match request.submission {
                        Some(submission_index) => crate::vision::wgpu::PollType::Wait {
                            submission_index: Some(submission_index),
                            timeout: None,
                        },
                        None => crate::vision::wgpu::PollType::wait_indefinitely(),
                    };
                    let result = device
                        .poll(poll_type)
                        .map(|_| ())
                        .map_err(|error| format!("{error:?}"));
                    let _ = request.done.send(result);
                }
            })
            .context("failed to spawn shared GPU poll thread")?;
        Ok(Self { sender })
    }

    fn wait(&self) -> Result<()> {
        self.wait_for(None)
    }

    fn wait_for_submission(&self, submission: crate::vision::wgpu::SubmissionIndex) -> Result<()> {
        self.wait_for(Some(submission))
    }

    fn wait_for(&self, submission: Option<crate::vision::wgpu::SubmissionIndex>) -> Result<()> {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        self.sender
            .send(PollRequest {
                submission,
                done: done_tx,
            })
            .context("shared GPU poll thread stopped")?;
        done_rx
            .recv()
            .context("shared GPU poll thread dropped completion")?
            .map_err(anyhow::Error::msg)
    }
}

#[derive(Default)]
struct DeviceHealth {
    lost: AtomicBool,
    reason: std::sync::Mutex<Option<Arc<str>>>,
}

impl DeviceHealth {
    fn mark_lost(&self, reason: crate::vision::wgpu::DeviceLostReason, message: String) {
        let detail: Arc<str> = Arc::from(if message.is_empty() {
            format!("{reason:?}")
        } else {
            format!("{reason:?}: {message}")
        });
        *self
            .reason
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(Arc::clone(&detail));
        self.lost.store(true, Ordering::Release);
        eprintln!("wgpu: shared device lost: {detail}");
    }
}

#[derive(Clone)]
pub(crate) struct GpuContext {
    #[cfg(feature = "presentation")]
    pub(crate) instance: Arc<crate::vision::wgpu::Instance>,
    #[cfg(feature = "presentation")]
    pub(crate) adapter: Arc<crate::vision::wgpu::Adapter>,
    pub(crate) device: Arc<crate::vision::wgpu::Device>,
    pub(crate) queue: Arc<crate::vision::wgpu::Queue>,
    pub(crate) is_cpu_adapter: bool,
    pub(crate) supports_timestamps: bool,
    pub(crate) supports_coop_gemm: bool,
    pub(crate) adapter_name: Arc<str>,
    pub(crate) adapter_backend: crate::vision::wgpu::Backend,
    pub(crate) adapter_device_type: crate::vision::wgpu::DeviceType,
    poller: GpuPoller,
    health: Arc<DeviceHealth>,
    unflushed_staging_bytes: Arc<AtomicU64>,
}

impl GpuContext {
    pub(crate) fn gpu_device_unavailable_marker() -> &'static str {
        "wgpu GPU device unavailable"
    }

    pub(crate) async fn discover(options: &Options) -> Result<Self> {
        eprintln!("inference stage=discovery provider=wgpu outcome=starting");
        let backends = crate::wgpu_setup::requested_backends();
        let instance = Arc::new(crate::wgpu_setup::create_instance());
        let adapter_name_filter = &options.adapter;
        let adapter_skip = &options.skip;
        let enumerated: Vec<crate::vision::wgpu::Adapter> =
            instance.enumerate_adapters(backends).await;

        eprintln!("wgpu: found {} adapter(s)", enumerated.len());
        #[cfg(feature = "debug-logging")]
        for adapter in &enumerated {
            let info = adapter.get_info();
            eprintln!(
                "  - {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            );
        }

        // Explicit order, not PowerPreference::HighPerformance: that hint returned the iGPU on Linux hybrid graphics.
        if enumerated.is_empty() {
            return Err(Unavailable::Absent.into());
        }
        let mut candidates = enumerated;
        candidates.sort_by_key(|a| {
            crate::wgpu_setup::preference(a.get_info().device_type, options.integrated)
        });

        let mut attempted = false;
        let mut adapter_errors: Vec<String> = Vec::new();

        #[cfg(windows)]
        let skipped_after_crash = std::env::var("LEGE_GPU_STARTUP_SKIP").unwrap_or_default();
        #[cfg(windows)]
        let mut adapter_occurrences = std::collections::HashMap::new();
        for (index, adapter) in candidates.into_iter().enumerate() {
            eprintln!(
                "inference stage=adapter candidate={} provider=wgpu outcome=inspecting",
                index + 1
            );
            let info = adapter.get_info();
            let adapter_desc =
                format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
            let is_cpu = info.device_type == crate::vision::wgpu::DeviceType::Cpu;

            if let Some(filter) = adapter_name_filter.as_deref()
                && !crate::wgpu_setup::adapter_name_matches(&info.name, filter)
            {
                adapter_errors.push(format!("`{adapter_desc}` does not match WGPU_ADAPTER_NAME"));
                continue;
            }
            if crate::wgpu_setup::adapter_is_skipped(&info.name, adapter_skip) {
                adapter_errors.push(format!(
                    "`{adapter_desc}` skipped: matches WGPU_ADAPTER_SKIP"
                ));
                continue;
            }

            if is_cpu {
                adapter_errors.push(format!("`{adapter_desc}` skipped: software adapter"));
                continue;
            }

            #[cfg(windows)]
            {
                use std::hash::{DefaultHasher, Hash, Hasher};
                let mut hash = DefaultHasher::new();
                (info.backend, info.vendor, info.device, &info.name).hash(&mut hash);
                let identity = hash.finish();
                let ordinal = adapter_occurrences.entry(identity).or_insert(0);
                let key = format!("{identity:016x}-{ordinal}");
                *ordinal += 1;
                if skipped_after_crash.split(',').any(|id| id == key) {
                    adapter_errors.push(format!("`{adapter_desc}` skipped after a startup crash"));
                    continue;
                }
                eprintln!("LEGE_GPU_STARTUP_ADAPTER {key}");
            }

            eprintln!(
                "wgpu: trying adapter: {adapter_desc}, driver {} {}",
                info.driver, info.driver_info
            );
            attempted = true;
            eprintln!(
                "inference stage=request_device candidate={} backend={:?} provider=wgpu outcome=starting",
                index + 1,
                info.backend
            );
            let adapter_features = adapter.features();
            let supports_timestamps =
                adapter_features.contains(crate::vision::wgpu::Features::TIMESTAMP_QUERY);
            let mut required_features = if supports_timestamps {
                crate::vision::wgpu::Features::TIMESTAMP_QUERY
            } else {
                crate::vision::wgpu::Features::empty()
            };
            let plain_retry = cfg!(windows) && std::env::var_os("LEGE_GPU_STARTUP_PLAIN").is_some();
            let supports_coop_gemm = !plain_retry && coop_gemm_supported(&adapter, &info);
            if plain_retry {
                required_features = crate::vision::wgpu::Features::empty();
            }
            let experimental_features = if supports_coop_gemm {
                required_features |= COOP_GEMM_FEATURES;
                // SAFETY: the only experimental feature requested is the
                // cooperative-matrix GEMM, used solely by `ops::gemm_gen::coop_gemm_wgsl` in a config the
                // adapter reported (16x16x16, f16 operands, f32 accumulator, 32-lane subgroups) and checked
                // against the CPU reference.
                unsafe { crate::vision::wgpu::ExperimentalFeatures::enabled() }
            } else {
                crate::vision::wgpu::ExperimentalFeatures::disabled()
            };

            let mut modes = vec![(required_features, experimental_features, supports_coop_gemm)];
            if !required_features.is_empty() {
                modes.push((
                    crate::vision::wgpu::Features::empty(),
                    crate::vision::wgpu::ExperimentalFeatures::disabled(),
                    false,
                ));
            }
            for (features, experimental_features, supports_coop_gemm) in modes {
                match adapter
                    .request_device(&crate::vision::wgpu::DeviceDescriptor {
                        label: Some("wgpu-layout"),
                        required_features: features,
                        required_limits: adapter.limits(),
                        memory_hints: crate::vision::wgpu::MemoryHints::MemoryUsage,
                        experimental_features,
                        ..Default::default()
                    })
                    .await
                {
                    Ok((device, queue)) => {
                        let health = Arc::new(DeviceHealth::default());
                        let callback_health = Arc::clone(&health);
                        device.set_device_lost_callback(move |reason, message| {
                            callback_health.mark_lost(reason, message);
                        });
                        let submission = queue.submit([]);
                        let ready = device.poll(crate::vision::wgpu::PollType::Wait {
                            submission_index: Some(submission),
                            timeout: Some(std::time::Duration::from_secs(10)),
                        });
                        if ready.is_err() || health.lost.load(Ordering::Acquire) {
                            let detail =
                                format!("`{adapter_desc}` failed startup submission: {ready:?}");
                            eprintln!("wgpu: {detail}");
                            adapter_errors.push(detail);
                            continue;
                        }
                        let device = Arc::new(device);
                        let poller = GpuPoller::new(Arc::clone(&device))?;
                        eprintln!("wgpu: selected adapter: {adapter_desc}");
                        if supports_coop_gemm {
                            eprintln!(
                                "wgpu: tensor-core GEMM enabled (cooperative matrix, f16 x f16 -> f32)"
                            );
                        }
                        return Ok(Self {
                            #[cfg(feature = "presentation")]
                            instance,
                            #[cfg(feature = "presentation")]
                            adapter: Arc::new(adapter),
                            device,
                            queue: Arc::new(queue),
                            is_cpu_adapter: is_cpu,
                            supports_timestamps: features
                                .contains(crate::vision::wgpu::Features::TIMESTAMP_QUERY),
                            supports_coop_gemm,
                            adapter_name: Arc::from(info.name),
                            adapter_backend: info.backend,
                            adapter_device_type: info.device_type,
                            poller,
                            health,
                            unflushed_staging_bytes: Arc::new(AtomicU64::new(0)),
                        });
                    }
                    Err(e) => {
                        eprintln!(
                            "wgpu: adapter `{adapter_desc}` rejected by driver for {features:?}: {e}"
                        );
                        adapter_errors.push(format!("`{adapter_desc}` ({features:?}): {e}"));
                    }
                }
            }
            #[cfg(windows)]
            eprintln!("LEGE_GPU_STARTUP_ADAPTER -");
        }

        let reason = adapter_errors.join("; ");
        Err(if attempted {
            Unavailable::Probe(reason)
        } else {
            Unavailable::Excluded(reason)
        }
        .into())
    }

    pub(crate) async fn shared() -> Result<Self> {
        InferenceJob::process()?
            .gpu()
            .context(Self::gpu_device_unavailable_marker())
    }

    pub(crate) fn wait(&self) -> Result<()> {
        self.poller.wait()
    }

    pub(crate) fn wait_for_submission(
        &self,
        submission: crate::vision::wgpu::SubmissionIndex,
    ) -> Result<()> {
        self.poller.wait_for_submission(submission)
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.health.lost.load(Ordering::Acquire)
    }

    pub(crate) fn device_loss_reason(&self) -> Option<Arc<str>> {
        self.health
            .reason
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    pub(crate) fn write_buffer_tracked(
        &self,
        buffer: &crate::vision::wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) {
        self.queue.write_buffer(buffer, offset, data);
        self.unflushed_staging_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
    }

    pub(crate) fn flush_staging(&self) -> Result<()> {
        let submission = self.queue.submit([]);
        self.wait_for_submission(submission)?;
        self.unflushed_staging_bytes.store(0, Ordering::Release);
        Ok(())
    }

    pub(crate) fn reset_unflushed_staging(&self) {
        self.unflushed_staging_bytes.store(0, Ordering::Release);
    }

    pub(crate) fn unflushed_staging_bytes(&self) -> u64 {
        self.unflushed_staging_bytes.load(Ordering::Acquire)
    }

    pub(crate) fn allocator_report_summary(&self) -> Option<(u64, u64)> {
        self.device
            .generate_allocator_report()
            .map(|report| (report.total_allocated_bytes, report.total_reserved_bytes))
    }
}

// Bindings: 0..N-1 inputs, N output, N+1 params (as in compiled.rs build_pipeline_for_shader).
#[cfg(test)]
pub(crate) async fn dispatch_compute(
    ctx: &GpuContext,
    wgsl: &str,
    inputs: &[&[u8]],
    output_bytes: usize,
    params: &[u8],
    workgroups: (u32, u32, u32),
) -> Result<Vec<u8>> {
    let (wg_x, wg_y, wg_z) = workgroups;
    use crate::vision::wgpu::util::DeviceExt;

    let n_inputs = inputs.len();
    let mut read_flags = vec![true; n_inputs];
    read_flags.push(false);
    read_flags.push(true);

    let bgl =
        ctx.device
            .create_bind_group_layout(&crate::vision::wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &storage_bgl_entries(&read_flags),
            });
    let pipeline =
        ctx.device
            .create_compute_pipeline(&crate::vision::wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&ctx.device.create_pipeline_layout(
                    &crate::vision::wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&bgl)],
                        immediate_size: 0,
                    },
                )),
                module: &ctx.device.create_shader_module(
                    crate::vision::wgpu::ShaderModuleDescriptor {
                        label: None,
                        source: crate::vision::wgpu::ShaderSource::Wgsl(wgsl.into()),
                    },
                ),
                entry_point: Some("main"),
                compilation_options: crate::vision::wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

    let mut buffers: Vec<crate::vision::wgpu::Buffer> = inputs
        .iter()
        .enumerate()
        .map(|(i, data)| {
            ctx.device
                .create_buffer_init(&crate::vision::wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("input {i}")),
                    contents: data,
                    usage: crate::vision::wgpu::BufferUsages::STORAGE,
                })
        })
        .collect();

    let out_buf = ctx
        .device
        .create_buffer(&crate::vision::wgpu::BufferDescriptor {
            label: Some("output"),
            size: output_bytes as u64,
            usage: crate::vision::wgpu::BufferUsages::STORAGE
                | crate::vision::wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
    let readback = ctx
        .device
        .create_buffer(&crate::vision::wgpu::BufferDescriptor {
            label: Some("readback"),
            size: output_bytes as u64,
            usage: crate::vision::wgpu::BufferUsages::MAP_READ
                | crate::vision::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    let params_buf =
        ctx.device
            .create_buffer_init(&crate::vision::wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: params,
                usage: crate::vision::wgpu::BufferUsages::STORAGE,
            });

    buffers.push(out_buf);

    let bg_entries: Vec<crate::vision::wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| crate::vision::wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .chain(std::iter::once(crate::vision::wgpu::BindGroupEntry {
            binding: (n_inputs + 1) as u32,
            resource: params_buf.as_entire_binding(),
        }))
        .collect();

    let bg = ctx
        .device
        .create_bind_group(&crate::vision::wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &bg_entries,
        });

    let mut encoder = ctx
        .device
        .create_command_encoder(&crate::vision::wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&crate::vision::wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, wg_z);
    }
    let out_buf = &buffers[n_inputs];
    encoder.copy_buffer_to_buffer(out_buf, 0, &readback, 0, output_bytes as u64);
    let submission = ctx.queue.submit(Some(encoder.finish()));

    map_readback(ctx, &readback, output_bytes, submission).await
}

const COOP_GEMM_FEATURES: crate::vision::wgpu::Features =
    crate::vision::wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
        .union(crate::vision::wgpu::Features::SHADER_F16);

fn coop_gemm_supported(
    adapter: &crate::vision::wgpu::Adapter,
    info: &crate::vision::wgpu::AdapterInfo,
) -> bool {
    use crate::vision::wgpu::CooperativeScalarType as T;
    let disabled = std::env::var("LEGE_GEMM_COOP")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    !disabled
        && adapter.features().contains(COOP_GEMM_FEATURES)
        && info.subgroup_min_size == 32
        && info.subgroup_max_size == 32
        && adapter.cooperative_matrix_properties().iter().any(|p| {
            p.m_size == 16
                && p.n_size == 16
                && p.k_size == 16
                && p.ab_type == T::F16
                && p.cr_type == T::F32
        })
}

pub(crate) fn storage_bgl_entries(
    read_flags: &[bool],
) -> Vec<crate::vision::wgpu::BindGroupLayoutEntry> {
    read_flags
        .iter()
        .enumerate()
        .map(
            |(i, &read_only)| crate::vision::wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: crate::vision::wgpu::ShaderStages::COMPUTE,
                ty: crate::vision::wgpu::BindingType::Buffer {
                    ty: crate::vision::wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        )
        .collect()
}

#[cfg(any(test, feature = "layout-detection"))]
pub(crate) async fn map_readback(
    ctx: &GpuContext,
    buf: &crate::vision::wgpu::Buffer,
    bytes: usize,
    submission: crate::vision::wgpu::SubmissionIndex,
) -> Result<Vec<u8>> {
    let slice = buf.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(crate::vision::wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    ctx.wait_for_submission(submission)?;
    receiver
        .recv()
        .context("readback callback was not called")?
        .context("failed to map readback buffer")?;
    let mapped = slice
        .get_mapped_range()
        .context("failed to access mapped readback buffer")?;
    if mapped.len() != bytes {
        anyhow::bail!(
            "readback size mismatch: got {} expected {}",
            mapped.len(),
            bytes
        );
    }
    let data = mapped.to_vec();
    drop(mapped);
    buf.unmap();
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_health_retains_driver_loss_detail() {
        let health = DeviceHealth::default();
        health.mark_lost(
            crate::vision::wgpu::DeviceLostReason::Unknown,
            "simulated driver reset".to_owned(),
        );

        assert!(health.lost.load(Ordering::Acquire));
        assert_eq!(
            health
                .reason
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .as_deref(),
            Some("Unknown: simulated driver reset")
        );
    }

    #[test]
    fn shared_context_prefers_discrete_when_available() {
        if std::env::var("LEGE_TEST_GPU_SELECTION").as_deref() != Ok("1") {
            eprintln!("skipping hardware adapter test; set LEGE_TEST_GPU_SELECTION=1");
            return;
        }
        if let Some(adapter_name) = std::env::var_os("WGPU_ADAPTER_NAME") {
            eprintln!(
                "skipping hardware policy test; unset WGPU_ADAPTER_NAME to test automatic selection (current: {:?})",
                adapter_name
            );
            return;
        }

        let instance = crate::wgpu_setup::create_instance();
        let adapters = pollster::block_on(
            instance.enumerate_adapters(crate::wgpu_setup::requested_backends()),
        );
        let enumerated: Vec<_> = adapters
            .iter()
            .map(crate::vision::wgpu::Adapter::get_info)
            .map(|info| format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type))
            .collect();
        eprintln!("hardware test enumerated adapter(s): {enumerated:?}");
        let discrete: Vec<_> = adapters
            .iter()
            .map(crate::vision::wgpu::Adapter::get_info)
            .filter(|info| info.device_type == crate::vision::wgpu::DeviceType::DiscreteGpu)
            .map(|info| info.name)
            .collect();
        if discrete.is_empty() {
            eprintln!("skipping hardware adapter test; no discrete adapter enumerated");
            return;
        }
        eprintln!("hardware test enumerated discrete adapter(s): {discrete:?}");

        let selected = pollster::block_on(GpuContext::shared()).expect("initialize GPU context");
        assert_eq!(
            selected.adapter_device_type,
            crate::vision::wgpu::DeviceType::DiscreteGpu,
            "selected {} ({:?}) despite enumerated discrete adapter(s) {discrete:?}",
            selected.adapter_name,
            selected.adapter_device_type
        );
    }
}
