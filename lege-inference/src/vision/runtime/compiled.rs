//! Resident compiled GPU executor: buffers, weights, pipelines and bind groups are built once;
//! a run is write_buffer(input), one submit, then readback of the output heads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use crate::vision::wgpu::util::DeviceExt;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::vision::onnx::attrs::shape_i64_to_usize;
use crate::vision::onnx::graph::PreparedGraph;
use crate::vision::onnx::types::{
    ElementwiseKind, PlannedOp, PlannedOpKind, QuantizedWeightData, UnaryKind, WeightQuantMode,
};
use crate::vision::ops::compile::op_steps_with_f16;
use crate::vision::ops::sigmoid::{SILU_VEC4_WGSL, SILU_WGSL};
use crate::vision::reference;
#[cfg(feature = "layout-detection")]
use crate::vision::runtime::device::map_readback;
use crate::vision::runtime::device::{GpuContext, storage_bgl_entries};
use crate::vision::runtime::memory_plan::ResidentMemoryPlan;

const DUMMY_BIAS: &str = "__dummy_zero_bias__";

const CTC_TOP2_WGSL: &str = r#"
struct Params {
    rows: u32,
    classes: u32,
    _pad0: u32,
    _pad1: u32,
}

struct Top2 {
    class_index: u32,
    best_bits: u32,
    second_bits: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> reduced: array<Top2>;
@group(0) @binding(2) var<storage, read> params: Params;

var<workgroup> group_best: array<f32, 256>;
var<workgroup> group_second: array<f32, 256>;
var<workgroup> group_index: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = group_id.x;
    if (row >= params.rows) {
        return;
    }
    let base = row * params.classes;
    var best = -3.402823466e+38;
    var second = -3.402823466e+38;
    var best_index = 0u;
    for (var class_id = local_id.x; class_id < params.classes; class_id = class_id + 256u) {
        let value = logits[base + class_id];
        if (value > best) {
            second = best;
            best = value;
            best_index = class_id;
        } else if (value > second) {
            second = value;
        }
    }
    group_best[local_id.x] = best;
    group_second[local_id.x] = second;
    group_index[local_id.x] = best_index;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (local_id.x < stride) {
            let other_best = group_best[local_id.x + stride];
            let other_second = group_second[local_id.x + stride];
            if (other_best > group_best[local_id.x]) {
                group_second[local_id.x] = max(group_best[local_id.x], other_second);
                group_best[local_id.x] = other_best;
                group_index[local_id.x] = group_index[local_id.x + stride];
            } else {
                group_second[local_id.x] = max(group_second[local_id.x], other_best);
            }
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    if (local_id.x == 0u) {
        reduced[row].class_index = group_index[0];
        reduced[row].best_bits = bitcast<u32>(group_best[0]);
        reduced[row].second_bits = bitcast<u32>(group_second[0]);
        reduced[row]._pad = 0u;
    }
}
"#;

// Every GEMM kernel shares bindings, params block and the 64x64 dispatch grid.
fn upgrade_gemm_steps(
    specs: &mut [crate::vision::ops::compile::StepSpec],
    coop: bool,
    is_f16: &dyn Fn(&str) -> bool,
    quant_mode_for: &dyn Fn(&str) -> Option<WeightQuantMode>,
) {
    use crate::vision::ops::gemm_gen::{
        coop_gemm_f16_wgsl, coop_gemm_wgsl, simt_gemm_f16_wgsl, simt_gemm_wgsl,
    };
    use crate::vision::ops::matmul_tiled::{MATMUL_TILED_VEC4_WGSL, MATMUL_TILED_WGSL};
    use crate::vision::ops::quant_gemm::{
        coop_q4_0_gemm_wgsl, coop_q4_k_gemm_wgsl, coop_q8_0_gemm_wgsl, simt_q4_0_gemm_wgsl,
        simt_q4_k_gemm_wgsl, simt_q8_0_gemm_wgsl,
    };
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let legacy = *LEGACY.get_or_init(|| {
        std::env::var("LEGE_GEMM_KERNEL").is_ok_and(|v| v.eq_ignore_ascii_case("tiled"))
    });
    for spec in specs {
        if spec.wgsl == MATMUL_TILED_WGSL || spec.wgsl == MATMUL_TILED_VEC4_WGSL {
            let rhs_quant = spec
                .input_buf_names
                .get(1)
                .and_then(|name| quant_mode_for(name));
            let rhs_f16 = spec.input_buf_names.get(1).is_some_and(|name| is_f16(name));
            if let Some(qmode) = rhs_quant {
                spec.wgsl = match qmode {
                    WeightQuantMode::Q8_0 => {
                        if coop {
                            coop_q8_0_gemm_wgsl()
                        } else {
                            simt_q8_0_gemm_wgsl()
                        }
                    }
                    WeightQuantMode::Q4_0 => {
                        if coop {
                            coop_q4_0_gemm_wgsl()
                        } else {
                            simt_q4_0_gemm_wgsl()
                        }
                    }
                    WeightQuantMode::Q4_K => {
                        if coop {
                            coop_q4_k_gemm_wgsl()
                        } else {
                            simt_q4_k_gemm_wgsl()
                        }
                    }
                    WeightQuantMode::Q4_1 => {
                        if coop {
                            coop_q8_0_gemm_wgsl()
                        } else {
                            simt_q8_0_gemm_wgsl()
                        }
                    }
                    WeightQuantMode::F16 => unreachable!("F16 never stored in constants_quant"),
                };
            } else if rhs_f16 {
                spec.wgsl = if coop {
                    coop_gemm_f16_wgsl()
                } else {
                    simt_gemm_f16_wgsl()
                };
            } else if coop {
                spec.wgsl = coop_gemm_wgsl();
            } else if !legacy {
                spec.wgsl = simt_gemm_wgsl();
            }
        }
    }
}

fn build_pipeline_for_shader(
    device: &crate::vision::wgpu::Device,
    wgsl: &'static str,
    n_read_inputs: usize,
) -> (
    Arc<crate::vision::wgpu::ComputePipeline>,
    Arc<crate::vision::wgpu::BindGroupLayout>,
) {
    let mut read_flags: Vec<bool> = vec![true; n_read_inputs];
    read_flags.push(false);
    read_flags.push(true);
    let bgl = Arc::new(device.create_bind_group_layout(
        &crate::vision::wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &storage_bgl_entries(&read_flags),
        },
    ));
    let pipeline_layout =
        device.create_pipeline_layout(&crate::vision::wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
    let shader = device.create_shader_module(crate::vision::wgpu::ShaderModuleDescriptor {
        label: None,
        source: crate::vision::wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = Arc::new(device.create_compute_pipeline(
        &crate::vision::wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: crate::vision::wgpu::PipelineCompilationOptions::default(),
            cache: None,
        },
    ));
    (pipeline, bgl)
}

struct CompiledStep {
    #[cfg(feature = "layout-detection")]
    op_kind: String,
    op_name: String,
    pipeline: Arc<crate::vision::wgpu::ComputePipeline>,
    bgl: Arc<crate::vision::wgpu::BindGroupLayout>,
    input_buf_names: Vec<String>,
    output_buf_name: String,
    params_buf: Arc<crate::vision::wgpu::Buffer>,
    bind_group: crate::vision::wgpu::BindGroup,
    dispatch: [u32; 3],
}

#[cfg(feature = "layout-detection")]
pub(crate) struct StepProfile {
    pub(crate) op_kind: String,
    pub(crate) gpu_ms: f64,
}

struct ActivationPoolState {
    slots: Vec<Arc<crate::vision::wgpu::Buffer>>,
    generation: u64,
}

pub(crate) struct SharedActivationPool {
    state: std::sync::Mutex<ActivationPoolState>,
    flight_lock: Arc<std::sync::Mutex<()>>,
}

impl SharedActivationPool {
    pub(crate) fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(ActivationPoolState {
                slots: Vec::new(),
                generation: 0,
            }),
            flight_lock: Arc::new(std::sync::Mutex::new(())),
        }
    }
}

#[derive(Clone)]
pub(crate) struct CompiledShared {
    pub(crate) ctx: GpuContext,
    constant_buffers: HashMap<String, Arc<crate::vision::wgpu::Buffer>>,
    pipeline_cache: HashMap<&'static str, Arc<crate::vision::wgpu::ComputePipeline>>,
    bgl_cache: HashMap<&'static str, Arc<crate::vision::wgpu::BindGroupLayout>>,
    activation_pool: Option<Arc<SharedActivationPool>>,
}

fn check_oom_scope(scope: crate::vision::wgpu::ErrorScopeGuard, context: &str) -> Result<()> {
    if let Some(error) = pollster::block_on(scope.pop()) {
        bail!("{context}: {error}");
    }
    Ok(())
}

struct CompiledHostGather {
    index_input_idx: usize,
    output_slot: usize,
    expected_output_elems: usize,
    table: crate::vision::onnx::graph::HostF16Table,
}

struct CompiledGraphExecState {
    slot_buffers: Vec<Arc<crate::vision::wgpu::Buffer>>,
    steps: Vec<CompiledStep>,
    compact_ctc: Option<CompactCtcBuffers>,
    built_generation: u64,
}

pub(crate) struct CompiledGraph {
    ctx: GpuContext,
    tensor_slots: HashMap<String, usize>,
    activation_slot_count: usize,
    constant_names: Vec<String>,
    resident_bytes: u64,
    dummy_bias_buffer: Arc<crate::vision::wgpu::Buffer>,
    aliases: HashMap<String, String>,
    input_name: String,
    input_names: Vec<String>,
    input_shapes: Vec<Vec<usize>>,
    input_elements_list: Vec<usize>,
    input_slots: Vec<Option<usize>>,
    host_gathers: Vec<CompiledHostGather>,
    output_names: Vec<String>,
    output_buf_names: Vec<String>,
    output_readback_bufs: Vec<Arc<crate::vision::wgpu::Buffer>>,
    output_shapes: Vec<Vec<usize>>,
    output_bytes: Vec<usize>,
    pipeline_cache: HashMap<&'static str, Arc<crate::vision::wgpu::ComputePipeline>>,
    bgl_cache: HashMap<&'static str, Arc<crate::vision::wgpu::BindGroupLayout>>,
    activation_pool: Option<Arc<SharedActivationPool>>,
    flight_lock: Arc<std::sync::Mutex<()>>,
    exec: std::sync::Mutex<CompiledGraphExecState>,
}

struct CompactCtcBuffers {
    batch: usize,
    timesteps: usize,
    classes: usize,
    rows: usize,
    bytes: usize,
    logits_slot: usize,
    output: Arc<crate::vision::wgpu::Buffer>,
    readback: Arc<crate::vision::wgpu::Buffer>,
    params: Arc<crate::vision::wgpu::Buffer>,
    layout: Arc<crate::vision::wgpu::BindGroupLayout>,
    bind_group: crate::vision::wgpu::BindGroup,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CompactTop2 {
    pub(crate) class_index: usize,
    pub(crate) best: f32,
    pub(crate) second: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompactCtcOutput {
    pub(crate) batch: usize,
    pub(crate) timesteps: usize,
    pub(crate) classes: usize,
    pub(crate) rows: Vec<CompactTop2>,
}

pub(crate) struct SubmittedRun<'a> {
    graph: &'a CompiledGraph,
    #[cfg(feature = "debug-logging")]
    submit_elapsed: Duration,
    submission: crate::vision::wgpu::SubmissionIndex,
    _flight_guard: std::sync::MutexGuard<'a, ()>,
}

impl CompiledGraph {
    #[cfg(feature = "layout-detection")]
    pub(crate) const LAYOUT_SOFTWARE_ADAPTER_ERROR: &'static str =
        "software WGPU adapter selected; continuing without layout detection";

    pub(crate) async fn build(graph: &PreparedGraph) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let ctx = GpuContext::shared().await?;
        #[cfg(feature = "debug-logging")]
        eprintln!(
            "  compiled.build: gpu_init={:.0}ms",
            t0.elapsed().as_millis()
        );
        Self::build_from_context(graph, ctx, t0, None, None)
    }

    pub(crate) async fn build_with_shared_pool(graph: &PreparedGraph) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let ctx = GpuContext::shared().await?;
        let pool = Arc::new(SharedActivationPool::new());
        Self::build_from_context(graph, ctx, t0, None, Some(pool))
    }

    #[cfg(all(test, feature = "layout-detection"))]
    pub(crate) fn build_layout_with_context(
        graph: &PreparedGraph,
        ctx: GpuContext,
    ) -> Result<Self> {
        if ctx.is_cpu_adapter {
            bail!("{}", Self::LAYOUT_SOFTWARE_ADAPTER_ERROR);
        }
        #[cfg(feature = "debug-logging")]
        eprintln!("  compiled.layout_build: using prefetched GPU context");
        Self::build_from_context(graph, ctx, std::time::Instant::now(), None, None)
    }

    #[cfg(feature = "layout-detection")]
    pub(crate) fn layout_software_adapter_error() -> &'static str {
        Self::LAYOUT_SOFTWARE_ADAPTER_ERROR
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(crate) fn ensure_live(&self) -> Result<()> {
        if self.ctx.is_lost() {
            return Err(crate::vision::Unavailable::Lost(
                self.ctx
                    .device_loss_reason()
                    .as_deref()
                    .unwrap_or("unknown reason")
                    .into(),
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn for_device(graph: &PreparedGraph, ctx: GpuContext) -> Result<Self> {
        Self::build_from_context(graph, ctx, std::time::Instant::now(), None, None)
    }

    pub(crate) fn adapter_name(&self) -> &str {
        &self.ctx.adapter_name
    }

    pub(crate) fn supports_coop_gemm(&self) -> bool {
        self.ctx.supports_coop_gemm
    }

    pub(crate) fn is_cpu_adapter(&self) -> bool {
        self.ctx.is_cpu_adapter
    }

    pub(crate) fn poll_device(&self) {
        let _ = self.ctx.device.poll(crate::vision::wgpu::PollType::Poll);
    }

    pub(crate) fn unflushed_staging_bytes(&self) -> u64 {
        self.ctx.unflushed_staging_bytes()
    }

    pub(crate) fn allocator_report_summary(&self) -> Option<(u64, u64)> {
        self.ctx.allocator_report_summary()
    }

    pub(crate) fn collect_unique_buffers(&self, out: &mut HashMap<usize, u64>) {
        let record = |out: &mut HashMap<usize, u64>, buf: &Arc<crate::vision::wgpu::Buffer>| {
            out.entry(Arc::as_ptr(buf) as usize)
                .or_insert_with(|| buf.size());
        };
        record(out, &self.dummy_bias_buffer);
        for buf in &self.output_readback_bufs {
            record(out, buf);
        }
        let state = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        for buf in &state.slot_buffers {
            record(out, buf);
        }
        for step in &state.steps {
            record(out, &step.params_buf);
        }
        if let Some(ctc) = &state.compact_ctc {
            record(out, &ctc.output);
            record(out, &ctc.readback);
            record(out, &ctc.params);
        }
    }

    pub(crate) fn refresh_pool_bindings(&self) -> Result<bool> {
        let Some(pool) = &self.activation_pool else {
            return Ok(false);
        };
        let mut state = self
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph exec mutex poisoned"))?;
        let pool_state = pool
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("SharedActivationPool mutex poisoned"))?;
        if state.built_generation == pool_state.generation {
            return Ok(false);
        }
        for slot in 0..self.activation_slot_count {
            if let Some(buf) = pool_state.slots.get(slot) {
                state.slot_buffers[slot] = Arc::clone(buf);
            }
        }
        let new_generation = pool_state.generation;
        drop(pool_state);

        let CompiledGraphExecState {
            slot_buffers,
            steps,
            compact_ctc,
            built_generation,
        } = &mut *state;
        let mut rebuilt = Vec::with_capacity(steps.len());
        for step in steps.iter() {
            let bg = build_step_bind_group(
                &self.ctx.device,
                &step.bgl,
                &step.input_buf_names,
                &step.output_buf_name,
                &step.params_buf,
                &step.op_name,
                &self.aliases,
                &self.tensor_slots,
                slot_buffers,
                &self.dummy_bias_buffer,
            )?;
            rebuilt.push(bg);
        }
        for (step, bg) in steps.iter_mut().zip(rebuilt) {
            step.bind_group = bg;
        }
        if let Some(ctc) = compact_ctc {
            let logits = slot_buffers
                .get(ctc.logits_slot)
                .context("compact CTC output slot is missing during pool refresh")?;
            ctc.bind_group = build_compact_ctc_bind_group(
                &self.ctx.device,
                &ctc.layout,
                logits,
                &ctc.output,
                &ctc.params,
            );
        }
        *built_generation = new_generation;
        Ok(true)
    }

    pub(crate) fn estimate_resident_bytes(graph: &PreparedGraph) -> Result<u64> {
        let plan = ResidentMemoryPlan::from_graph(graph)?;
        Ok(plan.slot_sizes().into_iter().sum())
    }

    pub(crate) fn shared_resources(&self) -> CompiledShared {
        let state = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        let mut constant_buffers = HashMap::with_capacity(self.constant_names.len());
        for name in &self.constant_names {
            if let Some(&slot) = self.tensor_slots.get(name)
                && let Some(buf) = state.slot_buffers.get(slot)
            {
                constant_buffers.insert(name.clone(), Arc::clone(buf));
            }
        }
        CompiledShared {
            ctx: self.ctx.clone(),
            constant_buffers,
            pipeline_cache: self.pipeline_cache.clone(),
            bgl_cache: self.bgl_cache.clone(),
            activation_pool: self.activation_pool.clone(),
        }
    }

    pub(crate) fn build_with_shared(
        graph: &PreparedGraph,
        shared: &CompiledShared,
    ) -> Result<Self> {
        Self::build_from_context(
            graph,
            shared.ctx.clone(),
            std::time::Instant::now(),
            Some(shared),
            shared.activation_pool.clone(),
        )
    }

    pub(crate) fn build_related(&self, graph: &PreparedGraph) -> Result<Self> {
        let shared = self.shared_resources();
        Self::build_with_shared(graph, &shared)
    }

    #[cfg(test)]
    pub(crate) async fn build_isolated(graph: &PreparedGraph) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let ctx = crate::vision::InferenceJob::new(crate::vision::Policy::Auto)?.gpu()?;
        Self::build_from_context(graph, ctx, t0, None, None)
    }

    fn build_from_context(
        graph: &PreparedGraph,
        ctx: GpuContext,
        t0: std::time::Instant,
        shared_constants: Option<&CompiledShared>,
        activation_pool: Option<Arc<SharedActivationPool>>,
    ) -> Result<Self> {
        #[cfg(not(feature = "debug-logging"))]
        let _ = t0;
        let plan = ResidentMemoryPlan::from_graph(graph)?;
        #[cfg(feature = "debug-logging")]
        plan.print(false);
        let activation_slot_count = plan.activation_slot_count();
        let slot_sizes = plan.slot_sizes();
        let constant_names_by_slot = plan
            .initializer_entries()
            .filter_map(|entry| entry.reuse_slot.map(|slot| (slot, entry.name.clone())))
            .collect::<HashMap<_, _>>();
        let constant_names: Vec<String> = plan
            .initializer_entries()
            .map(|entry| entry.name.clone())
            .collect();
        let mut shared_constant_names = HashSet::new();
        let mut owned_slot_bytes = 0u64;
        let mut built_generation = 0u64;
        let oom_scope = ctx
            .device
            .push_error_scope(crate::vision::wgpu::ErrorFilter::OutOfMemory);
        let mut slot_buffers = Vec::with_capacity(slot_sizes.len());
        {
            let mut pool_guard = match &activation_pool {
                Some(pool) => Some(
                    pool.state
                        .lock()
                        .map_err(|_| anyhow::anyhow!("SharedActivationPool mutex poisoned"))?,
                ),
                None => None,
            };
            for (slot, byte_size) in slot_sizes.iter().enumerate() {
                if slot < activation_slot_count {
                    if let Some(pool_state) = pool_guard.as_deref_mut() {
                        if let Some(existing) = pool_state.slots.get(slot)
                            && existing.size() >= *byte_size
                        {
                            slot_buffers.push(Arc::clone(existing));
                            continue;
                        }
                        owned_slot_bytes = owned_slot_bytes.saturating_add(*byte_size);
                        let buf = Arc::new(ctx.device.create_buffer(
                            &crate::vision::wgpu::BufferDescriptor {
                                label: Some(&format!("shared activation slot {slot}")),
                                size: *byte_size,
                                usage: crate::vision::wgpu::BufferUsages::STORAGE
                                    | crate::vision::wgpu::BufferUsages::COPY_SRC
                                    | crate::vision::wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            },
                        ));
                        if slot < pool_state.slots.len() {
                            pool_state.slots[slot] = Arc::clone(&buf);
                        } else {
                            debug_assert_eq!(slot, pool_state.slots.len());
                            pool_state.slots.push(Arc::clone(&buf));
                        }
                        pool_state.generation += 1;
                        slot_buffers.push(buf);
                        continue;
                    }
                } else if let (Some(name), Some(shared)) =
                    (constant_names_by_slot.get(&slot), shared_constants)
                    && let Some(parent_buffer) = shared.constant_buffers.get(name)
                    && parent_buffer.size() >= *byte_size
                {
                    slot_buffers.push(Arc::clone(parent_buffer));
                    shared_constant_names.insert(name.clone());
                    continue;
                }
                owned_slot_bytes = owned_slot_bytes.saturating_add(*byte_size);
                let buf = Arc::new(ctx.device.create_buffer(
                    &crate::vision::wgpu::BufferDescriptor {
                        label: Some(&format!("resident slot {slot}")),
                        size: *byte_size,
                        usage: crate::vision::wgpu::BufferUsages::STORAGE
                            | crate::vision::wgpu::BufferUsages::COPY_SRC
                            | crate::vision::wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                ));
                slot_buffers.push(buf);
            }
            if let Some(pool_state) = pool_guard.as_deref() {
                built_generation = pool_state.generation;
            }
        }
        let dummy_bias_buffer = Arc::new(ctx.device.create_buffer(
            &crate::vision::wgpu::BufferDescriptor {
                label: Some(DUMMY_BIAS),
                size: 4,
                usage: crate::vision::wgpu::BufferUsages::STORAGE
                    | crate::vision::wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        ));
        check_oom_scope(
            oom_scope,
            &format!(
                "wgpu out of memory allocating {:.1} MiB of resident graph buffers",
                owned_slot_bytes as f64 / (1024.0 * 1024.0)
            ),
        )?;
        let mut tensor_slots = HashMap::new();
        for entry in plan.entries() {
            let slot = entry.reuse_slot.with_context(|| {
                format!("compiled: resident entry `{}` has no slot", entry.name)
            })?;
            tensor_slots.insert(entry.name.clone(), slot);
        }
        const STAGING_FLUSH_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;
        ctx.write_buffer_tracked(&dummy_bias_buffer, 0, &[0u8; 4]);
        #[cfg(feature = "debug-logging")]
        eprintln!(
            "  compiled.build: {} resident slots ready at {:.0}ms",
            slot_buffers.len(),
            t0.elapsed().as_millis()
        );

        #[cfg(feature = "debug-logging")]
        let mut uploaded_mb = 0.0f64;
        for (name, tensor) in &graph.constants {
            if tensor.data.is_empty() {
                continue;
            }
            let slot = *tensor_slots.get(name).with_context(|| {
                format!("compiled: missing resident slot for constant `{name}`")
            })?;
            if shared_constant_names.contains(name) {
                continue;
            }
            let buf = slot_buffers
                .get(slot)
                .with_context(|| format!("compiled: missing resident slot buffer {slot}"))?;
            let bytes: &[u8] = bytemuck::cast_slice(&tensor.data);
            ctx.write_buffer_tracked(buf, 0, bytes);
            if ctx.unflushed_staging_bytes() >= STAGING_FLUSH_THRESHOLD_BYTES {
                ctx.flush_staging()?;
            }
            #[cfg(feature = "debug-logging")]
            {
                uploaded_mb += bytes.len() as f64 / (1024.0 * 1024.0);
            }
        }
        for (name, (_shape, data)) in &graph.constants_f16 {
            if data.is_empty() {
                continue;
            }
            let slot = *tensor_slots.get(name).with_context(|| {
                format!("compiled: missing resident slot for F16 constant `{name}`")
            })?;
            if shared_constant_names.contains(name) {
                continue;
            }
            let buf = slot_buffers
                .get(slot)
                .with_context(|| format!("compiled: missing resident slot buffer {slot}"))?;
            let even_len = data.len() & !1;
            if even_len > 0 {
                let bytes: &[u8] = bytemuck::cast_slice(&data[..even_len]);
                ctx.write_buffer_tracked(buf, 0, bytes);
                #[cfg(feature = "debug-logging")]
                {
                    uploaded_mb += bytes.len() as f64 / (1024.0 * 1024.0);
                }
            }
            if data.len() & 1 != 0 {
                let tail = [data[even_len], 0u16];
                let bytes: &[u8] = bytemuck::cast_slice(&tail);
                ctx.write_buffer_tracked(buf, (even_len * 2) as u64, bytes);
                #[cfg(feature = "debug-logging")]
                {
                    uploaded_mb += bytes.len() as f64 / (1024.0 * 1024.0);
                }
            }
            if ctx.unflushed_staging_bytes() >= STAGING_FLUSH_THRESHOLD_BYTES {
                ctx.flush_staging()?;
            }
        }
        for (name, quant) in &graph.constants_quant {
            let words = quant.words();
            if words.is_empty() {
                continue;
            }
            let slot = *tensor_slots.get(name).with_context(|| {
                format!("compiled: missing resident slot for quantized constant `{name}`")
            })?;
            if shared_constant_names.contains(name) {
                continue;
            }
            let buf = slot_buffers
                .get(slot)
                .with_context(|| format!("compiled: missing resident slot buffer {slot}"))?;
            let bytes: &[u8] = bytemuck::cast_slice(words);
            ctx.write_buffer_tracked(buf, 0, bytes);
            if ctx.unflushed_staging_bytes() >= STAGING_FLUSH_THRESHOLD_BYTES {
                ctx.flush_staging()?;
            }
            #[cfg(feature = "debug-logging")]
            {
                uploaded_mb += bytes.len() as f64 / (1024.0 * 1024.0);
            }
        }
        if ctx.unflushed_staging_bytes() > 0 {
            ctx.flush_staging()?;
        }
        #[cfg(feature = "debug-logging")]
        eprintln!(
            "  compiled.build: uploaded {uploaded_mb:.1}MB constants at {:.0}ms",
            t0.elapsed().as_millis()
        );

        let aliases = crate::vision::runtime::memory_plan::build_alias_map(&graph.planned_ops);
        let is_f16 = |name: &str| {
            graph
                .constants_f16
                .contains_key(&resolve_alias(name, &aliases))
        };
        let quant_mode_for = |name: &str| {
            graph
                .constants_quant
                .get(&resolve_alias(name, &aliases))
                .map(QuantizedWeightData::mode)
        };

        let (silu_overrides, fused_mul_ops) = detect_silu_pairs(&graph.planned_ops);
        #[cfg(feature = "debug-logging")]
        eprintln!(
            "  compiled.build: SiLU fused {} sigmoid+mul pairs",
            silu_overrides.len()
        );

        let mut pipeline_cache = shared_constants
            .map(|parent| parent.pipeline_cache.clone())
            .unwrap_or_default();
        let mut bgl_cache = shared_constants
            .map(|parent| parent.bgl_cache.clone())
            .unwrap_or_default();

        if shared_constants.is_none() {
            precompile_pipelines(
                graph,
                &ctx,
                &is_f16,
                &quant_mode_for,
                &fused_mul_ops,
                &silu_overrides,
                &mut pipeline_cache,
                &mut bgl_cache,
            )?;
            #[cfg(feature = "debug-logging")]
            eprintln!(
                "  compiled.build: precompiled {} unique pipeline(s) in parallel at {:.0}ms",
                pipeline_cache.len(),
                t0.elapsed().as_millis()
            );
        }

        let mut steps: Vec<CompiledStep> = Vec::new();
        let dump_conv_shapes = std::env::var_os("LEGE_CONV_SHAPES").is_some();

        for (op_idx, op) in graph.planned_ops.iter().enumerate() {
            if fused_mul_ops.contains(&op_idx) {
                continue;
            }
            let mut step_specs = op_steps_with_f16(op, DUMMY_BIAS, &is_f16)?;
            upgrade_gemm_steps(
                &mut step_specs,
                ctx.supports_coop_gemm,
                &is_f16,
                &quant_mode_for,
            );

            if let Some(mul_out) = silu_overrides.get(&op_idx) {
                for spec in &mut step_specs {
                    spec.wgsl = silu_shader(spec.wgsl);
                    spec.output_buf_name = mul_out.clone();
                }
            }

            for spec in step_specs {
                if spec.dispatch.iter().any(|&d| d > 65535) {
                    bail!(
                        "compiled: op {} ({}) dispatch {:?} exceeds the 65535 per-dimension workgroup limit",
                        op_idx,
                        op.name,
                        spec.dispatch
                    );
                }
                let op_kind = step_profile_kind(&op.kind, spec.wgsl);
                if dump_conv_shapes && matches!(op.kind, PlannedOpKind::Conv2d(_)) {
                    eprintln!(
                        "  conv-shape op={} name={} shader={} input={:?} weight={:?} output={:?} dispatch={:?}",
                        op_idx,
                        op.name,
                        op_kind,
                        op.input_shapes.first(),
                        op.input_shapes.get(1),
                        op.output_shapes.first(),
                        spec.dispatch,
                    );
                }
                let wgsl_key = spec.wgsl;
                let (pipeline, bgl) = if let (Some(p), Some(b)) =
                    (pipeline_cache.get(&wgsl_key), bgl_cache.get(&wgsl_key))
                {
                    (p.clone(), b.clone())
                } else {
                    let (pipeline, bgl) =
                        build_pipeline_for_shader(&ctx.device, wgsl_key, spec.n_read_inputs);
                    pipeline_cache.insert(wgsl_key, pipeline.clone());
                    bgl_cache.insert(wgsl_key, bgl.clone());
                    (pipeline, bgl)
                };

                let oom_scope = ctx
                    .device
                    .push_error_scope(crate::vision::wgpu::ErrorFilter::OutOfMemory);
                let params_buf = Arc::new(ctx.device.create_buffer_init(
                    &crate::vision::wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: &spec.params,
                        usage: crate::vision::wgpu::BufferUsages::STORAGE,
                    },
                ));
                check_oom_scope(
                    oom_scope,
                    &format!(
                        "wgpu out of memory allocating step params for op {}",
                        op.name
                    ),
                )?;

                let out_canonical = resolve_alias(&spec.output_buf_name, &aliases);
                let out_slot = *tensor_slots.get(&out_canonical).with_context(|| {
                    format!(
                        "compiled: missing resident slot for output `{out_canonical}` (op {})",
                        op.name
                    )
                })?;
                ensure_inputs_avoid_output_slot(
                    &spec.input_buf_names,
                    &aliases,
                    &tensor_slots,
                    (out_slot, &out_canonical),
                    op_idx,
                    &op.name,
                )?;
                let bind_group = build_step_bind_group(
                    &ctx.device,
                    &bgl,
                    &spec.input_buf_names,
                    &spec.output_buf_name,
                    &params_buf,
                    &op.name,
                    &aliases,
                    &tensor_slots,
                    &slot_buffers,
                    &dummy_bias_buffer,
                )?;

                steps.push(CompiledStep {
                    #[cfg(feature = "layout-detection")]
                    op_kind,
                    op_name: op.name.clone(),
                    pipeline,
                    bgl,
                    input_buf_names: spec.input_buf_names,
                    output_buf_name: spec.output_buf_name,
                    params_buf,
                    bind_group,
                    dispatch: spec.dispatch,
                });
            }
        }

        #[cfg(feature = "debug-logging")]
        eprintln!(
            "  compiled.build: {} steps, {} pipelines, build total={:.0}ms",
            steps.len(),
            pipeline_cache.len(),
            t0.elapsed().as_millis()
        );

        let mut input_names = Vec::with_capacity(graph.inputs.len());
        let mut input_shapes = Vec::with_capacity(graph.inputs.len());
        let mut input_elements_list = Vec::with_capacity(graph.inputs.len());
        let mut input_slots = Vec::with_capacity(graph.inputs.len());
        for name in &graph.inputs {
            let shape_u = shape_i64_to_usize(
                graph
                    .known_shapes
                    .get(name)
                    .with_context(|| format!("missing shape for input `{name}`"))?,
            )?;
            let elems = shape_u.iter().try_fold(1usize, |elements, &dim| {
                elements.checked_mul(dim).with_context(|| {
                    format!("compiled input `{name}` element count overflows usize")
                })
            })?;
            let input_canonical = resolve_alias(name, &aliases);
            let slot = tensor_slots.get(&input_canonical).copied();
            if slot.is_none()
                && !graph
                    .host_gathers
                    .iter()
                    .any(|hg| hg.index_input_name == *name)
            {
                bail!("compiled: missing resident slot for input `{name}`");
            }
            input_names.push(name.clone());
            input_shapes.push(shape_u);
            input_elements_list.push(elems);
            input_slots.push(slot);
        }

        let mut host_gathers = Vec::with_capacity(graph.host_gathers.len());
        for hg in &graph.host_gathers {
            let index_input_idx = input_names
                .iter()
                .position(|n| n == &hg.index_input_name)
                .with_context(|| {
                    format!(
                        "compiled: host gather index input `{}` missing from graph inputs",
                        hg.index_input_name
                    )
                })?;
            let out_canonical = resolve_alias(&hg.output_buf_name, &aliases);
            let output_slot = *tensor_slots.get(&out_canonical).with_context(|| {
                format!(
                    "compiled: missing resident slot for host gather output `{}`",
                    hg.output_buf_name
                )
            })?;
            let expected_output_elems = input_elements_list[index_input_idx]
                .checked_mul(hg.hidden_dim)
                .context("compiled host gather output element count overflow")?;
            host_gathers.push(CompiledHostGather {
                index_input_idx,
                output_slot,
                expected_output_elems,
                table: hg.table.clone(),
            });
        }

        let input_name = input_names.first().context("model has no inputs")?.clone();

        let mut output_names = Vec::new();
        let mut output_buf_names = Vec::new();
        let mut output_readback_bufs = Vec::new();
        let mut output_shapes = Vec::new();
        let mut output_bytes = Vec::new();
        for name in &graph.outputs {
            let shape = graph
                .known_shapes
                .get(name)
                .with_context(|| format!("missing shape for output `{name}`"))?;
            let shape_u = shape_i64_to_usize(shape)?;
            let elements = shape_u.iter().try_fold(1usize, |elements, &dim| {
                elements.checked_mul(dim).with_context(|| {
                    format!("compiled output `{name}` element count overflows usize")
                })
            })?;
            let bytes = elements
                .checked_mul(std::mem::size_of::<f32>())
                .with_context(|| format!("compiled output `{name}` byte size overflows usize"))?;
            let oom_scope = ctx
                .device
                .push_error_scope(crate::vision::wgpu::ErrorFilter::OutOfMemory);
            let rb = Arc::new(
                ctx.device
                    .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                        label: Some(&format!("readback_{name}")),
                        size: bytes as u64,
                        usage: crate::vision::wgpu::BufferUsages::MAP_READ
                            | crate::vision::wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
            );
            check_oom_scope(
                oom_scope,
                &format!(
                    "wgpu out of memory allocating {:.1} MiB readback buffer `{name}`",
                    bytes as f64 / (1024.0 * 1024.0)
                ),
            )?;
            let canonical = resolve_alias(name, &aliases);
            output_names.push(name.clone());
            output_buf_names.push(canonical);
            output_readback_bufs.push(rb);
            output_shapes.push(shape_u);
            output_bytes.push(bytes);
        }

        let compact_ctc = compact_ctc_buffers(
            &ctx,
            &output_shapes,
            &output_buf_names,
            &tensor_slots,
            &slot_buffers,
            &bgl_cache,
        )?;

        let flight_lock = activation_pool
            .as_ref()
            .map(|pool| Arc::clone(&pool.flight_lock))
            .unwrap_or_else(|| Arc::new(std::sync::Mutex::new(())));

        Ok(Self {
            ctx,
            tensor_slots,
            activation_slot_count,
            constant_names,
            resident_bytes: owned_slot_bytes,
            dummy_bias_buffer,
            aliases,
            input_name,
            input_names,
            input_shapes,
            input_elements_list,
            input_slots,
            host_gathers,
            output_names,
            output_buf_names,
            output_readback_bufs,
            output_shapes,
            output_bytes,
            pipeline_cache,
            bgl_cache,
            activation_pool,
            flight_lock,
            exec: std::sync::Mutex::new(CompiledGraphExecState {
                slot_buffers,
                steps,
                compact_ctc,
                built_generation,
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn step_count(&self) -> usize {
        self.exec
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steps
            .len()
    }

    // Single-flight: resident and readback buffers are reused, so no new run until await_result completes.
    pub(crate) fn submit(&self, input: &reference::Tensor) -> Result<SubmittedRun<'_>> {
        let mut map = HashMap::with_capacity(1);
        map.insert(self.input_name.clone(), input.clone());
        self.submit_named(&map)
    }

    pub(crate) fn submit_named(
        &self,
        inputs: &HashMap<String, reference::Tensor>,
    ) -> Result<SubmittedRun<'_>> {
        let flight_guard = self
            .flight_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph flight mutex poisoned"))?;
        self.refresh_pool_bindings()?;
        let state = self
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph exec mutex poisoned"))?;
        #[cfg(feature = "debug-logging")]
        let submit_elapsed = self.submit_steps_named_locked(&state, inputs)?;
        #[cfg(not(feature = "debug-logging"))]
        self.submit_steps_named_locked(&state, inputs)?;
        #[cfg(feature = "debug-logging")]
        let t0 = std::time::Instant::now();
        let mut encoder = self.ctx.device.create_command_encoder(
            &crate::vision::wgpu::CommandEncoderDescriptor {
                label: Some("compiled_readback"),
            },
        );
        for (i, canonical) in self.output_buf_names.iter().enumerate() {
            let out_slot = *self.tensor_slots.get(canonical).with_context(|| {
                format!("compiled run: missing resident slot for output `{canonical}`")
            })?;
            let out_buf = state.slot_buffers.get(out_slot).with_context(|| {
                format!("compiled run: missing resident slot buffer {out_slot}")
            })?;
            encoder.copy_buffer_to_buffer(
                out_buf,
                0,
                &self.output_readback_bufs[i],
                0,
                self.output_bytes[i] as u64,
            );
        }
        let submission = self.ctx.queue.submit(Some(encoder.finish()));
        self.ctx.reset_unflushed_staging();

        Ok(SubmittedRun {
            graph: self,
            #[cfg(feature = "debug-logging")]
            submit_elapsed: submit_elapsed + t0.elapsed(),
            submission,
            _flight_guard: flight_guard,
        })
    }

    fn submit_steps_named_locked(
        &self,
        state: &CompiledGraphExecState,
        inputs: &HashMap<String, reference::Tensor>,
    ) -> Result<Duration> {
        let t0 = std::time::Instant::now();
        for (idx, name) in self.input_names.iter().enumerate() {
            let input = inputs
                .get(name)
                .with_context(|| format!("missing runtime GPU input `{name}`"))?;
            if input.shape != self.input_shapes[idx] {
                bail!(
                    "compiled input `{name}` shape mismatch: expected {:?}, got {:?}",
                    self.input_shapes[idx],
                    input.shape
                );
            }
            if input.data.len() != self.input_elements_list[idx] {
                bail!(
                    "compiled input `{name}` data length mismatch: expected {}, got {}",
                    self.input_elements_list[idx],
                    input.data.len()
                );
            }
            if let Some(input_slot) = self.input_slots[idx] {
                let input_buf = state.slot_buffers.get(input_slot).with_context(|| {
                    format!("compiled: missing resident slot buffer {input_slot}")
                })?;
                self.ctx
                    .write_buffer_tracked(input_buf, 0, bytemuck::cast_slice(&input.data));
            }
        }

        for hg in &self.host_gathers {
            let idx_name = &self.input_names[hg.index_input_idx];
            let idx_tensor = inputs
                .get(idx_name)
                .with_context(|| format!("missing runtime host-gather input `{idx_name}`"))?;
            let gathered = hg.table.gather_rows(&idx_tensor.data);
            if gathered.len() != hg.expected_output_elems {
                bail!(
                    "compiled host gather output length mismatch: expected {}, got {}",
                    hg.expected_output_elems,
                    gathered.len()
                );
            }
            let out_buf = state.slot_buffers.get(hg.output_slot).with_context(|| {
                format!(
                    "compiled: missing resident slot buffer {} for host gather",
                    hg.output_slot
                )
            })?;
            self.ctx
                .write_buffer_tracked(out_buf, 0, bytemuck::cast_slice(&gathered));
        }

        let chunk_size = compiled_chunk_size(self.ctx.is_cpu_adapter, state.steps.len());
        for chunk in state.steps.chunks(chunk_size) {
            let mut encoder = self.ctx.device.create_command_encoder(
                &crate::vision::wgpu::CommandEncoderDescriptor {
                    label: Some("compiled_run_chunk"),
                },
            );
            for step in chunk {
                let mut pass =
                    encoder.begin_compute_pass(&crate::vision::wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch[0], step.dispatch[1], step.dispatch[2]);
            }
            let submission = self.ctx.queue.submit(Some(encoder.finish()));
            self.ctx.reset_unflushed_staging();
            if self.ctx.is_cpu_adapter {
                self.ctx.wait_for_submission(submission)?;
            }
        }
        Ok(t0.elapsed())
    }

    pub(crate) async fn run_ctc_top2(&self, input: &reference::Tensor) -> Result<CompactCtcOutput> {
        let _flight_guard = self
            .flight_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph flight mutex poisoned"))?;
        self.refresh_pool_bindings()?;
        let state = self
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph exec mutex poisoned"))?;
        let compact = state
            .compact_ctc
            .as_ref()
            .context("graph output is not a single [batch,timesteps,classes] CTC tensor")?;
        let mut map = HashMap::with_capacity(1);
        map.insert(self.input_name.clone(), input.clone());
        self.submit_steps_named_locked(&state, &map)?;
        let pipeline = self
            .pipeline_cache
            .get(CTC_TOP2_WGSL)
            .context("compact CTC pipeline is missing")?;
        let mut encoder = self.ctx.device.create_command_encoder(
            &crate::vision::wgpu::CommandEncoderDescriptor {
                label: Some("compiled_ctc_top2"),
            },
        );
        {
            let mut pass =
                encoder.begin_compute_pass(&crate::vision::wgpu::ComputePassDescriptor {
                    label: Some("compiled_ctc_top2"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &compact.bind_group, &[]);
            pass.dispatch_workgroups(compact.rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &compact.output,
            0,
            &compact.readback,
            0,
            compact.bytes as u64,
        );
        let submission = self.ctx.queue.submit(Some(encoder.finish()));
        self.ctx.reset_unflushed_staging();
        let slice = compact.readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(crate::vision::wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.ctx.wait_for_submission(submission)?;
        receiver
            .recv()
            .context("compact CTC readback callback was not called")?
            .context("failed to map compact CTC readback")?;
        let mapped = slice
            .get_mapped_range()
            .context("failed to access compact CTC readback")?;
        if mapped.len() != compact.bytes {
            bail!(
                "compact CTC readback size mismatch: got {} expected {}",
                mapped.len(),
                compact.bytes
            );
        }
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let rows = words
            .chunks_exact(4)
            .map(|row| CompactTop2 {
                class_index: row[0] as usize,
                best: f32::from_bits(row[1]),
                second: f32::from_bits(row[2]),
            })
            .collect();
        drop(mapped);
        compact.readback.unmap();
        Ok(CompactCtcOutput {
            batch: compact.batch,
            timesteps: compact.timesteps,
            classes: compact.classes,
            rows,
        })
    }

    pub(crate) async fn await_result(
        &self,
        submitted: SubmittedRun<'_>,
    ) -> Result<HashMap<String, reference::Tensor>> {
        if !std::ptr::eq(self, submitted.graph) {
            bail!("submitted run belongs to a different CompiledGraph");
        }
        #[cfg(feature = "debug-logging")]
        let t0 = std::time::Instant::now();
        let mut result = HashMap::new();
        let mut receivers = Vec::with_capacity(self.output_readback_bufs.len());
        for (i, name) in self.output_names.iter().enumerate() {
            let slice = self.output_readback_bufs[i].slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(crate::vision::wgpu::MapMode::Read, move |r| {
                let _ = sender.send(r);
            });
            receivers.push((i, name, receiver));
        }

        self.ctx.wait_for_submission(submitted.submission.clone())?;

        for (i, name, receiver) in receivers {
            receiver
                .recv()
                .context("readback callback was not called")?
                .context("failed to map readback buffer")?;
            let slice = self.output_readback_bufs[i].slice(..);
            let mapped = slice
                .get_mapped_range()
                .context("failed to access mapped output buffer")?;
            if mapped.len() != self.output_bytes[i] {
                bail!(
                    "readback size mismatch for `{name}`: got {} expected {}",
                    mapped.len(),
                    self.output_bytes[i]
                );
            }
            let data: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            self.output_readback_bufs[i].unmap();
            result.insert(
                name.clone(),
                reference::Tensor::new(self.output_shapes[i].clone(), data)?,
            );
        }

        #[cfg(feature = "debug-logging")]
        {
            let readback_elapsed = t0.elapsed();
            eprintln!(
                "  compiled.run: encode+submit={:.1}ms readback={:.1}ms total={:.1}ms",
                submitted.submit_elapsed.as_secs_f64() * 1000.0,
                readback_elapsed.as_secs_f64() * 1000.0,
                (submitted.submit_elapsed + readback_elapsed).as_secs_f64() * 1000.0,
            );
        }

        Ok(result)
    }

    pub(crate) async fn run(
        &self,
        input: &reference::Tensor,
    ) -> Result<HashMap<String, reference::Tensor>> {
        let submitted = self.submit(input)?;
        self.await_result(submitted).await
    }

    pub(crate) async fn run_named(
        &self,
        inputs: &HashMap<String, reference::Tensor>,
    ) -> Result<HashMap<String, reference::Tensor>> {
        let submitted = self.submit_named(inputs)?;
        self.await_result(submitted).await
    }

    #[cfg(feature = "layout-detection")]
    pub(crate) async fn profile(&self, input: &reference::Tensor) -> Result<Vec<StepProfile>> {
        if !self.ctx.supports_timestamps {
            bail!("selected WGPU adapter does not support timestamp queries");
        }
        let _flight_guard = self
            .flight_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph flight mutex poisoned"))?;
        self.refresh_pool_bindings()?;
        let state = self
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph exec mutex poisoned"))?;
        let query_count = (state.steps.len() * 2) as u32;
        let query_bytes = query_count as usize * std::mem::size_of::<u64>();

        let input_canonical = resolve_alias(&self.input_name, &self.aliases);
        let input_slot = *self
            .tensor_slots
            .get(&input_canonical)
            .context("compiled profile: missing resident slot for input buffer")?;
        let input_buf = state.slot_buffers.get(input_slot).with_context(|| {
            format!("compiled profile: missing resident slot buffer {input_slot}")
        })?;
        self.ctx
            .queue
            .write_buffer(input_buf, 0, bytemuck::cast_slice(&input.data));

        let query_set =
            self.ctx
                .device
                .create_query_set(&crate::vision::wgpu::QuerySetDescriptor {
                    label: Some("compiled_step_timestamps"),
                    ty: crate::vision::wgpu::QueryType::Timestamp,
                    count: query_count,
                });
        let resolve_buffer =
            self.ctx
                .device
                .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                    label: Some("compiled_step_timestamp_resolve"),
                    size: query_bytes as u64,
                    usage: crate::vision::wgpu::BufferUsages::QUERY_RESOLVE
                        | crate::vision::wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
        let readback_buffer =
            self.ctx
                .device
                .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                    label: Some("compiled_step_timestamp_readback"),
                    size: query_bytes as u64,
                    usage: crate::vision::wgpu::BufferUsages::MAP_READ
                        | crate::vision::wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

        let mut encoder = self.ctx.device.create_command_encoder(
            &crate::vision::wgpu::CommandEncoderDescriptor {
                label: Some("compiled_profile"),
            },
        );
        for (index, step) in state.steps.iter().enumerate() {
            let begin = (index * 2) as u32;
            let end = begin + 1;
            let mut pass =
                encoder.begin_compute_pass(&crate::vision::wgpu::ComputePassDescriptor {
                    label: Some("compiled_profile_step"),
                    timestamp_writes: Some(crate::vision::wgpu::ComputePassTimestampWrites {
                        query_set: &query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: Some(end),
                    }),
                });
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind_group, &[]);
            pass.dispatch_workgroups(step.dispatch[0], step.dispatch[1], step.dispatch[2]);
        }
        encoder.resolve_query_set(&query_set, 0..query_count, &resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, query_bytes as u64);
        let submission = self.ctx.queue.submit(Some(encoder.finish()));

        let raw = map_readback(&self.ctx, &readback_buffer, query_bytes, submission).await?;
        let ticks: Vec<u64> = bytemuck::cast_slice(&raw).to_vec();
        let period_ns = self.ctx.queue.get_timestamp_period() as f64;
        let mut profiles = Vec::with_capacity(state.steps.len());
        for (index, step) in state.steps.iter().enumerate() {
            let start = ticks[index * 2];
            let end = ticks[index * 2 + 1];
            let gpu_ms = end.saturating_sub(start) as f64 * period_ns / 1_000_000.0;
            profiles.push(StepProfile {
                op_kind: step.op_kind.clone(),
                gpu_ms,
            });
        }
        Ok(profiles)
    }

    #[cfg(feature = "layout-detection")]
    pub(crate) async fn profile_report(&self, input: &reference::Tensor) -> Result<String> {
        if !self.ctx.supports_timestamps {
            bail!("selected WGPU adapter does not support timestamp queries");
        }
        let wall0 = std::time::Instant::now();
        let profiles = self.profile(input).await?;
        let wall_ms = wall0.elapsed().as_secs_f64() * 1000.0;

        let _flight_guard = self
            .flight_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph flight mutex poisoned"))?;
        self.refresh_pool_bindings()?;
        let state = self
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("CompiledGraph exec mutex poisoned"))?;
        let step_count = state.steps.len();
        let query_count = (step_count * 2) as u32;
        let query_bytes = query_count as usize * std::mem::size_of::<u64>();
        let input_canonical = resolve_alias(&self.input_name, &self.aliases);
        let input_slot = *self
            .tensor_slots
            .get(&input_canonical)
            .context("profile_report: missing resident slot for input buffer")?;
        let input_buf = state
            .slot_buffers
            .get(input_slot)
            .context("profile_report: missing resident input buffer")?;
        self.ctx
            .queue
            .write_buffer(input_buf, 0, bytemuck::cast_slice(&input.data));

        let query_set =
            self.ctx
                .device
                .create_query_set(&crate::vision::wgpu::QuerySetDescriptor {
                    label: Some("profile_report_ts"),
                    ty: crate::vision::wgpu::QueryType::Timestamp,
                    count: query_count,
                });
        let resolve_buffer =
            self.ctx
                .device
                .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                    label: Some("profile_report_resolve"),
                    size: query_bytes as u64,
                    usage: crate::vision::wgpu::BufferUsages::QUERY_RESOLVE
                        | crate::vision::wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
        let readback_buffer =
            self.ctx
                .device
                .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                    label: Some("profile_report_readback"),
                    size: query_bytes as u64,
                    usage: crate::vision::wgpu::BufferUsages::MAP_READ
                        | crate::vision::wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
        let mut encoder = self.ctx.device.create_command_encoder(
            &crate::vision::wgpu::CommandEncoderDescriptor {
                label: Some("profile_report"),
            },
        );
        for (index, step) in state.steps.iter().enumerate() {
            let begin = (index * 2) as u32;
            let mut pass =
                encoder.begin_compute_pass(&crate::vision::wgpu::ComputePassDescriptor {
                    label: Some("profile_report_step"),
                    timestamp_writes: Some(crate::vision::wgpu::ComputePassTimestampWrites {
                        query_set: &query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: Some(begin + 1),
                    }),
                });
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind_group, &[]);
            pass.dispatch_workgroups(step.dispatch[0], step.dispatch[1], step.dispatch[2]);
        }
        encoder.resolve_query_set(&query_set, 0..query_count, &resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, query_bytes as u64);
        let submission = self.ctx.queue.submit(Some(encoder.finish()));
        drop(state);
        let raw = map_readback(&self.ctx, &readback_buffer, query_bytes, submission).await?;
        let ticks: Vec<u64> = bytemuck::cast_slice(&raw).to_vec();
        let period_ns = self.ctx.queue.get_timestamp_period() as f64;
        let to_ms = |ticks: u64| ticks as f64 * period_ns / 1_000_000.0;

        let busy_ms: f64 = profiles.iter().map(|p| p.gpu_ms).sum();
        let first_begin = ticks.iter().step_by(2).copied().min().unwrap_or(0);
        let last_end = ticks
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .max()
            .unwrap_or(first_begin);
        let span_ms = to_ms(last_end.saturating_sub(first_begin));
        let gap_ms = (span_ms - busy_ms).max(0.0);

        let mut by_kind: HashMap<String, (f64, usize)> = HashMap::new();
        for p in &profiles {
            let e = by_kind.entry(p.op_kind.clone()).or_insert((0.0, 0));
            e.0 += p.gpu_ms;
            e.1 += 1;
        }
        let mut ranked: Vec<(String, f64, usize)> =
            by_kind.into_iter().map(|(k, (ms, n))| (k, ms, n)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut out = String::new();
        out.push_str("\n=== LEGE_INFERENCE_PROFILE (one-shot) ===\n");
        out.push_str(&format!(
            "  steps={}  GPU busy(kernels)={:.1}ms  GPU span={:.1}ms  GPU idle gaps={:.1}ms  profile wall={:.1}ms\n",
            step_count,
            busy_ms,
            span_ms,
            gap_ms,
            wall_ms,
        ));
        let gap_pct = if span_ms > 0.0 {
            gap_ms / span_ms * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "  interpretation: {:.0}% of GPU-timeline span is inter-dispatch idle (barrier/sync). High => submission/barrier bound, not kernels.\n",
            gap_pct,
        ));
        out.push_str("  top ops by GPU busy time:\n");
        for (kind, ms, n) in ranked.into_iter().take(10) {
            out.push_str(&format!(
                "    {:<28} {:>7.1}ms  ({} dispatches)\n",
                kind, ms, n
            ));
        }
        out.push_str(
            "  compare GPU span above against the `compiled.run: ... readback=` wall time.\n",
        );
        out.push_str("=========================================\n");
        Ok(out)
    }
}

fn detect_silu_pairs(ops: &[PlannedOp]) -> (HashMap<usize, String>, HashSet<usize>) {
    let mut silu_overrides: HashMap<usize, String> = HashMap::new();
    let mut fused_mul_ops: HashSet<usize> = HashSet::new();
    let mut pending_sigs: HashMap<String, (usize, String)> = HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        match &op.kind {
            PlannedOpKind::Unary(UnaryKind::Sigmoid) => {
                pending_sigs.insert(op.outputs[0].clone(), (idx, op.inputs[0].clone()));
            }
            PlannedOpKind::Elementwise(ElementwiseKind::Mul) if op.inputs.len() == 2 => {
                let gated = sigmoid_gated_by_mul(&pending_sigs, &op.inputs[0], &op.inputs[1]);
                if let Some(sig_idx) = gated {
                    silu_overrides.insert(sig_idx, op.outputs[0].clone());
                    fused_mul_ops.insert(idx);
                }
            }
            _ => {}
        }
    }
    (silu_overrides, fused_mul_ops)
}

fn sigmoid_gated_by_mul(
    pending_sigs: &HashMap<String, (usize, String)>,
    a: &str,
    b: &str,
) -> Option<usize> {
    if let Some((sig_idx, x)) = pending_sigs.get(a) {
        return (x.as_str() == b).then_some(*sig_idx);
    }
    let (sig_idx, x) = pending_sigs.get(b)?;
    (x.as_str() == a).then_some(*sig_idx)
}

// Compare shader sources by value: const &str addresses are not stable across reference sites.
fn silu_shader(sigmoid_wgsl: &'static str) -> &'static str {
    use crate::vision::ops::sigmoid::SIGMOID_VEC4_WGSL;
    if sigmoid_wgsl == SIGMOID_VEC4_WGSL {
        SILU_VEC4_WGSL
    } else {
        SILU_WGSL
    }
}

fn precompile_pipelines(
    graph: &PreparedGraph,
    ctx: &GpuContext,
    is_f16: &dyn Fn(&str) -> bool,
    quant_mode_for: &dyn Fn(&str) -> Option<WeightQuantMode>,
    fused_mul_ops: &HashSet<usize>,
    silu_overrides: &HashMap<usize, String>,
    pipeline_cache: &mut HashMap<&'static str, Arc<crate::vision::wgpu::ComputePipeline>>,
    bgl_cache: &mut HashMap<&'static str, Arc<crate::vision::wgpu::BindGroupLayout>>,
) -> Result<()> {
    let mut unique_shaders: HashMap<&'static str, usize> = HashMap::new();
    for (op_idx, op) in graph.planned_ops.iter().enumerate() {
        if fused_mul_ops.contains(&op_idx) {
            continue;
        }
        let mut step_specs = op_steps_with_f16(op, DUMMY_BIAS, is_f16)?;
        upgrade_gemm_steps(
            &mut step_specs,
            ctx.supports_coop_gemm,
            is_f16,
            quant_mode_for,
        );
        if silu_overrides.contains_key(&op_idx) {
            for spec in &mut step_specs {
                spec.wgsl = silu_shader(spec.wgsl);
            }
        }
        for spec in &step_specs {
            unique_shaders
                .entry(spec.wgsl)
                .or_insert(spec.n_read_inputs);
        }
    }
    unique_shaders.insert(CTC_TOP2_WGSL, 1);

    let device: &crate::vision::wgpu::Device = &ctx.device;
    let compiled: Vec<(
        &'static str,
        Arc<crate::vision::wgpu::ComputePipeline>,
        Arc<crate::vision::wgpu::BindGroupLayout>,
    )> = unique_shaders
        .par_iter()
        .map(|(&wgsl, &n_read_inputs)| {
            let (pipeline, bgl) = build_pipeline_for_shader(device, wgsl, n_read_inputs);
            (wgsl, pipeline, bgl)
        })
        .collect();
    for (wgsl, pipeline, bgl) in compiled {
        pipeline_cache.insert(wgsl, pipeline);
        bgl_cache.insert(wgsl, bgl);
    }
    Ok(())
}

fn resident_input_buffer<'a>(
    canonical: &str,
    op_name: &str,
    tensor_slots: &HashMap<String, usize>,
    slot_buffers: &'a [Arc<crate::vision::wgpu::Buffer>],
    dummy_bias_buffer: &'a crate::vision::wgpu::Buffer,
) -> Result<&'a crate::vision::wgpu::Buffer> {
    if canonical == DUMMY_BIAS {
        return Ok(dummy_bias_buffer);
    }
    let slot = *tensor_slots.get(canonical).with_context(|| {
        format!("compiled: missing resident slot for input `{canonical}` (op {op_name})")
    })?;
    let buf = slot_buffers
        .get(slot)
        .with_context(|| format!("compiled: missing resident slot buffer {slot}"))?;
    Ok(buf.as_ref())
}

fn ensure_inputs_avoid_output_slot(
    input_buf_names: &[String],
    aliases: &HashMap<String, String>,
    tensor_slots: &HashMap<String, usize>,
    (out_slot, out_canonical): (usize, &str),
    op_idx: usize,
    op_name: &str,
) -> Result<()> {
    for inp_name in input_buf_names {
        let input_canonical = resolve_alias(inp_name, aliases);
        if input_canonical == DUMMY_BIAS {
            continue;
        }
        let input_slot = *tensor_slots.get(&input_canonical).with_context(|| {
            format!("compiled: missing resident slot for input `{input_canonical}` (op {op_name})")
        })?;
        if input_slot == out_slot {
            bail!(
                "compiled: op {op_idx} ({op_name}) binds resident slot {out_slot} as both input `{input_canonical}` and output `{out_canonical}`"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_step_bind_group(
    device: &crate::vision::wgpu::Device,
    bgl: &crate::vision::wgpu::BindGroupLayout,
    input_buf_names: &[String],
    output_buf_name: &str,
    params_buf: &crate::vision::wgpu::Buffer,
    op_name: &str,
    aliases: &HashMap<String, String>,
    tensor_slots: &HashMap<String, usize>,
    slot_buffers: &[Arc<crate::vision::wgpu::Buffer>],
    dummy_bias_buffer: &crate::vision::wgpu::Buffer,
) -> Result<crate::vision::wgpu::BindGroup> {
    let mut bg_entries: Vec<crate::vision::wgpu::BindGroupEntry> =
        Vec::with_capacity(input_buf_names.len() + 2);
    for (binding, inp_name) in input_buf_names.iter().enumerate() {
        let canonical = resolve_alias(inp_name, aliases);
        let buf = resident_input_buffer(
            &canonical,
            op_name,
            tensor_slots,
            slot_buffers,
            dummy_bias_buffer,
        )?;
        bg_entries.push(crate::vision::wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buf.as_entire_binding(),
        });
    }
    let out_canonical = resolve_alias(output_buf_name, aliases);
    let out_slot = *tensor_slots.get(&out_canonical).with_context(|| {
        format!("compiled: missing resident slot for output `{out_canonical}` (op {op_name})")
    })?;
    let out_buf = slot_buffers
        .get(out_slot)
        .with_context(|| format!("compiled: missing resident slot buffer {out_slot}"))?;
    bg_entries.push(crate::vision::wgpu::BindGroupEntry {
        binding: input_buf_names.len() as u32,
        resource: out_buf.as_entire_binding(),
    });
    bg_entries.push(crate::vision::wgpu::BindGroupEntry {
        binding: (input_buf_names.len() + 1) as u32,
        resource: params_buf.as_entire_binding(),
    });
    Ok(
        device.create_bind_group(&crate::vision::wgpu::BindGroupDescriptor {
            label: None,
            layout: bgl,
            entries: &bg_entries,
        }),
    )
}

fn build_compact_ctc_bind_group(
    device: &crate::vision::wgpu::Device,
    layout: &crate::vision::wgpu::BindGroupLayout,
    logits: &crate::vision::wgpu::Buffer,
    output: &crate::vision::wgpu::Buffer,
    params: &crate::vision::wgpu::Buffer,
) -> crate::vision::wgpu::BindGroup {
    device.create_bind_group(&crate::vision::wgpu::BindGroupDescriptor {
        label: Some("compiled_ctc_top2_bind_group"),
        layout,
        entries: &[
            crate::vision::wgpu::BindGroupEntry {
                binding: 0,
                resource: logits.as_entire_binding(),
            },
            crate::vision::wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            crate::vision::wgpu::BindGroupEntry {
                binding: 2,
                resource: params.as_entire_binding(),
            },
        ],
    })
}

fn compact_ctc_buffers(
    ctx: &GpuContext,
    output_shapes: &[Vec<usize>],
    output_buf_names: &[String],
    tensor_slots: &HashMap<String, usize>,
    slot_buffers: &[Arc<crate::vision::wgpu::Buffer>],
    bgl_cache: &HashMap<&'static str, Arc<crate::vision::wgpu::BindGroupLayout>>,
) -> Result<Option<CompactCtcBuffers>> {
    let [shape] = output_shapes else {
        return Ok(None);
    };
    let [batch, timesteps, classes] = shape.as_slice() else {
        return Ok(None);
    };
    if *batch == 0 || *timesteps == 0 || *classes <= 1 {
        return Ok(None);
    }
    let rows = batch
        .checked_mul(*timesteps)
        .context("compact CTC row count overflow")?;
    let bytes = rows
        .checked_mul(4 * std::mem::size_of::<u32>())
        .context("compact CTC byte size overflow")?;
    let rows_u32 = u32::try_from(rows).context("too many compact CTC rows")?;
    anyhow::ensure!(
        rows_u32 <= 65_535,
        "compact CTC row count exceeds one-dimensional dispatch limit"
    );
    let classes_u32 = u32::try_from(*classes).context("too many CTC classes")?;
    let oom_scope = ctx
        .device
        .push_error_scope(crate::vision::wgpu::ErrorFilter::OutOfMemory);
    let output = Arc::new(
        ctx.device
            .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                label: Some("compiled_ctc_top2"),
                size: bytes as u64,
                usage: crate::vision::wgpu::BufferUsages::STORAGE
                    | crate::vision::wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
    );
    let readback = Arc::new(
        ctx.device
            .create_buffer(&crate::vision::wgpu::BufferDescriptor {
                label: Some("compiled_ctc_top2_readback"),
                size: bytes as u64,
                usage: crate::vision::wgpu::BufferUsages::MAP_READ
                    | crate::vision::wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
    );
    let params = Arc::new(ctx.device.create_buffer_init(
        &crate::vision::wgpu::util::BufferInitDescriptor {
            label: Some("compiled_ctc_top2_params"),
            contents: bytemuck::cast_slice(&[rows_u32, classes_u32, 0_u32, 0]),
            usage: crate::vision::wgpu::BufferUsages::STORAGE,
        },
    ));
    check_oom_scope(
        oom_scope,
        "wgpu out of memory allocating compact CTC buffers",
    )?;
    let canonical = &output_buf_names[0];
    let slot = *tensor_slots
        .get(canonical)
        .with_context(|| format!("compact CTC output buffer `{canonical}` is missing"))?;
    let logits = slot_buffers
        .get(slot)
        .context("compact CTC output slot is missing")?;
    let layout = bgl_cache
        .get(CTC_TOP2_WGSL)
        .context("compact CTC bind-group layout is missing")?
        .clone();
    let bind_group = build_compact_ctc_bind_group(&ctx.device, &layout, logits, &output, &params);
    Ok(Some(CompactCtcBuffers {
        batch: *batch,
        timesteps: *timesteps,
        classes: *classes,
        rows,
        bytes,
        logits_slot: slot,
        output,
        readback,
        params,
        layout,
        bind_group,
    }))
}

fn resolve_alias(name: &str, aliases: &HashMap<String, String>) -> String {
    let mut cur = name;
    for _ in 0..32 {
        match aliases.get(cur) {
            Some(target) => cur = target,
            None => break,
        }
    }
    cur.to_owned()
}

const CONV_SHADER_LABELS: &[(&str, &str)] = &[
    (
        crate::vision::ops::conv::CONV1X1_GEMM_S1_VEC4_WGSL,
        "Conv1x1GemmS1Vec4",
    ),
    (
        crate::vision::ops::conv::CONV1X1_GEMM_S1_WGSL,
        "Conv1x1GemmS1",
    ),
    (
        crate::vision::ops::conv::CONV1X1_BLOCK2X4_S1_WGSL,
        "Conv1x1Block2x4S1",
    ),
    (
        crate::vision::ops::conv::CONV1X1_BLOCK2X4_WGSL,
        "Conv1x1Block2x4",
    ),
    (
        crate::vision::ops::conv::CONV1X1_BLOCK4X2_WGSL,
        "Conv1x1Block4x2",
    ),
    (
        crate::vision::ops::conv::CONV1X1_BLOCK2X2_WGSL,
        "Conv1x1Block2x2",
    ),
    (crate::vision::ops::conv::CONV1X1_WGSL, "Conv1x1Gemm"),
    (crate::vision::ops::conv::CONV3X3_TILED_WGSL, "Conv3x3Tiled"),
    (
        crate::vision::ops::conv::CONV3X3_CO8_SP2X2_S1D1_VEC4LOAD_WGSL,
        "Conv3x3Co8Sp2x2Vec4Load",
    ),
    (
        crate::vision::ops::conv::CONV3X3_CO8_SP2X2_S1D1_WGSL,
        "Conv3x3Co8Sp2x2",
    ),
    (
        crate::vision::ops::conv::CONV3X3_CO8_SP2X2_DIL_WGSL,
        "Conv3x3Co8Sp2x2Dil",
    ),
    (
        crate::vision::ops::conv::CONV3X3_CO8_SP1X2_WGSL,
        "Conv3x3Co8Sp1x2",
    ),
    (
        crate::vision::ops::conv::CONV3X3_COBLOCK8_WGSL,
        "Conv3x3Co8",
    ),
    (
        crate::vision::ops::conv::CONV3X3_COBLOCK4_WGSL,
        "Conv3x3Co4",
    ),
    (
        crate::vision::ops::conv::CONV5X5_CO8_SP2X1_WGSL,
        "Conv5x5Co8Sp2x1",
    ),
    (
        crate::vision::ops::conv::CONV5X5_CO8_SP1X2_WGSL,
        "Conv5x5Co8Sp1x2",
    ),
    (
        crate::vision::ops::conv::CONV5X5_CO8_SP2X2_DIL_WGSL,
        "Conv5x5Co8Sp2x2Dil",
    ),
    (
        crate::vision::ops::conv::CONV5X5_CO8_SP2X2_D1_WGSL,
        "Conv5x5Co8Sp2x2D1",
    ),
    (
        crate::vision::ops::conv::CONV5X5_COBLOCK8_WGSL,
        "Conv5x5Co8",
    ),
    (
        crate::vision::ops::conv::CONV5X5_COBLOCK4_WGSL,
        "Conv5x5Co4",
    ),
    (crate::vision::ops::conv::DEPTHWISE3X3_WGSL, "Depthwise3x3"),
    (crate::vision::ops::conv::CONV2D_WGSL, "Conv2dFallback"),
];

fn step_profile_kind(kind: &PlannedOpKind, wgsl: &'static str) -> String {
    if wgsl == SILU_WGSL || wgsl == SILU_VEC4_WGSL {
        return "SiLU".to_owned();
    }
    if wgsl == crate::vision::ops::winograd::WINOGRAD_INPUT_TRANSFORM_WGSL {
        return "WinogradInput".to_owned();
    }
    if wgsl == crate::vision::ops::winograd::WINOGRAD_BATCHED_GEMM_WGSL {
        return "WinogradGemm".to_owned();
    }
    if wgsl == crate::vision::ops::winograd::WINOGRAD_OUTPUT_TRANSFORM_WGSL {
        return "WinogradOutput".to_owned();
    }
    match CONV_SHADER_LABELS
        .iter()
        .find(|(shader, _)| wgsl == *shader)
    {
        Some((_, prefix)) => conv_profile_label(prefix, kind),
        None => kind.label().to_owned(),
    }
}

fn conv_profile_label(prefix: &str, kind: &PlannedOpKind) -> String {
    if let PlannedOpKind::Conv2d(plan) = kind {
        format!(
            "{} g{} k{}x{} s{}x{} d{}x{}",
            prefix,
            plan.group,
            plan.kernel_shape[0],
            plan.kernel_shape[1],
            plan.strides[0],
            plan.strides[1],
            plan.dilations[0],
            plan.dilations[1]
        )
    } else {
        prefix.to_owned()
    }
}

fn compiled_chunk_size(is_cpu_adapter: bool, step_count: usize) -> usize {
    let env_value = std::env::var("WGPU_COMPILED_CHUNK_SIZE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0);
    env_value.unwrap_or_else(|| if is_cpu_adapter { 1 } else { step_count.max(1) })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use crate::vision::onnx::graph::PreparedGraph;
    use crate::vision::onnx::types::{ElementwiseKind, PlannedOp, PlannedOpKind};
    use crate::vision::reference::Tensor;

    use super::CompiledGraph;

    fn add_graph(elements: i64) -> PreparedGraph {
        add_graph_shape(vec![elements])
    }

    fn add_graph_shape(shape: Vec<i64>) -> PreparedGraph {
        PreparedGraph {
            inputs: vec!["input".to_owned()],
            outputs: vec!["output".to_owned()],
            known_shapes: BTreeMap::from([
                ("input".to_owned(), shape.clone()),
                ("bias".to_owned(), vec![1]),
                ("output".to_owned(), shape.clone()),
            ]),
            planned_ops: vec![PlannedOp {
                name: "add".to_owned(),
                inputs: vec!["input".to_owned(), "bias".to_owned()],
                outputs: vec!["output".to_owned()],
                input_shapes: vec![shape.clone(), vec![1]],
                output_shapes: vec![shape],
                kind: PlannedOpKind::Elementwise(ElementwiseKind::Add),
            }],
            constants: HashMap::from([(
                "bias".to_owned(),
                Tensor::new(vec![1], vec![3.5]).expect("test tensor"),
            )]),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: Vec::new(),
        }
    }

    #[test]
    fn native_cpu_named_siblings_keep_independent_inputs_and_errors() {
        use crate::vision::{InferenceJob, OnnxSession, Policy, Provider};
        let job = InferenceJob::new(Policy::Cpu).unwrap();
        let mut graph = add_graph(3);
        graph.inputs.push("bias".into());
        graph.constants.clear();
        let model = OnnxSession::from_prepared_for_test(graph);
        let session = model.compile_for(&job).unwrap();
        assert_eq!(session.selection().provider, Provider::NativeCpu);
        assert_eq!(session.shape("output"), Some(&[3i64][..]));
        let input = Tensor::new(vec![3], vec![-3., 2., 8.]).unwrap();
        assert!(session.run(&input).is_err());
        let inputs = |a| {
            HashMap::from([
                ("input".into(), input.clone()),
                ("bias".into(), Tensor::new(vec![1], vec![a]).unwrap()),
            ])
        };
        let mut wrong = inputs(0.);
        wrong.get_mut("input").unwrap().shape = vec![1, 3];
        assert!(session.run_named(&wrong).is_err());
        wrong.remove("input");
        assert!(session.run_named(&wrong).is_err());
        assert!(session.run_named(&inputs(f32::NAN)).is_err());
        std::thread::scope(|s| {
            for i in 0..8 {
                let sibling = session.build_sibling().unwrap();
                assert!(Arc::ptr_eq(&session.graph, &sibling.graph));
                let x = i as f32;
                let page = inputs(x);
                s.spawn(move || {
                    let out = sibling.run_named(&page).unwrap();
                    assert_eq!(out["output"].data, [-3. + x, 2. + x, 8. + x]);
                });
            }
        });
        job.cancel();
        assert!(
            session
                .run_named(&inputs(0.))
                .unwrap_err()
                .is::<crate::vision::CpuError>()
        );
        assert_eq!(job.probe_count(), 0);
    }

    #[test]
    fn native_cpu_rejects_absent_outputs_and_corrupt_models() {
        use crate::vision::{InferenceJob, OnnxSession, Policy};
        let job = InferenceJob::new(Policy::Cpu).unwrap();
        let mut broken = add_graph(1);
        broken.outputs.push("absent".into());
        let session = OnnxSession::from_prepared_for_test(broken)
            .compile_for(&job)
            .unwrap();
        let err = session
            .run(&Tensor::new(vec![1], vec![1.]).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("absent"));
        assert!(OnnxSession::from_bytes(b"corrupt").is_err());
        assert_eq!(job.probe_count(), 0);
    }

    #[test]
    fn related_dynamic_graph_shares_constant_buffers_and_pipelines() {
        let parent_graph = add_graph(16);
        let related_graph = add_graph(257);
        let parent =
            pollster::block_on(CompiledGraph::build(&parent_graph)).expect("compile parent graph");
        let related = parent
            .build_related(&related_graph)
            .expect("compile related graph");

        let parent_slot = parent.tensor_slots["bias"];
        let related_slot = related.tensor_slots["bias"];
        let parent_buf = Arc::clone(&parent.exec.lock().unwrap().slot_buffers[parent_slot]);
        let related_buf = Arc::clone(&related.exec.lock().unwrap().slot_buffers[related_slot]);
        assert!(Arc::ptr_eq(&parent_buf, &related_buf));
        assert!(!parent.pipeline_cache.is_empty());
        for (shader, pipeline) in &parent.pipeline_cache {
            assert!(
                Arc::ptr_eq(pipeline, &related.pipeline_cache[shader]),
                "pipeline for shared shader was rebuilt"
            );
        }
    }

    #[test]
    fn compact_ctc_gpu_reduction_matches_full_output() {
        let graph = add_graph_shape(vec![1, 2, 4]);
        let compiled =
            pollster::block_on(CompiledGraph::build(&graph)).expect("compile compact graph");
        let input = Tensor::new(vec![1, 2, 4], vec![0.0, 3.0, 2.0, 1.0, 5.0, -1.0, 7.0, 6.0])
            .expect("input tensor");
        let full = pollster::block_on(compiled.run(&input)).expect("full output");
        let compact = pollster::block_on(compiled.run_ctc_top2(&input)).expect("compact output");
        assert_eq!(
            (compact.batch, compact.timesteps, compact.classes),
            (1, 2, 4)
        );
        assert_eq!(
            compact
                .rows
                .iter()
                .map(|row| row.class_index)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        let output = &full["output"].data;
        assert_eq!(compact.rows[0].best, output[1]);
        assert_eq!(compact.rows[0].second, output[2]);
        assert_eq!(compact.rows[1].best, output[6]);
        assert_eq!(compact.rows[1].second, output[7]);
    }

    #[test]
    fn shared_activation_pool_grows_refreshes_and_deduplicates_unique_buffers() {
        use crate::vision::session::{CompiledOnnxSession, OnnxSession};

        let small_graph = add_graph_shape(vec![1, 16]);
        let large_graph = add_graph_shape(vec![4, 32]);
        let s_small = OnnxSession::from_prepared_for_test(small_graph);
        let s_large = OnnxSession::from_prepared_for_test(large_graph);

        let gpu_small = s_small
            .compile_gpu_with_shared_pool()
            .expect("compile small pooled bucket");
        let mut unique_before = HashMap::new();
        gpu_small.collect_unique_buffers(&mut unique_before);
        let bytes_small_only: u64 = unique_before.values().sum();
        assert!(bytes_small_only > 0);

        let gpu_large = gpu_small
            .build_related_bucket(&s_large)
            .expect("compile large pooled sibling");

        // Pool grew for (4, 32); refreshing (1, 16) updates its slot_buffers and bind_groups.
        assert!(
            gpu_small
                .refresh_shared_pool_bindings()
                .expect("refresh small sibling")
        );
        assert!(
            !gpu_small
                .refresh_shared_pool_bindings()
                .expect("second refresh should be a no-op")
        );

        let mut unique_combined = HashMap::new();
        gpu_small.collect_unique_buffers(&mut unique_combined);
        gpu_large.collect_unique_buffers(&mut unique_combined);

        let mut unique_large_only = HashMap::new();
        gpu_large.collect_unique_buffers(&mut unique_large_only);
        let bytes_large_only: u64 = unique_large_only.values().sum();
        let bytes_combined: u64 = unique_combined.values().sum();

        // After refresh, small's activation slots point to large's pool buffers (no dead smaller
        // activation slots retained), so combined unique bytes only add small's readback/params/dummy.
        assert!(
            bytes_combined < bytes_large_only + bytes_small_only,
            "expected deduplicated unique bytes ({bytes_combined}) < large ({bytes_large_only}) + small ({bytes_small_only})"
        );
        for (ptr, _) in &unique_combined {
            assert!(unique_combined.contains_key(ptr));
        }

        // Execute refreshed small bucket and large bucket and verify bit-exact CPU parity.
        let in_small = Tensor::new(
            vec![1, 16],
            (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect(),
        )
        .unwrap();
        let in_large = Tensor::new(
            vec![4, 32],
            (0..128).map(|i| (i as f32) * 0.125 - 4.0).collect(),
        )
        .unwrap();

        let small_cpu = s_small
            .run_cpu_named(&HashMap::from([("input".to_owned(), in_small.clone())]))
            .unwrap();
        let small_gpu = gpu_small
            .run_named(&HashMap::from([("input".to_owned(), in_small)]))
            .unwrap();
        assert_eq!(
            small_cpu["output"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            small_gpu["output"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        let large_cpu = s_large
            .run_cpu_named(&HashMap::from([("input".to_owned(), in_large.clone())]))
            .unwrap();
        let large_gpu = gpu_large
            .run_named(&HashMap::from([("input".to_owned(), in_large)]))
            .unwrap();
        assert_eq!(
            large_cpu["output"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            large_gpu["output"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        // Verify unpooled CompiledOnnxSession::from_session still isolates activation slots.
        let unpooled_a = CompiledOnnxSession::from_session(&s_small).unwrap();
        let unpooled_b = unpooled_a.build_related_bucket(&s_large).unwrap();
        assert!(!unpooled_a.refresh_shared_pool_bindings().unwrap());
        let mut unpooled_unique = HashMap::new();
        unpooled_a.collect_unique_buffers(&mut unpooled_unique);
        unpooled_b.collect_unique_buffers(&mut unpooled_unique);
        let unpooled_bytes: u64 = unpooled_unique.values().sum();
        assert!(
            unpooled_bytes > bytes_combined,
            "unpooled siblings ({unpooled_bytes}) should retain separate activation slots vs pooled ({bytes_combined})"
        );
        unpooled_a.poll_device();
    }
}
