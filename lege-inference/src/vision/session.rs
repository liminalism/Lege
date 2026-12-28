//! Generic ONNX session for prepared `scene_image` graphs (used by raw-autotune). `WGPU_ADAPTER_NAME` pins a device.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::vision::onnx::ModelReport;
use crate::vision::onnx::{
    PreparedGraph, load_model, load_model_from_bytes, map_onnx_file as map_onnx_file_inner,
};
use crate::vision::onnx_pb::ModelProto;
use crate::vision::reference::Tensor;
use crate::vision::runtime::compiled::CompiledGraph;

pub fn map_onnx_file(path: impl AsRef<Path>) -> Result<Arc<memmap2::Mmap>> {
    map_onnx_file_inner(path.as_ref())
}

/// Parsed ONNX protobuf handle (`ModelProto` backed by `Arc<[u8]>` or `Arc<memmap2::Mmap>`),
/// allowing multiple shape buckets to be prepared from one parse and then dropped.
pub struct ParsedOnnxModel {
    model: ModelProto,
}

impl std::fmt::Debug for ParsedOnnxModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParsedOnnxModel").finish_non_exhaustive()
    }
}

impl ParsedOnnxModel {
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let model = load_model_from_bytes(bytes).context("failed to parse ONNX bytes")?;
        Ok(Self { model })
    }

    pub fn parse_arc(bytes: Arc<[u8]>) -> Result<Self> {
        let model = ModelProto::parse_from_arc(&bytes).context("failed to parse ONNX bytes")?;
        Ok(Self { model })
    }

    pub fn parse_mmap(mmap: Arc<memmap2::Mmap>) -> Result<Self> {
        let model = ModelProto::parse_from_mmap(mmap)
            .context("failed to parse mmap-backed ONNX protobuf")?;
        Ok(Self { model })
    }
}

#[derive(Debug)]
pub struct OnnxSession {
    graph: Arc<PreparedGraph>,
}

impl OnnxSession {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_path_with_input_dims(path, None)
    }

    pub fn from_path_with_input_dims(
        path: impl AsRef<Path>,
        input_dims: Option<&[i64]>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let model =
            load_model(path).with_context(|| format!("failed to load {}", path.display()))?;
        Self::from_model(model, input_dims)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_input_dims(bytes, None)
    }

    pub fn from_bytes_with_input_dims(bytes: &[u8], input_dims: Option<&[i64]>) -> Result<Self> {
        let model = load_model_from_bytes(bytes).context("failed to load ONNX bytes")?;
        Self::from_model(model, input_dims)
    }

    pub fn from_path_with_named_shapes(
        path: impl AsRef<Path>,
        named_shapes: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let model =
            load_model(path).with_context(|| format!("failed to load {}", path.display()))?;
        Self::from_model_named(&model, named_shapes)
    }

    pub fn from_bytes_with_named_shapes(
        bytes: &[u8],
        named_shapes: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self> {
        let model = load_model_from_bytes(bytes).context("failed to load ONNX bytes")?;
        Self::from_model_named(&model, named_shapes)
    }

    pub fn from_mmap_with_named_shapes(
        mmap: Arc<memmap2::Mmap>,
        named_shapes: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self> {
        let model = ModelProto::parse_from_mmap(mmap)
            .context("failed to parse mmap-backed ONNX protobuf")?;
        Self::from_model_named(&model, named_shapes)
    }

    pub fn from_parsed_with_named_shapes(
        parsed: &ParsedOnnxModel,
        named_shapes: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self> {
        Self::from_model_named(&parsed.model, named_shapes)
    }

    fn from_model(
        model: crate::vision::onnx_pb::ModelProto,
        input_dims: Option<&[i64]>,
    ) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "model is not compatible with lege-inference: {}",
                report.rejection_reasons.join("; ")
            );
        }
        let graph = PreparedGraph::from_model_with_input_dims(&model, input_dims)
            .context("failed to prepare graph")?;
        Ok(Self {
            graph: Arc::new(graph),
        })
    }

    fn from_model_named(
        model: &crate::vision::onnx_pb::ModelProto,
        named_shapes: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self> {
        let report = ModelReport::from_model_named(model, named_shapes)
            .context("failed to inspect model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "model is not compatible with lege-inference: {}",
                report.rejection_reasons.join("; ")
            );
        }
        let graph = PreparedGraph::from_model_with_named_shapes(model, Some(named_shapes))
            .context("failed to prepare multi-input graph")?;
        Ok(Self {
            graph: Arc::new(graph),
        })
    }

    pub fn input_name(&self) -> &str {
        self.graph.inputs.first().map(String::as_str).unwrap_or("")
    }

    pub fn input_names(&self) -> &[String] {
        &self.graph.inputs
    }

    pub fn output_names(&self) -> &[String] {
        &self.graph.outputs
    }

    pub fn input_shape(&self) -> Option<&[i64]> {
        self.graph
            .known_shapes
            .get(self.input_name())
            .map(Vec::as_slice)
    }

    pub fn compile_for(&self, job: &super::InferenceJob) -> Result<super::InferenceSession> {
        super::InferenceSession::build(Arc::clone(&self.graph), job)
    }

    pub fn run_cpu(&self, input: &Tensor) -> Result<HashMap<String, Tensor>> {
        self.graph.run_cpu(input)
    }

    pub fn run_cpu_named(
        &self,
        inputs: &HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>> {
        self.graph.run_cpu_named(inputs)
    }

    // CompiledGraph is single-flight and sessions may be shared across threads: do not cache it here without a mutex.
    pub fn run_gpu(&self, input: &Tensor) -> Result<HashMap<String, Tensor>> {
        pollster::block_on(async {
            let compiled = CompiledGraph::build(&self.graph)
                .await
                .context("failed to compile prepared graph for GPU inference")?;
            compiled.run(input).await.context("GPU inference failed")
        })
    }

    pub fn run_gpu_named(
        &self,
        inputs: &HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>> {
        pollster::block_on(async {
            let compiled = CompiledGraph::build(&self.graph)
                .await
                .context("failed to compile prepared multi-input graph for GPU inference")?;
            compiled
                .run_named(inputs)
                .await
                .context("GPU multi-input inference failed")
        })
    }

    pub fn compile_gpu(&self) -> Result<CompiledOnnxSession> {
        CompiledOnnxSession::from_session(self)
    }

    pub fn compile_gpu_with_shared_pool(&self) -> Result<CompiledOnnxSession> {
        CompiledOnnxSession::from_session_with_shared_pool(self)
    }

    #[cfg(test)]
    pub(crate) fn from_prepared_for_test(graph: PreparedGraph) -> Self {
        Self {
            graph: Arc::new(graph),
        }
    }

    pub fn run_gpu_each(
        &self,
        inputs: impl IntoIterator<Item = Result<Tensor>>,
        mut sink: impl FnMut(usize, HashMap<String, Tensor>) -> Result<()>,
    ) -> Result<()> {
        pollster::block_on(async {
            let compiled = CompiledGraph::build(&self.graph)
                .await
                .context("failed to compile prepared graph for GPU inference")?;
            for (i, input) in inputs.into_iter().enumerate() {
                let outputs = compiled
                    .run(&input?)
                    .await
                    .context("GPU inference failed")?;
                sink(i, outputs)?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "layout-detection")]
    pub fn profile_report_gpu(&self, input: &Tensor) -> Result<String> {
        pollster::block_on(async {
            let compiled = CompiledGraph::build(&self.graph)
                .await
                .context("failed to compile prepared graph for GPU inference")?;
            compiled.run(input).await.context("GPU warm-up failed")?;
            compiled.profile_report(input).await
        })
    }

    pub fn bench_gpu(
        &self,
        input: &Tensor,
        runs: usize,
    ) -> Result<(std::time::Duration, Vec<std::time::Duration>)> {
        pollster::block_on(async {
            let t0 = std::time::Instant::now();
            let compiled = CompiledGraph::build(&self.graph)
                .await
                .context("failed to compile prepared graph for GPU inference")?;
            let compile = t0.elapsed();
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = std::time::Instant::now();
                compiled.run(input).await.context("GPU inference failed")?;
                times.push(t.elapsed());
            }
            Ok((compile, times))
        })
    }
}

/// Persistent thread-safe resident GPU executor over a [`PreparedGraph`], supporting
/// zero-duplication weight sharing across shape-bucket siblings via [`Self::build_related_bucket`].
pub struct CompiledOnnxSession {
    compiled: CompiledGraph,
    adapter_name: String,
    supports_coop_gemm: bool,
    is_cpu_adapter: bool,
    resident_bytes: u64,
}

impl std::fmt::Debug for CompiledOnnxSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledOnnxSession")
            .field("adapter_name", &self.adapter_name)
            .field("supports_coop_gemm", &self.supports_coop_gemm)
            .field("is_cpu_adapter", &self.is_cpu_adapter)
            .field("resident_bytes", &self.resident_bytes)
            .finish_non_exhaustive()
    }
}

impl CompiledOnnxSession {
    pub fn from_session(session: &OnnxSession) -> Result<Self> {
        let compiled = pollster::block_on(CompiledGraph::build(&session.graph))
            .context("failed to compile ONNX session for resident GPU execution")?;
        Ok(Self::wrap(compiled))
    }

    /// Compile an anchor bucket with an opt-in [`SharedActivationPool`] so shape-bucket
    /// siblings created via [`Self::build_related_bucket`] share both weights and activation slots.
    pub fn from_session_with_shared_pool(session: &OnnxSession) -> Result<Self> {
        let compiled = pollster::block_on(CompiledGraph::build_with_shared_pool(&session.graph))
            .context("failed to compile ONNX session with shared activation pool")?;
        Ok(Self::wrap(compiled))
    }

    /// Build a sibling shape-bucket executor sharing 100% of constant weight buffers
    /// and precompiled shader pipelines in VRAM (plus activation pool slots if enabled on `self`).
    pub fn build_related_bucket(&self, session: &OnnxSession) -> Result<Self> {
        let sibling = self
            .compiled
            .build_related(&session.graph)
            .context("failed to build weight-sharing sibling bucket")?;
        Ok(Self::wrap(sibling))
    }

    /// Refresh stale activation `slot_buffers` and step bind groups if a sibling bucket grew
    /// the shared activation pool. Returns `true` if bindings were updated.
    pub fn refresh_shared_pool_bindings(&self) -> Result<bool> {
        self.compiled.refresh_pool_bindings()
    }

    /// Record every live `wgpu::Buffer` (`Arc::as_ptr(buf) as usize -> buf.size()`) owned or
    /// referenced by this session into `out` for deduplicated VRAM telemetry.
    pub fn collect_unique_buffers(&self, out: &mut HashMap<usize, u64>) {
        self.compiled.collect_unique_buffers(out);
    }

    /// Poll the underlying `wgpu::Device` once so recently dropped buffers can be reclaimed.
    pub fn poll_device(&self) {
        self.compiled.poll_device();
    }

    /// Bytes of `queue.write_buffer` staging writes currently queued and not yet submitted/flushed.
    pub fn unflushed_staging_bytes(&self) -> u64 {
        self.compiled.unflushed_staging_bytes()
    }

    /// Returns `(total_allocated_bytes, total_reserved_bytes)` from `wgpu::Device::generate_allocator_report`
    /// when supported by the active backend.
    pub fn allocator_report_summary(&self) -> Option<(u64, u64)> {
        self.compiled.allocator_report_summary()
    }

    fn wrap(compiled: CompiledGraph) -> Self {
        let adapter_name = compiled.adapter_name().to_owned();
        let supports_coop_gemm = compiled.supports_coop_gemm();
        let is_cpu_adapter = compiled.is_cpu_adapter();
        let resident_bytes = compiled.resident_bytes();
        Self {
            compiled,
            adapter_name,
            supports_coop_gemm,
            is_cpu_adapter,
            resident_bytes,
        }
    }

    pub fn run_named(&self, inputs: &HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
        pollster::block_on(self.compiled.run_named(inputs)).context("resident GPU inference failed")
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn supports_coop_gemm(&self) -> bool {
        self.supports_coop_gemm
    }

    pub fn is_cpu_adapter(&self) -> bool {
        self.is_cpu_adapter
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}
