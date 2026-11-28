//! Generic ONNX session for prepared `scene_image` graphs (used by raw-autotune). `WGPU_ADAPTER_NAME` pins a device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::vision::onnx::ModelReport;
use crate::vision::onnx::{PreparedGraph, load_model, load_model_from_bytes};
use crate::vision::reference::Tensor;
use crate::vision::runtime::compiled::CompiledGraph;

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

    fn from_model(
        model: crate::vision::onnx_pb::ModelProto,
        input_dims: Option<&[i64]>,
    ) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "model is not compatible with lege-gpu: {}",
                report.rejection_reasons.join("; ")
            );
        }
        let graph = PreparedGraph::from_model_with_input_dims(&model, input_dims)
            .context("failed to prepare graph")?;
        Ok(Self {
            graph: Arc::new(graph),
        })
    }

    pub fn input_name(&self) -> &str {
        self.graph.inputs.first().map(String::as_str).unwrap_or("")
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

    pub fn run_cpu(&self, input: &Tensor) -> Result<HashMap<String, Tensor>> {
        self.graph.run_cpu(input)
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
