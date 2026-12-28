use std::collections::HashMap;
use std::sync::Arc;

use super::onnx::PreparedGraph;
use super::runtime::compiled::{CompactCtcOutput, CompactTop2, CompiledGraph};
use super::{InferenceJob, Provider, Selection, Tensor};
use anyhow::{Context, Result, ensure};

mod plan;
use plan::CpuPlan;

type Tensors = HashMap<String, Tensor>;

pub struct InferenceSession {
    pub(crate) graph: Arc<PreparedGraph>,
    job: InferenceJob,
    selection: Selection,
    cpu: Option<Arc<CpuPlan>>,
    estimated_bytes: u64,
    gpu: Option<Box<CompiledGraph>>,
}

fn bytes(shape: &[i64]) -> Result<u64> {
    shape.iter().try_fold(4u64, |size, &dim| {
        size.checked_mul(u64::try_from(dim).context("unresolved CPU dimension")?)
            .context("CPU tensor byte count overflow")
    })
}

fn host_bytes(graph: &PreparedGraph) -> Result<u64> {
    let mut live = 0u64;
    let mut last = HashMap::new();
    let mut sizes = HashMap::new();
    for (i, op) in graph.planned_ops.iter().enumerate() {
        for name in &op.inputs {
            last.insert(name, i);
        }
    }
    for name in &graph.inputs {
        let size = bytes(
            graph
                .known_shapes
                .get(name)
                .context("unknown CPU input shape")?,
        )?;
        live = live.saturating_add(size.saturating_mul(2));
        sizes.insert(name, size);
    }
    for tensor in graph.constants.values() {
        live = live.saturating_add(tensor.data.len() as u64 * 4);
    }
    for (_, data) in graph.constants_f16.values() {
        live = live.saturating_add(data.len() as u64 * 6);
    }
    for (name, q) in &graph.constants_quant {
        let size = bytes(
            graph
                .known_shapes
                .get(name)
                .context("unknown quantized weight shape")?,
        )?;
        live = live.saturating_add(q.byte_len()).saturating_add(size);
    }
    for gather in &graph.host_gathers {
        let table = (gather.vocab_size as u64)
            .saturating_mul(gather.hidden_dim as u64)
            .saturating_mul(2);
        let size = bytes(
            graph
                .known_shapes
                .get(&gather.output_buf_name)
                .context("unknown gather output shape")?,
        )?;
        live = live.saturating_add(table).saturating_add(size);
        sizes.insert(&gather.output_buf_name, size);
    }
    let mut peak = live;
    for (i, op) in graph.planned_ops.iter().enumerate() {
        ensure!(
            op.outputs.len() == op.output_shapes.len(),
            "incomplete CPU plan at {}",
            op.name
        );
        for (name, shape) in op.outputs.iter().zip(&op.output_shapes) {
            let size = bytes(shape)?;
            sizes.insert(name, size);
            live = live.saturating_add(size);
        }
        peak = peak.max(live);
        for name in &op.inputs {
            if last[name] == i && !graph.outputs.contains(name) {
                live -= sizes.remove(name).unwrap_or(0);
            }
        }
    }
    Ok(peak)
}

impl InferenceSession {
    pub(crate) fn build(graph: Arc<PreparedGraph>, job: &InferenceJob) -> Result<Self> {
        ensure!(
            !graph.inputs.is_empty() && !graph.outputs.is_empty(),
            "graph requires inputs and outputs"
        );
        let selection = job.selection()?;
        let mut cpu = None;
        let mut estimated_bytes = 0;
        let gpu = match selection.provider {
            Provider::NativeCpu => {
                estimated_bytes = host_bytes(&graph)?;
                job.check_budget(estimated_bytes)?;
                if !job.use_reference() {
                    cpu = Some(Arc::new(CpuPlan::compile(&graph)?));
                }
                None
            }
            Provider::Wgpu => Some(Box::new(CompiledGraph::for_device(&graph, job.gpu()?)?)),
        };
        Ok(Self {
            graph,
            job: job.clone(),
            selection,
            cpu,
            estimated_bytes,
            gpu,
        })
    }

    pub(crate) fn bucket(graph: PreparedGraph, parent: Option<&Self>) -> Result<Self> {
        let graph = Arc::new(graph);
        match parent {
            None => Self::build(graph, InferenceJob::process()?),
            Some(parent) => parent.related(graph),
        }
    }

    fn related(&self, graph: Arc<PreparedGraph>) -> Result<Self> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Self::build(graph, &self.job);
        };
        gpu.ensure_live()?;
        let compiled = gpu.build_related(&graph)?;
        Ok(Self {
            graph,
            job: self.job.clone(),
            selection: self.selection.clone(),
            cpu: None,
            estimated_bytes: 0,
            gpu: Some(Box::new(compiled)),
        })
    }

    pub fn build_sibling(&self) -> Result<Self> {
        if self.gpu.is_none() {
            return Ok(Self {
                job: self.job.clone(),
                graph: self.graph.clone(),
                selection: self.selection.clone(),
                gpu: None,
                cpu: self.cpu.clone(),
                estimated_bytes: self.estimated_bytes,
            });
        }
        self.related(Arc::clone(&self.graph))
    }

    pub fn selection(&self) -> &Selection {
        &self.selection
    }
    pub fn input_names(&self) -> &[String] {
        &self.graph.inputs
    }
    pub fn output_names(&self) -> &[String] {
        &self.graph.outputs
    }
    pub fn shape(&self, name: &str) -> Option<&[i64]> {
        self.graph.known_shapes.get(name).map(Vec::as_slice)
    }

    pub fn run(&self, input: &Tensor) -> Result<Tensors> {
        ensure!(
            self.graph.inputs.len() == 1,
            "use run_named for multiple inputs"
        );
        if let Some(gpu) = &self.gpu {
            gpu.ensure_live()?;
            let result = pollster::block_on(gpu.run(input))?;
            gpu.ensure_live()?;
            return Ok(result);
        }
        if let Some(plan) = &self.cpu {
            return self.job.execute(self.estimated_bytes, || {
                plan.run(&self.graph, &self.job, &[input])
            });
        }
        self.run_named(&HashMap::from([(
            self.graph.inputs[0].clone(),
            input.clone(),
        )]))
    }

    pub fn run_named(&self, inputs: &Tensors) -> Result<Tensors> {
        ensure!(
            inputs.len() == self.graph.inputs.len(),
            "wrong number of graph inputs"
        );
        if let Some(gpu) = &self.gpu {
            gpu.ensure_live()?;
            let result = pollster::block_on(gpu.run_named(inputs))?;
            gpu.ensure_live()?;
            return Ok(result);
        }
        self.job.execute(self.estimated_bytes, || {
            if let Some(plan) = &self.cpu {
                let ordered = self
                    .graph
                    .inputs
                    .iter()
                    .map(|name| {
                        inputs
                            .get(name)
                            .with_context(|| format!("missing runtime input {name}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                plan.run(&self.graph, &self.job, &ordered)
            } else {
                self.graph.execute_cpu(inputs, Some(&self.job))
            }
        })
    }

    #[cfg(feature = "layout-detection")]
    pub(crate) fn profile_report(&self, input: &Tensor) -> Result<String> {
        let gpu = self.gpu.as_ref().context("GPU profiling requires WGPU")?;
        pollster::block_on(gpu.profile_report(input))
    }

    pub(crate) fn run_ctc_top2(&self, input: &Tensor) -> Result<CompactCtcOutput> {
        if let Some(gpu) = &self.gpu {
            gpu.ensure_live()?;
            let result = pollster::block_on(gpu.run_ctc_top2(input))?;
            gpu.ensure_live()?;
            return Ok(result);
        }
        let outputs = self.run(input)?;
        ensure!(outputs.len() == 1, "CTC expects one output");
        let logits = &outputs[&self.graph.outputs[0]];
        let &[batch, timesteps, classes] = logits.shape.as_slice() else {
            anyhow::bail!("expected [batch, timesteps, classes] CTC output");
        };
        ensure!(classes >= 2, "CTC expects at least two classes");
        let rows = logits.data.chunks_exact(classes).map(top_two).collect();
        Ok(CompactCtcOutput {
            batch,
            timesteps,
            classes,
            rows,
        })
    }
}

fn top_two(row: &[f32]) -> CompactTop2 {
    let mut result = CompactTop2 {
        class_index: 0,
        best: f32::NEG_INFINITY,
        second: f32::NEG_INFINITY,
    };
    for (i, &x) in row.iter().enumerate() {
        if x > result.best {
            result.second = result.best;
            result.best = x;
            result.class_index = i;
        } else {
            result.second = result.second.max(x);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_cpu_ctc_ties_use_first_class_and_zero_margin() {
        assert_eq!(
            top_two(&[-1., 0.2, 0.2, -1.]),
            CompactTop2 {
                class_index: 1,
                best: 0.2,
                second: 0.2
            }
        );
        assert_eq!(
            top_two(&[-2., -4., -1.]),
            CompactTop2 {
                class_index: 2,
                best: -1.,
                second: -2.
            }
        );
    }

    #[test]
    fn native_cpu_estimate_rejects_overflow_and_dynamic_shapes() {
        assert!(bytes(&[i64::MAX, 16]).is_err());
        assert!(bytes(&[1, -1, 8]).is_err());
        assert_eq!(bytes(&[1, 3, 640, 640]).unwrap(), 4_915_200);
    }
}
