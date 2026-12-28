use super::{InferenceJob, PreparedGraph, Tensor, Tensors};
use crate::vision::onnx::types::{
    Activation, ElementwiseKind, PlannedOp, PlannedOpKind, UnaryKind,
};
use crate::vision::reference;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;

#[derive(Clone, Copy)]
enum Kernel {
    Op,
    Winograd,
    Attention,
    Softmax {
        axis: usize,
    },
    HardSwish {
        alpha: f32,
        beta: f32,
    },
    Gelu {
        divisor: f32,
        offset: f32,
        scale: f32,
    },
}

fn attention(ops: &[PlannedOp], uses: &HashMap<&str, usize>) -> bool {
    let [scores, softmax, values, ..] = ops else {
        return false;
    };
    let PlannedOpKind::FusedMatMul {
        trans_b: false,
        has_bias: false,
        has_residual: false,
        act: Activation::None,
        out_shape,
        ..
    } = &scores.kind
    else {
        return false;
    };
    let private = |op: &PlannedOp, next: &PlannedOp| {
        op.outputs.len() == 1
            && uses.get(op.outputs[0].as_str()) == Some(&1)
            && next.inputs.first() == op.outputs.first()
    };
    matches!(out_shape.as_slice(), [_, _, m, n] if m == n && (128..=2048).contains(n))
        && matches!(softmax.kind, PlannedOpKind::Softmax { axis: 3 })
        && matches!(values.kind, PlannedOpKind::MatMul)
        && scores.inputs.len() == 2
        && softmax.inputs.len() == 1
        && values.inputs.len() == 2
        && private(scores, softmax)
        && private(softmax, values)
}

fn activation(
    ops: &[PlannedOp],
    uses: &HashMap<&str, usize>,
    scalar: impl Fn(&str) -> Option<f32>,
) -> Option<(Kernel, usize)> {
    use ElementwiseKind::{Add, Div, Mul};
    use PlannedOpKind::{Elementwise, Unary};
    let first = ops.first()?;
    let x = first.inputs.first()?;
    if let PlannedOpKind::Softmax { axis } = first.kind
        && first.inputs.len() == 1
        && uses.get(x.as_str()) == Some(&1)
    {
        return Some((Kernel::Softmax { axis }, 0));
    }
    // The source is consumed twice inside the chain. Never steal a residual or a graph output.
    if uses.get(x.as_str()) != Some(&2) {
        return None;
    }
    let feeds = |op: &PlannedOp, next: &PlannedOp, index: usize| {
        op.outputs.len() == 1
            && uses.get(op.outputs[0].as_str()) == Some(&1)
            && next.inputs.get(index) == op.outputs.first()
    };
    match (&first.kind, ops) {
        (Unary(UnaryKind::HardSigmoid { alpha, beta }), [gate, mul, ..])
            if matches!(mul.kind, Elementwise(Mul))
                && gate.inputs.len() == 1
                && mul.inputs.len() == 2
                && mul.inputs[0] == *x
                && feeds(gate, mul, 1) =>
        {
            Some((
                Kernel::HardSwish {
                    alpha: *alpha,
                    beta: *beta,
                },
                1,
            ))
        }
        (Elementwise(Div), [div, erf, add, mul, scale, ..])
            if matches!(erf.kind, Unary(UnaryKind::Erf))
                && matches!(add.kind, Elementwise(Add))
                && matches!(mul.kind, Elementwise(Mul))
                && matches!(scale.kind, Elementwise(Mul))
                && erf.inputs.len() == 1
                && [div, add, mul, scale].iter().all(|op| op.inputs.len() == 2)
                && mul.inputs[0] == *x
                && feeds(div, erf, 0)
                && feeds(erf, add, 0)
                && feeds(add, mul, 1)
                && feeds(mul, scale, 0) =>
        {
            Some((
                Kernel::Gelu {
                    divisor: scalar(&div.inputs[1])?,
                    offset: scalar(&add.inputs[1])?,
                    scale: scalar(&scale.inputs[1])?,
                },
                4,
            ))
        }
        _ => None,
    }
}

fn map_in_place(values: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    let apply = |block: &mut [f32]| {
        for x in block {
            *x = f(*x);
        }
    };
    if values.len() < 32768 || rayon::current_num_threads() == 1 {
        apply(values);
    } else {
        values.par_chunks_mut(8192).for_each(apply);
    }
}

struct Step {
    op: usize,
    kernel: Kernel,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    release: Vec<usize>,
    expand: Vec<(usize, String)>,
}

pub(super) struct CpuPlan {
    slots: usize,
    weights: Vec<(usize, Tensor)>,
    constants: Vec<(usize, String)>,
    gathers: Vec<(usize, usize)>,
    steps: Vec<Step>,
    outputs: Vec<usize>,
}

fn expand(graph: &PreparedGraph, name: &str) -> Result<Tensor> {
    if let Some((shape, data)) = graph.constants_f16.get(name) {
        reference::widen_f16_tensor(shape, data)
    } else {
        let q = graph
            .constants_quant
            .get(name)
            .with_context(|| format!("missing CPU weight {name}"))?;
        crate::vision::ops::quant_gemm::dequantize_quant_to_f32_tensor(q)
    }
}

impl CpuPlan {
    pub(super) fn compile(graph: &PreparedGraph) -> Result<Self> {
        let mut slots = HashMap::<&str, usize>::new();
        let mut uses = HashMap::<&str, usize>::new();
        for name in graph
            .planned_ops
            .iter()
            .flat_map(|op| &op.inputs)
            .chain(&graph.outputs)
        {
            *uses.entry(name).or_default() += 1;
        }
        let mut id = |name| {
            let next = slots.len();
            *slots.entry(name).or_insert(next)
        };
        for name in &graph.inputs {
            id(name);
        }
        let gathers = graph
            .host_gathers
            .iter()
            .map(|g| (id(&g.index_input_name), id(&g.output_buf_name)))
            .collect();
        let outputs: Vec<_> = graph.outputs.iter().map(|name| id(name)).collect();
        let mut steps = Vec::new();
        let ops = &graph.planned_ops;
        let scalar = |name: &str| {
            if let Some(x) = graph.constants.get(name) {
                return x.shape.is_empty().then(|| x.data[0]);
            }
            let (shape, bits) = graph.constants_f16.get(name)?;
            (shape.is_empty() && bits.len() == 1)
                .then(|| crate::vision::onnx::attrs::f16_bits_to_f32(bits[0]))
        };
        let mut i = 0;
        while i < ops.len() {
            let first = &ops[i];
            // Never elide an observable intermediate or a second consumer.
            let winograd = matches!(first.kind, PlannedOpKind::WinogradInputTransform)
                && i + 2 < ops.len()
                && matches!(ops[i + 1].kind, PlannedOpKind::WinogradBatchedGemm)
                && matches!(
                    ops[i + 2].kind,
                    PlannedOpKind::WinogradOutputTransform { .. }
                )
                && first.inputs.len() == 1
                && ops[i + 1].inputs.len() == 2
                && [i, i + 1].into_iter().all(|j| {
                    let op = &ops[j];
                    op.outputs.len() == 1
                        && uses.get(op.outputs[0].as_str()) == Some(&1)
                        && ops[j + 1].inputs.get(usize::from(j == i)) == op.outputs.first()
                });
            let (kernel, inputs) = if winograd {
                let mut inputs = vec![id(&first.inputs[0]), id(&ops[i + 1].inputs[0])];
                i += 2;
                inputs.extend(ops[i].inputs[1..].iter().map(|name| id(name)));
                (Kernel::Winograd, inputs)
            } else if attention(&ops[i..], &uses) {
                i += 2;
                let inputs = vec![
                    id(&first.inputs[0]),
                    id(&first.inputs[1]),
                    id(&ops[i].inputs[1]),
                ];
                (Kernel::Attention, inputs)
            } else if let Some((kernel, skip)) = activation(&ops[i..], &uses, scalar) {
                i += skip;
                (kernel, vec![id(&first.inputs[0])])
            } else {
                (
                    Kernel::Op,
                    first.inputs.iter().map(|name| id(name)).collect(),
                )
            };
            let results = ops[i].outputs.iter().map(|name| id(name)).collect();
            steps.push(Step {
                op: i,
                kernel,
                inputs,
                outputs: results,
                release: Vec::new(),
                expand: Vec::new(),
            });
            i += 1;
        }
        let mut live = vec![false; slots.len()];
        for &out in &outputs {
            live[out] = true;
        }
        for step in steps.iter_mut().rev() {
            for &slot in &step.inputs {
                if !std::mem::replace(&mut live[slot], true) {
                    step.release.push(slot);
                }
            }
        }
        let mut first = vec![None; slots.len()];
        for (i, step) in steps.iter().enumerate().rev() {
            for &slot in &step.inputs {
                first[slot] = Some(i);
            }
        }
        let mut constants = Vec::new();
        let mut weights = Vec::new();
        // Do not multiply the entire widened weight set by every OCR shape bucket.
        let mut remaining = 1024 * 1024;
        let mut ordered: Vec<_> = slots.iter().collect();
        ordered.sort_unstable_by_key(|(_, id)| **id);
        for (&name, &slot) in ordered {
            if graph.constants.contains_key(name) {
                constants.push((slot, name.to_owned()));
            } else if graph.constants_f16.contains_key(name)
                || graph.constants_quant.contains_key(name)
            {
                let count = graph
                    .known_shapes
                    .get(name)
                    .and_then(|s| s.iter().try_fold(1usize, |a, &b| a.checked_mul(b as usize)));
                if count.is_some_and(|n| n <= remaining) {
                    let tensor = expand(graph, name)?;
                    remaining = remaining.saturating_sub(tensor.data.len());
                    weights.push((slot, tensor));
                } else if let Some(idx) = first[slot] {
                    steps[idx].expand.push((slot, name.to_owned()));
                } else {
                    constants.push((slot, name.to_owned()));
                }
            }
        }
        Ok(Self {
            slots: slots.len(),
            weights,
            constants,
            gathers,
            steps,
            outputs,
        })
    }

    pub(super) fn run<'a>(
        &'a self,
        graph: &'a PreparedGraph,
        job: &InferenceJob,
        inputs: &[&'a Tensor],
    ) -> Result<Tensors> {
        let mut data: Vec<Option<Cow<'a, Tensor>>> = vec![None; self.slots];
        for (slot, (name, &x)) in graph.inputs.iter().zip(inputs).enumerate() {
            graph.validate_cpu_input(name, x)?;
            data[slot] = Some(Cow::Borrowed(x));
        }
        for (g, &(src, dst)) in graph.host_gathers.iter().zip(&self.gathers) {
            let index = data[src].as_deref().context("missing CPU gather indices")?;
            let mut shape = index.shape.clone();
            shape.push(g.hidden_dim);
            data[dst] = Some(Cow::Owned(Tensor::new(
                shape,
                g.table.gather_rows(&index.data),
            )?));
        }
        for (slot, t) in &self.weights {
            data[*slot] = Some(Cow::Borrowed(t));
        }
        for (slot, name) in &self.constants {
            let value = match graph.constants.get(name) {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(expand(graph, name)?),
            };
            data[*slot] = Some(value);
        }
        let profile = std::env::var_os("LEGE_INFERENCE_PROFILE").is_some();
        for step in &self.steps {
            job.check_cancelled()?;
            let op = &graph.planned_ops[step.op];
            let start = profile.then(std::time::Instant::now);
            for (slot, name) in &step.expand {
                data[*slot] = Some(Cow::Owned(expand(graph, name)?));
            }
            let mut take_activation_input = || {
                data[step.inputs[0]]
                    .take()
                    .with_context(|| format!("missing activation input at {}", op.name))
            };
            let outputs = match step.kernel {
                Kernel::Op | Kernel::Winograd | Kernel::Attention => {
                    let args = step
                        .inputs
                        .iter()
                        .map(|&i| {
                            data[i]
                                .as_deref()
                                .with_context(|| format!("missing CPU input at {}", op.name))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if matches!(step.kernel, Kernel::Attention) {
                        reference::run_attention(&graph.planned_ops[step.op - 2].kind, &args)
                    } else if matches!(step.kernel, Kernel::Winograd) {
                        reference::run_winograd(&op.kind, &args)
                    } else {
                        reference::run_native_op(&op.kind, &args)
                    }
                    .with_context(|| {
                        format!("CPU inference failed at op {} ({})", step.op, op.name)
                    })?
                }
                Kernel::Softmax { axis } => {
                    vec![reference::softmax::<true>(take_activation_input()?, axis)?]
                }
                Kernel::HardSwish { alpha, beta } => {
                    let mut x = take_activation_input()?.into_owned();
                    map_in_place(&mut x.data, |v| v * (alpha * v + beta).clamp(0., 1.));
                    vec![x]
                }
                Kernel::Gelu {
                    divisor,
                    offset,
                    scale,
                } => {
                    let mut x = take_activation_input()?.into_owned();
                    // Keep the graph's widened constants and order of operations.
                    map_in_place(&mut x.data, |v| {
                        v * (reference::erf(v / divisor) + offset) * scale
                    });
                    vec![x]
                }
            };
            if let Some(start) = start {
                let label = match step.kernel {
                    Kernel::Op | Kernel::Softmax { .. } => op.kind.label(),
                    Kernel::Winograd => "Winograd",
                    Kernel::Attention => "TiledAttention",
                    Kernel::HardSwish { .. } => "FusedHardSwish",
                    Kernel::Gelu { .. } => "FusedGelu",
                };
                eprintln!(
                    "cpu_op {} {} {} {:?} {:?}",
                    step.op,
                    label,
                    start.elapsed().as_micros(),
                    op.input_shapes,
                    op.output_shapes
                );
            }
            ensure!(
                outputs.len() == step.outputs.len(),
                "CPU output count mismatch at {}",
                op.name
            );
            for &slot in &step.release {
                data[slot] = None;
            }
            for (&id, tensor) in step.outputs.iter().zip(outputs) {
                data[id] = Some(Cow::Owned(tensor));
            }
        }
        graph
            .outputs
            .iter()
            .zip(&self.outputs)
            .map(|(name, &idx)| {
                let value = data[idx]
                    .take()
                    .with_context(|| format!("missing CPU graph output {name}"))?
                    .into_owned();
                ensure!(
                    value.data.iter().all(|x| x.is_finite()),
                    "nonfinite CPU graph output {name}"
                );
                Ok((name.clone(), value))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::Policy;
    use ElementwiseKind::{Add, Div, Mul};
    use PlannedOpKind::{Elementwise, Unary};

    fn op(kind: PlannedOpKind, inputs: &[&str], out: &str) -> PlannedOp {
        PlannedOp {
            name: out.into(),
            kind,
            inputs: inputs.iter().map(|&s| s.into()).collect(),
            outputs: vec![out.into()],
            input_shapes: vec![],
            output_shapes: vec![],
        }
    }

    #[test]
    fn native_cpu_attention_preserves_heads_tails_and_visible_scores() {
        let values = |shape: [usize; 4], seed: usize| {
            let data = (0..shape.iter().product())
                .map(|i| ((i * seed % 53) as f32 - 24.) / 17.)
                .collect();
            Tensor::new(shape.to_vec(), data).unwrap()
        };
        let q = values([1, 2, 131, 17], 7);
        let mut graph = PreparedGraph {
            inputs: vec!["q".into()],
            outputs: vec!["out".into()],
            known_shapes: [("q".into(), vec![1, 2, 131, 17])].into(),
            planned_ops: vec![
                op(
                    PlannedOpKind::FusedMatMul {
                        alpha: 0.137,
                        trans_b: false,
                        has_bias: false,
                        has_residual: false,
                        act: Activation::None,
                        out_shape: vec![1, 2, 131, 131],
                    },
                    &["q", "k"],
                    "scores",
                ),
                op(PlannedOpKind::Softmax { axis: 3 }, &["scores"], "weights"),
                op(PlannedOpKind::MatMul, &["weights", "v"], "out"),
            ],
            constants: [
                ("k".into(), values([1, 2, 17, 131], 13)),
                ("v".into(), values([1, 2, 131, 17], 19)),
            ]
            .into(),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: vec![],
        };
        let job = InferenceJob::new(Policy::Cpu).unwrap();
        let verify = |graph: &PreparedGraph, fused| {
            let plan = CpuPlan::compile(graph).unwrap();
            assert_eq!(matches!(plan.steps[0].kernel, Kernel::Attention), fused);
            assert_eq!(
                plan.run(graph, &job, &[&q]).unwrap(),
                graph.run_cpu(&q).unwrap()
            );
        };
        verify(&graph, true);
        for name in ["scores", "weights"] {
            graph.outputs.push(name.into());
            verify(&graph, false);
            graph.outputs.pop();
        }
        graph.planned_ops[1].kind = PlannedOpKind::Softmax { axis: 2 };
        verify(&graph, false);
        graph.planned_ops[1].kind = PlannedOpKind::Softmax { axis: 3 };
        graph
            .constants
            .insert("k".into(), values([1, 1, 17, 131], 13));
        verify(&graph, true);
        graph
            .planned_ops
            .push(op(Elementwise(Add), &["weights", "scores"], "extra"));
        graph.outputs.push("extra".into());
        verify(&graph, false);
    }

    #[test]
    fn native_cpu_softmax_keeps_visible_scores() {
        let x = Tensor::new(vec![2, 3], vec![2., -1., 4., 0., 1., 7.]).unwrap();
        let job = InferenceJob::new(Policy::Cpu).unwrap();
        let mut graph = PreparedGraph {
            inputs: vec!["x".into()],
            outputs: vec!["out".into()],
            known_shapes: [("x".into(), vec![2, 3])].into(),
            planned_ops: vec![
                op(Elementwise(Add), &["x", "x"], "scores"),
                op(PlannedOpKind::Softmax { axis: 1 }, &["scores"], "out"),
            ],
            constants: HashMap::new(),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: vec![],
        };
        let verify = |graph: &PreparedGraph, reuse| {
            let plan = CpuPlan::compile(graph).unwrap();
            assert_eq!(
                matches!(plan.steps[1].kernel, Kernel::Softmax { .. }),
                reuse
            );
            assert_eq!(
                plan.run(graph, &job, &[&x]).unwrap(),
                graph.run_cpu(&x).unwrap()
            );
        };
        verify(&graph, true);
        graph.outputs.push("scores".into());
        verify(&graph, false);
        graph.outputs.pop();
        graph
            .planned_ops
            .push(op(Elementwise(Mul), &["scores", "x"], "residual"));
        graph.outputs.push("residual".into());
        verify(&graph, false);
    }

    #[test]
    fn native_cpu_fuses_only_private_activation_chains() {
        let n = 32771;
        let x = Tensor::new(
            vec![n],
            (0..n).map(|i| (i % 257) as f32 / 16. - 8.).collect(),
        )
        .unwrap();
        let job = InferenceJob::new(Policy::Cpu).unwrap();
        let mut graph = PreparedGraph {
            inputs: vec!["x".into()],
            outputs: vec!["out".into()],
            known_shapes: [("x".into(), vec![n as i64])].into(),
            planned_ops: vec![
                op(
                    Unary(UnaryKind::HardSigmoid {
                        alpha: 0.2,
                        beta: 0.4,
                    }),
                    &["x"],
                    "gate",
                ),
                op(Elementwise(Mul), &["x", "gate"], "y"),
                op(Elementwise(Div), &["y", "d"], "scaled"),
                op(Unary(UnaryKind::Erf), &["scaled"], "erf"),
                op(Elementwise(Add), &["erf", "b"], "shift"),
                op(Elementwise(Mul), &["y", "shift"], "weighted"),
                op(Elementwise(Mul), &["weighted", "c"], "out"),
            ],
            constants: [("b".into(), Tensor::new(vec![], vec![0.85]).unwrap())].into(),
            constants_f16: [
                ("d".into(), (vec![], vec![0x3da8])),
                ("c".into(), (vec![], vec![0x3800])),
            ]
            .into(),
            constants_quant: HashMap::new(),
            host_gathers: vec![],
        };
        let verify = |graph: &PreparedGraph, steps| {
            let plan = CpuPlan::compile(graph).unwrap();
            assert_eq!(plan.steps.len(), steps);
            let expected = graph.run_cpu(&x).unwrap();
            assert_eq!(plan.run(graph, &job, &[&x]).unwrap(), expected);
        };
        verify(&graph, 2);
        graph.outputs.push("gate".into());
        verify(&graph, 3);
        graph
            .planned_ops
            .push(op(Elementwise(Add), &["y", "erf"], "residual"));
        graph.outputs.push("residual".into());
        verify(&graph, 8);
        graph.planned_ops.pop();
        graph.outputs.truncate(1);
        graph.constants.get_mut("b").unwrap().shape = vec![1];
        verify(&graph, 6);
    }
}
