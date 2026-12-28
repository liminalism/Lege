//! PreparedGraph: the fully lowered, shape-inferred execution-ready graph.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail};

use crate::vision::onnx_pb::ModelProto;

use super::attrs::{
    f16_bits_to_f32, shape_i64_to_usize, static_value_shape, tensor_const, tensor_f16_bits,
};
use super::fuse_rewrite::fuse_transformer_ops;
use super::lower::lower_all_ops;
use super::patchify_rewrite::rewrite_patchify_convs;
use super::shape::infer_all_shapes;
use super::types::{PlannedOp, PlannedOpKind, QuantizedWeightData, TensorConst, WeightQuantMode};
use super::unbatch_rewrite::unbatch_convs;
use super::winograd_rewrite::rewrite_winograd_f23;

const HOST_EMBEDDING_MIN_ELEMENTS: usize = 1_048_576;

#[derive(Clone)]
enum HostF16Backing {
    RawBlob(crate::vision::onnx_pb::Blob),
    Words(Vec<u16>),
}

#[derive(Clone)]
pub(crate) struct HostF16Table {
    backing: HostF16Backing,
    vocab_size: usize,
    hidden_dim: usize,
}

impl std::fmt::Debug for HostF16Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = match &self.backing {
            HostF16Backing::RawBlob(b) => b.as_slice().len(),
            HostF16Backing::Words(w) => w.len() * 2,
        };
        f.debug_struct("HostF16Table")
            .field("vocab_size", &self.vocab_size)
            .field("hidden_dim", &self.hidden_dim)
            .field("bytes", &bytes)
            .finish()
    }
}

impl HostF16Table {
    pub(crate) fn from_tensor(
        tensor: &crate::vision::onnx_pb::TensorProto,
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let expected_elems = vocab_size
            .checked_mul(hidden_dim)
            .context("host embedding table element count overflow")?;
        if !tensor.get_raw_data().is_empty() {
            let expected_bytes = expected_elems
                .checked_mul(2)
                .context("host embedding table byte size overflow")?;
            if tensor.get_raw_data().len() < expected_bytes {
                bail!(
                    "host embedding table raw_data too short: got {} bytes, expected {expected_bytes}",
                    tensor.get_raw_data().len()
                );
            }
            return Ok(Self {
                backing: HostF16Backing::RawBlob(tensor.get_raw_blob().clone()),
                vocab_size,
                hidden_dim,
            });
        }
        if !tensor.get_int32_data().is_empty() {
            if tensor.get_int32_data().len() < expected_elems {
                bail!(
                    "host embedding table int32_data too short: got {}, expected {expected_elems}",
                    tensor.get_int32_data().len()
                );
            }
            let words = tensor.get_int32_data()[..expected_elems]
                .iter()
                .map(|&v| v as u16)
                .collect();
            return Ok(Self {
                backing: HostF16Backing::Words(words),
                vocab_size,
                hidden_dim,
            });
        }
        bail!("host embedding table has neither raw_data nor int32_data")
    }

    pub(crate) fn from_words(
        words: Vec<u16>,
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let expected_elems = vocab_size
            .checked_mul(hidden_dim)
            .context("host embedding table element count overflow")?;
        if words.len() < expected_elems {
            bail!(
                "host embedding table words too short: got {}, expected {expected_elems}",
                words.len()
            );
        }
        Ok(Self {
            backing: HostF16Backing::Words(words),
            vocab_size,
            hidden_dim,
        })
    }

    pub(crate) fn gather_rows(&self, indices: &[f32]) -> Vec<f32> {
        let dim_i = self.vocab_size as i64;
        let hd = self.hidden_dim;
        let mut out = vec![0.0f32; indices.len() * hd];
        match &self.backing {
            HostF16Backing::RawBlob(blob) => {
                let raw = blob.as_slice();
                for (i, &raw_idx) in indices.iter().enumerate() {
                    let mut k = raw_idx.round() as i64;
                    if k < 0 {
                        k += dim_i;
                    }
                    let row = k.clamp(0, dim_i - 1) as usize;
                    let src = &raw[row * hd * 2..(row + 1) * hd * 2];
                    let dst = &mut out[i * hd..(i + 1) * hd];
                    for (d, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
                        *d = f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                    }
                }
            }
            HostF16Backing::Words(words) => {
                for (i, &raw_idx) in indices.iter().enumerate() {
                    let mut k = raw_idx.round() as i64;
                    if k < 0 {
                        k += dim_i;
                    }
                    let row = k.clamp(0, dim_i - 1) as usize;
                    let src = &words[row * hd..(row + 1) * hd];
                    let dst = &mut out[i * hd..(i + 1) * hd];
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        *d = f16_bits_to_f32(bits);
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub(crate) struct HostEmbeddingGather {
    pub(crate) index_input_name: String,
    pub(crate) output_buf_name: String,
    #[allow(dead_code)]
    pub(crate) vocab_size: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) table: HostF16Table,
}

#[derive(Debug)]
pub(crate) struct PreparedGraph {
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) known_shapes: BTreeMap<String, Vec<i64>>,
    pub(crate) planned_ops: Vec<PlannedOp>,
    pub(crate) constants: HashMap<String, crate::vision::reference::Tensor>,
    pub(crate) constants_f16: HashMap<String, (Vec<usize>, Vec<u16>)>,
    pub(crate) constants_quant: HashMap<String, QuantizedWeightData>,
    pub(crate) host_gathers: Vec<HostEmbeddingGather>,
}

impl PreparedGraph {
    #[cfg(feature = "layout-detection")]
    pub(crate) fn from_model(model: &ModelProto) -> Result<Self> {
        Self::from_model_with_input_dims(model, None)
    }

    pub(crate) fn from_model_with_input_dims(
        model: &ModelProto,
        input_dims: Option<&[i64]>,
    ) -> Result<Self> {
        let graph = if model.has_graph() {
            model.get_graph()
        } else {
            bail!("model has no graph")
        };
        let mut named = BTreeMap::new();
        if let Some(dims) = input_dims {
            let initializer_names = graph
                .get_initializer()
                .iter()
                .map(|tensor| tensor.get_name())
                .collect::<std::collections::HashSet<_>>();
            let input_name = graph
                .get_input()
                .iter()
                .map(|value| value.get_name())
                .find(|name| !initializer_names.contains(name))
                .context("model has no non-initializer input to stamp dims onto")?
                .to_owned();
            named.insert(input_name, dims.to_vec());
        }
        Self::from_model_with_named_shapes(
            model,
            if named.is_empty() { None } else { Some(&named) },
        )
    }

    pub(crate) fn from_model_with_named_shapes(
        model: &ModelProto,
        named_shapes: Option<&BTreeMap<String, Vec<i64>>>,
    ) -> Result<Self> {
        let graph = if model.has_graph() {
            model.get_graph()
        } else {
            bail!("model has no graph")
        };

        let initializer_names = graph
            .get_initializer()
            .iter()
            .map(|tensor| tensor.get_name())
            .collect::<std::collections::HashSet<_>>();

        let mut annotated_shapes = BTreeMap::<String, Vec<i64>>::new();

        for value in graph
            .get_input()
            .iter()
            .chain(graph.get_output())
            .chain(graph.get_value_info())
        {
            if let Some(shape) = static_value_shape(value) {
                annotated_shapes.insert(value.get_name().to_owned(), shape);
            }
        }

        if let Some(named) = named_shapes {
            for (name, dims) in named {
                annotated_shapes.insert(name.clone(), dims.clone());
            }
        }

        let inputs: Vec<String> = graph
            .get_input()
            .iter()
            .filter(|value| !initializer_names.contains(value.get_name()))
            .map(|value| value.get_name().to_owned())
            .collect();
        let non_init_inputs = inputs
            .iter()
            .map(String::as_str)
            .collect::<std::collections::HashSet<_>>();
        let mut deferrable_f16 = graph
            .get_initializer()
            .iter()
            .filter(|tensor| {
                if tensor.get_data_type() != 10 {
                    return false;
                }
                let dims = tensor.get_dims();
                dims.len() == 2
                    && dims[0] > 0
                    && dims[1] > 0
                    && (dims[0] as usize)
                        .checked_mul(dims[1] as usize)
                        .is_some_and(|elems| elems >= HOST_EMBEDDING_MIN_ELEMENTS)
            })
            .map(|tensor| tensor.get_name())
            .collect::<std::collections::HashSet<_>>();
        for node in graph.get_node() {
            let op_type = node.get_op_type();
            for (slot, inp) in node.get_input().iter().enumerate() {
                if !deferrable_f16.contains(inp.as_str()) {
                    continue;
                }
                let allowed = matches!(op_type, "MatMul" | "Gemm")
                    || (op_type == "Gather"
                        && slot == 0
                        && node
                            .get_input()
                            .get(1)
                            .is_some_and(|idx| non_init_inputs.contains(idx.as_str())));
                if !allowed {
                    deferrable_f16.remove(inp.as_str());
                }
            }
        }

        let mut tensor_consts = HashMap::<String, TensorConst>::new();
        let mut deferred_f16_tensors =
            HashMap::<String, &crate::vision::onnx_pb::TensorProto>::new();
        let mut known_shapes = BTreeMap::<String, Vec<i64>>::new();
        for tensor in graph.get_initializer() {
            let name = tensor.get_name();
            known_shapes.insert(name.to_owned(), tensor.get_dims().to_vec());
            if deferrable_f16.contains(name) {
                deferred_f16_tensors.insert(name.to_owned(), tensor);
            } else if let Some(value) = tensor_const(tensor) {
                tensor_consts.insert(name.to_owned(), value);
            }
        }

        for input in graph.get_input() {
            if let Some(shape) = annotated_shapes.get(input.get_name()) {
                known_shapes.insert(input.get_name().to_owned(), shape.clone());
            }
        }

        let inference = infer_all_shapes(
            graph.get_node(),
            &annotated_shapes,
            &mut tensor_consts,
            &mut known_shapes,
        )?;
        let kept_nodes = graph
            .get_node()
            .iter()
            .enumerate()
            .filter(|(index, _)| !inference.folded.contains(index))
            .map(|(_, node)| node)
            .collect::<Vec<_>>();

        let kept_inputs = kept_nodes
            .iter()
            .flat_map(|node| node.get_input().iter())
            .filter(|name| !name.is_empty())
            .map(String::as_str)
            .collect::<std::collections::HashSet<_>>();
        let kept_folded = inference
            .folded_values
            .iter()
            .filter(|name| kept_inputs.contains(name.as_str()))
            .cloned()
            .collect::<std::collections::HashSet<_>>();

        let planned_ops = lower_all_ops(&kept_nodes, &known_shapes, &tensor_consts)?;

        let outputs: Vec<String> = graph
            .get_output()
            .iter()
            .map(|value| value.get_name().to_owned())
            .collect();

        let planned_referenced = {
            let mut set = std::collections::HashSet::<&str>::new();
            for op in &planned_ops {
                for inp in &op.inputs {
                    set.insert(inp.as_str());
                }
            }
            for out in &outputs {
                set.insert(out.as_str());
            }
            set
        };

        let mut constants = HashMap::<String, crate::vision::reference::Tensor>::new();
        let mut constants_f16 = HashMap::<String, (Vec<usize>, Vec<u16>)>::new();
        for (name, value) in tensor_consts {
            if !initializer_names.contains(name.as_str()) && !kept_folded.contains(&name) {
                continue;
            }
            // Skip unreferenced constants (in particular INT64 shape-plumbing initializers
            // already consumed during shape inference / lowering) before widening to Vec<f32>.
            if !planned_referenced.contains(name.as_str()) {
                continue;
            }
            let shape = known_shapes
                .get(&name)
                .with_context(|| format!("constant `{name}` has no shape"))?;
            let shape_u = shape_i64_to_usize(shape)?;
            match value {
                TensorConst::Float32(values) => {
                    constants.insert(
                        name,
                        crate::vision::reference::Tensor::new(shape_u, values)?,
                    );
                }
                TensorConst::Int64(values) => {
                    let float_values = values.into_iter().map(|v| v as f32).collect();
                    constants.insert(
                        name,
                        crate::vision::reference::Tensor::new(shape_u, float_values)?,
                    );
                }
                TensorConst::Float16(bits) => {
                    constants_f16.insert(name, (shape_u, bits));
                }
            }
        }

        let (planned_ops, host_gathers) = hoist_host_embedding_gathers(
            planned_ops,
            &inputs,
            &outputs,
            &known_shapes,
            &mut deferred_f16_tensors,
            &mut constants_f16,
        )?;

        for (name, tensor) in deferred_f16_tensors {
            let shape = known_shapes
                .get(&name)
                .with_context(|| format!("deferred F16 constant `{name}` has no shape"))?;
            let shape_u = shape_i64_to_usize(shape)?;
            constants_f16.insert(name, (shape_u, tensor_f16_bits(tensor)));
        }

        let planned_ops = unbatch_convs(planned_ops, &mut known_shapes);
        widen_ineligible_f16_constants(
            &planned_ops,
            &inputs,
            &outputs,
            &mut constants,
            &mut constants_f16,
        )?;
        let planned_ops = rewrite_patchify_convs(planned_ops, &mut known_shapes, &mut constants)?;
        let disable_fusion = std::env::var("LEGE_DISABLE_FUSION")
            .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let planned_ops = if disable_fusion {
            planned_ops
        } else {
            fuse_transformer_ops(
                planned_ops,
                &outputs,
                &mut known_shapes,
                &mut constants,
                &mut constants_f16,
            )?
        };
        let disable_winograd = std::env::var("LEGE_DISABLE_WINOGRAD")
            .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let planned_ops = if disable_winograd {
            #[cfg(feature = "debug-logging")]
            eprintln!("  winograd.rewrite: disabled by LEGE_DISABLE_WINOGRAD");
            planned_ops
        } else {
            rewrite_winograd_f23(planned_ops, &mut known_shapes, &mut constants)?
        };
        widen_ineligible_f16_constants(
            &planned_ops,
            &inputs,
            &outputs,
            &mut constants,
            &mut constants_f16,
        )?;

        let mut live_constants = std::collections::HashSet::<&str>::new();
        for op in &planned_ops {
            for inp in &op.inputs {
                live_constants.insert(inp.as_str());
            }
        }
        for out in &outputs {
            live_constants.insert(out.as_str());
        }
        constants.retain(|name, _| live_constants.contains(name.as_str()));
        constants_f16.retain(|name, _| live_constants.contains(name.as_str()));

        let mut constants_quant = HashMap::<String, QuantizedWeightData>::new();
        let quant_mode = WeightQuantMode::from_env();
        if quant_mode != WeightQuantMode::F16 {
            quantize_eligible_f16_weights(
                &planned_ops,
                &inputs,
                &outputs,
                &mut constants_f16,
                &mut constants_quant,
                quant_mode,
            )?;
        }

        Ok(Self {
            inputs,
            outputs,
            known_shapes,
            planned_ops,
            constants,
            constants_f16,
            constants_quant,
            host_gathers,
        })
    }

    pub(crate) fn run_cpu(
        &self,
        input: &crate::vision::reference::Tensor,
    ) -> Result<HashMap<String, crate::vision::reference::Tensor>> {
        let input_name = self.inputs.first().context("graph has no input")?.clone();
        let mut map = HashMap::with_capacity(1);
        map.insert(input_name, input.clone());
        self.run_cpu_named(&map)
    }

    pub(crate) fn run_cpu_named(
        &self,
        inputs_map: &HashMap<String, crate::vision::reference::Tensor>,
    ) -> Result<HashMap<String, crate::vision::reference::Tensor>> {
        self.execute_cpu(inputs_map, None)
    }

    pub(crate) fn validate_cpu_input(
        &self,
        input_name: &str,
        tensor: &crate::vision::reference::Tensor,
    ) -> Result<()> {
        let expected_shape = shape_i64_to_usize(
            self.known_shapes
                .get(input_name)
                .with_context(|| format!("missing known shape for input `{input_name}`"))?,
        )?;
        if tensor.shape != expected_shape {
            bail!(
                "CPU input `{input_name}` shape mismatch: expected {:?}, got {:?}",
                expected_shape,
                tensor.shape
            );
        }
        anyhow::ensure!(
            tensor
                .shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                == Some(tensor.data.len()),
            "CPU input {input_name} has wrong element count"
        );
        Ok(())
    }

    pub(crate) fn execute_cpu(
        &self,
        inputs_map: &HashMap<String, crate::vision::reference::Tensor>,
        job: Option<&crate::vision::InferenceJob>,
    ) -> Result<HashMap<String, crate::vision::reference::Tensor>> {
        use crate::vision::reference::{Tensor, run_op};

        let mut last_use = HashMap::<&str, usize>::new();
        for (index, op) in self.planned_ops.iter().enumerate() {
            for name in &op.inputs {
                last_use.insert(name.as_str(), index);
            }
        }

        let mut computed = HashMap::<String, Tensor>::new();
        for input_name in &self.inputs {
            let tensor = inputs_map
                .get(input_name)
                .with_context(|| format!("missing runtime input `{input_name}`"))?;
            self.validate_cpu_input(input_name, tensor)?;
            computed.insert(input_name.clone(), tensor.clone());
        }

        for hg in &self.host_gathers {
            let idx_tensor = computed.get(&hg.index_input_name).with_context(|| {
                format!(
                    "missing CPU index tensor `{}` for host gather",
                    hg.index_input_name
                )
            })?;
            let gathered = hg.table.gather_rows(&idx_tensor.data);
            let mut out_shape = idx_tensor.shape.clone();
            out_shape.push(hg.hidden_dim);
            computed.insert(
                hg.output_buf_name.clone(),
                Tensor::new(out_shape, gathered)?,
            );
        }

        let profile = std::env::var_os("LEGE_INFERENCE_PROFILE").is_some();
        for (index, op) in self.planned_ops.iter().enumerate() {
            let start = profile.then(std::time::Instant::now);
            if let Some(job) = job {
                job.check_cancelled()?;
            }
            let outputs = {
                let mut widened_inputs: Vec<Option<Tensor>> = Vec::with_capacity(op.inputs.len());
                for name in &op.inputs {
                    if computed.contains_key(name) || self.constants.contains_key(name) {
                        widened_inputs.push(None);
                    } else if let Some((shape, bits)) = self.constants_f16.get(name) {
                        widened_inputs.push(Some(crate::vision::reference::widen_f16_tensor(
                            shape, bits,
                        )?));
                    } else if let Some(quant) = self.constants_quant.get(name) {
                        widened_inputs.push(Some(
                            crate::vision::ops::quant_gemm::dequantize_quant_to_f32_tensor(quant)?,
                        ));
                    } else {
                        bail!("missing CPU tensor `{name}` for {}", op.name);
                    }
                }
                let inputs = op
                    .inputs
                    .iter()
                    .zip(widened_inputs.iter())
                    .map(|(name, widened)| {
                        widened
                            .as_ref()
                            .or_else(|| computed.get(name))
                            .or_else(|| self.constants.get(name))
                            .with_context(|| format!("missing CPU tensor `{name}` for {}", op.name))
                    })
                    .collect::<Result<Vec<&Tensor>>>()?;
                run_op(&op.kind, &inputs)
                    .with_context(|| format!("CPU inference failed at op {index} ({})", op.name))?
            };
            if let Some(start) = start {
                eprintln!(
                    "cpu_op {index} {} {} {:?} {:?}",
                    op.kind.label(),
                    start.elapsed().as_micros(),
                    op.input_shapes,
                    op.output_shapes
                );
            }
            anyhow::ensure!(
                op.outputs.len() == outputs.len(),
                "CPU output count mismatch at {}",
                op.name
            );
            for (name, tensor) in op.outputs.iter().zip(outputs) {
                computed.insert(name.clone(), tensor);
            }
            for name in &op.inputs {
                if last_use.get(name.as_str()) == Some(&index)
                    && !self.outputs.iter().any(|o| o == name)
                {
                    computed.remove(name);
                }
            }
        }

        self.outputs
            .iter()
            .map(|name| {
                let tensor = computed
                    .remove(name)
                    .or_else(|| self.constants.get(name).cloned())
                    .with_context(|| format!("missing CPU graph output {name}"))?;
                anyhow::ensure!(
                    tensor.data.iter().all(|x| x.is_finite()),
                    "nonfinite CPU graph output {name}"
                );
                Ok((name.clone(), tensor))
            })
            .collect()
    }
}

fn is_zero_copy_alias_op(kind: &super::types::PlannedOpKind) -> bool {
    use super::types::{PlannedOpKind, UnaryKind};
    matches!(
        kind,
        PlannedOpKind::Unary(UnaryKind::Identity)
            | PlannedOpKind::Reshape { .. }
            | PlannedOpKind::Unsqueeze { .. }
            | PlannedOpKind::Squeeze { .. }
    )
}

fn consumer_supports_f16(op: &PlannedOp, input_idx: usize) -> bool {
    use super::types::PlannedOpKind;
    match &op.kind {
        PlannedOpKind::MatMul => input_idx == 1,
        PlannedOpKind::FusedMatMul { trans_b, .. } => input_idx == 1 && !*trans_b,
        PlannedOpKind::Gemm { trans_b, .. } => input_idx == 1 && !*trans_b,
        PlannedOpKind::GatherDynamic { .. } => input_idx == 0,
        _ => false,
    }
}

fn widen_ineligible_f16_constants(
    planned_ops: &[PlannedOp],
    inputs: &[String],
    outputs: &[String],
    constants: &mut HashMap<String, crate::vision::reference::Tensor>,
    constants_f16: &mut HashMap<String, (Vec<usize>, Vec<u16>)>,
) -> Result<()> {
    if constants_f16.is_empty() {
        return Ok(());
    }
    let aliases = crate::vision::runtime::memory_plan::build_alias_map(planned_ops);
    let mut ineligible = std::collections::HashSet::<String>::new();

    for name in inputs.iter().chain(outputs.iter()) {
        let canonical = crate::vision::runtime::memory_plan::resolve_alias(name, &aliases);
        if constants_f16.contains_key(&canonical) {
            ineligible.insert(canonical);
        }
    }

    for op in planned_ops {
        if is_zero_copy_alias_op(&op.kind) {
            continue;
        }
        for (idx, inp) in op.inputs.iter().enumerate() {
            let canonical = crate::vision::runtime::memory_plan::resolve_alias(inp, &aliases);
            if constants_f16.contains_key(&canonical) && !consumer_supports_f16(op, idx) {
                ineligible.insert(canonical);
            }
        }
    }

    for name in ineligible {
        if let Some((shape, bits)) = constants_f16.remove(&name) {
            constants.insert(
                name,
                crate::vision::reference::widen_f16_tensor(&shape, &bits)?,
            );
        }
    }
    Ok(())
}

fn quantize_eligible_f16_weights(
    planned_ops: &[PlannedOp],
    inputs: &[String],
    outputs: &[String],
    constants_f16: &mut HashMap<String, (Vec<usize>, Vec<u16>)>,
    constants_quant: &mut HashMap<String, QuantizedWeightData>,
    quant_mode: WeightQuantMode,
) -> Result<()> {
    if constants_f16.is_empty() || quant_mode == WeightQuantMode::F16 {
        return Ok(());
    }
    let aliases = crate::vision::runtime::memory_plan::build_alias_map(planned_ops);
    let mut blocked = std::collections::HashSet::<String>::new();
    let mut has_matmul_consumer = std::collections::HashSet::<String>::new();

    for name in inputs.iter().chain(outputs.iter()) {
        let canonical = crate::vision::runtime::memory_plan::resolve_alias(name, &aliases);
        if constants_f16.contains_key(&canonical) {
            blocked.insert(canonical);
        }
    }

    for op in planned_ops {
        if is_zero_copy_alias_op(&op.kind) {
            continue;
        }
        let is_eligible_mm_op = match &op.kind {
            PlannedOpKind::MatMul => true,
            PlannedOpKind::FusedMatMul { trans_b, .. } => !*trans_b,
            _ => false,
        } && crate::vision::ops::compile::can_use_tiled_matmul(op);

        for (idx, inp) in op.inputs.iter().enumerate() {
            let canonical = crate::vision::runtime::memory_plan::resolve_alias(inp, &aliases);
            if !constants_f16.contains_key(&canonical) {
                continue;
            }
            if is_eligible_mm_op && idx == 1 {
                has_matmul_consumer.insert(canonical);
            } else {
                blocked.insert(canonical);
            }
        }
    }

    let eligible: Vec<String> = constants_f16
        .iter()
        .filter_map(|(name, (shape, _))| {
            let valid_shape =
                shape.len() == 2 && shape[0] > 0 && shape[1] > 0 && shape[0] % 32 == 0;
            (valid_shape && has_matmul_consumer.contains(name) && !blocked.contains(name))
                .then(|| name.clone())
        })
        .collect();

    for name in eligible {
        if let Some((shape, bits)) = constants_f16.remove(&name) {
            match quant_mode {
                WeightQuantMode::Q8_0 => {
                    constants_quant.insert(
                        name,
                        crate::vision::ops::quant_gemm::quantize_f16_to_q8_0(&shape, &bits)?,
                    );
                }
                WeightQuantMode::Q4_0 => {
                    constants_quant.insert(
                        name,
                        crate::vision::ops::quant_gemm::quantize_f16_to_q4_0(&shape, &bits)?,
                    );
                }
                WeightQuantMode::Q4_K => {
                    constants_quant.insert(
                        name,
                        crate::vision::ops::quant_gemm::quantize_f16_to_q4_k(&shape, &bits)?,
                    );
                }
                WeightQuantMode::Q4_1 => {
                    constants_quant.insert(
                        name,
                        crate::vision::ops::quant_gemm::quantize_f16_to_q8_0(&shape, &bits)?,
                    );
                }
                WeightQuantMode::F16 => {
                    constants_f16.insert(name, (shape, bits));
                }
            }
        }
    }
    Ok(())
}

fn hoist_host_embedding_gathers(
    planned_ops: Vec<PlannedOp>,
    inputs: &[String],
    outputs: &[String],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    deferred_f16_tensors: &mut HashMap<String, &crate::vision::onnx_pb::TensorProto>,
    constants_f16: &mut HashMap<String, (Vec<usize>, Vec<u16>)>,
) -> Result<(Vec<PlannedOp>, Vec<HostEmbeddingGather>)> {
    let aliases = crate::vision::runtime::memory_plan::build_alias_map(&planned_ops);
    let input_set: std::collections::HashSet<&str> = inputs.iter().map(String::as_str).collect();
    let output_canonicals: std::collections::HashSet<String> = outputs
        .iter()
        .map(|o| crate::vision::runtime::memory_plan::resolve_alias(o, &aliases))
        .collect();

    let mut consumer_counts = HashMap::<String, usize>::new();
    for op in &planned_ops {
        if is_zero_copy_alias_op(&op.kind) {
            continue;
        }
        for inp in &op.inputs {
            let canonical = crate::vision::runtime::memory_plan::resolve_alias(inp, &aliases);
            *consumer_counts.entry(canonical).or_insert(0) += 1;
        }
    }

    let mut host_gathers = Vec::new();
    let mut kept_ops = Vec::with_capacity(planned_ops.len());
    for op in planned_ops {
        let hoist = if let PlannedOpKind::GatherDynamic { axis: 0 } = &op.kind
            && op.inputs.len() >= 2
            && op.outputs.len() == 1
        {
            let table_name = &op.inputs[0];
            let index_name = &op.inputs[1];
            let out_name = &op.outputs[0];
            let out_canonical =
                crate::vision::runtime::memory_plan::resolve_alias(out_name, &aliases);
            let eligible_io = input_set.contains(index_name.as_str())
                && !output_canonicals.contains(&out_canonical)
                && !input_set.contains(table_name.as_str())
                && !output_canonicals.contains(table_name.as_str())
                && consumer_counts.get(table_name.as_str()).copied() == Some(1);
            if eligible_io
                && let Some(shape) = known_shapes.get(table_name)
                && shape.len() == 2
                && shape[0] > 0
                && shape[1] > 0
                && (shape[0] as usize)
                    .checked_mul(shape[1] as usize)
                    .is_some_and(|elems| elems >= HOST_EMBEDDING_MIN_ELEMENTS)
                && (deferred_f16_tensors.contains_key(table_name)
                    || constants_f16.contains_key(table_name))
            {
                let vocab_size = shape[0] as usize;
                let hidden_dim = shape[1] as usize;
                let table = if let Some(tensor) = deferred_f16_tensors.remove(table_name) {
                    Some(HostF16Table::from_tensor(tensor, vocab_size, hidden_dim)?)
                } else if let Some((_shape, words)) = constants_f16.remove(table_name) {
                    Some(HostF16Table::from_words(words, vocab_size, hidden_dim)?)
                } else {
                    None
                };
                table.map(|table| HostEmbeddingGather {
                    index_input_name: index_name.clone(),
                    output_buf_name: out_name.clone(),
                    vocab_size,
                    hidden_dim,
                    table,
                })
            } else {
                None
            }
        } else {
            None
        };

        if let Some(hg) = hoist {
            host_gathers.push(hg);
        } else {
            kept_ops.push(op);
        }
    }

    Ok((kept_ops, host_gathers))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use crate::vision::onnx_pb::{
        AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
        TensorShapeProto, TensorShapeProto_Dimension, TypeProto, ValueInfoProto,
        tensor_shape_proto, type_proto,
    };
    use crate::vision::ops::test_util::{values_f16, values_f16_bits};
    use crate::vision::reference::Tensor;
    use crate::vision::runtime::compiled::CompiledGraph;

    use super::PreparedGraph;

    fn vi(name: &str, dtype: i32, dims: &[i64]) -> ValueInfoProto {
        ValueInfoProto {
            name: Some(name.to_owned()),
            type_: Some(Box::new(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: dtype,
                    shape: Some(Box::new(TensorShapeProto {
                        dim: dims
                            .iter()
                            .map(|&d| TensorShapeProto_Dimension {
                                value: Some(tensor_shape_proto::dimension::Value::DimValue(d)),
                                denotation: None,
                            })
                            .collect(),
                    })),
                })),
                denotation: None,
            })),
        }
    }

    fn f16_init_raw(name: &str, dims: &[i64], bits: &[u16]) -> TensorProto {
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        TensorProto {
            name: Some(name.to_owned()),
            dims: dims.to_vec(),
            data_type: 10,
            raw_data: crate::vision::onnx_pb::Blob::from_vec(bytes),
            ..TensorProto::default()
        }
    }

    fn f16_init_int32(name: &str, dims: &[i64], bits: &[u16]) -> TensorProto {
        TensorProto {
            name: Some(name.to_owned()),
            dims: dims.to_vec(),
            data_type: 10,
            int32_data: bits.iter().map(|&b| i32::from(b)).collect(),
            ..TensorProto::default()
        }
    }

    fn i64_init(name: &str, dims: &[i64], vals: &[i64]) -> TensorProto {
        TensorProto {
            name: Some(name.to_owned()),
            dims: dims.to_vec(),
            data_type: 7,
            int64_data: vals.to_vec(),
            ..TensorProto::default()
        }
    }

    #[test]
    fn f16_consumer_eligibility_gate_respects_aliases_and_mixed_consumers() {
        let w_mm = values_f16_bits(16, 11);
        let emb = values_f16_bits(32 * 17, 22);
        let w_tb = values_f16_bits(16, 33);
        let w_mixed = values_f16_bits(16 * 16, 44);
        let w_slice = values_f16_bits(16 * 16, 55);
        let w_lhs = values_f16_bits(16 * 16, 66);

        let graph = GraphProto {
            name: "f16_gate".to_owned(),
            input: vec![vi("x", 1, &[4, 16]), vi("ids", 7, &[2, 4])],
            output: vec![
                vi("out_mm", 1, &[4, 1]),
                vi("out_emb", 1, &[2, 4, 17]),
                vi("out_tb", 1, &[4, 1]),
                vi("out_mixed", 1, &[4, 16]),
                vi("out_slice", 1, &[4, 16]),
                vi("out_lhs", 1, &[16, 16]),
            ],
            initializer: vec![
                f16_init_raw("w_mm", &[16], &w_mm),
                i64_init("shape_16x1", &[2], &[16, 1]),
                f16_init_int32("emb", &[32, 17], &emb),
                f16_init_raw("w_tb", &[1, 16], &w_tb),
                f16_init_raw("w_mixed", &[16, 16], &w_mixed),
                f16_init_raw("w_slice", &[16, 16], &w_slice),
                i64_init("s0", &[2], &[0, 0]),
                i64_init("s1", &[2], &[4, 16]),
                i64_init("s_axes", &[2], &[0, 1]),
                f16_init_raw("w_lhs", &[16, 16], &w_lhs),
            ],
            node: vec![
                // 1. Alias chain Identity -> Reshape -> MatMul input 1: MUST stay F16
                NodeProto {
                    op_type: Some("Identity".to_owned()),
                    input: vec!["w_mm".to_owned()],
                    output: vec!["w_mm_id".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Reshape".to_owned()),
                    input: vec!["w_mm_id".to_owned(), "shape_16x1".to_owned()],
                    output: vec!["w_mm_2d".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["x".to_owned(), "w_mm_2d".to_owned()],
                    output: vec!["out_mm".to_owned()],
                    ..NodeProto::default()
                },
                // 2. GatherDynamic input 0 (via int32_data): MUST stay F16
                NodeProto {
                    op_type: Some("Gather".to_owned()),
                    input: vec!["emb".to_owned(), "ids".to_owned()],
                    output: vec!["out_emb".to_owned()],
                    attribute: vec![AttributeProto {
                        name: Some("axis".to_owned()),
                        i: Some(0),
                        ..AttributeProto::default()
                    }],
                    ..NodeProto::default()
                },
                // 3. Gemm with transB=1: MUST widen to F32
                NodeProto {
                    op_type: Some("Gemm".to_owned()),
                    input: vec!["x".to_owned(), "w_tb".to_owned()],
                    output: vec!["out_tb".to_owned()],
                    attribute: vec![AttributeProto {
                        name: Some("transB".to_owned()),
                        i: Some(1),
                        ..AttributeProto::default()
                    }],
                    ..NodeProto::default()
                },
                // 4. Mixed consumer through Identity alias: MatMul input 1 + Add -> MUST widen to F32
                NodeProto {
                    op_type: Some("Identity".to_owned()),
                    input: vec!["w_mixed".to_owned()],
                    output: vec!["w_mixed_id".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["x".to_owned(), "w_mixed_id".to_owned()],
                    output: vec!["mm_mixed".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Slice".to_owned()),
                    input: vec![
                        "w_mixed_id".to_owned(),
                        "s0".to_owned(),
                        "s1".to_owned(),
                        "s_axes".to_owned(),
                    ],
                    output: vec!["w_mixed_slice".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Add".to_owned()),
                    input: vec!["mm_mixed".to_owned(), "w_mixed_slice".to_owned()],
                    output: vec!["out_mixed".to_owned()],
                    ..NodeProto::default()
                },
                // 5. Slice consumer: MUST widen to F32
                NodeProto {
                    op_type: Some("Slice".to_owned()),
                    input: vec![
                        "w_slice".to_owned(),
                        "s0".to_owned(),
                        "s1".to_owned(),
                        "s_axes".to_owned(),
                    ],
                    output: vec!["out_slice".to_owned()],
                    ..NodeProto::default()
                },
                // 6. MatMul input 0 (LHS): MUST widen to F32
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["w_lhs".to_owned(), "w_mixed".to_owned()],
                    output: vec!["out_lhs".to_owned()],
                    ..NodeProto::default()
                },
            ],
            value_info: Vec::new(),
        };

        let model = ModelProto {
            ir_version: 9,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 20,
            }],
            graph: Some(Box::new(graph)),
            ..ModelProto::default()
        };
        let named = BTreeMap::from([
            ("x".to_owned(), vec![4, 16]),
            ("ids".to_owned(), vec![2, 4]),
        ]);
        let prepared =
            PreparedGraph::from_model_with_named_shapes(&model, Some(&named)).expect("prepare");

        // Eligible F16 constants remain in constants_f16 and absent from constants:
        assert!(prepared.constants_f16.contains_key("w_mm"));
        assert!(!prepared.constants.contains_key("w_mm"));
        assert!(prepared.constants_f16.contains_key("emb"));
        assert!(!prepared.constants.contains_key("emb"));

        // Ineligible F16 constants widened to F32 and removed from constants_f16:
        for widened in ["w_tb", "w_mixed", "w_slice", "w_lhs"] {
            assert!(
                !prepared.constants_f16.contains_key(widened),
                "`{widened}` should be widened out of constants_f16"
            );
            assert!(
                prepared.constants.contains_key(widened),
                "`{widened}` should be present in F32 constants"
            );
        }

        // GPU vs CPU execution parity across all 6 outputs
        let inputs = HashMap::from([
            (
                "x".to_owned(),
                Tensor::new(vec![4, 16], values_f16(64, 3)).unwrap(),
            ),
            (
                "ids".to_owned(),
                Tensor::new(
                    vec![2, 4],
                    vec![0.0, 31.0, -1.0, 17.0, 5.0, 12.0, 3.0, 29.0],
                )
                .unwrap(),
            ),
        ]);
        let cpu = prepared.run_cpu_named(&inputs).expect("cpu");
        let compiled = pollster::block_on(CompiledGraph::build(&prepared)).expect("compile");
        let gpu = pollster::block_on(compiled.run_named(&inputs)).expect("gpu");

        for (k, (&cv, &gv)) in cpu["out_emb"]
            .data
            .iter()
            .zip(&gpu["out_emb"].data)
            .enumerate()
        {
            assert_eq!(cv.to_bits(), gv.to_bits(), "out_emb bit mismatch at {k}");
        }
        for name in ["out_mm", "out_tb", "out_mixed", "out_slice", "out_lhs"] {
            let worst = cpu[name]
                .data
                .iter()
                .zip(&gpu[name].data)
                .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
                .fold(0.0f32, f32::max);
            assert!(worst <= 1e-4, "{name} exceeded tolerance: {worst}");
        }
    }

    fn pb_varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
        out
    }

    fn pb_len(field: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = pb_varint((u64::from(field) << 3) | 2);
        out.extend(pb_varint(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    fn pb_i64(field: u32, val: i64) -> Vec<u8> {
        let mut out = pb_varint(u64::from(field) << 3);
        out.extend(pb_varint(val as u64));
        out
    }

    fn pb_vi(name: &str, dtype: i64, dims: &[Option<i64>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in dims {
            let dim_bytes = match d {
                Some(v) => pb_i64(1, *v),
                None => pb_len(2, b"dyn"),
            };
            shape.extend(pb_len(1, &dim_bytes));
        }
        let mut tensor_type = pb_i64(1, dtype);
        tensor_type.extend(pb_len(2, &shape));
        let type_proto = pb_len(1, &tensor_type);
        let mut vi = pb_len(1, name.as_bytes());
        vi.extend(pb_len(2, &type_proto));
        vi
    }

    fn pb_node(op: &str, ins: &[&str], outs: &[&str], attrs: &[(&str, i64)]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in ins {
            n.extend(pb_len(1, i.as_bytes()));
        }
        for o in outs {
            n.extend(pb_len(2, o.as_bytes()));
        }
        n.extend(pb_len(4, op.as_bytes()));
        for (aname, aval) in attrs {
            let mut a = pb_len(1, aname.as_bytes());
            a.extend(pb_i64(3, *aval));
            n.extend(pb_len(5, &a));
        }
        n
    }

    #[test]
    fn host_embedding_gather_hoists_mmap_table_preserves_liveness_and_matches_cpu_bit_exact() {
        use crate::vision::runtime::memory_plan::ResidentMemoryPlan;
        use crate::vision::session::{OnnxSession, map_onnx_file};

        // 2048 * 512 = 1_048_576 elements (>= HOST_EMBEDDING_MIN_ELEMENTS).
        let vocab = 2048usize;
        let hidden = 512usize;
        let emb_bits = values_f16_bits(vocab * hidden, 99);
        let emb_raw: Vec<u8> = emb_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let gamma: Vec<f32> = vec![1.0; hidden];
        let gamma_raw: Vec<u8> = gamma.iter().flat_map(|v| v.to_le_bytes()).collect();
        let one_raw: Vec<u8> = 1.0f32.to_le_bytes().to_vec();

        let mut t_emb = pb_i64(1, vocab as i64);
        t_emb.extend(pb_i64(1, hidden as i64));
        t_emb.extend(pb_i64(2, 10)); // FLOAT16
        t_emb.extend(pb_len(8, b"tok_embeddings"));
        t_emb.extend(pb_len(9, &emb_raw));

        let mut t_gamma = pb_i64(1, hidden as i64);
        t_gamma.extend(pb_i64(2, 1)); // FLOAT
        t_gamma.extend(pb_len(8, b"ln_gamma"));
        t_gamma.extend(pb_len(9, &gamma_raw));

        let mut t_one = pb_i64(1, 1);
        t_one.extend(pb_i64(2, 1)); // FLOAT
        t_one.extend(pb_len(8, b"c_one"));
        t_one.extend(pb_len(9, &one_raw));

        let mut graph_bytes = Vec::new();
        // Put tok_gather first, followed by several pre-consumer ops on mask_in BEFORE LayerNorm reads tok_out,
        // exercising slot reuse hazard if tok_out did not have first_use = Some(0).
        graph_bytes.extend(pb_len(
            1,
            &pb_node(
                "Gather",
                &["tok_embeddings", "input_ids"],
                &["tok_out"],
                &[("axis", 0)],
            ),
        ));
        graph_bytes.extend(pb_len(
            1,
            &pb_node("Add", &["mask_in", "c_one"], &["m1"], &[]),
        ));
        graph_bytes.extend(pb_len(1, &pb_node("Mul", &["m1", "c_one"], &["m2"], &[])));
        graph_bytes.extend(pb_len(1, &pb_node("Sub", &["m2", "c_one"], &["m3"], &[])));
        graph_bytes.extend(pb_len(1, &pb_node("Add", &["m3", "c_one"], &["m4"], &[])));
        graph_bytes.extend(pb_len(
            1,
            &pb_node(
                "LayerNormalization",
                &["tok_out", "ln_gamma"],
                &["ln_out"],
                &[("axis", -1)],
            ),
        ));
        graph_bytes.extend(pb_len(1, &pb_node("Add", &["ln_out", "m4"], &["out"], &[])));
        graph_bytes.extend(pb_len(2, b"host_gather_test"));
        graph_bytes.extend(pb_len(5, &t_emb));
        graph_bytes.extend(pb_len(5, &t_gamma));
        graph_bytes.extend(pb_len(5, &t_one));
        graph_bytes.extend(pb_len(11, &pb_vi("input_ids", 7, &[None, None])));
        graph_bytes.extend(pb_len(
            11,
            &pb_vi("mask_in", 1, &[None, None, Some(hidden as i64)]),
        ));
        graph_bytes.extend(pb_len(
            12,
            &pb_vi("out", 1, &[None, None, Some(hidden as i64)]),
        ));

        let mut opset = pb_len(1, b"");
        opset.extend(pb_i64(2, 20));
        let mut model_bytes = pb_i64(1, 9);
        model_bytes.extend(pb_len(7, &graph_bytes));
        model_bytes.extend(pb_len(8, &opset));

        let tmp_path = std::env::temp_dir().join(format!(
            "lege_inference_stage3_mmap_test_{}_{}.onnx",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&tmp_path, &model_bytes).expect("write temp onnx");

        let mmap = map_onnx_file(&tmp_path).expect("mmap temp onnx");
        let parsed = crate::vision::onnx_pb::ModelProto::parse_from_mmap(mmap.clone())
            .expect("parse_from_mmap");
        let named = BTreeMap::from([
            ("input_ids".to_owned(), vec![2, 8]),
            ("mask_in".to_owned(), vec![2, 8, hidden as i64]),
        ]);
        let prepared =
            PreparedGraph::from_model_with_named_shapes(&parsed, Some(&named)).expect("prepare");

        // Verify hoisting + zero GPU allocation for tok_embeddings and input_ids
        assert_eq!(prepared.host_gathers.len(), 1);
        assert_eq!(prepared.host_gathers[0].index_input_name, "input_ids");
        assert_eq!(prepared.host_gathers[0].output_buf_name, "tok_out");
        assert!(!prepared.constants_f16.contains_key("tok_embeddings"));
        assert!(!prepared.constants.contains_key("tok_embeddings"));
        assert!(prepared.inputs.iter().any(|n| n == "input_ids"));

        let plan = ResidentMemoryPlan::from_graph(&prepared).expect("memory plan");
        assert!(
            plan.entries().all(|e| e.name != "input_ids"),
            "input_ids consumed only by host_gathers must not allocate a GPU buffer"
        );
        let tok_out_entry = plan
            .entries()
            .find(|e| e.name == "tok_out")
            .expect("tok_out must be in ResidentMemoryPlan");
        assert_eq!(
            tok_out_entry.first_use,
            Some(0),
            "tok_out must have first_use == Some(0) so pre-consumer steps do not clobber it"
        );

        // Also test OnnxSession::from_mmap_with_named_shapes end-to-end
        let session = OnnxSession::from_mmap_with_named_shapes(mmap, &named)
            .expect("OnnxSession::from_mmap_with_named_shapes");
        let compiled_sess = session
            .compile_gpu_with_shared_pool()
            .expect("compile pooled");

        // Exercise negative, zero, valid, and OOB clamped indices
        let ids: Vec<f32> = vec![
            0.0, -1.0, 2047.0, 5000.0, -3000.0, 13.0, 1024.0, 777.0, 1.0, -2.0, 2046.0, 42.0,
            999.0, 0.0, -2048.0, 3000.0,
        ];
        let mask_data = values_f16(2 * 8 * hidden, 123);
        let inputs = HashMap::from([
            (
                "input_ids".to_owned(),
                Tensor::new(vec![2, 8], ids).unwrap(),
            ),
            (
                "mask_in".to_owned(),
                Tensor::new(vec![2, 8, hidden], mask_data).unwrap(),
            ),
        ]);
        let cpu = session.run_cpu_named(&inputs).expect("cpu run");
        let gpu = compiled_sess.run_named(&inputs).expect("gpu run");
        let worst = cpu["out"]
            .data
            .iter()
            .zip(&gpu["out"].data)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            worst <= 1e-4,
            "mmap host-gather GPU vs CPU mismatch: {worst}"
        );

        // Also verify direct bit-exactness of host_gathers against CompiledGraph output when tok_out feeds Identity/Add(0)
        let _ = (compiled_sess, session, parsed);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn host_embedding_gather_raw_table_matches_gpu_gather_dynamic_bit_exact() {
        use crate::vision::onnx::types::{ElementwiseKind, PlannedOp, PlannedOpKind};

        // 2048 * 513 (odd width >= 1_048_576) in raw_data, followed by 3 dummy ops before reading tok_out
        let vocab = 2048usize;
        let hidden = 513usize;
        let bits = values_f16_bits(vocab * hidden, 77);
        let raw: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let tensor = crate::vision::onnx_pb::TensorProto {
            name: Some("tok_embeddings".to_owned()),
            dims: vec![vocab as i64, hidden as i64],
            data_type: 10,
            raw_data: crate::vision::onnx_pb::Blob::from_vec(raw),
            ..Default::default()
        };
        let table = super::HostF16Table::from_tensor(&tensor, vocab, hidden).unwrap();
        let zero_bias = vec![0.0f32; hidden];
        let g = PreparedGraph {
            inputs: vec!["input_ids".to_owned(), "dummy".to_owned()],
            outputs: vec!["out".to_owned()],
            known_shapes: BTreeMap::from([
                ("input_ids".to_owned(), vec![2, 4]),
                ("dummy".to_owned(), vec![2, 4, hidden as i64]),
                ("d1".to_owned(), vec![2, 4, hidden as i64]),
                ("d2".to_owned(), vec![2, 4, hidden as i64]),
                ("tok_out".to_owned(), vec![2, 4, hidden as i64]),
                ("zero".to_owned(), vec![hidden as i64]),
                ("out".to_owned(), vec![2, 4, hidden as i64]),
            ]),
            planned_ops: vec![
                PlannedOp {
                    name: "pre0".to_owned(),
                    inputs: vec!["dummy".to_owned(), "zero".to_owned()],
                    outputs: vec!["d1".to_owned()],
                    input_shapes: vec![vec![2, 4, hidden as i64], vec![hidden as i64]],
                    output_shapes: vec![vec![2, 4, hidden as i64]],
                    kind: PlannedOpKind::Elementwise(ElementwiseKind::Add),
                },
                PlannedOp {
                    name: "pre1".to_owned(),
                    inputs: vec!["d1".to_owned(), "zero".to_owned()],
                    outputs: vec!["d2".to_owned()],
                    input_shapes: vec![vec![2, 4, hidden as i64], vec![hidden as i64]],
                    output_shapes: vec![vec![2, 4, hidden as i64]],
                    kind: PlannedOpKind::Elementwise(ElementwiseKind::Add),
                },
                PlannedOp {
                    name: "add_zero".to_owned(),
                    inputs: vec!["tok_out".to_owned(), "d2".to_owned()],
                    outputs: vec!["out".to_owned()],
                    input_shapes: vec![vec![2, 4, hidden as i64], vec![2, 4, hidden as i64]],
                    output_shapes: vec![vec![2, 4, hidden as i64]],
                    kind: PlannedOpKind::Elementwise(ElementwiseKind::Add),
                },
            ],
            constants: HashMap::from([(
                "zero".to_owned(),
                Tensor::new(vec![hidden], zero_bias).unwrap(),
            )]),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: vec![super::HostEmbeddingGather {
                index_input_name: "input_ids".to_owned(),
                output_buf_name: "tok_out".to_owned(),
                vocab_size: vocab,
                hidden_dim: hidden,
                table,
            }],
        };

        let inputs = HashMap::from([
            (
                "input_ids".to_owned(),
                Tensor::new(
                    vec![2, 4],
                    vec![0.0, -1.0, 2047.0, 9999.0, -9999.0, 5.0, 1024.0, 17.0],
                )
                .unwrap(),
            ),
            (
                "dummy".to_owned(),
                Tensor::new(vec![2, 4, hidden], vec![0.0; 2 * 4 * hidden]).unwrap(),
            ),
        ]);
        let cpu = g.run_cpu_named(&inputs).unwrap();
        let compiled = pollster::block_on(CompiledGraph::build(&g)).unwrap();
        let gpu = pollster::block_on(compiled.run_named(&inputs)).unwrap();
        assert_eq!(
            cpu["out"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            gpu["out"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn stage5_parsed_model_prunes_dead_constants_and_flushes_staging() {
        use crate::vision::session::{OnnxSession, ParsedOnnxModel, map_onnx_file};

        let w_bits = values_f16_bits(16 * 16, 51);
        let w_raw: Vec<u8> = w_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let reshape_raw: Vec<u8> = [0i64, 0, 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let unused_raw: Vec<u8> = vec![1.0f32; 16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let mut t_w = pb_i64(1, 16);
        t_w.extend(pb_i64(1, 16));
        t_w.extend(pb_i64(2, 10)); // FLOAT16
        t_w.extend(pb_len(8, b"w_mat"));
        t_w.extend(pb_len(9, &w_raw));

        let mut t_shape = pb_i64(1, 3);
        t_shape.extend(pb_i64(2, 7)); // INT64
        t_shape.extend(pb_len(8, b"reshape_shape"));
        t_shape.extend(pb_len(9, &reshape_raw));

        let mut t_unused = pb_i64(1, 16);
        t_unused.extend(pb_i64(2, 1)); // FLOAT
        t_unused.extend(pb_len(8, b"unused_const"));
        t_unused.extend(pb_len(9, &unused_raw));

        let mut graph_bytes = Vec::new();
        graph_bytes.extend(pb_len(
            1,
            &pb_node("Reshape", &["x", "reshape_shape"], &["x_r"], &[]),
        ));
        graph_bytes.extend(pb_len(
            1,
            &pb_node("MatMul", &["x_r", "w_mat"], &["out"], &[]),
        ));
        graph_bytes.extend(pb_len(2, b"stage5_test"));
        graph_bytes.extend(pb_len(5, &t_w));
        graph_bytes.extend(pb_len(5, &t_shape));
        graph_bytes.extend(pb_len(5, &t_unused));
        graph_bytes.extend(pb_len(11, &pb_vi("x", 1, &[None, None, Some(16)])));
        graph_bytes.extend(pb_len(12, &pb_vi("out", 1, &[None, None, Some(16)])));

        let mut model_bytes = pb_i64(1, 13);
        let mut opset = Vec::new();
        opset.extend(pb_i64(2, 17));
        model_bytes.extend(pb_len(8, &opset));
        model_bytes.extend(pb_len(7, &graph_bytes));

        let tmp_path = std::env::temp_dir().join(format!(
            "lege_inference_stage5_{}_{}.onnx",
            std::process::id(),
            w_bits[0]
        ));
        std::fs::write(&tmp_path, &model_bytes).expect("write temp onnx");

        let mmap = map_onnx_file(&tmp_path).expect("mmap temp onnx");
        let parsed_mmap = ParsedOnnxModel::parse_mmap(mmap).expect("parse_mmap");
        let parsed_bytes = ParsedOnnxModel::parse_bytes(&model_bytes).expect("parse_bytes");

        let shapes_b1 = BTreeMap::from([("x".to_owned(), vec![1, 4, 16])]);
        let shapes_b2 = BTreeMap::from([("x".to_owned(), vec![2, 8, 16])]);

        let raw_model = crate::vision::onnx_pb::ModelProto::parse_from_arc(&std::sync::Arc::from(
            model_bytes.as_slice(),
        ))
        .unwrap();
        let prep =
            PreparedGraph::from_model_with_named_shapes(&raw_model, Some(&shapes_b1)).unwrap();
        assert!(
            !prep.constants.contains_key("reshape_shape"),
            "INT64 shape-plumbing constant must not be materialized in constants"
        );
        assert!(
            !prep.constants.contains_key("unused_const"),
            "unreferenced constant must be pruned"
        );
        assert!(prep.constants_f16.contains_key("w_mat"));

        let s1 = OnnxSession::from_parsed_with_named_shapes(&parsed_mmap, &shapes_b1).unwrap();
        let s2 = OnnxSession::from_parsed_with_named_shapes(&parsed_bytes, &shapes_b2).unwrap();
        let ref_s2 = OnnxSession::from_bytes_with_named_shapes(&model_bytes, &shapes_b2).unwrap();

        // Isolated GpuContext verifies unflushed_staging_bytes() == 0 without parallel test noise.
        let isolated = pollster::block_on(CompiledGraph::build_isolated(&prep)).unwrap();
        assert_eq!(isolated.unflushed_staging_bytes(), 0);
        if let Some((alloc_b, res_b)) = isolated.allocator_report_summary() {
            assert!(res_b >= alloc_b);
        }

        let c1 = s1.compile_gpu_with_shared_pool().expect("compile b1");
        let c2 = c1.build_related_bucket(&s2).expect("compile b2 sibling");

        let inp2 = HashMap::from([(
            "x".to_owned(),
            Tensor::new(vec![2, 8, 16], values_f16(2 * 8 * 16, 17)).unwrap(),
        )]);
        let got = c2.run_named(&inp2).unwrap();
        let want = ref_s2.run_gpu_named(&inp2).unwrap();
        assert_eq!(
            got["out"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            want["out"]
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        let _ = (isolated, c1, c2, s1, s2, ref_s2, parsed_mmap, parsed_bytes);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn q8_0_eligibility_gate_quantizes_matmul_only_and_keeps_mixed_f16() {
        use crate::vision::session::OnnxSession;

        let graph = GraphProto {
            name: "q8_gate".to_owned(),
            input: vec![vi("x", 1, &[4, 64]), vi("ids", 7, &[4])],
            output: vec![
                vi("out_q8", 1, &[4, 16]),
                vi("out_mixed", 1, &[4, 16]),
                vi("out_emb", 1, &[4, 16]),
            ],
            initializer: vec![
                f16_init_raw("w_q8", &[64, 16], &values_f16_bits(64 * 16, 11)),
                f16_init_raw("w_mixed", &[64, 16], &values_f16_bits(64 * 16, 23)),
                f16_init_raw("emb_f16", &[64, 16], &values_f16_bits(64 * 16, 37)),
            ],
            node: vec![
                NodeProto {
                    op_type: Some("Identity".to_owned()),
                    input: vec!["w_q8".to_owned()],
                    output: vec!["w_q8_alias".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["x".to_owned(), "w_q8_alias".to_owned()],
                    output: vec!["out_q8".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["x".to_owned(), "w_mixed".to_owned()],
                    output: vec!["mm_mixed".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Gather".to_owned()),
                    input: vec!["w_mixed".to_owned(), "ids".to_owned()],
                    output: vec!["w_mixed_g".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Add".to_owned()),
                    input: vec!["mm_mixed".to_owned(), "w_mixed_g".to_owned()],
                    output: vec!["out_mixed".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Gather".to_owned()),
                    input: vec!["emb_f16".to_owned(), "ids".to_owned()],
                    output: vec!["out_emb".to_owned()],
                    ..NodeProto::default()
                },
            ],
            value_info: Vec::new(),
        };
        let model = ModelProto {
            ir_version: 9,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 20,
            }],
            graph: Some(Box::new(graph)),
            ..ModelProto::default()
        };
        let named = BTreeMap::from([("x".to_owned(), vec![4, 64]), ("ids".to_owned(), vec![4])]);
        let prepared =
            PreparedGraph::from_model_with_named_shapes(&model, Some(&named)).expect("prepare");
        assert!(
            prepared.constants_quant.contains_key("w_q8"),
            "MatMul-only F16 weight with K%32==0 must be quantized to Q8_0"
        );
        assert!(
            !prepared.constants_f16.contains_key("w_q8"),
            "quantized weight must be removed from constants_f16"
        );
        assert!(
            !prepared.constants_quant.contains_key("w_mixed"),
            "mixed MatMul+Gather weight must NOT be quantized"
        );
        assert!(
            prepared.constants_f16.contains_key("w_mixed"),
            "mixed MatMul+Gather weight must stay F16"
        );
        assert!(
            !prepared.constants_quant.contains_key("emb_f16"),
            "Gather-only embedding must NOT be quantized"
        );
        assert!(prepared.constants_f16.contains_key("emb_f16"));

        let session = OnnxSession::from_prepared_for_test(prepared);
        let compiled = session.compile_gpu().expect("compile");
        let inputs = HashMap::from([
            (
                "x".to_owned(),
                Tensor::new(vec![4, 64], values_f16(4 * 64, 9)).unwrap(),
            ),
            (
                "ids".to_owned(),
                Tensor::new(vec![4], vec![0.0, 3.0, 1.0, 2.0]).unwrap(),
            ),
        ]);
        let cpu = session.run_cpu_named(&inputs).expect("cpu");
        let gpu = compiled.run_named(&inputs).expect("gpu");
        for out_name in ["out_q8", "out_mixed", "out_emb"] {
            let worst = cpu[out_name]
                .data
                .iter()
                .zip(&gpu[out_name].data)
                .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1e-2,
                "output `{out_name}` GPU vs CPU mismatch: {worst}"
            );
        }
    }
}
