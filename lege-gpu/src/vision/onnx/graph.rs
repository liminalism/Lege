//! PreparedGraph: the fully lowered, shape-inferred execution-ready graph.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail};

use crate::vision::onnx_pb::ModelProto;

use super::attrs::{shape_i64_to_usize, static_value_shape, tensor_const};
use super::fuse_rewrite::fuse_transformer_ops;
use super::lower::lower_all_ops;
use super::patchify_rewrite::rewrite_patchify_convs;
use super::shape::infer_all_shapes;
use super::types::{PlannedOp, TensorConst};
use super::unbatch_rewrite::unbatch_convs;
use super::winograd_rewrite::rewrite_winograd_f23;

#[derive(Debug)]
pub(crate) struct PreparedGraph {
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) known_shapes: BTreeMap<String, Vec<i64>>,
    pub(crate) planned_ops: Vec<PlannedOp>,
    pub(crate) constants: HashMap<String, crate::vision::reference::Tensor>,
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

        let mut tensor_consts = HashMap::<String, TensorConst>::new();
        let mut constants = HashMap::<String, crate::vision::reference::Tensor>::new();
        let mut known_shapes = BTreeMap::<String, Vec<i64>>::new();
        for tensor in graph.get_initializer() {
            known_shapes.insert(tensor.get_name().to_owned(), tensor.get_dims().to_vec());
            if let Some(value) = tensor_const(tensor) {
                let float_values: Vec<f32> = match &value {
                    TensorConst::Float32(values) => values.clone(),
                    TensorConst::Int64(values) => values.iter().map(|&v| v as f32).collect(),
                };
                constants.insert(
                    tensor.get_name().to_owned(),
                    crate::vision::reference::Tensor::new(
                        shape_i64_to_usize(tensor.get_dims())?,
                        float_values,
                    )?,
                );
                tensor_consts.insert(tensor.get_name().to_owned(), value);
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
        for name in &inference.folded_values {
            if constants.contains_key(name) || !kept_inputs.contains(name.as_str()) {
                continue;
            }
            if let Some(cval) = tensor_consts.get(name) {
                let shape = known_shapes
                    .get(name)
                    .with_context(|| format!("folded constant `{name}` has no shape"))?;
                let values: Vec<f32> = match cval {
                    TensorConst::Float32(v) => v.clone(),
                    TensorConst::Int64(v) => v.iter().map(|&x| x as f32).collect(),
                };
                constants.insert(
                    name.clone(),
                    crate::vision::reference::Tensor::new(shape_i64_to_usize(shape)?, values)?,
                );
            }
        }

        let planned_ops = lower_all_ops(&kept_nodes, &known_shapes, &tensor_consts)?;
        let planned_ops = unbatch_convs(planned_ops, &mut known_shapes);
        let planned_ops = rewrite_patchify_convs(planned_ops, &mut known_shapes, &mut constants)?;
        let disable_fusion = std::env::var("LEGE_DISABLE_FUSION")
            .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let planned_ops = if disable_fusion {
            planned_ops
        } else {
            let outputs = graph
                .get_output()
                .iter()
                .map(|value| value.get_name().to_owned())
                .collect::<Vec<_>>();
            fuse_transformer_ops(planned_ops, &outputs, &mut known_shapes, &mut constants)?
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

        Ok(Self {
            inputs: graph
                .get_input()
                .iter()
                .filter(|value| !initializer_names.contains(value.get_name()))
                .map(|value| value.get_name().to_owned())
                .collect(),
            outputs: graph
                .get_output()
                .iter()
                .map(|value| value.get_name().to_owned())
                .collect(),
            known_shapes,
            planned_ops,
            constants,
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
            computed.insert(input_name.clone(), tensor.clone());
        }

        for (index, op) in self.planned_ops.iter().enumerate() {
            let outputs = {
                let inputs = op
                    .inputs
                    .iter()
                    .map(|name| {
                        computed
                            .get(name)
                            .or_else(|| self.constants.get(name))
                            .with_context(|| format!("missing CPU tensor `{name}` for {}", op.name))
                    })
                    .collect::<Result<Vec<&Tensor>>>()?;
                run_op(&op.kind, &inputs)
                    .with_context(|| format!("CPU reference failed at {}", op.name))?
            };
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

        Ok(self
            .outputs
            .iter()
            .filter_map(|name| computed.remove(name).map(|t| (name.clone(), t)))
            .collect())
    }
}
