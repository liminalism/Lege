//! ONNX model loading and compatibility reporting.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, bail};

use crate::vision::onnx_pb::{ModelProto, type_proto::Value as TypeValue};

use super::attrs::{DimReport, dim_report, format_shape, tensor_dtype_name};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Nchw,
    Nhwc,
}

pub(crate) struct ModelTarget {
    pub(crate) input_name: &'static str,
    pub(crate) dtype: &'static str,
    #[allow(dead_code)]
    pub(crate) layout: Layout,
    pub(crate) dims: [Option<i64>; 4],
}

pub(crate) const TARGETS: &[ModelTarget] = &[
    ModelTarget {
        input_name: "pp_image",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [Some(1), Some(3), Some(640), Some(640)],
    },
    ModelTarget {
        input_name: "x",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [None, Some(3), Some(224), Some(224)],
    },
    ModelTarget {
        input_name: "image",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [None, Some(3), None, None],
    },
    ModelTarget {
        input_name: "img01_inp",
        dtype: "FLOAT",
        layout: Layout::Nhwc,
        dims: [None, None, None, Some(1)],
    },
    ModelTarget {
        // Stock PP-OCR det exports name this input `x`, which collides with the paddle-rotate target.
        input_name: "pp_det_image",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [None, Some(3), None, None],
    },
    ModelTarget {
        input_name: "pp_rec_image",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [None, Some(3), Some(48), None],
    },
    ModelTarget {
        input_name: "scene_image",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [Some(1), Some(3), None, None],
    },
    ModelTarget {
        input_name: "chroma_histograms",
        dtype: "FLOAT",
        layout: Layout::Nchw,
        dims: [Some(1), Some(4), Some(64), Some(64)],
    },
];

pub(crate) fn match_target(input_name: &str) -> Option<&'static ModelTarget> {
    TARGETS.iter().find(|t| t.input_name == input_name)
}

#[derive(Debug)]
pub(crate) struct ValueReport {
    pub(crate) name: String,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<DimReport>,
}

#[derive(Debug)]
pub(crate) struct ModelReport {
    pub(crate) rejection_reasons: Vec<String>,
}

impl ModelReport {
    pub(crate) fn from_model(model: &ModelProto) -> Result<Self> {
        let graph = if model.has_graph() {
            model.get_graph()
        } else {
            bail!("model has no graph")
        };

        let mut op_histogram = BTreeMap::new();
        for node in graph.get_node() {
            *op_histogram
                .entry(node.get_op_type().to_owned())
                .or_insert(0) += 1;
        }

        let inputs = graph
            .get_input()
            .iter()
            .map(|value| {
                let tensor = match &value.get_field_type().value {
                    Some(TypeValue::TensorType(tensor)) => tensor,
                    _ => bail!("input {} is not a tensor", value.get_name()),
                };
                Ok(ValueReport {
                    name: value.get_name().to_owned(),
                    dtype: tensor_dtype_name(tensor.get_elem_type()).to_owned(),
                    shape: tensor
                        .get_shape()
                        .get_dim()
                        .iter()
                        .map(dim_report)
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        for value in graph.get_output() {
            match &value.get_field_type().value {
                Some(TypeValue::TensorType(_)) => {}
                _ => bail!("output {} is not a tensor", value.get_name()),
            }
        }

        let mut rejection_reasons = Vec::new();
        let matched_target = validate_target_input(&inputs, &mut rejection_reasons);
        validate_op_set(matched_target, &op_histogram, &mut rejection_reasons);

        Ok(Self { rejection_reasons })
    }
}

fn validate_target_input(
    inputs: &[ValueReport],
    rejection_reasons: &mut Vec<String>,
) -> Option<&'static ModelTarget> {
    let matched = inputs
        .iter()
        .find_map(|input| match_target(&input.name).map(|target| (input, target)));
    let Some((input, target)) = matched else {
        let names = TARGETS
            .iter()
            .map(|t| format!("`{}`", t.input_name))
            .collect::<Vec<_>>()
            .join(", ");
        rejection_reasons.push(format!(
            "no input matches a supported model target (expected one of {names})"
        ));
        return None;
    };

    if input.dtype != target.dtype {
        rejection_reasons.push(format!(
            "`{}` must be {}, found {}",
            target.input_name, target.dtype, input.dtype
        ));
    }

    if input.shape.len() != target.dims.len() {
        rejection_reasons.push(format!(
            "`{}` must be rank {}, found {}",
            target.input_name,
            target.dims.len(),
            input.shape.len()
        ));
        return Some(target);
    }

    for (axis, expected) in target.dims.iter().enumerate() {
        if let Some(want) = expected {
            if input.shape[axis] != DimReport::Static(*want) {
                rejection_reasons.push(format!(
                    "`{}` axis {axis} must be {want}, found {}",
                    target.input_name,
                    format_shape(&input.shape)
                ));
            }
        }
    }
    Some(target)
}

fn validate_op_set(
    _target: Option<&'static ModelTarget>,
    op_histogram: &BTreeMap<String, usize>,
    rejection_reasons: &mut Vec<String>,
) {
    let hard_reject = ["QuantizeLinear", "DequantizeLinear", "Range"];
    for op in hard_reject {
        if let Some(count) = op_histogram.get(op) {
            rejection_reasons.push(format!(
                "`{op}` appears {count} time(s); unsupported in prepared bridge artifacts"
            ));
        }
    }

    let supported = BTreeSet::from([
        "AveragePool",
        "Add",
        "Concat",
        "Constant",
        "Conv",
        "Cos",
        "CumSum",
        "DepthToSpace",
        "Div",
        "Erf",
        "Exp",
        "Expand",
        "Flatten",
        "Gather",
        "GatherElements",
        "Gemm",
        "GridSample",
        "GlobalAveragePool",
        "HardSigmoid",
        "HardSwish",
        "Identity",
        "MatMul",
        "Max",
        "MaxPool",
        "Mul",
        "PRelu",
        "Pad",
        "Pow",
        "ReduceMax",
        "ReduceMean",
        "ReduceSum",
        "Relu",
        "Resize",
        "Reshape",
        "Sigmoid",
        "Sin",
        "Slice",
        "Softmax",
        "SpaceToDepth",
        "Split",
        "Sqrt",
        "Sub",
        "Squeeze",
        "Tile",
        "TopK",
        "Transpose",
        "Unsqueeze",
        "Where",
    ]);
    for op in op_histogram.keys() {
        let op = op.as_str();
        if !supported.contains(op)
            && ![
                "Cast",
                "ConstantOfShape",
                "Equal",
                "Gather",
                "Neg",
                "Not",
                "Shape",
                "Squeeze",
                "Unsqueeze",
                // Rejected above with a clearer message; listed so it skips the generic unsupported-op path.
                "Range",
            ]
            .contains(&op)
        {
            rejection_reasons.push(format!("unsupported op `{op}` for v1"));
        }
    }
}
