//! Shape-plumbing constant folding: once concrete input dims are injected, size subgraphs of
//! dynamic-resolution models (paddle-deskew, sauvola) fold to constants. A node folds only when
//! every data input is constant (`Shape` always folds); `Concat`/`Slice`/`Cast`/`Split`/`Unsqueeze`
//! on real feature maps stay compute ops. The caller promotes folded float constants a kept op reads.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail};

use crate::vision::onnx_pb::NodeProto;

use super::attrs::{
    attr_f32, attr_i64, attr_i64s, attr_tensor, f16_bits_to_f32, normalize_axis, normalize_index,
    tensor_const,
};
use super::types::TensorConst;

pub(crate) struct Folded {
    pub(crate) name: String,
    pub(crate) value: TensorConst,
    pub(crate) shape: Vec<i64>,
}

fn is_foldable_op(op: &str) -> bool {
    matches!(
        op,
        "Constant"
            | "Shape"
            | "Cast"
            | "Slice"
            | "Concat"
            | "Split"
            | "Gather"
            | "Unsqueeze"
            | "Squeeze"
            | "Neg"
            | "Abs"
            | "Not"
            | "Equal"
            | "Less"
            | "LessOrEqual"
            | "Greater"
            | "GreaterOrEqual"
            | "And"
            | "Or"
            | "ConstantOfShape"
            | "Range"
            | "Reshape"
            | "Add"
            | "Sub"
            | "Mul"
            | "Div"
            | "Min"
            | "Max"
    )
}

pub(crate) fn try_fold(
    node: &NodeProto,
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
) -> Result<Option<Vec<Folded>>> {
    let op = node.get_op_type();
    if !is_foldable_op(op) {
        return Ok(None);
    }
    validate_fold_arity(node)?;
    if op == "Constant" {
        return Ok(Some(vec![fold_constant(node)?]));
    }
    if op == "Shape" {
        return Ok(Some(fold_shape(node, known_shapes)?));
    }

    let inputs = node
        .get_input()
        .iter()
        .filter(|name| !name.is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>();
    if !inputs.iter().all(|name| tensor_consts.contains_key(*name)) {
        return Ok(None);
    }
    let outputs = node
        .get_output()
        .iter()
        .filter(|name| !name.is_empty())
        .cloned()
        .collect::<Vec<_>>();

    let folded = match op {
        "Cast" => vec![fold_cast(
            node,
            &inputs,
            known_shapes,
            tensor_consts,
            &outputs,
        )?],
        "Slice" => {
            if known_shapes.get(inputs[0]).is_some_and(|s| s.len() != 1) {
                return Ok(None);
            }
            vec![fold_slice(&inputs, tensor_consts, &outputs)?]
        }
        "Concat" => vec![fold_concat(&inputs, tensor_consts, &outputs)?],
        "Split" => fold_split(node, &inputs, known_shapes, tensor_consts, &outputs)?,
        "Gather" => vec![fold_gather(
            node,
            &inputs,
            known_shapes,
            tensor_consts,
            &outputs,
        )?],
        "Unsqueeze" => vec![fold_unsqueeze(
            node,
            &inputs,
            known_shapes,
            tensor_consts,
            &outputs,
        )?],
        "Squeeze" => vec![fold_squeeze(
            node,
            &inputs,
            known_shapes,
            tensor_consts,
            &outputs,
        )?],
        "Neg" => vec![fold_neg(&inputs, known_shapes, tensor_consts, &outputs)?],
        "Abs" => vec![fold_abs(&inputs, known_shapes, tensor_consts, &outputs)?],
        "Not" => vec![fold_not(&inputs, known_shapes, tensor_consts, &outputs)?],
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" | "And" | "Or" => {
            vec![fold_compare(op, &inputs, tensor_consts, &outputs)?]
        }
        "ConstantOfShape" => vec![fold_constant_of_shape(
            node,
            &inputs,
            tensor_consts,
            &outputs,
        )?],
        "Range" => vec![fold_range(&inputs, tensor_consts, &outputs)?],
        "Reshape" => vec![fold_reshape(
            &inputs,
            known_shapes,
            tensor_consts,
            &outputs,
        )?],
        "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" => {
            vec![fold_binary(
                op,
                &inputs,
                known_shapes,
                tensor_consts,
                &outputs,
            )?]
        }
        _ => return Ok(None),
    };
    Ok(Some(folded))
}

fn validate_fold_arity(node: &NodeProto) -> Result<()> {
    let op = node.get_op_type();
    let required_inputs = match op {
        "Constant" => 0,
        "Shape" | "Cast" | "Concat" | "Split" | "Unsqueeze" | "Squeeze" | "Neg" | "Abs" | "Not"
        | "ConstantOfShape" => 1,
        "Gather" | "Reshape" | "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual"
        | "And" | "Or" | "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" => 2,
        "Slice" | "Range" => 3,
        _ => return Ok(()),
    };
    if node.get_input().len() < required_inputs
        || node.get_input()[..required_inputs]
            .iter()
            .any(String::is_empty)
    {
        bail!("shape-fold {op} is missing a required input");
    }
    if node.get_output().iter().all(String::is_empty) {
        bail!("shape-fold {op} has no non-empty output");
    }
    Ok(())
}

fn fold_shape(node: &NodeProto, known_shapes: &BTreeMap<String, Vec<i64>>) -> Result<Vec<Folded>> {
    let input = &node.get_input()[0];
    let shape = known_shapes
        .get(input)
        .with_context(|| format!("Shape input `{input}` has no known shape"))?;
    let rank = shape.len() as i64;
    let norm = |value: i64| (if value < 0 { value + rank } else { value }).clamp(0, rank);
    let start = norm(attr_i64(node, "start").unwrap_or(0));
    let end = norm(attr_i64(node, "end").unwrap_or(rank));
    let values = if start <= end {
        shape[start as usize..end as usize].to_vec()
    } else {
        Vec::new()
    };
    Ok(vec![Folded {
        name: node.get_output()[0].clone(),
        shape: vec![values.len() as i64],
        value: TensorConst::Int64(values),
    }])
}

fn fold_cast(
    node: &NodeProto,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let to = attr_i64(node, "to").context("Cast missing `to` attribute")?;
    let source = &tensor_consts[inputs[0]];
    let value = match to {
        1 | 10 | 11 | 16 => TensorConst::Float32(as_f32(source)),
        2 | 3 | 4 | 5 | 6 | 7 | 9 | 12 | 13 => TensorConst::Int64(as_i64(source)),
        other => bail!("shape-fold Cast to dtype {other} is not supported"),
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape: shape_of(inputs[0], known_shapes, &value),
        value,
    })
}

fn fold_slice(
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let data = as_i64(&tensor_consts[inputs[0]]);
    let dim = data.len() as i64;
    let starts = as_i64(&tensor_consts[inputs[1]]);
    let ends = as_i64(&tensor_consts[inputs[2]]);
    let axes = inputs.get(3).map(|name| as_i64(&tensor_consts[*name]));
    let steps = inputs.get(4).map(|name| as_i64(&tensor_consts[*name]));
    if starts.len() != 1 || ends.len() != 1 {
        bail!("shape-fold Slice only supports a single rank-1 slice range");
    }
    if let Some(axes) = &axes {
        let axis = *axes.first().unwrap_or(&0);
        if axis != 0 && axis != -1 {
            bail!("shape-fold Slice only supports axis 0 on rank-1 data");
        }
    }
    let step = steps.and_then(|s| s.first().copied()).unwrap_or(1);
    if step <= 0 {
        bail!("shape-fold Slice only supports positive steps");
    }
    let start = normalize_index(starts[0], dim);
    let end = normalize_index(ends[0], dim);
    let mut values = Vec::new();
    let mut index = start;
    while index < end {
        values.push(data[index as usize]);
        let Some(next) = index.checked_add(step) else {
            break;
        };
        index = next;
    }
    Ok(Folded {
        name: outputs[0].clone(),
        shape: vec![values.len() as i64],
        value: TensorConst::Int64(values),
    })
}

fn fold_concat(
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let any_float = inputs.iter().any(|name| {
        matches!(
            tensor_consts[*name],
            TensorConst::Float32(_) | TensorConst::Float16(_)
        )
    });
    let value = if any_float {
        let mut values = Vec::new();
        for name in inputs {
            values.extend(as_f32(&tensor_consts[*name]));
        }
        TensorConst::Float32(values)
    } else {
        let mut values = Vec::new();
        for name in inputs {
            values.extend(as_i64(&tensor_consts[*name]));
        }
        TensorConst::Int64(values)
    };
    let len = const_len(&value) as i64;
    Ok(Folded {
        name: outputs[0].clone(),
        shape: vec![len],
        value,
    })
}

fn fold_split(
    node: &NodeProto,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Vec<Folded>> {
    let data = as_i64(&tensor_consts[inputs[0]]);
    let rank = known_shapes.get(inputs[0]).map(Vec::len).unwrap_or(1);
    if normalize_axis(attr_i64(node, "axis").unwrap_or(0), rank)? != 0 || rank > 1 {
        bail!("shape-fold Split only supports axis 0 on rank-1 data");
    }
    let sizes = if inputs.len() > 1 {
        as_i64(&tensor_consts[inputs[1]])
    } else if let Some(split) = attr_i64s(node, "split") {
        split
    } else {
        let count = outputs.len() as i64;
        if count == 0 || data.len() as i64 % count != 0 {
            bail!("shape-fold Split cannot divide rank-1 data evenly");
        }
        vec![data.len() as i64 / count; outputs.len()]
    };
    if sizes.len() != outputs.len() {
        bail!("shape-fold Split size count does not match outputs");
    }
    if sizes.iter().any(|size| *size < 0) {
        bail!("shape-fold Split sizes must be non-negative");
    }
    let mut folded = Vec::with_capacity(outputs.len());
    let mut offset = 0usize;
    for (out, size) in outputs.iter().zip(sizes) {
        let size = usize::try_from(size).context("shape-fold Split size exceeds usize")?;
        let end = offset
            .checked_add(size)
            .filter(|end| *end <= data.len())
            .context("shape-fold Split sizes exceed input length")?;
        folded.push(Folded {
            name: out.clone(),
            shape: vec![size as i64],
            value: TensorConst::Int64(data[offset..end].to_vec()),
        });
        offset = end;
    }
    if offset != data.len() {
        bail!("shape-fold Split sizes do not cover the input");
    }
    Ok(folded)
}

fn fold_gather(
    node: &NodeProto,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let rank = known_shapes.get(inputs[0]).map(Vec::len).unwrap_or(1);
    if normalize_axis(attr_i64(node, "axis").unwrap_or(0), rank.max(1))? != 0 || rank > 1 {
        bail!("shape-fold Gather only supports axis 0 on rank-1 data");
    }
    let data = as_i64(&tensor_consts[inputs[0]]);
    let dim = data.len() as i64;
    if dim == 0 && !as_i64(&tensor_consts[inputs[1]]).is_empty() {
        bail!("shape-fold Gather cannot index an empty tensor");
    }
    let indices = as_i64(&tensor_consts[inputs[1]]);
    let gathered = indices
        .iter()
        .map(|index| {
            let resolved = if *index < 0 {
                index.saturating_add(dim)
            } else {
                *index
            };
            if resolved < 0 || resolved >= dim {
                bail!("shape-fold Gather index {index} is out of bounds for {dim}");
            }
            Ok(data[resolved as usize])
        })
        .collect::<Result<Vec<_>>>()?;
    let indices_rank = known_shapes.get(inputs[1]).map(Vec::len).unwrap_or(0);
    let shape = if indices_rank == 0 {
        Vec::new()
    } else {
        vec![gathered.len() as i64]
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape,
        value: TensorConst::Int64(gathered),
    })
}

fn fold_unsqueeze(
    node: &NodeProto,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = tensor_consts[inputs[0]].clone();
    let mut shape = known_shapes
        .get(inputs[0])
        .cloned()
        .unwrap_or_else(|| vec![const_len(&value) as i64]);
    let axes = fold_axes(node, inputs, tensor_consts, 1)?;
    let new_rank = shape
        .len()
        .checked_add(axes.len())
        .context("shape-fold Unsqueeze rank overflow")?;
    let mut axes = axes
        .into_iter()
        .map(|axis| {
            let axis = if axis < 0 {
                axis + new_rank as i64
            } else {
                axis
            };
            if axis < 0 || axis >= new_rank as i64 {
                bail!("shape-fold Unsqueeze axis {axis} is out of range");
            }
            Ok(axis as usize)
        })
        .collect::<Result<Vec<_>>>()?;
    axes.sort_unstable();
    if axes.windows(2).any(|pair| pair[0] == pair[1]) {
        bail!("shape-fold Unsqueeze axes must be unique");
    }
    for axis in axes {
        shape.insert(axis, 1);
    }
    Ok(Folded {
        name: outputs[0].clone(),
        shape,
        value,
    })
}

fn fold_squeeze(
    node: &NodeProto,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = tensor_consts[inputs[0]].clone();
    let shape = known_shapes
        .get(inputs[0])
        .cloned()
        .unwrap_or_else(|| vec![const_len(&value) as i64]);
    let shape = if inputs.len() > 1 || node.get_attribute().iter().any(|a| a.get_name() == "axes") {
        let axes = fold_axes(node, inputs, tensor_consts, 1)?
            .into_iter()
            .map(|axis| normalize_axis(axis, shape.len()))
            .collect::<Result<Vec<_>>>()?;
        if axes.iter().any(|axis| shape[*axis] != 1) {
            bail!("shape-fold Squeeze can only remove dimensions of size 1");
        }
        shape
            .into_iter()
            .enumerate()
            .filter_map(|(axis, dim)| (!axes.contains(&axis)).then_some(dim))
            .collect()
    } else {
        shape.into_iter().filter(|dim| *dim != 1).collect()
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape,
        value,
    })
}

fn fold_neg(
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = match &tensor_consts[inputs[0]] {
        TensorConst::Int64(values) => TensorConst::Int64(
            values
                .iter()
                .map(|value| value.checked_neg().context("shape-fold Neg overflow"))
                .collect::<Result<Vec<_>>>()?,
        ),
        TensorConst::Float32(values) => TensorConst::Float32(values.iter().map(|v| -v).collect()),
        TensorConst::Float16(bits) => {
            TensorConst::Float16(bits.iter().map(|&b| b ^ 0x8000).collect())
        }
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape: shape_of(inputs[0], known_shapes, &value),
        value,
    })
}

fn fold_not(
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = TensorConst::Int64(
        as_i64(&tensor_consts[inputs[0]])
            .iter()
            .map(|v| (*v == 0) as i64)
            .collect(),
    );
    Ok(Folded {
        name: outputs[0].clone(),
        shape: shape_of(inputs[0], known_shapes, &value),
        value,
    })
}

fn fold_constant(node: &NodeProto) -> Result<Folded> {
    let out_name = node
        .get_output()
        .iter()
        .find(|s| !s.is_empty())
        .cloned()
        .context("Constant node has no output")?;
    if let Some(tensor) = attr_tensor(node, "value") {
        let shape = tensor.get_dims().to_vec();
        let value = tensor_const(tensor).context("unsupported Constant tensor dtype")?;
        return Ok(Folded {
            name: out_name,
            shape,
            value,
        });
    }
    if let Some(v) = attr_f32(node, "value_float") {
        return Ok(Folded {
            name: out_name,
            shape: Vec::new(),
            value: TensorConst::Float32(vec![v]),
        });
    }
    if let Some(v) = attr_i64(node, "value_int") {
        return Ok(Folded {
            name: out_name,
            shape: Vec::new(),
            value: TensorConst::Int64(vec![v]),
        });
    }
    if let Some(vs) = attr_i64s(node, "value_ints") {
        let len = vs.len() as i64;
        return Ok(Folded {
            name: out_name,
            shape: vec![len],
            value: TensorConst::Int64(vs),
        });
    }
    if let Some(attr) = node
        .get_attribute()
        .iter()
        .find(|a| a.get_name() == "value_floats")
    {
        let vs = attr.floats.clone();
        let len = vs.len() as i64;
        return Ok(Folded {
            name: out_name,
            shape: vec![len],
            value: TensorConst::Float32(vs),
        });
    }
    bail!("Constant node `{out_name}` has no supported value attribute")
}

fn fold_abs(
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = match &tensor_consts[inputs[0]] {
        TensorConst::Int64(values) => TensorConst::Int64(
            values
                .iter()
                .map(|v| v.checked_abs().context("shape-fold Abs overflow"))
                .collect::<Result<Vec<_>>>()?,
        ),
        TensorConst::Float32(values) => {
            TensorConst::Float32(values.iter().map(|v| v.abs()).collect())
        }
        TensorConst::Float16(bits) => {
            TensorConst::Float16(bits.iter().map(|&b| b & 0x7fff).collect())
        }
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape: shape_of(inputs[0], known_shapes, &value),
        value,
    })
}

fn fold_range(
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let any_float = inputs.iter().any(|name| {
        matches!(
            tensor_consts[*name],
            TensorConst::Float32(_) | TensorConst::Float16(_)
        )
    });
    if any_float {
        let start = *as_f32(&tensor_consts[inputs[0]])
            .first()
            .context("Range start is empty")?;
        let limit = *as_f32(&tensor_consts[inputs[1]])
            .first()
            .context("Range limit is empty")?;
        let delta = *as_f32(&tensor_consts[inputs[2]])
            .first()
            .context("Range delta is empty")?;
        if !start.is_finite() || !limit.is_finite() || !delta.is_finite() || delta == 0.0 {
            bail!("Range float parameters must be finite and non-zero");
        }
        let raw_n = ((limit - start) / delta).ceil();
        let n = if raw_n <= 0.0 {
            0usize
        } else {
            if raw_n > 1_000_000.0 {
                bail!("Range count exceeds 1_000_000");
            }
            raw_n as usize
        };
        let values = (0..n).map(|i| start + (i as f32) * delta).collect();
        Ok(Folded {
            name: outputs[0].clone(),
            shape: vec![n as i64],
            value: TensorConst::Float32(values),
        })
    } else {
        let start = *as_i64(&tensor_consts[inputs[0]])
            .first()
            .context("Range start is empty")?;
        let limit = *as_i64(&tensor_consts[inputs[1]])
            .first()
            .context("Range limit is empty")?;
        let delta = *as_i64(&tensor_consts[inputs[2]])
            .first()
            .context("Range delta is empty")?;
        if delta == 0 {
            bail!("Range integer delta cannot be zero");
        }
        let mut values = Vec::new();
        let mut cur = start;
        while (delta > 0 && cur < limit) || (delta < 0 && cur > limit) {
            if values.len() >= 1_000_000 {
                bail!("Range count exceeds 1_000_000");
            }
            values.push(cur);
            match cur.checked_add(delta) {
                Some(next) => cur = next,
                None => break,
            }
        }
        Ok(Folded {
            name: outputs[0].clone(),
            shape: vec![values.len() as i64],
            value: TensorConst::Int64(values),
        })
    }
}

fn fold_compare(
    op: &str,
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let any_float = matches!(
        tensor_consts[inputs[0]],
        TensorConst::Float32(_) | TensorConst::Float16(_)
    ) || matches!(
        tensor_consts[inputs[1]],
        TensorConst::Float32(_) | TensorConst::Float16(_)
    );
    if any_float {
        let lhs = as_f32(&tensor_consts[inputs[0]]);
        let rhs = as_f32(&tensor_consts[inputs[1]]);
        if lhs.is_empty() != rhs.is_empty() {
            bail!("shape-fold {op} cannot broadcast an empty and non-empty tensor");
        }
        if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
            bail!("shape-fold {op} requires equal lengths or a scalar operand");
        }
        let len = lhs.len().max(rhs.len());
        let at = |v: &[f32], idx: usize| if v.len() == 1 { v[0] } else { v[idx] };
        let values = (0..len)
            .map(|i| {
                let (a, b) = (at(&lhs, i), at(&rhs, i));
                let r = match op {
                    "Equal" => a == b,
                    "Less" => a < b,
                    "LessOrEqual" => a <= b,
                    "Greater" => a > b,
                    "GreaterOrEqual" => a >= b,
                    "And" => a != 0.0 && b != 0.0,
                    _ => a != 0.0 || b != 0.0,
                };
                i64::from(r)
            })
            .collect::<Vec<_>>();
        return Ok(Folded {
            name: outputs[0].clone(),
            shape: vec![len as i64],
            value: TensorConst::Int64(values),
        });
    }
    let lhs = as_i64(&tensor_consts[inputs[0]]);
    let rhs = as_i64(&tensor_consts[inputs[1]]);
    if lhs.is_empty() != rhs.is_empty() {
        bail!("shape-fold {op} cannot broadcast an empty and non-empty tensor");
    }
    let len = lhs.len().max(rhs.len());
    let at = |values: &[i64], index: usize| {
        if values.len() == 1 {
            values[0]
        } else {
            values[index]
        }
    };
    if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
        bail!("shape-fold {op} requires equal lengths or a scalar operand");
    }
    let values = (0..len)
        .map(|index| {
            let (a, b) = (at(&lhs, index), at(&rhs, index));
            let r = match op {
                "Equal" => a == b,
                "Less" => a < b,
                "LessOrEqual" => a <= b,
                "Greater" => a > b,
                "GreaterOrEqual" => a >= b,
                "And" => a != 0 && b != 0,
                _ => a != 0 || b != 0,
            };
            i64::from(r)
        })
        .collect::<Vec<_>>();
    Ok(Folded {
        name: outputs[0].clone(),
        shape: vec![len as i64],
        value: TensorConst::Int64(values),
    })
}

fn fold_constant_of_shape(
    node: &NodeProto,
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let shape = as_i64(&tensor_consts[inputs[0]]);
    if shape.iter().any(|dim| *dim < 0) {
        bail!("ConstantOfShape shape has negative dims: {shape:?}");
    }
    let count = shape.iter().try_fold(1i64, |count, dim| {
        count
            .checked_mul(*dim)
            .context("ConstantOfShape element count overflow")
    })?;
    let count = usize::try_from(count).context("ConstantOfShape element count exceeds usize")?;
    let fill_f32 = |fill: f32| -> Result<Vec<f32>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .context("ConstantOfShape allocation failed")?;
        values.resize(count, fill);
        Ok(values)
    };
    let fill_i64 = |fill: i64| -> Result<Vec<i64>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .context("ConstantOfShape allocation failed")?;
        values.resize(count, fill);
        Ok(values)
    };
    let value = match attr_tensor(node, "value").and_then(tensor_const) {
        Some(TensorConst::Float32(values)) => {
            TensorConst::Float32(fill_f32(values.first().copied().unwrap_or(0.0))?)
        }
        Some(TensorConst::Float16(bits)) => {
            let fill = bits.first().copied().unwrap_or(0);
            let mut values = Vec::new();
            values
                .try_reserve_exact(count)
                .context("ConstantOfShape allocation failed")?;
            values.resize(count, fill);
            TensorConst::Float16(values)
        }
        Some(TensorConst::Int64(values)) => {
            TensorConst::Int64(fill_i64(values.first().copied().unwrap_or(0))?)
        }
        None => TensorConst::Float32(fill_f32(0.0)?),
    };
    Ok(Folded {
        name: outputs[0].clone(),
        shape,
        value,
    })
}

fn fold_reshape(
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let value = tensor_consts[inputs[0]].clone();
    let input_shape = known_shapes
        .get(inputs[0])
        .cloned()
        .unwrap_or_else(|| vec![const_len(&value) as i64]);
    let target = super::shape::infer_reshape(&input_shape, &as_i64(&tensor_consts[inputs[1]]))?;
    Ok(Folded {
        name: outputs[0].clone(),
        shape: target,
        value,
    })
}

fn fold_binary(
    op: &str,
    inputs: &[&str],
    known_shapes: &BTreeMap<String, Vec<i64>>,
    tensor_consts: &HashMap<String, TensorConst>,
    outputs: &[String],
) -> Result<Folded> {
    let lhs = &tensor_consts[inputs[0]];
    let rhs = &tensor_consts[inputs[1]];
    let any_float = matches!(lhs, TensorConst::Float32(_) | TensorConst::Float16(_))
        || matches!(rhs, TensorConst::Float32(_) | TensorConst::Float16(_));
    let (la, ra) = (as_i64(lhs), as_i64(rhs));
    let len = la.len().max(ra.len());
    if la.is_empty() != ra.is_empty() {
        bail!("shape-fold {op} cannot broadcast an empty and non-empty tensor");
    }
    if la.len() != ra.len() && la.len() != 1 && ra.len() != 1 {
        bail!("shape-fold {op} requires equal lengths or a scalar operand");
    }
    let pick = |values: &[i64], index: usize| {
        if values.len() == 1 {
            values[0]
        } else {
            values[index]
        }
    };
    if op == "Div" && !any_float && (0..len).any(|i| pick(&ra, i) == 0) {
        bail!("shape-fold integer Div by zero");
    }
    let value = if any_float {
        let (lf, rf) = (as_f32(lhs), as_f32(rhs));
        let pickf = |values: &[f32], index: usize| {
            if values.len() == 1 {
                values[0]
            } else {
                values[index]
            }
        };
        let values = (0..len)
            .map(|i| {
                let (a, b) = (pickf(&lf, i), pickf(&rf, i));
                match op {
                    "Add" => a + b,
                    "Sub" => a - b,
                    "Mul" => a * b,
                    "Min" => a.min(b),
                    "Max" => a.max(b),
                    _ => a / b,
                }
            })
            .collect();
        TensorConst::Float32(values)
    } else {
        let values = (0..len)
            .map(|i| -> Result<i64> {
                let (a, b) = (pick(&la, i), pick(&ra, i));
                let value = match op {
                    "Add" => a.checked_add(b),
                    "Sub" => a.checked_sub(b),
                    "Mul" => a.checked_mul(b),
                    "Min" => Some(a.min(b)),
                    "Max" => Some(a.max(b)),
                    _ => a.checked_div(b),
                };
                value.with_context(|| format!("shape-fold integer {op} overflow"))
            })
            .collect::<Result<Vec<_>>>()?;
        TensorConst::Int64(values)
    };
    let shape = [inputs[0], inputs[1]]
        .iter()
        .find_map(|name| {
            known_shapes
                .get(*name)
                .filter(|shape| {
                    shape
                        .iter()
                        .try_fold(1i64, |count, dim| count.checked_mul(*dim))
                        .and_then(|count| usize::try_from(count.max(1)).ok())
                        == Some(len)
                })
                .cloned()
        })
        .unwrap_or_else(|| vec![len as i64]);
    Ok(Folded {
        name: outputs[0].clone(),
        shape,
        value,
    })
}

fn fold_axes(
    node: &NodeProto,
    inputs: &[&str],
    tensor_consts: &HashMap<String, TensorConst>,
    idx: usize,
) -> Result<Vec<i64>> {
    if let Some(name) = inputs.get(idx) {
        Ok(as_i64(&tensor_consts[*name]))
    } else {
        attr_i64s(node, "axes").context("Unsqueeze/Squeeze axes must be present for folding")
    }
}

fn shape_of(
    name: &str,
    known_shapes: &BTreeMap<String, Vec<i64>>,
    value: &TensorConst,
) -> Vec<i64> {
    known_shapes
        .get(name)
        .cloned()
        .unwrap_or_else(|| vec![const_len(value) as i64])
}

fn as_i64(value: &TensorConst) -> Vec<i64> {
    match value {
        TensorConst::Int64(values) => values.clone(),
        TensorConst::Float32(values) => values.iter().map(|v| *v as i64).collect(),
        TensorConst::Float16(bits) => bits.iter().map(|&b| f16_bits_to_f32(b) as i64).collect(),
    }
}

fn as_f32(value: &TensorConst) -> Vec<f32> {
    match value {
        TensorConst::Float32(values) => values.clone(),
        TensorConst::Float16(bits) => bits.iter().map(|&b| f16_bits_to_f32(b)).collect(),
        TensorConst::Int64(values) => values.iter().map(|v| *v as f32).collect(),
    }
}

fn const_len(value: &TensorConst) -> usize {
    match value {
        TensorConst::Int64(values) => values.len(),
        TensorConst::Float32(values) => values.len(),
        TensorConst::Float16(bits) => bits.len(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use super::*;

    #[test]
    fn malformed_foldable_nodes_never_panic() {
        let constants = HashMap::from([
            (
                "a".to_owned(),
                TensorConst::Int64(vec![i64::MIN, i64::MAX, 0, -1, 1]),
            ),
            ("b".to_owned(), TensorConst::Int64(Vec::new())),
            ("c".to_owned(), TensorConst::Int64(vec![0])),
        ]);
        let known_shapes = BTreeMap::from([
            ("a".to_owned(), vec![5]),
            ("b".to_owned(), vec![0]),
            ("c".to_owned(), vec![1]),
        ]);
        let ops = [
            "Shape",
            "Cast",
            "Slice",
            "Concat",
            "Split",
            "Gather",
            "Unsqueeze",
            "Squeeze",
            "Neg",
            "Not",
            "Equal",
            "ConstantOfShape",
            "Reshape",
            "Add",
            "Sub",
            "Mul",
            "Div",
        ];
        let names = ["a", "b", "c", ""];
        let mut state = 0x92d6_8ca2_1f04_7b31u64;

        for case in 0..2_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let op = ops[(state as usize) % ops.len()];
            let input_count = ((state >> 8) as usize) % 6;
            let output_count = ((state >> 16) as usize) % 4;
            let mut node = NodeProto {
                op_type: Some(op.to_owned()),
                ..NodeProto::new()
            };
            for index in 0..input_count {
                let choice = ((state >> (index * 7 % 48)) as usize) % names.len();
                node.input.push(names[choice].to_owned());
            }
            for index in 0..output_count {
                node.output.push(if (state >> (index + 40)) & 1 == 0 {
                    String::new()
                } else {
                    format!("out_{index}")
                });
            }

            let outcome = std::panic::catch_unwind(|| try_fold(&node, &known_shapes, &constants));
            assert!(
                outcome.is_ok(),
                "shape folding panicked for generated case {case}: op={op}, inputs={:?}, outputs={:?}",
                node.get_input(),
                node.get_output()
            );
        }
    }
}
