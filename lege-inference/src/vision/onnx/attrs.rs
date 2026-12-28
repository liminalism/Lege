//! ONNX proto helper functions and formatting utilities.
//! Pure functions over proto types — no graph state.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::vision::onnx_pb::{
    AttributeProto, ModelProto, NodeProto, TensorProto, TensorShapeProto_Dimension, ValueInfoProto,
    tensor_shape_proto::dimension::Value as DimensionValue, type_proto::Value as TypeValue,
};

use super::types::TensorConst;

pub(crate) fn attr_i64(node: &NodeProto, name: &str) -> Option<i64> {
    node.get_attribute()
        .iter()
        .find(|attr| attr.get_name() == name)
        .map(AttributeProto::get_i)
}

pub(crate) fn attr_i64s(node: &NodeProto, name: &str) -> Option<Vec<i64>> {
    node.get_attribute()
        .iter()
        .find(|attr| attr.get_name() == name)
        .map(|attr| attr.get_ints().to_vec())
}

pub(crate) fn attr_f32(node: &NodeProto, name: &str) -> Option<f32> {
    node.get_attribute()
        .iter()
        .find(|attr| attr.get_name() == name)
        .map(AttributeProto::get_f)
}

pub(crate) fn attr_tensor<'a>(node: &'a NodeProto, name: &str) -> Option<&'a TensorProto> {
    node.get_attribute()
        .iter()
        .find(|attr| attr.get_name() == name && attr.has_t())
        .map(AttributeProto::get_t)
}

pub(crate) fn attr_string(node: &NodeProto, name: &str) -> Option<String> {
    node.get_attribute()
        .iter()
        .find(|attr| attr.get_name() == name)
        .and_then(|attr| String::from_utf8(attr.get_s().to_vec()).ok())
}

pub(crate) fn attr_i64_array<const N: usize>(
    node: &NodeProto,
    name: &str,
    default: [i64; N],
) -> Result<[i64; N]> {
    let Some(values) = attr_i64s(node, name) else {
        return Ok(default);
    };
    values.try_into().map_err(|values: Vec<i64>| {
        anyhow::anyhow!(
            "attribute `{name}` expected {N} values, found {}",
            values.len()
        )
    })
}

pub(crate) fn const_i64<'a>(
    tensor_consts: &'a HashMap<String, TensorConst>,
    name: &str,
) -> Option<&'a [i64]> {
    match tensor_consts.get(name) {
        Some(TensorConst::Int64(values)) => Some(values),
        _ => None,
    }
}

pub(crate) fn const_f32<'a>(
    tensor_consts: &'a HashMap<String, TensorConst>,
    name: &str,
) -> Option<Cow<'a, [f32]>> {
    match tensor_consts.get(name) {
        Some(TensorConst::Float32(values)) => Some(Cow::Borrowed(values.as_slice())),
        Some(TensorConst::Float16(bits)) => {
            Some(Cow::Owned(bits.iter().map(|&b| f16_bits_to_f32(b)).collect()))
        }
        _ => None,
    }
}

pub(crate) fn tensor_const(tensor: &TensorProto) -> Option<TensorConst> {
    match tensor.get_data_type() {
        1 => Some(TensorConst::Float32(tensor_f32(tensor))),
        6 => Some(TensorConst::Int64(tensor_i32(tensor))),
        7 => Some(TensorConst::Int64(tensor_i64(tensor))),
        9 => Some(TensorConst::Float32(tensor_bool_as_f32(tensor))),
        10 => Some(TensorConst::Float16(tensor_f16_bits(tensor))),
        _ => None,
    }
}

// Bit-field widening on purpose: powi lowered to __powisf2 per weight, 31% of CPU cycles on OCR runs.
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;
    match exp {
        0 if mant == 0 => f32::from_bits(sign),
        0 => {
            let magnitude = (mant as f32 / 1024.0) * (1.0 / 16384.0);
            f32::from_bits(sign | magnitude.to_bits())
        }
        0x1f if mant == 0 => f32::from_bits(sign | 0x7f80_0000),
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mant << 13) | 0x0040_0000),
        _ => f32::from_bits(sign | ((exp as u32 + 112) << 23) | (mant << 13)),
    }
}

pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
    }
    let exp_f16 = exp - 127 + 15;
    if exp_f16 >= 0x1f {
        return sign | 0x7c00;
    }
    if exp_f16 <= 0 {
        if exp_f16 < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = 14 - exp_f16;
        let half_m = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half_m & 1) != 0);
        return sign | (half_m + u16::from(round_up));
    }
    let half_m = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_m & 1) != 0);
    let rounded = ((exp_f16 as u16) << 10) | half_m;
    sign | (rounded + u16::from(round_up))
}

pub(crate) fn tensor_f16_bits(tensor: &TensorProto) -> Vec<u16> {
    if !tensor.get_int32_data().is_empty() {
        return tensor
            .get_int32_data()
            .iter()
            .map(|&v| v as u16)
            .collect();
    }
    tensor
        .get_raw_data()
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes(bytes.try_into().expect("chunks_exact yields 2 bytes")))
        .collect()
}

#[allow(dead_code)]
pub(crate) fn tensor_f16_as_f32(tensor: &TensorProto) -> Vec<f32> {
    if !tensor.get_int32_data().is_empty() {
        return tensor
            .get_int32_data()
            .iter()
            .map(|&v| f16_bits_to_f32(v as u16))
            .collect();
    }
    tensor
        .get_raw_data()
        .chunks_exact(2)
        .map(|bytes| {
            f16_bits_to_f32(u16::from_le_bytes(
                bytes.try_into().expect("chunks_exact yields 2 bytes"),
            ))
        })
        .collect()
}

fn tensor_bool_as_f32(tensor: &TensorProto) -> Vec<f32> {
    if !tensor.get_int32_data().is_empty() {
        return tensor
            .get_int32_data()
            .iter()
            .map(|&v| if v != 0 { 1.0 } else { 0.0 })
            .collect();
    }
    tensor
        .get_raw_data()
        .iter()
        .map(|&b| if b != 0 { 1.0 } else { 0.0 })
        .collect()
}

pub(crate) fn tensor_i32(tensor: &TensorProto) -> Vec<i64> {
    if !tensor.get_int32_data().is_empty() {
        return tensor.get_int32_data().iter().map(|&v| v as i64).collect();
    }
    tensor
        .get_raw_data()
        .chunks_exact(4)
        .map(|bytes| {
            i32::from_le_bytes(bytes.try_into().expect("chunks_exact yields 4 bytes")) as i64
        })
        .collect()
}

pub(crate) fn tensor_i64(tensor: &TensorProto) -> Vec<i64> {
    if !tensor.get_int64_data().is_empty() {
        return tensor.get_int64_data().to_vec();
    }
    tensor
        .get_raw_data()
        .chunks_exact(8)
        .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("chunks_exact yields 8 bytes")))
        .collect()
}

pub(crate) fn tensor_f32(tensor: &TensorProto) -> Vec<f32> {
    if !tensor.get_float_data().is_empty() {
        return tensor.get_float_data().to_vec();
    }
    tensor
        .get_raw_data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("chunks_exact yields 4 bytes")))
        .collect()
}

pub(crate) fn tensor_dtype_name(dtype: i32) -> &'static str {
    match dtype {
        1 => "FLOAT",
        2 => "UINT8",
        3 => "INT8",
        4 => "UINT16",
        5 => "INT16",
        6 => "INT32",
        7 => "INT64",
        9 => "BOOL",
        10 => "FLOAT16",
        11 => "DOUBLE",
        12 => "UINT32",
        13 => "UINT64",
        16 => "BFLOAT16",
        _ => "UNKNOWN",
    }
}

pub(crate) fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let rank = rank as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    if axis < 0 || axis >= rank {
        bail!("axis {axis} is out of range for rank {rank}");
    }
    Ok(axis as usize)
}

pub(crate) fn normalize_index(index: i64, dim: i64) -> i64 {
    let dim = dim.max(0);
    if index < 0 {
        index.saturating_add(dim).clamp(0, dim)
    } else {
        index.clamp(0, dim)
    }
}

pub(crate) fn static_value_shape(value: &ValueInfoProto) -> Option<Vec<i64>> {
    let tensor = match &value.get_field_type().value {
        Some(TypeValue::TensorType(tensor)) => tensor,
        _ => return None,
    };
    let mut shape = Vec::new();
    for dim in tensor.get_shape().get_dim() {
        match dim_report(dim) {
            DimReport::Static(value) => shape.push(value),
            DimReport::Symbol(_) | DimReport::Unknown => return None,
        }
    }
    Some(shape)
}

pub(crate) fn dim_report(dim: &TensorShapeProto_Dimension) -> DimReport {
    match &dim.value {
        Some(DimensionValue::DimValue(value)) => DimReport::Static(*value),
        Some(DimensionValue::DimParam(value)) => DimReport::Symbol(value.clone()),
        None => DimReport::Unknown,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DimReport {
    Static(i64),
    Symbol(String),
    Unknown,
}

pub(crate) fn node_context(node: &NodeProto) -> String {
    if node.get_name().is_empty() {
        format!("<unnamed {}>", node.get_op_type())
    } else {
        format!("{} ({})", node.get_name(), node.get_op_type())
    }
}

pub(crate) fn format_shape(shape: &[DimReport]) -> String {
    let dims = shape
        .iter()
        .map(|dim| match dim {
            DimReport::Static(value) => value.to_string(),
            DimReport::Symbol(value) => value.clone(),
            DimReport::Unknown => "?".to_owned(),
        })
        .collect::<Vec<_>>();
    format!("[{}]", dims.join(","))
}

pub(crate) fn shape_i64_to_usize(shape: &[i64]) -> Result<Vec<usize>> {
    shape
        .iter()
        .map(|dim| usize::try_from(*dim).context("shape dimensions must be non-negative"))
        .collect()
}

pub(crate) fn input_shape(
    node: &NodeProto,
    known_shapes: &BTreeMap<String, Vec<i64>>,
    index: usize,
) -> Result<Vec<i64>> {
    let name = node
        .get_input()
        .get(index)
        .with_context(|| format!("missing input {index}"))?;
    let shape = known_shapes
        .get(name)
        .cloned()
        .with_context(|| format!("missing shape for input `{name}`"))?;
    if shape.iter().any(|dim| *dim < 0) {
        bail!("input `{name}` has an unresolved negative dimension");
    }
    Ok(shape)
}

pub(crate) fn load_model(path: &Path) -> Result<ModelProto> {
    let bytes: std::sync::Arc<[u8]> = std::fs::read(path)
        .with_context(|| format!("failed to read ONNX model {}", path.display()))?
        .into();
    ModelProto::parse_from_arc(&bytes)
        .with_context(|| format!("failed to parse ONNX protobuf {}", path.display()))
}

pub(crate) fn map_onnx_file(path: &Path) -> Result<std::sync::Arc<memmap2::Mmap>> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("failed to open ONNX model {}", path.display()))?;
    // SAFETY: ONNX model files mapped by verified artifact loaders are immutable for the
    // lifetime of the mapping.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("failed to mmap ONNX model {}", path.display()))?;
    Ok(std::sync::Arc::new(mmap))
}

pub(crate) fn load_model_from_bytes(bytes: &[u8]) -> Result<ModelProto> {
    let buffer: std::sync::Arc<[u8]> = std::sync::Arc::from(bytes);
    ModelProto::parse_from_arc(&buffer).context("failed to parse ONNX protobuf from memory")
}

#[cfg(test)]
mod tests {
    use super::f16_bits_to_f32;

    fn f16_bits_to_f32_reference(bits: u16) -> f32 {
        let sign = (bits >> 15) & 0x1;
        let exp = (bits >> 10) & 0x1f;
        let mant = bits & 0x3ff;
        let sign_f = if sign == 1 { -1.0_f32 } else { 1.0_f32 };
        match exp {
            0 => sign_f * 2.0_f32.powi(-14) * (mant as f32 / 1024.0),
            0x1f => {
                if mant == 0 {
                    sign_f * f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            _ => sign_f * 2.0_f32.powi(exp as i32 - 15) * (1.0 + mant as f32 / 1024.0),
        }
    }

    #[test]
    fn every_half_value_widens_exactly_as_before() {
        for bits in 0..=u16::MAX {
            let expected = f16_bits_to_f32_reference(bits);
            let actual = f16_bits_to_f32(bits);
            if expected.is_nan() {
                assert!(actual.is_nan(), "0x{bits:04x} should still be NaN");
                continue;
            }
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "0x{bits:04x}: {actual} != {expected}"
            );
        }
    }
}
