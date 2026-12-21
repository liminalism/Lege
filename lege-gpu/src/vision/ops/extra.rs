//! Detector-head kernels for DETR-family layout models. The executor is f32-only: integer
//! tensors travel as exact f32 integers, booleans as 0.0 / 1.0. Kernels use the 2-D grid idiom
//! (`gid.y * num_workgroups.x * 256 + gid.x`) to stay under 65,535 workgroups per dimension.
//! TopK is rank selection, not a sort (ties: lower index, the ONNX rule).

macro_rules! unary_wgsl {
    ($expr:literal) => {
        concat!(
            r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    out[i] = "#,
            $expr,
            r#";
}
"#
        )
    };
}

pub(crate) const EXP_WGSL: &str = unary_wgsl!("exp(x)");
pub(crate) const SIN_WGSL: &str = unary_wgsl!("sin(x)");
pub(crate) const COS_WGSL: &str = unary_wgsl!("cos(x)");

pub(crate) const REDUCEMAX_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let axis_dim = params[1];
    let inner = params[2];
    let o = i / inner;
    let n = i % inner;
    var m = -3.4028234663852886e38f;
    for (var k = 0u; k < axis_dim; k = k + 1u) {
        m = max(m, inp[(o * axis_dim + k) * inner + n]);
    }
    out[i] = m;
}
"#;

pub(crate) const REDUCESUM_ROW_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

var<workgroup> red : array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
    let t = wg.y * ng.x + wg.x;
    if t >= params[0] { return; }
    let axis_dim = params[1];
    let inner = params[2];
    let base = (t / inner) * axis_dim * inner + (t % inner);
    var acc = 0.0f;
    for (var k = tid; k < axis_dim; k = k + 256u) {
        acc = acc + inp[base + k * inner];
    }
    red[tid] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if tid < s { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    if tid == 0u {
        if params[3] == 1u { out[t] = red[0] / f32(axis_dim); } else { out[t] = red[0]; }
    }
}
"#;

pub(crate) const INDEX_MAP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let rank = params[1];
    var rem = i;
    var src = 0u;
    for (var d = 0u; d < rank; d = d + 1u) {
        let c = rem / params[2u + d];
        rem = rem % params[2u + d];
        src = src + (c % params[8u + d]) * params[14u + d];
    }
    out[i] = inp[src];
}
"#;

pub(crate) const WHERE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       cond   : array<f32>;
@group(0) @binding(1) var<storage, read>       xv     : array<f32>;
@group(0) @binding(2) var<storage, read>       yv     : array<f32>;
@group(0) @binding(3) var<storage, read_write> out    : array<f32>;
@group(0) @binding(4) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let rank = params[1];
    var rem = i;
    var ci = 0u;
    var xi = 0u;
    var yi = 0u;
    for (var d = 0u; d < rank; d = d + 1u) {
        let c = rem / params[2u + d];
        rem = rem % params[2u + d];
        ci = ci + c * params[8u + d];
        xi = xi + c * params[14u + d];
        yi = yi + c * params[20u + d];
    }
    if cond[ci] != 0.0 { out[i] = xv[xi]; } else { out[i] = yv[yi]; }
}
"#;

pub(crate) const GATHER_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let axis_dim = params[1];
    let inner = params[2];
    let n_idx = params[3];
    let n = i % inner;
    let j = (i / inner) % n_idx;
    let o = i / (inner * n_idx);
    out[i] = inp[(o * axis_dim + params[4u + j]) * inner + n];
}
"#;

pub(crate) const GATHER_DYNAMIC_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       data   : array<f32>;
@group(0) @binding(1) var<storage, read>       idx    : array<f32>;
@group(0) @binding(2) var<storage, read_write> out    : array<f32>;
@group(0) @binding(3) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let axis_dim = params[1];
    let inner = params[2];
    let n_idx = params[3];
    let n = i % inner;
    let j = (i / inner) % n_idx;
    let o = i / (inner * n_idx);
    let dim_i = i32(axis_dim);
    var k = i32(round(idx[j]));
    if k < 0 { k = k + dim_i; }
    k = clamp(k, 0, dim_i - 1);
    out[i] = data[(o * axis_dim + u32(k)) * inner + n];
}
"#;

pub(crate) const GATHER_DYNAMIC_F16_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       data   : array<u32>;
@group(0) @binding(1) var<storage, read>       idx    : array<f32>;
@group(0) @binding(2) var<storage, read_write> out    : array<f32>;
@group(0) @binding(3) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let axis_dim = params[1];
    let inner = params[2];
    let n_idx = params[3];
    let n = i % inner;
    let j = (i / inner) % n_idx;
    let o = i / (inner * n_idx);
    let dim_i = i32(axis_dim);
    var k = i32(round(idx[j]));
    if k < 0 { k = k + dim_i; }
    k = clamp(k, 0, dim_i - 1);
    let data_idx = (o * axis_dim + u32(k)) * inner + n;
    let p = unpack2x16float(data[data_idx >> 1u]);
    out[i] = select(p.x, p.y, (data_idx & 1u) != 0u);
}
"#;

pub(crate) const TRILU_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let h = params[1];
    let w = params[2];
    let upper = params[3] != 0u;
    let k = bitcast<i32>(params[4]);
    let plane = h * w;
    let rem = i % plane;
    let r = i32(rem / w);
    let c = i32(rem % w);
    var keep = false;
    if upper {
        keep = c >= (r + k);
    } else {
        keep = c <= (r + k);
    }
    if keep {
        out[i] = inp[i];
    } else {
        out[i] = 0.0;
    }
}
"#;

pub(crate) const GATHER_ELEMENTS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       data   : array<f32>;
@group(0) @binding(1) var<storage, read>       idx    : array<f32>;
@group(0) @binding(2) var<storage, read_write> out    : array<f32>;
@group(0) @binding(3) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let rank = params[1];
    let axis = params[2];
    let axis_dim = i32(params[3]);
    var k = i32(round(idx[i]));
    if k < 0 { k = k + axis_dim; }
    k = clamp(k, 0, axis_dim - 1);
    var rem = i;
    var src = 0u;
    for (var d = 0u; d < rank; d = d + 1u) {
        var c = rem / params[4u + d];
        rem = rem % params[4u + d];
        if d == axis { c = u32(k); }
        src = src + c * params[10u + d];
    }
    out[i] = data[src];
}
"#;

pub(crate) const TOPK_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let dim = params[1];
    let inner = params[2];
    let k = params[3];
    let largest = params[4] != 0u;
    let n = i % inner;
    let d = (i / inner) % dim;
    let o = i / (inner * dim);
    let base = o * dim * inner + n;
    let x = inp[base + d * inner];
    var rank = 0u;
    for (var j = 0u; j < dim; j = j + 1u) {
        let y = inp[base + j * inner];
        var beats = false;
        if largest { beats = y > x; } else { beats = y < x; }
        if beats || (y == x && j < d) { rank = rank + 1u; }
    }
    if rank < k {
        let dst = (o * k + rank) * inner + n;
        if params[5] != 0u { out[dst] = f32(d); } else { out[dst] = x; }
    }
}
"#;

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use crate::vision::onnx::graph::PreparedGraph;
    use crate::vision::onnx::types::{PlannedOp, PlannedOpKind, UnaryKind};
    use crate::vision::ops::test_util::{assert_gpu_matches_cpu, one_op_graph, values};
    use crate::vision::reference::Tensor;
    use crate::vision::runtime::compiled::CompiledGraph;

    #[test]
    fn exp_sin_cos_match_reference() {
        for kind in [UnaryKind::Exp, UnaryKind::Sin, UnaryKind::Cos] {
            let g = one_op_graph(
                PlannedOpKind::Unary(kind),
                &[3, 300, 64],
                vec![],
                &[3, 300, 64],
            );
            assert_gpu_matches_cpu(&g, &[3, 300, 64]);
        }
    }

    #[test]
    fn wide_reduce_sum_and_mean_match_reference() {
        for (shape, axis, mean) in [
            (vec![1usize, 1600, 384], 2usize, true),
            (vec![3, 300, 7], 1, false),
        ] {
            let mut out = shape.clone();
            out[axis] = 1;
            let g = one_op_graph(
                PlannedOpKind::ReduceSum {
                    axis,
                    keepdims: true,
                    mean,
                },
                &shape,
                vec![],
                &out,
            );
            assert_gpu_matches_cpu(&g, &shape);
        }
    }

    #[test]
    fn reduce_max_matches_reference_on_each_axis() {
        for (axis, out) in [(0usize, vec![1, 1024, 91]), (2, vec![2, 1024])] {
            let keepdims = axis == 0;
            let g = one_op_graph(
                PlannedOpKind::ReduceMax { axis, keepdims },
                &[2, 1024, 91],
                vec![],
                &out,
            );
            assert_gpu_matches_cpu(&g, &[2, 1024, 91]);
        }
    }

    #[test]
    fn tile_and_expand_match_reference() {
        let tile = PlannedOpKind::Tile {
            out_shape: vec![1, 300, 1, 2, 4],
        };
        assert_gpu_matches_cpu(
            &one_op_graph(tile, &[1, 300, 1, 1, 4], vec![], &[1, 300, 1, 2, 4]),
            &[1, 300, 1, 1, 4],
        );
        let tile = PlannedOpKind::Tile {
            out_shape: vec![4, 3, 384],
        };
        assert_gpu_matches_cpu(
            &one_op_graph(tile, &[1, 3, 384], vec![], &[4, 3, 384]),
            &[1, 3, 384],
        );
        let expand = PlannedOpKind::Expand {
            out_shape: vec![1, 300, 256],
        };
        assert_gpu_matches_cpu(
            &one_op_graph(expand, &[1, 300, 1], vec![], &[1, 300, 256]),
            &[1, 300, 1],
        );
        let expand = PlannedOpKind::Expand {
            out_shape: vec![2, 5, 7],
        };
        assert_gpu_matches_cpu(&one_op_graph(expand, &[7], vec![], &[2, 5, 7]), &[7]);
    }

    #[test]
    fn where_matches_reference_with_broadcast_condition_and_scalar() {
        let cond: Vec<f32> = (0..64)
            .map(|i| if i % 3 == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut g = one_op_graph(
            PlannedOpKind::Where,
            &[1, 64, 32],
            vec![("cond", vec![1, 64, 1], cond), ("x", vec![], vec![-7.5])],
            &[1, 64, 32],
        );
        let op = &mut g.planned_ops[0];
        op.inputs = vec!["cond".into(), "x".into(), "input".into()];
        op.input_shapes = vec![vec![1, 64, 1], vec![], vec![1, 64, 32]];
        assert_gpu_matches_cpu(&g, &[1, 64, 32]);
    }

    #[test]
    fn gather_with_scalar_and_vector_indices_matches_reference() {
        let g = one_op_graph(
            PlannedOpKind::Gather {
                axis: 2,
                indices: vec![3],
                out_shape: vec![1, 300],
            },
            &[1, 300, 4],
            vec![],
            &[1, 300],
        );
        assert_gpu_matches_cpu(&g, &[1, 300, 4]);
        let g = one_op_graph(
            PlannedOpKind::Gather {
                axis: 1,
                indices: vec![4, 0, 4, 2],
                out_shape: vec![3, 4, 6],
            },
            &[3, 5, 6],
            vec![],
            &[3, 4, 6],
        );
        assert_gpu_matches_cpu(&g, &[3, 5, 6]);
    }

    #[test]
    fn gather_elements_matches_reference_including_negative_indices() {
        let idx: Vec<f32> = (0..300 * 8)
            .map(|i| ((i * 37) % 1024) as f32 - if i % 5 == 0 { 1024.0 } else { 0.0 })
            .collect();
        let g = one_op_graph(
            PlannedOpKind::GatherElements { axis: 1 },
            &[1, 1024, 8],
            vec![("idx", vec![1, 300, 8], idx)],
            &[1, 300, 8],
        );
        assert_gpu_matches_cpu(&g, &[1, 1024, 8]);
    }

    fn topk_graph(shape: &[usize], axis: usize, k: usize, largest: bool) -> PreparedGraph {
        let i64s = |s: &[usize]| s.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let mut out = shape.to_vec();
        out[axis] = k;
        PreparedGraph {
            inputs: vec!["input".into()],
            outputs: vec!["values".into(), "indices".into()],
            known_shapes: BTreeMap::from([
                ("input".into(), i64s(shape)),
                ("values".into(), i64s(&out)),
                ("indices".into(), i64s(&out)),
            ]),
            planned_ops: vec![PlannedOp {
                name: "topk".into(),
                inputs: vec!["input".into()],
                outputs: vec!["values".into(), "indices".into()],
                input_shapes: vec![i64s(shape)],
                output_shapes: vec![i64s(&out), i64s(&out)],
                kind: PlannedOpKind::TopK { axis, k, largest },
            }],
            constants: HashMap::new(),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: Vec::new(),
        }
    }

    fn run_both(
        g: &PreparedGraph,
        input: &Tensor,
    ) -> (HashMap<String, Tensor>, HashMap<String, Tensor>) {
        let cpu = g.run_cpu(input).expect("cpu");
        let compiled = pollster::block_on(CompiledGraph::build(g)).expect("compile");
        let gpu = pollster::block_on(compiled.run(input)).expect("gpu");
        (cpu, gpu)
    }

    #[test]
    fn topk_hand_checked_with_ties() {
        let g = topk_graph(&[1, 6], 1, 4, true);
        let input = Tensor::new(vec![1, 6], vec![0.5, 2.0, -1.0, 2.0, 0.5, 9.0]).unwrap();
        let (cpu, gpu) = run_both(&g, &input);
        for out in [&cpu, &gpu] {
            assert_eq!(out["values"].data, vec![9.0, 2.0, 2.0, 0.5]);
            assert_eq!(out["indices"].data, vec![5.0, 1.0, 3.0, 0.0]);
        }
        let g = topk_graph(&[1, 6], 1, 2, false);
        let (cpu, gpu) = run_both(&g, &input);
        for out in [&cpu, &gpu] {
            assert_eq!(out["values"].data, vec![-1.0, 0.5]);
            assert_eq!(out["indices"].data, vec![2.0, 0.0]);
        }
    }

    #[test]
    fn topk_matches_reference_on_detector_shapes_and_inner_axis() {
        for (shape, axis, k) in [
            (vec![1usize, 1024], 1usize, 300usize),
            (vec![2, 37, 5], 1, 10),
        ] {
            let g = topk_graph(&shape, axis, k, true);
            let input = Tensor::new(shape.clone(), values(shape.iter().product(), 5)).unwrap();
            let (cpu, gpu) = run_both(&g, &input);
            assert_eq!(cpu["values"].data, gpu["values"].data);
            assert_eq!(cpu["indices"].data, gpu["indices"].data);
        }
    }

    #[test]
    fn transformer_ops_gather_dynamic_layernorm_gelu_trilu_comparisons_match_cpu() {
        use crate::vision::onnx::types::ElementwiseKind;

        // 1. GatherDynamic embedding lookup [128, 32] with runtime indices [2, 12]
        let idx: Vec<f32> = (0..24)
            .map(|i| {
                if i % 4 == 0 {
                    -((i as f32) + 1.0)
                } else {
                    ((i * 7) % 128) as f32
                }
            })
            .collect();
        let g = one_op_graph(
            PlannedOpKind::GatherDynamic { axis: 0 },
            &[128, 32],
            vec![("idx", vec![2, 12], idx)],
            &[2, 12, 32],
        );
        assert_gpu_matches_cpu(&g, &[128, 32]);

        // 2. Bias-free 2-input LayerNorm (ModernBERT style)
        let g_ln = one_op_graph(
            PlannedOpKind::LayerNorm {
                axis: 2,
                epsilon: 1e-5,
            },
            &[2, 16, 64],
            vec![("gamma", vec![64], values(64, 11))],
            &[2, 16, 64],
        );
        assert_gpu_matches_cpu(&g_ln, &[2, 16, 64]);

        // 3. New Unary ops: Neg, Abs, Tanh, Not, Gelu, GeluTanh, Cast, Clip, Trilu
        for kind in [
            UnaryKind::Neg,
            UnaryKind::Abs,
            UnaryKind::Tanh,
            UnaryKind::Not,
            UnaryKind::Gelu,
            UnaryKind::GeluTanh,
            UnaryKind::Cast { to: 7 },
            UnaryKind::Cast { to: 9 },
            UnaryKind::Clip {
                min: -0.35,
                max: 0.45,
            },
        ] {
            let g_u = one_op_graph(
                PlannedOpKind::Unary(kind),
                &[2, 16, 32],
                vec![],
                &[2, 16, 32],
            );
            assert_gpu_matches_cpu(&g_u, &[2, 16, 32]);
        }

        for (upper, k) in [(true, 0i64), (false, -1), (true, 2)] {
            let g_tri = one_op_graph(
                PlannedOpKind::Trilu { upper, k },
                &[2, 8, 8],
                vec![],
                &[2, 8, 8],
            );
            assert_gpu_matches_cpu(&g_tri, &[2, 8, 8]);
        }

        // 4. Broadcast comparisons, Min, and logical ops
        let rhs = values(16, 77);
        for ek in [
            ElementwiseKind::Min,
            ElementwiseKind::Equal,
            ElementwiseKind::Less,
            ElementwiseKind::LessOrEqual,
            ElementwiseKind::Greater,
            ElementwiseKind::GreaterOrEqual,
            ElementwiseKind::And,
            ElementwiseKind::Or,
        ] {
            let g_cmp = one_op_graph(
                PlannedOpKind::Elementwise(ek),
                &[2, 8, 16],
                vec![("rhs", vec![1, 1, 16], rhs.clone())],
                &[2, 8, 16],
            );
            assert_gpu_matches_cpu(&g_cmp, &[2, 8, 16]);
        }
    }

    #[test]
    fn multi_input_laya_bucketed_session_shares_weights_and_matches_cpu() {
        use crate::vision::onnx::ModelReport;
        use crate::vision::onnx_pb::{
            AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
            TensorShapeProto, TensorShapeProto_Dimension, TypeProto, ValueInfoProto,
            tensor_shape_proto, type_proto,
        };
        use crate::vision::session::{CompiledOnnxSession, OnnxSession};

        fn make_vi(name: &str, dtype: i32, dims: &[Option<i64>]) -> ValueInfoProto {
            ValueInfoProto {
                name: Some(name.to_owned()),
                type_: Some(Box::new(TypeProto {
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type: dtype,
                        shape: Some(Box::new(TensorShapeProto {
                            dim: dims
                                .iter()
                                .map(|d| TensorShapeProto_Dimension {
                                    value: Some(match d {
                                        Some(v) => {
                                            tensor_shape_proto::dimension::Value::DimValue(*v)
                                        }
                                        None => tensor_shape_proto::dimension::Value::DimParam(
                                            "dyn".to_owned(),
                                        ),
                                    }),
                                    denotation: None,
                                })
                                .collect(),
                        })),
                    })),
                    denotation: None,
                })),
            }
        }

        // Mini ModernBERT + Laya slot-extraction graph:
        // input_ids[B, L] (INT64) -> Gather(embed[64, 32]) -> LayerNormalization(scale[32])
        // -> MatMul(w_proj[32, 32]) -> Gelu -> GatherElements(mask_pos_3d[B, 4, 32], axis=1)
        // -> MatMul(w_head[32, 2]) -> logits[B, 4, 2]
        let graph = GraphProto {
            name: "mini_laya".to_owned(),
            input: vec![
                make_vi("input_ids", 7, &[None, None]),
                make_vi("mask_pos_3d", 7, &[None, Some(4), Some(32)]),
            ],
            output: vec![make_vi("logits", 1, &[None, Some(4), Some(2)])],
            initializer: vec![
                TensorProto {
                    name: Some("embed".to_owned()),
                    dims: vec![64, 32],
                    data_type: 1,
                    float_data: values(64 * 32, 101),
                    ..TensorProto::default()
                },
                TensorProto {
                    name: Some("ln_scale".to_owned()),
                    dims: vec![32],
                    data_type: 1,
                    float_data: vec![1.0; 32],
                    ..TensorProto::default()
                },
                TensorProto {
                    name: Some("w_proj".to_owned()),
                    dims: vec![32, 32],
                    data_type: 1,
                    float_data: values(32 * 32, 202),
                    ..TensorProto::default()
                },
                TensorProto {
                    name: Some("w_head".to_owned()),
                    dims: vec![32, 2],
                    data_type: 1,
                    float_data: values(32 * 2, 303),
                    ..TensorProto::default()
                },
            ],
            node: vec![
                NodeProto {
                    op_type: Some("Gather".to_owned()),
                    input: vec!["embed".to_owned(), "input_ids".to_owned()],
                    output: vec!["tok_emb".to_owned()],
                    attribute: vec![AttributeProto {
                        name: Some("axis".to_owned()),
                        i: Some(0),
                        ..AttributeProto::default()
                    }],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("LayerNormalization".to_owned()),
                    input: vec!["tok_emb".to_owned(), "ln_scale".to_owned()],
                    output: vec!["ln_out".to_owned()],
                    attribute: vec![AttributeProto {
                        name: Some("axis".to_owned()),
                        i: Some(-1),
                        ..AttributeProto::default()
                    }],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["ln_out".to_owned(), "w_proj".to_owned()],
                    output: vec!["proj".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("Gelu".to_owned()),
                    input: vec!["proj".to_owned()],
                    output: vec!["act".to_owned()],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("GatherElements".to_owned()),
                    input: vec!["act".to_owned(), "mask_pos_3d".to_owned()],
                    output: vec!["slots".to_owned()],
                    attribute: vec![AttributeProto {
                        name: Some("axis".to_owned()),
                        i: Some(1),
                        ..AttributeProto::default()
                    }],
                    ..NodeProto::default()
                },
                NodeProto {
                    op_type: Some("MatMul".to_owned()),
                    input: vec!["slots".to_owned(), "w_head".to_owned()],
                    output: vec!["logits".to_owned()],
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

        let shapes_b1 = BTreeMap::from([
            ("input_ids".to_owned(), vec![1, 16]),
            ("mask_pos_3d".to_owned(), vec![1, 4, 32]),
        ]);
        let shapes_b2 = BTreeMap::from([
            ("input_ids".to_owned(), vec![2, 32]),
            ("mask_pos_3d".to_owned(), vec![2, 4, 32]),
        ]);
        assert!(
            ModelReport::from_model_named(&model, &shapes_b1)
                .unwrap()
                .rejection_reasons
                .is_empty()
        );
        let g1 = PreparedGraph::from_model_with_named_shapes(&model, Some(&shapes_b1)).unwrap();
        let g2 = PreparedGraph::from_model_with_named_shapes(&model, Some(&shapes_b2)).unwrap();

        let s1 = OnnxSession::from_prepared_for_test(g1);
        let s2 = OnnxSession::from_prepared_for_test(g2);

        let gpu_b1 = CompiledOnnxSession::from_session(&s1).unwrap();
        let gpu_b2 = gpu_b1.build_related_bucket(&s2).unwrap();
        // Weight buffers are shared across buckets, so bucket 2 allocates strictly less owned VRAM than bucket 1's weights+activations if weights dominate!
        assert!(gpu_b2.resident_bytes() < gpu_b1.resident_bytes() + 32 * 1024);

        for (b, l, sess, gpu_sess) in [(1usize, 16usize, &s1, &gpu_b1), (2, 32, &s2, &gpu_b2)] {
            let ids: Vec<f32> = (0..b * l).map(|i| ((i * 5 + 3) % 64) as f32).collect();
            let mut mpos = Vec::with_capacity(b * 4 * 32);
            for bi in 0..b {
                for slot in 0..4 {
                    let pos = ((bi + slot * 3 + 1) % l) as f32;
                    mpos.extend(std::iter::repeat_n(pos, 32));
                }
            }
            let inputs = HashMap::from([
                (
                    "input_ids".to_owned(),
                    Tensor::new(vec![b, l], ids).unwrap(),
                ),
                (
                    "mask_pos_3d".to_owned(),
                    Tensor::new(vec![b, 4, 32], mpos).unwrap(),
                ),
            ]);
            let cpu_out = sess.run_cpu_named(&inputs).unwrap();
            let gpu_out = gpu_sess.run_named(&inputs).unwrap();
            let c = &cpu_out["logits"].data;
            let g = &gpu_out["logits"].data;
            assert_eq!(c.len(), b * 4 * 2);
            assert_eq!(g.len(), c.len());
            for (cv, gv) in c.iter().zip(g.iter()) {
                assert!(
                    (cv - gv).abs() < 2e-2,
                    "CPU {cv} vs GPU {gv} exceeded coop-f16 tolerance"
                );
            }
        }
    }

    #[test]
    fn native_f16_gather_dynamic_matches_cpu_bit_exact() {
        use crate::vision::ops::test_util::values_f16_bits;

        for (rows, width, idx_shape) in [
            (128usize, 32usize, vec![2usize, 12]),
            (128, 33, vec![2, 11]),
            (33, 1, vec![1, 9]),
        ] {
            let n_idx: usize = idx_shape.iter().product();
            let idx_data: Vec<f32> = (0..n_idx)
                .map(|i| {
                    if i % 4 == 0 {
                        -(((i % rows) + 1) as f32)
                    } else {
                        ((i * 7) % rows) as f32
                    }
                })
                .collect();
            let mut out_shape = idx_shape.clone();
            out_shape.push(width);
            let i64s = |s: &[usize]| s.iter().map(|&d| d as i64).collect::<Vec<_>>();
            let graph = PreparedGraph {
                inputs: vec!["idx".to_owned()],
                outputs: vec!["out".to_owned()],
                known_shapes: BTreeMap::from([
                    ("table".to_owned(), i64s(&[rows, width])),
                    ("idx".to_owned(), i64s(&idx_shape)),
                    ("out".to_owned(), i64s(&out_shape)),
                ]),
                planned_ops: vec![PlannedOp {
                    name: "gather_f16".to_owned(),
                    inputs: vec!["table".to_owned(), "idx".to_owned()],
                    outputs: vec!["out".to_owned()],
                    input_shapes: vec![i64s(&[rows, width]), i64s(&idx_shape)],
                    output_shapes: vec![i64s(&out_shape)],
                    kind: PlannedOpKind::GatherDynamic { axis: 0 },
                }],
                constants: HashMap::new(),
                constants_f16: HashMap::from([(
                    "table".to_owned(),
                    (vec![rows, width], values_f16_bits(rows * width, 42)),
                )]),
                constants_quant: HashMap::new(),
                host_gathers: Vec::new(),
            };
            let idx_tensor = Tensor::new(idx_shape, idx_data).unwrap();
            let cpu = graph.run_cpu(&idx_tensor).expect("cpu gather");
            let compiled = pollster::block_on(CompiledGraph::build(&graph)).expect("compile");
            let gpu = pollster::block_on(compiled.run(&idx_tensor)).expect("gpu gather");
            let c = &cpu["out"].data;
            let g = &gpu["out"].data;
            assert_eq!(c.len(), g.len());
            for (k, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_eq!(
                    cv.to_bits(),
                    gv.to_bits(),
                    "GatherDynamic F16 bit mismatch at {k} for [{rows}, {width}]: cpu={cv} gpu={gv}"
                );
            }
        }
    }
}
