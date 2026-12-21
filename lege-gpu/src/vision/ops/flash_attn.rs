//! Tiled online-softmax FlashAttention (`Br = 16`, `Bc = 16`, `D <= 64`).
//! Fast path (`FLASH_ATTENTION_VEC4_WGSL`): `D % 4 == 0 && !k_transposed`, `workgroup_size = 128`,
//! `vec4<f32>` storage loads/stores and shared tiles (`13.5 KiB <= 16 KiB` workgroup memory),
//! plus exact local-window `k`-tile skipping.
//! General path (`FLASH_ATTENTION_WGSL`): supports arbitrary `D <= 64` and `k_transposed = true`.
pub(crate) const FLASH_ATTENTION_VEC4_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       Q      : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       K      : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       V      : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       bias   : array<f32>;
@group(0) @binding(4) var<storage, read_write> out    : array<vec4<f32>>;
@group(0) @binding(5) var<storage, read>       params : array<u32>;

var<workgroup> Q_tile  : array<vec4<f32>, 256>;
var<workgroup> K_tile  : array<vec4<f32>, 256>;
var<workgroup> V_tile  : array<vec4<f32>, 256>;
var<workgroup> S_tile  : array<f32, 256>;
var<workgroup> row_red : array<f32, 128>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let B = params[0];
    let H = params[1];
    let L_q = params[2];
    let L_k = params[3];
    let D = params[4];
    let d4 = D / 4u;
    let scale = bitcast<f32>(params[5]);
    let has_bias = params[7];
    let bias_sb = params[8];
    let bias_sh = params[9];
    let bias_sq = params[10];
    let bias_sk = params[11];
    let has_window = params[12];
    let window_radius = params[13];
    let window_radius_i = i32(window_radius);
    let neg_mask_val = bitcast<f32>(params[14]);

    let q_base = wg.x * 16u;
    let h = wg.y;
    let b = wg.z;
    if (b >= B || h >= H || q_base >= L_q) {
        return;
    }

    let bh = b * H + h;
    let row = tid / 8u;
    let lane = tid % 8u;
    let q_idx = q_base + row;
    let q_valid = q_idx < L_q;

    let q_tile_vecs = 16u * d4;
    for (var idx = tid; idx < q_tile_vecs; idx = idx + 128u) {
        let r = idx / d4;
        let dv = idx % d4;
        let qi = q_base + r;
        var v = vec4<f32>(0.0f);
        if (qi < L_q) {
            v = Q[(bh * L_q + qi) * d4 + dv];
        }
        Q_tile[r * 16u + dv] = v;
    }
    workgroupBarrier();

    var k_begin = 0u;
    var k_end = L_k;
    if (has_window != 0u && L_q <= L_k && neg_mask_val <= -1000.0f) {
        let min_k = select(0u, q_base - window_radius, q_base > window_radius);
        k_begin = (min_k >> 4u) << 4u;
        k_end = min(q_base + 16u + window_radius, L_k);
    }

    var m_i = -3.4028234663852886e38f;
    var l_i = 0.0f;
    var has_m = false;
    var o_acc0 = vec4<f32>(0.0f);
    var o_acc1 = vec4<f32>(0.0f);
    let d_v0 = lane;
    let d_v1 = lane + 8u;
    let use0 = d_v0 < d4;
    let use1 = d_v1 < d4;

    for (var k_start = k_begin; k_start < k_end; k_start = k_start + 16u) {
        for (var idx = tid; idx < q_tile_vecs; idx = idx + 128u) {
            let c = idx / d4;
            let dv = idx % d4;
            let ki = k_start + c;
            var kv = vec4<f32>(0.0f);
            var vv = vec4<f32>(0.0f);
            if (ki < L_k) {
                let base_kv = (bh * L_k + ki) * d4 + dv;
                kv = K[base_kv];
                vv = V[base_kv];
            }
            let tile_idx = c * 16u + dv;
            K_tile[tile_idx] = kv;
            V_tile[tile_idx] = vv;
        }
        workgroupBarrier();

        let k0 = k_start + lane;
        let k1 = k0 + 8u;
        let valid0 = q_valid && (k0 < L_k);
        let valid1 = q_valid && (k1 < L_k);

        var s0 = -3.4028234663852886e38f;
        var s1 = -3.4028234663852886e38f;
        if (valid0) {
            var dot0 = vec4<f32>(0.0f);
            var dot1 = vec4<f32>(0.0f);
            let q_off = row * 16u;
            let k0_off = lane * 16u;
            let k1_off = (lane + 8u) * 16u;
            for (var dv = 0u; dv < d4; dv = dv + 1u) {
                let qv = Q_tile[q_off + dv];
                dot0 = fma(qv, K_tile[k0_off + dv], dot0);
                dot1 = fma(qv, K_tile[k1_off + dv], dot1);
            }
            s0 = (dot0.x + dot0.y + dot0.z + dot0.w) * scale;
            if (has_bias != 0u) {
                s0 = s0 + bias[b * bias_sb + h * bias_sh + q_idx * bias_sq + k0 * bias_sk];
            }
            if (has_window != 0u && abs(i32(q_idx) - i32(k0)) > window_radius_i) {
                s0 = s0 + neg_mask_val;
            }
            s0 = max(s0, -3.4028234663852886e38f);

            if (valid1) {
                s1 = (dot1.x + dot1.y + dot1.z + dot1.w) * scale;
                if (has_bias != 0u) {
                    s1 = s1 + bias[b * bias_sb + h * bias_sh + q_idx * bias_sq + k1 * bias_sk];
                }
                if (has_window != 0u && abs(i32(q_idx) - i32(k1)) > window_radius_i) {
                    s1 = s1 + neg_mask_val;
                }
                s1 = max(s1, -3.4028234663852886e38f);
            }
        }

        row_red[tid] = max(s0, s1);
        workgroupBarrier();
        if (lane == 0u) {
            let base = row * 8u;
            var tmax = row_red[base];
            tmax = max(tmax, row_red[base + 1u]);
            tmax = max(tmax, row_red[base + 2u]);
            tmax = max(tmax, row_red[base + 3u]);
            tmax = max(tmax, row_red[base + 4u]);
            tmax = max(tmax, row_red[base + 5u]);
            tmax = max(tmax, row_red[base + 6u]);
            tmax = max(tmax, row_red[base + 7u]);
            row_red[base] = tmax;
        }
        workgroupBarrier();
        let tile_max = row_red[row * 8u];

        var alpha = 1.0f;
        var m_new = m_i;
        if (q_valid) {
            if (!has_m) {
                m_new = tile_max;
                alpha = 0.0f;
            } else {
                m_new = max(m_i, tile_max);
                alpha = exp(m_i - m_new);
            }
        }

        let p0 = select(0.0f, exp(s0 - m_new), valid0);
        let p1 = select(0.0f, exp(s1 - m_new), valid1);
        S_tile[row * 16u + lane] = p0;
        S_tile[row * 16u + lane + 8u] = p1;

        row_red[tid] = p0 + p1;
        workgroupBarrier();
        if (lane == 0u) {
            let base = row * 8u;
            let tsum = row_red[base] + row_red[base + 1u] + row_red[base + 2u] + row_red[base + 3u]
                + row_red[base + 4u] + row_red[base + 5u] + row_red[base + 6u] + row_red[base + 7u];
            row_red[base] = tsum;
        }
        workgroupBarrier();

        if (q_valid) {
            l_i = l_i * alpha + row_red[row * 8u];
            m_i = m_new;
            has_m = true;
        }

        o_acc0 = o_acc0 * alpha;
        o_acc1 = o_acc1 * alpha;
        let s_base = row * 16u;
        for (var c = 0u; c < 16u; c = c + 1u) {
            let p = S_tile[s_base + c];
            let v_base = c * 16u;
            if (use0) {
                o_acc0 = fma(vec4<f32>(p), V_tile[v_base + d_v0], o_acc0);
            }
            if (use1) {
                o_acc1 = fma(vec4<f32>(p), V_tile[v_base + d_v1], o_acc1);
            }
        }
        workgroupBarrier();
    }

    if (q_valid) {
        let inv_l = select(0.0f, 1.0f / l_i, has_m && l_i > 0.0f);
        let out_base = (bh * L_q + q_idx) * d4;
        if (use0) {
            out[out_base + d_v0] = o_acc0 * inv_l;
        }
        if (use1) {
            out[out_base + d_v1] = o_acc1 * inv_l;
        }
    }
}
"#;

/// Scalar fallback FlashAttention (`D <= 64`, supports `D % 4 != 0` and `k_transposed = true`).
/// Workgroup memory footprint: `Q_tile(4096) + K_tile(4096) + V_tile(4096) + S_tile(1024) +
/// row_red(256) + row_any(256) = 13824 B <= 16 KiB` (WebGPU minimum shared-memory floor).
pub(crate) const FLASH_ATTENTION_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       Q      : array<f32>;
@group(0) @binding(1) var<storage, read>       K      : array<f32>;
@group(0) @binding(2) var<storage, read>       V      : array<f32>;
@group(0) @binding(3) var<storage, read>       bias   : array<f32>;
@group(0) @binding(4) var<storage, read_write> out    : array<f32>;
@group(0) @binding(5) var<storage, read>       params : array<u32>;

var<workgroup> Q_tile  : array<f32, 1024>;
var<workgroup> K_tile  : array<f32, 1024>;
var<workgroup> V_tile  : array<f32, 1024>;
var<workgroup> S_tile  : array<f32, 256>;
var<workgroup> row_red : array<f32, 64>;
var<workgroup> row_any : array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let B = params[0];
    let H = params[1];
    let L_q = params[2];
    let L_k = params[3];
    let D = params[4];
    let scale = bitcast<f32>(params[5]);
    let k_transposed = params[6];
    let has_bias = params[7];
    let bias_sb = params[8];
    let bias_sh = params[9];
    let bias_sq = params[10];
    let bias_sk = params[11];
    let has_window = params[12];
    let window_radius = i32(params[13]);
    let neg_mask_val = bitcast<f32>(params[14]);

    let q_base = wg.x * 16u;
    let h = wg.y;
    let b = wg.z;
    if (b >= B || h >= H || q_base >= L_q) {
        return;
    }

    let bh = b * H + h;
    let row = tid / 4u;
    let lane = tid % 4u;
    let q_idx = q_base + row;
    let q_valid = q_idx < L_q;

    let q_tile_elems = 16u * D;
    for (var idx = tid; idx < q_tile_elems; idx = idx + 64u) {
        let r = idx / D;
        let d = idx % D;
        let qi = q_base + r;
        var v = 0.0f;
        if (qi < L_q) {
            v = Q[(bh * L_q + qi) * D + d];
        }
        Q_tile[r * 64u + d] = v;
    }
    workgroupBarrier();

    var k_begin = 0u;
    var k_end = L_k;
    if (has_window != 0u && L_q <= L_k && neg_mask_val <= -1000.0f) {
        let wr = u32(window_radius);
        let min_k = select(0u, q_base - wr, q_base > wr);
        k_begin = (min_k >> 4u) << 4u;
        k_end = min(q_base + 16u + wr, L_k);
    }

    var m_i = -3.4028234663852886e38f;
    var l_i = 0.0f;
    var has_m = false;
    var o_acc : array<f32, 16>;
    for (var j = 0u; j < 16u; j = j + 1u) {
        o_acc[j] = 0.0f;
    }

    for (var k_start = k_begin; k_start < k_end; k_start = k_start + 16u) {
        for (var idx = tid; idx < q_tile_elems; idx = idx + 64u) {
            if (k_transposed == 0u) {
                let c = idx / D;
                let d = idx % D;
                let ki = k_start + c;
                var kv = 0.0f;
                if (ki < L_k) {
                    kv = K[(bh * L_k + ki) * D + d];
                }
                K_tile[c * 64u + d] = kv;
            } else {
                let d = idx / 16u;
                let c = idx % 16u;
                let ki = k_start + c;
                var kv = 0.0f;
                if (ki < L_k) {
                    kv = K[(bh * D + d) * L_k + ki];
                }
                K_tile[c * 64u + d] = kv;
            }
            let vc = idx / D;
            let vd = idx % D;
            let vki = k_start + vc;
            var vv = 0.0f;
            if (vki < L_k) {
                vv = V[(bh * L_k + vki) * D + vd];
            }
            V_tile[vc * 64u + vd] = vv;
        }
        workgroupBarrier();

        var s_vals : array<f32, 4>;
        var s_valid : array<bool, 4>;
        var local_max = -3.4028234663852886e38f;
        var local_any = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = lane + j * 4u;
            let ki = k_start + c;
            let valid = q_valid && (ki < L_k);
            var score = 0.0f;
            if (valid) {
                var dot = 0.0f;
                let q_off = row * 64u;
                let k_off = c * 64u;
                for (var d = 0u; d < D; d = d + 1u) {
                    dot = fma(Q_tile[q_off + d], K_tile[k_off + d], dot);
                }
                score = dot * scale;
                if (has_bias != 0u) {
                    let b_idx = b * bias_sb + h * bias_sh + q_idx * bias_sq + ki * bias_sk;
                    score = score + bias[b_idx];
                }
                if (has_window != 0u) {
                    if (abs(i32(q_idx) - i32(ki)) > window_radius) {
                        score = score + neg_mask_val;
                    }
                }
                score = max(score, -3.4028234663852886e38f);
                if (local_any == 0u) {
                    local_max = score;
                    local_any = 1u;
                } else {
                    local_max = max(local_max, score);
                }
            }
            s_vals[j] = score;
            s_valid[j] = valid;
        }

        row_red[tid] = local_max;
        row_any[tid] = local_any;
        workgroupBarrier();
        if (lane < 2u) {
            let a_any = row_any[tid];
            let b_any = row_any[tid + 2u];
            if (a_any == 0u && b_any != 0u) {
                row_red[tid] = row_red[tid + 2u];
            } else if (a_any != 0u && b_any != 0u) {
                row_red[tid] = max(row_red[tid], row_red[tid + 2u]);
            }
            row_any[tid] = a_any | b_any;
        }
        workgroupBarrier();
        if (lane == 0u) {
            let a_any = row_any[tid];
            let b_any = row_any[tid + 1u];
            if (a_any == 0u && b_any != 0u) {
                row_red[tid] = row_red[tid + 1u];
            } else if (a_any != 0u && b_any != 0u) {
                row_red[tid] = max(row_red[tid], row_red[tid + 1u]);
            }
            row_any[tid] = a_any | b_any;
        }
        workgroupBarrier();

        let tile_any = row_any[row * 4u] != 0u;
        let tile_max = row_red[row * 4u];

        var alpha = 1.0f;
        var m_new = m_i;
        if (tile_any) {
            if (!has_m) {
                m_new = tile_max;
                alpha = 0.0f;
            } else {
                m_new = max(m_i, tile_max);
                alpha = exp(m_i - m_new);
            }
        }

        var local_sum = 0.0f;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = lane + j * 4u;
            var p = 0.0f;
            if (tile_any && s_valid[j]) {
                p = exp(s_vals[j] - m_new);
                local_sum = local_sum + p;
            }
            S_tile[row * 16u + c] = p;
        }

        row_red[tid] = local_sum;
        workgroupBarrier();
        if (lane < 2u) {
            row_red[tid] = row_red[tid] + row_red[tid + 2u];
        }
        workgroupBarrier();
        if (lane == 0u) {
            row_red[tid] = row_red[tid] + row_red[tid + 1u];
        }
        workgroupBarrier();

        if (tile_any) {
            let tile_sum = row_red[row * 4u];
            l_i = l_i * alpha + tile_sum;
            m_i = m_new;
            has_m = true;
        }

        for (var j = 0u; j < 16u; j = j + 1u) {
            o_acc[j] = o_acc[j] * alpha;
        }
        for (var c = 0u; c < 16u; c = c + 1u) {
            let p = S_tile[row * 16u + c];
            for (var j = 0u; j < 16u; j = j + 1u) {
                let d = lane + j * 4u;
                if (d < D) {
                    o_acc[j] = fma(p, V_tile[c * 64u + d], o_acc[j]);
                }
            }
        }
        workgroupBarrier();
    }

    if (q_valid) {
        let inv_l = select(0.0f, 1.0f / l_i, has_m && l_i > 0.0f);
        let out_base = (bh * L_q + q_idx) * D;
        for (var j = 0u; j < 16u; j = j + 1u) {
            let d = lane + j * 4u;
            if (d < D) {
                out[out_base + d] = o_acc[j] * inv_l;
            }
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use crate::vision::onnx::graph::PreparedGraph;
    use crate::vision::onnx::types::{PlannedOp, PlannedOpKind};
    use crate::vision::ops::test_util::{assert_gpu_matches_cpu_named, values};
    use crate::vision::reference::Tensor;

    fn run_flash_case(
        b: usize,
        h: usize,
        l_q: usize,
        l_k: usize,
        d: usize,
        scale: f32,
        k_transposed: bool,
        local_window_radius: Option<usize>,
        neg_mask_value: f32,
        bias_shape: Option<Vec<usize>>,
    ) {
        let q_shape = vec![b, h, l_q, d];
        let k_shape = if k_transposed {
            vec![b, h, d, l_k]
        } else {
            vec![b, h, l_k, d]
        };
        let v_shape = vec![b, h, l_k, d];

        let mut inputs = vec!["q".to_owned(), "k".to_owned(), "v".to_owned()];
        let mut known_shapes = BTreeMap::from([
            ("q".into(), q_shape.iter().map(|&x| x as i64).collect()),
            ("k".into(), k_shape.iter().map(|&x| x as i64).collect()),
            ("v".into(), v_shape.iter().map(|&x| x as i64).collect()),
            (
                "out".into(),
                vec![b as i64, h as i64, l_q as i64, d as i64],
            ),
        ]);
        let mut op_inputs = vec!["q".to_owned(), "k".to_owned(), "v".to_owned()];
        let mut op_in_shapes = vec![
            known_shapes["q"].clone(),
            known_shapes["k"].clone(),
            known_shapes["v"].clone(),
        ];

        let mut runtime_inputs = HashMap::from([
            (
                "q".to_owned(),
                Tensor::new(q_shape.clone(), values(b * h * l_q * d, 11)).unwrap(),
            ),
            (
                "k".to_owned(),
                Tensor::new(k_shape.clone(), values(b * h * l_k * d, 23)).unwrap(),
            ),
            (
                "v".to_owned(),
                Tensor::new(v_shape.clone(), values(b * h * l_k * d, 37)).unwrap(),
            ),
        ]);

        let has_bias = bias_shape.is_some();
        if let Some(bs) = bias_shape {
            let n_bias: usize = bs.iter().product();
            let mut bias_data = values(n_bias, 53);
            if bs == vec![b, 1, 1, l_k] && l_k > 8 {
                for bk in 0..b {
                    for k in (l_k - 4)..l_k {
                        bias_data[bk * l_k + k] = -10000.0;
                    }
                }
            }
            let bs_i64: Vec<i64> = bs.iter().map(|&x| x as i64).collect();
            inputs.push("bias".to_owned());
            known_shapes.insert("bias".to_owned(), bs_i64.clone());
            op_inputs.push("bias".to_owned());
            op_in_shapes.push(bs_i64);
            runtime_inputs.insert("bias".to_owned(), Tensor::new(bs, bias_data).unwrap());
        }

        let graph = PreparedGraph {
            inputs,
            outputs: vec!["out".to_owned()],
            known_shapes,
            planned_ops: vec![PlannedOp {
                name: "flash_attn".to_owned(),
                inputs: op_inputs,
                outputs: vec!["out".to_owned()],
                input_shapes: op_in_shapes,
                output_shapes: vec![vec![b as i64, h as i64, l_q as i64, d as i64]],
                kind: PlannedOpKind::FlashAttention {
                    scale,
                    k_transposed,
                    local_window_radius,
                    neg_mask_value,
                    has_bias,
                },
            }],
            constants: HashMap::new(),
            constants_f16: HashMap::new(),
            constants_quant: HashMap::new(),
            host_gathers: Vec::new(),
        };
        assert_gpu_matches_cpu_named(&graph, &runtime_inputs, 1e-4);
    }

    #[test]
    fn flash_attention_matches_reference_on_non_multiple_and_head_shapes() {
        // HL0/HL1 style L_q = L_k = 40 (not divisible by 16) with both K layouts
        run_flash_case(2, 4, 40, 40, 64, 0.125, false, None, 0.0, Some(vec![2, 1, 1, 40]));
        run_flash_case(2, 4, 40, 40, 64, 0.125, true, None, 0.0, Some(vec![2, 1, 1, 40]));
        // Odd small L_k < Bc=16 and odd D < 64
        run_flash_case(1, 2, 17, 5, 13, 0.25, false, None, 0.0, None);
    }

    #[test]
    fn flash_attention_matches_reference_with_local_window_and_4d_bias() {
        run_flash_case(
            2,
            3,
            256,
            256,
            64,
            0.125,
            false,
            Some(64),
            -10000.0,
            Some(vec![2, 1, 1, 256]),
        );
        // Partial d4 (< 8 vec4 lanes) on vec4 fast path + window
        run_flash_case(
            1,
            2,
            73,
            73,
            16,
            0.25,
            false,
            Some(16),
            -10000.0,
            Some(vec![1, 1, 1, 73]),
        );
        run_flash_case(
            1,
            2,
            65,
            70,
            32,
            0.1767767,
            true,
            Some(16),
            -10000.0,
            Some(vec![1, 1, 65, 70]),
        );
    }
}
