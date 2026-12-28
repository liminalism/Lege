//! Tiled GEMM for MatMul (batched, broadcast) and Gemm.
//! C[z,m,n] = alpha * sum_k A[z,m,k] * B[z,k,n] (+ beta * bias); A(m,k) at `lhs_off(z) + m*a_rs + k*a_ks`,
//! B(k,n) at `rhs_off(z) + k*b_ks + n*b_cs`; output contiguous `[batch..., M, N]`.
//! Dispatch: `(ceil(M/64), ceil(N/64), batch)`. Bindings: a, b, c = bias, res = residual, out, params.
//! params (25 x u32):
//!   [0] M  [1] N  [2] K  [3] a_rs  [4] a_ks  [5] b_ks  [6] b_cs  [7] batch_rank (0..=4)
//!   [8..12] output batch dims  [12..16] lhs batch strides (0 = broadcast)  [16..20] rhs batch strides
//!   [20] bias mode: 0 none, 1 scalar, 2 per column, 3 per row, 4 full MxN
//!   [21] alpha bits  [22] beta bits  [23] activation (0 none, 1 GELU, 2 ReLU), after the bias
//!   [24] residual: 1 adds `res` (output layout) after the activation
pub(crate) const MATMUL_TILED_WGSL: &str = include_str!("matmul_tiled.wgsl");

pub(crate) const MATMUL_TILED_VEC4_WGSL: &str = include_str!("matmul_tiled_vec4.wgsl");

pub(crate) fn vec4_eligible(
    k: usize,
    n: usize,
    a_strides: (usize, usize),
    b_strides: (usize, usize),
    lhs_batch: &[u32],
    rhs_batch: &[u32],
) -> bool {
    a_strides.1 == 1
        && b_strides.1 == 1
        && k.is_multiple_of(4)
        && n.is_multiple_of(4)
        && a_strides.0.is_multiple_of(4)
        && b_strides.0.is_multiple_of(4)
        && lhs_batch
            .iter()
            .chain(rhs_batch)
            .all(|s| s.is_multiple_of(4))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tiled_params(
    m: usize,
    n: usize,
    k: usize,
    a_strides: (usize, usize),
    b_strides: (usize, usize),
    batch_dims: &[usize],
    lhs_batch: &[u32],
    rhs_batch: &[u32],
    bias_mode: u32,
    alpha: f32,
    beta: f32,
    act: u32,
    residual: bool,
) -> [u32; 25] {
    let mut p = [0u32; 25];
    p[0] = m as u32;
    p[1] = n as u32;
    p[2] = k as u32;
    p[3] = a_strides.0 as u32;
    p[4] = a_strides.1 as u32;
    p[5] = b_strides.0 as u32;
    p[6] = b_strides.1 as u32;
    p[7] = batch_dims.len() as u32;
    for (d, &size) in batch_dims.iter().enumerate() {
        p[8 + d] = size as u32;
        p[12 + d] = lhs_batch[d];
        p[16 + d] = rhs_batch[d];
    }
    p[20] = bias_mode;
    p[21] = alpha.to_bits();
    p[22] = beta.to_bits();
    p[23] = act;
    p[24] = residual as u32;
    p
}

pub(crate) fn tiled_dispatch(m: usize, n: usize, batch: usize) -> Option<[u32; 3]> {
    let gx = m.div_ceil(64);
    let gy = n.div_ceil(64);
    if gx > 65535 || gy > 65535 || batch > 65535 || batch == 0 {
        return None;
    }
    Some([gx as u32, gy as u32, batch as u32])
}

#[cfg(test)]
mod tests {
    use crate::vision::onnx::types::{Activation, PlannedOpKind};
    use crate::vision::ops::test_util::{assert_gpu_matches_cpu_f16, one_op_graph, values_f16};

    fn mm(in_shape: &[usize], w: &[usize], out: &[usize]) {
        let g = one_op_graph(
            PlannedOpKind::MatMul,
            in_shape,
            vec![("w", w.to_vec(), values_f16(w.iter().product(), 7))],
            out,
        );
        assert_gpu_matches_cpu_f16(&g, in_shape);
    }

    fn fused_mm((m, k, n): (usize, usize, usize), act: Activation, bias: bool, residual: bool) {
        let mut consts = vec![("w", vec![k, n], values_f16(k * n, 7))];
        if bias {
            consts.push(("bias", vec![n], values_f16(n, 11)));
        }
        if residual {
            consts.push(("res", vec![1, m, n], values_f16(m * n, 13)));
        }
        let kind = PlannedOpKind::FusedMatMul {
            alpha: 0.5,
            trans_b: false,
            has_bias: bias,
            has_residual: residual,
            act,
            out_shape: vec![1, m, n],
        };
        let g = one_op_graph(kind, &[m, k], consts, &[1, m, n]);
        assert_gpu_matches_cpu_f16(&g, &[m, k]);
    }

    fn gemm((m, k, n): (usize, usize, usize), (ta, tb): (bool, bool), bias: Option<Vec<usize>>) {
        let a = if ta { vec![k, m] } else { vec![m, k] };
        let b = if tb { vec![n, k] } else { vec![k, n] };
        let mut consts = vec![("w", b.clone(), values_f16(b.iter().product(), 7))];
        if let Some(cs) = bias {
            let len = cs.iter().product();
            consts.push(("c", cs, values_f16(len, 11)));
        }
        let kind = PlannedOpKind::Gemm {
            alpha: 0.75,
            beta: 1.5,
            trans_a: ta,
            trans_b: tb,
        };
        let g = one_op_graph(kind, &a, consts, &[m, n]);
        assert_gpu_matches_cpu_f16(&g, &a);
    }

    #[test]
    fn fused_matmul_epilogue_matches_reference() {
        for &(m, k, n) in &[(70, 48, 132), (37, 64, 66)] {
            for act in [Activation::None, Activation::Gelu, Activation::Relu] {
                for &(bias, residual) in
                    &[(false, false), (true, false), (true, true), (false, true)]
                {
                    fused_mm((m, k, n), act, bias, residual);
                }
            }
        }
    }

    #[test]
    fn tiled_matmul_matches_reference_for_odd_2d_shapes() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 5, 7),
            (65, 17, 130),
            (200, 384, 70),
            (130, 64, 196),
            (260, 384, 516),
        ] {
            mm(&[m, k], &[k, n], &[m, n]);
        }
    }

    #[test]
    fn tiled_matmul_matches_reference_with_batch_broadcast() {
        mm(&[2, 3, 70, 33], &[33, 66], &[2, 3, 70, 66]);
        mm(&[2, 3, 70, 33], &[1, 3, 33, 66], &[2, 3, 70, 66]);
        mm(&[2, 6, 130, 64], &[1, 6, 64, 132], &[2, 6, 130, 132]);
    }

    #[test]
    fn tiled_gemm_matches_reference_for_transposes_and_bias_shapes() {
        for &(m, k, n) in &[(67, 45, 90), (68, 48, 92)] {
            for &(ta, tb) in &[(false, false), (true, false), (false, true), (true, true)] {
                for bias in [
                    None,
                    Some(vec![n]),
                    Some(vec![m, n]),
                    Some(vec![1]),
                    Some(vec![m, 1]),
                ] {
                    gemm((m, k, n), (ta, tb), bias);
                }
            }
        }
    }

    #[test]
    fn native_f16_matmul_and_fused_matmul_match_cpu_including_n1_and_odd_shapes() {
        use crate::vision::ops::test_util::{one_op_graph_f16, values_f16_bits};

        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 33, 1),
            (4, 768, 1),
            (4, 768, 2),
            (3, 5, 7),
            (65, 17, 130),
            (4, 768, 1152),
        ] {
            let g = one_op_graph_f16(
                PlannedOpKind::MatMul,
                &[m, k],
                vec![("w", vec![k, n], values_f16_bits(k * n, 7))],
                vec![],
                &[m, n],
            );
            assert_gpu_matches_cpu_f16(&g, &[m, k]);
        }

        // Batched broadcast with F16 RHS
        let g = one_op_graph_f16(
            PlannedOpKind::MatMul,
            &[2, 3, 70, 33],
            vec![("w", vec![1, 3, 33, 66], values_f16_bits(3 * 33 * 66, 9))],
            vec![],
            &[2, 3, 70, 66],
        );
        assert_gpu_matches_cpu_f16(&g, &[2, 3, 70, 33]);

        // FusedMatMul with F16 weight, N=1 and N=66, bias, residual, activations
        for &(m, k, n) in &[(4, 768, 1), (4, 768, 2), (37, 64, 66)] {
            for act in [Activation::None, Activation::Gelu, Activation::Relu] {
                let g = one_op_graph_f16(
                    PlannedOpKind::FusedMatMul {
                        alpha: 0.5,
                        trans_b: false,
                        has_bias: true,
                        has_residual: true,
                        act,
                        out_shape: vec![1, m, n],
                    },
                    &[1, m, k],
                    vec![("w", vec![k, n], values_f16_bits(k * n, 17))],
                    vec![
                        ("bias", vec![n], values_f16(n, 11)),
                        ("res", vec![1, m, n], values_f16(m * n, 13)),
                    ],
                    &[1, m, n],
                );
                assert_gpu_matches_cpu_f16(&g, &[1, m, k]);
            }
        }
    }

    #[test]
    fn native_f16_gemm_matches_cpu_including_n1_and_biases() {
        use crate::vision::ops::test_util::{one_op_graph_f16, values_f16_bits};

        for &(m, k, n) in &[(3, 33, 1), (4, 768, 1), (4, 768, 2), (67, 45, 90)] {
            for ta in [false, true] {
                let a = if ta { vec![k, m] } else { vec![m, k] };
                for bias in [None, Some(vec![n]), Some(vec![1]), Some(vec![m, n])] {
                    let mut f32_consts = Vec::new();
                    if let Some(cs) = bias {
                        let len = cs.iter().product();
                        f32_consts.push(("c", cs, values_f16(len, 11)));
                    }
                    let g = one_op_graph_f16(
                        PlannedOpKind::Gemm {
                            alpha: 0.75,
                            beta: 1.5,
                            trans_a: ta,
                            trans_b: false,
                        },
                        &a,
                        vec![("w", vec![k, n], values_f16_bits(k * n, 7))],
                        f32_consts,
                        &[m, n],
                    );
                    assert_gpu_matches_cpu_f16(&g, &a);
                }
            }
        }
    }

    #[test]
    fn native_f16_coop_simt_and_fallback_kernels_match_cpu() {
        use crate::vision::onnx::attrs::f16_bits_to_f32;
        use crate::vision::ops::gemm::GEMM_F16_WGSL;
        use crate::vision::ops::gemm_gen::{coop_gemm_f16_wgsl, simt_gemm_f16_wgsl};
        use crate::vision::ops::matmul::MATMUL_F16_WGSL;
        use crate::vision::ops::test_util::values_f16_bits;
        use crate::vision::runtime::device::{GpuContext, dispatch_compute};

        let ctx = pollster::block_on(GpuContext::shared()).expect("gpu context");

        for &(m, k, n) in &[(3, 33, 1), (4, 768, 1), (4, 768, 2), (65, 48, 67)] {
            let a = values_f16(m * k, 3);
            let mut b_u16 = values_f16_bits(k * n, 7);
            let b_f32: Vec<f32> = b_u16.iter().map(|&h| f16_bits_to_f32(h)).collect();
            if b_u16.len() % 2 == 1 {
                b_u16.push(0);
            }
            let b_bytes: &[u8] = bytemuck::cast_slice(&b_u16);
            let a_bytes: &[u8] = bytemuck::cast_slice(&a);
            let zero = [0u8; 16];

            let mut cpu = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f32;
                    for kk in 0..k {
                        sum += a[r * k + kk] * b_f32[kk * n + c];
                    }
                    cpu[r * n + c] = sum;
                }
            }

            let tiled_params = super::tiled_params(
                m,
                n,
                k,
                (k, 1),
                (n, 1),
                &[],
                &[],
                &[],
                0,
                1.0,
                1.0,
                0,
                false,
            );
            let disp = super::tiled_dispatch(m, n, 1).unwrap();
            let check = |label: &str, got_bytes: Vec<u8>| {
                let got: &[f32] = bytemuck::cast_slice(&got_bytes);
                let worst = cpu
                    .iter()
                    .zip(got)
                    .map(|(e, g)| (e - g).abs() / (1.0 + e.abs()))
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= 1e-4,
                    "{label} ({m}x{k}x{n}) exceeded tolerance: {worst}"
                );
            };

            // 1. SIMT F16 tiled kernel (always tested, even when coop is active!)
            let simt_out = pollster::block_on(dispatch_compute(
                &ctx,
                simt_gemm_f16_wgsl(),
                &[a_bytes, b_bytes, &zero, &zero],
                m * n * 4,
                bytemuck::cast_slice(&tiled_params),
                (disp[0], disp[1], disp[2]),
            ))
            .expect("simt_gemm_f16 dispatch");
            check("simt_gemm_f16", simt_out);

            // 2. Coop F16 tiled kernel (when adapter supports cooperative matrix)
            if ctx.supports_coop_gemm {
                let coop_out = pollster::block_on(dispatch_compute(
                    &ctx,
                    coop_gemm_f16_wgsl(),
                    &[a_bytes, b_bytes, &zero, &zero],
                    m * n * 4,
                    bytemuck::cast_slice(&tiled_params),
                    (disp[0], disp[1], disp[2]),
                ))
                .expect("coop_gemm_f16 dispatch");
                check("coop_gemm_f16", coop_out);
            }

            // 3. Non-tiled MATMUL_F16_WGSL fallback
            let mut mm_p = [0u32; 30];
            mm_p[0] = (m * n) as u32;
            mm_p[1] = 2;
            mm_p[2] = 2;
            mm_p[3] = 2;
            mm_p[4] = 0;
            mm_p[5] = m as u32;
            mm_p[6] = k as u32;
            mm_p[7] = n as u32;
            mm_p[8] = n as u32;
            mm_p[9] = 1;
            mm_p[20] = k as u32;
            mm_p[21] = 1;
            mm_p[28] = n as u32;
            mm_p[29] = 1;
            let mm_out = pollster::block_on(dispatch_compute(
                &ctx,
                MATMUL_F16_WGSL,
                &[a_bytes, b_bytes],
                m * n * 4,
                bytemuck::cast_slice(&mm_p),
                ((m * n).div_ceil(256) as u32, 1, 1),
            ))
            .expect("matmul_f16 dispatch");
            check("MATMUL_F16_WGSL", mm_out);

            // 4. Non-tiled GEMM_F16_WGSL fallback
            let gemm_p = [
                m as u32,
                n as u32,
                k as u32,
                0,
                0,
                0,
                0,
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ];
            let gemm_out = pollster::block_on(dispatch_compute(
                &ctx,
                GEMM_F16_WGSL,
                &[a_bytes, b_bytes, &zero],
                m * n * 4,
                bytemuck::cast_slice(&gemm_p),
                ((m * n).div_ceil(256) as u32, 1, 1),
            ))
            .expect("gemm_f16 dispatch");
            check("GEMM_F16_WGSL", gemm_out);
        }
    }
}
