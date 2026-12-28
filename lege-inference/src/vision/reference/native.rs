use super::Tensor;
use rayon::prelude::*;

const PANEL: usize = 16;

// These accumulators stay independent. Fusing multiply-add would change the frozen sums.
#[inline(always)]
fn panel_kernel(dst: &mut [f32], a: &[f32], b: &[[f32; PANEL]], n: usize) {
    let k = b.len();
    let [mut r0, mut r1, mut r2, mut r3] =
        std::array::from_fn(|r| <[f32; PANEL]>::try_from(&dst[r * n..r * n + PANEL]).unwrap());
    let (a0, a) = a.split_at(k);
    let (a1, a) = a.split_at(k);
    let (a2, a) = a.split_at(k);
    let a3 = &a[..k];
    for (d, col) in b.iter().enumerate() {
        for j in 0..PANEL {
            r0[j] += a0[d] * col[j];
            r1[j] += a1[d] * col[j];
            r2[j] += a2[d] * col[j];
            r3[j] += a3[d] * col[j];
        }
    }
    for (r, row) in [r0, r1, r2, r3].iter().enumerate() {
        dst[r * n..r * n + PANEL].copy_from_slice(row);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn avx2_panel(dst: &mut [f32], a: &[f32], b: &[[f32; PANEL]], n: usize) {
    panel_kernel(dst, a, b, n)
}

#[inline]
fn panel(dst: &mut [f32], a: &[f32], b: &[[f32; PANEL]], n: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was checked on the executing host.
        return unsafe { avx2_panel(dst, a, b, n) };
    }
    panel_kernel(dst, a, b, n)
}

// Four rows share a panel. For a transposed RHS, pack directly from the stored rows.
fn product(
    dst: &mut [f32],
    a: &[f32],
    b: &[f32],
    k: usize,
    n: usize,
    transposed: bool,
    packed: &mut Vec<[f32; PANEL]>,
) {
    let rows = dst.len() / n;
    let full = rows / 4 * 4;
    let width = n / PANEL * PANEL;
    if full > 0 && width > 0 {
        packed.resize(k, [0.; PANEL]);
        for j in (0..width).step_by(PANEL) {
            if transposed {
                for col in 0..PANEL {
                    let base = (j + col) * k;
                    for (p, &x) in packed.iter_mut().zip(&b[base..base + k]) {
                        p[col] = x;
                    }
                }
            } else {
                for (p, row) in packed.iter_mut().zip(b.chunks_exact(n)) {
                    p.copy_from_slice(&row[j..j + PANEL]);
                }
            }
            for r in (0..full).step_by(4) {
                panel(&mut dst[r * n + j..], &a[r * k..], packed, n);
            }
        }
    }
    for (r, line) in dst.chunks_exact_mut(n).enumerate() {
        let start = if r < full { width } else { 0 };
        if start == n {
            continue;
        }
        for d in 0..k {
            let x = a[r * k + d];
            for j in start..n {
                line[j] += x * b[if transposed { j * k + d } else { d * n + j }];
            }
        }
    }
}

pub(super) fn multiply(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    offsets: &[(usize, usize)],
) {
    multiply_rhs(out, a, b, [m, k, n], offsets, false)
}

pub(super) fn multiply_rhs(
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    offsets: &[(usize, usize)],
    transposed: bool,
) {
    if out.is_empty() || k == 0 {
        return;
    }
    let threads = rayon::current_num_threads();
    // Reuse deep panels across more rows when each worker can still take a full block.
    let block = if m >= 1024 && k >= 256 && m >= 96 * threads {
        96
    } else if m >= 32 {
        32
    } else {
        4
    };
    let run = |scratch: &mut Vec<[f32; PANEL]>, (group, mut dst): (usize, &mut [f32])| {
        let mut row = group * block;
        while !dst.is_empty() {
            let (left, right) = offsets[row / m];
            let count = (m - row % m).min(dst.len() / n);
            let (chunk, rest) = dst.split_at_mut(count * n);
            product(
                chunk,
                &a[left + (row % m) * k..],
                &b[right..right + k * n],
                k,
                n,
                transposed,
                scratch,
            );
            row += count;
            dst = rest;
        }
    };
    if out.len().saturating_mul(k) < 65536 || threads == 1 {
        let mut scratch = Vec::new();
        for chunk in out.chunks_mut(block * n).enumerate() {
            run(&mut scratch, chunk);
        }
    } else {
        out.par_chunks_mut(block * n)
            .enumerate()
            .for_each_init(Vec::new, run);
    }
}

pub(super) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    n: usize,
    d: usize,
) -> Tensor {
    const ROWS: usize = 64;
    let mut out = Tensor::zeros(q.shape.clone());
    let head = n * d;
    out.data
        .par_chunks_mut(head)
        .enumerate()
        .for_each(|(h, dst)| {
            let range = h * head..(h + 1) * head;
            let (q, k, v) = (
                &q.data[range.clone()],
                &k.data[range.clone()],
                &v.data[range],
            );
            dst.par_chunks_mut(ROWS * d)
                .enumerate()
                .with_min_len(4)
                .for_each_init(
                    || (vec![0.; ROWS * n], Vec::new()),
                    |(scratch, pack), (tile, dst)| {
                        let scores = &mut scratch[..dst.len() / d * n];
                        // Both products accumulate into their destinations.
                        scores.fill(0.);
                        product(scores, &q[tile * ROWS * d..], k, d, n, false, pack);
                        for row in scores.chunks_exact_mut(n) {
                            for x in row.iter_mut() {
                                *x = scale * *x;
                            }
                            super::softmax_row(row);
                        }
                        product(dst, scores, v, n, d, false, pack);
                    },
                );
        });
    out
}

pub(super) fn resize_planes(input: &Tensor, scales: &[f32], output: &mut Tensor) {
    let (ih, iw) = (input.shape[2], input.shape[3]);
    let (oh, ow) = (output.shape[2], output.shape[3]);
    let source = |i: usize, axis: usize| {
        ((i as f32 / scales[axis]).floor() as usize).min(input.shape[axis] - 1)
    };
    let xs: Vec<_> = (0..ow).map(|x| source(x, 3)).collect();
    output
        .data
        .par_chunks_mut(ow)
        .enumerate()
        .for_each(|(row, line)| {
            let base = (row / oh * ih + source(row % oh, 2)) * iw;
            for (dst, &x) in line.iter_mut().zip(&xs) {
                *dst = input.data[base + x];
            }
        });
}

pub(super) fn depthwise(out: &mut [f32], inputs: &[&Tensor], h: usize, w: usize) {
    let channels = inputs[0].shape[1];
    out.par_chunks_mut(h * w)
        .enumerate()
        .for_each(|(plane, dst)| {
            let c = plane % channels;
            let src = &inputs[0].data[plane * h * w..(plane + 1) * h * w];
            let weights = &inputs[1].data[c * 9..c * 9 + 9];
            let bias = inputs.get(2).map_or(0., |t| t.data[c]);
            for (y, row) in dst.chunks_exact_mut(w).enumerate() {
                row.fill(bias);
                for dy in 0..3 {
                    let yy = (y + dy).wrapping_sub(1);
                    if yy >= h {
                        continue;
                    }
                    let v = &src[yy * w..(yy + 1) * w];
                    let f = &weights[dy * 3..dy * 3 + 3];
                    row[0] += v[0] * f[1];
                    row[0] += v[1] * f[2];
                    for x in 1..w - 1 {
                        row[x] += v[x - 1] * f[0];
                        row[x] += v[x] * f[1];
                        row[x] += v[x + 1] * f[2];
                    }
                    row[w - 1] += v[w - 2] * f[0];
                    row[w - 1] += v[w - 1] * f[1];
                }
            }
        });
}

pub(super) fn max_pool(x: &Tensor, plan: &super::Pool2dPlan, out: &mut Tensor) {
    let (ih, iw) = (x.shape[2], x.shape[3]);
    let (oh, ow) = (out.shape[2], out.shape[3]);
    let [kh, kw] = plan.kernel_shape.map(|n| n as usize);
    let [sh, sw] = plan.strides.map(|n| n as usize);
    let [dh, dw] = plan.dilations.map(|n| n as usize);
    let (ph, pw) = (plan.pads[0] as usize, plan.pads[1] as usize);
    out.data
        .par_chunks_mut(oh * ow)
        .enumerate()
        .for_each(|(p, dst)| {
            let src = &x.data[p * ih * iw..(p + 1) * ih * iw];
            if [kh, kw, sh, sw, dh, dw, ph, pw] == [2, 2, 2, 2, 1, 1, 0, 0]
                && oh * 2 <= ih
                && ow * 2 <= iw
            {
                for (y, line) in dst.chunks_exact_mut(ow).enumerate() {
                    let (a, b) = src[2 * y * iw..].split_at(iw);
                    for (i, d) in line.iter_mut().enumerate() {
                        let j = i * 2;
                        *d = a[j].max(a[j + 1]).max(b[j]).max(b[j + 1]);
                    }
                }
                return;
            }
            dst.fill(f32::NEG_INFINITY);
            for (y, line) in dst.chunks_exact_mut(ow).enumerate() {
                for ky in 0..kh {
                    let iy = (y * sh + ky * dh).wrapping_sub(ph);
                    if iy >= ih {
                        continue;
                    }
                    let row = &src[iy * iw..(iy + 1) * iw];
                    for kx in 0..kw {
                        let ox = kx * dw;
                        for (i, d) in line.iter_mut().enumerate() {
                            if let Some(&v) = row.get((i * sw + ox).wrapping_sub(pw)) {
                                *d = d.max(v);
                            }
                        }
                    }
                }
            }
        });
}

// Apply the sparse F(2,3) transform in the same vertical-then-horizontal order as the reference.
#[inline]
fn patch(x: &[f32], h: usize, w: usize, y: usize, col: usize) -> [f32; 16] {
    let mut d = [[0.; 4]; 4];
    if y > 0 && y + 2 < h && col > 0 && col + 2 < w {
        for (r, line) in d.iter_mut().enumerate() {
            let base = (y + r - 1) * w + col - 1;
            line.copy_from_slice(&x[base..base + 4]);
        }
    } else {
        for (r, line) in d.iter_mut().enumerate() {
            let iy = (y + r).wrapping_sub(1);
            if iy >= h {
                continue;
            }
            let start = col.saturating_sub(1);
            let offset = usize::from(col == 0);
            let len = (4 - offset).min(w - start);
            let base = iy * w + start;
            line[offset..offset + len].copy_from_slice(&x[base..base + len]);
        }
    }
    let bt = |[a, b, c, d]: [f32; 4]| [a - c, b + c, c - b, b - d];
    let mut tmp = [[0.; 4]; 4];
    for j in 0..4 {
        let v = bt([d[0][j], d[1][j], d[2][j], d[3][j]]);
        for r in 0..4 {
            tmp[r][j] = v[r];
        }
    }
    let [a, b, c, d] = tmp.map(bt);
    [a, b, c, d].as_flattened().try_into().unwrap()
}

#[inline]
fn inverse(m: [f32; 16]) -> [f32; 4] {
    let top: [f32; 4] = std::array::from_fn(|i| m[i] + m[i + 4] + m[i + 8]);
    let bottom: [f32; 4] = std::array::from_fn(|i| m[i + 4] - m[i + 8] - m[i + 12]);
    let at = |[a, b, c, d]: [f32; 4]| [a + b + c, b - c - d];
    let [a, b] = at(top);
    let [c, d] = at(bottom);
    [a, b, c, d]
}

pub(super) fn winograd(
    inputs: &[&Tensor],
    bias: bool,
    h: usize,
    w: usize,
) -> anyhow::Result<Tensor> {
    use anyhow::ensure;
    ensure!(
        inputs.len() == 2 + usize::from(bias),
        "wrong Winograd inputs"
    );
    let (x, u) = (inputs[0], inputs[1]);
    ensure!(
        x.shape.len() == 4 && x.shape[0] == 1 && x.shape[2..] == [h, w] && h > 0 && w > 0,
        "wrong Winograd spatial dimensions"
    );
    let cin = x.shape[1];
    ensure!(
        u.shape.len() == 3 && u.shape[0] == 16 && u.shape[2] == cin && cin > 0,
        "wrong Winograd weight shape"
    );
    let cout = u.shape[1];
    ensure!(
        cout > 0 && (!bias || inputs[2].shape == [cout]),
        "wrong Winograd bias"
    );
    let mut out = Tensor::zeros(vec![1, cout, h, w]);
    // Each worker owns two complete output rows across all channels. No full-frame V or M.
    let mut stripes: Vec<Vec<_>> = (0..h.div_ceil(2))
        .map(|_| Vec::with_capacity(cout))
        .collect();
    for plane in out.data.chunks_exact_mut(h * w) {
        for (stripe, lines) in stripes.iter_mut().zip(plane.chunks_mut(2 * w)) {
            stripe.push(lines);
        }
    }
    // Each lane is a separate tile. Only the first len lanes reach the output on a short panel.
    let scratch = || vec![[0.; PANEL]; 16 * cin];
    let process = |v: &mut Vec<[f32; PANEL]>, (row, mut lines): (usize, Vec<&mut [f32]>)| {
        for start in (0..w.div_ceil(2)).step_by(PANEL) {
            let len = PANEL.min(w.div_ceil(2) - start);
            for (c, plane) in x.data.chunks_exact(h * w).enumerate() {
                for tile in 0..len {
                    let a = patch(plane, h, w, row * 2, (tile + start) * 2);
                    for e in 0..16 {
                        v[e * cin + c][tile] = a[e];
                    }
                }
            }
            for co in (0..cout).step_by(4) {
                let count = (cout - co).min(4);
                let mut m = [[0.; PANEL]; 16 * 4];
                for (e, b) in v.chunks_exact(cin).enumerate() {
                    let a = &u.data[(e * cout + co) * cin..];
                    let dst = &mut m[e * 4..e * 4 + count];
                    if count == 4 {
                        panel(dst.as_flattened_mut(), a, b, PANEL);
                    } else {
                        for (d, weights) in dst.iter_mut().zip(a.chunks_exact(cin)) {
                            for (&weight, col) in weights.iter().zip(b) {
                                for j in 0..PANEL {
                                    d[j] += weight * col[j];
                                }
                            }
                        }
                    }
                }
                for r in 0..count {
                    let offset = if bias { inputs[2].data[co + r] } else { 0. };
                    let dst = &mut lines[co + r];
                    for tile in 0..len {
                        let y = inverse(std::array::from_fn(|e| m[e * 4 + r][tile]));
                        let j = (tile + start) * 2;
                        dst[j] = y[0] + offset;
                        if j + 1 < w {
                            dst[j + 1] = y[1] + offset;
                        }
                        if dst.len() > w {
                            dst[w + j] = y[2] + offset;
                            if j + 1 < w {
                                dst[w + j + 1] = y[3] + offset;
                            }
                        }
                    }
                }
            }
        }
    };
    if h * w * cin * cout < 32768 || rayon::current_num_threads() == 1 {
        let mut buf = scratch();
        for stripe in stripes.into_iter().enumerate() {
            process(&mut buf, stripe);
        }
    } else {
        stripes
            .into_par_iter()
            .enumerate()
            .for_each_init(scratch, process);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::*;

    fn values(shape: &[usize]) -> Tensor {
        let len = shape.iter().product();
        Tensor::new(
            shape.to_vec(),
            (0..len)
                .map(|i| ((i * 11) % 31) as f32 / 17.0 - 0.7)
                .collect(),
        )
        .unwrap()
    }

    fn equal(op: PlannedOpKind, inputs: &[&Tensor]) {
        assert_eq!(
            run_op(&op, inputs).unwrap(),
            run_native_op(&op, inputs).unwrap()
        );
    }

    #[test]
    fn native_cpu_matmul_tails_and_broadcast() {
        for n in [1, 7, 63, 64, 65, 131] {
            for m in [1, 3, 4, 7, 12] {
                equal(
                    PlannedOpKind::MatMul,
                    &[&values(&[2, 1, m, 9]), &values(&[1, 3, 9, n])],
                );
                equal(
                    PlannedOpKind::WinogradBatchedGemm,
                    &[&values(&[16, m, 5]), &values(&[16, 5, n])],
                );
            }
        }
        equal(PlannedOpKind::MatMul, &[&values(&[9]), &values(&[9])]);
        equal(PlannedOpKind::MatMul, &[&values(&[3, 0]), &values(&[0, 5])]);
    }

    #[test]
    fn native_cpu_where_broadcast_rows() {
        let mask = Tensor::new(vec![2, 2, 1], vec![0., -2., f32::NAN, -0.]).unwrap();
        let scalar = values(&[]);
        for width in [0, 1, 17, 256] {
            let full = values(&[2, 2, width]);
            for (x, y) in [(&scalar, &full), (&full, &scalar), (&full, &full)] {
                equal(PlannedOpKind::Where, &[&mask, x, y]);
            }
        }
        equal(
            PlannedOpKind::Where,
            &[&mask, &values(&[17]), &values(&[2, 2, 17])],
        );
        equal(
            PlannedOpKind::Where,
            &[&values(&[1, 2, 1]), &scalar, &values(&[2, 2, 17])],
        );
    }

    #[test]
    fn native_cpu_large_matmul_preserves_bias_and_offsets() {
        let [m, k, n] = [1028, 257, 32];
        let a = values(&[1 + m * k]);
        let b = values(&[3 + k * n]);
        let mut expected = values(&[m * n]).data;
        let mut actual = expected.clone();
        for (r, row) in expected.chunks_exact_mut(n).enumerate() {
            for d in 0..k {
                for j in 0..n {
                    row[j] += a.data[1 + r * k + d] * b.data[3 + d * n + j];
                }
            }
        }
        super::multiply(&mut actual, &a.data, &b.data, [m, k, n], &[(1, 3)]);
        assert_eq!(actual, expected);
    }

    #[test]
    fn native_cpu_gemm_transposes_and_bias() {
        for trans_a in [true, false] {
            for trans_b in [true, false] {
                let a = values(if trans_a { &[9, 7] } else { &[7, 9] });
                let b = values(if trans_b { &[65, 9] } else { &[9, 65] });
                for bias in [
                    values(&[1]),
                    values(&[65]),
                    values(&[7, 1]),
                    values(&[7, 65]),
                ] {
                    equal(
                        PlannedOpKind::Gemm {
                            alpha: -0.5,
                            beta: 0.7,
                            trans_a,
                            trans_b,
                        },
                        &[&a, &b, &bias],
                    );
                }
            }
        }
    }

    #[test]
    fn native_cpu_winograd_stripes_match_all_three_steps() {
        for (cin, cout, h, w) in [
            (1, 1, 1, 1),
            (2, 5, 9, 7),
            (3, 4, 13, 259),
            (9, 12, 16, 32),
            (5, 6, 11, 33),
            (9, 7, 17, 65),
            (8, 8, 18, 63),
        ] {
            let x = values(&[1, cin, h, w]);
            let u = values(&[16, cout, cin]);
            let bias = values(&[cout]);
            let v = winograd_input_transform(&x).unwrap();
            let m = winograd_batched_gemm::<false>(&u, &v).unwrap();
            let expected = winograd_output_transform(&[&m, &bias], true, h, w).unwrap();
            let actual = super::winograd(&[&x, &u, &bias], true, h, w).unwrap();
            assert_eq!(expected, actual);
            let expected = winograd_output_transform(&[&m], false, h, w).unwrap();
            let actual = super::winograd(&[&x, &u], false, h, w).unwrap();
            assert_eq!(expected, actual);
        }
    }

    #[test]
    fn native_cpu_convolutions_and_pooling() {
        for (group, cout, k, stride) in [
            (1, 5, 1, 1),
            (2, 8, 1, 1),
            (4, 4, 3, 1),
            (4, 4, 3, 2),
            (1, 6, 3, 2),
            (2, 8, 5, 2),
            (2, 6, 3, 1),
        ] {
            let x = values(&[2, 4, 9, 13]);
            let weights = values(&[cout, 4 / group, k, k]);
            let bias = values(&[cout]);
            let plan = Conv2dPlan {
                group: group as i64,
                pads: [(k / 2) as i64; 4],
                strides: [stride; 2],
                dilations: [1; 2],
                kernel_shape: [k as i64; 2],
            };
            equal(PlannedOpKind::Conv2d(plan), &[&x, &weights, &bias]);
        }
        for (k, s, p, d) in [(2, 2, 0, 1), (3, 2, 1, 1), (3, 1, 2, 2)] {
            let plan = Pool2dPlan {
                kernel_shape: [k; 2],
                pads: [p; 4],
                strides: [s; 2],
                dilations: [d; 2],
            };
            equal(PlannedOpKind::MaxPool2d(plan), &[&values(&[2, 4, 11, 17])]);
        }
    }

    #[test]
    fn native_cpu_simd_panels_and_transposed_fusion() {
        let a = values(&[7, 41]);
        let b = vec![[0.123f32; 16]; 41];
        let mut scalar = vec![0.25; 4 * 17];
        let mut actual = scalar.clone();
        super::panel_kernel(&mut scalar, &a.data, &b, 17);
        super::panel(&mut actual, &a.data, &b, 17);
        assert_eq!(actual, scalar);
        equal(
            PlannedOpKind::FusedMatMul {
                alpha: 0.9,
                trans_b: true,
                has_bias: true,
                has_residual: true,
                act: Activation::Gelu,
                out_shape: vec![2, 35, 47],
            },
            &[
                &values(&[2, 35, 7]),
                &values(&[1, 47, 7]),
                &values(&[47]),
                &values(&[2, 35, 47]),
            ],
        );
        equal(
            PlannedOpKind::LayerNorm {
                axis: 2,
                epsilon: 1e-5,
            },
            &[&values(&[3, 256, 47]), &values(&[47]), &values(&[47])],
        );
    }

    #[test]
    fn native_cpu_half_weights_grid_edges_and_ties() {
        let x = widen_f16_tensor(&[1, 1, 2, 2], &[0x3c00, 0x4000, 0x4200, 0x4400]).unwrap();
        assert_eq!(x.data, [1., 2., 3., 4.]);
        let grid = Tensor::new(vec![1, 1, 4, 2], vec![-1., -1., 0., 0., 1., 1., 4., 4.]).unwrap();
        for (align_corners, expected) in [(true, [1., 2.5, 4., 0.]), (false, [0.25, 2.5, 1., 0.])] {
            let op = PlannedOpKind::GridSample { align_corners };
            assert_eq!(run_native_op(&op, &[&x, &grid]).unwrap()[0].data, expected);
        }
        let input = Tensor::new(vec![1, 4], vec![2., 3., 3., 2.]).unwrap();
        for (largest, indices) in [(true, [1., 2.]), (false, [0., 3.])] {
            let op = PlannedOpKind::TopK {
                axis: 1,
                k: 2,
                largest,
            };
            assert_eq!(run_native_op(&op, &[&input]).unwrap()[1].data, indices);
        }
    }

    #[test]
    fn native_cpu_resize_and_softmax_edges() {
        let input = values(&[2, 3, 5, 7]);
        for scales in [
            [1., 1., 2., 2.],
            [1., 1., 0.5, 1.74],
            [1., 1., 0.1, 0.1],
            [1., 2., 1., 1.],
        ] {
            equal(
                PlannedOpKind::ResizeNearest {
                    scales: scales.into(),
                },
                &[&input],
            );
        }
        for axis in 0..4 {
            equal(PlannedOpKind::Softmax { axis }, &[&input]);
        }
        equal(
            PlannedOpKind::Softmax { axis: 1 },
            &[&Tensor::new(vec![1, 3], vec![1000., 1000., -1000.]).unwrap()],
        );
    }
}
