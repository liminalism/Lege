//! On-load block-32 weight quantization (`Q8_0`) and tensor-core / SIMT dequantize-on-load GEMM WGSL kernels.

use std::fmt::Write;
use std::sync::OnceLock;

use anyhow::{Result, bail};

use super::gemm_gen::{CoopCfg, PROLOGUE, SimtCfg, bindings_str};
use crate::vision::onnx::attrs::{f16_bits_to_f32, f32_to_f16_bits};
use crate::vision::onnx::types::QuantizedWeightData;
use crate::vision::reference::Tensor;

/// Quantizes a row-major `[K, N]` `FLOAT16` matrix (`K % 32 == 0`) directly into transposed
/// `[N, K]` block-32 `Q8_0` words without allocating a host `Vec<f32>`.
///
/// Buffer layout inside `array<u32>`:
/// - Header: `scales_words = (N * (K / 32)).div_ceil(2)` words packing 2 `f16` scales per `u32`
///   (`block_idx = n * (K / 32) + bk`).
/// - Payload: `N * (K / 4)` words packing 4 signed `i8` quants little-endian per `u32` along `K`.
pub(crate) fn quantize_f16_to_q8_0(shape: &[usize], bits: &[u16]) -> Result<QuantizedWeightData> {
    if shape.len() != 2 {
        bail!("Q8_0 quantization requires 2D [K, N] weight, got {:?}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    if k_dim == 0 || n_dim == 0 || k_dim % 32 != 0 {
        bail!(
            "Q8_0 quantization requires positive K divisible by 32, got [{k_dim}, {n_dim}]"
        );
    }
    let expected_elems = k_dim * n_dim;
    if bits.len() != expected_elems {
        bail!(
            "Q8_0 weight length mismatch for [{k_dim}, {n_dim}]: expected {expected_elems}, got {}",
            bits.len()
        );
    }

    let num_blocks_k = k_dim / 32;
    let scales_words = (n_dim * num_blocks_k).div_ceil(2);
    let payload_words = n_dim * (k_dim / 4);
    let mut words = vec![0u32; scales_words + payload_words];
    let mut block = [0.0f32; 32];

    for n in 0..n_dim {
        for bk in 0..num_blocks_k {
            let k0 = bk * 32;
            let mut amax = 0.0f32;
            for i in 0..32 {
                let w = f16_bits_to_f32(bits[(k0 + i) * n_dim + n]);
                block[i] = w;
                amax = amax.max(w.abs());
            }
            let d_u16 = f32_to_f16_bits(amax / 127.0);
            let d_f16 = f16_bits_to_f32(d_u16);

            let block_idx = n * num_blocks_k + bk;
            let sw = block_idx >> 1;
            if block_idx & 1 == 0 {
                words[sw] |= u32::from(d_u16);
            } else {
                words[sw] |= u32::from(d_u16) << 16;
            }

            let q_base = scales_words + n * (k_dim / 4) + bk * 8;
            for w4 in 0..8 {
                let mut packed = 0u32;
                for byte_idx in 0..4 {
                    let w = block[w4 * 4 + byte_idx];
                    let q = if d_f16 == 0.0 {
                        0i8
                    } else {
                        (w / d_f16).round().clamp(-127.0, 127.0) as i8
                    };
                    packed |= u32::from(q as u8) << (byte_idx * 8);
                }
                words[q_base + w4] = packed;
            }
        }
    }

    Ok(QuantizedWeightData::Q8_0 {
        shape: vec![k_dim, n_dim],
        words,
    })
}

pub(crate) fn dequantize_quant_to_f32_tensor(q: &QuantizedWeightData) -> Result<Tensor> {
    match q {
        QuantizedWeightData::Q8_0 { shape, words } => dequantize_q8_0_to_f32_tensor(shape, words),
        QuantizedWeightData::Q4_0 { shape, words } => dequantize_q4_0_to_f32_tensor(shape, words),
        QuantizedWeightData::Q4_K {
            shape,
            k_pad,
            words,
        } => dequantize_q4_k_to_f32_tensor(shape, *k_pad, words),
    }
}

/// Quantizes a row-major `[K, N]` `FLOAT16` matrix (`K % 32 == 0`) directly into transposed
/// `[N, K]` block-32 `Q4_0` (`0.5625` B/weight = 18 B / 32 weights).
pub(crate) fn quantize_f16_to_q4_0(shape: &[usize], bits: &[u16]) -> Result<QuantizedWeightData> {
    if shape.len() != 2 {
        bail!("Q4_0 quantization requires 2D [K, N] weight, got {:?}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    if k_dim == 0 || n_dim == 0 || k_dim % 32 != 0 {
        bail!(
            "Q4_0 quantization requires positive K divisible by 32, got [{k_dim}, {n_dim}]"
        );
    }
    let expected_elems = k_dim * n_dim;
    if bits.len() != expected_elems {
        bail!(
            "Q4_0 weight length mismatch for [{k_dim}, {n_dim}]: expected {expected_elems}, got {}",
            bits.len()
        );
    }

    let num_blocks_k = k_dim / 32;
    let scales_words = (n_dim * num_blocks_k).div_ceil(2);
    let payload_words = n_dim * (k_dim / 8);
    let mut words = vec![0u32; scales_words + payload_words];
    let mut block = [0.0f32; 32];

    for n in 0..n_dim {
        for bk in 0..num_blocks_k {
            let k0 = bk * 32;
            let mut max_abs = 0.0f32;
            let mut v_max_signed = 0.0f32;
            for i in 0..32 {
                let w = f16_bits_to_f32(bits[(k0 + i) * n_dim + n]);
                block[i] = w;
                let a = w.abs();
                if a > max_abs {
                    max_abs = a;
                    v_max_signed = w;
                }
            }
            let d_u16 = f32_to_f16_bits(v_max_signed / -8.0);
            let d_f16 = f16_bits_to_f32(d_u16);

            let block_idx = n * num_blocks_k + bk;
            let sw = block_idx >> 1;
            if block_idx & 1 == 0 {
                words[sw] |= u32::from(d_u16);
            } else {
                words[sw] |= u32::from(d_u16) << 16;
            }

            let q_base = scales_words + n * (k_dim / 8) + bk * 4;
            for w8 in 0..4 {
                let mut packed = 0u32;
                for nib_idx in 0..8 {
                    let w = block[w8 * 8 + nib_idx];
                    let q = if d_f16 == 0.0 {
                        8u8
                    } else {
                        ((w / d_f16) + 8.0).round().clamp(0.0, 15.0) as u8
                    };
                    packed |= u32::from(q & 0x0f) << (nib_idx * 4);
                }
                words[q_base + w8] = packed;
            }
        }
    }

    Ok(QuantizedWeightData::Q4_0 {
        shape: vec![k_dim, n_dim],
        words,
    })
}

fn dequantize_q4_0_to_f32_tensor(shape: &[usize], words: &[u32]) -> Result<Tensor> {
    if shape.len() != 2 || shape[0] % 32 != 0 {
        bail!("invalid Q4_0 shape {:?}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    let num_blocks_k = k_dim / 32;
    let scales_words = (n_dim * num_blocks_k).div_ceil(2);
    let payload_words = n_dim * (k_dim / 8);
    if words.len() != scales_words + payload_words {
        bail!(
            "Q4_0 buffer word length mismatch: got {}, expected {}",
            words.len(),
            scales_words + payload_words
        );
    }

    let mut data = vec![0.0f32; k_dim * n_dim];
    for n in 0..n_dim {
        for bk in 0..num_blocks_k {
            let block_idx = n * num_blocks_k + bk;
            let sw = words[block_idx >> 1];
            let d_u16 = if block_idx & 1 == 0 {
                sw as u16
            } else {
                (sw >> 16) as u16
            };
            let d = f16_bits_to_f32(d_u16);
            let q_base = scales_words + n * (k_dim / 8) + bk * 4;
            for w8 in 0..4 {
                let packed = words[q_base + w8];
                for nib_idx in 0..8 {
                    let q = (packed >> (nib_idx * 4)) & 0x0f;
                    let k = bk * 32 + w8 * 8 + nib_idx;
                    data[k * n_dim + n] = (q as f32 - 8.0) * d;
                }
            }
        }
    }

    Tensor::new(vec![k_dim, n_dim], data)
}

/// Quantizes a row-major `[K, N]` `FLOAT16` matrix (`K % 32 == 0`) directly into transposed
/// `[N, K_pad]` (`K_pad = ceil(K / 256) * 256`) 256-weight super-blocks (`Q4_K`, `8` x 32-weight
/// sub-blocks with 6-bit scales & mins; zero weights in padding `K..K_pad`).
pub(crate) fn quantize_f16_to_q4_k(shape: &[usize], bits: &[u16]) -> Result<QuantizedWeightData> {
    if shape.len() != 2 {
        bail!("Q4_K quantization requires 2D [K, N] weight, got {:?}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    if k_dim == 0 || n_dim == 0 || k_dim % 32 != 0 {
        bail!(
            "Q4_K quantization requires positive K divisible by 32, got [{k_dim}, {n_dim}]"
        );
    }
    let expected_elems = k_dim * n_dim;
    if bits.len() != expected_elems {
        bail!(
            "Q4_K weight length mismatch for [{k_dim}, {n_dim}]: expected {expected_elems}, got {}",
            bits.len()
        );
    }

    let k_pad = k_dim.div_ceil(256) * 256;
    let num_sb_k = k_pad / 256;
    let header_words = n_dim * num_sb_k * 4;
    let payload_words = n_dim * (k_pad / 8);
    let mut words = vec![0u32; header_words + payload_words];
    let mut sb_vals = [0.0f32; 256];

    for n in 0..n_dim {
        for sb_k in 0..num_sb_k {
            let k_base = sb_k * 256;
            for i in 0..256 {
                let gk = k_base + i;
                sb_vals[i] = if gk < k_dim {
                    f16_bits_to_f32(bits[gk * n_dim + n])
                } else {
                    0.0
                };
            }

            let mut sub_scales = [0.0f32; 8];
            let mut sub_mins = [0.0f32; 8];
            let mut max_scale = 0.0f32;
            let mut max_m = 0.0f32;
            for sub in 0..8 {
                let slice = &sb_vals[sub * 32..(sub + 1) * 32];
                let min_v = slice.iter().copied().fold(0.0f32, f32::min);
                let max_v = slice.iter().copied().fold(min_v, f32::max);
                let m = -min_v;
                let s = (max_v - min_v) / 15.0;
                sub_scales[sub] = s;
                sub_mins[sub] = m;
                max_scale = max_scale.max(s);
                max_m = max_m.max(m);
            }

            let d_u16 = f32_to_f16_bits(max_scale / 63.0);
            let d_f16 = f16_bits_to_f32(d_u16);
            let dmin_u16 = f32_to_f16_bits(max_m / 63.0);
            let dmin_f16 = f16_bits_to_f32(dmin_u16);

            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            let mut bits96 = 0u128;
            for sub in 0..8 {
                sc[sub] = if d_f16 == 0.0 {
                    0
                } else {
                    (sub_scales[sub] / d_f16).round().clamp(0.0, 63.0) as u8
                };
                mn[sub] = if dmin_f16 == 0.0 {
                    0
                } else {
                    (sub_mins[sub] / dmin_f16).round().clamp(0.0, 63.0) as u8
                };
                bits96 |= u128::from(sc[sub] & 0x3f) << (sub * 6);
                bits96 |= u128::from(mn[sub] & 0x3f) << (48 + sub * 6);
            }

            let h_base = (n * num_sb_k + sb_k) * 4;
            words[h_base] = u32::from(d_u16) | (u32::from(dmin_u16) << 16);
            words[h_base + 1] = bits96 as u32;
            words[h_base + 2] = (bits96 >> 32) as u32;
            words[h_base + 3] = (bits96 >> 64) as u32;

            let q_sb_base = header_words + n * (k_pad / 8) + sb_k * 32;
            for sub in 0..8 {
                let eff_s = d_f16 * f32::from(sc[sub]);
                let eff_m = dmin_f16 * f32::from(mn[sub]);
                for w8 in 0..4 {
                    let mut packed = 0u32;
                    for nib_idx in 0..8 {
                        let w = sb_vals[sub * 32 + w8 * 8 + nib_idx];
                        let q = if eff_s == 0.0 {
                            0u8
                        } else {
                            ((w + eff_m) / eff_s).round().clamp(0.0, 15.0) as u8
                        };
                        packed |= u32::from(q & 0x0f) << (nib_idx * 4);
                    }
                    words[q_sb_base + sub * 4 + w8] = packed;
                }
            }
        }
    }

    Ok(QuantizedWeightData::Q4_K {
        shape: vec![k_dim, n_dim],
        k_pad,
        words,
    })
}

fn unpack_u6_96(w1: u32, w2: u32, w3: u32, bit_off: usize) -> u32 {
    let word_idx = bit_off >> 5;
    let shift = bit_off & 31;
    let lo = match word_idx {
        0 => w1,
        1 => w2,
        _ => w3,
    };
    if shift <= 26 {
        (lo >> shift) & 0x3f
    } else {
        let hi = if word_idx == 0 { w2 } else { w3 };
        ((lo >> shift) | (hi << (32 - shift))) & 0x3f
    }
}

fn dequantize_q4_k_to_f32_tensor(
    shape: &[usize],
    k_pad: usize,
    words: &[u32],
) -> Result<Tensor> {
    if shape.len() != 2 || k_pad % 256 != 0 || k_pad < shape[0] {
        bail!("invalid Q4_K shape {:?} k_pad={k_pad}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    let num_sb_k = k_pad / 256;
    let header_words = n_dim * num_sb_k * 4;
    let payload_words = n_dim * (k_pad / 8);
    if words.len() != header_words + payload_words {
        bail!(
            "Q4_K buffer word length mismatch: got {}, expected {}",
            words.len(),
            header_words + payload_words
        );
    }

    let mut data = vec![0.0f32; k_dim * n_dim];
    for n in 0..n_dim {
        for sb_k in 0..num_sb_k {
            let h_base = (n * num_sb_k + sb_k) * 4;
            let w0 = words[h_base];
            let d = f16_bits_to_f32(w0 as u16);
            let dmin = f16_bits_to_f32((w0 >> 16) as u16);
            let (w1, w2, w3) = (words[h_base + 1], words[h_base + 2], words[h_base + 3]);
            let q_sb_base = header_words + n * (k_pad / 8) + sb_k * 32;
            for sub in 0..8 {
                let sc = unpack_u6_96(w1, w2, w3, sub * 6) as f32;
                let mn = unpack_u6_96(w1, w2, w3, 48 + sub * 6) as f32;
                let eff_s = d * sc;
                let eff_m = dmin * mn;
                for w8 in 0..4 {
                    let packed = words[q_sb_base + sub * 4 + w8];
                    for nib_idx in 0..8 {
                        let gk = sb_k * 256 + sub * 32 + w8 * 8 + nib_idx;
                        if gk < k_dim {
                            let nib = (packed >> (nib_idx * 4)) & 0x0f;
                            data[gk * n_dim + n] = (nib as f32) * eff_s - eff_m;
                        }
                    }
                }
            }
        }
    }

    Tensor::new(vec![k_dim, n_dim], data)
}

fn dequantize_q8_0_to_f32_tensor(shape: &[usize], words: &[u32]) -> Result<Tensor> {
    if shape.len() != 2 || shape[0] % 32 != 0 {
        bail!("invalid Q8_0 shape {:?}", shape);
    }
    let k_dim = shape[0];
    let n_dim = shape[1];
    let num_blocks_k = k_dim / 32;
    let scales_words = (n_dim * num_blocks_k).div_ceil(2);
    let payload_words = n_dim * (k_dim / 4);
    if words.len() != scales_words + payload_words {
        bail!(
            "Q8_0 buffer word length mismatch: got {}, expected {}",
            words.len(),
            scales_words + payload_words
        );
    }

    let mut data = vec![0.0f32; k_dim * n_dim];
    for n in 0..n_dim {
        for bk in 0..num_blocks_k {
            let block_idx = n * num_blocks_k + bk;
            let sw = words[block_idx >> 1];
            let d_u16 = if block_idx & 1 == 0 {
                sw as u16
            } else {
                (sw >> 16) as u16
            };
            let d = f16_bits_to_f32(d_u16);
            let q_base = scales_words + n * (k_dim / 4) + bk * 8;
            for w4 in 0..8 {
                let packed = words[q_base + w4];
                for byte_idx in 0..4 {
                    let q_i8 = ((packed >> (byte_idx * 8)) as u8) as i8;
                    let k = bk * 32 + w4 * 4 + byte_idx;
                    data[k * n_dim + n] = f32::from(q_i8) * d;
                }
            }
        }
    }

    Tensor::new(vec![k_dim, n_dim], data)
}

pub(crate) fn coop_q8_0_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_coop_q8_0_wgsl(&CoopCfg {
            wm: 2,
            wn: 2,
            fm: 2,
            fn_: 2,
            bk: 32,
        })
    })
}

pub(crate) fn simt_q8_0_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_simt_q8_0_wgsl(&SimtCfg {
            bm: 64,
            bn: 64,
            bk: 16,
            tr: 16,
            tc: 16,
        })
    })
}

pub(crate) fn coop_q4_0_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_coop_q4_0_wgsl(&CoopCfg {
            wm: 2,
            wn: 2,
            fm: 2,
            fn_: 2,
            bk: 32,
        })
    })
}

pub(crate) fn simt_q4_0_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_simt_q4_0_wgsl(&SimtCfg {
            bm: 64,
            bn: 64,
            bk: 16,
            tr: 16,
            tc: 16,
        })
    })
}

pub(crate) fn coop_q4_k_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_coop_q4_k_wgsl(&CoopCfg {
            wm: 2,
            wn: 2,
            fm: 2,
            fn_: 2,
            bk: 32,
        })
    })
}

pub(crate) fn simt_q4_k_gemm_wgsl() -> &'static str {
    static WGSL: OnceLock<String> = OnceLock::new();
    WGSL.get_or_init(|| {
        build_simt_q4_k_wgsl(&SimtCfg {
            bm: 64,
            bn: 64,
            bk: 16,
            tr: 16,
            tc: 16,
        })
    })
}

fn build_coop_q8_0_wgsl(cfg: &CoopCfg) -> String {
    assert!(cfg.valid(), "invalid coop config {cfg:?}");
    assert_eq!(cfg.bk, 32, "Q8_0 coop kernel requires BK = 32");
    assert_eq!(cfg.bn(), 64, "Q8_0 coop loader assumes BN = 64");
    assert_eq!(cfg.threads(), 128, "Q8_0 coop loader assumes NT = 128");
    let (bm, bn, bk) = (cfg.bm(), cfg.bn(), cfg.bk);
    let nt = cfg.threads();
    let warps = cfg.wm * cfg.wn;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "enable f16;\nenable wgpu_cooperative_matrix;\n\
         const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const WN: u32 = {wn}u;\nconst NT: u32 = {nt}u;\n\
         const SA: u32 = {sa}u;\n\
         const SB: u32 = {sb}u;\n\
         var<workgroup> As: array<f16, {}>;\n\
         var<workgroup> Bs: array<f16, {}>;\n\
         var<workgroup> Cs: array<f32, {}>;",
        bm * (bk + 8),
        bk * (bn + 8),
        warps * 256,
        wn = cfg.wn,
        sa = bk + 8,
        sb = bn + 8
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    let _ = write!(
        s,
        r#"    let bm0 = wg.x * BM;
    let bn0 = wg.y * BN;
    let warp = tid / 32u;
    let lane = tid % 32u;
    let wm0 = (warp / WN) * {wtm}u;
    let wn0 = (warp % WN) * {wtn}u;
    let num_blocks_k = K >> 5u;
    let scales_words = (N * num_blocks_k + 1u) >> 1u;
    let k_words = K >> 2u;
"#,
        wtm = cfg.fm * 16,
        wtn = cfg.fn_ * 16
    );
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(s, "    var acc_{i}_{j}: coop_mat16x16<f32, C>;");
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let k4 = idx % (BK / 4u);
            let mm = idx / (BK / 4u);
            let gm = bm0 + mm;
            let gk = k0 + k4 * 4u;
            var v = vec4<f32>(0.0);
            if gm < M {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gk + 3u < K {{
                    v = vec4<f32>(a[base], a[base + a_ks], a[base + 2u * a_ks], a[base + 3u * a_ks]);
                }} else {{
                    if gk < K {{ v.x = a[base]; }}
                    if gk + 1u < K {{ v.y = a[base + a_ks]; }}
                    if gk + 2u < K {{ v.z = a[base + 2u * a_ks]; }}
                }}
            }}
            let h = vec4<f16>(v);
            let o = mm * SA + k4 * 4u;
            As[o] = h.x;
            As[o + 1u] = h.y;
            As[o + 2u] = h.z;
            As[o + 3u] = h.w;
        }}
        let bk = k0 >> 5u;
        let col = tid & 63u;
        let half = tid >> 6u;
        let gn = bn0 + col;
        let k_row_base = half * 16u;
        if gn < N {{
            let block_idx = gn * num_blocks_k + bk;
            let scale_pair = unpack2x16float(b[block_idx >> 1u]);
            let d_f16 = f16(select(scale_pair.x, scale_pair.y, (block_idx & 1u) != 0u));
            let q_base = scales_words + gn * k_words + bk * 8u + half * 4u;
            for (var w4 = 0u; w4 < 4u; w4 = w4 + 1u) {{
                let word = i32(b[q_base + w4]);
                let kr = k_row_base + w4 * 4u;
                Bs[kr * SB + col] = f16(extractBits(word, 0u, 8u)) * d_f16;
                Bs[(kr + 1u) * SB + col] = f16(extractBits(word, 8u, 8u)) * d_f16;
                Bs[(kr + 2u) * SB + col] = f16(extractBits(word, 16u, 8u)) * d_f16;
                Bs[(kr + 3u) * SB + col] = f16(extractBits(word, 24u, 8u)) * d_f16;
            }}
        }} else {{
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
                Bs[(k_row_base + kk) * SB + col] = 0.0h;
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 16u) {{
"#,
        la = bm * bk / 4 / nt,
    );
    for i in 0..cfg.fm {
        let _ = writeln!(
            s,
            "            let ta{i} = coopLoadT<coop_mat16x16<f16, A>>(&As[(wm0 + {}u) * SA + kk], SA);",
            i * 16
        );
    }
    for j in 0..cfg.fn_ {
        let _ = writeln!(
            s,
            "            let tb{j} = coopLoadT<coop_mat16x16<f16, B>>(&Bs[kk * SB + wn0 + {}u], SB);",
            j * 16
        );
    }
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(
                s,
                "            acc_{i}_{j} = coopMultiplyAdd(ta{i}, tb{j}, acc_{i}_{j});"
            );
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n    let stage = warp * 256u;\n");
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = write!(
                s,
                r#"    coopStoreT(acc_{i}_{j}, &Cs[stage], 16u);
    workgroupBarrier();
    for (var e = lane; e < 256u; e = e + 32u) {{
        let row = bm0 + wm0 + {ro}u + e / 16u;
        let col = bn0 + wn0 + {co}u + e % 16u;
        if row < M && col < N {{
            emit(out_off, row, col, Cs[stage + e]);
        }}
    }}
    workgroupBarrier();
"#,
                ro = i * 16,
                co = j * 16
            );
        }
    }
    s.push_str("}\n");
    s
}

#[allow(
    clippy::excessive_nesting,
    reason = "mirrors gemm_gen::simt_wgsl_inner register-tile epilogue structure"
)]
fn build_simt_q8_0_wgsl(cfg: &SimtCfg) -> String {
    assert!(cfg.valid(), "invalid SIMT config {cfg:?}");
    let (bm, bn, bk, tr, tc) = (cfg.bm, cfg.bn, cfg.bk, cfg.tr, cfg.tc);
    let nt = cfg.threads();
    let (rm, rn) = (cfg.rm(), cfg.rn());
    let mut s = String::new();
    let _ = writeln!(
        s,
        "const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const TR: u32 = {tr}u;\nconst TC: u32 = {tc}u;\nconst NT: u32 = {nt}u;\n\
         var<workgroup> As: array<vec4<f32>, {}>;\n\
         var<workgroup> Bs: array<vec4<f32>, {}>;",
        bk * bm / 4,
        bk * bn / 4
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(
        r#"
fn load_b_q8_0(gk: u32, gn: u32, K: u32, num_blocks_k: u32, scales_words: u32) -> f32 {
    let bk = gk >> 5u;
    let block_idx = gn * num_blocks_k + bk;
    let scale_pair = unpack2x16float(b[block_idx >> 1u]);
    let d = select(scale_pair.x, scale_pair.y, (block_idx & 1u) != 0u);
    let word_idx = scales_words + gn * (K >> 2u) + (gk >> 2u);
    let q = f32(extractBits(i32(b[word_idx]), (gk & 3u) << 3u, 8u));
    return q * d;
}
"#,
    );
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    s.push_str(
        "    let bm0 = wg.x * BM;\n    let bn0 = wg.y * BN;\n    let tr = tid / TC;\n    let tc = tid % TC;\n\
         let num_blocks_k = K >> 5u;\n    let scales_words = (N * num_blocks_k + 1u) >> 1u;\n",
    );
    for g in 0..rm {
        for e in 0..4 {
            for h in 0..rn {
                let _ = writeln!(s, "    var acc_{g}_{e}_{h} = vec4<f32>(0.0);");
            }
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let kk = idx % BK;
            let m4 = idx / BK;
            let gm = bm0 + m4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gm + 3u < M {{
                    v = vec4<f32>(a[base], a[base + a_rs], a[base + 2u * a_rs], a[base + 3u * a_rs]);
                }} else {{
                    if gm < M {{ v.x = a[base]; }}
                    if gm + 1u < M {{ v.y = a[base + a_rs]; }}
                    if gm + 2u < M {{ v.z = a[base + 2u * a_rs]; }}
                }}
            }}
            As[kk * (BM / 4u) + m4] = v;
        }}
        for (var i = 0u; i < {lb}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let n4 = idx % (BN / 4u);
            let kk = idx / (BN / 4u);
            let gn = bn0 + n4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                if gn + 3u < N {{
                    v = vec4<f32>(
                        load_b_q8_0(gk, gn, K, num_blocks_k, scales_words),
                        load_b_q8_0(gk, gn + 1u, K, num_blocks_k, scales_words),
                        load_b_q8_0(gk, gn + 2u, K, num_blocks_k, scales_words),
                        load_b_q8_0(gk, gn + 3u, K, num_blocks_k, scales_words),
                    );
                }} else {{
                    if gn < N {{ v.x = load_b_q8_0(gk, gn, K, num_blocks_k, scales_words); }}
                    if gn + 1u < N {{ v.y = load_b_q8_0(gk, gn + 1u, K, num_blocks_k, scales_words); }}
                    if gn + 2u < N {{ v.z = load_b_q8_0(gk, gn + 2u, K, num_blocks_k, scales_words); }}
                }}
            }}
            Bs[kk * (BN / 4u) + n4] = v;
        }}
        workgroupBarrier();
        for (var k = 0u; k < BK; k = k + 1u) {{
"#,
        la = bm * bk / 4 / nt,
        lb = bk * bn / 4 / nt
    );
    for g in 0..rm {
        let _ = writeln!(
            s,
            "            let a{g} = As[k * (BM / 4u) + {}u + tr];",
            g * tr
        );
    }
    for h in 0..rn {
        let _ = writeln!(
            s,
            "            let b{h} = Bs[k * (BN / 4u) + {}u + tc];",
            h * tc
        );
    }
    let comp = ["x", "y", "z", "w"];
    for g in 0..rm {
        for (e, ce) in comp.iter().enumerate() {
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            acc_{g}_{e}_{h} = fma(vec4<f32>(a{g}.{ce}), b{h}, acc_{g}_{e}_{h});"
                );
            }
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n");
    for g in 0..rm {
        for e in 0..4 {
            let _ = writeln!(
                s,
                "    {{\n        let row = bm0 + {}u + tr * 4u;\n        if row < M {{",
                g * 4 * tr + e
            );
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            let col{h} = bn0 + {}u + tc * 4u;",
                    h * 4 * tc
                );
                for (j, cj) in comp.iter().enumerate() {
                    let _ = writeln!(
                        s,
                        "            if col{h} + {j}u < N {{ emit(out_off, row, col{h} + {j}u, acc_{g}_{e}_{h}.{cj}); }}"
                    );
                }
            }
            s.push_str("        }\n    }\n");
        }
    }
    s.push_str("}\n");
    s
}

fn build_coop_q4_0_wgsl(cfg: &CoopCfg) -> String {
    assert!(cfg.valid(), "invalid coop config {cfg:?}");
    assert_eq!(cfg.bk, 32);
    assert_eq!(cfg.bn(), 64);
    assert_eq!(cfg.threads(), 128);
    let (bm, bn, bk) = (cfg.bm(), cfg.bn(), cfg.bk);
    let nt = cfg.threads();
    let warps = cfg.wm * cfg.wn;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "enable f16;\nenable wgpu_cooperative_matrix;\n\
         const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const WN: u32 = {wn}u;\nconst NT: u32 = {nt}u;\n\
         const SA: u32 = {sa}u;\nconst SB: u32 = {sb}u;\n\
         var<workgroup> As: array<f16, {}>;\n\
         var<workgroup> Bs: array<f16, {}>;\n\
         var<workgroup> Cs: array<f32, {}>;",
        bm * (bk + 8),
        bk * (bn + 8),
        warps * 256,
        wn = cfg.wn,
        sa = bk + 8,
        sb = bn + 8
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    let _ = write!(
        s,
        r#"    let bm0 = wg.x * BM;
    let bn0 = wg.y * BN;
    let warp = tid / 32u;
    let lane = tid % 32u;
    let wm0 = (warp / WN) * {wtm}u;
    let wn0 = (warp % WN) * {wtn}u;
    let num_blocks_k = K >> 5u;
    let scales_words = (N * num_blocks_k + 1u) >> 1u;
    let k_words = K >> 3u;
"#,
        wtm = cfg.fm * 16,
        wtn = cfg.fn_ * 16
    );
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(s, "    var acc_{i}_{j}: coop_mat16x16<f32, C>;");
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let k4 = idx % (BK / 4u);
            let mm = idx / (BK / 4u);
            let gm = bm0 + mm;
            let gk = k0 + k4 * 4u;
            var v = vec4<f32>(0.0);
            if gm < M {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gk + 3u < K {{
                    v = vec4<f32>(a[base], a[base + a_ks], a[base + 2u * a_ks], a[base + 3u * a_ks]);
                }} else {{
                    if gk < K {{ v.x = a[base]; }}
                    if gk + 1u < K {{ v.y = a[base + a_ks]; }}
                    if gk + 2u < K {{ v.z = a[base + 2u * a_ks]; }}
                }}
            }}
            let h = vec4<f16>(v);
            let o = mm * SA + k4 * 4u;
            As[o] = h.x;
            As[o + 1u] = h.y;
            As[o + 2u] = h.z;
            As[o + 3u] = h.w;
        }}
        let bk = k0 >> 5u;
        let col = tid & 63u;
        let half = tid >> 6u;
        let gn = bn0 + col;
        let k_row_base = half * 16u;
        if gn < N {{
            let block_idx = gn * num_blocks_k + bk;
            let scale_pair = unpack2x16float(b[block_idx >> 1u]);
            let d_f16 = f16(select(scale_pair.x, scale_pair.y, (block_idx & 1u) != 0u));
            let q_base = scales_words + gn * k_words + bk * 4u + half * 2u;
            for (var w8 = 0u; w8 < 2u; w8 = w8 + 1u) {{
                let word = b[q_base + w8];
                let kr = k_row_base + w8 * 8u;
                for (var ni = 0u; ni < 8u; ni = ni + 1u) {{
                    let nib = (word >> (ni << 2u)) & 0xFu;
                    Bs[(kr + ni) * SB + col] = (f16(nib) - 8.0h) * d_f16;
                }}
            }}
        }} else {{
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
                Bs[(k_row_base + kk) * SB + col] = 0.0h;
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 16u) {{
"#,
        la = bm * bk / 4 / nt,
    );
    for i in 0..cfg.fm {
        let _ = writeln!(
            s,
            "            let ta{i} = coopLoadT<coop_mat16x16<f16, A>>(&As[(wm0 + {}u) * SA + kk], SA);",
            i * 16
        );
    }
    for j in 0..cfg.fn_ {
        let _ = writeln!(
            s,
            "            let tb{j} = coopLoadT<coop_mat16x16<f16, B>>(&Bs[kk * SB + wn0 + {}u], SB);",
            j * 16
        );
    }
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(
                s,
                "            acc_{i}_{j} = coopMultiplyAdd(ta{i}, tb{j}, acc_{i}_{j});"
            );
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n    let stage = warp * 256u;\n");
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = write!(
                s,
                r#"    coopStoreT(acc_{i}_{j}, &Cs[stage], 16u);
    workgroupBarrier();
    for (var e = lane; e < 256u; e = e + 32u) {{
        let row = bm0 + wm0 + {ro}u + e / 16u;
        let col = bn0 + wn0 + {co}u + e % 16u;
        if row < M && col < N {{
            emit(out_off, row, col, Cs[stage + e]);
        }}
    }}
    workgroupBarrier();
"#,
                ro = i * 16,
                co = j * 16
            );
        }
    }
    s.push_str("}\n");
    s
}

#[allow(clippy::excessive_nesting)]
fn build_simt_q4_0_wgsl(cfg: &SimtCfg) -> String {
    assert!(cfg.valid(), "invalid SIMT config {cfg:?}");
    let (bm, bn, bk, tr, tc) = (cfg.bm, cfg.bn, cfg.bk, cfg.tr, cfg.tc);
    let nt = cfg.threads();
    let (rm, rn) = (cfg.rm(), cfg.rn());
    let mut s = String::new();
    let _ = writeln!(
        s,
        "const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const TR: u32 = {tr}u;\nconst TC: u32 = {tc}u;\nconst NT: u32 = {nt}u;\n\
         var<workgroup> As: array<vec4<f32>, {}>;\n\
         var<workgroup> Bs: array<vec4<f32>, {}>;",
        bk * bm / 4,
        bk * bn / 4
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(
        r#"
fn load_b_q4_0(gk: u32, gn: u32, K: u32, num_blocks_k: u32, scales_words: u32) -> f32 {
    let bk = gk >> 5u;
    let block_idx = gn * num_blocks_k + bk;
    let scale_pair = unpack2x16float(b[block_idx >> 1u]);
    let d = select(scale_pair.x, scale_pair.y, (block_idx & 1u) != 0u);
    let word_idx = scales_words + gn * (K >> 3u) + (gk >> 3u);
    let nib = (b[word_idx] >> ((gk & 7u) << 2u)) & 0xFu;
    return (f32(nib) - 8.0) * d;
}
"#,
    );
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    s.push_str(
        "    let bm0 = wg.x * BM;\n    let bn0 = wg.y * BN;\n    let tr = tid / TC;\n    let tc = tid % TC;\n\
         let num_blocks_k = K >> 5u;\n    let scales_words = (N * num_blocks_k + 1u) >> 1u;\n",
    );
    for g in 0..rm {
        for e in 0..4 {
            for h in 0..rn {
                let _ = writeln!(s, "    var acc_{g}_{e}_{h} = vec4<f32>(0.0);");
            }
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let kk = idx % BK;
            let m4 = idx / BK;
            let gm = bm0 + m4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gm + 3u < M {{
                    v = vec4<f32>(a[base], a[base + a_rs], a[base + 2u * a_rs], a[base + 3u * a_rs]);
                }} else {{
                    if gm < M {{ v.x = a[base]; }}
                    if gm + 1u < M {{ v.y = a[base + a_rs]; }}
                    if gm + 2u < M {{ v.z = a[base + 2u * a_rs]; }}
                }}
            }}
            As[kk * (BM / 4u) + m4] = v;
        }}
        for (var i = 0u; i < {lb}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let n4 = idx % (BN / 4u);
            let kk = idx / (BN / 4u);
            let gn = bn0 + n4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                if gn + 3u < N {{
                    v = vec4<f32>(
                        load_b_q4_0(gk, gn, K, num_blocks_k, scales_words),
                        load_b_q4_0(gk, gn + 1u, K, num_blocks_k, scales_words),
                        load_b_q4_0(gk, gn + 2u, K, num_blocks_k, scales_words),
                        load_b_q4_0(gk, gn + 3u, K, num_blocks_k, scales_words),
                    );
                }} else {{
                    if gn < N {{ v.x = load_b_q4_0(gk, gn, K, num_blocks_k, scales_words); }}
                    if gn + 1u < N {{ v.y = load_b_q4_0(gk, gn + 1u, K, num_blocks_k, scales_words); }}
                    if gn + 2u < N {{ v.z = load_b_q4_0(gk, gn + 2u, K, num_blocks_k, scales_words); }}
                }}
            }}
            Bs[kk * (BN / 4u) + n4] = v;
        }}
        workgroupBarrier();
        for (var k = 0u; k < BK; k = k + 1u) {{
"#,
        la = bm * bk / 4 / nt,
        lb = bk * bn / 4 / nt
    );
    for g in 0..rm {
        let _ = writeln!(
            s,
            "            let a{g} = As[k * (BM / 4u) + {}u + tr];",
            g * tr
        );
    }
    for h in 0..rn {
        let _ = writeln!(
            s,
            "            let b{h} = Bs[k * (BN / 4u) + {}u + tc];",
            h * tc
        );
    }
    let comp = ["x", "y", "z", "w"];
    for g in 0..rm {
        for (e, ce) in comp.iter().enumerate() {
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            acc_{g}_{e}_{h} = fma(vec4<f32>(a{g}.{ce}), b{h}, acc_{g}_{e}_{h});"
                );
            }
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n");
    for g in 0..rm {
        for e in 0..4 {
            let _ = writeln!(
                s,
                "    {{\n        let row = bm0 + {}u + tr * 4u;\n        if row < M {{",
                g * 4 * tr + e
            );
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            let col{h} = bn0 + {}u + tc * 4u;",
                    h * 4 * tc
                );
                for (j, cj) in comp.iter().enumerate() {
                    let _ = writeln!(
                        s,
                        "            if col{h} + {j}u < N {{ emit(out_off, row, col{h} + {j}u, acc_{g}_{e}_{h}.{cj}); }}"
                    );
                }
            }
            s.push_str("        }\n    }\n");
        }
    }
    s.push_str("}\n");
    s
}

const UNPACK_U6_96_WGSL: &str = r#"
fn unpack_u6_96(w1: u32, w2: u32, w3: u32, bit_off: u32) -> u32 {
    let word_idx = bit_off >> 5u;
    let shift = bit_off & 31u;
    let lo = select(select(w1, w2, word_idx == 1u), w3, word_idx == 2u);
    if shift <= 26u {
        return (lo >> shift) & 0x3Fu;
    }
    let hi = select(w2, w3, word_idx == 1u);
    return ((lo >> shift) | (hi << (32u - shift))) & 0x3Fu;
}
"#;

fn build_coop_q4_k_wgsl(cfg: &CoopCfg) -> String {
    assert!(cfg.valid(), "invalid coop config {cfg:?}");
    assert_eq!(cfg.bk, 32);
    assert_eq!(cfg.bn(), 64);
    assert_eq!(cfg.threads(), 128);
    let (bm, bn, bk) = (cfg.bm(), cfg.bn(), cfg.bk);
    let nt = cfg.threads();
    let warps = cfg.wm * cfg.wn;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "enable f16;\nenable wgpu_cooperative_matrix;\n\
         const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const WN: u32 = {wn}u;\nconst NT: u32 = {nt}u;\n\
         const SA: u32 = {sa}u;\nconst SB: u32 = {sb}u;\n\
         var<workgroup> As: array<f16, {}>;\n\
         var<workgroup> Bs: array<f16, {}>;\n\
         var<workgroup> Cs: array<f32, {}>;",
        bm * (bk + 8),
        bk * (bn + 8),
        warps * 256,
        wn = cfg.wn,
        sa = bk + 8,
        sb = bn + 8
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(UNPACK_U6_96_WGSL);
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    let _ = write!(
        s,
        r#"    let bm0 = wg.x * BM;
    let bn0 = wg.y * BN;
    let warp = tid / 32u;
    let lane = tid % 32u;
    let wm0 = (warp / WN) * {wtm}u;
    let wn0 = (warp % WN) * {wtn}u;
    let num_sb_k = (K + 255u) >> 8u;
    let header_words = N * num_sb_k * 4u;
    let k_pad_words = num_sb_k * 32u;
"#,
        wtm = cfg.fm * 16,
        wtn = cfg.fn_ * 16
    );
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(s, "    var acc_{i}_{j}: coop_mat16x16<f32, C>;");
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let k4 = idx % (BK / 4u);
            let mm = idx / (BK / 4u);
            let gm = bm0 + mm;
            let gk = k0 + k4 * 4u;
            var v = vec4<f32>(0.0);
            if gm < M {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gk + 3u < K {{
                    v = vec4<f32>(a[base], a[base + a_ks], a[base + 2u * a_ks], a[base + 3u * a_ks]);
                }} else {{
                    if gk < K {{ v.x = a[base]; }}
                    if gk + 1u < K {{ v.y = a[base + a_ks]; }}
                    if gk + 2u < K {{ v.z = a[base + 2u * a_ks]; }}
                }}
            }}
            let h = vec4<f16>(v);
            let o = mm * SA + k4 * 4u;
            As[o] = h.x;
            As[o + 1u] = h.y;
            As[o + 2u] = h.z;
            As[o + 3u] = h.w;
        }}
        let sb_idx = k0 >> 8u;
        let sub_idx = (k0 >> 5u) & 7u;
        let col = tid & 63u;
        let half = tid >> 6u;
        let gn = bn0 + col;
        let k_row_base = half * 16u;
        if gn < N {{
            let h_base = (gn * num_sb_k + sb_idx) * 4u;
            let d_pair = unpack2x16float(b[h_base]);
            let w1 = b[h_base + 1u];
            let w2 = b[h_base + 2u];
            let w3 = b[h_base + 3u];
            let sc_6 = unpack_u6_96(w1, w2, w3, sub_idx * 6u);
            let mn_6 = unpack_u6_96(w1, w2, w3, 48u + sub_idx * 6u);
            let scale_sub = f16(d_pair.x) * f16(sc_6);
            let min_sub = f16(d_pair.y) * f16(mn_6);
            let q_base = header_words + gn * k_pad_words + sb_idx * 32u + sub_idx * 4u + half * 2u;
            for (var w8 = 0u; w8 < 2u; w8 = w8 + 1u) {{
                let word = b[q_base + w8];
                let kr = k_row_base + w8 * 8u;
                for (var ni = 0u; ni < 8u; ni = ni + 1u) {{
                    let nib = (word >> (ni << 2u)) & 0xFu;
                    Bs[(kr + ni) * SB + col] = f16(nib) * scale_sub - min_sub;
                }}
            }}
        }} else {{
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
                Bs[(k_row_base + kk) * SB + col] = 0.0h;
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 16u) {{
"#,
        la = bm * bk / 4 / nt,
    );
    for i in 0..cfg.fm {
        let _ = writeln!(
            s,
            "            let ta{i} = coopLoadT<coop_mat16x16<f16, A>>(&As[(wm0 + {}u) * SA + kk], SA);",
            i * 16
        );
    }
    for j in 0..cfg.fn_ {
        let _ = writeln!(
            s,
            "            let tb{j} = coopLoadT<coop_mat16x16<f16, B>>(&Bs[kk * SB + wn0 + {}u], SB);",
            j * 16
        );
    }
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = writeln!(
                s,
                "            acc_{i}_{j} = coopMultiplyAdd(ta{i}, tb{j}, acc_{i}_{j});"
            );
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n    let stage = warp * 256u;\n");
    for i in 0..cfg.fm {
        for j in 0..cfg.fn_ {
            let _ = write!(
                s,
                r#"    coopStoreT(acc_{i}_{j}, &Cs[stage], 16u);
    workgroupBarrier();
    for (var e = lane; e < 256u; e = e + 32u) {{
        let row = bm0 + wm0 + {ro}u + e / 16u;
        let col = bn0 + wn0 + {co}u + e % 16u;
        if row < M && col < N {{
            emit(out_off, row, col, Cs[stage + e]);
        }}
    }}
    workgroupBarrier();
"#,
                ro = i * 16,
                co = j * 16
            );
        }
    }
    s.push_str("}\n");
    s
}

#[allow(clippy::excessive_nesting)]
fn build_simt_q4_k_wgsl(cfg: &SimtCfg) -> String {
    assert!(cfg.valid(), "invalid SIMT config {cfg:?}");
    let (bm, bn, bk, tr, tc) = (cfg.bm, cfg.bn, cfg.bk, cfg.tr, cfg.tc);
    let nt = cfg.threads();
    let (rm, rn) = (cfg.rm(), cfg.rn());
    let mut s = String::new();
    let _ = writeln!(
        s,
        "const BM: u32 = {bm}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\n\
         const TR: u32 = {tr}u;\nconst TC: u32 = {tc}u;\nconst NT: u32 = {nt}u;\n\
         var<workgroup> As: array<vec4<f32>, {}>;\n\
         var<workgroup> Bs: array<vec4<f32>, {}>;",
        bk * bm / 4,
        bk * bn / 4
    );
    s.push_str(&bindings_str("array<u32>", false));
    s.push_str(UNPACK_U6_96_WGSL);
    s.push_str(
        r#"
fn load_b_q4_k(gk: u32, gn: u32, num_sb_k: u32, header_words: u32, k_pad_words: u32) -> f32 {
    let sb_idx = gk >> 8u;
    let sub_idx = (gk >> 5u) & 7u;
    let h_base = (gn * num_sb_k + sb_idx) * 4u;
    let d_pair = unpack2x16float(b[h_base]);
    let w1 = b[h_base + 1u];
    let w2 = b[h_base + 2u];
    let w3 = b[h_base + 3u];
    let sc_6 = unpack_u6_96(w1, w2, w3, sub_idx * 6u);
    let mn_6 = unpack_u6_96(w1, w2, w3, 48u + sub_idx * 6u);
    let scale_sub = d_pair.x * f32(sc_6);
    let min_sub = d_pair.y * f32(mn_6);
    let word_idx = header_words + gn * k_pad_words + (gk >> 3u);
    let nib = (b[word_idx] >> ((gk & 7u) << 2u)) & 0xFu;
    return f32(nib) * scale_sub - min_sub;
}
"#,
    );
    s.push_str(
        "\n@compute @workgroup_size(NT)\nfn main(\n    @builtin(workgroup_id) wg : vec3<u32>,\n    @builtin(local_invocation_index) tid : u32,\n) {",
    );
    s.push_str(PROLOGUE);
    s.push_str(
        "    let bm0 = wg.x * BM;\n    let bn0 = wg.y * BN;\n    let tr = tid / TC;\n    let tc = tid % TC;\n\
         let num_sb_k = (K + 255u) >> 8u;\n    let header_words = N * num_sb_k * 4u;\n    let k_pad_words = num_sb_k * 32u;\n",
    );
    for g in 0..rm {
        for e in 0..4 {
            for h in 0..rn {
                let _ = writeln!(s, "    var acc_{g}_{e}_{h} = vec4<f32>(0.0);");
            }
        }
    }
    let _ = write!(
        s,
        r#"
    for (var k0 = 0u; k0 < K; k0 = k0 + BK) {{
        for (var i = 0u; i < {la}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let kk = idx % BK;
            let m4 = idx / BK;
            let gm = bm0 + m4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                let base = lhs_off + gm * a_rs + gk * a_ks;
                if gm + 3u < M {{
                    v = vec4<f32>(a[base], a[base + a_rs], a[base + 2u * a_rs], a[base + 3u * a_rs]);
                }} else {{
                    if gm < M {{ v.x = a[base]; }}
                    if gm + 1u < M {{ v.y = a[base + a_rs]; }}
                    if gm + 2u < M {{ v.z = a[base + 2u * a_rs]; }}
                }}
            }}
            As[kk * (BM / 4u) + m4] = v;
        }}
        for (var i = 0u; i < {lb}u; i = i + 1u) {{
            let idx = tid + i * NT;
            let n4 = idx % (BN / 4u);
            let kk = idx / (BN / 4u);
            let gn = bn0 + n4 * 4u;
            let gk = k0 + kk;
            var v = vec4<f32>(0.0);
            if gk < K {{
                if gn + 3u < N {{
                    v = vec4<f32>(
                        load_b_q4_k(gk, gn, num_sb_k, header_words, k_pad_words),
                        load_b_q4_k(gk, gn + 1u, num_sb_k, header_words, k_pad_words),
                        load_b_q4_k(gk, gn + 2u, num_sb_k, header_words, k_pad_words),
                        load_b_q4_k(gk, gn + 3u, num_sb_k, header_words, k_pad_words),
                    );
                }} else {{
                    if gn < N {{ v.x = load_b_q4_k(gk, gn, num_sb_k, header_words, k_pad_words); }}
                    if gn + 1u < N {{ v.y = load_b_q4_k(gk, gn + 1u, num_sb_k, header_words, k_pad_words); }}
                    if gn + 2u < N {{ v.z = load_b_q4_k(gk, gn + 2u, num_sb_k, header_words, k_pad_words); }}
                }}
            }}
            Bs[kk * (BN / 4u) + n4] = v;
        }}
        workgroupBarrier();
        for (var k = 0u; k < BK; k = k + 1u) {{
"#,
        la = bm * bk / 4 / nt,
        lb = bk * bn / 4 / nt
    );
    for g in 0..rm {
        let _ = writeln!(
            s,
            "            let a{g} = As[k * (BM / 4u) + {}u + tr];",
            g * tr
        );
    }
    for h in 0..rn {
        let _ = writeln!(
            s,
            "            let b{h} = Bs[k * (BN / 4u) + {}u + tc];",
            h * tc
        );
    }
    let comp = ["x", "y", "z", "w"];
    for g in 0..rm {
        for (e, ce) in comp.iter().enumerate() {
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            acc_{g}_{e}_{h} = fma(vec4<f32>(a{g}.{ce}), b{h}, acc_{g}_{e}_{h});"
                );
            }
        }
    }
    s.push_str("        }\n        workgroupBarrier();\n    }\n");
    for g in 0..rm {
        for e in 0..4 {
            let _ = writeln!(
                s,
                "    {{\n        let row = bm0 + {}u + tr * 4u;\n        if row < M {{",
                g * 4 * tr + e
            );
            for h in 0..rn {
                let _ = writeln!(
                    s,
                    "            let col{h} = bn0 + {}u + tc * 4u;",
                    h * 4 * tc
                );
                for (j, cj) in comp.iter().enumerate() {
                    let _ = writeln!(
                        s,
                        "            if col{h} + {j}u < N {{ emit(out_off, row, col{h} + {j}u, acc_{g}_{e}_{h}.{cj}); }}"
                    );
                }
            }
            s.push_str("        }\n    }\n");
        }
    }
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use super::{
        coop_q4_0_gemm_wgsl, coop_q4_k_gemm_wgsl, coop_q8_0_gemm_wgsl,
        dequantize_quant_to_f32_tensor, quantize_f16_to_q4_0, quantize_f16_to_q4_k,
        quantize_f16_to_q8_0, simt_q4_0_gemm_wgsl, simt_q4_k_gemm_wgsl, simt_q8_0_gemm_wgsl,
    };
    use crate::vision::onnx::attrs::f16_bits_to_f32;
    use crate::vision::onnx::graph::PreparedGraph;
    use crate::vision::onnx::types::{Activation, PlannedOp, PlannedOpKind};
    use crate::vision::ops::matmul_tiled::{tiled_dispatch, tiled_params};
    use crate::vision::ops::test_util::{assert_gpu_matches_cpu_with, values_f16, values_f16_bits};
    use crate::vision::reference::Tensor;
    use crate::vision::runtime::device::{GpuContext, dispatch_compute};

    #[test]
    fn q8_0_pack_dequant_precision_across_n1_n2_and_transformer_k() {
        for (k, n, seed) in [(768usize, 1usize, 11u32), (1152, 2, 29), (768, 129, 47)] {
            let bits = values_f16_bits(k * n, seed);
            let quant = quantize_f16_to_q8_0(&[k, n], &bits).unwrap();
            let expected_bytes = ((n * (k / 32)).div_ceil(2) * 4 + n * (k / 4) * 4) as u64;
            assert_eq!(quant.byte_len(), expected_bytes);

            let deq = dequantize_quant_to_f32_tensor(&quant).unwrap();
            assert_eq!(deq.shape, vec![k, n]);
            let max_err = bits
                .iter()
                .zip(&deq.data)
                .map(|(&b, &d)| (f16_bits_to_f32(b) - d).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.01,
                "Q8_0 dequant error too large for [{k}, {n}]: {max_err}"
            );
        }
    }

    #[test]
    fn coop_and_simt_q8_0_gemm_match_cpu_including_n1_n2_and_epilogue() {
        let ctx = pollster::block_on(GpuContext::shared()).expect("gpu context");
        for (m, k, n, has_epi) in [
            (65usize, 768usize, 1usize, false),
            (32, 1152, 2, true),
            (67, 768, 67, true),
        ] {
            let a_vals = values_f16(m * k, 13);
            let b_bits = values_f16_bits(k * n, 31);
            let b_quant = quantize_f16_to_q8_0(&[k, n], &b_bits).unwrap();
            let bias_vals = values_f16(n, 53);
            let res_vals = values_f16(m * n, 71);

            let mut inputs = vec!["input".to_owned(), "w".to_owned()];
            let mut input_shapes = vec![vec![m as i64, k as i64], vec![k as i64, n as i64]];
            let mut known_shapes = BTreeMap::from([
                ("input".to_owned(), vec![m as i64, k as i64]),
                ("w".to_owned(), vec![k as i64, n as i64]),
                ("output".to_owned(), vec![m as i64, n as i64]),
            ]);
            let mut constants = HashMap::new();
            let kind = if has_epi {
                inputs.push("bias".to_owned());
                inputs.push("res".to_owned());
                input_shapes.push(vec![n as i64]);
                input_shapes.push(vec![m as i64, n as i64]);
                known_shapes.insert("bias".to_owned(), vec![n as i64]);
                known_shapes.insert("res".to_owned(), vec![m as i64, n as i64]);
                constants.insert("bias".to_owned(), Tensor::new(vec![n], bias_vals.clone()).unwrap());
                constants.insert(
                    "res".to_owned(),
                    Tensor::new(vec![m, n], res_vals.clone()).unwrap(),
                );
                PlannedOpKind::FusedMatMul {
                    alpha: 0.5,
                    trans_b: false,
                    has_bias: true,
                    has_residual: true,
                    act: Activation::Gelu,
                    out_shape: vec![m, n],
                }
            } else {
                PlannedOpKind::MatMul
            };

            let graph = PreparedGraph {
                inputs: vec!["input".to_owned()],
                outputs: vec!["output".to_owned()],
                known_shapes,
                planned_ops: vec![PlannedOp {
                    name: "q8_mm".to_owned(),
                    inputs,
                    outputs: vec!["output".to_owned()],
                    input_shapes,
                    output_shapes: vec![vec![m as i64, n as i64]],
                    kind,
                }],
                constants,
                constants_f16: HashMap::new(),
                constants_quant: HashMap::from([("w".to_owned(), b_quant.clone())]),
                host_gathers: Vec::new(),
            };

            let input = Tensor::new(vec![m, k], a_vals.clone()).unwrap();
            assert_gpu_matches_cpu_with(&graph, input.clone(), 1e-2);

            // Also explicitly test BOTH `simt_q8_0_gemm_wgsl` and `coop_q8_0_gemm_wgsl` (when supported).
            let cpu_out = &graph.run_cpu(&input).unwrap()["output"];
            let p = tiled_params(
                m,
                n,
                k,
                (k, 1),
                (n, 1),
                &[],
                &[],
                &[],
                if has_epi { 2 } else { 0 },
                if has_epi { 0.5 } else { 1.0 },
                1.0,
                if has_epi { 1 } else { 0 },
                has_epi,
            );
            let dispatch = tiled_dispatch(m, n, 1).unwrap();
            let wg = (dispatch[0], dispatch[1], dispatch[2]);
            let dummy = [0.0f32; 4];
            let bias_bytes: &[u8] = if has_epi {
                bytemuck::cast_slice(&bias_vals)
            } else {
                bytemuck::cast_slice(&dummy)
            };
            let res_bytes: &[u8] = if has_epi {
                bytemuck::cast_slice(&res_vals)
            } else {
                bytemuck::cast_slice(&dummy)
            };
            let shaders: Vec<(&str, &str)> = if ctx.supports_coop_gemm {
                vec![
                    ("simt_q8_0", simt_q8_0_gemm_wgsl()),
                    ("coop_q8_0", coop_q8_0_gemm_wgsl()),
                ]
            } else {
                vec![("simt_q8_0", simt_q8_0_gemm_wgsl())]
            };
            for (label, wgsl) in shaders {
                let bytes = pollster::block_on(dispatch_compute(
                    &ctx,
                    wgsl,
                    &[
                        bytemuck::cast_slice(&a_vals),
                        bytemuck::cast_slice(b_quant.words()),
                        bias_bytes,
                        res_bytes,
                    ],
                    m * n * 4,
                    bytemuck::cast_slice(&p),
                    wg,
                ))
                .expect(label);
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let worst = cpu_out
                    .data
                    .iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= 1e-2,
                    "{label} [{m}, {k}, {n}] epi={has_epi} mismatch: {worst}"
                );
            }
        }
    }

    #[test]
    fn q4_0_and_q4_k_pack_dequant_and_coop_simt_gemm_match_cpu_including_k1152_and_n1_n2() {
        let ctx = pollster::block_on(GpuContext::shared()).expect("gpu context");
        for (m, k, n, has_epi) in [
            (65usize, 768usize, 1usize, false),
            (32, 1152, 2, true),
            (67, 1152, 67, true),
        ] {
            let a_vals = values_f16(m * k, 19);
            let b_bits = values_f16_bits(k * n, 41);
            let bias_vals = values_f16(n, 61);
            let res_vals = values_f16(m * n, 79);

            let q4_0 = quantize_f16_to_q4_0(&[k, n], &b_bits).unwrap();
            let q4_0_expected_bytes = ((n * (k / 32)).div_ceil(2) * 4 + n * (k / 8) * 4) as u64;
            assert_eq!(q4_0.byte_len(), q4_0_expected_bytes);

            let q4_k = quantize_f16_to_q4_k(&[k, n], &b_bits).unwrap();
            let k_pad = k.div_ceil(256) * 256;
            let q4_k_expected_bytes = (n * (k_pad / 256) * 4 * 4 + n * (k_pad / 8) * 4) as u64;
            assert_eq!(q4_k.byte_len(), q4_k_expected_bytes);

            for (q_name, b_quant, simt_wgsl, coop_wgsl) in [
                ("q4_0", q4_0, simt_q4_0_gemm_wgsl(), coop_q4_0_gemm_wgsl()),
                ("q4_k", q4_k, simt_q4_k_gemm_wgsl(), coop_q4_k_gemm_wgsl()),
            ] {
                let deq = dequantize_quant_to_f32_tensor(&b_quant).unwrap();
                assert_eq!(deq.shape, vec![k, n]);
                let max_err = b_bits
                    .iter()
                    .zip(&deq.data)
                    .map(|(&b, &d)| (f16_bits_to_f32(b) - d).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 0.12, "{q_name} dequant max_err={max_err}");

                let mut inputs = vec!["input".to_owned(), "w".to_owned()];
                let mut input_shapes = vec![vec![m as i64, k as i64], vec![k as i64, n as i64]];
                let mut known_shapes = BTreeMap::from([
                    ("input".to_owned(), vec![m as i64, k as i64]),
                    ("w".to_owned(), vec![k as i64, n as i64]),
                    ("output".to_owned(), vec![m as i64, n as i64]),
                ]);
                let mut constants = HashMap::new();
                let kind = if has_epi {
                    inputs.push("bias".to_owned());
                    inputs.push("res".to_owned());
                    input_shapes.push(vec![n as i64]);
                    input_shapes.push(vec![m as i64, n as i64]);
                    known_shapes.insert("bias".to_owned(), vec![n as i64]);
                    known_shapes.insert("res".to_owned(), vec![m as i64, n as i64]);
                    constants.insert(
                        "bias".to_owned(),
                        Tensor::new(vec![n], bias_vals.clone()).unwrap(),
                    );
                    constants.insert(
                        "res".to_owned(),
                        Tensor::new(vec![m, n], res_vals.clone()).unwrap(),
                    );
                    PlannedOpKind::FusedMatMul {
                        alpha: 0.5,
                        trans_b: false,
                        has_bias: true,
                        has_residual: true,
                        act: Activation::Gelu,
                        out_shape: vec![m, n],
                    }
                } else {
                    PlannedOpKind::MatMul
                };

                let graph = PreparedGraph {
                    inputs: vec!["input".to_owned()],
                    outputs: vec!["output".to_owned()],
                    known_shapes,
                    planned_ops: vec![PlannedOp {
                        name: format!("{q_name}_mm"),
                        inputs,
                        outputs: vec!["output".to_owned()],
                        input_shapes,
                        output_shapes: vec![vec![m as i64, n as i64]],
                        kind,
                    }],
                    constants,
                    constants_f16: HashMap::new(),
                    constants_quant: HashMap::from([("w".to_owned(), b_quant.clone())]),
                    host_gathers: Vec::new(),
                };

                let input = Tensor::new(vec![m, k], a_vals.clone()).unwrap();
                assert_gpu_matches_cpu_with(&graph, input.clone(), 2e-2);

                let cpu_out = &graph.run_cpu(&input).unwrap()["output"];
                let p = tiled_params(
                    m,
                    n,
                    k,
                    (k, 1),
                    (n, 1),
                    &[],
                    &[],
                    &[],
                    if has_epi { 2 } else { 0 },
                    if has_epi { 0.5 } else { 1.0 },
                    1.0,
                    if has_epi { 1 } else { 0 },
                    has_epi,
                );
                let dispatch = tiled_dispatch(m, n, 1).unwrap();
                let wg = (dispatch[0], dispatch[1], dispatch[2]);
                let dummy = [0.0f32; 4];
                let bias_bytes: &[u8] = if has_epi {
                    bytemuck::cast_slice(&bias_vals)
                } else {
                    bytemuck::cast_slice(&dummy)
                };
                let res_bytes: &[u8] = if has_epi {
                    bytemuck::cast_slice(&res_vals)
                } else {
                    bytemuck::cast_slice(&dummy)
                };
                let mut shaders = vec![(format!("simt_{q_name}"), simt_wgsl)];
                if ctx.supports_coop_gemm {
                    shaders.push((format!("coop_{q_name}"), coop_wgsl));
                }
                for (label, wgsl) in shaders {
                    let bytes = pollster::block_on(dispatch_compute(
                        &ctx,
                        wgsl,
                        &[
                            bytemuck::cast_slice(&a_vals),
                            bytemuck::cast_slice(b_quant.words()),
                            bias_bytes,
                            res_bytes,
                        ],
                        m * n * 4,
                        bytemuck::cast_slice(&p),
                        wg,
                    ))
                    .expect(&label);
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let worst = cpu_out
                        .data
                        .iter()
                        .zip(got)
                        .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
                        .fold(0.0f32, f32::max);
                    assert!(
                        worst <= 2e-2,
                        "{label} [{m}, {k}, {n}] epi={has_epi} mismatch: {worst}"
                    );
                }
            }
        }
    }
}
