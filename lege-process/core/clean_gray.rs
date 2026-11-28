//! Grayscale scan cleanup + MRC split, ported from the `graytest` tester
//! (`grayscale-tester-area/FINDINGS.md`): background estimate (downscale, local max, blur, upscale),
//! divide, auto black-point remap, gamma, paper-white floor, optional halo clean. Paper-colour independent.
//! [`ink_mask`] / [`mrc_background`] split the result into a JBIG2/JB2 mask and a white-filled JP2/IW44 residual.

use anyhow::{Result, anyhow};
use image::{GrayImage, imageops};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BgEstimator {
    Blur,
    MaxBlur,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strength {
    Gentle,
    Standard,
    Strong,
    Auto,
}

impl Strength {
    pub fn points(self) -> (f64, f64) {
        match self {
            Strength::Gentle | Strength::Auto => (0.93, 0.45),
            Strength::Standard => (0.88, 0.55),
            Strength::Strong => (0.82, 0.62),
        }
    }
}

fn auto_points(norm_hist: &[u64; 256], total: u64) -> (f64, f64) {
    // 0.7 * 255: the auto black point is a percentile of the pixels darker than this.
    const DARK_CUTOFF: usize = 178;
    let n_dark: u64 = norm_hist[..DARK_CUTOFF].iter().sum();
    if total == 0 || (n_dark as f64) < total as f64 * 0.003 {
        return Strength::Gentle.points();
    }
    let target = n_dark / 4;
    let mut acc = 0u64;
    let mut v_ink = DARK_CUTOFF - 1;
    for (v, &c) in norm_hist[..DARK_CUTOFF].iter().enumerate() {
        acc += c;
        if acc >= target {
            v_ink = v;
            break;
        }
    }
    let black_point = (v_ink as f64 / 255.0 - 0.08).clamp(0.05, 0.60);
    (0.93, black_point)
}

#[derive(Clone, Copy, Debug)]
pub struct CleanOptions {
    pub dpi: u32,
    pub strength: Strength,
    pub bg_estimator: BgEstimator,
    pub bg_downscale: u32,
    pub bg_max_radius: usize,
    pub gamma: f64,
    pub paper_white_floor: u8,
    pub quantize_levels: u8,
    pub halo: Option<HaloOptions>,
    pub invert_input: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct HaloOptions {
    pub ink_threshold: u8,
    pub radius: usize,
    pub min_ink_area: usize,
}

impl Default for HaloOptions {
    fn default() -> Self {
        Self {
            ink_threshold: 190,
            radius: 3,
            min_ink_area: 9,
        }
    }
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            dpi: 300,
            strength: Strength::Standard,
            bg_estimator: BgEstimator::MaxBlur,
            bg_downscale: 8,
            bg_max_radius: 3,
            gamma: 1.1,
            paper_white_floor: 245,
            quantize_levels: 0,
            halo: None,
            invert_input: false,
        }
    }
}

impl CleanOptions {
    pub fn production(dpi: u32, invert_input: bool) -> Self {
        Self {
            dpi,
            strength: Strength::Auto,
            halo: Some(HaloOptions::default()),
            invert_input,
            ..Self::default()
        }
    }

    // Halo geometry was tuned at ~2600 px; unscaled at lower sizes it erases thin light strokes.
    pub fn production_for_height(page_height: usize, invert_input: bool) -> Self {
        let scale = (page_height as f64 / 2600.0).clamp(0.3, 2.0);
        let radius = ((3.0 * scale).round() as usize).max(2);
        let min_ink_area = ((9.0 * scale * scale).round() as usize).max(2);
        let dpi = ((300.0 * scale) as u32).clamp(72, 600);
        Self {
            dpi,
            strength: Strength::Auto,
            halo: Some(HaloOptions {
                ink_threshold: 190,
                radius,
                min_ink_area,
            }),
            invert_input,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct CleanStats {
    pub white_pct: f64,
    pub near_white_pct: f64,
    pub black_pct: f64,
    pub mean: f64,
}

pub struct CleanedPage {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub stats: CleanStats,
}

// BT.601 integer luma matching the tester's PIL conversion; keep the rounding for parity.
pub fn rgb_to_luma(rgb: &[u8], gray: &mut [u8]) {
    debug_assert_eq!(rgb.len(), gray.len() * 3);
    gray.par_iter_mut()
        .zip(rgb.par_chunks_exact(3))
        .for_each(|(out, px)| {
            let (r, g, b) = (px[0] as u32, px[1] as u32, px[2] as u32);
            *out = ((299 * r + 587 * g + 114 * b + 500) / 1000) as u8;
        });
}

pub fn clean_gray_page(
    gray: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
) -> Result<CleanedPage> {
    let n = width
        .checked_mul(height)
        .filter(|_| width > 0 && height > 0)
        .ok_or_else(|| anyhow!("bad page dimensions {}x{}", width, height))?;
    if gray.len() != n {
        return Err(anyhow!(
            "grayscale buffer length {} != {}x{}",
            gray.len(),
            width,
            height
        ));
    }

    let owned;
    let gray: &[u8] = if opts.invert_input {
        owned = gray.iter().map(|&v| 255 - v).collect::<Vec<u8>>();
        &owned
    } else {
        gray
    };

    let bg = estimate_background(gray, width, height, opts)?;

    let mut norm = vec![0u8; n];
    norm.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let g = gray[i] as f64;
        let b = (bg[i] as f64).max(1.0);
        *dst = (g / b * 255.0).clamp(0.0, 255.0) as u8;
    });

    let (white_point, black_point) = if opts.strength == Strength::Auto {
        let mut hist = [0u64; 256];
        for &v in &norm {
            hist[v as usize] += 1;
        }
        auto_points(&hist, n as u64)
    } else {
        opts.strength.points()
    };
    let lo = black_point * 255.0;
    let hi = white_point * 255.0;
    let inv_range = 1.0 / (hi - lo);
    let gamma = if opts.gamma > 0.0 { opts.gamma } else { 1.0 };
    let floor = opts.paper_white_floor;
    let levels = opts.quantize_levels;
    let step = if levels >= 2 {
        255.0 / (levels as f64 - 1.0)
    } else {
        0.0
    };

    let mut out = vec![0u8; n];
    out.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let mapped = ((norm[i] as f64 - lo) * inv_range).clamp(0.0, 1.0);
        let mut v = (mapped.powf(gamma) * 255.0).clamp(0.0, 255.0) as u8;
        if floor > 0 && v >= floor {
            v = 255;
        }
        if levels >= 2 && v != 255 {
            v = ((v as f64 / step).round() * step).clamp(0.0, 255.0) as u8;
        }
        *dst = v;
    });

    if let Some(halo) = opts.halo {
        halo_clean(&mut out, width, height, halo);
    }

    let (white, near_white, black, sum) = out
        .par_iter()
        .fold(
            || (0usize, 0usize, 0usize, 0u64),
            |(white, near_white, black, sum), &value| {
                (
                    white + usize::from(value == 255),
                    near_white + usize::from(value >= 245),
                    black + usize::from(value <= 10),
                    sum + value as u64,
                )
            },
        )
        .reduce(
            || (0, 0, 0, 0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
        );
    let pct = |c: usize| 100.0 * c as f64 / n as f64;

    Ok(CleanedPage {
        pixels: out,
        width,
        height,
        stats: CleanStats {
            white_pct: pct(white),
            near_white_pct: pct(near_white),
            black_pct: pct(black),
            mean: sum as f64 / n as f64,
        },
    })
}

pub fn adaptive_ink_threshold(cleaned: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in cleaned {
        if v < 245 {
            hist[v as usize] += 1;
        }
    }
    let total: u64 = hist.iter().sum();
    if total < 64 {
        return 100;
    }

    let sum_all: u64 = hist.iter().enumerate().map(|(v, &c)| v as u64 * c).sum();
    let (mut w0, mut sum0) = (0u64, 0u64);
    let (mut best_t, mut best_var) = (100usize, 0.0f64);
    for t in 0..255 {
        w0 += hist[t];
        if w0 == 0 {
            continue;
        }
        let w1 = total - w0;
        if w1 == 0 {
            break;
        }
        sum0 += t as u64 * hist[t];
        let m0 = sum0 as f64 / w0 as f64;
        let m1 = (sum_all - sum0) as f64 / w1 as f64;
        let var = w0 as f64 * w1 as f64 * (m0 - m1) * (m0 - m1);
        if var > best_var {
            best_var = var;
            best_t = t;
        }
    }
    (best_t as u8).clamp(100, 200)
}

pub fn clean_page_for_mrc(
    rgb: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
    ink_threshold: u8,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let luma = checked_rgb_to_luma(rgb, width, height)?;
    // The halo cut is raised to the mask threshold: halo_clean runs first and would erase strokes the mask keeps.
    let mut opts = *opts;
    if ink_threshold > 0
        && let Some(halo) = opts.halo.as_mut()
    {
        halo.ink_threshold = halo.ink_threshold.max(ink_threshold);
    }
    let opts = &opts;
    let cleaned = clean_gray_page(&luma, width, height, opts)?;
    let thr = if ink_threshold == 0 {
        adaptive_ink_threshold(&cleaned.pixels)
    } else {
        ink_threshold
    };
    let binarized: Vec<u8> = cleaned
        .pixels
        .par_iter()
        .map(|&v| if v < thr { 0 } else { 255 })
        .collect();
    Ok((cleaned.pixels, binarized))
}

pub fn preserve_ink_mask(
    rgb: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
    ink_threshold: u8,
    sauvola_mask: Vec<u8>,
) -> Vec<u8> {
    match clean_page_for_mrc(rgb, width, height, opts, ink_threshold) {
        Ok((_, clean_mask)) if clean_mask.len() == sauvola_mask.len() => sauvola_mask
            .par_iter()
            .zip(clean_mask.par_iter())
            .map(|(&a, &b)| if a == 0 && b == 0 { 0 } else { 255 })
            .collect(),
        _ => sauvola_mask,
    }
}

pub fn clean_page_for_mrc_with_mask(
    rgb: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
    ink_mask: &[u8],
) -> Result<Vec<u8>> {
    let pixel_count = checked_pixel_count(width, height)?;
    if ink_mask.len() != pixel_count {
        return Err(anyhow!(
            "ink mask length {} != {}x{}",
            ink_mask.len(),
            width,
            height
        ));
    }
    let luma = checked_rgb_to_luma(rgb, width, height)?;
    let mut opts_no_halo = *opts;
    let halo = opts_no_halo.halo.take();
    let cleaned = clean_gray_page(&luma, width, height, &opts_no_halo)?;
    let mut pixels = cleaned.pixels;
    if let Some(halo) = halo {
        let mut ordinary = pixels.clone();
        halo_clean(&mut ordinary, width, height, halo);
        let seed: Vec<u8> = ink_mask
            .iter()
            .map(|&v| if v == 0 { 255 } else { 0 })
            .collect();
        const RING1: u8 = 168;
        const RING2: u8 = 216;
        let ring1 = window_max(&seed, width, height, 1);
        let ring2 = window_max(&seed, width, height, 2);
        let keep = window_max(&seed, width, height, halo.radius.max(2));
        pixels.par_iter_mut().enumerate().for_each(|(i, px)| {
            if seed[i] != 0 {
                return;
            }
            let synth = if ring1[i] != 0 {
                RING1
            } else if ring2[i] != 0 {
                RING2
            } else {
                255
            };
            let real = if keep[i] != 0 { *px } else { ordinary[i] };
            *px = real.min(synth);
        });
    }
    Ok(pixels)
}

pub fn bg_has_thin_line_structure(
    cleaned: &[u8],
    binarized: &[u8],
    width: usize,
    height: usize,
) -> bool {
    let long_runs: usize = cleaned
        .par_chunks(width)
        .zip(binarized.par_chunks(width))
        .map(|(crow, brow)| count_long_gray_runs(crow, brow))
        .sum();
    long_runs >= height / 20
}

fn count_long_gray_runs(crow: &[u8], brow: &[u8]) -> usize {
    const MIN_RUN: usize = 32;
    let mut runs = 0usize;
    let mut run = 0usize;
    for (&c, &b) in crow.iter().zip(brow) {
        if c < 210 && b != 0 {
            run += 1;
            continue;
        }
        if run >= MIN_RUN {
            runs += 1;
        }
        run = 0;
    }
    if run >= MIN_RUN {
        runs += 1;
    }
    runs
}

pub fn clean_rgb_page(
    rgb: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
) -> Result<CleanedPage> {
    let gray = checked_rgb_to_luma(rgb, width, height)?;
    clean_gray_page(&gray, width, height, opts)
}

fn checked_pixel_count(width: usize, height: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .filter(|_| width > 0 && height > 0)
        .ok_or_else(|| anyhow!("bad page dimensions {}x{}", width, height))
}

fn checked_rgb_to_luma(rgb: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let pixel_count = checked_pixel_count(width, height)?;
    let expected = pixel_count
        .checked_mul(3)
        .ok_or_else(|| anyhow!("RGB buffer size overflow for {}x{}", width, height))?;
    if rgb.len() != expected {
        return Err(anyhow!(
            "rgb buffer {} != {}x{}x3",
            rgb.len(),
            width,
            height
        ));
    }
    let mut gray = vec![0u8; pixel_count];
    rgb_to_luma(rgb, &mut gray);
    Ok(gray)
}

// Returns 1 = ink, 0 = paper, unlike the 0 = ink, 255 = paper masks elsewhere in this module.
pub fn ink_mask(cleaned: &[u8], threshold: u8) -> Vec<u8> {
    cleaned
        .par_iter()
        .map(|&v| u8::from(v < threshold))
        .collect()
}

#[allow(
    clippy::excessive_nesting,
    reason = "box-downsampling kernel: output pixel and clipped source-box loops; splitting them would hide the index math"
)]
pub fn mrc_background(
    cleaned: &[u8],
    binarized: &[u8],
    width: usize,
    height: usize,
    subsample: usize,
) -> (Vec<u8>, usize, usize) {
    let sub = subsample.max(1);
    let ow = width.div_ceil(sub);
    let oh = height.div_ceil(sub);
    let mut out = vec![0u8; ow * oh];
    out.par_chunks_mut(ow).enumerate().for_each(|(by, row)| {
        for (bx, dst) in row.iter_mut().enumerate() {
            let (mut sum, mut n) = (0u32, 0u32);
            for dy in 0..sub {
                let y = by * sub + dy;
                if y >= height {
                    break;
                }
                for dx in 0..sub {
                    let x = bx * sub + dx;
                    if x >= width {
                        break;
                    }
                    let idx = y * width + x;
                    let v = if binarized[idx] == 0 {
                        255
                    } else {
                        cleaned[idx]
                    };
                    sum += v as u32;
                    n += 1;
                }
            }
            *dst = (sum / n.max(1)) as u8;
        }
    });
    (out, ow, oh)
}

#[allow(
    clippy::excessive_nesting,
    reason = "box-downsampling kernel: output pixel, channel and clipped source-box loops; splitting them would hide the index math"
)]
pub fn mrc_background_with_coverage(
    cleaned: &[u8],
    coverage: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    subsample: usize,
) -> (Vec<u8>, usize, usize) {
    let channels = channels.max(1);
    debug_assert_eq!(
        cleaned.len(),
        width.saturating_mul(height).saturating_mul(channels)
    );
    debug_assert_eq!(coverage.len(), width.saturating_mul(height));
    let sub = subsample.max(1);
    let ow = width.div_ceil(sub);
    let oh = height.div_ceil(sub);
    let mut out = vec![0u8; ow * oh * channels];
    out.par_chunks_mut(ow * channels)
        .enumerate()
        .for_each(|(by, row)| {
            for (bx, dst) in row.chunks_exact_mut(channels).enumerate() {
                for (c, dst) in dst.iter_mut().enumerate() {
                    let (mut sum, mut n) = (0u32, 0u32);
                    for dy in 0..sub {
                        let y = by * sub + dy;
                        if y >= height {
                            break;
                        }
                        for dx in 0..sub {
                            let x = bx * sub + dx;
                            if x >= width {
                                break;
                            }
                            let idx = y * width + x;
                            let alpha = (u32::from(coverage[idx]) * 2).min(255);
                            let sample = u32::from(cleaned[idx * channels + c]);
                            let value = (sample * (255 - alpha) + 255 * alpha + 127) / 255;
                            sum += value;
                            n += 1;
                        }
                    }
                    *dst = (sum / n.max(1)) as u8;
                }
            }
        });
    (out, ow, oh)
}

fn estimate_background(
    gray: &[u8],
    width: usize,
    height: usize,
    opts: &CleanOptions,
) -> Result<Vec<u8>> {
    let downscale = opts.bg_downscale.max(1);
    let small_w = ((width as u32) / downscale).max(1);
    let small_h = ((height as u32) / downscale).max(1);
    let blur_sigma = (opts.dpi.clamp(72, 600) / 60).max(3) as f32;

    let src = GrayImage::from_raw(width as u32, height as u32, gray.to_vec())
        .ok_or_else(|| anyhow!("failed to build GrayImage"))?;
    let small = crate::resize::resize_gray_cpu(
        &src,
        small_w,
        small_h,
        crate::resize::ResizeMethod::Bilinear,
    );

    let dilated = match opts.bg_estimator {
        BgEstimator::Blur => small,
        BgEstimator::MaxBlur => {
            let maxed = window_max(
                small.as_raw(),
                small_w as usize,
                small_h as usize,
                opts.bg_max_radius,
            );
            GrayImage::from_raw(small_w, small_h, maxed)
                .ok_or_else(|| anyhow!("failed to build dilated image"))?
        }
    };

    let bg_small = imageops::blur(&dilated, blur_sigma);
    let bg_full = crate::resize::resize_gray_cpu(
        &bg_small,
        width as u32,
        height as u32,
        crate::resize::ResizeMethod::Bilinear,
    );
    Ok(bg_full.into_raw())
}

fn halo_clean(pixels: &mut [u8], width: usize, height: usize, opts: HaloOptions) {
    let n = width * height;
    let mut mask: Vec<u8> = pixels
        .iter()
        .map(|&v| if v < opts.ink_threshold { 255 } else { 0 })
        .collect();

    if opts.min_ink_area > 1 {
        remove_small_components(&mut mask, width, height, opts.min_ink_area);
    }

    let dilated = window_max(&mask, width, height, opts.radius);
    for i in 0..n {
        if dilated[i] == 0 {
            pixels[i] = 255;
        }
    }
}

fn remove_small_components(mask: &mut [u8], width: usize, height: usize, min_area: usize) {
    let n = width * height;
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut component: Vec<usize> = Vec::new();

    for start in 0..n {
        if mask[start] == 0 || visited[start] {
            continue;
        }
        flood_component(
            mask,
            &mut visited,
            &mut stack,
            &mut component,
            start,
            width,
            height,
        );
        if component.len() < min_area {
            for &i in &component {
                mask[i] = 0;
            }
        }
    }
}

fn flood_component(
    mask: &[u8],
    visited: &mut [bool],
    stack: &mut Vec<usize>,
    component: &mut Vec<usize>,
    start: usize,
    width: usize,
    height: usize,
) {
    component.clear();
    stack.push(start);
    visited[start] = true;
    while let Some(i) = stack.pop() {
        component.push(i);
        let (x, y) = (i % width, i / width);
        let mut push = |j: usize| {
            if mask[j] != 0 && !visited[j] {
                visited[j] = true;
                stack.push(j);
            }
        };
        if x > 0 {
            push(i - 1);
        }
        if x + 1 < width {
            push(i + 1);
        }
        if y > 0 {
            push(i - width);
        }
        if y + 1 < height {
            push(i + width);
        }
    }
}

fn window_max(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            dst[x] = row[lo..=hi].iter().copied().max().unwrap();
        }
    });
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(h - 1);
        for x in 0..w {
            let mut m = 0u8;
            for yy in lo..=hi {
                m = m.max(tmp[yy * w + x]);
            }
            dst[x] = m;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_coverage_whitens_in_proportion_to_ink() {
        let cleaned = [10, 20, 30, 40];
        let coverage = [0, 85, 170, 255];
        let (out, width, height) = mrc_background_with_coverage(&cleaned, &coverage, 4, 1, 1, 1);
        assert_eq!((width, height), (4, 1));
        assert_eq!(out, [10, 177, 255, 255]);
    }

    #[test]
    fn preserve_mask_keeps_only_ink_both_masks_agree_on() {
        let (width, height) = (32, 32);
        let mut gray = vec![230u8; width * height];
        for y in 10..22 {
            for x in 14..18 {
                gray[y * width + x] = 20;
            }
        }
        let rgb: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v]).collect();
        let mut sauvola: Vec<u8> = gray
            .iter()
            .map(|&v| if v < 128 { 0 } else { 255 })
            .collect();
        let speck = 3 * width + 3;
        sauvola[speck] = 0;
        let opts = CleanOptions::production_for_height(height, false);
        let mask = preserve_ink_mask(&rgb, width, height, &opts, 0, sauvola);
        assert_eq!(mask[15 * width + 15], 0, "stroke stays ink");
        assert_eq!(mask[speck], 255, "speck is dropped");
    }

    #[test]
    fn rgb_coverage_matches_grey_per_channel() {
        let (width, height) = (5, 3);
        let coverage: Vec<u8> = (0..width * height).map(|i| (i * 37 % 256) as u8).collect();
        let planes: [Vec<u8>; 3] = std::array::from_fn(|c| {
            (0..width * height)
                .map(|i| ((i * 53 + c * 71) % 256) as u8)
                .collect()
        });
        let rgb: Vec<u8> = (0..width * height)
            .flat_map(|i| [planes[0][i], planes[1][i], planes[2][i]])
            .collect();
        for subsample in [1, 2, 3] {
            let (out, ow, oh) =
                mrc_background_with_coverage(&rgb, &coverage, width, height, 3, subsample);
            for (c, plane) in planes.iter().enumerate() {
                let (grey, gw, gh) =
                    mrc_background_with_coverage(plane, &coverage, width, height, 1, subsample);
                assert_eq!((ow, oh), (gw, gh));
                let channel: Vec<u8> = out.chunks_exact(3).map(|px| px[c]).collect();
                assert_eq!(channel, grey, "channel {c} at subsample {subsample}");
            }
        }
    }

    #[test]
    fn flat_white_stays_white() {
        let gray = vec![250u8; 64 * 64];
        let out = clean_gray_page(&gray, 64, 64, &CleanOptions::production(300, false)).unwrap();
        assert!(out.stats.white_pct > 99.0);
    }

    #[test]
    fn ink_mask_marks_dark_cores() {
        let mut gray = vec![255u8; 32 * 32];
        for y in 10..20 {
            for x in 10..20 {
                gray[y * 32 + x] = 0;
            }
        }
        let out = clean_gray_page(&gray, 32, 32, &CleanOptions::production(300, false)).unwrap();
        let mask = ink_mask(&out.pixels, 100);
        assert!(mask.iter().any(|&m| m == 1), "expected some ink");
        let binarized: Vec<u8> = out
            .pixels
            .iter()
            .map(|&v| if v < 100 { 0 } else { 255 })
            .collect();
        let (bg, bw, bh) = mrc_background(&out.pixels, &binarized, 32, 32, 3);
        assert_eq!((bw, bh), (11, 11));
        assert_eq!(bg.len(), 11 * 11);
    }

    #[test]
    fn rgb_cleaners_reject_invalid_buffers_and_dimensions() {
        let opts = CleanOptions::production(300, false);
        assert!(clean_rgb_page(&[255; 11], 2, 2, &opts).is_err());
        assert!(clean_page_for_mrc(&[], 0, 2, &opts, 0).is_err());
        assert!(clean_page_for_mrc_with_mask(&[255; 12], 2, 2, &opts, &[255; 3]).is_err());
    }

    #[test]
    fn adaptive_mask_keeps_a_photo_the_mask_barely_touches() {
        let (width, height) = (96usize, 96usize);
        let mut luma = vec![235u8; width * height];
        for y in 16..80 {
            for x in 16..80 {
                luma[y * width + x] = 70;
            }
        }
        let rgb: Vec<u8> = luma.iter().flat_map(|&v| [v, v, v]).collect();
        let mut mask = vec![255u8; width * height];
        for x in 16..24 {
            mask[16 * width + x] = 0;
        }
        let opts = CleanOptions::production(300, false);
        let cleaned = clean_page_for_mrc_with_mask(&rgb, width, height, &opts, &mask).unwrap();
        let (plain, _) = clean_page_for_mrc(&rgb, width, height, &opts, 0).unwrap();
        let centre = 48 * width + 48;
        assert!(plain[centre] < 200, "plain grayscale keeps the photo");
        assert_eq!(
            cleaned[centre], plain[centre],
            "the adaptive path keeps it too"
        );
        assert_eq!(cleaned[4 * width + 4], 255);
    }
}
