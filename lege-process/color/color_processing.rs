use anyhow::{Result, anyhow};
use rayon::iter::ParallelIterator;
use rayon::prelude::*;
use rayon::slice::ParallelSlice;
use std::sync::OnceLock;

const MAX_OVERLAY_SIDE: u32 = 8192;
const MAX_OVERLAY_PIXELS: u64 = 8192u64 * 8192u64;

// At or above this, paper texture and scan noise become white before dithering.
pub const PAPER_WHITE_FLOOR: u8 = 245;

#[inline]
// Above the floor coverage rolls off linearly to 0 at 255, not a cliff, so bright tones keep detail.
pub fn halftone_ink_from_gray(g: u8) -> u8 {
    let ink = 255 - crate::color::linearize::SRGB_GRAY_TO_LINEAR_U8[g as usize];
    if g < PAPER_WHITE_FLOOR {
        ink
    } else {
        let span = (255 - PAPER_WHITE_FLOOR) as u32;
        (ink as u32 * (255 - g as u32) / span) as u8
    }
}

#[cfg(test)]
mod paper_white_rolloff_tests {
    use super::{PAPER_WHITE_FLOOR, halftone_ink_from_gray};

    #[test]
    fn rolloff_is_continuous_and_reaches_zero() {
        assert_eq!(halftone_ink_from_gray(255), 0);
        let below = halftone_ink_from_gray(PAPER_WHITE_FLOOR - 1);
        let at = halftone_ink_from_gray(PAPER_WHITE_FLOOR);
        assert!(
            below.abs_diff(at) <= 3,
            "cliff at the floor: {below} -> {at}"
        );
        for g in 0..255u8 {
            assert!(halftone_ink_from_gray(g) >= halftone_ink_from_gray(g + 1));
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageRegionDitherMode {
    #[default]
    None,
    Stucki,
    Ccitt4ClusteredDot4x4,
    Halftone,
    GrayJp2,
}

#[derive(Debug, Clone, Copy)]
struct RegionBounds {
    x_start: u32,
    y_start: u32,
    x_end: u32,
    y_end: u32,
}

fn clustered_dot_matrix(size: usize, rect_bias_x: i32, rect_bias_y: i32) -> Vec<u16> {
    let mut coords: Vec<(usize, usize, i64, i32, i32, i32)> = Vec::with_capacity(size * size);
    let center = size as i32;
    for y in 0..size {
        for x in 0..size {
            let px = (2 * x + 1) as i32;
            let py = (2 * y + 1) as i32;
            let dx = px - center;
            let dy = py - center;
            let primary = (dx as i64 * dx as i64) * rect_bias_x as i64
                + (dy as i64 * dy as i64) * rect_bias_y as i64;
            let vertical_bias = dx.abs();
            let chebyshev = dx.abs().max(dy.abs());
            let stable = (y * size + x) as i32;
            coords.push((x, y, primary, vertical_bias, chebyshev, stable));
        }
    }
    coords.sort_by_key(|&(_, _, p, vb, ch, st)| (p, vb, ch, st));
    let mut tile = vec![0u16; size * size];
    for (rank, &(x, y, _, _, _, _)) in coords.iter().enumerate() {
        tile[y * size + x] = rank as u16;
    }
    tile
}

#[inline(always)]
fn threshold_from_cluster_rank(rank: u16, tile_pixels: usize) -> u8 {
    if tile_pixels <= 1 {
        return 127;
    }
    ((rank as u32 * 255) / (tile_pixels as u32 - 1)) as u8
}

fn clustered_4x4_screen() -> &'static [u16] {
    static SCREEN: OnceLock<Vec<u16>> = OnceLock::new();
    SCREEN.get_or_init(|| clustered_dot_matrix(4, 1, 1))
}

fn dither_clustered_4x4(grayscale_data: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let expected = w * h;
    if expected == 0 || grayscale_data.len() < expected {
        return vec![255; expected];
    }
    let screen = clustered_4x4_screen();
    const TILE: usize = 4;
    const TILE_PIXELS: usize = TILE * TILE;
    let mut out = vec![255u8; expected];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let g = grayscale_data[idx];
            if g >= PAPER_WHITE_FLOOR {
                continue;
            }
            let rank = screen[(y & (TILE - 1)) * TILE + (x & (TILE - 1))];
            let thr = threshold_from_cluster_rank(rank, TILE_PIXELS);
            // Screen in linear reflectance so dot coverage tracks perceived tone.
            let gl = crate::color::linearize::SRGB_GRAY_TO_LINEAR_U8[g as usize];
            out[idx] = if gl > thr { 255 } else { 0 };
        }
    }
    out
}

#[inline(always)]
fn process_clustered_dot4_dithering(
    original_rgb: &[u8],
    page_width: u32,
    region_bounds: RegionBounds,
    region_width: u32,
    region_height: u32,
) -> Result<(Vec<u8>, u32, u32)> {
    let grayscale_region = rgb_to_grayscale_simd_direct(
        original_rgb,
        page_width,
        region_bounds,
        region_width,
        region_height,
    );

    let dithered_1bit_data = dither_clustered_4x4(&grayscale_region, region_width, region_height);

    let pixel_count = dithered_1bit_data.len();
    let mut output = Vec::with_capacity(pixel_count * 3);

    dithered_1bit_data
        .par_chunks(512)
        .map(|chunk: &[u8]| {
            let mut local_output = Vec::with_capacity(chunk.len() * 3);
            for &pixel in chunk {
                local_output.extend_from_slice(&[pixel, pixel, pixel]);
            }
            local_output
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|chunk| output.extend(chunk));

    Ok((output, region_width, region_height))
}

#[inline(always)]
pub fn process_image_region(
    original_rgb: &[u8],
    page_width: u32,
    page_height: u32,
    region_bbox: [f32; 4],
    mode: ImageRegionDitherMode,
    text_format: &str,
    use_heavy_binarization: bool,
) -> Result<(Vec<u8>, u32, u32)> {
    let (region_bounds, region_width, region_height) =
        validate_region_bounds(page_width, page_height, region_bbox)?;

    if mode == ImageRegionDitherMode::None {
        return crop_rgb_region_zero_copy(
            original_rgb,
            page_width,
            region_bounds,
            region_width,
            region_height,
        );
    }

    // Luma as RGB triplets: the pipeline reads `chunks(3).map(|px| px[0])`.
    if mode == ImageRegionDitherMode::GrayJp2 {
        let grayscale = rgb_to_grayscale_simd_direct(
            original_rgb,
            page_width,
            region_bounds,
            region_width,
            region_height,
        );
        let mut output = Vec::with_capacity(grayscale.len() * 3);
        for &g in &grayscale {
            output.extend_from_slice(&[g, g, g]);
        }
        return Ok((output, region_width, region_height));
    }

    if use_heavy_binarization {
        if let Ok(processor) = HeavyBinarizationProcessor::new() {
            match processor.process_region(
                original_rgb,
                page_width,
                page_height,
                region_bounds,
                region_width,
                region_height,
            ) {
                Ok(result) => return Ok((result, region_width, region_height)),
                Err(_e) => {
                    #[cfg(feature = "debug-logging")]
                    crate::encoding::streamline::log_debug_message(&format!(
                        "Heavy binarization failed, falling back to standard dithering: {}",
                        _e
                    ));
                }
            }
        }
    }

    #[cfg(feature = "debug-logging")]
    crate::encoding::streamline::log_debug_message(&format!(
        "process_image_region: mode={:?} fmt={} region={}x{} bounds=({},{})→({},{})",
        mode,
        text_format,
        region_width,
        region_height,
        region_bounds.x_start,
        region_bounds.y_start,
        region_bounds.x_end,
        region_bounds.y_end,
    ));

    match mode {
        ImageRegionDitherMode::Halftone => {
            if !matches!(text_format, "jbig2" | "truetyping") {
                return Err(anyhow!(
                    "halftone image regions require --text-format jbig2 or truetyping (got {}). \
                     CCITT4 uses clustered-dot 4×4 with --dither; DjVu uses Stucki with --dither.",
                    text_format
                ));
            }
            #[cfg(feature = "debug-logging")]
            crate::encoding::streamline::log_debug_message(
                "  → dispatching to grayscale crop (halftone → jbig2halftone.rs encodes later)",
            );
            let grayscale = rgb_to_grayscale_simd_direct(
                original_rgb,
                page_width,
                region_bounds,
                region_width,
                region_height,
            );
            let mut output = Vec::with_capacity(grayscale.len() * 3);
            for &g in &grayscale {
                output.extend_from_slice(&[g, g, g]);
            }
            Ok((output, region_width, region_height))
        }
        ImageRegionDitherMode::Ccitt4ClusteredDot4x4 => {
            if text_format != "ccitt4" {
                return Err(anyhow!(
                    "clustered-dot 4×4 requires --text-format ccitt4 (got {}). \
                     JBIG2/DjVu image regions use Stucki with --dither.",
                    text_format
                ));
            }
            #[cfg(feature = "debug-logging")]
            crate::encoding::streamline::log_debug_message(
                "  → dispatching to clustered 4×4 ordered dither (CCITT4)",
            );
            process_clustered_dot4_dithering(
                original_rgb,
                page_width,
                region_bounds,
                region_width,
                region_height,
            )
        }
        ImageRegionDitherMode::Stucki => {
            if text_format == "ccitt4" {
                return Err(anyhow!(
                    "CCITT4 image regions use clustered-dot 4×4 ordered dither only; Stucki does not apply"
                ));
            }
            #[cfg(feature = "debug-logging")]
            crate::encoding::streamline::log_debug_message(
                "  → dispatching to Stucki error diffusion (JBIG2/DjVu)",
            );
            process_stucki_dither_region(
                original_rgb,
                page_width,
                region_bounds,
                region_width,
                region_height,
            )
        }
        ImageRegionDitherMode::None | ImageRegionDitherMode::GrayJp2 => {
            unreachable!("None/GrayJp2 modes return before reaching the dither match")
        }
    }
}

#[inline(always)]
fn process_stucki_dither_region(
    original_rgb: &[u8],
    page_width: u32,
    region_bounds: RegionBounds,
    region_width: u32,
    region_height: u32,
) -> Result<(Vec<u8>, u32, u32)> {
    let grayscale_region = rgb_to_grayscale_simd_direct(
        original_rgb,
        page_width,
        region_bounds,
        region_width,
        region_height,
    );

    let dithered_1bit_data =
        dither_stucki_error_diffusion(&grayscale_region, region_width, region_height);

    let pixel_count = dithered_1bit_data.len();
    let mut output = Vec::with_capacity(pixel_count * 3);

    dithered_1bit_data
        .par_chunks(512)
        .map(|chunk| {
            let mut local_output = Vec::with_capacity(chunk.len() * 3);
            for &pixel in chunk {
                local_output.extend_from_slice(&[pixel, pixel, pixel]);
            }
            local_output
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|chunk| output.extend(chunk));

    Ok((output, region_width, region_height))
}

#[inline(always)]
fn validate_region_bounds(
    page_width: u32,
    page_height: u32,
    bbox: [f32; 4],
) -> Result<(RegionBounds, u32, u32)> {
    let [x1, y1, x2, y2] = bbox;

    #[cfg(feature = "debug-logging")]
    {
        crate::encoding::streamline::log_debug_message(&format!(
            "validate_region_bounds: page={}x{}, input_bbox=[{:.1}, {:.1}, {:.1}, {:.1}]",
            page_width, page_height, x1, y1, x2, y2
        ));
    }

    let x_start = (x1.round() as u32).min(page_width.saturating_sub(1));
    let y_start = (y1.round() as u32).min(page_height.saturating_sub(1));
    let x_end = (x2.round() as u32).min(page_width);
    let y_end = (y2.round() as u32).min(page_height);

    #[cfg(feature = "debug-logging")]
    {
        crate::encoding::streamline::log_debug_message(&format!(
            "validate_region_bounds: clamped to ({},{} to {},{})",
            x_start, y_start, x_end, y_end
        ));
    }

    if x_start >= x_end || y_start >= y_end {
        return Err(anyhow!(
            "Invalid or zero-area bounding box after clamping: {:?}",
            bbox
        ));
    }

    let region_width = x_end - x_start;
    let region_height = y_end - y_start;

    if region_width == 0 || region_height == 0 {
        return Err(anyhow!("Zero-area region after clamping"));
    }
    if region_width > MAX_OVERLAY_SIDE || region_height > MAX_OVERLAY_SIDE {
        return Err(anyhow!(
            "Region exceeds max side limit ({} or {} > {})",
            region_width,
            region_height,
            MAX_OVERLAY_SIDE
        ));
    }
    let pixels = region_width as u64 * region_height as u64;
    if pixels > MAX_OVERLAY_PIXELS {
        return Err(anyhow!(
            "Region too large ({} px > {} px)",
            pixels,
            MAX_OVERLAY_PIXELS
        ));
    }
    let bounds = RegionBounds {
        x_start,
        y_start,
        x_end,
        y_end,
    };

    #[cfg(feature = "debug-logging")]
    {
        crate::encoding::streamline::log_debug_message(&format!(
            "validate_region_bounds: final dimensions {}x{}",
            region_width, region_height
        ));
    }

    Ok((bounds, region_width, region_height))
}

#[inline(always)]
fn crop_rgb_region_zero_copy(
    source_rgb: &[u8],
    source_width: u32,
    bounds: RegionBounds,
    region_width: u32,
    region_height: u32,
) -> Result<(Vec<u8>, u32, u32)> {
    let mut region_pixels = Vec::with_capacity((region_width * region_height * 3) as usize);
    let source_width = source_width as usize;

    // y_end is exclusive; y_end alone fails full-page crops.
    let last_row = (bounds.y_end - 1) as usize;
    let last_row_end = (last_row * source_width + bounds.x_end as usize) * 3;
    if last_row_end > source_rgb.len() {
        return Err(anyhow!(
            "Crop bounds exceed source buffer (end={} > len={})",
            last_row_end,
            source_rgb.len()
        ));
    }

    #[cfg(feature = "debug-logging")]
    {
        let actual_width = bounds.x_end - bounds.x_start;
        let actual_height = bounds.y_end - bounds.y_start;
        crate::encoding::streamline::log_debug_message(&format!(
            "crop_rgb_region_zero_copy: source_width={}, bounds=({},{} to {},{}), region_width={}, region_height={}, actual_width={}, actual_height={}",
            source_width,
            bounds.x_start,
            bounds.y_start,
            bounds.x_end,
            bounds.y_end,
            region_width,
            region_height,
            actual_width,
            actual_height
        ));
        if actual_width != region_width || actual_height != region_height {
            crate::encoding::streamline::log_debug_message(&format!(
                "DIMENSION MISMATCH: actual={}x{}, expected={}x{}",
                actual_width, actual_height, region_width, region_height
            ));
        }
    }

    for y in bounds.y_start..bounds.y_end {
        let row_start = (y as usize * source_width + bounds.x_start as usize) * 3;
        let row_end = (y as usize * source_width + bounds.x_end as usize) * 3;
        region_pixels.extend_from_slice(&source_rgb[row_start..row_end]);
    }

    #[cfg(feature = "debug-logging")]
    {
        let expected_size = (region_width * region_height * 3) as usize;
        let actual_size = region_pixels.len();
        crate::encoding::streamline::log_debug_message(&format!(
            "crop_rgb_region_zero_copy result: expected_size={}, actual_size={}, diff={}",
            expected_size,
            actual_size,
            actual_size as i64 - expected_size as i64
        ));
    }

    Ok((region_pixels, region_width, region_height))
}

#[inline(always)]
fn rgb_to_grayscale_simd(rgb_data: &[u8]) -> Vec<u8> {
    rgb_data
        .par_chunks_exact(3)
        .map(|rgb| {
            let r = rgb[0] as u16;
            let g = rgb[1] as u16;
            let b = rgb[2] as u16;

            ((54 * r + 183 * g + 19 * b) >> 8) as u8
        })
        .collect()
}

#[inline(always)]
pub fn rgb_to_grayscale_u8(rgb_data: &[u8]) -> Vec<u8> {
    rgb_to_grayscale_simd(rgb_data)
}
pub fn histogram_u8(gray: &[u8]) -> [u32; 256] {
    let mut hist = [0u32; 256];
    for &v in gray {
        hist[v as usize] += 1;
    }
    hist
}

pub fn auto_dark_background(gray: &[u8], width: usize, height: usize) -> bool {
    if gray.is_empty() || width == 0 || height == 0 {
        return false;
    }
    let hist = histogram_u8(gray);
    let half = (width * height / 2) as u32;
    let mut cum = 0u32;
    let mut median = 0u8;
    for i in 0..256 {
        cum += hist[i];
        if cum >= half {
            median = i as u8;
            break;
        }
    }
    let bright_mass: u32 = hist[200..].iter().sum();
    median < 64 && bright_mass < (width as u32 * height as u32) / 4
}

pub fn invert_gray_in_place(gray: &mut [u8]) {
    gray.par_iter_mut().for_each(|p| *p = 255 - *p);
}

#[inline(always)]
fn rgb_to_grayscale_simd_direct(
    source_rgb: &[u8],
    source_width: u32,
    bounds: RegionBounds,
    region_width: u32,
    region_height: u32,
) -> Vec<u8> {
    let mut grayscale = Vec::with_capacity((region_width * region_height) as usize);
    let source_width = source_width as usize;

    // y_end is exclusive; y_end alone fails full-page crops.
    let last_row = (bounds.y_end - 1) as usize;
    let last_row_end = (last_row * source_width + bounds.x_end as usize) * 3;
    if last_row_end > source_rgb.len() {
        return Vec::new();
    }

    for y in bounds.y_start..bounds.y_end {
        let row_start = (y as usize * source_width + bounds.x_start as usize) * 3;

        for x in 0..(region_width as usize) {
            let pixel_idx = row_start + x * 3;
            let r = source_rgb[pixel_idx] as u16;
            let g = source_rgb[pixel_idx + 1] as u16;
            let b = source_rgb[pixel_idx + 2] as u16;

            let luminance = ((54 * r + 183 * g + 19 * b) >> 8) as u8;
            grayscale.push(luminance);
        }
    }

    grayscale
}

struct HeavyBinarizationProcessor {
    inner: crate::color::HeavySauvolaProcessor,
}

impl HeavyBinarizationProcessor {
    fn new() -> Result<Self> {
        Ok(Self {
            inner: crate::color::HeavySauvolaProcessor::new()?,
        })
    }

    fn process_region(
        &self,
        rgb_data: &[u8],
        page_width: u32,
        page_height: u32,
        bounds: RegionBounds,
        region_width: u32,
        region_height: u32,
    ) -> Result<Vec<u8>> {
        let img = self.inner.process_rgb_region(
            rgb_data,
            page_width,
            page_height,
            bounds.x_start,
            bounds.y_start,
            region_width,
            region_height,
            &crate::color::BinarizationOptions::default(),
        )?;
        Ok(img.into_raw())
    }
}

#[inline(always)]
pub fn dither_stucki_error_diffusion(grayscale_data: &[u8], width: u32, height: u32) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;

    let expected = width.saturating_mul(height);
    if expected == 0 {
        return Vec::new();
    }

    // Diffuse in linear reflectance (sRGB midtones come out too light); the near-white clamp uses sRGB.
    let mut working_image: Vec<f32> = vec![255.0; expected];
    for (i, &v) in grayscale_data.iter().take(expected).enumerate() {
        working_image[i] = if v >= PAPER_WHITE_FLOOR {
            255.0
        } else {
            crate::color::linearize::SRGB_GRAY_TO_LINEAR_U8[v as usize] as f32
        };
    }
    let mut output = Vec::with_capacity(expected);

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let old_pixel = working_image[idx];

            let new_pixel = if old_pixel >= 127.5 { 255.0 } else { 0.0 };
            output.push(new_pixel as u8);

            let error = old_pixel - new_pixel;

            if x + 1 < width {
                working_image[idx + 1] += error * 8.0 / 42.0;
            }
            if x + 2 < width {
                working_image[idx + 2] += error * 4.0 / 42.0;
            }

            if y + 1 < height {
                let next_row_base = (y + 1) * width;
                diffuse_into_row(
                    &mut working_image,
                    next_row_base,
                    x,
                    width,
                    error,
                    [2.0, 4.0, 8.0, 4.0, 2.0],
                );
            }

            if y + 2 < height {
                let next2_row_base = (y + 2) * width;
                diffuse_into_row(
                    &mut working_image,
                    next2_row_base,
                    x,
                    width,
                    error,
                    [1.0, 2.0, 4.0, 2.0, 1.0],
                );
            }
        }
    }

    output
}

#[inline(always)]
fn diffuse_into_row(
    working_image: &mut [f32],
    row_base: usize,
    x: usize,
    width: usize,
    error: f32,
    weights: [f32; 5],
) {
    if x >= 2 {
        working_image[row_base + x - 2] += error * weights[0] / 42.0;
    }
    if x >= 1 {
        working_image[row_base + x - 1] += error * weights[1] / 42.0;
    }
    working_image[row_base + x] += error * weights[2] / 42.0;
    if x + 1 < width {
        working_image[row_base + x + 1] += error * weights[3] / 42.0;
    }
    if x + 2 < width {
        working_image[row_base + x + 2] += error * weights[4] / 42.0;
    }
}

pub fn create_inversion_mask(mask: &mut [bool], page_width: u32, bbox: [f32; 4]) {
    if mask.is_empty() || page_width == 0 {
        return;
    }

    // Round, never truncate: must match merge_dithered_region, or halos and half-pixel shifts return.
    let (mut x1, mut y1, mut x2, mut y2) = (
        bbox[0].round().max(0.0) as u32,
        bbox[1].round().max(0.0) as u32,
        bbox[2].round().max(0.0) as u32,
        bbox[3].round().max(0.0) as u32,
    );

    if x1 >= x2 || y1 >= y2 {
        return;
    }

    let page_height = mask.len() as u32 / page_width;
    x1 = x1.min(page_width.saturating_sub(1));
    y1 = y1.min(page_height.saturating_sub(1));
    x2 = x2.min(page_width);
    y2 = y2.min(page_height);

    for y in y1..y2 {
        let row_start = (y * page_width + x1) as usize;
        let row_end = (y * page_width + x2) as usize;
        if row_end > mask.len() {
            break;
        }
        mask[row_start..row_end].fill(true);
    }
}

pub fn mask_region(binarized: &mut [u8], page_width: u32, bbox: [f32; 4]) {
    if binarized.is_empty() || page_width == 0 {
        return;
    }

    // Round, never truncate: must match merge_dithered_region, or halos and half-pixel shifts return.
    let (mut x1, mut y1, mut x2, mut y2) = (
        bbox[0].round().max(0.0) as u32,
        bbox[1].round().max(0.0) as u32,
        bbox[2].round().max(0.0) as u32,
        bbox[3].round().max(0.0) as u32,
    );

    if x1 >= x2 || y1 >= y2 {
        return;
    }

    let page_height = binarized.len() as u32 / page_width;
    x1 = x1.min(page_width.saturating_sub(1));
    y1 = y1.min(page_height.saturating_sub(1));
    x2 = x2.min(page_width);
    y2 = y2.min(page_height);

    for y in y1..y2 {
        let row_start = (y * page_width + x1) as usize;
        let row_end = (y * page_width + x2) as usize;
        if row_end > binarized.len() {
            break;
        }
        binarized[row_start..row_end].fill(255);
    }
}

pub fn pack_bits(binarized: &[u8], width: usize, height: usize) -> Vec<u8> {
    let bytes_per_row = (width + 7) / 8;
    let mut packed = vec![0u8; bytes_per_row * height];
    for y in 0..height {
        for x in 0..width {
            let src_idx = y * width + x;
            let dst_byte = y * bytes_per_row + (x / 8);
            let dst_bit = 7 - (x % 8);
            if src_idx < binarized.len() && binarized[src_idx] != 0 {
                packed[dst_byte] |= 1 << dst_bit;
            }
        }
    }
    packed
}

pub fn merge_dithered_region(
    binarized: &mut [u8],
    grayscale_data: &[u8],
    page_width: u32,
    bbox: [f32; 4],
) {
    let page_height = (binarized.len() as u32 / page_width).max(1);
    let [x1, y1, x2, y2] = bbox;
    // Must match validate_region_bounds: round(), never `as u32` truncation (blown-out halos).
    let x_start = (x1.round() as u32).min(page_width.saturating_sub(1));
    let y_start = (y1.round() as u32).min(page_height.saturating_sub(1));
    let x_end = (x2.round() as u32).min(page_width);
    let y_end = (y2.round() as u32).min(page_height);
    if x_start >= x_end || y_start >= y_end {
        return;
    }
    let rw = x_end - x_start;
    let rh = y_end - y_start;
    let expected = (rw * rh) as usize;
    if grayscale_data.len() < expected {
        #[cfg(feature = "debug-logging")]
        crate::encoding::streamline::log_debug_message(&format!(
            "merge_dithered_region: buffer too short (have {}, need {} for {}x{} bbox {:?})",
            grayscale_data.len(),
            expected,
            rw,
            rh,
            bbox
        ));
        return;
    }

    for y in 0..rh {
        let src_row = y as usize * rw as usize;
        for x in 0..rw {
            let src_idx = src_row + x as usize;
            let dst_idx = (y_start as usize + y as usize) * page_width as usize
                + (x_start as usize + x as usize);
            if dst_idx < binarized.len() {
                binarized[dst_idx] = grayscale_data[src_idx];
            }
        }
    }
}

#[cfg(test)]
mod halftone_text_plane_tests {
    use super::{ImageRegionDitherMode, process_image_region};

    #[test]
    fn truetyping_accepts_jbig2_halftone_image_regions() {
        let rgb = [32, 64, 96, 224, 192, 160];
        let (gray_rgb, width, height) = process_image_region(
            &rgb,
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            ImageRegionDitherMode::Halftone,
            "truetyping",
            false,
        )
        .expect("truetyping and halftone image regions are compatible");

        assert_eq!((width, height), (2, 1));
        assert_eq!(gray_rgb.len(), 6);
        assert!(
            gray_rgb
                .chunks_exact(3)
                .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2])
        );
    }

    #[test]
    fn ccitt4_still_rejects_jbig2_halftone_image_regions() {
        let error = process_image_region(
            &[0, 0, 0],
            1,
            1,
            [0.0, 0.0, 1.0, 1.0],
            ImageRegionDitherMode::Halftone,
            "ccitt4",
            false,
        )
        .expect_err("compatibility mode must not acquire a JBIG2 dependency");

        assert!(error.to_string().contains("jbig2 or truetyping"));
    }
}
