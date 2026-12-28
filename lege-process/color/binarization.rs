use crate::color::BinarizationOptions;
use anyhow::{Result, anyhow};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use rayon::slice::ParallelSliceMut;
use std::cell::RefCell;
use std::cmp::{max, min};

thread_local! {
    static HEAVY_SAUVOLA_RGB_ARENA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct Thresholds {
    tilenet: f32,
    sauvola_model: f32,
    adaptive: f32,
}

impl Thresholds {
    fn for_options(opt: &BinarizationOptions, height: usize) -> Self {
        let Some(weight) = opt.text_weight else {
            return Self {
                tilenet: 0.5,
                sauvola_model: 0.5,
                adaptive: 1.0,
            };
        };
        let t = f32::from(weight.min(100)) / 50.0;
        let interpolate = |light: f32, regular: f32, heavy: f32| {
            if t <= 1.0 {
                light + t * (regular - light)
            } else {
                regular + (t - 1.0) * (heavy - regular)
            }
        };
        // TileNet returns a paper probability. The CPU model returns a signed difference.
        let tilenet = interpolate(0.05, 0.10, 0.18);
        let sauvola_model = interpolate(-1.50, -1.15, -0.78);
        // Bound the resolution correction to the measured 900-1600 px range.
        let delta = height.clamp(900, 1600) as f32 - 1200.0;
        let correction = if delta < 0.0 {
            0.03 / 300.0
        } else {
            0.055 / 400.0
        };
        // Model polarity is flipped after inference. Adaptive input is flipped before it.
        Self {
            tilenet: if opt.invert_input {
                1.0 - tilenet
            } else {
                tilenet
            },
            sauvola_model: if opt.invert_input {
                -sauvola_model
            } else {
                sauvola_model
            },
            adaptive: interpolate(0.80, 0.91, 1.00) - delta * correction,
        }
    }
}

fn scaled_otsu(threshold: u8, scale: f32) -> u8 {
    // A threshold of 255 would classify white paper as ink.
    (f32::from(threshold) * scale).round().min(254.0) as u8
}

pub struct HeavySauvolaProcessor {
    cpu: CpuBinarizer,
    student: Option<lege_inference::vision::SauvolaProcessor>,
    max_gpu_tile: std::sync::atomic::AtomicU32,
}

enum CpuBinarizer {
    Adaptive,
    // Global instance normalization: must see the whole region at once; never tile or pad it.
    Sauvola(lege_inference::vision::SauvolaCpuProcessor),
}

// Coarser than the model stride (8) so nearby page sizes share one compiled graph.
const STUDENT_PAD_MULTIPLE: u32 = 64;

// ~1.6 kB of activations per pixel in one buffer; wgpu refuses buffers over 4 GiB. Larger pages tile.
const STUDENT_MAX_PIXELS: usize = 1_600_000;

// Fully convolutional, no global statistics: a tile interior depends only on its halo.
const STUDENT_TILE: u32 = 1024;
const STUDENT_TILE_HALO: u32 = 128;

// Every rung keeps stride = tile - 2 * halo a multiple of STUDENT_PAD_MULTIPLE.
const GPU_TILE_LADDER: [(usize, u32, u32); 3] = [
    (STUDENT_MAX_PIXELS, STUDENT_TILE, STUDENT_TILE_HALO),
    (0, 768, STUDENT_TILE_HALO),
    (0, 512, STUDENT_TILE_HALO),
];

// Tile origins must stay on multiples of 64: off-grid tiles flip stroke edges.
fn tile_spans(n: u32, tile: u32, halo: u32) -> Vec<(u32, u32, std::ops::Range<u32>)> {
    let stride = tile - 2 * halo;
    let mut spans = Vec::new();
    let mut start = 0u32;
    loop {
        let last = start + tile >= n;
        let kept_from = if start == 0 { 0 } else { start + halo };
        let kept_to = if last { n } else { start + tile - halo };
        spans.push((start, tile.min(n - start), kept_from..kept_to));
        if last {
            return spans;
        }
        start += stride;
    }
}

fn binarize_on_gpu_with(
    student: &lege_inference::vision::SauvolaProcessor,
    img: &RgbImage,
    cutoff: f32,
    max_pixels: usize,
    tile: u32,
    halo: u32,
) -> Result<GrayImage> {
    let (width, height) = img.dimensions();
    let padded = |n: u32| n.div_ceil(STUDENT_PAD_MULTIPLE) as usize * STUDENT_PAD_MULTIPLE as usize;
    if padded(width) * padded(height) <= max_pixels {
        return student.binarize_rgb_padded_with_cutoff(img, STUDENT_PAD_MULTIPLE, cutoff);
    }
    let mut mask = GrayImage::new(width, height);
    for (top, tile_h, rows) in tile_spans(height, tile, halo) {
        for (left, tile_w, cols) in tile_spans(width, tile, halo) {
            let view = image::imageops::crop_imm(img, left, top, tile_w, tile_h).to_image();
            let part =
                student.binarize_rgb_padded_with_cutoff(&view, STUDENT_PAD_MULTIPLE, cutoff)?;
            paste_tile_core(&mut mask, &part, (left, top), rows.clone(), cols);
        }
    }
    Ok(mask)
}

fn paste_tile_core(
    mask: &mut GrayImage,
    part: &GrayImage,
    (left, top): (u32, u32),
    rows: std::ops::Range<u32>,
    cols: std::ops::Range<u32>,
) {
    for y in rows {
        let src = (y - top) as usize * part.width() as usize + (cols.start - left) as usize;
        let dst = y as usize * mask.width() as usize + cols.start as usize;
        let len = cols.len();
        mask.as_mut()[dst..dst + len].copy_from_slice(&part.as_raw()[src..src + len]);
    }
}

fn adaptive_mask(img: &RgbImage, opt: &BinarizationOptions, allow_gpu: bool) -> Result<GrayImage> {
    let (width, height) = img.dimensions();
    let (w, h) = (width as usize, height as usize);
    let scale = Thresholds::for_options(opt, h).adaptive;
    let invert = |gray: &mut Vec<u8>| {
        if opt.invert_input {
            gray.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
        }
    };
    let wrap = |bin: Vec<u8>| {
        GrayImage::from_raw(width, height, bin)
            .ok_or_else(|| anyhow!("failed to wrap the adaptive mask"))
    };
    if allow_gpu && !opt.disable_gpu && adaptive_kernels_usable() {
        // Integer Rec. 601 luma, the plane the kernels have always thresholded (not BT.709).
        let mut gray = vec![0u8; w * h];
        gray.par_iter_mut()
            .zip(img.as_raw().par_chunks_exact(3))
            .for_each(|(out, rgb)| {
                *out = ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) >> 8) as u8;
            });
        invert(&mut gray);
        if let Some(bin) = adaptive_on_gpu(&gray, w, h, scale) {
            return wrap(bin);
        }
    }
    let mut gray = linearized_rgb_to_gray(img.as_raw(), w, h);
    invert(&mut gray);
    wrap(improved_binarize(&gray, w, h, scale))
}

fn adaptive_kernels_usable() -> bool {
    !cpu_forced_by_env() && lege_inference::vision::hardware_gpu_available()
}

fn adaptive_on_gpu(gray: &[u8], width: usize, height: usize, scale: f32) -> Option<Vec<u8>> {
    let mut adaptive = compute_adaptive_gpu_constants(gray, width, height);
    adaptive.otsu_threshold = scaled_otsu(adaptive.otsu_threshold, scale);
    let params = lege_inference::binarization::BinarizationParams {
        width: width as u32,
        height: height as u32,
        mode: lege_inference::binarization::BinarizationMode::Adaptive,
        invert_output: false,
        k_factor: DEFAULT_K_FACTOR,
        fixed_threshold: 180,
        adaptive,
        threshold_scale: scale,
        debug_mode: 0,
    };
    lege_inference::binarization::try_binarize_gray_with(gray, &params, |data| {
        data[..width * height].to_vec()
    })
}

pub fn compute_adaptive_gpu_constants(
    gray: &[u8],
    width: usize,
    height: usize,
) -> lege_inference::binarization::AdaptiveBinarizeGpuConstants {
    let n = width * height;
    assert_eq!(gray.len(), n);

    let hist = hist256(gray);
    // 30th percentile of the raw gray histogram, matching improved_binarize.
    let percentile_c = percentile_from_hist(&hist, 0.30, n);

    let bg_window = odd_background_window(height);
    let mut normalized = vec![0u8; n];
    dilate_square_reflect(gray, width, height, bg_window, &mut normalized);
    normalize_by_bg_inplace(gray, percentile_c, &mut normalized);
    // Otsu on the background-normalized image, as the CPU path: raw Otsu locks onto white spikes and blackens the page.
    let otsu_threshold = otsu_threshold_u8(&normalized);

    lege_inference::binarization::AdaptiveBinarizeGpuConstants {
        sauvola_window: sauvola_window_for(height, width) as u32,
        bg_window: bg_window as u32,
        percentile_c,
        otsu_threshold,
    }
}

// Lower keeps more ink in flat regions; 0.05 balances strokes against noise on white and yellowed paper.
const DEFAULT_K_FACTOR: f32 = 0.05;

fn load_cpu_binarizer() -> CpuBinarizer {
    use lege_inference::vision::SauvolaCpuProcessor;
    if let Some(path) = crate::runtime_asset_path_if_exists("sauvola.prepared.onnx")
        .or_else(|| crate::runtime_asset_path_if_exists("sauvola.onnx"))
    {
        match SauvolaCpuProcessor::from_model_path(&path) {
            Ok(model) => return CpuBinarizer::Sauvola(model),
            Err(_e) => {
                #[cfg(feature = "debug-logging")]
                crate::encoding::streamline::log_debug_message(&format!(
                    "Sauvola model override {} failed to load: {_e:#}",
                    path.display()
                ));
            }
        }
    }
    #[cfg(feature = "sauvola-model")]
    if let Ok(model) = SauvolaCpuProcessor::from_model_bytes(crate::EMBEDDED_SAUVOLA_MODEL) {
        return CpuBinarizer::Sauvola(model);
    }
    CpuBinarizer::Adaptive
}

fn cpu_forced_by_env() -> bool {
    std::env::var("LEGE_FORCE_CPU_BINARIZATION").is_ok_and(|v| v != "0")
        || std::env::var("LEGE_BINARIZATION_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("cpu"))
}

fn load_student_binarizer() -> Result<Option<lege_inference::vision::SauvolaProcessor>> {
    if cpu_forced_by_env() {
        return Ok(None);
    }
    let loaded = match crate::runtime_asset_path_if_exists("binarizer-tilenet.onnx") {
        Some(path) => lege_inference::vision::SauvolaProcessor::from_model_path(&path),
        None => lege_inference::vision::SauvolaProcessor::from_model_bytes(
            crate::EMBEDDED_TILENET_BINARIZER,
        ),
    };
    loaded
        .map(Some)
        .map_err(|e| anyhow!("failed to load TileNet: {e:#}"))
}

impl HeavySauvolaProcessor {
    fn init() -> Result<Self> {
        Ok(Self {
            cpu: load_cpu_binarizer(),
            student: load_student_binarizer()?,
            max_gpu_tile: std::sync::atomic::AtomicU32::new(STUDENT_TILE),
        })
    }

    pub fn new() -> Result<Self> {
        Self::init()
    }

    fn uses_tilenet(&self) -> bool {
        self.student.is_some()
    }

    fn binarize_with_ladder(
        &self,
        student: &lege_inference::vision::SauvolaProcessor,
        img: &RgbImage,
        cutoff: f32,
    ) -> Result<GrayImage> {
        use std::sync::atomic::Ordering;
        let hardware = lege_inference::vision::hardware_gpu_available();
        let cap = self.max_gpu_tile.load(Ordering::Relaxed);
        let mut last_error = None;
        for (idx, &(max_pixels, tile, halo)) in GPU_TILE_LADDER.iter().enumerate() {
            if tile > cap {
                continue;
            }
            let max_pixels = if hardware {
                max_pixels
            } else {
                (tile * tile) as usize
            };
            let error = match binarize_on_gpu_with(student, img, cutoff, max_pixels, tile, halo) {
                Ok(mask) => return Ok(mask),
                Err(error) => error,
            };
            if !hardware {
                if !matches!(
                    error.downcast_ref::<lege_inference::vision::CpuError>(),
                    Some(lege_inference::vision::CpuError::Budget { .. })
                ) {
                    return Err(error);
                }
            } else if error.is::<lege_inference::vision::Unavailable>() {
                return Err(error);
            } else if let Some(&(_, next_tile, _)) = GPU_TILE_LADDER.get(idx + 1) {
                self.max_gpu_tile.fetch_min(next_tile, Ordering::Relaxed);
            }
            last_error = Some(error);
        }
        Err(last_error.unwrap_or_else(|| anyhow!("TileNet produced no result")))
    }

    fn cpu_mask(&self, img: &RgbImage, opt: &BinarizationOptions) -> Result<GrayImage> {
        match &self.cpu {
            CpuBinarizer::Sauvola(model) => {
                let mut mask = model.binarize_rgb_with_cutoff(
                    img,
                    Thresholds::for_options(opt, img.height() as usize).sauvola_model,
                )?;
                if opt.invert_input {
                    mask.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
                }
                Ok(mask)
            }
            CpuBinarizer::Adaptive => adaptive_mask(img, opt, false),
        }
    }

    pub fn process_rgb_region(
        &self,
        rgb_data: &[u8],
        page_width: u32,
        _page_height: u32,
        region_x: u32,
        region_y: u32,
        region_w: u32,
        region_h: u32,
        opt: &BinarizationOptions,
    ) -> Result<GrayImage> {
        // The region must lie inside the page: zero fill would feed black pixels to the model.
        if region_w == 0 || region_h == 0 {
            return Err(anyhow!("empty region ({region_w}x{region_h})"));
        }
        let row_bytes = region_w as usize * 3;
        let last_src_row = (region_y + region_h - 1) as usize;
        let last_src_end =
            (last_src_row * page_width as usize + (region_x + region_w) as usize) * 3;
        if last_src_end > rgb_data.len() {
            return Err(anyhow!(
                "region ({region_x},{region_y} {region_w}x{region_h}) exceeds source \
                 buffer (needs {last_src_end} bytes, have {})",
                rgb_data.len()
            ));
        }
        let required = region_h as usize * row_bytes;
        let mut rgb = HEAVY_SAUVOLA_RGB_ARENA.with(|arena| {
            let mut arena = arena.borrow_mut();
            let mut buffer = std::mem::take(&mut *arena);
            buffer.resize(required, 0);
            buffer
        });
        for y in 0..region_h as usize {
            let src_y = region_y as usize + y;
            let src_start = (src_y * page_width as usize + region_x as usize) * 3;
            let dst_start = y * row_bytes;
            rgb[dst_start..dst_start + row_bytes]
                .copy_from_slice(&rgb_data[src_start..src_start + row_bytes]);
        }
        let img = RgbImage::from_raw(region_w, region_h, rgb)
            .ok_or_else(|| anyhow!("failed to create RgbImage from region"))?;

        let model_mask = if opt.adaptive {
            None
        } else {
            self.student
                .as_ref()
                .filter(|_| !opt.disable_gpu)
                .map(|student| {
                    self.binarize_with_ladder(
                        student,
                        &img,
                        Thresholds::for_options(opt, img.height() as usize).tilenet,
                    )
                })
                .transpose()?
        };
        let mask = match model_mask {
            Some(mut mask) => {
                if opt.invert_input {
                    mask.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
                }
                Ok(mask)
            }
            None if opt.adaptive => adaptive_mask(&img, opt, true),
            None => self.cpu_mask(&img, opt),
        };
        let mut recycled = img.into_raw();
        recycled.clear();
        HEAVY_SAUVOLA_RGB_ARENA.with(|arena| {
            *arena.borrow_mut() = recycled;
        });
        mask
    }

    pub fn process_rgb_patch(
        &self,
        rgb_data: &[u8],
        width: u32,
        height: u32,
        opt: &BinarizationOptions,
    ) -> Result<GrayImage> {
        self.process_rgb_region(rgb_data, width, height, 0, 0, width, height, opt)
    }
}

fn heavy_processor() -> Result<&'static HeavySauvolaProcessor> {
    static CACHE: std::sync::OnceLock<Result<HeavySauvolaProcessor, String>> =
        std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| HeavySauvolaProcessor::init().map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow!("{e}"))
}

pub(crate) fn best_provider() -> Result<&'static str> {
    let processor = heavy_processor()?;
    Ok(if processor.uses_tilenet() {
        if lege_inference::vision::hardware_gpu_available() {
            "Best uses TileNet on the GPU."
        } else {
            "Best uses TileNet on the CPU. This can take longer on large pages."
        }
    } else {
        match processor.cpu {
            CpuBinarizer::Adaptive => {
                "Best is using the adaptive CPU fallback. Text weight may differ."
            }
            CpuBinarizer::Sauvola(_) => {
                "Best is using the Sauvola CPU fallback. Text weight may differ."
            }
        }
    })
}

pub(crate) fn uses_tilenet() -> bool {
    heavy_processor().is_ok_and(HeavySauvolaProcessor::uses_tilenet)
}

pub fn binarizes_on_gpu() -> bool {
    uses_tilenet() && lege_inference::vision::hardware_gpu_available()
}

pub fn binarize_image(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Vec<u8> {
    let bin = binarize_image_raw(image, width, height, options);
    pbm::make_pbm_p4(&bin, width, height)
}

pub(crate) fn try_binarize_image_raw(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Result<Vec<u8>> {
    assert_eq!(
        image.len(),
        width * height * 3,
        "Input image size does not match width*height*3"
    );
    if let Some(threshold) = options.blank_threshold {
        let gray = linearized_rgb_to_gray(image, width, height);
        return Ok(threshold_gray(&gray, width, height, threshold, options));
    }
    try_binarize_rgb_model(image, width, height, options)
}

pub(crate) fn try_binarize_gray(
    gray: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Result<Vec<u8>> {
    assert_eq!(
        gray.len(),
        width * height,
        "Input grayscale size does not match width*height"
    );
    if let Some(threshold) = options.blank_threshold {
        return Ok(threshold_gray(gray, width, height, threshold, options));
    }
    let rgb = gray
        .iter()
        .flat_map(|value| [*value, *value, *value])
        .collect::<Vec<_>>();
    try_binarize_rgb_model(&rgb, width, height, options)
}

pub fn binarize_image_raw(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Vec<u8> {
    try_binarize_image_raw(image, width, height, options)
        .unwrap_or_else(|error| legacy_fallback(error, image, width, height, options))
}

pub fn binarize_gray(
    gray: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Vec<u8> {
    try_binarize_gray(gray, width, height, options).unwrap_or_else(|error| {
        let image = gray.iter().flat_map(|&v| [v; 3]).collect::<Vec<_>>();
        legacy_fallback(error, &image, width, height, options)
    })
}

pub(crate) fn try_binarize_image_raw_with<R>(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
    f: impl FnOnce(&[u8]) -> Result<R>,
) -> Result<R> {
    f(&try_binarize_image_raw(image, width, height, options)?)
}

pub fn binarize_image_raw_with<F, R>(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
    f: F,
) -> R
where
    F: FnOnce(&[u8]) -> R,
{
    f(&binarize_image_raw(image, width, height, options))
}

fn try_binarize_rgb_model(
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Result<Vec<u8>> {
    let mut bin = heavy_processor()?
        .process_rgb_patch(image, width as u32, height as u32, options)?
        .into_raw();
    if options.invert {
        bin.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
    }
    Ok(bin)
}

// Only the infallible public pixel helpers retain the legacy fallback.
fn legacy_fallback(
    _error: anyhow::Error,
    image: &[u8],
    width: usize,
    height: usize,
    options: &BinarizationOptions,
) -> Vec<u8> {
    crate::warn_log!("Binarizer failed, using the adaptive CPU algorithm: {_error:#}");
    let mut gray = linearized_rgb_to_gray(image, width, height);
    if options.invert_input {
        gray.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
    }
    let mut bin = improved_binarize(
        &gray,
        width,
        height,
        Thresholds::for_options(options, height).adaptive,
    );
    if options.invert {
        bin.par_iter_mut().for_each(|pixel| *pixel = 255 - *pixel);
    }
    bin
}

fn threshold_gray(
    gray: &[u8],
    width: usize,
    height: usize,
    threshold: u8,
    options: &BinarizationOptions,
) -> Vec<u8> {
    let mut result = vec![0u8; width * height];
    if options.invert_input {
        let inverted: Vec<u8> = gray.par_iter().map(|pixel| 255 - *pixel).collect();
        apply_threshold(&inverted, threshold, &mut result, width, height);
    } else {
        apply_threshold(gray, threshold, &mut result, width, height);
    }
    if options.invert {
        result
            .par_iter_mut()
            .for_each(|pixel| *pixel = 255 - *pixel);
    }
    result
}

fn linearized_rgb_to_gray(image: &[u8], width: usize, height: usize) -> Vec<u8> {
    let linear_rgb = crate::color::linearize::linearize_rgb_bytes_to_f32(image);
    let mut gray = vec![0; width * height];
    crate::color::linearize::linearized_rgb_to_grayscale(&linear_rgb, &mut gray);
    gray
}

fn improved_binarize(gray: &[u8], width: usize, height: usize, scale: f32) -> Vec<u8> {
    let n = width * height;
    assert!(gray.len() == n);

    let win = sauvola_window_for(height, width);

    let mut sauvola_bin = vec![0u8; n];
    sauvola_via_integral(gray, width, height, win, scale, &mut sauvola_bin);

    let s = odd_background_window(height);
    let mut scratch = vec![0u8; n];
    dilate_square_reflect(gray, width, height, s, &mut scratch);

    let hist = hist256(gray);
    let c = percentile_from_hist(&hist, 0.30, n);

    normalize_by_bg_inplace(gray, c, &mut scratch);

    let t_otsu = scaled_otsu(otsu_threshold_u8(&scratch), scale);
    scratch
        .par_iter_mut()
        .for_each(|v| *v = if *v > t_otsu { 255 } else { 0 });

    sauvola_bin
        .par_iter_mut()
        .zip(scratch.par_iter())
        .for_each(|(s, &o)| {
            *s = if *s != 0 && o != 0 { 255 } else { 0 };
        });

    sauvola_bin
}

#[inline]
pub fn sauvola_window_for(h: usize, w: usize) -> usize {
    let mut win = (h.min(w) / 40).max(31).min(101);
    if win % 2 == 0 {
        win += 1;
    }
    win
}

#[inline]
pub fn odd_background_window(height: usize) -> usize {
    let mut s = max(3, min(height / 200, 15));
    if s % 2 == 0 {
        s += 1;
    }
    s
}

fn sauvola_via_integral(
    gray: &[u8],
    width: usize,
    height: usize,
    win: usize,
    scale: f32,
    bin: &mut [u8],
) {
    let r = (win / 2) as isize;
    let pad_w = width + 2 * (r as usize);
    let pad_h = height + 2 * (r as usize);

    let iw = pad_w + 1;
    let mut integ = vec![0u64; iw * (pad_h + 1)];
    let mut integ_sq = vec![0u64; iw * (pad_h + 1)];

    let w_isz = width as isize;
    let h_isz = height as isize;
    integ
        .par_chunks_mut(iw)
        .zip(integ_sq.par_chunks_mut(iw))
        .enumerate()
        .skip(1)
        .for_each(|(y, (integ_row, integ_sq_row))| {
            let src_y = reflect_101((y - 1) as isize - r as isize, h_isz) as usize;
            let row_base = src_y * width;
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            for x in 1..=pad_w {
                let src_x = reflect_101((x - 1) as isize - r as isize, w_isz) as usize;
                let v = gray[row_base + src_x] as u64;
                sum += v;
                sum_sq += v * v;
                integ_row[x] = sum;
                integ_sq_row[x] = sum_sq;
            }
        });

    for x in 1..=pad_w {
        for y in 2..=pad_h {
            let idx = y * iw + x;
            let prev_idx = (y - 1) * iw + x;
            integ[idx] += integ[prev_idx];
            integ_sq[idx] += integ_sq[prev_idx];
        }
    }

    let inv_area = 1.0f64 / (win as f64 * win as f64);
    bin.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y_orig, bin_row)| {
            let gray_row = &gray[y_orig * width..(y_orig + 1) * width];
            for x_orig in 0..width {
                let x_padded_center = x_orig + r as usize;
                let y_padded_center = y_orig + r as usize;
                let x0 = x_padded_center - r as usize;
                let x1 = x_padded_center + r as usize;
                let y0 = y_padded_center - r as usize;
                let y1 = y_padded_center + r as usize;

                let d = integ[(y1 + 1) * iw + (x1 + 1)] as f64;
                let b = integ[(y1 + 1) * iw + x0] as f64;
                let c = integ[y0 * iw + (x1 + 1)] as f64;
                let a = integ[y0 * iw + x0] as f64;
                let sum = d + a - b - c;

                let d_sq = integ_sq[(y1 + 1) * iw + (x1 + 1)] as f64;
                let b_sq = integ_sq[(y1 + 1) * iw + x0] as f64;
                let c_sq = integ_sq[y0 * iw + (x1 + 1)] as f64;
                let a_sq = integ_sq[y0 * iw + x0] as f64;
                let sum_sq = d_sq + a_sq - b_sq - c_sq;

                let mean = sum * inv_area;
                let var = (sum_sq * inv_area) - mean * mean;
                let std = if var > 0.0 { var.sqrt() } else { 0.0 };

                let thr = sauvola_threshold(mean as f32, std as f32, DEFAULT_K_FACTOR) * scale;
                let px = gray_row[x_orig] as f32;
                bin_row[x_orig] = if px > thr { 255 } else { 0 };
            }
        });
}

#[inline]
fn sauvola_threshold(mu: f32, sigma: f32, k: f32) -> f32 {
    mu * (1.0 + k * (sigma / 127.0 - 1.0))
}

fn maxfilter_1d_u8(src: &[u8], k: usize, dst: &mut [u8]) {
    let n = src.len();
    assert!(k >= 1 && k % 2 == 1 && dst.len() == n);
    let r = k / 2;
    let mut g = vec![0u8; n];
    let mut h = vec![0u8; n];

    for i in 0..n {
        g[i] = if i % k == 0 {
            src[i]
        } else {
            g[i - 1].max(src[i])
        }
    }
    for i in (0..n).rev() {
        h[i] = if i + 1 == n || (i + 1) % k == 0 {
            src[i]
        } else {
            h[i + 1].max(src[i])
        }
    }
    for i in 0..n {
        let a = if i >= r { h[i - r] } else { h[0] };
        let b = if i + r < n { g[i + r] } else { g[n - 1] };
        dst[i] = a.max(b);
    }
}

fn dilate_square_reflect(gray: &[u8], w: usize, h: usize, k: usize, out: &mut [u8]) {
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut line = vec![0u8; w + 2 * (k / 2)];
        for x in 0..line.len() {
            let rx = reflect_101(x as isize - (k / 2) as isize, w as isize) as usize;
            line[x] = gray[y * w + rx];
        }
        let mut maxed = vec![0u8; line.len()];
        maxfilter_1d_u8(&line, k, &mut maxed);
        row.copy_from_slice(&maxed[k / 2..k / 2 + w]);
    });
    let r = k / 2;
    (0..w).into_par_iter().for_each(|x| {
        let mut col = vec![0u8; h + 2 * r];
        for py in 0..col.len() {
            let ry = reflect_101(py as isize - r as isize, h as isize) as usize;
            col[py] = tmp[ry * w + x];
        }

        let mut maxed = vec![0u8; col.len()];
        maxfilter_1d_u8(&col, k, &mut maxed);

        for row_idx in 0..h {
            let val = maxed[r + row_idx];
            // SAFETY: Each thread processes a unique column x, so writes to out[row_idx * w + x] are disjoint
            unsafe {
                let ptr = out.as_ptr() as *mut u8;
                *ptr.add(row_idx * w + x) = val;
            }
        }
    });
}

fn hist256(data: &[u8]) -> [u32; 256] {
    let mut h = [0u32; 256];
    data.iter().for_each(|&v| h[v as usize] += 1);
    h
}

fn percentile_from_hist(h: &[u32; 256], p: f32, n: usize) -> u8 {
    let target = (p * (n as f32)).round() as u32;
    let mut acc = 0u32;
    for i in 0..256 {
        acc += h[i];
        if acc >= target {
            return i as u8;
        }
    }
    255
}

fn normalize_by_bg_inplace(gray: &[u8], c: u8, bg_then_out: &mut [u8]) {
    let c = c as f32;
    bg_then_out
        .par_iter_mut()
        .zip(gray.par_iter())
        .for_each(|(slot, &g)| {
            let b = *slot as f32;
            let val = c / (b + 1e-6) * (g as f32);
            *slot = val.clamp(0.0, 255.0) as u8;
        });
}

fn otsu_from_hist(h: &[u32; 256], n: usize) -> u8 {
    let total = n as f64;
    let mut sum_all = 0.0f64;
    for i in 0..256 {
        sum_all += (i as f64) * (h[i] as f64);
    }
    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut max_var = -1.0f64;
    let mut thresh = 0u8;
    for t in 0..256 {
        w_b += h[t] as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * (h[t] as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var_between = w_b * w_f * (m_b - m_f).powi(2);
        if var_between > max_var {
            max_var = var_between;
            thresh = t as u8;
        }
    }
    thresh
}

fn otsu_threshold_u8(data: &[u8]) -> u8 {
    let h = hist256(data);
    otsu_from_hist(&h, data.len())
}

#[inline(always)]
fn reflect_101(idx: isize, len: isize) -> isize {
    if idx < 0 {
        -idx - 1
    } else if idx >= len {
        2 * len - idx - 1
    } else {
        idx
    }
}

pub fn apply_mask_to_binary(binary_data: &mut [u8], mask: &[u8]) {
    assert_eq!(
        binary_data.len(),
        mask.len(),
        "Binary data and mask must have the same dimensions"
    );

    binary_data
        .par_iter_mut()
        .zip(mask.par_iter())
        .for_each(|(pixel, mask_val)| {
            if *mask_val == 255 {
                *pixel = 255;
            }
        });
}

pub(crate) fn apply_threshold(gray: &[u8], thr: u8, bin: &mut [u8], width: usize, height: usize) {
    const PARALLEL_THRESHOLD_PIXELS: usize = 256 * 256;

    if width.saturating_mul(height) < PARALLEL_THRESHOLD_PIXELS || height < 8 {
        for y in 0..height {
            let start = y * width;
            let row = &mut bin[start..start + width];
            let gray_row = &gray[start..start + width];
            threshold_row(gray_row, thr, row, width);
        }
        return;
    }

    bin.par_chunks_mut(width)
        .zip(gray.par_chunks(width))
        .for_each(|(row, gray_row)| threshold_row(gray_row, thr, row, width));
}

#[inline]
fn threshold_row(gray_row: &[u8], thr: u8, row: &mut [u8], width: usize) {
    for i in 0..width {
        row[i] = if gray_row[i] > thr { 255 } else { 0 };
    }
}

pub mod pbm {
    use rayon::iter::{IndexedParallelIterator, ParallelIterator};
    use rayon::prelude::ParallelSliceMut;

    pub fn make_pbm_p4(bin: &[u8], width: usize, height: usize) -> Vec<u8> {
        let header = format!("P4\n{} {}\n", width, height);
        let row_bytes = (width + 7) >> 3;
        let mut out = vec![0u8; header.len() + row_bytes * height];
        out[0..header.len()].copy_from_slice(header.as_bytes());

        out[header.len()..]
            .par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(y, dst)| {
                let src = &bin[y * width..y * width + width];
                for x in 0..width {
                    if src[x] == 0 {
                        dst[x >> 3] |= 0x80 >> (x & 7);
                    }
                }
            });
        out
    }

    #[cfg(test)]
    pub(crate) fn pack_1bit_data(bin: &[u8], width: usize, height: usize) -> Vec<u8> {
        let row_bytes = (width + 7) >> 3;
        let mut out = vec![0u8; row_bytes * height];

        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(y, dst)| {
                let src = &bin[y * width..y * width + width];
                for x in 0..width {
                    if src[x] == 0 {
                        dst[x >> 3] |= 0x80 >> (x & 7);
                    }
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_threshold, binarize_gray, binarize_image_raw, improved_binarize};
    use crate::color::BinarizationOptions;

    #[cfg(feature = "sauvola-model")]
    #[test]
    fn embedded_sauvola_model_loads_from_bytes() {
        lege_inference::vision::SauvolaCpuProcessor::from_model_bytes(
            crate::EMBEDDED_SAUVOLA_MODEL,
        )
        .expect("embedded Sauvola model should parse and pass compatibility checks");
    }

    #[test]
    fn embedded_tilenet_binarizer_loads_from_bytes() {
        lege_inference::vision::SauvolaProcessor::from_model_bytes(
            crate::EMBEDDED_TILENET_BINARIZER,
        )
        .expect("embedded tileable binarizer should parse and pass compatibility checks");
    }

    #[test]
    fn tilenet_binarizer_keeps_odd_page_size_and_polarity() {
        if std::env::var("LEGE_RUN_GPU_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let student = lege_inference::vision::SauvolaProcessor::from_model_bytes(
            crate::EMBEDDED_TILENET_BINARIZER,
        )
        .expect("embedded tileable binarizer loads");
        let (w, h) = (203u32, 141u32);
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            let ink = (60..140).contains(&x) && (50..90).contains(&y) && (x / 6 + y / 6) % 2 == 0;
            if ink {
                image::Rgb([20, 20, 20])
            } else {
                image::Rgb([225, 215, 190])
            }
        });
        let mask = student
            .binarize_rgb_padded(&img, 64)
            .expect("student runs on wgpu");
        assert_eq!(mask.dimensions(), (w, h));
        assert!(mask.iter().all(|&v| v == 0 || v == 255));
        assert_eq!(
            mask.get_pixel(5, 5).0[0],
            255,
            "paper corner must stay paper"
        );
        let ink = mask.iter().filter(|&&v| v == 0).count();
        assert!(
            ink > 200,
            "the dark checker block must produce ink, got {ink} pixels"
        );
    }

    #[test]
    fn apply_threshold_sets_expected_binary_values() {
        let gray = vec![0u8, 100, 200, 255, 50, 150, 151, 149];
        let mut bin = vec![0u8; gray.len()];

        apply_threshold(&gray, 150, &mut bin, 4, 2);

        assert_eq!(bin, vec![0, 0, 255, 255, 0, 0, 255, 0,]);
    }

    #[test]
    fn pbm_pack_handles_odd_width_msb_first() {
        let bin = vec![0u8, 255, 0, 255, 0, 255, 0, 255, 0, 255];
        let packed = super::pbm::pack_1bit_data(&bin, 5, 2);
        assert_eq!(packed, vec![0b1010_1000, 0b0101_0000]);
    }

    fn text_like_page(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .flat_map(|index| {
                let (x, y) = (index % width, index / width);
                let ink = (20..width - 20).contains(&x) && y % 12 < 3 && (x / 5) % 2 == 0;
                if ink { [25u8, 25, 25] } else { [228, 220, 200] }
            })
            .collect()
    }

    #[test]
    fn cpu_fallback_binarizes_text_and_honors_inversion() {
        let (width, height) = (160usize, 120usize);
        let rgb = text_like_page(width, height);
        let options = BinarizationOptions {
            disable_gpu: true,
            ..BinarizationOptions::default()
        };
        let bin = binarize_image_raw(&rgb, width, height, &options);
        assert_eq!(bin.len(), width * height);
        assert!(bin.iter().all(|&v| v == 0 || v == 255));
        assert_eq!(bin[0], 255, "paper stays paper");
        assert_eq!(bin[width + 20], 0, "ink stays ink");

        let inverted = BinarizationOptions {
            invert: true,
            ..options.clone()
        };
        let flipped = binarize_image_raw(&rgb, width, height, &inverted);
        assert!(bin.iter().zip(&flipped).all(|(a, b)| *a == 255 - *b));
    }

    #[test]
    fn text_weight_calibration_and_inverted_polarity() {
        let options = BinarizationOptions::default();
        let legacy = super::Thresholds::for_options(&options, 1600);
        assert_eq!(
            (legacy.tilenet, legacy.sauvola_model, legacy.adaptive),
            (0.5, 0.5, 1.0)
        );
        for invert_input in [false, true] {
            let mut prev = None::<super::Thresholds>;
            for weight in 0..=100 {
                let current = super::Thresholds::for_options(
                    &BinarizationOptions {
                        text_weight: Some(weight),
                        invert_input,
                        ..Default::default()
                    },
                    1200,
                );
                if let Some(last) = prev {
                    assert_eq!(current.tilenet < last.tilenet, invert_input);
                    assert_eq!(current.sauvola_model < last.sauvola_model, invert_input);
                    assert!(current.adaptive > last.adaptive);
                }
                if weight == 50 {
                    assert!((current.tilenet - if invert_input { 0.9 } else { 0.1 }).abs() < 1e-6);
                    assert!((current.adaptive - 0.91).abs() < 1e-6);
                }
                prev = Some(current);
            }
        }
    }

    #[test]
    fn text_weight_resolution_correction_is_bounded() {
        let opt = BinarizationOptions {
            text_weight: Some(50),
            ..Default::default()
        };
        for (h, expected) in [
            (400, 0.94),
            (900, 0.94),
            (1200, 0.91),
            (1600, 0.855),
            (3000, 0.855),
        ] {
            let thresholds = super::Thresholds::for_options(&opt, h);
            assert!((thresholds.adaptive - expected).abs() < 1e-6);
        }
        assert_eq!(super::scaled_otsu(253, 1.03), 254);
    }

    #[test]
    fn text_weight_adaptive_fallback_preserves_polarity_and_blank_override() {
        let (w, h) = (119, 80);
        let gray: Vec<u8> = (0..w * h).map(|i| ((i % w) * 2) as u8).collect();
        let rgb: Vec<u8> = gray.iter().flat_map(|&v| [v; 3]).collect();
        let processor = super::HeavySauvolaProcessor {
            cpu: super::CpuBinarizer::Adaptive,
            student: None,
            max_gpu_tile: std::sync::atomic::AtomicU32::new(512),
        };
        for invert_input in [false, true] {
            let mut previous = vec![255; w * h];
            for weight in [0, 50, 100] {
                let mut opt = BinarizationOptions {
                    text_weight: Some(weight),
                    disable_gpu: true,
                    adaptive: true,
                    invert_input,
                    ..Default::default()
                };
                let mask = binarize_image_raw(&rgb, w, h, &opt);
                assert!(mask.iter().zip(&previous).all(|(a, b)| a <= b));
                assert_ne!(mask, previous);
                previous = mask;
                opt.adaptive = false;
                let fallback = processor
                    .process_rgb_patch(&rgb, w as u32, h as u32, &opt)
                    .unwrap();
                assert_eq!(fallback.as_raw(), &previous);
                opt.blank_threshold = Some(127);
                let blank = binarize_gray(&gray, w, h, &opt);
                opt.text_weight = None;
                assert_eq!(blank, binarize_gray(&gray, w, h, &opt));
            }
        }
    }

    #[test]
    fn fast_on_the_cpu_is_the_adaptive_fallback() {
        let (width, height) = (160usize, 120usize);
        let rgb = text_like_page(width, height);
        let fast = BinarizationOptions {
            adaptive: true,
            disable_gpu: true,
            ..BinarizationOptions::default()
        };
        let fallback = BinarizationOptions {
            disable_gpu: true,
            ..BinarizationOptions::default()
        };
        assert_eq!(
            binarize_image_raw(&rgb, width, height, &fast),
            binarize_image_raw(&rgb, width, height, &fallback)
        );
    }

    #[test]
    fn fast_runs_on_the_gpu_kernels() {
        if std::env::var("LEGE_RUN_GPU_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let (width, height) = (640usize, 480usize);
        let rgb = text_like_page(width, height);
        let gray: Vec<u8> = rgb
            .chunks_exact(3)
            .map(|p| ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8)
            .collect();
        for scale in [0.745, 0.91, 1.0, 1.03] {
            let gpu = super::adaptive_on_gpu(&gray, width, height, scale).expect("the kernels run");
            assert_eq!(gpu.len(), width * height);
            assert!(gpu.iter().all(|&v| v == 0 || v == 255));
            assert_eq!(gpu[0], 255, "paper stays paper");
            let cpu = improved_binarize(&gray, width, height, scale);
            let differing = gpu.iter().zip(&cpu).filter(|(a, b)| a != b).count();
            assert!(
                differing * 100 <= width * height,
                "{differing} pixels differ between the kernels and the CPU algorithm"
            );
        }
    }

    #[test]
    fn blank_threshold_turns_a_noisy_blank_page_white() {
        let (width, height) = (64usize, 48usize);
        let gray: Vec<u8> = (0..width * height)
            .map(|i| 215 + ((i * 7) % 20) as u8)
            .collect();
        let options = BinarizationOptions {
            blank_threshold: Some(180),
            ..BinarizationOptions::default()
        };
        assert!(
            binarize_gray(&gray, width, height, &options)
                .iter()
                .all(|&v| v == 255)
        );
    }

    #[test]
    fn tile_spans_cover_an_axis_once_with_equal_tiles() {
        for (n, tile, halo) in [
            (900u32, 1024u32, 128u32),
            (1024, 1024, 128),
            (1025, 1024, 128),
            (3000, 1024, 128),
            (4500, 1024, 128),
            (700, 256, 32),
        ] {
            let spans = super::tile_spans(n, tile, halo);
            let mut next = 0;
            for (index, (start, length, kept)) in spans.iter().enumerate() {
                assert_eq!(start % 64, 0, "tiles start on the model's grid ({n})");
                assert_eq!(kept.start, next, "kept ranges abut ({n})");
                assert!(kept.end > kept.start && *length <= tile);
                assert!(*start <= kept.start && kept.end <= start + length);
                if index > 0 {
                    assert!(kept.start >= start + halo, "{n}: left halo");
                }
                if index + 1 < spans.len() {
                    assert!(kept.end + halo <= start + length, "{n}: right halo");
                }
                next = kept.end;
            }
            assert_eq!(next, n);
        }
    }

    #[test]
    fn tiles_reproduce_the_whole_page_mask() {
        if std::env::var("LEGE_RUN_GPU_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let student = lege_inference::vision::SauvolaProcessor::from_model_bytes(
            crate::EMBEDDED_TILENET_BINARIZER,
        )
        .expect("embedded binarizer loads");
        let (width, height) = (1100usize, 900usize);
        let rgb: Vec<u8> = (0..width * height)
            .flat_map(|index| {
                let (x, y) = (index % width, index / width);
                let paper = 200 + ((x / 40 + y / 60) % 30) as u8
                    - if (400..520).contains(&y) { 60 } else { 0 };
                let ink = y % 14 < 4 && (x / 7) % 3 != 0 && (30..width - 30).contains(&x);
                if ink {
                    [30u8, 28, 26]
                } else {
                    [paper, paper - 6, paper - 20]
                }
            })
            .collect();
        let img = image::RgbImage::from_raw(width as u32, height as u32, rgb).unwrap();
        for cutoff in [0.5, 0.1] {
            let whole =
                super::binarize_on_gpu_with(&student, &img, cutoff, usize::MAX, 1024, 128).unwrap();
            let tiled = super::binarize_on_gpu_with(&student, &img, cutoff, 0, 512, 128).unwrap();
            let differing = whole
                .iter()
                .zip(tiled.iter())
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "TILE PARITY: {differing} of {} pixels differ",
                width * height
            );
            assert_eq!(
                differing, 0,
                "pixels differ between the tiled and the whole-page mask"
            );
        }
    }

    #[test]
    fn model_binarizes_text_on_the_gpu() {
        if std::env::var("LEGE_RUN_GPU_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        assert!(super::binarizes_on_gpu(), "a hardware GPU is expected here");
        let (width, height) = (203usize, 141usize);
        let rgb = text_like_page(width, height);
        let bin = binarize_image_raw(&rgb, width, height, &BinarizationOptions::default());
        assert_eq!(bin.len(), width * height);
        assert!(bin.iter().all(|&v| v == 0 || v == 255));
        assert_eq!(bin[0], 255, "paper stays paper");
        assert!(bin.iter().filter(|&&v| v == 0).count() > 200);
    }
}
