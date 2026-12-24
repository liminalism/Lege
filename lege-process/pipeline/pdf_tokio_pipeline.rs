use crate::encoding::glyphfont::GlyphFontSession;
use crate::margin::DocumentMarginAnalysis;
use crate::pagerender::NativeTextWord;
use crate::pipeline::config::{
    ImageRegionDitherMode, InferenceResult, PipelineConfig, RenderedPageData,
};
use crate::pipeline::helper_functions::{
    build_hocr_from_positioned_words, image_detection_overlaps_substantive_text,
    init_encode_semaphore, merge_overlapping_image_detections, rounded_clamped_bbox,
    should_keep_image_overlay, should_preserve_cover_page, spawn_pdf_writer_actor_cancellable,
};
use crate::pipeline::margin_pipeline::{
    CachedDetections, adjust_page_with_margin_analysis, cached_inference_result,
    perform_document_margin_analysis,
};
use crate::pipeline::page_analysis::{
    compute_pixel_bounds_for_margin, is_visually_blank_page, should_force_blank_page_threshold,
};
use crate::pipeline::policies::{
    LayoutRegions, MarginCorrection, MarginStandardizeAndCenter, NoLayoutFullPage, RegionPolicy,
};
use crate::pipeline::runtime_limits::PipelineRuntimeLimits;
use crate::pipeline::source::{PageSource, PdfPageSource};
use crate::progress::ProgressTracker;
use crate::{info_log, success_log, warn_log};

use crate::color::BinarizationOptions;
use crate::encoding::Jbig2Mode;
use anyhow::{Result, anyhow};
use futures_util::future::BoxFuture;
use image::RgbImage;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::Semaphore;

#[derive(Clone)]
pub struct PdfInferenceData {
    pub rendered: RenderedPageData,
    pub inference_result: InferenceResult,
}

// Deliberately no per-page binarized buffer: the writer never reads it and carrying it was a major OOM source on large OCR jobs.
#[derive(Clone)]
pub struct ProcessedPage {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub elements: Vec<crate::accumulator::ContentElement>,
    pub hocr_text: Option<String>,
    pub toc: crate::toc::PageTocData,
    pub quarter_turns: u8,
}

pub(crate) fn build_inference_future(
    inference_handle: Option<Arc<crate::pipeline::inference::InferenceHandle>>,
    rendered: RenderedPageData,
    detection_cache: Arc<Vec<CachedDetections>>,
    analysis_width: u32,
) -> BoxFuture<'static, Result<PdfInferenceData>> {
    let page_index = rendered.index;

    if analysis_width > 0
        && let Some(inference_result) =
            cached_inference_result(&rendered, detection_cache.as_slice())
    {
        return Box::pin(async move {
            Ok(PdfInferenceData {
                rendered,
                inference_result,
            })
        });
    }

    if !rendered.layout_detection_enabled {
        return Box::pin(async move {
            let inference_result = InferenceResult {
                index: page_index,
                high_res_image: rendered.high_res_image.clone(),
                inference_image: rendered.inference_image.clone(),
                detections: Vec::new(),
                text_layer: None,
                detections_are_page_space: true,
                original_width_pts: rendered.original_width_pts,
                original_height_pts: rendered.original_height_pts,
                has_no_detections: true,
            };

            Ok(PdfInferenceData {
                rendered,
                inference_result,
            })
        });
    }

    match inference_handle {
        Some(handle) => Box::pin(async move {
            let detections = handle
                .detect(page_index, rendered.inference_image.clone())
                .await
                .unwrap_or_else(|e| {
                    warn_log!("Page {}: inference failed: {}", page_index, e);
                    Vec::new()
                });

            let inference_result = InferenceResult {
                index: page_index,
                high_res_image: rendered.high_res_image.clone(),
                inference_image: rendered.inference_image.clone(),
                detections: detections.clone(),
                text_layer: None,
                detections_are_page_space: false,
                original_width_pts: rendered.original_width_pts,
                original_height_pts: rendered.original_height_pts,
                has_no_detections: detections.is_empty(),
            };

            Ok(PdfInferenceData {
                rendered,
                inference_result,
            })
        }) as BoxFuture<'static, Result<PdfInferenceData>>,
        None => Box::pin(async move {
            let inference_result = InferenceResult {
                index: page_index,
                high_res_image: rendered.high_res_image.clone(),
                inference_image: rendered.inference_image.clone(),
                detections: Vec::new(),
                text_layer: None,
                detections_are_page_space: true,
                original_width_pts: rendered.original_width_pts,
                original_height_pts: rendered.original_height_pts,
                has_no_detections: true,
            };

            Ok(PdfInferenceData {
                rendered,
                inference_result,
            })
        }),
    }
}

async fn process_single_page(
    config: Arc<PipelineConfig>,
    document_session: Option<Arc<exprim::RenderSession>>,
    inference_data: PdfInferenceData,
    page_index_offset: usize,
    margin_analysis: Option<Arc<DocumentMarginAnalysis>>,
    cancellation: exprim::CancellationToken,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<ProcessedPage> {
    checkpoint(&cancellation, "before page processing")?;
    let page_index = inference_data.inference_result.index;
    let local_index = page_index.saturating_sub(page_index_offset);
    let glyph_session =
        glyph_session.filter(|_| !page_ink_is_bilevel(document_session.as_ref(), page_index));

    let config_clone = config.clone();
    let input = PageProcessingInput {
        rendered: inference_data.rendered,
        inference_result: inference_data.inference_result,
        page_index,
        config: config_clone,
        margin_analysis,
        cancellation: cancellation.clone(),
    };

    let cpu_result = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Processing,
        move || process_page_cpu_work(input),
    )
    .await
    .map_err(|e| anyhow!("CPU task panicked: {}", e))??;
    checkpoint(&cancellation, "after page processing")?;

    let PageProcessingOutput {
        adjusted_image,
        adjusted_detections,
        ocr_image,
        base,
        width,
        height,
        region_processing_results,
        native_text_transform,
    } = cpu_result;
    let binarized = base.ocr_pixels();
    let mut elements: Vec<crate::accumulator::ContentElement> = Vec::new();
    let has_cover_layer = matches!(base, PreparedBase::Cover { .. });

    for region_result in region_processing_results
        .into_iter()
        .filter(|_| !has_cover_layer)
    {
        if let Some((encoded_data, format)) = region_result.encoded_data {
            crate::bbox_trace!(
                "PAGE {} PDF queue overlay tl=({},{}) wh=({}x{}) fmt={} bytes={} dither_path={}",
                page_index,
                region_result.region_x,
                region_result.region_y,
                region_result.region_w,
                region_result.region_h,
                format,
                encoded_data.len(),
                region_result.should_dither
            );
            let content = if let Some(global_data) = region_result.encoded_global_data {
                crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                    page_data: Arc::from(encoded_data),
                    global_data: Arc::from(global_data),
                    pixel_width: region_result.region_w,
                    pixel_height: region_result.region_h,
                }
            } else {
                crate::accumulator::ContentType::EncodedImage {
                    data: Arc::from(encoded_data),
                    pixel_width: region_result.encoded_w,
                    pixel_height: region_result.encoded_h,
                    format,
                }
            };

            elements.push(crate::accumulator::ContentElement {
                x: region_result.region_x as f32,
                y: region_result.region_y as f32,
                width: region_result.region_w as f32,
                height: region_result.region_h as f32,
                content,
            });
        }
    }

    checkpoint(&cancellation, "before OCR/text extraction")?;
    let page_frame = page_frame_for_ocr(&config, binarized, width, height);
    let quarter_turns = page_frame.map_or(0, |frame| frame.turns);
    let hocr_text = if config.enable_ocr() && config.slow_ocr_enabled() {
        let (ocr_src, ocr_binary): (&RgbImage, &[u8]) = match ocr_image.as_ref() {
            Some(hi) => (hi, &[]),
            None => (&adjusted_image, binarized),
        };
        crate::ocr::slow::perform_slow_ocr(
            ocr_src,
            ocr_binary,
            &adjusted_detections,
            width as u32,
            height as u32,
            &config,
            page_index,
            page_frame,
        )
        .await?
    } else if config.enable_ocr() {
        perform_ocr(
            binarized,
            Some(&adjusted_image),
            base.cleaned_gray(),
            width,
            height,
            &adjusted_detections,
            &config,
            page_index,
            page_frame,
        )
        .await?
    } else {
        extract_pdf_text(
            document_session.as_ref(),
            page_index,
            adjusted_image.width(),
            adjusted_image.height(),
            &native_text_transform,
        )
        .await?
    };
    checkpoint(&cancellation, "after OCR/text extraction")?;

    let toc = if config.enable_auto_toc() {
        crate::toc::capture_page(
            &adjusted_detections,
            hocr_text.as_deref(),
            local_index,
            width as u32,
            height as u32,
        )
    } else {
        crate::toc::PageTocData::default()
    };

    let adjusted_image = Arc::new(adjusted_image);
    checkpoint(&cancellation, "before page encoding")?;

    let (base_layer, ink_layer) = match base {
        PreparedBase::Cover {
            encoded: (data, format, pixel_width, pixel_height),
            ..
        } => {
            crate::bbox_trace!(
                "PAGE {} PDF queue cover fullpage fmt={} bytes={}",
                page_index,
                format,
                data.len()
            );
            (
                crate::accumulator::ContentType::EncodedImage {
                    data: Arc::from(data),
                    pixel_width,
                    pixel_height,
                    format,
                },
                None,
            )
        }
        PreparedBase::GrayMrc { gray, ink } => {
            let (background, ink) =
                encode_mrc_base_layer(gray, ink, width, height, &config, page_index, glyph_session)
                    .await
                    .map_err(|error| {
                        anyhow!("MRC base layer failed on page {page_index}: {error}")
                    })?;
            (background, Some(ink))
        }
        PreparedBase::PreservedMrc { rgb, ink } => {
            let (background, ink) = encode_preserved_rgb_base_layer(
                rgb,
                ink,
                width,
                height,
                &config,
                page_index,
                glyph_session,
            )
            .await
            .map_err(|error| anyhow!("MRC base layer failed on page {page_index}: {error}"))?;
            (background, Some(ink))
        }
        PreparedBase::Jpeg { .. } => (
            encode_base_layer_for_jpeg_mode(adjusted_image, &config, page_index).await?,
            None,
        ),
        PreparedBase::Deferred { options } => (
            encode_base_layer_fused(
                adjusted_image,
                options,
                width,
                height,
                &config,
                page_index,
                glyph_session,
            )
            .await?,
            None,
        ),
        PreparedBase::Bilevel(ink) => (
            encode_base_layer(ink, width, height, &config, page_index, glyph_session).await?,
            None,
        ),
    };

    elements.insert(
        0,
        crate::accumulator::ContentElement {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            content: base_layer,
        },
    );

    if let Some(ink) = ink_layer {
        elements.push(crate::accumulator::ContentElement {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            content: ink,
        });
    }

    Ok(ProcessedPage {
        index: local_index,
        width: width as u32,
        height: height as u32,
        elements,
        hocr_text,
        toc,
        quarter_turns,
    })
}

struct PageProcessingInput {
    rendered: RenderedPageData,
    inference_result: InferenceResult,
    page_index: usize,
    config: Arc<PipelineConfig>,
    margin_analysis: Option<Arc<DocumentMarginAnalysis>>,
    cancellation: exprim::CancellationToken,
}

struct RegionProcessingResult {
    region_x: u32,
    region_y: u32,
    region_w: u32,
    region_h: u32,
    encoded_w: u32,
    encoded_h: u32,
    should_dither: bool,
    encoded_data: Option<(Vec<u8>, String)>,
    encoded_global_data: Option<Vec<u8>>,
}

struct PageProcessingOutput {
    adjusted_image: RgbImage,
    adjusted_detections: Vec<crate::engine::Detection>,
    ocr_image: Option<RgbImage>,
    base: PreparedBase,
    width: usize,
    height: usize,
    region_processing_results: Vec<RegionProcessingResult>,
    native_text_transform: NativeTextTransform,
}

enum PreparedBase {
    Cover {
        encoded: (Vec<u8>, String, u32, u32),
        ocr: Vec<u8>,
    },
    GrayMrc {
        gray: Vec<u8>,
        ink: Vec<u8>,
    },
    PreservedMrc {
        rgb: Vec<u8>,
        ink: Vec<u8>,
    },
    Deferred {
        options: BinarizationOptions,
    },
    Jpeg {
        ocr: Vec<u8>,
    },
    Bilevel(Vec<u8>),
}

impl PreparedBase {
    fn select(
        binarized: Vec<u8>,
        cover: Option<(Vec<u8>, String, u32, u32)>,
        cleaned_gray: Option<Vec<u8>>,
        preserved_rgb: Option<Vec<u8>>,
        deferred: Option<BinarizationOptions>,
        jpeg_base: bool,
    ) -> Self {
        if let Some(encoded) = cover {
            return Self::Cover {
                encoded,
                ocr: binarized,
            };
        }
        if let Some(gray) = cleaned_gray {
            return Self::GrayMrc {
                gray,
                ink: binarized,
            };
        }
        if let Some(rgb) = preserved_rgb {
            return Self::PreservedMrc {
                rgb,
                ink: binarized,
            };
        }
        if let Some(options) = deferred {
            return Self::Deferred { options };
        }
        if jpeg_base {
            return Self::Jpeg { ocr: binarized };
        }
        Self::Bilevel(binarized)
    }

    fn ocr_pixels(&self) -> &[u8] {
        match self {
            Self::Cover { ocr, .. } | Self::Jpeg { ocr } => ocr,
            Self::GrayMrc { ink, .. } | Self::PreservedMrc { ink, .. } | Self::Bilevel(ink) => ink,
            Self::Deferred { .. } => &[],
        }
    }
    fn cleaned_gray(&self) -> Option<&[u8]> {
        match self {
            Self::GrayMrc { gray, .. } => Some(gray),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct NativeTextTransform {
    source_width: u32,
    source_height: u32,
    correction: MarginCorrection,
}

impl NativeTextTransform {
    fn apply(&self, bbox: [f32; 4], output_width: u32, output_height: u32) -> Option<[f32; 4]> {
        let mut mapped =
            crate::pipeline::policies::apply_page_adjustments(bbox, Some(&self.correction));
        let max_x = output_width as f32;
        let max_y = output_height as f32;
        mapped[0] = mapped[0].clamp(0.0, max_x);
        mapped[1] = mapped[1].clamp(0.0, max_y);
        mapped[2] = mapped[2].clamp(0.0, max_x);
        mapped[3] = mapped[3].clamp(0.0, max_y);
        if mapped[2] > mapped[0] && mapped[3] > mapped[1] {
            Some(mapped)
        } else {
            None
        }
    }

    fn compose_scale(&mut self, sx: f32, sy: f32) {
        self.correction.scale_x *= sx;
        self.correction.scale_y *= sy;
        self.correction.offset_x *= sx;
        self.correction.offset_y *= sy;
    }
}

fn identity_margin_correction() -> MarginCorrection {
    MarginCorrection::new(0.0, 0.0, 1.0, 1.0)
}

fn paint_image_regions_white(
    rgb: &mut [u8],
    w: u32,
    h: u32,
    detections: &[crate::engine::Detection],
    classifier: &crate::types::LabelClassifier,
    skip_full_page_pictures: bool,
    pad: i32,
) {
    let width = w as usize;
    for det in detections {
        if !classifier.is_image_label(det) {
            continue;
        }
        if skip_full_page_pictures && bbox_is_effectively_full_page(det.bbox, w, h, 0.90) {
            continue;
        }
        let (ix1, iy1, ix2, iy2) = rounded_clamped_bbox(det.bbox, w, h);
        let grow =
            |v: u32, by: i32, limit: u32| (v as i64 + by as i64).clamp(0, limit as i64) as u32;
        let mx1 = grow(ix1, -pad, w);
        let my1 = grow(iy1, -pad, h);
        let mx2 = grow(ix2, pad, w);
        let my2 = grow(iy2, pad, h);
        for y in my1..my2 {
            let row_start = (y as usize * width + mx1 as usize) * 3;
            let row_end = (y as usize * width + mx2 as usize) * 3;
            if mx1 < mx2 && row_end <= rgb.len() {
                rgb[row_start..row_end].fill(255);
            }
        }
    }
}

fn bbox_is_effectively_full_page(
    bbox: [f32; 4],
    page_w: u32,
    page_h: u32,
    min_fraction: f32,
) -> bool {
    if page_w == 0 || page_h == 0 {
        return false;
    }
    let (x1, y1, x2, y2) = rounded_clamped_bbox(bbox, page_w, page_h);
    let area = (x2.saturating_sub(x1) as f32) * (y2.saturating_sub(y1) as f32);
    let page_area = (page_w as f32) * (page_h as f32);
    page_area > 0.0 && area / page_area >= min_fraction
}

fn normalize_crop_binarization_input(image: &RgbImage) -> RgbImage {
    let raw = image.as_raw();
    let pixel_count = (image.width() as usize).saturating_mul(image.height() as usize);
    if pixel_count == 0 || raw.len() < pixel_count.saturating_mul(3) {
        return image.clone();
    }

    let mut luma = Vec::with_capacity(pixel_count);
    let mut hist = [0u32; 256];
    for rgb in raw.chunks_exact(3).take(pixel_count) {
        let y = ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) >> 8) as u8;
        hist[y as usize] += 1;
        luma.push(y);
    }

    let low = percentile_from_hist256(&hist, pixel_count, 0.02);
    let high = percentile_from_hist256(&hist, pixel_count, 0.98);
    if high <= low.saturating_add(8) {
        return image.clone();
    }
    // The stretch assumes the 2nd percentile is ink; on sparse pages it is paper and the page maps to near-black.
    if low > 128 {
        return image.clone();
    }

    let range = (high as u16).saturating_sub(low as u16).max(1);
    let mut normalized = Vec::with_capacity(pixel_count * 3);
    for y in luma {
        let stretched = if y <= low {
            0
        } else if y >= high {
            255
        } else {
            (((y as u16 - low as u16) * 255) / range) as u8
        };
        normalized.extend_from_slice(&[stretched, stretched, stretched]);
    }

    RgbImage::from_raw(image.width(), image.height(), normalized).unwrap_or_else(|| image.clone())
}

// Must equal sorted[round((n-1)*p)] exactly; the histogram is only for O(n).
fn percentile_from_hist256(hist: &[u32; 256], n: usize, percentile: f32) -> u8 {
    if n == 0 {
        return 0;
    }
    let max_index = n.saturating_sub(1);
    let target = ((max_index as f32) * percentile.clamp(0.0, 1.0)).round() as usize;
    let mut cum = 0usize;
    for (v, &count) in hist.iter().enumerate() {
        cum += count as usize;
        if cum > target {
            return v as u8;
        }
    }
    255
}

fn resize_page_to_output(
    adjusted_image: &mut RgbImage,
    adjusted_detections: &mut [crate::engine::Detection],
    native_text_transform: &mut NativeTextTransform,
    config: &PipelineConfig,
    is_cover_page: bool,
    target_h: u32,
) -> Option<RgbImage> {
    let current_w = adjusted_image.width();
    let current_h = adjusted_image.height();
    let aspect_ratio = current_w as f32 / current_h as f32;
    let target_w = config
        .target_width()
        .filter(|_| is_cover_page || !config.crop_free_aspect())
        .unwrap_or_else(|| (target_h as f32 * aspect_ratio).round() as u32);
    if target_w == 0 || target_h == 0 {
        return None;
    }

    let sx = target_w as f32 / current_w as f32;
    let sy = target_h as f32 / current_h as f32;
    for det in adjusted_detections.iter_mut() {
        det.scale_bbox(sx, sy);
    }
    native_text_transform.compose_scale(sx, sy);

    let params = crate::resize::ResizeParams {
        target_width: target_w,
        target_height: target_h,
        method: crate::resize::ResizeMethod::Lanczos3,
        letterbox: false,
        border_value: 0.0,
        swap_rb: false,
    };
    let resized =
        crate::resize::resize_bytes(adjusted_image.as_raw(), current_w, current_h, &params, 3)
            .ok()
            .and_then(|bytes| RgbImage::from_raw(target_w, target_h, bytes));
    let resized = match resized {
        Some(buf) => buf,
        None => image::imageops::resize(
            adjusted_image,
            target_w,
            target_h,
            image::imageops::FilterType::Lanczos3,
        ),
    };
    if config.slow_ocr_enabled() && current_h > target_h {
        return Some(std::mem::replace(adjusted_image, resized));
    }
    *adjusted_image = resized;
    None
}

fn binarization_input<'a>(
    adjusted_image: &'a RgbImage,
    normalized_page: Option<RgbImage>,
    adjusted_detections: &[crate::engine::Detection],
    has_image_regions: bool,
    skip_full_page_pictures: bool,
) -> std::borrow::Cow<'a, RgbImage> {
    if !has_image_regions {
        return match normalized_page {
            Some(normalized) => std::borrow::Cow::Owned(normalized),
            None => std::borrow::Cow::Borrowed(adjusted_image),
        };
    }
    let premask_source = normalized_page.as_ref().unwrap_or(adjusted_image);
    let mut masked_rgb = premask_source.as_raw().clone();
    let w = adjusted_image.width();
    let h = adjusted_image.height();
    paint_image_regions_white(
        &mut masked_rgb,
        w,
        h,
        adjusted_detections,
        &crate::types::LABEL_CLASSIFIER,
        skip_full_page_pictures,
        3,
    );
    std::borrow::Cow::Owned(RgbImage::from_raw(w, h, masked_rgb).unwrap())
}

fn preserve_mode_base(
    binarization_image: &RgbImage,
    adjusted_image: &RgbImage,
    adjusted_detections: &[crate::engine::Detection],
    config: &PipelineConfig,
    has_image_regions: bool,
    skip_full_page_pictures: bool,
) -> (Vec<u8>, Vec<u8>) {
    let width = adjusted_image.width() as usize;
    let height = adjusted_image.height() as usize;
    let mask = crate::clean_gray::preserve_ink_mask(
        binarization_image.as_raw(),
        width,
        height,
        &crate::clean_gray::CleanOptions::production_for_height(height, config.invert_input()),
        config.mrc_ink_threshold(),
        binarize_image(binarization_image, config, false),
    );
    let mut rgb = adjusted_image.as_raw().clone();
    if has_image_regions {
        paint_image_regions_white(
            &mut rgb,
            width as u32,
            height as u32,
            adjusted_detections,
            &crate::types::LABEL_CLASSIFIER,
            skip_full_page_pictures,
            -8,
        );
    }
    (mask, rgb)
}

fn clean_page_for_gray_mrc(
    binarization_image: &RgbImage,
    width: usize,
    height: usize,
    config: &PipelineConfig,
    page_index: usize,
    force_blank_threshold: bool,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let opts =
        crate::clean_gray::CleanOptions::production_for_height(height, config.invert_input());
    let clean_result = if config.mrc_adaptive_mask() {
        let mask = binarize_image(binarization_image, config, false);
        crate::clean_gray::clean_page_for_mrc_with_mask(
            binarization_image.as_raw(),
            width,
            height,
            &opts,
            &mask,
        )
        .map(|cleaned| (cleaned, mask))
    } else {
        crate::clean_gray::clean_page_for_mrc(
            binarization_image.as_raw(),
            width,
            height,
            &opts,
            config.mrc_ink_threshold(),
        )
    };
    match clean_result {
        Ok((cleaned, mask)) => (mask, Some(cleaned)),
        Err(e) => {
            log::warn!("clean-gray failed on page {page_index}: {e}; falling back to binarization");
            (
                binarize_image(binarization_image, config, force_blank_threshold),
                None,
            )
        }
    }
}

fn encode_cover_page(
    ocr_image: Option<&RgbImage>,
    adjusted_image: &RgbImage,
    config: &PipelineConfig,
) -> Result<(Vec<u8>, String, u32, u32)> {
    let width = adjusted_image.width();
    let height = adjusted_image.height();
    let hi_cover = ocr_image.filter(|hi| {
        crate::pipeline::helper_functions::region_emits_jp2(
            *config.cover_format(),
            true,
            config.jpeg_compat(),
        ) && crate::encoding::Jp2DisplaySettings::resamples_into(
            width,
            height,
            hi.width(),
            hi.height(),
        )
    });
    let (cover_src, cover_w, cover_h) = match hi_cover {
        Some(hi) => (hi.as_raw().as_slice(), hi.width(), hi.height()),
        None => (adjusted_image.as_raw().as_slice(), width, height),
    };
    encode_region_image_sync(
        cover_src,
        cover_w,
        cover_h,
        *config.cover_format(),
        true,
        config.high_quality_output(),
        config.jpeg_compat(),
        Some((width, height)),
        crate::pipeline::quality_policy::RegionSize::Large,
    )
    .map_err(|e| anyhow!("Failed to encode cover image: {}", e))
}

type EncodedOverlay = (Vec<u8>, String);

fn encode_gray_jp2_overlay(
    grayscale_data: &[u8],
    hi_region: Option<&(Vec<u8>, u32, u32)>,
    region_w: u32,
    region_h: u32,
    high_quality: bool,
) -> Option<Vec<u8>> {
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
    };
    let hi_gray: Option<(Vec<u8>, u32, u32)> =
        hi_region.map(|(d, w, h)| (d.chunks(3).map(|px| px[0]).collect(), *w, *h));
    let (gray, gray_w, gray_h): (&[u8], u32, u32) = match &hi_gray {
        Some((d, w, h)) => (d, *w, *h),
        None => (grayscale_data, region_w, region_h),
    };
    let buffer = LegeImageBuffer {
        data: gray,
        width: gray_w,
        height: gray_h,
        channels: 1,
    };
    let q = crate::pipeline::quality_policy::region_gray_jp2(high_quality);
    let settings = EncodingSettings::Jp2Display(crate::encoding::Jp2DisplaySettings {
        max_width: region_w,
        max_height: region_h,
        floor: crate::pipeline::quality_policy::region_gray_jp2_floor(high_quality),
        fallback_quality: q,
    });
    match EncodingManager::encode(&buffer, &settings) {
        Ok(EncodingResult::Standard(data)) => Some(data),
        _ => None,
    }
}

fn encode_halftone_overlay(
    grayscale_data: &[u8],
    region_w: u32,
    region_h: u32,
) -> (Option<Vec<u8>>, Option<EncodedOverlay>) {
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        Jbig2Settings,
    };
    // Inverted so bright -> low pattern index; with Decode [1 0] this gives black dots on white.
    let inverted_gray: Vec<u8> = grayscale_data
        .iter()
        .map(|&g| crate::color::color_processing::halftone_ink_from_gray(g))
        .collect();

    if let Ok((global_data, page_data)) =
        crate::encoding::encode_halftone_region_grayscale(&inverted_gray, region_w, region_h)
    {
        return (Some(global_data), Some((page_data, "jbig2".to_string())));
    }

    let buffer = LegeImageBuffer {
        data: grayscale_data,
        width: region_w,
        height: region_h,
        channels: 1,
    };
    let settings = EncodingSettings::Jbig2(Jbig2Settings {
        pdf_fragment_mode: true,
        mode: Jbig2Mode::Generic,
        use_jbig2_halftone_segments: false,
    });
    let page_data = match EncodingManager::encode(&buffer, &settings) {
        Ok(EncodingResult::Standard(data)) => Some(data),
        Ok(EncodingResult::Jbig2WithGlobals { page_data, .. }) => Some(page_data),
        Err(_) => None,
    };
    (None, page_data.map(|data| (data, "jbig2".to_string())))
}

fn encode_bilevel_overlay(
    grayscale_data: &[u8],
    region_w: u32,
    region_h: u32,
    text_format: &str,
) -> Option<EncodedOverlay> {
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        Jbig2Settings,
    };

    let buffer = LegeImageBuffer {
        data: grayscale_data,
        width: region_w,
        height: region_h,
        channels: 1,
    };
    let overlay_settings = match text_format {
        "ccitt4" => EncodingSettings::Ccitt4,
        _ => EncodingSettings::Jbig2(Jbig2Settings {
            pdf_fragment_mode: true,
            mode: Jbig2Mode::Generic,
            use_jbig2_halftone_segments: false,
        }),
    };
    // The overlay is bilevel even when the base is not (truetyping): name the codec, not the text format.
    let overlay_fmt = match text_format {
        "ccitt4" => "ccitt4",
        _ => "jbig2",
    }
    .to_string();
    match EncodingManager::encode(&buffer, &overlay_settings) {
        Ok(EncodingResult::Standard(data)) => Some((data, overlay_fmt)),
        Ok(EncodingResult::Jbig2WithGlobals {
            page_data,
            global_data: _,
        }) => Some((page_data, overlay_fmt)),
        Err(_e) => None,
    }
}

fn jpeg_base_luma(image: &RgbImage) -> Vec<u8> {
    image
        .as_raw()
        .chunks_exact(3)
        .map(|rgb| {
            let r = rgb[0] as f32;
            let g = rgb[1] as f32;
            let b = rgb[2] as f32;
            ((0.299 * r + 0.587 * g + 0.114 * b) as u8).max(1)
        })
        .collect()
}

fn drop_image_boxes_over_text(
    detections: &mut Vec<crate::engine::Detection>,
    classifier: &crate::types::LabelClassifier,
    page_index: usize,
) {
    let all_detections = detections.clone();
    detections.retain(|det| {
        if !classifier.is_image_label(det) {
            return true;
        }
        if should_keep_image_overlay(det, &all_detections, classifier) {
            return true;
        }
        crate::bbox_trace!(
            "PAGE {}: dropping image region (text overlap) ({:.0},{:.0},{:.0},{:.0})",
            page_index,
            det.bbox[0],
            det.bbox[1],
            det.bbox[2],
            det.bbox[3]
        );
        false
    });
}

fn trace_image_detections(
    page_index: usize,
    detections: &[crate::engine::Detection],
    classifier: &crate::types::LabelClassifier,
) {
    for (i, det) in detections.iter().enumerate() {
        if !classifier.is_image_label(det) {
            continue;
        }
        eprintln!(
            "  PAGE {} img_det[{}] bbox=({:.1},{:.1},{:.1},{:.1}) conf={:.2}",
            page_index, i, det.bbox[0], det.bbox[1], det.bbox[2], det.bbox[3], det.confidence
        );
    }
}

fn process_page_image_region(
    (bbox_x1, bbox_y1, bbox_x2, bbox_y2): (u32, u32, u32, u32),
    adjusted_image: &RgbImage,
    ocr_image: Option<&RgbImage>,
    binarized: &mut [u8],
    config: &PipelineConfig,
    is_cover_page: bool,
    page_index: usize,
) -> Result<RegionProcessingResult> {
    let width = adjusted_image.width() as usize;
    let height = adjusted_image.height() as usize;
    let exact_bbox = [
        bbox_x1 as f32,
        bbox_y1 as f32,
        bbox_x2 as f32,
        bbox_y2 as f32,
    ];

    let suppress_dither = config.keep_original_images()
        || is_cover_page
        || matches!(config.text_format(), "djvu" | "jpeg")
        || !config.enable_layout_detection();
    let image_region_mode = if suppress_dither {
        ImageRegionDitherMode::None
    } else {
        config.image_region_dither_mode()
    };

    let should_dither = image_region_mode != ImageRegionDitherMode::None;

    let (region_data, region_w, region_h) = crate::color::color_processing::process_image_region(
        adjusted_image.as_raw(),
        width as u32,
        height as u32,
        exact_bbox,
        image_region_mode,
        config.text_format(),
        false,
    )?;

    let mut encoded_data = None;
    let mut encoded_global_data: Option<Vec<u8>> = None;
    let (mut encoded_w, mut encoded_h) = (region_w, region_h);

    let hi_region: Option<(Vec<u8>, u32, u32)> = ocr_image
        .filter(|_| {
            image_region_mode == ImageRegionDitherMode::GrayJp2
                || (!should_dither
                    && crate::pipeline::helper_functions::region_emits_jp2(
                        *config.cover_format(),
                        is_cover_page,
                        config.jpeg_compat(),
                    ))
        })
        .and_then(|hi| {
            let sx = hi.width() as f32 / width as f32;
            let sy = hi.height() as f32 / height as f32;
            let hi_bbox = [
                exact_bbox[0] * sx,
                exact_bbox[1] * sy,
                exact_bbox[2] * sx,
                exact_bbox[3] * sy,
            ];
            let (data, w, h) = crate::color::color_processing::process_image_region(
                hi.as_raw(),
                hi.width(),
                hi.height(),
                hi_bbox,
                image_region_mode,
                config.text_format(),
                false,
            )
            .ok()?;
            crate::encoding::Jp2DisplaySettings::resamples_into(region_w, region_h, w, h)
                .then_some((data, w, h))
        });

    let pad: u32 = 3;
    let mx1 = bbox_x1.saturating_sub(pad);
    let my1 = bbox_y1.saturating_sub(pad);
    let mx2 = (bbox_x2 + pad).min(width as u32);
    let my2 = (bbox_y2 + pad).min(height as u32);
    crate::color::color_processing::mask_region(
        binarized,
        width as u32,
        [mx1 as f32, my1 as f32, mx2 as f32, my2 as f32],
    );

    if should_dither && !is_cover_page {
        let grayscale_data: Vec<u8> = region_data.chunks(3).map(|rgb| rgb[0]).collect();

        if image_region_mode == ImageRegionDitherMode::GrayJp2 {
            if let Some(data) = encode_gray_jp2_overlay(
                &grayscale_data,
                hi_region.as_ref(),
                region_w,
                region_h,
                config.high_quality_output(),
            ) {
                (encoded_w, encoded_h) =
                    crate::pipeline::helper_functions::encoded_region_dimensions(
                        &data, "jp2-gray", region_w, region_h,
                    );
                encoded_data = Some((data, "jp2-gray".to_string()));
            }
        } else if image_region_mode == ImageRegionDitherMode::Halftone {
            (encoded_global_data, encoded_data) =
                encode_halftone_overlay(&grayscale_data, region_w, region_h);
        } else {
            encoded_data =
                encode_bilevel_overlay(&grayscale_data, region_w, region_h, config.text_format());
        }

        if encoded_data.is_none() {
            crate::color::color_processing::merge_dithered_region(
                binarized,
                &grayscale_data,
                width as u32,
                exact_bbox,
            );
        }
    } else if !should_dither {
        let (src, src_w, src_h): (&[u8], u32, u32) = match &hi_region {
            Some((d, w, h)) => (d, *w, *h),
            None => (&region_data, region_w, region_h),
        };
        let (data, fmt, enc_w, enc_h) = encode_region_image_sync(
            src,
            src_w,
            src_h,
            *config.cover_format(),
            is_cover_page,
            config.high_quality_output(),
            config.jpeg_compat(),
            Some((region_w, region_h)),
            crate::pipeline::quality_policy::RegionSize::of(
                region_w,
                region_h,
                width as u32,
                height as u32,
            ),
        )
        .map_err(|e| anyhow!("Could not encode image region: {}", e))?;
        encoded_w = enc_w;
        encoded_h = enc_h;
        encoded_data = Some((data, fmt));
    }

    if let Some((ref enc, ref fmt)) = encoded_data {
        crate::bbox_trace!(
            "PAGE {} ENCODE xywh=({},{},{},{}) fmt={} bytes={} dither={} halftone_globals={}",
            page_index,
            bbox_x1,
            bbox_y1,
            region_w,
            region_h,
            fmt,
            enc.len(),
            should_dither,
            encoded_global_data.is_some()
        );
    }

    Ok(RegionProcessingResult {
        region_x: bbox_x1,
        region_y: bbox_y1,
        region_w,
        region_h,
        encoded_w,
        encoded_h,
        should_dither,
        encoded_data,
        encoded_global_data,
    })
}

fn process_page_cpu_work(input: PageProcessingInput) -> Result<PageProcessingOutput> {
    let PageProcessingInput {
        rendered,
        inference_result,
        page_index,
        config,
        margin_analysis,
        cancellation,
    } = input;
    checkpoint(&cancellation, "before CPU page work")?;

    let source_width = rendered.high_res_image.width();
    let source_height = rendered.high_res_image.height();
    let is_cover_page = should_preserve_cover_page(page_index, &config);
    let (mut adjusted_image, mut adjusted_detections, mut native_text_transform) = if is_cover_page
    {
        (
            (*rendered.high_res_image).clone(),
            Vec::new(),
            NativeTextTransform {
                source_width,
                source_height,
                correction: identity_margin_correction(),
            },
        )
    } else if let Some(analysis) = &margin_analysis {
        apply_margin_analysis_to_page(
            &rendered,
            inference_result.detections,
            inference_result.detections_are_page_space,
            &config,
            analysis,
            page_index,
        )?
    } else {
        apply_region_policy(&rendered, &inference_result, &config)?
    };
    native_text_transform.source_width = source_width;
    native_text_transform.source_height = source_height;
    checkpoint(&cancellation, "after page geometry adjustment")?;

    // Free-aspect crop pages have per-page heights by design; only the scale is unified.
    let effective_target_h =
        if !is_cover_page && margin_analysis.is_some() && config.crop_free_aspect() {
            adjusted_image.height()
        } else {
            config.target_height()
        };
    let ocr_image =
        if (is_cover_page || config.enable_layout_detection() || config.slow_ocr_enabled())
            && adjusted_image.height() != effective_target_h
        {
            resize_page_to_output(
                &mut adjusted_image,
                &mut adjusted_detections,
                &mut native_text_transform,
                &config,
                is_cover_page,
                effective_target_h,
            )
        } else {
            None
        };

    let width = adjusted_image.width() as usize;
    let height = adjusted_image.height() as usize;
    checkpoint(&cancellation, "after output resize")?;

    if config.enable_layout_detection() {
        let classifier = &crate::types::LABEL_CLASSIFIER;
        merge_overlapping_image_detections(
            &mut adjusted_detections,
            classifier,
            width as u32,
            height as u32,
        );
        crate::bbox_trace!(
            "PAGE {} [layout] page={}x{} keep_original={} premask_figures={} image_labels={}",
            page_index,
            width,
            height,
            config.keep_original_images(),
            config.enable_layout_detection()
                && config.text_format() != "jpeg"
                && (config.dither_images() || config.keep_original_images()),
            adjusted_detections
                .iter()
                .filter(|d| classifier.is_image_label(d))
                .count()
        );
        if crate::bbox_trace::enabled() {
            trace_image_detections(page_index, &adjusted_detections, classifier);
        }
    }

    let classifier = &crate::types::LABEL_CLASSIFIER;

    if config.text_format() != "jpeg" {
        drop_image_boxes_over_text(&mut adjusted_detections, classifier, page_index);
    }

    let has_substantive_text_detection = adjusted_detections
        .iter()
        .any(|det| classifier.is_substantive_text(det));
    let has_layout_image_detection = adjusted_detections
        .iter()
        .any(|det| classifier.is_image_label(det));
    let page_is_visually_blank = is_visually_blank_page(&adjusted_image);
    // Blank a crop page only when the pixels agree: layout misses text on sparse pages and is skipped under --exclude-layout.
    let layout_crop_has_no_text = config.enable_layout_detection()
        && config.crop_free_aspect()
        && !has_substantive_text_detection
        && page_is_visually_blank;
    let force_blank_threshold = layout_crop_has_no_text
        || should_force_blank_page_threshold(
            &config,
            adjusted_detections.is_empty(),
            page_is_visually_blank,
            &adjusted_detections,
            width as u32,
            height as u32,
            classifier,
        );

    crate::debug_println!(
        "CROPBIN page={} force_blank={} layout_crop_no_text={} subst_text={} img_det={} dets={}",
        page_index,
        force_blank_threshold,
        layout_crop_has_no_text,
        has_substantive_text_detection,
        has_layout_image_detection,
        adjusted_detections.len()
    );
    if force_blank_threshold && !is_cover_page && !has_layout_image_detection {
        adjusted_detections.clear();
        adjusted_image =
            RgbImage::from_pixel(width as u32, height as u32, image::Rgb([255, 255, 255]));
    }

    let premask_images = config.enable_layout_detection() && config.text_format() != "jpeg";
    let has_image_regions = premask_images
        && adjusted_detections
            .iter()
            .any(|det| classifier.is_image_label(det));

    // Must run before the figure premask: premasked 255 regions hijack the 98th-percentile white anchor and the base binarizes black.
    let normalized_page: Option<RgbImage> =
        (config.crop_free_aspect() && config.text_format() != "jpeg" && !force_blank_threshold)
            .then(|| normalize_crop_binarization_input(&adjusted_image));

    // Preservation keeps near-full-page pictures as regions: in the base layer they would go through the ink mask.
    let skip_full_page_pictures = has_substantive_text_detection && !config.is_preserve_mode();

    let binarization_image = binarization_input(
        &adjusted_image,
        normalized_page,
        &adjusted_detections,
        has_image_regions,
        skip_full_page_pictures,
    );

    let can_defer_binarize = !is_cover_page
        && !has_image_regions
        && !config.crop_free_aspect()
        && !config.enable_ocr()
        && config.text_format() != "jpeg";

    let mut cleaned_gray: Option<Vec<u8>> = None;
    let mut preserved_rgb: Option<Vec<u8>> = None;
    let (mut binarized, deferred_binarize) = if force_blank_threshold {
        (vec![255; width * height], None)
    } else if config.is_preserve_mode() && !is_cover_page && config.text_format() != "jpeg" {
        // Never from normalized_page: preservation must not alter colour or levels.
        let (mask, rgb) = preserve_mode_base(
            &binarization_image,
            &adjusted_image,
            &adjusted_detections,
            &config,
            has_image_regions,
            skip_full_page_pictures,
        );
        preserved_rgb = Some(rgb);
        (mask, None)
    } else if config.is_grayscale_mode() && !is_cover_page && config.text_format() != "jpeg" {
        let (mask, cleaned) = clean_page_for_gray_mrc(
            &binarization_image,
            width,
            height,
            &config,
            page_index,
            force_blank_threshold,
        );
        cleaned_gray = cleaned;
        (mask, None)
    } else if can_defer_binarize {
        (
            Vec::new(),
            Some(crate::pipeline::policies::binarize_options_for(
                &config,
                force_blank_threshold,
            )),
        )
    } else if config.text_format() == "jpeg" {
        (jpeg_base_luma(&binarization_image), None)
    } else {
        let bin = binarize_image(&binarization_image, &config, force_blank_threshold);
        (bin, None)
    };
    drop(binarization_image);
    checkpoint(&cancellation, "after binarization")?;

    #[cfg(feature = "debug-logging")]
    if !binarized.is_empty() {
        let ink = binarized.iter().filter(|&&v| v == 0).count();
        crate::debug_println!(
            "CROPBIN page={} binarized ink_frac={:.3}",
            page_index,
            ink as f64 / binarized.len() as f64
        );
    }

    let cover_encoded_data = if is_cover_page {
        let cover_result = encode_cover_page(ocr_image.as_ref(), &adjusted_image, &config)?;

        binarized.fill(255);
        Some(cover_result)
    } else {
        None
    };

    let mut region_processing_results = Vec::new();

    for det in &adjusted_detections {
        checkpoint(&cancellation, "during region processing")?;
        if !classifier.is_image_label(det) {
            continue;
        }
        if skip_full_page_pictures
            && bbox_is_effectively_full_page(det.bbox, width as u32, height as u32, 0.90)
        {
            continue;
        }

        let (bbox_x1, bbox_y1, bbox_x2, bbox_y2) =
            rounded_clamped_bbox(det.bbox, width as u32, height as u32);

        if bbox_x2 <= bbox_x1 || bbox_y2 <= bbox_y1 {
            continue;
        }

        region_processing_results.push(process_page_image_region(
            (bbox_x1, bbox_y1, bbox_x2, bbox_y2),
            &adjusted_image,
            ocr_image.as_ref(),
            &mut binarized,
            &config,
            is_cover_page,
            page_index,
        )?);
    }

    let base = PreparedBase::select(
        binarized,
        cover_encoded_data,
        cleaned_gray,
        preserved_rgb,
        deferred_binarize,
        config.text_format() == "jpeg",
    );
    Ok(PageProcessingOutput {
        adjusted_image,
        adjusted_detections,
        ocr_image,
        base,
        width,
        height,
        region_processing_results,
        native_text_transform,
    })
}

fn checkpoint(cancellation: &exprim::CancellationToken, stage: &'static str) -> Result<()> {
    if cancellation.is_cancelled() {
        Err(anyhow!("Processing cancelled {stage}"))
    } else {
        Ok(())
    }
}

fn apply_margin_analysis_to_page(
    page: &RenderedPageData,
    detections: Vec<crate::engine::Detection>,
    detections_are_page_space: bool,
    cfg: &PipelineConfig,
    analysis: &DocumentMarginAnalysis,
    page_index: usize,
) -> Result<(RgbImage, Vec<crate::engine::Detection>, NativeTextTransform)> {
    let adjusted = adjust_page_with_margin_analysis(
        page,
        detections,
        detections_are_page_space,
        cfg,
        analysis,
        page_index,
    )?;
    Ok((
        adjusted.image,
        adjusted.detections,
        NativeTextTransform {
            source_width: page.high_res_image.width(),
            source_height: page.high_res_image.height(),
            correction: adjusted.correction,
        },
    ))
}

fn standardized_margin_correction(
    rendered: &RenderedPageData,
    dets_for_bounds: &[crate::engine::Detection],
    config: &PipelineConfig,
) -> MarginCorrection {
    let page_w = rendered.high_res_image.width();
    let page_h = rendered.high_res_image.height();
    let bounds = if !dets_for_bounds.is_empty() {
        crate::margin::calculate_content_bounds(dets_for_bounds, page_w, page_h, true)
    } else {
        compute_pixel_bounds_for_margin(&rendered.high_res_image, config)
    };
    let Some(bounds) = bounds else {
        return identity_margin_correction();
    };
    let (standard_w, standard_h) = crate::pipeline::policies::standard_dimensions();
    let dims = crate::margin::StandardPageDimensions {
        width: standard_w,
        height: standard_h,
    };
    if dims.width == 0 || dims.height == 0 {
        return identity_margin_correction();
    }
    let setting = match config.margin_settings() {
        crate::margin::MarginSettings::StandardizeAndCenter
        | crate::margin::MarginSettings::CropAndResize => {
            crate::margin::MarginSettings::StandardizeAndCenter
        }
        crate::margin::MarginSettings::None => crate::margin::MarginSettings::None,
    };
    crate::margin::compute_margin_correction(
        &bounds,
        setting,
        &dims,
        config.target_width(),
        config.target_height(),
        Some((page_w, page_h)),
    )
}

fn apply_region_policy(
    rendered: &RenderedPageData,
    inference_result: &InferenceResult,
    config: &PipelineConfig,
) -> Result<(RgbImage, Vec<crate::engine::Detection>, NativeTextTransform)> {
    let policy: Arc<dyn RegionPolicy> = match config.margin_settings() {
        crate::margin::MarginSettings::StandardizeAndCenter
        | crate::margin::MarginSettings::CropAndResize => Arc::new(MarginStandardizeAndCenter),
        crate::margin::MarginSettings::None => {
            if config.enable_layout_detection() {
                Arc::new(LayoutRegions)
            } else {
                Arc::new(NoLayoutFullPage)
            }
        }
    };

    let page_w = rendered.high_res_image.width();
    let page_h = rendered.high_res_image.height();

    let mut dets_for_bounds = inference_result.detections.clone();
    crate::pipeline::policies::remap_detections_to_page(
        &mut dets_for_bounds,
        page_w,
        page_h,
        config,
    );

    let transform = match config.margin_settings() {
        crate::margin::MarginSettings::StandardizeAndCenter
        | crate::margin::MarginSettings::CropAndResize => {
            standardized_margin_correction(rendered, &dets_for_bounds, config)
        }
        crate::margin::MarginSettings::None => identity_margin_correction(),
    };

    let (img, dets) = policy.transform(rendered, inference_result, config);
    Ok((
        img,
        dets,
        NativeTextTransform {
            source_width: page_w,
            source_height: page_h,
            correction: transform,
        },
    ))
}

fn binarize_image(
    image: &RgbImage,
    config: &PipelineConfig,
    force_blank_threshold: bool,
) -> Vec<u8> {
    let options = crate::pipeline::policies::binarize_options_for(config, force_blank_threshold);
    crate::color::binarization::binarize_image_raw(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        &options,
    )
}

fn encode_region_image_sync(
    image_data: &[u8],
    width: u32,
    height: u32,
    format: crate::types::CoverFormat,
    is_cover: bool,
    high_quality: bool,
    jpeg_compat: bool,
    display_box: Option<(u32, u32)>,
    region_size: crate::pipeline::quality_policy::RegionSize,
) -> Result<(Vec<u8>, String, u32, u32)> {
    const MAX_OVERLAY_SIDE: u32 = 8192;
    const CHANNELS: usize = 3;
    if width == 0 || height == 0 {
        return Err(anyhow!("Region has zero dimension"));
    }
    if width > MAX_OVERLAY_SIDE || height > MAX_OVERLAY_SIDE {
        return Err(anyhow!(
            "Region exceeds max side limit ({} or {} > {})",
            width,
            height,
            MAX_OVERLAY_SIDE
        ));
    }
    let expected_len = width as usize * height as usize * CHANNELS;
    if image_data.len() < expected_len {
        return Err(anyhow!(
            "Region buffer shorter than expected ({} < {})",
            image_data.len(),
            expected_len
        ));
    }
    use crate::encoding::{EncodingManager, EncodingResult, ImageBuffer as LegeImageBuffer};

    let (settings, fmt_str) = crate::pipeline::helper_functions::region_encoding_settings(
        format,
        is_cover,
        high_quality,
        jpeg_compat,
        display_box,
        region_size,
    )?;

    let buffer = LegeImageBuffer {
        data: &image_data[..expected_len],
        width,
        height,
        channels: CHANNELS as u8,
    };
    let (encoding_result, fmt_str) = {
        (
            EncodingManager::encode(&buffer, &settings)
                .map_err(|e| anyhow!("Region encoding failed: {}", e))?,
            fmt_str.to_string(),
        )
    };

    let data = match encoding_result {
        EncodingResult::Standard(data) => data,
        EncodingResult::Jbig2WithGlobals { page_data, .. } => {
            if fmt_str != "jbig2" {
                return Err(anyhow!(
                    "Encoder returned JBIG2 data but format tag is '{}'",
                    fmt_str
                ));
            }
            page_data
        }
    };
    let (pixel_width, pixel_height) = crate::pipeline::helper_functions::encoded_region_dimensions(
        &data, &fmt_str, width, height,
    );
    Ok((data, fmt_str, pixel_width, pixel_height))
}

async fn perform_ocr(
    binarized: &[u8],
    page_rgb: Option<&RgbImage>,
    cleaned_gray: Option<&[u8]>,
    width: usize,
    height: usize,
    detections: &[crate::engine::Detection],
    config: &PipelineConfig,
    page_index: usize,
    frame: Option<crate::ocr::orient::PageFrame>,
) -> Result<Option<String>> {
    #[cfg(lege_paddle_ocr)]
    {
        let _ = (binarized, detections);
        let expected = width.checked_mul(height);
        let result = match cleaned_gray {
            Some(gray) if Some(gray.len()) == expected => {
                crate::ocr::fast::perform_page_gray_ocr(
                    gray,
                    width,
                    height,
                    config.ocr_language(),
                    config.invert_input(),
                    frame,
                )
                .await
            }
            Some(gray) => Err(anyhow!(
                "cleaned OCR buffer length {} != {}x{}",
                gray.len(),
                width,
                height
            )),
            None => match page_rgb {
                Some(rgb) => {
                    crate::ocr::fast::perform_page_rgb_ocr(
                        rgb,
                        None,
                        config.ocr_language(),
                        config.invert_input(),
                        frame,
                    )
                    .await
                }
                None => Err(anyhow!(
                    "Page {page_index}: OCR needs a page raster or a cleaned grayscale buffer"
                )),
            },
        };
        return match result {
            Ok(text) => Ok(Some(text)),
            Err(e) => Err(anyhow!("Page {}: PaddleOCR failed: {e:#}", page_index)),
        };
    }

    #[cfg(not(lege_paddle_ocr))]
    {
        let _ = (page_rgb, cleaned_gray, frame);
        perform_ocr_binarized(binarized, width, height, detections, config, page_index).await
    }
}

fn bilevel_source_height(
    session: &Arc<exprim::RenderSession>,
    page_start: usize,
    page_end: usize,
) -> Option<u32> {
    const SAMPLES: usize = 8;
    let total = page_end.saturating_sub(page_start);
    if total == 0 {
        return None;
    }
    let step = total.div_ceil(SAMPLES).max(1);
    let (mut sampled, mut bilevel, mut natural) = (0usize, 0usize, 0u32);
    for page in (page_start..page_end).step_by(step).take(SAMPLES) {
        let Ok(compiled) = session.compile(page as u32) else {
            continue;
        };
        sampled += 1;
        if let Some(height) = compiled.bilevel_raster_height() {
            bilevel += 1;
            natural = natural.max(height);
        }
    }
    (natural > 0 && bilevel * 2 >= sampled).then_some(natural)
}

fn page_ink_is_bilevel(session: Option<&Arc<exprim::RenderSession>>, page_index: usize) -> bool {
    session
        .and_then(|session| session.compile(page_index as u32).ok())
        .is_some_and(|page| page.bilevel_raster_height().is_some())
}

fn page_frame_for_ocr(
    config: &PipelineConfig,
    binarized: &[u8],
    width: usize,
    height: usize,
) -> Option<crate::ocr::orient::PageFrame> {
    if !config.enable_ocr() || binarized.len() < width * height {
        return None;
    }
    let frame = crate::encoding::straighten::detect_frame_of_pixels(
        binarized,
        width,
        height,
        crate::encoding::straighten::analysis_dpi(height),
    );
    (!frame.is_identity()).then_some(frame)
}

#[cfg(not(lege_paddle_ocr))]
async fn perform_ocr_binarized(
    binarized: &[u8],
    width: usize,
    height: usize,
    detections: &[crate::engine::Detection],
    config: &PipelineConfig,
    page_index: usize,
) -> Result<Option<String>> {
    let use_regions =
        crate::ocr::fast::should_use_region_ocr(config.enable_layout_detection(), detections);

    let result = if use_regions {
        crate::ocr::fast::perform_region_based_ocr(
            binarized,
            width,
            height,
            detections,
            config.ocr_language(),
        )
        .await
    } else {
        crate::ocr::fast::perform_tiling_based_ocr(binarized, width, height, config.ocr_language())
            .await
    };

    match result {
        Ok(text) => Ok(Some(text)),
        Err(e) => {
            warn_log!("Page {}: OCR failed: {}", page_index, e);
            Ok(Some(String::new()))
        }
    }
}

async fn extract_pdf_text(
    document_session: Option<&Arc<exprim::RenderSession>>,
    page_index: usize,
    output_width: u32,
    output_height: u32,
    text_transform: &NativeTextTransform,
) -> Result<Option<String>> {
    let Some(session) = document_session else {
        return Ok(None);
    };
    let session = Arc::clone(session);
    let source_width = text_transform.source_width;
    let source_height = text_transform.source_height;
    let renderer_words =
        crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Ocr, move || {
            exprim::positioned_words(&session, page_index as u32, source_width, source_height)
        })
        .await
        .map_err(|error| anyhow!("Renderer text task panicked: {error}"))?;

    match renderer_words {
        Ok(words) if !words.is_empty() => {
            let mapped = map_native_text_words(words, text_transform, output_width, output_height);
            let hocr = build_hocr_from_positioned_words(&mapped, output_width, output_height);
            Ok((!hocr.trim().is_empty()).then_some(hocr))
        }
        Ok(_) => Ok(None),
        Err(error) => {
            warn_log!(
                "Renderer text extraction failed on page {}: {}",
                page_index,
                error
            );
            Ok(None)
        }
    }
}

fn map_native_text_words(
    words: Vec<NativeTextWord>,
    text_transform: &NativeTextTransform,
    output_width: u32,
    output_height: u32,
) -> Vec<NativeTextWord> {
    words
        .into_iter()
        .filter_map(|mut word| {
            word.bbox = text_transform.apply(word.bbox, output_width, output_height)?;
            Some(word)
        })
        .collect()
}

pub(crate) fn mrc_background_subsample(
    height: usize,
    subsample_override: Option<usize>,
    adaptive_mask: bool,
) -> usize {
    // Auto follows render height: the layer is the ~1px-per-1200px antialiasing ring; subsampling past it averages it to white (x3 at 1200 px left 99.8% white).
    subsample_override.unwrap_or_else(|| {
        let auto = match height {
            0..=1799 => 1,
            1800..=2399 => 2,
            _ => 3,
        };
        if adaptive_mask {
            // Adaptive mask: the layer holds only synthetic rings; x1 encodes their hard steps expensively with ringing, x2 is ~2.5x smaller.
            auto.max(2)
        } else {
            auto
        }
    })
}

fn encode_mrc_mask(
    binarized: &[u8],
    width: usize,
    height: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<crate::accumulator::ContentType> {
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        Jbig2Settings,
    };
    Ok(if let Some(session) = glyph_session {
        let runs = session.process_page_pixels(
            binarized,
            width,
            height,
            crate::encoding::straighten::analysis_dpi(height),
        )?;
        crate::accumulator::ContentType::GlyphText {
            runs: Arc::new(runs),
            pixel_width: width as u32,
            pixel_height: height as u32,
        }
    } else {
        let buffer = LegeImageBuffer {
            data: binarized,
            width: width as u32,
            height: height as u32,
            channels: 1u8,
        };
        let settings = EncodingSettings::Jbig2(Jbig2Settings {
            pdf_fragment_mode: true,
            mode: crate::encoding::Jbig2Mode::Generic,
            use_jbig2_halftone_segments: false,
        });
        let (page_data, global_data) = match EncodingManager::encode(&buffer, &settings)
            .map_err(|e| anyhow!("jbig2 mask encode: {e}"))?
        {
            EncodingResult::Standard(data) => (data, Vec::new()),
            EncodingResult::Jbig2WithGlobals {
                page_data,
                global_data,
            } => {
                // Dictionary segments inlined before page segments is legal embedded JBIG2 and avoids reader-specific globals handling.
                let mut inline = global_data;
                inline.extend_from_slice(&page_data);
                (inline, Vec::new())
            }
        };
        crate::accumulator::ContentType::Jbig2Mask {
            page_data: Arc::from(page_data),
            global_data: Arc::from(global_data),
            pixel_width: width as u32,
            pixel_height: height as u32,
            paint_one: false,
        }
    })
}

async fn encode_mrc_base_layer(
    cleaned_gray: Vec<u8>,
    binarized: Vec<u8>,
    width: usize,
    height: usize,
    config: &Arc<PipelineConfig>,
    page_index: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<(
    crate::accumulator::ContentType,
    crate::accumulator::ContentType,
)> {
    let bg_quality = config.mrc_bg_quality();
    let subsample_override = config.mrc_bg_subsample_override();
    let adaptive_mask = config.mrc_adaptive_mask();
    let glyph_session =
        glyph_session.filter(|_| config.text_format() == crate::pipeline::config::TRUETYPING);
    crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Encode, move || {
        let mask_content = encode_mrc_mask(&binarized, width, height, glyph_session)?;

        let subsample = mrc_background_subsample(height, subsample_override, adaptive_mask);
        let (bg, ow, oh) =
            crate::clean_gray::mrc_background(&cleaned_gray, &binarized, width, height, subsample);
        let jp2 = crate::encoding::jp2::encode_gray_document(&bg, ow as u32, oh as u32, bg_quality)
            .map_err(|e| anyhow!("jp2 background encode: {e}"))?;
        let bg_content = crate::accumulator::ContentType::EncodedImage {
            data: Arc::from(jp2),
            pixel_width: ow as u32,
            pixel_height: oh as u32,
            format: "jp2-gray".to_string(),
        };

        crate::bbox_trace!(
            "PAGE {} MRC base bg={}x{} bytes={} mask_bytes={}",
            page_index,
            ow,
            oh,
            bg_content.as_bytes().len(),
            mask_content.as_bytes().len()
        );
        Ok((bg_content, mask_content))
    })
    .await
    .map_err(|e| anyhow!("MRC encode task panicked: {e}"))?
}

async fn encode_preserved_rgb_base_layer(
    rgb: Vec<u8>,
    binarized: Vec<u8>,
    width: usize,
    height: usize,
    config: &Arc<PipelineConfig>,
    page_index: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<(
    crate::accumulator::ContentType,
    crate::accumulator::ContentType,
)> {
    let bg_quality = config.mrc_bg_quality();
    let subsample_override = config.mrc_bg_subsample_override();
    let glyph_session =
        glyph_session.filter(|_| config.text_format() == crate::pipeline::config::TRUETYPING);
    crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Encode, move || {
        let mask_content = encode_mrc_mask(&binarized, width, height, glyph_session)?;

        let coverage: Vec<u8> = binarized.iter().map(|&v| 255 - v).collect();
        drop(binarized);
        let subsample = mrc_background_subsample(height, subsample_override, true);
        let (bg, ow, oh) = crate::clean_gray::mrc_background_with_coverage(
            &rgb, &coverage, width, height, 3, subsample,
        );
        let jp2 = crate::encoding::jp2::encode_rgb(&bg, ow as u32, oh as u32, bg_quality)
            .map_err(|e| anyhow!("jp2 rgb background encode: {e}"))?;
        let bg_content = crate::accumulator::ContentType::EncodedImage {
            data: Arc::from(jp2),
            pixel_width: ow as u32,
            pixel_height: oh as u32,
            format: "jp2".to_string(),
        };

        crate::bbox_trace!(
            "PAGE {} preserved base bg={}x{} bytes={} mask_bytes={}",
            page_index,
            ow,
            oh,
            bg_content.as_bytes().len(),
            mask_content.as_bytes().len()
        );
        Ok((bg_content, mask_content))
    })
    .await
    .map_err(|e| anyhow!("preserved encode task panicked: {e}"))?
}

#[allow(clippy::too_many_arguments)]
async fn encode_preserved_mrc_base_layer(
    base: Vec<u8>,
    channels: usize,
    working_coverage: Vec<u8>,
    width: usize,
    height: usize,
    config: &Arc<PipelineConfig>,
    page_index: usize,
    mask: exprim::PreservedJbig2Smask,
) -> Result<(
    crate::accumulator::ContentType,
    crate::accumulator::ContentType,
)> {
    let bg_quality = config.mrc_bg_quality();
    let image_mode = if config.keep_original_images() {
        ImageRegionDitherMode::None
    } else {
        config.image_region_dither_mode()
    };
    let text_format = config.text_format().to_string();
    let cover_format = *config.cover_format();
    let high_quality = config.high_quality_output();
    let jpeg_compat = config.jpeg_compat();
    let background_subsample = config.glyph_background_subsample();
    crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Encode, move || {
        use crate::encoding::{
            EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
            Jbig2Settings,
        };

        let (bg, ow, oh) = crate::clean_gray::mrc_background_with_coverage(
            &base,
            &working_coverage,
            width,
            height,
            channels,
            background_subsample,
        );
        drop(base);
        let ow = ow as u32;
        let oh = oh as u32;
        let rgb: std::borrow::Cow<[u8]> = if channels == 3 {
            std::borrow::Cow::Borrowed(&bg)
        } else {
            std::borrow::Cow::Owned(bg.iter().flat_map(|&gray| [gray, gray, gray]).collect())
        };
        let gray = || -> std::borrow::Cow<[u8]> {
            if channels == 3 {
                let mut gray = vec![0u8; ow as usize * oh as usize];
                crate::clean_gray::rgb_to_luma(&bg, &mut gray);
                std::borrow::Cow::Owned(gray)
            } else {
                std::borrow::Cow::Borrowed(&bg)
            }
        };

        let background = match image_mode {
            ImageRegionDitherMode::None if channels == 3 => {
                let jp2 = crate::encoding::jp2::encode_rgb(&bg, ow, oh, bg_quality)
                    .map_err(|error| anyhow!("preserved-mask RGB JP2 background encode: {error}"))?;
                crate::accumulator::ContentType::EncodedImage {
                    data: Arc::from(jp2),
                    pixel_width: ow,
                    pixel_height: oh,
                    format: "jp2".to_string(),
                }
            }
            ImageRegionDitherMode::None => {
                let (data, format, ow, oh) = encode_region_image_sync(
                    &rgb,
                    ow,
                    oh,
                    cover_format,
                    false,
                    high_quality,
                    jpeg_compat,
                    None,
                    crate::pipeline::quality_policy::RegionSize::Large,
                )
                .map_err(|error| anyhow!("preserved-mask original background encode: {error}"))?;
                crate::accumulator::ContentType::EncodedImage {
                    data: Arc::from(data),
                    pixel_width: ow,
                    pixel_height: oh,
                    format,
                }
            }
            ImageRegionDitherMode::GrayJp2 => {
                let jp2 = crate::encoding::jp2::encode_gray_document(&gray(), ow, oh, bg_quality)
                    .map_err(|error| anyhow!("preserved-mask JP2 background encode: {error}"))?;
                crate::accumulator::ContentType::EncodedImage {
                    data: Arc::from(jp2),
                    pixel_width: ow,
                    pixel_height: oh,
                    format: "jp2-gray".to_string(),
                }
            }
            ImageRegionDitherMode::Halftone => {
                let inverted = gray()
                    .iter()
                    .map(|&gray| crate::color::color_processing::halftone_ink_from_gray(gray))
                    .collect::<Vec<_>>();
                let (global_data, page_data) =
                    crate::encoding::encode_halftone_region_grayscale(&inverted, ow, oh)
                        .map_err(|error| anyhow!("preserved-mask halftone encode: {error}"))?;
                crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                    page_data: Arc::from(page_data),
                    global_data: Arc::from(global_data),
                    pixel_width: ow,
                    pixel_height: oh,
                }
            }
            ImageRegionDitherMode::Stucki | ImageRegionDitherMode::Ccitt4ClusteredDot4x4 => {
                let (dithered, dithered_width, dithered_height) =
                    crate::color::color_processing::process_image_region(
                        &rgb,
                        ow,
                        oh,
                        [0.0, 0.0, ow as f32, oh as f32],
                        image_mode,
                        &text_format,
                        false,
                    )?;
                let bilevel = dithered
                    .chunks_exact(3)
                    .map(|pixel| pixel[0])
                    .collect::<Vec<_>>();
                let buffer = LegeImageBuffer {
                    data: &bilevel,
                    width: dithered_width,
                    height: dithered_height,
                    channels: 1,
                };
                let (settings, format) = if text_format == "ccitt4" {
                    (EncodingSettings::Ccitt4, "ccitt")
                } else {
                    (
                        EncodingSettings::Jbig2(Jbig2Settings {
                            pdf_fragment_mode: true,
                            mode: Jbig2Mode::Generic,
                            use_jbig2_halftone_segments: false,
                        }),
                        "jbig2",
                    )
                };
                match EncodingManager::encode(&buffer, &settings)
                    .map_err(|error| anyhow!("preserved-mask dither encode: {error}"))?
                {
                    EncodingResult::Standard(data) => {
                        crate::accumulator::ContentType::EncodedImage {
                            data: Arc::from(data),
                            pixel_width: dithered_width,
                            pixel_height: dithered_height,
                            format: format.to_string(),
                        }
                    }
                    EncodingResult::Jbig2WithGlobals {
                        page_data,
                        global_data,
                    } => crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                        page_data: Arc::from(page_data),
                        global_data: Arc::from(global_data),
                        pixel_width: dithered_width,
                        pixel_height: dithered_height,
                    },
                }
            }
        };
        let foreground = crate::accumulator::ContentType::Jbig2Mask {
            page_data: mask.page_data,
            global_data: mask.global_data,
            pixel_width: mask.native_width,
            pixel_height: mask.native_height,
            paint_one: matches!(
                mask.stencil_polarity,
                exprim::Jbig2StencilPolarity::PaintOne
            ),
        };
        crate::bbox_trace!(
            "PAGE {} preserved MRC mode={:?} channels={} bg={}x{} bytes={} native_mask={}x{} bytes={}",
            page_index,
            image_mode,
            channels,
            ow,
            oh,
            background.as_bytes().len(),
            mask.native_width,
            mask.native_height,
            foreground.as_bytes().len()
        );
        Ok((background, foreground))
    })
    .await
    .map_err(|error| anyhow!("preserved MRC encode task panicked: {error}"))?
}

async fn encode_base_layer(
    binarized: Vec<u8>,
    width: usize,
    height: usize,
    config: &PipelineConfig,
    page_index: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<crate::accumulator::ContentType> {
    use crate::accumulator::ContentType;
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        Jbig2Settings, JpegSettings,
    };

    let encoding_start = std::time::Instant::now();

    let text_format = match (config.text_format(), glyph_session) {
        (crate::pipeline::config::TRUETYPING, Some(session)) => {
            return encode_glyph_text(binarized, width, height, page_index, Some(session)).await;
        }
        (crate::pipeline::config::TRUETYPING, None) => "jbig2",
        (format, _) => format,
    };

    let jbig2_mode = config.jbig2_mode();
    let (encoding_settings, base_format) = match text_format {
        "jbig2" => (
            EncodingSettings::Jbig2(Jbig2Settings {
                pdf_fragment_mode: true,
                mode: jbig2_mode,
                use_jbig2_halftone_segments: false,
            }),
            "jbig2",
        ),
        "ccitt4" => (EncodingSettings::Ccitt4, "ccitt"),
        "jpeg" => (
            EncodingSettings::Jpeg(JpegSettings {
                quality: crate::pipeline::quality_policy::full_page_jpeg_text(
                    config.high_quality_output(),
                ),
                baseline: true,
                optimized: true,
                downsample: false,
            }),
            "jpeg",
        ),
        _ => {
            return Err(anyhow!(
                "No valid text encoding format specified: {}",
                config.text_format()
            ));
        }
    };

    let text_format = text_format.to_string();
    let encode_sem = crate::pipeline::helper_functions::get_encode_semaphore();
    let permit = match encode_sem {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };

    let encoding_result = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || {
            let buffer = LegeImageBuffer {
                data: &binarized,
                width: width as u32,
                height: height as u32,
                channels: 1u8,
            };
            EncodingManager::encode(&buffer, &encoding_settings)
                .map_err(|e| anyhow!("Encoding failed for format {}: {}", text_format, e))
        },
    )
    .await
    .map_err(|e| anyhow!("Encoding task panicked: {}", e))??;

    drop(permit);

    match encoding_result {
        EncodingResult::Standard(data) => {
            if data.is_empty() {
                return Err(anyhow!(
                    "Encoder returned empty data for {}x{} image",
                    width,
                    height
                ));
            }

            crate::perf_log!(
                encoding_start,
                "[PROFILING] Page {} {} encoding completed",
                page_index + 1,
                base_format
            );

            let final_format = if base_format == "jpeg" {
                "jpeg-gray".to_string()
            } else {
                base_format.to_string()
            };

            Ok(ContentType::EncodedImage {
                data: Arc::from(data),
                pixel_width: width as u32,
                pixel_height: height as u32,
                format: final_format,
            })
        }
        EncodingResult::Jbig2WithGlobals {
            page_data,
            global_data,
        } => {
            if base_format != "jbig2" {
                return Err(anyhow!(
                    "Non-JBIG2 text mode returned JBIG2 payload (Jbig2WithGlobals variant)"
                ));
            }
            if page_data.is_empty() {
                return Err(anyhow!(
                    "Encoder returned empty data for {}x{} image",
                    width,
                    height
                ));
            }

            crate::perf_log!(
                encoding_start,
                "[PROFILING] Page {} JBIG2 encoding completed",
                page_index + 1
            );

            Ok(ContentType::Jbig2ImageWithGlobals {
                page_data: Arc::from(page_data),
                global_data: Arc::from(global_data),
                pixel_width: width as u32,
                pixel_height: height as u32,
            })
        }
    }
}

async fn encode_glyph_text(
    binarized: Vec<u8>,
    width: usize,
    height: usize,
    page_index: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<crate::accumulator::ContentType> {
    let session = glyph_session
        .ok_or_else(|| anyhow!("glyphfont text format selected without a glyph session"))?;
    let start = std::time::Instant::now();
    let encode_sem = crate::pipeline::helper_functions::get_encode_semaphore();
    let permit = match encode_sem {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };
    let dpi = crate::encoding::straighten::analysis_dpi(height);
    let runs = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || session.process_page_pixels(&binarized, width, height, dpi),
    )
    .await
    .map_err(|e| anyhow!("Glyph extraction task panicked: {}", e))??;
    drop(permit);
    crate::perf_log!(
        start,
        "[PROFILING] Page {} glyph extraction completed ({} glyphs)",
        page_index + 1,
        runs.glyph_count
    );
    Ok(crate::accumulator::ContentType::GlyphText {
        runs: Arc::new(runs),
        pixel_width: width as u32,
        pixel_height: height as u32,
    })
}

fn record_glyph_text(
    session: &GlyphFontSession,
    elements: &mut [crate::accumulator::ContentElement],
    hocr: &str,
) -> Result<()> {
    let Some(el) = elements.iter_mut().find(|el| {
        matches!(
            el.content,
            crate::accumulator::ContentType::GlyphText { .. }
        )
    }) else {
        return Ok(());
    };
    let (el_x, el_y, el_w, el_h) = (el.x, el.y, el.width, el.height);
    let crate::accumulator::ContentType::GlyphText {
        runs,
        pixel_width,
        pixel_height,
    } = &mut el.content
    else {
        return Ok(());
    };
    let (pixel_width, pixel_height) = (*pixel_width, *pixel_height);
    if runs.is_empty() || el_w <= 0.0 || el_h <= 0.0 {
        return Ok(());
    }
    let sx = pixel_width as f32 / el_w;
    let sy = pixel_height as f32 / el_h;
    let lines = match crate::hocr::parse_hocr(hocr) {
        Ok(lines) => lines,
        Err(e) => {
            warn_log!("Glyph font: hOCR for text alignment did not parse: {}", e);
            return Ok(());
        }
    };
    let words: Vec<crate::encoding::glyphfont::TextWord> = lines
        .iter()
        .flat_map(|line| line.words.iter())
        .filter(|w| !w.text.trim().is_empty())
        .map(|w| crate::encoding::glyphfont::TextWord {
            text: w.text.clone(),
            x0: (w.x - el_x) * sx,
            y0: (w.y - el_y) * sy,
            x1: (w.x + w.width - el_x) * sx,
            y1: (w.y + w.height - el_y) * sy,
        })
        .collect();
    if words.is_empty() {
        return Ok(());
    }
    session.record_text(Arc::make_mut(runs), &words)
}

async fn encode_base_layer_fused(
    rgb_image: Arc<RgbImage>,
    bin_options: BinarizationOptions,
    width: usize,
    height: usize,
    config: &PipelineConfig,
    page_index: usize,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<crate::accumulator::ContentType> {
    use crate::accumulator::ContentType;
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        Jbig2Settings,
    };

    let encoding_start = std::time::Instant::now();

    if config.text_format() == crate::pipeline::config::TRUETYPING {
        let session = glyph_session
            .ok_or_else(|| anyhow!("glyphfont text format selected without a glyph session"))?;
        let encode_sem = crate::pipeline::helper_functions::get_encode_semaphore();
        let permit = match encode_sem {
            Some(sem) => Some(sem.acquire_owned().await.ok()),
            None => None,
        };
        let dpi = crate::encoding::straighten::analysis_dpi(height);
        let runs = crate::runtime_stats::spawn_blocking_stage(
            crate::runtime_stats::Stage::Encode,
            move || {
                crate::color::binarization::binarize_image_raw_with(
                    rgb_image.as_raw(),
                    width,
                    height,
                    &bin_options,
                    |binarized| session.process_page_pixels(binarized, width, height, dpi),
                )
            },
        )
        .await
        .map_err(|e| anyhow!("Fused glyph extraction task panicked: {}", e))??;
        drop(permit);
        crate::perf_log!(
            encoding_start,
            "[PROFILING] Page {} fused binarize+glyph extraction completed ({} glyphs)",
            page_index + 1,
            runs.glyph_count
        );
        return Ok(ContentType::GlyphText {
            runs: Arc::new(runs),
            pixel_width: width as u32,
            pixel_height: height as u32,
        });
    }

    let jbig2_mode = config.jbig2_mode();
    let (encoding_settings, base_format) = match config.text_format() {
        "jbig2" => (
            EncodingSettings::Jbig2(Jbig2Settings {
                pdf_fragment_mode: true,
                mode: jbig2_mode,
                use_jbig2_halftone_segments: false,
            }),
            "jbig2",
        ),
        "ccitt4" => (EncodingSettings::Ccitt4, "ccitt"),
        other => {
            return Err(anyhow!(
                "fused encode path does not support text format '{}'",
                other
            ));
        }
    };

    let encode_sem = crate::pipeline::helper_functions::get_encode_semaphore();
    let permit = match encode_sem {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };

    let text_format = config.text_format().to_string();

    let encoding_result = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || {
            crate::color::binarization::binarize_image_raw_with(
                rgb_image.as_raw(),
                width,
                height,
                &bin_options,
                |binarized| {
                    if crate::bbox_trace::enabled() {
                        let dark = binarized.iter().filter(|&&b| b <= 128).count();
                        let light = binarized.len().saturating_sub(dark);
                        eprintln!(
                            "PAGE {} fused_binarized dark={} light={} total={}",
                            page_index,
                            dark,
                            light,
                            binarized.len()
                        );
                    }
                    let buffer = LegeImageBuffer {
                        data: binarized,
                        width: width as u32,
                        height: height as u32,
                        channels: 1u8,
                    };
                    EncodingManager::encode(&buffer, &encoding_settings)
                        .map_err(|e| anyhow!("Encoding failed for format {}: {}", text_format, e))
                },
            )
        },
    )
    .await
    .map_err(|e| anyhow!("Fused encoding task panicked: {}", e))??;

    drop(permit);

    match encoding_result {
        EncodingResult::Standard(data) => {
            if data.is_empty() {
                return Err(anyhow!(
                    "Encoder returned empty data for {}x{} image",
                    width,
                    height
                ));
            }

            crate::perf_log!(
                encoding_start,
                "[PROFILING] Page {} {} fused binarize+encode completed",
                page_index + 1,
                base_format
            );

            Ok(ContentType::EncodedImage {
                data: Arc::from(data),
                pixel_width: width as u32,
                pixel_height: height as u32,
                format: base_format.to_string(),
            })
        }
        EncodingResult::Jbig2WithGlobals {
            page_data,
            global_data,
        } => {
            if base_format != "jbig2" {
                return Err(anyhow!(
                    "Non-JBIG2 text mode returned JBIG2 payload (Jbig2WithGlobals variant)"
                ));
            }
            if page_data.is_empty() {
                return Err(anyhow!(
                    "Encoder returned empty data for {}x{} image",
                    width,
                    height
                ));
            }
            Ok(ContentType::Jbig2ImageWithGlobals {
                page_data: Arc::from(page_data),
                global_data: Arc::from(global_data),
                pixel_width: width as u32,
                pixel_height: height as u32,
            })
        }
    }
}

fn dimensions_for_device_height(width: u32, height: u32, target_height: u32) -> u32 {
    if height == 0 {
        return width.max(1);
    }
    ((f64::from(width) * f64::from(target_height.max(1)) / f64::from(height)).round() as u32).max(1)
}

pub(crate) async fn encode_base_layer_for_jpeg_mode(
    image: Arc<RgbImage>,
    config: &PipelineConfig,
    page_index: usize,
) -> Result<crate::accumulator::ContentType> {
    use crate::accumulator::ContentType;
    use crate::encoding::{
        EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
        JpegSettings,
    };

    let encoding_start = std::time::Instant::now();

    let width = image.width();
    let height = image.height();
    let image_data = Arc::clone(&image);
    let jpeg_compat = config.jpeg_compat();
    let high_quality = config.high_quality_output();
    let device_box = (
        config
            .target_width()
            .unwrap_or_else(|| dimensions_for_device_height(width, height, config.target_height())),
        config.target_height().max(1),
    );

    let encode_sem = crate::pipeline::helper_functions::get_encode_semaphore();
    let permit = match encode_sem {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };

    let (data, format) = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || {
            let buffer = LegeImageBuffer {
                data: image_data.as_raw(),
                width,
                height,
                channels: 3u8,
            };
            let (settings, fmt) = if jpeg_compat {
                (
                    EncodingSettings::Jpeg(JpegSettings {
                        quality: crate::pipeline::quality_policy::full_page_jpeg_compat(
                            high_quality,
                        ),
                        baseline: true,
                        optimized: true,
                        downsample: false,
                    }),
                    "jpeg",
                )
            } else {
                let q = crate::pipeline::helper_functions::jp2_quality(high_quality);
                (
                    EncodingSettings::Jp2Display(crate::encoding::Jp2DisplaySettings {
                        max_width: device_box.0,
                        max_height: device_box.1,
                        floor: crate::pipeline::quality_policy::full_page_jp2_floor(high_quality),
                        fallback_quality: q,
                    }),
                    "jp2",
                )
            };
            let result = EncodingManager::encode(&buffer, &settings)
                .map_err(|e| anyhow!("Full-page encoding failed: {}", e))?;
            match result {
                EncodingResult::Standard(data) => Ok((data, fmt.to_string())),
                _ => Err(anyhow!("Unexpected encoding result type for full-page")),
            }
        },
    )
    .await
    .map_err(|e| anyhow!("Full-page encoding task panicked: {}", e))??;

    drop(permit);

    if data.is_empty() {
        return Err(anyhow!(
            "Full-page encoder returned empty data for {}x{} image",
            width,
            height
        ));
    }

    crate::perf_log!(
        encoding_start,
        "[PROFILING] Page {} full-page encoding completed",
        page_index + 1
    );

    let (pixel_width, pixel_height) =
        crate::pipeline::helper_functions::encoded_region_dimensions(&data, &format, width, height);

    Ok(ContentType::EncodedImage {
        data: std::sync::Arc::from(data),
        pixel_width,
        pixel_height,
        format,
    })
}

#[cfg(any())]
struct AnalysisPreparedPage {
    page_index: usize,
    analysis_image: RgbImage,
    pixel_bounds: Option<crate::margin::ContentBounds>,
}

#[cfg(any())]
struct AnalysisPageResult {
    page_index: usize,
    page_width: u32,
    page_height: u32,
    detections: Vec<crate::engine::Detection>,
    pixel_bounds: Option<crate::margin::ContentBounds>,
}

#[cfg(any())]
fn prepare_analysis_page(
    page_idx: usize,
    original_image: RgbImage,
    config: Arc<PipelineConfig>,
) -> AnalysisPreparedPage {
    const ANALYSIS_WIDTH: u32 = 640;

    let aspect_ratio = original_image.width() as f32 / original_image.height() as f32;
    let analysis_height = (ANALYSIS_WIDTH as f32 / aspect_ratio).round() as u32;
    let params = crate::resize::ResizeParams {
        target_width: ANALYSIS_WIDTH,
        target_height: analysis_height,
        method: crate::resize::ResizeMethod::Bell,
        letterbox: false,
        border_value: 0.0,
        swap_rb: false,
    };

    let analysis_image = match crate::resize::resize_bytes(
        original_image.as_raw(),
        original_image.width(),
        original_image.height(),
        &params,
        3,
    )
    .ok()
    .and_then(|bytes| RgbImage::from_raw(ANALYSIS_WIDTH, analysis_height, bytes))
    {
        Some(img) => img,
        None => {
            warn_log!(
                "Page {}: resize for margin analysis failed or produced wrong dimensions; using original.",
                page_idx
            );
            original_image
        }
    };

    let pixel_bounds = compute_pixel_bounds_for_margin(&analysis_image, &config);

    AnalysisPreparedPage {
        page_index: page_idx,
        analysis_image,
        pixel_bounds,
    }
}

#[cfg(any())]
fn build_margin_analysis_future(
    inference_handle: Option<Arc<crate::pipeline::inference::InferenceHandle>>,
    prepared: AnalysisPreparedPage,
    config: Arc<PipelineConfig>,
) -> BoxFuture<'static, Result<AnalysisPageResult>> {
    Box::pin(async move {
        let AnalysisPreparedPage {
            page_index,
            analysis_image,
            pixel_bounds,
        } = prepared;

        let mut detections = if config.layout_detection_enabled_for_page(page_index) {
            if let Some(handle) = inference_handle {
                let spec = config.inference_resize_spec();
                let inference_img = build_inference_image(&analysis_image, &spec)
                    .unwrap_or_else(|_| analysis_image.clone());

                handle
                    .detect(page_index, Arc::new(inference_img))
                    .await
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        crate::pipeline::policies::remap_detections_to_page(
            &mut detections,
            analysis_image.width(),
            analysis_image.height(),
            &config,
        );

        Ok(AnalysisPageResult {
            page_index,
            page_width: analysis_image.width(),
            page_height: analysis_image.height(),
            detections,
            pixel_bounds,
        })
    })
}

#[cfg(any())]
async fn perform_document_analysis(
    source: Arc<dyn PageSource>,
    config: Arc<PipelineConfig>,
    inference_handle: Option<Arc<crate::pipeline::inference::InferenceHandle>>,
    total_pages: usize,
    page_range: std::ops::Range<usize>,
    progress_tracker: &ProgressTracker,
) -> Result<(DocumentMarginAnalysis, Vec<CachedDetections>)> {
    info_log!("[Margin-Analysis] Phase 1: Analyzing document margins (Low-Res Pass)...");
    progress_tracker.update(crate::progress::ProcessingStatus::MarginPass1Analyzing);

    let mut margin_inputs = Vec::new();
    let mut detection_cache = vec![CachedDetections::Missing; source.page_count()];
    let analysis_infer_concurrency = 1usize;
    let mut pending: FuturesUnordered<BoxFuture<'static, Result<AnalysisPageResult>>> =
        FuturesUnordered::new();

    let push_completed = |result: AnalysisPageResult,
                          margin_inputs: &mut Vec<PageMarginInput>,
                          detection_cache: &mut Vec<CachedDetections>| {
        margin_inputs.push(PageMarginInput {
            page_index: result.page_index,
            page_width: result.page_width,
            page_height: result.page_height,
            detections: result.detections.clone(),
            pixel_bounds: result.pixel_bounds,
        });

        if result.page_index < detection_cache.len() {
            detection_cache[result.page_index] = CachedDetections::Present {
                detections: result.detections,
                page_width: result.page_width,
                page_height: result.page_height,
            };
        }
    };

    for (idx, page_idx) in page_range.enumerate() {
        let source_page = match source.load_page(page_idx).await {
            Ok(source_page) => source_page,
            Err(e) => {
                warn_log!(
                    "Page {}: Failed to load during margin analysis: {}. Skipping page for margin analysis.",
                    page_idx,
                    e
                );
                margin_inputs.push(PageMarginInput {
                    page_index: page_idx,
                    page_width: 0,
                    page_height: 0,
                    detections: Vec::new(),
                    pixel_bounds: None,
                });
                progress_tracker.publish_margin_progress(
                    margin_inputs.len().min(total_pages),
                    margin_inputs.len().min(total_pages),
                    0,
                    total_pages,
                );
                continue;
            }
        };

        let config_clone = config.clone();
        let prepared = crate::runtime_stats::spawn_blocking(move || {
            prepare_analysis_page(page_idx, source_page.image, config_clone)
        })
        .await
        .map_err(|e| anyhow!("Margin-analysis prep task panicked: {}", e))?;

        pending.push(build_margin_analysis_future(
            inference_handle.clone(),
            prepared,
            config.clone(),
        ));

        while pending.len() >= analysis_infer_concurrency {
            if let Some(result) = pending.next().await {
                push_completed(result?, &mut margin_inputs, &mut detection_cache);
                progress_tracker.publish_margin_progress(
                    margin_inputs.len().min(total_pages),
                    margin_inputs.len().min(total_pages),
                    0,
                    total_pages,
                );
            }
        }

        if idx % 2 == 0 || idx == total_pages - 1 {
            let analyzed = margin_inputs.len() + pending.len();
            progress_tracker.publish_margin_progress(
                analyzed.min(total_pages),
                margin_inputs.len().min(total_pages),
                0,
                total_pages,
            );
        }
    }

    while let Some(result) = pending.next().await {
        push_completed(result?, &mut margin_inputs, &mut detection_cache);
        progress_tracker.publish_margin_progress(
            margin_inputs.len().min(total_pages),
            margin_inputs.len().min(total_pages),
            0,
            total_pages,
        );
    }

    margin_inputs.sort_by_key(|input| input.page_index);

    info_log!(
        "[Margin-Analysis] Calculating document-wide baseline from {} pages...",
        margin_inputs.len()
    );
    let analysis = crate::margin::analyze_document_margins(
        &margin_inputs,
        &config,
        config.margin_settings(),
        config.crop_footnotes(),
    );

    if let Some(reason) = &analysis.setting_override_reason {
        progress_tracker.update(crate::progress::ProcessingStatus::FootnotesDetected {
            message: reason.clone(),
        });
    }

    let summary = format!(
        "Baseline margins established from {} pages. Effective setting: {:?}",
        margin_inputs.len(),
        analysis.effective_margin_setting
    );
    progress_tracker.update(crate::progress::ProcessingStatus::MarginAnalysisSummary { summary });

    Ok((analysis, detection_cache))
}

struct PageOwnedJobOutput {
    hocr_page: Option<crate::pipeline::epub_pipeline::SpooledHocrPage>,
    toc: crate::toc::PageTocData,
}

struct PlannedPdfContext {
    page: Arc<exprim::CompiledDocumentPage>,
    plan: exprim::PageOutputPlan,
    preserved_mask: Option<exprim::PreservedJbig2Smask>,
    output_width: u32,
    output_height: u32,
    analysis_image: RgbImage,
    original_width_pts: f32,
    original_height_pts: f32,
}

fn dimensions_for_geometry(
    geometry: exprim::PageGeometry,
    target_height: u32,
    target_width: Option<u32>,
) -> (u32, u32) {
    if let Some(width) = target_width {
        return (width.max(1), target_height.max(1));
    }
    let width = (geometry.display_width() * f64::from(target_height.max(1))
        / geometry.display_height().max(f64::EPSILON))
    .round()
    .clamp(1.0, f64::from(u32::MAX)) as u32;
    (width, target_height.max(1))
}

async fn prepare_planned_pdf_page(
    session: Arc<exprim::RenderSession>,
    config: Arc<PipelineConfig>,
    page_index: usize,
    cancellation: exprim::CancellationToken,
) -> Result<Option<PlannedPdfContext>> {
    if config.text_format() == "jpeg" || should_preserve_cover_page(page_index, &config) {
        return Ok(None);
    }
    crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Render, move || {
        let t_prepare = std::time::Instant::now();
        let geometry = session
            .page_geometry(page_index as u32)
            .map_err(|error| anyhow!("page geometry failed: {error}"))?;
        let (output_width, output_height) =
            dimensions_for_geometry(geometry, config.target_height(), config.target_width());
        let page = session
            .compile_cancellable(page_index as u32, Some(&cancellation))
            .map_err(|error| anyhow!("page compile failed: {error}"))?;
        crate::perf_log!(
            t_prepare,
            "[PROFILING] Page {} planned compile",
            page_index + 1
        );
        let t_mask = std::time::Instant::now();
        let preserved_mask = session
            .preserved_jbig2_smask(&page, output_width, output_height, Some(&cancellation))
            .map_err(|error| anyhow!("preserved JBIG2 SMask preparation failed: {error}"))?;
        crate::perf_log!(
            t_mask,
            "[PROFILING] Page {} planned preserved-mask probe",
            page_index + 1
        );
        if preserved_mask.is_none()
            && (config.is_mrc_mode() || (config.dither_images() && !config.keep_original_images()))
        {
            return Ok(None);
        }
        let mut plan = crate::pipeline::page_output_plan::plan_page_output(
            &config,
            crate::pipeline::page_output_plan::PagePlanInput {
                output_width,
                output_height,
                gray_suitability: crate::pipeline::page_output_plan::planned_gray_suitability(
                    &config,
                    preserved_mask.is_some(),
                    page.gray_suitability(),
                ),
            },
        );
        if !crate::pipeline::page_output_plan::planned_base_is_supported(
            &config,
            preserved_mask.is_some(),
            plan.base.product.format,
        ) {
            return Ok(None);
        }
        let t_analysis = std::time::Instant::now();
        let analysis_image = if let Some(target) = plan.analysis.take() {
            let rendered = session
                .render_in_place_with_report(&page, &target.product, Some(&cancellation))
                .map_err(|error| anyhow!("analysis render failed: {error}"))?;
            if rendered.report.dropped_images > 0 {
                crate::pagerender::log_render_report(
                    page_index as u32,
                    "analysis",
                    &rendered.report,
                );
            }
            let exprim::RasterPlane::Rgb8(surface) = rendered.plane else {
                return Err(anyhow!("analysis target returned a non-RGB plane"));
            };
            RgbImage::from_raw(surface.width, surface.height, surface.as_bytes().to_vec())
                .ok_or_else(|| anyhow!("analysis RGB surface was truncated"))?
        } else {
            RgbImage::from_pixel(1, 1, image::Rgb([255, 255, 255]))
        };
        crate::perf_log!(
            t_analysis,
            "[PROFILING] Page {} planned analysis render",
            page_index + 1
        );
        Ok(Some(PlannedPdfContext {
            page,
            plan,
            preserved_mask,
            output_width,
            output_height,
            analysis_image,
            original_width_pts: geometry.display_width() as f32,
            original_height_pts: geometry.display_height() as f32,
        }))
    })
    .await
    .map_err(|error| anyhow!("planned PDF preparation task panicked: {error}"))?
}

fn scale_detections_to_output(
    inference_data: &PdfInferenceData,
    output_width: u32,
    output_height: u32,
) -> Vec<crate::engine::Detection> {
    crate::bbox_trace!(
        "PAGE {} planned raw detections={} inference={}x{} page_space={}",
        inference_data.rendered.index,
        inference_data.inference_result.detections.len(),
        inference_data.rendered.inference_image.width(),
        inference_data.rendered.inference_image.height(),
        inference_data.inference_result.detections_are_page_space
    );
    if crate::bbox_trace::enabled() {
        for detection in &inference_data.inference_result.detections {
            eprintln!(
                "  PAGE {} planned raw {} bbox={:?} conf={:.2}",
                inference_data.rendered.index,
                crate::types::detection_label(detection),
                detection.bbox,
                detection.confidence
            );
        }
    }
    let (source_width, source_height) = if inference_data.inference_result.detections_are_page_space
    {
        (
            inference_data.rendered.high_res_image.width(),
            inference_data.rendered.high_res_image.height(),
        )
    } else {
        (
            inference_data.rendered.inference_image.width(),
            inference_data.rendered.inference_image.height(),
        )
    };
    let sx = output_width as f32 / source_width.max(1) as f32;
    let sy = output_height as f32 / source_height.max(1) as f32;
    let mut detections = inference_data.inference_result.detections.clone();
    for detection in &mut detections {
        detection.scale_bbox(sx, sy);
    }
    merge_overlapping_image_detections(
        &mut detections,
        &crate::types::LABEL_CLASSIFIER,
        output_width,
        output_height,
    );
    let all_detections = detections.clone();
    detections.retain(|detection| {
        !image_detection_overlaps_substantive_text(
            detection,
            &all_detections,
            &crate::types::LABEL_CLASSIFIER,
        )
    });
    detections
}

#[cfg(test)]
mod image_detection_policy_tests {
    use super::*;
    use crate::types::ContentCategory;

    fn detection(
        class_id: i32,
        category: ContentCategory,
        bbox: [f32; 4],
    ) -> crate::engine::Detection {
        crate::engine::Detection {
            class_id,
            class_name: None,
            confidence: 0.9,
            bbox,
            category,
            context: None,
        }
    }

    #[test]
    fn planned_path_keeps_model_image_label_even_for_bilevel_pixels() {
        let image = Arc::new(RgbImage::from_fn(100, 100, |x, _| {
            if x % 2 == 0 {
                image::Rgb([0, 0, 0])
            } else {
                image::Rgb([255, 255, 255])
            }
        }));
        let rendered = RenderedPageData {
            index: 0,
            high_res_image: image.clone(),
            inference_image: image.clone(),
            layout_detection_enabled: true,
            original_width_pts: 100.0,
            original_height_pts: 100.0,
        };
        let inference_result = InferenceResult {
            index: 0,
            high_res_image: image.clone(),
            inference_image: image,
            detections: vec![detection(
                1,
                ContentCategory::Image,
                [10.0, 10.0, 90.0, 90.0],
            )],
            text_layer: None,
            detections_are_page_space: false,
            original_width_pts: 100.0,
            original_height_pts: 100.0,
            has_no_detections: false,
        };
        let detections = scale_detections_to_output(
            &PdfInferenceData {
                rendered,
                inference_result,
            },
            200,
            200,
        );
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].bbox, [20.0, 20.0, 180.0, 180.0]);
    }

    #[test]
    fn planned_path_still_drops_image_box_over_substantive_text() {
        let image = Arc::new(RgbImage::from_pixel(100, 100, image::Rgb([255, 255, 255])));
        let rendered = RenderedPageData {
            index: 0,
            high_res_image: image.clone(),
            inference_image: image.clone(),
            layout_detection_enabled: true,
            original_width_pts: 100.0,
            original_height_pts: 100.0,
        };
        let inference_result = InferenceResult {
            index: 0,
            high_res_image: image.clone(),
            inference_image: image,
            detections: vec![
                detection(1, ContentCategory::Image, [10.0, 10.0, 90.0, 90.0]),
                detection(2, ContentCategory::Text, [20.0, 20.0, 80.0, 80.0]),
            ],
            text_layer: None,
            detections_are_page_space: false,
            original_width_pts: 100.0,
            original_height_pts: 100.0,
            has_no_detections: false,
        };
        let detections = scale_detections_to_output(
            &PdfInferenceData {
                rendered,
                inference_result,
            },
            100,
            100,
        );
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].category, ContentCategory::Text);
    }
}

fn compact_gray_surface(surface: exprim::GraySurface) -> Result<Vec<u8>> {
    let width = surface.width as usize;
    let height = surface.height as usize;
    if surface.stride == width && surface.pixels.len() == width.saturating_mul(height) {
        return Ok(surface.pixels.to_vec());
    }
    let mut compact = Vec::with_capacity(width.saturating_mul(height));
    for row in 0..height {
        let start = row.saturating_mul(surface.stride);
        let end = start.saturating_add(width);
        compact.extend_from_slice(
            surface
                .pixels
                .get(start..end)
                .ok_or_else(|| anyhow!("truncated Gray8 row {row}"))?,
        );
    }
    Ok(compact)
}

fn compact_rgb_surface(surface: exprim::RgbSurface) -> Result<Vec<u8>> {
    let row_bytes = (surface.width as usize).saturating_mul(3);
    let height = surface.height as usize;
    let bytes = surface.as_bytes();
    if surface.stride == row_bytes && bytes.len() == row_bytes.saturating_mul(height) {
        return Ok(bytes.to_vec());
    }
    let mut compact = Vec::with_capacity(row_bytes.saturating_mul(height));
    for row in 0..height {
        let start = row.saturating_mul(surface.stride);
        let end = start.saturating_add(row_bytes);
        compact.extend_from_slice(
            bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("truncated Rgb8 row {row}"))?,
        );
    }
    Ok(compact)
}

fn gray_to_rgb_image(gray: &[u8], width: u32, height: u32) -> Result<RgbImage> {
    let mut rgb = Vec::with_capacity(gray.len().saturating_mul(3));
    for &pixel in gray {
        rgb.extend_from_slice(&[pixel, pixel, pixel]);
    }
    RgbImage::from_raw(width, height, rgb).ok_or_else(|| anyhow!("failed to expand Gray8 to RGB"))
}

fn mask_planned_regions(
    base: &mut [u8],
    channels: usize,
    mut working_coverage: Option<&mut [u8]>,
    regions: &[exprim::RegionTarget],
    width: u32,
    height: u32,
) {
    const PAD: u32 = 3;
    for target in regions {
        let Some(crop) = target.product.crop else {
            continue;
        };
        let x1 = (crop.x.max(0) as u32).saturating_sub(PAD);
        let y1 = (crop.y.max(0) as u32).saturating_sub(PAD);
        let x2 = (crop.x.max(0) as u32 + crop.width + PAD).min(width);
        let y2 = (crop.y.max(0) as u32 + crop.height + PAD).min(height);
        for y in y1..y2 {
            let start = y as usize * width as usize + x1 as usize;
            let end = y as usize * width as usize + x2 as usize;
            base[start * channels..end * channels].fill(255);
            if let Some(coverage) = working_coverage.as_deref_mut() {
                coverage[start..end].fill(0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn process_planned_pdf_products(
    config: Arc<PipelineConfig>,
    document_session: Arc<exprim::RenderSession>,
    page_index: usize,
    page_start: usize,
    page: Arc<exprim::CompiledDocumentPage>,
    plan: exprim::PageOutputPlan,
    preserved_mask: Option<exprim::PreservedJbig2Smask>,
    detections: Vec<crate::engine::Detection>,
    cancellation: exprim::CancellationToken,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<ProcessedPage> {
    let base_product = plan.base.product;
    let render_session = document_session.clone();
    let render_page = page.clone();
    let render_cancellation = cancellation.clone();
    let t_base = std::time::Instant::now();
    let base_rendered = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Render,
        move || {
            render_session.render_in_place_with_report(
                &render_page,
                &base_product,
                Some(&render_cancellation),
            )
        },
    )
    .await
    .map_err(|error| anyhow!("page base render task panicked: {error}"))?
    .map_err(|error| anyhow!("page base render failed: {error}"))?;
    crate::pagerender::log_render_report(page_index as u32, "base", &base_rendered.report);
    let base_plane = base_rendered.plane;
    crate::perf_log!(
        t_base,
        "[PROFILING] Page {} planned base render",
        page_index + 1
    );
    let (width, height, mut base, channels) = match base_plane {
        exprim::RasterPlane::Gray8(surface) => (
            surface.width,
            surface.height,
            compact_gray_surface(surface)?,
            1usize,
        ),
        exprim::RasterPlane::Rgb8(surface) if preserved_mask.is_some() => (
            surface.width,
            surface.height,
            compact_rgb_surface(surface)?,
            3usize,
        ),
        exprim::RasterPlane::Rgb8(_) => {
            return Err(anyhow!(
                "planned path received an RGB base without a preserved source mask"
            ));
        }
    };
    let mut working_coverage = preserved_mask
        .as_ref()
        .map(|mask| compact_gray_surface(mask.working_coverage.clone()))
        .transpose()?;
    let uses_preserved_mask = working_coverage.is_some();
    mask_planned_regions(
        &mut base,
        channels,
        working_coverage.as_deref_mut(),
        &plan.regions,
        width,
        height,
    );
    checkpoint(&cancellation, "after base region masking")?;
    let binarized = if let Some(coverage) = working_coverage.as_ref() {
        if channels == 1 {
            let mut clean_options = crate::clean_gray::CleanOptions::production_for_height(
                height as usize,
                config.invert_input(),
            );
            clean_options.halo = None;
            if let Ok(cleaned) = crate::clean_gray::clean_gray_page(
                &base,
                width as usize,
                height as usize,
                &clean_options,
            ) {
                base = cleaned.pixels;
            }
        }
        coverage
            .iter()
            .map(|&opacity| if opacity >= 128 { 0 } else { 255 })
            .collect()
    } else {
        let options = crate::pipeline::policies::binarize_options_for(&config, false);
        let t_bin = std::time::Instant::now();
        let b = crate::color::binarization::binarize_gray(
            &base,
            width as usize,
            height as usize,
            &options,
        );
        crate::perf_log!(
            t_bin,
            "[PROFILING] Page {} planned binarize",
            page_index + 1
        );
        b
    };
    checkpoint(&cancellation, "after planned mask preparation")?;

    let native_text_transform = NativeTextTransform {
        source_width: width,
        source_height: height,
        correction: identity_margin_correction(),
    };
    let page_frame = page_frame_for_ocr(&config, &binarized, width as usize, height as usize);
    let quarter_turns = page_frame.map_or(0, |frame| frame.turns);
    let hocr_text = if config.enable_ocr() && config.slow_ocr_enabled() {
        if uses_preserved_mask {
            let ocr_image = if channels == 3 {
                RgbImage::from_raw(width, height, base.clone())
                    .ok_or_else(|| anyhow!("planned RGB base was truncated"))?
            } else {
                gray_to_rgb_image(&base, width, height)?
            };
            crate::ocr::slow::perform_slow_ocr(
                &ocr_image,
                &binarized,
                &detections,
                width,
                height,
                &config,
                page_index,
                page_frame,
            )
            .await?
        } else {
            let ocr_product = plan
                .ocr
                .as_ref()
                .ok_or_else(|| anyhow!("slow OCR plan did not render an OCR surface"))?
                .product;
            let render_session = document_session.clone();
            let render_page = page.clone();
            let render_cancellation = cancellation.clone();
            let ocr_rendered = crate::runtime_stats::spawn_blocking_stage(
                crate::runtime_stats::Stage::Render,
                move || {
                    render_session.render_in_place_with_report(
                        &render_page,
                        &ocr_product,
                        Some(&render_cancellation),
                    )
                },
            )
            .await
            .map_err(|error| anyhow!("page OCR render task panicked: {error}"))?
            .map_err(|error| anyhow!("page OCR render failed: {error}"))?;
            if ocr_rendered.report.dropped_images > 0 {
                crate::pagerender::log_render_report(
                    page_index as u32,
                    "ocr",
                    &ocr_rendered.report,
                );
            }
            let exprim::RasterPlane::Rgb8(surface) = ocr_rendered.plane else {
                return Err(anyhow!("slow OCR target returned a non-RGB plane"));
            };
            let ocr_image =
                RgbImage::from_raw(surface.width, surface.height, surface.as_bytes().to_vec())
                    .ok_or_else(|| anyhow!("OCR RGB surface was truncated"))?;
            crate::ocr::slow::perform_slow_ocr(
                &ocr_image,
                &[],
                &detections,
                width,
                height,
                &config,
                page_index,
                page_frame,
            )
            .await?
        }
    } else if config.enable_ocr() {
        let page_rgb = if channels == 3 {
            Some(
                RgbImage::from_raw(width, height, base.clone())
                    .ok_or_else(|| anyhow!("planned RGB base was truncated"))?,
            )
        } else {
            None
        };
        perform_ocr(
            &binarized,
            page_rgb.as_ref(),
            (channels == 1).then_some(base.as_slice()),
            width as usize,
            height as usize,
            &detections,
            &config,
            page_index,
            page_frame,
        )
        .await?
    } else {
        extract_pdf_text(
            Some(&document_session),
            page_index,
            width,
            height,
            &native_text_transform,
        )
        .await?
    };

    let mut elements = Vec::new();
    let t_regions = std::time::Instant::now();
    let region_count = plan.regions.len();
    for target in &plan.regions {
        checkpoint(&cancellation, "during planned region encoding")?;
        let Some(crop) = target.product.crop else {
            continue;
        };
        let region_product = target.product;
        let render_session = document_session.clone();
        let render_page = page.clone();
        let render_cancellation = cancellation.clone();
        let region_rendered = crate::runtime_stats::spawn_blocking_stage(
            crate::runtime_stats::Stage::Render,
            move || {
                render_session.render_in_place_with_report(
                    &render_page,
                    &region_product,
                    Some(&render_cancellation),
                )
            },
        )
        .await
        .map_err(|error| anyhow!("page region render task panicked: {error}"))?
        .map_err(|error| anyhow!("page region render failed: {error}"))?;
        if region_rendered.report.dropped_images > 0 {
            crate::pagerender::log_render_report(
                page_index as u32,
                "region",
                &region_rendered.report,
            );
        }
        let exprim::RasterPlane::Rgb8(surface) = region_rendered.plane else {
            continue;
        };
        let (encoded, format, pixel_width, pixel_height) =
            crate::pipeline::helper_functions::encode_region_image(
                surface.as_bytes(),
                surface.width,
                surface.height,
                *config.cover_format(),
                false,
                config.high_quality_output(),
                config.jpeg_compat(),
                Some((crop.width.max(1), crop.height.max(1))),
                crate::pipeline::quality_policy::RegionSize::of(
                    crop.width.max(1),
                    crop.height.max(1),
                    width,
                    height,
                ),
            )
            .await?;
        elements.push(crate::accumulator::ContentElement {
            x: crop.x.max(0) as f32,
            y: crop.y.max(0) as f32,
            width: crop.width as f32,
            height: crop.height as f32,
            content: crate::accumulator::ContentType::EncodedImage {
                data: Arc::from(encoded),
                pixel_width,
                pixel_height,
                format,
            },
        });
    }

    crate::perf_log!(
        t_regions,
        "[PROFILING] Page {} planned {} region encodes",
        page_index + 1,
        region_count
    );
    if let Some(mask) = preserved_mask {
        let coverage = working_coverage.expect("preserved mask has working coverage");
        let (background, foreground) = encode_preserved_mrc_base_layer(
            base,
            channels,
            coverage,
            width as usize,
            height as usize,
            &config,
            page_index,
            mask,
        )
        .await?;
        elements.insert(
            0,
            crate::accumulator::ContentElement {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                content: background,
            },
        );
        elements.insert(
            1,
            crate::accumulator::ContentElement {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                content: foreground,
            },
        );
    } else {
        let base = encode_base_layer(
            binarized,
            width as usize,
            height as usize,
            &config,
            page_index,
            glyph_session,
        )
        .await?;
        elements.insert(
            0,
            crate::accumulator::ContentElement {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                content: base,
            },
        );
    }

    let index = page_index.saturating_sub(page_start);
    let toc = if config.enable_auto_toc() {
        crate::toc::capture_page(&detections, hocr_text.as_deref(), index, width, height)
    } else {
        crate::toc::PageTocData::default()
    };

    Ok(ProcessedPage {
        index,
        width,
        height,
        elements,
        hocr_text,
        toc,
        quarter_turns,
    })
}

async fn abort_page_jobs(
    jobs: &mut tokio::task::JoinSet<Result<PageOwnedJobOutput>>,
    pdf_writer_task: &tokio::task::JoinHandle<Result<(), anyhow::Error>>,
    cancellation: &exprim::CancellationToken,
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
) {
    cancellation.cancel();
    pdf_writer_handle.abort();
    jobs.abort_all();
    pdf_writer_task.abort();
    while jobs.join_next().await.is_some() {}
    crate::runtime_stats::drain_blocking_workers_on_cancel("PDF page jobs").await;
}

async fn spool_hocr_page(
    processed_page: &ProcessedPage,
    hocr_spool_dir: Option<Arc<std::path::PathBuf>>,
) -> Result<Option<crate::pipeline::epub_pipeline::SpooledHocrPage>> {
    let (Some(hocr), Some(spool_dir)) = (
        processed_page
            .hocr_text
            .as_ref()
            .filter(|hocr| !hocr.trim().is_empty()),
        hocr_spool_dir,
    ) else {
        return Ok(None);
    };
    let path = spool_dir.join(format!("{:08}.hocr", processed_page.index));
    let bytes = hocr.as_bytes().to_vec();
    let write_path = path.clone();
    crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Writer, move || {
        std::fs::write(&write_path, bytes)
    })
    .await
    .map_err(|error| anyhow!("hOCR spool task panicked: {error}"))?
    .map_err(|error| anyhow!("failed to spool hOCR {}: {error}", path.display()))?;
    Ok(Some(crate::pipeline::epub_pipeline::SpooledHocrPage {
        page_index: processed_page.index,
        width_px: processed_page.width,
        height_px: processed_page.height,
        path,
    }))
}

fn planned_region_targets(
    detections: &[crate::engine::Detection],
    output_width: u32,
    output_height: u32,
    config: &PipelineConfig,
) -> Vec<exprim::RegionTarget> {
    let region_render_scale = if crate::pipeline::helper_functions::region_emits_jp2(
        *config.cover_format(),
        false,
        config.jpeg_compat(),
    ) {
        crate::pipeline::page_output_plan::JP2_REGION_RENDER_SCALE
    } else {
        1
    };
    let has_text = detections
        .iter()
        .any(|detection| crate::types::LABEL_CLASSIFIER.is_substantive_text(detection));
    detections
        .iter()
        .filter(|detection| crate::types::LABEL_CLASSIFIER.is_image_label(detection))
        .filter(|detection| {
            !(has_text
                && bbox_is_effectively_full_page(detection.bbox, output_width, output_height, 0.90))
        })
        .filter_map(|detection| {
            crate::pipeline::page_output_plan::region_target(
                detection.bbox,
                output_width,
                output_height,
                region_render_scale,
            )
        })
        .collect()
}

#[derive(Default)]
struct CollectedPageText {
    hocr_pages: Vec<crate::pipeline::epub_pipeline::SpooledHocrPage>,
    toc_candidates: Vec<crate::toc::TocCandidate>,
    toc_stats: Vec<crate::toc::PageTextStats>,
    metadata_candidates: Vec<crate::toc::MetadataCandidate>,
    printed_contents: Vec<String>,
}

impl CollectedPageText {
    fn add(&mut self, output: PageOwnedJobOutput) {
        if let Some(hocr_page) = output.hocr_page {
            self.hocr_pages.push(hocr_page);
        }
        self.toc_candidates.extend(output.toc.candidates);
        self.toc_stats.extend(output.toc.stats);
        self.metadata_candidates
            .extend(output.toc.metadata_candidates);
        self.printed_contents.extend(output.toc.printed_contents);
    }
}

async fn drive_page_jobs<Job>(
    pages: std::ops::Range<usize>,
    page_concurrency: usize,
    mut page_job: impl FnMut(usize) -> Job,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    pdf_writer_task: &tokio::task::JoinHandle<Result<(), anyhow::Error>>,
    cancellation: &exprim::CancellationToken,
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
) -> Result<CollectedPageText>
where
    Job: std::future::Future<Output = Result<PageOwnedJobOutput>> + Send + 'static,
{
    let mut jobs = tokio::task::JoinSet::new();
    let mut next_page = pages.start;
    let page_end = pages.end;
    let mut collected = CollectedPageText::default();

    while next_page < page_end || !jobs.is_empty() {
        while next_page < page_end && jobs.len() < page_concurrency {
            let page_index = next_page;
            next_page += 1;
            jobs.spawn(page_job(page_index));
        }

        tokio::select! {
            biased;
            signal = crate::pipeline::helper_functions::shutdown_signal(shutdown_rx) => {
                abort_page_jobs(&mut jobs, pdf_writer_task, cancellation, pdf_writer_handle).await;
                return Err(anyhow!("Processing cancelled: {}", signal.message.unwrap_or_else(|| "User requested cancellation".to_string())));
            }
            result = jobs.join_next(), if !jobs.is_empty() => {
                let output = finished_page_job(
                    result,
                    &mut jobs,
                    pdf_writer_task,
                    cancellation,
                    pdf_writer_handle,
                )
                .await?;
                collected.add(output);
            }
        }
    }
    Ok(collected)
}

async fn finished_page_job(
    result: Option<Result<Result<PageOwnedJobOutput>, tokio::task::JoinError>>,
    jobs: &mut tokio::task::JoinSet<Result<PageOwnedJobOutput>>,
    pdf_writer_task: &tokio::task::JoinHandle<Result<(), anyhow::Error>>,
    cancellation: &exprim::CancellationToken,
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
) -> Result<PageOwnedJobOutput> {
    match result {
        Some(Ok(Ok(output))) => Ok(output),
        Some(Ok(Err(error))) => {
            abort_page_jobs(jobs, pdf_writer_task, cancellation, pdf_writer_handle).await;
            Err(error)
        }
        Some(Err(error)) => {
            abort_page_jobs(jobs, pdf_writer_task, cancellation, pdf_writer_handle).await;
            Err(anyhow!("page job panicked: {error}"))
        }
        None => {
            cancellation.cancel();
            pdf_writer_handle.abort();
            pdf_writer_task.abort();
            Err(anyhow!("page job set ended unexpectedly"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_page_owned_job(
    source: Arc<dyn PageSource>,
    config: Arc<PipelineConfig>,
    inference_handle: Option<Arc<crate::pipeline::inference::InferenceHandle>>,
    document_session: Option<Arc<exprim::RenderSession>>,
    page_index: usize,
    page_start: usize,
    margin_analysis: Option<Arc<DocumentMarginAnalysis>>,
    detection_cache: Arc<Vec<CachedDetections>>,
    analysis_width: u32,
    cancellation: exprim::CancellationToken,
    pdf_writer_handle: crate::pipeline::PdfWriterHandle,
    collect_hocr: bool,
    render_count: Arc<AtomicUsize>,
    detect_count: Arc<AtomicUsize>,
    encode_count: Arc<AtomicUsize>,
    progress: ProgressTracker,
    total_pages: usize,
    layout_enabled: bool,
    memory_budget: Arc<Semaphore>,
    memory_budget_mb: usize,
    encoded_budget: Arc<Semaphore>,
    encoded_budget_mb: usize,
    hocr_spool_dir: Option<Arc<std::path::PathBuf>>,
    glyph_session: Option<Arc<GlyphFontSession>>,
) -> Result<PageOwnedJobOutput> {
    let (target_width, target_height) = crate::pipeline::source::configured_render_dims(&config);
    let charge = crate::pipeline::source::estimate_page_charge_mb(
        target_width,
        target_height,
        source.native_page_size(page_index),
        source.decodes_at_native_size(),
        memory_budget_mb,
    );
    if charge.oversized {
        crate::pipeline::source::note_oversized_page(page_index, &charge, memory_budget_mb);
    }
    let _memory_permit = memory_budget
        .clone()
        .acquire_many_owned(charge.acquire_mb)
        .await
        .map_err(|_| anyhow!("page memory admission semaphore closed"))?;
    let _memory_tracked = crate::runtime_stats::track_memory_bytes(
        crate::runtime_stats::MemoryGauge::PageWorkingSet,
        charge.acquire_mb as usize,
    );
    checkpoint(&cancellation, "before render")?;
    let planned_pdf = if margin_analysis.is_none() {
        match document_session.clone() {
            Some(session) => {
                prepare_planned_pdf_page(session, config.clone(), page_index, cancellation.clone())
                    .await?
            }
            None => None,
        }
    } else {
        None
    };
    let source_page = if let Some(planned) = &planned_pdf {
        crate::pipeline::source::SourcePage {
            image: planned.analysis_image.clone(),
            original_width_pts: planned.original_width_pts,
            original_height_pts: planned.original_height_pts,
        }
    } else {
        crate::runtime_stats::track_future(
            crate::runtime_stats::Stage::Render,
            source.load_page_cancellable(page_index, cancellation.clone()),
        )
        .await?
    };
    checkpoint(&cancellation, "after render")?;
    let (actual_width, actual_height) = match &planned_pdf {
        Some(planned) => (planned.output_width, planned.output_height),
        None => (source_page.image.width(), source_page.image.height()),
    };
    let top_up_mb = crate::pipeline::source::top_up_charge_mb(&charge, actual_width, actual_height);
    let (_memory_top_up, _memory_top_up_tracked) = if top_up_mb > 0 {
        let permit = memory_budget
            .acquire_many_owned(top_up_mb)
            .await
            .map_err(|_| anyhow!("page memory admission semaphore closed"))?;
        let tracked = crate::runtime_stats::track_memory_bytes(
            crate::runtime_stats::MemoryGauge::PageWorkingSet,
            top_up_mb as usize,
        );
        (Some(permit), Some(tracked))
    } else {
        (None, None)
    };

    crate::pipeline::set_standard_dimensions_once(
        source_page.image.width(),
        source_page.image.height(),
    );
    let high_res_image = Arc::new(source_page.image);
    let page_layout_enabled = config.layout_detection_enabled_for_page(page_index);
    let inference_image = if page_layout_enabled && planned_pdf.is_none() {
        let spec = config.inference_resize_spec();
        Arc::new(
            crate::pipeline::policies::build_inference_image(high_res_image.as_ref(), &spec)
                .unwrap_or_else(|_| (*high_res_image).clone()),
        )
    } else {
        Arc::clone(&high_res_image)
    };
    let rendered = RenderedPageData {
        index: page_index,
        high_res_image,
        inference_image,
        layout_detection_enabled: page_layout_enabled,
        original_width_pts: source_page.original_width_pts,
        original_height_pts: source_page.original_height_pts,
    };

    let rendered_val = render_count.fetch_add(1, Ordering::Relaxed) + 1;
    if layout_enabled {
        progress.publish_layout_progress(
            rendered_val,
            detect_count.load(Ordering::Relaxed),
            encode_count.load(Ordering::Relaxed),
            total_pages,
        );
    } else {
        progress.publish_no_layout_render_progress(rendered_val, total_pages);
    }

    checkpoint(&cancellation, "before layout inference")?;
    let inference_data =
        build_inference_future(inference_handle, rendered, detection_cache, analysis_width).await?;
    checkpoint(&cancellation, "after layout inference")?;

    let detected_val = detect_count.fetch_add(1, Ordering::Relaxed) + 1;
    if layout_enabled {
        progress.publish_layout_progress(
            render_count.load(Ordering::Relaxed),
            detected_val,
            encode_count.load(Ordering::Relaxed),
            total_pages,
        );
    }

    let text_session = glyph_session.clone();
    let mut processed_page =
        if let (Some(mut planned), Some(session)) = (planned_pdf, document_session.clone()) {
            let detections = scale_detections_to_output(
                &inference_data,
                planned.output_width,
                planned.output_height,
            );
            planned.plan.regions = if planned.preserved_mask.is_some() {
                Vec::new()
            } else {
                planned_region_targets(
                    &detections,
                    planned.output_width,
                    planned.output_height,
                    &config,
                )
            };
            let glyph_session =
                glyph_session.filter(|_| planned.page.bilevel_raster_height().is_none());
            process_planned_pdf_products(
                config,
                session,
                page_index,
                page_start,
                planned.page.clone(),
                planned.plan.clone(),
                planned.preserved_mask,
                detections,
                cancellation.clone(),
                glyph_session,
            )
            .await?
        } else {
            process_single_page(
                config,
                document_session,
                inference_data,
                page_start,
                margin_analysis,
                cancellation.clone(),
                glyph_session,
            )
            .await?
        };
    checkpoint(&cancellation, "before writer handoff")?;

    if let (Some(session), Some(hocr)) =
        (text_session.as_ref(), processed_page.hocr_text.as_deref())
    {
        record_glyph_text(session, &mut processed_page.elements, hocr)?;
    }

    let encoded_val = encode_count.fetch_add(1, Ordering::Relaxed) + 1;
    if layout_enabled {
        progress.publish_layout_progress(
            render_count.load(Ordering::Relaxed),
            detect_count.load(Ordering::Relaxed),
            encoded_val,
            total_pages,
        );
    } else {
        progress.publish_no_layout_progress(encoded_val, total_pages);
    }

    let hocr_page = if collect_hocr {
        spool_hocr_page(&processed_page, hocr_spool_dir).await?
    } else {
        None
    };
    let toc = processed_page.toc;
    let page = crate::accumulator::Page {
        width: processed_page.width as f32,
        height: processed_page.height as f32,
        elements: processed_page.elements,
        hocr_text: processed_page.hocr_text,
        index: processed_page.index,
        binarized: None,
        quarter_turns: processed_page.quarter_turns,
    };
    let output_index = page.index;
    let reservation = crate::pipeline::helper_functions::reserve_encoded_bytes(
        &encoded_budget,
        encoded_budget_mb,
        output_index,
        &page,
    )
    .await?;
    pdf_writer_handle
        .send_page(page, output_index, Some(reservation))
        .await?;

    Ok(PageOwnedJobOutput { hocr_page, toc })
}

fn skip_truetyping_for_bilevel_source(
    config: Arc<PipelineConfig>,
    document_session: Option<&Arc<exprim::RenderSession>>,
    page_start: usize,
    page_end: usize,
) -> Result<Arc<PipelineConfig>> {
    let Some(natural) = document_session
        .filter(|_| config.text_format() == crate::pipeline::config::TRUETYPING)
        .and_then(|session| bilevel_source_height(session, page_start, page_end))
    else {
        return Ok(config);
    };
    let mut kept = (*config).clone();
    kept.set_text_format("jbig2")?;
    info_log!(
        "[PDF-Parallel] The source's ink is already bilevel ({} px): truetyping is skipped and the text stays JBIG2",
        natural
    );
    Ok(Arc::new(kept))
}

async fn forward_source_outline(
    session: Arc<exprim::RenderSession>,
    pages: std::ops::Range<usize>,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    cancellation: &exprim::CancellationToken,
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
    pdf_writer_task: &tokio::task::JoinHandle<Result<(), anyhow::Error>>,
) -> Result<(
    exprim::DocumentMetadata,
    Vec<lege_pdf_write::outline::OutlineItem>,
)> {
    let mut outline_task = crate::runtime_stats::spawn_blocking(move || {
        (
            exprim::extract_outline(&session),
            exprim::extract_metadata(&session),
        )
    });
    let (bookmarks, metadata) = tokio::select! {
        result = &mut outline_task => {
            result.map_err(|error| anyhow!("Outline extraction task panicked: {error}"))?
        }
        signal = crate::pipeline::helper_functions::shutdown_signal(shutdown_rx) => {
            cancellation.cancel();
            outline_task.abort();
            pdf_writer_handle.abort();
            pdf_writer_task.abort();
            crate::runtime_stats::drain_blocking_workers_on_cancel("outline extraction").await;
            let message = signal.message
                .unwrap_or_else(|| "User requested cancellation".to_string());
            return Err(anyhow!("Processing cancelled during outline extraction: {message}"));
        }
    };
    if bookmarks.is_empty() {
        return Ok((metadata, Vec::new()));
    }
    let source_to_output = pages
        .enumerate()
        .map(|(output, source)| (source, output))
        .collect();
    let source_outline =
        crate::pipeline::helper_functions::bookmarks_to_outline(&bookmarks, &source_to_output);
    pdf_writer_handle
        .send_bookmarks(bookmarks, source_to_output)
        .await?;
    Ok((metadata, source_outline))
}

async fn send_glyph_fonts(
    session: &Arc<GlyphFontSession>,
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
) -> Result<()> {
    let (pages, glyphs, occurrences, residual) = session.stats();
    info_log!(
        "[PDF-Parallel] Glyph font: {} pages, {} distinct glyphs, {} occurrences, {} specks dropped{}",
        pages,
        glyphs,
        occurrences,
        session.specks(),
        if residual > 0 {
            format!(", {} components kept as raster residual", residual)
        } else {
            String::new()
        }
    );
    if occurrences == 0 {
        return Ok(());
    }
    let builder = Arc::clone(session);
    let fonts = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || builder.build_embedded_fonts(),
    )
    .await
    .map_err(|e| anyhow!("glyph font build task panicked: {}", e))??;
    let (_, distinct, _, _) = session.stats();
    let bytes: usize = fonts.iter().map(|font| font.data.len()).sum();
    info_log!(
        "[PDF-Parallel] Glyph font program: {} bytes over {} font(s), {} distinct shapes after merging, {} glyph ids mapped to text",
        bytes,
        fonts.len(),
        distinct,
        session.mapped_glyphs()
    );
    pdf_writer_handle.send_glyph_fonts(fonts).await?;
    Ok(())
}

async fn package_epub_sidecar(
    epub_path: std::path::PathBuf,
    hocr_pages: Vec<crate::pipeline::epub_pipeline::SpooledHocrPage>,
    accepted_outline: Vec<lege_pdf_write::outline::OutlineItem>,
    cancellation: &exprim::CancellationToken,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
) -> Result<()> {
    let title = epub_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Document")
        .to_string();
    info_log!(
        "[PDF-Parallel] Assembling EPUB sidecar from existing OCR: {}",
        epub_path.display()
    );
    let sidecar_cancellation = cancellation.clone();
    let packaging_cancellation = sidecar_cancellation.clone();
    let mut sidecar_task = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Writer,
        move || {
            crate::pipeline::epub_pipeline::build_epub_from_spooled_hocr_pages_with_outline_cancellable(
                &hocr_pages,
                &title,
                &epub_path,
                &accepted_outline,
                Some(&packaging_cancellation),
            )
        },
    );
    tokio::select! {
        result = &mut sidecar_task => {
            result.map_err(|e| anyhow!("EPUB sidecar task panicked: {}", e))??;
        }
        signal = crate::pipeline::helper_functions::shutdown_signal(shutdown_rx) => {
            sidecar_cancellation.cancel();
            sidecar_task.abort();
            crate::runtime_stats::drain_blocking_workers_on_cancel("EPUB sidecar packaging")
                .await;
            let message = signal.message
                .unwrap_or_else(|| "User requested cancellation".to_string());
            return Err(anyhow!("Processing cancelled during EPUB sidecar packaging: {message}"));
        }
    }
    Ok(())
}

fn create_hocr_spool(output_path: &Path) -> Result<tempfile::TempDir> {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    tempfile::Builder::new()
        .prefix(".lege-hocr-")
        .tempdir_in(parent)
        .map_err(|error| anyhow!("failed to create hOCR spool directory: {error}"))
}

async fn offer_synthetic_outline(
    toc_candidates: Vec<crate::toc::TocCandidate>,
    toc_stats: &[crate::toc::PageTextStats],
    total_pages: usize,
    printed_contents: &[String],
    pdf_writer_handle: &crate::pipeline::helper_functions::PdfWriterHandle,
) -> Result<Vec<lege_pdf_write::outline::OutlineItem>> {
    let synthetic_outline = crate::toc::build_outline_with_contents(
        toc_candidates,
        toc_stats,
        total_pages,
        printed_contents,
    );
    if !synthetic_outline.is_empty() {
        info_log!(
            "[PDF-Parallel] Synthesized a {}-entry table of contents",
            synthetic_outline.len()
        );
        pdf_writer_handle
            .send_synthetic_outline(synthetic_outline.clone())
            .await?;
    }
    Ok(synthetic_outline)
}

async fn margin_analysis_or_shutdown(
    analysis_future: impl std::future::Future<
        Output = Result<(DocumentMarginAnalysis, Vec<CachedDetections>)>,
    >,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    cancellation: &exprim::CancellationToken,
) -> Result<(DocumentMarginAnalysis, Vec<CachedDetections>)> {
    tokio::select! {
        result = analysis_future => result,
        signal = crate::pipeline::helper_functions::shutdown_signal(shutdown_rx) => {
            cancellation.cancel();
            crate::runtime_stats::drain_blocking_workers_on_cancel("margin analysis").await;
            let message = signal.message
                .unwrap_or_else(|| "User requested cancellation".to_string());
            Err(anyhow!("Processing cancelled during margin analysis: {message}"))
        }
    }
}

fn check_queued_shutdown(
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
) -> Result<()> {
    let Ok(signal) = shutdown_rx.try_recv() else {
        return Ok(());
    };
    Err(anyhow::anyhow!(
        "Processing cancelled: {}",
        signal
            .message
            .unwrap_or_else(|| "User requested cancellation".to_string())
    ))
}

#[allow(
    clippy::cognitive_complexity,
    reason = "linear stage orchestration: the score comes from `.await`/`?` desugaring and the no-op logging macro expansions; the stages are their own functions"
)]
pub async fn create_and_run_pdf_source_pipeline(
    source: Arc<dyn PageSource>,
    config: Arc<PipelineConfig>,
    output_path: &Path,
    page_range: Option<std::ops::Range<usize>>,
    progress_tracker: &ProgressTracker,
    mut shutdown_rx: tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    _progress_callback: impl Fn(usize, usize) + Send + Sync + 'static,
) -> Result<()> {
    info_log!("[PDF-Parallel] Starting parallel PDF pipeline");
    if config.text_format() == "jbig2" {
        info_log!(
            "[PDF-Parallel] JBIG2 encoder backend: {}",
            crate::encoding::active_jbig2_backend_info()
        );
    }

    if config.enable_reflow() {
        return crate::pipeline::reflow_pipeline::run_raster_reflow_pipeline(
            source,
            config,
            output_path,
            page_range,
            progress_tracker,
            shutdown_rx,
        )
        .await;
    }

    crate::pipeline::reset_standard_dimensions();

    let (config, inference_handle) =
        crate::pipeline::helper_functions::initialize_inference_or_fallback(
            config,
            progress_tracker,
            "PDF-Parallel",
        )?;

    let pipeline_config = PipelineRuntimeLimits::from_config(&config);
    init_encode_semaphore(pipeline_config.page_workers);

    let document_pages = source.page_count();
    let page_start = page_range.as_ref().map(|r| r.start).unwrap_or(0);
    let page_end = page_range.as_ref().map(|r| r.end).unwrap_or(document_pages);
    let total_pages = page_end.saturating_sub(page_start);
    if total_pages == 0 {
        return Err(anyhow::anyhow!(
            "No pages selected to process (document has {} pages)",
            document_pages
        ));
    }
    let document_session = source.document_session();

    let config = skip_truetyping_for_bilevel_source(
        config,
        document_session.as_ref(),
        page_start,
        page_end,
    )?;

    const MIN_PAGES_FOR_GPU_RESIZE: usize = 10;
    crate::resize::set_gpu_resize_enabled(total_pages >= MIN_PAGES_FOR_GPU_RESIZE);

    let page_concurrency = pipeline_config.page_workers.max(1);

    info_log!(
        "[PDF-Parallel] Processing {} pages (GPU resize: {})",
        total_pages,
        if total_pages >= MIN_PAGES_FOR_GPU_RESIZE {
            "enabled"
        } else {
            "disabled (<10 pages)"
        },
    );
    info_log!("[PDF-Parallel] Processing {} pages with:", total_pages);
    info_log!("  - Page-owned workers: {}", page_concurrency);
    if let Some(handle) = &inference_handle {
        info_log!("  - GPU inference sessions: {}", handle.session_count());
    }

    check_queued_shutdown(&mut shutdown_rx)?;

    let needs_two_pass = matches!(
        config.margin_settings(),
        crate::margin::MarginSettings::StandardizeAndCenter
            | crate::margin::MarginSettings::CropAndResize
    );
    let cancellation = exprim::CancellationToken::new();
    let _lifetime = crate::pipeline::helper_functions::PipelineLifetime(cancellation.clone());

    let memory_budget_mb = crate::pipeline::source::page_memory_budget_mb();
    let memory_budget = Arc::new(Semaphore::new(memory_budget_mb));
    info_log!(
        "[PDF-Parallel] Memory admission budget: {} MiB",
        memory_budget_mb
    );
    let encoded_budget_mb = crate::pipeline::helper_functions::encoded_budget_mb();
    let encoded_budget = Arc::new(Semaphore::new(encoded_budget_mb));

    let (margin_analysis, detection_cache) = if needs_two_pass {
        info_log!("[PDF-Parallel] Margin mode enabled - running 2-pass document analysis");
        let analysis_future = perform_document_margin_analysis(
            source.clone(),
            config.clone(),
            inference_handle.clone(),
            total_pages,
            page_start..page_end,
            page_concurrency,
            progress_tracker,
            cancellation.clone(),
            memory_budget.clone(),
            memory_budget_mb,
        );
        let (analysis, cache) =
            margin_analysis_or_shutdown(analysis_future, &mut shutdown_rx, &cancellation).await?;
        (Some(analysis), cache)
    } else {
        (None, Vec::new())
    };

    check_queued_shutdown(&mut shutdown_rx)?;

    let layout_enabled = config.enable_layout_detection();
    let render_count = Arc::new(AtomicUsize::new(0));
    let detect_count = Arc::new(AtomicUsize::new(0));
    let encode_count = Arc::new(AtomicUsize::new(0));

    let use_margin_label = !matches!(
        config.margin_settings(),
        crate::margin::MarginSettings::None
    );
    let (pdf_writer_handle, mut pdf_writer_task) = spawn_pdf_writer_actor_cancellable(
        output_path.to_path_buf(),
        total_pages,
        progress_tracker.clone(),
        use_margin_label,
        pipeline_config.channel_capacity,
        cancellation.clone(),
    );

    let epub_sidecar_output = config.epub_sidecar_output().cloned();
    let hocr_spool = if epub_sidecar_output.is_some() {
        Some(create_hocr_spool(output_path)?)
    } else {
        None
    };
    let hocr_spool_dir = hocr_spool
        .as_ref()
        .map(|directory| Arc::new(directory.path().to_path_buf()));
    let detection_cache_arc = Arc::new(detection_cache);
    let analysis_width = if needs_two_pass { 640 } else { 0 };
    let margin_analysis_arc = margin_analysis.map(Arc::new);
    let glyph_session = (config.text_format() == crate::pipeline::config::TRUETYPING)
        .then(|| Arc::new(GlyphFontSession::new()));
    let collected = drive_page_jobs(
        page_start..page_end,
        page_concurrency,
        |page_index| {
            run_page_owned_job(
                source.clone(),
                config.clone(),
                inference_handle.clone(),
                document_session.clone(),
                page_index,
                page_start,
                margin_analysis_arc.clone(),
                detection_cache_arc.clone(),
                analysis_width,
                cancellation.clone(),
                pdf_writer_handle.clone(),
                epub_sidecar_output.is_some(),
                render_count.clone(),
                detect_count.clone(),
                encode_count.clone(),
                progress_tracker.clone(),
                total_pages,
                layout_enabled,
                memory_budget.clone(),
                memory_budget_mb,
                encoded_budget.clone(),
                encoded_budget_mb,
                hocr_spool_dir.clone(),
                glyph_session.clone(),
            )
        },
        &mut shutdown_rx,
        &pdf_writer_task,
        &cancellation,
        &pdf_writer_handle,
    )
    .await?;
    let CollectedPageText {
        hocr_pages,
        toc_candidates,
        toc_stats,
        metadata_candidates,
        printed_contents,
    } = collected;
    info_log!("[PDF-Parallel] Page-owned jobs complete");

    let (source_metadata, source_outline) = match document_session {
        Some(session) => {
            session.clear_page_cache();
            session.clear_resource_caches();
            session.release_idle_memory();
            forward_source_outline(
                session,
                page_start..page_end,
                &mut shutdown_rx,
                &cancellation,
                &pdf_writer_handle,
                &pdf_writer_task,
            )
            .await?
        }
        None => (exprim::DocumentMetadata::default(), Vec::new()),
    };

    let total_pages = page_end.saturating_sub(page_start);
    let synthetic_outline = offer_synthetic_outline(
        toc_candidates,
        &toc_stats,
        total_pages,
        &printed_contents,
        &pdf_writer_handle,
    )
    .await?;
    let accepted_outline =
        crate::pipeline::helper_functions::merge_outline(source_outline, Some(synthetic_outline));

    let inferred = crate::toc::infer_metadata(&metadata_candidates, &toc_stats, total_pages);
    let title = source_metadata.title.or(inferred.title);
    let author = source_metadata.author.or(inferred.author);
    if title.is_some() || author.is_some() {
        pdf_writer_handle
            .send_document_identity(title, author)
            .await?;
    }

    if let Some(session) = glyph_session.as_ref() {
        send_glyph_fonts(session, &pdf_writer_handle).await?;
    }

    info_log!("[PDF-Parallel] Finalizing PDF...");
    pdf_writer_handle
        .finalize()
        .await?
        .wait(&mut pdf_writer_task, &mut shutdown_rx)
        .await?;
    info_log!("[PDF-Parallel] PDF writer complete");

    if let Some(epub_path) = epub_sidecar_output {
        if hocr_pages.is_empty() {
            warn_log!("[PDF-Parallel] EPUB sidecar requested, but no OCR text was available");
        } else {
            package_epub_sidecar(
                epub_path,
                hocr_pages,
                accepted_outline,
                &cancellation,
                &mut shutdown_rx,
            )
            .await?;
        }
    }

    success_log!("PDF pipeline complete: {}", output_path.display());
    Ok(())
}

pub async fn create_and_run_pdf_parallel_pipeline(
    document: Arc<exprim::RenderSession>,
    config: Arc<PipelineConfig>,
    output_path: &Path,
    page_range: Option<std::ops::Range<usize>>,
    progress_tracker: &ProgressTracker,
    shutdown_rx: tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    progress_callback: impl Fn(usize, usize) + Send + Sync + 'static,
) -> Result<()> {
    let source: Arc<dyn PageSource> =
        Arc::new(PdfPageSource::from_session(document, config.clone()));
    create_and_run_pdf_source_pipeline(
        source,
        config,
        output_path,
        page_range,
        progress_tracker,
        shutdown_rx,
        progress_callback,
    )
    .await
}

pub use create_and_run_pdf_parallel_pipeline as create_and_run_pdf_tokio_pipeline;

#[cfg(test)]
mod phase4_ocr_baseline_tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn lifecycle_cpu_preparation_selects_one_complete_base_payload() {
        use crate::pipeline::config::PageMode;
        for case in 0..6 {
            let mut config = PipelineConfig::new().unwrap();
            config.set_target_height(200).unwrap();
            config.set_high_res_render_height(200).unwrap();
            config.set_enable_layout_detection(false);
            config.set_enable_ocr(case == 0);
            config.set_enable_cover_page(case == 5);
            config.set_no_cover_page(case != 5);
            config.set_page_mode(match case {
                2 => PageMode::Grayscale,
                3 => PageMode::Preserved,
                _ => PageMode::Binarized,
            });
            config
                .set_text_format(if case == 4 { "jpeg" } else { "ccitt4" })
                .unwrap();
            let mut binarization = config.binarization().clone();
            binarization.force_cpu = true;
            config.set_binarization(binarization);
            let image = Arc::new(synthetic_ocr_page(200, 200));
            let index = if case == 5 { 0 } else { 1 };
            let output = process_page_cpu_work(PageProcessingInput {
                rendered: RenderedPageData {
                    index,
                    high_res_image: image.clone(),
                    inference_image: image.clone(),
                    layout_detection_enabled: false,
                    original_width_pts: 200.0,
                    original_height_pts: 200.0,
                },
                inference_result: InferenceResult {
                    index,
                    high_res_image: image.clone(),
                    inference_image: image,
                    detections: Vec::new(),
                    text_layer: None,
                    detections_are_page_space: true,
                    original_width_pts: 200.0,
                    original_height_pts: 200.0,
                    has_no_detections: true,
                },
                page_index: index,
                config: Arc::new(config),
                margin_analysis: None,
                cancellation: exprim::CancellationToken::new(),
            })
            .unwrap();
            match (case, output.base) {
                (0, PreparedBase::Bilevel(ink)) => assert_eq!(ink.len(), 200 * 200),
                (1, PreparedBase::Deferred { .. }) => {}
                (2, PreparedBase::GrayMrc { gray, ink }) => {
                    assert_eq!(gray.len(), 200 * 200);
                    assert_eq!(ink.len(), gray.len());
                }
                (3, PreparedBase::PreservedMrc { rgb, ink }) => {
                    assert_eq!(rgb.len(), 200 * 200 * 3);
                    assert_eq!(ink.len(), 200 * 200);
                }
                (4, PreparedBase::Jpeg { ocr }) => assert_eq!(ocr.len(), 200 * 200),
                (5, PreparedBase::Cover { encoded, ocr }) => {
                    assert!(!encoded.0.is_empty());
                    assert_eq!(ocr.len(), 200 * 200);
                }
                _ => panic!("wrong preparation variant for case {case}"),
            }
        }
    }

    fn slow_ocr_config() -> Arc<PipelineConfig> {
        let mut config = PipelineConfig::new().expect("config");
        config.set_target_height(600).expect("target height");
        config
            .set_high_res_render_height(1200)
            .expect("render height");
        config.set_enable_cover_page(false);
        config.set_no_cover_page(true);
        config.set_enable_layout_detection(false);
        config.set_enable_ocr(true);
        config.set_slow_ocr(true);
        config.set_text_format("ccitt4").expect("format");
        let mut bin = config.binarization().clone();
        bin.force_cpu = true;
        config.set_binarization(bin);
        Arc::new(config)
    }

    fn synthetic_ocr_page(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let line = y % 48;
            if (10..18).contains(&line) && x % 120 < 82 {
                Rgb([24, 24, 24])
            } else {
                Rgb([244, 242, 235])
            }
        })
    }

    #[test]
    fn slow_ocr_baseline_keeps_high_res_surface_but_downscales_encode_surface() {
        let config = slow_ocr_config();
        let source = Arc::new(synthetic_ocr_page(800, 1200));
        let rendered = RenderedPageData {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source.clone(),
            layout_detection_enabled: false,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
        };
        let inference_result = InferenceResult {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source,
            detections: Vec::new(),
            text_layer: None,
            detections_are_page_space: true,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
            has_no_detections: true,
        };
        let output = process_page_cpu_work(PageProcessingInput {
            rendered,
            inference_result,
            page_index: 1,
            config,
            margin_analysis: None,
            cancellation: exprim::CancellationToken::new(),
        })
        .expect("OCR-shaped CPU page work");

        assert_eq!((output.width, output.height), (400, 600));
        let ocr = output.ocr_image.expect("high resolution OCR surface");
        assert_eq!(ocr.dimensions(), (800, 1200));
        assert_eq!(output.base.ocr_pixels().len(), 400 * 600);
    }

    #[cfg(feature = "jp2-lam")]
    #[test]
    fn slow_ocr_jp2_region_is_encoded_from_high_res_at_device_size() {
        let mut config = (*slow_ocr_config()).clone();
        config.set_enable_layout_detection(true);
        config.set_enable_ocr(false);
        let config = Arc::new(config);
        let source = Arc::new(RgbImage::from_fn(800, 1200, |x, y| {
            if y < 560 {
                let h = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) >> 8;
                Rgb([
                    ((x / 4) as u8).wrapping_add((h & 0x3f) as u8),
                    ((y / 4) as u8).wrapping_add(((h >> 6) & 0x3f) as u8),
                    (180u8).wrapping_add(((h >> 12) & 0x3f) as u8),
                ])
            } else {
                Rgb([244, 242, 235])
            }
        }));
        let region = crate::engine::Detection {
            class_id: 0,
            class_name: None,
            confidence: 0.9,
            bbox: [0.0, 0.0, 400.0, 280.0],
            category: crate::types::ContentCategory::Image,
            context: None,
        };
        let rendered = RenderedPageData {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source.clone(),
            layout_detection_enabled: true,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
        };
        let inference_result = InferenceResult {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source,
            detections: vec![region],
            text_layer: None,
            detections_are_page_space: true,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
            has_no_detections: false,
        };
        let output = process_page_cpu_work(PageProcessingInput {
            rendered,
            inference_result,
            page_index: 1,
            config,
            margin_analysis: None,
            cancellation: exprim::CancellationToken::new(),
        })
        .expect("page work with an image region");

        assert!(output.ocr_image.is_some(), "high-res raster retained");
        let result = output
            .region_processing_results
            .iter()
            .find(|r| r.encoded_data.is_some())
            .expect("the image region was encoded");
        let (data, fmt) = result.encoded_data.as_ref().unwrap();
        assert_eq!(fmt, "jp2");
        let region = (result.region_w, result.region_h);
        assert!(
            region.0 <= 400 && region.1 <= 600,
            "region {region:?} not device-space"
        );
        assert_eq!((result.encoded_w, result.encoded_h), region);
        assert_eq!(
            crate::encoding::jp2::jp2_dimensions(data).expect("jp2 header"),
            region
        );
    }

    #[test]
    fn cancelled_ocr_baseline_stops_before_cpu_allocations() {
        let config = slow_ocr_config();
        let source = Arc::new(synthetic_ocr_page(800, 1200));
        let rendered = RenderedPageData {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source.clone(),
            layout_detection_enabled: false,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
        };
        let inference_result = InferenceResult {
            index: 1,
            high_res_image: source.clone(),
            inference_image: source,
            detections: Vec::new(),
            text_layer: None,
            detections_are_page_space: true,
            original_width_pts: 400.0,
            original_height_pts: 600.0,
            has_no_detections: true,
        };
        let cancellation = exprim::CancellationToken::new();
        cancellation.cancel();
        let started = std::time::Instant::now();
        let result = process_page_cpu_work(PageProcessingInput {
            rendered,
            inference_result,
            page_index: 1,
            config,
            margin_analysis: None,
            cancellation,
        });
        assert!(result.is_err());
        assert!(started.elapsed() < std::time::Duration::from_millis(100));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ocr_sized_pages_obey_mib_admission_before_render() {
        let config = slow_ocr_config();
        let (target_width, target_height) =
            crate::pipeline::source::configured_render_dims(&config);
        let charge = crate::pipeline::source::estimate_page_charge_mb(
            target_width,
            target_height,
            None,
            false,
            1024,
        );
        assert!(charge.acquire_mb > 1);
        assert!(!charge.oversized);
        let permits = charge.acquire_mb;
        let budget = Arc::new(Semaphore::new(permits as usize));
        let first = budget
            .clone()
            .acquire_many_owned(permits)
            .await
            .expect("first page admitted");
        let blocked = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            budget.clone().acquire_many_owned(permits),
        )
        .await;
        assert!(blocked.is_err(), "second OCR-sized page must wait");
        drop(first);
        let _second = budget
            .acquire_many_owned(permits)
            .await
            .expect("page admitted after previous handoff");
    }
}

#[cfg(test)]
mod planned_products_tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_pdf_pipeline_with_closed_shutdown_source_finishes_instead_of_spinning() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("closed-shutdown.pdf");
        let mut config = PipelineConfig::new().unwrap();
        config.set_enable_layout_detection(false);
        config.set_enable_ocr(false);
        config.set_enable_auto_toc(false);
        config.set_enable_cover_page(false);
        config.set_no_cover_page(true);
        config.set_text_format("ccitt4").unwrap();
        config.set_target_height(200).unwrap();
        config.set_high_res_render_height(200).unwrap();
        let mut binarization = config.binarization().clone();
        binarization.force_cpu = true;
        config.set_binarization(binarization);
        let tracker = crate::progress::ProgressManager::new().create_tracker();
        let (sender, shutdown) = tokio::sync::broadcast::channel(1);
        drop(sender);
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            create_and_run_pdf_parallel_pipeline(
                Arc::new(
                    exprim::RenderSession::open(
                        Arc::from(exprim::test_support::builder::multipage_classic(1)),
                        None,
                    )
                    .expect("open"),
                ),
                Arc::new(config),
                &output,
                None,
                &tracker,
                shutdown,
                |_, _| {},
            ),
        )
        .await
        .expect("closed broadcast must not starve page jobs")
        .unwrap();
        assert!(std::fs::read(output).unwrap().starts_with(b"%PDF-"));
    }
    use crate::pipeline::page_output_plan::{PagePlanInput, plan_page_output, region_target};

    #[tokio::test(flavor = "current_thread")]
    async fn staged_base_and_region_processing_on_blank_page() {
        let pdf_bytes = exprim::test_support::builder::multipage_classic(1);
        let session =
            Arc::new(exprim::RenderSession::open(Arc::from(pdf_bytes), None).expect("open"));
        let page = session.compile(0).expect("compile");
        let mut config = PipelineConfig::new().expect("config");
        config.set_enable_layout_detection(false);
        config.set_enable_ocr(false);
        config.set_enable_auto_toc(false);
        config.set_text_format("ccitt4").expect("format");
        config.set_target_height(200).expect("height");
        config.set_high_res_render_height(200).expect("render");
        let config = Arc::new(config);
        let mut plan = plan_page_output(
            &config,
            PagePlanInput {
                output_width: 150,
                output_height: 200,
                gray_suitability: exprim::GraySuitability::Exact,
            },
        );
        plan.regions
            .push(region_target([10.0, 10.0, 60.0, 80.0], 150, 200, 1).expect("region"));
        let processed = process_planned_pdf_products(
            config,
            session,
            0,
            0,
            page,
            plan,
            None,
            Vec::new(),
            exprim::CancellationToken::new(),
            None,
        )
        .await
        .expect("process");
        assert_eq!((processed.width, processed.height), (150, 200));
        assert_eq!(processed.elements.len(), 2);
    }

    fn preserve_source_mrc_colour_pdf() -> Vec<u8> {
        let mut builder = exprim::test_support::builder::PdfBuilder::new();
        builder.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        builder.add_object(
            2,
            "<</Type/Pages/Kids[3 0 R]/Count 1/MediaBox[0 0 150 200]>>",
        );
        builder.add_object(
            3,
            "<</Type/Page/Parent 2 0 R/Contents 4 0 R/Resources<<>>>>",
        );
        builder.add_stream(4, "", b"0.9 0.1 0.1 rg 0 0 150 200 re f");
        builder.finish_classic_xref("/Root 1 0 R");
        builder.into_bytes()
    }

    fn preserve_source_mrc_config(mode: crate::pipeline::config::PageMode) -> PipelineConfig {
        let mut config = PipelineConfig::new().expect("config");
        config.set_enable_layout_detection(false);
        config.set_enable_ocr(false);
        config.set_enable_auto_toc(false);
        config.set_text_format("ccitt4").expect("format");
        config.set_target_height(200).expect("height");
        config.set_high_res_render_height(200).expect("render");
        config.set_page_mode(mode);
        config.set_keep_original_images(true);
        config
    }

    async fn preserve_source_mrc_run(
        mode: crate::pipeline::config::PageMode,
    ) -> (exprim::RasterFormat, crate::accumulator::ContentType) {
        let session = Arc::new(
            exprim::RenderSession::open(Arc::from(preserve_source_mrc_colour_pdf()), None)
                .expect("open"),
        );
        let page = session.compile(0).expect("compile");
        let config = Arc::new(preserve_source_mrc_config(mode));
        let plan = plan_page_output(
            &config,
            PagePlanInput {
                output_width: 150,
                output_height: 200,
                gray_suitability: crate::pipeline::page_output_plan::planned_gray_suitability(
                    &config,
                    true,
                    page.gray_suitability(),
                ),
            },
        );
        let base_format = plan.base.product.format;
        assert!(
            crate::pipeline::page_output_plan::planned_base_is_supported(
                &config,
                true,
                base_format
            )
        );

        let page_data: Arc<[u8]> = Arc::from(&b"source-jbig2-page-bytes"[..]);
        let global_data: Arc<[u8]> = Arc::from(&b"source-jbig2-globals"[..]);
        let mut coverage = vec![0u8; 150 * 200];
        for y in 80..120 {
            coverage[y * 150 + 50..y * 150 + 100].fill(255);
        }
        let mask = exprim::PreservedJbig2Smask {
            page_data: page_data.clone(),
            global_data: global_data.clone(),
            native_width: 300,
            native_height: 400,
            stencil_polarity: exprim::Jbig2StencilPolarity::PaintOne,
            working_coverage: exprim::GraySurface {
                width: 150,
                height: 200,
                stride: 150,
                pixels: Arc::from(coverage),
            },
        };
        let processed = process_planned_pdf_products(
            config,
            session,
            0,
            0,
            page,
            plan,
            Some(mask),
            Vec::new(),
            exprim::CancellationToken::new(),
            None,
        )
        .await
        .expect("process");
        assert_eq!(processed.elements.len(), 2);

        match &processed.elements[1].content {
            crate::accumulator::ContentType::Jbig2Mask {
                page_data: out_page,
                global_data: out_globals,
                pixel_width,
                pixel_height,
                paint_one,
            } => {
                assert_eq!(&out_page[..], &page_data[..]);
                assert_eq!(&out_globals[..], &global_data[..]);
                assert_eq!((*pixel_width, *pixel_height), (300, 400));
                assert!(*paint_one);
            }
            other => panic!("foreground is not the source mask: {other:?}"),
        }
        (base_format, processed.elements[0].content.clone())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserve_source_mrc_keeps_colour_background_and_source_mask_bytes() {
        let (base_format, background) =
            preserve_source_mrc_run(crate::pipeline::config::PageMode::Preserved).await;
        assert_eq!(base_format, exprim::RasterFormat::Rgb8);
        let crate::accumulator::ContentType::EncodedImage {
            data,
            format,
            pixel_width,
            pixel_height,
        } = &background
        else {
            panic!("background is not an encoded image");
        };
        assert_eq!(format, "jp2");
        assert_eq!((*pixel_width, *pixel_height), (150, 200));
        let (width, _, rgb) = crate::encoding::jp2::decode_jp2_bytes(data).expect("decode");
        let pixel = |x: usize, y: usize| {
            let i = (y * width as usize + x) * 3;
            [rgb[i], rgb[i + 1], rgb[i + 2]]
        };
        let [r, g, b] = pixel(10, 10);
        assert!(
            r > 180 && g < 90 && b < 90,
            "background lost its colour: {r},{g},{b}"
        );
        let [r, g, b] = pixel(75, 100);
        assert!(
            r > 200 && g > 200 && b > 200,
            "ink not whitened: {r},{g},{b}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserve_source_mrc_grey_modes_keep_a_grey_base() {
        use crate::pipeline::config::PageMode;
        for mode in [PageMode::Grayscale, PageMode::Binarized] {
            let (base_format, background) = preserve_source_mrc_run(mode).await;
            assert_eq!(base_format, exprim::RasterFormat::Gray8, "{mode:?}");
            assert!(
                matches!(
                    background,
                    crate::accumulator::ContentType::EncodedImage { .. }
                ),
                "{mode:?}"
            );
        }
    }
}
