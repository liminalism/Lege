use anyhow::{Context, Result, anyhow};
use std::sync::Arc;
use tokio::sync::Semaphore;

use crate::encoding::Jbig2Mode;
use crate::engine::Detection;
#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    feature = "tesseract-ocr",
    not(feature = "paddle-ocr")
))]
use crate::ocr::check_tesseract_availability;
use crate::pagerender::NativeTextWord;
use crate::pipeline::config::PipelineConfig;
use crate::types::CoverFormat;
use crate::{info_log, warn_log};

static ENCODE_SEMAPHORE: std::sync::OnceLock<std::sync::Mutex<std::sync::Arc<Semaphore>>> =
    std::sync::OnceLock::new();

pub fn init_encode_semaphore(permits: usize) {
    let semaphore = ENCODE_SEMAPHORE
        .get_or_init(|| std::sync::Mutex::new(std::sync::Arc::new(Semaphore::new(1))));
    if let Ok(mut guard) = semaphore.lock() {
        *guard = std::sync::Arc::new(Semaphore::new(permits.max(1)));
    }
}

pub fn get_encode_semaphore() -> Option<std::sync::Arc<Semaphore>> {
    ENCODE_SEMAPHORE
        .get()
        .and_then(|semaphore| semaphore.lock().ok().map(|guard| guard.clone()))
}

pub(crate) fn report_layout_model_loading(progress: &crate::progress::ProgressTracker) {
    progress.update(crate::progress::ProcessingStatus::PipelineMessage {
        stage: "Initializing".to_string(),
        message: "Loading the layout model onto the GPU...".to_string(),
    });
}

pub(crate) fn report_cpu_binarization_fallback(
    config: &PipelineConfig,
    progress: &crate::progress::ProgressTracker,
    pipeline_label: &str,
) {
    if config.binarization().force_cpu
        || config.binarization().fast
        || crate::color::binarizes_on_gpu()
    {
        return;
    }
    let message = concat!(
        "No usable GPU found: text is binarized on the CPU with the adaptive fallback ",
        "instead of the binarizer model. Install or update your GPU driver to use the model."
    )
    .to_string();
    // stderr, so a plain CLI run shows it and --gui-worker stdout stays JSON.
    eprintln!("[{pipeline_label}] {message}");
    progress.update(crate::progress::ProcessingStatus::PipelineMessage {
        stage: "CPU binarization fallback".to_string(),
        message,
    });
}

fn report_layout_switched_off(progress: &crate::progress::ProgressTracker) {
    progress.set_feature_flags(false);
    if progress.current_metrics().mode == crate::progress::ProgressMode::Layout {
        progress.set_mode_enum(crate::progress::ProgressMode::NoLayout);
    }
}

pub(crate) fn initialize_inference_or_fallback(
    mut config: Arc<PipelineConfig>,
    progress: &crate::progress::ProgressTracker,
    pipeline_label: &str,
) -> Result<(
    Arc<PipelineConfig>,
    Option<Arc<crate::pipeline::inference::InferenceHandle>>,
)> {
    report_cpu_binarization_fallback(&config, progress, pipeline_label);
    if !config.enable_layout_detection() {
        return Ok((config, None));
    }

    report_layout_model_loading(progress);
    match crate::pipeline::inference::InferenceHandle::new(&config) {
        Ok(handle) => Ok((config, Some(Arc::new(handle)))),
        Err(error)
            if crate::pipeline::inference::is_layout_software_adapter_error(error.as_ref()) =>
        {
            let message = "No usable hardware GPU found — wgpu fell back to a CPU/software \
                           adapter. Layout detection has been disabled for this run. Install or \
                           update your GPU driver to enable hardware acceleration."
                .to_string();
            warn_log!("[{}] {}", pipeline_label, message);
            progress.update(crate::progress::ProcessingStatus::PipelineMessage {
                stage: "GPU Warning".to_string(),
                message,
            });
            Arc::make_mut(&mut config).set_enable_layout_detection(false);
            report_layout_switched_off(progress);
            Ok((config, None))
        }
        Err(error) if crate::pipeline::inference::is_gpu_device_error(error.as_ref()) => {
            let message = format!(
                "GPU initialization failed ({}). Layout detection disabled; processing will \
                 continue without it. Check that your GPU driver supports Vulkan (Windows/Linux) or \
                 Metal (macOS).",
                error
            );
            warn_log!("[{}] {}", pipeline_label, message);
            progress.update(crate::progress::ProcessingStatus::PipelineMessage {
                stage: "GPU Warning".to_string(),
                message,
            });
            Arc::make_mut(&mut config).set_enable_layout_detection(false);
            report_layout_switched_off(progress);
            Ok((config, None))
        }
        Err(error) if !lege_gpu::vision::hardware_gpu_available() => {
            let message = format!(
                "No usable GPU found ({error}). Layout detection disabled; processing will \
                 continue without it."
            );
            warn_log!("[{}] {}", pipeline_label, message);
            eprintln!("[{pipeline_label}] {message}");
            progress.update(crate::progress::ProcessingStatus::PipelineMessage {
                stage: "GPU Warning".to_string(),
                message,
            });
            Arc::make_mut(&mut config).set_enable_layout_detection(false);
            report_layout_switched_off(progress);
            Ok((config, None))
        }
        Err(error) => Err(anyhow!(
            "[{}] Failed to create InferenceHandle: {}",
            pipeline_label,
            error
        )),
    }
}

pub(crate) fn jp2_quality(high_quality: bool) -> u8 {
    crate::pipeline::quality_policy::full_page_jp2(high_quality)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownReason {
    UserCancellation,
    WorkerError,
    Completion,
}

impl std::fmt::Display for ShutdownReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShutdownReason::UserCancellation => write!(f, "User Cancellation"),
            ShutdownReason::WorkerError => write!(f, "Worker Error"),
            ShutdownReason::Completion => write!(f, "Completion"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShutdownSignal {
    pub reason: ShutdownReason,
    pub message: Option<String>,
}

impl ShutdownSignal {
    pub fn user_cancellation() -> Self {
        Self {
            reason: ShutdownReason::UserCancellation,
            message: None,
        }
    }

    pub fn worker_error(message: String) -> Self {
        Self {
            reason: ShutdownReason::WorkerError,
            message: Some(message),
        }
    }

    pub fn completion() -> Self {
        Self {
            reason: ShutdownReason::Completion,
            message: None,
        }
    }
}

pub fn is_ocr_available() -> bool {
    #[cfg(lege_paddle_ocr)]
    {
        true
    }
    #[cfg(not(lege_paddle_ocr))]
    {
        #[cfg(all(
            any(target_os = "linux", target_os = "macos"),
            feature = "tesseract-ocr"
        ))]
        {
            return check_tesseract_availability().is_ok();
        }
        #[cfg(target_os = "windows")]
        {
            return true;
        }
        #[cfg(not(any(
            target_os = "windows",
            all(
                any(target_os = "linux", target_os = "macos"),
                feature = "tesseract-ocr"
            )
        )))]
        {
            false
        }
    }
}

pub fn get_ocr_status() -> String {
    if is_ocr_available() {
        "OCR is available".to_string()
    } else {
        "OCR is not available".to_string()
    }
}

pub fn rounded_clamped_bbox(
    bbox: [f32; 4],
    page_width: u32,
    page_height: u32,
) -> (u32, u32, u32, u32) {
    let mut x1 = bbox[0].round() as i64;
    let mut y1 = bbox[1].round() as i64;
    let mut x2 = bbox[2].round() as i64;
    let mut y2 = bbox[3].round() as i64;

    let max_x = page_width as i64;
    let max_y = page_height as i64;

    x1 = x1.clamp(0, max_x.saturating_sub(1));
    y1 = y1.clamp(0, max_y.saturating_sub(1));
    x2 = x2.clamp(0, max_x);
    y2 = y2.clamp(0, max_y);

    if x2 <= x1 || y2 <= y1 {
        if x1 >= max_x || y1 >= max_y || x2 <= 0 || y2 <= 0 {
            return (0, 0, 0, 0);
        } else {
            let adjusted_x1 = x1.max(0).min(max_x.saturating_sub(1)) as u32;
            let adjusted_y1 = y1.max(0).min(max_y.saturating_sub(1)) as u32;
            let adjusted_x2 = (adjusted_x1 + 1).min(page_width);
            let adjusted_y2 = (adjusted_y1 + 1).min(page_height);
            return (adjusted_x1, adjusted_y1, adjusted_x2, adjusted_y2);
        }
    }

    (x1 as u32, y1 as u32, x2 as u32, y2 as u32)
}

pub const IMAGE_DET_OVERLAP_MERGE_FRAC: f32 = 0.5;

fn detection_bbox_area(b: &[f32; 4]) -> f32 {
    let w = (b[2] - b[0]).max(0.0);
    let h = (b[3] - b[1]).max(0.0);
    w * h
}

fn skip_merge_full_page_vs_small(
    existing: &Detection,
    det: &Detection,
    classifier: &crate::types::LabelClassifier,
    page_w: u32,
    page_h: u32,
) -> bool {
    if !classifier.is_image_label(existing) || !classifier.is_image_label(det) {
        return false;
    }
    let page_area = (page_w as f32) * (page_h as f32);
    if page_area <= 1.0 {
        return false;
    }
    let a1 = detection_bbox_area(&existing.bbox);
    let a2 = detection_bbox_area(&det.bbox);
    let r1 = a1 / page_area;
    let r2 = a2 / page_area;
    const NEAR_FULL: f32 = 0.72;
    const SMALLISH: f32 = 0.42;
    (r1 >= NEAR_FULL && r2 <= SMALLISH) || (r2 >= NEAR_FULL && r1 <= SMALLISH)
}

fn merge_one_image_detection_into_list(
    out: &mut Vec<Detection>,
    det: Detection,
    classifier: &crate::types::LabelClassifier,
    overlap_frac_min: f32,
    page_w: u32,
    page_h: u32,
) -> bool {
    if !classifier.is_image_label(&det) {
        out.push(det);
        return false;
    }
    let a2 = detection_bbox_area(&det.bbox);
    if a2 <= 0.0 {
        out.push(det);
        return false;
    }
    for existing in out.iter_mut() {
        if !classifier.is_image_label(existing) {
            continue;
        }
        if skip_merge_full_page_vs_small(existing, &det, classifier, page_w, page_h) {
            continue;
        }
        let ix0 = existing.bbox[0].max(det.bbox[0]);
        let iy0 = existing.bbox[1].max(det.bbox[1]);
        let ix1 = existing.bbox[2].min(det.bbox[2]);
        let iy1 = existing.bbox[3].min(det.bbox[3]);
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }
        let overlap_area = (ix1 - ix0) * (iy1 - iy0);
        let a1 = detection_bbox_area(&existing.bbox);
        let min_a = a1.min(a2);
        if min_a <= 0.0 {
            continue;
        }
        if overlap_area > overlap_frac_min * min_a {
            existing.bbox[0] = existing.bbox[0].min(det.bbox[0]);
            existing.bbox[1] = existing.bbox[1].min(det.bbox[1]);
            existing.bbox[2] = existing.bbox[2].max(det.bbox[2]);
            existing.bbox[3] = existing.bbox[3].max(det.bbox[3]);
            existing.confidence = existing.confidence.max(det.confidence);
            return true;
        }
    }
    out.push(det);
    false
}

pub fn merge_overlapping_image_detections(
    detections: &mut Vec<Detection>,
    classifier: &crate::types::LabelClassifier,
    page_w: u32,
    page_h: u32,
) {
    let overlap_frac_min = IMAGE_DET_OVERLAP_MERGE_FRAC;
    loop {
        let mut out = Vec::with_capacity(detections.len());
        let mut any_merged = false;
        for det in detections.drain(..) {
            if merge_one_image_detection_into_list(
                &mut out,
                det,
                classifier,
                overlap_frac_min,
                page_w,
                page_h,
            ) {
                any_merged = true;
            }
        }
        *detections = out;
        if !any_merged {
            break;
        }
    }
}

pub fn image_detection_overlaps_substantive_text(
    image: &Detection,
    detections: &[Detection],
    classifier: &crate::types::LabelClassifier,
) -> bool {
    if !classifier.is_image_label(image) {
        return false;
    }
    let image_area = detection_bbox_area(&image.bbox);
    if image_area <= 0.0 {
        return true;
    }

    let overlap_area: f32 = detections
        .iter()
        .filter(|detection| classifier.is_substantive_text(detection))
        .map(|text| {
            let x1 = image.bbox[0].max(text.bbox[0]);
            let y1 = image.bbox[1].max(text.bbox[1]);
            let x2 = image.bbox[2].min(text.bbox[2]);
            let y2 = image.bbox[3].min(text.bbox[3]);
            (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
        })
        .sum();

    overlap_area.min(image_area) / image_area >= 0.20
}

pub fn should_keep_image_overlay(
    image: &Detection,
    detections: &[Detection],
    classifier: &crate::types::LabelClassifier,
) -> bool {
    if !classifier.is_image_label(image) {
        return true;
    }
    !image_detection_overlaps_substantive_text(image, detections, classifier)
}

pub fn encoded_region_dimensions(data: &[u8], fmt: &str, width: u32, height: u32) -> (u32, u32) {
    if !fmt.starts_with("jp2") {
        return (width, height);
    }
    crate::encoding::jp2::jp2_dimensions(data).unwrap_or((width, height))
}

fn jp2_region_settings(
    display_box: Option<(u32, u32)>,
    floor: u8,
    quality: u8,
) -> crate::encoding::EncodingSettings {
    use crate::encoding::{EncodingSettings, Jp2DisplaySettings};
    match display_box {
        Some((max_width, max_height)) if max_width > 0 && max_height > 0 => {
            EncodingSettings::Jp2Display(Jp2DisplaySettings {
                max_width,
                max_height,
                floor,
                fallback_quality: quality,
            })
        }
        _ => EncodingSettings::Jp2Lam { quality },
    }
}

pub fn region_emits_jp2(format: CoverFormat, is_cover: bool, jpeg_compat: bool) -> bool {
    match format {
        CoverFormat::Jp2 => true,
        CoverFormat::Jpeg => !is_cover && !jpeg_compat,
        _ => false,
    }
}

pub fn region_encoding_settings(
    format: CoverFormat,
    is_cover: bool,
    high_quality: bool,
    jpeg_compat: bool,
    display_box: Option<(u32, u32)>,
    region_size: crate::pipeline::quality_policy::RegionSize,
) -> Result<(crate::encoding::EncodingSettings, &'static str)> {
    use crate::encoding::{EncodingSettings, Jbig2Settings, JpegSettings};
    Ok(match format {
        CoverFormat::Jpeg => {
            if region_emits_jp2(format, is_cover, jpeg_compat) {
                let q = jp2_quality(high_quality);
                let floor = crate::pipeline::quality_policy::full_page_jp2_floor(high_quality);
                (jp2_region_settings(display_box, floor, q), "jp2")
            } else {
                let q = crate::pipeline::quality_policy::region_jpeg(high_quality, is_cover);
                (
                    EncodingSettings::Jpeg(JpegSettings {
                        quality: q,
                        baseline: true,
                        optimized: true,
                        downsample: true,
                    }),
                    "jpeg",
                )
            }
        }
        CoverFormat::Ccitt4 => (EncodingSettings::Ccitt4, "ccitt4"),
        CoverFormat::Jbig2 => (
            EncodingSettings::Jbig2(Jbig2Settings {
                pdf_fragment_mode: true,
                mode: Jbig2Mode::Generic,
                use_jbig2_halftone_segments: false,
            }),
            "jbig2",
        ),
        CoverFormat::Jp2 => {
            let q = crate::pipeline::quality_policy::region_jp2(high_quality, is_cover);
            let floor = crate::pipeline::quality_policy::region_jp2_floor(
                high_quality,
                is_cover,
                region_size,
            );
            (jp2_region_settings(display_box, floor, q), "jp2")
        }
        CoverFormat::None => return Err(anyhow!("No format for region encoding")),
    })
}

pub async fn encode_region_image(
    image_data: &[u8],
    width: u32,
    height: u32,
    format: CoverFormat,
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
    if image_data.len() > expected_len {
        crate::debug_log!(
            "encode_region_image: trimming padded buffer ({} -> {})",
            image_data.len(),
            expected_len
        );
    }
    use crate::encoding::{EncodingManager, EncodingResult, ImageBuffer as LegeImageBuffer};

    let (settings, fmt_str) = region_encoding_settings(
        format,
        is_cover,
        high_quality,
        jpeg_compat,
        display_box,
        region_size,
    )?;

    let image_data_owned = image_data[..expected_len].to_vec();
    let permit = match get_encode_semaphore() {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };
    let (encoding_result, fmt_str) = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || {
            let buffer = LegeImageBuffer {
                data: &image_data_owned,
                width,
                height,
                channels: CHANNELS as u8,
            };
            let result = EncodingManager::encode(&buffer, &settings)
                .map_err(|e| anyhow!("Region encoding failed: {}", e))?;
            Ok::<(EncodingResult, String), anyhow::Error>((result, fmt_str.to_string()))
        },
    )
    .await
    .map_err(|e| anyhow!("Region encoding task panicked: {}", e))??;
    drop(permit);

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
    let (pixel_width, pixel_height) = encoded_region_dimensions(&data, &fmt_str, width, height);
    Ok((data, fmt_str, pixel_width, pixel_height))
}

pub fn should_treat_as_cover_page(page_index: usize, config: &PipelineConfig) -> bool {
    if config.no_cover_page {
        return false;
    }

    if !config.enable_cover_page {
        return false;
    }

    if let Some(range) = &config.page_range {
        if range.start > 1 {
            return false;
        }
    }

    page_index == 0
}

pub fn should_preserve_cover_page(page_index: usize, config: &PipelineConfig) -> bool {
    should_treat_as_cover_page(page_index, config)
        && *config.cover_format() != crate::types::CoverFormat::None
}

use crate::encoding::{
    EncodingManager, EncodingResult, EncodingSettings, ImageBuffer as LegeImageBuffer,
    Jbig2Settings, JpegSettings,
};

pub fn build_hocr_from_pdf_text(text: &str, width: u32, height: u32) -> String {
    fn escape_minimal(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&#39;"),
                _ => out.push(ch),
            }
        }
        out
    }

    let page_w = width.max(1);
    let page_h = height.max(1);

    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return String::new();
    }

    let mut hocr = String::with_capacity(text.len() * 2);
    hocr.push_str(&format!(
        "<div class='ocr_page' id='page_1' title='bbox 0 0 {} {}'>",
        page_w, page_h
    ));

    let line_height = if lines.len() > 1 {
        page_h as f32 / lines.len() as f32
    } else {
        page_h as f32
    };

    for (i, line) in lines.iter().enumerate() {
        let line_text = line.trim();
        if line_text.is_empty() {
            continue;
        }

        let y1 = (i as f32 * line_height) as u32;
        let y2 = ((i as f32 + 1.0) * line_height) as u32;

        let words: Vec<&str> = line_text.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }

        hocr.push_str(&format!(
            "<span class='ocr_line' title='bbox 5 {} {} {}; baseline 0 0'>",
            y1,
            page_w.saturating_sub(10),
            y2
        ));

        let word_width = if words.len() > 1 {
            (page_w.saturating_sub(20)) as f32 / words.len() as f32
        } else {
            (page_w.saturating_sub(20)) as f32
        };

        for (j, word) in words.iter().enumerate() {
            let x1 = 10 + (j as f32 * word_width) as u32;
            let x2 = 10 + ((j as f32 + 1.0) * word_width) as u32;
            let escaped_word = escape_minimal(word);

            hocr.push_str(&format!(
                "<span class='ocrx_word' title='bbox {} {} {} {}'>{}</span>",
                x1, y1, x2, y2, escaped_word
            ));

            if j < words.len() - 1 {
                hocr.push(' ');
            }
        }

        hocr.push_str("</span>");
    }

    hocr.push_str("</div>");
    hocr
}

pub fn build_hocr_from_positioned_words(
    words: &[NativeTextWord],
    width: u32,
    height: u32,
) -> String {
    fn escape_minimal(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&#39;"),
                _ => out.push(ch),
            }
        }
        out
    }

    let mut positioned: Vec<NativeTextWord> = words
        .iter()
        .filter(|w| !w.text.trim().is_empty())
        .filter(|w| w.bbox[2] > w.bbox[0] && w.bbox[3] > w.bbox[1])
        .cloned()
        .collect();
    if positioned.is_empty() {
        return String::new();
    }

    positioned.sort_by(|a, b| {
        a.bbox[1]
            .partial_cmp(&b.bbox[1])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.bbox[0]
                    .partial_cmp(&b.bbox[0])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let mut lines: Vec<Vec<NativeTextWord>> = Vec::new();
    for word in positioned {
        let cy = (word.bbox[1] + word.bbox[3]) * 0.5;
        let h = (word.bbox[3] - word.bbox[1]).max(1.0);
        if let Some(line) = lines.last_mut() {
            let line_top = line.iter().map(|w| w.bbox[1]).fold(f32::MAX, f32::min);
            let line_bottom = line.iter().map(|w| w.bbox[3]).fold(0.0f32, f32::max);
            let line_cy = (line_top + line_bottom) * 0.5;
            let line_h = (line_bottom - line_top).max(1.0);
            if (cy - line_cy).abs() <= h.max(line_h) * 0.6 {
                line.push(word);
                continue;
            }
        }
        lines.push(vec![word]);
    }

    let mut hocr = String::new();
    hocr.push_str(&format!(
        "<div class='ocr_page' id='page_1' title='bbox 0 0 {} {}'>",
        width.max(1),
        height.max(1)
    ));

    for mut line in lines {
        line.sort_by(|a, b| {
            a.bbox[0]
                .partial_cmp(&b.bbox[0])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let x1 = line.iter().map(|w| w.bbox[0]).fold(f32::MAX, f32::min);
        let y1 = line.iter().map(|w| w.bbox[1]).fold(f32::MAX, f32::min);
        let x2 = line.iter().map(|w| w.bbox[2]).fold(0.0f32, f32::max);
        let y2 = line.iter().map(|w| w.bbox[3]).fold(0.0f32, f32::max);
        hocr.push_str(&format!(
            "<span class='ocr_line' title='bbox {} {} {} {}; baseline 0 0'>",
            x1.round().max(0.0) as u32,
            y1.round().max(0.0) as u32,
            x2.round().max(1.0) as u32,
            y2.round().max(1.0) as u32
        ));

        for (i, word) in line.iter().enumerate() {
            if i > 0 {
                hocr.push(' ');
            }
            hocr.push_str(&format!(
                "<span class='ocrx_word' title='bbox {} {} {} {}'>{}</span>",
                word.bbox[0].round().max(0.0) as u32,
                word.bbox[1].round().max(0.0) as u32,
                word.bbox[2].round().max(1.0) as u32,
                word.bbox[3].round().max(1.0) as u32,
                escape_minimal(&word.text)
            ));
        }
        hocr.push_str("</span>");
    }

    hocr.push_str("</div>");
    hocr
}
#[cfg_attr(feature = "android", allow(unreachable_code))]
pub fn get_available_ram_gb() -> usize {
    // An app gets its heap class, not total RAM; the fallthrough would size AdaptiveConcurrency for a machine that does not exist.
    #[cfg(feature = "android")]
    return crate::android::available_ram_gb();

    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        let mut mem_status = MEMORYSTATUSEX {
            dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };

        // SAFETY: `GlobalMemoryStatusEx` requires a writable `MEMORYSTATUSEX`
        // whose `dwLength` is set to the struct's own size, which is exactly
        // what is constructed above. The pointer is to a live local that
        // outlives the call, and the API writes only within that struct.
        if unsafe { GlobalMemoryStatusEx(&mut mem_status) }.is_ok() {
            let total_ram_gb = mem_status.ullTotalPhys / (1024 * 1024 * 1024);
            return total_ram_gb as usize;
        }
    }

    #[cfg(target_os = "linux")]
    {
        // sysinfo honours parent cgroup limits; refresh RAM only, System::new_all() walks every process.
        let system = sysinfo::System::new_with_specifics(
            sysinfo::RefreshKind::nothing()
                .with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
        );
        let host_bytes = system.total_memory();
        let effective_bytes = system
            .cgroup_limits()
            .map(|limits| limits.total_memory)
            .filter(|&bytes| bytes > 0)
            .map(|bytes| bytes.min(host_bytes))
            .unwrap_or(host_bytes);
        if effective_bytes > 0 {
            return (effective_bytes / (1024 * 1024 * 1024)) as usize;
        }
    }

    8
}

pub async fn shutdown_signal(
    receiver: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
) -> crate::ShutdownSignal {
    loop {
        match receiver.recv().await {
            Ok(signal) => return signal,
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
            // A closed broadcaster is not a shutdown request: pend forever under select!.
            Err(tokio::sync::broadcast::error::RecvError::Closed) => std::future::pending().await,
        }
    }
}

pub async fn await_stage_or_cancel(
    task: &mut tokio::task::JoinHandle<anyhow::Result<()>>,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    stage_name: &str,
    abort_remaining: &[tokio::task::AbortHandle],
) -> anyhow::Result<()> {
    await_stage_or_cancel_with_token(task, shutdown_rx, stage_name, abort_remaining, None).await
}

pub async fn await_stage_or_cancel_with_token(
    task: &mut tokio::task::JoinHandle<anyhow::Result<()>>,
    shutdown_rx: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    stage_name: &str,
    abort_remaining: &[tokio::task::AbortHandle],
    cancellation: Option<&exprim::CancellationToken>,
) -> anyhow::Result<()> {
    tokio::select! {
        result = &mut *task => {
            let result = result.unwrap_or_else(|error| Err(anyhow!("Stage '{stage_name}' panicked: {error}")));
            if result.is_err() { stop_pipeline_stages(task, abort_remaining, cancellation, stage_name).await; }
            result
        }
        signal = shutdown_signal(shutdown_rx) => {
            stop_pipeline_stages(task, abort_remaining, cancellation, stage_name).await;
            Err(anyhow!("Processing cancelled during {stage_name}: {}", signal.message.unwrap_or_else(|| "User requested cancellation".to_string())))
        }
    }
}

async fn stop_pipeline_stages(
    task: &tokio::task::JoinHandle<anyhow::Result<()>>,
    remaining: &[tokio::task::AbortHandle],
    cancellation: Option<&exprim::CancellationToken>,
    stage_name: &str,
) {
    if let Some(cancellation) = cancellation {
        cancellation.cancel();
    }
    task.abort();
    for handle in remaining {
        handle.abort();
    }
    tokio::task::yield_now().await;
    crate::runtime_stats::drain_blocking_workers_on_cancel(stage_name).await;
}

#[derive(Debug)]
pub(crate) struct PipelineLifetime(pub(crate) exprim::CancellationToken);
impl Drop for PipelineLifetime {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub fn supervise_pipeline_stages<'a>(
    stages: Vec<(&'static str, tokio::task::JoinHandle<anyhow::Result<()>>)>,
    shutdown_rx: &'a mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    cancellation: &'a exprim::CancellationToken,
    peers: &'a [tokio::task::AbortHandle],
) -> impl std::future::Future<Output = anyhow::Result<()>> + 'a {
    use futures_util::{StreamExt, stream::FuturesUnordered};

    struct RunningStages {
        cancellation: Option<exprim::CancellationToken>,
        abort: Vec<tokio::task::AbortHandle>,
    }
    impl Drop for RunningStages {
        fn drop(&mut self) {
            if let Some(cancellation) = &self.cancellation {
                cancellation.cancel();
            }
            for stage in &self.abort {
                stage.abort();
            }
        }
    }

    let mut guard = Some(RunningStages {
        cancellation: Some(cancellation.clone()),
        abort: stages
            .iter()
            .map(|(_, stage)| stage.abort_handle())
            .chain(peers.iter().cloned())
            .collect(),
    });
    async move {
        let mut pending: FuturesUnordered<_> = stages
            .into_iter()
            .map(|(name, stage)| async move {
                stage
                    .await
                    .unwrap_or_else(|error| Err(anyhow!("Stage '{name}' panicked: {error}")))
                    .with_context(|| format!("Stage '{name}' failed"))
            })
            .collect();
        let result = loop {
            tokio::select! {
                result = pending.next() => match result {
                    Some(Ok(())) => {},
                    Some(Err(error)) => break Err(error),
                    None => break Ok(()),
                },
                signal = shutdown_signal(shutdown_rx) => break Err(anyhow!("Processing cancelled: {}", signal.message.unwrap_or_else(|| "User requested cancellation".to_string()))),
            }
        };
        if result.is_err() {
            drop(guard.take());
            while pending.next().await.is_some() {}
            crate::runtime_stats::drain_blocking_workers_on_cancel("pipeline stages").await;
        } else if let Some(mut complete) = guard.take() {
            complete.abort.clear();
            complete.cancellation = None;
        }
        result
    }
}

// Input: JBIG2 takes 0/255 (channels=1) or 0/1 (channels=0); CCITT4 0/255 or bit-packed (channels=0); JPEG gray/RGB.
pub async fn encode_page_data(
    binarized: &[u8],
    width: usize,
    height: usize,
    page_index: usize,
    config: &PipelineConfig,
) -> Result<crate::accumulator::ContentType> {
    let encoding_start = std::time::Instant::now();

    let (encoding_settings, base_format) = match config.text_format() {
        "jbig2" => (
            EncodingSettings::Jbig2(Jbig2Settings {
                pdf_fragment_mode: true,
                mode: config.jbig2_mode(),
                use_jbig2_halftone_segments: false,
            }),
            "jbig2",
        ),
        "ccitt4" => (EncodingSettings::Ccitt4, "ccitt"),
        "jpeg" => (
            EncodingSettings::Jpeg(JpegSettings {
                quality: if config.high_quality_output() { 95 } else { 40 },
                baseline: true,
                optimized: true,
                downsample: false,
            }),
            "jpeg",
        ),
        "djvu" => {
            return Ok(crate::accumulator::ContentType::EncodedImage {
                data: std::sync::Arc::from(vec![]),
                pixel_width: width as u32,
                pixel_height: height as u32,
                format: "djvu-placeholder".to_string(),
            });
        }
        _ => {
            return Err(anyhow::anyhow!(
                "No valid text encoding format specified: {}",
                config.text_format()
            ));
        }
    };

    let binarized_owned = binarized.to_vec();
    let text_format = config.text_format().to_string();
    let encode_sem = get_encode_semaphore();
    let permit = match encode_sem {
        Some(sem) => Some(sem.acquire_owned().await.ok()),
        None => None,
    };
    let encoding_result = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Encode,
        move || {
            let buffer = LegeImageBuffer {
                data: &binarized_owned,
                width: width as u32,
                height: height as u32,
                channels: 1u8,
            };
            EncodingManager::encode(&buffer, &encoding_settings)
                .map_err(|e| anyhow::anyhow!("Encoding failed for format {}: {}", text_format, e))
        },
    )
    .await
    .map_err(|e| anyhow::anyhow!("Encoding task panicked: {}", e))??;
    drop(permit);

    match encoding_result {
        EncodingResult::Standard(data) => {
            if data.is_empty() {
                return Err(anyhow::anyhow!(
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
            Ok(crate::accumulator::ContentType::EncodedImage {
                data: std::sync::Arc::from(data),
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
                return Err(anyhow::anyhow!(
                    "Non-JBIG2 text mode returned JBIG2 payload (Jbig2WithGlobals variant)"
                ));
            }
            if page_data.is_empty() {
                return Err(anyhow::anyhow!(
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

            Ok(crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                page_data: std::sync::Arc::from(page_data),
                global_data: std::sync::Arc::from(global_data),
                pixel_width: width as u32,
                pixel_height: height as u32,
            })
        }
    }
}

use std::path::PathBuf;
use tokio::sync::mpsc;

#[cfg(test)]
fn drain_ready_values<T>(
    buffer: &mut std::collections::BTreeMap<usize, T>,
    next_expected: &mut usize,
) -> Vec<T> {
    let mut ready = Vec::new();
    while let Some(value) = buffer.remove(next_expected) {
        ready.push(value);
        *next_expected += 1;
    }
    ready
}

#[derive(Debug)]
pub struct EncodedReservation {
    _permit: tokio::sync::OwnedSemaphorePermit,
    mb: u32,
}

impl EncodedReservation {
    pub fn mb(&self) -> u32 {
        self.mb
    }
}

pub fn encoded_budget_mb() -> usize {
    std::env::var("LEGE_ENCODED_BUDGET_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(256)
}

pub fn encoded_page_bytes(page: &crate::accumulator::Page) -> usize {
    let mut bytes = page.hocr_text.as_ref().map_or(0, String::len);
    bytes += page.binarized.as_ref().map_or(0, Vec::len);
    for element in &page.elements {
        bytes += match &element.content {
            crate::accumulator::ContentType::EncodedImage { data, .. } => data.len(),
            crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                page_data,
                global_data,
                ..
            } => page_data.len() + global_data.len(),
            crate::accumulator::ContentType::Jbig2Mask {
                page_data,
                global_data,
                ..
            } => page_data.len() + global_data.len(),
            crate::accumulator::ContentType::GlyphText { .. } => 0,
        };
    }
    bytes
}

pub fn encoded_charge_mb(page: &crate::accumulator::Page) -> u32 {
    encoded_page_bytes(page)
        .div_ceil(1024 * 1024)
        .max(1)
        .min(u32::MAX as usize) as u32
}

pub async fn reserve_encoded_bytes(
    budget: &Arc<Semaphore>,
    budget_mb: usize,
    page_index: usize,
    page: &crate::accumulator::Page,
) -> Result<EncodedReservation> {
    let charge_mb = encoded_charge_mb(page);
    let clamped_mb = charge_mb.min(budget_mb.max(1).min(u32::MAX as usize) as u32);
    if clamped_mb < charge_mb {
        info_log!(
            "Page {} queues ~{} MiB of encoded output, over the {} MiB encoded budget; admitting it alone",
            page_index + 1,
            charge_mb,
            budget_mb.max(1),
        );
    }
    let permit = budget
        .clone()
        .acquire_many_owned(clamped_mb)
        .await
        .map_err(|_| anyhow!("encoded output admission semaphore closed"))?;
    Ok(EncodedReservation {
        _permit: permit,
        mb: clamped_mb,
    })
}

#[derive(Debug)]
pub enum WriterMessage {
    AppendPage {
        page: crate::accumulator::Page,
        page_index: usize,
        reservation: Option<EncodedReservation>,
    },
    // Must arrive before Finalize; empty source_to_output = identity mapping.
    SetBookmarks {
        bookmarks: Vec<crate::pagerender::OwnedBookmarkNode>,
        source_to_output: std::collections::HashMap<usize, usize>,
    },
    SetSyntheticOutline(Vec<lege_pdf_write::outline::OutlineItem>),
    SetDocumentIdentity {
        title: Option<String>,
        author: Option<String>,
    },
    // Must arrive before Finalize; pages reference the fonts by reserved ids.
    SetGlyphFonts(Vec<lege_pdf_write::font::EmbeddedFont>),
    Finalize,
    Abort,
}

#[derive(Debug)]
enum PdfWriterState {
    Collecting,
    Finalizing,
    Published,
    Aborted,
    Failed(String),
}

struct PdfWriterControl {
    state: std::sync::Mutex<PdfWriterState>,
    cancellation: exprim::CancellationToken,
    #[cfg(test)]
    before_publish: std::sync::Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            std::sync::mpsc::Receiver<()>,
        )>,
    >,
}

impl PdfWriterControl {
    fn new(cancellation: exprim::CancellationToken) -> Self {
        Self {
            state: std::sync::Mutex::new(PdfWriterState::Collecting),
            cancellation,
            #[cfg(test)]
            before_publish: std::sync::Mutex::new(None),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PdfWriterState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn stopped(state: &PdfWriterState) -> anyhow::Error {
        match state {
            PdfWriterState::Failed(reason) => anyhow!("PDF writer failed: {reason}"),
            _ => anyhow!("PDF writer is {state:?}"),
        }
    }

    fn abort(&self) {
        let mut state = self.lock();
        if !matches!(
            *state,
            PdfWriterState::Published | PdfWriterState::Failed(_)
        ) {
            *state = PdfWriterState::Aborted;
            self.cancellation.cancel();
        }
    }
}

#[must_use = "await the finalization with wait(); dropping it cancels publication"]
pub struct PdfWriterFinalization {
    control: Arc<PdfWriterControl>,
}

impl Drop for PdfWriterFinalization {
    fn drop(&mut self) {
        self.control.abort();
    }
}

impl PdfWriterFinalization {
    pub async fn wait(
        self,
        task: &mut tokio::task::JoinHandle<anyhow::Result<()>>,
        shutdown: &mut tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
    ) -> anyhow::Result<()> {
        tokio::select! {
            result = &mut *task => result.map_err(|error| anyhow!("PDF writer task panicked: {error}"))?,
            _ = shutdown_signal(shutdown) => {
                self.control.cancellation.cancel();
                self.control.abort();
                // Blocking finalization cannot be aborted; its publication outcome decides whether commit or cancellation won.
                (&mut *task).await.map_err(|error| anyhow!("PDF writer task panicked: {error}"))?
            }
        }
    }
}

#[derive(Clone)]
pub struct PdfWriterHandle {
    sender: mpsc::Sender<WriterMessage>,
    control: Arc<PdfWriterControl>,
}

impl Drop for PdfWriterHandle {
    fn drop(&mut self) {
        if self.sender.strong_count() == 1 {
            let mut state = self.control.lock();
            if matches!(*state, PdfWriterState::Collecting) {
                *state = PdfWriterState::Aborted;
                self.control.cancellation.cancel();
            }
        }
    }
}

impl PdfWriterHandle {
    fn stopped(&self) -> anyhow::Error {
        PdfWriterControl::stopped(&self.control.lock())
    }

    pub fn abort(&self) {
        self.control.abort();
        let _ = self.sender.try_send(WriterMessage::Abort);
    }

    async fn send(&self, message: WriterMessage) -> anyhow::Result<()> {
        let permit = self.sender.reserve().await.map_err(|_| self.stopped())?;
        let mut state = self.control.lock();
        if !matches!(*state, PdfWriterState::Collecting) {
            return Err(PdfWriterControl::stopped(&state));
        }
        if self.control.cancellation.is_cancelled() {
            *state = PdfWriterState::Aborted;
            return Err(PdfWriterControl::stopped(&state));
        }
        if matches!(message, WriterMessage::Finalize) {
            *state = PdfWriterState::Finalizing;
        }
        permit.send(message);
        Ok(())
    }

    pub async fn send_page(
        &self,
        page: crate::accumulator::Page,
        page_index: usize,
        reservation: Option<EncodedReservation>,
    ) -> Result<(), anyhow::Error> {
        self.send(WriterMessage::AppendPage {
            page,
            page_index,
            reservation,
        })
        .await?;
        Ok(())
    }

    pub async fn send_bookmarks(
        &self,
        bookmarks: Vec<crate::pagerender::OwnedBookmarkNode>,
        source_to_output: std::collections::HashMap<usize, usize>,
    ) -> Result<(), anyhow::Error> {
        self.send(WriterMessage::SetBookmarks {
            bookmarks,
            source_to_output,
        })
        .await?;
        Ok(())
    }

    pub async fn send_synthetic_outline(
        &self,
        items: Vec<lege_pdf_write::outline::OutlineItem>,
    ) -> Result<(), anyhow::Error> {
        self.send(WriterMessage::SetSyntheticOutline(items)).await?;
        Ok(())
    }

    pub async fn send_document_identity(
        &self,
        title: Option<String>,
        author: Option<String>,
    ) -> Result<(), anyhow::Error> {
        self.send(WriterMessage::SetDocumentIdentity { title, author })
            .await?;
        Ok(())
    }

    pub async fn send_glyph_fonts(
        &self,
        fonts: Vec<lege_pdf_write::font::EmbeddedFont>,
    ) -> Result<(), anyhow::Error> {
        self.send(WriterMessage::SetGlyphFonts(fonts)).await?;
        Ok(())
    }

    pub async fn finalize(self) -> Result<PdfWriterFinalization, anyhow::Error> {
        self.send(WriterMessage::Finalize).await?;
        Ok(PdfWriterFinalization {
            control: Arc::clone(&self.control),
        })
    }
}

pub fn spawn_pdf_writer_actor(
    output_path: PathBuf,
    total_pages: usize,
    progress_tracker: crate::progress::ProgressTracker,
    use_margin_label: bool,
    channel_capacity: usize,
) -> (
    PdfWriterHandle,
    tokio::task::JoinHandle<Result<(), anyhow::Error>>,
) {
    spawn_pdf_writer_actor_cancellable(
        output_path,
        total_pages,
        progress_tracker,
        use_margin_label,
        channel_capacity,
        exprim::CancellationToken::new(),
    )
}

pub fn spawn_pdf_writer_actor_cancellable(
    output_path: PathBuf,
    total_pages: usize,
    progress_tracker: crate::progress::ProgressTracker,
    use_margin_label: bool,
    channel_capacity: usize,
    cancellation: exprim::CancellationToken,
) -> (
    PdfWriterHandle,
    tokio::task::JoinHandle<Result<(), anyhow::Error>>,
) {
    let (tx, mut rx) = mpsc::channel::<WriterMessage>(channel_capacity.max(1));

    let control = Arc::new(PdfWriterControl::new(cancellation));
    let handle = PdfWriterHandle {
        sender: tx,
        control: Arc::clone(&control),
    };

    let task = crate::runtime_stats::spawn_blocking(move || {
        let result = run_pdf_writer(
            &mut rx,
            &control,
            &output_path,
            total_pages,
            &progress_tracker,
            use_margin_label,
        );
        if let Err(error) = &result {
            let mut state = control.lock();
            if !matches!(*state, PdfWriterState::Aborted) {
                *state = PdfWriterState::Failed(format!("{error:#}"));
            }
        }
        result
    });

    (handle, task)
}

type PdfDocumentWriter = lege_pdf_write::writer::DocumentWriter<std::io::BufWriter<std::fs::File>>;

fn run_pdf_writer(
    rx: &mut mpsc::Receiver<WriterMessage>,
    control: &PdfWriterControl,
    output_path: &std::path::Path,
    total_pages: usize,
    progress_tracker: &crate::progress::ProgressTracker,
    use_margin_label: bool,
) -> anyhow::Result<()> {
    use lege_pdf_write::meta::PdfProfile;
    use lege_pdf_write::writer::DocumentWriter;
    use std::io::BufWriter;

    let parent = output_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(parent)?;
    let temporary = tempfile::NamedTempFile::new_in(parent).map_err(|e| {
        anyhow::anyhow!(
            "Failed to create temporary output for {}: {}",
            output_path.display(),
            e
        )
    })?;
    let file = temporary.reopen().map_err(|e| {
        anyhow::anyhow!(
            "Failed to open temporary output for {}: {}",
            output_path.display(),
            e
        )
    })?;
    let mut writer =
        // Pdf17 keeps per-page text layers and no PDF/A metadata; PdfA1b would newly emit OutputIntent/Info.
        DocumentWriter::with_profile(BufWriter::new(file), total_pages, PdfProfile::Pdf17)
            .map_err(|e| anyhow::anyhow!("Failed to init PDF writer: {}", e))?;

    let embedded = crate::unicode_font::get_unicode_font();
    let embedded_available = embedded.is_some();
    if let Some(ref u) = embedded {
        writer.set_embedded_font(crate::pdf_artifact::embedded_font_from(u));
    }

    let mut pages_written = 0usize;
    let mut pending_bookmarks: Option<(
        Vec<crate::pagerender::OwnedBookmarkNode>,
        std::collections::HashMap<usize, usize>,
    )> = None;
    let mut pending_synthetic: Option<Vec<lege_pdf_write::outline::OutlineItem>> = None;

    info_log!("[PdfWriterActor] Started (lege-pdf-write), waiting for pages...");

    loop {
        let msg = rx
            .blocking_recv()
            .ok_or_else(|| anyhow!("PDF writer closed without finalization"))?;
        if control.cancellation.is_cancelled() || matches!(*control.lock(), PdfWriterState::Aborted)
        {
            return Err(anyhow!("PDF writer cancelled before output publication"));
        }
        match msg {
            WriterMessage::AppendPage {
                page,
                page_index,
                reservation,
            } => {
                let _writer_stage =
                    crate::runtime_stats::enter_stage(crate::runtime_stats::Stage::Writer);
                let _queued_tracked = reservation.as_ref().map(|reservation| {
                    crate::runtime_stats::track_memory_bytes(
                        crate::runtime_stats::MemoryGauge::QueuedEncoded,
                        reservation.mb() as usize,
                    )
                });
                write_pdf_page(&mut writer, &page, page_index, embedded_available)?;

                pages_written += 1;
                report_pdf_append_progress(
                    progress_tracker,
                    pages_written,
                    total_pages,
                    use_margin_label,
                );
            }
            WriterMessage::SetBookmarks {
                bookmarks,
                source_to_output,
            } => {
                pending_bookmarks = Some((bookmarks, source_to_output));
            }
            WriterMessage::SetSyntheticOutline(items) => {
                pending_synthetic = Some(items);
            }
            WriterMessage::SetGlyphFonts(fonts) => {
                writer.set_glyph_fonts(fonts);
            }
            WriterMessage::SetDocumentIdentity { title, author } => {
                writer.set_metadata(lege_pdf_write::meta::DocumentMeta {
                    title: title.unwrap_or_default(),
                    author: author.unwrap_or_default(),
                    subject: String::new(),
                    keywords: String::new(),
                    ..Default::default()
                });
            }
            WriterMessage::Abort => {
                return Err(anyhow!("PDF writer cancelled before output publication"));
            }
            WriterMessage::Finalize => {
                info_log!(
                    "[PdfWriterActor] Finalize requested, written {} of {} pages",
                    pages_written,
                    total_pages
                );
                if pages_written != total_pages {
                    return Err(anyhow::anyhow!(
                        "[PdfWriterActor] Refusing to finalize incomplete PDF: wrote {} of {} pages",
                        pages_written,
                        total_pages
                    ));
                }
                break;
            }
        }
    }

    publish_pdf_output(
        writer,
        temporary,
        control,
        output_path,
        pending_bookmarks,
        pending_synthetic,
    )?;

    info_log!("[PdfWriterActor] Shutting down");
    Ok(())
}

fn write_pdf_page(
    writer: &mut PdfDocumentWriter,
    page: &crate::accumulator::Page,
    page_index: usize,
    embedded_available: bool,
) -> anyhow::Result<()> {
    let (artifact, globals) = match crate::pdf_artifact::page_to_artifact(page, embedded_available)
    {
        Ok(v) => v,
        Err(e) => {
            crate::warn_log!(
                "[PdfWriterActor] Failed to convert page {}: {}",
                page_index,
                e
            );
            return Err(anyhow::anyhow!(
                "Failed to convert page {}: {}",
                page_index,
                e
            ));
        }
    };
    for (id, bytes) in globals {
        writer.register_shared(id, bytes);
    }
    if let Err(e) = writer.add_page(&artifact) {
        crate::warn_log!(
            "[PdfWriterActor] Failed to write page {}: {}",
            page_index,
            e
        );
        return Err(anyhow::anyhow!(
            "Failed to write page {}: {}",
            page_index,
            e
        ));
    }
    Ok(())
}

fn report_pdf_append_progress(
    progress_tracker: &crate::progress::ProgressTracker,
    pages_written: usize,
    total_pages: usize,
    use_margin_label: bool,
) {
    let is_last_page = pages_written == total_pages;
    if !is_last_page && !pages_written.is_multiple_of(5) {
        return;
    }
    if use_margin_label {
        progress_tracker.update(crate::progress::ProcessingStatus::PdfAppendMargin {
            current: pages_written,
            total: total_pages,
        });
    } else {
        progress_tracker.update(crate::progress::ProcessingStatus::PdfAppend {
            current: pages_written,
            total: total_pages,
        });
    }
}

fn publish_pdf_output(
    mut writer: PdfDocumentWriter,
    temporary: tempfile::NamedTempFile,
    control: &PdfWriterControl,
    output_path: &std::path::Path,
    pending_bookmarks: Option<(
        Vec<crate::pagerender::OwnedBookmarkNode>,
        std::collections::HashMap<usize, usize>,
    )>,
    pending_synthetic: Option<Vec<lege_pdf_write::outline::OutlineItem>>,
) -> anyhow::Result<()> {
    use std::io::Write;

    let _writer_stage = crate::runtime_stats::enter_stage(crate::runtime_stats::Stage::Writer);
    let source_outline = pending_bookmarks
        .map(|(bookmarks, source_to_output)| bookmarks_to_outline(&bookmarks, &source_to_output))
        .unwrap_or_default();
    let outline = merge_outline(source_outline, pending_synthetic);
    if !outline.is_empty() {
        writer.set_bookmarks(outline);
    }
    let mut inner = writer
        .finalize()
        .map_err(|e| anyhow::anyhow!("Finalize failed: {}", e))?;
    inner
        .flush()
        .map_err(|e| anyhow::anyhow!("Failed to flush output: {}", e))?;
    inner
        .get_ref()
        .sync_all()
        .map_err(|e| anyhow::anyhow!("Failed to sync output: {}", e))?;
    drop(inner);
    #[cfg(test)]
    if let Some((ready, resume)) = control.before_publish.lock().unwrap().take() {
        let _ = ready.send(());
        resume
            .recv()
            .map_err(|_| anyhow!("test publication gate disconnected"))?;
    }
    let mut state = control.lock();
    if control.cancellation.is_cancelled() || !matches!(*state, PdfWriterState::Finalizing) {
        *state = PdfWriterState::Aborted;
        return Err(anyhow!("PDF writer cancelled before output publication"));
    }
    temporary.persist(output_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to publish output {}: {}",
            output_path.display(),
            e.error
        )
    })?;
    *state = PdfWriterState::Published;
    crate::success_log!("[PdfWriterActor] PDF written to: {}", output_path.display());
    Ok(())
}

pub(crate) fn bookmarks_to_outline(
    nodes: &[crate::pagerender::OwnedBookmarkNode],
    source_to_output: &std::collections::HashMap<usize, usize>,
) -> Vec<lege_pdf_write::outline::OutlineItem> {
    let mut out = Vec::new();
    for node in nodes {
        let out_idx = if node.source_page == usize::MAX {
            None
        } else if source_to_output.is_empty() {
            Some(node.source_page)
        } else {
            source_to_output.get(&node.source_page).copied()
        };
        let children = bookmarks_to_outline(&node.children, source_to_output);
        match out_idx {
            Some(out_idx) => out.push(lege_pdf_write::outline::OutlineItem {
                title: node.title.clone(),
                page_index: out_idx as u32,
                top: None,
                children,
            }),
            None => out.extend(children),
        }
    }
    out
}

pub(crate) fn merge_outline(
    source: Vec<lege_pdf_write::outline::OutlineItem>,
    synthetic: Option<Vec<lege_pdf_write::outline::OutlineItem>>,
) -> Vec<lege_pdf_write::outline::OutlineItem> {
    if source.is_empty() {
        synthetic.unwrap_or_default()
    } else {
        source
    }
}

#[cfg(test)]
mod tests {
    use super::{await_stage_or_cancel_with_token, supervise_pipeline_stages};
    use std::sync::Arc;

    struct SignalOnDrop(Option<tokio::sync::oneshot::Sender<()>>);

    impl Drop for SignalOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_stage_error_aborts_siblings_and_cancels_blocking_work() {
        let (_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        let cancellation = exprim::CancellationToken::new();
        let mut failed = tokio::spawn(async { Err(anyhow::anyhow!("injected stage failure")) });
        let sibling = tokio::spawn(std::future::pending::<anyhow::Result<()>>());
        let result = await_stage_or_cancel_with_token(
            &mut failed,
            &mut shutdown,
            "encoding",
            &[sibling.abort_handle()],
            Some(&cancellation),
        )
        .await;
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected stage failure")
        );
        assert!(cancellation.is_cancelled());
        assert!(sibling.await.unwrap_err().is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_supervisor_observes_downstream_failure_before_upstream_finishes() {
        let (_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        let cancellation = exprim::CancellationToken::new();
        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let upstream = tokio::spawn(async move {
            let _guard = SignalOnDrop(Some(dropped_tx));
            let _ = started_tx.send(());
            std::future::pending::<anyhow::Result<()>>().await
        });
        started_rx.await.unwrap();
        let downstream = tokio::spawn(async { Err(anyhow::anyhow!("downstream failed")) });
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            supervise_pipeline_stages(
                vec![("render", upstream), ("encode", downstream)],
                &mut shutdown,
                &cancellation,
                &[],
            ),
        )
        .await
        .unwrap();
        assert!(result.unwrap_err().to_string().contains("encode"));
        assert!(cancellation.is_cancelled());
        dropped_rx
            .await
            .expect("upstream must be dropped before supervisor returns");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_closed_shutdown_channel_does_not_starve_a_stage() {
        let (tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        drop(tx);
        let cancellation = exprim::CancellationToken::new();
        let mut stage = tokio::spawn(async {
            tokio::task::yield_now().await;
            Ok(())
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            await_stage_or_cancel_with_token(
                &mut stage,
                &mut shutdown,
                "test",
                &[],
                Some(&cancellation),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(!cancellation.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_unpolled_supervisor_still_owns_and_aborts_its_stages() {
        let (_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        let cancellation = exprim::CancellationToken::new();
        let (dropped, observed) = tokio::sync::oneshot::channel();
        let (started, ready) = tokio::sync::oneshot::channel();
        let stage = tokio::spawn(async move {
            let _guard = SignalOnDrop(Some(dropped));
            let _ = started.send(());
            std::future::pending::<anyhow::Result<()>>().await
        });
        ready.await.unwrap();
        let future =
            supervise_pipeline_stages(vec![("render", stage)], &mut shutdown, &cancellation, &[]);
        drop(future);
        assert!(cancellation.is_cancelled());
        timeout(Duration::from_secs(2), observed)
            .await
            .unwrap()
            .unwrap();
    }
    use tokio::sync::mpsc;
    use tokio::time::{Duration, timeout};

    use super::{
        PdfWriterHandle, WriterMessage, bookmarks_to_outline, drain_ready_values,
        image_detection_overlaps_substantive_text, merge_outline, should_keep_image_overlay,
        should_preserve_cover_page, should_treat_as_cover_page, spawn_pdf_writer_actor,
    };
    use crate::engine::Detection;
    use crate::pipeline::config::{PageRange, PipelineConfig};
    use crate::types::{CoverFormat, LABEL_CLASSIFIER, category_for_class, class_id_for};

    fn detection(class_name: &str, bbox: [f32; 4]) -> Detection {
        let class_id = class_id_for(class_name).expect("known layout class");
        Detection {
            class_id,
            class_name: Some(class_name.to_string()),
            confidence: 0.9,
            bbox,
            category: category_for_class(class_id),
            context: None,
        }
    }

    fn empty_page(index: usize) -> crate::accumulator::Page {
        crate::accumulator::Page {
            width: 1.0,
            height: 1.0,
            elements: Vec::new(),
            hocr_text: None,
            index,
            binarized: None,
            quarter_turns: 0,
        }
    }

    fn node(
        title: &str,
        source_page: usize,
        children: Vec<crate::pagerender::OwnedBookmarkNode>,
    ) -> crate::pagerender::OwnedBookmarkNode {
        crate::pagerender::OwnedBookmarkNode {
            title: title.to_string(),
            source_page,
            top: None,
            children,
        }
    }

    fn item(title: &str, page_index: u32) -> lege_pdf_write::outline::OutlineItem {
        lege_pdf_write::outline::OutlineItem {
            title: title.to_string(),
            page_index,
            top: None,
            children: Vec::new(),
        }
    }

    #[test]
    fn a_source_outline_beats_a_synthesized_one() {
        let merged = merge_outline(
            vec![item("Preface", 0), item("Chapter I", 4)],
            Some(vec![item("Synthesized", 2)]),
        );
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].title, "Preface");
    }

    #[test]
    fn an_image_box_is_kept_as_an_overlay_unless_it_lies_on_text() {
        let image = detection("image", [0.0, 0.0, 256.0, 128.0]);
        assert!(should_keep_image_overlay(
            &image,
            &[image.clone()],
            &LABEL_CLASSIFIER
        ));
        let text = detection("text", [100.0, 0.0, 256.0, 128.0]);
        assert!(!should_keep_image_overlay(
            &image,
            &[image.clone(), text],
            &LABEL_CLASSIFIER
        ));
    }

    #[test]
    fn small_caption_overlap_does_not_discard_a_real_image() {
        let image = detection("image", [0.0, 0.0, 100.0, 100.0]);
        let caption = detection("text", [0.0, 95.0, 100.0, 105.0]);
        assert!(!image_detection_overlaps_substantive_text(
            &image,
            &[image.clone(), caption],
            &LABEL_CLASSIFIER,
        ));
    }

    #[test]
    fn a_synthesized_outline_fills_the_gap_and_nothing_fills_neither() {
        let merged = merge_outline(Vec::new(), Some(vec![item("Chapter I", 3)]));
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].title, "Chapter I");

        assert!(merge_outline(Vec::new(), None).is_empty());
        assert!(merge_outline(Vec::new(), Some(Vec::new())).is_empty());
    }

    #[test]
    fn a_page_range_shifts_indexes_and_promotes_orphaned_children() {
        let map: std::collections::HashMap<usize, usize> =
            (10..14).enumerate().map(|(out, src)| (src, out)).collect();
        let bookmarks = vec![node(
            "Part One",
            3,
            vec![
                node("Chapter I", 10, vec![]),
                node("Chapter II", 12, vec![]),
            ],
        )];

        let outline = bookmarks_to_outline(&bookmarks, &map);

        assert_eq!(
            outline.len(),
            2,
            "the unreachable parent does not take its children with it"
        );
        assert_eq!(outline[0].title, "Chapter I");
        assert_eq!(outline[0].page_index, 0);
        assert_eq!(outline[1].page_index, 2);
        assert!(outline[0].top.is_none(), "preserved nodes keep /Fit");
    }

    #[test]
    fn a_full_document_run_maps_source_pages_through_unchanged() {
        let outline = bookmarks_to_outline(
            &[node("Chapter I", 7, vec![node("Section 1.1", 9, vec![])])],
            &std::collections::HashMap::new(),
        );
        assert_eq!(outline.len(), 1);
        assert_eq!(outline[0].page_index, 7);
        assert_eq!(outline[0].children[0].page_index, 9);
    }

    #[test]
    fn out_of_order_pages_drain_in_order() {
        let mut buffer = std::collections::BTreeMap::new();
        let mut next_expected = 0usize;
        buffer.insert(2usize, "two");
        buffer.insert(0usize, "zero");
        buffer.insert(1usize, "one");

        let ready = drain_ready_values(&mut buffer, &mut next_expected);

        assert_eq!(ready, vec!["zero", "one", "two"]);
        assert!(buffer.is_empty());
        assert_eq!(next_expected, 3);
    }

    #[test]
    fn cover_is_only_source_page_one_when_it_is_first_in_the_job() {
        let mut config = PipelineConfig::new().expect("pipeline config");

        assert!(should_treat_as_cover_page(0, &config));
        assert!(!should_treat_as_cover_page(1, &config));

        config.set_page_range(Some(PageRange::new(1, 10).unwrap()));
        assert!(should_treat_as_cover_page(0, &config));

        config.set_page_range(Some(PageRange::new(2, 10).unwrap()));
        assert!(!should_treat_as_cover_page(0, &config));
        assert!(!should_treat_as_cover_page(1, &config));
    }

    #[test]
    fn disabled_cover_format_routes_page_one_through_body_processing() {
        let mut config = PipelineConfig::new().expect("pipeline config");
        assert!(should_preserve_cover_page(0, &config));

        config.set_cover_format(CoverFormat::None);
        assert!(!should_preserve_cover_page(0, &config));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn bounded_writer_handle_applies_backpressure() {
        let (tx, mut rx) = mpsc::channel::<WriterMessage>(1);
        let handle = PdfWriterHandle {
            sender: tx,
            control: Arc::new(super::PdfWriterControl::new(
                exprim::CancellationToken::new(),
            )),
        };

        handle
            .send_page(empty_page(0), 0, None)
            .await
            .expect("first send");

        let second_send = tokio::spawn({
            let handle = handle.clone();
            async move { handle.send_page(empty_page(1), 1, None).await }
        });
        let mut second_send = Box::pin(second_send);

        assert!(
            timeout(Duration::from_millis(50), &mut second_send)
                .await
                .is_err()
        );

        let _ = rx.recv().await.expect("message");

        let completed = timeout(Duration::from_millis(200), &mut second_send)
            .await
            .expect("send should finish")
            .expect("join");
        completed.expect("send ok");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn aborted_writer_never_truncates_the_destination() {
        let directory = tempfile::tempdir().expect("temporary output directory");
        let output = directory.path().join("result.pdf");
        std::fs::write(&output, b"last-good-output").expect("seed destination");
        let manager = crate::progress::ProgressManager::new();
        let tracker = manager.create_tracker();

        let (handle, task) = spawn_pdf_writer_actor(output.clone(), 1, tracker, false, 1);
        handle.abort();
        let result = timeout(Duration::from_secs(2), task)
            .await
            .expect("aborted writer must exit");
        assert!(result.unwrap().is_err());

        assert_eq!(
            std::fs::read(output).expect("preserved destination"),
            b"last-good-output"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_writer_closure_without_finalize_is_an_abort() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("result.pdf");
        std::fs::write(&output, b"last-good-output").unwrap();
        let tracker = crate::progress::ProgressManager::new().create_tracker();
        let (handle, task) = spawn_pdf_writer_actor(output.clone(), 1, tracker, false, 1);
        drop(handle);
        let result = timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        assert!(result.is_err());
        assert_eq!(std::fs::read(output).unwrap(), b"last-good-output");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_writer_rejects_late_producers_and_publishes_once() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("result.pdf");
        let tracker = crate::progress::ProgressManager::new().create_tracker();
        let (handle, mut task) = spawn_pdf_writer_actor(output.clone(), 1, tracker, false, 1);
        handle.send_page(empty_page(0), 0, None).await.unwrap();
        let late = handle.clone();
        let completion = handle.finalize().await.unwrap();
        assert!(late.send_page(empty_page(1), 1, None).await.is_err());
        let (_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        completion.wait(&mut task, &mut shutdown).await.unwrap();
        assert!(std::fs::read(output).unwrap().starts_with(b"%PDF-"));
        assert!(late.finalize().await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_writer_cancellation_before_commit_preserves_destination() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("result.pdf");
        std::fs::write(&output, b"last-good-output").unwrap();
        let tracker = crate::progress::ProgressManager::new().create_tracker();
        let (handle, mut task) = spawn_pdf_writer_actor(output.clone(), 1, tracker, false, 1);
        let control = Arc::clone(&handle.control);
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        *control.before_publish.lock().unwrap() = Some((ready_tx, resume_rx));
        handle.send_page(empty_page(0), 0, None).await.unwrap();
        let completion = handle.finalize().await.unwrap();
        let (shutdown_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        let waiter = tokio::spawn(async move { completion.wait(&mut task, &mut shutdown).await });
        ready_rx.await.unwrap();
        shutdown_tx
            .send(crate::ShutdownSignal {
                reason: crate::ShutdownReason::UserCancellation,
                message: None,
            })
            .unwrap();
        timeout(Duration::from_secs(2), async {
            while !matches!(*control.lock(), super::PdfWriterState::Aborted) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("waiter must process cancellation before commit");
        resume_tx.send(()).unwrap();
        assert!(waiter.await.unwrap().is_err());
        assert_eq!(std::fs::read(output).unwrap(), b"last-good-output");
        assert_eq!(
            std::fs::read_dir(directory.path()).unwrap().count(),
            1,
            "temporary output must be discarded"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_writer_publication_wins_a_late_shutdown_signal() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("result.pdf");
        let tracker = crate::progress::ProgressManager::new().create_tracker();
        let (handle, mut task) = spawn_pdf_writer_actor(output.clone(), 1, tracker, false, 1);
        handle.send_page(empty_page(0), 0, None).await.unwrap();
        let completion = handle.finalize().await.unwrap();
        timeout(Duration::from_secs(2), async {
            while !task.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (shutdown_tx, mut shutdown) = tokio::sync::broadcast::channel(1);
        shutdown_tx
            .send(crate::ShutdownSignal {
                reason: crate::ShutdownReason::UserCancellation,
                message: None,
            })
            .unwrap();
        completion.wait(&mut task, &mut shutdown).await.unwrap();
        assert!(std::fs::read(output).unwrap().starts_with(b"%PDF-"));
    }

    #[test]
    fn encoded_charge_counts_payloads_text_and_stencil() {
        use super::{encoded_charge_mb, encoded_page_bytes};

        let mut page = empty_page(0);
        assert_eq!(encoded_page_bytes(&page), 0);
        assert_eq!(encoded_charge_mb(&page), 1);

        page.elements.push(crate::accumulator::ContentElement {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
            content: crate::accumulator::ContentType::EncodedImage {
                data: std::sync::Arc::from(vec![0u8; 100]),
                pixel_width: 10,
                pixel_height: 10,
                format: "jpeg".to_string(),
            },
        });
        page.hocr_text = Some("x".repeat(50));
        page.binarized = Some(vec![0u8; 25]);
        assert_eq!(encoded_page_bytes(&page), 175);
        assert_eq!(encoded_charge_mb(&page), 1);

        page.elements.push(crate::accumulator::ContentElement {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
            content: crate::accumulator::ContentType::Jbig2ImageWithGlobals {
                page_data: std::sync::Arc::from(vec![0u8; 2 * 1024 * 1024]),
                global_data: std::sync::Arc::from(vec![0u8; 1024]),
                pixel_width: 10,
                pixel_height: 10,
            },
        });
        assert_eq!(encoded_charge_mb(&page), 3);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn encoded_reservation_releases_on_drop_and_clamps_oversize() {
        use super::{encoded_budget_mb, reserve_encoded_bytes};
        use std::sync::Arc;
        use tokio::sync::Semaphore;

        assert!(encoded_budget_mb() >= 1);
        let budget = Arc::new(Semaphore::new(2));
        let mut page = empty_page(0);
        page.hocr_text = Some("x".repeat(3 * 1024 * 1024));

        let reservation = reserve_encoded_bytes(&budget, 2, 0, &page)
            .await
            .expect("oversized encoded page admitted");
        assert_eq!(reservation.mb(), 2);
        assert_eq!(budget.available_permits(), 0);
        drop(reservation);
        assert_eq!(budget.available_permits(), 2);
    }
}
