use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use std::sync::LazyLock;
use tokio::sync::Semaphore;

use lege_ocr::engine::default_engine;
use lege_ocr::fast as ocr_fast;
use lege_ocr::hocr::{adjust_offsets, finalize, strip_to_body};

use crate::ocr::orient::{PageFrame, Upright};
use crate::reflow::ReflowPage;
#[cfg(not(lege_paddle_ocr))]
use crate::reflow::{PlacedKind, PxRect};

// Paddle shares one GPU engine: 2 jobs overlap CPU cleaning with inference without queueing page tensors.
pub static OCR_SEMAPHORE: LazyLock<Semaphore> = LazyLock::new(|| {
    #[cfg(all(target_os = "linux", not(feature = "paddle-ocr")))]
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(all(target_os = "linux", not(feature = "paddle-ocr")))]
    let permits = cores.clamp(2, 8);
    #[cfg(any(not(target_os = "linux"), feature = "paddle-ocr"))]
    let permits = 2;
    Semaphore::new(permits)
});

pub fn should_use_region_ocr(
    enable_layout_detection: bool,
    detections: &[crate::engine::Detection],
) -> bool {
    let classifier = crate::types::LabelClassifier::default();
    let text_count = detections
        .iter()
        .filter(|d| classifier.should_process_with_ocr(d))
        .count();
    ocr_fast::should_use_region_ocr(enable_layout_detection, text_count)
}

// DBNet needs natural grayscale (fails on the 1bpp mask): clean show-through, keep antialiasing.
pub async fn perform_page_rgb_ocr(
    page_rgb: &RgbImage,
    cleaned_gray: Option<&[u8]>,
    language: &str,
    invert_input: bool,
    frame: Option<PageFrame>,
) -> Result<String> {
    let _permit = OCR_SEMAPHORE
        .acquire()
        .await
        .context("OCR concurrency limiter closed")?;
    let lang = language.to_string();
    let width = page_rgb.width() as usize;
    let height = page_rgb.height() as usize;
    let expected = width
        .checked_mul(height)
        .context("OCR page dimensions overflow")?;
    let (luma, needs_cleaning) = match cleaned_gray {
        Some(gray) if gray.len() == expected => (gray.to_vec(), false),
        Some(gray) => anyhow::bail!(
            "cleaned OCR buffer length {} != {}x{}",
            gray.len(),
            width,
            height
        ),
        None => {
            let mut luma = vec![0u8; expected];
            crate::clean_gray::rgb_to_luma(page_rgb.as_raw(), &mut luma);
            (luma, true)
        }
    };
    run_gray_ocr_job(
        luma,
        width,
        height,
        needs_cleaning,
        invert_input,
        lang,
        frame,
    )
    .await
}

pub async fn perform_page_gray_ocr(
    cleaned_gray: &[u8],
    width: usize,
    height: usize,
    language: &str,
    invert_input: bool,
    frame: Option<PageFrame>,
) -> Result<String> {
    let _permit = OCR_SEMAPHORE
        .acquire()
        .await
        .context("OCR concurrency limiter closed")?;
    let expected = width
        .checked_mul(height)
        .context("OCR page dimensions overflow")?;
    if cleaned_gray.len() != expected {
        anyhow::bail!(
            "cleaned OCR buffer length {} != {}x{}",
            cleaned_gray.len(),
            width,
            height
        );
    }
    run_gray_ocr_job(
        cleaned_gray.to_vec(),
        width,
        height,
        false,
        invert_input,
        language.to_string(),
        frame,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_gray_ocr_job(
    luma: Vec<u8>,
    width: usize,
    height: usize,
    needs_cleaning: bool,
    invert_input: bool,
    lang: String,
    frame: Option<PageFrame>,
) -> Result<String> {
    let result = crate::runtime_stats::spawn_blocking_stage(
        crate::runtime_stats::Stage::Ocr,
        move || -> Result<String> {
            // One gray byte per pixel: Paddle expands to RGB once, at the detector.
            let cleaned = if needs_cleaning {
                let opts =
                    crate::clean_gray::CleanOptions::production_for_height(height, invert_input);
                match crate::clean_gray::clean_gray_page(&luma, width, height, &opts) {
                    Ok(cleaned) => cleaned.pixels,
                    Err(_) => luma,
                }
            } else {
                luma
            };
            if cleaned
                .first()
                .is_none_or(|first| cleaned.iter().all(|value| value == first))
            {
                return Ok(lege_ocr::hocr::build_page_hocr(
                    &[],
                    width as u32,
                    height as u32,
                ));
            }
            let upright = frame.and_then(|f| Upright::of(&f, width as u32, height as u32));
            let gray = match &upright {
                Some(up) => {
                    let (cw, ch) = up.canvas_size();
                    let pixels = up.resample(&cleaned, width as u32, height as u32, 1);
                    GrayImage::from_raw(cw, ch, pixels)
                }
                None => GrayImage::from_raw(width as u32, height as u32, cleaned),
            }
            .context("failed to build cleaned OCR image")?;
            let engine = default_engine();
            let mut lines = engine.ocr_page(&gray, &lang)?;
            if let Some(up) = &upright {
                up.lines_to_page(&mut lines);
            }
            Ok(lege_ocr::hocr::build_page_hocr(
                &lines,
                width as u32,
                height as u32,
            ))
        },
    )
    .await
    .map_err(|err| anyhow::anyhow!("OCR task panicked: {err}"))??;
    Ok(result)
}

type OcrTask = tokio::task::JoinHandle<(Option<String>, [f32; 4])>;

async fn stitch_ocr_tasks(tasks: Vec<OcrTask>, area: &str) -> String {
    let mut stitched = String::new();
    for res in futures_util::future::join_all(tasks).await {
        match res {
            Ok((Some(hocr), bbox)) => {
                let body = strip_to_body(&hocr);
                if body.trim().is_empty() {
                    continue;
                }
                stitched.push_str(&adjust_offsets(
                    &body,
                    bbox[0].round() as i32,
                    bbox[1].round() as i32,
                ));
            }
            Ok((None, bbox)) => log::warn!("{area} OCR produced no text at {bbox:?}"),
            Err(e) => log::warn!("{area} OCR task failed: {e}"),
        }
    }
    stitched
}

async fn whole_page_hocr(
    binarized: &[u8],
    page_width: usize,
    page_height: usize,
    language: &str,
) -> Option<String> {
    let hocr = perform_ocr_on_binarized(binarized.to_vec(), page_width, page_height, language)
        .await
        .ok()?;
    Some(finalize(&strip_to_body(&hocr), page_width, page_height))
}

pub async fn perform_ocr_on_binarized(
    binarized: Vec<u8>,
    width: usize,
    height: usize,
    language: &str,
) -> Result<String> {
    let _permit = OCR_SEMAPHORE.acquire().await;
    let lang = language.to_string();
    let result =
        crate::runtime_stats::spawn_blocking_stage(crate::runtime_stats::Stage::Ocr, move || {
            let engine = default_engine();
            engine.run_image(&binarized, width, height, true, &lang)
        })
        .await?;

    Ok(result.map(|r| r.hocr).unwrap_or_default())
}

pub async fn perform_region_based_ocr(
    binarized: &[u8],
    page_width: usize,
    page_height: usize,
    detections: &[crate::engine::Detection],
    language: &str,
) -> Result<String> {
    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        feature = "tesseract-ocr",
        not(feature = "paddle-ocr")
    ))]
    crate::ocr::check_tesseract_availability_for_language(language)
        .map_err(|e| anyhow::anyhow!("OCR engine unavailable: {e}"))?;

    let classifier = crate::types::LabelClassifier::default();
    let text_regions: Vec<_> = detections
        .iter()
        .filter(|d| classifier.should_process_with_ocr(d))
        .collect();

    let mut tasks = Vec::new();
    for det in &text_regions {
        let bbox = det.bbox;
        let (region_data, rw, rh) =
            ocr_fast::extract_region(binarized, page_width, page_height, bbox)?;
        let lang = language.to_string();
        tasks.push(tokio::spawn(async move {
            let hocr = perform_ocr_on_binarized(region_data, rw, rh, &lang)
                .await
                .ok();
            (hocr, bbox)
        }));
    }

    let stitched = stitch_ocr_tasks(tasks, "region").await;

    if stitched.trim().is_empty() {
        if let Ok(hocr) =
            perform_tiling_based_ocr(binarized, page_width, page_height, language).await
            && !strip_to_body(&hocr).trim().is_empty()
        {
            return Ok(hocr);
        }
        if let Some(hocr) = whole_page_hocr(binarized, page_width, page_height, language).await {
            return Ok(hocr);
        }
    }

    Ok(finalize(&stitched, page_width, page_height))
}

pub async fn perform_tiling_based_ocr(
    binarized: &[u8],
    page_width: usize,
    page_height: usize,
    language: &str,
) -> Result<String> {
    const TILE_HEIGHT: usize = 400;
    const OVERLAP: usize = 50;

    let mut tasks = Vec::new();
    let mut y_start = 0usize;
    while y_start < page_height {
        let y_end = (y_start + TILE_HEIGHT).min(page_height);
        let bbox = [0.0f32, y_start as f32, page_width as f32, y_end as f32];
        let (tile, tw, th) = ocr_fast::extract_region(binarized, page_width, page_height, bbox)?;
        let lang = language.to_string();
        tasks.push(tokio::spawn(async move {
            let hocr = perform_ocr_on_binarized(tile, tw, th, &lang).await.ok();
            (hocr, bbox)
        }));
        if y_end == page_height {
            break;
        }
        y_start = y_start + TILE_HEIGHT - OVERLAP;
    }

    let stitched = stitch_ocr_tasks(tasks, "tile").await;

    if stitched.trim().is_empty()
        && let Some(hocr) = whole_page_hocr(binarized, page_width, page_height, language).await
    {
        return Ok(hocr);
    }

    Ok(finalize(&stitched, page_width, page_height))
}

pub async fn perform_reflow_page_fast_ocr(
    page: &ReflowPage,
    composed: &RgbImage,
    language: &str,
) -> Result<Option<String>> {
    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        feature = "tesseract-ocr",
        not(feature = "paddle-ocr")
    ))]
    crate::ocr::check_tesseract_availability_for_language(language)
        .map_err(|e| anyhow::anyhow!("OCR engine unavailable: {e}"))?;

    #[cfg(lege_paddle_ocr)]
    {
        let _ = page;
        let hocr = perform_page_rgb_ocr(composed, None, language, false, None).await?;
        let body = strip_to_body(&hocr);
        if body.trim().is_empty() {
            return Ok(None);
        }
        return Ok(Some(hocr));
    }

    #[cfg(not(lege_paddle_ocr))]
    {
        let blocks = reflow_output_text_blocks(page);
        if blocks.is_empty() {
            return Ok(None);
        }

        let page_width = composed.width() as usize;
        let page_height = composed.height() as usize;
        if page_width == 0 || page_height == 0 {
            return Ok(None);
        }
        let binarized = binarize_composed(composed);

        let mut tasks = Vec::new();
        for rect in blocks {
            let bbox = [
                rect.x as f32,
                rect.y as f32,
                rect.right() as f32,
                rect.bottom() as f32,
            ];
            let (region_data, rw, rh) =
                match ocr_fast::extract_region(&binarized, page_width, page_height, bbox) {
                    Ok(region) => region,
                    Err(e) => {
                        log::warn!("reflow OCR region extract failed at {bbox:?}: {e}");
                        continue;
                    }
                };
            let lang = language.to_string();
            tasks.push(tokio::spawn(async move {
                let hocr = perform_ocr_on_binarized(region_data, rw, rh, &lang)
                    .await
                    .ok();
                (hocr, bbox)
            }));
        }

        let stitched = stitch_ocr_tasks(tasks, "reflow").await;

        if stitched.trim().is_empty() {
            return Ok(None);
        }
        Ok(Some(finalize(&stitched, page_width, page_height)))
    }
}

#[cfg(not(lege_paddle_ocr))]
fn binarize_composed(img: &RgbImage) -> Vec<u8> {
    img.pixels()
        .map(|p| {
            let luma = (p[0] as u32 * 30 + p[1] as u32 * 59 + p[2] as u32 * 11) / 100;
            if luma < 128 { 0 } else { 255 }
        })
        .collect()
}

#[cfg(not(lege_paddle_ocr))]
fn reflow_output_text_blocks(page: &ReflowPage) -> Vec<PxRect> {
    let mut rects: Vec<PxRect> = page
        .items
        .iter()
        .filter(|it| matches!(it.kind, PlacedKind::Word | PlacedKind::Run))
        .map(|it| it.out_rect)
        .filter(|r| !r.is_empty())
        .collect();
    if rects.is_empty() {
        return Vec::new();
    }
    rects.sort_by_key(|r| (r.y, r.x));

    let mut lines: Vec<PxRect> = Vec::new();
    for r in rects {
        if let Some(last) = lines.last_mut() {
            let overlap = last
                .bottom()
                .min(r.bottom())
                .saturating_sub(last.y.max(r.y));
            let h = r.h.max(1);
            if (overlap as f32) >= 0.5 * (h as f32) {
                *last = last.union(&r);
                continue;
            }
        }
        lines.push(r);
    }

    let mut heights: Vec<u32> = lines.iter().map(|l| l.h).collect();
    heights.sort_unstable();
    let median_h = heights[heights.len() / 2].max(1);

    let mut blocks: Vec<PxRect> = Vec::new();
    for l in lines {
        if let Some(last) = blocks.last_mut() {
            let gap = l.y.saturating_sub(last.bottom());
            if gap <= median_h {
                *last = last.union(&l);
                continue;
            }
        }
        blocks.push(l);
    }
    blocks
}

#[cfg(test)]
mod gray_ocr_tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn gray_ocr_rejects_mismatched_buffer_before_the_engine() {
        let error = perform_page_gray_ocr(&[0u8; 10], 4, 4, "eng", false, None)
            .await
            .expect_err("mismatched gray buffer must bail");
        assert!(error.to_string().contains("cleaned OCR buffer length"));
    }
}

#[cfg(all(test, not(lege_paddle_ocr)))]
mod reflow_fast_tests {
    use super::*;
    use crate::reflow::{PlacedItem, PlacedKind, PxRect, ReflowPage, SourceRef};

    fn word_item(x: u32, y: u32, w: u32, h: u32) -> PlacedItem {
        PlacedItem {
            out_rect: PxRect::new(x, y, w, h),
            src: SourceRef {
                page_index: 0,
                rect: PxRect::new(0, 0, w, h),
            },
            scale: 1.0,
            kind: PlacedKind::Word,
        }
    }

    fn page_with(items: Vec<PlacedItem>) -> ReflowPage {
        ReflowPage {
            index: 0,
            width: 600,
            height: 800,
            items,
        }
    }

    #[test]
    fn merges_words_into_lines_then_paragraph_blocks() {
        let page = page_with(vec![
            word_item(0, 0, 40, 20),
            word_item(50, 0, 40, 20),
            word_item(0, 26, 40, 20),
            word_item(50, 26, 40, 20),
            word_item(0, 200, 40, 20),
        ]);
        let blocks = reflow_output_text_blocks(&page);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], PxRect::new(0, 0, 90, 46));
        assert_eq!(blocks[1], PxRect::new(0, 200, 40, 20));
    }

    #[test]
    fn ignores_empty_pages() {
        let page = page_with(Vec::new());
        assert!(reflow_output_text_blocks(&page).is_empty());
    }

    #[test]
    fn binarize_splits_ink_from_background() {
        let mut img = RgbImage::from_pixel(2, 1, image::Rgb([255, 255, 255]));
        img.put_pixel(0, 0, image::Rgb([0, 0, 0]));
        assert_eq!(binarize_composed(&img), vec![0, 255]);
    }
}
