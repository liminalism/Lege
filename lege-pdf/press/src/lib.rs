//! Validation of authored fixed-K raster PDFs for the press pipeline.
//!
//! This crate reads and inspects only: no image decoding and no PDF writing.

use std::error::Error;
use std::sync::Arc;

use exprim::content::SemanticOp;
use exprim::document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext};
use exprim::page_ir::PaintOrigin;
use exprim::print_ir::{PrintDrawKind, PrintRetentionLimits, capture_page_print};
use exprim::source::OwnedBytesSource;
use print_pdf::{InspectLimits, inspect_document};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The validated authored raster for one press page.
#[derive(Debug, Clone)]
pub struct RasterSource {
    pub width: u32,
    pub height: u32,
    pub page_width: f64,
    pub page_height: f64,
    pub condition: String,
    pub pixels: Arc<[u8]>,
}

fn fail<T>(message: &str) -> Result<T> {
    Err(message.into())
}

fn open(pdf: &[u8]) -> Result<DocumentSnapshot> {
    let limits = DocumentLimits {
        max_pages: 1,
        ..DocumentLimits::default()
    };
    let document = DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(Arc::<[u8]>::from(pdf))),
        limits,
    )?;
    if document.page_count() != 1 {
        return fail("expected exactly one page");
    }
    Ok(document)
}

fn inspect_source(pdf: &[u8], expected_digest_hex: &str) -> Result<(DocumentSnapshot, String)> {
    let document = open(pdf)?;
    let report = inspect_document(&document, &InspectLimits::default())?;
    if report.encrypted {
        return fail("encrypted PDF");
    }
    if report.has_javascript {
        return fail("JavaScript present");
    }
    if report.output_intents.len() != 1 {
        return fail("expected exactly one output intent");
    }
    let intent = &report.output_intents[0];
    if intent.subtype.as_deref() != Some("GTS_PDFX") {
        return fail("output intent is not GTS_PDFX");
    }
    let digest = intent
        .profile_sha256
        .as_deref()
        .ok_or("output intent has no profile digest")?;
    if !digest.eq_ignore_ascii_case(expected_digest_hex) {
        return fail("output intent digest mismatch");
    }
    let condition = intent
        .output_condition
        .clone()
        .or_else(|| intent.identifier.clone())
        .filter(|condition| !condition.trim().is_empty())
        .ok_or("output intent has no condition identifier")?;
    Ok((document, condition))
}

/// Read and validate the authored raster source.
pub fn read_source(pdf: &[u8], expected_digest_hex: &str) -> Result<RasterSource> {
    let (document, condition) = inspect_source(pdf, expected_digest_hex)?;

    let (page_width, page_height) = {
        let page = document.page(PageIndex(0))?;
        if page.rotate != 0 {
            return fail("rotated page");
        }
        if !page.annotations.is_empty() {
            return fail("annotations present");
        }
        let media = page.media_box;
        if media != page.crop_box
            || media != page.trim_box
            || media != page.bleed_box
            || media != page.art_box
        {
            return fail("page boxes differ");
        }
        if media[0] != 0.0 || media[1] != 0.0 {
            return fail("page boxes do not start at the origin");
        }
        let width = media[2] - media[0];
        let height = media[3] - media[1];
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return fail("invalid page dimensions");
        }
        (width, height)
    };

    let mut context = ParseContext::new();
    let capture = capture_page_print(
        &document,
        PageIndex(0),
        &mut context,
        &PrintRetentionLimits::default(),
    )?;

    let mut semantic_draw = None;
    for (index, op) in capture.semantic.ops.iter().enumerate() {
        match op {
            SemanticOp::Save | SemanticOp::Restore | SemanticOp::Concat(_) => {}
            SemanticOp::DrawImage(id) => {
                if semantic_draw.replace((index, *id)).is_some() {
                    return fail("multiple image draws");
                }
            }
            SemanticOp::BeginPaintOrigin(origin) => {
                if *origin != PaintOrigin::PageContent {
                    return fail("foreign paint origin");
                }
            }
            SemanticOp::EndPaintOrigin => {}
            _ => return fail("unsupported semantic operation"),
        }
    }
    let (semantic_index, semantic_id) = semantic_draw.ok_or("no DrawImage operation")?;
    let semantic = capture
        .semantic
        .images
        .get(semantic_id.index())
        .ok_or("semantic image missing")?;
    if semantic.is_mask
        || semantic.interpolate
        || semantic.smask_in_data != 0
        || semantic.lowering_degraded
    {
        return fail("unsupported semantic image");
    }
    if semantic.smask.is_some()
        || semantic.mask.is_some()
        || semantic.codec.is_some()
        || semantic.decode.is_some()
    {
        return fail("unsupported semantic image features");
    }

    if capture.retained.draws().len() != 1 {
        return fail("expected exactly one draw");
    }
    let draw = &capture.retained.draws()[0];
    if draw.kind != PrintDrawKind::Image {
        return fail("draw is not an image");
    }
    if draw.operation().page_index() != Some(semantic_index) {
        return fail("draw page mismatch");
    }
    if draw.origin != PaintOrigin::PageContent {
        return fail("draw is not page content");
    }
    let state = capture
        .retained
        .state(draw.state)
        .ok_or("draw state missing")?;
    if state.group.is_some() || state.fill_overprint || state.stroke_overprint {
        return fail("unsupported graphics state");
    }
    let page_meta = &capture.retained.metadata;
    if page_meta.user_unit != 1.0 || page_meta.group.is_some() || page_meta.default_cmyk.is_some() {
        return fail("unsupported page print metadata");
    }

    let image_id = draw.image.ok_or("draw has no image")?;
    let image = capture
        .retained
        .image(image_id)
        .ok_or("image metadata missing")?;
    if image.object.is_none() || image.is_mask || image.interpolate || image.smask_in_data != 0 {
        return fail("unsupported image metadata");
    }
    if image.decode.is_some() || image.encoded_samples.is_some() {
        return fail("custom image data");
    }
    let color_id = image
        .color_space
        .ok_or("image has no authored colour space")?;
    let space = capture
        .retained
        .color_space(color_id)
        .ok_or("colour space missing")?;
    if space.declared.family.as_ref() != b"DeviceCMYK" {
        return fail("colour space is not DeviceCMYK");
    }
    if space.device_default.is_some() {
        return fail("device colour substitution");
    }
    if image.bits_per_component != 16 {
        return fail("image is not 16-bit");
    }
    let [width, height] = image.pixels;
    if width == 0 || height == 0 {
        return fail("empty image");
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|samples| samples.checked_mul(8))
        .ok_or("sample size overflow")?;
    let pixels = image
        .original_samples
        .as_ref()
        .ok_or("authored samples missing")?;
    if pixels.len() != expected_len {
        return fail("sample size mismatch");
    }
    if semantic.object.is_some() && image.object.is_some() && semantic.object != image.object {
        return fail("semantic/retained image mismatch");
    }
    let transform = image.transform;
    if !(transform.a > 0.0 && transform.d > 0.0)
        || transform.b != 0.0
        || transform.c != 0.0
        || transform.e != 0.0
        || transform.f != 0.0
    {
        return fail("image transform is not an axis-aligned placement");
    }
    if transform.a != page_width || transform.d != page_height {
        return fail("image does not cover the page");
    }

    Ok(RasterSource {
        width,
        height,
        page_width,
        page_height,
        condition,
        pixels: Arc::clone(pixels),
    })
}

/// Verify only the single ICC output intent and its digest.
pub fn verify_intent(pdf: &[u8], expected_digest_hex: &str) -> Result<()> {
    inspect_source(pdf, expected_digest_hex).map(|_| ())
}
