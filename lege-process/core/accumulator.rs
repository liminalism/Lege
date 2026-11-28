//! Plain page/element/content DTOs the pipeline builds and hands to the PDF writer.
//! Conversion to `lege_pdf_write::PdfPageArtifact` is in `crate::pdf_artifact`; hOCR parsing in `crate::hocr`.

use std::sync::Arc;

pub type SharedImageData = Arc<[u8]>;

#[derive(Clone, Debug)]
pub enum ContentType {
    EncodedImage {
        data: SharedImageData,
        pixel_width: u32,
        pixel_height: u32,
        format: String,
    },
    Jbig2ImageWithGlobals {
        page_data: SharedImageData,
        global_data: SharedImageData,
        pixel_width: u32,
        pixel_height: u32,
    },
    // Drawn as an /ImageMask stencil; must come after the page's background element.
    Jbig2Mask {
        page_data: SharedImageData,
        global_data: SharedImageData,
        pixel_width: u32,
        pixel_height: u32,
        // true: sample 1 is ink (/Decode [1 0]); false: /Decode [0 1].
        paint_one: bool,
    },
    GlyphText {
        runs: Arc<crate::encoding::glyphfont::PageGlyphRuns>,
        pixel_width: u32,
        pixel_height: u32,
    },
}

impl ContentType {
    pub fn width(&self) -> u32 {
        match self {
            ContentType::EncodedImage { pixel_width, .. } => *pixel_width,
            ContentType::Jbig2ImageWithGlobals { pixel_width, .. } => *pixel_width,
            ContentType::Jbig2Mask { pixel_width, .. } => *pixel_width,
            ContentType::GlyphText { pixel_width, .. } => *pixel_width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            ContentType::EncodedImage { pixel_height, .. } => *pixel_height,
            ContentType::Jbig2ImageWithGlobals { pixel_height, .. } => *pixel_height,
            ContentType::Jbig2Mask { pixel_height, .. } => *pixel_height,
            ContentType::GlyphText { pixel_height, .. } => *pixel_height,
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            ContentType::EncodedImage { data, .. } => data.is_empty(),
            ContentType::Jbig2ImageWithGlobals { page_data, .. } => page_data.is_empty(),
            ContentType::Jbig2Mask { page_data, .. } => page_data.is_empty(),
            ContentType::GlyphText { runs, .. } => runs.is_empty(),
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            ContentType::EncodedImage { data, .. } => data,
            ContentType::Jbig2ImageWithGlobals { page_data, .. } => page_data,
            ContentType::Jbig2Mask { page_data, .. } => page_data,
            ContentType::GlyphText { .. } => &[],
        }
    }

    pub fn is_image_mask(&self) -> bool {
        matches!(self, ContentType::Jbig2Mask { .. })
    }
}

#[derive(Clone, Debug)]
pub struct ImageRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub content: ContentType,
    pub pixel_bbox: [u32; 4],
}

#[derive(Clone, Debug)]
pub struct ContentElement {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub content: ContentType,
}

#[derive(Clone, Debug)]
pub struct Page {
    pub width: f32,
    pub height: f32,
    pub elements: Vec<ContentElement>,
    pub hocr_text: Option<String>,
    pub index: usize,
    // 0/255 per pixel; populated only for DjVu output.
    pub binarized: Option<Vec<u8>>,
    // Clockwise quarter turns that make the text upright; content is written as scanned.
    pub quarter_turns: u8,
}
