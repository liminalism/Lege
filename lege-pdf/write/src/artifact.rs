//! The entire public input vocabulary (dev-notes/lege-pdf/write-PLAN.md §4.2): every image variant
//! maps to one dictionary shape in `images.rs`; adding one is a plan change, not a drop-in.

use std::io::Write;
use std::sync::Arc;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::resources::SharedResourceId;
use crate::types::{Affine, PdfRect, ResourceName, Result, WriteError};

#[derive(Debug)]
pub struct PdfPageArtifact {
    pub index: u32,
    pub media_box: PdfRect,
    // Draw order = paint order (background element before any stencil mask).
    pub elements: Box<[PdfImageElement]>,
    // Drawn after the images and before any text.
    pub fills: Box<[PdfFill]>,
    pub text_layer: Option<PreparedTextLayer>,
    pub glyph_layer: Option<PreparedGlyphLayer>,
    // `/Rotate` only; the content stays in the coordinates it was written in.
    pub rotation: PageRotation,
}

// PDF user space (points, bottom-left origin); gray 0 = black, 1 = white.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdfFill {
    pub rect: PdfRect,
    pub gray: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PageRotation {
    #[default]
    Upright,
    Clockwise90,
    Half,
    Clockwise270,
}

impl PageRotation {
    pub fn from_quarter_turns(turns: u8) -> Self {
        match turns % 4 {
            1 => Self::Clockwise90,
            2 => Self::Half,
            3 => Self::Clockwise270,
            _ => Self::Upright,
        }
    }

    pub fn degrees(self) -> u16 {
        match self {
            Self::Upright => 0,
            Self::Clockwise90 => 90,
            Self::Half => 180,
            Self::Clockwise270 => 270,
        }
    }
}

impl PdfPageArtifact {
    // Shared resources (JBIG2 globals, fonts) are budgeted once by the registry, not here.
    pub fn resident_bytes(&self) -> u64 {
        let mut total = 0u64;
        for el in self.elements.iter() {
            total += el.image.owned_bytes();
        }
        if let Some(tl) = &self.text_layer {
            for run in tl.runs.iter() {
                total += run.text.len() as u64;
            }
        }
        if let Some(gl) = &self.glyph_layer {
            for line in gl.lines.iter() {
                total += (line.items.len() * std::mem::size_of::<GlyphItem>()) as u64;
            }
        }
        total
    }
}

#[derive(Debug)]
pub struct PdfImageElement {
    pub transform: Affine,
    pub image: PdfImageResource,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorModel {
    Rgb,
    Gray,
}

// 16-bit DeviceCMYK samples, already interleaved big-endian and zlib-deflated.
#[derive(Debug)]
pub struct Cmyk16Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) data: Arc<[u8]>,
}

// Bytes are already encoded; the writer never re-encodes.
#[derive(Debug)]
pub enum PdfImageResource {
    Jpeg {
        data: Arc<[u8]>,
        width: u32,
        height: u32,
        color: ColorModel,
    },
    Jpx {
        data: Arc<[u8]>,
        width: u32,
        height: u32,
        color: ColorModel,
    },
    Jbig2 {
        data: Arc<[u8]>,
        width: u32,
        height: u32,
        globals: Option<SharedResourceId>,
        image_mask: bool,
        // Stencil masks: paint sample 1 (`/Decode [1 0]`) instead of 0. Ignored for opaque images.
        image_mask_paints_one: bool,
    },
    CcittGroup4 {
        data: Arc<[u8]>,
        width: u32,
        height: u32,
        black_is_one: bool,
    },
    // Palette and indices are already split (no 768-byte-prefix convention).
    Indexed8 {
        palette: Arc<[u8]>,
        indices: Arc<[u8]>,
        width: u32,
        height: u32,
    },
    // Samples are already zlib-deflated by the caller (no predictor).
    Flate8 {
        data: Arc<[u8]>,
        width: u32,
        height: u32,
        color: ColorModel,
    },
    Cmyk16(Cmyk16Image),
}

impl PdfImageResource {
    pub fn cmyk16(width: u32, height: u32, samples: &[[u16; 4]]) -> Result<PdfImageResource> {
        if width == 0 || height == 0 {
            return Err(WriteError::InvalidArtifact(
                "CMYK16 image dimensions must be nonzero".to_string(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or_else(|| {
                WriteError::InvalidArtifact("CMYK16 image dimensions overflow".to_string())
            })?;
        let expected_samples = expected / 8;
        if samples.len() != expected_samples {
            return Err(WriteError::InvalidArtifact(format!(
                "CMYK16 image expects {expected_samples} samples, got {}",
                samples.len()
            )));
        }
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        for pixel in samples {
            for channel in pixel {
                let bytes = channel.to_be_bytes();
                encoder.write_all(&bytes).map_err(WriteError::from)?;
            }
        }
        let data = encoder.finish().map_err(WriteError::from)?;
        Ok(PdfImageResource::Cmyk16(Cmyk16Image {
            width,
            height,
            data: Arc::from(data),
        }))
    }

    pub fn width(&self) -> u32 {
        match self {
            PdfImageResource::Jpeg { width, .. }
            | PdfImageResource::Jpx { width, .. }
            | PdfImageResource::Jbig2 { width, .. }
            | PdfImageResource::CcittGroup4 { width, .. }
            | PdfImageResource::Indexed8 { width, .. }
            | PdfImageResource::Flate8 { width, .. } => *width,
            PdfImageResource::Cmyk16(image) => image.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            PdfImageResource::Jpeg { height, .. }
            | PdfImageResource::Jpx { height, .. }
            | PdfImageResource::Jbig2 { height, .. }
            | PdfImageResource::CcittGroup4 { height, .. }
            | PdfImageResource::Indexed8 { height, .. }
            | PdfImageResource::Flate8 { height, .. } => *height,
            PdfImageResource::Cmyk16(image) => image.height,
        }
    }

    pub fn is_image_mask(&self) -> bool {
        matches!(
            self,
            PdfImageResource::Jbig2 {
                image_mask: true,
                ..
            }
        )
    }

    fn owned_bytes(&self) -> u64 {
        match self {
            PdfImageResource::Jpeg { data, .. }
            | PdfImageResource::Jpx { data, .. }
            | PdfImageResource::Jbig2 { data, .. }
            | PdfImageResource::CcittGroup4 { data, .. }
            | PdfImageResource::Flate8 { data, .. } => data.len() as u64,
            PdfImageResource::Indexed8 {
                palette, indices, ..
            } => (palette.len() + indices.len()) as u64,
            PdfImageResource::Cmyk16(image) => image.data.len() as u64,
        }
    }
}

// Already in PDF space: hOCR parsing, line grouping and the Y flip happen in Lege.
#[derive(Debug)]
pub struct PreparedTextLayer {
    pub runs: Box<[TextRun]>,
    pub font: TextFont,
}

#[derive(Debug)]
pub struct TextRun {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub size: f64,
    // Detected width in points. None keeps the font's natural advances.
    pub max_width: Option<f64>,
}

#[derive(Debug)]
pub struct PreparedGlyphLayer {
    pub lines: Box<[GlyphLine]>,
    pub font: u16,
}

#[derive(Debug)]
pub struct GlyphLine {
    // The font is selected at size 1, so the matrix scale is the em size in points.
    pub matrix: Affine,
    pub items: Box<[GlyphItem]>,
    pub font: Option<u16>,
}

// Units: thousandths of a text-space unit (the `TJ` convention), 1000 per em.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphItem {
    pub gid: u16,
    // Applied before this glyph; positive moves the pen left (PDF 32000-1 §9.4.3).
    pub adjust: i32,
    pub rise: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TextFont {
    Embedded,
    HelveticaFallback,
}

impl TextFont {
    pub fn resource_name(&self) -> ResourceName {
        match self {
            TextFont::Embedded => ResourceName::Font(0),
            TextFont::HelveticaFallback => ResourceName::Font(1),
        }
    }
}

pub fn glyph_font_resource(bank: u16) -> ResourceName {
    ResourceName::Font(2u16.saturating_add(bank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_bytes_counts_owned_only() {
        let art = PdfPageArtifact {
            index: 0,
            media_box: PdfRect::from_size(100.0, 100.0),
            elements: Box::new([PdfImageElement {
                transform: Affine::IDENTITY,
                image: PdfImageResource::Jbig2 {
                    data: Arc::from(&[0u8; 500][..]),
                    width: 10,
                    height: 10,
                    globals: Some(SharedResourceId(7)),
                    image_mask: false,
                    image_mask_paints_one: false,
                },
            }]),
            fills: Box::new([]),
            text_layer: None,
            glyph_layer: None,
            rotation: PageRotation::Upright,
        };
        assert_eq!(art.resident_bytes(), 500);
    }

    #[test]
    fn indexed8_counts_palette_and_indices() {
        let img = PdfImageResource::Indexed8 {
            palette: Arc::from(&[0u8; 768][..]),
            indices: Arc::from(&[0u8; 100][..]),
            width: 10,
            height: 10,
        };
        assert_eq!(img.owned_bytes(), 868);
    }
}
