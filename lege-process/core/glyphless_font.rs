//! Glyphless TrueType font for the invisible OCR text layer (render mode 3, Unicode via ToUnicode),
//! as OCRmyPDF / Tesseract do. `units_per_em` is 1000 to match the descendant font's `DW 1000`.

use crate::truetype_writer::{GlyphOutline, TrueTypeSpec, build_truetype};

pub const UNITS_PER_EM: u16 = 1000;
pub const ASCENT: i16 = 800;
pub const DESCENT: i16 = -200;
pub const CAP_HEIGHT: i16 = 700;

pub fn build_glyphless_ttf() -> Vec<u8> {
    let glyphs = [GlyphOutline::empty(1000), GlyphOutline::empty(1000)];
    build_truetype(&TrueTypeSpec {
        name: "Glyphless",
        units_per_em: UNITS_PER_EM,
        ascent: ASCENT,
        descent: DESCENT,
        cap_height: CAP_HEIGHT,
        glyphs: &glyphs,
    })
    .expect("two empty glyphs always assemble")
    .data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyphless_font_is_small_and_parseable() {
        let font = build_glyphless_ttf();
        assert!(
            font.len() < 4096,
            "glyphless font unexpectedly large: {}",
            font.len()
        );
        let face = exprim::read_face_metrics(&font, 0)
            .expect("glyphless font should parse as a real face");
        assert_eq!(face.num_glyphs, 2);
        assert_eq!(face.units_per_em, UNITS_PER_EM);
    }
}
