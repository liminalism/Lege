//! Runs arrive positioned in PDF user space with the font selected at size 1.0.

use crate::artifact::{PreparedGlyphLayer, PreparedTextLayer, TextFont, glyph_font_resource};
use crate::content::ContentWriter;
use crate::font::DEFAULT_CID_WIDTH;
use crate::types::Affine;

pub fn emit_text_layer(
    content: &mut ContentWriter,
    layer: &PreparedTextLayer,
    right_edge: f64,
    cid_widths: &[u16],
) {
    if layer.runs.is_empty() {
        return;
    }

    content.begin_text();
    content.set_text_render_mode(3);
    content.set_char_spacing(0.0);
    content.set_word_spacing(0.0);
    content.set_horizontal_scale(100.0);
    content.set_font(layer.font.resource_name(), 1.0);

    for run in layer.runs.iter() {
        if run.text.is_empty() {
            continue;
        }
        let encoded = encode(&run.text, layer.font);
        let mut width_scale = run.size;
        if let Some(width) = run.max_width {
            let advance = match layer.font {
                TextFont::Embedded => encoded
                    .chunks_exact(2)
                    .map(|cid| {
                        let cid = u16::from_be_bytes([cid[0], cid[1]]) as usize;
                        f64::from(cid_widths.get(cid).copied().unwrap_or(DEFAULT_CID_WIDTH))
                            / 1000.0
                    })
                    .sum::<f64>(),
                // Helvetica's widest glyph advances 1015 units per em.
                TextFont::HelveticaFallback => encoded.len() as f64 * 1.015,
            };
            let remaining = right_edge - run.x;
            // Leave room for coordinate rounding in the PDF and in readers.
            let page_width = remaining - 0.01_f64.min(remaining * 0.5);
            let available = if width > 0.0 {
                width.min(page_width)
            } else {
                page_width
            };
            if advance > 0.0 && available > 0.0 {
                width_scale = width_scale.min(available / advance);
            }
        }
        content.set_text_matrix(Affine::scale_translate(width_scale, run.size, run.x, run.y));
        content.show_text_hex(&encoded);
    }

    content.end_text();
}

pub fn emit_glyph_layer(content: &mut ContentWriter, layer: &PreparedGlyphLayer) {
    if layer.lines.iter().all(|l| l.items.is_empty()) {
        return;
    }

    content.begin_text();
    content.set_text_render_mode(0);
    content.set_char_spacing(0.0);
    content.set_word_spacing(0.0);
    content.set_horizontal_scale(100.0);
    content.set_font(glyph_font_resource(layer.font), 1.0);
    let mut current_font = layer.font;

    let mut current_rise: i32 = 0;
    let mut pending: Vec<(u16, i32)> = Vec::new();
    for line in layer.lines.iter() {
        if line.items.is_empty() {
            continue;
        }
        let font = line.font.unwrap_or(layer.font);
        if font != current_font {
            content.set_font(glyph_font_resource(font), 1.0);
            current_font = font;
        }
        content.set_text_matrix(line.matrix);
        for item in line.items.iter() {
            if item.rise != current_rise {
                content.show_glyphs_adjusted(&pending);
                pending.clear();
                content.set_text_rise(item.rise as f64 / 1000.0);
                current_rise = item.rise;
            }
            pending.push((item.gid, item.adjust));
        }
        content.show_glyphs_adjusted(&pending);
        pending.clear();
    }
    if current_rise != 0 {
        content.set_text_rise(0.0);
    }

    content.end_text();
}

fn encode(text: &str, font: TextFont) -> Vec<u8> {
    match font {
        TextFont::Embedded => {
            let mut bytes = Vec::with_capacity(text.len() * 2);
            for u in text.encode_utf16() {
                bytes.extend_from_slice(&u.to_be_bytes());
            }
            bytes
        }
        TextFont::HelveticaFallback => text
            .chars()
            .map(|c| {
                let v = c as u32;
                if v <= 0xFF { v as u8 } else { b'?' }
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{GlyphItem, GlyphLine, TextRun};

    fn layer(font: TextFont, runs: Vec<TextRun>) -> PreparedTextLayer {
        PreparedTextLayer {
            runs: runs.into_boxed_slice(),
            font,
        }
    }

    #[test]
    fn empty_layer_emits_nothing() {
        let mut c = ContentWriter::new();
        emit_text_layer(&mut c, &layer(TextFont::Embedded, vec![]), 612.0, &[]);
        assert!(c.is_empty());
    }

    #[test]
    fn embedded_run_is_utf16be_hex() {
        let mut c = ContentWriter::new();
        emit_text_layer(
            &mut c,
            &layer(
                TextFont::Embedded,
                vec![TextRun {
                    text: "AB".to_string(),
                    x: 72.0,
                    y: 700.0,
                    size: 12.0,
                    max_width: None,
                }],
            ),
            612.0,
            &[],
        );
        let t = String::from_utf8_lossy(c.as_slice()).into_owned();
        assert!(
            t.starts_with("BT\n3 Tr\n0 Tc\n0 Tw\n100 Tz\n/F0 1 Tf\n"),
            "{t}"
        );
        assert!(t.contains("12 0 0 12 72 700 Tm\n"));
        assert!(t.contains("<00410042> Tj\n"), "{t}");
        assert!(t.trim_end().ends_with("ET"));
    }

    #[test]
    fn non_bmp_encodes_as_surrogate_pair() {
        let mut c = ContentWriter::new();
        emit_text_layer(
            &mut c,
            &layer(
                TextFont::Embedded,
                vec![TextRun {
                    text: "😀".to_string(),
                    x: 0.0,
                    y: 0.0,
                    size: 10.0,
                    max_width: None,
                }],
            ),
            612.0,
            &[],
        );
        let t = String::from_utf8_lossy(c.as_slice()).into_owned();
        assert!(t.contains("<D83DDE00> Tj\n"), "{t}");
    }

    #[test]
    fn ocr_run_fits_detected_width_and_page_edge() {
        let mut c = ContentWriter::new();
        let runs = [800.0, 880.0].map(|x| TextRun {
            text: "unconcentrated".to_string(),
            x,
            y: 700.0,
            size: 12.0,
            max_width: Some(56.0),
        });
        emit_text_layer(
            &mut c,
            &layer(TextFont::Embedded, Vec::from(runs)),
            915.0,
            &[],
        );
        let stream = std::str::from_utf8(c.as_slice()).unwrap();
        assert!(stream.contains("4 0 0 12 800 700 Tm\n"), "{stream}");
        assert!(stream.contains("2.499286 0 0 12 880 700 Tm\n"), "{stream}");
        assert_eq!(
            stream
                .matches("<0075006E0063006F006E00630065006E007400720061007400650064> Tj")
                .count(),
            2
        );
    }

    #[test]
    fn glyph_layer_groups_by_rise() {
        let mut c = ContentWriter::new();
        let layer = PreparedGlyphLayer {
            font: 0,
            lines: Box::new([
                GlyphLine {
                    matrix: Affine::scale_translate(100.0, 100.0, 72.0, 700.0),
                    items: Box::new([
                        GlyphItem {
                            gid: 1,
                            adjust: 0,
                            rise: 0,
                        },
                        GlyphItem {
                            gid: 2,
                            adjust: -20,
                            rise: 0,
                        },
                        GlyphItem {
                            gid: 3,
                            adjust: -10,
                            rise: -30,
                        },
                        GlyphItem {
                            gid: 4,
                            adjust: 0,
                            rise: 0,
                        },
                    ]),
                    font: None,
                },
                GlyphLine {
                    matrix: Affine::scale_translate(100.0, 100.0, 72.0, 600.0),
                    items: Box::new([]),
                    font: None,
                },
            ]),
        };
        emit_glyph_layer(&mut c, &layer);
        let t = String::from_utf8_lossy(c.as_slice()).into_owned();
        assert!(
            t.starts_with("BT\n0 Tr\n0 Tc\n0 Tw\n100 Tz\n/F2 1 Tf\n100 0 0 100 72 700 Tm\n"),
            "{t}"
        );
        assert!(
            t.contains("[<0001>-20<0002>] TJ\n-0.03 Ts\n[-10<0003>] TJ\n0 Ts\n[<0004>] TJ\n"),
            "{t}"
        );
        assert!(!t.contains("72 600 Tm"), "empty lines are skipped: {t}");
        assert!(t.trim_end().ends_with("ET"));
    }

    #[test]
    fn fallback_uses_single_bytes() {
        let mut c = ContentWriter::new();
        emit_text_layer(
            &mut c,
            &layer(
                TextFont::HelveticaFallback,
                vec![TextRun {
                    text: "Aé".to_string(),
                    x: 0.0,
                    y: 0.0,
                    size: 10.0,
                    max_width: None,
                }],
            ),
            612.0,
            &[],
        );
        let t = String::from_utf8_lossy(c.as_slice()).into_owned();
        assert!(t.contains("/F1 1 Tf\n"), "{t}");
        assert!(t.contains("<41E9> Tj\n"), "{t}");
    }
}
