use crate::appearance::{Palette, Rgb};
use liminalkit_text::{Face, FaceId, FontSet, TextStyle};
use liminalkit_ui::Theme;
use std::sync::OnceLock;

pub const FACE: FaceId = FaceId(0);
pub fn fonts() -> &'static FontSet {
    static FONTS: OnceLock<FontSet> = OnceLock::new();
    FONTS.get_or_init(|| {
        let bytes = include_bytes!("../fonts/Inter-Regular.ttf");
        let face = Face::from_bytes(bytes).expect("bundled Inter must parse");
        let mut fonts = FontSet::new();
        fonts.add(Box::leak(Box::new(face)));
        fonts
    })
}

const X_HEIGHT: f32 = 1536.0 / 2816.0;

pub fn crisp(px: f32) -> f32 {
    (px * X_HEIGHT).round().max(1.0) / X_HEIGHT
}

pub fn crisp_down(px: f32) -> f32 {
    (px * X_HEIGHT).floor().max(1.0) / X_HEIGHT
}

pub fn snap_fonts(theme: &mut Theme) {
    theme.body.size = crisp(theme.body.size);
    theme.heading.size = crisp(theme.heading.size);
}

pub fn rgb(c: Rgb) -> u32 {
    (u32::from(c.0) << 16) | (u32::from(c.1) << 8) | u32::from(c.2)
}

pub fn theme(p: Palette) -> Theme {
    Theme {
        background: rgb(p.control_bg),
        panel: rgb(p.card_bg),
        panel_alt: rgb(p.control_bg),
        panel_edge: rgb(p.border),
        text: rgb(p.text),
        text_dim: rgb(p.muted),
        // Controls draw the focused edge in accent; a selected fill would erase it, so checkboxes swap it back (app::checkbox).
        accent: rgb(p.border_focus),
        accent_soft: rgb(p.selected_bg),
        hover: rgb(p.hover_bg),
        selection: rgb(p.selected_bg),
        body: TextStyle::new(FACE, 12.83),
        heading: TextStyle::new(FACE, 14.67),
        row_height: 27,
        padding: 8,
        corner_radius: 5,
        border_width: 1,
        focus_width: 1,
        ..Theme::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crisp_sizes_have_whole_pixel_x_heights() {
        let face = fonts().face(FACE);
        let ratio = 1536.0 / face.units_per_em();
        assert!((ratio - X_HEIGHT).abs() < 1e-6, "bundled face changed");
        for px in [11.0, 12.83, 14.67, 16.5, 19.25, 22.0] {
            let x = crisp(px) * X_HEIGHT;
            assert!((x - x.round()).abs() < 1e-3, "{px}: {x}");
            assert!(crisp_down(px) <= px + 1e-3);
        }
    }
}
