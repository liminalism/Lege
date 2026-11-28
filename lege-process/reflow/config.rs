//! Thresholds are relative to measured page geometry (line spacing, text height), so they scale with DPI.

#[derive(Debug, Clone)]
pub struct RasterReflowConfig {
    pub page_width: u32,
    pub page_height: u32,
    pub margin: u32,

    pub ink_threshold: u8,
    pub adaptive_threshold: bool,
    pub despeckle_min_neighbours: u8,

    pub max_columns: usize,
    pub column_gap_min_frac: f32,
    pub blank_ink_frac: f32,
    // Below this a region is blank: no rows, else Otsu amplifies noise into a black page.
    pub min_region_ink_frac: f32,

    pub min_row_height: u32,
    pub row_break_factor: f32,
    pub max_gap_factor: f32,

    pub word_gap_factor: f32,
    pub min_word_gap: u32,

    // With text_magnification > 0, set per document from the measured body height; acts as a ceiling.
    pub target_text_height: u32,
    // Body text size relative to the source (1.0 ~ same page count); 0 = fixed target_text_height.
    pub text_magnification: f32,
    pub min_text_height: u32,
    // Document-wide body height so all pages scale alike; None = per page, right only in isolation.
    pub calibrated_body_height: Option<u32>,
    pub scale_min: f32,
    pub scale_max: f32,
    pub word_spacing_frac: f32,
    pub line_spacing_frac: f32,

    pub use_onnx_hints: bool,
    pub fallback_confidence: f32,
    pub confidence_row_norm: f32,
    pub confidence_row_weight: f32,
    pub debug_overlays: bool,
}

impl Default for RasterReflowConfig {
    // Sized for a ~1448 px-wide e-ink content area (6"+ panels at ~300 DPI).
    fn default() -> Self {
        Self {
            page_width: 1448,
            page_height: 1072,
            margin: 24,

            ink_threshold: 160,
            adaptive_threshold: true,
            despeckle_min_neighbours: 1,

            max_columns: 2,
            column_gap_min_frac: 0.04,
            blank_ink_frac: 0.02,
            min_region_ink_frac: 0.004,

            min_row_height: 4,
            row_break_factor: 1.8,
            max_gap_factor: 1.5,

            // 0.45 left most rows unsplit; ~0.30 separates words without splitting inside them.
            word_gap_factor: 0.30,
            min_word_gap: 3,

            target_text_height: 40,
            text_magnification: 1.15,
            min_text_height: 22,
            calibrated_body_height: None,
            scale_min: 0.5,
            scale_max: 6.0,
            word_spacing_frac: 0.33,
            line_spacing_frac: 1.30,

            use_onnx_hints: true,
            fallback_confidence: 0.45,
            confidence_row_norm: 5.0,
            confidence_row_weight: 0.4,
            debug_overlays: false,
        }
    }
}

impl RasterReflowConfig {
    pub fn content_width(&self) -> u32 {
        self.page_width
            .saturating_sub(self.margin.saturating_mul(2))
    }

    pub fn content_height(&self) -> u32 {
        self.page_height
            .saturating_sub(self.margin.saturating_mul(2))
    }

    pub fn word_spacing_px(&self, text_height: u32) -> u32 {
        ((text_height as f32) * self.word_spacing_frac).round() as u32
    }

    pub fn line_pitch_px(&self, text_height: u32) -> u32 {
        ((text_height as f32) * self.line_spacing_frac)
            .round()
            .max(1.0) as u32
    }

    pub fn clamp_scale(&self, scale: f32) -> f32 {
        scale.clamp(self.scale_min, self.scale_max)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.page_width == 0 || self.page_height == 0 {
            return Err("page dimensions must be non-zero".into());
        }
        if self.content_width() == 0 || self.content_height() == 0 {
            return Err("margins leave no content area".into());
        }
        if self.target_text_height == 0 {
            return Err("target_text_height must be non-zero".into());
        }
        if self.scale_min <= 0.0 || self.scale_max < self.scale_min {
            return Err("invalid scale range".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_validates() {
        assert!(RasterReflowConfig::default().validate().is_ok());
    }

    #[test]
    fn content_area_accounts_for_margins() {
        let cfg = RasterReflowConfig {
            page_width: 1000,
            page_height: 800,
            margin: 50,
            ..Default::default()
        };
        assert_eq!(cfg.content_width(), 900);
        assert_eq!(cfg.content_height(), 700);
    }

    #[test]
    fn zero_content_area_rejected() {
        let cfg = RasterReflowConfig {
            page_width: 100,
            margin: 60,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }
}
