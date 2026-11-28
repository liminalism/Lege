//! Shared types and configuration for lege and lege-ffi
use crate::engine::Detection;
use crate::text_loader::CLI_TEXT;
use anyhow::anyhow;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContentCategory {
    Text,
    Image,
    Table,
    Abandon,
}

impl ContentCategory {
    pub fn is_image(&self) -> bool {
        matches!(self, Self::Image)
    }

    pub fn is_text_like(&self) -> bool {
        !self.is_image()
    }
}

pub type LabelCategory = ContentCategory;

// Index == model class id (PP-DocLayout 23-class contract): never reorder or insert.
pub const LAYOUT_CLASSES: &[(&str, ContentCategory)] = &[
    ("paragraph_title", ContentCategory::Text),
    ("image", ContentCategory::Image),
    ("text", ContentCategory::Text),
    ("number", ContentCategory::Abandon),
    ("abstract", ContentCategory::Text),
    ("content", ContentCategory::Text),
    ("figure_title", ContentCategory::Text),
    ("formula", ContentCategory::Text),
    ("table", ContentCategory::Table),
    ("table_title", ContentCategory::Text),
    ("reference", ContentCategory::Text),
    ("doc_title", ContentCategory::Text),
    ("footnote", ContentCategory::Text),
    ("header", ContentCategory::Abandon),
    ("algorithm", ContentCategory::Text),
    ("footer", ContentCategory::Abandon),
    ("seal", ContentCategory::Image),
    ("chart_title", ContentCategory::Text),
    ("chart", ContentCategory::Image),
    ("formula_number", ContentCategory::Text),
    ("header_image", ContentCategory::Image),
    ("footer_image", ContentCategory::Image),
    ("aside_text", ContentCategory::Text),
];

pub fn class_name_for(class_id: i32) -> &'static str {
    usize::try_from(class_id)
        .ok()
        .and_then(|i| LAYOUT_CLASSES.get(i))
        .map(|(name, _)| *name)
        .unwrap_or("unknown")
}

pub fn class_id_for(class_name: &str) -> Option<i32> {
    LAYOUT_CLASSES
        .iter()
        .position(|(name, _)| *name == class_name)
        .and_then(|i| i32::try_from(i).ok())
}

pub fn category_for_class(class_id: i32) -> ContentCategory {
    usize::try_from(class_id)
        .ok()
        .and_then(|i| LAYOUT_CLASSES.get(i))
        .map(|(_, cat)| *cat)
        .unwrap_or(ContentCategory::Text)
}

pub fn is_known_layout_class(class_id: i32) -> bool {
    usize::try_from(class_id)
        .ok()
        .is_some_and(|i| i < LAYOUT_CLASSES.len())
}

pub fn detection_label(detection: &Detection) -> &str {
    detection
        .class_name
        .as_deref()
        .unwrap_or_else(|| class_name_for(detection.class_id))
}

pub fn detection_is_class(detection: &Detection, class_name: &str) -> bool {
    if is_known_layout_class(detection.class_id) {
        class_name_for(detection.class_id) == class_name
    } else {
        detection_label(detection) == class_name
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegionType {
    Text,
    Image,
    Table,
    Figure,
    Other,
}

pub struct LabelClassifier;

impl LabelClassifier {
    pub fn new() -> Self {
        Self
    }

    pub fn is_margin_calc_label(&self, detection: &Detection, for_cropping: bool) -> bool {
        if for_cropping {
            !matches!(detection.category, ContentCategory::Abandon)
        } else {
            true
        }
    }

    pub fn is_text_label(&self, detection: &Detection) -> bool {
        detection.category.is_text_like()
    }

    pub fn is_image_label(&self, detection: &Detection) -> bool {
        detection.category.is_image()
    }

    pub fn is_substantive_text(&self, detection: &Detection) -> bool {
        if detection.category.is_image() || matches!(detection.category, ContentCategory::Abandon) {
            return false;
        }
        ![
            "doc_title",
            "paragraph_title",
            "figure_title",
            "table_title",
            "chart_title",
            "footnote",
        ]
        .iter()
        .any(|name| detection_is_class(detection, name))
    }

    pub fn is_footnote_label(&self, detection: &Detection) -> bool {
        detection_is_class(detection, "footnote")
    }

    pub fn is_page_furniture_label(&self, detection: &Detection) -> bool {
        matches!(
            detection_label(detection),
            "header" | "footer" | "page" | "page_number" | "number" | "seal" | "stamp"
        )
    }

    pub fn get_category(&self, detection: &Detection) -> ContentCategory {
        detection.category
    }

    pub fn should_include_in_margin_calc(&self, detection: &Detection, for_cropping: bool) -> bool {
        self.is_margin_calc_label(detection, for_cropping)
    }

    pub fn should_process_with_ocr(&self, detection: &Detection) -> bool {
        detection.category.is_text_like()
    }

    pub fn should_dither(&self, detection: &Detection) -> bool {
        detection.category.is_image()
    }
}

impl Default for LabelClassifier {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct Region {
    pub id: u32,
    pub bbox: [f32; 4],
    pub confidence: f32,
    pub text: Option<String>,
    pub region_type: RegionType,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoverFormat {
    Jpeg,
    Jp2,
    Ccitt4,
    Jbig2,
    None,
}

impl CoverFormat {
    pub fn is_binary_format(&self) -> bool {
        matches!(self, CoverFormat::Ccitt4 | CoverFormat::Jbig2)
    }
}

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
pub struct AppConfig {
    pub default_output: Option<PathBuf>,

    pub default_text_format: Option<String>,

    pub default_cover_format: Option<String>,

    pub default_height: Option<u32>,

    pub enable_ocr: Option<bool>,

    pub slow_ocr: Option<bool>,

    // Legacy key with no effect; still read so saved settings keep loading.
    pub binarization: Option<String>,

    pub keep_color_images: Option<bool>,

    pub disable_layout: Option<bool>,

    pub confidence_threshold: Option<f32>,

    pub nms_threshold: Option<f32>,
}

impl AppConfig {
    fn merge_over(self, base: Self) -> Self {
        Self {
            default_output: self.default_output.or(base.default_output),
            default_text_format: self.default_text_format.or(base.default_text_format),
            default_cover_format: self.default_cover_format.or(base.default_cover_format),
            default_height: self.default_height.or(base.default_height),
            enable_ocr: self.enable_ocr.or(base.enable_ocr),
            slow_ocr: self.slow_ocr.or(base.slow_ocr),
            binarization: self.binarization.or(base.binarization),
            keep_color_images: self.keep_color_images.or(base.keep_color_images),
            disable_layout: self.disable_layout.or(base.disable_layout),
            confidence_threshold: self.confidence_threshold.or(base.confidence_threshold),
            nms_threshold: self.nms_threshold.or(base.nms_threshold),
        }
    }

    fn read_layer(path: &Path) -> Result<Self, anyhow::Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        toml::from_str(&text).map_err(|e| anyhow::anyhow!("parsing {}: {e}", path.display()))
    }

    pub fn load(config_path: Option<PathBuf>) -> Result<Self, anyhow::Error> {
        let mut config = Self::default();

        if let Some(config_dir) = dirs::config_dir() {
            let default_path = config_dir.join("lege").join("config.toml");
            if default_path.exists() {
                config = Self::read_layer(&default_path)?.merge_over(config);
            }
        }

        let local_config = PathBuf::from("lege.toml");
        if local_config.exists() {
            config = Self::read_layer(&local_config)?.merge_over(config);
        }

        if let Some(path) = config_path {
            if !path.exists() {
                return Err(anyhow::anyhow!(
                    "Configuration file not found: {}",
                    path.display()
                ));
            }
            config = Self::read_layer(&path)?.merge_over(config);
        }

        Ok(config)
    }

    pub fn save(&self, path: &PathBuf) -> Result<(), anyhow::Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let toml_string = toml::to_string_pretty(self)?;
        std::fs::write(path, toml_string)?;
        Ok(())
    }

    pub fn default_config_path() -> Option<PathBuf> {
        dirs::config_dir().map(|dir| dir.join("lege").join("config.toml"))
    }

    pub fn create_sample_config() -> Self {
        AppConfig {
            default_output: Some(PathBuf::from("./output")),
            default_text_format: Some("ccitt4".to_string()),
            default_cover_format: Some("jpeg".to_string()),
            default_height: Some(1200),
            enable_ocr: Some(true),
            slow_ocr: Some(false),
            binarization: Some("adaptive".to_string()),
            keep_color_images: Some(false),
            disable_layout: Some(true),
            confidence_threshold: Some(0.35),
            nms_threshold: Some(0.5),
        }
    }

    pub fn apply_to_pipeline_config(
        &self,
        mut pipeline_config: crate::PipelineConfig,
    ) -> crate::PipelineConfig {
        if let Some(height) = self.default_height {
            if pipeline_config.target_height == 1200 {
                pipeline_config.target_height = height;
                pipeline_config.target_width = None;
            }
        }

        if let Some(ref format) = self.default_cover_format {
            match format.as_ref() {
                "jpeg" => pipeline_config.cover_format = CoverFormat::Jpeg,
                "jp2" => pipeline_config.cover_format = CoverFormat::Jp2,
                "none" => pipeline_config.cover_format = CoverFormat::None,
                _ => {}
            }
        }

        if let Some(ref text_format) = self.default_text_format {
            pipeline_config.text_format = text_format.clone();
        }

        if let Some(ocr) = self.enable_ocr {
            pipeline_config.set_enable_ocr(ocr);
        }

        if let Some(slow_ocr) = self.slow_ocr {
            pipeline_config.set_slow_ocr(slow_ocr);
        }

        if let Some(keep_color) = self.keep_color_images {
            pipeline_config.set_dither_images(!keep_color);
        }

        if let Some(disable_layout) = self.disable_layout {
            pipeline_config.set_enable_layout_detection(!disable_layout);
        }

        if let Some(confidence) = self.confidence_threshold {
            pipeline_config.confidence_threshold = confidence;
        }

        if let Some(nms) = self.nms_threshold {
            pipeline_config.nms_threshold = nms;
        }

        pipeline_config
    }
}

#[derive(Debug, Clone, Default)]
pub struct CliConfigBuilder {
    pub text_format: Option<String>,
    pub cover_format: Option<CoverFormat>,
    pub enable_dithering: bool,
    pub enable_cover: bool,

    pub enable_layout_detection: bool,
    pub enable_ocr: bool,
    pub target_height: Option<u32>,

    pub page_range: Option<String>,

    pub enable_cover_page: Option<bool>,
    pub no_cover_page: bool,
}

impl CliConfigBuilder {
    pub fn new() -> Self {
        Self {
            enable_layout_detection: true,
            enable_cover_page: Some(true),
            no_cover_page: false,
            ..Default::default()
        }
    }

    pub fn with_format_options(mut self, format_options: &[String]) -> Self {
        for option in format_options {
            match option.as_ref() {
                "1" => self.text_format = Some("ccitt4".to_string()),
                "2" => self.text_format = Some("jbig2".to_string()),
                "d" => self.enable_dithering = true,
                "jpeg" => self.cover_format = Some(CoverFormat::Jpeg),
                "jp2" => self.cover_format = Some(CoverFormat::Jp2),
                "none" | "nocover" => self.cover_format = Some(CoverFormat::None),
                _ => {}
            }
        }
        self
    }

    pub fn with_layout_detection(mut self, enable: bool) -> Self {
        self.enable_layout_detection = enable;
        if !enable {
            self.enable_dithering = false;
        }
        self
    }

    pub fn with_ocr(mut self, enable: bool) -> Self {
        self.enable_ocr = enable;
        self
    }

    pub fn with_height(mut self, height: u32) -> Self {
        self.target_height = Some(height);
        self
    }

    pub fn with_page_range(mut self, range: String) -> Self {
        self.page_range = Some(range);
        self
    }

    pub fn with_cover_format(mut self, format: CoverFormat) -> Self {
        self.cover_format = Some(format);
        self.enable_cover = !matches!(format, CoverFormat::None);
        self
    }

    pub fn with_text_format(mut self, format: String) -> Self {
        self.text_format = Some(format);
        self
    }

    pub fn with_cover(mut self, enable: bool) -> Self {
        self.enable_cover = enable;
        self
    }

    pub fn with_dithering(mut self, enable: bool) -> Self {
        if enable && !self.enable_layout_detection {
            self.enable_dithering = false;
        } else {
            self.enable_dithering = enable;
        }
        self
    }

    pub fn with_cover_page(mut self, enable: bool) -> Self {
        self.enable_cover_page = Some(enable);
        self
    }

    pub fn with_no_cover_page(mut self, enable: bool) -> Self {
        self.no_cover_page = enable;
        if enable {
            self.enable_cover_page = Some(false);
        }
        self
    }

    pub fn build_pipeline_config(
        self,
        base_config: crate::PipelineConfig,
    ) -> crate::PipelineConfig {
        let mut config = base_config;

        if let Some(text_format) = self.text_format {
            config.text_format = text_format;
        }

        if !self.enable_cover {
            config.cover_format = CoverFormat::None;
        } else if let Some(cover_format) = self.cover_format {
            config.cover_format = cover_format;
        }

        config.set_dither_images(self.enable_dithering);
        config.set_enable_layout_detection(self.enable_layout_detection);
        config.set_enable_ocr(self.enable_ocr);

        if let Some(height) = self.target_height {
            config.target_height = height;
            config.target_width = None;
        }

        if let Some(range_str) = self.page_range {
            config.page_range = Self::parse_page_range(&range_str).ok().flatten();
        }

        if let Some(enable_cover) = self.enable_cover_page {
            config.enable_cover_page = enable_cover;
        }
        config.no_cover_page = self.no_cover_page;

        config
    }

    pub fn parse_page_range(range_str: &str) -> Result<Option<crate::PageRange>, anyhow::Error> {
        if range_str.contains('-') {
            let parts: Vec<&str> = range_str.split('-').collect();
            if parts.len() == 2 {
                let start: usize = parts[0].trim().parse().map_err(|_| {
                    anyhow!(CLI_TEXT.errors.invalid_start_page.replace("{}", parts[0]))
                })?;
                let end: usize = parts[1].trim().parse().map_err(|_| {
                    anyhow!(CLI_TEXT.errors.invalid_end_page.replace("{}", parts[1]))
                })?;
                return Ok(Some(crate::PageRange::new(start, end)?));
            }
        } else if let Ok(single_page) = range_str.trim().parse::<usize>() {
            return Ok(Some(crate::PageRange::new(single_page, single_page)?));
        }

        Ok(None)
    }

    pub fn validate_format_options(format_options: &[String]) -> Result<(), anyhow::Error> {
        for option in format_options {
            match option.as_ref() {
                "1" | "2" | "d" | "jpeg" | "jp2" | "none" | "nocover" => {}
                _ => {
                    return Err(anyhow!(
                        CLI_TEXT.errors.invalid_format_option.replace("{}", option)
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn get_encoding_formats(
        enable_cover: bool,
        enable_dithering: bool,
    ) -> Vec<(String, String, CoverFormat)> {
        let mut formats = Vec::new();

        if enable_cover {
            if enable_dithering {
                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .ccitt4_jpeg_fastest
                        .clone(),
                    "ccitt4".to_string(),
                    CoverFormat::Ccitt4,
                ));
                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .jbig2_jpeg_modern
                        .clone(),
                    "jbig2".to_string(),
                    CoverFormat::Jbig2,
                ));

                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .ccitt4_jp2_compression
                        .clone(),
                    "ccitt4".to_string(),
                    CoverFormat::Jp2,
                ));
                formats.push((
                    CLI_TEXT.interactive.encoding_formats.jbig2_jp2_best.clone(),
                    "jbig2".to_string(),
                    CoverFormat::Jp2,
                ));
            } else {
                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .jbig2_jp2_color
                        .clone(),
                    "jbig2".to_string(),
                    CoverFormat::Jp2,
                ));
                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .ccitt4_jp2_color
                        .clone(),
                    "ccitt4".to_string(),
                    CoverFormat::Jp2,
                ));
                formats.push((
                    CLI_TEXT
                        .interactive
                        .encoding_formats
                        .ccitt4_jpeg_fastest
                        .clone(),
                    "ccitt4".to_string(),
                    CoverFormat::Jpeg,
                ));
            }
        } else {
            formats.push((
                CLI_TEXT
                    .interactive
                    .encoding_formats
                    .ccitt4_text_fastest
                    .clone(),
                "ccitt4".to_string(),
                CoverFormat::Ccitt4,
            ));
            formats.push((
                CLI_TEXT
                    .interactive
                    .encoding_formats
                    .jbig2_text_best
                    .clone(),
                "jbig2".to_string(),
                CoverFormat::Jbig2,
            ));

            formats.push((
                "Default format".to_string(),
                "default".to_string(),
                CoverFormat::None,
            ));
        }

        formats
    }
}

use std::sync::LazyLock;

pub static LABEL_CLASSIFIER: LazyLock<LabelClassifier> = LazyLock::new(|| LabelClassifier::new());

#[cfg(test)]
mod app_config_layering_tests {
    use super::AppConfig;
    use std::path::PathBuf;

    #[test]
    fn higher_layer_wins_per_field_and_omissions_fall_through() {
        let base = AppConfig {
            default_height: Some(1200),
            enable_ocr: Some(true),
            binarization: Some("adaptive".to_string()),
            ..AppConfig::default()
        };
        let top = AppConfig {
            default_height: Some(1600),
            nms_threshold: Some(0.4),
            ..AppConfig::default()
        };

        let merged = top.merge_over(base);

        assert_eq!(merged.default_height, Some(1600), "higher layer wins");
        assert_eq!(merged.enable_ocr, Some(true), "omitted field falls through");
        assert_eq!(merged.binarization.as_deref(), Some("adaptive"));
        assert_eq!(merged.nms_threshold, Some(0.4), "new field is introduced");
    }

    #[test]
    fn read_layer_accepts_a_partial_document() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "default_height = 900\nenable_ocr = false\n").expect("write");

        let layer = AppConfig::read_layer(&path).expect("partial config should parse");
        assert_eq!(layer.default_height, Some(900));
        assert_eq!(layer.enable_ocr, Some(false));
        assert!(layer.binarization.is_none());
    }

    #[test]
    fn read_layer_reports_the_offending_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("broken.toml");
        std::fs::write(&path, "default_height = \"not a number\"\n").expect("write");

        let error = AppConfig::read_layer(&path).expect_err("malformed config must error");
        let message = format!("{error}");
        assert!(
            message.contains("broken.toml"),
            "error should name the file, got: {message}"
        );
    }

    #[test]
    fn missing_explicit_config_path_is_an_error() {
        let missing = PathBuf::from("/nonexistent/lege-does-not-exist.toml");
        let error = AppConfig::load(Some(missing)).expect_err("missing file must error");
        assert!(format!("{error}").contains("Configuration file not found"));
    }
}
