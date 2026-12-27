use std::path::PathBuf;

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OutputFormat {
    #[default]
    Pdf,
    Djvu,
    Epub,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OcrMode {
    #[default]
    #[serde(alias = "Low")]
    Fast,
    #[serde(alias = "High")]
    Thorough,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CompressionType {
    Truetyping,
    #[default]
    Jbig2,
    Ccitt4,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CoverImageType {
    #[default]
    Jpeg,
    Jpeg2000,
    None,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ImageProcessingType {
    #[default]
    Original,
    Dithered,
}

impl std::fmt::Display for ImageProcessingType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dithered => write!(f, "Dithered"),
            Self::Original => write!(f, "Original"),
        }
    }
}

impl std::fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pdf => write!(f, "PDF"),
            Self::Djvu => write!(f, "DjVu"),
            Self::Epub => write!(f, "EPUB"),
        }
    }
}

impl std::fmt::Display for OcrMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fast => write!(f, "Fast"),
            Self::Thorough => write!(f, "Thorough"),
        }
    }
}

impl std::fmt::Display for CompressionType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truetyping => write!(f, "Truetyping"),
            Self::Ccitt4 => write!(f, "CCITT4"),
            Self::Jbig2 => write!(f, "JBIG2"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ProcessingOptions {
    pub input_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub output_path_is_auto: bool,

    pub output_format: OutputFormat,
    pub compression_type: CompressionType,
    pub cover_image_type: CoverImageType,
    pub image_processing_type: ImageProcessingType,
    pub ccitt4_dithered_images: bool,
    pub original_cover: bool,

    pub target_height: Option<u32>,
    pub target_width: Option<u32>,
    pub target_device: Option<String>,
    pub page_range: Option<String>,
    pub no_front_cover: bool,
    pub png_folder_mode: bool,
    pub layout_analysis: bool,
    pub layout_exclusion_pages: Option<String>,
    pub use_ocr: bool,
    pub ocr_mode: OcrMode,
    pub make_epub_also: bool,
    pub use_jbig2_halftone: bool,
    pub high_quality_output: bool,
    pub jpeg_compat: bool,
    pub symbol_mode: bool,
    pub invert_input: bool,

    pub center_margins: bool,
    pub crop_margins: bool,
    pub crop_footnotes: bool,
    pub crop_free_aspect: bool,
    pub reflow: bool,

    pub flatten_pages: bool,
    pub fast_binarization: bool,
    pub text_weight: Option<u8>,
    pub grayscale_mode: bool,
    pub preserve_mode: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageTreatment {
    Preserved,
    Grayscale,
    Binarized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowMode {
    Prepare,
    Preserve,
    Reflow,
    Inverted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageTreatment {
    Original,
    Dithered,
    Jbig2Halftone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryMode {
    Unchanged,
    Centered,
    Cropped { footnotes: bool, free_aspect: bool },
    Reflow,
}

impl ProcessingOptions {
    pub fn workflow_mode(&self) -> WorkflowMode {
        if self.preserve_mode {
            WorkflowMode::Preserve
        } else if self.reflow {
            WorkflowMode::Reflow
        } else if self.invert_input {
            WorkflowMode::Inverted
        } else {
            WorkflowMode::Prepare
        }
    }

    pub fn image_treatment(&self) -> ImageTreatment {
        match self.image_processing_type {
            ImageProcessingType::Original => ImageTreatment::Original,
            ImageProcessingType::Dithered
                if self.use_jbig2_halftone && self.can_select_jbig2_halftone_images() =>
            {
                ImageTreatment::Jbig2Halftone
            }
            ImageProcessingType::Dithered => ImageTreatment::Dithered,
        }
    }

    pub fn set_image_treatment(&mut self, mode: ImageTreatment) {
        self.image_processing_type = if mode == ImageTreatment::Original {
            ImageProcessingType::Original
        } else {
            ImageProcessingType::Dithered
        };
        self.use_jbig2_halftone =
            mode == ImageTreatment::Jbig2Halftone && self.can_select_jbig2_halftone_images();
    }
    pub fn page_treatment(&self) -> PageTreatment {
        if self.preserve_mode {
            PageTreatment::Preserved
        } else if self.grayscale_mode {
            PageTreatment::Grayscale
        } else {
            PageTreatment::Binarized
        }
    }

    pub fn geometry_mode(&self) -> GeometryMode {
        if self.reflow {
            GeometryMode::Reflow
        } else if self.crop_margins {
            GeometryMode::Cropped {
                footnotes: self.crop_footnotes,
                free_aspect: self.crop_free_aspect,
            }
        } else if self.center_margins {
            GeometryMode::Centered
        } else {
            GeometryMode::Unchanged
        }
    }

    pub fn set_geometry_mode(&mut self, mode: GeometryMode) {
        self.center_margins = matches!(mode, GeometryMode::Centered);
        self.crop_margins = matches!(mode, GeometryMode::Cropped { .. });
        self.crop_footnotes = matches!(
            mode,
            GeometryMode::Cropped {
                footnotes: true,
                ..
            }
        );
        self.crop_free_aspect = matches!(
            mode,
            GeometryMode::Cropped {
                free_aspect: true,
                ..
            }
        );
        self.set_reflow(matches!(mode, GeometryMode::Reflow));
    }
    pub fn new() -> Self {
        Self {
            output_format: OutputFormat::Pdf,
            // Truetyping as default was reverted: on an 886-page scan it took 3.6x the time and 2.1x the size of JBIG2.
            compression_type: CompressionType::Jbig2,
            // Opt-in: a wrong symbol match rewrites a word; generic region stays bit-exact.
            symbol_mode: false,
            cover_image_type: CoverImageType::Jpeg,
            image_processing_type: ImageProcessingType::Original,
            original_cover: true,
            target_height: Some(1200),
            layout_analysis: true,
            ..Default::default()
        }
    }

    pub fn effective_text_format(&self) -> &'static str {
        match self.output_format {
            OutputFormat::Djvu => "djvu",
            OutputFormat::Epub => "epub",
            // Raster reflow never uses the text encoder; truetyping would only raise the render height for nothing.
            OutputFormat::Pdf if self.reflow => "ccitt4",
            OutputFormat::Pdf => match self.compression_type {
                CompressionType::Truetyping => "truetyping",
                CompressionType::Jbig2 => "jbig2",
                CompressionType::Ccitt4 => "ccitt4",
            },
        }
    }

    pub fn set_text_encoder(&mut self, encoder: CompressionType) {
        self.jpeg_compat = matches!(encoder, CompressionType::Ccitt4);
        if !matches!(encoder, CompressionType::Jbig2) {
            self.symbol_mode = false;
        }
        if matches!(encoder, CompressionType::Ccitt4) {
            self.use_jbig2_halftone = false;
        }
        // Truetyping needs a clean ink mask: Sauvola on a raw scan turns paper grain into glyphs (41 pages: 0.77 MB vs 2.56 MB).
        if matches!(encoder, CompressionType::Truetyping) && !self.preserve_mode {
            self.grayscale_mode = true;
        }
        self.compression_type = encoder;
    }

    pub fn set_text_mode(&mut self, index: usize) {
        self.grayscale_mode = index == 2;
        if index < 2 {
            self.fast_binarization = index == 1;
        }
        let incompatible = if self.grayscale_mode {
            CompressionType::Ccitt4
        } else {
            CompressionType::Truetyping
        };
        if self.compression_type == incompatible && !self.preserve_mode {
            self.set_text_encoder(CompressionType::Jbig2);
        }
    }

    pub fn set_image_processing_type(&mut self, image_type: ImageProcessingType) {
        self.set_image_treatment(match image_type {
            ImageProcessingType::Original => ImageTreatment::Original,
            ImageProcessingType::Dithered => ImageTreatment::Dithered,
        });
    }

    pub fn set_jbig2_halftone_images(&mut self) {
        self.set_image_treatment(ImageTreatment::Jbig2Halftone);
    }

    pub fn can_select_jbig2_halftone_images(&self) -> bool {
        matches!(self.effective_text_format(), "truetyping" | "jbig2")
    }

    pub fn uses_jbig2_halftone_images(&self) -> bool {
        self.image_treatment() == ImageTreatment::Jbig2Halftone
    }

    pub fn set_layout_analysis(&mut self, enabled: bool) {
        self.layout_analysis = enabled;
        if enabled {
            self.invert_input = false;
        } else {
            self.reflow = false;
        }
    }

    pub fn set_make_epub_also(&mut self, enabled: bool) {
        self.make_epub_also = enabled;
        if enabled {
            self.set_use_ocr(true);
            self.ocr_mode = OcrMode::Thorough;
        }
    }

    pub fn can_select_compatibility(&self) -> bool {
        !self.grayscale_mode && !self.preserve_mode
    }

    pub fn can_select_symbol_mode(&self) -> bool {
        self.compression_type == CompressionType::Jbig2
            && !self.grayscale_mode
            && !self.preserve_mode
    }

    pub fn set_use_ocr(&mut self, enabled: bool) {
        self.use_ocr = enabled;
        if !enabled {
            self.make_epub_also = false;
        }
    }

    pub fn set_invert_input(&mut self, enabled: bool) {
        self.invert_input = enabled;
        if enabled {
            self.preserve_mode = false;
            self.layout_analysis = false;
            self.reflow = false;
        }
    }

    pub fn set_reflow(&mut self, enabled: bool) {
        self.reflow = enabled;
        if enabled {
            self.preserve_mode = false;
            self.use_jbig2_halftone = false;
            self.layout_analysis = true;
            self.invert_input = false;
            self.center_margins = false;
            self.crop_margins = false;
            self.crop_footnotes = false;
            self.crop_free_aspect = false;
        }
    }

    pub fn normalize_processing_dependencies(&mut self) {
        self.text_weight = self.text_weight.filter(|&w| w <= 100);
        match self.workflow_mode() {
            WorkflowMode::Preserve => self.set_preserve_mode(true),
            WorkflowMode::Reflow => self.set_reflow(true),
            WorkflowMode::Inverted => self.set_invert_input(true),
            WorkflowMode::Prepare => {}
        }
        self.set_geometry_mode(self.geometry_mode());
        if self.jpeg_compat && self.compression_type == CompressionType::Jbig2 {
            self.compression_type = CompressionType::Ccitt4;
        }
        if self.compression_type == CompressionType::Truetyping
            && !self.grayscale_mode
            && !self.preserve_mode
        {
            self.compression_type = CompressionType::Jbig2;
        }
        self.jpeg_compat = self.compression_type == CompressionType::Ccitt4;
        self.set_image_treatment(self.image_treatment());
    }

    pub fn set_preserve_mode(&mut self, enabled: bool) {
        self.preserve_mode = enabled;
        if enabled {
            self.grayscale_mode = false;
            self.jpeg_compat = false;
            self.symbol_mode = false;
            self.invert_input = false;
            self.reflow = false;
            self.use_jbig2_halftone = false;
            self.image_processing_type = ImageProcessingType::Original;
            if self.compression_type == CompressionType::Ccitt4 {
                self.compression_type = CompressionType::Jbig2;
            }
        }
    }
}

#[cfg(test)]
mod reflow_tests {
    use super::ProcessingOptions;

    #[test]
    fn lifecycle_legacy_flag_combinations_normalize_idempotently_to_exclusive_choices() {
        for flags in 0..128 {
            let mut options = ProcessingOptions::new();
            options.preserve_mode = flags & 1 != 0;
            options.reflow = flags & 2 != 0;
            options.invert_input = flags & 4 != 0;
            options.layout_analysis = flags & 8 != 0;
            options.center_margins = flags & 16 != 0;
            options.crop_margins = flags & 32 != 0;
            options.jpeg_compat = flags & 64 != 0;
            options.normalize_processing_dependencies();
            assert!(!(options.center_margins && options.crop_margins));
            if options.preserve_mode {
                assert!(
                    !options.invert_input
                        && !options.reflow
                        && !options.grayscale_mode
                        && !options.jpeg_compat
                );
            }
            if options.reflow {
                assert!(
                    options.layout_analysis
                        && !options.invert_input
                        && !options.center_margins
                        && !options.crop_margins
                );
            }
            if options.invert_input {
                assert!(!options.layout_analysis && !options.reflow);
            }
            let normalized = options.clone();
            options.normalize_processing_dependencies();
            assert_eq!(options, normalized);
            let saved = serde_json::to_string(&options).unwrap();
            let restored: ProcessingOptions = serde_json::from_str(&saved).unwrap();
            assert_eq!(restored, options);
        }
    }

    #[test]
    fn text_weight_survives_settings_and_mode_switches() {
        let mut options: ProcessingOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(options.text_weight, None);
        for value in [0, 50, 100, 101] {
            options.text_weight = Some(value);
            options.set_text_mode(2);
            let saved = serde_json::to_string(&options).unwrap();
            let mut restored: ProcessingOptions = serde_json::from_str(&saved).unwrap();
            restored.normalize_processing_dependencies();
            restored.set_text_mode(1);
            assert_eq!(restored.text_weight, (value <= 100).then_some(value));
        }
    }

    #[test]
    fn legacy_settings_default_preserve_to_false_and_explicit_toggles_win() {
        let mut options: ProcessingOptions = serde_json::from_str("{}").unwrap();
        assert!(!options.preserve_mode);
        options.set_preserve_mode(true);
        assert!(options.preserve_mode);
        options.set_reflow(true);
        assert!(!options.preserve_mode);
        assert!(options.reflow);
        options.set_preserve_mode(true);
        assert!(!options.reflow);
        options.set_invert_input(true);
        assert!(!options.preserve_mode);
        options.set_preserve_mode(true);
        assert!(!options.invert_input);
        options.set_preserve_mode(false);
        assert!(!options.preserve_mode);
    }

    #[test]
    fn reflow_enables_layout_and_clears_incompatible_geometry_state() {
        let mut options = ProcessingOptions::new();
        options.layout_analysis = false;
        options.invert_input = true;
        options.center_margins = true;
        options.crop_margins = true;
        options.crop_footnotes = true;
        options.crop_free_aspect = true;

        options.set_reflow(true);

        assert!(options.reflow);
        assert!(options.layout_analysis);
        assert!(!options.invert_input);
        assert!(!options.center_margins);
        assert!(!options.crop_margins);
        assert!(!options.crop_footnotes);
        assert!(!options.crop_free_aspect);
    }

    #[test]
    fn disabling_layout_or_enabling_inversion_disables_reflow() {
        let mut options = ProcessingOptions::new();
        options.set_reflow(true);
        options.set_layout_analysis(false);
        assert!(!options.reflow);

        options.set_reflow(true);
        options.set_invert_input(true);
        assert!(!options.reflow);
        assert!(!options.layout_analysis);
    }

    #[test]
    fn reflow_and_halftone_never_produce_a_rejected_job() {
        let mut options = ProcessingOptions::new();
        options.set_jbig2_halftone_images();
        options.set_reflow(true);
        options.normalize_processing_dependencies();
        assert_eq!(options.effective_text_format(), "ccitt4");
        assert!(!options.uses_jbig2_halftone_images());
        assert!(!options.can_select_jbig2_halftone_images());

        let mut options = ProcessingOptions::new();
        options.set_reflow(true);
        options.set_jbig2_halftone_images();
        options.normalize_processing_dependencies();
        assert_eq!(options.effective_text_format(), "ccitt4");
        assert!(!options.uses_jbig2_halftone_images());

        options.set_reflow(false);
        options.set_jbig2_halftone_images();
        assert!(options.can_select_jbig2_halftone_images());
        assert!(options.uses_jbig2_halftone_images());
    }

    #[test]
    fn normalization_repairs_stale_reflow_settings() {
        let mut options = ProcessingOptions::new();
        options.reflow = true;
        options.layout_analysis = false;
        options.invert_input = true;
        options.crop_margins = true;

        options.normalize_processing_dependencies();

        assert!(options.reflow);
        assert!(options.layout_analysis);
        assert!(!options.invert_input);
        assert!(!options.crop_margins);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResolutionPreset {
    pub height: u32,
    pub width: Option<u32>,
}

impl ResolutionPreset {
    pub fn from_options(options: &ProcessingOptions) -> Self {
        Self {
            height: options.target_height.unwrap_or(1200),
            width: options.target_width,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum InputKind {
    Pdf,
    ImageFolder,
    ZipArchive,
    #[default]
    Unknown,
}

impl InputKind {
    pub fn detect(path: &PathBuf) -> Self {
        if path.is_dir() {
            return InputKind::ImageFolder;
        }
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("pdf") => InputKind::Pdf,
            Some("zip") => InputKind::ZipArchive,
            _ => InputKind::Unknown,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocumentItem {
    pub id: String,
    pub file_path: PathBuf,
    pub file_name: String,
    pub input_kind: InputKind,
    pub page_count: Option<u32>,
    pub batch: u64,
}

impl DocumentItem {
    pub fn new(file_path: PathBuf) -> Self {
        let file_name = file_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let input_kind = InputKind::detect(&file_path);

        Self {
            id: unique_id(),
            file_path,
            file_name,
            input_kind,
            page_count: None,
            batch: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_text_format_is_jbig2_until_an_encoder_is_chosen() {
        let mut options = ProcessingOptions::new();
        assert_eq!(options.effective_text_format(), "jbig2");
        assert_eq!(CompressionType::default(), CompressionType::Jbig2);

        options.set_text_encoder(CompressionType::Truetyping);
        assert_eq!(options.effective_text_format(), "truetyping");

        options.set_text_encoder(CompressionType::Ccitt4);
        assert_eq!(options.effective_text_format(), "ccitt4");

        options.set_text_encoder(CompressionType::Jbig2);
        assert_eq!(options.effective_text_format(), "jbig2");
    }

    #[test]
    fn the_two_opt_outs_exclude_each_other() {
        let mut options = ProcessingOptions::new();

        options.set_text_encoder(CompressionType::Ccitt4);
        assert!(options.jpeg_compat);

        options.set_text_encoder(CompressionType::Truetyping);
        assert!(!options.jpeg_compat);

        options.set_text_encoder(CompressionType::Jbig2);
        assert!(!options.jpeg_compat);

        options.symbol_mode = true;
        options.set_text_encoder(CompressionType::Truetyping);
        assert!(
            !options.symbol_mode,
            "a JBIG2-only sub-option cannot outlive JBIG2"
        );
    }

    #[test]
    fn truetyping_and_grayscale_come_and_go_together() {
        let mut options = ProcessingOptions::new();
        assert!(!options.grayscale_mode);

        options.set_text_encoder(CompressionType::Truetyping);
        assert!(options.grayscale_mode);

        options.set_text_mode(1);
        assert!(!options.grayscale_mode && options.fast_binarization);
        assert_eq!(options.compression_type, CompressionType::Jbig2);

        options.set_text_encoder(CompressionType::Truetyping);
        options.set_text_encoder(CompressionType::Jbig2);
        assert!(options.grayscale_mode);

        options.set_text_mode(0);
        options.set_text_encoder(CompressionType::Ccitt4);
        options.set_text_mode(2);
        assert_eq!(options.compression_type, CompressionType::Jbig2);
        assert!(!options.jpeg_compat);
    }

    #[test]
    fn halftone_images_survive_truetyping_and_jbig2_text_selection() {
        let mut options = ProcessingOptions::new();
        options.set_jbig2_halftone_images();
        assert!(options.uses_jbig2_halftone_images());

        options.set_text_encoder(CompressionType::Jbig2);
        assert!(options.uses_jbig2_halftone_images());

        options.set_text_encoder(CompressionType::Truetyping);
        assert!(options.uses_jbig2_halftone_images());

        options.set_text_encoder(CompressionType::Ccitt4);
        assert!(!options.uses_jbig2_halftone_images());
        assert!(!options.use_jbig2_halftone);
    }
}
pub fn unique_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{:016x}{:08x}", nanos, SEQ.fetch_add(1, Ordering::Relaxed))
}
