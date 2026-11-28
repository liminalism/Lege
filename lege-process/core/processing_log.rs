//! Re-exports the processing-log types of `lege-ipc` and adds `from_pipeline_config`,
//! which needs the CLI's `PipelineConfig`.

pub use lege_ipc::processing_log::*;

use crate::{CoverFormat, PipelineConfig, margin::MarginSettings};

pub fn from_pipeline_config(config: &PipelineConfig) -> ProcessingOptions {
    let mut options = ProcessingOptions::new();

    options.output_format = if matches!(config.text_format(), "djvu") {
        OutputFormat::Djvu
    } else if matches!(config.text_format(), "epub") {
        OutputFormat::Epub
    } else {
        OutputFormat::Pdf
    };

    if options.output_format == OutputFormat::Pdf {
        options.compression_type = match config.text_format() {
            "jbig2" => CompressionType::Jbig2,
            "truetyping" => CompressionType::Truetyping,
            _ => CompressionType::Ccitt4,
        };
    }

    options.cover_image_type = match *config.cover_format() {
        CoverFormat::Jpeg => CoverImageType::Jpeg,
        CoverFormat::Jp2 => CoverImageType::Jpeg2000,
        CoverFormat::None | CoverFormat::Ccitt4 | CoverFormat::Jbig2 => CoverImageType::None,
    };

    options.image_processing_type = if config.dither_images() {
        ImageProcessingType::Dithered
    } else {
        ImageProcessingType::Original
    };
    options.ccitt4_dithered_images =
        matches!(options.image_processing_type, ImageProcessingType::Dithered)
            && matches!(config.text_format(), "ccitt4");

    options.original_cover = config.enable_cover_page();
    options.no_front_cover = config.no_cover_page();
    options.target_height = Some(config.target_height());
    options.layout_analysis = config.enable_layout_detection();
    options.use_ocr = config.enable_ocr();
    options.automatic_toc = config.enable_auto_toc();
    options.slow_ocr = config.slow_ocr_enabled();
    options.high_quality_output = config.high_quality_output();
    options.jpeg_compat = config.jpeg_compat();
    options.invert_input = config.invert_input();

    options.center_margins = matches!(
        config.margin_settings(),
        MarginSettings::StandardizeAndCenter
    );
    options.crop_margins = matches!(config.margin_settings(), MarginSettings::CropAndResize);
    options.crop_footnotes = config.crop_footnotes();
    options.crop_free_aspect = config.crop_free_aspect();

    if let Some(range) = config.page_range() {
        options.page_range = Some(format!("{}-{}", range.start, range.end));
    }

    options
}
