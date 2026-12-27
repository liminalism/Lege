use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::LazyLock;

#[derive(Debug, Clone, Deserialize)]
pub struct GuiText {
    pub interactive: GuiInteractiveText,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiInteractiveText {
    pub liminalui: BTreeMap<String, String>,
    pub buttons: GuiButtonsText,
    pub labels: GuiLabelsText,
    pub controls: GuiControlsText,
    pub tooltips: GuiTooltipsText,
    pub status: GuiStatusText,
    pub messages: GuiMessagesText,
    pub queue: GuiQueueText,
    pub popups: GuiPopupsText,
    pub progress: GuiProgressText,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiMessagesText {
    pub defaulted_output_dir: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiButtonsText {
    pub add_file: String,
    pub add_folder: String,
    pub output_directory: String,
    pub clear_queue: String,
    pub start_processing: String,
    pub cancel: String,
}

#[allow(dead_code)] // Full locale JSON schema validated by `bundled_locales_match_the_gui_schema`.
#[derive(Debug, Clone, Deserialize)]
pub struct GuiLabelsText {
    pub output_format: String,
    pub image_output_type: String,
    pub layout_detection: String,
    pub inverted_colors: String,
    pub jpeg_compatibility: String,
    pub ocr_text_layer: String,
    pub ocr_fast: String,
    pub ocr_thorough: String,
    pub make_epub_also: String,
    pub truetyping_text: String,
    pub jbig2_halftone: String,
    pub jbig2_symbol_mode: String,
    pub high_quality_output: String,
    pub page_range: String,
    pub page_range_placeholder: String,
    pub target_height: String,
    pub reflow: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiControlsText {
    pub on: String,
    pub off: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiTooltipsText {
    pub add_file_or_folder: String,
    pub output_directory: String,
    pub base_format: String,
    pub image_output_original: String,
    pub image_output_dithered: String,
    pub layout_detection: String,
    pub inverted_colors: String,
    pub jpeg_compatibility: String,
    pub ocr_text_layer: String,
    pub ocr_fast: String,
    pub ocr_thorough: String,
    pub make_epub_also: String,
    pub truetyping_text: String,
    pub jbig2_halftone: String,
    pub jbig2_symbol_mode: String,
    pub high_quality_output: String,
    pub target_height: String,
    pub margin_centering: String,
    pub margin_crop_resize: String,
    pub reflow: String,
}

#[allow(dead_code)] // Full locale JSON schema validated by `bundled_locales_match_the_gui_schema`.
#[derive(Debug, Clone, Deserialize)]
pub struct GuiStatusText {
    pub ready: String,
    pub cancelling: String,
    pub missing_dependency: String,
    pub starting: String,
    pub complete: String,
    pub no_files_in_queue: String,
    pub choose_output_directory: String,
    pub queued_files_for_processing: String,
    pub using_hardware_acceleration: String,
    pub file_completed_log: String,
    pub files_processed_successfully: String,
    pub files_remaining_in_queue: String,
    pub queue_empty: String,
    pub error: String,
    pub failed_start_processing: String,
}

#[allow(dead_code)] // Full locale JSON schema validated by `bundled_locales_match_the_gui_schema`.
#[derive(Debug, Clone, Deserialize)]
pub struct GuiQueueText {
    pub queue_button: String,
    pub log_button: String,
    #[cfg(feature = "debug-logging")]
    pub debug_button: String,
    pub about_button: String,
    pub empty_message: String,
    pub empty_short: String,
    pub item_ready_summary: String,
    pub item_queued_summary: String,
    pub input: String,
    pub output: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuiPopupsText {
    pub close: String,
    pub clear_log: String,
    pub supported_inputs_filter: String,
    pub queue_items_title: String,
    pub processing_log_title: String,
    #[cfg(feature = "debug-logging")]
    pub debug_log_title: String,
    pub documentation: String,
    pub licenses: String,
    pub ocr_detected: String,
    pub no_ocr_detected: String,
    pub layout_disabled: String,
    pub folder_no_supported_images: String,
}

#[allow(dead_code)] // Full locale JSON schema validated by `bundled_locales_match_the_gui_schema`.
#[derive(Debug, Clone, Deserialize)]
pub struct GuiProgressText {
    pub eta: String,
    pub reduced: String,
    pub increased: String,
    pub completed: String,
    pub completed_with_estimate: String,
}

pub static GUI_TEXT: LazyLock<GuiText> = LazyLock::new(|| {
    #[cfg(feature = "german")]
    let json = include_str!("../../../language_service/de/gui_text.json");
    #[cfg(not(feature = "german"))]
    let json = include_str!("../../../language_service/en/gui_text.json");
    serde_json::from_str(json).expect("gui_text.json failed to parse")
});

pub fn tr(key: &'static str) -> &'static str {
    GUI_TEXT
        .interactive
        .liminalui
        .get(key)
        .map(String::as_str)
        .unwrap_or(key)
}

#[cfg(test)]
mod tests {
    use super::GuiText;

    #[test]
    fn bundled_locales_match_the_gui_schema() {
        for json in [
            include_str!("../../../language_service/en/gui_text.json"),
            include_str!("../../../language_service/de/gui_text.json"),
        ] {
            let text =
                serde_json::from_str::<GuiText>(json).expect("bundled GUI text should deserialize");
            for key in [
                "pages_device",
                "output",
                "page_mode",
                "preparation",
                "preserve",
                "text_rendering",
                "binarized",
                "binarize_best",
                "binarize_fast",
                "binarize_best_note",
                "binarize_fast_note",
                "grayscale",
                "original",
                "dithered",
                "center_margins",
                "crop_margins",
                "theme",
                "default_theme",
                "light",
                "dark",
                "accept",
                "queued",
                "processing",
                "completed",
                "cancelled",
                "failed",
                "more",
                "tile_pdfs",
                "tile_zips",
                "tile_folders",
                "tile_files",
                "progress",
                "invalid_resolution",
                "flatten_short",
                "flatten_note",
                "invalid_page_range",
                "preserve_note",
                "grayscale_pdf",
                "grayscale_djvu",
                "preparation_note",
                "theme_colors",
                "theme_preview",
                "resolution_width_ignored",
                "log_empty",
                "theme_keys_hint",
                "encoding_short",
                "compatibility_short",
                "encoding_djvu",
                "jbig2_note",
                "mode_layout",
                "mode_no_layout",
                "mode_margin",
                "mode_sequential",
                "mode_epub",
                "mode_reflow",
                "reflow_reading",
                "reflow_composing",
                "reflow_writing",
                "phase_preparing",
                "phase_assembling",
                "phase_margins",
            ] {
                assert!(
                    text.interactive
                        .liminalui
                        .get(key)
                        .is_some_and(|value| !value.trim().is_empty()),
                    "missing liminalUI translation: {key}"
                );
            }
        }
    }
}
