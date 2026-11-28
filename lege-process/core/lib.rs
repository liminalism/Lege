#[cfg(all(target_os = "android", not(feature = "android")))]
compile_error!("building lege for Android requires the `android` feature (--features android)");

#[cfg(all(feature = "android", not(target_os = "android")))]
compile_error!(
    "the `android` feature is only valid for Android targets \
     (--target aarch64-linux-android)"
);

#[cfg(feature = "android")]
#[path = "../android/mod.rs"]
pub mod android;

#[cfg(all(feature = "layout-detection", not(feature = "doclayout-m")))]
pub static EMBEDDED_LAYOUT_MODEL: &[u8] = include_bytes!("../models/layout-rfdetr-s.onnx");

#[cfg(all(feature = "layout-detection", feature = "doclayout-m"))]
pub static EMBEDDED_LAYOUT_MODEL: &[u8] = include_bytes!("../models/doclayout.onnx");

#[cfg(feature = "sauvola-model")]
pub static EMBEDDED_SAUVOLA_MODEL: &[u8] = include_bytes!("../models/sauvola.onnx");

// NHWC grey/255 in, >0.5 = paper out; spatial dims must be a multiple of 8.
pub static EMBEDDED_TILENET_BINARIZER: &[u8] = include_bytes!("../models/binarizer-tilenet.onnx");

#[cfg(feature = "dewarp")]
// Same weights at two static shapes: the graph's reshapes are baked for one token grid.
pub static EMBEDDED_DEWARP_PORTRAIT: &[u8] =
    include_bytes!("../models/lege-dewarp-576x384.fp16.onnx");
#[cfg(feature = "dewarp")]
pub static EMBEDDED_DEWARP_LANDSCAPE: &[u8] =
    include_bytes!("../models/lege-dewarp-384x576.fp16.onnx");

pub mod accumulator;
pub mod app_dirs;
pub mod bbox_trace;
pub mod clean_gray;
pub mod cli_progress;
#[path = "../color/mod.rs"]
pub mod color;
#[path = "../colorquant/mod.rs"]
pub mod colorquant;
pub mod debug_log;
#[path = "../dewarp/mod.rs"]
pub mod dewarp;
pub mod djvu;
#[path = "../encoding/mod.rs"]
pub mod encoding;
#[cfg(feature = "layout-detection")]
#[cfg_attr(target_os = "linux", path = "engine_impl.rs")]
#[cfg_attr(not(target_os = "linux"), path = "engine.rs")]
pub mod engine;
#[cfg(not(feature = "layout-detection"))]
#[path = "engine_disabled.rs"]
pub mod engine;
pub mod glyphless_font;
pub mod hocr;
pub mod icon;
#[cfg(feature = "layout-detection")]
#[cfg(feature = "layout-detection")]
pub mod layout_visualize;
#[cfg(not(feature = "layout-detection"))]
#[path = "layout_visualize_disabled.rs"]
pub mod layout_visualize;
pub mod margin;
pub mod nms;
#[cfg(feature = "ocr")]
#[path = "../ocr/mod.rs"]
pub mod ocr;
#[cfg(not(feature = "ocr"))]
#[path = "ocr_disabled.rs"]
pub mod ocr;
pub mod pagerender;
pub mod pdf_artifact;
pub mod pdf_to_png;
#[path = "../pipeline/mod.rs"]
pub mod pipeline;
pub mod pnginference;
pub mod preprocess;
pub mod processing_log;
pub mod progress;
#[path = "../reflow/mod.rs"]
pub mod reflow;
#[path = "../resize/mod.rs"]
pub mod resize;
pub mod resolution_preset;
pub mod runtime_stats;
pub mod text_loader;
pub mod toc;
pub mod truetype_writer;
pub mod types;
pub mod unicode_font;
pub mod windows_dirs;
pub use layout_visualize::{
    run_image_debug_mode, run_layout_visualize_image, run_layout_visualize_mode,
};
pub use pdf_to_png::{run_pdf_to_jp2_debug_mode, run_pdf_to_png_mode};
pub use pnginference::{
    DebugCropKind, run_folder_layout_crop_debug, run_images_to_images_mode,
    run_pdf_layout_crop_debug, run_pdf_to_images_mode, run_png_mode, run_png_mode_with_config,
    run_zip_mode_with_config,
};

pub use encoding::jpeg::{EncodeOptions, ImageFormat, encode_jpeg};

pub use pipeline::{
    ImageRegionDitherMode, InferenceHandle, PageRange, PageSelection, PageTask, PipelineConfig,
    ProcessingPipeline, RenderedPageData, ShutdownReason, ShutdownSignal, build_hocr_from_pdf_text,
    get_available_ram_gb, is_ocr_available, runtime_asset_path, runtime_asset_path_if_exists,
    should_treat_as_cover_page,
};

#[macro_export]
#[cfg(feature = "debug-logging")]
macro_rules! perf_log {
    ($start:expr, $($arg:tt)*) => {{
        let duration = $start.elapsed();
        println!(
            "[PERF] {} (took {:?})",
            format_args!($($arg)*),
            duration
        );
    }};
}

#[macro_export]
#[cfg(not(feature = "debug-logging"))]
macro_rules! perf_log {
    ($start:expr, $($arg:tt)*) => {{
        let _ = &$start;
        if false {
            // Type-checks the args without evaluating them, so log-only bindings do not warn when the feature is off.
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(feature = "debug-logging")]
#[macro_export]
macro_rules! info_log {
    ($($arg:tt)*) => { $crate::info_println!($($arg)*) }
}

#[cfg(not(feature = "debug-logging"))]
#[macro_export]
macro_rules! info_log {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(feature = "debug-logging")]
#[macro_export]
macro_rules! success_log {
    ($($arg:tt)*) => { $crate::info_println!($($arg)*) }
}

#[cfg(not(feature = "debug-logging"))]
#[macro_export]
macro_rules! success_log {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}
#[macro_export]
macro_rules! error_log {
    ($($arg:tt)*) => { $crate::error_println!($($arg)*) }
}

#[cfg(feature = "debug-logging")]
#[macro_export]
macro_rules! warn_log {
    ($($arg:tt)*) => {{
        println!(
            "[{}] WARNING: {}",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f"),
            format!($($arg)*)
        );
    }};
}

#[cfg(not(feature = "debug-logging"))]
#[macro_export]
macro_rules! warn_log {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(feature = "debug-logging")]
#[macro_export]
macro_rules! dprintln {
    ($($arg:tt)*) => {};
}

#[cfg(not(feature = "debug-logging"))]
#[macro_export]
macro_rules! dprintln {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[macro_export]
macro_rules! bbox_trace {
    ($($arg:tt)*) => {{
        if $crate::bbox_trace::enabled() {
            eprintln!($($arg)*);
        }
    }};
}

pub use crate::types::{AppConfig, CliConfigBuilder, CoverFormat};

pub fn get_external_version() -> &'static str {
    option_env!("LEGE_EXTERNAL_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"))
}

pub fn get_internal_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub fn configure_runtime_env() {
    configure_rayon_runtime();
}

fn configure_rayon_runtime() {
    static INIT: std::sync::Once = std::sync::Once::new();

    INIT.call_once(|| {
        let threads = rayon_thread_count();
        let mut builder =
            rayon::ThreadPoolBuilder::new().thread_name(|idx| format!("lege-rayon-{idx}"));
        if let Some(threads) = threads {
            builder = builder.num_threads(threads);
        }

        let _ = builder.build_global();
    });
}

fn rayon_thread_count() -> Option<usize> {
    if let Some(threads) = parse_positive_env_usize("LEGE_RAYON_THREADS") {
        return Some(threads);
    }

    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return None;
    }

    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(2)
        .max(1);
    Some(cores.saturating_sub(1).max(1))
}

fn parse_positive_env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}
