use anyhow::{Result, anyhow, bail};
use lege::encoding::Jbig2Mode;
use lege::progress::{self, ProgressUpdate};
// User-visible CLI text comes from language_service/<locale>/cli_text.json via CLI_TEXT, never hardcoded.
use lege::text_loader::CLI_TEXT;
use lege::{
    AppConfig, CoverFormat, DebugCropKind, ImageRegionDitherMode, PageRange, PageSelection,
    PipelineConfig, error_println, info_println, is_ocr_available, run_folder_layout_crop_debug,
    run_image_debug_mode, run_images_to_images_mode, run_layout_visualize_image,
    run_layout_visualize_mode, run_pdf_layout_crop_debug, run_pdf_to_images_mode,
    run_pdf_to_png_mode, run_png_mode, run_png_mode_with_config, run_zip_mode_with_config,
};

mod version;
mod worker_json;
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use version::display_version;

pub struct ColorConfig {
    pub prompt: &'static str,
    pub info: &'static str,
    pub highlight: &'static str,

    pub page_start: &'static str,
    pub page_complete: &'static str,
    pub ocr: &'static str,
    pub render: &'static str,
    pub detect: &'static str,
    pub encode: &'static str,
    pub worker: &'static str,
    pub dag: &'static str,

    pub status_label: &'static str,
    pub detail_label: &'static str,

    pub reset: &'static str,
}

pub const COLORS: ColorConfig = ColorConfig {
    prompt: "",
    info: "",
    highlight: "",

    page_start: "\x1b[94m",
    page_complete: "\x1b[92m",
    ocr: "\x1b[90m",
    render: "\x1b[96m",
    detect: "\x1b[93m",
    encode: "\x1b[95m",
    worker: "\x1b[2;36m",
    dag: "\x1b[2;90m",

    status_label: "\x1b[2;34m",
    detail_label: "\x1b[2;36m",

    reset: "\x1b[0m",
};

fn cli_ansi_enabled() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }

    if !std::io::stdout().is_terminal() {
        return false;
    }

    #[cfg(windows)]
    {
        std::env::var_os("WT_SESSION").is_some()
            || std::env::var_os("ANSICON").is_some()
            || std::env::var_os("ConEmuANSI")
                .map(|v| v != "OFF")
                .unwrap_or(false)
            || std::env::var_os("TERM")
                .and_then(|v| v.into_string().ok())
                .map(|v| !v.eq_ignore_ascii_case("dumb"))
                .unwrap_or(false)
    }

    #[cfg(not(windows))]
    {
        std::env::var_os("TERM")
            .and_then(|v| v.into_string().ok())
            .map(|v| !v.eq_ignore_ascii_case("dumb"))
            .unwrap_or(false)
    }
}

fn cli_color(code: &'static str) -> &'static str {
    if cli_ansi_enabled() { code } else { "" }
}

fn cli_reset() -> &'static str {
    cli_color(COLORS.reset)
}

use lege::processing_log::{
    self as history_log, ProcessingOptions as LogProcessingOptions,
    ProcessingResult as LogProcessingResult,
};

mod windows_dirs;
use std::io;
use std::time::{Instant, SystemTime};
use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

fn cleanup_cli_resources() {
    std::thread::sleep(std::time::Duration::from_millis(200));
}

fn fast_exit(code: i32) -> ! {
    lege::runtime_stats::dump();
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    unsafe {
        // _exit skips atexit hooks, which can segfault in GPU/Vulkan teardown; stdout/stderr are flushed above.
        libc::_exit(code);
    }
    #[cfg(not(unix))]
    std::process::exit(code);
}

#[cfg(windows)]
fn windows_console_process_count() -> Option<u32> {
    use windows::Win32::System::Console::GetConsoleProcessList;

    let mut processes = [0u32; 16];
    let count = unsafe { GetConsoleProcessList(&mut processes) };

    if count == 0 { None } else { Some(count) }
}

fn should_pause_before_exit(gui_worker: bool, probe_json: bool, pause_on_exit: bool) -> bool {
    if gui_worker || probe_json {
        return false;
    }

    if std::env::var_os("LEGE_NO_PAUSE").is_some() {
        return false;
    }

    if pause_on_exit {
        return true;
    }

    #[cfg(not(windows))]
    {
        false
    }

    #[cfg(windows)]
    {
        if !std::io::stdout().is_terminal() {
            return false;
        }

        windows_console_process_count()
            // Only Lege on this console: Windows made a temporary one (double-clicked) that vanishes on exit.
            .map(|count| {
                let supervisor = std::env::var_os(lege_ipc::gpu_startup::CHILD_ENV).is_some();
                count <= 1 + u32::from(supervisor)
            })
            .unwrap_or(false)
    }
}

fn pause_before_exit_if_needed(
    exit_code: i32,
    gui_worker: bool,
    probe_json: bool,
    pause_on_exit: bool,
) {
    if !should_pause_before_exit(gui_worker, probe_json, pause_on_exit) {
        return;
    }

    eprintln!();
    if exit_code == 0 {
        eprintln!("{}", CLI_TEXT.main.pause_on_exit_success);
    } else {
        eprintln!("{}", CLI_TEXT.main.pause_on_exit_failure);
    }
    let _ = std::io::stderr().flush();

    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
}

fn probe_json(path: PathBuf) -> Result<()> {
    if path.is_dir() {
        let count = count_image_files_in_dir_probe(&path);
        println!(
            "{}",
            serde_json::json!({"kind": "image_folder", "pages": count})
        );
        return Ok(());
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "pdf" => {
            let document = exprim::RenderSession::open_path(&path, None)
                .map_err(|e| anyhow!("Cannot read PDF '{}': {}", path.display(), e))?;
            let pages = u16::try_from(document.page_count())
                .map_err(|_| anyhow!("PDF '{}' has more than 65,535 pages", path.display()))?;
            let has_ocr = sample_pdf_has_text_layer(&document).unwrap_or(false);
            println!(
                "{}",
                serde_json::json!({"kind": "pdf", "pages": pages, "has_ocr": has_ocr})
            );
        }
        "zip" => {
            let file = std::fs::File::open(&path)
                .map_err(|e| anyhow!("Cannot open ZIP '{}': {}", path.display(), e))?;
            let mut archive = zip::ZipArchive::new(file)
                .map_err(|e| anyhow!("Cannot read ZIP '{}': {}", path.display(), e))?;
            let count = count_images_in_zip_probe(&mut archive, 0);
            println!("{}", serde_json::json!({"kind": "zip", "pages": count}));
        }
        _ => {
            println!("{}", serde_json::json!({"kind": "unknown", "pages": 0}));
        }
    }
    Ok(())
}

fn count_image_files_in_dir_probe(dir: &PathBuf) -> usize {
    const IMG_EXTS: &[&str] = &[
        "png", "jpg", "jpeg", "ppm", "pbm", "pgm", "pnm", "tiff", "tif", "bmp", "jp2",
    ];
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| {
                    let p = e.path();
                    if !p.is_file() {
                        return false;
                    }
                    p.extension()
                        .and_then(|x| x.to_str())
                        .map(|x| IMG_EXTS.contains(&x.to_ascii_lowercase().as_str()))
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

fn count_images_in_zip_probe<R: std::io::Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    depth: u32,
) -> usize {
    const MAX_DEPTH: u32 = 4;
    const IMG_EXTS: &[&str] = &[
        "png", "jpg", "jpeg", "ppm", "pbm", "pgm", "pnm", "tiff", "tif", "bmp", "jp2",
    ];
    if depth > MAX_DEPTH {
        return 0;
    }
    let mut count = 0usize;
    let mut nested: Vec<Vec<u8>> = Vec::new();
    for i in 0..archive.len() {
        let Ok(mut entry) = archive.by_index_raw(i) else {
            continue;
        };
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().to_ascii_lowercase();
        let ext = std::path::Path::new(&name)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        if IMG_EXTS.contains(&ext) {
            count += 1;
        } else if ext == "zip" && depth < MAX_DEPTH {
            let mut data = Vec::new();
            if entry.read_to_end(&mut data).is_ok() {
                nested.push(data);
            }
        }
    }
    for data in nested {
        let cursor = std::io::Cursor::new(data);
        if let Ok(mut nested_arc) = zip::ZipArchive::new(cursor) {
            count += count_images_in_zip_probe(&mut nested_arc, depth + 1);
        }
    }
    count
}

fn fmt1(template: &str, a: impl std::fmt::Display) -> String {
    template.replacen("{}", &a.to_string(), 1)
}

fn fmt2(template: &str, a: impl std::fmt::Display, b: impl std::fmt::Display) -> String {
    template
        .replacen("{}", &a.to_string(), 1)
        .replacen("{}", &b.to_string(), 1)
}

fn fmt3(
    template: &str,
    a: impl std::fmt::Display,
    b: impl std::fmt::Display,
    c: impl std::fmt::Display,
) -> String {
    template
        .replacen("{}", &a.to_string(), 1)
        .replacen("{}", &b.to_string(), 1)
        .replacen("{}", &c.to_string(), 1)
}

fn fmt4(
    template: &str,
    a: impl std::fmt::Display,
    b: impl std::fmt::Display,
    c: impl std::fmt::Display,
    d: impl std::fmt::Display,
) -> String {
    template
        .replacen("{}", &a.to_string(), 1)
        .replacen("{}", &b.to_string(), 1)
        .replacen("{}", &c.to_string(), 1)
        .replacen("{}", &d.to_string(), 1)
}

fn configure_inference(args: &[String]) -> Result<&'static lege_inference::vision::InferenceJob> {
    use lege_inference::vision::{InferenceJob, Policy};
    let policy = match (
        args.iter().any(|a| a == "--cpu"),
        args.iter().any(|a| a == "--strict-gpu"),
    ) {
        (true, true) => return Err(anyhow!("--cpu conflicts with --strict-gpu")),
        (true, false) => Policy::Cpu,
        (false, true) => Policy::Gpu,
        _ => Policy::Auto,
    };
    InferenceJob::configure_process(policy)
}

#[derive(Default)]
struct CliOptions {
    text_format: Option<String>,
    cover_format: Option<String>,

    binarization: Option<String>,
    text_weight: Option<u8>,

    djvu_quality: Option<u8>,
    high_quality: bool,

    target_height: Option<u32>,
    target_width: Option<u32>,

    output_dir: Option<PathBuf>,
    epub_sidecar_output: Option<PathBuf>,

    dither: bool,
    no_layout: bool,
    layout_exclusion_pages: Option<String>,
    ocr: Option<bool>,
    ocr_mode: Option<OcrMode>,
    auto_toc: bool,
    slow_ocr_scale: Option<f32>,
    no_cover: bool,
    invert: bool,
    jbig2_mode: Option<Jbig2Mode>,
    halftone: bool,
    reflow: bool,
    jpeg_compat: bool,
    center_margins: bool,
    crop_margins: bool,
    force_crop: bool,
    crop_free_aspect: bool,
    image_only: bool,
    original_images: bool,
    grayscale: bool,
    preserve: bool,
    music_sheet: bool,
    mrc_bg_quality: Option<u8>,
    mrc_bg_subsample: Option<u8>,
    mrc_ink_threshold: Option<u8>,
    mrc_adaptive_mask: bool,
    flatten: bool,
    flatten_pages: Option<u8>,
    flatten_fast: bool,
    fast_resize: bool,

    language: Option<String>,

    pdf_to_png: Option<u32>,
    png_folder: bool,
    crop_areas: Option<String>,
    debug_format: Option<String>,
    pdf_to_images: bool,
    images_to_images: bool,
    png_quantize: bool,
    png_colors: u16,
    jp2_debug: Option<u32>,
    gray_jp2: bool,
    layout_visualize: Option<u32>,
    image_debug: Option<Option<u32>>,
    debug_runtime_stats: bool,

    gui_worker: bool,
    probe_json: bool,
    pause_on_exit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OcrMode {
    Fast,
    Best,
}

impl OcrMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "best" => Ok(Self::Best),
            _ => bail!("Invalid OCR mode '{}'. Use: fast or best", raw),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Best => "best",
        }
    }
}

fn extract_cli_options(args: Vec<String>) -> Result<(Vec<String>, CliOptions)> {
    let mut remaining: Vec<String> = Vec::with_capacity(args.len());
    let mut opts = CliOptions::default();
    opts.png_colors = 256;

    remaining.push(
        args.first()
            .cloned()
            .ok_or_else(|| anyhow!("Missing argv[0]"))?,
    );

    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--text-format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --text-format"))?;
                let normalized = val.trim().to_ascii_lowercase();
                let normalized = match normalized.as_str() {
                    "glyphfont" => "truetyping".to_string(),
                    _ => normalized,
                };
                match normalized.as_str() {
                    "ccitt4" | "jbig2" | "jpeg" | "djvu" | "epub" | "truetyping" => {}
                    _ => bail!(
                        "Invalid --text-format '{}'. Use: ccitt4, jbig2, jpeg, djvu, epub, or truetyping",
                        val
                    ),
                }
                opts.text_format = Some(normalized);
                i += 2;
            }
            "--cover-format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --cover-format"))?;
                let normalized = val.trim().to_ascii_lowercase();
                match normalized.as_str() {
                    "jpeg" | "jp2" | "ccitt4" | "jbig2" | "none" => {}
                    _ => bail!(
                        "Invalid --cover-format '{}'. Use: jpeg, jp2, ccitt4, jbig2, or none",
                        val
                    ),
                }
                opts.cover_format = Some(normalized);
                i += 2;
            }
            "--jbig2-mode" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --jbig2-mode"))?;
                opts.jbig2_mode = Some(parse_jbig2_mode_flag(val)?);
                i += 2;
            }
            "--no-symbol" | "--no-symbol-mode" => {
                opts.jbig2_mode = Some(Jbig2Mode::Generic);
                i += 1;
            }
            "--text-weight" => {
                let weight = args
                    .get(i + 1)
                    .and_then(|value| value.parse::<u8>().ok())
                    .filter(|&value| value <= 100)
                    .ok_or_else(|| anyhow!("--text-weight requires an integer from 0 to 100"))?;
                opts.text_weight = Some(weight);
                i += 2;
            }
            "--binarization" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --binarization"))?;
                let choice = match val.trim().to_ascii_lowercase().as_str() {
                    "best" | "model" | "heavy" | "sauvola-ai" | "sauvola_ai" | "onnx" => "model",
                    "fast" | "adaptive" => "fast",
                    "threshold" | "fixed" => {
                        note_retired_binarization_flag(val);
                        "model"
                    }
                    _ => bail!("Invalid --binarization '{}'. Use: best or fast", val),
                };
                opts.binarization = Some(choice.to_string());
                i += 2;
            }
            "--heavy" | "--heavy-sauvola" => {
                opts.binarization = Some("model".to_string());
                i += 1;
            }
            "--threshold" | "--sauvola-k" => {
                let flag = args[i].clone();
                args.get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {flag}"))?;
                note_retired_binarization_flag(&flag);
                opts.binarization = Some("model".to_string());
                i += 2;
            }
            "--target-height" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --target-height"))?;
                let h: u32 = val.parse().map_err(|_| {
                    anyhow!("Invalid --target-height '{}'. Must be a pixel height", val)
                })?;
                if h == 0 {
                    bail!("--target-height must be greater than 0");
                }
                opts.target_height = Some(h);
                i += 2;
            }
            "--target-width" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --target-width"))?;
                let w: u32 = val.parse().map_err(|_| {
                    anyhow!("Invalid --target-width '{}'. Must be a pixel width", val)
                })?;
                if w == 0 {
                    bail!("--target-width must be greater than 0");
                }
                opts.target_width = Some(w);
                i += 2;
            }
            "--djvu-quality" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --djvu-quality"))?;
                let q: u8 = val
                    .parse()
                    .map_err(|_| anyhow!("Invalid --djvu-quality '{}'. Must be 1-100", val))?;
                if q == 0 {
                    bail!("--djvu-quality must be between 1 and 100");
                }
                opts.djvu_quality = Some(q);
                i += 2;
            }
            "--output" | "--out" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {}", arg))?;
                opts.output_dir = Some(PathBuf::from(sanitize_path_arg(val)));
                i += 2;
            }
            "--epub-sidecar-output" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {}", arg))?;
                opts.epub_sidecar_output = Some(PathBuf::from(sanitize_path_arg(val)));
                i += 2;
            }
            "--language" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --language"))?;
                let normalized = raw.trim().to_ascii_lowercase();
                if normalized.is_empty() {
                    bail!("--language value cannot be empty");
                }
                if !normalized
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                {
                    bail!(
                        "Invalid --language '{}'. Use only a-z, 0-9, and underscore",
                        raw
                    );
                }
                opts.language = Some(normalized);
                i += 2;
            }
            "--exclude-layout" | "--layout-exclude" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {}", arg))?;
                PageSelection::parse(raw)
                    .map_err(|e| anyhow!("Invalid {} '{}': {}", arg, raw, e))?;
                opts.layout_exclusion_pages = Some(raw.clone());
                i += 2;
            }
            "--ocr-mode" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --ocr-mode"))?;
                let mode = OcrMode::parse(val)?;
                opts.ocr = Some(true);
                opts.ocr_mode = Some(mode);
                i += 2;
            }

            "--pdf-to-png" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing height after --pdf-to-png"))?;
                let height: u32 = val
                    .parse()
                    .map_err(|_| anyhow!("Invalid height: {}", val))?;
                if height < 100 || height > 10000 {
                    bail!("--pdf-to-png height must be between 100 and 10000 pixels");
                }
                opts.pdf_to_png = Some(height);
                i += 2;
            }
            "--jp2-debug" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing height after --jp2-debug"))?;
                let height: u32 = val
                    .parse()
                    .map_err(|_| anyhow!("Invalid height: {}", val))?;
                if height < 100 || height > 10000 {
                    bail!("--jp2-debug height must be between 100 and 10000 pixels");
                }
                opts.jp2_debug = Some(height);
                i += 2;
            }
            "--layout-visualize" => {
                let default_height: u32 = 1200;
                let height = optional_debug_height(&args, i, "--layout-visualize")?;
                opts.layout_visualize = Some(height.unwrap_or(default_height));
                i += if height.is_some() { 2 } else { 1 };
            }
            "--image-debug" => {
                let height = optional_debug_height(&args, i, "--image-debug")?;
                opts.image_debug = Some(height);
                i += if height.is_some() { 2 } else { 1 };
            }
            "--crop-areas" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing mode after --crop-areas (text|image|both)"))?;
                let normalized = val.trim().to_ascii_lowercase();
                match normalized.as_str() {
                    "text" | "image" | "both" => {}
                    _ => bail!(
                        "Invalid --crop-areas mode '{}'. Use: text, image, or both",
                        val
                    ),
                }
                opts.crop_areas = Some(normalized);
                i += 2;
            }
            "--format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --format"))?;
                opts.debug_format = Some(val.clone());
                i += 2;
            }
            "--png-colors" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --png-colors"))?;
                let colors: u16 = val
                    .parse()
                    .map_err(|_| anyhow!("Invalid --png-colors value: {}", val))?;
                if !(1..=256).contains(&colors) {
                    bail!("--png-colors must be between 1 and 256");
                }
                opts.png_colors = colors;
                i += 2;
            }

            "--png-folder" => {
                opts.png_folder = true;
                i += 1;
            }
            "--pdf-to-images" => {
                opts.pdf_to_images = true;
                i += 1;
            }
            "--images-to-images" => {
                opts.images_to_images = true;
                i += 1;
            }
            "--png-quantize" => {
                opts.png_quantize = true;
                i += 1;
            }
            "--debug-runtime-stats" => {
                opts.debug_runtime_stats = true;
                i += 1;
            }

            "--dither" => {
                opts.dither = true;
                i += 1;
            }
            "--no-layout" => {
                opts.no_layout = true;
                i += 1;
            }
            "--ocr" => {
                opts.ocr = Some(true);
                i += 1;
            }
            "--no-ocr" => {
                opts.ocr = Some(false);
                opts.ocr_mode = None;
                i += 1;
            }
            "--best-ocr" => {
                opts.ocr_mode = Some(OcrMode::Best);
                opts.ocr = Some(true);
                i += 1;
            }
            "--auto-toc" => {
                opts.auto_toc = true;
                i += 1;
            }
            "--best-ocr-scale" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {}", arg))?;
                let scale: f32 = val
                    .trim()
                    .parse()
                    .map_err(|_| anyhow!("Invalid {} '{}'. Use a number >= 1.0", arg, val))?;
                if !(scale.is_finite() && scale >= 1.0) {
                    bail!("Invalid {} '{}'. Use a number >= 1.0", arg, val);
                }
                opts.slow_ocr_scale = Some(scale);
                i += 2;
            }
            "--no-cover" => {
                opts.no_cover = true;
                i += 1;
            }
            "--invert" => {
                opts.invert = true;
                i += 1;
            }
            "--symbol-mode" => {
                opts.jbig2_mode = Some(Jbig2Mode::Symbol);
                i += 1;
            }
            "--sym-unify" => {
                opts.jbig2_mode = Some(Jbig2Mode::SymUnify);
                i += 1;
            }
            "--unify" => {
                opts.jbig2_mode = Some(Jbig2Mode::SymUnify);
                i += 1;
            }
            "--halftone" => {
                opts.halftone = true;
                i += 1;
            }
            "--gray-jp2" => {
                opts.gray_jp2 = true;
                i += 1;
            }
            "--reflow" => {
                opts.reflow = true;
                i += 1;
            }
            "--jpeg-compat" => {
                opts.jpeg_compat = true;
                i += 1;
            }
            "--high-quality" => {
                opts.high_quality = true;
                i += 1;
            }
            "--center-margins" => {
                opts.center_margins = true;
                i += 1;
            }
            "--crop-margins" => {
                opts.crop_margins = true;
                opts.crop_free_aspect = true;
                i += 1;
            }
            "--force-crop" => {
                opts.force_crop = true;
                opts.crop_free_aspect = true;
                i += 1;
            }
            "--crop-free-aspect" | "--no-preserve-crop-aspect" => {
                opts.crop_free_aspect = true;
                opts.crop_margins = true;
                i += 1;
            }
            "--image-only" => {
                opts.image_only = true;
                i += 1;
            }
            "--original-images" => {
                opts.original_images = true;
                i += 1;
            }
            "--truetyping" => {
                opts.text_format = Some("truetyping".to_string());
                i += 1;
            }
            "--grayscale" | "--gray" => {
                opts.grayscale = true;
                i += 1;
            }
            "--preserve" => {
                opts.preserve = true;
                i += 1;
            }
            "--music-sheet" => {
                opts.music_sheet = true;
                i += 1;
            }
            "--mrc-bg-quality" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --mrc-bg-quality"))?;
                opts.mrc_bg_quality = Some(val.parse()?);
                i += 2;
            }
            "--mrc-subsample" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --mrc-subsample"))?;
                opts.mrc_bg_subsample = Some(val.parse()?);
                i += 2;
            }
            "--mrc-ink-threshold" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after --mrc-ink-threshold"))?;
                opts.mrc_ink_threshold = Some(val.parse()?);
                i += 2;
            }
            "--mrc-adaptive-mask" => {
                opts.mrc_adaptive_mask = true;
                i += 1;
            }
            "--flatten" | "--dewarp" => {
                opts.flatten = true;
                i += 1;
            }
            "--flatten-fast" | "--dewarp-fast" => {
                opts.flatten = true;
                opts.flatten_fast = true;
                i += 1;
            }
            "--flatten-pages" | "--dewarp-pages" => {
                let flag = args[i].clone();
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("Missing value after {flag}"))?;
                opts.flatten_pages = Some(match val.as_str() {
                    "1" => 1,
                    "2" => 2,
                    _ => {
                        bail!("Invalid {flag} '{val}'. Use 1 (one page per photo) or 2 (a spread)")
                    }
                });
                opts.flatten = true;
                i += 2;
            }
            "--cpu" | "--strict-gpu" => i += 1,
            "--fast-resize" => {
                opts.fast_resize = true;
                i += 1;
            }
            "--gui-worker" => {
                opts.gui_worker = true;
                i += 1;
            }
            "--probe-json" => {
                opts.probe_json = true;
                i += 1;
            }
            "--pause-on-exit" => {
                opts.pause_on_exit = true;
                i += 1;
            }

            _ => {
                remaining.push(args[i].clone());
                i += 1;
            }
        }
    }

    if opts.text_weight.is_some() {
        if opts.grayscale || opts.text_format.as_deref() == Some("jpeg") {
            bail!("--text-weight requires bilevel text");
        }
        opts.binarization.get_or_insert_with(|| "model".into());
    }
    if opts.music_sheet {
        apply_music_sheet_preset(&mut opts);
    }

    if opts.preserve {
        validate_preserve_options(&opts)?;
    }
    if opts.text_format.as_deref() == Some("truetyping")
        && !opts.preserve
        && !opts.grayscale
        && opts.binarization.is_none()
    {
        // Truetyping defaults to the MRC-clean grayscale mask: Sauvola keeps paper grain (13087 vs 1347 shapes on a 240-dpi scan).
        opts.grayscale = true;
    }

    Ok((remaining, opts))
}

fn optional_debug_height(args: &[String], i: usize, flag: &str) -> Result<Option<u32>> {
    let Some(height) = args.get(i + 1).and_then(|next| next.parse::<u32>().ok()) else {
        return Ok(None);
    };
    if height < 100 || height > 10000 {
        bail!("{} height must be between 100 and 10000 pixels", flag);
    }
    Ok(Some(height))
}

fn validate_preserve_options(opts: &CliOptions) -> Result<()> {
    let mut conflicts: Vec<String> = Vec::new();
    for (flag, on) in [
        ("--grayscale", opts.grayscale),
        ("--dither", opts.dither),
        ("--halftone", opts.halftone),
        ("--gray-jp2", opts.gray_jp2),
        ("--image-only", opts.image_only),
        ("--music-sheet", opts.music_sheet),
        ("--reflow", opts.reflow),
    ] {
        if on {
            conflicts.push(flag.to_string());
        }
    }
    if let Some(fmt) = opts.text_format.as_deref()
        && matches!(fmt, "jpeg" | "ccitt4" | "epub")
    {
        conflicts.push(format!("--text-format {fmt}"));
    }
    if conflicts.is_empty() {
        Ok(())
    } else {
        bail!(
            "--preserve cannot be combined with {}",
            conflicts.join(", ")
        )
    }
}

fn apply_music_sheet_preset(opts: &mut CliOptions) {
    let mut dropped: Vec<&str> = Vec::new();
    let drop = |flag: &'static str, on: &mut bool, list: &mut Vec<&str>| {
        if *on {
            *on = false;
            list.push(flag);
        }
    };
    drop("--reflow", &mut opts.reflow, &mut dropped);
    drop("--invert", &mut opts.invert, &mut dropped);
    drop("--halftone", &mut opts.halftone, &mut dropped);
    drop("--dither", &mut opts.dither, &mut dropped);
    drop("--gray-jp2", &mut opts.gray_jp2, &mut dropped);
    drop("--center-margins", &mut opts.center_margins, &mut dropped);
    drop("--crop-margins", &mut opts.crop_margins, &mut dropped);
    drop("--force-crop", &mut opts.force_crop, &mut dropped);
    drop(
        "--crop-free-aspect",
        &mut opts.crop_free_aspect,
        &mut dropped,
    );
    drop("--image-only", &mut opts.image_only, &mut dropped);
    if opts.text_format.as_deref() == Some("epub") {
        opts.text_format = None;
        dropped.push("--text-format epub");
    }
    if opts.layout_exclusion_pages.take().is_some() {
        dropped.push("--exclude-layout");
    }
    if !dropped.is_empty() {
        eprintln!(
            "Warning: --music-sheet ignores incompatible option(s): {}",
            dropped.join(", ")
        );
    }

    opts.no_layout = true;
    if opts.binarization.is_none() && !opts.grayscale {
        opts.binarization = Some("model".to_string());
    }
    if opts.ocr.is_none() {
        opts.ocr = Some(false);
        opts.ocr_mode = None;
    }
}

fn validate_page_geometry_options(
    center_margins: bool,
    crop_margins: bool,
    force_crop: bool,
    reflow: bool,
) -> Result<()> {
    let mut selected = Vec::new();
    if center_margins {
        selected.push("--center-margins");
    }
    if crop_margins {
        selected.push("--crop-margins");
    }
    if force_crop {
        selected.push("--force-crop");
    }
    if reflow {
        selected.push("--reflow");
    }

    if selected.len() > 1 {
        bail!(
            "Page geometry options are mutually exclusive; choose only one of: {}",
            selected.join(", ")
        );
    }

    Ok(())
}

fn apply_reflow_option(config: &mut PipelineConfig, requested: bool) -> Result<()> {
    if !requested {
        return Ok(());
    }
    if !cfg!(feature = "layout-detection") {
        bail!("--reflow is unavailable in this layout-free Lege edition; use the full Lege worker");
    }
    if !config.enable_layout_detection() {
        bail!("--reflow requires layout detection (do not combine with --no-layout/--invert)");
    }
    if config.text_format() == lege::pipeline::config::TRUETYPING {
        bail!(
            "--reflow re-renders each page as an image and has no text encoder, so it cannot be combined with truetyping"
        );
    }
    config.set_enable_reflow(true);
    Ok(())
}

fn parse_jbig2_mode_flag(raw: &str) -> Result<Jbig2Mode> {
    let normalized = raw.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "generic" => Ok(Jbig2Mode::Generic),
        "symbol" => Ok(Jbig2Mode::Symbol),
        "sym-unify" | "sym_unify" | "symunify" => Ok(Jbig2Mode::SymUnify),
        _ => bail!(
            "Invalid --jbig2-mode '{}'. Use: generic, symbol, or sym-unify",
            raw
        ),
    }
}

fn apply_ocr_options(config: &mut PipelineConfig, cli_opts: &CliOptions) {
    if let Some(ocr_val) = cli_opts.ocr {
        config.set_enable_ocr(ocr_val);
        if !ocr_val {
            config.set_slow_ocr(false);
        }
    }

    if let Some(mode) = cli_opts.ocr_mode {
        match mode {
            OcrMode::Fast => {
                config.set_enable_ocr(true);
                config.set_slow_ocr(false);
            }
            OcrMode::Best => {
                config.set_slow_ocr(true);
            }
        }
    }
}

fn emit_worker_status_json(status: lege::progress::ProcessingStatus) {
    let update = ProgressUpdate::Status {
        task_id: 0,
        status,
        metrics: None,
    };
    match serde_json::to_string(&update) {
        Ok(json) => {
            println!("{json}");
            let _ = std::io::stdout().flush();
        }
        Err(err) => {
            eprintln!("[worker-json] serialization error: {err}");
        }
    }
}

fn emit_worker_error_json(error: impl std::fmt::Display) {
    let update = ProgressUpdate::Error {
        task_id: 0,
        error: error.to_string(),
        metrics: None,
    };
    match serde_json::to_string(&update) {
        Ok(json) => {
            println!("{json}");
            let _ = std::io::stdout().flush();
        }
        Err(err) => {
            eprintln!("[worker-json] serialization error: {err}");
        }
    }
}

mod stderr_logger {
    use std::io::Write;
    use std::str::FromStr;
    use std::sync::OnceLock;

    struct StderrLogger {
        level: log::LevelFilter,
    }

    impl log::Log for StderrLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.level() <= self.level
        }

        fn log(&self, record: &log::Record<'_>) {
            if !self.enabled(record.metadata()) {
                return;
            }
            // stdout is reserved for --gui-worker NDJSON; one locked write per record avoids interleaving.
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(
                stderr,
                "[{:<5} {}] {}",
                record.level(),
                record.target(),
                record.args()
            );
        }

        fn flush(&self) {
            let _ = std::io::stderr().flush();
        }
    }

    static LOGGER: OnceLock<StderrLogger> = OnceLock::new();

    fn configured_level() -> log::LevelFilter {
        std::env::var("LEGE_LOG")
            .or_else(|_| std::env::var("RUST_LOG"))
            .ok()
            .and_then(|value| log::LevelFilter::from_str(value.trim()).ok())
            .unwrap_or(log::LevelFilter::Warn)
    }

    pub fn install() {
        let level = configured_level();
        let logger = LOGGER.get_or_init(|| StderrLogger { level });
        if log::set_logger(logger).is_ok() {
            log::set_max_level(level);
        }
    }
}

fn main() -> Result<()> {
    stderr_logger::install();
    lege::progress::install_sigterm_handler();
    let is_gui_worker = std::env::args().any(|arg| arg == "--gui-worker");
    if std::env::args().any(|arg| arg == "--debug-runtime-stats") {
        lege::runtime_stats::enable();
    }
    let result = match run_main() {
        Ok(()) => Ok(()),
        Err(err) if is_gui_worker => {
            emit_worker_error_json(format!("{err:#}"));
            fast_exit(1);
        }
        Err(err) => Err(err),
    };
    lege::runtime_stats::dump();
    result
}

fn run_main() -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        if let Err(e) = lege::windows_dirs::ensure_directories() {
            eprintln!("Warning: failed to create user directories: {e}");
        }
    }

    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|arg| arg == "--version" || arg == "-v") {
        println!("{}", fmt1(&CLI_TEXT.main.version_line, display_version()));
        println!(
            "{}",
            fmt1(
                &CLI_TEXT.main.internal_version_line,
                version::internal_version()
            )
        );
        return Ok(());
    }

    if let Some(idx) = args.iter().position(|a| a == "--check-ocr-json") {
        let value = args
            .get(idx + 1)
            .ok_or_else(|| anyhow!("Missing path for --check-ocr-json"))?;
        let pdf_path = PathBuf::from(sanitize_path_arg(value));
        let has_ocr = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(lege::runtime_stats::MAX_BLOCKING_THREADS)
            .enable_all()
            .build()?
            .block_on(check_pdf_ocr_layer(&pdf_path))
            .unwrap_or(false);
        println!("{}", serde_json::json!({ "has_ocr": has_ocr }));
        return Ok(());
    }

    if args.len() >= 3
        && (args[1] == "--help" || args[1] == "-h")
        && args[2].eq_ignore_ascii_case("env-variables")
    {
        print_env_variables_help();
        return Ok(());
    }

    if args.len() >= 3
        && (args[1] == "--help" || args[1] == "-h")
        && args[2].eq_ignore_ascii_case("debug")
    {
        print_debug_help();
        return Ok(());
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    if args.iter().any(|a| a == "--licenses") {
        print_licenses();
        return Ok(());
    }

    if args
        .iter()
        .any(|a| a == "--targets" || a == "--list-targets")
    {
        print_target_help();
        return Ok(());
    }

    if let Some(idx) = args.iter().position(|a| a == "--save-resolution-preset") {
        let first = args
            .get(idx + 1)
            .ok_or_else(|| anyhow!("Missing target after --save-resolution-preset"))?;
        let value = if let Some(second) = args.get(idx + 2) {
            if looks_like_target_dimension_number(first)
                && looks_like_target_dimension_number(second)
            {
                format!("{first} {second}")
            } else {
                first.clone()
            }
        } else {
            first.clone()
        };
        let selection = parse_target_argument(&value)?
            .ok_or_else(|| anyhow!("Cannot save the default target as a preset"))?;
        lege::resolution_preset::save(lege::resolution_preset::ResolutionPreset {
            height: selection.height,
            width: selection.width,
        })?;
        println!(
            "Saved resolution preset: {}",
            describe_target_selection(selection)
        );
        return Ok(());
    }

    #[cfg(windows)]
    if std::env::var_os(lege_ipc::gpu_startup::CHILD_ENV).is_none()
        && !args
            .iter()
            .any(|a| a == "--gui-worker" || a == "--probe-json")
        && lege_ipc::gpu_startup::may_retry(args.iter().skip(1).map(std::ffi::OsStr::new))
    {
        let status =
            lege_ipc::gpu_startup::supervise(&args[1..], lege::progress::termination_requested)?;
        std::process::exit(status.code().unwrap_or(1));
    }
    lege::configure_runtime_env();
    let job = configure_inference(&args)?;
    let show_status = args.iter().any(|a| a == "--status");
    let (args, mut cli_opts) = extract_cli_options(args)?;
    if cli_opts.debug_runtime_stats && !lege::runtime_stats::enabled() {
        lege::runtime_stats::enable();
    }

    if !cli_opts.probe_json {
        #[cfg(windows)]
        if cli_opts.gui_worker && job.policy() != lege_inference::vision::Policy::Cpu {
            emit_worker_status_json(lege::progress::ProcessingStatus::PipelineMessage {
                stage: lege_ipc::GPU_STARTUP_STAGE.to_owned(),
                message: "Initializing GPU...".to_owned(),
            });
        }
        #[cfg(windows)]
        if job.policy() != lege_inference::vision::Policy::Cpu {
            eprintln!("{}", lege_ipc::gpu_startup::STARTING);
        }
        let selected = job.selection();
        #[cfg(windows)]
        if job.policy() != lege_inference::vision::Policy::Cpu {
            eprintln!("{}", lege_ipc::gpu_startup::FINISHED);
        }
        if cli_opts.gui_worker {
            emit_worker_status_json(lege::progress::ProcessingStatus::Initializing);
        }
        let selected = selected?;
        let provider = selected.provider.name();
        let reason = selected.fallback.as_ref().map(ToString::to_string);
        eprintln!(
            "inference stage=startup requested={:?} provider={:?} probes={} reason={reason:?}",
            selected.requested,
            selected.provider,
            job.probe_count()
        );
        if cli_opts.gui_worker {
            emit_worker_status_json(lege::progress::ProcessingStatus::PipelineMessage {
                stage: "Inference".to_owned(),
                message: match reason {
                    Some(reason) => format!("Using {provider}. {reason}"),
                    None => format!("Using {provider}."),
                },
            });
        }
    }

    if show_status {
        return show_system_status();
    }

    if cli_opts.probe_json {
        let path_str = args
            .get(1)
            .ok_or_else(|| anyhow!("--probe-json requires a path argument"))?;
        probe_json(PathBuf::from(sanitize_path_arg(path_str)))?;
        return Ok(());
    }

    if let Err(err) = history_log::reconcile_started_entries() {
        eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
    }

    if cli_opts.fast_resize {
        lege::resize::set_resize_backend_preference(lege::resize::ResizeBackendPreference::FastCpu);
    } else {
        lege::resize::set_resize_backend_preference(lege::resize::ResizeBackendPreference::Auto);
    }

    if args.len() == 1
        && cli_opts.pdf_to_png.is_none()
        && cli_opts.jp2_debug.is_none()
        && cli_opts.layout_visualize.is_none()
        && cli_opts.image_debug.is_none()
        && !cli_opts.png_folder
        && cli_opts.crop_areas.is_none()
        && !cli_opts.pdf_to_images
        && !cli_opts.images_to_images
    {
        if cli_opts.language.is_some() {
            bail!("--language requires a direct CLI input file");
        }
        handle_cli_mode(AppConfig::default(), cli_opts.pause_on_exit)?;
        return Ok(());
    }

    if let Some(png_height) = cli_opts.pdf_to_png {
        let pdf_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing PDF path for --pdf-to-png"))?;
        let pdf_path = PathBuf::from(sanitize_path_arg(pdf_arg));
        validate_pdf_file(
            pdf_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid PDF path"))?,
        )?;
        let page_range = args
            .get(2)
            .and_then(|c| {
                if !c.starts_with('-') && !c.to_lowercase().ends_with(".pdf") {
                    Some(c.clone())
                } else {
                    None
                }
            })
            .and_then(interpret_page_range_arg);
        return run_pdf_to_png_mode(
            pdf_path,
            page_range,
            png_height,
            AppConfig::default(),
            cli_opts.png_quantize,
            cli_opts.png_colors,
            cli_opts.output_dir,
        );
    }

    if let Some(jp2_height) = cli_opts.jp2_debug {
        let pdf_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing PDF path for --jp2-debug"))?;
        let pdf_path = PathBuf::from(sanitize_path_arg(pdf_arg));
        validate_pdf_file(
            pdf_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid PDF path"))?,
        )?;
        let page_range = args
            .get(2)
            .and_then(|c| {
                if !c.starts_with('-') && !c.to_lowercase().ends_with(".pdf") {
                    Some(c.clone())
                } else {
                    None
                }
            })
            .and_then(interpret_page_range_arg);
        return lege::pdf_to_png::run_pdf_to_jp2_debug_mode(
            pdf_path,
            page_range,
            jp2_height,
            AppConfig::default(),
        );
    }

    if let Some(vis_height) = cli_opts.layout_visualize {
        let input_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing input path for --layout-visualize"))?;
        let input_path = PathBuf::from(sanitize_path_arg(input_arg));
        if is_raster_image_path(&input_path) {
            return run_layout_visualize_image(input_path, vis_height);
        }
        validate_pdf_file(
            input_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid PDF path"))?,
        )?;
        let page_range = args
            .get(2)
            .and_then(|c| {
                if !c.starts_with('-') && !c.to_lowercase().ends_with(".pdf") {
                    Some(c.clone())
                } else {
                    None
                }
            })
            .and_then(interpret_page_range_arg);
        return run_layout_visualize_mode(input_path, page_range, vis_height, AppConfig::default());
    }

    if let Some(debug_height) = cli_opts.image_debug {
        let input_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing image path for --image-debug"))?;
        let input_path = PathBuf::from(sanitize_path_arg(input_arg));
        if !is_raster_image_path(&input_path) {
            bail!(
                "--image-debug expects a JPEG or PNG (or other raster image), got {}",
                input_path.display()
            );
        }
        return run_image_debug_mode(
            input_path,
            debug_height,
            cli_binarization_config(&cli_opts),
            cli_opts.invert,
            cli_opts.output_dir.clone(),
        );
    }

    if cli_opts.png_folder {
        let folder_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing folder path for --png-folder"))?;
        let folder_path = PathBuf::from(sanitize_path_arg(folder_arg));

        if let Some(ref crop_mode) = cli_opts.crop_areas {
            let crop_kind = match crop_mode.as_str() {
                "text" => DebugCropKind::Text,
                "image" => DebugCropKind::Image,
                "both" | _ => DebugCropKind::Both,
            };
            return tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(lege::runtime_stats::MAX_BLOCKING_THREADS)
                .enable_all()
                .build()?
                .block_on(run_folder_layout_crop_debug(
                    folder_path,
                    cli_opts.output_dir,
                    crop_kind,
                    AppConfig::default(),
                    cli_opts.debug_format.as_deref(),
                    cli_opts.png_quantize,
                    cli_opts.png_colors,
                ));
        }

        let pipeline_config = build_png_folder_pipeline_config(&cli_opts)?;
        let output_path = resolve_png_folder_output_path(
            cli_opts.output_dir.clone(),
            &folder_path,
            &pipeline_config,
        )?;
        return run_png_mode_with_config(folder_path, Some(output_path), pipeline_config, None);
    }

    if let Some(ref crop_mode) = cli_opts.crop_areas {
        let input_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing PDF or folder path for --crop-areas"))?;
        let input_path = PathBuf::from(sanitize_path_arg(input_arg));
        let crop_kind = match crop_mode.as_str() {
            "text" => DebugCropKind::Text,
            "image" => DebugCropKind::Image,
            "both" | _ => DebugCropKind::Both,
        };

        if input_path.is_dir() {
            return tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(lege::runtime_stats::MAX_BLOCKING_THREADS)
                .enable_all()
                .build()?
                .block_on(run_folder_layout_crop_debug(
                    input_path,
                    cli_opts.output_dir,
                    crop_kind,
                    AppConfig::default(),
                    cli_opts.debug_format.as_deref(),
                    cli_opts.png_quantize,
                    cli_opts.png_colors,
                ));
        }

        let pdf_path = input_path;
        validate_pdf_file(
            pdf_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid PDF path"))?,
        )?;
        let page_range = args
            .get(2)
            .and_then(|c| {
                if !c.starts_with('-') && !c.to_lowercase().ends_with(".pdf") {
                    Some(c.clone())
                } else {
                    None
                }
            })
            .and_then(interpret_page_range_arg);
        return tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(lege::runtime_stats::MAX_BLOCKING_THREADS)
            .enable_all()
            .build()?
            .block_on(run_pdf_layout_crop_debug(
                pdf_path,
                cli_opts.output_dir,
                crop_kind,
                page_range,
                AppConfig::default(),
                cli_opts.debug_format.as_deref(),
                cli_opts.png_quantize,
                cli_opts.png_colors,
            ));
    }

    if cli_opts.pdf_to_images {
        let pdf_arg = if args.len() > 1
            && !args[1].starts_with('-')
            && args[1].to_lowercase().ends_with(".pdf")
        {
            args[1].clone()
        } else if args.len() > 2
            && !args[2].starts_with('-')
            && args[2].to_lowercase().ends_with(".pdf")
        {
            args[2].clone()
        } else {
            return Err(anyhow!(
                "Missing PDF path for --pdf-to-images. Usage: lege <file.pdf> --pdf-to-images [page-range] [options...] or lege --pdf-to-images <file.pdf> [page-range] [options...]"
            ));
        };
        let pdf_path = PathBuf::from(sanitize_path_arg(&pdf_arg));
        validate_pdf_file(
            pdf_path
                .to_str()
                .ok_or_else(|| anyhow!("Invalid PDF path"))?,
        )?;

        let page_range = if args.len() > 2
            && !args[2].starts_with('-')
            && !args[2].to_lowercase().ends_with(".pdf")
        {
            Some(args[2].clone())
        } else if args.len() > 1
            && !args[1].starts_with('-')
            && !args[1].to_lowercase().ends_with(".pdf")
        {
            Some(args[1].clone())
        } else {
            None
        }
        .and_then(interpret_page_range_arg);

        let binarization = cli_binarization_config(&cli_opts);
        return run_pdf_to_images_mode(
            pdf_path,
            page_range,
            cli_opts.output_dir,
            AppConfig::default(),
            !cli_opts.no_layout,
            cli_opts.image_only,
            cli_opts.png_quantize,
            cli_opts.png_colors,
            binarization,
        );
    }

    if cli_opts.images_to_images {
        let folder_arg = args
            .get(1)
            .ok_or_else(|| anyhow!("Missing folder path for --images-to-images"))?;
        let folder_path = PathBuf::from(sanitize_path_arg(folder_arg));
        let binarization = cli_binarization_config(&cli_opts);
        return run_images_to_images_mode(
            folder_path,
            cli_opts.output_dir,
            AppConfig::default(),
            !cli_opts.no_layout,
            cli_opts.image_only,
            cli_opts.png_quantize,
            cli_opts.png_colors,
            binarization,
        );
    }

    if args.len() < 2 {
        return Ok(());
    }

    let mut positional: Vec<String> = args[1..].iter().map(|s| sanitize_path_arg(s)).collect();
    let epub_command = pop_trailing_epub_command(&mut positional);
    if epub_command {
        if let Some(fmt) = cli_opts.text_format.as_deref()
            && fmt != "epub"
        {
            bail!(
                "Trailing `epub` command cannot be combined with --text-format {}",
                fmt
            );
        }
        cli_opts.text_format = Some("epub".to_string());
    }

    let (page_range, target_arg) = pop_trailing_target_and_page_range(&mut positional)?;

    if positional.is_empty() {
        bail!("No input PDF files were provided.");
    }

    handle_simple_processing(
        positional,
        page_range,
        target_arg,
        cli_opts,
        AppConfig::default(),
    )?;
    Ok(())
}

fn pop_trailing_target_and_page_range(
    positional: &mut Vec<String>,
) -> Result<(Option<String>, Option<String>)> {
    let mut page_range: Option<String> = None;
    let mut target_arg: Option<String> = None;

    if positional.len() >= 2 {
        let last_idx = positional.len() - 1;
        let prev_idx = positional.len() - 2;
        let prev = &positional[prev_idx];
        let last = &positional[last_idx];
        if !looks_like_input_arg(prev)
            && !looks_like_input_arg(last)
            && two_numbers_are_target_dimensions(prev, last)
        {
            let width = positional.pop().unwrap();
            let height = positional.pop().unwrap();
            target_arg = Some(format!("{height} {width}"));
        }
    }

    if let Some(last) = positional.last()
        && !looks_like_input_arg(last)
    {
        if lone_number_is_page_like(last) {
            let candidate = positional.pop().unwrap();
            let range = canonicalize_page_range_token(&candidate);
            validate_page_range(&range)?;
            page_range = Some(range);
        } else if parse_target_argument(last).is_ok() {
            if let Some(warning) = lone_integer_target_warning(last) {
                eprintln!("{warning}");
            }
            target_arg = positional.pop();
        } else if looks_like_page_range(last) {
            let candidate = positional.pop().unwrap();
            page_range = validated_page_range_token(&candidate)?;
        } else {
            bail!("Unrecognized argument: {}", last);
        }
    }

    if let Some(last) = positional.last()
        && !looks_like_input_arg(last)
    {
        if !looks_like_page_range(last) {
            bail!("Unrecognized argument: {}", last);
        }
        let candidate = positional.pop().unwrap();
        page_range = validated_page_range_token(&candidate)?;
    }

    Ok((page_range, target_arg))
}

fn validated_page_range_token(candidate: &str) -> Result<Option<String>> {
    let interpreted = interpret_page_range_arg(canonicalize_page_range_token(candidate));
    if let Some(ref range) = interpreted {
        validate_page_range(range)?;
    }
    Ok(interpreted)
}

fn print_usage() {
    println!("{}", CLI_TEXT.main.usage_block);
    println!("{}", CLI_TEXT.main.ocr_mode_help_line);
}

fn pop_trailing_epub_command(positionals: &mut Vec<String>) -> bool {
    if positionals.len() >= 2
        && positionals
            .last()
            .is_some_and(|arg| arg.eq_ignore_ascii_case("epub"))
    {
        positionals.pop();
        true
    } else {
        false
    }
}

fn split_trailing_epub_command(input: &str) -> (String, bool) {
    let trimmed = input.trim();
    let Some(last) = trimmed.split_whitespace().last() else {
        return (String::new(), false);
    };
    if !last.eq_ignore_ascii_case("epub") {
        return (trimmed.to_string(), false);
    }
    let command_start = trimmed.len().saturating_sub(last.len());
    (trimmed[..command_start].trim_end().to_string(), true)
}

fn print_licenses() {
    println!("{}", include_str!("../../lege-misc/docs/licenses.html"));
}

fn print_debug_help() {
    println!("{}", CLI_TEXT.main.debug_help_block);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TargetSelection {
    width: Option<u32>,
    height: u32,
}

fn interpret_page_range_arg(arg: String) -> Option<String> {
    let trimmed = arg.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("all")
        || trimmed.eq_ignore_ascii_case("full")
        || trimmed == "*"
    {
        None
    } else {
        Some(arg)
    }
}

fn looks_like_page_range(input: &str) -> bool {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "all" || lower == "full" || lower == "*" {
        return true;
    }
    lower
        .chars()
        .all(|ch| ch.is_ascii_digit() || ch == ',' || ch == '-' || ch.is_ascii_whitespace())
}

fn looks_like_target_dimension_number(input: &str) -> bool {
    input
        .parse::<u32>()
        .is_ok_and(|value| (100..=20000).contains(&value))
}

fn two_numbers_are_target_dimensions(prev: &str, last: &str) -> bool {
    looks_like_target_dimension_number(prev)
        && looks_like_target_dimension_number(last)
        && !lone_number_is_page_like(prev)
}

fn canonicalize_page_range_token(token: &str) -> String {
    let trimmed = token.trim();
    if let Ok(page) = trimmed.parse::<u32>() {
        if page > 0 {
            return format!("{page}-{page}");
        }
    }
    trimmed.to_string()
}

const LONE_NUMBER_MIN_TARGET_HEIGHT: u32 = 500;

fn lone_number_is_page_like(input: &str) -> bool {
    input
        .trim()
        .parse::<u32>()
        .is_ok_and(|value| (1..LONE_NUMBER_MIN_TARGET_HEIGHT).contains(&value))
}

fn lone_integer_target_warning(arg: &str) -> Option<String> {
    let page: u32 = arg.trim().parse().ok()?;
    if page == 0 {
        return None;
    }
    Some(format!(
        "warning: interpreting '{arg}' as a {page}px target height; use '{page}-{page}' for page {page}"
    ))
}

fn note_retired_binarization_flag(flag: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "note: '{flag}' no longer selects a binarization method; text is binarized by the binarizer model"
        );
    });
}

fn cli_flatten_settings(cli_opts: &CliOptions) -> Option<lege::dewarp::Settings> {
    cli_opts.flatten.then(|| {
        let mut settings = if cli_opts.flatten_fast {
            lege::dewarp::Settings::fast()
        } else {
            lege::dewarp::Settings::default()
        };
        settings.force_pages = cli_opts.flatten_pages.unwrap_or(0);
        settings
    })
}

fn cli_binarization_config(cli_opts: &CliOptions) -> Option<lege::color::BinarizationConfig> {
    cli_opts
        .binarization
        .as_ref()
        .map(|choice| lege::color::BinarizationConfig {
            fast: choice == "fast",
            text_weight: cli_opts.text_weight,
            ..Default::default()
        })
}

fn looks_like_input_arg(input: &str) -> bool {
    let path = PathBuf::from(input);
    if path.exists() {
        return true;
    }

    let lower = input.to_ascii_lowercase();
    lower.ends_with(".pdf") || lower.ends_with(".zip") || is_raster_image_path(Path::new(input))
}

fn is_raster_image_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "bmp" | "tif" | "tiff" | "webp" | "ppm" | "pgm")
    )
}

fn parse_target_argument(spec: &str) -> Result<Option<TargetSelection>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("Target specification cannot be empty");
    }

    if trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("proportional")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        return Ok(None);
    }

    if trimmed.eq_ignore_ascii_case("preset") || trimmed.eq_ignore_ascii_case("load-preset") {
        let preset = lege::resolution_preset::load()?
            .ok_or_else(|| anyhow!("No saved resolution preset found"))?;
        return Ok(Some(TargetSelection {
            width: preset.width,
            height: preset.height,
        }));
    }

    let whitespace_parts: Vec<&str> = trimmed.split_whitespace().collect();
    if whitespace_parts.len() == 2 {
        let height: u32 = whitespace_parts[0].parse().map_err(|_| {
            anyhow!(
                "Invalid height in target specification: {}",
                whitespace_parts[0]
            )
        })?;
        let width: u32 = whitespace_parts[1].parse().map_err(|_| {
            anyhow!(
                "Invalid width in target specification: {}",
                whitespace_parts[1]
            )
        })?;
        if width == 0 || height == 0 {
            bail!("Target dimensions must be greater than zero");
        }
        return Ok(Some(TargetSelection {
            width: Some(width),
            height,
        }));
    }

    let normalized = trimmed.replace('×', "x").replace('X', "x");
    if let Some((w_part, h_part)) = normalized.split_once('x') {
        let _width: u32 = w_part
            .trim()
            .parse()
            .map_err(|_| anyhow!("Invalid width in target specification: {}", w_part.trim()))?;
        let raw_width: u32 = w_part
            .trim()
            .parse()
            .map_err(|_| anyhow!("Invalid width in target specification: {}", w_part.trim()))?;
        let raw_height: u32 = h_part
            .trim()
            .parse()
            .map_err(|_| anyhow!("Invalid height in target specification: {}", h_part.trim()))?;
        if raw_width == 0 || raw_height == 0 {
            bail!("Target dimensions must be greater than zero");
        }
        let (width, height) = if raw_width > raw_height {
            (raw_height, raw_width)
        } else {
            (raw_width, raw_height)
        };
        return Ok(Some(TargetSelection {
            width: Some(width),
            height,
        }));
    }

    if let Ok(height) = trimmed.parse::<u32>() {
        if height == 0 {
            bail!("Target height must be greater than zero");
        }
        return Ok(Some(TargetSelection {
            width: None,
            height,
        }));
    }

    bail!("Unrecognized target specification: {}", spec);
}

fn describe_target_selection(selection: TargetSelection) -> String {
    match selection.width {
        Some(width) => format!("{}x{} px (height x width)", selection.height, width),
        None => format!("{}px height (proportional width)", selection.height),
    }
}

fn print_target_help() {
    println!("{}", CLI_TEXT.main.target_profiles_header);
    println!("{}", CLI_TEXT.main.target_profiles_custom_note);
    println!("{}", CLI_TEXT.main.target_profiles_page_range_note);
    match lege::resolution_preset::load() {
        Ok(Some(preset)) => {
            let dimensions = match preset.width {
                Some(width) => format!("{width}x{} px", preset.height),
                None => format!("{}px height, proportional width", preset.height),
            };
            println!("Saved preset: {dimensions}");
        }
        Ok(None) => println!("Saved preset: none"),
        Err(e) => println!("Saved preset: unavailable ({e})"),
    }
}

fn handle_simple_processing(
    input_paths: Vec<String>,
    page_range: Option<String>,
    target_spec: Option<String>,
    cli_opts: CliOptions,
    config: AppConfig,
) -> Result<()> {
    validate_page_geometry_options(
        cli_opts.center_margins,
        cli_opts.crop_margins,
        cli_opts.force_crop,
        cli_opts.reflow,
    )?;

    if input_paths.is_empty() {
        bail!("No input files to process");
    }

    let mut input_jobs = Vec::with_capacity(input_paths.len());
    let mut display_inputs = Vec::with_capacity(input_paths.len());
    for raw in input_paths {
        let cleaned = sanitize_path_arg(&raw);
        let job = prepare_simple_input(&cleaned)?;
        display_inputs.push(cleaned);
        input_jobs.push(job);
    }

    let mut pipeline_config = PipelineConfig::simple_cli_defaults()
        .map_err(|e| anyhow!("Failed to construct CLI defaults: {}", e))?;

    apply_cli_text_and_page_mode(&mut pipeline_config, &cli_opts)?;
    apply_cli_image_region_mode(&mut pipeline_config, &cli_opts)?;
    apply_cli_layout_and_ocr_options(&mut pipeline_config, &cli_opts)?;
    apply_cli_output_options(&mut pipeline_config, &cli_opts)?;
    apply_cli_margin_options(&mut pipeline_config, &cli_opts);

    let target_description =
        apply_cli_target(&mut pipeline_config, &cli_opts, target_spec.as_deref())?;

    if let Some(ref range) = page_range {
        validate_page_range(range)?;
        let page_range_obj = PageRange::parse(range)?;
        pipeline_config.set_page_range(Some(page_range_obj));
    }
    if let Some(ref pages) = cli_opts.layout_exclusion_pages {
        pipeline_config.set_layout_exclusion_pages(Some(PageSelection::parse_with_page_range(
            pages,
            pipeline_config.page_range(),
        )?));
    }
    pipeline_config.set_epub_sidecar_output(cli_opts.epub_sidecar_output.clone());

    let output_dir = determine_output_directory(cli_opts.output_dir, &display_inputs, &config)?;

    if !cli_opts.gui_worker {
        print_simple_batch_summary(
            &input_jobs,
            page_range.as_deref(),
            &target_description,
            &output_dir,
        );
    }

    let total_files = input_jobs.len();
    let mut overall_ok = true;
    let gui_worker = cli_opts.gui_worker;

    for (index, input_job) in input_jobs.drain(..).enumerate() {
        let per_file_config = pipeline_config.clone();
        let file_path = input_job.display_path().to_path_buf();
        let output_path = generate_output_path(&file_path, &output_dir, &per_file_config)?;

        if !gui_worker {
            print_simple_file_header(index, total_files, &file_path, &output_path);
        }

        let result = if gui_worker {
            process_input_job_json(input_job, output_path.clone(), per_file_config)
        } else {
            process_input_job(input_job, output_path.clone(), per_file_config)
        };

        match result {
            Ok(()) => {
                if !gui_worker && total_files > 1 {
                    let remaining = total_files - index - 1;
                    info_println!(
                        "{}",
                        fmt3(
                            &CLI_TEXT.main.simple_mode_batch_completed,
                            index + 1,
                            total_files,
                            remaining
                        )
                    );
                }
            }
            Err(error) => {
                overall_ok = false;
                if gui_worker {
                    emit_worker_error_json(format!("{error:#}"));
                    continue;
                }
                error_println!(
                    "{}",
                    fmt2(
                        &CLI_TEXT.main.simple_mode_error_processing,
                        file_path.display(),
                        error
                    )
                );
            }
        }
    }

    cleanup_cli_resources();
    let exit_code = if overall_ok { 0 } else { 1 };
    pause_before_exit_if_needed(
        exit_code,
        gui_worker,
        cli_opts.probe_json,
        cli_opts.pause_on_exit,
    );
    fast_exit(exit_code);
}

fn apply_cli_text_and_page_mode(
    pipeline_config: &mut PipelineConfig,
    cli_opts: &CliOptions,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    if let Some(ref language) = cli_opts.language {
        pipeline_config.set_ocr_language(language)?;
    }
    #[cfg(not(target_os = "linux"))]
    if cli_opts.language.is_some() {
        bail!("--language is supported on Linux builds only");
    }

    if let Some(ref fmt) = cli_opts.text_format {
        pipeline_config.set_text_format(fmt)?;
    }

    if cli_opts.preserve && cli_opts.text_format.is_none() {
        pipeline_config.set_text_format("jbig2")?;
    }

    if let Some(ref fmt) = cli_opts.cover_format {
        let cover = match fmt.as_str() {
            "jpeg" => CoverFormat::Jpeg,
            "jp2" => CoverFormat::Jp2,
            "ccitt4" => CoverFormat::Ccitt4,
            "jbig2" => CoverFormat::Jbig2,
            "none" => CoverFormat::None,
            _ => bail!("Invalid cover format: {}", fmt),
        };
        pipeline_config.set_image_format(cover);
    }

    if let Some(bin_config) = cli_binarization_config(cli_opts) {
        pipeline_config.set_binarization(bin_config);
    }

    if cli_opts.grayscale {
        pipeline_config.set_page_mode(lege::pipeline::PageMode::Grayscale);
        pipeline_config.set_keep_original_images(true);
    }
    if cli_opts.preserve {
        pipeline_config.set_page_mode(lege::pipeline::PageMode::Preserved);
        pipeline_config.set_keep_original_images(true);
    }
    if let Some(q) = cli_opts.mrc_bg_quality {
        pipeline_config.set_mrc_bg_quality(q);
    }
    if let Some(s) = cli_opts.mrc_bg_subsample {
        pipeline_config.set_mrc_bg_subsample(s);
    }
    if let Some(t) = cli_opts.mrc_ink_threshold {
        pipeline_config.set_mrc_ink_threshold(t);
    }
    if cli_opts.mrc_adaptive_mask {
        pipeline_config.set_mrc_adaptive_mask(true);
    }
    pipeline_config.set_flatten(cli_flatten_settings(cli_opts));

    if let Some(q) = cli_opts.djvu_quality {
        pipeline_config.set_djvu_iw44_quality(q)?;
    }
    Ok(())
}

fn apply_cli_image_region_mode(
    pipeline_config: &mut PipelineConfig,
    cli_opts: &CliOptions,
) -> Result<()> {
    if cli_opts.halftone {
        pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::Halftone);
    } else if cli_opts.gray_jp2 {
        pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::GrayJp2);
        pipeline_config.set_keep_original_images(false);
    } else if cli_opts.dither {
        let tf = pipeline_config.text_format();
        if tf == "ccitt4" {
            pipeline_config
                .set_image_region_dither_mode(ImageRegionDitherMode::Ccitt4ClusteredDot4x4);
        } else {
            pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::Stucki);
        }
    }

    let tf = pipeline_config.text_format();
    if cli_opts.halftone && !matches!(tf, "jbig2" | "truetyping") {
        bail!(
            "--halftone requires --text-format jbig2 or truetyping (got {}). Halftone image regions are encoded as JBIG2.",
            tf
        );
    }
    Ok(())
}

fn apply_cli_layout_and_ocr_options(
    pipeline_config: &mut PipelineConfig,
    cli_opts: &CliOptions,
) -> Result<()> {
    if cli_opts.no_layout {
        pipeline_config.set_enable_layout_detection(false);
    }
    apply_ocr_options(pipeline_config, cli_opts);
    pipeline_config.set_enable_auto_toc(cli_opts.auto_toc);
    if let Some(scale) = cli_opts.slow_ocr_scale {
        pipeline_config.set_slow_ocr_scale(scale);
    }
    if cli_opts.no_cover {
        pipeline_config.set_no_cover_page(true);
    }
    if cli_opts.invert {
        pipeline_config.set_invert_input(true);
        if pipeline_config.enable_layout_detection() {
            pipeline_config.set_enable_layout_detection(false);
        }
    }
    if cli_opts.halftone && !pipeline_config.enable_layout_detection() {
        bail!("--halftone requires layout detection (do not combine with --no-layout/--invert)");
    }
    Ok(())
}

fn apply_cli_output_options(
    pipeline_config: &mut PipelineConfig,
    cli_opts: &CliOptions,
) -> Result<()> {
    if pipeline_config.text_format() == "jbig2" {
        // Symbol substitution is lossy (a wrong match silently rewrites a word), so it stays opt-in.
        let selected_mode = cli_opts.jbig2_mode.clone().unwrap_or(Jbig2Mode::Generic);
        pipeline_config.set_jbig2_mode(selected_mode);
    }
    apply_reflow_option(pipeline_config, cli_opts.reflow)?;
    if cli_opts.jpeg_compat {
        pipeline_config.set_jpeg_compat(true);
    }
    if cli_opts.high_quality {
        pipeline_config.set_high_quality_output(true);
    }
    if cli_opts.halftone || cli_opts.dither {
        pipeline_config.set_keep_original_images(false);
    }
    if cli_opts.original_images || cli_opts.image_only {
        pipeline_config.set_keep_original_images(true);
    }
    Ok(())
}

fn apply_cli_margin_options(pipeline_config: &mut PipelineConfig, cli_opts: &CliOptions) {
    if cli_opts.force_crop {
        pipeline_config.set_margin_settings(lege::margin::MarginSettings::CropAndResize);
        pipeline_config.set_crop_footnotes(true);
    } else if cli_opts.crop_margins {
        pipeline_config.set_margin_settings(lege::margin::MarginSettings::CropAndResize);
    } else if cli_opts.center_margins {
        pipeline_config.set_margin_settings(lege::margin::MarginSettings::StandardizeAndCenter);
    }
    if cli_opts.crop_free_aspect || cli_opts.crop_margins || cli_opts.force_crop {
        pipeline_config.set_crop_free_aspect(true);
    }
}

fn apply_cli_target(
    pipeline_config: &mut PipelineConfig,
    cli_opts: &CliOptions,
    target_spec: Option<&str>,
) -> Result<String> {
    let target_selection = if let Some(height) = cli_opts.target_height {
        Some(TargetSelection {
            width: cli_opts.target_width,
            height,
        })
    } else {
        target_spec
            .map(parse_target_argument)
            .transpose()?
            .flatten()
    };

    let Some(selection) = target_selection else {
        let target_description = format!(
            "{}px height (proportional width)",
            pipeline_config.target_height()
        );
        pipeline_config
            .set_high_res_render_height(pipeline_config.target_height())
            .map_err(|e| anyhow!("Failed to set render height: {}", e))?;
        return Ok(target_description);
    };

    match selection.width {
        Some(width) => {
            pipeline_config
                .set_target_dimensions(width, selection.height)
                .map_err(|e| anyhow!("Failed to set target dimensions: {}", e))?;
            pipeline_config
                .set_high_res_render_height(selection.height)
                .map_err(|e| anyhow!("Failed to set render height: {}", e))?;
            Ok(format!("{}x{} px", width, selection.height))
        }
        None => {
            pipeline_config
                .set_target_height(selection.height)
                .map_err(|e| anyhow!("Failed to set target height: {}", e))?;
            pipeline_config
                .set_high_res_render_height(selection.height)
                .map_err(|e| anyhow!("Failed to set render height: {}", e))?;
            Ok(format!(
                "{}px height (proportional width)",
                selection.height
            ))
        }
    }
}

fn print_simple_batch_summary(
    input_jobs: &[SimpleInput],
    page_range: Option<&str>,
    target_description: &str,
    output_dir: &Path,
) {
    info_println!("\n{}", CLI_TEXT.main.simple_mode_header);
    info_println!(
        "{}",
        fmt1(&CLI_TEXT.main.simple_mode_files_queued, input_jobs.len())
    );
    for path in input_jobs {
        info_println!(
            "{}",
            fmt1(
                &CLI_TEXT.main.simple_mode_file_item,
                path.display_path().display()
            )
        );
    }
    if let Some(range) = page_range {
        info_println!("{}", fmt1(&CLI_TEXT.main.simple_mode_page_range, range));
    }
    info_println!(
        "{}",
        fmt1(&CLI_TEXT.main.simple_mode_settings, target_description)
    );
    info_println!(
        "{}",
        fmt1(
            &CLI_TEXT.main.simple_mode_output_directory,
            output_dir.display()
        )
    );
    info_println!("{}\n", CLI_TEXT.main.simple_mode_footer);
}

fn print_simple_file_header(
    index: usize,
    total_files: usize,
    file_path: &Path,
    output_path: &Path,
) {
    if total_files > 1 {
        info_println!(
            "{}",
            fmt3(
                &CLI_TEXT.main.simple_mode_batch_item,
                index + 1,
                total_files,
                file_path.display()
            )
        );
        info_println!(
            "{}",
            fmt1(
                &CLI_TEXT.main.simple_mode_batch_output,
                output_path.display()
            )
        );
    } else {
        info_println!(
            "{}",
            fmt1(&CLI_TEXT.main.simple_mode_input, file_path.display())
        );
        info_println!(
            "{}",
            fmt1(&CLI_TEXT.main.simple_mode_output, output_path.display())
        );
    }
}

fn print_env_variables_help() {
    println!("{}", CLI_TEXT.main.env_variables_help_block);
}

fn handle_cli_mode(config: AppConfig, pause_on_exit: bool) -> Result<()> {
    match run_cli()? {
        Some((file_path, pipeline_config)) => {
            let output_dir = determine_output_directory(
                None,
                &[file_path.to_string_lossy().to_string()],
                &config,
            )?;
            let output_path = generate_output_path(&file_path, &output_dir, &pipeline_config)?;
            let input_job = prepare_simple_input(
                file_path
                    .to_str()
                    .ok_or_else(|| anyhow!("Invalid input path"))?,
            )?;
            let result = process_input_job(input_job, output_path, pipeline_config);

            cleanup_cli_resources();
            match result {
                Ok(()) => {
                    pause_before_exit_if_needed(0, false, false, pause_on_exit);
                    fast_exit(0);
                }
                Err(error) => {
                    error_println!("Processing failed: {:#}", error);
                    pause_before_exit_if_needed(1, false, false, pause_on_exit);
                    fast_exit(1);
                }
            }
        }
        None => Ok(()),
    }
}

fn run_cli() -> Result<Option<(PathBuf, PipelineConfig)>> {
    println!("{}", CLI_TEXT.app.main_title);
    println!("{}", CLI_TEXT.app.file_prompt);
    print!(
        "{}{} {}",
        cli_color(COLORS.prompt),
        CLI_TEXT.main.run_cli_input_prompt,
        cli_reset()
    );
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let input = input.trim();

    if input.is_empty() {
        return Ok(None);
    }
    let (input, epub_command) = split_trailing_epub_command(input);
    let input = input.as_str();

    if input.contains("--png-folder") {
        let folder_path_str = input.replace("--png-folder", "").trim().to_string();
        let folder_path = parse_quoted_path(&folder_path_str);
        return handle_png_folder(PathBuf::from(folder_path));
    }

    if input.contains("--pdf-to-png") {
        return handle_pdf_to_png(input);
    }

    if input.contains("--pdf-to-images") {
        return handle_pdf_to_images(input);
    }

    if input.contains("--images-to-images") {
        return handle_images_to_images(input);
    }

    let (files, page_range) = parse_file_paths_with_range(input);
    if files.is_empty() {
        return Ok(None);
    }

    let file_path = &files[0];
    validate_cli_input_path(file_path)?;

    if epub_command {
        let mut config = PipelineConfig::default();
        config.set_text_format("epub")?;
        config.set_image_format(CoverFormat::None);
        config.set_enable_layout_detection(true);
        if let Some(ref range) = page_range {
            validate_page_range(range)?;
            config.set_page_range(Some(PageRange::parse(range)?));
        }
        return Ok(Some((PathBuf::from(file_path), config)));
    }

    if PathBuf::from(file_path)
        .extension()
        .and_then(|s| s.to_str())
        == Some("pdf")
    {
        report_pdf_ocr_layer(file_path)?;
    }

    let (
        text_format,
        cover_format,
        final_enable_dithering,
        layout_detection_enabled,
        ocr_enabled,
        ocr_mode,
        original_image,
        no_cover_page,
        _no_binarization,
        invert_input,
        jbig2_mode,
        center_margins,
        crop_margins,
        force_crop,
        high_quality_output,
        interactive_halftone,
        djvu_quality,
        enable_reflow,
    ) = loop {
        print!(
            "\n{}{}{}\n",
            cli_color(COLORS.info),
            CLI_TEXT.interactive.processing_options_title,
            cli_reset()
        );
        println!(
            "{}{}{}",
            cli_color(COLORS.prompt),
            CLI_TEXT.interactive.format_prompt,
            cli_reset()
        );
        println!(
            "{}{}{}",
            cli_color(COLORS.prompt),
            CLI_TEXT.interactive.modifiers_prompt,
            cli_reset()
        );
        println!(
            "{}{}{}",
            cli_color(COLORS.highlight),
            CLI_TEXT.interactive.examples_prompt,
            cli_reset()
        );
        println!(
            "{}{}{}",
            cli_color(COLORS.info),
            CLI_TEXT.interactive.default_prompt,
            cli_reset()
        );
        print!(
            "{}{} {}",
            cli_color(COLORS.prompt),
            CLI_TEXT.main.run_cli_input_prompt,
            cli_reset()
        );
        io::stdout().flush()?;

        let mut format_input = String::new();
        io::stdin().read_line(&mut format_input)?;
        let format_input = format_input.trim();

        match parse_format_selection_with_options(format_input) {
            Ok((
                text_format,
                cover_format,
                enable_dithering,
                layout_detection_enabled,
                ocr_enabled,
                ocr_mode,
                original_image,
                no_cover_page,
                no_binarization,
                invert_input,
                jbig2_mode,
                center_margins,
                crop_margins,
                force_crop,
                high_quality_output,
                interactive_halftone,
                djvu_quality,
                enable_reflow,
            )) => {
                break (
                    text_format,
                    cover_format,
                    enable_dithering,
                    layout_detection_enabled,
                    ocr_enabled,
                    ocr_mode,
                    original_image,
                    no_cover_page,
                    no_binarization,
                    invert_input,
                    jbig2_mode,
                    center_margins,
                    crop_margins,
                    force_crop,
                    high_quality_output,
                    interactive_halftone,
                    djvu_quality,
                    enable_reflow,
                );
            }
            Err(e) => {
                println!("{}", fmt1(&CLI_TEXT.main.processing_options_retry, e));
                continue;
            }
        }
    };

    let binarization_method = {
        println!(
            "\n{}{}{}",
            cli_color(COLORS.info),
            CLI_TEXT.interactive.binarization_title,
            cli_reset()
        );
        if !layout_detection_enabled {
            println!(
                "{}{}{}",
                cli_color(COLORS.highlight),
                CLI_TEXT.interactive.binarization_no_layout_note,
                cli_reset()
            );
        }
        println!(
            "{}",
            CLI_TEXT.main.binarization_choices_template.replacen(
                "{}",
                &CLI_TEXT.interactive.binarization_methods[0],
                1
            )
        );
        println!(
            "{}  g = Grayscale/MRC — keeps text antialiasing (JBIG2 mask over JP2 gray; images JP2){}",
            cli_color(COLORS.highlight),
            cli_reset()
        );
        print!(
            "{}{} {} ",
            cli_color(COLORS.prompt),
            CLI_TEXT.interactive.binarization_prompt,
            cli_reset()
        );
        io::stdout().flush()?;

        let mut binarization_input = String::new();
        io::stdin().read_line(&mut binarization_input)?;
        parse_binarization_method(binarization_input.trim())?
    };

    let (effective_center_margins, effective_crop_margins, effective_force_crop) =
        effective_margin_choices(center_margins, crop_margins, force_crop);

    let effective_layout_detection = layout_detection_enabled;
    if (effective_center_margins || effective_crop_margins) && !layout_detection_enabled {
        println!("{}", CLI_TEXT.main.margin_without_layout_note);
        if effective_crop_margins && !effective_force_crop {
            println!("{}", CLI_TEXT.main.footnote_override_note);
        }
    }

    let effective_enable_dithering = final_enable_dithering;

    let mut config = PipelineConfig::default();

    if let Err(e) = config.set_text_format(&text_format) {
        error_println!("{}", fmt1(&CLI_TEXT.main.config_set_text_format_failed, e));
    }
    if let Some(quality) = djvu_quality {
        if let Err(e) = config.set_djvu_iw44_quality(quality) {
            error_println!("{}", fmt1(&CLI_TEXT.main.config_set_djvu_quality_failed, e));
        }
    }
    config.set_high_quality_output(high_quality_output);
    config.set_image_format(cover_format);
    if interactive_halftone {
        config.set_image_region_dither_mode(ImageRegionDitherMode::Halftone);
    } else if effective_enable_dithering {
        config.set_dither_images(true);
    } else {
        config.set_dither_images(false);
    }
    config.set_enable_layout_detection(effective_layout_detection);
    config.set_enable_reflow(enable_reflow);
    config.set_enable_ocr(ocr_enabled);
    if ocr_enabled {
        match ocr_mode {
            OcrMode::Fast => config.set_slow_ocr(false),
            OcrMode::Best => config.set_slow_ocr(true),
        }
    }
    config.set_no_cover_page(no_cover_page);
    config.set_invert_input(invert_input);
    config.set_jbig2_mode(jbig2_mode);
    config.set_keep_original_images(original_image);

    let margin_settings = if effective_center_margins {
        lege::margin::MarginSettings::StandardizeAndCenter
    } else if effective_crop_margins {
        lege::margin::MarginSettings::CropAndResize
    } else {
        lege::margin::MarginSettings::None
    };
    config.set_margin_settings(margin_settings);
    config.set_crop_footnotes(effective_force_crop);
    if effective_crop_margins {
        config.set_crop_free_aspect(true);
    }

    let target_summary = prompt_target_device(&mut config)?;

    println!(
        "\n{}{}{}",
        cli_color(COLORS.info),
        CLI_TEXT.interactive.selected_options_title,
        cli_reset()
    );
    let text_format_display = if config.text_format() == "jbig2" {
        format!("jbig2 ({})", config.jbig2_mode().as_str())
    } else {
        config.text_format().to_string()
    };
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_text_encoding,
        cli_reset(),
        text_format_display
    );
    println!(
        "{}{}:{} {:?}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_image_format,
        cli_reset(),
        config.image_format()
    );
    println!(
        "{}{}:{} {:?}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_dithering,
        cli_reset(),
        config.image_region_dither_mode()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_original_quality,
        cli_reset(),
        config.keep_original_images()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_high_quality_output,
        cli_reset(),
        config.high_quality_output()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_target_output,
        cli_reset(),
        target_summary
    );

    let original_layout_detection = config.enable_layout_detection();
    if config.invert_input() && original_layout_detection {
        println!(
            "{}{}:{} {} (disabled - inverted documents not supported)",
            cli_color(COLORS.info),
            CLI_TEXT.main.selected_options_layout_detection,
            cli_reset(),
            original_layout_detection
        );
        println!(
            "{}{}:{} {}",
            cli_color(COLORS.highlight),
            CLI_TEXT.main.selected_options_note,
            cli_reset(),
            CLI_TEXT.interactive.messages.layout_disabled_inverted
        );
        println!(
            "{}{}:{} {}",
            cli_color(COLORS.highlight),
            CLI_TEXT.main.selected_options_reason,
            cli_reset(),
            CLI_TEXT.interactive.messages.layout_disabled_reason
        );
        config.set_enable_layout_detection(false);
    } else {
        println!(
            "{}{}:{} {}",
            cli_color(COLORS.info),
            CLI_TEXT.main.selected_options_layout_detection,
            cli_reset(),
            config.enable_layout_detection()
        );
    }

    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_ocr_enabled,
        cli_reset(),
        config.enable_ocr()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_ocr_mode,
        cli_reset(),
        if config.slow_ocr_enabled() {
            OcrMode::Best.as_str()
        } else {
            OcrMode::Fast.as_str()
        }
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_no_cover_page,
        cli_reset(),
        config.no_cover_page()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_invert_input,
        cli_reset(),
        config.invert_input()
    );
    println!(
        "{}{}:{} {:?}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_margin_processing,
        cli_reset(),
        config.margin_settings()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_force_crop,
        cli_reset(),
        config.crop_footnotes()
    );
    println!(
        "{}{}:{} {}",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_max_retries,
        cli_reset(),
        config.max_retries()
    );
    println!(
        "{}{}:{} {}ms",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_retry_delay,
        cli_reset(),
        config.retry_delay_ms()
    );
    println!(
        "{}{}{}\n",
        cli_color(COLORS.info),
        CLI_TEXT.main.selected_options_footer,
        cli_reset()
    );

    if binarization_method == "grayscale" {
        config.set_page_mode(lege::pipeline::PageMode::Grayscale);
        config.set_keep_original_images(true);
    } else if binarization_method == "fast" {
        config.set_binarization(lege::color::BinarizationConfig {
            fast: true,
            ..Default::default()
        });
    }

    if let Some(range) = page_range {
        let page_range = PageRange::parse(&range)?;
        config.set_page_range(Some(page_range));
    }

    Ok(Some((PathBuf::from(file_path), config)))
}

fn report_pdf_ocr_layer(file_path: &str) -> Result<()> {
    let has_ocr = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(lege::runtime_stats::MAX_BLOCKING_THREADS)
        .enable_all()
        .build()?
        .block_on(check_pdf_ocr_layer(&PathBuf::from(file_path)));

    match has_ocr {
        Ok(true) => {
            println!(
                "\n{}{}{}",
                cli_color(COLORS.info),
                CLI_TEXT.interactive.messages.ocr_detected,
                cli_reset()
            );
            println!("{}", CLI_TEXT.interactive.messages.ocr_detected_msg);
            println!("{}\n", CLI_TEXT.interactive.messages.ocr_detected_tip);
        }
        Ok(false) => {
            println!(
                "\n{}{}{}",
                cli_color(COLORS.highlight),
                CLI_TEXT.interactive.messages.no_ocr_detected,
                cli_reset()
            );
            println!("{}\n", CLI_TEXT.interactive.messages.no_ocr_detected_msg);
        }
        Err(e) => {
            eprintln!(
                "{}{}{}",
                cli_color(COLORS.highlight),
                fmt1(&CLI_TEXT.main.ocr_check_warning, e),
                cli_reset()
            );
        }
    }
    Ok(())
}

fn effective_margin_choices(
    center_margins: bool,
    crop_margins: bool,
    force_crop: bool,
) -> (bool, bool, bool) {
    if force_crop {
        if crop_margins || center_margins {
            println!("{}", CLI_TEXT.main.precedence_force_crop_note);
        }
        return (false, true, true);
    }
    if crop_margins {
        if center_margins {
            println!("{}", CLI_TEXT.main.precedence_crop_over_center_note);
        }
        return (false, true, false);
    }
    (center_margins, false, false)
}

enum SimpleInput {
    Pdf(PathBuf),
    ImageFolder { source: PathBuf, display: PathBuf },
    Zip(PathBuf),
}

impl SimpleInput {
    fn display_path(&self) -> &Path {
        match self {
            SimpleInput::Pdf(path) => path,
            SimpleInput::ImageFolder { display, .. } => display,
            SimpleInput::Zip(path) => path,
        }
    }
}

fn process_input_job(
    input: SimpleInput,
    output_path: PathBuf,
    pipeline_config: PipelineConfig,
) -> Result<()> {
    match input {
        SimpleInput::Pdf(path) => process_single_file(path, output_path, pipeline_config),
        SimpleInput::ImageFolder { source, .. } => {
            run_png_mode_with_config(source, Some(output_path), pipeline_config, None)
        }
        SimpleInput::Zip(path) => {
            run_zip_mode_with_config(path, Some(output_path), pipeline_config, None)
        }
    }
}

fn process_input_job_json(
    input: SimpleInput,
    output_path: PathBuf,
    pipeline_config: PipelineConfig,
) -> Result<()> {
    use lege::progress;

    let input_path = input.display_path().to_path_buf();
    let original_size = fs::metadata(&input_path).map(|m| m.len()).unwrap_or(0);
    let mut log_options = history_log::from_pipeline_config(&pipeline_config);
    log_options.input_path = Some(input_path.clone());
    log_options.output_path = Some(output_path.clone());
    if let Err(err) = history_log::add_started_log_entry(
        input_path.clone(),
        output_path.clone(),
        original_size,
        &log_options,
    ) {
        eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
    }

    let manager = progress::get_progress_manager();
    let receiver = manager.subscribe();

    let terminal = match input {
        SimpleInput::Pdf(path) => {
            let task_id = progress::spawn_file_processing_task(
                path,
                output_path.clone(),
                pipeline_config.clone(),
            );
            worker_json::run_json_worker_with_terminal_hook(&receiver, task_id, |update| {
                record_json_worker_terminal_event(
                    update,
                    &input_path,
                    &output_path,
                    original_size,
                    &log_options,
                );
            })
        }
        SimpleInput::ImageFolder { source, .. } => {
            let tracker = manager.create_tracker();
            let task_id = tracker.task_id();
            let tracker_for_thread = tracker.clone();
            let worker_output_path = output_path.clone();
            let worker_pipeline_config = pipeline_config.clone();
            std::thread::spawn(move || {
                match run_png_mode_with_config(
                    source,
                    Some(worker_output_path),
                    worker_pipeline_config,
                    Some(tracker_for_thread.clone()),
                ) {
                    Ok(()) => tracker_for_thread.finish("Image folder processing completed"),
                    Err(e) => tracker_for_thread.finish_with_error(e),
                }
            });
            worker_json::run_json_worker_with_terminal_hook(&receiver, task_id, |update| {
                record_json_worker_terminal_event(
                    update,
                    &input_path,
                    &output_path,
                    original_size,
                    &log_options,
                );
            })
        }
        SimpleInput::Zip(path) => {
            let tracker = manager.create_tracker();
            let task_id = tracker.task_id();
            let tracker_for_thread = tracker.clone();
            let worker_output_path = output_path.clone();
            let worker_pipeline_config = pipeline_config.clone();
            std::thread::spawn(move || {
                match run_zip_mode_with_config(
                    path,
                    Some(worker_output_path),
                    worker_pipeline_config,
                    Some(tracker_for_thread.clone()),
                ) {
                    Ok(()) => tracker_for_thread.finish("ZIP image processing completed"),
                    Err(e) => tracker_for_thread.finish_with_error(e),
                }
            });
            worker_json::run_json_worker_with_terminal_hook(&receiver, task_id, |update| {
                record_json_worker_terminal_event(
                    update,
                    &input_path,
                    &output_path,
                    original_size,
                    &log_options,
                );
            })
        }
    };

    match terminal {
        Some(progress::ProgressUpdate::Completed { .. })
        | Some(progress::ProgressUpdate::Error { .. }) => {}
        _ => {
            let error = "Processing task disconnected before completion";
            if let Err(err) = history_log::add_failed_log_entry(
                input_path,
                output_path,
                original_size,
                error,
                &log_options,
            ) {
                eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
            }
            return Err(anyhow!(error));
        }
    }

    Ok(())
}

fn record_json_worker_terminal_event(
    update: &progress::ProgressUpdate,
    input_path: &Path,
    output_path: &Path,
    original_size: u64,
    log_options: &LogProcessingOptions,
) {
    match update {
        progress::ProgressUpdate::Completed { .. } => {
            let compressed_size = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
            let processing_result = LogProcessingResult::new(
                input_path.to_path_buf(),
                output_path.to_path_buf(),
                original_size,
                compressed_size,
                log_options.page_range.is_some(),
            );
            if let Err(err) = history_log::add_log_entry(&processing_result, log_options) {
                eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
            }
        }
        progress::ProgressUpdate::Error { error, .. } => {
            if let Err(err) = history_log::add_failed_log_entry(
                input_path.to_path_buf(),
                output_path.to_path_buf(),
                original_size,
                error,
                log_options,
            ) {
                eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
            }
        }
        progress::ProgressUpdate::Status { .. } => {}
    }
}

fn prepare_simple_input(path: &str) -> Result<SimpleInput> {
    let path_buf = PathBuf::from(path);
    if !path_buf.exists() {
        bail!("Input not found: {}", path);
    }

    if path_buf.is_dir() {
        return Ok(SimpleInput::ImageFolder {
            source: path_buf.clone(),
            display: path_buf,
        });
    }

    if !path_buf.is_file() {
        bail!("Path is neither a file nor a directory: {}", path);
    }

    let ext = path_buf
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "pdf" => {
            validate_pdf_file(path)?;
            Ok(SimpleInput::Pdf(path_buf))
        }
        "zip" => Ok(SimpleInput::Zip(path_buf)),
        _ => bail!("Input must be a PDF, ZIP, or image folder: {}", path),
    }
}

fn validate_cli_input_path(path: &str) -> Result<()> {
    let path_buf = PathBuf::from(path);
    if !path_buf.exists() {
        bail!("Input not found: {}", path);
    }
    if path_buf.is_dir() {
        return Ok(());
    }
    let ext = path_buf
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "pdf" => validate_pdf_file(path),
        "zip" => Ok(()),
        _ => bail!("Input must be a PDF, ZIP, or image folder: {}", path),
    }
}

fn parse_format_selection_with_options(
    input: &str,
) -> Result<(
    String,
    CoverFormat,
    bool,
    bool,
    bool,
    OcrMode,
    bool,
    bool,
    bool,
    bool,
    Jbig2Mode,
    bool,
    bool,
    bool,
    bool,
    bool,
    Option<u8>,
    bool,
)> {
    if input.is_empty() {
        return Ok((
            "jbig2".to_string(),
            CoverFormat::Jpeg,
            false,
            true,
            false,
            OcrMode::Fast,
            true,
            false,
            false,
            false,
            Jbig2Mode::Generic,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
        ));
    }

    let parts: Vec<&str> = input.split_whitespace().collect();
    let main_part = parts[0];

    let has_high_flag = parts
        .iter()
        .any(|&p| p == "--high" || p == "--high-quality");
    let has_unify_flag = parts.iter().any(|&p| p == "--unify");
    let has_halftone_flag = parts.iter().any(|&p| p == "--halftone");

    let (format_num, c_count, has_s_flag, has_u_flag, has_g_flag) = parse_main_format(main_part)?;

    if has_halftone_flag && !matches!(format_num, 2 | 4) {
        return Err(anyhow!(
            "--halftone is only valid with format 2 (JBIG2) or 4 (truetyping), not format {}.",
            format_num
        ));
    }

    let text_format = match format_num {
        1 => "ccitt4".to_string(),
        2 => "jbig2".to_string(),
        3 => "djvu".to_string(),
        4 => "truetyping".to_string(),
        _ => {
            return Err(anyhow!(
                "Invalid text encoding format. Only 1 (CCITT4), 2 (JBIG2), 3 (DJVU), or 4 (truetyping) are supported."
            ));
        }
    };

    let cover_format = if text_format == "djvu" {
        CoverFormat::None
    } else if parts.len() > 1 {
        match parts[1] {
            "jpeg" => CoverFormat::Jpeg,
            "none" => CoverFormat::None,
            _ => CoverFormat::Jpeg,
        }
    } else {
        CoverFormat::Jpeg
    };

    let enable_dithering = c_count > 0;

    let mut options_parts = Vec::new();

    let first_part_options: String = main_part.chars().filter(|c| !c.is_ascii_digit()).collect();
    if !first_part_options.is_empty() {
        for ch in first_part_options.chars() {
            options_parts.push(ch.to_string());
        }
    }

    let options_start_index = if parts.len() > 1 && matches!(parts[1], "jpeg" | "none") {
        2
    } else {
        1
    };

    let remaining_parts: Vec<&str> = parts
        .iter()
        .skip(options_start_index)
        .copied()
        .filter(|&p| !matches!(p, "--high" | "--high-quality" | "--unify" | "--halftone"))
        .collect();
    options_parts.extend(remaining_parts.iter().map(|s| s.to_string()));

    let options_str = options_parts.join(" ");
    let (
        layout_detection,
        ocr_enabled,
        ocr_mode,
        mut original_image,
        no_cover_page,
        no_binarization,
        invert_input,
        center_margins,
        crop_margins,
        force_crop,
        enable_reflow,
    ) = parse_options(&options_str)?;

    if enable_dithering || has_halftone_flag {
        original_image = false;
    }

    let final_enable_dithering = enable_dithering;

    let jbig2_mode = if format_num == 2 {
        // 'g' is a deliberate no-op alias (generic is the default), kept for option strings in circulation.
        if has_g_flag {
            let _ = layout_detection;
            Jbig2Mode::Generic
        } else if has_u_flag || has_unify_flag {
            Jbig2Mode::SymUnify
        } else if has_s_flag {
            Jbig2Mode::Symbol
        } else {
            Jbig2Mode::Generic
        }
    } else {
        Jbig2Mode::Generic
    };

    let djvu_quality = if format_num == 3 {
        if has_high_flag { Some(100) } else { Some(75) }
    } else {
        None
    };

    Ok((
        text_format,
        cover_format,
        final_enable_dithering,
        layout_detection,
        ocr_enabled,
        ocr_mode,
        original_image,
        no_cover_page,
        no_binarization,
        invert_input,
        jbig2_mode,
        center_margins,
        crop_margins,
        force_crop,
        has_high_flag,
        has_halftone_flag,
        djvu_quality,
        enable_reflow,
    ))
}

fn parse_main_format(input: &str) -> Result<(u32, usize, bool, bool, bool)> {
    let c_count = input.chars().filter(|&c| c == 'c').count();
    let has_s_flag = input.contains('s');
    let has_u_flag = input.contains('u');
    let has_g_flag = input.contains('g');

    let numeric_part: String = input.chars().filter(|c| c.is_ascii_digit()).collect();
    if numeric_part.is_empty() {
        return Err(anyhow!("No format number found"));
    }

    let format_num: u32 = numeric_part.parse()?;
    if format_num < 1 || format_num > 4 {
        return Err(anyhow!(
            "Format number must be 1 (CCITT4), 2 (JBIG2), 3 (DJVU) or 4 (truetyping)"
        ));
    }

    if (has_s_flag || has_u_flag || has_g_flag) && format_num != 2 {
        return Err(anyhow!(
            "JBIG2 mode flags ('s' for symbol, 'u' for sym-unify, 'g' for generic) are only available with JBIG2 format (2)"
        ));
    }
    if has_g_flag && (has_s_flag || has_u_flag) {
        return Err(anyhow!(
            "'g' (generic) contradicts 's'/'u' (symbol modes); pick one"
        ));
    }

    Ok((format_num, c_count, has_s_flag, has_u_flag, has_g_flag))
}

fn parse_options(
    input: &str,
) -> Result<(
    bool,
    bool,
    OcrMode,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
)> {
    let options: Vec<&str> = input.split_whitespace().collect();

    let layout_detection = !options.contains(&"a");
    let mut ocr_enabled = false;
    let mut ocr_mode = OcrMode::Fast;
    for option in &options {
        match option.to_ascii_lowercase().as_str() {
            "o1" => {
                ocr_enabled = true;
                ocr_mode = OcrMode::Fast;
            }
            "o2" => {
                ocr_enabled = true;
                ocr_mode = OcrMode::Best;
            }
            other if other.starts_with('o') && other.len() > 1 => {
                bail!(
                    "Invalid OCR option '{}'. Use o1 for fast OCR or o2 for best OCR",
                    option
                );
            }
            _ => {}
        }
    }
    let original_image = !options.contains(&"c");
    let no_cover_page = options.contains(&"d");
    let no_binarization = options.contains(&"i");
    let invert_input = options.contains(&"g");
    let center_margins = options.contains(&"m");
    let crop_margins = options.contains(&"w");
    let force_crop = options.contains(&"f");
    let raster_reflow = options.contains(&"r");
    validate_page_geometry_options(center_margins, crop_margins, force_crop, raster_reflow)?;
    if raster_reflow && !layout_detection {
        bail!("Raster reflow ('r') requires layout detection. Remove the 'a' flag to use 'r'.");
    }

    Ok((
        layout_detection,
        ocr_enabled,
        ocr_mode,
        original_image,
        no_cover_page,
        no_binarization,
        invert_input,
        center_margins,
        crop_margins,
        force_crop,
        raster_reflow,
    ))
}

#[cfg(test)]
mod cli_parser_tests {
    use super::*;

    #[test]
    fn interactive_format_4_selects_truetyping_and_accepts_halftone() {
        let parsed = parse_format_selection_with_options("4 --halftone")
            .expect("truetyping should accept JBIG2 halftone image regions");
        assert_eq!(parsed.0, "truetyping");
        assert!(parsed.15, "halftone selection should be retained");
    }

    #[test]
    fn usage_mentions_heavy_sauvola_flag() {
        assert!(
            CLI_TEXT
                .main
                .usage_block
                .contains("--binarization <best|fast>"),
            "main help should name the binarizer choice"
        );
        assert!(
            CLI_TEXT.main.debug_help_block.contains("--image-debug"),
            "debug help should name --image-debug"
        );
    }

    #[test]
    fn inference_flags_are_consumed_without_changing_layout_or_best() {
        for flag in ["--cpu", "--strict-gpu"] {
            let (rest, options) =
                extract_cli_options(vec!["lege".into(), flag.into(), "scan.pdf".into()]).unwrap();
            assert_eq!(rest, ["lege", "scan.pdf"]);
            assert!(!options.no_layout);
            assert!(options.binarization.is_none());
        }
    }

    #[test]
    fn heavy_flag_selects_onnx_sauvola() {
        let (rest, opts) =
            extract_cli_options(vec!["lege".into(), "scan.jpg".into(), "--heavy".into()])
                .expect("parse --heavy");
        assert_eq!(rest, vec!["lege", "scan.jpg"]);
        assert_eq!(opts.binarization.as_deref(), Some("model"));
        assert!(cli_binarization_config(&opts).is_some());
    }

    #[test]
    fn text_weight_is_optional_and_preserves_the_requested_method() {
        for weight in ["0", "50", "100"] {
            for method in [None, Some("best"), Some("fast")] {
                let mut args = vec![
                    "lege".into(),
                    "--text-weight".to_string(),
                    weight.to_string(),
                ];
                if let Some(name) = method {
                    args.extend(["--binarization".to_string(), name.to_string()]);
                }
                let (rest, opts) = extract_cli_options(args).unwrap();
                assert_eq!(rest, ["lege"]);
                let cfg = cli_binarization_config(&opts).unwrap();
                assert_eq!(cfg.fast, method == Some("fast"));
                assert_eq!(cfg.text_weight, Some(weight.parse().unwrap()));
                let folder = build_png_folder_pipeline_config(&opts).unwrap();
                assert_eq!(folder.binarization().text_weight, cfg.text_weight);
                assert_eq!(folder.binarization().fast, cfg.fast);
            }
        }
        for invalid in ["-1", "101", "256", "0.5", "bad", ""] {
            assert!(
                extract_cli_options(vec!["lege".into(), "--text-weight".into(), invalid.into()])
                    .is_err()
            );
        }
        assert!(extract_cli_options(vec!["lege".into(), "--text-weight".into()]).is_err());
        let (_, opts) =
            extract_cli_options(vec!["lege".into(), "--binarization".into(), "best".into()])
                .unwrap();
        assert_eq!(cli_binarization_config(&opts).unwrap().text_weight, None);
    }

    #[test]
    fn retired_binarization_flags_still_parse_as_bilevel() {
        for flags in [
            vec!["--binarization", "best"],
            vec!["--binarization", "threshold"],
            vec!["--threshold", "150"],
            vec!["--sauvola-k", "0.3"],
            vec!["--binarization", "model"],
        ] {
            let mut args = vec!["lege".to_string(), "book.pdf".to_string()];
            args.extend(flags.iter().map(|s| s.to_string()));
            let (rest, opts) = extract_cli_options(args).expect("retired flags parse");
            assert_eq!(
                rest,
                vec!["lege", "book.pdf"],
                "{flags:?} consumes its value"
            );
            assert_eq!(opts.binarization.as_deref(), Some("model"), "{flags:?}");
        }
        assert!(
            extract_cli_options(vec![
                "lege".into(),
                "book.pdf".into(),
                "--binarization".into(),
                "nonsense".into()
            ])
            .is_err()
        );
        for name in ["fast", "adaptive"] {
            let (_, opts) = extract_cli_options(vec![
                "lege".into(),
                "book.pdf".into(),
                "--binarization".into(),
                name.into(),
            ])
            .expect("fast parses");
            assert_eq!(opts.binarization.as_deref(), Some("fast"));
            assert!(cli_binarization_config(&opts).is_some_and(|config| config.fast));
        }
    }

    #[test]
    fn image_debug_flag_accepts_optional_height() {
        let (_, opts) = extract_cli_options(vec![
            "lege".into(),
            "scan.jpg".into(),
            "--image-debug".into(),
        ])
        .expect("parse --image-debug");
        assert_eq!(opts.image_debug, Some(None));
        let (_, opts) = extract_cli_options(vec![
            "lege".into(),
            "scan.jpg".into(),
            "--image-debug".into(),
            "1600".into(),
            "--heavy-sauvola".into(),
        ])
        .expect("parse --image-debug 1600");
        assert_eq!(opts.image_debug, Some(Some(1600)));
        assert_eq!(opts.binarization.as_deref(), Some("model"));
        assert!(is_raster_image_path(Path::new("scan.JPEG")));
        assert!(!is_raster_image_path(Path::new("book.pdf")));
    }

    #[test]
    fn page_plus_height_is_not_read_as_width_height() {
        assert!(
            !two_numbers_are_target_dimensions("195", "2000"),
            "195 2000 is page 195 at height 2000"
        );
        assert!(
            two_numbers_are_target_dimensions("1920", "1440"),
            "1920 1440 remains HEIGHT WIDTH"
        );
        assert_eq!(canonicalize_page_range_token("5"), "5-5");
        assert_eq!(canonicalize_page_range_token("1-10"), "1-10");
    }

    #[test]
    fn lone_integer_target_height_warns_with_page_form() {
        let warning = lone_integer_target_warning("510").expect("warn on bare 510");
        assert!(
            warning.contains("510px target height") && warning.contains("510-510"),
            "unexpected warning: {warning}"
        );
        assert!(lone_integer_target_warning("1-10").is_none());
        assert!(lone_integer_target_warning("800x600").is_none());
        assert!(lone_integer_target_warning("preset").is_none());
        assert!(lone_integer_target_warning("0").is_none());
    }

    #[test]
    fn trailing_epub_command_is_removed_from_positionals() {
        let mut positional = vec![
            "book.pdf".to_string(),
            "1-10".to_string(),
            "epub".to_string(),
        ];

        assert!(pop_trailing_epub_command(&mut positional));
        assert_eq!(positional, vec!["book.pdf".to_string(), "1-10".to_string()]);
    }

    #[test]
    fn initial_epub_command_strips_only_final_token() {
        let (input, is_epub) = split_trailing_epub_command("\"book path.pdf\" 1-10 epub");

        assert!(is_epub);
        assert_eq!(input, "\"book path.pdf\" 1-10");
    }

    #[test]
    fn page_geometry_options_are_mutually_exclusive() {
        let modes = [
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
            (false, false, false, true),
        ];
        for left in 0..modes.len() {
            for right in (left + 1)..modes.len() {
                let selected = (
                    modes[left].0 || modes[right].0,
                    modes[left].1 || modes[right].1,
                    modes[left].2 || modes[right].2,
                    modes[left].3 || modes[right].3,
                );
                let err =
                    validate_page_geometry_options(selected.0, selected.1, selected.2, selected.3)
                        .expect_err("two page geometry modes must conflict");
                assert!(
                    err.to_string().contains("mutually exclusive"),
                    "unexpected error: {err}"
                );
            }
        }
        for mode in modes {
            validate_page_geometry_options(mode.0, mode.1, mode.2, mode.3)
                .expect("each page geometry mode is valid by itself");
        }
    }

    #[cfg(feature = "layout-detection")]
    #[test]
    fn reflow_option_accepts_layout_and_rejects_effectively_disabled_layout() {
        let mut config = PipelineConfig::new().expect("pipeline config");
        apply_reflow_option(&mut config, true).expect("layout-backed reflow");
        assert!(config.enable_reflow());

        let mut no_layout = PipelineConfig::new().expect("pipeline config");
        no_layout.set_enable_layout_detection(false);
        assert!(apply_reflow_option(&mut no_layout, true).is_err());

        let mut inverted = PipelineConfig::new().expect("pipeline config");
        inverted.set_invert_input(true);
        assert!(apply_reflow_option(&mut inverted, true).is_err());
    }

    #[cfg(not(feature = "layout-detection"))]
    #[test]
    fn layout_free_edition_reports_the_worker_mismatch_for_reflow() {
        let mut config = PipelineConfig::new().expect("pipeline config");
        let error = apply_reflow_option(&mut config, true)
            .expect_err("layout-free builds cannot run reflow");
        assert!(error.to_string().contains("layout-free Lege edition"));
    }

    #[test]
    fn cli_crop_margins_implies_free_aspect_crop() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--crop-margins".to_string(),
            "book.pdf".to_string(),
        ])
        .expect("crop args should parse");

        assert!(opts.crop_margins);
        assert!(opts.crop_free_aspect);
    }

    #[test]
    fn cli_debug_runtime_stats_is_consumed() {
        let (remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--debug-runtime-stats".to_string(),
            "book.pdf".to_string(),
        ])
        .expect("runtime stats flag should parse");

        assert!(opts.debug_runtime_stats);
        assert_eq!(remaining, vec!["lege".to_string(), "book.pdf".to_string()]);
    }

    #[test]
    fn explicit_target_resolution_is_consumed_without_becoming_positional() {
        let (remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--target-height".to_string(),
            "4800".to_string(),
            "book.pdf".to_string(),
        ])
        .expect("target height should parse");

        assert_eq!(opts.target_height, Some(4800));
        assert_eq!(remaining, vec!["lege".to_string(), "book.pdf".to_string()]);
    }

    #[test]
    fn cli_force_crop_implies_free_aspect_crop() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--force-crop".to_string(),
            "book.pdf".to_string(),
        ])
        .expect("force crop args should parse");

        assert!(opts.force_crop);
        assert!(opts.crop_free_aspect);
    }

    #[test]
    fn cli_music_sheet_preset_defaults() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--music-sheet".to_string(),
            "songbook.pdf".to_string(),
        ])
        .expect("music-sheet args should parse");

        assert!(opts.music_sheet);
        assert_eq!(
            opts.binarization.as_deref(),
            Some("model"),
            "preset defaults to bilevel text"
        );
        assert!(!opts.grayscale, "preset no longer forces grayscale");
        assert!(
            !opts.mrc_adaptive_mask,
            "preset no longer enables the grayscale adaptive mask"
        );
        assert!(opts.no_layout, "preset disables layout detection");
        assert_eq!(opts.ocr, Some(false), "preset disables OCR");
        assert!(
            opts.mrc_ink_threshold.is_none(),
            "preset no longer tunes the MRC ink threshold"
        );
    }

    #[test]
    fn truetyping_renders_in_grayscale_unless_a_bilevel_mode_is_named() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "book.pdf".to_string(),
            "--truetyping".to_string(),
        ])
        .expect("truetyping args should parse");
        assert!(opts.grayscale, "truetyping renders the ink mask MRC-clean");

        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "book.pdf".to_string(),
            "--truetyping".to_string(),
            "--binarization".to_string(),
            "adaptive".to_string(),
        ])
        .expect("truetyping args should parse");
        assert!(
            !opts.grayscale,
            "a named binarization mode is the user's own choice"
        );

        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "book.pdf".to_string(),
            "--text-format".to_string(),
            "jbig2".to_string(),
        ])
        .expect("jbig2 args should parse");
        assert!(!opts.grayscale, "only truetyping asks for grayscale");
    }

    fn preserve_args(extra: &[&str]) -> Result<CliOptions> {
        let mut args = vec!["lege".to_string(), "book.pdf".to_string()];
        args.push("--preserve".to_string());
        args.extend(extra.iter().map(|s| s.to_string()));
        extract_cli_options(args).map(|(_, opts)| opts)
    }

    #[test]
    fn preserve_parses_without_enabling_grayscale() {
        let opts = preserve_args(&[]).expect("--preserve should parse");
        assert!(opts.preserve);
        assert!(!opts.grayscale);

        let opts = preserve_args(&["--text-format", "truetyping"])
            .expect("--preserve with truetyping should parse");
        assert!(opts.preserve);
        assert!(!opts.grayscale, "preserve never auto-enables grayscale");
        let opts = preserve_args(&["--text-format", "jbig2"]).expect("jbig2 is allowed");
        assert_eq!(opts.text_format.as_deref(), Some("jbig2"));
    }

    #[test]
    fn preserve_rejects_conflicting_flags() {
        for flags in [
            vec!["--grayscale"],
            vec!["--dither"],
            vec!["--halftone"],
            vec!["--gray-jp2"],
            vec!["--text-format", "jpeg"],
            vec!["--text-format", "ccitt4"],
            vec!["--text-format", "epub"],
            vec!["--image-only"],
        ] {
            let Err(err) = preserve_args(&flags) else {
                panic!("{flags:?} must be rejected");
            };
            assert!(err.to_string().contains("--preserve"), "{flags:?}: {err}");
        }
    }

    #[test]
    fn cli_music_sheet_drops_incompatible_flags() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--music-sheet".to_string(),
            "--reflow".to_string(),
            "--invert".to_string(),
            "--crop-margins".to_string(),
            "--dither".to_string(),
            "songbook.pdf".to_string(),
        ])
        .expect("music-sheet args should parse");

        assert!(!opts.reflow);
        assert!(!opts.invert);
        assert!(!opts.crop_margins);
        assert!(!opts.crop_free_aspect);
        assert!(!opts.dither);
        assert!(!opts.grayscale);
        assert_eq!(opts.binarization.as_deref(), Some("model"));
        assert!(opts.no_layout);
    }

    #[test]
    fn cli_music_sheet_explicit_flags_win() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--music-sheet".to_string(),
            "--binarization".to_string(),
            "adaptive".to_string(),
            "--ocr".to_string(),
            "--mrc-ink-threshold".to_string(),
            "170".to_string(),
            "songbook.pdf".to_string(),
        ])
        .expect("music-sheet args should parse");

        assert!(
            !opts.grayscale,
            "explicit --binarization keeps bilevel mode"
        );
        assert!(
            !opts.mrc_adaptive_mask,
            "adaptive mask only applies to the grayscale preset path"
        );
        assert_eq!(opts.binarization.as_deref(), Some("fast"));
        assert_eq!(opts.ocr, Some(true), "explicit --ocr wins over preset");
        assert_eq!(opts.mrc_ink_threshold, Some(170));
        assert!(opts.no_layout, "layout stays off regardless");
    }

    #[test]
    fn cli_music_sheet_binarization_mode_wins() {
        let (_remaining, opts) = extract_cli_options(vec![
            "lege".to_string(),
            "--music-sheet".to_string(),
            "--binarization".to_string(),
            "heavy".to_string(),
            "songbook.pdf".to_string(),
        ])
        .expect("music-sheet args should parse");

        assert_eq!(
            opts.binarization.as_deref(),
            Some("model"),
            "explicit --binarization keeps bilevel text"
        );
        assert!(!opts.grayscale, "bilevel text does not enable grayscale");
        assert!(opts.no_layout);
    }
}

fn parse_binarization_method(input: &str) -> Result<String> {
    let choice = input.split_whitespace().next().unwrap_or("").to_lowercase();
    match choice.as_str() {
        "" | "1" | "2" | "3" | "b" | "best" | "model" | "heavy" | "fixed" | "threshold" | "thr"
        | "sauvola_ai" | "onnx" => Ok("model".to_string()),
        "f" | "fast" | "adaptive" | "sauvola" | "otsu" => Ok("fast".to_string()),
        "g" | "grayscale" | "gray" | "4" => Ok("grayscale".to_string()),
        other => Err(anyhow!(
            "Invalid choice: {}. Press Enter for the best binarizer, f for fast, or g for Grayscale/MRC",
            other
        )),
    }
}

fn parse_file_paths_with_range(input: &str) -> (Vec<String>, Option<String>) {
    let parts: Vec<&str> = input.split_whitespace().collect();
    if parts.is_empty() {
        return (Vec::new(), None);
    }

    let mut page_range = None;
    let mut file_parts = parts.clone();

    if let Some(last_part) = parts.last()
        && last_part.chars().any(|c| c.is_ascii_digit())
        && (last_part.contains('-')
            || last_part.contains(',')
            || last_part.chars().all(|c| c.is_ascii_digit()))
        && validate_page_range(last_part).is_ok()
    {
        page_range = Some(last_part.to_string());
        file_parts.pop();
    }

    let file_input = file_parts.join(" ");
    let files = parse_file_paths(&file_input);

    (files, page_range)
}

fn parse_file_paths(input: &str) -> Vec<String> {
    let mut files = Vec::new();
    let mut current_file = String::new();
    let mut quote_char: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '"' | '\'' => match quote_char {
                None => quote_char = Some(ch),
                Some(active) if active == ch => quote_char = None,
                Some(_) => current_file.push(ch),
            },
            '\\' => match chars.peek().copied() {
                Some(' ' | '\t') => {
                    current_file.push(' ');
                    chars.next();
                }
                Some(next @ ('"' | '\'')) => {
                    current_file.push(next);
                    chars.next();
                }
                Some('\\') => {
                    current_file.push('\\');
                    chars.next();
                }
                Some(_) | None => current_file.push('\\'),
            },
            ' ' | '\t' => {
                if quote_char.is_some() {
                    current_file.push(ch);
                } else if !current_file.is_empty() {
                    files.push(current_file.trim().to_string());
                    current_file.clear();
                }
            }
            _ => {
                current_file.push(ch);
            }
        }
    }

    if !current_file.is_empty() {
        files.push(current_file.trim().to_string());
    }

    files
}

fn sanitize_path_arg(input: &str) -> String {
    parse_quoted_path(input.trim())
}

fn parse_quoted_path(input: &str) -> String {
    let trimmed = input.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"'))
        || (trimmed.starts_with('\'') && trimmed.ends_with('\''))
    {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

fn prompt_target_device(config: &mut PipelineConfig) -> Result<String> {
    use std::io::{self, Write};

    loop {
        let saved_preset = lege::resolution_preset::load().ok().flatten();
        println!(
            "\n{}{}{}",
            cli_color(COLORS.info),
            CLI_TEXT.interactive.target_device_title,
            cli_reset()
        );
        println!(
            "{}[0]{} {}",
            cli_color(COLORS.prompt),
            cli_reset(),
            fmt1(
                &CLI_TEXT.interactive.target_device_default,
                config.target_height()
            )
        );
        if let Some(preset) = saved_preset {
            let preset_label = match preset.width {
                Some(width) => format!("{width}x{} px", preset.height),
                None => format!("{}px height, proportional width", preset.height),
            };
            println!(
                "{}[1]{} Saved preset ({})",
                cli_color(COLORS.prompt),
                cli_reset(),
                preset_label
            );
        }
        println!(
            "{}{}{}",
            cli_color(COLORS.highlight),
            CLI_TEXT.main.target_device_custom_with_hw,
            cli_reset()
        );
        print!(
            "{}{} {}",
            cli_color(COLORS.prompt),
            CLI_TEXT.main.run_cli_input_prompt,
            cli_reset()
        );
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input.is_empty()
            || input.eq_ignore_ascii_case("default")
            || input.eq_ignore_ascii_case("auto")
            || input.eq_ignore_ascii_case("proportional")
        {
            let height = config.target_height();
            if !apply_render_height(config, height) {
                continue;
            }
            return Ok(format!("{}px height (proportional width)", height));
        }

        let save_prefix = input
            .strip_prefix("save ")
            .or_else(|| input.strip_prefix("save-preset "));
        if let Some(spec) = save_prefix {
            let selection = match parse_target_argument(spec) {
                Ok(Some(selection)) => selection,
                Ok(None) => {
                    println!(
                        "{}Cannot save the default target as a preset.{}",
                        cli_color(COLORS.highlight),
                        cli_reset()
                    );
                    continue;
                }
                Err(e) => {
                    print_target_error(fmt2(
                        &CLI_TEXT.main.target_device_invalid_spec_error,
                        spec,
                        e,
                    ));
                    continue;
                }
            };
            lege::resolution_preset::save(lege::resolution_preset::ResolutionPreset {
                height: selection.height,
                width: selection.width,
            })?;
            println!(
                "Saved resolution preset: {}",
                describe_target_selection(selection)
            );
            if !apply_target_selection(config, selection) {
                continue;
            }
            return Ok(describe_target_selection(selection));
        }

        let spec = if input == "1"
            || input.eq_ignore_ascii_case("preset")
            || input.eq_ignore_ascii_case("load-preset")
        {
            "preset"
        } else {
            input
        };

        let selection = match parse_target_argument(spec) {
            Ok(Some(selection)) => selection,
            Ok(None) => {
                let height = config.target_height();
                if !apply_render_height(config, height) {
                    continue;
                }
                return Ok(format!("{}px height (proportional width)", height));
            }
            Err(e) => {
                print_target_error(fmt2(
                    &CLI_TEXT.main.target_device_invalid_spec_error,
                    spec,
                    e,
                ));
                continue;
            }
        };
        if !apply_target_selection(config, selection) {
            continue;
        }
        return Ok(match selection.width {
            Some(width) => format!("{}x{} px", width, selection.height),
            None => format!("{}px height (proportional width)", selection.height),
        });
    }
}

fn print_target_error(message: String) {
    println!("{}{}{}", cli_color(COLORS.highlight), message, cli_reset());
}

fn apply_target_selection(config: &mut PipelineConfig, selection: TargetSelection) -> bool {
    let applied = match selection.width {
        Some(width) => config
            .set_target_dimensions(width, selection.height)
            .map_err(|e| fmt1(&CLI_TEXT.main.target_device_apply_dimensions_error, e)),
        None => config
            .set_target_height(selection.height)
            .map_err(|e| fmt1(&CLI_TEXT.main.target_device_set_target_height_error, e)),
    };
    if let Err(message) = applied {
        print_target_error(message);
        return false;
    }
    apply_render_height(config, selection.height)
}

fn apply_render_height(config: &mut PipelineConfig, height: u32) -> bool {
    if let Err(e) = config.set_high_res_render_height(height) {
        print_target_error(fmt1(&CLI_TEXT.main.target_device_render_height_error, e));
        return false;
    }
    true
}

fn handle_png_folder(folder_path: PathBuf) -> Result<Option<(PathBuf, PipelineConfig)>> {
    if !folder_path.exists() {
        return Err(anyhow!(
            "Image folder does not exist: {}",
            folder_path.display()
        ));
    }
    if !folder_path.is_dir() {
        return Err(anyhow!(
            "Path is not a directory: {}",
            folder_path.display()
        ));
    }

    println!("{}", CLI_TEXT.main.image_folder_mode_title);
    println!(
        "{}",
        fmt1(
            &CLI_TEXT.main.image_folder_mode_input,
            folder_path.display()
        )
    );
    println!("{}", CLI_TEXT.main.image_folder_mode_description);

    run_png_mode(folder_path, None, AppConfig::default())?;

    Ok(None)
}

fn handle_pdf_to_png(input: &str) -> Result<Option<(PathBuf, PipelineConfig)>> {
    let parts: Vec<&str> = input.split("--pdf-to-png").collect();
    if parts.len() != 2 {
        return Err(anyhow!(
            "Invalid PDF-to-PNG format. Use: file.pdf [page_range] --pdf-to-png HEIGHT"
        ));
    }

    let file_and_range = parts[0].trim();
    let height_str = parts[1].trim();

    let height: u32 = height_str
        .parse()
        .map_err(|_| anyhow!("Invalid height: {}. Must be a positive number", height_str))?;

    if height < 100 || height > 10000 {
        return Err(anyhow!("Height must be between 100 and 10000 pixels"));
    }

    let (files, page_range) = parse_file_paths_with_range(file_and_range);
    if files.is_empty() {
        return Err(anyhow!("No PDF file specified"));
    }

    let pdf_path = PathBuf::from(&files[0]);
    validate_pdf_file(&files[0])?;

    println!("{}", CLI_TEXT.main.pdf_to_png_mode_title);
    println!(
        "{}",
        fmt1(&CLI_TEXT.main.pdf_to_png_mode_input, pdf_path.display())
    );
    println!(
        "{}",
        fmt1(&CLI_TEXT.main.pdf_to_png_mode_target_height, height)
    );
    if let Some(ref range) = page_range {
        println!("{}", fmt1(&CLI_TEXT.main.pdf_to_png_mode_page_range, range));
    } else {
        println!("{}", CLI_TEXT.main.pdf_to_png_mode_all_pages);
    }

    run_pdf_to_png_mode(
        pdf_path,
        page_range,
        height,
        AppConfig::default(),
        false,
        256,
        None,
    )?;

    Ok(None)
}

fn handle_pdf_to_images(input: &str) -> Result<Option<(PathBuf, PipelineConfig)>> {
    let parts: Vec<&str> = input.split("--pdf-to-images").collect();
    if parts.len() != 2 {
        return Err(anyhow!(
            "Invalid PDF-to-Images format. Use: file.pdf [page_range] --pdf-to-images [--no-layout]"
        ));
    }

    let file_and_range = parts[0].trim();
    let options_str = parts[1].trim();

    let enable_layout = !options_str.contains("--no-layout");

    let (files, page_range) = parse_file_paths_with_range(file_and_range);
    if files.is_empty() {
        return Err(anyhow!("No PDF file specified"));
    }

    let pdf_path = PathBuf::from(&files[0]);
    validate_pdf_file(&files[0])?;

    println!("PDF to Images Mode");
    println!("Input PDF: {}", pdf_path.display());
    println!(
        "Layout detection: {}",
        if enable_layout {
            "ENABLED (PNG output)"
        } else {
            "DISABLED (PBM output)"
        }
    );
    if let Some(ref range) = page_range {
        println!("Page range: {}", range);
    } else {
        println!("Page range: all pages");
    }

    run_pdf_to_images_mode(
        pdf_path,
        page_range,
        None,
        AppConfig::default(),
        enable_layout,
        false,
        false,
        256,
        None,
    )?;

    Ok(None)
}

fn handle_images_to_images(input: &str) -> Result<Option<(PathBuf, PipelineConfig)>> {
    let parts: Vec<&str> = input.split("--images-to-images").collect();
    if parts.len() != 2 {
        return Err(anyhow!(
            "Invalid Images-to-Images format. Use: folder --images-to-images [--no-layout]"
        ));
    }

    let folder_str = parts[0].trim();
    let options_str = parts[1].trim();

    let enable_layout = !options_str.contains("--no-layout");

    let folder_path = parse_quoted_path(folder_str);
    let folder_path = PathBuf::from(folder_path);

    if !folder_path.exists() {
        return Err(anyhow!(
            "Image folder does not exist: {}",
            folder_path.display()
        ));
    }
    if !folder_path.is_dir() {
        return Err(anyhow!(
            "Path is not a directory: {}",
            folder_path.display()
        ));
    }

    println!("Images to Images Mode");
    println!("Input folder: {}", folder_path.display());
    println!(
        "Layout detection: {}",
        if enable_layout {
            "ENABLED (PNG output)"
        } else {
            "DISABLED (PBM output)"
        }
    );

    run_images_to_images_mode(
        folder_path,
        None,
        AppConfig::default(),
        enable_layout,
        false,
        false,
        256,
        None,
    )?;

    Ok(None)
}

pub fn validate_pdf_file(path: &str) -> Result<()> {
    let path_buf = PathBuf::from(path);

    if !path_buf.exists() {
        return Err(anyhow!("File not found: {}", path));
    }

    if !path_buf.is_file() {
        return Err(anyhow!("Path is not a file: {}", path));
    }

    if let Some(ext) = path_buf.extension() {
        if ext.to_string_lossy().to_lowercase() != "pdf" {
            return Err(anyhow!("File is not a PDF: {}", path));
        }
    } else {
        return Err(anyhow!("File has no extension: {}", path));
    }

    let metadata = fs::metadata(&path_buf)?;
    if metadata.len() == 0 {
        return Err(anyhow!("PDF file is empty: {}", path));
    }

    let mut file = fs::File::open(&path_buf)?;
    let mut header = [0u8; 5];
    use std::io::Read;
    file.read_exact(&mut header)?;

    if &header != b"%PDF-" {
        return Err(anyhow!("Invalid PDF file (missing PDF header): {}", path));
    }

    Ok(())
}

fn validate_page_range(range: &str) -> Result<()> {
    for part in range.split(',') {
        let part = part.trim();
        if part.contains('-') {
            let range_parts: Vec<&str> = part.split('-').collect();
            if range_parts.len() != 2 {
                return Err(anyhow!("Invalid page range format: {}", part));
            }

            let start: u32 = range_parts[0]
                .parse()
                .map_err(|_| anyhow!("Invalid page number: {}", range_parts[0]))?;
            let end: u32 = range_parts[1]
                .parse()
                .map_err(|_| anyhow!("Invalid page number: {}", range_parts[1]))?;

            if start == 0 || end == 0 {
                return Err(anyhow!("Page numbers must be greater than 0"));
            }

            if start > end {
                return Err(anyhow!(
                    "Invalid range: start page {} is greater than end page {}",
                    start,
                    end
                ));
            }
        } else {
            let page: u32 = part
                .parse()
                .map_err(|_| anyhow!("Invalid page number: {}", part))?;
            if page == 0 {
                return Err(anyhow!("Page numbers must be greater than 0"));
            }
        }
    }

    Ok(())
}

fn show_system_status() -> Result<()> {
    info_println!("{}", CLI_TEXT.system_status.title);
    info_println!("{}", CLI_TEXT.system_status.divider);

    if is_ocr_available() {
        info_println!("{}", CLI_TEXT.system_status.tesseract_found);
    } else {
        info_println!("{}", CLI_TEXT.system_status.tesseract_missing);
    }

    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_memory(MemoryRefreshKind::nothing().with_ram())
            .with_cpu(CpuRefreshKind::nothing()),
    );

    info_println!(
        "{}",
        CLI_TEXT
            .system_status
            .memory_info
            .replace("{}", &format!("{}", sys.available_memory() / 1024 / 1024))
    );
    info_println!(
        "{}",
        CLI_TEXT
            .system_status
            .cpu_info
            .replace("{}", &format!("{}", sys.cpus().len()))
    );

    let selected = lege_inference::vision::InferenceJob::process()?.selection()?;
    let accel_enabled = selected.provider == lege_inference::vision::Provider::Wgpu;
    let mut accel_detail = selected.provider.name().to_owned();
    if let Some(reason) = selected.fallback {
        accel_detail.push_str(&format!(" ({reason})"));
    }
    let accel_text = if accel_enabled {
        fmt1(
            &CLI_TEXT.main.system_hardware_acceleration_enabled,
            accel_detail,
        )
    } else {
        fmt1(
            &CLI_TEXT.main.system_hardware_acceleration_disabled,
            accel_detail,
        )
    };
    info_println!(
        "{}",
        fmt1(
            &CLI_TEXT.main.system_hardware_acceleration_label,
            accel_text
        )
    );

    let disks = Disks::new_with_refreshed_list();
    info_println!("{}", CLI_TEXT.main.system_storage);
    for disk in &disks {
        let total_gb = disk.total_space() / 1024 / 1024 / 1024;
        let available_gb = disk.available_space() / 1024 / 1024 / 1024;
        let usage_percent = ((total_gb - available_gb) as f64 / total_gb as f64 * 100.0) as u32;

        info_println!(
            "{}",
            fmt4(
                &CLI_TEXT.main.system_storage_line,
                disk.mount_point().display(),
                available_gb,
                total_gb,
                usage_percent
            )
        );
    }

    if let Some(config_path) = AppConfig::default_config_path() {
        let config_status = if config_path.exists() {
            CLI_TEXT.main.system_config_found.as_str()
        } else {
            CLI_TEXT.main.system_config_missing.as_str()
        };
        info_println!(
            "{}",
            fmt2(
                &CLI_TEXT.main.system_config_file,
                config_path.display(),
                config_status
            )
        );
    }

    info_println!("{}", CLI_TEXT.main.system_footer_divider);

    Ok(())
}

fn determine_output_directory(
    provided: Option<PathBuf>,
    inputs: &[String],
    config: &AppConfig,
) -> Result<PathBuf> {
    if let Some(output) = provided {
        return Ok(output);
    }

    if let Some(ref default_output) = config.default_output {
        return Ok(default_output.clone());
    }

    if !inputs.is_empty() {
        let first_path = PathBuf::from(&inputs[0]);
        if let Some(parent) = first_path.parent() {
            return Ok(parent.to_path_buf());
        }
    }

    Ok(PathBuf::from("."))
}

fn unix_to_ymdhm(secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    let s = (secs % 60) as u32;
    let mins = secs / 60;
    let mi = (mins % 60) as u32;
    let hours = mins / 60;
    let h = (hours % 24) as u32;
    let mut days = (hours / 24) as u32;
    let mut y = 1970u32;
    loop {
        let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
        let dy = if leap { 366 } else { 365 };
        if days < dy {
            break;
        }
        days -= dy;
        y += 1;
    }
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let month_days = [
        31u32,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let mut mo = 1u32;
    for &md in &month_days {
        if days < md {
            break;
        }
        days -= md;
        mo += 1;
    }
    (y, mo, days + 1, h, mi, s)
}

fn generate_output_path(
    input_path: &PathBuf,
    output_dir: &PathBuf,
    config: &PipelineConfig,
) -> Result<PathBuf> {
    if output_dir.extension().is_some() && !output_dir.is_dir() {
        return Ok(output_dir.clone());
    }

    let input_stem = input_path
        .file_stem()
        .ok_or_else(|| anyhow!("Invalid input filename"))?
        .to_string_lossy();

    let now = SystemTime::now();
    let timestamp = {
        use std::time::UNIX_EPOCH;
        let secs = now.duration_since(UNIX_EPOCH)?.as_secs();
        let (y, mo, d, h, mi, s) = unix_to_ymdhm(secs);
        format!("{:04}-{:02}-{:02}_{:02}{:02}{:02}", y, mo, d, h, mi, s)
    };

    if config.text_format() == "djvu" {
        let output_filename = format!("{}_processed_djvu_{}.djvu", input_stem, timestamp);
        return Ok(output_dir.join(output_filename));
    }

    if config.text_format() == "epub" {
        let output_filename = format!("{}_processed_{}.epub", input_stem, timestamp);
        return Ok(output_dir.join(output_filename));
    }

    let output_filename = format!("{}_processed_{}.pdf", input_stem, timestamp);
    Ok(output_dir.join(output_filename))
}

fn build_png_folder_pipeline_config(cli_opts: &CliOptions) -> Result<PipelineConfig> {
    validate_page_geometry_options(
        cli_opts.center_margins,
        cli_opts.crop_margins,
        cli_opts.force_crop,
        cli_opts.reflow,
    )?;

    let mut pipeline_config = PipelineConfig::simple_cli_defaults()
        .map_err(|e| anyhow!("Failed to construct CLI defaults: {}", e))?;

    apply_cli_text_and_page_mode(&mut pipeline_config, cli_opts)?;
    if cli_opts.high_quality {
        pipeline_config.set_high_quality_output(true);
    }

    if cli_opts.halftone {
        pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::Halftone);
    } else if cli_opts.gray_jp2 {
        pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::GrayJp2);
        pipeline_config.set_keep_original_images(false);
    } else if cli_opts.dither {
        let tf = pipeline_config.text_format();
        if tf == "ccitt4" {
            pipeline_config
                .set_image_region_dither_mode(ImageRegionDitherMode::Ccitt4ClusteredDot4x4);
        } else {
            pipeline_config.set_image_region_dither_mode(ImageRegionDitherMode::Stucki);
        }
    }

    let tf = pipeline_config.text_format();
    if cli_opts.halftone && !matches!(tf, "jbig2" | "truetyping") {
        bail!(
            "--halftone requires --text-format jbig2 or truetyping (got {}). Halftone image regions are encoded as JBIG2.",
            tf
        );
    }

    if cli_opts.no_layout {
        pipeline_config.set_enable_layout_detection(false);
    }
    if let Some(ref pages) = cli_opts.layout_exclusion_pages {
        pipeline_config.set_layout_exclusion_pages(Some(PageSelection::parse_with_page_range(
            pages,
            pipeline_config.page_range(),
        )?));
    }
    pipeline_config.set_epub_sidecar_output(cli_opts.epub_sidecar_output.clone());
    apply_ocr_options(&mut pipeline_config, cli_opts);
    if let Some(scale) = cli_opts.slow_ocr_scale {
        pipeline_config.set_slow_ocr_scale(scale);
    }
    if cli_opts.invert {
        pipeline_config.set_invert_input(true);
        if pipeline_config.enable_layout_detection() {
            pipeline_config.set_enable_layout_detection(false);
        }
    }
    if cli_opts.halftone && !pipeline_config.enable_layout_detection() {
        bail!("--halftone requires layout detection (do not combine with --no-layout/--invert)");
    }

    if pipeline_config.text_format() == "jbig2" {
        // Symbol substitution is lossy (a wrong match silently rewrites a word), so it stays opt-in.
        let selected_mode = cli_opts.jbig2_mode.clone().unwrap_or(Jbig2Mode::Generic);
        pipeline_config.set_jbig2_mode(selected_mode);
    }
    apply_reflow_option(&mut pipeline_config, cli_opts.reflow)?;
    if cli_opts.jpeg_compat {
        pipeline_config.set_jpeg_compat(true);
    }
    if cli_opts.halftone || cli_opts.dither {
        pipeline_config.set_keep_original_images(false);
    }
    if cli_opts.original_images || cli_opts.image_only {
        pipeline_config.set_keep_original_images(true);
    }

    pipeline_config.set_max_parallel_pages(Some(12))?;
    pipeline_config.set_channel_buffer_size(Some(12))?;
    Ok(pipeline_config)
}

fn resolve_png_folder_output_path(
    provided: Option<PathBuf>,
    folder_path: &PathBuf,
    config: &PipelineConfig,
) -> Result<PathBuf> {
    if let Some(output) = provided {
        if output.extension().is_some() && !output.is_dir() {
            return Ok(output);
        }
        return generate_output_path(folder_path, &output, config);
    }

    let output_dir = folder_path
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    generate_output_path(folder_path, &output_dir, config)
}

fn sample_pdf_has_text_layer(document: &exprim::RenderSession) -> Result<bool> {
    let total_pages = document.page_count();
    if total_pages == 0 {
        return Ok(false);
    }
    let sample_size = total_pages.min(5);
    let step = if total_pages <= 5 {
        1
    } else {
        total_pages / sample_size
    };
    for index in 0..sample_size {
        let page = index * step;
        if exprim::has_text_layer(document, page)
            .map_err(|error| anyhow!("Failed to inspect PDF text layer: {error}"))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn check_pdf_ocr_layer(pdf_path: &PathBuf) -> Result<bool> {
    let document = exprim::RenderSession::open_path(pdf_path, None)
        .map_err(|error| anyhow!("Failed to read PDF: {error}"))?;
    sample_pdf_has_text_layer(&document)
}

#[derive(Clone, Copy, Default)]
struct CliStageSnapshot {
    rendered: u32,
    detected: u32,
    encoded: u32,
}

#[derive(Clone, Copy)]
struct CliStageEvent<'a> {
    current: u32,
    stage_order: u8,
    stage_label: &'a str,
    stage_color: &'a str,
    verb: &'a str,
    include_percentage: bool,
}

fn current_cli_timestamp() -> String {
    let now = chrono::Local::now();
    format!("[{}]", now.format("%H:%M:%S"))
}

fn format_elapsed(elapsed: std::time::Duration) -> String {
    let total_secs = elapsed.as_secs();
    let hours = total_secs / 3600;
    let minutes = (total_secs % 3600) / 60;
    let seconds = total_secs % 60;
    if hours > 0 {
        format!("{hours}h {minutes}m {seconds}s")
    } else if minutes > 0 {
        format!("{minutes}m {seconds}s")
    } else {
        format!("{seconds}s")
    }
}

fn print_timestamped_line(line: &str) {
    for segment in line.lines() {
        println!("{} {}", current_cli_timestamp(), segment);
    }
}

fn print_stage_progress_line(
    stage_label: &str,
    stage_color: &str,
    verb: &str,
    current: u32,
    total: u32,
    include_percentage: bool,
) {
    if total == 0 {
        return;
    }
    let line = if include_percentage {
        let pct = (((current as f64 / total as f64) * 100.0).round() as u32).min(100);
        format!(
            "{}[{}]{} {}{}{}: {}{}/{}{} ({}%)",
            stage_color,
            stage_label,
            cli_reset(),
            stage_color,
            verb,
            cli_reset(),
            cli_color(COLORS.page_complete),
            current,
            total,
            cli_reset(),
            pct
        )
    } else {
        format!(
            "{}[{}]{} {}{}{}: {}{}/{}{}",
            stage_color,
            stage_label,
            cli_reset(),
            stage_color,
            verb,
            cli_reset(),
            cli_color(COLORS.page_complete),
            current,
            total,
            cli_reset()
        )
    };
    print_timestamped_line(&line);
}

fn emit_cli_stage_progress(
    snapshot: &mut CliStageSnapshot,
    metrics: lege::progress::ProgressMetrics,
) {
    let total = metrics.pages_total.max(1);
    let rendered = metrics.rendered.min(total);
    let detected = metrics.detected.min(rendered);
    let encoded = metrics.encoded.min(match metrics.mode {
        lege::progress::ProgressMode::Layout | lege::progress::ProgressMode::Margin => detected,
        lege::progress::ProgressMode::NoLayout | lege::progress::ProgressMode::HeavySequential => {
            rendered.max(metrics.encoded).min(total)
        }
        lege::progress::ProgressMode::Reflow => metrics.encoded.min(total),
        lege::progress::ProgressMode::Epub => metrics.encoded.min(total),
        lege::progress::ProgressMode::Unknown => metrics.encoded.min(total),
    });
    let mut events: Vec<CliStageEvent<'static>> = Vec::new();

    let mut push_stage_events = |start: u32,
                                 end: u32,
                                 stage_order: u8,
                                 stage_label: &'static str,
                                 stage_color: &'static str,
                                 verb: &'static str| {
        if end > start {
            for current in (start + 1)..=end {
                events.push(CliStageEvent {
                    current,
                    stage_order,
                    stage_label,
                    stage_color,
                    verb,
                    include_percentage: matches!(stage_label, "Encode" | "OCR"),
                });
            }
        }
    };

    match metrics.mode {
        lege::progress::ProgressMode::Layout | lege::progress::ProgressMode::Margin => {
            push_stage_events(
                snapshot.rendered,
                rendered,
                0,
                "Render",
                cli_color(COLORS.render),
                "Page rendered",
            );
            push_stage_events(
                snapshot.detected,
                detected,
                1,
                "Infer",
                cli_color(COLORS.detect),
                "Page inferred",
            );
            push_stage_events(
                snapshot.encoded,
                encoded,
                2,
                "Encode",
                cli_color(COLORS.encode),
                "Page encoded",
            );
            snapshot.rendered = rendered;
            snapshot.detected = detected;
            snapshot.encoded = encoded;
        }
        lege::progress::ProgressMode::NoLayout | lege::progress::ProgressMode::HeavySequential => {
            push_stage_events(
                snapshot.encoded,
                encoded,
                2,
                "Encode",
                cli_color(COLORS.encode),
                "Page encoded",
            );
            snapshot.encoded = encoded;
        }
        lege::progress::ProgressMode::Epub => {
            push_stage_events(
                snapshot.rendered,
                rendered,
                0,
                "Render",
                cli_color(COLORS.render),
                "Page rendered",
            );
            push_stage_events(
                snapshot.detected,
                detected,
                1,
                "Layout",
                cli_color(COLORS.detect),
                "Page analyzed",
            );
            push_stage_events(
                snapshot.encoded,
                encoded,
                2,
                "OCR",
                cli_color(COLORS.ocr),
                "Page OCR'd",
            );
            snapshot.rendered = rendered;
            snapshot.detected = detected;
            snapshot.encoded = encoded;
        }
        lege::progress::ProgressMode::Reflow => {}
        lege::progress::ProgressMode::Unknown => {}
    }

    events.sort_by_key(|event| (event.current, event.stage_order));

    for event in events {
        print_stage_progress_line(
            event.stage_label,
            event.stage_color,
            event.verb,
            event.current,
            total,
            event.include_percentage,
        );
    }
}

fn process_single_file(
    input_path: PathBuf,
    output_path: PathBuf,
    config: PipelineConfig,
) -> Result<()> {
    let log_config = config.clone();
    let original_size = fs::metadata(&input_path).map(|m| m.len()).unwrap_or(0);
    let mut log_options = history_log::from_pipeline_config(&log_config);
    log_options.input_path = Some(input_path.clone());
    log_options.output_path = Some(output_path.clone());
    if let Err(err) = history_log::add_started_log_entry(
        input_path.clone(),
        output_path.clone(),
        original_size,
        &log_options,
    ) {
        eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
    }

    let manager = progress::get_progress_manager();
    let receiver = manager.subscribe();
    let task_id =
        progress::spawn_file_processing_task(input_path.clone(), output_path.clone(), config);

    let mut progress_error: Option<anyhow::Error> = None;
    let mut stage_snapshot = CliStageSnapshot::default();
    let mut last_status_lines: Option<(String, String, String)> = None;
    let job_started_at = Instant::now();
    loop {
        match receiver.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(ProgressUpdate::Status {
                task_id: id,
                status,
                metrics,
            }) if id == task_id => {
                if let Some(m) = metrics {
                    emit_cli_stage_progress(&mut stage_snapshot, m);
                }

                if matches!(
                    status,
                    lege::progress::ProcessingStatus::LayoutProgress { .. }
                        | lege::progress::ProcessingStatus::NoLayoutProgress { .. }
                        | lege::progress::ProcessingStatus::MarginProgress { .. }
                        | lege::progress::ProcessingStatus::EpubProgress { .. }
                        | lege::progress::ProcessingStatus::PdfAppend { .. }
                        | lege::progress::ProcessingStatus::PdfAppendMargin { .. }
                ) {
                    continue;
                }
                let (l1, l2, l3) = status.to_cli_display_lines();
                if last_status_lines
                    .as_ref()
                    .is_some_and(|(p1, p2, p3)| *p1 == l1 && *p2 == l2 && *p3 == l3)
                {
                    continue;
                }
                last_status_lines = Some((l1.clone(), l2.clone(), l3.clone()));
                if !l1.is_empty() {
                    print_timestamped_line(&l1);
                }
                if !l2.is_empty() {
                    print_timestamped_line(&l2);
                }
                if !l3.is_empty() {
                    print_timestamped_line(&l3);
                }
            }
            Ok(ProgressUpdate::Completed {
                task_id: id,
                message,
                metrics,
            }) if id == task_id => {
                if let Some(m) = metrics {
                    emit_cli_stage_progress(&mut stage_snapshot, m);
                }
                let elapsed = format_elapsed(job_started_at.elapsed());
                let completed = format!("{}\nElapsed: {}", message, elapsed);
                print_timestamped_line(&fmt1(&CLI_TEXT.main.progress_complete, completed));
                break;
            }
            Ok(ProgressUpdate::Error {
                task_id: id,
                error,
                metrics: _,
            }) if id == task_id => {
                print_timestamped_line(&fmt1(&CLI_TEXT.main.progress_error, &error));
                progress_error = Some(anyhow!(error));
                break;
            }
            Ok(_) => {}
            Err(flume::RecvTimeoutError::Timeout) => continue,
            Err(flume::RecvTimeoutError::Disconnected) => {
                if progress_error.is_none() {
                    progress_error =
                        Some(anyhow!("Processing task disconnected before completion"));
                }
                break;
            }
        }
    }
    let progress_result = if let Some(err) = progress_error {
        Err(err)
    } else {
        Ok(())
    };

    if let Err(err) = progress_result {
        if let Err(log_err) = history_log::add_failed_log_entry(
            input_path.clone(),
            output_path.clone(),
            original_size,
            &err.to_string(),
            &log_options,
        ) {
            eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, log_err));
        }
        return Err(err);
    }

    let compressed_size = fs::metadata(&output_path).map(|m| m.len()).unwrap_or(0);
    let page_range_used = log_config.page_range().is_some();

    let processing_result = LogProcessingResult::new(
        input_path.clone(),
        output_path.clone(),
        original_size,
        compressed_size,
        page_range_used,
    );

    if let Err(err) = history_log::add_log_entry(&processing_result, &log_options) {
        eprintln!("{}", fmt1(&CLI_TEXT.main.history_log_warning, err));
    }

    Ok(())
}
