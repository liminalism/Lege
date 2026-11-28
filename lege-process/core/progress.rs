use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use crate::ShutdownSignal;
use anyhow::{Context, Result};
use flume::{Receiver, Sender};
use std::sync::atomic::Ordering as AtomicOrdering;
use tokio::sync::{Notify, broadcast};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProcessingStatus {
    Initializing,
    AssemblingOutput,
    Complete {
        message: String,
    },
    Error {
        error: String,
    },

    FootnotesDetected {
        message: String,
    },
    OcrLayerDetected {
        has_ocr: bool,
    },
    MarginPass1Analyzing,
    MarginAnalysisSummary {
        summary: String,
    },
    PipelineMessage {
        stage: String,
        message: String,
    },
    PdfAppend {
        current: usize,
        total: usize,
    },
    PdfAppendMargin {
        current: usize,
        total: usize,
    },
    ReflowProgress {
        stage: ReflowStage,
        current: usize,
        total: usize,
        eta: Option<String>,
    },
    EpubProgress {
        rendered: usize,
        detected: usize,
        ocr: usize,
        total: usize,
        eta: Option<String>,
    },

    LayoutProgress {
        rendered: usize,
        detected: usize,
        encoded: usize,
        total: usize,
        enable_layout_detection: bool,
        eta: Option<String>,
    },
    NoLayoutProgress {
        rendered: usize,
        encoded: usize,
        total: usize,
        eta: Option<String>,
    },
    MarginProgress {
        pass1_rendered: usize,
        pass1_detected: usize,
        pass2_processed: usize,
        total: usize,
        enable_layout_detection: bool,
        eta: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflowStage {
    SourceAnalysis,
    Compose,
    OutputPages,
}

impl ProcessingStatus {
    pub fn to_display_lines(&self) -> (String, String, String) {
        self.to_cli_display_lines()
    }

    pub fn to_cli_display_lines(&self) -> (String, String, String) {
        match self {
            Self::Initializing => (
                "[Initializing]".to_string(),
                "Preparing pipeline...".to_string(),
                String::new(),
            ),
            Self::AssemblingOutput => (
                "[Finalizing]".to_string(),
                "Assembling output file...".to_string(),
                "This may take a moment.".to_string(),
            ),
            Self::Complete { message } => (
                "[Complete]".to_string(),
                message.clone(),
                "Ready for next task.".to_string(),
            ),
            Self::Error { error } => (
                "[Error]".to_string(),
                "An error occurred.".to_string(),
                error.clone(),
            ),
            Self::FootnotesDetected { message } => (
                "[Margin Analysis]".to_string(),
                "Margin Analysis: note".to_string(),
                format!("{} | Footnotes preserved (centering used).", message),
            ),
            Self::OcrLayerDetected { has_ocr } => {
                if *has_ocr {
                    (
                        "[OCR Detection]".to_string(),
                        "OCR layer detected in document".to_string(),
                        "Leave OCR disabled to preserve existing text layer.".to_string(),
                    )
                } else {
                    (
                        "[OCR Detection]".to_string(),
                        "No OCR layer found".to_string(),
                        "Enable OCR if you want to add text layer.".to_string(),
                    )
                }
            }
            Self::MarginPass1Analyzing => (
                "[Margin Analysis - Pass 1]".to_string(),
                "Preparing document-wide margin analysis...".to_string(),
                "Progress will update as pages are analyzed.".to_string(),
            ),
            Self::MarginAnalysisSummary { summary } => (
                "[Margin Analysis - Pass 1]".to_string(),
                "Margin Analysis: complete".to_string(),
                summary.clone(),
            ),
            Self::PipelineMessage { stage, message } => {
                (format!("[{stage}]"), message.clone(), String::new())
            }
            Self::PdfAppend { current, total } => {
                let pct = if *total > 0 {
                    ((*current as f64 / *total as f64) * 100.0).round() as usize
                } else {
                    0
                };
                (
                    "[Encode]".to_string(),
                    format!(
                        "\x1b[95mPage encoded\x1b[0m: \x1b[92m{}/{}\x1b[0m ({}%)",
                        current,
                        total,
                        pct.min(100)
                    ),
                    String::new(),
                )
            }
            Self::PdfAppendMargin { current, total } => {
                let pct = if *total > 0 {
                    ((*current as f64 / *total as f64) * 100.0).round() as usize
                } else {
                    0
                };
                (
                    "[Encode+Margin]".to_string(),
                    format!(
                        "\x1b[95mPage encoded\x1b[0m: \x1b[92m{}/{}\x1b[0m ({}%)",
                        current,
                        total,
                        pct.min(100)
                    ),
                    String::new(),
                )
            }
            Self::ReflowProgress {
                stage,
                current,
                total,
                eta,
            } => {
                let total = *total;
                let current = (*current).min(total);
                let pct = if total > 0 {
                    ((current as f64 / total as f64) * 100.0).round() as usize
                } else {
                    0
                };
                let bar = mini_bar(current, total);
                let eta_line = eta
                    .as_ref()
                    .map(|eta| format!("Estimated time remaining: {eta}"))
                    .unwrap_or_default();
                match stage {
                    ReflowStage::SourceAnalysis => (
                        "[Reflow - Source Analysis]".to_string(),
                        format!(
                            "Rendering source pages and detecting layout: {bar} {current}/{total} ({pct}%)"
                        ),
                        eta_line,
                    ),
                    ReflowStage::Compose => (
                        "[Reflow - Compose]".to_string(),
                        "Building reflow plan from detected regions, rows, and words..."
                            .to_string(),
                        String::new(),
                    ),
                    ReflowStage::OutputPages => (
                        "[Reflow - Output Pages]".to_string(),
                        format!(
                            "Rasterizing and encoding reflowed output pages: {bar} {current}/{total} ({pct}%)"
                        ),
                        eta_line,
                    ),
                }
            }
            Self::EpubProgress {
                rendered,
                detected,
                ocr,
                total,
                eta: _,
            } => {
                let total = *total;
                let r = (*rendered).min(total);
                let d = (*detected).min(total);
                let o = (*ocr).min(total);

                let render_color = "\x1b[96m";
                let detect_color = "\x1b[93m";
                let ocr_color = "\x1b[95m";
                let reset = "\x1b[0m";

                let line1 = format!(
                    "{}Render{} {} {}/{} | {}Layout{} {} {}/{}",
                    render_color,
                    reset,
                    mini_bar(r, total),
                    r,
                    total,
                    detect_color,
                    reset,
                    mini_bar(d, total),
                    d,
                    total
                );
                let line2 = format!(
                    "{}OCR{} {} {}/{}",
                    ocr_color,
                    reset,
                    mini_bar(o, total),
                    o,
                    total
                );
                ("[EPUB]".to_string(), line1, line2)
            }
            Self::LayoutProgress {
                rendered,
                detected,
                encoded,
                total,
                enable_layout_detection: _,
                eta: _,
            } => {
                let total = *total;
                let r = (*rendered).min(total);
                let d = (*detected).min(total);
                let e = (*encoded).min(total);

                let render_color = "\x1b[96m";
                let detect_color = "\x1b[93m";
                let encode_color = "\x1b[95m";
                let reset = "\x1b[0m";

                let line1 = format!(
                    "{}Render{} {} {}/{} | {}Infer{} {} {}/{}",
                    render_color,
                    reset,
                    mini_bar(r, total),
                    r,
                    total,
                    detect_color,
                    reset,
                    mini_bar(d, total),
                    d,
                    total
                );

                let line2 = format!(
                    "{}Encode{} {} {}/{}",
                    encode_color,
                    reset,
                    mini_bar(e, total),
                    e,
                    total
                );
                ("[Layout Mode]".to_string(), line1, line2)
            }
            Self::NoLayoutProgress {
                rendered,
                encoded,
                total,
                eta: _,
            } => {
                let total = *total;
                let r = (*rendered).min(total);
                let e = (*encoded).min(total);

                let render_color = "\x1b[96m";
                let encode_color = "\x1b[95m";
                let reset = "\x1b[0m";

                let line1 = format!(
                    "{}Render{} {} {}/{} | {}Encode{} {} {}/{}",
                    render_color,
                    reset,
                    mini_bar(r, total),
                    r,
                    total,
                    encode_color,
                    reset,
                    mini_bar(e, total),
                    e,
                    total
                );

                ("[No-Layout Mode]".to_string(), line1, String::new())
            }
            Self::MarginProgress {
                pass1_rendered,
                pass1_detected,
                pass2_processed,
                total,
                enable_layout_detection,
                eta: _,
            } => {
                let total = *total;
                let r = (*pass1_rendered).min(total);
                let d = (*pass1_detected).min(total);
                let p2 = (*pass2_processed).min(total);

                if !enable_layout_detection {
                    let render_color = "\x1b[96m";
                    let reset = "\x1b[0m";

                    let render_progress = r.min(total);
                    let line1 = format!(
                        "{}Render{} {} {}/{}",
                        render_color,
                        reset,
                        mini_bar(render_progress, total),
                        render_progress,
                        total
                    );

                    ("[Margin Mode]".to_string(), line1, String::new())
                } else {
                    let render_color = "\x1b[96m";
                    let detect_color = "\x1b[93m";
                    let pass2_color = "\x1b[95m";
                    let reset = "\x1b[0m";

                    let line1 = format!(
                        "{}Render{} {} {}/{} | {}Inference{} {} {}/{}",
                        render_color,
                        reset,
                        mini_bar(r, total),
                        r,
                        total,
                        detect_color,
                        reset,
                        mini_bar(d, total),
                        d,
                        total
                    );

                    let line2 = if p2 > 0 {
                        let stage_label = "Pass 2";
                        let stage_progress = p2.min(total);
                        format!(
                            "{}{}{} {} {}/{}",
                            pass2_color,
                            stage_label,
                            reset,
                            mini_bar(stage_progress, total),
                            stage_progress,
                            total
                        )
                    } else {
                        let stage1 = r.min(d);
                        let stage_progress = stage1.min(total);
                        format!(
                            "{}Margin Calc{} {} {}/{}",
                            "\x1b[94m",
                            reset,
                            mini_bar(stage_progress, total),
                            stage_progress,
                            total
                        )
                    };

                    ("[Margin Mode]".to_string(), line1, line2)
                }
            }
        }
    }

    pub fn to_gui_display_lines(&self) -> (String, String, String) {
        match self {
            Self::Initializing => (
                "[Initializing]".to_string(),
                "Preparing pipeline...".to_string(),
                String::new(),
            ),
            Self::AssemblingOutput => (
                "[Finalizing]".to_string(),
                "Assembling output file...".to_string(),
                "This may take a moment.".to_string(),
            ),
            Self::Complete { message } => (
                "[Complete]".to_string(),
                message.clone(),
                "Ready for next task.".to_string(),
            ),
            Self::Error { error } => (
                "[Error]".to_string(),
                "An error occurred.".to_string(),
                error.clone(),
            ),
            Self::FootnotesDetected { message } => (
                "[Margin Analysis]".to_string(),
                "Margin Analysis: note".to_string(),
                format!("{} | Footnotes preserved (centering used).", message),
            ),
            Self::OcrLayerDetected { has_ocr } => {
                if *has_ocr {
                    (
                        "[OCR Detection]".to_string(),
                        "OCR layer detected in document".to_string(),
                        "Leave OCR disabled to preserve existing text layer.".to_string(),
                    )
                } else {
                    (
                        "[OCR Detection]".to_string(),
                        "No OCR layer found".to_string(),
                        "Enable OCR if you want to add text layer.".to_string(),
                    )
                }
            }
            Self::MarginPass1Analyzing => (
                "[Margin Analysis - Pass 1]".to_string(),
                "Preparing document-wide margin analysis...".to_string(),
                "Progress will update as pages are analyzed.".to_string(),
            ),
            Self::MarginAnalysisSummary { summary } => (
                "[Margin Analysis - Pass 1]".to_string(),
                "Margin Analysis: complete".to_string(),
                summary.clone(),
            ),
            Self::PipelineMessage { stage, message } => {
                (format!("[{stage}]"), message.clone(), String::new())
            }
            Self::PdfAppend { .. } | Self::PdfAppendMargin { .. } => {
                (String::new(), String::new(), String::new())
            }
            Self::ReflowProgress {
                stage,
                current,
                total,
                eta,
            } => {
                let detail = match stage {
                    ReflowStage::SourceAnalysis => {
                        format!("Rendering source pages and detecting layout: {current}/{total}")
                    }
                    ReflowStage::Compose => {
                        "Building reflow plan from detected regions, rows, and words...".to_string()
                    }
                    ReflowStage::OutputPages => {
                        format!("Rasterizing and encoding reflowed output pages: {current}/{total}")
                    }
                };
                let title = match stage {
                    ReflowStage::SourceAnalysis => "[Reflow - Source Analysis]",
                    ReflowStage::Compose => "[Reflow - Compose]",
                    ReflowStage::OutputPages => "[Reflow - Output Pages]",
                };
                (
                    title.to_string(),
                    detail,
                    eta.as_ref()
                        .map(|eta| format!("Estimated time remaining: {eta}"))
                        .unwrap_or_default(),
                )
            }
            Self::EpubProgress {
                rendered,
                detected,
                ocr,
                total,
                eta,
            } => {
                let detail = format!(
                    "Render {rendered}/{total} | Layout {detected}/{total} | OCR {ocr}/{total}"
                );
                (
                    "[EPUB]".to_string(),
                    detail,
                    eta.as_ref()
                        .map(|eta| format!("Estimated time remaining: {eta}"))
                        .unwrap_or_default(),
                )
            }
            Self::LayoutProgress {
                rendered,
                detected,
                encoded,
                total,
                enable_layout_detection: _,
                eta,
            } => {
                let detail = format!(
                    "Render {rendered}/{total} | Infer {detected}/{total} | Encode {encoded}/{total}"
                );
                (
                    "[Layout Mode]".to_string(),
                    detail,
                    eta.as_ref()
                        .map(|eta| format!("Estimated time remaining: {eta}"))
                        .unwrap_or_default(),
                )
            }
            Self::NoLayoutProgress {
                rendered,
                encoded,
                total,
                eta,
            } => {
                let detail = format!("Render {rendered}/{total} | Encode {encoded}/{total}");
                (
                    "[No-Layout Mode]".to_string(),
                    detail,
                    eta.as_ref()
                        .map(|eta| format!("Estimated time remaining: {eta}"))
                        .unwrap_or_default(),
                )
            }
            Self::MarginProgress {
                pass1_rendered,
                pass1_detected,
                pass2_processed,
                total,
                enable_layout_detection: _,
                eta,
            } => {
                let detail = format!(
                    "Analyze {pass1_rendered}/{total} | Infer {pass1_detected}/{total} | Process {pass2_processed}/{total}"
                );
                (
                    "[Margin Mode]".to_string(),
                    detail,
                    eta.as_ref()
                        .map(|eta| format!("Estimated time remaining: {eta}"))
                        .unwrap_or_default(),
                )
            }
        }
    }
}

fn mini_bar(done: usize, total: usize) -> String {
    let width = 18usize;
    if total == 0 {
        return "[------------------]".to_string();
    }
    let filled = ((done as f64 / total.max(1) as f64) * width as f64).round() as usize;
    let filled = filled.min(width);
    let mut s = String::with_capacity(width + 2);
    s.push('[');
    for i in 0..width {
        s.push(if i < filled { '█' } else { '·' });
    }
    s.push(']');
    s
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProgressUpdate {
    Status {
        task_id: u64,
        status: ProcessingStatus,
        metrics: Option<ProgressMetrics>,
    },
    Completed {
        task_id: u64,
        message: String,
        metrics: Option<ProgressMetrics>,
    },
    Error {
        task_id: u64,
        error: String,
        metrics: Option<ProgressMetrics>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProgressMetrics {
    pub pages_total: u32,
    pub rendered: u32,
    pub detected: u32,
    pub encoded: u32,
    pub mode: ProgressMode,
    pub is_djvu: bool,
    pub enable_layout_detection: bool,
    pub eta_seconds: Option<u32>,
}

impl Default for ProgressMetrics {
    fn default() -> Self {
        Self {
            pages_total: 0,
            rendered: 0,
            detected: 0,
            encoded: 0,
            mode: ProgressMode::Unknown,
            is_djvu: false,
            enable_layout_detection: false,
            eta_seconds: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ProgressMode {
    Unknown,
    NoLayout,
    Layout,
    Margin,
    HeavySequential,
    Reflow,
    Epub,
}

pub type ProcessingMetrics = ProgressMetrics;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackerLifecycle {
    Running,
    Completed,
    Failed,
}

// Metrics, phase transitions and event publication share one ordering lock.
struct TrackerState {
    lifecycle: TrackerLifecycle,
    reflow_stage: Option<ReflowStage>,
    metrics: ProgressMetrics,
    start_time: Option<Instant>,
    last_update: Option<Instant>,
}

#[derive(Clone)]
pub struct ProgressTracker {
    task_id: u64,
    sender: Sender<ProgressUpdate>,
    state: Arc<Mutex<TrackerState>>,
    update_throttle_ms: Arc<AtomicUsize>,
}

impl ProgressTracker {
    fn running_state(&self) -> Option<std::sync::MutexGuard<'_, TrackerState>> {
        let state = self.state.lock().unwrap();
        (state.lifecycle == TrackerLifecycle::Running).then_some(state)
    }

    pub fn new(task_id: u64, sender: Sender<ProgressUpdate>) -> Self {
        Self {
            task_id,
            sender,
            state: Arc::new(Mutex::new(TrackerState {
                lifecycle: TrackerLifecycle::Running,
                reflow_stage: None,
                metrics: ProgressMetrics::default(),
                start_time: None,
                last_update: None,
            })),
            update_throttle_ms: Arc::new(AtomicUsize::new(100)),
        }
    }

    pub fn task_id(&self) -> u64 {
        self.task_id
    }

    pub fn set_total_pages(&self, total: usize) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.metrics.pages_total = total as u32;
    }

    pub fn total_pages(&self) -> usize {
        let state = self.state.lock().unwrap();
        state.metrics.pages_total as usize
    }

    pub fn set_mode_enum(&self, mode: ProgressMode) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.metrics.mode = mode;
    }

    pub fn set_output_is_djvu(&self, is_djvu: bool) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.metrics.is_djvu = is_djvu;
    }

    pub fn set_feature_flags(&self, enable_layout_detection: bool) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.metrics.enable_layout_detection = enable_layout_detection;
    }

    pub fn set_heavy_sequential_mode(&self) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.metrics.mode = ProgressMode::HeavySequential;
    }

    pub fn set_update_throttle(&self, ms: usize) {
        self.update_throttle_ms.store(ms, Ordering::Relaxed);
    }

    fn ensure_started_nolock(&self, state: &mut TrackerState, work_has_begun: bool) {
        if work_has_begun && state.start_time.is_none() {
            state.start_time = Some(Instant::now());
        }
    }

    fn compute_eta_nolock(&self, state: &mut TrackerState) {
        let completed = match state.metrics.mode {
            ProgressMode::Layout | ProgressMode::Margin => state
                .metrics
                .rendered
                .min(state.metrics.detected)
                .min(state.metrics.encoded),
            ProgressMode::NoLayout
            | ProgressMode::HeavySequential
            | ProgressMode::Reflow
            | ProgressMode::Epub
            | ProgressMode::Unknown => state.metrics.encoded,
        } as usize;
        let total = state.metrics.pages_total as usize;

        if completed == 0 || total == 0 {
            state.metrics.eta_seconds = None;
            return;
        }

        if let Some(start) = state.start_time {
            let elapsed = start.elapsed();
            if elapsed < Duration::from_millis(800) {
                return;
            }
            let remaining = total.saturating_sub(completed);
            if remaining == 0 {
                return;
            }

            let secs_per_page = elapsed.as_secs_f64() / completed as f64;
            let eta_secs = secs_per_page * remaining as f64;
            state.metrics.eta_seconds = Some(eta_secs.round().clamp(0.0, u32::MAX as f64) as u32);
        }
    }

    fn should_send_update(&self, state: &TrackerState) -> bool {
        let throttle_ms = self.update_throttle_ms.load(Ordering::Relaxed);
        let min_duration = Duration::from_millis(throttle_ms as u64);

        match state.last_update {
            Some(last) => last.elapsed() >= min_duration,
            None => true,
        }
    }

    fn get_current_progress_status_nolock(&self, state: &TrackerState) -> ProcessingStatus {
        let m = &state.metrics;
        let total = m.pages_total as usize;
        if total == 0 {
            return ProcessingStatus::Initializing;
        }
        let eta = m
            .eta_seconds
            .map(|s| human_duration(Duration::from_secs(s as u64)));

        match m.mode {
            ProgressMode::NoLayout => ProcessingStatus::NoLayoutProgress {
                rendered: m.rendered as usize,
                encoded: m.encoded as usize,
                total,
                eta,
            },
            ProgressMode::Layout => ProcessingStatus::LayoutProgress {
                rendered: m.rendered as usize,
                detected: m.detected as usize,
                encoded: m.encoded as usize,
                total,
                enable_layout_detection: m.enable_layout_detection,
                eta,
            },
            ProgressMode::Margin => ProcessingStatus::MarginProgress {
                pass1_rendered: m.rendered as usize,
                pass1_detected: m.detected as usize,
                pass2_processed: m.encoded as usize,
                total,
                enable_layout_detection: m.enable_layout_detection,
                eta,
            },
            ProgressMode::HeavySequential => ProcessingStatus::NoLayoutProgress {
                rendered: m.rendered as usize,
                encoded: m.encoded as usize,
                total,
                eta,
            },
            ProgressMode::Reflow => ProcessingStatus::ReflowProgress {
                stage: ReflowStage::OutputPages,
                current: m.encoded as usize,
                total,
                eta,
            },
            ProgressMode::Epub => ProcessingStatus::EpubProgress {
                rendered: m.rendered as usize,
                detected: m.detected as usize,
                ocr: m.encoded as usize,
                total,
                eta,
            },
            ProgressMode::Unknown => ProcessingStatus::Initializing,
        }
    }

    pub(crate) fn current_metrics(&self) -> ProgressMetrics {
        let state = self.state.lock().unwrap();
        state.metrics
    }

    pub fn publish_layout_progress(
        &self,
        rendered: usize,
        detected: usize,
        encoded: usize,
        total: usize,
    ) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_rendered = state.metrics.rendered;
        let old_detected = state.metrics.detected;
        let old_encoded = state.metrics.encoded;

        state.metrics.pages_total = total as u32;
        // Stages run concurrently and late callbacks carry older snapshots; .max keeps every counter monotonic.
        state.metrics.rendered = state.metrics.rendered.max(rendered as u32);
        state.metrics.detected = state.metrics.detected.max(detected as u32);
        state.metrics.encoded = state.metrics.encoded.max(encoded as u32);

        if state.metrics.is_djvu {
            state.metrics.rendered = state.metrics.rendered.min(state.metrics.detected);
        }

        self.ensure_started_nolock(&mut state, rendered > 0 || detected > 0 || encoded > 0);
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change = state.metrics.rendered != old_rendered
            || state.metrics.detected != old_detected
            || state.metrics.encoded != old_encoded
            || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());

        let status = self.get_current_progress_status_nolock(&state);
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn publish_epub_progress(
        &self,
        rendered: usize,
        detected: usize,
        ocr: usize,
        total: usize,
    ) {
        self.publish_layout_progress(rendered, detected, ocr, total);
    }

    pub fn publish_no_layout_progress(&self, processed: usize, total: usize) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_encoded = state.metrics.encoded;

        state.metrics.pages_total = total as u32;
        let processed = processed as u32;
        state.metrics.rendered = state.metrics.rendered.max(processed);
        state.metrics.detected = state.metrics.detected.max(processed);
        state.metrics.encoded = state.metrics.encoded.max(processed);

        self.ensure_started_nolock(&mut state, processed > 0);
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change =
            state.metrics.encoded != old_encoded || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());

        let status = self.get_current_progress_status_nolock(&state);
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn publish_no_layout_render_progress(&self, rendered: usize, total: usize) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_rendered = state.metrics.rendered;

        state.metrics.pages_total = total as u32;
        state.metrics.rendered = state.metrics.rendered.max(rendered as u32);

        self.ensure_started_nolock(&mut state, rendered > 0);
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change =
            state.metrics.rendered != old_rendered || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());

        let status = self.get_current_progress_status_nolock(&state);
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn publish_margin_progress(
        &self,
        pass1_rendered: usize,
        pass1_detected: usize,
        pass2_processed: usize,
        total: usize,
    ) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_rendered = state.metrics.rendered;
        let old_detected = state.metrics.detected;
        let old_encoded = state.metrics.encoded;

        state.metrics.pages_total = total as u32;
        state.metrics.rendered = state.metrics.rendered.max(pass1_rendered as u32);
        state.metrics.detected = state.metrics.detected.max(pass1_detected as u32);
        state.metrics.encoded = state.metrics.encoded.max(pass2_processed as u32);

        self.ensure_started_nolock(
            &mut state,
            pass1_rendered > 0 || pass1_detected > 0 || pass2_processed > 0,
        );
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change = state.metrics.rendered != old_rendered
            || state.metrics.detected != old_detected
            || state.metrics.encoded != old_encoded
            || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());

        let status = self.get_current_progress_status_nolock(&state);
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn publish_heavy_processing_progress(
        &self,
        current: usize,
        total: usize,
        processed_pages: Option<usize>,
    ) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_encoded = state.metrics.encoded;

        state.metrics.pages_total = total as u32;

        let completed = current as u32;
        state.metrics.rendered = state.metrics.rendered.max(completed);
        state.metrics.detected = state.metrics.detected.max(completed);
        state.metrics.encoded = state.metrics.encoded.max(completed);

        if let Some(pages_completed) = processed_pages {
            let page_count = pages_completed as u32;
            state.metrics.encoded = state.metrics.encoded.max(page_count);
            if state.metrics.encoded > state.metrics.rendered {
                state.metrics.rendered = state.metrics.encoded;
            }
            if state.metrics.encoded > state.metrics.detected {
                state.metrics.detected = state.metrics.encoded;
            }
        }

        self.ensure_started_nolock(&mut state, completed > 0);
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change =
            state.metrics.encoded != old_encoded || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());

        let status = self.get_current_progress_status_nolock(&state);
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn publish_reflow_progress(&self, stage: ReflowStage, current: usize, total: usize) {
        let Some(mut state) = self.running_state() else {
            return;
        };

        let old_encoded = state.metrics.encoded;
        let old_total = state.metrics.pages_total;
        let old_mode = state.metrics.mode;
        let phase_changed = state.reflow_stage != Some(stage);
        state.reflow_stage = Some(stage);
        if phase_changed {
            state.start_time = None;
            state.metrics.eta_seconds = None;
        }

        state.metrics.mode = ProgressMode::Reflow;
        state.metrics.pages_total = total as u32;
        let current = current.min(total) as u32;
        match stage {
            ReflowStage::SourceAnalysis => {
                state.metrics.rendered = current;
                state.metrics.detected = current;
                state.metrics.encoded = current;
            }
            ReflowStage::Compose => {
                state.metrics.rendered = 0;
                state.metrics.detected = 0;
                state.metrics.encoded = 0;
            }
            ReflowStage::OutputPages => {
                state.metrics.rendered = current;
                state.metrics.detected = current;
                state.metrics.encoded = current;
            }
        }

        self.ensure_started_nolock(&mut state, current > 0);
        self.compute_eta_nolock(&mut state);

        let is_meaningful_change = state.metrics.encoded != old_encoded
            || state.metrics.pages_total != old_total
            || state.metrics.mode != old_mode
            || phase_changed
            || state.last_update.is_none();

        if !is_meaningful_change {
            return;
        }

        if !phase_changed && !self.should_send_update(&state) {
            return;
        }

        state.last_update = Some(Instant::now());
        let eta = state
            .metrics
            .eta_seconds
            .map(|s| human_duration(Duration::from_secs(s as u64)));
        let status = ProcessingStatus::ReflowProgress {
            stage,
            current: current as usize,
            total,
            eta,
        };
        let metrics = state.metrics;
        self.send_update_nolock(status, metrics);
    }

    pub fn update(&self, status: ProcessingStatus) {
        let Some(state) = self.running_state() else {
            return;
        };
        self.send_update_nolock(status, state.metrics);
    }

    // Caller holds the tracker lock, so no snapshot overtakes or follows a terminal event.
    fn send_update_nolock(&self, status: ProcessingStatus, metrics: ProgressMetrics) {
        if let Err(error) = self.sender.send(ProgressUpdate::Status {
            task_id: self.task_id,
            status,
            metrics: Some(metrics),
        }) {
            eprintln!("warning: failed to send progress update: {error}");
        }
    }

    pub fn finish(&self, message: &str) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.lifecycle = TrackerLifecycle::Completed;
        let total = state.metrics.pages_total;
        state.metrics.rendered = total;
        state.metrics.detected = total;
        state.metrics.encoded = total;
        state.metrics.eta_seconds = None;
        let _ = self.sender.send(ProgressUpdate::Completed {
            task_id: self.task_id,
            message: message.to_owned(),
            metrics: Some(state.metrics),
        });
    }

    pub fn finish_with_error(&self, error: anyhow::Error) {
        let Some(mut state) = self.running_state() else {
            return;
        };
        state.lifecycle = TrackerLifecycle::Failed;
        state.metrics.eta_seconds = None;
        let _ = self.sender.send(ProgressUpdate::Error {
            task_id: self.task_id,
            error: error.to_string(),
            metrics: Some(state.metrics),
        });
    }
}

#[derive(Clone)]
pub struct ProgressManager {
    sender: Sender<ProgressUpdate>,
    receiver: Receiver<ProgressUpdate>,
    next_task_id: Arc<Mutex<u64>>,
}

impl ProgressManager {
    pub fn new() -> Self {
        let (sender, receiver) = flume::unbounded();
        Self {
            sender,
            receiver,
            next_task_id: Arc::new(Mutex::new(1)),
        }
    }

    pub fn create_tracker(&self) -> ProgressTracker {
        let task_id = {
            let mut guard = self.next_task_id.lock().unwrap();
            let current = *guard;
            *guard += 1;
            current
        };

        ProgressTracker::new(task_id, self.sender.clone())
    }

    pub fn subscribe(&self) -> Receiver<ProgressUpdate> {
        self.receiver.clone()
    }
}

struct ProcessingJob {
    input_path: PathBuf,
    output_path: PathBuf,
    config: crate::PipelineConfig,
    tracker: ProgressTracker,
    shutdown_rx: tokio::sync::broadcast::Receiver<ShutdownSignal>,
}

impl ProcessingJob {
    async fn run(self) {
        let tracker = self.tracker.clone();
        let task_id = tracker.task_id();

        tracker.set_update_throttle(100);

        match process_file_with_tracker(
            self.input_path,
            self.output_path,
            self.config,
            tracker.clone(),
            self.shutdown_rx,
        )
        .await
        {
            Ok(message) => tracker.finish(&message),
            Err(error) => tracker.finish_with_error(error),
        }

        clear_cancel_sender(task_id);
    }
}

struct ProcessingQueue {
    queue: Mutex<VecDeque<ProcessingJob>>,
    notify: Notify,
}

impl ProcessingQueue {
    fn new() -> Arc<Self> {
        let queue = Arc::new(Self {
            queue: Mutex::new(VecDeque::new()),
            notify: Notify::new(),
        });
        let worker = queue.clone();
        std::thread::spawn(move || {
            let runtime = crate::runtime_stats::build_control_runtime()
                .expect("failed to create processing queue runtime");
            runtime.block_on(async move {
                worker.worker_loop().await;
            });
        });
        queue
    }

    fn enqueue(&self, job: ProcessingJob) {
        {
            let mut guard = self.queue.lock().expect("processing queue mutex poisoned");
            guard.push_back(job);
        }
        self.notify.notify_one();
    }

    fn cancel_queued(&self, task_id: u64) -> bool {
        let mut guard = self.queue.lock().expect("processing queue mutex poisoned");
        if let Some(pos) = guard.iter().position(|j| j.tracker.task_id() == task_id) {
            let job = guard.remove(pos).expect("queue removal failed");
            clear_cancel_sender(task_id);
            job.tracker
                .finish_with_error(anyhow::anyhow!("Operation aborted"));
            true
        } else {
            false
        }
    }

    fn cancel_all_queued(&self) -> usize {
        let mut guard = self.queue.lock().expect("processing queue mutex poisoned");
        let jobs = guard.drain(..).collect::<Vec<_>>();
        let count = jobs.len();
        drop(guard);
        for job in jobs {
            clear_cancel_sender(job.tracker.task_id());
            job.tracker
                .finish_with_error(anyhow::anyhow!("Operation aborted"));
        }
        count
    }

    async fn worker_loop(self: Arc<Self>) {
        loop {
            let job_opt = {
                let mut guard = self.queue.lock().expect("processing queue mutex poisoned");
                guard.pop_front()
            };

            if let Some(job) = job_opt {
                job.run().await;
            } else {
                self.notify.notified().await;
            }
        }
    }
}

static PROGRESS_MANAGER: std::sync::OnceLock<ProgressManager> = std::sync::OnceLock::new();
static PROCESSING_QUEUE: std::sync::OnceLock<Arc<ProcessingQueue>> = std::sync::OnceLock::new();
static CANCEL_REGISTRY: std::sync::OnceLock<
    Mutex<HashMap<u64, broadcast::Sender<ShutdownSignal>>>,
> = std::sync::OnceLock::new();
static TERMINATION_REQUESTED: AtomicBool = AtomicBool::new(false);
static TERMINATION_SIGNAL_PENDING: AtomicBool = AtomicBool::new(false);
static TERMINATION_HANDLER_INSTALLED: std::sync::Once = std::sync::Once::new();

pub fn get_progress_manager() -> &'static ProgressManager {
    PROGRESS_MANAGER.get_or_init(ProgressManager::new)
}

fn get_processing_queue() -> &'static Arc<ProcessingQueue> {
    PROCESSING_QUEUE.get_or_init(ProcessingQueue::new)
}

fn get_cancel_registry() -> &'static Mutex<HashMap<u64, broadcast::Sender<ShutdownSignal>>> {
    CANCEL_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn register_cancel_sender(task_id: u64, sender: broadcast::Sender<ShutdownSignal>) {
    let mut reg = get_cancel_registry()
        .lock()
        .expect("cancel registry poisoned");
    reg.insert(task_id, sender);
}

pub fn clear_cancel_sender(task_id: u64) {
    let mut reg = get_cancel_registry()
        .lock()
        .expect("cancel registry poisoned");
    reg.remove(&task_id);
}

pub fn cancel_task(task_id: u64) -> bool {
    let sent_signal = {
        let reg = get_cancel_registry()
            .lock()
            .expect("cancel registry poisoned");
        if let Some(sender) = reg.get(&task_id) {
            let _ = sender.send(ShutdownSignal {
                reason: crate::ShutdownReason::UserCancellation,
                message: Some("Processing cancelled by user".to_string()),
            });
            true
        } else {
            false
        }
    };

    // Registry first, then queue: a job moving queued->running between the two checks would otherwise be missed.
    let removed_from_queue = get_processing_queue().cancel_queued(task_id);

    sent_signal || removed_from_queue
}

pub fn termination_requested() -> bool {
    TERMINATION_REQUESTED.load(AtomicOrdering::Acquire)
}

pub fn cancellation_checkpoint(stage: &str) -> anyhow::Result<()> {
    if termination_requested() {
        anyhow::bail!("Processing cancelled {stage}");
    }
    Ok(())
}

pub fn request_global_shutdown(message: &str) -> usize {
    TERMINATION_REQUESTED.store(true, AtomicOrdering::Release);
    let senders = {
        let registry = get_cancel_registry()
            .lock()
            .expect("cancel registry poisoned");
        registry.values().cloned().collect::<Vec<_>>()
    };
    for sender in &senders {
        let _ = sender.send(ShutdownSignal {
            reason: crate::ShutdownReason::UserCancellation,
            message: Some(message.to_string()),
        });
    }
    senders.len() + get_processing_queue().cancel_all_queued()
}

#[cfg(unix)]
extern "C" fn mark_termination_signal(_signal: libc::c_int) {
    TERMINATION_REQUESTED.store(true, AtomicOrdering::Release);
    TERMINATION_SIGNAL_PENDING.store(true, AtomicOrdering::Release);
}

#[cfg(windows)]
unsafe extern "system" fn mark_console_termination(control_type: u32) -> windows_core::BOOL {
    use windows::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT,
    };

    if matches!(
        control_type,
        CTRL_C_EVENT
            | CTRL_BREAK_EVENT
            | CTRL_CLOSE_EVENT
            | CTRL_LOGOFF_EVENT
            | CTRL_SHUTDOWN_EVENT
    ) {
        TERMINATION_REQUESTED.store(true, AtomicOrdering::Release);
        TERMINATION_SIGNAL_PENDING.store(true, AtomicOrdering::Release);
        true.into()
    } else {
        false.into()
    }
}

pub fn install_termination_handler() {
    #[cfg(unix)]
    TERMINATION_HANDLER_INSTALLED.call_once(|| {
        // SAFETY: `mark_termination_signal` is an async-signal-safe handler that only
        // stores to a lock-free atomic.
        unsafe {
            let handler = mark_termination_signal as *const () as libc::sighandler_t;
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
        }
        spawn_termination_bridge();
    });

    #[cfg(windows)]
    TERMINATION_HANDLER_INSTALLED.call_once(|| {
        // SAFETY: the callback only performs lock-free atomic stores and stays
        // registered for the lifetime of the process.
        unsafe {
            let _ = windows::Win32::System::Console::SetConsoleCtrlHandler(
                Some(mark_console_termination),
                true,
            );
        }
        spawn_termination_bridge();
    });
}

#[cfg(any(unix, windows))]
fn spawn_termination_bridge() {
    std::thread::Builder::new()
        .name("lege-signal".to_string())
        .spawn(|| {
            loop {
                if TERMINATION_SIGNAL_PENDING.swap(false, AtomicOrdering::AcqRel) {
                    let _ = request_global_shutdown("Processing cancelled by shutdown signal");
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        })
        .expect("failed to spawn termination bridge");
}

pub fn install_sigterm_handler() {
    install_termination_handler();
}

pub fn spawn_file_processing_task(
    input_path: PathBuf,
    output_path: PathBuf,
    config: crate::PipelineConfig,
) -> u64 {
    let manager = get_progress_manager();
    let tracker = manager.create_tracker();
    let task_id = tracker.task_id();
    let (shutdown_tx, shutdown_rx) = tokio::sync::broadcast::channel(1);
    // Register before enqueueing, or a cancel landing between pop and run() registration is lost.
    register_cancel_sender(task_id, shutdown_tx);

    let job = ProcessingJob {
        input_path,
        output_path,
        config,
        tracker,
        shutdown_rx,
    };
    get_processing_queue().enqueue(job);

    task_id
}

async fn process_file_with_tracker(
    input_path: PathBuf,
    output_path: PathBuf,
    config: crate::PipelineConfig,
    tracker: ProgressTracker,
    mut shutdown_rx: tokio::sync::broadcast::Receiver<crate::ShutdownSignal>,
) -> Result<String> {
    if let Ok(signal) = shutdown_rx.try_recv() {
        return Err(anyhow::anyhow!(
            "Processing cancelled before startup: {:?}",
            signal
        ));
    }

    tracker.update(ProcessingStatus::Initializing);

    crate::debug_log::clear_debug_log();

    if let Err(e) = unified_dependency_preflight(&config) {
        return Err(e);
    }

    let mode = if config.text_format() == "epub" {
        ProgressMode::Epub
    } else if config.margin_settings() != crate::margin::MarginSettings::None {
        ProgressMode::Margin
    } else if config.enable_layout_detection() {
        ProgressMode::Layout
    } else {
        ProgressMode::NoLayout
    };
    tracker.set_mode_enum(mode);
    tracker.set_output_is_djvu(config.text_format() == "djvu");

    tracker.set_feature_flags(config.enable_layout_detection());

    if config.flatten().is_some() && config.text_format() != "epub" && !config.enable_reflow() {
        let (done, finished) = tokio::sync::oneshot::channel();
        let job_tracker = tracker.clone();
        let job_output = output_path.clone();
        std::thread::Builder::new()
            // Own thread: the image pipeline drives its own control runtime when not started inside one.
            .name("lege-flatten-pdf".into())
            .spawn(move || {
                let _ = done.send(crate::pnginference::run_flattened_pdf_mode_with_config(
                    input_path,
                    job_output,
                    config,
                    Some(job_tracker),
                ));
            })
            .context("failed to start the flatten job")?;
        finished
            .await
            .map_err(|_| anyhow::anyhow!("the flatten job ended without a result"))??;
        return Ok(format!(
            "Successfully processed flattened pages to {}",
            output_path.display()
        ));
    }

    let pdf_bytes = crate::pipeline::config::read_pdf_file(&input_path)
        .with_context(|| format!("Failed to read input PDF: {}", input_path.display()))?;
    let pipeline = crate::ProcessingPipeline::from_shared_bytes(pdf_bytes, config.clone())?;

    let doc_pages = pipeline.get_page_count();
    let intended_pages = config
        .page_range()
        .map(|r| r.page_count())
        .unwrap_or(doc_pages);
    let total_pages = intended_pages.min(doc_pages).max(1);
    tracker.set_total_pages(total_pages);

    pipeline
        .process_document_dag(&output_path, &tracker, shutdown_rx, |_current, _total| {})
        .await?;

    if config.text_format() != "djvu" {
        tracker.update(ProcessingStatus::AssemblingOutput);
    }
    Ok(format!(
        "Successfully processed {} pages to {}",
        total_pages,
        output_path.display()
    ))
}

fn human_duration(d: Duration) -> String {
    let secs = d.as_secs();
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{}h{:02}m{:02}s", h, m, s)
    } else if m > 0 {
        format!("{:02}m{:02}s", m, s)
    } else {
        format!("{:02}s", s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn publish_every_page_after(barrier: &std::sync::Barrier, tracker: &ProgressTracker) {
        barrier.wait();
        for current in 1..=50 {
            tracker.publish_no_layout_progress(current, 50);
        }
    }

    #[test]
    fn lifecycle_progress_has_exactly_one_terminal_event_and_no_later_status() {
        for fail in [false, true] {
            let (sender, receiver) = flume::unbounded();
            let tracker = ProgressTracker::new(1, sender);
            tracker.set_total_pages(50);
            tracker.set_update_throttle(0);
            let barrier = Arc::new(std::sync::Barrier::new(5));
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    let tracker = tracker.clone();
                    let barrier = barrier.clone();
                    scope.spawn(move || publish_every_page_after(&barrier, &tracker));
                }
                barrier.wait();
                if fail {
                    tracker.finish_with_error(anyhow::anyhow!("failed"));
                } else {
                    tracker.finish("done");
                }
            });
            let terminal_metrics = tracker.current_metrics();
            tracker.publish_no_layout_progress(999, 999);
            tracker.set_total_pages(999);
            tracker.update(ProcessingStatus::Initializing);
            tracker.finish("duplicate");
            tracker.finish_with_error(anyhow::anyhow!("duplicate"));
            assert_eq!(tracker.current_metrics(), terminal_metrics);
            let events: Vec<_> = receiver.try_iter().collect();
            assert!(matches!(
                events.last(),
                Some(ProgressUpdate::Completed { .. } | ProgressUpdate::Error { .. })
            ));
            assert_eq!(
                events
                    .iter()
                    .filter(|event| !matches!(event, ProgressUpdate::Status { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn lifecycle_reflow_phase_changes_bypass_throttling_even_with_equal_counts() {
        let (sender, receiver) = flume::unbounded();
        let tracker = ProgressTracker::new(1, sender);
        tracker.set_update_throttle(60_000);
        let phases = [
            ReflowStage::SourceAnalysis,
            ReflowStage::Compose,
            ReflowStage::OutputPages,
        ];
        for phase in phases {
            tracker.publish_reflow_progress(phase, 0, 10);
        }
        tracker.publish_reflow_progress(ReflowStage::OutputPages, 0, 10);
        let observed: Vec<_> = receiver
            .try_iter()
            .map(|event| match event {
                ProgressUpdate::Status {
                    status: ProcessingStatus::ReflowProgress { stage, .. },
                    ..
                } => stage,
                event => panic!("unexpected event: {event:?}"),
            })
            .collect();
        assert_eq!(observed, phases);
    }

    fn tracker() -> ProgressTracker {
        let (sender, _receiver) = flume::unbounded();
        ProgressTracker::new(1, sender)
    }

    #[test]
    fn no_layout_render_progress_does_not_advance_encode_counter() {
        let tracker = tracker();
        tracker.set_mode_enum(ProgressMode::NoLayout);

        tracker.publish_no_layout_render_progress(12, 20);
        let metrics = tracker.current_metrics();

        assert_eq!(metrics.rendered, 12);
        assert_eq!(metrics.encoded, 0);

        tracker.publish_no_layout_progress(3, 20);
        let metrics = tracker.current_metrics();

        assert_eq!(metrics.rendered, 12);
        assert_eq!(metrics.encoded, 3);
    }

    #[test]
    fn stage_counters_do_not_decrement_from_stale_updates() {
        let tracker = tracker();
        tracker.set_mode_enum(ProgressMode::Layout);

        tracker.publish_layout_progress(10, 8, 6, 20);
        tracker.publish_layout_progress(7, 9, 4, 20);
        let metrics = tracker.current_metrics();

        assert_eq!(metrics.rendered, 10);
        assert_eq!(metrics.detected, 9);
        assert_eq!(metrics.encoded, 6);
    }

    #[test]
    fn finish_marks_pages_complete() {
        let tracker = tracker();
        tracker.set_total_pages(20);
        tracker.set_feature_flags(false);

        tracker.finish("done");
        let metrics = tracker.current_metrics();

        assert_eq!(metrics.rendered, 20);
        assert_eq!(metrics.encoded, 20);
    }

    #[test]
    fn epub_progress_reports_ocr_instead_of_encode() {
        let (sender, receiver) = flume::unbounded();
        let tracker = ProgressTracker::new(1, sender);
        tracker.set_mode_enum(ProgressMode::Epub);

        tracker.publish_epub_progress(3, 2, 1, 5);

        let update = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("progress update should be sent");
        let ProgressUpdate::Status {
            status, metrics, ..
        } = update
        else {
            panic!("expected status update");
        };
        assert_eq!(metrics.expect("metrics").mode, ProgressMode::Epub);

        let ProcessingStatus::EpubProgress {
            rendered,
            detected,
            ocr,
            total,
            ..
        } = status
        else {
            panic!("expected EPUB progress status");
        };
        assert_eq!((rendered, detected, ocr, total), (3, 2, 1, 5));

        let (_title, _render_line, ocr_line) = ProcessingStatus::EpubProgress {
            rendered,
            detected,
            ocr,
            total,
            eta: None,
        }
        .to_cli_display_lines();
        assert!(ocr_line.contains("OCR"));
        assert!(!ocr_line.contains("Encode"));
    }

    #[test]
    fn cancellation_sender_is_live_before_a_job_starts() {
        let task_id = u64::MAX - 17;
        let (sender, mut receiver) = tokio::sync::broadcast::channel(1);
        register_cancel_sender(task_id, sender);

        assert!(cancel_task(task_id));
        let signal = receiver.try_recv().expect("queued cancellation signal");
        assert_eq!(signal.reason, crate::ShutdownReason::UserCancellation);

        clear_cancel_sender(task_id);
    }
}

fn unified_dependency_preflight(config: &crate::PipelineConfig) -> Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let missing: Vec<String> = Vec::new();
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let mut missing: Vec<String> = Vec::new();

    if config.enable_ocr() {
        #[cfg(lege_paddle_ocr)]
        lege_ocr::engine_paddle::PaddleOcrEngine::preflight_embedded().map_err(|e| {
            anyhow::anyhow!(
                "PaddleOCR could not start on this system. OCR processing was not started.\n{e:#}"
            )
        })?;

        #[cfg(all(
            any(target_os = "linux", target_os = "macos"),
            feature = "tesseract-ocr",
            not(feature = "paddle-ocr")
        ))]
        if let Err(e) = crate::ocr::check_tesseract_availability_for_language(config.ocr_language())
        {
            return Err(anyhow::anyhow!(
                "Missing OCR language data '{}.traineddata': {}",
                config.ocr_language(),
                e
            ));
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        if crate::is_ocr_available() == false {
            missing.push("tesseract".to_string());
        }
    }

    if config.text_format() == "djvu" {
        let temp_dir = crate::app_dirs::djvu_base_dir();
        let djvu_cfg = crate::djvu::DjvuConfig {
            work_dir: temp_dir,
            ..Default::default()
        };
        let orchestrator = crate::djvu::DjvuOrchestrator::new(djvu_cfg).map_err(|e| {
            anyhow::anyhow!(
                "DjVu output was selected, but the DjVu encoder could not be initialized: {e}"
            )
        })?;
        orchestrator
            .preflight_check(config.enable_ocr())
            .map_err(|e| {
                anyhow::anyhow!("DjVu output was selected, but native encoder setup failed.\n{e}")
            })?;
    }

    if !missing.is_empty() {
        return Err(anyhow::anyhow!(
            "Missing required component(s): {} (install or bundle before processing)",
            missing.join(", ")
        ));
    }
    Ok(())
}
