use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

use anyhow::Result;

use crate::models::{
    CompressionType, CoverImageType, ImageProcessingType, OcrMode, OutputFormat, PageTreatment,
    ProcessingOptions,
};

#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
pub enum WorkerProgressMode {
    Unknown,
    NoLayout,
    Layout,
    Margin,
    HeavySequential,
    Reflow,
    Epub,
}

impl Default for WorkerProgressMode {
    fn default() -> Self {
        Self::Unknown
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
pub struct WorkerProgressMetrics {
    pub pages_total: u32,
    pub rendered: u32,
    pub detected: u32,
    pub encoded: u32,
    pub mode: WorkerProgressMode,
    pub is_djvu: bool,
    pub enable_layout_detection: bool,
    pub eta_seconds: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkerProcessingStatus {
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
        stage: WorkerReflowStage,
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

#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerReflowStage {
    SourceAnalysis,
    Compose,
    OutputPages,
}

impl WorkerProcessingStatus {
    pub fn gui_detail(&self) -> Option<String> {
        use crate::gui_text::tr;
        match self {
            Self::Initializing => Some(tr("phase_preparing").into()),
            Self::AssemblingOutput => Some(tr("phase_assembling").into()),
            Self::MarginPass1Analyzing => Some(tr("phase_margins").into()),
            Self::Complete { message } => Some(message.clone()),
            Self::Error { error } => Some(error.clone()),
            Self::PipelineMessage { message, .. } => Some(message.clone()),
            Self::ReflowProgress { .. }
            | Self::EpubProgress { .. }
            | Self::LayoutProgress { .. }
            | Self::NoLayoutProgress { .. }
            | Self::MarginProgress { .. } => Some(String::new()),
            Self::PdfAppend { .. }
            | Self::PdfAppendMargin { .. }
            | Self::FootnotesDetected { .. }
            | Self::MarginAnalysisSummary { .. }
            | Self::OcrLayerDetected { .. } => None,
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerProgressUpdate {
    Status {
        task_id: u64,
        status: WorkerProcessingStatus,
        metrics: Option<WorkerProgressMetrics>,
    },
    Completed {
        task_id: u64,
        message: String,
        metrics: Option<WorkerProgressMetrics>,
    },
    Error {
        task_id: u64,
        error: String,
        metrics: Option<WorkerProgressMetrics>,
    },
}

impl WorkerProgressUpdate {
    pub fn with_task_id(self, new_id: u64) -> Self {
        match self {
            Self::Status {
                status, metrics, ..
            } => Self::Status {
                task_id: new_id,
                status,
                metrics,
            },
            Self::Completed {
                message, metrics, ..
            } => Self::Completed {
                task_id: new_id,
                message,
                metrics,
            },
            Self::Error { error, metrics, .. } => Self::Error {
                task_id: new_id,
                error,
                metrics,
            },
        }
    }
}

pub fn gui_options_to_cli_args(
    input_path: &PathBuf,
    output_path: &PathBuf,
    options: &ProcessingOptions,
    gui_worker: bool,
) -> Vec<OsString> {
    let mut normalized_options = options.clone();
    normalized_options.normalize_processing_dependencies();
    let options = &normalized_options;
    let mut args: Vec<OsString> = Vec::new();

    if gui_worker {
        args.push("--gui-worker".into());
    }
    args.push(input_path.as_os_str().into());
    args.push("--output".into());
    args.push(output_path.as_os_str().into());

    let text_format = options.effective_text_format();
    args.push("--text-format".into());
    args.push(text_format.into());

    if options.make_epub_also && !matches!(options.output_format, OutputFormat::Epub) {
        args.push("--epub-sidecar-output".into());
        args.push(output_path.with_extension("epub").as_os_str().into());
    }

    push_cover_args(&mut args, options);

    if !options.layout_analysis {
        args.push("--no-layout".into());
    }
    if options.layout_analysis
        && let Some(ref pages) = options.layout_exclusion_pages
        && !pages.trim().is_empty()
    {
        args.push("--exclude-layout".into());
        args.push(pages.trim().into());
    }

    push_ocr_args(&mut args, options);

    if options.reflow {
        args.push("--reflow".into());
    }

    push_image_args(&mut args, options);
    push_quality_args(&mut args, options);
    push_margin_args(&mut args, options);

    match options.page_treatment() {
        PageTreatment::Preserved => args.push("--preserve".into()),
        PageTreatment::Grayscale => args.push("--grayscale".into()),
        PageTreatment::Binarized => args.extend([
            // Named so truetyping stays bilevel; without it the worker renders truetyping text in grayscale.
            "--binarization".into(),
            if options.fast_binarization {
                "fast"
            } else {
                "model"
            }
            .into(),
        ]),
    }
    if options.page_treatment() != PageTreatment::Grayscale
        && let Some(weight) = options.text_weight
    {
        args.push("--text-weight".into());
        args.push(weight.to_string().into());
    }
    if options.flatten_pages {
        args.push("--flatten".into());
    }

    if let Some(height) = options.target_height {
        // Explicit flag: a trailing positional below 500 parses as a page number (a stale preset "300" became range 300-300).
        args.push("--target-height".into());
        args.push(OsString::from(height.to_string()));
        if let Some(width) = options.target_width.filter(|_| !options.crop_free_aspect) {
            args.push("--target-width".into());
            args.push(OsString::from(width.to_string()));
        }
    }

    if let Some(ref range) = options.page_range
        && !range.trim().is_empty()
    {
        args.push(OsString::from(range.as_str()));
    }

    args
}

fn push_cover_args(args: &mut Vec<OsString>, options: &ProcessingOptions) {
    let preserve_cover = options.original_cover
        && !options.no_front_cover
        && !matches!(options.cover_image_type, CoverImageType::None);
    let cover_format = match (&options.cover_image_type, preserve_cover) {
        (_, false) | (CoverImageType::None, _) => "none",
        (CoverImageType::Jpeg, true) => "jpeg",
        (CoverImageType::Jpeg2000, true) => "jp2",
    };
    if !matches!(
        options.output_format,
        OutputFormat::Pdf | OutputFormat::Djvu
    ) {
        return;
    }
    args.push("--cover-format".into());
    args.push(cover_format.into());
    if !preserve_cover {
        args.push("--no-cover".into());
    }
}

fn push_ocr_args(args: &mut Vec<OsString>, options: &ProcessingOptions) {
    if !options.use_ocr {
        args.push("--no-ocr".into());
        return;
    }
    args.push("--ocr-mode".into());
    args.push(
        match options.ocr_mode {
            OcrMode::Fast => "fast",
            OcrMode::Thorough => "best",
        }
        .into(),
    );
    args.push("--auto-toc".into());
}

fn push_image_args(args: &mut Vec<OsString>, options: &ProcessingOptions) {
    let use_jbig2_halftone = matches!(options.output_format, OutputFormat::Pdf)
        && options.layout_analysis
        && options.uses_jbig2_halftone_images();
    if use_jbig2_halftone {
        args.push("--halftone".into());
    } else if matches!(options.image_processing_type, ImageProcessingType::Dithered)
        && options.layout_analysis
    {
        args.push("--dither".into());
    }
}

fn push_quality_args(args: &mut Vec<OsString>, options: &ProcessingOptions) {
    if options.jpeg_compat {
        args.push("--jpeg-compat".into());
    }
    if options.symbol_mode
        && matches!(options.output_format, OutputFormat::Pdf)
        && !options.jpeg_compat
        && !options.grayscale_mode
        && matches!(options.compression_type, CompressionType::Jbig2)
    {
        args.push("--sym-unify".into());
    }
    if options.high_quality_output {
        args.push("--high-quality".into());
    }
    if options.invert_input {
        args.push("--invert".into());
    }
}

fn push_margin_args(args: &mut Vec<OsString>, options: &ProcessingOptions) {
    if options.center_margins {
        args.push("--center-margins".into());
    } else if options.crop_margins {
        args.push("--crop-margins".into());
    }
    if options.crop_margins || options.crop_free_aspect {
        args.push("--crop-free-aspect".into());
    }
    if options.crop_footnotes {
        args.push("--force-crop".into());
    }
}

// Only the owner thread signals the OS process, so a delayed cancel can never hit a reused PID.
#[derive(Clone)]
pub struct WorkerStop {
    pid: Arc<AtomicU32>,
    sender: flume::Sender<()>,
}

impl WorkerStop {
    pub fn pid(&self) -> u32 {
        self.pid.load(Ordering::Acquire)
    }
    fn request(&self) {
        let _ = self.sender.try_send(());
    }
}

pub enum WorkerHandle {
    Process(WorkerStop),
    Supervisor {
        active: Arc<Mutex<Vec<WorkerStop>>>,
        cancelled: Arc<AtomicBool>,
    },
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.kill();
    }
}

impl WorkerHandle {
    pub fn supervisor(active: Arc<Mutex<Vec<WorkerStop>>>, cancelled: Arc<AtomicBool>) -> Self {
        Self::Supervisor { active, cancelled }
    }
    pub fn pid(&self) -> u32 {
        match self {
            Self::Process(stop) => stop.pid(),
            Self::Supervisor { .. } => 0,
        }
    }
    pub fn stop_handle(&self) -> WorkerStop {
        match self {
            Self::Process(stop) => stop.clone(),
            Self::Supervisor { .. } => unreachable!("only a process has a stop handle"),
        }
    }
    pub fn kill(&mut self) {
        match self {
            Self::Process(stop) => stop.request(),
            Self::Supervisor { active, cancelled } => {
                cancelled.store(true, Ordering::SeqCst);
                for stop in active
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .iter()
                {
                    stop.request();
                }
            }
        }
    }
}

fn wait_for_child(
    child: &mut std::process::Child,
    stop: flume::Receiver<()>,
    deadline: Option<std::time::Instant>,
) -> std::io::Result<std::process::ExitStatus> {
    enum Phase {
        Running,
        Stopping(std::time::Instant),
        Killed,
    }
    let mut phase = Phase::Running;
    let mut timed_out = false;
    loop {
        if let Some(status) = child.try_wait()? {
            return if timed_out {
                Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "worker probe timed out",
                ))
            } else if !matches!(phase, Phase::Running) {
                // A consumed stop request must also suppress the GPU startup retry.
                Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "worker stopped",
                ))
            } else {
                Ok(status)
            };
        }
        timed_out |= deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline);
        let request = timed_out
            || match stop.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(()) => true,
                Err(flume::RecvTimeoutError::Disconnected) => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    true
                }
                Err(flume::RecvTimeoutError::Timeout) => false,
            };
        if timed_out {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        match phase {
            Phase::Running if request => {
                kill_pid(child.id());
                phase = Phase::Stopping(std::time::Instant::now());
            }
            Phase::Stopping(start) if start.elapsed() >= std::time::Duration::from_secs(3) => {
                let _ = child.kill();
                phase = Phase::Killed;
            }
            _ => {}
        }
    }
}

fn kill_pid(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .status();
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGTERM);
    }
}

pub fn append_worker_log(line: &str) {
    use std::io::Write;

    let path = crate::settings::get_worker_log_path();
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.len() > 2 * 1024 * 1024 {
            let _ = std::fs::remove_file(&path);
        }
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        return;
    };
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(file, "[{timestamp}] {line}");
}

fn resolve_cli_path() -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let candidate = dir.join(if cfg!(windows) { "lege.exe" } else { "lege" });
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    Ok(PathBuf::from(if cfg!(windows) {
        "lege.exe"
    } else {
        "lege"
    }))
}

#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
fn macos_bundle_contents_dir(cli_path: &Path) -> Option<PathBuf> {
    let executable_dir = cli_path.parent()?;
    if executable_dir.file_name()?.to_str()? != "MacOS" {
        return None;
    }
    executable_dir
        .parent()
        .filter(|path| path.file_name().and_then(|name| name.to_str()) == Some("Contents"))
        .map(Path::to_path_buf)
}

fn configure_cli_command(cmd: &mut std::process::Command, cli_path: &Path) {
    if let Some(executable_dir) = cli_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty() && path.is_dir())
    {
        cmd.current_dir(executable_dir);
        if std::env::var_os("LEGE_ASSET_DIR").is_none() {
            cmd.env("LEGE_ASSET_DIR", executable_dir);
        }
    }

    #[cfg(target_os = "macos")]
    if let Some(contents_dir) = macos_bundle_contents_dir(cli_path) {
        let resources_dir = contents_dir.join("Resources");

        cmd.env("LEGE_ASSET_DIR", &resources_dir);
        cmd.env("LEGE_DATA_DIR", &resources_dir);
    }
}

fn append_run_log(path: &std::path::Path, line: &str) {
    use std::io::Write;

    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(file, "[{timestamp}] {line}");
}

pub fn spawn_lege_worker(
    gui_task_id: u64,
    input_path: PathBuf,
    output_path: PathBuf,
    options: &ProcessingOptions,
    events_tx: flume::Sender<WorkerProgressUpdate>,
    log_tx: Option<flume::Sender<String>>,
) -> Result<WorkerHandle> {
    let cli_path = resolve_cli_path()?;
    let cli_args = gui_options_to_cli_args(&input_path, &output_path, options, true);

    let run_log_path =
        lege_ipc::processing_log::run_log_path_for_output(&output_path.to_string_lossy());
    if let Some(parent) = run_log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::remove_file(&run_log_path);

    let spawn_line = format!(
        "task {gui_task_id}: spawning {} {}",
        cli_path.display(),
        cli_args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(" ")
    );
    append_worker_log(&spawn_line);
    append_run_log(&run_log_path, &spawn_line);

    let mut cmd = std::process::Command::new(&cli_path);
    configure_cli_command(&mut cmd, &cli_path);
    cmd.args(&cli_args);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd.spawn().map_err(|e| {
        append_worker_log(&format!(
            "task {gui_task_id}: FAILED to launch lege worker ({}): {e}",
            cli_path.display()
        ));
        anyhow::anyhow!("Failed to launch lege worker ({:?}): {}", cli_path, e)
    })?;

    let allow_retry = cfg!(windows) && lege_ipc::gpu_startup::may_retry(cmd.get_args());
    monitor_worker(
        child,
        allow_retry.then_some(cmd),
        gui_task_id,
        events_tx,
        log_tx,
        run_log_path,
    )
}

enum WorkerProtocolState {
    Starting,
    GpuStartup,
    Streaming,
    Terminal(WorkerProgressUpdate),
}

fn read_worker_protocol(
    stdout: std::process::ChildStdout,
    task_id: u64,
    progress: &flume::Sender<WorkerProgressUpdate>,
) -> std::io::Result<WorkerProtocolState> {
    let mut state = WorkerProtocolState::Starting;
    for line in BufReader::new(stdout).lines() {
        let line = line?;
        let Ok(update) = serde_json::from_str::<WorkerProgressUpdate>(&line) else {
            continue;
        };
        if matches!(state, WorkerProtocolState::Terminal(_)) {
            continue;
        }
        match update {
            WorkerProgressUpdate::Completed { .. } | WorkerProgressUpdate::Error { .. } => {
                state = WorkerProtocolState::Terminal(update.with_task_id(task_id))
            }
            update => {
                state = match &update {
                    WorkerProgressUpdate::Status {
                        status: WorkerProcessingStatus::PipelineMessage { stage, .. },
                        ..
                    } if matches!(state, WorkerProtocolState::Starting)
                        && stage == lege_ipc::GPU_STARTUP_STAGE =>
                    {
                        WorkerProtocolState::GpuStartup
                    }
                    _ => WorkerProtocolState::Streaming,
                };
                let _ = progress.send(update.with_task_id(task_id));
            }
        }
    }
    Ok(state)
}

fn monitor_worker(
    mut child: std::process::Child,
    mut startup_command: Option<std::process::Command>,
    task_id: u64,
    events: flume::Sender<WorkerProgressUpdate>,
    log_tx: Option<flume::Sender<String>>,
    run_log: PathBuf,
) -> Result<WorkerHandle> {
    let pid = Arc::new(AtomicU32::new(child.id()));
    let (stop_tx, stop_rx) = flume::bounded(1);
    let stop = WorkerStop {
        pid: pid.clone(),
        sender: stop_tx,
    };
    std::thread::spawn(move || {
        let mut startup_retry = lege_ipc::gpu_startup::GpuStartupRetry::default();
        let outcome = loop {
            let attempt = wait_for_worker(
                &mut child,
                task_id,
                &events,
                log_tx.clone(),
                &run_log,
                stop_rx.clone(),
            );
            let attempt = match attempt {
                Ok(result) => result,
                Err(error) => {
                    break WorkerProgressUpdate::Error {
                        task_id,
                        error: error.to_string(),
                        metrics: None,
                    };
                }
            };
            if matches!(attempt.protocol, Ok(WorkerProtocolState::GpuStartup))
                && let Ok(exit) = &attempt.exit
                && let Some(cmd) = &mut startup_command
                && matches!(stop_rx.try_recv(), Err(flume::TryRecvError::Empty))
                && let Some(message) = startup_retry.next(cmd, exit.code(), &attempt.startup)
            {
                append_worker_log(&format!("task {task_id}: {message}"));
                append_run_log(&run_log, message);
                let _ = events.send(WorkerProgressUpdate::Status {
                    task_id,
                    status: WorkerProcessingStatus::PipelineMessage {
                        stage: "GPU Warning".into(),
                        message: message.into(),
                    },
                    metrics: None,
                });
                match cmd.spawn() {
                    Ok(next) => {
                        child = next;
                        pid.store(child.id(), Ordering::Release);
                        continue;
                    }
                    Err(error) => {
                        break WorkerProgressUpdate::Error {
                            task_id,
                            error: format!("{message} Worker failed to restart: {error}"),
                            metrics: None,
                        };
                    }
                }
            }
            break attempt.outcome(task_id);
        };
        if let WorkerProgressUpdate::Error { error, .. } = &outcome {
            append_worker_log(&format!("task {task_id}: {error}"));
            append_run_log(&run_log, error);
        }
        let _ = events.send(outcome);
    });
    Ok(WorkerHandle::Process(stop))
}

struct WorkerExit {
    exit: std::io::Result<std::process::ExitStatus>,
    protocol: Result<WorkerProtocolState, String>,
    tail: String,
    startup: lege_ipc::gpu_startup::StartupTrace,
}

fn wait_for_worker(
    child: &mut std::process::Child,
    task_id: u64,
    events: &flume::Sender<WorkerProgressUpdate>,
    log_tx: Option<flume::Sender<String>>,
    run_log: &Path,
    stop_rx: flume::Receiver<()>,
) -> Result<WorkerExit> {
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("worker stdout not piped"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow::anyhow!("worker stderr not piped"))?;
    let progress = events.clone();
    let stdout_thread =
        std::thread::spawn(move || read_worker_protocol(stdout, task_id, &progress));
    let stderr_run_log = run_log.to_owned();
    let stderr_thread = std::thread::spawn(move || {
        let mut tail = VecDeque::with_capacity(50);
        let mut startup = lege_ipc::gpu_startup::StartupTrace::default();
        for line in BufReader::new(stderr)
            .lines()
            .map_while(std::result::Result::ok)
        {
            startup.observe(&line);
            append_worker_log(&format!("task {task_id} stderr: {line}"));
            append_run_log(&stderr_run_log, &format!("stderr: {line}"));
            if tail.len() == 50 {
                tail.pop_front();
            }
            tail.push_back(line.clone());
            if let Some(tx) = &log_tx {
                let _ = tx.send(line);
            }
        }
        (tail, startup)
    });
    let exit = wait_for_child(child, stop_rx, None);
    let protocol = stdout_thread
        .join()
        .map_err(|_| "worker stdout reader panicked".to_string())
        .and_then(|result| result.map_err(|error| format!("worker stdout read failed: {error}")));
    let (tail, startup) = stderr_thread.join().unwrap_or_default();
    let tail = tail.into_iter().collect::<Vec<_>>().join("\n");
    Ok(WorkerExit {
        exit,
        protocol,
        tail,
        startup,
    })
}

impl WorkerExit {
    fn outcome(self, task_id: u64) -> WorkerProgressUpdate {
        let tail = self.tail;
        match (self.exit, self.protocol) {
            (_, Ok(WorkerProtocolState::Terminal(error @ WorkerProgressUpdate::Error { .. }))) => {
                error
            }
            (Ok(status), Ok(WorkerProtocolState::Terminal(completed))) if status.success() => {
                completed
            }
            (exit, protocol) => {
                let mut error = match (exit, protocol) {
                    (Err(error), _) => format!("Failed to wait for worker process: {error}"),
                    (_, Err(error)) => error,
                    (Ok(status), _) => {
                        format!("Worker exited before successful completion with status: {status}")
                    }
                };
                if !tail.trim().is_empty() {
                    error.push_str("\n\nLast worker stderr:\n");
                    error.push_str(tail.trim());
                }
                WorkerProgressUpdate::Error {
                    task_id,
                    error,
                    metrics: None,
                }
            }
        }
    }
}

async fn probe_output(
    mut command: std::process::Command,
    timeout: std::time::Duration,
) -> std::io::Result<std::process::Output> {
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let (owner, stop) = flume::bounded(1);
    let result = tokio::task::spawn_blocking(move || {
        let mut child = command.spawn()?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| std::io::Error::other("probe stdout not piped"))?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or_else(|| std::io::Error::other("probe stderr not piped"))?;
        let read_stdout = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).map(|_| bytes)
        });
        let read_stderr = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes).map(|_| bytes)
        });
        let status = wait_for_child(&mut child, stop, Some(std::time::Instant::now() + timeout));
        let stdout = read_stdout
            .join()
            .map_err(|_| std::io::Error::other("probe stdout reader panicked"));
        let stderr = read_stderr
            .join()
            .map_err(|_| std::io::Error::other("probe stderr reader panicked"));
        Ok(std::process::Output {
            status: status?,
            stdout: stdout??,
            stderr: stderr??,
        })
    })
    .await
    .map_err(|error| std::io::Error::other(format!("probe worker panicked: {error}")))?;
    drop(owner);
    result
}

pub async fn probe_file_json(path: &PathBuf) -> Result<serde_json::Value> {
    let cli_path = resolve_cli_path()?;
    let path = path.clone();
    let path_display = path.display().to_string();

    let mut cmd = std::process::Command::new(&cli_path);
    configure_cli_command(&mut cmd, &cli_path);
    cmd.arg("--probe-json").arg(&path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let output = probe_output(cmd, std::time::Duration::from_secs(30))
        .await
        .map_err(|error| {
            append_worker_log(&format!("probe failed for '{}': {error}", path.display()));
            error
        })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        append_worker_log(&format!(
            "probe FAILED for '{}': status {} {}",
            path_display,
            output.status,
            stderr.trim()
        ));
        anyhow::bail!(
            "Probe failed for '{}': status {}{}{}",
            path_display,
            output.status,
            if stderr.trim().is_empty() { "" } else { "\n" },
            stderr.trim()
        );
    }
    let json: serde_json::Value = serde_json::from_str(stdout.trim()).map_err(|e| {
        anyhow::anyhow!(
            "Probe returned invalid JSON for '{}': {}{}{}",
            path_display,
            e,
            if stderr.trim().is_empty() { "" } else { "\n" },
            stderr.trim()
        )
    })?;
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn gpu_startup_worker_fixture() {
        let Ok(case) = std::env::var("LEGE_TEST_GPU_WORKER") else {
            return;
        };
        use std::io::Write;
        let retry = std::env::var("LEGE_DISABLE_GPU").as_deref() == Ok("1");
        println!();
        if retry {
            assert_eq!(std::env::var("LEGE_GPU_STARTUP_RETRY").as_deref(), Ok("1"));
        }
        if retry && case != "twice" {
            println!(r#"{{"type":"completed","task_id":0,"message":"CPU","metrics":null}}"#);
            return;
        }
        if case == "other-adapter"
            && std::env::var("LEGE_GPU_STARTUP_SKIP").as_deref() == Ok("fedcba0123456789-0")
        {
            assert!(!retry);
            println!(r#"{{"type":"completed","task_id":0,"message":"GPU","metrics":null}}"#);
            return;
        }
        println!(
            r#"{{"type":"status","task_id":0,"status":{{"kind":"pipeline_message","stage":"gpu_device_startup","message":"starting"}},"metrics":null}}"#
        );
        eprintln!("wgpu: found 1 adapter(s)");
        eprintln!("{}", lege_ipc::gpu_startup::STARTING);
        if case == "other-adapter" {
            eprintln!("LEGE_GPU_STARTUP_ADAPTER fedcba0123456789-0");
        }
        if case == "late" {
            println!(
                r#"{{"type":"status","task_id":0,"status":{{"kind":"initializing"}},"metrics":null}}"#
            );
        }
        std::io::stdout().flush().unwrap();
        if case == "cancel" {
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
        std::process::exit(if case == "ordinary" {
            1
        } else {
            0xc0000005u32 as i32
        });
    }

    #[cfg(windows)]
    #[test]
    fn gpu_startup_contains_only_pre_document_access_violations() {
        for (case, retries, completed) in [
            ("early", 2, Some("CPU")),
            ("other-adapter", 2, Some("GPU")),
            ("late", 0, None),
            ("ordinary", 0, None),
            ("twice", 2, None),
            ("strict", 0, None),
            ("cancel", 0, None),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "worker_process::tests::gpu_startup_worker_fixture",
                "--nocapture",
            ])
            .env("LEGE_TEST_GPU_WORKER", case)
            .env_remove("LEGE_DISABLE_GPU")
            .env_remove("LEGE_GPU_STARTUP_PLAIN")
            .env_remove("LEGE_GPU_STARTUP_SKIP")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
            let child = cmd.spawn().unwrap();
            let directory = tempfile::tempdir().unwrap();
            let log = directory.path().join("run.log");
            let (tx, rx) = flume::unbounded();
            let mut handle = monitor_worker(
                child,
                (case != "strict").then_some(cmd),
                41,
                tx,
                None,
                log.clone(),
            )
            .unwrap();
            let mut warnings = 0;
            loop {
                match rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap() {
                    WorkerProgressUpdate::Status {
                        status: WorkerProcessingStatus::PipelineMessage { stage, .. },
                        ..
                    } if stage == "GPU Warning" => warnings += 1,
                    WorkerProgressUpdate::Status {
                        status: WorkerProcessingStatus::PipelineMessage { stage, .. },
                        ..
                    } if case == "cancel" && stage == lege_ipc::GPU_STARTUP_STAGE => handle.kill(),
                    WorkerProgressUpdate::Status { .. } => {}
                    WorkerProgressUpdate::Completed {
                        task_id: 41,
                        message,
                        ..
                    } if Some(message.as_str()) == completed => break,
                    WorkerProgressUpdate::Error { task_id: 41, .. } if completed.is_none() => break,
                    other => panic!("{case}: {other:?}"),
                }
            }
            assert_eq!(warnings, retries, "{case}");
            assert!(rx.recv_timeout(std::time::Duration::from_secs(1)).is_err());
            assert!(
                std::fs::read_to_string(log)
                    .unwrap()
                    .contains("wgpu: found 1 adapter(s)")
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_probe_timeout_reaps_the_child() {
        let mut command = std::process::Command::new("sh");
        command.args(["-c", "exec sleep 60"]);
        let started = std::time::Instant::now();
        let error = probe_output(command, std::time::Duration::from_millis(40))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_dropping_a_probe_future_stops_its_child() {
        let directory = tempfile::tempdir().unwrap();
        let ready = directory.path().join("ready");
        let stopped = directory.path().join("stopped");
        let mut command = std::process::Command::new("sh");
        command.args(["-c", r#"trap 'printf stopped > "$2"; exit 0' TERM; printf ready > "$1"; while :; do sleep 0.01; done"#, "probe-fixture"]);
        command.arg(&ready).arg(&stopped);
        let waiter = tokio::spawn(probe_output(command, std::time::Duration::from_secs(30)));
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !ready.exists() {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !stopped.exists() {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("dropping probe ownership must terminate the child");
    }

    #[cfg(unix)]
    fn monitor_fixture(
        script: &str,
        gate: Option<&Path>,
    ) -> (
        WorkerHandle,
        flume::Receiver<WorkerProgressUpdate>,
        tempfile::TempDir,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let mut command = std::process::Command::new("sh");
        command.args(["-c", script, "worker-fixture"]);
        if let Some(gate) = gate {
            command.arg(gate);
        }
        let child = command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let (sender, events) = flume::unbounded();
        let handle = monitor_worker(
            child,
            None,
            41,
            sender,
            None,
            directory.path().join("run.log"),
        )
        .unwrap();
        (handle, events, directory)
    }

    #[cfg(unix)]
    #[test]
    fn lifecycle_completion_waits_for_process_exit_and_stream_drainage() {
        let directory = tempfile::tempdir().unwrap();
        let gate = directory.path().join("exit");
        let (mut handle, events, _logs) = monitor_fixture(
            r#"
            printf '%s\n' '{"type":"status","task_id":0,"status":{"kind":"initializing"},"metrics":null}'
            printf '%s\n' '{"type":"completed","task_id":0,"message":"done","metrics":null}'
            while [ ! -f "$1" ]; do sleep 0.01; done
        "#,
            Some(&gate),
        );
        assert!(matches!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            WorkerProgressUpdate::Status { task_id: 41, .. }
        ));
        assert!(matches!(
            events.recv_timeout(std::time::Duration::from_millis(50)),
            Err(flume::RecvTimeoutError::Timeout)
        ));
        std::fs::write(&gate, []).unwrap();
        assert!(matches!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            WorkerProgressUpdate::Completed { task_id: 41, .. }
        ));
        handle.kill();
        assert!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn lifecycle_failed_exit_overrides_protocol_success_and_includes_final_stderr() {
        let (_handle, events, _logs) = monitor_fixture(
            r#"
            printf '%s\n' '{"type":"completed","task_id":0,"message":"done","metrics":null}'
            printf '%s\n' 'final diagnostic' >&2
            exit 7
        "#,
            None,
        );
        match events
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
        {
            WorkerProgressUpdate::Error { error, .. } => {
                assert!(error.contains('7'));
                assert!(error.contains("final diagnostic"));
            }
            update => panic!("unexpected outcome: {update:?}"),
        }
        assert!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn lifecycle_exit_without_completion_and_cancelled_process_each_report_one_error() {
        let (_handle, events, _logs) = monitor_fixture("exit 0", None);
        assert!(matches!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            WorkerProgressUpdate::Error { .. }
        ));
        let (mut handle, events, _logs) = monitor_fixture("exec sleep 60", None);
        handle.kill();
        assert!(matches!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            WorkerProgressUpdate::Error { .. }
        ));
        assert!(
            events
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_err()
        );
    }
    use std::ffi::OsStr;

    #[test]
    fn preserve_normalizes_stale_preparation_flags_for_pdf_and_djvu() {
        for (format, name, expected) in [
            (OutputFormat::Pdf, "output.pdf", "jbig2"),
            (OutputFormat::Djvu, "output.djvu", "djvu"),
        ] {
            let mut options = ProcessingOptions::new();
            options.output_format = format;
            options.preserve_mode = true;
            options.grayscale_mode = true;
            options.image_processing_type = ImageProcessingType::Dithered;
            options.use_jbig2_halftone = true;
            options.jpeg_compat = true;
            options.symbol_mode = true;
            options.reflow = true;
            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from(name),
                &options,
                true,
            );
            assert!(args.iter().any(|arg| arg == "--preserve"));
            assert_eq!(
                cli_arg_after(&args, "--text-format").as_deref(),
                Some(expected)
            );
            for flag in [
                "--grayscale",
                "--dither",
                "--halftone",
                "--jpeg-compat",
                "--sym-unify",
                "--reflow",
                "--binarization",
                "--threshold",
                "--sauvola-k",
            ] {
                assert!(
                    !args.iter().any(|arg| arg == flag),
                    "unexpected {flag}: {args:?}"
                );
            }
        }
    }

    #[test]
    fn preserve_keeps_explicit_truetyping_without_grayscale() {
        let mut options = ProcessingOptions::new();
        options.set_preserve_mode(true);
        options.set_text_encoder(CompressionType::Truetyping);
        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );
        assert_eq!(
            cli_arg_after(&args, "--text-format").as_deref(),
            Some("truetyping")
        );
        assert!(args.iter().any(|arg| arg == "--preserve"));
        assert!(!args.iter().any(|arg| arg == "--grayscale"));
    }

    fn cli_arg_after(args: &[OsString], flag: &str) -> Option<String> {
        args.windows(2)
            .find(|window| window[0] == OsStr::new(flag))
            .map(|window| window[1].to_string_lossy().to_string())
    }

    #[test]
    fn detects_macos_bundle_contents_from_worker_path() {
        let path = PathBuf::from("/Applications/Lege.app/Contents/MacOS/lege");
        assert_eq!(
            macos_bundle_contents_dir(&path),
            Some(PathBuf::from("/Applications/Lege.app/Contents"))
        );
        assert_eq!(macos_bundle_contents_dir(Path::new("/usr/bin/lege")), None);
    }

    #[test]
    fn bilevel_pages_name_the_binarizer_and_flatten_is_passed_only_when_on() {
        let mut options = ProcessingOptions::new();
        let args = |options: &ProcessingOptions| {
            gui_options_to_cli_args(
                &PathBuf::from("scans.zip"),
                &PathBuf::from("output.pdf"),
                options,
                true,
            )
        };
        let plain = args(&options);
        assert_eq!(
            cli_arg_after(&plain, "--binarization").as_deref(),
            Some("model")
        );
        assert!(cli_arg_after(&plain, "--text-weight").is_none());
        options.text_weight = Some(0);
        assert_eq!(
            cli_arg_after(&args(&options), "--text-weight").as_deref(),
            Some("0")
        );
        options.set_text_mode(2);
        assert!(cli_arg_after(&args(&options), "--text-weight").is_none());
        options.set_text_mode(1);
        assert_eq!(
            cli_arg_after(&args(&options), "--text-weight").as_deref(),
            Some("0")
        );
        options.set_preserve_mode(true);
        assert_eq!(
            cli_arg_after(&args(&options), "--text-weight").as_deref(),
            Some("0")
        );
        options = ProcessingOptions::new();
        for retired in ["--threshold", "--sauvola-k", "--flatten"] {
            assert!(!plain.iter().any(|arg| arg == retired), "{retired}");
        }
        options.flatten_pages = true;
        assert!(args(&options).iter().any(|arg| arg == "--flatten"));
        options.fast_binarization = true;
        assert_eq!(
            cli_arg_after(&args(&options), "--binarization").as_deref(),
            Some("fast")
        );
    }

    #[test]
    fn both_ocr_modes_enable_automatic_toc_and_disabled_ocr_does_not() {
        for mode in [OcrMode::Fast, OcrMode::Thorough] {
            let mut options = ProcessingOptions::new();
            options.set_use_ocr(true);
            options.ocr_mode = mode;
            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from("output.pdf"),
                &options,
                true,
            );

            assert!(args.iter().any(|arg| arg == OsStr::new("--auto-toc")));
            assert!(args.iter().any(|arg| arg == OsStr::new("--ocr-mode")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--no-ocr")));
        }

        let options = ProcessingOptions::new();
        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );
        assert!(!args.iter().any(|arg| arg == OsStr::new("--auto-toc")));
        assert!(args.iter().any(|arg| arg == OsStr::new("--no-ocr")));
    }

    #[test]
    fn no_layout_cli_ignores_hidden_image_output_format() {
        let mut options = ProcessingOptions::new();
        options.layout_analysis = false;
        options.compression_type = CompressionType::Ccitt4;
        options.image_processing_type = ImageProcessingType::Dithered;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--text-format").as_deref(),
            Some("ccitt4")
        );
        assert!(args.iter().any(|arg| arg == OsStr::new("--no-layout")));
        assert!(!args.iter().any(|arg| arg == OsStr::new("--dither")));
    }

    #[test]
    fn dithered_images_no_longer_change_the_text_encoder() {
        let mut options = ProcessingOptions::new();
        options.layout_analysis = true;
        options.image_processing_type = ImageProcessingType::Dithered;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--text-format").as_deref(),
            Some("jbig2")
        );
        assert!(!args.iter().any(|arg| arg == OsStr::new("--no-layout")));
        assert!(args.iter().any(|arg| arg == OsStr::new("--dither")));
    }

    #[test]
    fn the_default_pdf_run_asks_for_jbig2() {
        let options = ProcessingOptions::new();

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--text-format").as_deref(),
            Some("jbig2")
        );
        assert!(!args.iter().any(|arg| arg == OsStr::new("--jpeg-compat")));
        assert!(!args.iter().any(|arg| arg == OsStr::new("--no-symbol")));
    }

    #[test]
    fn reflow_cli_matrix_keeps_layout_enabled_for_pdf_and_djvu() {
        for (output_format, output_name, text_format) in [
            (OutputFormat::Pdf, "output.pdf", "ccitt4"),
            (OutputFormat::Djvu, "output.djvu", "djvu"),
        ] {
            let mut options = ProcessingOptions::new();
            options.output_format = output_format;
            options.set_reflow(true);

            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from(output_name),
                &options,
                true,
            );

            assert_eq!(
                cli_arg_after(&args, "--text-format").as_deref(),
                Some(text_format)
            );
            assert!(args.iter().any(|arg| arg == OsStr::new("--reflow")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--no-layout")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--invert")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--center-margins")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--crop-margins")));
        }
    }

    #[test]
    fn worker_args_repair_stale_reflow_dependencies() {
        let mut options = ProcessingOptions::new();
        options.reflow = true;
        options.layout_analysis = false;
        options.invert_input = true;
        options.center_margins = true;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert!(args.iter().any(|arg| arg == OsStr::new("--reflow")));
        assert!(!args.iter().any(|arg| arg == OsStr::new("--no-layout")));
        assert!(!args.iter().any(|arg| arg == OsStr::new("--invert")));
        assert!(!args.iter().any(|arg| arg == OsStr::new("--center-margins")));
    }

    #[test]
    fn layout_cli_uses_halftone_with_truetyping_or_jbig2_text() {
        for (encoder, text_format) in [
            (CompressionType::Truetyping, "truetyping"),
            (CompressionType::Jbig2, "jbig2"),
        ] {
            let mut options = ProcessingOptions::new();
            options.layout_analysis = true;
            options.set_text_encoder(encoder);
            options.set_jbig2_halftone_images();

            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from("output.pdf"),
                &options,
                true,
            );

            assert_eq!(
                cli_arg_after(&args, "--text-format").as_deref(),
                Some(text_format)
            );
            assert!(args.iter().any(|arg| arg == OsStr::new("--halftone")));
            assert!(!args.iter().any(|arg| arg == OsStr::new("--dither")));
        }
    }

    #[test]
    fn hidden_halftone_setting_is_ignored_for_djvu() {
        let mut options = ProcessingOptions::new();
        options.output_format = OutputFormat::Djvu;
        options.layout_analysis = true;
        options.image_processing_type = ImageProcessingType::Dithered;
        options.use_jbig2_halftone = true;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.djvu"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--text-format").as_deref(),
            Some("djvu")
        );
        assert!(!args.iter().any(|arg| arg == OsStr::new("--halftone")));
        assert!(args.iter().any(|arg| arg == OsStr::new("--dither")));
    }

    #[test]
    fn djvu_forwards_enabled_cover_selection() {
        let mut options = ProcessingOptions::new();
        options.output_format = OutputFormat::Djvu;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.djvu"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--cover-format").as_deref(),
            Some("jpeg")
        );
        assert!(!args.iter().any(|arg| arg == OsStr::new("--no-cover")));
    }

    #[test]
    fn jpeg2000_cover_maps_to_jp2_for_pdf() {
        let mut options = ProcessingOptions::new();
        options.cover_image_type = CoverImageType::Jpeg2000;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert_eq!(
            cli_arg_after(&args, "--cover-format").as_deref(),
            Some("jp2")
        );
    }

    #[test]
    fn disabled_cover_is_explicit_for_pdf_and_djvu() {
        for output_format in [OutputFormat::Pdf, OutputFormat::Djvu] {
            let mut options = ProcessingOptions::new();
            options.output_format = output_format;
            options.original_cover = false;

            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from("output.bin"),
                &options,
                true,
            );

            assert_eq!(
                cli_arg_after(&args, "--cover-format").as_deref(),
                Some("none")
            );
            assert!(args.iter().any(|arg| arg == OsStr::new("--no-cover")));
        }
    }

    #[test]
    fn crop_margins_cli_uses_free_aspect_crop() {
        let mut options = ProcessingOptions::new();
        options.crop_margins = true;

        let args = gui_options_to_cli_args(
            &PathBuf::from("input.pdf"),
            &PathBuf::from("output.pdf"),
            &options,
            true,
        );

        assert!(args.iter().any(|arg| arg == OsStr::new("--crop-margins")));
        assert!(
            args.iter()
                .any(|arg| arg == OsStr::new("--crop-free-aspect"))
        );
    }

    #[test]
    fn target_resolution_is_forwarded_as_an_explicit_worker_flag() {
        for height in [1200, 4800] {
            let mut options = ProcessingOptions::new();
            options.target_height = Some(height);

            let args = gui_options_to_cli_args(
                &PathBuf::from("input.pdf"),
                &PathBuf::from("output.pdf"),
                &options,
                true,
            );
            let expected = height.to_string();

            assert_eq!(
                cli_arg_after(&args, "--target-height").as_deref(),
                Some(expected.as_str())
            );
        }
    }
}
