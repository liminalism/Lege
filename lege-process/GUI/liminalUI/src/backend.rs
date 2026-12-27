use anyhow::Result;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::models::{OutputFormat, ProcessingOptions};
use crate::worker_process::{WorkerHandle, WorkerProgressUpdate, WorkerStop, spawn_lege_worker};

use crate::models::DocumentItem;
pub use crate::settings::{
    load_resolution_preset, load_settings as load_saved_settings, save_resolution_preset,
    save_settings as save_saved_settings,
};
use std::collections::{BTreeSet, HashSet, VecDeque};

pub const DOCUMENTATION_HTML: &str = include_str!("../../../../lege-misc/docs/documentation.html");
pub const LICENSES_HTML: &str = include_str!("../../../../lege-misc/docs/licenses.html");
const LEGE_LICENSE: &str = include_str!("../../../LICENSE");

#[derive(Clone, Debug)]
pub struct TrackerInfo {
    pub id: u64,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
}

pub fn validate_page_range_for_totals(range: &str, known_page_counts: &[u32]) -> Result<(), ()> {
    let trimmed = range.trim();
    if trimmed.eq_ignore_ascii_case("all") || trimmed.eq_ignore_ascii_case("full") || trimmed == "*"
    {
        return Ok(());
    }

    if known_page_counts.is_empty() {
        validate_page_range_syntax(trimmed)
    } else {
        known_page_counts
            .iter()
            .copied()
            .all(|total| selected_page_count(trimmed, total).is_some())
            .then_some(())
            .ok_or(())
    }
}

fn validate_page_range_syntax(range: &str) -> Result<(), ()> {
    for part in range.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((start, end)) = part.split_once('-') {
            let start = start.trim().parse::<u32>().map_err(|_| ())?;
            let end = end.trim().parse::<u32>().map_err(|_| ())?;
            if start == 0 || end == 0 || start > end {
                return Err(());
            }
        } else {
            let page = part.parse::<u32>().map_err(|_| ())?;
            if page == 0 {
                return Err(());
            }
        }
    }

    Ok(())
}

fn selected_page_count(range: &str, total_pages: u32) -> Option<u32> {
    let trimmed = range.trim();
    if trimmed.eq_ignore_ascii_case("all") || trimmed.eq_ignore_ascii_case("full") || trimmed == "*"
    {
        return Some(total_pages);
    }

    let mut pages = BTreeSet::new();
    for part in trimmed.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((start, end)) = part.split_once('-') {
            let start = start.trim().parse::<u32>().ok()?;
            let end = end.trim().parse::<u32>().ok()?;
            if start == 0 || end == 0 || start > end {
                return None;
            }
            if start > total_pages || end > total_pages {
                return None;
            }
            pages.extend(start..=end);
        } else {
            let page = part.parse::<u32>().ok()?;
            if page == 0 || page > total_pages {
                return None;
            }
            pages.insert(page);
        }
    }

    Some(pages.len() as u32)
}

pub fn is_zip_file(path: &PathBuf) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase() == "zip")
        .unwrap_or(false)
}

pub fn is_pdf_file(path: &PathBuf) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase() == "pdf")
        .unwrap_or(false)
}

const SUPPORTED_IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "ppm", "pbm", "pgm", "pnm", "tiff", "tif", "bmp", "jp2",
];

pub fn is_image_file(path: &PathBuf) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| SUPPORTED_IMAGE_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn get_image_files_in_directory(dir: &PathBuf) -> Result<Vec<PathBuf>> {
    let mut image_files = Vec::new();

    if !dir.is_dir() {
        return Ok(image_files);
    }

    let entries = std::fs::read_dir(dir)?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && is_image_file(&path) {
            image_files.push(path);
        }
    }

    image_files.sort();
    Ok(image_files)
}

// Admission check only: no header required at byte 0 (PDFs with leading garbage are repaired, ZIPs may have a prefix).
pub fn check_input_readable(path: &std::path::Path) -> Result<()> {
    use std::io::Read;

    let mut file = std::fs::File::open(path)?;
    anyhow::ensure!(file.metadata()?.is_file(), "Not a regular file");
    let mut prefix = [0; 1024];
    anyhow::ensure!(file.read(&mut prefix)? > 0, "File is empty");
    Ok(())
}

pub fn generate_output_filename(
    input_path: &PathBuf,
    output_base: &PathBuf,
    options: &ProcessingOptions,
) -> PathBuf {
    let file_stem = input_path.file_stem().unwrap_or_default().to_string_lossy();
    let text_fmt = options.effective_text_format();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let filename = if matches!(options.output_format, OutputFormat::Djvu) {
        format!("{}_processed_{}_{}.djvu", file_stem, text_fmt, ts)
    } else if matches!(options.output_format, OutputFormat::Epub) {
        format!("{}_processed_{}_{}.epub", file_stem, text_fmt, ts)
    } else {
        format!("{}_processed_{}.pdf", file_stem, ts)
    };

    if output_base.is_dir() {
        output_base.join(filename)
    } else if output_base.extension().is_some() {
        output_base.clone()
    } else {
        output_base.join(filename)
    }
}

fn deduplicate_output_path(candidate: PathBuf, reserved: &mut HashSet<PathBuf>) -> PathBuf {
    if !reserved.contains(&candidate) && !candidate.exists() {
        reserved.insert(candidate.clone());
        return candidate;
    }
    let parent = candidate
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_default();
    let stem = candidate
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let ext = candidate
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let mut suffix = 2u32;
    loop {
        let next = parent.join(format!("{stem}_{suffix}{ext}"));
        if !reserved.contains(&next) && !next.exists() {
            reserved.insert(next.clone());
            return next;
        }
        suffix = suffix.saturating_add(1);
    }
}

pub async fn start_async_processing(
    queue: VecDeque<DocumentItem>,
    options: &ProcessingOptions,
) -> Result<(
    Vec<TrackerInfo>,
    Vec<WorkerHandle>,
    flume::Receiver<WorkerProgressUpdate>,
)> {
    if queue.is_empty() {
        return Err(anyhow::anyhow!("No files in queue"));
    }

    let output_path = options
        .output_path
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("No output path specified"))?;

    let mut tracker_infos = Vec::new();
    let mut reserved_outputs = HashSet::new();
    let mut next_task_id: u64 = 0;

    for document in queue.iter() {
        let task_id = next_task_id;
        next_task_id += 1;

        let input_path = document.file_path.clone();
        let per_file_base = if options.output_path_is_auto {
            if input_path.is_dir() {
                Some(input_path.clone())
            } else {
                input_path.parent().map(|p| p.to_path_buf())
            }
        } else {
            None
        };
        let base = per_file_base.as_ref().unwrap_or(output_path);
        let output_file_path = deduplicate_output_path(
            generate_output_filename(&input_path, base, options),
            &mut reserved_outputs,
        );
        tracker_infos.push(TrackerInfo {
            id: task_id,
            input_path,
            output_path: output_file_path,
        });
    }

    let (events_tx, events_rx) = flume::unbounded::<WorkerProgressUpdate>();
    let active_workers = Arc::new(Mutex::new(Vec::<WorkerStop>::new()));
    let cancelled = Arc::new(AtomicBool::new(false));
    let scheduler_active_workers = active_workers.clone();
    let scheduler_cancelled = cancelled.clone();
    let scheduler_options = options.clone();
    let scheduler_tracker_infos = tracker_infos.clone();

    std::thread::spawn(move || {
        for info in scheduler_tracker_infos {
            if scheduler_cancelled.load(Ordering::SeqCst) {
                break;
            }
            let flow = run_scheduled_worker(
                &info,
                &scheduler_options,
                &scheduler_cancelled,
                &scheduler_active_workers,
                &events_tx,
            );
            if flow.is_break() {
                break;
            }
        }
    });

    let worker_handles = vec![WorkerHandle::supervisor(active_workers, cancelled)];

    Ok((tracker_infos, worker_handles, events_rx))
}

fn is_terminal_update(update: &WorkerProgressUpdate) -> bool {
    matches!(
        update,
        WorkerProgressUpdate::Completed { .. } | WorkerProgressUpdate::Error { .. }
    )
}

fn wait_for_terminal_event(worker_events_rx: &flume::Receiver<WorkerProgressUpdate>) {
    while let Ok(update) = worker_events_rx.recv() {
        if is_terminal_update(&update) {
            break;
        }
    }
}

fn forget_worker(active_workers: &Mutex<Vec<WorkerStop>>, handle: &WorkerHandle) {
    if let Ok(mut pids) = active_workers.lock() {
        pids.retain(|pid| pid.pid() != handle.pid());
    }
}

fn run_scheduled_worker(
    info: &TrackerInfo,
    options: &ProcessingOptions,
    cancelled: &AtomicBool,
    active_workers: &Mutex<Vec<WorkerStop>>,
    events_tx: &flume::Sender<WorkerProgressUpdate>,
) -> std::ops::ControlFlow<()> {
    use std::ops::ControlFlow;

    let (worker_events_tx, worker_events_rx) = flume::unbounded::<WorkerProgressUpdate>();

    let mut handle = match spawn_lege_worker(
        info.id,
        info.input_path.clone(),
        info.output_path.clone(),
        options,
        worker_events_tx,
        None,
    ) {
        Ok(handle) => handle,
        Err(e) => {
            let error = format!(
                "Failed to spawn worker for {}: {}",
                info.input_path.display(),
                e
            );
            eprintln!("{error}");
            let _ = events_tx.send(WorkerProgressUpdate::Error {
                task_id: info.id,
                error,
                metrics: None,
            });
            return ControlFlow::Continue(());
        }
    };

    if let Ok(mut pids) = active_workers.lock() {
        pids.clear();
        pids.push(handle.stop_handle());
    }
    if cancelled.load(Ordering::SeqCst) {
        handle.kill();
        wait_for_terminal_event(&worker_events_rx);
        forget_worker(active_workers, &handle);
        let _ = events_tx.send(WorkerProgressUpdate::Error {
            task_id: info.id,
            error: "Processing cancelled".to_string(),
            metrics: None,
        });
        return ControlFlow::Break(());
    }

    // A healthy worker emits "initializing" at once; the exit-wait thread cannot see a hang before that (Gatekeeper/Rosetta).
    match worker_events_rx.recv_timeout(std::time::Duration::from_secs(15)) {
        Ok(update) => {
            let terminal = is_terminal_update(&update);
            let _ = events_tx.send(update);
            if terminal {
                forget_worker(active_workers, &handle);
                return ControlFlow::Continue(());
            }
        }
        Err(flume::RecvTimeoutError::Timeout) => {
            handle.kill();
            wait_for_terminal_event(&worker_events_rx);
            let _ = events_tx.send(WorkerProgressUpdate::Error {
                task_id: info.id,
                error: "The bundled Lege worker started but emitted no startup event \
                        within 15 seconds. The system may have blocked the helper \
                        (e.g. macOS Gatekeeper)."
                    .to_string(),
                metrics: None,
            });
            forget_worker(active_workers, &handle);
            return ControlFlow::Continue(());
        }
        Err(flume::RecvTimeoutError::Disconnected) => {
            let _ = events_tx.send(WorkerProgressUpdate::Error {
                task_id: info.id,
                error: "The bundled Lege worker disconnected during startup.".to_string(),
                metrics: None,
            });
            forget_worker(active_workers, &handle);
            return ControlFlow::Continue(());
        }
    }

    while let Ok(update) = worker_events_rx.recv() {
        let terminal = is_terminal_update(&update);
        let _ = events_tx.send(update);
        if terminal {
            break;
        }
    }

    forget_worker(active_workers, &handle);

    if cancelled.load(Ordering::SeqCst) {
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

pub fn open_with_system(target: &str) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        open::that_detached(target)?;
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(target).spawn()?;
    }

    #[cfg(target_os = "linux")]
    {
        let mut errors = Vec::new();
        // Spawning is not success: xdg-open exits non-zero with no handler registered, so check the exit status and fall back.
        for (program, args) in [("gio", vec!["open", target]), ("xdg-open", vec![target])] {
            match std::process::Command::new(program).args(args).status() {
                Ok(status) if status.success() => return Ok(()),
                Ok(status) => errors.push(format!("{program} exited with {status}")),
                Err(error) => errors.push(format!("{program}: {error}")),
            }
        }

        for program in [
            "sensible-browser",
            "x-www-browser",
            "firefox",
            "chromium",
            "chromium-browser",
            "google-chrome",
        ] {
            match std::process::Command::new(program).arg(target).spawn() {
                Ok(_) => return Ok(()),
                Err(error) => errors.push(format!("{program}: {error}")),
            }
        }

        anyhow::bail!(
            "no system browser accepted the embedded document ({})",
            errors.join("; ")
        );
    }

    #[allow(unreachable_code)]
    Ok(())
}

fn embedded_document_response(path: &str) -> Option<(&'static str, &'static [u8])> {
    match path.split('?').next().unwrap_or(path) {
        "/documentation.html" => Some(("text/html; charset=utf-8", DOCUMENTATION_HTML.as_bytes())),
        "/licenses.html" => Some(("text/html; charset=utf-8", LICENSES_HTML.as_bytes())),
        "/LICENSE.txt" => Some(("text/plain; charset=utf-8", LEGE_LICENSE.as_bytes())),
        _ => None,
    }
}

fn start_embedded_document_server() -> std::result::Result<u16, String> {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn serve(mut stream: TcpStream) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

        let mut request = Vec::with_capacity(1024);
        while request.len() < 16 * 1024 && !request.windows(4).any(|window| window == b"\r\n\r\n") {
            let mut chunk = [0_u8; 1024];
            let Ok(bytes_read) = stream.read(&mut chunk) else {
                return;
            };
            if bytes_read == 0 {
                break;
            }
            request.extend_from_slice(&chunk[..bytes_read]);
        }
        let request = String::from_utf8_lossy(&request);
        let path = request
            .lines()
            .next()
            .and_then(|line| {
                let mut fields = line.split_whitespace();
                (fields.next() == Some("GET"))
                    .then(|| fields.next())
                    .flatten()
            })
            .unwrap_or("");

        let (status, content_type, body) = match embedded_document_response(path) {
            Some((content_type, body)) => ("200 OK", content_type, body),
            None => (
                "404 Not Found",
                "text/plain; charset=utf-8",
                b"Not found" as &[u8],
            ),
        };
        let headers = format!(
            "HTTP/1.1 {status}\r\n\
             Content-Type: {content_type}\r\n\
             Content-Length: {}\r\n\
             Cache-Control: no-store\r\n\
             X-Content-Type-Options: nosniff\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(headers.as_bytes());
        let _ = stream.write_all(body);
        let _ = stream.flush();
        let _ = stream.shutdown(std::net::Shutdown::Write);
    }

    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| format!("bind About-page loopback server: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("read About-page loopback address: {error}"))?
        .port();
    std::thread::Builder::new()
        .name("lege-about-pages".to_string())
        .spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => serve(stream),
                    Err(_) => break,
                }
            }
        })
        .map_err(|error| format!("start About-page loopback server: {error}"))?;
    Ok(port)
}

fn embedded_document_url(file_name: &str) -> Result<String> {
    anyhow::ensure!(
        matches!(file_name, "documentation.html" | "licenses.html"),
        "unknown embedded document {file_name:?}"
    );

    static SERVER_PORT: std::sync::OnceLock<std::result::Result<u16, String>> =
        std::sync::OnceLock::new();
    let port = SERVER_PORT
        .get_or_init(start_embedded_document_server)
        .as_ref()
        .map_err(|error| anyhow::anyhow!(error.clone()))?;
    Ok(format!("http://127.0.0.1:{port}/{file_name}"))
}

pub fn open_embedded_document(file_name: &str, contents: &str) -> Result<()> {
    anyhow::ensure!(
        embedded_document_response(&format!("/{file_name}"))
            .is_some_and(|(_, embedded)| embedded == contents.as_bytes()),
        "the requested document is not the compile-time embedded {file_name}"
    );
    open_with_system(&embedded_document_url(file_name)?)
}

pub fn truncate_path(path: &std::path::Path, max_chars: usize) -> String {
    let path_str = path.to_string_lossy();
    if path_str.chars().count() <= max_chars {
        return path_str.into_owned();
    }

    let mut components: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let Some(final_part) = components.pop() else {
        return path_str.chars().take(max_chars).collect();
    };
    let prefix = format!("…{}", std::path::MAIN_SEPARATOR_STR);
    let prefix_chars = prefix.chars().count();
    let final_chars = final_part.chars().count();
    if prefix_chars + final_chars >= max_chars {
        let keep = max_chars.saturating_sub(prefix_chars);
        if keep == 0 {
            return "…".to_string();
        }
        let tail: String = final_part
            .chars()
            .skip(final_chars.saturating_sub(keep))
            .collect();
        return format!("{prefix}{tail}");
    }

    let mut result = final_part;
    while let Some(part) = components.pop() {
        let candidate = format!("{part}{}{result}", std::path::MAIN_SEPARATOR_STR);
        if prefix_chars + candidate.chars().count() > max_chars {
            break;
        }
        result = candidate;
    }

    format!("{prefix}{result}")
}

#[cfg(test)]
mod embedded_document_tests {
    use super::{
        DOCUMENTATION_HTML, LEGE_LICENSE, LICENSES_HTML, embedded_document_response,
        embedded_document_url,
    };

    #[test]
    fn about_documents_are_embedded_and_current() {
        assert!(DOCUMENTATION_HTML.contains("Resolution, margins, and reflow"));
        assert!(DOCUMENTATION_HTML.contains("Lege-Dewarp ft4"));
        assert!(DOCUMENTATION_HTML.contains("binarizer-tilenet"));
        assert!(DOCUMENTATION_HTML.contains("RF-DETR-S"));
        assert!(DOCUMENTATION_HTML.contains("PP-OCRv6"));
        assert!(LICENSES_HTML.contains("PaddleOCR"));
        assert!(LICENSES_HTML.contains("LICENSE.txt"));
        // Lege is AGPL-3.0-*only*, so pin the version too: an accidental
        // relicense or a swapped-in LICENSE file should fail this test, which
        // is what it is for. The embedded file is what the About box serves as
        // /LICENSE.txt.
        assert!(LEGE_LICENSE.contains("GNU AFFERO GENERAL PUBLIC LICENSE"));
        assert!(LEGE_LICENSE.contains("Version 3, 19 November 2007"));
    }

    #[test]
    fn embedded_document_server_only_exposes_compile_time_assets() {
        assert_eq!(
            embedded_document_response("/documentation.html?cache-bust=1"),
            Some(("text/html; charset=utf-8", DOCUMENTATION_HTML.as_bytes()))
        );
        assert_eq!(
            embedded_document_response("/LICENSE.txt"),
            Some(("text/plain; charset=utf-8", LEGE_LICENSE.as_bytes()))
        );
        assert!(embedded_document_response("/../documentation.html").is_none());
        assert!(embedded_document_url("../documentation.html").is_err());
    }

    #[test]
    fn embedded_document_url_is_readable_without_filesystem_access() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let url = embedded_document_url("documentation.html").unwrap();
        let address_and_path = url.strip_prefix("http://").unwrap();
        let (address, path) = address_and_path.split_once('/').unwrap();
        let mut stream = TcpStream::connect(address).unwrap();
        write!(
            stream,
            "GET /{path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();

        assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
        assert!(
            response
                .windows(DOCUMENTATION_HTML.len())
                .any(|window| window == DOCUMENTATION_HTML.as_bytes())
        );
    }

    #[test]
    fn duplicate_stems_within_one_second_get_distinct_output_paths() {
        let mut reserved = std::collections::HashSet::new();
        let base = std::env::temp_dir().join("lege-dedup-test");
        let first =
            super::deduplicate_output_path(base.join("document_processed_1.pdf"), &mut reserved);
        let second =
            super::deduplicate_output_path(base.join("document_processed_1.pdf"), &mut reserved);
        let third =
            super::deduplicate_output_path(base.join("document_processed_1.pdf"), &mut reserved);
        assert_ne!(first, second);
        assert_ne!(second, third);
        assert!(
            second
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("_2.pdf")
        );
        assert!(
            third
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("_3.pdf")
        );
    }

    #[test]
    fn truncate_path_preserves_long_filename_and_utf8() {
        let long = std::path::Path::new(r"D:\Books\VeryLongScannedBookTitle_1923_Edition.pdf");
        let truncated = super::truncate_path(long, 20);
        assert!(truncated.chars().count() <= 20, "{truncated}");
        assert!(truncated.ends_with("Edition.pdf"), "{truncated}");
        assert_ne!(truncated, format!("…{}", std::path::MAIN_SEPARATOR_STR));

        let utf8 = std::path::Path::new(r"D:\Bücher\Über_die_Schönheit_der_Bücher.pdf");
        let truncated_utf8 = super::truncate_path(utf8, 18);
        assert!(truncated_utf8.chars().count() <= 18, "{truncated_utf8}");
        assert!(truncated_utf8.ends_with(".pdf"), "{truncated_utf8}");
    }
}
