//! Types shared by the `lege` CLI and `lege-gui`, which spawns the CLI and reads its JSON lines.
//! Kept here so the GUI does not link `lege` and its wgpu/renderer/OCR build graph.

use std::path::{Path, PathBuf};

pub mod gpu_startup;
pub mod processing_log;

/// The first worker status, closed by Initializing before any document or output is opened.
pub const GPU_STARTUP_STAGE: &str = "gpu_device_startup";

fn ensure_directory(path: &Path) -> PathBuf {
    if let Err(e) = std::fs::create_dir_all(path) {
        eprintln!(
            "Warning: failed to create directory {}: {}",
            path.display(),
            e
        );
    }
    path.to_path_buf()
}

// Must match lege's `app_dirs::data_dir()`. Windows: LOCAL app data, logs must not roam.
pub fn data_dir() -> PathBuf {
    let base = dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .or_else(|| {
            dirs::home_dir().map(|mut dir| {
                dir.push(".local");
                dir.push("share");
                dir
            })
        })
        .unwrap_or_else(|| PathBuf::from("."));

    ensure_directory(&base.join("Lege"))
}

pub fn migrate_legacy_roaming_file(file_name: &str, target: &Path) {
    if target.exists() {
        return;
    }
    let Some(legacy_base) = dirs::data_dir() else {
        return;
    };
    let legacy = legacy_base.join("Lege").join(file_name);
    if legacy == target || !legacy.is_file() {
        return;
    }
    if std::fs::rename(&legacy, target).is_err() {
        // Cross-volume fallback (e.g. redirected profile folders).
        if std::fs::copy(&legacy, target).is_ok() {
            let _ = std::fs::remove_file(&legacy);
        }
    }
}

pub fn logs_dir() -> PathBuf {
    data_dir()
}
