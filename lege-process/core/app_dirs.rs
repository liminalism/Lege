use std::path::{Path, PathBuf};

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

#[cfg_attr(feature = "android", allow(unreachable_code))]
// Windows: LOCAL (non-roaming) app data; must stay in sync with lege_ipc::data_dir.
pub fn data_dir() -> PathBuf {
    #[cfg(feature = "android")]
    return ensure_directory(&crate::android::data_dir());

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
    if std::fs::rename(&legacy, target).is_err() && std::fs::copy(&legacy, target).is_ok() {
        let _ = std::fs::remove_file(&legacy);
    }
}

pub fn logs_dir() -> PathBuf {
    data_dir()
}

pub fn djvu_base_dir() -> PathBuf {
    ensure_directory(&data_dir().join("djvu_temp"))
}

pub fn djvu_work_dir_for(output: Option<&Path>) -> PathBuf {
    let mut dir = djvu_base_dir();

    if let Some(path) = output {
        if let Some(stem) = path.file_stem() {
            let sanitized: String = stem
                .to_string_lossy()
                .chars()
                .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                .collect();
            dir = dir.join(sanitized);
        }
    }

    ensure_directory(&dir)
}
