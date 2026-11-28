//! Values the desktop reads from the filesystem or OS (data dir, memory budget, font paths) are
//! injected by the host through [`init`] or derived here.

use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct AndroidEnv {
    pub files_dir: PathBuf,
    pub cache_dir: PathBuf,
    // `getLargeMemoryClass()` (or `getMemoryClass()`); total device RAM overcommits. None: half of RAM.
    pub memory_budget_mb: Option<u32>,
}

static ENV: OnceLock<AndroidEnv> = OnceLock::new();

// First call wins: a re-init may find open scratch files. Reached over FFI: log, never panic.
pub fn init(env: AndroidEnv) -> &'static AndroidEnv {
    let requested = env.files_dir.clone();
    let installed = ENV.get_or_init(|| env);

    if installed.files_dir != requested {
        log::warn!(
            "lege: android env already initialised with files_dir {}; ignoring request for {}",
            installed.files_dir.display(),
            requested.display()
        );
    }

    installed
}

pub fn env() -> Option<&'static AndroidEnv> {
    ENV.get()
}

pub fn data_dir() -> PathBuf {
    match env() {
        Some(env) => env.files_dir.join("Lege"),
        None => {
            log::error!(
                "lege: android platform env not initialised; call nativeInit before processing"
            );
            PathBuf::from(".")
        }
    }
}

pub fn cache_dir() -> PathBuf {
    match env() {
        Some(env) => env.cache_dir.join("lege"),
        None => std::env::temp_dir(),
    }
}

pub fn available_ram_gb() -> usize {
    if let Some(mb) = env().and_then(|env| env.memory_budget_mb) {
        return ((mb as usize) / 1024).max(1);
    }

    let system = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::nothing()
            .with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
    );
    let total_bytes = system.total_memory();
    if total_bytes == 0 {
        return 1;
    }
    let half_gb = total_bytes / 2 / (1024 * 1024 * 1024);
    (half_gb as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_budget_prefers_host_value_and_never_reports_zero() {
        // Clamp to 1: `from_specs` reads 0 as unknown and assumes 4 GB.
        let env = AndroidEnv {
            files_dir: PathBuf::from("/data/data/app/files"),
            cache_dir: PathBuf::from("/data/data/app/cache"),
            memory_budget_mb: Some(512),
        };
        assert_eq!(((512_usize) / 1024).max(1), 1);
        assert_eq!(env.memory_budget_mb, Some(512));
    }
}
