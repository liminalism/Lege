use anyhow::Result;
use std::path::PathBuf;

use lege_ipc::processing_log as shared_log;

pub use shared_log::LogEntry;

pub fn load_log_entries() -> Result<Vec<LogEntry>> {
    shared_log::load_log_entries()
}

pub fn reconcile_started_entries() -> Result<Vec<LogEntry>> {
    shared_log::reconcile_started_entries()
}

pub fn clear_log_entries() -> Result<()> {
    shared_log::clear_run_logs();
    shared_log::save_log_entries(&[])
}

pub fn run_log_path(entry: &LogEntry) -> Option<PathBuf> {
    let path = shared_log::run_log_path_for_output(&entry.output_path);
    path.is_file().then_some(path)
}
