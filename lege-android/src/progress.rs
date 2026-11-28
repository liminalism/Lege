//! Progress fan-out: `lege::progress`'s process-wide flume channel is MPMC, not broadcast, so one
//! long-lived receiver demultiplexes by task id and parks updates for tasks nobody is polling yet.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use lege::progress::{ProgressUpdate, get_progress_manager};

fn receiver() -> &'static flume::Receiver<ProgressUpdate> {
    static RECEIVER: OnceLock<flume::Receiver<ProgressUpdate>> = OnceLock::new();
    RECEIVER.get_or_init(|| get_progress_manager().subscribe())
}

fn parked() -> &'static Mutex<HashMap<u64, VecDeque<ProgressUpdate>>> {
    static PARKED: OnceLock<Mutex<HashMap<u64, VecDeque<ProgressUpdate>>>> = OnceLock::new();
    PARKED.get_or_init(|| Mutex::new(HashMap::new()))
}

const MAX_PARKED_PER_TASK: usize = 256;

fn take_parked(task_id: u64) -> Option<ProgressUpdate> {
    let mut parked = parked().lock().ok()?;
    let queue = parked.get_mut(&task_id)?;
    let update = queue.pop_front();
    if queue.is_empty() {
        parked.remove(&task_id);
    }
    update
}

fn park(update: ProgressUpdate) {
    let task_id = match &update {
        ProgressUpdate::Status { task_id, .. }
        | ProgressUpdate::Completed { task_id, .. }
        | ProgressUpdate::Error { task_id, .. } => *task_id,
    };

    let Ok(mut parked) = parked().lock() else {
        return;
    };
    let queue = parked.entry(task_id).or_default();
    if queue.len() >= MAX_PARKED_PER_TASK {
        queue.pop_front();
    }
    queue.push_back(update);
}

pub(crate) fn forget(task_id: u64) {
    if let Ok(mut parked) = parked().lock() {
        parked.remove(&task_id);
    }
}

pub(crate) fn prime() {
    let _ = receiver();
}

pub(crate) fn poll(task_id: u64, timeout: Duration) -> Option<ProgressUpdate> {
    if let Some(update) = take_parked(task_id) {
        return Some(update);
    }

    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }

        match receiver().recv_timeout(remaining) {
            Ok(update) => {
                let matches = match &update {
                    ProgressUpdate::Status { task_id: id, .. }
                    | ProgressUpdate::Completed { task_id: id, .. }
                    | ProgressUpdate::Error { task_id: id, .. } => *id == task_id,
                };
                if matches {
                    return Some(update);
                }
                park(update);
            }
            Err(_) => return None,
        }
    }
}

pub(crate) fn is_terminal(update: &ProgressUpdate) -> bool {
    matches!(
        update,
        ProgressUpdate::Completed { .. } | ProgressUpdate::Error { .. }
    )
}
