#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
use std::{
    fs::{File, OpenOptions},
    io::Write,
    sync::Mutex,
};

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
fn debug_file() -> &'static Mutex<Option<File>> {
    static HANDLE: Mutex<Option<File>> = Mutex::new(None);
    &HANDLE
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
fn ensure_debug_file_open() {
    let mut handle = debug_file().lock().unwrap();
    if handle.is_none() {
        *handle = OpenOptions::new()
            .create(true)
            .append(true)
            .open("debug.log")
            .ok();
    }
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
pub fn write_debug_line(line: &str) {
    ensure_debug_file_open();
    if let Ok(mut handle) = debug_file().lock() {
        if let Some(ref mut f) = *handle {
            let _ = f.write_all(line.as_bytes());
            let _ = f.write_all(b"\n");
            let _ = f.flush();
        }
    }
    #[cfg(feature = "debug-logging")]
    {
        crate::encoding::streamline::log_debug_message(line);
    }
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
pub fn clear_debug_log() {
    use std::fs;
    {
        let mut handle = debug_file().lock().unwrap();
        *handle = None;
    }
    let _ = fs::remove_file("debug.log");
    ensure_debug_file_open();
}

#[cfg(not(any(feature = "debug-logging", feature = "djvu_debug")))]
pub fn clear_debug_log() {}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
#[macro_export]
macro_rules! dbglog {
    ($($arg:tt)*) => {{
        let ts = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let msg = format!($($arg)*);
        $crate::debug_log::write_debug_line(&format!("[{}] {}", ts, msg));
    }};
}

#[cfg(not(any(feature = "debug-logging", feature = "djvu_debug")))]
#[macro_export]
macro_rules! dbglog {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
#[macro_export]
macro_rules! debug_log { ($($arg:tt)*) => { $crate::dbglog!($($arg)*); } }

#[cfg(not(any(feature = "debug-logging", feature = "djvu_debug")))]
#[macro_export]
macro_rules! debug_log {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
#[macro_export]
macro_rules! debug_println { ($($arg:tt)*) => { $crate::dbglog!($($arg)*); } }

#[cfg(not(any(feature = "debug-logging", feature = "djvu_debug")))]
#[macro_export]
macro_rules! debug_println {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[cfg(any(feature = "debug-logging", feature = "djvu_debug"))]
#[macro_export]
macro_rules! debug_eprintln { ($($arg:tt)*) => { $crate::dbglog!($($arg)*); } }

#[cfg(not(any(feature = "debug-logging", feature = "djvu_debug")))]
#[macro_export]
macro_rules! debug_eprintln {
    ($($arg:tt)*) => {{
        if false {
            let _ = ::core::format_args!($($arg)*);
        }
    }};
}

#[macro_export]
macro_rules! info_println {
    ($($arg:tt)*) => {
        println!($($arg)*)
    };
}

#[macro_export]
macro_rules! error_println {
    ($($arg:tt)*) => {
        eprintln!($($arg)*)
    };
}
