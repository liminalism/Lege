//! Android discards a native library's stdio, and much of the pipeline and lege-inference prints with
//! `eprintln!`. Redirecting fds 1 and 2 to logcat captures it without touching shared code.

use std::io::{BufRead, BufReader};
use std::sync::Once;

static INIT: Once = Once::new();

// Idempotent: safe to call from every JNI entry point.
pub fn init() {
    INIT.call_once(|| {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Info)
                .with_tag("lege"),
        );

        if let Err(error) = redirect_stdio() {
            log::warn!("lege: stdout/stderr not redirected to logcat: {error}");
        }

        log::info!("lege: android logging initialised");
    });
}

fn redirect_stdio() -> std::io::Result<()> {
    let mut fds = [0_i32; 2];

    // SAFETY: `pipe` writes exactly two ints into the array we hand it, and
    // `dup2` only reinstalls descriptors we own. Failure is reported through
    // the return value, not through invalid state.
    let read_fd = unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let (read_fd, write_fd) = (fds[0], fds[1]);
        if libc::dup2(write_fd, libc::STDOUT_FILENO) < 0
            || libc::dup2(write_fd, libc::STDERR_FILENO) < 0
        {
            let error = std::io::Error::last_os_error();
            libc::close(read_fd);
            libc::close(write_fd);
            return Err(error);
        }
        libc::close(write_fd);
        read_fd
    };

    std::thread::Builder::new()
        .name("lege-logcat".to_owned())
        .spawn(move || {
            // SAFETY: `read_fd` is owned by this thread from here on and is
            // not closed anywhere else.
            let pipe = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(read_fd) };
            for line in BufReader::new(pipe).lines() {
                match line {
                    Ok(line) if line.trim().is_empty() => {}
                    Ok(line) => log::info!("{line}"),
                    Err(_) => break,
                }
            }
        })?;

    Ok(())
}
