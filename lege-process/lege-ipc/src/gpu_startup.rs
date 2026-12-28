use std::io::{self, BufRead, BufReader, Write};
use std::process::{Command, ExitStatus, Stdio};

pub const STARTING: &str = "LEGE_GPU_STARTUP_BEGIN";
pub const FINISHED: &str = "LEGE_GPU_STARTUP_END";
pub const CHILD_ENV: &str = "LEGE_GPU_STARTUP_CHILD";
const ADAPTER_PREFIX: &str = "LEGE_GPU_STARTUP_ADAPTER ";
const ACCESS_VIOLATION: i32 = 0xc0000005u32 as i32;

#[derive(Default)]
pub struct StartupTrace {
    pub in_startup: bool,
    adapter: Option<String>,
}

impl StartupTrace {
    pub fn observe(&mut self, line: &str) {
        match line {
            STARTING => {
                self.in_startup = true;
                self.adapter = None;
            }
            FINISHED => self.in_startup = false,
            _ if self.in_startup => {
                if let Some(key) = line.strip_prefix(ADAPTER_PREFIX) {
                    self.adapter = key
                        .split_once('-')
                        .filter(|(id, ordinal)| {
                            id.len() == 16
                                && id.bytes().all(|b| b.is_ascii_hexdigit())
                                && ordinal.parse::<usize>().is_ok()
                        })
                        .map(|_| key.to_owned());
                }
            }
            _ => {}
        }
    }
}

pub fn may_retry<'a>(args: impl IntoIterator<Item = &'a std::ffi::OsStr>) -> bool {
    fn set(name: &str) -> bool {
        std::env::var_os(name).is_some_and(|v| {
            let v = v.to_string_lossy();
            v != "0" && !v.eq_ignore_ascii_case("false")
        })
    }
    !args
        .into_iter()
        .any(|a| a == "--cpu" || a == "--strict-gpu")
        && !set("LEGE_DISABLE_GPU")
        && !set("WGPU_REQUIRE_REAL_GPU")
}

pub fn supervise(args: &[String], cancelled: impl Fn() -> bool) -> io::Result<ExitStatus> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(args).env(CHILD_ENV, "1").stderr(Stdio::piped());
    let mut retry = GpuStartupRetry::default();
    loop {
        let mut child = cmd.spawn()?;
        let mut stderr = BufReader::new(child.stderr.take().expect("piped stderr"));
        let mut trace = StartupTrace::default();
        let mut line = Vec::new();
        while stderr.read_until(b'\n', &mut line).unwrap_or(0) != 0 {
            trace.observe(String::from_utf8_lossy(&line).trim_end());
            let _ = io::stderr().write_all(&line);
            line.clear();
        }
        drop(stderr);
        let status = child.wait()?;
        if cancelled() {
            return Ok(status);
        }
        let Some(message) = retry.next(&mut cmd, status.code(), &trace) else {
            return Ok(status);
        };
        eprintln!("{message}");
    }
}

#[derive(Default)]
pub struct GpuStartupRetry {
    plain: bool,
    skipped: Vec<String>,
    cpu: bool,
}

impl GpuStartupRetry {
    pub fn next(
        &mut self,
        cmd: &mut Command,
        exit_code: Option<i32>,
        trace: &StartupTrace,
    ) -> Option<&'static str> {
        if self.cpu || !trace.in_startup || exit_code != Some(ACCESS_VIOLATION) {
            return None;
        }
        if !self.plain {
            self.plain = true;
            cmd.env("LEGE_GPU_STARTUP_PLAIN", "1");
            return Some(
                "GPU startup crashed. Retrying GPU initialization without optional device features.",
            );
        }
        if let Some(adapter) = &trace.adapter {
            if self.skipped.len() == 16 || self.skipped.contains(adapter) {
                return None;
            }
            self.skipped.push(adapter.clone());
            cmd.env("LEGE_GPU_STARTUP_SKIP", self.skipped.join(","));
            return Some("A GPU adapter crashed during startup. Trying any remaining adapters.");
        }
        self.cpu = true;
        cmd.env("LEGE_DISABLE_GPU", "1")
            .env("LEGE_GPU_STARTUP_RETRY", "1");
        Some(
            "GPU discovery crashed before identifying an adapter. Retrying with native CPU inference.",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_gpu_without_optional_features_then_skips_only_the_crashing_adapter() {
        let mut trace = StartupTrace::default();
        let mut retry = GpuStartupRetry::default();
        let mut cmd = Command::new("lege");
        let key = "fedcba0123456789-0";
        let crash = Some(ACCESS_VIOLATION);
        trace.observe(STARTING);
        trace.observe(&format!("{ADAPTER_PREFIX}{key}"));
        assert!(retry.next(&mut cmd, crash, &trace).is_some());
        assert!(retry.next(&mut cmd, crash, &trace).is_some());
        let vars: std::collections::HashMap<_, _> = cmd.get_envs().collect();
        assert_eq!(
            vars[std::ffi::OsStr::new("LEGE_GPU_STARTUP_SKIP")],
            Some(std::ffi::OsStr::new(key))
        );
        assert!(!vars.contains_key(std::ffi::OsStr::new("LEGE_DISABLE_GPU")));
        assert!(retry.next(&mut cmd, crash, &trace).is_none());
    }

    #[test]
    fn retries_unattributed_startup_crash_once_on_gpu_and_once_on_cpu() {
        let mut trace = StartupTrace::default();
        let mut retry = GpuStartupRetry::default();
        let mut cmd = Command::new("lege");
        let crash = Some(ACCESS_VIOLATION);
        assert!(retry.next(&mut cmd, crash, &trace).is_none());
        trace.observe(STARTING);
        assert!(retry.next(&mut cmd, Some(1), &trace).is_none());
        assert!(retry.next(&mut cmd, crash, &trace).is_some());
        trace.observe(&format!("{ADAPTER_PREFIX}fedcba0123456789-0"));
        trace.observe(&format!("{ADAPTER_PREFIX}-"));
        assert!(
            retry
                .next(&mut cmd, crash, &trace)
                .unwrap()
                .contains("native CPU")
        );
        assert!(retry.next(&mut cmd, crash, &trace).is_none());
    }

    #[test]
    fn never_restarts_after_gpu_startup_finishes() {
        let mut trace = StartupTrace::default();
        trace.observe(STARTING);
        trace.observe(FINISHED);
        assert!(
            GpuStartupRetry::default()
                .next(&mut Command::new("lege"), Some(ACCESS_VIOLATION), &trace)
                .is_none()
        );
    }
}
