//! JNI bindings for the Android host (`java/com/legeapp/lege/LegeNative.kt`). The package is encoded
//! in `JAVA_PACKAGE_PATH` (bridge.rs) and the `Java_…` symbol names (api.rs): change both to move it.
//! Progress is polled, not pushed: `FindClass` on a Rust-spawned thread sees only the system
//! ClassLoader, so all object construction stays on the host's thread.

#[cfg(target_os = "android")]
mod api;
#[cfg(target_os = "android")]
mod bridge;
#[cfg(target_os = "android")]
mod config;
#[cfg(target_os = "android")]
mod progress;
