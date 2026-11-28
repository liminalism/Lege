//! Android GPU policy.
//!
//! Compiles only with the `android` feature; see the `compile_error!` in
//! `lib.rs` for why targeting Android without it is rejected.

// Vulkan only: GLES 3.1 guarantees 4 storage buffers per stage and the conv bind group uses 5.
pub fn default_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN
}
