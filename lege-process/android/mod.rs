//! Android-only code, behind the `android` feature; shared code reaches it through short delegations,
//! not inline `cfg`s. `core/lib.rs` rejects Android builds without the feature: shared fallbacks
//! (8 GB RAM, `data_dir` = ".") compile there and then misbehave silently.

pub mod logging;
pub mod platform;

pub use platform::{AndroidEnv, available_ram_gb, cache_dir, data_dir, env, init};
