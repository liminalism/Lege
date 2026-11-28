//! Version management for Lege
//!
//! Handles the separation between internal development version and external user-facing version.

use std::env;

const INTERNAL_VERSION: &str = env!("CARGO_PKG_VERSION");

const EXTERNAL_VERSION: &str = env!(
    "LEGE_EXTERNAL_VERSION",
    "External version not set at build time, using internal version"
);

pub fn external_version() -> &'static str {
    if EXTERNAL_VERSION == "External version not set at build time" {
        INTERNAL_VERSION
    } else {
        EXTERNAL_VERSION
    }
}

pub fn internal_version() -> &'static str {
    INTERNAL_VERSION
}

pub fn display_version() -> &'static str {
    external_version()
}
