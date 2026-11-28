//! Typed, append-only, image-oriented PDF emitter: pages arrive in any order and are written at once
//! (arrival-order object ids). No parser, editing, encryption, incremental update or linearization.
//! Module contract: dev-notes/lege-pdf/write-PLAN.md.

pub mod artifact;
pub mod catalog;
pub mod content;
pub mod font;
pub mod images;
pub mod meta;
pub mod outline;
pub mod pages;
pub mod resources;
pub mod serialize;
pub mod sink;
pub mod text;
pub mod types;
pub mod writer;
pub mod xref;
