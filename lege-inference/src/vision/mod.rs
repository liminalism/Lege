//! Lege Vision CPU and WGPU inference.
//!
//! This module vendors the production inference runtime from the WGPU bridge.
//! CLI/tester-only entry points and oracle helpers are intentionally excluded.

pub(crate) use ::wgpu;

pub(crate) mod decode;
pub(crate) mod onnx;
pub(crate) mod onnx_pb;
pub(crate) mod ops;
pub(crate) mod preprocess;
pub(crate) mod reference;
pub(crate) mod runtime;
pub(crate) mod session;

mod api;
mod backend;
mod execution;

pub use backend::{CpuError, InferenceJob, Policy, Provider, Selection, Unavailable};
pub use execution::InferenceSession;

pub use api::{DEWARP_PORTRAIT, DEWARP_STRIDE, DewarpNet, DewarpOutput, hardware_gpu_available};
pub use api::{
    Detector, RecLine, RecRecognizer, RecWord, SauvolaConfig, SauvolaCpuProcessor,
    SauvolaProcessor, TextBox, TokenRecognizer, TokenRecognizerConfig, TokenSequence,
};
#[cfg(feature = "layout-detection")]
pub use api::{
    LayoutConfig, LayoutDetection, LayoutDetector, is_layout_gpu_device_error,
    is_layout_software_adapter_error,
};
pub use decode::db::PpOcrGeneration;
pub use memmap2::Mmap;
pub use onnx::types::WeightQuantMode;
pub use reference::Tensor;
pub use session::{CompiledOnnxSession, OnnxSession, ParsedOnnxModel, map_onnx_file};
