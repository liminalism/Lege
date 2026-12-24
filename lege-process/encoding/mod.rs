use std::error::Error;
use std::fmt;
pub mod prelude;

pub mod streamline;

pub mod bitrows;
pub mod glyphfont;
pub mod straighten;
pub mod vectorize;

pub mod encoders;

#[cfg(feature = "jp2-lam")]
pub mod jp2;
#[cfg(not(feature = "jp2-lam"))]
pub mod jp2 {
    use super::{EncodingError, Result};

    pub fn encode_gray_document(
        _data: &[u8],
        _width: u32,
        _height: u32,
        _quality: u8,
    ) -> Result<Vec<u8>> {
        Err(EncodingError::EncoderError(
            "JPEG2000 support requires the jp2-lam feature".to_string(),
        ))
    }

    pub fn encode_rgb(_data: &[u8], _width: u32, _height: u32, _quality: u8) -> Result<Vec<u8>> {
        Err(EncodingError::EncoderError(
            "JPEG2000 support requires the jp2-lam feature".to_string(),
        ))
    }

    pub fn jp2_dimensions(_bytes: &[u8]) -> Result<(u32, u32)> {
        Err(EncodingError::EncoderError(
            "JPEG2000 support requires the jp2-lam feature".to_string(),
        ))
    }
}

pub mod jpeg;

pub type Result<T> = std::result::Result<T, EncodingError>;

#[derive(Debug)]
pub enum EncodingError {
    InvalidInput(String),
    EncoderError(String),
    IoError(String),
    MemoryError(String),
    Quantization(String),
    Compression(String),
    InputBufferTooSmall,
    InvalidDimensions {
        format: &'static str,
        width: u32,
        height: u32,
    },
    UnsupportedChannels {
        format: &'static str,
        channels: u8,
    },
}

impl fmt::Display for EncodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodingError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            EncodingError::EncoderError(msg) => write!(f, "Encoder error: {}", msg),
            EncodingError::IoError(msg) => write!(f, "I/O error: {}", msg),
            EncodingError::MemoryError(msg) => write!(f, "Memory error: {}", msg),
            EncodingError::Quantization(msg) => write!(f, "Quantization error: {}", msg),
            EncodingError::Compression(msg) => write!(f, "Compression error: {}", msg),
            EncodingError::InputBufferTooSmall => {
                write!(f, "Input buffer is too small for the specified dimensions")
            }
            EncodingError::InvalidDimensions {
                format,
                width,
                height,
            } => {
                write!(f, "Invalid dimensions for {}: {}x{}", format, width, height)
            }
            EncodingError::UnsupportedChannels { format, channels } => {
                write!(
                    f,
                    "Unsupported number of channels for {}: {}. Expected 3 (RGB) or 4 (RGBA).",
                    format, channels
                )
            }
        }
    }
}

impl Error for EncodingError {}

impl From<Box<dyn Error>> for EncodingError {
    fn from(err: Box<dyn Error>) -> Self {
        EncodingError::EncoderError(err.to_string())
    }
}

impl From<std::io::Error> for EncodingError {
    fn from(err: std::io::Error) -> Self {
        EncodingError::IoError(err.to_string())
    }
}

impl From<&'static str> for EncodingError {
    fn from(err: &'static str) -> Self {
        EncodingError::EncoderError(err.to_string())
    }
}

impl From<String> for EncodingError {
    fn from(err: String) -> Self {
        EncodingError::EncoderError(err)
    }
}

impl From<anyhow::Error> for EncodingError {
    fn from(err: anyhow::Error) -> Self {
        EncodingError::EncoderError(err.to_string())
    }
}

pub fn active_jbig2_backend_info() -> String {
    "jbig2enc-rust (symbol dictionary + parallel)".to_string()
}

pub use streamline::*;
