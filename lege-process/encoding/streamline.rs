#[cfg(feature = "jp2-lam")]
pub use crate::encoding::jp2::{Jp2Settings, jp2_config};

use std::error::Error;

#[cfg(feature = "debug-logging")]
use std::collections::VecDeque;
#[cfg(feature = "debug-logging")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "debug-logging")]
use std::time::SystemTime;

use crate::encoding::encoders;

#[cfg(feature = "debug-logging")]
static DEBUG_LOG_BUFFER: std::sync::OnceLock<Arc<Mutex<VecDeque<String>>>> =
    std::sync::OnceLock::new();

#[cfg(feature = "debug-logging")]
const MAX_DEBUG_LOG_ENTRIES: usize = 1000;
#[cfg(feature = "debug-logging")]
pub fn log_debug_message(message: &str) {
    let buffer = DEBUG_LOG_BUFFER.get_or_init(|| Arc::new(Mutex::new(VecDeque::new())));

    if let Ok(mut log) = buffer.lock() {
        let timestamp = match SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
            Ok(duration) => {
                let total_secs = duration.as_secs();
                let hours = (total_secs / 3600) % 24;
                let minutes = (total_secs / 60) % 60;
                let seconds = total_secs % 60;
                format!("{:02}:{:02}:{:02}", hours, minutes, seconds)
            }
            Err(_) => "00:00:00".to_string(),
        };
        let formatted_message = format!("[{}] {}", timestamp, message);

        log.push_back(formatted_message);

        if log.len() > MAX_DEBUG_LOG_ENTRIES {
            log.pop_front();
        }
    }
}

#[cfg(feature = "debug-logging")]
pub fn get_debug_log_messages() -> Vec<String> {
    let buffer = DEBUG_LOG_BUFFER.get_or_init(|| Arc::new(Mutex::new(VecDeque::new())));

    if let Ok(log) = buffer.lock() {
        log.iter().cloned().collect()
    } else {
        Vec::new()
    }
}

#[cfg(feature = "debug-logging")]
pub fn clear_debug_log() {
    let buffer = DEBUG_LOG_BUFFER.get_or_init(|| Arc::new(Mutex::new(VecDeque::new())));

    if let Ok(mut log) = buffer.lock() {
        log.clear();
    }
}

#[cfg(not(feature = "debug-logging"))]
pub fn log_debug_message(_message: &str) {}

#[cfg(not(feature = "debug-logging"))]
pub fn get_debug_log_messages() -> Vec<String> {
    Vec::new()
}

#[cfg(not(feature = "debug-logging"))]
pub fn clear_debug_log() {}

#[derive(Debug, Clone)]
pub enum EncodingResult {
    Standard(Vec<u8>),
    Jbig2WithGlobals {
        page_data: Vec<u8>,
        global_data: Vec<u8>,
    },
}

impl EncodingResult {
    pub fn is_empty(&self) -> bool {
        match self {
            EncodingResult::Standard(data) => data.is_empty(),
            EncodingResult::Jbig2WithGlobals {
                page_data,
                global_data,
            } => page_data.is_empty() && global_data.is_empty(),
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            EncodingResult::Standard(data) => data,
            EncodingResult::Jbig2WithGlobals { page_data, .. } => page_data,
        }
    }

    pub fn into_vec(self) -> Vec<u8> {
        match self {
            EncodingResult::Standard(data) => data,
            EncodingResult::Jbig2WithGlobals { page_data, .. } => page_data,
        }
    }
}

pub struct ImageBuffer<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

#[derive(Debug, Clone)]
pub struct JpegSettings {
    pub quality: u8,
    pub baseline: bool,
    pub optimized: bool,
    pub downsample: bool,
}

impl Default for JpegSettings {
    fn default() -> Self {
        Self {
            quality: 50,
            baseline: true,
            optimized: true,
            downsample: true,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Jbig2Mode {
    Generic,
    Symbol,
    SymUnify,
}

impl Jbig2Mode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Symbol => "symbol",
            Self::SymUnify => "sym-unify",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Jbig2Settings {
    pub pdf_fragment_mode: bool,
    pub mode: Jbig2Mode,
    pub use_jbig2_halftone_segments: bool,
}

impl Default for Jbig2Settings {
    fn default() -> Self {
        Self {
            pdf_fragment_mode: true,
            mode: Jbig2Mode::Generic,
            use_jbig2_halftone_segments: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
// `floor` is a verified SSIMULACRA2 score at display size; the Jp2Lam preset drifts (80 = 52 at 0.8 MP, 14 at 50 MP).
pub struct Jp2DisplaySettings {
    // Source is resampled into this box: take pixel dimensions from encoded_size() or the stream, never the source.
    pub max_width: u32,
    pub max_height: u32,
    pub floor: u8,
    pub fallback_quality: u8,
}

impl Jp2DisplaySettings {
    // Corpus recommendation for e-reader pages: 65 if size dominates; 75 gives ~+5 points for +23% bytes.
    pub const DEFAULT_FLOOR: u8 = 70;

    #[cfg(feature = "jp2-lam")]
    pub fn encoded_size(&self, width: u32, height: u32) -> (u32, u32) {
        crate::encoding::jp2::display_profile(self, 3).encoded_size(width, height)
    }

    #[cfg(not(feature = "jp2-lam"))]
    pub fn encoded_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width, height)
    }

    // jp2lam never upscales and ignores sources below its 1.25x threshold.
    pub fn resamples_into(box_w: u32, box_h: u32, width: u32, height: u32) -> bool {
        Self {
            max_width: box_w,
            max_height: box_h,
            floor: Self::DEFAULT_FLOOR,
            fallback_quality: 0,
        }
        .encoded_size(width, height)
            != (width, height)
    }
}

#[derive(Debug, Clone)]
pub enum EncodingSettings {
    Jpeg(JpegSettings),
    Jbig2(Jbig2Settings),
    Ccitt4,
    Jp2Lam { quality: u8 },
    // Channels: 1 is scored as e-ink luminance, 3 as a colour panel.
    Jp2Display(Jp2DisplaySettings),
}

pub struct EncodingManager;

impl EncodingManager {
    pub fn encode(
        buffer: &ImageBuffer,
        settings: &EncodingSettings,
    ) -> Result<EncodingResult, Box<dyn Error>> {
        #[cfg(feature = "debug-logging")]
        let _start_time = std::time::Instant::now();

        let result = match settings {
            EncodingSettings::Jpeg(s) => {
                let data = encoders::jpeg::encode(
                    buffer.data,
                    buffer.width,
                    buffer.height,
                    buffer.channels,
                    s,
                )
                .map_err(|e| Box::new(e) as Box<dyn Error>)?;
                Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Standard(data))
            }
            EncodingSettings::Jbig2(s) => {
                let result = encoders::jbig2::encode(
                    buffer.data,
                    buffer.width,
                    buffer.height,
                    buffer.channels,
                    s,
                )
                .map_err(|e| Box::new(e) as Box<dyn Error>)?;

                if let Some(global_data) = result.global_data {
                    Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Jbig2WithGlobals {
                        page_data: result.page_data,
                        global_data,
                    })
                } else {
                    Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Standard(result.page_data))
                }
            }
            EncodingSettings::Ccitt4 => {
                let data = encoders::ccitt4::encode(
                    buffer.data,
                    buffer.width,
                    buffer.height,
                    buffer.channels,
                )
                .map_err(|e| Box::new(e) as Box<dyn Error>)?;
                Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Standard(data))
            }
            EncodingSettings::Jp2Lam { quality: _quality } => {
                #[cfg(feature = "jp2-lam")]
                {
                    let data = if buffer.channels == 1 {
                        encoders::jp2::encode_gray(
                            buffer.data,
                            buffer.width,
                            buffer.height,
                            *_quality,
                        )
                    } else {
                        encoders::jp2::encode_rgb(
                            buffer.data,
                            buffer.width,
                            buffer.height,
                            *_quality,
                        )
                    }
                    .map_err(|e| Box::new(e) as Box<dyn Error>)?;
                    Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Standard(data))
                }
                #[cfg(not(feature = "jp2-lam"))]
                Err(Box::new(crate::encoding::EncodingError::EncoderError(
                    "jp2-lam feature not enabled; rebuild with --features jp2-lam".to_string(),
                )) as Box<dyn Error>)
            }
            EncodingSettings::Jp2Display(_settings) => {
                #[cfg(feature = "jp2-lam")]
                {
                    let data = encoders::jp2::encode_display(
                        buffer.data,
                        buffer.width,
                        buffer.height,
                        buffer.channels,
                        _settings,
                    )
                    .map_err(|e| Box::new(e) as Box<dyn Error>)?;
                    Ok::<EncodingResult, Box<dyn Error>>(EncodingResult::Standard(data))
                }
                #[cfg(not(feature = "jp2-lam"))]
                Err(Box::new(crate::encoding::EncodingError::EncoderError(
                    "jp2-lam feature not enabled; rebuild with --features jp2-lam".to_string(),
                )) as Box<dyn Error>)
            }
        }?;

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jpeg_rgb() {
        let pixels = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let buffer = ImageBuffer {
            data: &pixels,
            width: 2,
            height: 2,
            channels: 3,
        };
        let settings = EncodingSettings::Jpeg(JpegSettings {
            quality: 90,
            baseline: true,
            optimized: true,
            downsample: true,
        });
        let result = EncodingManager::encode(&buffer, &settings);
        assert!(result.is_ok());
        let output = result.unwrap();
        assert!(!output.is_empty());
        assert_eq!(&output.as_slice()[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn halftone_region_encodes_dual_dot_and_tiny_fallback() {
        let ramp_32: Vec<u8> = (0..32 * 32).map(|i| ((i * 7) % 256) as u8).collect();
        let (globals_32, page_32) =
            encode_halftone_region_grayscale(&ramp_32, 32, 32).expect("32x32 halftone");
        assert!(!globals_32.is_empty());
        assert!(!page_32.is_empty());

        let ramp_8: Vec<u8> = (0..8 * 8).map(|i| ((i * 4) % 256) as u8).collect();
        let (globals_8, page_8) =
            encode_halftone_region_grayscale(&ramp_8, 8, 8).expect("8x8 halftone");
        assert!(!globals_8.is_empty());
        assert!(!page_8.is_empty());
    }
}

pub fn encode_halftone_region_grayscale(
    grayscale: &[u8],
    width: u32,
    height: u32,
) -> std::result::Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
    use jbig2enc_rust::{
        HalftoneOptions, HalftonePreset, Polarity, ToneCurve, encode_halftone_gray8,
    };

    // Callers pass linearized ink coverage from `halftone_ink_from_gray` (0 = paper white,
    // 255 = full black ink), so `Polarity::OneIsBlack` + `ToneCurve::LinearInk` preserves the
    // paper-white rolloff while using the 0.6.4 8x8 45-degree dual-dot supercell (65 smooth
    // levels, fixed pattern dictionary shared across pages in the PDF).
    let preset = if width >= 16 && height >= 16 {
        HalftonePreset::DualDot8x8
    } else {
        HalftonePreset::Default4x4
    };
    let options = HalftoneOptions::from_preset(preset)
        .with_polarity(Polarity::OneIsBlack)
        .with_tone_curve(ToneCurve::LinearInk);

    let result = encode_halftone_gray8(width, height, grayscale, width as usize, &options, true)?;
    let global_data = result
        .global_data
        .ok_or("JBIG2 halftone encoder returned no pattern dictionary globals")?;

    Ok((global_data, result.page_data))
}
