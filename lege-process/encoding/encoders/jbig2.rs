use crate::encoding::streamline::{Jbig2Mode, Jbig2Settings};
use crate::encoding::{EncodingError, Result};
use jbig2enc_rust::{
    BilevelImage, DocumentEncoder, ErrorKind, HalftoneOptions, HalftonePreset, Jbig2Config,
    Jbig2EncodeResult, Jbig2Error, Polarity, ToneCurve, encode_halftone_gray8,
};

fn bilevel_image_from_slice(
    input: &[u8],
    width: u32,
    height: u32,
    channels: u8,
) -> Result<BilevelImage<'_>> {
    if width == 0 || height == 0 {
        return Err(EncodingError::InvalidDimensions {
            format: "JBIG2",
            width,
            height,
        });
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| EncodingError::InvalidInput("Dimensions too large".to_string()))?;

    if input.len() < expected_len {
        return Err(EncodingError::InputBufferTooSmall);
    }

    let slice = &input[..expected_len];

    match channels {
        0 => BilevelImage::bytes(width, height, slice),
        // Never infer the convention from values: an all-black page is a valid all-zero grayscale buffer.
        // `gray8` marks pixels strictly below `threshold` as black, so 129 matches `value <= 128`.
        1 => BilevelImage::gray8(width, height, slice, 129),
        _ => {
            return Err(EncodingError::UnsupportedChannels {
                format: "JBIG2",
                channels,
            });
        }
    }
    .map_err(map_jbig2_error)
}

fn map_jbig2_error(err: Jbig2Error) -> EncodingError {
    match err.kind() {
        ErrorKind::InvalidInput => EncodingError::InvalidInput(err.to_string()),
        ErrorKind::ResourceLimit => {
            EncodingError::EncoderError(format!("JBIG2 resource limit exceeded: {err}"))
        }
        _ => EncodingError::EncoderError(err.to_string()),
    }
}

fn config_for_mode(mode: &Jbig2Mode) -> Jbig2Config {
    match mode {
        // Bit-exact generic region with TPGDON duplicate-line removal and canonical termination.
        Jbig2Mode::Generic => {
            let mut cfg = Jbig2Config::generic();
            cfg.canonical_arithmetic_termination = true;
            cfg
        }
        // Fast symbol dictionary with jbig2enc-rust 0.6.4 dictionary/text/residual optimizations.
        Jbig2Mode::Symbol => {
            let mut cfg = Jbig2Config::text();
            cfg.canonical_arithmetic_termination = true;
            cfg.pack_residuals = true;
            cfg
        }
        // Symbol unification with topology-safe substitution guard and 0.6.4 symbol optimizations.
        Jbig2Mode::SymUnify => Jbig2Config::text_symbol_unify_safe(),
    }
}

fn jbig2_debug_log_line(msg: &str) {
    if std::env::var("LEGE_JBIG2_DEBUG").ok().as_deref() != Some("1") {
        return;
    }
    let line = format!("[{}] {}\n", chrono_simple_now(), msg);
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(jbig2_debug_log_path())
        .and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()));
}

fn jbig2_debug_log_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("LEGE_JBIG2_DEBUG_LOG") {
        if !p.is_empty() {
            return std::path::PathBuf::from(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("jbig2-debug.log");
        }
    }
    std::env::current_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("jbig2-debug.log")
}

fn chrono_simple_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}.{:03}", d.as_secs(), d.subsec_millis())
}

pub fn encode(
    input: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    settings: &Jbig2Settings,
) -> Result<Jbig2EncodeResult> {
    let bilevel = bilevel_image_from_slice(input, width, height, channels)?;

    if std::env::var("LEGE_JBIG2_DEBUG").ok().as_deref() == Some("1") {
        let expected_len = (width as usize).saturating_mul(height as usize);
        let in_sample = expected_len.min(4096);
        let s = &input[..in_sample];
        let in_min = s.iter().copied().min().unwrap_or(0);
        let in_max = s.iter().copied().max().unwrap_or(0);
        let dark = match channels {
            0 => s.iter().filter(|&&b| b != 0).count(),
            _ => s.iter().filter(|&&b| b <= 128).count(),
        };
        jbig2_debug_log_line(&format!(
            "encode start: {}x{} ch={} mode={:?} backend={} len={} dark_in_first{}={} raw_in_min={} raw_in_max={}",
            width,
            height,
            channels,
            settings.mode,
            crate::encoding::active_jbig2_backend_info(),
            expected_len,
            in_sample,
            dark,
            in_min,
            in_max
        ));
    }

    log::debug!(
        "JBIG2 encode: {}x{}, {} bytes, mode={:?}, halftone_segments={}",
        width,
        height,
        (width as usize).saturating_mul(height as usize),
        settings.mode,
        settings.use_jbig2_halftone_segments,
    );

    if settings.use_jbig2_halftone_segments {
        if !settings.pdf_fragment_mode {
            return Err(EncodingError::EncoderError(
                "JBIG2 halftone segments require pdf_fragment_mode (PDF embedding)".to_string(),
            ));
        }
        let expected_len = (width as usize).saturating_mul(height as usize);
        let polarity = if channels == 0 {
            Polarity::OneIsBlack
        } else {
            Polarity::ZeroIsBlack
        };
        let preset = if width >= 16 && height >= 16 {
            HalftonePreset::DualDot8x8
        } else {
            HalftonePreset::Default4x4
        };
        let options = HalftoneOptions::from_preset(preset)
            .with_polarity(polarity)
            .with_tone_curve(ToneCurve::LinearInk);
        let out = encode_halftone_gray8(
            width,
            height,
            &input[..expected_len],
            width as usize,
            &options,
            true,
        )
        .map_err(map_jbig2_error)?;
        jbig2_debug_log_line(&format!(
            "encode (jbig2halftone): page_len={} global_len={}",
            out.page_data.len(),
            out.global_data.as_ref().map_or(0, Vec::len)
        ));
        return Ok(out);
    }

    let config = config_for_mode(&settings.mode);
    let mut encoder = DocumentEncoder::new(config).map_err(|e| {
        log::error!("JBIG2 encoder initialization failed: {:?}", e);
        map_jbig2_error(e)
    })?;
    encoder.add_page(&bilevel).map_err(|e| {
        log::error!("JBIG2 page ingest failed: {:?}", e);
        map_jbig2_error(e)
    })?;

    let out = if settings.pdf_fragment_mode {
        let split = encoder.finish_pdf().map_err(|e| {
            log::error!("JBIG2 encoding failed: {:?}", e);
            map_jbig2_error(e)
        })?;
        let mut streams = split.page_streams.into_iter();
        let page_data = streams.next().ok_or_else(|| {
            EncodingError::EncoderError("JBIG2 encoder returned no page stream".to_string())
        })?;
        Jbig2EncodeResult {
            global_data: split.global_segments,
            page_data,
        }
    } else {
        let page_data = encoder.finish_file().map_err(|e| {
            log::error!("JBIG2 encoding failed: {:?}", e);
            map_jbig2_error(e)
        })?;
        Jbig2EncodeResult {
            global_data: None,
            page_data,
        }
    };

    if std::env::var("LEGE_JBIG2_DEBUG").ok().as_deref() == Some("1") {
        let head: String = out
            .page_data
            .iter()
            .take(12)
            .map(|b| format!("{:02x}", b))
            .collect::<Vec<_>>()
            .join(" ");
        jbig2_debug_log_line(&format!(
            "encode done: page_len={} global_len={} page_head12={}",
            out.page_data.len(),
            out.global_data.as_ref().map(|g| g.len()).unwrap_or(0),
            head
        ));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{bilevel_image_from_slice, encode};
    use crate::encoding::EncodingError;
    use crate::encoding::streamline::{Jbig2Mode, Jbig2Settings};

    #[test]
    fn all_black_grayscale_is_not_misread_as_logical_background() {
        let image = bilevel_image_from_slice(&[0, 0, 0, 0], 2, 2, 1).expect("bilevel");
        let bits = image.to_bit_image().expect("bitimage");
        for y in 0..2 {
            for x in 0..2 {
                assert!(bits.get_usize(x, y));
            }
        }
    }

    #[test]
    fn logical_binary_input_keeps_zero_as_background() {
        let image = bilevel_image_from_slice(&[0, 1, 255, 0], 2, 2, 0).expect("bilevel");
        let bits = image.to_bit_image().expect("bitimage");
        assert!(!bits.get_usize(0, 0));
        assert!(bits.get_usize(1, 0));
        assert!(bits.get_usize(0, 1));
        assert!(!bits.get_usize(1, 1));
    }

    #[test]
    fn grayscale_threshold_boundary_keeps_128_black_and_129_white() {
        let image = bilevel_image_from_slice(&[128, 129, 0, 255], 2, 2, 1).expect("bilevel");
        let bits = image.to_bit_image().expect("bitimage");
        assert!(bits.get_usize(0, 0));
        assert!(!bits.get_usize(1, 0));
        assert!(bits.get_usize(0, 1));
        assert!(!bits.get_usize(1, 1));
    }

    #[test]
    fn zero_sized_page_is_rejected() {
        assert!(matches!(
            bilevel_image_from_slice(&[], 0, 1, 1),
            Err(EncodingError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn all_jbig2_modes_encode_pdf_fragments() {
        let (w, h) = (64u32, 64u32);
        let mut pixels = vec![255u8; (w * h) as usize];
        for row in 0..4 {
            for col in 0..4 {
                let ox = col * 14 + 4;
                let oy = row * 14 + 4;
                for y in oy..oy + 8 {
                    for x in ox..ox + 6 {
                        if y == oy || y == oy + 7 || x == ox || x == ox + 5 {
                            pixels[(y * w + x) as usize] = 0;
                        }
                    }
                }
            }
        }
        for mode in [Jbig2Mode::Generic, Jbig2Mode::Symbol, Jbig2Mode::SymUnify] {
            let settings = Jbig2Settings {
                pdf_fragment_mode: true,
                mode: mode.clone(),
                use_jbig2_halftone_segments: false,
            };
            let result = encode(&pixels, w, h, 1, &settings).expect("encode");
            assert!(!result.page_data.is_empty(), "{mode:?} emitted empty page");
        }
    }
}
