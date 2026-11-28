//! Java `LegeParams` (`java/com/legeapp/lege/LegeParams.kt`) to `PipelineConfig`: a deliberate subset of
//! the setters, passed as one object so a new knob is a field on both sides, not a signature change.

use anyhow::{Context, Result};
use jni::JNIEnv;
use jni::objects::{JObject, JString};

use lege::PipelineConfig;
use lege::color::BinarizationConfig;
use lege::margin::MarginSettings;
use lege::pipeline::PageRange;
use std::path::PathBuf;

fn string_field(env: &mut JNIEnv<'_>, params: &JObject<'_>, name: &str) -> Result<Option<String>> {
    let value = env
        .get_field(params, name, "Ljava/lang/String;")
        .with_context(|| format!("LegeParams.{name} is missing or not a String"))?
        .l()
        .with_context(|| format!("LegeParams.{name} is not an object"))?;

    if value.is_null() {
        return Ok(None);
    }

    let text: String = env
        .get_string(&JString::from(value))
        .with_context(|| format!("LegeParams.{name} is not readable"))?
        .into();

    Ok(Some(text).filter(|text| !text.trim().is_empty()))
}

fn int_field(env: &mut JNIEnv<'_>, params: &JObject<'_>, name: &str) -> Result<i32> {
    env.get_field(params, name, "I")
        .with_context(|| format!("LegeParams.{name} is missing or not an int"))?
        .i()
        .with_context(|| format!("LegeParams.{name} is not an int"))
}

fn bool_field(env: &mut JNIEnv<'_>, params: &JObject<'_>, name: &str) -> Result<bool> {
    env.get_field(params, name, "Z")
        .with_context(|| format!("LegeParams.{name} is missing or not a boolean"))?
        .z()
        .with_context(|| format!("LegeParams.{name} is not a boolean"))
}

pub(crate) fn from_java(env: &mut JNIEnv<'_>, params: &JObject<'_>) -> Result<PipelineConfig> {
    // PipelineConfig::new, not Default: Default panics on error, unwanted at an FFI boundary.
    let mut config = PipelineConfig::new().context("failed to build a default pipeline config")?;

    let target_height = int_field(env, params, "targetHeight")?;
    if target_height > 0 {
        config
            .set_target_height(target_height as u32)
            .context("invalid targetHeight")?;
    }

    // Set before anything that reads it back: text_format picks the pipeline, and set_dither_images differs for CCITT4.
    let output_format = string_field(env, params, "outputFormat")?.unwrap_or_else(|| "pdf".into());
    match output_format.as_str() {
        "pdf" => {}
        "djvu" => config
            .set_text_format("djvu")
            .context("failed to select DjVu output")?,
        _ => anyhow::bail!("unsupported outputFormat `{output_format}`"),
    }

    config.set_enable_layout_detection(bool_field(env, params, "enableLayoutDetection")?);
    let enable_ocr = bool_field(env, params, "enableOcr")?;
    config.set_enable_ocr(enable_ocr);
    config.set_high_quality_output(bool_field(env, params, "highQualityOutput")?);
    config.set_invert_input(bool_field(env, params, "invertInput")?);
    config.set_slow_ocr(bool_field(env, params, "slowOcr")?);
    config.set_enable_auto_toc(enable_ocr);
    config.set_jpeg_compat(bool_field(env, params, "jpegCompat")?);
    config.set_crop_free_aspect(true);
    let dither_images = bool_field(env, params, "ditherImages")?;
    config.set_dither_images(dither_images);
    config.set_keep_original_images(!dither_images);

    config.set_binarization(BinarizationConfig::default());

    if bool_field(env, params, "flattenPage")? {
        config.set_flatten(Some(lege::dewarp::Settings::default()));
    }

    let margin_mode = string_field(env, params, "marginMode")?.unwrap_or_else(|| "none".into());
    let margin = match margin_mode.as_str() {
        "none" => MarginSettings::None,
        "center" => MarginSettings::StandardizeAndCenter,
        "crop" => MarginSettings::CropAndResize,
        "reflow" => MarginSettings::None,
        _ => anyhow::bail!("unsupported marginMode `{margin_mode}`"),
    };
    config.set_margin_settings(margin);
    config.set_enable_reflow(margin_mode == "reflow");

    if let Some(path) = string_field(env, params, "epubSidecarPath")? {
        config.set_epub_sidecar_output(Some(PathBuf::from(path)));
    }

    if let Some(range) = string_field(env, params, "pageRange")? {
        let parsed =
            PageRange::parse(&range).with_context(|| format!("invalid pageRange `{range}`"))?;
        config.set_no_cover_page(parsed.start != 1);
        config.set_page_range(Some(parsed));
    }

    config.validate().context("pipeline config is not valid")?;
    Ok(config)
}
