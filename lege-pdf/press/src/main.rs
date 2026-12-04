use std::env::args_os;
use std::fs::{File, rename, symlink_metadata, write};
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::sync::Arc;

use color_gamut::ink::InkTable;
use color_icc::{Limits, Profile};
use lege_pdf_write::{
    artifact::{PageRotation, PdfImageElement, PdfImageResource, PdfPageArtifact},
    meta::PressOutputIntent,
    types::{Affine, PdfRect},
    writer::DocumentWriter,
};
use lege_press_raster::{Result, read_source, verify_intent};
use print_sdk::{PreflightRequest, preflight};
use sha2::{Digest, Sha256};

const SOURCE_LIMIT: u64 = 128 * 1024 * 1024;
const PRESS_LIMIT: u64 = 64 * 1024 * 1024;
const ARTIFACT_LIMIT: u64 = 48 + 8 * 17u64.pow(4) + 32;

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(format!("{} exceeds the {} byte limit", path.display(), limit).into());
    }
    Ok(bytes)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{:02x}", byte)).collect()
}

fn tac(pixel: &[u16; 4]) -> u32 {
    pixel.iter().map(|&value| value as u32).sum()
}

fn main() -> Result<()> {
    let args: Vec<_> = args_os().skip(1).collect();
    let [source_path, press_path, artifact_path, output] = args.as_slice() else {
        return Err(
            "usage: lege-press-raster SOURCE.pdf PRESS.icc TABLE.ink NEW_OUTPUT_DIR".into(),
        );
    };
    let output = Path::new(output);
    require_absent(output)?;

    let source = read_bounded(Path::new(source_path), SOURCE_LIMIT)?;
    let press = read_bounded(Path::new(press_path), PRESS_LIMIT)?;
    let artifact = read_bounded(Path::new(artifact_path), ARTIFACT_LIMIT)?;

    let profile = Profile::parse(&press, &Limits::default())?;
    if profile.class != *b"prtr" || profile.space != *b"CMYK" {
        return Err("press profile is not a CMYK printer profile".into());
    }

    let press_digest = sha256(&press);
    let press_hex = hex(&press_digest);
    let raster = read_source(&source, &press_hex)?;
    let table = InkTable::from_artifact(&artifact, press_digest)?;

    let mut corrected = Vec::with_capacity(raster.pixels.len() / 8);
    let mut changed_samples = 0u64;
    let mut max_tac_input_u16 = 0u32;
    let mut max_tac_output_u16 = 0u32;
    for chunk in raster.pixels.chunks_exact(8) {
        let pixel = [
            u16::from_be_bytes([chunk[0], chunk[1]]),
            u16::from_be_bytes([chunk[2], chunk[3]]),
            u16::from_be_bytes([chunk[4], chunk[5]]),
            u16::from_be_bytes([chunk[6], chunk[7]]),
        ];
        let output_pixel = table.evaluate(pixel);
        changed_samples += u64::from(output_pixel != pixel);
        max_tac_input_u16 = max_tac_input_u16.max(tac(&pixel));
        max_tac_output_u16 = max_tac_output_u16.max(tac(&output_pixel));
        corrected.push(output_pixel);
    }

    let image = PdfImageResource::cmyk16(raster.width, raster.height, &corrected)?;
    let page = PdfPageArtifact {
        index: 0,
        media_box: PdfRect::from_size(raster.page_width, raster.page_height),
        elements: Box::new([PdfImageElement {
            image,
            transform: Affine::scale_translate(raster.page_width, raster.page_height, 0.0, 0.0),
        }]),
        fills: Box::new([]),
        text_layer: None,
        glyph_layer: None,
        rotation: PageRotation::Upright,
    };

    let intent = PressOutputIntent::new(&raster.condition, Arc::<[u8]>::from(press.as_slice()))?;
    let mut writer = DocumentWriter::with_press_intent(Vec::new(), 1, intent)?;
    writer.add_page(&page)?;
    let pdf = writer.finalize()?;
    verify_intent(&pdf, &press_hex)?;

    let envelope = preflight(&PreflightRequest::new(&pdf).with_rules(include_bytes!(
        "../../../../color-print-project/profiles/offset-cmyk-x4.toml"
    )))?;

    let output_digest = sha256(&pdf);
    let report = serde_json::json!({
        "schema_version": 1,
        "source_sha256": hex(&sha256(&source)),
        "press_sha256": press_hex,
        "artifact_sha256": hex(&sha256(&artifact)),
        "output_sha256": hex(&output_digest),
        "sample_count": corrected.len(),
        "changed_samples": changed_samples,
        "max_tac_input_u16": max_tac_input_u16,
        "max_tac_output_u16": max_tac_output_u16,
        "preflight": envelope,
    });
    let report_bytes = serde_json::to_vec_pretty(&report)?;

    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging = tempfile::Builder::new()
        .prefix(".lege-press-")
        .tempdir_in(parent)?;
    write(staging.path().join("corrected.pdf"), &pdf)?;
    write(staging.path().join("correction.json"), &report_bytes)?;
    require_absent(output)?;
    Ok(rename(staging.path(), output)?)
}

fn require_absent(output: &Path) -> Result<()> {
    match symlink_metadata(output) {
        Ok(_) => Err(format!("{} already exists", output.display()).into()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}
