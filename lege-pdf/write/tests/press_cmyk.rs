use flate2::read::ZlibDecoder;
use lege_pdf_write::{
    artifact::{PageRotation, PdfImageElement, PdfImageResource, PdfPageArtifact},
    meta::{PdfProfile, PressOutputIntent},
    types::{Affine, PdfRect},
    writer::DocumentWriter,
};
use std::{io::Read, sync::Arc};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn page(image: PdfImageResource) -> PdfPageArtifact {
    PdfPageArtifact {
        index: 0,
        media_box: PdfRect::from_size(50.0, 10.0),
        elements: Box::new([PdfImageElement {
            image,
            transform: Affine::scale_translate(50.0, 10.0, 0.0, 0.0),
        }]),
        fills: Box::new([]),
        text_layer: None,
        glyph_layer: None,
        rotation: PageRotation::Upright,
    }
}

fn position(bytes: &[u8], marker: &[u8]) -> Result<usize> {
    bytes
        .windows(marker.len())
        .position(|value| value == marker)
        .ok_or_else(|| format!("missing PDF marker {:?}", String::from_utf8_lossy(marker)).into())
}

fn samples() -> [[u16; 4]; 5] {
    [
        [65_535, 0, 0, 0],
        [0, 65_535, 0, 0],
        [0, 0, 0, 65_535],
        [0x0102, 0x4050, 0xfefe, 0x8020],
        [65_535, 65_535, 65_535, 40_000],
    ]
}

#[test]
fn writes_lossless_sixteen_bit_cmyk_samples_in_pdf_order() -> Result<()> {
    let colors = samples();
    assert!(PdfImageResource::cmyk16(0, 1, &[]).is_err());
    assert!(PdfImageResource::cmyk16(5, 2, &colors).is_err());
    assert!(PdfImageResource::cmyk16(u32::MAX, u32::MAX, &colors).is_err());
    let mut legacy = DocumentWriter::with_profile(Vec::new(), 1, PdfProfile::Pdf14)?;
    assert!(
        legacy
            .add_page(&page(PdfImageResource::cmyk16(5, 1, &colors)?))
            .is_err()
    );
    let image = PdfImageResource::cmyk16(5, 1, &colors)?;
    assert_eq!((image.width(), image.height()), (5, 1));
    let mut writer = DocumentWriter::new(Vec::new(), 1)?;
    writer.add_page(&page(image))?;
    let bytes = writer.finalize()?;
    let start = position(&bytes, b"/Subtype /Image")?;
    let stream = b"stream\n";
    let body = start + position(&bytes[start..], stream)? + stream.len();
    let dictionary = &bytes[start..body];
    position(dictionary, b"/ColorSpace /DeviceCMYK")?;
    position(dictionary, b"/BitsPerComponent 16")?;
    position(dictionary, b"/Interpolate false")?;
    let mut raw = Vec::new();
    ZlibDecoder::new(&bytes[body..]).read_to_end(&mut raw)?;
    let expected: Vec<_> = colors
        .into_iter()
        .flatten()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(raw, expected);
    Ok(())
}

#[test]
#[ignore = "set LEGE_PRESS_PROFILE and LEGE_PRESS_PDF for the real profile/plate check"]
fn press_pdf_embeds_the_exact_destination_profile() -> Result<()> {
    let profile: Arc<[u8]> =
        std::fs::read(std::env::var_os("LEGE_PRESS_PROFILE").ok_or("missing press profile path")?)?
            .into();
    assert!(PressOutputIntent::new("", profile.clone()).is_err());
    assert!(PressOutputIntent::new("   ", profile.clone()).is_err());
    assert!(PressOutputIntent::new("FOGRA51", Arc::from(&profile[..70])).is_err());
    let mut rgb = profile.to_vec();
    rgb[16..20].copy_from_slice(b"RGB ");
    assert!(PressOutputIntent::new("FOGRA51", rgb.into()).is_err());
    let mut version = profile.to_vec();
    version[8] = 3;
    assert!(PressOutputIntent::new("FOGRA51", version.into()).is_err());
    let intent = PressOutputIntent::new("FOGRA51", profile.clone())?;
    let mut writer = DocumentWriter::with_press_intent(Vec::new(), 1, intent)?;
    writer.add_page(&page(PdfImageResource::cmyk16(5, 1, &samples())?))?;
    let bytes = writer.finalize()?;
    assert!(bytes.starts_with(b"%PDF-1.6"));
    position(&bytes, b"/OutputIntents [")?;
    position(&bytes, b"/S /GTS_PDFX")?;
    position(&bytes, b"/OutputConditionIdentifier (FOGRA51)")?;
    position(&bytes, b"/DestOutputProfile ")?;
    position(&bytes, b"/N 4")?;
    position(&bytes, &profile[..256])?;
    let conformance = b"GTS_PDFXVersion";
    assert!(!bytes.windows(conformance.len()).any(|w| w == conformance));
    std::fs::write(
        std::env::var_os("LEGE_PRESS_PDF").ok_or("missing output PDF path")?,
        bytes,
    )?;
    Ok(())
}
