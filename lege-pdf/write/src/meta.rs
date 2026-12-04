//! All profile-dependent decisions live here. Honesty gap: PdfA1b reproduces the old writer's claims
//! (OutputIntent, MarkInfo, Info) without XMP or an embedded ICC profile, so it is not conformant.
//! The time is injected (`pdf_date`) to keep the crate free of a clock dependency.

use std::io::Write;
use std::sync::Arc;

use crate::serialize::{write_literal_string, write_name, write_text_string};
use crate::sink::{PdfSink, StreamBody};
use crate::types::{ObjectId, Result, WriteError};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PdfProfile {
    Pdf14,
    Pdf16,
    #[default]
    Pdf17,
    PdfA1b,
}

impl PdfProfile {
    pub fn version(&self) -> &'static str {
        match self {
            PdfProfile::Pdf14 | PdfProfile::PdfA1b => "1.4",
            PdfProfile::Pdf16 => "1.6",
            PdfProfile::Pdf17 => "1.7",
        }
    }

    pub fn wants_pdfa_metadata(&self) -> bool {
        matches!(self, PdfProfile::PdfA1b)
    }

    // Object streams are not allowed under PDF/A-1.
    pub fn allows_object_streams(&self) -> bool {
        false
    }
}

// `pdf_date` is preformatted: `D:YYYYMMDDHHmmSS±HH'mm'`.
#[derive(Debug)]
pub struct DocumentMeta {
    pub profile: PdfProfile,
    pub pdf_date: Option<String>,
    pub title: String,
    pub author: String,
    pub producer: String,
    pub creator: String,
    pub subject: String,
    pub keywords: String,
}

impl Default for DocumentMeta {
    fn default() -> Self {
        Self {
            profile: PdfProfile::default(),
            pdf_date: None,
            title: "Document".to_string(),
            author: "Lege".to_string(),
            producer: "Lege PDF Generator".to_string(),
            creator: "Lege".to_string(),
            subject: "PDF/A Document".to_string(),
            keywords: "PDF/A-1b".to_string(),
        }
    }
}

pub fn write_output_intent<W: Write>(sink: &mut PdfSink<W>) -> Result<ObjectId> {
    let id = sink.alloc_id();
    let mut d = Vec::new();
    d.extend_from_slice(b"<<");
    key(&mut d, b"Type");
    write_name(&mut d, b"OutputIntent");
    key(&mut d, b"S");
    write_name(&mut d, b"GTS_PDFA1");
    key(&mut d, b"OutputConditionIdentifier");
    write_literal_string(&mut d, b"sRGB IEC61966-2.1");
    key(&mut d, b"Info");
    write_literal_string(&mut d, b"sRGB IEC61966-2.1");
    key(&mut d, b"OutputCondition");
    write_literal_string(&mut d, b"sRGB IEC61966-2.1");
    key(&mut d, b"RegistryName");
    write_literal_string(&mut d, b"http://www.color.org");
    d.extend_from_slice(b">>");
    sink.write_indirect(id, &d)?;
    Ok(id)
}

// A validated CMYK destination profile, ready to embed verbatim.
#[derive(Clone)]
pub struct PressOutputIntent {
    condition: String,
    profile: Arc<[u8]>,
}

impl std::fmt::Debug for PressOutputIntent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PressOutputIntent")
            .field("condition", &self.condition)
            .field(
                "profile",
                &format_args!("{} bytes (redacted)", self.profile.len()),
            )
            .finish()
    }
}

const ICC_HEADER_LEN: usize = 128;
const PRESS_PROFILE_MAX_BYTES: usize = 64 * 1024 * 1024;

impl PressOutputIntent {
    pub fn new(condition: &str, profile: Arc<[u8]>) -> Result<Self> {
        if condition.trim().is_empty() {
            return Err(press_error("the output condition identifier is empty"));
        }
        if profile.len() > PRESS_PROFILE_MAX_BYTES {
            return Err(press_error("the ICC profile exceeds the 64 MiB ceiling"));
        }
        if profile.len() < ICC_HEADER_LEN {
            return Err(press_error("the ICC profile header is truncated"));
        }
        if profile[8] != 2 && profile[8] != 4 {
            return Err(press_error("the ICC profile major version is unsupported"));
        }
        let declared = u32::from_be_bytes([profile[0], profile[1], profile[2], profile[3]]);
        if declared as usize != profile.len() {
            return Err(press_error(
                "the ICC profile size does not match its declared header size",
            ));
        }
        if &profile[12..16] != b"prtr" {
            return Err(press_error("the ICC profile is not a printer profile"));
        }
        if &profile[16..20] != b"CMYK" {
            return Err(press_error("the ICC profile colour space is not CMYK"));
        }
        if &profile[36..40] != b"acsp" {
            return Err(press_error("the ICC profile signature is missing"));
        }
        Ok(Self {
            condition: condition.to_string(),
            profile,
        })
    }
}

fn press_error(message: &str) -> WriteError {
    WriteError::InvalidArtifact(message.to_string())
}

pub fn write_press_output_intent<W: Write>(
    sink: &mut PdfSink<W>,
    intent: &PressOutputIntent,
) -> Result<ObjectId> {
    let profile_id = sink.alloc_id();
    let mut pdict = Vec::new();
    pdict.extend_from_slice(b"<</Length ");
    crate::serialize::write_u64(&mut pdict, intent.profile.len() as u64);
    pdict.extend_from_slice(b"/N 4/Alternate /DeviceCMYK>>");
    sink.write_stream(
        profile_id,
        &pdict,
        &StreamBody::Shared(intent.profile.clone()),
    )?;

    let id = sink.alloc_id();
    let mut d = Vec::new();
    d.extend_from_slice(b"<<");
    key(&mut d, b"Type");
    write_name(&mut d, b"OutputIntent");
    key(&mut d, b"S");
    write_name(&mut d, b"GTS_PDFX");
    key(&mut d, b"OutputConditionIdentifier");
    write_text_string(&mut d, &intent.condition);
    key(&mut d, b"DestOutputProfile");
    crate::serialize::write_ref(&mut d, profile_id);
    d.extend_from_slice(b">>");
    sink.write_indirect(id, &d)?;
    Ok(id)
}

pub fn write_info<W: Write>(sink: &mut PdfSink<W>, meta: &DocumentMeta) -> Result<ObjectId> {
    let id = sink.alloc_id();
    let mut d = Vec::new();
    d.extend_from_slice(b"<<");
    kv_text(&mut d, b"Producer", &meta.producer);
    kv_text(&mut d, b"Creator", &meta.creator);
    if let Some(date) = &meta.pdf_date {
        kv_text(&mut d, b"CreationDate", date);
        kv_text(&mut d, b"ModDate", date);
    }
    kv_text(&mut d, b"Title", &meta.title);
    kv_text(&mut d, b"Author", &meta.author);
    kv_text(&mut d, b"Subject", &meta.subject);
    kv_text(&mut d, b"Keywords", &meta.keywords);
    key(&mut d, b"Trapped");
    write_name(&mut d, b"False");
    d.extend_from_slice(b">>");
    sink.write_indirect(id, &d)?;
    Ok(id)
}

fn key(d: &mut Vec<u8>, k: &[u8]) {
    write_name(d, k);
    d.push(b' ');
}

fn kv_text(d: &mut Vec<u8>, key_name: &[u8], value: &str) {
    if value.is_empty() {
        return;
    }
    key(d, key_name);
    write_text_string(d, value);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_intent_shape() {
        let mut sink = PdfSink::new(Vec::new(), "1.4").unwrap();
        write_output_intent(&mut sink).unwrap();
        let t = String::from_utf8_lossy(&sink.finish().unwrap()).into_owned();
        assert!(t.contains("/Type /OutputIntent"));
        assert!(t.contains("/S /GTS_PDFA1"));
        assert!(t.contains("(sRGB IEC61966-2.1)"));
    }

    #[test]
    fn info_includes_dates_when_present() {
        let meta = DocumentMeta {
            pdf_date: Some("D:20260718090000+00'00'".to_string()),
            ..Default::default()
        };
        let mut sink = PdfSink::new(Vec::new(), "1.4").unwrap();
        write_info(&mut sink, &meta).unwrap();
        let t = String::from_utf8_lossy(&sink.finish().unwrap()).into_owned();
        assert!(t.contains("/Producer (Lege PDF Generator)"));
        assert!(t.contains("/CreationDate (D:20260718090000+00'00')"));
        assert!(t.contains("/Trapped /False"));
    }
}
