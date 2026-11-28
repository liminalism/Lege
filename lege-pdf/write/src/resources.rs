//! Resource ids are computed once upstream (content hash or counter); never hash multi-MB payloads
//! here. Each payload is written at most once, when first referenced.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

use crate::serialize::write_u64;
use crate::sink::{PdfSink, StreamBody};
use crate::types::{ObjectId, Result, WriteError};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SharedResourceId(pub u64);

#[derive(Debug)]
struct Entry {
    bytes: Arc<[u8]>,
    written: Option<ObjectId>,
}

#[derive(Debug, Default)]
pub struct ResourceRegistry {
    entries: HashMap<u64, Entry>,
}

impl ResourceRegistry {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    // First registration wins; the id is assumed content-stable.
    pub fn register(&mut self, id: SharedResourceId, bytes: Arc<[u8]>) {
        self.entries.entry(id.0).or_insert(Entry {
            bytes,
            written: None,
        });
    }

    pub fn ensure_written<W: Write>(
        &mut self,
        sink: &mut PdfSink<W>,
        id: SharedResourceId,
    ) -> Result<ObjectId> {
        let entry = self.entries.get(&id.0).ok_or_else(|| {
            WriteError::InvalidArtifact(format!("shared resource {} not registered", id.0))
        })?;
        if let Some(obj) = entry.written {
            return Ok(obj);
        }

        let bytes = entry.bytes.clone();
        let obj = sink.alloc_id();
        let mut dict = Vec::with_capacity(24);
        dict.extend_from_slice(b"<</Length ");
        write_u64(&mut dict, bytes.len() as u64);
        dict.extend_from_slice(b">>");
        sink.write_stream(obj, &dict, &StreamBody::Shared(bytes))?;

        if let Some(e) = self.entries.get_mut(&id.0) {
            e.written = Some(obj);
        }
        Ok(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_once_and_dedups() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let mut reg = ResourceRegistry::new();
        let id = SharedResourceId(42);
        reg.register(id, Arc::from(&b"GLOBALS"[..]));

        let a = reg.ensure_written(&mut sink, id).unwrap();
        let b = reg.ensure_written(&mut sink, id).unwrap();
        assert_eq!(a, b, "second reference must reuse the object");

        let bytes = sink.finish().unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(text.matches("stream\nGLOBALS\nendstream").count(), 1);
        assert!(text.contains("<</Length 7>>"));
    }

    #[test]
    fn unregistered_is_an_error() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let mut reg = ResourceRegistry::new();
        let err = reg
            .ensure_written(&mut sink, SharedResourceId(1))
            .unwrap_err();
        assert!(matches!(err, WriteError::InvalidArtifact(_)));
    }
}
