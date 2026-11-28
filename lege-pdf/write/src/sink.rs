//! Never buffers whole objects: a shared image body is written straight from its `Arc<[u8]>`.

use std::io::Write;
use std::sync::Arc;

use crate::serialize::{PdfValue, write_u64, write_value};
use crate::types::{ObjectId, Result};

const BINARY_MARKER: &[u8] = b"%\xE2\xE3\xCF\xD3\n";

pub enum StreamBody {
    Shared(Arc<[u8]>),
    Owned(Vec<u8>),
    Empty,
}

impl std::fmt::Debug for StreamBody {
    // Manual: a derived impl would dump multi-MB payloads.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StreamBody::Shared(a) => f
                .debug_tuple("Shared")
                .field(&format_args!("{} byte(s)", a.len()))
                .finish(),
            StreamBody::Owned(v) => f
                .debug_tuple("Owned")
                .field(&format_args!("{} byte(s)", v.len()))
                .finish(),
            StreamBody::Empty => write!(f, "Empty"),
        }
    }
}

impl StreamBody {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            StreamBody::Shared(a) => a,
            StreamBody::Owned(v) => v,
            StreamBody::Empty => &[],
        }
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct PdfSink<W: Write> {
    inner: W,
    pos: u64,
    offsets: Vec<u64>,
}

impl<W: Write> std::fmt::Debug for PdfSink<W> {
    // Manual: a derive would add a `W: Debug` bound to every call site.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdfSink")
            .field("pos", &self.pos)
            .field("offsets.len()", &self.offsets.len())
            .finish_non_exhaustive()
    }
}

impl<W: Write> PdfSink<W> {
    pub fn new(inner: W, version: &str) -> Result<Self> {
        let mut s = Self {
            inner,
            pos: 0,
            offsets: vec![0],
        };
        s.write_bytes(b"%PDF-")?;
        s.write_bytes(version.as_bytes())?;
        s.write_bytes(b"\n")?;
        s.write_bytes(BINARY_MARKER)?;
        Ok(s)
    }

    pub fn position(&self) -> u64 {
        self.pos
    }

    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    pub fn alloc_id(&mut self) -> ObjectId {
        let num = self.offsets.len() as u32;
        self.offsets.push(0);
        ObjectId::new(num)
    }

    pub fn write_indirect(&mut self, id: ObjectId, body: &[u8]) -> Result<()> {
        self.begin_object(id)?;
        self.write_bytes(body)?;
        self.write_bytes(b"\nendobj\n")?;
        Ok(())
    }

    pub fn write_value_object(&mut self, id: ObjectId, value: &PdfValue<'_>) -> Result<()> {
        let mut body = Vec::new();
        write_value(&mut body, value);
        self.write_indirect(id, &body)
    }

    // `dict` must include `/Length` equal to `body.len()`.
    pub fn write_stream(&mut self, id: ObjectId, dict: &[u8], body: &StreamBody) -> Result<()> {
        self.begin_object(id)?;
        self.write_bytes(dict)?;
        self.write_bytes(b"\nstream\n")?;
        self.write_bytes(body.as_bytes())?;
        self.write_bytes(b"\nendstream\nendobj\n")?;
        Ok(())
    }

    pub fn write_raw(&mut self, bytes: &[u8]) -> Result<()> {
        self.write_bytes(bytes)
    }

    pub fn finish(mut self) -> Result<W> {
        self.inner.flush().map_err(crate::types::WriteError::from)?;
        Ok(self.inner)
    }

    fn begin_object(&mut self, id: ObjectId) -> Result<()> {
        let num = id.num as usize;
        debug_assert!(num < self.offsets.len(), "object id was not alloc'd");
        self.offsets[num] = self.pos;
        let mut header = Vec::with_capacity(16);
        write_u64(&mut header, id.num as u64);
        header.push(b' ');
        write_u64(&mut header, id.generation as u64);
        header.extend_from_slice(b" obj\n");
        self.write_bytes(&header)
    }

    fn write_bytes(&mut self, buf: &[u8]) -> Result<()> {
        self.inner
            .write_all(buf)
            .map_err(crate::types::WriteError::from)?;
        self.pos += buf.len() as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_offsets() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        assert_eq!(sink.position(), 15);

        let id1 = sink.alloc_id();
        assert_eq!(id1.num, 1);
        let off1 = sink.position();
        sink.write_indirect(id1, b"<</Type /Catalog>>").unwrap();

        let id2 = sink.alloc_id();
        assert_eq!(id2.num, 2);
        let off2 = sink.position();
        let body = StreamBody::Owned(b"hello".to_vec());
        sink.write_stream(id2, b"<</Length 5>>", &body).unwrap();

        assert_eq!(sink.offsets().len(), 3);
        assert_eq!(sink.offsets()[1], off1);
        assert_eq!(sink.offsets()[2], off2);

        let bytes = sink.finish().unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("%PDF-1.7\n"));
        assert!(text.contains("1 0 obj\n<</Type /Catalog>>\nendobj\n"));
        assert!(text.contains("2 0 obj\n<</Length 5>>\nstream\nhello\nendstream\nendobj\n"));
    }

    #[test]
    fn shared_body_is_written_verbatim() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let id = sink.alloc_id();
        let payload: Arc<[u8]> = Arc::from(&b"\x00\x01\xFF"[..]);
        let dict = b"<</Length 3>>".to_vec();
        sink.write_stream(id, &dict, &StreamBody::Shared(payload))
            .unwrap();
        let bytes = sink.finish().unwrap();
        let needle = b"stream\n\x00\x01\xFF\nendstream";
        assert!(
            bytes.windows(needle.len()).any(|w| w == needle),
            "payload not found verbatim"
        );
    }
}
