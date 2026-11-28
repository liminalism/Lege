//! Raw-byte and semantic hashes of revision members, parsed at each entry's declared location as
//! the file stood in that revision (never through the latest view).
//! Nothing decrypts: undecodable (including encrypted) streams get no hash rather than a hash of
//! ciphertext, except the raw span of an uncompressed object, which is honestly hashable.

use std::collections::{BTreeMap, HashMap};

use exprim::object::parser::ObjectParser;
use exprim::object::{Dictionary, NameId, NameTable, PdfObject, PdfStream, StreamData};
use exprim::structure::decode::{DecodeBudget, decode_stream};
use exprim::structure::objstm::{ObjectStreamLayout, parse_object_stream_layout};
use exprim::syntax::SyntaxLimits;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocationKey {
    Offset(u64),
    InStream { container: u32, index: u32 },
    Free,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ByteHashes {
    pub raw: Option<String>,
    pub semantic: Option<String>,
}

impl ByteHashes {
    fn none() -> Self {
        Self {
            raw: None,
            semantic: None,
        }
    }
}

pub(crate) fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

const MAX_DECODED_BYTES_PER_OBJECT: usize = 64 * 1024 * 1024;

pub(crate) struct HashSources<'a> {
    bytes: &'a [u8],
    // Structural offsets are header-relative; adding this gives absolute positions. None: no span can be placed, every hash is None.
    header_offset: Option<u64>,
    names: NameTable,
    limits: SyntaxLimits,
    framing: [NameId; 3],
    containers: HashMap<(u32, u64), Option<DecodedContainer>>,
}

#[derive(Debug, Clone)]
struct DecodedContainer {
    data: Vec<u8>,
    layout: ObjectStreamLayout,
}

impl<'a> HashSources<'a> {
    pub(crate) fn new(bytes: &'a [u8], header_offset: Option<u64>) -> Self {
        let names = NameTable::new();
        let framing = [
            names.intern(b"F"),
            names.intern(b"FFilter"),
            names.intern(b"FDecodeParms"),
        ];
        Self {
            bytes,
            header_offset,
            names,
            limits: SyntaxLimits::default(),
            framing,
            containers: HashMap::new(),
        }
    }

    pub(crate) fn hash_offset(&mut self, offset: u64, number: u32) -> ByteHashes {
        let Some((span, value)) = self.parse_offset(offset, number) else {
            return ByteHashes::none();
        };
        let raw = Some(hex_sha256(span));
        let semantic = self.canonical_bytes(&value).map(|bytes| hex_sha256(&bytes));
        ByteHashes { raw, semantic }
    }

    pub(crate) fn hash_member(
        &mut self,
        container: u32,
        index: u32,
        number: u32,
        live: &BTreeMap<u32, LocationKey>,
    ) -> ByteHashes {
        let Some(stored) = self.member_stored(container, index, number, live) else {
            return ByteHashes::none();
        };
        let raw = Some(hex_sha256(&stored.bytes));
        let mut parser = ObjectParser::new(&stored.bytes, stored.offset, &self.limits, &self.names);
        let semantic = parser
            .parse_object()
            .ok()
            .and_then(|value| self.canonical_bytes(&value))
            .map(|bytes| hex_sha256(&bytes));
        ByteHashes { raw, semantic }
    }

    fn parse_offset(&self, offset: u64, number: u32) -> Option<(&'a [u8], PdfObject)> {
        let base = self.header_offset?.checked_add(offset)?;
        let start = usize::try_from(base).ok()?;
        let window = self.bytes.get(start..)?;
        let mut parser = ObjectParser::new(window, base, &self.limits, &self.names);
        let mut no_lengths = |_: exprim::object::ObjectId| None;
        let parsed = parser.parse_indirect(&mut no_lengths).ok()?;
        // Number only, not generation: sloppy writers get generations wrong; a generation change still classifies as Redefined.
        if parsed.id.number != number {
            return None;
        }
        let span = window.get(..parser.pos())?;
        Some((span, parsed.object))
    }

    // Decode the container as it stood in the member's own revision, so a later redefinition does not leak newer bytes.
    fn member_stored(
        &mut self,
        container: u32,
        index: u32,
        number: u32,
        live: &BTreeMap<u32, LocationKey>,
    ) -> Option<StoredMember> {
        let LocationKey::Offset(container_offset) = live.get(&container).copied()? else {
            return None;
        };
        let decoded = self.container_bytes(container, container_offset)?;
        let member = decoded.layout.member(index)?;
        if member.number != number {
            return None;
        }
        let start = usize::try_from(member.offset).ok()?;
        let mut end = decoded.data.len() as u64;
        for other in &decoded.layout.members {
            if other.offset > member.offset && other.offset < end {
                end = other.offset;
            }
        }
        let end = usize::try_from(end).ok()?.min(decoded.data.len());
        let bytes = decoded.data.get(start..end)?;
        Some(StoredMember {
            bytes: bytes.to_vec(),
            offset: member.offset,
        })
    }

    fn container_bytes(&mut self, container: u32, offset: u64) -> Option<DecodedContainer> {
        if let Some(cached) = self.containers.get(&(container, offset)) {
            return cached.clone();
        }
        let decoded = self.decode_container(container, offset);
        self.containers.insert((container, offset), decoded.clone());
        decoded
    }

    fn decode_container(&self, container: u32, offset: u64) -> Option<DecodedContainer> {
        let (_, value) = self.parse_offset(offset, container)?;
        let PdfObject::Stream(stream) = value else {
            return None;
        };
        let data = self.decoded_body(&stream)?;
        let number = |key: &[u8]| {
            self.names
                .lookup(key)
                .and_then(|id| stream.dict.get(id))
                .and_then(PdfObject::as_int)
                .unwrap_or(0)
        };
        let layout =
            parse_object_stream_layout(&data, number(b"N"), number(b"First"), &self.limits).ok()?;
        Some(DecodedContainer { data, layout })
    }

    // Shallow on purpose: following references would need cycle guards and blur which object the hash belongs to.
    fn canonical_bytes(&self, value: &PdfObject) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.write_canonical(value, &mut out)?;
        Some(out)
    }

    fn write_canonical(&self, value: &PdfObject, out: &mut Vec<u8>) -> Option<()> {
        match value {
            PdfObject::Null => out.extend_from_slice(b"z"),
            PdfObject::Boolean(b) => out.extend_from_slice(if *b { b"b1" } else { b"b0" }),
            PdfObject::Integer(i) => {
                out.extend_from_slice(b"i");
                out.extend_from_slice(i.to_string().as_bytes());
            }
            PdfObject::Real(r) => {
                out.extend_from_slice(b"r");
                // Negative zero is zero: two serializations of one value must hash the same.
                let normalized = if *r == 0.0 { 0.0 } else { *r };
                out.extend_from_slice(normalized.to_string().as_bytes());
            }
            PdfObject::Name(id) => {
                let bytes = self.names.resolve(*id);
                write_prefixed(out, b'n', &bytes);
            }
            PdfObject::String(s) => write_prefixed(out, b's', s.as_bytes()),
            PdfObject::Array(items) => {
                out.extend_from_slice(b"a[");
                for item in items.iter() {
                    self.write_canonical(item, out)?;
                }
                out.extend_from_slice(b"]");
            }
            PdfObject::Dictionary(dict) => {
                out.extend_from_slice(b"d[");
                self.write_dict_canonical(dict, out, false)?;
                out.extend_from_slice(b"]");
            }
            PdfObject::Stream(stream) => {
                out.extend_from_slice(b"t[");
                self.write_dict_canonical(&stream.dict, out, true)?;
                let decoded = self.decoded_body(stream)?;
                write_prefixed(out, b's', &decoded);
                out.extend_from_slice(b"]");
            }
            PdfObject::Reference(id) => {
                out.extend_from_slice(b"f");
                out.extend_from_slice(id.number.to_string().as_bytes());
                out.extend_from_slice(b"g");
                out.extend_from_slice(id.generation.to_string().as_bytes());
            }
        }
        Some(())
    }

    fn write_dict_canonical(
        &self,
        dict: &Dictionary,
        out: &mut Vec<u8>,
        framing: bool,
    ) -> Option<()> {
        let mut entries: Vec<(Vec<u8>, &PdfObject)> = Vec::with_capacity(dict.len());
        for (key, value) in dict.iter() {
            if framing && self.is_framing_key(key) {
                continue;
            }
            entries.push((self.names.resolve(key).to_vec(), value));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, value) in &entries {
            write_prefixed(out, b'n', name);
            self.write_canonical(value, out)?;
        }
        Some(())
    }

    fn is_framing_key(&self, key: NameId) -> bool {
        let known = &self.names.known;
        key == known.length
            || key == known.filter
            || key == known.decode_parms
            || self.framing.contains(&key)
    }

    fn decoded_body(&self, stream: &PdfStream) -> Option<Vec<u8>> {
        let raw: &[u8] = match &stream.data {
            StreamData::InSource { offset, len } => {
                let start = usize::try_from(*offset).ok()?;
                let len = usize::try_from(*len).ok()?;
                self.bytes.get(start..start.checked_add(len)?)?
            }
            StreamData::Owned(bytes) => bytes,
        };
        let mut budget = DecodeBudget::new(MAX_DECODED_BYTES_PER_OBJECT);
        decode_stream(raw, &stream.dict, &self.names, &mut budget).ok()
    }
}

struct StoredMember {
    bytes: Vec<u8>,
    offset: u64,
}

fn write_prefixed(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(bytes.len().to_string().as_bytes());
    out.push(b':');
    out.extend_from_slice(bytes);
}
