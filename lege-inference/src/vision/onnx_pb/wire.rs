//! Protobuf wire decoding for the ONNX subset. Model files are untrusted: every length is checked
//! against the remaining buffer, varints are capped at ten bytes, unknown fields are skipped.

use std::ops::Range;

#[derive(Debug, thiserror::Error)]
pub enum WireError {
    #[error("truncated protobuf input at byte {offset} (needed {needed} more)")]
    Truncated { offset: usize, needed: usize },
    #[error("varint at byte {offset} exceeds 64 bits")]
    VarintOverflow { offset: usize },
    #[error("unsupported wire type {wire_type} for field {field} at byte {offset}")]
    WireType {
        field: u32,
        wire_type: u8,
        offset: usize,
    },
    #[error("field number 0 is not valid (byte {offset})")]
    ZeroField { offset: usize },
    #[error("packed {kind} payload at byte {offset} is not a multiple of {unit} bytes")]
    PackedLength {
        kind: &'static str,
        offset: usize,
        unit: usize,
    },
    #[error("string field at byte {offset} is not valid UTF-8")]
    Utf8 { offset: usize },
}

pub type Result<T> = std::result::Result<T, WireError>;

pub(crate) const WIRE_VARINT: u8 = 0;
pub(crate) const WIRE_FIXED64: u8 = 1;
pub(crate) const WIRE_LEN: u8 = 2;
pub(crate) const WIRE_FIXED32: u8 = 5;

// `base` is the offset of buf[0] in the model file, so nested payloads report absolute ranges.
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            base: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub(crate) fn offset(&self) -> usize {
        self.base + self.pos
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(WireError::Truncated {
            offset: self.offset(),
            needed: len,
        })?;
        if end > self.buf.len() {
            return Err(WireError::Truncated {
                offset: self.offset(),
                needed: end - self.buf.len(),
            });
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn varint(&mut self) -> Result<u64> {
        let start = self.offset();
        let mut value = 0u64;
        for index in 0..10 {
            let byte = *self.buf.get(self.pos).ok_or(WireError::Truncated {
                offset: self.offset(),
                needed: 1,
            })?;
            self.pos += 1;
            let payload = u64::from(byte & 0x7F);
            if index == 9 && byte & 0x7F > 1 {
                return Err(WireError::VarintOverflow { offset: start });
            }
            value |= payload << (index * 7);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(WireError::VarintOverflow { offset: start })
    }

    pub(crate) fn tag(&mut self) -> Result<Option<(u32, u8)>> {
        if self.is_empty() {
            return Ok(None);
        }
        let offset = self.offset();
        let key = self.varint()?;
        let field = u32::try_from(key >> 3).map_err(|_| WireError::ZeroField { offset })?;
        if field == 0 {
            return Err(WireError::ZeroField { offset });
        }
        Ok(Some((field, (key & 0x7) as u8)))
    }

    pub(crate) fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.varint()?;
        let len = usize::try_from(len).map_err(|_| WireError::Truncated {
            offset: self.offset(),
            needed: usize::MAX,
        })?;
        self.take(len)
    }

    pub(crate) fn bytes_range(&mut self) -> Result<(&'a [u8], Range<usize>)> {
        let len = self.varint()?;
        let len = usize::try_from(len).map_err(|_| WireError::Truncated {
            offset: self.offset(),
            needed: usize::MAX,
        })?;
        let start = self.offset();
        let slice = self.take(len)?;
        Ok((slice, start..start + len))
    }

    pub(crate) fn string(&mut self) -> Result<String> {
        let offset = self.offset();
        let bytes = self.bytes()?;
        String::from_utf8(bytes.to_vec()).map_err(|_| WireError::Utf8 { offset })
    }

    pub(crate) fn nested(&mut self) -> Result<Reader<'a>> {
        let (buf, range) = self.bytes_range()?;
        Ok(Reader {
            buf,
            pos: 0,
            base: range.start,
        })
    }

    pub(crate) fn fixed32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(crate) fn skip(&mut self, field: u32, wire_type: u8) -> Result<()> {
        match wire_type {
            WIRE_VARINT => {
                self.varint()?;
            }
            WIRE_FIXED64 => {
                self.take(8)?;
            }
            WIRE_LEN => {
                self.bytes()?;
            }
            WIRE_FIXED32 => {
                self.take(4)?;
            }
            _ => {
                return Err(WireError::WireType {
                    field,
                    wire_type,
                    offset: self.offset(),
                });
            }
        }
        Ok(())
    }
}

// read_repeated_* accept packed and unpacked encodings: ONNX files carry both (dims unpacked, float_data packed).
pub(crate) fn read_repeated_i64(
    reader: &mut Reader<'_>,
    field: u32,
    wire_type: u8,
    out: &mut Vec<i64>,
) -> Result<()> {
    match wire_type {
        WIRE_VARINT => out.push(reader.varint()? as i64),
        WIRE_LEN => {
            let mut packed = reader.nested()?;
            while !packed.is_empty() {
                out.push(packed.varint()? as i64);
            }
        }
        _ => {
            return Err(WireError::WireType {
                field,
                wire_type,
                offset: reader.offset(),
            });
        }
    }
    Ok(())
}

pub(crate) fn read_repeated_i32(
    reader: &mut Reader<'_>,
    field: u32,
    wire_type: u8,
    out: &mut Vec<i32>,
) -> Result<()> {
    match wire_type {
        WIRE_VARINT => out.push(reader.varint()? as i32),
        WIRE_LEN => {
            let mut packed = reader.nested()?;
            while !packed.is_empty() {
                out.push(packed.varint()? as i32);
            }
        }
        _ => {
            return Err(WireError::WireType {
                field,
                wire_type,
                offset: reader.offset(),
            });
        }
    }
    Ok(())
}

pub(crate) fn read_repeated_f32(
    reader: &mut Reader<'_>,
    field: u32,
    wire_type: u8,
    out: &mut Vec<f32>,
) -> Result<()> {
    match wire_type {
        WIRE_FIXED32 => out.push(f32::from_bits(reader.fixed32()?)),
        WIRE_LEN => {
            let offset = reader.offset();
            let bytes = reader.bytes()?;
            if bytes.len() % 4 != 0 {
                return Err(WireError::PackedLength {
                    kind: "float",
                    offset,
                    unit: 4,
                });
            }
            out.reserve(bytes.len() / 4);
            out.extend(
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
        }
        _ => {
            return Err(WireError::WireType {
                field,
                wire_type,
                offset: reader.offset(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_round_trips_boundary_values() {
        for value in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut encoded = Vec::new();
            let mut v = value;
            loop {
                let byte = (v & 0x7F) as u8;
                v >>= 7;
                if v == 0 {
                    encoded.push(byte);
                    break;
                }
                encoded.push(byte | 0x80);
            }
            let mut reader = Reader::new(&encoded);
            assert_eq!(reader.varint().unwrap(), value, "value {value}");
        }
    }

    #[test]
    fn varint_rejects_overlong_and_overflowing_input() {
        let overlong = [0x80u8; 11];
        assert!(Reader::new(&overlong).varint().is_err());
        let mut overflow = [0x80u8; 10];
        overflow[9] = 0x7F;
        assert!(Reader::new(&overflow).varint().is_err());
    }

    #[test]
    fn truncated_length_delimited_field_errors_rather_than_panicking() {
        let mut reader = Reader::new(&[0x08, 0xAA, 0xBB]);
        assert!(reader.bytes().is_err());
    }

    #[test]
    fn zero_field_number_is_rejected() {
        assert!(Reader::new(&[0x00]).tag().is_err());
    }

    #[test]
    fn unknown_fields_of_every_wire_type_are_skipped() {
        let payload = [
            0x08, 0x96, 0x01, 0x11, 1, 2, 3, 4, 5, 6, 7, 8, 0x1A, 0x02, 0xAA, 0xBB, 0x25, 1, 2, 3,
            4,
        ];
        let mut reader = Reader::new(&payload);
        let mut seen = Vec::new();
        while let Some((field, wire)) = reader.tag().unwrap() {
            seen.push(field);
            reader.skip(field, wire).unwrap();
        }
        assert_eq!(seen, vec![1, 2, 3, 4]);
        assert!(reader.is_empty());
    }

    #[test]
    fn group_wire_types_are_rejected() {
        let mut reader = Reader::new(&[0x0B]);
        let (field, wire) = reader.tag().unwrap().unwrap();
        assert_eq!(wire, 3);
        assert!(reader.skip(field, wire).is_err());
    }

    #[test]
    fn repeated_i64_accepts_packed_and_unpacked() {
        let mut out = Vec::new();
        let mut reader = Reader::new(&[0x03, 0x05]);
        read_repeated_i64(&mut reader, 1, WIRE_VARINT, &mut out).unwrap();
        read_repeated_i64(&mut reader, 1, WIRE_VARINT, &mut out).unwrap();
        assert_eq!(out, vec![3, 5]);

        let mut out = Vec::new();
        let mut reader = Reader::new(&[0x02, 0x03, 0x05]);
        read_repeated_i64(&mut reader, 1, WIRE_LEN, &mut out).unwrap();
        assert_eq!(out, vec![3, 5]);
    }

    #[test]
    fn repeated_f32_accepts_packed_and_unpacked() {
        let one = 1.0f32.to_le_bytes();
        let two = 2.0f32.to_le_bytes();

        let mut out = Vec::new();
        let mut reader = Reader::new(&one);
        read_repeated_f32(&mut reader, 4, WIRE_FIXED32, &mut out).unwrap();
        assert_eq!(out, vec![1.0]);

        let mut packed = vec![8u8];
        packed.extend_from_slice(&one);
        packed.extend_from_slice(&two);
        let mut out = Vec::new();
        let mut reader = Reader::new(&packed);
        read_repeated_f32(&mut reader, 4, WIRE_LEN, &mut out).unwrap();
        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn packed_float_payload_of_ragged_length_errors() {
        let mut out = Vec::new();
        let mut reader = Reader::new(&[0x03, 1, 2, 3]);
        assert!(read_repeated_f32(&mut reader, 4, WIRE_LEN, &mut out).is_err());
    }

    #[test]
    fn bytes_range_reports_absolute_offsets_through_nesting() {
        let payload = [0x0A, 0x04, 0x0A, 0x02, 0xAA, 0xBB];
        let mut outer = Reader::new(&payload);
        let (_, wire) = outer.tag().unwrap().unwrap();
        assert_eq!(wire, WIRE_LEN);
        let mut inner = outer.nested().unwrap();
        let (_, wire) = inner.tag().unwrap().unwrap();
        assert_eq!(wire, WIRE_LEN);
        let (bytes, range) = inner.bytes_range().unwrap();
        assert_eq!(bytes, &[0xAA, 0xBB]);
        assert_eq!(range, 4..6, "range must be absolute, not inner-relative");
    }
}
