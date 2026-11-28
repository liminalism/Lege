//! Mirrors pdf-page-ir geometry (f64) so a swap to the shared crate stays mechanical.

use std::io;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ObjectId {
    pub num: u32,
    pub generation: u16,
}

impl ObjectId {
    pub const fn new(num: u32) -> Self {
        Self { num, generation: 0 }
    }
}

// `x' = a·x + c·y + e`, `y' = b·x + d·y + f`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Affine = Affine {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    pub const fn new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Self {
        Self { a, b, c, d, e, f }
    }

    pub const fn scale_translate(sx: f64, sy: f64, tx: f64, ty: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: tx,
            f: ty,
        }
    }
}

impl Default for Affine {
    fn default() -> Self {
        Affine::IDENTITY
    }
}

// PDF user space (points), `x0 <= x1`, `y0 <= y1`.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct PdfRect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl PdfRect {
    pub const fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub const fn from_size(width: f64, height: f64) -> Self {
        Self {
            x0: 0.0,
            y0: 0.0,
            x1: width,
            y1: height,
        }
    }

    pub fn width(&self) -> f64 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> f64 {
        self.y1 - self.y0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResourceName {
    Image(u32),
    Font(u16),
}

impl ResourceName {
    pub fn write_bare(&self, out: &mut Vec<u8>) {
        match *self {
            ResourceName::Image(n) => {
                out.extend_from_slice(b"Im");
                push_u32(out, n);
            }
            ResourceName::Font(n) => {
                out.push(b'F');
                push_u32(out, n as u32);
            }
        }
    }

    pub fn write_name(&self, out: &mut Vec<u8>) {
        out.push(b'/');
        self.write_bare(out);
    }
}

fn push_u32(out: &mut Vec<u8>, n: u32) {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    let mut v = n;
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[i..]);
}

#[derive(thiserror::Error, Debug)]
pub enum WriteError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("duplicate page index {0}")]
    DuplicatePage(u32),

    #[error("page index {index} out of range (total {total})")]
    PageIndexOutOfRange { index: u32, total: u32 },

    #[error("incomplete document: {missing} of {total} pages missing")]
    IncompletePages { missing: usize, total: usize },

    #[error("invalid artifact: {0}")]
    InvalidArtifact(String),
}

pub type Result<T> = std::result::Result<T, WriteError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_names_format_without_slash() {
        let mut out = Vec::new();
        ResourceName::Image(12).write_bare(&mut out);
        assert_eq!(out, b"Im12");

        out.clear();
        ResourceName::Font(0).write_bare(&mut out);
        assert_eq!(out, b"F0");

        out.clear();
        ResourceName::Image(0).write_name(&mut out);
        assert_eq!(out, b"/Im0");
    }

    #[test]
    fn push_u32_handles_boundaries() {
        let mut out = Vec::new();
        push_u32(&mut out, 0);
        assert_eq!(out, b"0");
        out.clear();
        push_u32(&mut out, u32::MAX);
        assert_eq!(out, b"4294967295");
    }
}
