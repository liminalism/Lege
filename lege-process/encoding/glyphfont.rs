//! Raster text -> per-document glyph font (the `truetyping` text format). Components of the
//! binarized pages cluster into one document-wide dictionary; prototypes are majority votes over
//! their instances. Matching tolerates edge noise but rejects structural differences (a missing
//! crossbar, serif or dot). When OCR ran, words are aligned with placements and the font gets a
//! ToUnicode CMap, so no invisible OCR layer is needed. Clustering is jbig2enc-rust's
//! (`analyze_page`, SIMD `Comparator`), the same code as JBIG2 symbol mode.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use jbig2enc_rust::jbig2cc::{BBox, analyze_page};
use jbig2enc_rust::jbig2comparator::Comparator;
use jbig2enc_rust::jbig2sym::BitImage;
use lege_pdf_write::font::{EmbeddedFont, ToUnicode, to_unicode_cmap};
use rayon::prelude::*;

use crate::encoding::bitrows::{self, BitRows, Diff};
use crate::encoding::straighten::{PageFrame, detect_frame, fit_baseline, page_bitmap};
use crate::encoding::vectorize::vectorize;
use crate::truetype_writer::{
    GlyphComponent, GlyphOutline, OutlinePoint, TrueTypeSpec, build_truetype,
};

// 1 em = 62.5 px: poppler breaks words at gaps and overprints under 0.1 em, between glyph advance and word space.
pub const UNITS_PER_PIXEL: i32 = 16;
pub const UNITS_PER_EM: u16 = 1000;
pub const EM_PIXELS: f64 = UNITS_PER_EM as f64 / UNITS_PER_PIXEL as f64;
pub const MAX_GLYPH_PIXELS: usize = (i16::MAX as usize) / (UNITS_PER_PIXEL as usize);
// Half the glyf limits: room for the majority shape to drift from the founding instance.
pub const MAX_GLYPH_CONTOURS: usize = i16::MAX as usize / 2;
pub const MAX_GLYPH_POINTS: usize = u16::MAX as usize / 2;
pub const MAX_GLYPHS: usize = u16::MAX as usize;
pub const MAX_PROTOTYPES: usize = MAX_GLYPHS - FIRST_SHAPE_GID as usize;
pub const SPACE_GID: u16 = 1;
pub const SPACE_ADVANCE: u16 = 250;
pub const FIRST_SHAPE_GID: u32 = 2;

pub const FONT_NAME: &str = "LegeGlyphs";

// Narrowing is not safer: the best offered candidate wins, so excluding the right one hands the instance to a worse one.
const DIM_LIMIT: u32 = 2;
const SHIFT_LIMIT: i32 = 2;
// Beyond this offset a position variant is a different character (tittle vs full stop) with its own text votes.
const SEMANTIC_RISE_MIN_PX: i32 = 4;
// Exact and loose votes share one u64: high and low halves (see text_score).
const EXACT_ALIGNMENT_WEIGHT: u64 = 1 << 32;
const LOOSE_ALIGNMENT_WEIGHT: u64 = 1;
// Loose alignments mislabel neighbours when OCR and segmentation disagree.
const EXACT_VOTE_FACTOR: u64 = 4;

fn text_score(text: &str, tally: u64) -> u64 {
    let exact = tally >> 32;
    let loose = tally & u64::from(u32::MAX);
    if text.is_empty() {
        EXACT_VOTE_FACTOR * exact
    } else {
        EXACT_VOTE_FACTOR * exact + loose
    }
}
const LETTER_GAP_SLACK_PX: i32 = 3;

// Larger components go to the residual raster: they would inflate the font bbox and waste fitting time.
const MAX_COMPONENT_SIDE_PX: usize = 512;

fn component_fits(bitmap: &BitImage) -> bool {
    let limit = MAX_COMPONENT_SIDE_PX.min(MAX_GLYPH_PIXELS);
    if bitmap.width > limit || bitmap.height > limit {
        return false;
    }
    // Each traced point borders an ink pixel, so 4 x pixels bounds the point count.
    if bitmap.width * bitmap.height * 4 <= MAX_GLYPH_POINTS {
        return true;
    }
    let loops = trace_pixel_loops(bitmap);
    loops.len() <= MAX_GLYPH_CONTOURS
        && loops.iter().map(Vec::len).sum::<usize>() <= MAX_GLYPH_POINTS
}

fn speck_area(dpi: i32) -> usize {
    // 12 px at 240 dpi, 3 at 120; a full stop in body text is bigger.
    (dpi * dpi / 4800).max(1) as usize
}

fn tiny_area(dpi: i32) -> usize {
    // cjb2's rule; 0 at 120 dpi, where a two-pixel mark can be a full stop.
    (dpi * dpi / 24000) as usize
}

fn speck_gap(dpi: i32) -> i32 {
    (dpi / 20).max(3)
}

fn is_speck(page: &BitImage, bitmap: &BitImage, bbox: &BBox, dpi: i32, typical: i32) -> bool {
    let area = bitmap.count_ones();
    if area == 0 || area > speck_area(dpi) {
        return false;
    }
    if area <= tiny_area(dpi) {
        return true;
    }
    let side = (bbox.xmax - bbox.xmin).max(bbox.ymax - bbox.ymin);
    if side * 4 > typical {
        return false;
    }
    let gap = speck_gap(dpi);
    let x0 = (bbox.xmin - gap).max(0) as usize;
    let y0 = (bbox.ymin - gap).max(0) as usize;
    let x1 = ((bbox.xmax + gap).max(0) as usize).min(page.width);
    let y1 = ((bbox.ymax + gap).max(0) as usize).min(page.height);
    let mut ink = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            ink += page.get_usize(x, y) as usize;
            if ink > area {
                return false;
            }
        }
    }
    true
}

fn paint_residual(buf: &mut [u8], pw: usize, ph: usize, bitmap: &BitImage, x0: i32, y0: i32) {
    for y in 0..bitmap.height {
        let py = y0 + y as i32;
        if py < 0 || py as usize >= ph {
            continue;
        }
        for x in 0..bitmap.width {
            let px = x0 + x as i32;
            if px < 0 || px as usize >= pw {
                continue;
            }
            if bitmap.get_usize(x, y) {
                buf[py as usize * pw + px as usize] = 0;
            }
        }
    }
}

fn semantic_rise_limit(frame_h: usize) -> i32 {
    (frame_h as i32 / 2).max(SEMANTIC_RISE_MIN_PX)
}

fn stacked(top_a: i32, bottom_a: i32, top_b: i32, bottom_b: i32) -> bool {
    let overlap = bottom_a.min(bottom_b) - top_a.max(top_b);
    let shorter = (bottom_a - top_a).min(bottom_b - top_b);
    // A kerned comma after `]` or a full stop under an `f` overlaps in columns but must stay its own character.
    overlap * 3 <= shorter
}

#[allow(
    clippy::excessive_nesting,
    reason = "dynamic program over cells x characters x characters per cell; the triple loop is the recurrence"
)]
fn share_by_width(
    widths: &[i32],
    chars: &[String],
    width_of: impl Fn(&str) -> Option<f32>,
) -> Option<Vec<String>> {
    const MAX_PER_CELL: usize = 3;
    let (n, m) = (widths.len(), chars.len());
    if n == 0 || m < n || m > MAX_PER_CELL * n {
        return None;
    }
    let known: Vec<Option<f32>> = chars.iter().map(|c| width_of(c)).collect();
    let known_count = known.iter().flatten().count();
    if known_count == 0 {
        return None;
    }
    let known_mean = known.iter().flatten().sum::<f32>() / known_count as f32;
    let expected: Vec<f32> = known.iter().map(|w| w.unwrap_or(known_mean)).collect();
    let total: f32 = widths.iter().map(|&w| w.max(1) as f32).sum();
    let expected_sum = expected.iter().sum::<f32>().max(1.0);
    let scale = total / expected_sum;
    if n == 1 && m > 1 && !(0.72..=1.40).contains(&scale) {
        return None;
    }
    // A clipped word box leaves fewer cells than characters; scaling down would pack two letters per cell.
    if known_count * 2 >= m && scale < 0.65 {
        return None;
    }
    let mut prefix = vec![0.0f32; m + 1];
    for (j, w) in expected.iter().enumerate() {
        prefix[j + 1] = prefix[j] + w * scale;
    }
    let mut cost = vec![vec![f32::INFINITY; m + 1]; n + 1];
    let mut take = vec![vec![0usize; m + 1]; n + 1];
    cost[0][0] = 0.0;
    for i in 1..=n {
        for j in i..=m {
            for l in 1..=MAX_PER_CELL.min(j) {
                let before = cost[i - 1][j - l];
                if !before.is_finite() {
                    continue;
                }
                let c = before + (widths[i - 1] as f32 - (prefix[j] - prefix[j - l])).abs();
                if c < cost[i][j] {
                    cost[i][j] = c;
                    take[i][j] = l;
                }
            }
        }
    }
    if !cost[n][m].is_finite() {
        return None;
    }
    let mut texts = vec![String::new(); n];
    let mut j = m;
    for i in (1..=n).rev() {
        let l = take[i][j];
        texts[i - 1] = chars[j - l..j].concat();
        j -= l;
    }
    Some(texts)
}

// Longest first (ffi before fi).
const LIGATURES: &[&[&str]] = &[
    &["f", "f", "i"],
    &["f", "f", "l"],
    &["f", "f"],
    &["f", "i"],
    &["f", "l"],
];

fn ligature_tokens(chars: &[String], cells: usize) -> Option<Vec<String>> {
    fn split(chars: &[String], cells: usize, out: &mut Vec<String>) -> bool {
        if chars.is_empty() {
            return cells == 0;
        }
        if cells == 0 || chars.len() > 3 * cells || chars.len() < cells {
            return false;
        }
        for lig in LIGATURES {
            if chars.len() >= lig.len() && chars.iter().zip(lig.iter()).all(|(c, l)| c == l) {
                out.push(chars[..lig.len()].concat());
                if split(&chars[lig.len()..], cells - 1, out) {
                    return true;
                }
                out.pop();
            }
        }
        out.push(chars[0].clone());
        if split(&chars[1..], cells - 1, out) {
            return true;
        }
        out.pop();
        false
    }
    let mut out = Vec::with_capacity(cells);
    split(chars, cells, &mut out).then_some(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextWord {
    pub text: String,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

#[derive(Clone, Copy, Debug)]
struct GlyphBox {
    glyph: u32,
    slot: usize,
    x0: i32,
    x1: i32,
    top: i32,
    bottom: i32,
    area: u32,
}

impl GlyphBox {
    fn centre(&self) -> (f32, f32) {
        (
            (self.x0 + self.x1) as f32 / 2.0,
            (self.top + self.bottom) as f32 / 2.0,
        )
    }
}

type StackedCell = (i32, i32, Vec<GlyphBox>);

fn keep_majority_line(line_members: &mut Vec<(usize, GlyphBox)>) {
    let first_line = line_members[0].0;
    if !line_members.iter().any(|(l, _)| *l != first_line) {
        return;
    }
    let mut line_area: HashMap<usize, u64> = HashMap::new();
    for &(l, ref b) in line_members.iter() {
        *line_area.entry(l).or_insert(0) += u64::from(b.area) + 1;
    }
    if let Some((&best_line, _)) = line_area
        .iter()
        .max_by_key(|&(l, area)| (*area, std::cmp::Reverse(*l)))
    {
        line_members.retain(|(l, _)| *l == best_line);
    }
}

fn stacked_cells(members: Vec<GlyphBox>) -> Vec<StackedCell> {
    let mut cells: Vec<StackedCell> = Vec::new();
    for b in members {
        let target = cells.iter_mut().rev().find(|(cx0, cx1, cell)| {
            let overlap = (*cx1).min(b.x1) - (*cx0).max(b.x0);
            let top = cell.iter().map(|c| c.top).min().unwrap_or(b.top);
            let bottom = cell.iter().map(|c| c.bottom).max().unwrap_or(b.bottom);
            overlap * 2 >= (*cx1 - *cx0).min(b.x1 - b.x0) && stacked(top, bottom, b.top, b.bottom)
        });
        if let Some((cx0, cx1, cell)) = target {
            *cx0 = (*cx0).min(b.x0);
            *cx1 = (*cx1).max(b.x1);
            cell.push(b);
        } else {
            cells.push((b.x0, b.x1, vec![b]));
        }
    }
    cells.sort_by_key(|(cx0, cx1, _)| (*cx0, *cx1));
    cells
}

fn chars_to_cells_under_them(
    cells: &[StackedCell],
    chars: &[String],
    x0: f32,
    span: f32,
) -> Vec<String> {
    let m = chars.len();
    let nominal = |k: usize| x0 + (k as f32 + 0.5) * span / m as f32;
    let mut cell_text: Vec<String> = vec![String::new(); cells.len()];
    for (k, c) in chars.iter().enumerate() {
        let cx = nominal(k);
        let i = cells
            .iter()
            .position(|(cx0, cx1, _)| cx >= *cx0 as f32 && cx <= *cx1 as f32)
            .unwrap_or_else(|| nearest_cell(cells, cx));
        cell_text[i].push_str(c);
    }
    cell_text
}

fn nearest_cell(cells: &[StackedCell], cx: f32) -> usize {
    (0..cells.len())
        .min_by(|&a, &b| {
            let da = (cells[a].0 as f32 + cells[a].1 as f32) / 2.0 - cx;
            let db = (cells[b].0 as f32 + cells[b].1 as f32) / 2.0 - cx;
            da.abs().total_cmp(&db.abs())
        })
        .unwrap_or(0)
}

fn cells_to_chars_under_them(
    cells: &[StackedCell],
    chars: &[String],
    x0: f32,
    span: f32,
) -> Vec<String> {
    let m = chars.len();
    let mut cell_text: Vec<String> = vec![String::new(); cells.len()];
    let mut owner: Vec<Option<usize>> = vec![None; m];
    let area = |cell: &[GlyphBox]| cell.iter().map(|b| b.area).sum::<u32>();
    for (i, (cx0, cx1, cell)) in cells.iter().enumerate() {
        let cx = (cx0 + cx1) as f32 / 2.0;
        let k = (((cx - x0) / span) * m as f32)
            .floor()
            .clamp(0.0, (m - 1) as f32) as usize;
        if owner[k].is_none_or(|j| area(cell) > area(&cells[j].2)) {
            owner[k] = Some(i);
        }
    }
    for (k, o) in owner.into_iter().enumerate() {
        if let Some(i) = o {
            cell_text[i].clone_from(&chars[k]);
        }
    }
    cell_text
}

fn apply_glyph_remap(lines: &mut [GlyphLine], mut remap: Vec<(usize, u32)>) {
    if remap.is_empty() {
        return;
    }
    remap.sort_unstable();
    let mut slot = 0usize;
    let mut next = remap.iter().peekable();
    for line in lines {
        for g in &mut line.glyphs {
            if let Some(&&(s, id)) = next.peek()
                && s == slot
            {
                g.glyph = id;
                next.next();
            }
            slot += 1;
        }
    }
}

fn word_characters(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        let combining = matches!(
            ch as u32,
            0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
        );
        match out.last_mut() {
            Some(prev) if combining => prev.push(ch),
            _ => out.push(ch.to_string()),
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphInstance {
    pub glyph: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedGlyph {
    pub glyph: u32,
    pub x: i32,
    pub width: u32,
    // Pixels above the font baseline (negative lowers); group_lines first stores the glyph's own descent.
    pub rise_px: i32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyphLine {
    pub baseline_y: i32,
    pub glyphs: Vec<PlacedGlyph>,
}

pub struct PageAnalysis {
    shapes: Vec<(BitImage, BBox, ShapeFeatures)>,
    residual: Option<Vec<u8>>,
    residual_components: usize,
    specks: usize,
    frame: PageFrame,
    components: Duration,
    frame_time: Duration,
    features_time: Duration,
    median_size: u32,
}

impl PageAnalysis {
    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    pub fn of(page: &BitImage, dpi: i32) -> Self {
        let started = Instant::now();
        // losslevel 1 erases isolated specks of at most dpi^2/20000 - 1 px.
        let cc = analyze_page(page, dpi.max(72), 1);
        let shapes = cc.extract_shapes();
        drop(cc);
        let (pw, ph) = (page.width, page.height);
        let mut residual: Option<Vec<u8>> = None;
        let mut residual_components = 0usize;
        let mut specks = 0usize;
        let mut sides: Vec<i32> = shapes
            .iter()
            .map(|(_, b)| (b.xmax - b.xmin).max(b.ymax - b.ymin))
            .collect();
        sides.sort_unstable();
        let typical = sides.get(sides.len() * 3 / 4).copied().unwrap_or(0);
        let shapes: Vec<(BitImage, BBox)> = shapes
            .into_iter()
            .filter(|(bitmap, bbox)| {
                if is_speck(page, bitmap, bbox, dpi, typical) {
                    specks += 1;
                    return false;
                }
                if component_fits(bitmap) {
                    return true;
                }
                residual_components += 1;
                let buf = residual.get_or_insert_with(|| vec![255u8; pw * ph]);
                paint_residual(buf, pw, ph, bitmap, bbox.xmin, bbox.ymin);
                false
            })
            .collect();
        let components = started.elapsed();
        let started = Instant::now();
        let frame = detect_frame(&shapes, page.width as u32, page.height as u32);
        let frame_time = started.elapsed();
        let mut sizes: Vec<u32> = shapes
            .iter()
            .map(|(_, b)| (b.xmax - b.xmin).max(b.ymax - b.ymin).max(0) as u32)
            .collect();
        sizes.sort_unstable();
        let median_size = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
        let started = Instant::now();
        let shapes = shapes
            .into_par_iter()
            .map(|(bitmap, bbox)| {
                let bitmap = frame.turn_bitmap(bitmap);
                let bbox = frame.turn_box(&bbox);
                let features = ShapeFeatures::of(&bitmap);
                (bitmap, bbox, features)
            })
            .collect();
        let features_time = started.elapsed();
        Self {
            shapes,
            residual,
            residual_components,
            specks,
            frame,
            components,
            frame_time,
            features_time,
            median_size,
        }
    }

    pub fn median_size(&self) -> u32 {
        self.median_size
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageGlyphRuns {
    pub frame: PageFrame,
    pub lines: Vec<GlyphLine>,
    pub glyph_count: usize,
    pub bank: u16,
    pub residual: Option<Arc<[u8]>>,
    pub word_starts: Vec<usize>,
}

impl PageGlyphRuns {
    pub fn is_empty(&self) -> bool {
        self.glyph_count == 0
    }
}

#[derive(Clone, Debug)]
struct Prototype {
    frame_w: usize,
    frame_h: usize,
    votes: Vec<u16>,
    uses: u32,
    matcher: BitImage,
    matcher_offset: (i32, i32),
    black: u32,
    profile: InkProfile,
    stroked: bool,
    counters: u32,
    // Pixels the frame bottom sits below the baseline (positive = descender), fixed once placed.
    descent: Option<i32>,
    advance: Option<u32>,
    next_refresh: u32,
    alias: Option<(u32, i32, i32)>,
    text_variant: bool,
    parts: Vec<(u32, i32, i32)>,
}

// Must cover the largest size difference plus shift (DIM_LIMIT, SHIFT_LIMIT) of a matching instance.
const FRAME_PAD: usize = 6;
impl Prototype {
    #[cfg(test)]
    fn new(bitmap: BitImage) -> Self {
        let features = ShapeFeatures::of(&bitmap);
        Self::new_with_features(bitmap, features)
    }

    fn new_with_features(bitmap: BitImage, features: ShapeFeatures) -> Self {
        let frame_w = bitmap.width;
        let frame_h = bitmap.height;
        let pw = frame_w + 2 * FRAME_PAD;
        let ph = frame_h + 2 * FRAME_PAD;
        let mut votes = vec![0u16; pw * ph];
        for y in 0..frame_h {
            for x in 0..frame_w {
                if bitmap.get_usize(x, y) {
                    votes[(y + FRAME_PAD) * pw + x + FRAME_PAD] = 1;
                }
            }
        }
        Self {
            frame_w,
            frame_h,
            votes,
            uses: 1,
            matcher: bitmap,
            matcher_offset: (0, 0),
            black: features.black,
            profile: features.profile,
            stroked: features.stroked,
            counters: features.counters,
            descent: None,
            advance: None,
            next_refresh: 3,
            alias: None,
            text_variant: false,
            parts: Vec::new(),
        }
    }

    fn position_variant(root: &Prototype, root_idx: u32, descent: i32) -> Self {
        Self {
            frame_w: root.frame_w,
            frame_h: root.frame_h,
            votes: Vec::new(),
            uses: 1,
            matcher: BitImage::new(1, 1).expect("a 1×1 BitImage"),
            matcher_offset: (0, 0),
            black: 0,
            profile: InkProfile::default(),
            stroked: false,
            counters: 0,
            descent: Some(descent),
            advance: root.advance,
            next_refresh: u32::MAX,
            alias: Some((root_idx, 0, 0)),
            text_variant: false,
            parts: Vec::new(),
        }
    }

    fn compound(frame_w: usize, frame_h: usize, parts: Vec<(u32, i32, i32)>) -> Self {
        Self {
            frame_w,
            frame_h,
            votes: Vec::new(),
            uses: 1,
            matcher: BitImage::new(1, 1).expect("a 1×1 BitImage"),
            matcher_offset: (0, 0),
            black: 0,
            profile: InkProfile::default(),
            stroked: false,
            counters: 0,
            descent: None,
            advance: None,
            next_refresh: u32::MAX,
            alias: None,
            text_variant: false,
            parts,
        }
    }

    fn is_simple(&self) -> bool {
        self.alias.is_none() && self.parts.is_empty()
    }

    fn padded_width(&self) -> usize {
        self.frame_w + 2 * FRAME_PAD
    }

    fn padded_height(&self) -> usize {
        self.frame_h + 2 * FRAME_PAD
    }

    fn accumulate(&mut self, instance: &BitImage, origin: (i32, i32)) {
        if self.uses >= u16::MAX as u32 {
            return;
        }
        self.uses += 1;
        let pw = self.padded_width() as i32;
        let ph = self.padded_height() as i32;
        let stride = instance.width.div_ceil(32);
        let words = instance.packed_words();
        for y in 0..instance.height {
            let fy = y as i32 + origin.1 + FRAME_PAD as i32;
            if fy < 0 || fy >= ph {
                continue;
            }
            let row = &mut self.votes[(fy * pw) as usize..((fy + 1) * pw) as usize];
            vote_row(row, &words[y * stride..(y + 1) * stride], origin.0, pw);
        }
    }

    fn majority(&self) -> BitImage {
        let pw = self.padded_width();
        let ph = self.padded_height();
        let mut out = BitImage::new(pw as u32, ph as u32).expect("padded frame fits a BitImage");
        let need = self.uses.div_ceil(2) as u16;
        for y in 0..ph {
            for x in 0..pw {
                if self.votes[y * pw + x] >= need {
                    out.set_usize(x, y, true);
                }
            }
        }
        out
    }

    fn refresh_matcher(&mut self) -> bool {
        let shape = self.majority();
        let (Some(bounds), pw) = (ink_bounds(&shape), self.padded_width()) else {
            return false;
        };
        let _ = pw;
        let (x0, y0, x1, y1) = bounds;
        let w = x1 - x0 + 1;
        let h = y1 - y0 + 1;
        let mut cropped = BitImage::new(w as u32, h as u32).expect("crop fits a BitImage");
        for y in 0..h {
            for x in 0..w {
                if shape.get_usize(x0 + x, y0 + y) {
                    cropped.set_usize(x, y, true);
                }
            }
        }
        let resized = cropped.width != self.matcher.width || cropped.height != self.matcher.height;
        let features = ShapeFeatures::of(&cropped);
        self.black = features.black;
        self.stroked = features.stroked;
        self.counters = features.counters;
        self.profile = features.profile;
        self.matcher = cropped;
        self.matcher_offset = (x0 as i32 - FRAME_PAD as i32, y0 as i32 - FRAME_PAD as i32);
        resized
    }
}

fn vote_row(row: &mut [u16], words: &[u32], origin_x: i32, pw: i32) {
    for (i, &word) in words.iter().enumerate() {
        let mut v = word;
        while v != 0 {
            let k = v.leading_zeros();
            v &= !(1u32 << (31 - k));
            let fx = (i * 32) as i32 + k as i32 + origin_x + FRAME_PAD as i32;
            if fx >= 0 && fx < pw {
                row[fx as usize] += 1;
            }
        }
    }
}

fn lower_median(values: &mut [i32]) -> Option<i32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    Some(values[(values.len() - 1) / 2])
}

fn ink_bounds(bitmap: &BitImage) -> Option<(usize, usize, usize, usize)> {
    let mut bounds: Option<(usize, usize, usize, usize)> = None;
    for y in 0..bitmap.height {
        for x in 0..bitmap.width {
            if bitmap.get_usize(x, y) {
                bounds = Some(match bounds {
                    None => (x, y, x, y),
                    Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                });
            }
        }
    }
    bounds
}

#[cfg(test)]
fn has_stroke_interior(bitmap: &BitImage) -> bool {
    has_stroke_interior_with_ink(bitmap, bitmap.count_ones() as u32)
}

fn has_stroke_interior_with_ink(bitmap: &BitImage, ink: u32) -> bool {
    let rows = BitRows::padded(bitmap);
    rows.interior_count() * 100 >= ink * TOLERANT_INTERIOR_MIN_PERCENT
}

// 4-connected background regions the border cannot reach (a diagonal pinch closes them).
fn holes(bitmap: &BitImage) -> u32 {
    let (w, h) = (bitmap.width + 2, bitmap.height + 2);
    if bitmap.width == 0 || bitmap.height == 0 {
        return 0;
    }
    let mut cell = vec![0u8; w * h];
    for y in 0..bitmap.height {
        for x in 0..bitmap.width {
            if bitmap.get_usize(x, y) {
                cell[(y + 1) * w + x + 1] = 1;
            }
        }
    }
    let mut stack = vec![0usize];
    cell[0] = 2;
    flood_background(&mut cell, w, h, &mut stack);
    let mut counters = 0;
    for start in 0..w * h {
        if cell[start] != 0 {
            continue;
        }
        counters += 1;
        cell[start] = 2;
        stack.push(start);
        flood_background(&mut cell, w, h, &mut stack);
    }
    counters
}

fn flood_background(cell: &mut [u8], w: usize, h: usize, stack: &mut Vec<usize>) {
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let visit = |x: usize, y: usize, cell: &mut [u8], stack: &mut Vec<usize>| {
            let j = y * w + x;
            if cell[j] == 0 {
                cell[j] = 2;
                stack.push(j);
            }
        };
        if x > 0 {
            visit(x - 1, y, cell, stack);
        }
        if x + 1 < w {
            visit(x + 1, y, cell, stack);
        }
        if y > 0 {
            visit(x, y - 1, cell, stack);
        }
        if y + 1 < h {
            visit(x, y + 1, cell, stack);
        }
    }
}

#[derive(Clone, Debug, Default)]
struct InkProfile {
    rows: Vec<u16>,
    cols: Vec<u16>,
}

struct ShapeFeatures {
    profile: InkProfile,
    black: u32,
    stroked: bool,
    counters: u32,
}

impl ShapeFeatures {
    fn of(bitmap: &BitImage) -> Self {
        let profile = InkProfile::of(bitmap);
        let black = profile.rows.iter().map(|&ink| u32::from(ink)).sum();
        let stroked = has_stroke_interior_with_ink(bitmap, black);
        let counters = if stroked { holes(bitmap) } else { 0 };
        Self {
            profile,
            black,
            stroked,
            counters,
        }
    }
}

impl InkProfile {
    fn of(bitmap: &BitImage) -> Self {
        let mut rows = vec![0u16; bitmap.height];
        let mut cols = vec![0u16; bitmap.width];
        let stride = bitmap.width.div_ceil(32);
        let words = bitmap.packed_words();
        for (y, row) in words.chunks(stride).enumerate().take(bitmap.height) {
            for (i, &word) in row.iter().enumerate() {
                let mut v = word;
                rows[y] += v.count_ones() as u16;
                while v != 0 {
                    let k = v.leading_zeros() as usize;
                    cols[i * 32 + k] += 1;
                    v &= !(1u32 << (31 - k));
                }
            }
        }
        Self { rows, cols }
    }

    fn distance_bound(&self, other: &Self, limit: u32) -> u32 {
        let rows = profile_distance(&self.rows, &other.rows, SHIFT_LIMIT, limit);
        if rows > limit {
            return rows;
        }
        rows.max(profile_distance(
            &self.cols,
            &other.cols,
            SHIFT_LIMIT,
            limit,
        ))
    }
}

fn profile_distance(a: &[u16], b: &[u16], max_shift: i32, limit: u32) -> u32 {
    let sum = |v: &[u16]| v.iter().map(|&x| x as u32).sum::<u32>();
    let mut best = u32::MAX;
    for shift in -max_shift..=max_shift {
        let lo = shift.max(0);
        let hi = (a.len() as i32).min(b.len() as i32 + shift);
        let d = if hi <= lo {
            sum(a) + sum(b)
        } else {
            let (lo, hi) = (lo as usize, hi as usize);
            let bo = (lo as i32 - shift) as usize;
            let n = hi - lo;
            let overlap: u32 = a[lo..hi]
                .iter()
                .zip(&b[bo..bo + n])
                .map(|(&x, &y)| x.abs_diff(y) as u32)
                .sum();
            overlap + sum(&a[..lo]) + sum(&a[hi..]) + sum(&b[..bo]) + sum(&b[bo + n..])
        };
        best = best.min(d);
        if best <= limit {
            return best;
        }
    }
    best
}

// Relative to the larger shape's ink, not area (area would let l and . absorb anything).
const TOTAL_DIFF_PERCENT: u32 = 22;
const TOTAL_DIFF_MIN: u32 = 3;
const THICK_DIFF_DIVISOR: u32 = 40;
const THICK_DIFF_MIN: u32 = 1;
const STRICT_FAR_PERCENT: u32 = 1;
const STRICT_FAR_MIN: u32 = 2;
// A hairline bar (crossing of an e, foot of u vs n) is a far run even 1 px thick, invisible to 2x2 blocks.
const STRICT_FAR_BLOB_MAX: u32 = 2;
const BLACK_DIFF_PERCENT: u32 = 20;

const TOLERANT_BLACK_DIFF_PERCENT: u32 = 30;
// A 1 px heavier impression adds ~40-50% one-sided ink on a small glyph.
const TOLERANT_TOTAL_DIFF_PERCENT: u32 = 55;
// Heavier impressions are one-sided; different letters (u vs n, 1 vs I) trade ink in opposite places.
const TOLERANT_MUTUAL_DIFF_PERCENT: u32 = 13;
const TOLERANT_MUTUAL_DIFF_MIN: u32 = 2;
const TOLERANT_FAR_PERCENT: u32 = 5;
const TOLERANT_FAR_MIN: u32 = 2;
const TOLERANT_FAR_BLOB_MAX: u32 = 2;
// With 1-2 px strokes a pixel of forgiveness swallows structure (s vs a, c vs o).
const TOLERANT_INTERIOR_MIN_PERCENT: u32 = 20;
// Only established prototypes are tolerant targets mid-document; the rest wait for finalize.
const ESTABLISHED_USES: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    Strict,
    Tolerant,
}

impl Gate {
    fn total_limit(self, ink: u32) -> u32 {
        match self {
            Gate::Strict => (ink * TOTAL_DIFF_PERCENT / 100).max(TOTAL_DIFF_MIN),
            Gate::Tolerant => ink * TOLERANT_TOTAL_DIFF_PERCENT / 100,
        }
    }

    fn far_limit(self, ink: u32) -> Option<u32> {
        match self {
            Gate::Strict => Some((ink * STRICT_FAR_PERCENT / 100).max(STRICT_FAR_MIN)),
            Gate::Tolerant => Some((ink * TOLERANT_FAR_PERCENT / 100).max(TOLERANT_FAR_MIN)),
        }
    }

    // Cheap tests only: the far measures need two dilations and a blob search.
    fn accept_coarse(self, diff: Diff, ink: u32) -> bool {
        if diff.total > self.total_limit(ink) {
            return false;
        }
        match self {
            Gate::Strict => diff.thick <= (ink / THICK_DIFF_DIVISOR).max(THICK_DIFF_MIN),
            Gate::Tolerant => {
                let mutual_limit =
                    (ink * TOLERANT_MUTUAL_DIFF_PERCENT / 100).max(TOLERANT_MUTUAL_DIFF_MIN);
                diff.only_a.min(diff.only_b) <= mutual_limit && diff.thick_a.min(diff.thick_b) == 0
            }
        }
    }

    fn accept(self, diff: Diff, ink: u32) -> Option<(u32, u32, u32)> {
        if diff.total > self.total_limit(ink) {
            return None;
        }
        match self {
            Gate::Strict => {
                let thick_limit = (ink / THICK_DIFF_DIVISOR).max(THICK_DIFF_MIN);
                // Structure ranks first, so a rejection never hands the instance to a worse survivor.
                (diff.thick <= thick_limit && diff.far_blob <= STRICT_FAR_BLOB_MAX).then_some((
                    diff.far_blob,
                    diff.thick,
                    diff.total,
                ))
            }
            Gate::Tolerant => {
                let mutual_limit =
                    (ink * TOLERANT_MUTUAL_DIFF_PERCENT / 100).max(TOLERANT_MUTUAL_DIFF_MIN);
                if diff.only_a.min(diff.only_b) > mutual_limit
                    || diff.thick_a.min(diff.thick_b) > 0
                    || diff.far_a.min(diff.far_b) > 0
                {
                    return None;
                }
                let far_limit = self.far_limit(ink).unwrap_or(0);
                (diff.far <= far_limit && diff.far_blob <= TOLERANT_FAR_BLOB_MAX).then_some((
                    diff.far_blob,
                    diff.far,
                    diff.total,
                ))
            }
        }
    }

    fn ink_diff_percent(self) -> u32 {
        match self {
            Gate::Strict => BLACK_DIFF_PERCENT,
            Gate::Tolerant => TOLERANT_BLACK_DIFF_PERCENT,
        }
    }

    fn comparator_budget(self, ink: u32) -> u32 {
        2 * self.total_limit(ink) + 4
    }
}

#[derive(Default)]
// ~50 (w, h) keys per component: SipHash was a measurable share of matching; keys are not attacker-chosen.
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;

#[derive(Clone, Copy, Debug)]
enum Probe {
    Exact(u32),
    Strict(u32, i32, i32),
    Tolerant(u32, i32, i32),
    Miss,
}

#[derive(Clone, Copy, Debug, Default)]
struct SearchStats {
    candidates: u64,
    compared: u64,
}

#[derive(Clone, Copy)]
struct SearchQuery<'a> {
    bitmap: &'a BitImage,
    features: &'a ShapeFeatures,
    gate: Gate,
    counters: Option<u32>,
    percent: u32,
    ink_lo: u32,
    ink_hi: u32,
}

type SearchBest = ((u32, u32, u32), u32, i32, i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexKeys {
    size: (u32, u32),
    class: u32,
    black: u32,
    exact: (u32, u32, u64),
}

#[derive(Clone, Copy, Debug, Default)]
struct Profile {
    components: Duration,
    frame: Duration,
    features: Duration,
    strict: Duration,
    tolerant: Duration,
    fold: Duration,
    lines: Duration,
    finalize: Duration,
    outlines: Duration,
    strict_compared: u64,
    tolerant_compared: u64,
    strict_candidates: u64,
    tolerant_candidates: u64,
    strict_hits: u64,
    exact_hits: u64,
    tolerant_hits: u64,
    inserted: u64,
}

impl Profile {
    fn report(&self) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        format!(
            "components {:.0} ms, frame {:.0} ms, features {:.0} ms, strict {:.0} ms ({} hits, {} exact, {} compared of {} candidates), \
             tolerant {:.0} ms ({} hits, {} compared of {} candidates), fold {:.0} ms, lines {:.0} ms, \
             {} inserted; finalize {:.0} ms, outlines {:.0} ms",
            ms(self.components),
            ms(self.frame),
            ms(self.features),
            ms(self.strict),
            self.strict_hits,
            self.exact_hits,
            self.strict_compared,
            self.strict_candidates,
            ms(self.tolerant),
            self.tolerant_hits,
            self.tolerant_compared,
            self.tolerant_candidates,
            ms(self.fold),
            ms(self.lines),
            self.inserted,
            ms(self.finalize),
            ms(self.outlines),
        )
    }
}

#[derive(Default)]
pub struct GlyphDictionary {
    profile: Profile,
    protos: Vec<Prototype>,
    buckets: FastMap<(u32, u32, u32), Vec<(u32, u32)>>,
    bucket_classes: FastMap<(u32, u32), Vec<u32>>,
    exact: FastMap<(u32, u32, u64), Vec<u32>>,
    comparator: Comparator,
    instances: usize,
    residual_components: usize,
    specks: usize,
    fitted: AtomicUsize,
    variants: HashMap<u32, Vec<u32>>,
    compounds: HashMap<Vec<u32>, Vec<u32>>,
    primary_text: HashMap<u32, String>,
    text_variants: HashMap<(u32, String), u32>,
    text_votes: HashMap<u32, HashMap<String, u64>>,
    char_widths: HashMap<String, (u64, u32)>,
    mapped: AtomicUsize,
    outlines: std::sync::atomic::AtomicU64,
    tolerant_folds: Vec<(u32, u32)>,
}

impl GlyphDictionary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.protos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.protos.is_empty()
    }

    pub fn instances(&self) -> usize {
        self.instances
    }

    pub fn residual_components(&self) -> usize {
        self.residual_components
    }

    pub fn specks(&self) -> usize {
        self.specks
    }

    pub fn process_page(&mut self, page: &BitImage, dpi: i32) -> PageGlyphRuns {
        self.process_analysis(PageAnalysis::of(page, dpi))
    }

    pub fn process_analysis(&mut self, analysis: PageAnalysis) -> PageGlyphRuns {
        let PageAnalysis {
            shapes,
            residual,
            residual_components,
            specks,
            frame,
            components,
            frame_time,
            features_time,
            median_size: _,
        } = analysis;
        self.residual_components += residual_components;
        self.specks += specks;
        self.profile.components += components;
        self.profile.frame += frame_time;
        self.profile.features += features_time;

        let started = Instant::now();
        let probes: Vec<(Probe, SearchStats, SearchStats)> = shapes
            .par_iter()
            .map_init(Comparator::default, |comparator, (bitmap, _, features)| {
                self.probe(comparator, bitmap, features)
            })
            .collect();
        self.profile.strict += started.elapsed();
        for (_, strict, tolerant) in &probes {
            self.profile.strict_candidates += strict.candidates;
            self.profile.strict_compared += strict.compared;
            self.profile.tolerant_candidates += tolerant.candidates;
            self.profile.tolerant_compared += tolerant.compared;
        }

        let first_new = self.protos.len() as u32;
        let mut dirty: HashSet<u32> = HashSet::new();
        let mut instances = Vec::with_capacity(shapes.len());
        for ((bitmap, bbox, features), (probe, ..)) in shapes.into_iter().zip(probes) {
            let (glyph, dx, dy) = match probe {
                Probe::Exact(idx) if !dirty.contains(&idx) => {
                    self.profile.exact_hits += 1;
                    self.profile.strict_hits += 1;
                    self.fold(idx, 0, 0, &bitmap, &mut dirty)
                }
                Probe::Strict(idx, dx, dy) if !dirty.contains(&idx) => {
                    self.profile.strict_hits += 1;
                    self.fold(idx, dx, dy, &bitmap, &mut dirty)
                }
                Probe::Tolerant(idx, dx, dy) if !dirty.contains(&idx) => {
                    self.fold_tolerant((idx, dx, dy), &bitmap, &features, first_new, &mut dirty)
                }
                Probe::Miss => {
                    // Probes ran against the dictionary as the page found it: recheck only prototypes added or rebuilt since.
                    let changed = dirty.clone();
                    self.match_or_insert_among(
                        bitmap,
                        features,
                        |i| i >= first_new || changed.contains(&i),
                        &mut dirty,
                    )
                }
                _ => self.match_or_insert(bitmap, features, &mut dirty),
            };
            let proto = &self.protos[glyph as usize];
            let (lx, ly) = frame.deskew_point(bbox.xmin as f64, bbox.ymax as f64);
            instances.push(GlyphInstance {
                glyph,
                x: lx.round() as i32 + dx,
                y: ly.round() as i32 - (bbox.ymax - bbox.ymin) + dy,
                width: proto.frame_w as u32,
                height: proto.frame_h as u32,
            });
        }
        self.instances += instances.len();

        let started = Instant::now();
        let mut lines = group_lines(instances);
        self.merge_stacked(&mut lines);
        self.fix_new_prototype_metrics(&lines);
        for line in &mut lines {
            for placed in &mut line.glyphs {
                let inst_descent = placed.rise_px;
                let proto_descent = self.protos[placed.glyph as usize].descent.unwrap_or(0);
                let glyph = if proto_descent != inst_descent {
                    self.position_variant(placed.glyph, inst_descent)
                } else {
                    placed.glyph
                };
                let proto = &self.protos[glyph as usize];
                placed.glyph = glyph;
                placed.rise_px = 0;
                placed.width = proto.advance.unwrap_or(proto.frame_w as u32);
            }
        }
        let glyph_count = lines.iter().map(|l| l.glyphs.len()).sum();
        self.profile.lines += started.elapsed();
        PageGlyphRuns {
            frame,
            lines,
            bank: 0,
            glyph_count,
            residual: residual.map(Arc::from),
            word_starts: Vec::new(),
        }
    }

    fn fold_tolerant(
        &mut self,
        (idx, dx, dy): (u32, i32, i32),
        bitmap: &BitImage,
        features: &ShapeFeatures,
        first_new: u32,
        dirty: &mut HashSet<u32>,
    ) -> (u32, i32, i32) {
        let started = Instant::now();
        let strict = if self.protos.len() as u32 > first_new || !dirty.is_empty() {
            self.find_match(bitmap, features, Gate::Strict, |i, _| {
                i >= first_new || dirty.contains(&i)
            })
        } else {
            None
        };
        self.profile.strict += started.elapsed();
        match strict {
            Some((idx, dx, dy)) => {
                self.profile.strict_hits += 1;
                self.fold(idx, dx, dy, bitmap, dirty)
            }
            None => {
                self.profile.tolerant_hits += 1;
                self.fold(idx, dx, dy, bitmap, dirty)
            }
        }
    }

    fn fix_new_prototype_metrics(&mut self, lines: &[GlyphLine]) {
        let mut descents: HashMap<u32, Vec<i32>> = HashMap::new();
        let mut gaps: HashMap<u32, Vec<i32>> = HashMap::new();
        let mut page_gaps: Vec<i32> = Vec::new();
        for line in lines {
            for (i, g) in line.glyphs.iter().enumerate() {
                let is_new = self.protos[g.glyph as usize].descent.is_none();
                if is_new {
                    descents.entry(g.glyph).or_default().push(g.rise_px);
                }
                let Some(next) = line.glyphs.get(i + 1) else {
                    continue;
                };
                let gap = next.x - (g.x + g.width as i32);
                if gap >= 0 {
                    page_gaps.push(gap);
                }
                // Keep small negative kerning gaps (letters under an overhanging f or T).
                if is_new && gap >= -4 {
                    gaps.entry(g.glyph).or_default().push(gap);
                }
            }
        }
        let page_gap = lower_median(&mut page_gaps).unwrap_or(0);
        // Word spaces must not count as letter gaps, or word-final letters advance past the word space ("ofthe").
        let letter_gap_limit = page_gap + LETTER_GAP_SLACK_PX;
        for (idx, mut ds) in descents {
            let proto = &mut self.protos[idx as usize];
            proto.descent = lower_median(&mut ds);
            let mut gs: Vec<i32> = gaps
                .remove(&idx)
                .unwrap_or_default()
                .into_iter()
                .filter(|&g| g <= letter_gap_limit)
                .collect();
            let gap = lower_median(&mut gs).unwrap_or(page_gap);
            let gap = gap.clamp(0, proto.frame_h as i32);
            proto.advance = Some(proto.frame_w as u32 + gap as u32);
        }
    }

    fn merge_stacked(&mut self, lines: &mut [GlyphLine]) {
        for line in lines {
            let mut cells: Vec<(i32, i32, i32, i32, Vec<PlacedGlyph>)> =
                Vec::with_capacity(line.glyphs.len());
            for &g in &line.glyphs {
                let x1 = g.x + g.width as i32;
                let bottom = line.baseline_y + g.rise_px;
                let top = bottom - self.protos[g.glyph as usize].frame_h as i32;
                // Recent overlapping cells too, so a kerned quote cannot split a stem from its tittle.
                let target = cells.iter_mut().rev().find(|(cx0, cx1, ctop, cbottom, _)| {
                    let overlap = (*cx1).min(x1) - (*cx0).max(g.x);
                    overlap * 2 >= (*cx1 - *cx0).min(g.width as i32)
                        && stacked(*ctop, *cbottom, top, bottom)
                });
                if let Some((cx0, cx1, ctop, cbottom, members)) = target {
                    *cx0 = (*cx0).min(g.x);
                    *cx1 = (*cx1).max(x1);
                    *ctop = (*ctop).min(top);
                    *cbottom = (*cbottom).max(bottom);
                    members.push(g);
                } else {
                    cells.push((g.x, x1, top, bottom, vec![g]));
                }
            }
            let mut merged: Vec<PlacedGlyph> = Vec::with_capacity(cells.len());
            for (_, _, _, _, members) in &cells {
                if members.len() == 1 {
                    merged.push(members[0]);
                } else {
                    merged.push(self.compound_of(members, line.baseline_y));
                }
            }
            merged.sort_by_key(|g| g.x);
            line.glyphs = merged;
        }
    }

    // Reuse a compound only on exact parts and offsets, else an accent or tittle moves.
    fn compound_of(&mut self, cell: &[PlacedGlyph], baseline_y: i32) -> PlacedGlyph {
        let mut parts: Vec<(u32, i32, i32, i32, i32)> = cell
            .iter()
            .map(|g| {
                let bottom = baseline_y + g.rise_px;
                let top = bottom - self.protos[g.glyph as usize].frame_h as i32;
                let (root, rx, ry) = self.resolve_alias(g.glyph);
                let r = &self.protos[root as usize];
                let rx0 = g.x + rx;
                let rtop = top + ry;
                (
                    root,
                    rx0,
                    rtop,
                    rx0 + r.frame_w as i32,
                    rtop + r.frame_h as i32,
                )
            })
            .collect();
        parts.sort_by_key(|p| (p.2, p.1));
        let x0 = parts.iter().map(|p| p.1).min().unwrap_or(0);
        let top = parts.iter().map(|p| p.2).min().unwrap_or(0);
        let x1 = parts.iter().map(|p| p.3).max().unwrap_or(0);
        let bottom = parts.iter().map(|p| p.4).max().unwrap_or(0);
        let descent = bottom - baseline_y;
        let key: Vec<u32> = parts.iter().map(|p| p.0).collect();
        let offsets: Vec<(u32, i32, i32)> =
            parts.iter().map(|p| (p.0, p.1 - x0, p.2 - top)).collect();

        let existing = self.compounds.get(&key).and_then(|list| {
            list.iter().copied().find(|&idx| {
                self.protos[idx as usize]
                    .parts
                    .iter()
                    .zip(&offsets)
                    .all(|(a, b)| a == b)
            })
        });
        let idx = match existing {
            Some(idx) => {
                self.protos[idx as usize].uses += 1;
                idx
            }
            None => {
                let idx = self.protos.len() as u32;
                self.protos.push(Prototype::compound(
                    (x1 - x0) as usize,
                    (bottom - top) as usize,
                    offsets,
                ));
                self.compounds.entry(key).or_default().push(idx);
                idx
            }
        };
        PlacedGlyph {
            glyph: idx,
            x: x0,
            width: (x1 - x0) as u32,
            rise_px: descent,
        }
    }

    fn position_variant(&mut self, root: u32, descent: i32) -> u32 {
        let existing = self.variants.get(&root).and_then(|list| {
            list.iter()
                .copied()
                .find(|&idx| self.protos[idx as usize].descent == Some(descent))
        });
        if let Some(idx) = existing {
            self.protos[idx as usize].uses += 1;
            return idx;
        }
        let idx = self.protos.len() as u32;
        let variant = Prototype::position_variant(&self.protos[root as usize], root, descent);
        self.protos.push(variant);
        self.variants.entry(root).or_default().push(idx);
        idx
    }

    fn tally_key(&self, idx: u32) -> u32 {
        if self.protos[idx as usize].text_variant {
            return idx;
        }
        let (root, _, _) = self.resolve_alias(idx);
        let frame_h = self.protos[idx as usize].frame_h;
        if root == idx || self.alias_rise(idx).abs() > semantic_rise_limit(frame_h) {
            idx
        } else {
            root
        }
    }

    fn char_width(&self, text: &str) -> Option<f32> {
        self.char_widths
            .get(text)
            .filter(|(_, count)| *count > 0)
            .map(|(sum, count)| *sum as f32 / *count as f32)
    }

    // Only exact alignments name text or split variants: loose ones made 62% of ids variants on an 886-page scan.
    fn text_identity(&mut self, idx: u32, text: &str, exact: bool) -> u32 {
        if !exact {
            return idx;
        }
        let owner = {
            let p = &self.protos[idx as usize];
            if p.text_variant {
                let (root, _, _) = self.resolve_alias(idx);
                self.tally_key(root)
            } else {
                self.tally_key(idx)
            }
        };
        let primary = self
            .primary_text
            .entry(owner)
            .or_insert_with(|| text.to_string());
        if *primary == text {
            return idx;
        }
        if let Some(&existing) = self.text_variants.get(&(idx, text.to_string())) {
            self.protos[existing as usize].uses += 1;
            return existing;
        }
        let variant_idx = self.protos.len() as u32;
        self.text_variants
            .insert((idx, text.to_string()), variant_idx);
        let descent = self.protos[idx as usize].descent.unwrap_or(0);
        let mut variant = Prototype::position_variant(&self.protos[idx as usize], idx, descent);
        variant.text_variant = true;
        self.protos.push(variant);
        variant_idx
    }

    pub fn record_text(&mut self, runs: &mut PageGlyphRuns, words: &[TextWord]) {
        let mut remap: Vec<(usize, u32)> = Vec::new();
        let boxes: Vec<(usize, GlyphBox)> = runs
            .lines
            .iter()
            .enumerate()
            .flat_map(|(line_idx, line)| {
                line.glyphs
                    .iter()
                    .map(move |g| (line_idx, line.baseline_y, g))
            })
            .enumerate()
            .map(|(slot, (line_idx, baseline, g))| {
                let p = &self.protos[g.glyph as usize];
                let bottom = baseline + p.descent.unwrap_or(0) - g.rise_px;
                (
                    line_idx,
                    GlyphBox {
                        glyph: g.glyph,
                        slot,
                        x0: g.x,
                        x1: g.x + p.frame_w as i32,
                        top: bottom - p.frame_h as i32,
                        bottom,
                        area: (p.frame_w * p.frame_h) as u32,
                    },
                )
            })
            .collect();

        let words: Vec<TextWord> = words
            .iter()
            .map(|word| upright_word(&runs.frame, word))
            .collect();
        // Most room to spare wins: first-come-first-served let a word take the next word's first letter.
        let reach = |word: &TextWord, b: &GlyphBox| -> Option<f32> {
            let (cx, cy) = b.centre();
            let h = word.y1 - word.y0;
            let bh = (b.bottom - b.top) as f32;
            let reach_above = h * 0.5;
            // Source text layers (archive.org) put word boxes ~0.4h above the baseline.
            let reach_below = if bh <= h * 0.65 { h * 0.85 } else { h * 0.5 };
            let right_slack = if !word.text.ends_with(|c: char| c.is_alphanumeric())
                && (b.x1 - b.x0) as f32 <= h * 0.6
            {
                (h * 0.3).clamp(2.0, 7.0)
            } else {
                2.0
            };
            if cx < word.x0 - 2.0
                || cx > word.x1 + right_slack
                || cy < word.y0 - reach_above
                || cy > word.y1 + reach_below
            {
                return None;
            }
            let y_excess = (word.y0 - cy).max(cy - word.y1).max(0.0);
            Some((cx - word.x0).min(word.x1 - cx) - 2.0 * y_excess)
        };
        let owners: Vec<Option<usize>> = boxes
            .iter()
            .map(|(_, b)| {
                words
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.x1 > w.x0 && w.y1 > w.y0)
                    .filter_map(|(k, w)| reach(w, b).map(|room| (k, room)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(k, _)| k)
            })
            .collect();

        for (k, word) in words.iter().enumerate() {
            let chars = word_characters(&word.text);
            if chars.is_empty() || word.x1 <= word.x0 || word.y1 <= word.y0 {
                continue;
            }
            let mut line_members: Vec<(usize, GlyphBox)> = boxes
                .iter()
                .zip(&owners)
                .filter(|(_, owner)| **owner == Some(k))
                .map(|(entry, _)| *entry)
                .collect();
            if line_members.is_empty() {
                continue;
            }
            keep_majority_line(&mut line_members);
            let mut members: Vec<GlyphBox> = line_members.into_iter().map(|(_, b)| b).collect();
            members.sort_by_key(|b| (b.x0, b.x1));

            let cells = stacked_cells(members);
            let n = cells.len();
            if n > 2 * chars.len() + 2 {
                continue;
            }
            if let Some(first) = cells[0].2.first() {
                runs.word_starts.push(first.slot);
            }
            let chars = if n < chars.len() {
                ligature_tokens(&chars, n).unwrap_or(chars)
            } else {
                chars
            };

            let Some((cell_text, weight)) = self.align_cells(&cells, &chars) else {
                continue;
            };
            self.vote_cells(&cells, cell_text, weight, &mut remap);
        }
        runs.word_starts.sort_unstable();
        runs.word_starts.dedup();

        apply_glyph_remap(&mut runs.lines, remap);
    }

    fn align_cells(
        &mut self,
        cells: &[StackedCell],
        chars: &[String],
    ) -> Option<(Vec<String>, u64)> {
        let n = cells.len();
        let m = chars.len();
        if n == m {
            let mut cell_text: Vec<String> = vec![String::new(); n];
            for ((slot, c), (x0, x1, _)) in cell_text.iter_mut().zip(chars).zip(cells) {
                slot.clone_from(c);
                let entry = self.char_widths.entry(c.clone()).or_insert((0, 0));
                entry.0 += u64::try_from(x1 - x0).unwrap_or(0);
                entry.1 += 1;
            }
            return Some((cell_text, EXACT_ALIGNMENT_WEIGHT));
        }
        let x0 = cells[0].0 as f32;
        let span = (cells[n - 1].1 as f32 - x0).max(1.0);
        let widths: Vec<i32> = cells.iter().map(|(x0, x1, _)| x1 - x0).collect();
        let known_chars = chars
            .iter()
            .filter(|c| self.char_width(c).is_some())
            .count();
        let by_width = (n < m)
            .then(|| share_by_width(&widths, chars, |c| self.char_width(c)))
            .flatten();
        let cell_text = if let Some(texts) = by_width {
            texts
        } else if n < m && known_chars * 2 >= m {
            return None;
        } else if n < m {
            chars_to_cells_under_them(cells, chars, x0, span)
        } else {
            cells_to_chars_under_them(cells, chars, x0, span)
        };
        Some((cell_text, LOOSE_ALIGNMENT_WEIGHT))
    }

    fn vote_cells(
        &mut self,
        cells: &[StackedCell],
        cell_text: Vec<String>,
        weight: u64,
        remap: &mut Vec<(usize, u32)>,
    ) {
        for ((_, _, cell), text) in cells.iter().zip(cell_text) {
            let carrier = cell
                .iter()
                .enumerate()
                .max_by_key(|(_, b)| b.area)
                .map(|(i, _)| i)
                .unwrap_or(0);
            for (i, b) in cell.iter().enumerate() {
                let vote = if i == carrier { text.as_str() } else { "" };
                let glyph = self.voting_glyph(b, vote, weight == EXACT_ALIGNMENT_WEIGHT, remap);
                *self
                    .text_votes
                    .entry(glyph)
                    .or_default()
                    .entry(vote.to_string())
                    .or_insert(0) += weight;
            }
        }
    }

    fn voting_glyph(
        &mut self,
        b: &GlyphBox,
        vote: &str,
        exact: bool,
        remap: &mut Vec<(usize, u32)>,
    ) -> u32 {
        if vote.is_empty() {
            return b.glyph;
        }
        let id = self.text_identity(b.glyph, vote, exact);
        if id != b.glyph {
            remap.push((b.slot, id));
        }
        id
    }

    pub fn to_unicode_entries(&self) -> Vec<(u16, String)> {
        let tally_key = |idx: u32| self.tally_key(idx);
        let mut tallies: HashMap<u32, HashMap<&str, u64>> = HashMap::new();
        for (&idx, votes) in &self.text_votes {
            let tally = tallies.entry(tally_key(idx)).or_default();
            for (text, &n) in votes {
                *tally.entry(text.as_str()).or_insert(0) += n;
            }
        }
        let mut alpha_heights: Vec<usize> = tallies
            .iter()
            .filter_map(|(&key, tally)| {
                let (text, &votes) = tally
                    .iter()
                    .filter(|(t, v)| !t.is_empty() && (**v >> 32) > 0)
                    .max_by_key(|(_, v)| **v)?;
                text.chars()
                    .any(char::is_alphanumeric)
                    .then_some((self.protos[key as usize].frame_h, votes >> 32))
            })
            .filter(|&(_, exact)| exact >= 1)
            .map(|(h, _)| h)
            .collect();
        alpha_heights.sort_unstable();
        let med_alpha_h = alpha_heights
            .get(alpha_heights.len() / 2)
            .copied()
            .unwrap_or(0);

        let mut out = Vec::new();
        if !tallies.is_empty() {
            out.push((SPACE_GID, " ".to_string()));
        }
        for idx in 0..self.protos.len() as u32 {
            let Ok(gid) = u16::try_from(idx + FIRST_SHAPE_GID) else {
                break;
            };
            let Some(tally) = tallies.get(&tally_key(idx)) else {
                continue;
            };
            let winner = tally.iter().max_by(|a, b| {
                text_score(a.0, *a.1)
                    .cmp(&text_score(b.0, *b.1))
                    .then_with(|| b.0.len().cmp(&a.0.len()))
                    .then_with(|| b.0.cmp(a.0))
            });
            if let Some((text, _)) = winner {
                let frame_h = self.protos[idx as usize].frame_h;
                // A speck-sized mark can be punctuation, never an alphanumeric from a stray box edge.
                let speck_alpha = med_alpha_h >= 10
                    && frame_h * 5 < med_alpha_h * 2
                    && text.chars().any(char::is_alphanumeric);
                let mapped = if speck_alpha {
                    String::new()
                } else {
                    (*text).to_string()
                };
                out.push((gid, mapped));
            }
        }
        out
    }

    fn alias_rise(&self, idx: u32) -> i32 {
        let (root, _, oy) = self.resolve_alias(idx);
        if root == idx {
            return 0;
        }
        let p = &self.protos[idx as usize];
        let r = &self.protos[root as usize];
        let root_baseline = r.frame_h as i32 - r.descent.unwrap_or(0);
        let own_baseline = p.frame_h as i32 - p.descent.unwrap_or(0);
        own_baseline - root_baseline - oy
    }

    fn match_or_insert(
        &mut self,
        bitmap: BitImage,
        features: ShapeFeatures,
        dirty: &mut HashSet<u32>,
    ) -> (u32, i32, i32) {
        self.match_or_insert_among(bitmap, features, |_| true, dirty)
    }

    fn match_or_insert_among(
        &mut self,
        bitmap: BitImage,
        features: ShapeFeatures,
        among: impl Fn(u32) -> bool,
        dirty: &mut HashSet<u32>,
    ) -> (u32, i32, i32) {
        let w = bitmap.width as u32;
        let h = bitmap.height as u32;

        let started = Instant::now();
        let mut found = self
            .find_exact(&bitmap)
            .filter(|&idx| among(idx))
            .map(|idx| (idx, 0, 0));
        if found.is_some() {
            self.profile.exact_hits += 1;
        } else {
            found = self.find_match(&bitmap, &features, Gate::Strict, |i, _| among(i));
        }
        self.profile.strict += started.elapsed();
        if found.is_some() {
            self.profile.strict_hits += 1;
        } else if features.stroked {
            let started = Instant::now();
            found = self.find_match(&bitmap, &features, Gate::Tolerant, |i, p| {
                among(i) && p.uses >= ESTABLISHED_USES
            });
            self.profile.tolerant += started.elapsed();
            if found.is_some() {
                self.profile.tolerant_hits += 1;
            }
        }
        if let Some((idx, dx, dy)) = found {
            return self.fold(idx, dx, dy, &bitmap, dirty);
        }

        self.profile.inserted += 1;
        let idx = self.protos.len() as u32;
        let proto = Prototype::new_with_features(bitmap, features);
        let black = proto.black;
        let class = Self::feature_class(proto.stroked, proto.counters);
        self.protos.push(proto);
        Self::index(
            &mut self.buckets,
            &mut self.bucket_classes,
            (w, h),
            class,
            black,
            idx,
        );
        Self::index_exact(&mut self.exact, &self.protos[idx as usize].matcher, idx);
        (idx, 0, 0)
    }

    fn probe(
        &self,
        comparator: &mut Comparator,
        bitmap: &BitImage,
        features: &ShapeFeatures,
    ) -> (Probe, SearchStats, SearchStats) {
        if let Some(idx) = self.find_exact(bitmap) {
            return (
                Probe::Exact(idx),
                SearchStats::default(),
                SearchStats::default(),
            );
        }
        let (strict, strict_stats) =
            self.search(comparator, bitmap, features, Gate::Strict, |_, _| true);
        if let Some((idx, dx, dy)) = strict {
            return (
                Probe::Strict(idx, dx, dy),
                strict_stats,
                SearchStats::default(),
            );
        }
        if !features.stroked {
            return (Probe::Miss, strict_stats, SearchStats::default());
        }
        let (tolerant, tolerant_stats) =
            self.search(comparator, bitmap, features, Gate::Tolerant, |_, p| {
                p.uses >= ESTABLISHED_USES
            });
        match tolerant {
            Some((idx, dx, dy)) => (Probe::Tolerant(idx, dx, dy), strict_stats, tolerant_stats),
            None => (Probe::Miss, strict_stats, tolerant_stats),
        }
    }

    fn fold(
        &mut self,
        idx: u32,
        dx: i32,
        dy: i32,
        bitmap: &BitImage,
        dirty: &mut HashSet<u32>,
    ) -> (u32, i32, i32) {
        let started = Instant::now();
        let proto = &mut self.protos[idx as usize];
        let origin = (proto.matcher_offset.0 - dx, proto.matcher_offset.1 - dy);
        proto.accumulate(bitmap, origin);
        let frame_dx = dx - proto.matcher_offset.0;
        let frame_dy = dy - proto.matcher_offset.1;
        if proto.uses >= proto.next_refresh {
            proto.next_refresh = proto.next_refresh * 2 - 1;
            self.refresh(idx);
            dirty.insert(idx);
            self.try_alias(idx, Gate::Strict);
        }
        self.profile.fold += started.elapsed();
        (idx, frame_dx, frame_dy)
    }

    fn feature_class(stroked: bool, counters: u32) -> u32 {
        if stroked {
            counters.saturating_add(1)
        } else {
            0
        }
    }

    fn bitmap_hash(bitmap: &BitImage) -> u64 {
        let mut hasher = DefaultHasher::new();
        bitmap.width.hash(&mut hasher);
        bitmap.height.hash(&mut hasher);
        bitmap.packed_words().hash(&mut hasher);
        hasher.finish()
    }

    fn exact_key(bitmap: &BitImage) -> (u32, u32, u64) {
        (
            bitmap.width as u32,
            bitmap.height as u32,
            Self::bitmap_hash(bitmap),
        )
    }

    fn find_exact(&self, bitmap: &BitImage) -> Option<u32> {
        self.exact.get(&Self::exact_key(bitmap)).and_then(|ids| {
            ids.iter().copied().find(|&idx| {
                self.protos[idx as usize].matcher.packed_words() == bitmap.packed_words()
            })
        })
    }

    fn index_exact(exact: &mut FastMap<(u32, u32, u64), Vec<u32>>, bitmap: &BitImage, idx: u32) {
        let ids = exact.entry(Self::exact_key(bitmap)).or_default();
        let at = ids.partition_point(|&known| known < idx);
        ids.insert(at, idx);
    }

    fn unindex_exact(
        exact: &mut FastMap<(u32, u32, u64), Vec<u32>>,
        key: (u32, u32, u64),
        idx: u32,
    ) {
        if let Some(ids) = exact.get_mut(&key) {
            ids.retain(|&known| known != idx);
        }
    }

    fn index(
        buckets: &mut FastMap<(u32, u32, u32), Vec<(u32, u32)>>,
        classes: &mut FastMap<(u32, u32), Vec<u32>>,
        key: (u32, u32),
        class: u32,
        black: u32,
        idx: u32,
    ) {
        let known = classes.entry(key).or_default();
        if let Err(at) = known.binary_search(&class) {
            known.insert(at, class);
        }
        let bucket = buckets.entry((key.0, key.1, class)).or_default();
        let at = bucket.partition_point(|&(b, i)| (b, i) < (black, idx));
        bucket.insert(at, (black, idx));
    }

    fn unindex(
        buckets: &mut FastMap<(u32, u32, u32), Vec<(u32, u32)>>,
        key: (u32, u32),
        class: u32,
        idx: u32,
    ) {
        if let Some(bucket) = buckets.get_mut(&(key.0, key.1, class)) {
            bucket.retain(|&(_, i)| i != idx);
        }
    }

    fn find_match(
        &mut self,
        bitmap: &BitImage,
        features: &ShapeFeatures,
        gate: Gate,
        accept: impl Fn(u32, &Prototype) -> bool,
    ) -> Option<(u32, i32, i32)> {
        let mut comparator = std::mem::take(&mut self.comparator);
        let (found, stats) = self.search(&mut comparator, bitmap, features, gate, accept);
        self.comparator = comparator;
        match gate {
            Gate::Strict => {
                self.profile.strict_candidates += stats.candidates;
                self.profile.strict_compared += stats.compared;
            }
            Gate::Tolerant => {
                self.profile.tolerant_candidates += stats.candidates;
                self.profile.tolerant_compared += stats.compared;
            }
        }
        found
    }

    fn search(
        &self,
        comparator: &mut Comparator,
        bitmap: &BitImage,
        features: &ShapeFeatures,
        gate: Gate,
        accept: impl Fn(u32, &Prototype) -> bool,
    ) -> (Option<(u32, i32, i32)>, SearchStats) {
        let w = bitmap.width as u32;
        let h = bitmap.height as u32;
        let black = features.black;
        // No impression opens or closes a counter, so different counter counts never fold (only stroked shapes).
        let counters = features.stroked.then_some(features.counters);
        let dim_limit = DIM_LIMIT + w.max(h) / 16;

        let percent = gate.ink_diff_percent();
        let query = SearchQuery {
            bitmap,
            features,
            gate,
            counters,
            percent,
            // Lighter prototype: short by a fraction of the instance's ink; heavier: a fraction of its own.
            ink_lo: black.saturating_sub(black * percent / 100 + TOTAL_DIFF_MIN),
            ink_hi: (black + TOTAL_DIFF_MIN) * 100 / (100 - percent) + 1,
        };

        let mut best: Option<SearchBest> = None;
        let mut stats = SearchStats::default();
        'search: for bw in w.saturating_sub(dim_limit)..=w + dim_limit {
            for bh in h.saturating_sub(dim_limit)..=h + dim_limit {
                if self.search_size(comparator, &query, (bw, bh), &accept, &mut best, &mut stats) {
                    break 'search;
                }
            }
        }
        (best.map(|(_, idx, dx, dy)| (idx, dx, dy)), stats)
    }

    fn search_size(
        &self,
        comparator: &mut Comparator,
        query: &SearchQuery,
        (bw, bh): (u32, u32),
        accept: &impl Fn(u32, &Prototype) -> bool,
        best: &mut Option<SearchBest>,
        stats: &mut SearchStats,
    ) -> bool {
        let Some(all_classes) = self.bucket_classes.get(&(bw, bh)) else {
            return false;
        };
        let counters = query.counters;
        let selected = [0, counters.unwrap_or(0).saturating_add(1)];
        let classes: &[u32] = match (query.gate, counters) {
            (Gate::Tolerant, Some(_)) => &selected[1..],
            (Gate::Strict, Some(_)) => &selected,
            (Gate::Strict, None) => all_classes,
            (Gate::Tolerant, None) => &[],
        };
        for &class in classes {
            let Some(bucket) = self.buckets.get(&(bw, bh, class)) else {
                continue;
            };
            let start = bucket.partition_point(|&(b, _)| b < query.ink_lo);
            for &(proto_black, idx) in bucket[start..]
                .iter()
                .take_while(|&&(b, _)| b <= query.ink_hi)
            {
                stats.candidates += 1;
                let Some((rank, dx, dy)) =
                    self.rank_candidate(comparator, query, proto_black, idx, accept, stats)
                else {
                    continue;
                };
                if !best.is_none_or(|(b, ..)| rank < b) {
                    continue;
                }
                *best = Some((rank, idx, dx, dy));
                if rank == (0, 0, 0) {
                    return true;
                }
            }
        }
        false
    }

    fn rank_candidate(
        &self,
        comparator: &mut Comparator,
        query: &SearchQuery,
        proto_black: u32,
        idx: u32,
        accept: &impl Fn(u32, &Prototype) -> bool,
        stats: &mut SearchStats,
    ) -> Option<((u32, u32, u32), i32, i32)> {
        let SearchQuery {
            bitmap,
            features,
            gate,
            counters,
            percent,
            ..
        } = *query;
        let black = features.black;
        let ink = proto_black.max(black);
        if proto_black.abs_diff(black) > ink * percent / 100 + TOTAL_DIFF_MIN {
            return None;
        }
        let proto = &self.protos[idx as usize];
        if !accept(idx, proto) || (gate == Gate::Tolerant && !proto.stroked) {
            return None;
        }
        if proto.stroked && counters.is_some_and(|c| c != proto.counters) {
            return None;
        }
        let total_limit = gate.total_limit(ink);
        if features.profile.distance_bound(&proto.profile, total_limit) > total_limit {
            return None;
        }
        stats.compared += 1;
        let r = comparator.compare_for_refine_family(
            bitmap,
            &proto.matcher,
            // The comparator only finds the alignment; its error is loose, so the packed diff decides.
            gate.comparator_budget(ink),
            SHIFT_LIMIT,
            SHIFT_LIMIT,
        )?;
        let coarse = bitrows::diff(bitmap, &proto.matcher, r.dx, r.dy, total_limit, None)?;
        if !gate.accept_coarse(coarse, ink) {
            return None;
        }
        let diff = bitrows::diff(
            bitmap,
            &proto.matcher,
            r.dx,
            r.dy,
            total_limit,
            gate.far_limit(ink),
        )?;
        let rank = gate.accept(diff, ink)?;
        Some((rank, r.dx, r.dy))
    }

    fn refresh(&mut self, idx: u32) {
        let old = self.index_keys(idx);
        self.protos[idx as usize].refresh_matcher();
        self.reindex(idx, old);
    }

    fn index_keys(&self, idx: u32) -> IndexKeys {
        let proto = &self.protos[idx as usize];
        IndexKeys {
            size: (proto.matcher.width as u32, proto.matcher.height as u32),
            class: Self::feature_class(proto.stroked, proto.counters),
            black: proto.black,
            exact: Self::exact_key(&proto.matcher),
        }
    }

    fn reindex(&mut self, idx: u32, old: IndexKeys) {
        let new = self.index_keys(idx);
        if new.size != old.size || new.class != old.class || new.black != old.black {
            Self::unindex(&mut self.buckets, old.size, old.class, idx);
            Self::index(
                &mut self.buckets,
                &mut self.bucket_classes,
                new.size,
                new.class,
                new.black,
                idx,
            );
        }
        if new.exact != old.exact {
            Self::unindex_exact(&mut self.exact, old.exact, idx);
            Self::index_exact(&mut self.exact, &self.protos[idx as usize].matcher, idx);
        }
    }

    fn try_alias(&mut self, idx: u32, gate: Gate) -> bool {
        let mut comparator = std::mem::take(&mut self.comparator);
        let (found, stats) = self.alias_target(&mut comparator, idx, gate);
        self.comparator = comparator;
        match gate {
            Gate::Strict => {
                self.profile.strict_candidates += stats.candidates;
                self.profile.strict_compared += stats.compared;
            }
            Gate::Tolerant => {
                self.profile.tolerant_candidates += stats.candidates;
                self.profile.tolerant_compared += stats.compared;
            }
        }
        match found {
            Some((target, dx, dy)) => {
                self.apply_alias(idx, target, dx, dy, gate);
                true
            }
            None => false,
        }
    }

    fn exact_text_winner(&self, idx: u32) -> Option<&str> {
        let votes = self.text_votes.get(&idx)?;
        votes
            .iter()
            // Two exact alignments: one misread OCR word must not keep a noisy impression from folding.
            .filter(|(text, tally)| !text.is_empty() && (*tally >> 32) >= 2)
            .max_by(|a, b| {
                ((*a.1) >> 32)
                    .cmp(&((*b.1) >> 32))
                    .then_with(|| b.0.cmp(a.0))
            })
            .map(|(text, _)| text.as_str())
    }

    fn alias_target(
        &self,
        comparator: &mut Comparator,
        idx: u32,
        gate: Gate,
    ) -> (Option<(u32, i32, i32)>, SearchStats) {
        let p = &self.protos[idx as usize];
        if gate == Gate::Tolerant && !p.stroked {
            return (None, SearchStats::default());
        }
        let own_text = self.exact_text_winner(idx);
        let features = ShapeFeatures {
            profile: p.profile.clone(),
            black: p.black,
            stroked: p.stroked,
            counters: p.counters,
        };
        let uses = p.uses;
        let heavier = |i: u32, q: &Prototype| {
            if !(q.uses > uses || (q.uses == uses && i < idx)) {
                return false;
            }
            if let (Some(ta), Some(tb)) = (own_text, self.exact_text_winner(i)) {
                if ta != tb {
                    return false;
                }
            }
            true
        };
        self.search(comparator, &p.matcher, &features, gate, heavier)
    }

    fn apply_alias(&mut self, idx: u32, target: u32, dx: i32, dy: i32, gate: Gate) {
        let keys = self.index_keys(idx);
        let offset = self.protos[idx as usize].matcher_offset;
        let t = &self.protos[target as usize];
        let origin = (
            offset.0 + dx - t.matcher_offset.0,
            offset.1 + dy - t.matcher_offset.1,
        );
        Self::unindex(&mut self.buckets, keys.size, keys.class, idx);
        Self::unindex_exact(&mut self.exact, keys.exact, idx);
        self.protos[idx as usize].alias = Some((target, origin.0, origin.1));
        if gate == Gate::Tolerant {
            self.tolerant_folds.push((idx, target));
        }
    }

    fn alias_pass(&mut self, order: &[u32], gate: Gate) {
        let probes: Vec<(Option<(u32, i32, i32)>, SearchStats)> = order
            .par_iter()
            .map_init(Comparator::default, |comparator, &idx| {
                if gate == Gate::Tolerant && !self.protos[idx as usize].is_simple() {
                    return (None, SearchStats::default());
                }
                self.alias_target(comparator, idx, gate)
            })
            .collect();
        let mut retired: HashSet<u32> = HashSet::new();
        for (&idx, (found, stats)) in order.iter().zip(probes) {
            match gate {
                Gate::Strict => {
                    self.profile.strict_candidates += stats.candidates;
                    self.profile.strict_compared += stats.compared;
                }
                Gate::Tolerant => {
                    self.profile.tolerant_candidates += stats.candidates;
                    self.profile.tolerant_compared += stats.compared;
                }
            }
            if gate == Gate::Tolerant && !self.protos[idx as usize].is_simple() {
                continue;
            }
            match found {
                // Found against the pass-start index; a retirement since forces a re-search.
                Some((target, dx, dy)) if !retired.contains(&target) => {
                    self.apply_alias(idx, target, dx, dy, gate);
                    retired.insert(idx);
                }
                Some(_) => {
                    if self.try_alias(idx, gate) {
                        retired.insert(idx);
                    }
                }
                None => {}
            }
        }
    }

    fn resolve_alias(&self, idx: u32) -> (u32, i32, i32) {
        let (mut cur, mut ox, mut oy) = (idx, 0, 0);
        while let Some((target, dx, dy)) = self.protos[cur as usize].alias {
            ox += dx;
            oy += dy;
            cur = target;
        }
        (cur, ox, oy)
    }

    pub fn finalize(&mut self) {
        let started = Instant::now();
        let live: Vec<u32> = (0..self.protos.len() as u32)
            .filter(|&i| self.protos[i as usize].is_simple())
            .collect();
        let refreshed: Vec<u32> = live
            .iter()
            .copied()
            .filter(|&i| self.protos[i as usize].uses >= 2)
            .collect();
        let old_keys: Vec<IndexKeys> = refreshed.iter().map(|&i| self.index_keys(i)).collect();
        {
            let refresh: HashSet<u32> = refreshed.iter().copied().collect();
            self.protos
                .par_iter_mut()
                .enumerate()
                .filter(|(i, _)| refresh.contains(&(*i as u32)))
                .for_each(|(_, proto)| {
                    proto.refresh_matcher();
                });
        }
        for (idx, old) in refreshed.into_iter().zip(old_keys) {
            self.reindex(idx, old);
        }
        let mut order = live;
        // Heaviest first, so a tolerant fold is one hop (two "within a pixel" hops can reach another letter).
        order.sort_by_key(|&i| std::cmp::Reverse(self.protos[i as usize].uses));
        self.alias_pass(&order, Gate::Strict);
        self.alias_pass(&order, Gate::Tolerant);
        self.profile.finalize += started.elapsed();
    }

    pub fn fitted(&self) -> usize {
        self.fitted.load(Ordering::Relaxed)
    }

    pub fn mapped(&self) -> usize {
        self.mapped.load(Ordering::Relaxed)
    }

    pub fn distinct(&self) -> usize {
        self.protos.iter().filter(|p| p.is_simple()).count()
    }

    fn simple_parts(&self, idx: u32) -> Vec<(u32, i32, i32)> {
        let (target, ox, oy) = self.resolve_alias(idx);
        let t = &self.protos[target as usize];
        if t.parts.is_empty() {
            return vec![(target, ox, oy)];
        }
        t.parts
            .iter()
            .map(|&(part, px, py)| {
                let (root, rx, ry) = self.resolve_alias(part);
                (root, ox + px + rx, oy + py + ry)
            })
            .collect()
    }

    pub fn dump(&mut self, dir: &std::path::Path) -> Result<()> {
        use std::io::Write;
        let mut inbound = vec![0u32; self.protos.len()];
        let mut weight = vec![0u32; self.protos.len()];
        for (i, p) in self.protos.iter().enumerate() {
            let (root, _, _) = self.resolve_alias(i as u32);
            if p.alias.is_some() {
                inbound[root as usize] += 1;
            }
            if p.parts.is_empty() {
                weight[root as usize] += p.uses;
            }
        }
        let mut simple: Vec<usize> = (0..self.protos.len())
            .filter(|&i| self.protos[i].is_simple())
            .collect();
        simple.sort_by_key(|&i| {
            let p = &self.protos[i];
            (p.matcher.height, p.matcher.width, p.black)
        });
        std::fs::create_dir_all(dir)?;
        let mut listing = std::fs::File::create(dir.join("glyphs.txt"))?;
        let mut hist = [0usize; 4];
        for &i in &simple {
            let p = &self.protos[i];
            let w = weight[i];
            hist[match w {
                1 => 0,
                2..=3 => 1,
                4..=15 => 2,
                _ => 3,
            }] += 1;
            let text = self.text_votes.get(&(i as u32)).map(|votes| {
                let mut v: Vec<_> = votes.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
                v.iter()
                    .take(3)
                    .map(|(t, n)| format!("{t:?}x{}+{}", *n >> 32, *n & u64::from(u32::MAX)))
                    .collect::<Vec<_>>()
                    .join(" ")
            });
            writeln!(
                listing,
                "{i}\t{}x{}\tink {}\tuses {}\t+{} aliases\tweight {}\t{}",
                p.matcher.width,
                p.matcher.height,
                p.black,
                p.uses,
                inbound[i],
                w,
                text.unwrap_or_default()
            )?;
        }
        writeln!(
            listing,
            "# {} shapes: {} used once, {} used 2-3 times, {} used 4-15 times, {} used 16+ times",
            simple.len(),
            hist[0],
            hist[1],
            hist[2],
            hist[3]
        )?;
        eprintln!(
            "[glyphfont] {} shapes: {} used once, {} used 2-3 times, {} used 4-15 times, {} used 16+ times; {} glyph ids ({} position variants, {} compounds, {} text variants)",
            simple.len(),
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            self.protos.len(),
            self.variants.values().map(Vec::len).sum::<usize>(),
            self.compounds.values().map(Vec::len).sum::<usize>(),
            self.protos.iter().filter(|p| p.text_variant).count(),
        );

        let cell_w = simple
            .iter()
            .map(|&i| self.protos[i].matcher.width)
            .max()
            .unwrap_or(1)
            .min(64)
            + 4;
        let cell_h = simple
            .iter()
            .map(|&i| self.protos[i].matcher.height)
            .max()
            .unwrap_or(1)
            .min(64)
            + 6;
        let cols = 40usize;
        let rows = simple.len().div_ceil(cols).max(1);
        let mut sheet = image::RgbImage::from_pixel(
            (cols * cell_w) as u32,
            (rows * cell_h) as u32,
            image::Rgb([255, 255, 255]),
        );
        for (n, &i) in simple.iter().enumerate() {
            let p = &self.protos[i];
            let ox = (n % cols) * cell_w + 2;
            let oy = (n / cols) * cell_h + 1;
            paint_bitmap(&mut sheet, &p.matcher, (ox, oy), (cell_w - 4, cell_h - 6));
            let colour = match weight[i] {
                1 => image::Rgb([220, 0, 0]),
                2..=3 => image::Rgb([240, 140, 0]),
                4..=15 => image::Rgb([0, 90, 220]),
                _ => image::Rgb([0, 160, 0]),
            };
            let len = (weight[i] as usize).min(cell_w - 4).max(1);
            for x in 0..len {
                for y in 0..2 {
                    sheet.put_pixel((ox + x) as u32, (oy + cell_h - 4 + y) as u32, colour);
                }
            }
        }
        sheet.save(dir.join("glyphs.png"))?;

        let folds: Vec<(u32, u32)> = self.tolerant_folds.iter().copied().take(1200).collect();
        {
            let mut listing = std::fs::File::create(dir.join("folds.txt"))?;
            writeln!(
                listing,
                "# light\troot\tink\ttotal\tthick\tfar\tblob\tholes"
            )?;
            for &(light, heavy) in &folds {
                let (root, _, _) = self.resolve_alias(heavy);
                let a = self.protos[light as usize].matcher.clone();
                let b = self.protos[root as usize].matcher.clone();
                let Some((dx, dy)) = self
                    .comparator
                    .compare_for_refine_family(&a, &b, u32::MAX, SHIFT_LIMIT, SHIFT_LIMIT)
                    .map(|r| (r.dx, r.dy))
                else {
                    continue;
                };
                let Some(d) = bitrows::diff(&a, &b, dx, dy, u32::MAX, Some(u32::MAX)) else {
                    continue;
                };
                let ink = a.count_ones().max(b.count_ones());
                writeln!(
                    listing,
                    "{light}\t{root}\t{ink}\t{}\t{}\t{}\t{}\t{} {}",
                    d.total,
                    d.thick,
                    d.far,
                    d.far_blob,
                    holes(&a),
                    holes(&b)
                )?;
            }
        }
        self.dump_fold_sheet(&folds, (cell_w, cell_h), &dir.join("folds.png"))
    }

    fn dump_fold_sheet(
        &mut self,
        folds: &[(u32, u32)],
        (cell_w, cell_h): (usize, usize),
        path: &std::path::Path,
    ) -> Result<()> {
        if folds.is_empty() {
            return Ok(());
        }
        let zoom = 2usize;
        let pair_w = zoom * (2 * cell_w + 2);
        let row_h = zoom * cell_h;
        let cols = 8usize;
        let rows = folds.len().div_ceil(cols);
        let mut sheet = image::RgbImage::from_pixel(
            (cols * pair_w) as u32,
            (rows * row_h) as u32,
            image::Rgb([255, 255, 255]),
        );
        let mut blot = |x: usize, y: usize, c: [u8; 3]| {
            for yy in 0..zoom {
                for xx in 0..zoom {
                    sheet.put_pixel(
                        (x * zoom + xx) as u32,
                        (y * zoom + yy) as u32,
                        image::Rgb(c),
                    );
                }
            }
        };
        for (n, &(light, heavy)) in folds.iter().enumerate() {
            let (root, _, _) = self.resolve_alias(heavy);
            let ox = (n % cols) * (2 * cell_w + 2);
            let oy = (n / cols) * cell_h + 1;
            let a = self.protos[light as usize].matcher.clone();
            let b = self.protos[root as usize].matcher.clone();
            let (dx, dy) = self
                .comparator
                .compare_for_refine_family(&a, &b, u32::MAX, SHIFT_LIMIT, SHIFT_LIMIT)
                .map(|r| (r.dx, r.dy))
                .unwrap_or((0, 0));
            for (k, (img, other, sx, sy)) in [(&a, &b, -dx, -dy), (&b, &a, dx, dy)]
                .into_iter()
                .enumerate()
            {
                let cx = ox + k * (cell_w + 1) + 2;
                paint_fold_side(
                    &mut blot,
                    (img, other),
                    (sx, sy),
                    (cx, oy),
                    (cell_w - 4, cell_h - 6),
                );
            }
            for y in 0..cell_h - 2 {
                blot(ox + cell_w, oy + y, [200, 200, 200]);
            }
        }
        sheet.save(path)?;
        Ok(())
    }

    #[cfg(test)]
    fn prototype_shape(&self, idx: usize) -> (BitImage, (usize, usize)) {
        (self.protos[idx].majority(), (FRAME_PAD, FRAME_PAD))
    }

    #[cfg(test)]
    fn insert_prototype(&mut self, bitmap: BitImage, uses: u32, descent: i32) -> u32 {
        let key = (bitmap.width as u32, bitmap.height as u32);
        let mut proto = Prototype::new(bitmap);
        for v in proto.votes.iter_mut() {
            *v *= uses as u16;
        }
        proto.uses = uses;
        proto.descent = Some(descent);
        proto.advance = Some(proto.frame_w as u32);
        let idx = self.protos.len() as u32;
        let black = proto.black;
        let class = Self::feature_class(proto.stroked, proto.counters);
        self.protos.push(proto);
        Self::index(
            &mut self.buckets,
            &mut self.bucket_classes,
            key,
            class,
            black,
            idx,
        );
        Self::index_exact(&mut self.exact, &self.protos[idx as usize].matcher, idx);
        idx
    }

    pub fn build_embedded_font(&self) -> Result<EmbeddedFont> {
        if self.protos.len() + FIRST_SHAPE_GID as usize > MAX_GLYPHS {
            return Err(anyhow!(
                "glyph font: {} shapes exceed the {} glyph ids one font can hold",
                self.protos.len(),
                MAX_GLYPHS
            ));
        }
        let mut glyphs = Vec::with_capacity(self.protos.len() + FIRST_SHAPE_GID as usize);
        let mut widths = Vec::with_capacity(self.protos.len() + FIRST_SHAPE_GID as usize);
        glyphs.push(GlyphOutline::empty(0));
        widths.push(0u16);
        glyphs.push(GlyphOutline::empty(SPACE_ADVANCE));
        widths.push(SPACE_ADVANCE);
        let mut fitted_count = 0usize;
        let outlines_started = Instant::now();
        let mut simple_outlines: Vec<Option<(Vec<Vec<OutlinePoint>>, bool)>> = self
            .protos
            .par_iter()
            .map(|proto| {
                if !proto.is_simple() {
                    return None;
                }
                let descent = proto.descent.unwrap_or(0);
                let shape = proto.majority();
                let baseline_row = (FRAME_PAD + proto.frame_h) as i32 - descent;
                let origin_x = -(FRAME_PAD as i32);
                Some(match vectorize(&shape, origin_x, baseline_row) {
                    Some(contours) => (contours, true),
                    None => (trace_outline_at(&shape, origin_x, baseline_row), false),
                })
            })
            .collect();
        let outlines = outlines_started.elapsed();
        for (idx, proto) in self.protos.iter().enumerate() {
            let descent = proto.descent.unwrap_or(0);
            let advance_px = proto.advance.unwrap_or(proto.frame_w as u32);
            let advance = u16::try_from(advance_px as i32 * UNITS_PER_PIXEL)
                .map_err(|_| anyhow!("glyph font: advance of {advance_px} px overflows"))?;
            widths.push(advance);
            if !proto.is_simple() {
                let own_baseline = proto.frame_h as i32 - descent;
                let components = self.composite_components(idx as u32, own_baseline)?;
                glyphs.push(GlyphOutline::composite(advance, components));
                continue;
            }
            let (contours, fitted) = simple_outlines[idx]
                .take()
                .expect("every simple prototype was outlined");
            fitted_count += usize::from(fitted);
            glyphs.push(GlyphOutline {
                contours,
                advance,
                components: Vec::new(),
            });
        }

        let bbox = glyphs
            .iter()
            .filter_map(GlyphOutline::bbox)
            .reduce(|u, b| {
                [
                    u[0].min(b[0]),
                    u[1].min(b[1]),
                    u[2].max(b[2]),
                    u[3].max(b[3]),
                ]
            })
            .unwrap_or([0, 0, UNITS_PER_EM as i16, UNITS_PER_EM as i16]);
        let ascent = bbox[3].max(1);
        let descent = bbox[1].min(0);
        let cap_height = ((ascent as i32) * 7 / 10) as i16;

        let built = build_truetype(&TrueTypeSpec {
            name: FONT_NAME,
            units_per_em: UNITS_PER_EM,
            ascent,
            descent,
            cap_height,
            glyphs: &glyphs,
        })
        .map_err(|e| anyhow!("glyph font: {e}"))?;

        self.outlines
            .store(outlines.as_nanos() as u64, Ordering::Relaxed);
        if std::env::var_os("LEGE_GLYPH_DUMP").is_some() {
            eprintln!(
                "[glyphfont] time: {}",
                Profile {
                    outlines,
                    ..self.profile
                }
                .report()
            );
        }

        let entries = self.to_unicode_entries();
        self.mapped.store(entries.len(), Ordering::Relaxed);
        let to_unicode = if entries.is_empty() {
            ToUnicode::None
        } else {
            ToUnicode::Custom(to_unicode_cmap(&entries).into())
        };

        self.fitted.store(fitted_count, Ordering::Relaxed);
        Ok(EmbeddedFont {
            data: built.data.into(),
            post_script_name: FONT_NAME.to_string(),
            ascent: ascent as i32,
            descent: descent as i32,
            cap_height: cap_height as i32,
            italic_angle: 0.0,
            bbox: [
                built.bbox[0] as i32,
                built.bbox[1] as i32,
                built.bbox[2] as i32,
                built.bbox[3] as i32,
            ],
            symbolic: true,
            to_unicode,
            cid_widths: Some(widths.into()),
            compress_program: true,
        })
    }

    fn composite_components(&self, idx: u32, own_baseline: i32) -> Result<Vec<GlyphComponent>> {
        let mut components = Vec::new();
        for (root, ox, oy) in self.simple_parts(idx) {
            let r = &self.protos[root as usize];
            let root_baseline = r.frame_h as i32 - r.descent.unwrap_or(0);
            let dx = ox * UNITS_PER_PIXEL;
            let dy = (own_baseline - root_baseline - oy) * UNITS_PER_PIXEL;
            components.push(GlyphComponent {
                glyph: u16::try_from(root + FIRST_SHAPE_GID).map_err(|_| {
                    anyhow!("glyph font: glyph id {} overflows", root + FIRST_SHAPE_GID)
                })?,
                dx: i16::try_from(dx)
                    .map_err(|_| anyhow!("glyph font: composite offset {dx} overflows"))?,
                dy: i16::try_from(dy)
                    .map_err(|_| anyhow!("glyph font: composite offset {dy} overflows"))?,
            });
        }
        Ok(components)
    }
}

fn paint_bitmap(
    sheet: &mut image::RgbImage,
    bitmap: &BitImage,
    (ox, oy): (usize, usize),
    (max_w, max_h): (usize, usize),
) {
    for y in 0..bitmap.height.min(max_h) {
        for x in 0..bitmap.width.min(max_w) {
            if bitmap.get_usize(x, y) {
                sheet.put_pixel((ox + x) as u32, (oy + y) as u32, image::Rgb([0, 0, 0]));
            }
        }
    }
}

fn paint_fold_side(
    blot: &mut impl FnMut(usize, usize, [u8; 3]),
    (img, other): (&BitImage, &BitImage),
    (sx, sy): (i32, i32),
    (cx, oy): (usize, usize),
    (max_w, max_h): (usize, usize),
) {
    for y in 0..img.height.min(max_h) {
        for x in 0..img.width.min(max_w) {
            if !img.get_usize(x, y) {
                continue;
            }
            let (qx, qy) = (x as i32 + sx, y as i32 + sy);
            blot(cx + x, oy + y, fold_pixel_colour(other, qx, qy));
        }
    }
}

fn fold_pixel_colour(other: &BitImage, x: i32, y: i32) -> [u8; 3] {
    if ink_at(other, x, y) {
        [0, 0, 0]
    } else if ink_near(other, x, y) {
        [70, 110, 255]
    } else {
        [230, 0, 0]
    }
}

fn ink_at(img: &BitImage, x: i32, y: i32) -> bool {
    x >= 0
        && y >= 0
        && (x as usize) < img.width
        && (y as usize) < img.height
        && img.get_usize(x as usize, y as usize)
}

fn ink_near(img: &BitImage, x: i32, y: i32) -> bool {
    (-1..=1).any(|ny| (-1..=1).any(|nx| ink_at(img, x + nx, y + ny)))
}

fn upright_word(frame: &PageFrame, word: &TextWord) -> TextWord {
    let corners = [
        (word.x0, word.y0),
        (word.x1, word.y0),
        (word.x0, word.y1),
        (word.x1, word.y1),
    ]
    .map(|(x, y)| frame.to_upright(x as f64, y as f64));
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (x, y) in corners {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    TextWord {
        text: word.text.clone(),
        x0: x0 as f32,
        y0: y0 as f32,
        x1: x1 as f32,
        y1: y1 as f32,
    }
}

struct Line {
    members: Vec<GlyphInstance>,
    centre_sum: i64,
    height_sum: i64,
}

impl Line {
    fn mean_centre(&self) -> f64 {
        self.centre_sum as f64 / (2.0 * self.members.len() as f64)
    }
    fn mean_height(&self) -> f64 {
        self.height_sum as f64 / self.members.len() as f64
    }

    fn band(&self) -> LineBand {
        let mut bottoms: Vec<i32> = self.members.iter().map(|i| i.y + i.height as i32).collect();
        bottoms.sort_unstable();
        let base = bottoms[(bottoms.len() - 1) / 2] as f64;
        let h = self.mean_height().max(1.0);
        let min_x = self.members.iter().map(|i| i.x).min().unwrap_or(0);
        let max_x = self
            .members
            .iter()
            .map(|i| i.x + i.width as i32)
            .max()
            .unwrap_or(0);
        (base - h, base, h, min_x, max_x)
    }
}

type LineBand = (f64, f64, f64, i32, i32);

fn stacked_line_of(
    mark: &GlyphInstance,
    lines: &[Line],
    bands: &[LineBand],
    ref_h: u32,
) -> Option<(usize, f64)> {
    let m_x1 = mark.x + mark.width as i32;
    let m_cy = mark.y as f64 + mark.height as f64 * 0.5;
    lines
        .iter()
        .enumerate()
        .filter_map(|(li, line)| {
            let (top_est, base_est, h, min_x, max_x) = bands[li];
            if m_x1 < min_x - h as i32
                || mark.x > max_x + h as i32
                || m_cy < top_est - 0.80 * h
                || m_cy > base_est + 0.60 * h
            {
                return None;
            }
            line.members
                .iter()
                .filter(|b| b.height * 2 >= ref_h)
                .filter_map(|b| stacked_gap(b, mark, h).map(|vgap| (li, vgap)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn stacked_gap(b: &GlyphInstance, mark: &GlyphInstance, h: f64) -> Option<f64> {
    let m_top = mark.y;
    let m_bottom = mark.y + mark.height as i32;
    let m_x1 = mark.x + mark.width as i32;
    let bx1 = b.x + b.width as i32;
    let overlap = bx1.min(m_x1) - b.x.max(mark.x);
    let b_bottom = b.y + b.height as i32;
    let vgap = (b.y - m_bottom).max(m_top - b_bottom).max(0) as f64;
    (overlap * 2 >= (bx1 - b.x).min(mark.width as i32)
        && stacked(b.y, b_bottom, m_top, m_bottom)
        && vgap <= 0.70 * h)
        .then_some(vgap)
}

fn nearest_band_of(mark: &GlyphInstance, bands: &[LineBand]) -> Option<usize> {
    let m_x1 = mark.x + mark.width as i32;
    let m_cy = mark.y as f64 + mark.height as f64 * 0.5;
    bands
        .iter()
        .enumerate()
        .filter_map(|(li, &(top_est, base_est, h, min_x, max_x))| {
            let x_pad = (2.0 * h).round() as i32;
            if m_x1 < min_x - x_pad || mark.x > max_x + x_pad {
                return None;
            }
            let dist = if m_cy < top_est {
                let d = top_est - m_cy;
                (d <= 0.20 * h).then_some(d)?
            } else if m_cy > base_est {
                let d = m_cy - base_est;
                (d <= 0.35 * h).then_some(d)?
            } else {
                0.0
            };
            Some((li, dist))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(li, _)| li)
}

fn group_lines(instances: Vec<GlyphInstance>) -> Vec<GlyphLine> {
    if instances.is_empty() {
        return Vec::new();
    }

    let mut heights: Vec<u32> = instances.iter().map(|i| i.height).collect();
    heights.sort_unstable();
    let ref_h = heights.get(heights.len() * 3 / 4).copied().unwrap_or(0);

    // Marks stay out of line centres: they split ascenders off x-height letters and strand tittles.
    let (mut body, mut marks): (Vec<GlyphInstance>, Vec<GlyphInstance>) =
        instances.into_iter().partition(|i| i.height * 2 >= ref_h);
    if body.is_empty() {
        body = std::mem::take(&mut marks);
    }

    let sweep_lines = |mut items: Vec<GlyphInstance>| -> Vec<Line> {
        items.sort_by_key(|i| (2 * i.y + i.height as i32, i.x));
        let mut out: Vec<Line> = Vec::new();
        for inst in items {
            let centre2 = 2 * inst.y as i64 + inst.height as i64;
            let joins = out.last().is_some_and(|line| {
                let tolerance = 0.5 * line.mean_height().max(inst.height as f64);
                (centre2 as f64 / 2.0 - line.mean_centre()).abs() <= tolerance
            });
            if let Some(line) = out.last_mut().filter(|_| joins) {
                line.members.push(inst);
                line.centre_sum += centre2;
                line.height_sum += inst.height as i64;
            } else {
                out.push(Line {
                    members: vec![inst],
                    centre_sum: centre2,
                    height_sum: inst.height as i64,
                });
            }
        }
        out
    };

    let mut lines = sweep_lines(body);

    if !marks.is_empty() {
        let bands: Vec<LineBand> = lines.iter().map(Line::band).collect();

        let mut unattached: Vec<GlyphInstance> = Vec::new();
        for mark in marks {
            let chosen = stacked_line_of(&mark, &lines, &bands, ref_h)
                .map(|(li, _)| li)
                .or_else(|| nearest_band_of(&mark, &bands));

            if let Some(li) = chosen {
                lines[li].members.push(mark);
            } else {
                unattached.push(mark);
            }
        }
        if !unattached.is_empty() {
            lines.extend(sweep_lines(unattached));
        }
    }

    let mut out: Vec<GlyphLine> = lines
        .into_iter()
        .map(|mut line| {
            line.members.sort_by_key(|i| (i.x, i.y));
            let has_body = line.members.iter().any(|i| i.height * 2 >= ref_h);
            let points: Vec<(f64, f64)> = line
                .members
                .iter()
                .filter(|i| !has_body || i.height * 2 >= ref_h)
                .map(|i| {
                    (
                        (2 * i.x + i.width as i32) as f64 / 2.0,
                        (i.y + i.height as i32) as f64,
                    )
                })
                .collect();
            let baseline_y = match fit_baseline(&points) {
                Some((slope, intercept)) => {
                    let mid_x = (points[0].0 + points[points.len() - 1].0) / 2.0;
                    (intercept + slope * mid_x).round() as i32
                }
                None => {
                    let mut bottoms: Vec<i32> = line
                        .members
                        .iter()
                        .filter(|i| !has_body || i.height * 2 >= ref_h)
                        .map(|i| i.y + i.height as i32)
                        .collect();
                    bottoms.sort_unstable();
                    bottoms[(bottoms.len() - 1) / 2]
                }
            };
            let glyphs = line
                .members
                .iter()
                .map(|i| PlacedGlyph {
                    glyph: i.glyph,
                    x: i.x,
                    width: i.width,
                    rise_px: (i.y + i.height as i32) - baseline_y,
                })
                .collect();
            GlyphLine { baseline_y, glyphs }
        })
        .collect();
    out.sort_by_key(|l| l.baseline_y);
    out
}

// Outer contours clockwise, holes counter-clockwise (y up); ink on the right of each edge.
pub fn trace_pixel_outline(bitmap: &BitImage, descent_px: i32) -> Vec<Vec<OutlinePoint>> {
    trace_outline_at(bitmap, 0, bitmap.height as i32 - descent_px)
}

// origin_x: px right of the bitmap's left edge; the baseline runs along the top edge of row baseline_row.
pub fn trace_outline_at(
    bitmap: &BitImage,
    origin_x: i32,
    baseline_row: i32,
) -> Vec<Vec<OutlinePoint>> {
    let to_font = |(c, r): (i32, i32)| -> OutlinePoint {
        OutlinePoint::on(
            ((c + origin_x) * UNITS_PER_PIXEL) as i16,
            ((baseline_row - r) * UNITS_PER_PIXEL) as i16,
        )
    };
    trace_pixel_loops(bitmap)
        .into_iter()
        .map(|pts| {
            let n = pts.len();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let prev = pts[(i + n - 1) % n];
                let p = pts[i];
                let next = pts[(i + 1) % n];
                let d1 = (p.0 - prev.0, p.1 - prev.1);
                let d2 = (next.0 - p.0, next.1 - p.1);
                if d1 != d2 {
                    out.push(to_font(p));
                }
            }
            out
        })
        .filter(|c| c.len() >= 3)
        .collect()
}

pub(crate) fn trace_pixel_loops(bitmap: &BitImage) -> Vec<Vec<(i32, i32)>> {
    let w = bitmap.width;
    let h = bitmap.height;
    let ink = |x: isize, y: isize| -> bool {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && bitmap.get_usize(x as usize, y as usize)
    };

    let mut edges: Vec<((i32, i32), (i32, i32))> = Vec::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            if !ink(x, y) {
                continue;
            }
            let (c, r) = (x as i32, y as i32);
            if !ink(x, y - 1) {
                edges.push(((c, r), (c + 1, r)));
            }
            if !ink(x, y + 1) {
                edges.push(((c + 1, r + 1), (c, r + 1)));
            }
            if !ink(x - 1, y) {
                edges.push(((c, r + 1), (c, r)));
            }
            if !ink(x + 1, y) {
                edges.push(((c + 1, r), (c + 1, r + 1)));
            }
        }
    }
    if edges.is_empty() {
        return Vec::new();
    }

    let mut outgoing: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(edges.len());
    for (i, (start, _)) in edges.iter().enumerate() {
        outgoing.entry(*start).or_default().push(i);
    }
    let mut used = vec![false; edges.len()];

    let mut contours = Vec::new();
    for first in 0..edges.len() {
        if used[first] {
            continue;
        }
        let origin = edges[first].0;
        let mut points: Vec<(i32, i32)> = vec![origin];
        let mut cur = first;
        loop {
            used[cur] = true;
            let (start, end) = edges[cur];
            if end == origin {
                break;
            }
            points.push(end);
            let d_in = (end.0 - start.0, end.1 - start.1);
            let candidates = outgoing.get(&end).map(Vec::as_slice).unwrap_or(&[]);
            match next_boundary_edge(&edges, candidates, &used, d_in) {
                Some(n) => cur = n,
                None => break,
            }
        }
        if points.len() >= 4 {
            contours.push(points);
        }
    }

    contours
}

fn next_boundary_edge(
    edges: &[((i32, i32), (i32, i32))],
    candidates: &[usize],
    used: &[bool],
    d_in: (i32, i32),
) -> Option<usize> {
    let mut next = None;
    for &cand in candidates {
        if used[cand] {
            continue;
        }
        let (cs, ce) = edges[cand];
        let d_out = (ce.0 - cs.0, ce.1 - cs.1);
        let cross = d_in.0 * (-d_out.1) - (-d_in.1) * d_out.0;
        if cross < 0 {
            return Some(cand);
        }
        if next.is_none() {
            next = Some(cand);
        }
    }
    next
}

pub struct GlyphFontSession {
    dicts: Mutex<Vec<GlyphDictionary>>,
    pages: AtomicUsize,
    max_prototypes: usize,
}

impl Default for GlyphFontSession {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphFontSession {
    pub fn new() -> Self {
        Self::with_prototype_cap(MAX_PROTOTYPES)
    }

    pub fn with_prototype_cap(max_prototypes: usize) -> Self {
        Self {
            dicts: Mutex::new(vec![GlyphDictionary::new()]),
            pages: AtomicUsize::new(0),
            max_prototypes: max_prototypes.max(1),
        }
    }

    pub fn process_page_pixels(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        dpi: i32,
    ) -> Result<PageGlyphRuns> {
        let page = page_bitmap(pixels, width, height).map_err(|e| anyhow!("glyph font: {e}"))?;
        let analysis = PageAnalysis::of(&page, dpi);
        let type_size = analysis.median_size();
        drop(page);

        let runs = {
            let mut dicts = self
                .dicts
                .lock()
                .map_err(|_| anyhow!("glyph font dictionary poisoned"))?;
            // Every component can add a prototype, a few a variant or compound too.
            let headroom = 2 * analysis.shape_count() + 64;
            if dicts
                .last()
                .is_none_or(|dict| dict.len() + headroom > self.max_prototypes)
            {
                dicts.push(GlyphDictionary::new());
            }
            let bank = (dicts.len() - 1) as u16;
            let mut runs = dicts
                .last_mut()
                .expect("a dictionary was just ensured")
                .process_analysis(analysis);
            runs.bank = bank;
            runs
        };
        self.pages.fetch_add(1, Ordering::Relaxed);
        if std::env::var_os("LEGE_GLYPH_DUMP").is_some() {
            eprintln!(
                "[glyphfont] page {}x{}: {} quarter turns, skew {:.2}°, type {} px, {} lines, {} glyphs",
                width,
                height,
                runs.frame.turns,
                runs.frame.skew.to_degrees(),
                type_size,
                runs.lines.len(),
                runs.glyph_count
            );
        }
        Ok(runs)
    }

    pub fn record_text(&self, runs: &mut PageGlyphRuns, words: &[TextWord]) -> Result<()> {
        let mut dicts = self
            .dicts
            .lock()
            .map_err(|_| anyhow!("glyph font dictionary poisoned"))?;
        if let Some(dict) = dicts.get_mut(usize::from(runs.bank)) {
            dict.record_text(runs, words);
        }
        Ok(())
    }

    pub fn build_embedded_fonts(&self) -> Result<Vec<EmbeddedFont>> {
        let mut dicts = self
            .dicts
            .lock()
            .map_err(|_| anyhow!("glyph font dictionary poisoned"))?;
        let dump = std::env::var_os("LEGE_GLYPH_DUMP");
        dicts.par_iter_mut().for_each(GlyphDictionary::finalize);
        let mut fonts = Vec::with_capacity(dicts.len());
        for (bank, dict) in dicts.iter_mut().enumerate() {
            if let Some(dir) = dump.as_ref() {
                let dir = std::path::Path::new(dir);
                let dir = if bank == 0 {
                    dir.to_path_buf()
                } else {
                    dir.join(format!("bank{bank}"))
                };
                dict.dump(&dir)?;
            }
            fonts.push(dict.build_embedded_font()?);
        }
        Ok(fonts)
    }

    pub fn mapped_glyphs(&self) -> usize {
        let dicts = self.dicts.lock().unwrap_or_else(|e| e.into_inner());
        dicts.iter().map(|dict| dict.mapped()).sum()
    }

    pub fn banks(&self) -> usize {
        let dicts = self.dicts.lock().unwrap_or_else(|e| e.into_inner());
        dicts.len()
    }

    pub fn stats(&self) -> (usize, usize, usize, usize) {
        let dicts = self.dicts.lock().unwrap_or_else(|e| e.into_inner());
        (
            self.pages.load(Ordering::Relaxed),
            dicts.iter().map(|dict| dict.distinct()).sum(),
            dicts.iter().map(|dict| dict.instances()).sum(),
            dicts.iter().map(|dict| dict.residual_components()).sum(),
        )
    }

    pub fn specks(&self) -> usize {
        let dicts = self.dicts.lock().unwrap_or_else(|e| e.into_inner());
        dicts.iter().map(|dict| dict.specks()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap(rows: &[&str]) -> BitImage {
        let h = rows.len();
        let w = rows[0].len();
        let mut img = BitImage::new(w as u32, h as u32).unwrap();
        for (y, row) in rows.iter().enumerate() {
            for (x, ch) in row.bytes().enumerate() {
                if ch == b'#' {
                    img.set_usize(x, y, true);
                }
            }
        }
        img
    }

    fn xy(c: &[OutlinePoint]) -> Vec<(i16, i16)> {
        c.iter().map(|p| (p.x, p.y)).collect()
    }

    fn signed_area(c: &[OutlinePoint]) -> i64 {
        let c = xy(c);
        let n = c.len();
        (0..n)
            .map(|i| {
                let (x1, y1) = c[i];
                let (x2, y2) = c[(i + 1) % n];
                x1 as i64 * y2 as i64 - x2 as i64 * y1 as i64
            })
            .sum()
    }

    fn rasterize(contours: &[Vec<OutlinePoint>], w: usize, h: usize, descent: i32) -> Vec<bool> {
        let contours: Vec<Vec<(i16, i16)>> = contours.iter().map(|c| xy(c)).collect();
        let mut out = vec![false; w * h];
        for r in 0..h {
            for c in 0..w {
                let px = (c as f64 + 0.5) * UNITS_PER_PIXEL as f64;
                let py = (h as f64 - r as f64 - 0.5 - descent as f64) * UNITS_PER_PIXEL as f64;
                out[r * w + c] = winding_number(&contours, px, py) != 0;
            }
        }
        out
    }

    fn winding_number(contours: &[Vec<(i16, i16)>], px: f64, py: f64) -> i32 {
        let mut winding = 0i32;
        for contour in contours {
            let n = contour.len();
            for i in 0..n {
                let (x1, y1) = (contour[i].0 as f64, contour[i].1 as f64);
                let (x2, y2) = (contour[(i + 1) % n].0 as f64, contour[(i + 1) % n].1 as f64);
                if (y1 <= py) == (y2 <= py) {
                    continue;
                }
                let x_at = x1 + (py - y1) / (y2 - y1) * (x2 - x1);
                let direction = if y2 > y1 { 1 } else { -1 };
                if x_at > px {
                    winding += direction;
                }
            }
        }
        winding
    }

    fn assert_round_trip(rows: &[&str], descent: i32) {
        let img = bitmap(rows);
        let contours = trace_pixel_outline(&img, descent);
        let got = rasterize(&contours, img.width, img.height, descent);
        for y in 0..img.height {
            for x in 0..img.width {
                assert_eq!(
                    got[y * img.width + x],
                    img.get_usize(x, y),
                    "pixel ({x},{y}) differs for {rows:?}"
                );
            }
        }
    }

    #[test]
    fn single_pixel_is_a_clockwise_square() {
        let contours = trace_pixel_outline(&bitmap(&["#"]), 0);
        assert_eq!(contours.len(), 1);
        let c = &contours[0];
        assert_eq!(c.len(), 4);
        assert!(signed_area(c) < 0, "outer contour must be clockwise: {c:?}");
        let u = UNITS_PER_PIXEL as i16;
        let c = xy(c);
        assert!(c.contains(&(0, 0)) && c.contains(&(u, u)));
    }

    #[test]
    fn ring_has_an_outer_and_a_counter_clockwise_hole() {
        let contours = trace_pixel_outline(&bitmap(&["###", "#.#", "###"]), 0);
        assert_eq!(contours.len(), 2);
        let mut areas: Vec<i64> = contours.iter().map(|c| signed_area(c)).collect();
        areas.sort();
        assert!(areas[0] < 0 && areas[1] > 0, "{areas:?}");
    }

    #[test]
    fn outlines_rasterize_back_to_the_bitmap() {
        assert_round_trip(&["###", "#.#", "###"], 0);
        assert_round_trip(&["#.", ".#"], 0);
        assert_round_trip(&["#..", "#..", "###"], 1);
        assert_round_trip(&[".##.", "#..#", "#..#", ".##.", "...#", "..#."], 2);
        assert_round_trip(&["#.#.#", ".#.#.", "#.#.#"], 0);
        let mut seed = 0x1234_5678u32;
        let mut rows = Vec::new();
        for _ in 0..9 {
            let mut row = String::new();
            for _ in 0..12 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                row.push(if (seed >> 16) & 1 == 1 { '#' } else { '.' });
            }
            rows.push(row);
        }
        let refs: Vec<&str> = rows.iter().map(String::as_str).collect();
        assert_round_trip(&refs, 0);
    }

    #[test]
    fn descent_shifts_the_outline_below_the_baseline() {
        let c = trace_pixel_outline(&bitmap(&["#", "#"]), 1);
        let ys: Vec<i16> = c[0].iter().map(|p| p.y).collect();
        let u = UNITS_PER_PIXEL as i16;
        assert_eq!(*ys.iter().min().unwrap(), -u);
        assert_eq!(*ys.iter().max().unwrap(), u);
    }

    fn page_with(shapes: &[(&[&str], usize, usize)], w: usize, h: usize) -> BitImage {
        let mut page = BitImage::new(w as u32, h as u32).unwrap();
        for (rows, x0, y0) in shapes {
            stamp(&mut page, rows, *x0, *y0);
        }
        page
    }

    fn stamp(page: &mut BitImage, rows: &[&str], x0: usize, y0: usize) {
        for (dy, row) in rows.iter().enumerate() {
            for (dx, ch) in row.bytes().enumerate() {
                if ch == b'#' {
                    page.set_usize(x0 + dx, y0 + dy, true);
                }
            }
        }
    }

    const GLYPH_H: &[&str] = &["#...#", "#...#", "#####", "#...#", "#...#"];
    const GLYPH_O: &[&str] = &[".###.", "#...#", "#...#", "#...#", ".###."];
    const GLYPH_P: &[&str] = &[
        "####.", "#...#", "####.", "#....", "#....", "#....", "#....",
    ];

    #[test]
    fn isolated_specks_are_dropped_and_a_full_stop_beside_its_word_stays() {
        let page = page_with(
            &[
                (&["###"; 14], 2, 2),
                (&["##", "##"], 7, 14),
                (&["###", "###", "###"], 60, 60),
                (&["##"], 6, 3),
            ],
            80,
            80,
        );
        let analysis = PageAnalysis::of(&page, 240);
        assert_eq!(analysis.specks, 2);
        assert_eq!(analysis.shape_count(), 2);
    }

    #[test]
    fn identical_shapes_share_a_prototype_and_lines_are_grouped() {
        let page = page_with(
            &[
                (GLYPH_H, 2, 2),
                (GLYPH_O, 10, 2),
                (GLYPH_H, 18, 2),
                (GLYPH_O, 2, 14),
                (GLYPH_P, 10, 14),
            ],
            40,
            30,
        );
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 3, "H, O, P");
        assert_eq!(runs.glyph_count, 5);
        assert_eq!(runs.lines.len(), 2);

        let first = &runs.lines[0];
        assert_eq!(first.baseline_y, 7);
        let ids: Vec<u32> = first.glyphs.iter().map(|g| g.glyph).collect();
        assert_eq!(ids, vec![0, 1, 0]);
        assert!(first.glyphs.iter().all(|g| g.rise_px == 0));
        assert_eq!(first.glyphs[1].x, 10);

        let second = &runs.lines[1];
        assert_eq!(second.baseline_y, 19, "median of bottoms 19 and 21");
        assert_eq!(second.glyphs[0].glyph, 1, "O reused from line one");
        assert_eq!(second.glyphs[0].rise_px, 0);
        assert_eq!(second.glyphs[1].glyph, 2);
        assert_eq!(second.glyphs[1].rise_px, 0, "P defines its own descent");

        let page2 = page_with(
            &[(GLYPH_P, 2, 0), (GLYPH_H, 10, 2), (GLYPH_H, 18, 2)],
            40,
            30,
        );
        let runs2 = dict.process_page(&page2, 300);
        assert_eq!(dict.distinct(), 3, "no new shapes");
        assert_eq!(dict.len(), 4, "the raised P is a position variant");
        assert_eq!(runs2.lines.len(), 1);
        let line = &runs2.lines[0];
        assert_eq!(line.baseline_y, 7);
        let p = line.glyphs.iter().find(|g| g.x == 2).unwrap();
        assert_eq!(p.rise_px, 0, "the variant absorbs the rise");
        assert_eq!(dict.resolve_alias(p.glyph), (2, 0, 0));
        assert_eq!(
            dict.alias_rise(p.glyph),
            2,
            "prototype descent 2, this occurrence 0"
        );
    }

    #[test]
    fn near_identical_shapes_match_and_alignment_shifts_the_placement() {
        let mut noisy: Vec<String> = GLYPH_O.iter().map(|s| s.to_string()).collect();
        noisy[2].replace_range(0..1, ".");
        let noisy_refs: Vec<&str> = noisy.iter().map(String::as_str).collect();
        let page = page_with(&[(GLYPH_O, 2, 2), (&noisy_refs, 20, 2)], 40, 12);
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 1, "one missing pixel is within tolerance");
        let xs: Vec<i32> = runs.lines[0].glyphs.iter().map(|g| g.x).collect();
        assert_eq!(xs, vec![2, 20]);
    }

    #[test]
    fn a_missing_crossbar_is_a_different_glyph() {
        const RING: &[&str] = &[
            "..#####..",
            ".#.....#.",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            ".#.....#.",
            "..#####..",
        ];
        let mut barred: Vec<String> = RING.iter().map(|s| s.to_string()).collect();
        barred[4] = "#########".into();
        barred[5] = "#########".into();
        let barred_refs: Vec<&str> = barred.iter().map(String::as_str).collect();
        let page = page_with(&[(RING, 2, 2), (&barred_refs, 20, 2)], 40, 14);
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 2, "crossbar must not be absorbed");
        assert_eq!(runs.glyph_count, 2);

        let mut ragged: Vec<String> = RING.iter().map(|s| s.to_string()).collect();
        ragged[2] = "##......#".into();
        ragged[3] = "#.......##".into();
        ragged[6] = ".#......#".into();
        let ragged_refs: Vec<&str> = ragged.iter().map(String::as_str).collect();
        let page = page_with(&[(RING, 2, 2), (&ragged_refs, 20, 2)], 40, 14);
        let mut dict = GlyphDictionary::new();
        dict.process_page(&page, 300);
        assert_eq!(dict.len(), 1, "ragged edges are the same glyph");
    }

    #[test]
    fn prototypes_are_the_majority_of_their_instances() {
        let mut noisy: Vec<String> = GLYPH_H.iter().map(|s| s.to_string()).collect();
        noisy[0] = "##..#".into();
        let noisy_refs: Vec<&str> = noisy.iter().map(String::as_str).collect();
        let page = page_with(
            &[(GLYPH_H, 2, 2), (&noisy_refs, 10, 2), (GLYPH_H, 18, 2)],
            30,
            10,
        );
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 1);
        assert_eq!(runs.glyph_count, 3);
        let (shape, (ox, oy)) = dict.prototype_shape(0);
        assert!(!shape.get_usize(ox + 1, oy), "stray pixel outvoted");
        assert!(shape.get_usize(ox, oy) && shape.get_usize(ox + 4, oy + 4));
        assert_eq!(ink_bounds(&shape), Some((ox, oy, ox + 4, oy + 4)));

        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 1);
        assert_eq!(runs.glyph_count, 3);
        let font = dict.build_embedded_font().unwrap();
        assert_eq!(font.bbox, [0, 0, 5 * UNITS_PER_PIXEL, 5 * UNITS_PER_PIXEL]);
    }

    #[test]
    fn instances_that_grow_the_shape_keep_the_frame_origin() {
        let mut wide: Vec<String> = GLYPH_O.iter().map(|s| s.to_string()).collect();
        for row in wide.iter_mut() {
            row.push(if row.ends_with('#') { '#' } else { '.' });
        }
        let wide_refs: Vec<&str> = wide.iter().map(String::as_str).collect();
        let page = page_with(
            &[(GLYPH_O, 2, 2), (&wide_refs, 10, 2), (&wide_refs, 20, 2)],
            30,
            10,
        );
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.len(), 1, "one column of growth is edge noise");
        let xs: Vec<i32> = runs.lines[0].glyphs.iter().map(|g| g.x).collect();
        assert_eq!(xs, vec![2, 10, 20]);
        let (shape, (ox, oy)) = dict.prototype_shape(0);
        assert_eq!(ink_bounds(&shape), Some((ox, oy, ox + 5, oy + 4)));
        let font = dict.build_embedded_font().unwrap();
        assert_eq!(
            font.bbox[2],
            6 * UNITS_PER_PIXEL,
            "outline covers the grown column"
        );
    }

    #[test]
    fn one_pixel_baseline_difference_keeps_its_scanned_position() {
        let page = page_with(
            &[
                (GLYPH_H, 2, 2),
                (GLYPH_H, 10, 3),
                (GLYPH_H, 18, 2),
                (GLYPH_H, 26, 2),
            ],
            40,
            12,
        );
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 300);
        assert_eq!(runs.lines.len(), 1);
        assert_eq!(dict.distinct(), 1, "the H outline remains deduplicated");
        assert_eq!(dict.len(), 2, "the lower H gets an exact position variant");
        let root = runs.lines[0]
            .glyphs
            .iter()
            .find(|g| g.x == 2)
            .unwrap()
            .glyph;
        let lower = runs.lines[0]
            .glyphs
            .iter()
            .find(|g| g.x == 10)
            .unwrap()
            .glyph;
        assert_ne!(lower, root);
        assert_eq!(dict.resolve_alias(lower), (root, 0, 0));
        assert_eq!(
            dict.alias_rise(lower),
            -1,
            "the shared outline is placed one pixel lower"
        );
        dict.record_text(&mut runs, &[word("HHHH", 2.0, 2.0, 31.0, 8.0)]);
        let entries = dict.to_unicode_entries();
        for glyph in [root, lower] {
            assert!(
                entries.iter().any(|(gid, text)| {
                    u32::from(*gid) == glyph + FIRST_SHAPE_GID && text == "H"
                }),
                "the position variant must share its root's OCR text: {entries:?}"
            );
        }
        let line = &runs.lines[0];
        assert!(
            line.glyphs.iter().all(|g| g.rise_px == 0),
            "position variants keep the line in one text run: {line:?}"
        );
    }

    #[test]
    fn compound_deduplication_requires_exact_part_offsets() {
        let mut dict = GlyphDictionary::new();
        let stem = dict.insert_prototype(bitmap(GLYPH_STEM), 1, 0);
        let dot = dict.insert_prototype(bitmap(GLYPH_DOT), 1, 0);
        let stem_at_baseline = PlacedGlyph {
            glyph: stem,
            x: 8,
            width: 2,
            rise_px: 0,
        };
        let first = dict.compound_of(
            &[
                stem_at_baseline,
                PlacedGlyph {
                    glyph: dot,
                    x: 8,
                    width: 2,
                    rise_px: -10,
                },
            ],
            20,
        );
        let second = dict.compound_of(
            &[
                stem_at_baseline,
                PlacedGlyph {
                    glyph: dot,
                    x: 8,
                    width: 2,
                    rise_px: -9,
                },
            ],
            20,
        );

        assert_ne!(
            first.glyph, second.glyph,
            "a one-pixel tittle shift is placement, not deduplicated shape"
        );
        assert_eq!(dict.distinct(), 2, "the dot and stem outlines stay shared");
    }

    #[test]
    fn a_new_glyph_takes_the_median_descent_of_its_first_page() {
        let page = page_with(
            &[
                (GLYPH_H, 2, 2),
                (GLYPH_P, 10, 0),
                (GLYPH_P, 18, 2),
                (GLYPH_P, 26, 2),
                (GLYPH_P, 34, 2),
                (GLYPH_H, 42, 2),
                (GLYPH_H, 50, 2),
                (GLYPH_H, 58, 2),
            ],
            70,
            12,
        );
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(dict.distinct(), 2);
        assert_eq!(runs.lines.len(), 1);
        let line = &runs.lines[0];
        assert_eq!(line.baseline_y, 7);
        let ps: Vec<&PlacedGlyph> = line
            .glyphs
            .iter()
            .filter(|g| (10..=34).contains(&g.x))
            .collect();
        assert!(ps.iter().all(|g| g.rise_px == 0), "{ps:?}");
        assert_eq!(
            dict.alias_rise(ps[0].glyph),
            2,
            "the odd one out is a variant two up"
        );
        assert!(
            ps[1..]
                .iter()
                .all(|g| g.glyph == ps[1].glyph && dict.protos[g.glyph as usize].alias.is_none()),
            "the majority use the prototype itself"
        );
        let font = dict.build_embedded_font().unwrap();
        assert_eq!(font.bbox[1], -2 * UNITS_PER_PIXEL, "P descends two pixels");
    }

    #[test]
    fn finalize_folds_matching_clusters_into_composites() {
        const RING: &[&str] = &[
            "..#####..",
            ".#.....#.",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            ".#.....#.",
            "..#####..",
        ];
        let mut padded: Vec<String> = RING.iter().map(|r| format!(".{r}")).collect();
        padded.insert(0, ".".repeat(10));
        let padded_refs: Vec<&str> = padded.iter().map(String::as_str).collect();
        let mut barred: Vec<String> = RING.iter().map(|s| s.to_string()).collect();
        barred[4] = "#########".into();
        barred[5] = "#########".into();
        let barred_refs: Vec<&str> = barred.iter().map(String::as_str).collect();

        let mut dict = GlyphDictionary::new();
        let heavy = dict.insert_prototype(bitmap(RING), 10, 0);
        let light = dict.insert_prototype(bitmap(&padded_refs), 3, 1);
        let other = dict.insert_prototype(bitmap(&barred_refs), 5, 0);
        dict.finalize();
        assert_eq!(dict.distinct(), 2);
        assert_eq!(
            dict.resolve_alias(light),
            (heavy, 1, 1),
            "root frame origin at (1,1)"
        );
        assert!(
            dict.protos[other as usize].alias.is_none(),
            "crossbar stays distinct"
        );
        assert!(dict.protos[heavy as usize].alias.is_none());

        let font = dict.build_embedded_font().unwrap();
        assert_eq!(font.cid_widths.as_ref().unwrap().len(), 5);
        let face = exprim::read_face_metrics(&font.data, 0).expect("font parses");
        assert_eq!(face.num_glyphs, 5);
        let mut alone = GlyphDictionary::new();
        alone.insert_prototype(bitmap(RING), 10, 0);
        let ring = alone.build_embedded_font().unwrap().bbox;
        assert_eq!(
            font.bbox,
            [
                ring[0],
                ring[1] - UNITS_PER_PIXEL,
                ring[2] + UNITS_PER_PIXEL,
                ring[3]
            ]
        );
    }

    #[test]
    fn embedded_font_has_one_glyph_per_prototype_plus_notdef() {
        let page = page_with(&[(GLYPH_H, 2, 2), (GLYPH_O, 10, 2)], 20, 10);
        let mut dict = GlyphDictionary::new();
        dict.process_page(&page, 300);
        let font = dict.build_embedded_font().unwrap();
        assert!(font.symbolic);
        assert_eq!(font.to_unicode, ToUnicode::None);
        let widths = font.cid_widths.as_ref().unwrap();
        assert_eq!(widths.len(), 4);
        assert_eq!(widths[0], 0);
        assert_eq!(widths[SPACE_GID as usize], SPACE_ADVANCE);
        assert_eq!(widths[2], 8 * UNITS_PER_PIXEL as u16);
        assert_eq!(widths[3], 8 * UNITS_PER_PIXEL as u16);
        let face = exprim::read_face_metrics(&font.data, 0).expect("font parses");
        assert_eq!(face.num_glyphs, 4);
        assert_eq!(face.units_per_em, UNITS_PER_EM);
        assert_eq!(font.bbox[3], 5 * UNITS_PER_PIXEL);
    }

    const GLYPH_BAR: &[&str] = &["##"; 20];
    const GLYPH_STEM: &[&str] = &["##"; 8];
    const GLYPH_DOT: &[&str] = &["##", "##"];
    const GLYPH_BLOCK: &[&str] = &["######"; 10];

    fn word_page() -> BitImage {
        page_with(
            &[
                (GLYPH_BAR, 2, 0),
                (GLYPH_BAR, 5, 0),
                (GLYPH_STEM, 8, 12),
                (GLYPH_DOT, 8, 8),
                (GLYPH_DOT, 14, 18),
            ],
            24,
            24,
        )
    }

    fn word(text: &str, x0: f32, y0: f32, x1: f32, y1: f32) -> TextWord {
        TextWord {
            text: text.to_string(),
            x0,
            y0,
            x1,
            y1,
        }
    }

    fn glyph_at(runs: &PageGlyphRuns, x: i32) -> Vec<u32> {
        let mut ids: Vec<u32> = runs
            .lines
            .iter()
            .flat_map(|l| l.glyphs.iter())
            .filter(|g| g.x == x)
            .map(|g| g.glyph)
            .collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn stacked_pieces_become_one_compound_glyph() {
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&word_page(), 72);
        let i = glyph_at(&runs, 8);
        assert_eq!(i.len(), 1, "stem and tittle placed as one glyph: {i:?}");
        let compound = &dict.protos[i[0] as usize];
        assert_eq!(compound.parts.len(), 2);
        assert_eq!((compound.frame_w, compound.frame_h), (2, 12));
        assert_eq!(compound.descent, Some(0));
        assert_eq!(dict.distinct(), 3, "bar, dot and stem own outlines");
        assert_eq!(dict.len(), 4);
        assert!(runs.lines[0].glyphs.iter().all(|g| g.rise_px == 0));
        dict.process_page(&word_page(), 72);
        assert_eq!(dict.len(), 4);
        let font = dict.build_embedded_font().unwrap();
        let face = exprim::read_face_metrics(&font.data, 0).unwrap();
        assert_eq!(face.num_glyphs, 6);
    }

    #[test]
    fn a_shape_far_off_its_baseline_position_is_a_separate_glyph() {
        let page = page_with(
            &[
                (GLYPH_BAR, 2, 0),
                (GLYPH_BAR, 5, 0),
                (GLYPH_BAR, 8, 0),
                (GLYPH_DOT, 14, 8),
                (GLYPH_DOT, 20, 18),
            ],
            24,
            24,
        );
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 72);
        let dots: Vec<u32> = [14, 20].iter().flat_map(|&x| glyph_at(&runs, x)).collect();
        assert_eq!(dots.len(), 2);
        assert_ne!(dots[0], dots[1], "the two dots get different glyph ids");
        let (a, b) = (
            &dict.protos[dots[0] as usize],
            &dict.protos[dots[1] as usize],
        );
        assert!(a.alias.is_some() != b.alias.is_some());
        assert_eq!((a.descent.unwrap() - b.descent.unwrap()).abs(), 10);
        assert!(
            runs.lines
                .iter()
                .flat_map(|l| l.glyphs.iter())
                .all(|g| g.rise_px == 0),
            "variants absorb the rise"
        );
        let variant = if a.alias.is_some() { dots[0] } else { dots[1] };
        assert_eq!(dict.alias_rise(variant).abs(), 10);
        assert_eq!(dict.distinct(), 2, "bar and dot own outlines");
        let font = dict.build_embedded_font().unwrap();
        let face = exprim::read_face_metrics(&font.data, 0).unwrap();
        assert_eq!(face.num_glyphs, 5);
    }

    #[test]
    fn recognized_words_vote_text_onto_glyphs() {
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&word_page(), 72);
        dict.record_text(
            &mut runs,
            &[
                word("lli", 2.0, 0.0, 10.0, 20.0),
                word(".", 14.0, 18.0, 16.0, 20.0),
            ],
        );
        let entries = dict.to_unicode_entries();
        let text_of = |x: i32, frame_h: usize| -> String {
            let g = glyph_at(&runs, x)
                .into_iter()
                .find(|&g| dict.protos[g as usize].frame_h == frame_h)
                .unwrap();
            entries
                .iter()
                .find(|(gid, _)| *gid == g as u16 + FIRST_SHAPE_GID as u16)
                .map(|(_, t)| t.clone())
                .unwrap_or_else(|| panic!("glyph at x = {x} unmapped: {entries:?}"))
        };
        assert_eq!(text_of(2, 20), "l");
        assert_eq!(text_of(8, 12), "i", "the compound carries the i");
        assert_eq!(text_of(14, 2), ".");
        let font = dict.build_embedded_font().unwrap();
        assert!(matches!(font.to_unicode, ToUnicode::Custom(_)));
        assert_eq!(dict.mapped(), 4, "bar, compound, dot and the space");
        assert_eq!(entries[0], (SPACE_GID, " ".to_string()));
    }

    #[test]
    fn a_touching_pair_votes_for_both_letters() {
        let page = page_with(&[(GLYPH_BLOCK, 2, 2)], 12, 14);
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 72);
        dict.record_text(&mut runs, &[word("fi", 2.0, 2.0, 8.0, 12.0)]);
        assert_eq!(
            dict.to_unicode_entries(),
            vec![(SPACE_GID, " ".to_string()), (2, "fi".to_string())]
        );
    }

    #[test]
    fn a_broken_letter_votes_for_it_once() {
        let page = page_with(&[(GLYPH_BLOCK, 2, 2), (GLYPH_DOT, 10, 10)], 16, 14);
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 72);
        dict.record_text(&mut runs, &[word("m", 2.0, 2.0, 12.0, 12.0)]);
        let entries = dict.to_unicode_entries();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[1], (2, "m".to_string()));
        assert_eq!(entries[2], (3, String::new()));
    }

    #[test]
    fn text_identities_keep_each_occurrence_at_its_own_baseline_offset() {
        let page = page_with(&[(GLYPH_BLOCK, 2, 2), (GLYPH_BLOCK, 12, 5)], 24, 20);
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 72);
        assert_eq!(runs.lines.len(), 1);
        let bottom_of = |dict: &GlyphDictionary, runs: &PageGlyphRuns, x: i32| -> i32 {
            let line = &runs.lines[0];
            let g = line.glyphs.iter().find(|g| g.x == x).unwrap();
            line.baseline_y + dict.protos[g.glyph as usize].descent.unwrap_or(0) + g.rise_px
        };
        assert_eq!(bottom_of(&dict, &runs, 2), 12);
        assert_eq!(bottom_of(&dict, &runs, 12), 15);
        let before: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_ne!(
            before[0], before[1],
            "the lower occurrence is a position variant"
        );

        dict.record_text(
            &mut runs,
            &[
                word("a", 2.0, 2.0, 8.0, 12.0),
                word("a", 12.0, 5.0, 18.0, 15.0),
            ],
        );
        let after: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_eq!(before, after);

        dict.record_text(
            &mut runs,
            &[
                word("a", 2.0, 2.0, 8.0, 12.0),
                word("b", 12.0, 5.0, 18.0, 15.0),
            ],
        );
        let g2 = runs.lines[0].glyphs[1].glyph;
        assert_ne!(g2, before[1]);
        assert!(dict.protos[g2 as usize].text_variant);
        assert_eq!(bottom_of(&dict, &runs, 2), 12);
        assert_eq!(bottom_of(&dict, &runs, 12), 15);
        assert_eq!(dict.alias_rise(g2), dict.alias_rise(before[1]));
        let entries = dict.to_unicode_entries();
        let text_of = |g: u32| {
            entries
                .iter()
                .find(|(gid, _)| *gid == g as u16 + FIRST_SHAPE_GID as u16)
                .map(|(_, t)| t.clone())
        };
        assert_eq!(text_of(before[0]).as_deref(), Some("a"));
        assert_eq!(text_of(g2).as_deref(), Some("b"));
    }

    #[test]
    fn word_characters_fold_marks_and_drop_spaces() {
        assert_eq!(word_characters("e\u{301}a b"), vec!["e\u{301}", "a", "b"]);
        assert!(word_characters(" ").is_empty());
    }

    fn heavier(rows: &[&str]) -> Vec<String> {
        rows.iter()
            .map(|row| {
                let b = row.as_bytes();
                (0..b.len() + 1)
                    .map(|x| {
                        let ink = (x < b.len() && b[x] == b'#') || (x > 0 && b[x - 1] == b'#');
                        if ink { '#' } else { '.' }
                    })
                    .collect()
            })
            .collect()
    }

    const BIG_O: [&str; 24] = [
        "........########........",
        "......############......",
        "....################....",
        "...######......######...",
        "..#####..........#####..",
        "..####............####..",
        ".####..............####.",
        ".###................###.",
        ".###................###.",
        "###..................###",
        "###..................###",
        "###..................###",
        "###..................###",
        "###..................###",
        "###..................###",
        ".###................###.",
        ".###................###.",
        ".####..............####.",
        "..####............####..",
        "..#####..........#####..",
        "...######......######...",
        "....################....",
        "......############......",
        "........########........",
    ];

    fn glyph_c() -> Vec<String> {
        BIG_O
            .iter()
            .enumerate()
            .map(|(y, row)| {
                if (7..17).contains(&y) {
                    format!("{}....", &row[..20])
                } else {
                    row.to_string()
                }
            })
            .collect()
    }

    fn strs(rows: &[String]) -> Vec<&str> {
        rows.iter().map(String::as_str).collect()
    }

    #[test]
    fn counters_are_counted_not_guessed() {
        assert_eq!(holes(&bitmap(&BIG_O)), 1);
        assert_eq!(holes(&bitmap(&strs(&glyph_c()))), 0);
        let mut two = BIG_O.iter().map(|r| r.to_string()).collect::<Vec<_>>();
        two.extend(BIG_O.iter().map(|r| r.to_string()));
        assert_eq!(holes(&bitmap(&strs(&two))), 2);
        assert_eq!(holes(&bitmap(&["####", "####"])), 0);
    }

    #[test]
    fn a_tolerant_fold_never_opens_or_closes_a_counter() {
        let ring: Vec<String> = (0..12)
            .map(|y| {
                (0..12)
                    .map(|x| {
                        let edge = x < 3 || y < 3 || x > 8 || y > 8;
                        if edge { '#' } else { '.' }
                    })
                    .collect()
            })
            .collect();
        let mut open = ring.clone();
        for row in open.iter_mut().take(7).skip(5) {
            row.replace_range(9..12, "...");
        }
        assert!(has_stroke_interior(&bitmap(&strs(&ring))));
        assert_eq!(holes(&bitmap(&strs(&ring))), 1);
        assert_eq!(holes(&bitmap(&strs(&open))), 0);
        let diff = bitrows::diff(
            &bitmap(&strs(&open)),
            &bitmap(&strs(&ring)),
            0,
            0,
            u32::MAX,
            Some(u32::MAX),
        )
        .unwrap();
        let ink = bitmap(&strs(&ring)).count_ones() as u32;
        assert!(
            Gate::Tolerant.accept(diff, ink).is_some(),
            "the gate itself forgives the opening"
        );

        let mut dict = GlyphDictionary::new();
        let closed = dict.insert_prototype(bitmap(&strs(&ring)), 20, 0);
        let broken = dict.insert_prototype(bitmap(&strs(&open)), 20, 0);
        dict.finalize();
        assert_ne!(
            dict.resolve_alias(broken).0,
            closed,
            "the counters keep them apart"
        );
    }

    #[test]
    fn a_heavier_impression_folds_into_its_type_but_a_c_stays_off_the_o() {
        let mut dict = GlyphDictionary::new();
        let o = dict.insert_prototype(bitmap(&BIG_O), 20, 0);
        let heavy = heavier(&BIG_O);
        let bold = dict.insert_prototype(bitmap(&strs(&heavy)), 1, 0);
        let c = glyph_c();
        let c_idx = dict.insert_prototype(bitmap(&strs(&c)), 1, 0);
        dict.finalize();
        assert_eq!(
            dict.resolve_alias(bold).0,
            o,
            "heavier impression folds into its type"
        );
        assert_eq!(dict.resolve_alias(c_idx).0, c_idx, "a c is not an o");
        assert_eq!(dict.distinct(), 2);
    }

    #[test]
    fn one_pixel_strokes_never_match_tolerantly() {
        let ring: Vec<String> = (0..10)
            .map(|y| {
                (0..10)
                    .map(|x| {
                        let edge = x < 2 || y < 2 || x > 7 || y > 7;
                        if edge { '#' } else { '.' }
                    })
                    .collect()
            })
            .collect();
        let mut open = ring.clone();
        for row in open.iter_mut().take(6).skip(3) {
            row.replace_range(8..10, "..");
        }
        assert!(!has_stroke_interior(&bitmap(&strs(&ring))));
        let diff = bitrows::diff(
            &bitmap(&strs(&open)),
            &bitmap(&strs(&ring)),
            0,
            0,
            u32::MAX,
            Some(u32::MAX),
        )
        .unwrap();
        assert!(Gate::Strict.accept(diff, 64).is_none());
        assert!(Gate::Tolerant.accept(diff, 64).is_some());
        let mut dict = GlyphDictionary::new();
        let o = dict.insert_prototype(bitmap(&strs(&ring)), 20, 0);
        let c = dict.insert_prototype(bitmap(&strs(&open)), 1, 0);
        dict.finalize();
        assert_ne!(dict.resolve_alias(c).0, o);
        assert!(has_stroke_interior(&bitmap(&BIG_O)));
    }

    #[test]
    fn session_accepts_image_convention_pixels() {
        let session = GlyphFontSession::new();
        let (w, h) = (12usize, 8usize);
        let mut pixels = vec![255u8; w * h];
        for (dy, row) in GLYPH_H.iter().enumerate() {
            for (dx, ch) in row.bytes().enumerate() {
                if ch == b'#' {
                    pixels[(dy + 1) * w + dx + 1] = 0;
                }
            }
        }
        let runs = session.process_page_pixels(&pixels, w, h, 300).unwrap();
        assert_eq!(runs.glyph_count, 1);
        assert_eq!(runs.bank, 0);
        assert_eq!(session.stats(), (1, 1, 1, 0));
        session.build_embedded_fonts().unwrap();
    }

    #[test]
    fn a_full_dictionary_sends_the_next_page_to_the_next_font() {
        let session = GlyphFontSession::with_prototype_cap(2 + 64);
        let (w, h) = (12usize, 8usize);
        let mut pixels = vec![255u8; w * h];
        for (dy, row) in GLYPH_H.iter().enumerate() {
            for (dx, ch) in row.bytes().enumerate() {
                if ch == b'#' {
                    pixels[(dy + 1) * w + dx + 1] = 0;
                }
            }
        }
        let first = session.process_page_pixels(&pixels, w, h, 300).unwrap();
        let second = session.process_page_pixels(&pixels, w, h, 300).unwrap();
        assert_eq!(first.bank, 0);
        assert_eq!(second.bank, 1);
        assert_eq!(session.banks(), 2);
        let fonts = session.build_embedded_fonts().unwrap();
        assert_eq!(fonts.len(), 2);
    }

    fn glyf_contour_counts(font: &[u8]) -> Vec<i16> {
        let u16at = |p: usize| u16::from_be_bytes(font[p..p + 2].try_into().unwrap());
        let u32at = |p: usize| u32::from_be_bytes(font[p..p + 4].try_into().unwrap()) as usize;
        let table = |tag: &[u8]| {
            (0..u16at(4) as usize)
                .map(|i| 12 + i * 16)
                .find(|&p| &font[p..p + 4] == tag)
                .map(|p| (u32at(p + 8), u32at(p + 12)))
                .unwrap_or_else(|| panic!("table {:?} missing", std::str::from_utf8(tag)))
        };
        let (loca, loca_len) = table(b"loca");
        let (glyf, _) = table(b"glyf");
        let n = loca_len / 4 - 1;
        (0..n)
            .filter(|i| u32at(loca + i * 4) != u32at(loca + (i + 1) * 4))
            .map(|i| u16at(glyf + u32at(loca + i * 4)) as i16)
            .collect()
    }

    #[test]
    fn a_page_rule_too_wide_for_a_glyph_is_kept_as_residual() {
        let (w, h) = (2200usize, 80usize);
        let mut page = BitImage::new(w as u32, h as u32).unwrap();
        for y in 30..33 {
            for x in 20..2180 {
                page.set_usize(x, y, true);
            }
        }
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 72);
        assert_eq!(runs.glyph_count, 0, "the rule is no glyph");
        assert_eq!(dict.residual_components(), 1);
        let residual = runs.residual.as_ref().expect("the rule must be preserved");
        assert_eq!(residual.len(), w * h);
        assert_eq!(
            residual.iter().filter(|&&v| v == 0).count(),
            2160 * 3,
            "every pixel of the rule is in the residual"
        );
        assert_eq!(residual[31 * w + 100], 0);
        assert_eq!(residual[10 * w + 100], 255, "and nothing else is");
    }

    #[test]
    fn a_dense_grid_is_kept_as_residual_not_a_malformed_glyph() {
        let mut page = BitImage::new(400, 400).unwrap();
        for y in 10..390 {
            for x in 10..390 {
                if x % 2 == 0 || y % 2 == 0 {
                    page.set_usize(x, y, true);
                }
            }
        }
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 72);
        assert_eq!(runs.glyph_count, 0, "the grid is no glyph");
        assert_eq!(dict.residual_components(), 1);
        assert!(runs.residual.is_some(), "the grid must be preserved");
        let text = page_with(&[(GLYPH_H, 2, 2), (GLYPH_O, 10, 2)], 24, 12);
        assert!(dict.process_page(&text, 300).glyph_count > 0);
        dict.finalize();
        let font = dict.build_embedded_font().unwrap();
        for (i, n) in glyf_contour_counts(&font.data).into_iter().enumerate() {
            assert!(
                n >= -1,
                "glyph {i} has numberOfContours {n}: a narrowed count"
            );
        }
        exprim::read_face_metrics(&font.data, 0).expect("font parses");
    }

    #[test]
    fn one_shape_recognized_as_two_characters_gets_two_cids() {
        let page = page_with(&[(GLYPH_O, 2, 2), (GLYPH_O, 12, 2)], 24, 12);
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 300);
        assert_eq!(dict.distinct(), 1, "one ring outline");
        let before: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_eq!(before[0], before[1], "both rings match one prototype");

        dict.record_text(
            &mut runs,
            &[
                word("O", 2.0, 2.0, 7.0, 7.0),
                word("0", 12.0, 2.0, 17.0, 7.0),
            ],
        );

        let after: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_ne!(after[0], after[1], "the two identities need two CIDs");
        assert_eq!(dict.distinct(), 1, "and still share one outline");
        let entries = dict.to_unicode_entries();
        let text_of = |glyph: u32| -> String {
            entries
                .iter()
                .find(|(gid, _)| u32::from(*gid) == glyph + FIRST_SHAPE_GID)
                .map(|(_, t)| t.clone())
                .unwrap_or_default()
        };
        assert_eq!(text_of(after[0]), "O");
        assert_eq!(text_of(after[1]), "0");
        dict.finalize();
        let font = dict.build_embedded_font().unwrap();
        exprim::read_face_metrics(&font.data, 0).expect("font parses");
    }

    fn rings(count: usize) -> (GlyphDictionary, PageGlyphRuns) {
        let shapes: Vec<(&[&str], usize, usize)> =
            (0..count).map(|k| (GLYPH_O, 2 + 10 * k, 2)).collect();
        let page = page_with(&shapes, 10 * count + 4, 12);
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        (dict, runs)
    }

    fn text_of_glyph(dict: &GlyphDictionary, glyph: u32) -> String {
        dict.to_unicode_entries()
            .into_iter()
            .find(|(gid, _)| u32::from(*gid) == glyph + FIRST_SHAPE_GID)
            .map(|(_, t)| t)
            .unwrap_or_default()
    }

    #[test]
    fn a_loose_misreading_neither_names_a_shape_nor_splits_it() {
        let (mut dict, mut runs) = rings(3);
        dict.record_text(
            &mut runs,
            &[
                word("xu", 2.0, 2.0, 7.0, 7.0),
                word("o", 12.0, 2.0, 17.0, 7.0),
                word("o", 22.0, 2.0, 27.0, 7.0),
            ],
        );
        let ids: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_eq!(ids.len(), 3);
        assert!(ids.iter().all(|&g| g == ids[0]), "no text variant: {ids:?}");
        assert_eq!(dict.len(), 1);
        assert_eq!(text_of_glyph(&dict, ids[0]), "o");
    }

    #[test]
    fn an_exact_vote_counts_as_four_loose_ones() {
        let decide = |rings_count: usize| -> String {
            let (mut dict, mut runs) = rings(rings_count);
            let mut words = vec![word("o", 2.0, 2.0, 7.0, 7.0)];
            for k in 1..rings_count {
                let x = 2.0 + 10.0 * k as f32;
                words.push(word("xu", x, 2.0, x + 5.0, 7.0));
            }
            dict.record_text(&mut runs, &words);
            text_of_glyph(&dict, runs.lines[0].glyphs[0].glyph)
        };
        assert_eq!(decide(4), "o", "one exact against three loose");
        assert_eq!(decide(6), "xu", "one exact against five loose");
    }

    #[test]
    fn loose_empty_readings_never_outweigh_a_reading() {
        let (mut dict, runs) = rings(1);
        let glyph = runs.lines[0].glyphs[0].glyph;
        dict.text_votes.insert(
            glyph,
            HashMap::from([
                (String::new(), 100 * LOOSE_ALIGNMENT_WEIGHT),
                ("o".to_string(), LOOSE_ALIGNMENT_WEIGHT),
            ]),
        );
        assert_eq!(text_of_glyph(&dict, glyph), "o");
        dict.text_votes.insert(
            glyph,
            HashMap::from([(String::new(), 3 * LOOSE_ALIGNMENT_WEIGHT)]),
        );
        let entries = dict.to_unicode_entries();
        assert!(entries.contains(&((glyph + FIRST_SHAPE_GID) as u16, String::new())));
        dict.text_votes.insert(
            glyph,
            HashMap::from([
                (String::new(), 2 * EXACT_ALIGNMENT_WEIGHT),
                ("o".to_string(), 7 * LOOSE_ALIGNMENT_WEIGHT),
            ]),
        );
        assert_eq!(text_of_glyph(&dict, glyph), "");
    }

    #[test]
    fn a_kerned_comma_is_not_stacked_onto_its_neighbour() {
        const OVERHANG: &[&str] = &[
            "####", "#...", "#...", "#...", "#...", "#...", "#...", "#...", "#...", "#...", "#...",
            "#...", "#...", "#...", "#...", "#...", "#...", "#...", "#...", "#...",
        ];
        const COMMA: &[&str] = &["##", "##", "##"];
        let page = page_with(&[(OVERHANG, 2, 2), (COMMA, 4, 19)], 12, 24);
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 72);
        let placed: Vec<&PlacedGlyph> = runs.lines.iter().flat_map(|l| l.glyphs.iter()).collect();
        assert_eq!(placed.len(), 2, "two glyphs: {placed:?}");
        assert!(
            dict.protos.iter().all(|p| p.parts.is_empty()),
            "no compound was made"
        );
    }

    #[test]
    fn ligatures_regroup_a_word_to_its_cell_count() {
        let tokens = |word: &str, cells: usize| -> Option<Vec<String>> {
            let chars: Vec<String> = word.chars().map(String::from).collect();
            ligature_tokens(&chars, cells)
        };
        assert_eq!(tokens("first", 4).unwrap(), ["fi", "r", "s", "t"]);
        assert_eq!(tokens("office", 4).unwrap(), ["o", "ffi", "c", "e"]);
        assert_eq!(tokens("office", 5).unwrap(), ["o", "ff", "i", "c", "e"]);
        assert_eq!(tokens("fleet", 4).unwrap(), ["fl", "e", "e", "t"]);
        assert_eq!(tokens("there", 4), None);
        assert_eq!(tokens("first", 2), None);
    }

    #[test]
    fn a_ligature_reads_as_its_letters_and_splits_off_no_variant() {
        let page = page_with(&[(GLYPH_O, 2, 2), (GLYPH_H, 12, 2)], 24, 12);
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 300);
        dict.record_text(&mut runs, &[word("fir", 2.0, 2.0, 17.0, 7.0)]);
        let ids: Vec<u32> = runs.lines[0].glyphs.iter().map(|g| g.glyph).collect();
        assert_eq!(text_of_glyph(&dict, ids[0]), "fi");
        assert_eq!(text_of_glyph(&dict, ids[1]), "r");
        assert_eq!(runs.word_starts, vec![0]);
    }

    #[test]
    fn a_word_one_cell_short_is_shared_out_by_letter_width() {
        let chars: Vec<String> = "Iron".chars().map(String::from).collect();
        let learned = |c: &str| match c {
            "I" => Some(9.0),
            "r" => Some(11.0),
            "o" => Some(18.0),
            "n" => Some(19.0),
            _ => None,
        };
        assert_eq!(
            share_by_width(&[20, 18, 19], &chars, learned).unwrap(),
            ["Ir", "o", "n"]
        );
        assert_eq!(
            share_by_width(&[9, 29, 19], &chars, learned).unwrap(),
            ["I", "ro", "n"]
        );
        assert_eq!(
            share_by_width(&[40, 36, 38], &chars, learned).unwrap(),
            ["Ir", "o", "n"]
        );
        assert_eq!(share_by_width(&[20, 18, 19], &chars, |_| None), None);
        assert_eq!(share_by_width(&[57], &chars, learned), None);
    }

    #[test]
    fn stacking_needs_pieces_one_above_the_other() {
        assert!(stacked(8, 10, 12, 20));
        assert!(stacked(0, 3, 2, 20));
        assert!(!stacked(17, 20, 0, 20));
    }

    #[test]
    fn tittles_ascenders_and_commas_stay_on_one_line_and_preserve_periods() {
        let asc: Vec<&str> = vec!["####"; 34];
        let xh: Vec<&str> = vec!["######"; 21];
        let stem: Vec<&str> = vec!["####"; 21];
        let dot6: Vec<&str> = vec!["####"; 6];
        let comma: Vec<&str> = vec!["####"; 10];
        let page = page_with(
            &[
                (&asc, 4, 6),
                (&xh, 12, 19),
                (&stem, 22, 19),
                (&dot6, 22, 8),
                (&comma, 30, 35),
                (&xh, 44, 19),
                (&dot6, 54, 34),
            ],
            70,
            56,
        );
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 72);
        assert_eq!(runs.lines.len(), 1, "all glyphs belong to one text line");
        assert_eq!(runs.lines[0].baseline_y, 40);
        assert_eq!(runs.lines[0].glyphs.len(), 6, "tittle merged with stem");

        dict.record_text(
            &mut runs,
            &[
                word("loi,", 3.0, 10.0, 33.0, 32.0),
                word("o.", 43.0, 10.0, 56.0, 32.0),
            ],
        );
        let comma_glyph = glyph_at(&runs, 30)[0];
        let period_glyph = glyph_at(&runs, 54)[0];
        assert_eq!(text_of_glyph(&dict, comma_glyph), ",");
        assert_eq!(text_of_glyph(&dict, period_glyph), ".");
    }

    #[test]
    fn clipped_word_box_does_not_vote_two_letters_onto_one_cell() {
        let learned = |c: &str| match c {
            "t" => Some(11.0),
            "h" => Some(21.0),
            "e" => Some(18.0),
            _ => None,
        };
        let chars: Vec<String> = ["t", "h", "e"].into_iter().map(String::from).collect();
        assert_eq!(
            share_by_width(&[11, 21], &chars, learned),
            None,
            "two normal-width cells missing `e` must not absorb `he`"
        );
        let two_chars: Vec<String> = ["h", "e"].into_iter().map(String::from).collect();
        assert_eq!(
            share_by_width(&[21], &two_chars, learned),
            None,
            "one normal-width `h` cell must not absorb `he`"
        );
    }

    #[test]
    fn speck_sized_glyph_cannot_map_to_an_alphanumeric_letter() {
        let tall: Vec<&str> = vec!["######"; 22];
        let speck: Vec<&str> = vec!["##"; 3];
        let dot: Vec<&str> = vec!["###"; 4];
        let page = page_with(
            &[
                (&tall, 2, 4),
                (&tall, 12, 4),
                (&speck, 24, 23),
                (&dot, 32, 22),
            ],
            44,
            32,
        );
        let mut dict = GlyphDictionary::new();
        let mut runs = dict.process_page(&page, 72);
        dict.record_text(
            &mut runs,
            &[
                word("aa", 2.0, 4.0, 19.0, 26.0),
                word("l", 23.0, 18.0, 27.0, 26.0),
                word(".", 31.0, 18.0, 36.0, 26.0),
            ],
        );
        let speck_glyph = glyph_at(&runs, 24)[0];
        let dot_glyph = glyph_at(&runs, 32)[0];
        assert_eq!(
            text_of_glyph(&dict, speck_glyph),
            "",
            "3-px speck must not emit alphanumeric `l`"
        );
        assert_eq!(
            text_of_glyph(&dict, dot_glyph),
            ".",
            "small punctuation still maps to `.`"
        );
    }

    #[test]
    fn small_bold_u_and_n_and_1_and_i_stay_distinct_under_finalize() {
        const BOLD_U: &[&str] = &[
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "####....####",
            "############",
            ".##########.",
            "..########..",
        ];
        let bold_n: Vec<&str> = BOLD_U.iter().copied().rev().collect();
        assert!(has_stroke_interior(&bitmap(BOLD_U)));
        assert!(has_stroke_interior(&bitmap(&bold_n)));

        const BOLD_1: &[&str] = &[
            "....###...",
            "...####...",
            ".######...",
            "###.###...",
            "#...###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            "....###...",
            ".########.",
            ".########.",
        ];
        const BOLD_I: &[&str] = &[
            ".########.",
            ".########.",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            ".########.",
            ".########.",
        ];
        assert!(has_stroke_interior(&bitmap(BOLD_1)));
        assert!(has_stroke_interior(&bitmap(BOLD_I)));

        let mut dict = GlyphDictionary::new();
        let n_idx = dict.insert_prototype(bitmap(&bold_n), 40, 0);
        let u_idx = dict.insert_prototype(bitmap(BOLD_U), 5, 0);
        let i_idx = dict.insert_prototype(bitmap(BOLD_I), 30, 0);
        let one_idx = dict.insert_prototype(bitmap(BOLD_1), 4, 0);
        dict.finalize();

        assert_ne!(
            dict.resolve_alias(u_idx).0,
            n_idx,
            "bold `u` must not fold into `n`"
        );
        assert_ne!(
            dict.resolve_alias(one_idx).0,
            i_idx,
            "bold `1` must not fold into `I`"
        );
        assert_eq!(dict.distinct(), 4);
    }

    #[test]
    fn oversized_illustration_goes_to_residual() {
        let (w, h) = (640usize, 640usize);
        let mut page = BitImage::new(w as u32, h as u32).unwrap();
        for i in 20..620 {
            page.set_usize(i, 20, true);
            page.set_usize(i, 21, true);
            page.set_usize(i, 618, true);
            page.set_usize(i, 619, true);
            page.set_usize(20, i, true);
            page.set_usize(21, i, true);
            page.set_usize(618, i, true);
            page.set_usize(619, i, true);
        }
        let mut dict = GlyphDictionary::new();
        let runs = dict.process_page(&page, 300);
        assert_eq!(runs.glyph_count, 0);
        assert_eq!(dict.residual_components(), 1);
        assert!(runs.residual.is_some());
    }
}
