//! Source rectangles and the [`SourceMap`] survive to composition so a text/hOCR layer can be
//! re-projected onto the reflowed output.

use crate::types::ContentCategory;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
// Integer pixels, origin top-left; empty when w == 0 or h == 0.
pub struct PxRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl PxRect {
    #[inline]
    pub const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    // Half-open: x2 and y2 are exclusive.
    pub fn from_xyxy(x1: u32, y1: u32, x2: u32, y2: u32) -> Self {
        Self {
            x: x1.min(x2),
            y: y1.min(y2),
            w: x2.saturating_sub(x1),
            h: y2.saturating_sub(y1),
        }
    }

    pub fn from_f32_bbox(bbox: [f32; 4], width: u32, height: u32) -> Self {
        let clamp_x = |v: f32| v.max(0.0).min(width as f32).round() as u32;
        let clamp_y = |v: f32| v.max(0.0).min(height as f32).round() as u32;
        let x1 = clamp_x(bbox[0]);
        let y1 = clamp_y(bbox[1]);
        let x2 = clamp_x(bbox[2]);
        let y2 = clamp_y(bbox[3]);
        Self::from_xyxy(x1, y1, x2, y2)
    }

    #[inline]
    pub const fn right(&self) -> u32 {
        self.x + self.w
    }

    #[inline]
    pub const fn bottom(&self) -> u32 {
        self.y + self.h
    }

    #[inline]
    pub const fn area(&self) -> u64 {
        self.w as u64 * self.h as u64
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    #[inline]
    pub fn center_x(&self) -> u32 {
        self.x + self.w / 2
    }

    #[inline]
    pub fn center_y(&self) -> u32 {
        self.y + self.h / 2
    }

    pub fn intersects(&self, other: &PxRect) -> bool {
        self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }

    pub fn contains_point(&self, px: u32, py: u32) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    pub fn intersection(&self, other: &PxRect) -> Option<PxRect> {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = self.right().min(other.right());
        let y2 = self.bottom().min(other.bottom());
        if x1 < x2 && y1 < y2 {
            Some(PxRect::from_xyxy(x1, y1, x2, y2))
        } else {
            None
        }
    }

    pub fn union(&self, other: &PxRect) -> PxRect {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = self.right().max(other.right());
        let y2 = self.bottom().max(other.bottom());
        PxRect::from_xyxy(x1, y1, x2, y2)
    }

    pub fn overlap_fraction(&self, other: &PxRect) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        match self.intersection(other) {
            Some(i) => i.area() as f32 / self.area() as f32,
            None => 0.0,
        }
    }
}

#[derive(Clone)]
pub struct SourcePageImage {
    pub page_index: usize,
    pub gray: image::GrayImage,
    pub rgb: Option<image::RgbImage>,
    pub render_dpi: f32,
    // Original PDF page size in points.
    pub page_pts: (f32, f32),
}

impl SourcePageImage {
    pub fn dimensions(&self) -> (u32, u32) {
        self.gray.dimensions()
    }

    pub fn width(&self) -> u32 {
        self.gray.width()
    }

    pub fn height(&self) -> u32 {
        self.gray.height()
    }

    pub fn page_rect(&self) -> PxRect {
        let (w, h) = self.dimensions();
        PxRect::new(0, 0, w, h)
    }

    pub fn px_per_pt(&self) -> (f32, f32) {
        let (w, h) = self.dimensions();
        let (pw, ph) = self.page_pts;
        let sx = if pw > 0.0 { w as f32 / pw } else { 1.0 };
        let sy = if ph > 0.0 { h as f32 / ph } else { 1.0 };
        (sx, sy)
    }
}

#[derive(Clone, Default)]
pub struct SourcePageSet {
    pages: std::collections::BTreeMap<usize, std::sync::Arc<SourcePageImage>>,
}

impl SourcePageSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, page: std::sync::Arc<SourcePageImage>) {
        self.pages.insert(page.page_index, page);
    }

    pub fn get(&self, index: usize) -> Option<&SourcePageImage> {
        self.pages.get(&index).map(|page| page.as_ref())
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &SourcePageImage> {
        self.pages.values().map(|page| page.as_ref())
    }
}

impl FromIterator<SourcePageImage> for SourcePageSet {
    fn from_iter<T: IntoIterator<Item = SourcePageImage>>(iter: T) -> Self {
        let mut set = Self::new();
        for page in iter {
            set.insert(std::sync::Arc::new(page));
        }
        set
    }
}

impl From<Vec<SourcePageImage>> for SourcePageSet {
    fn from(pages: Vec<SourcePageImage>) -> Self {
        pages.into_iter().collect()
    }
}

#[derive(Clone)]
pub struct InkMask {
    pub width: u32,
    pub height: u32,
    pub origin: (u32, u32),
    pub bits: Vec<bool>,
}

impl InkMask {
    pub fn new(width: u32, height: u32, origin: (u32, u32)) -> Self {
        Self {
            width,
            height,
            origin,
            bits: vec![false; (width as usize) * (height as usize)],
        }
    }

    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> bool {
        self.bits[self.idx(x, y)]
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, v: bool) {
        let i = self.idx(x, y);
        self.bits[i] = v;
    }

    pub fn ink_count(&self) -> u64 {
        self.bits.iter().filter(|&&b| b).count() as u64
    }

    pub fn ink_ratio(&self) -> f32 {
        let total = self.bits.len();
        if total == 0 {
            0.0
        } else {
            self.ink_count() as f32 / total as f32
        }
    }

    pub fn to_page_rect(&self, local: PxRect) -> PxRect {
        PxRect::new(
            local.x + self.origin.0,
            local.y + self.origin.1,
            local.w,
            local.h,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionAxis {
    Horizontal,
    Vertical,
}

#[derive(Debug, Clone)]
pub struct ProjectionProfile {
    pub axis: ProjectionAxis,
    pub values: Vec<u32>,
    pub offset: u32,
}

impl ProjectionProfile {
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn max(&self) -> u32 {
        self.values.iter().copied().max().unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    Text,
    Figure,
    Table,
    Unknown,
}

impl RegionKind {
    pub fn from_content_category(cat: ContentCategory) -> Self {
        match cat {
            ContentCategory::Text => RegionKind::Text,
            ContentCategory::Image => RegionKind::Figure,
            ContentCategory::Table => RegionKind::Table,
            ContentCategory::Abandon => RegionKind::Unknown,
        }
    }

    // Only Text reflows; Figure/Table stay atomic and composite from RGB.
    pub fn is_reflowable(&self) -> bool {
        matches!(self, RegionKind::Text)
    }
}

#[derive(Debug, Clone)]
pub struct ReflowRegion {
    pub id: u32,
    pub rect: PxRect,
    pub reading_order: usize,
    pub kind: RegionKind,
    pub confidence: f32,
    pub onnx_label: Option<ContentCategory>,
}

#[derive(Debug, Clone)]
pub struct TextRow {
    pub rect: PxRect,
    pub text_height: u32,
    pub gap_above: Option<u32>,
    pub region_id: u32,
    pub reading_order: usize,
}

#[derive(Debug, Clone)]
pub struct WordSpan {
    pub rect: PxRect,
    pub row_index: usize,
    pub order_in_row: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceRef {
    pub page_index: usize,
    pub rect: PxRect,
}

#[derive(Debug, Clone)]
pub enum FlowItem {
    WordBitmap { src: SourceRef, height: u32 },
    RunBitmap { src: SourceRef, height: u32 },
    Figure { src: SourceRef, kind: RegionKind },
    Gap { px: u32 },
    LineBreak,
    RegionBreak,
    PageBreakHint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacedKind {
    Word,
    Run,
    Figure,
    Table,
}

#[derive(Debug, Clone)]
pub struct PlacedItem {
    pub out_rect: PxRect,
    pub src: SourceRef,
    pub scale: f32,
    pub kind: PlacedKind,
}

#[derive(Debug, Clone)]
pub struct ReflowPage {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub items: Vec<PlacedItem>,
}

impl ReflowPage {
    pub fn new(index: usize, width: u32, height: u32) -> Self {
        Self {
            index,
            width,
            height,
            items: Vec::new(),
        }
    }

    pub fn bounds(&self) -> PxRect {
        PxRect::new(0, 0, self.width, self.height)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    pub placements: Vec<Placement>,
}

#[derive(Debug, Clone)]
pub struct Placement {
    pub out_page: usize,
    pub out_rect: PxRect,
    pub src: SourceRef,
}

impl SourceMap {
    pub fn push(&mut self, out_page: usize, out_rect: PxRect, src: SourceRef) {
        self.placements.push(Placement {
            out_page,
            out_rect,
            src,
        });
    }

    pub fn for_source_page(&self, page_index: usize) -> impl Iterator<Item = &Placement> {
        self.placements
            .iter()
            .filter(move |p| p.src.page_index == page_index)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReflowConfidence {
    pub row_count: usize,
    pub text_region_count: usize,
    pub row_height_cv: f32,
    pub score: f32,
}

impl ReflowConfidence {
    pub fn is_confident(&self, threshold: f32) -> bool {
        self.score >= threshold
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReflowDocument {
    pub pages: Vec<ReflowPage>,
    pub source_map: SourceMap,
    pub confidence: Vec<ReflowConfidence>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_from_xyxy_and_extents() {
        let r = PxRect::from_xyxy(10, 20, 40, 60);
        assert_eq!(r, PxRect::new(10, 20, 30, 40));
        assert_eq!(r.right(), 40);
        assert_eq!(r.bottom(), 60);
        assert_eq!(r.area(), 30 * 40);
    }

    #[test]
    fn rect_from_xyxy_inverted_is_empty() {
        let r = PxRect::from_xyxy(40, 60, 10, 20);
        assert!(r.is_empty());
    }

    #[test]
    fn rect_intersection_and_union() {
        let a = PxRect::new(0, 0, 10, 10);
        let b = PxRect::new(5, 5, 10, 10);
        assert!(a.intersects(&b));
        assert_eq!(a.intersection(&b), Some(PxRect::new(5, 5, 5, 5)));
        assert_eq!(a.union(&b), PxRect::new(0, 0, 15, 15));

        let c = PxRect::new(100, 100, 5, 5);
        assert!(!a.intersects(&c));
        assert_eq!(a.intersection(&c), None);
    }

    #[test]
    fn rect_overlap_fraction() {
        let a = PxRect::new(0, 0, 10, 10);
        let b = PxRect::new(0, 0, 5, 10);
        assert!((a.overlap_fraction(&b) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rect_from_f32_bbox_clamps() {
        let r = PxRect::from_f32_bbox([-5.0, -5.0, 50.0, 80.0], 40, 60);
        assert_eq!(r, PxRect::from_xyxy(0, 0, 40, 60));
    }

    #[test]
    fn ink_mask_get_set_and_counts() {
        let mut m = InkMask::new(4, 4, (2, 3));
        assert_eq!(m.ink_count(), 0);
        m.set(1, 1, true);
        m.set(2, 2, true);
        assert!(m.get(1, 1));
        assert_eq!(m.ink_count(), 2);
        assert!((m.ink_ratio() - 2.0 / 16.0).abs() < 1e-6);
        assert_eq!(
            m.to_page_rect(PxRect::new(1, 1, 2, 2)),
            PxRect::new(3, 4, 2, 2)
        );
    }

    #[test]
    fn region_kind_mapping() {
        assert_eq!(
            RegionKind::from_content_category(ContentCategory::Text),
            RegionKind::Text
        );
        assert_eq!(
            RegionKind::from_content_category(ContentCategory::Image),
            RegionKind::Figure
        );
        assert!(RegionKind::Text.is_reflowable());
        assert!(!RegionKind::Figure.is_reflowable());
        assert!(!RegionKind::Table.is_reflowable());
    }

    #[test]
    fn source_map_filters_by_page() {
        let mut sm = SourceMap::default();
        sm.push(
            0,
            PxRect::new(0, 0, 10, 10),
            SourceRef {
                page_index: 0,
                rect: PxRect::new(0, 0, 5, 5),
            },
        );
        sm.push(
            1,
            PxRect::new(0, 0, 10, 10),
            SourceRef {
                page_index: 2,
                rect: PxRect::new(0, 0, 5, 5),
            },
        );
        assert_eq!(sm.for_source_page(0).count(), 1);
        assert_eq!(sm.for_source_page(2).count(), 1);
        assert_eq!(sm.for_source_page(5).count(), 0);
    }
}
