//! Every encoder quality value, behind a named intent. Each `high_quality` arm is
//! the HQ value, the other the default (size-first). JPEG and jp2lam use 0..100.

#[inline]
pub fn full_page_jp2(high_quality: bool) -> u8 {
    if high_quality { 55 } else { 50 }
}

#[inline]
pub fn full_page_jpeg_compat(high_quality: bool) -> u8 {
    if high_quality { 95 } else { 60 }
}

#[inline]
pub fn full_page_jpeg_text(high_quality: bool) -> u8 {
    if high_quality { 95 } else { 40 }
}

#[inline]
pub fn region_jpeg(high_quality: bool, is_cover: bool) -> u8 {
    if high_quality {
        95
    } else if is_cover {
        50
    } else {
        45
    }
}

#[inline]
pub fn region_jp2(high_quality: bool, is_cover: bool) -> u8 {
    if high_quality {
        88
    } else if is_cover {
        80
    } else {
        72
    }
}

#[inline]
pub fn region_gray_jp2(high_quality: bool) -> u8 {
    if high_quality { 80 } else { 68 }
}

// *_floor values are SSIMULACRA2 scores at display size, not the preset scale; each was picked from a measured sweep (8 pages of a 12 MP scan into 709x1200).
#[inline]
pub fn full_page_jp2_floor(high_quality: bool) -> u8 {
    if high_quality { 60 } else { 55 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionSize {
    Small,
    Large,
}

impl RegionSize {
    #[inline]
    pub fn of(region_w: u32, region_h: u32, page_w: u32, page_h: u32) -> Self {
        let region_area = region_w as u64 * region_h as u64;
        let page_area = page_w as u64 * page_h as u64;
        if page_area == 0 || region_area * 4 >= page_area {
            RegionSize::Large
        } else {
            RegionSize::Small
        }
    }
}

#[inline]
pub fn region_jp2_floor(high_quality: bool, is_cover: bool, size: RegionSize) -> u8 {
    if high_quality {
        78
    } else if is_cover {
        75
    } else {
        match size {
            // Small=65 is a deliberate size-first tuning: the floor is a guaranteed score, so corner figures can afford less.
            RegionSize::Small => 65,
            RegionSize::Large => 70,
        }
    }
}

#[inline]
pub fn region_gray_jp2_floor(high_quality: bool) -> u8 {
    if high_quality { 70 } else { 65 }
}

#[cfg(test)]
mod tests {
    use super::RegionSize;

    #[test]
    fn region_size_boundary_is_a_quarter_of_the_page() {
        assert_eq!(RegionSize::of(500, 500, 1000, 1000), RegionSize::Large);
        assert_eq!(RegionSize::of(500, 499, 1000, 1000), RegionSize::Small);
        assert_eq!(RegionSize::of(250, 1000, 1000, 1000), RegionSize::Large);
        assert_eq!(RegionSize::of(249, 1000, 1000, 1000), RegionSize::Small);
        assert_eq!(RegionSize::of(10, 10, 0, 0), RegionSize::Large);
    }
}
