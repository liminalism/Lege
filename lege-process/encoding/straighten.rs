//! Text orientation and skew from connected components alone. Component bottoms pile into sharp rows
//! once the page is turned right and deskewed; [`detect_frame`] maximizes that pile-up (sum of squared
//! histogram counts). Latin has one sharp bottom edge but two top edges, which decides up. Neighbour
//! directions give the text axis at any angle. Nothing is resampled: skew is removed from component
//! positions only, and output puts every glyph back where it was scanned ([`PageFrame::to_scanned`]).

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use jbig2enc_rust::jbig2cc::{BBox, analyze_page};
use jbig2enc_rust::jbig2sym::{BitImage, binary_pixels_to_bitimage};

const MIN_LAYOUT_COMPONENTS: usize = 40;
// Smaller median component (at 2400 px) is hatching, screening or noise; its rows would rotate a non-text page.
const MIN_ORIENTATION_COMPONENT_PX: f64 = 6.0;
const AXIS_SEARCH_DEG: f64 = 1.5;
const SKEW_RANGE_DEG: f64 = 6.0;
const SKEW_COARSE_STEP_DEG: f64 = 0.25;
const SKEW_FINE_STEP_DEG: f64 = 0.02;
// Latin bottoms score ~1.33x sharper than tops; all-caps/CJK within a few percent, so keep the margin small.
const FLIP_MARGIN: f64 = 1.15;
// Typewritten text piles glyphs into columns nearly as sharp as lines.
const SIDEWAYS_MARGIN: f64 = 1.5;
// Rotate a skew out only if baselines sharpen this much, so noise does not steer a straight page.
const SKEW_GAIN_MIN: f64 = 1.05;
const TEXT_SIZE_MIN_RATIO: f64 = 0.4;
const TEXT_SIZE_MAX_RATIO: f64 = 4.0;
// 2 px of sampling wobble, +1 at an angle; skew refinement uses the narrower SKEW_WINDOW_PX.
const ORIENTATION_WINDOW_PX: usize = 3;
const SKEW_WINDOW_PX: usize = 2;
const AXIS_BIN_DEG: f64 = 0.5;
// In median glyph sizes: farther neighbours are on another line or in the margin.
const AXIS_NEIGHBOUR_REACH: f64 = 3.0;
const AXIS_NEIGHBOURS: usize = 2;
const AXIS_PEAK_MIN_RATIO: f64 = 4.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PageFrame {
    pub width: u32,
    pub height: u32,
    // Quarter turns clockwise that make the text upright (0-3).
    pub turns: u8,
    // Radians, positive when lines descend to the right (y down); rotated out about the page centre.
    pub skew: f64,
}

impl PageFrame {
    pub fn identity(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            turns: 0,
            skew: 0.0,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.turns % 4 == 0 && self.skew == 0.0
    }

    pub fn resized(&self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ..*self
        }
    }

    pub fn turned_size(&self) -> (u32, u32) {
        if self.turns % 2 == 1 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }

    pub fn turn_point(&self, x: f64, y: f64) -> (f64, f64) {
        let (w, h) = (self.width as f64, self.height as f64);
        match self.turns % 4 {
            0 => (x, y),
            1 => (h - y, x),
            2 => (w - x, h - y),
            _ => (y, w - x),
        }
    }

    pub fn unturn_point(&self, x: f64, y: f64) -> (f64, f64) {
        let (w, h) = (self.width as f64, self.height as f64);
        match self.turns % 4 {
            0 => (x, y),
            1 => (y, h - x),
            2 => (w - x, h - y),
            _ => (w - y, x),
        }
    }

    pub fn unturn_direction(&self, dx: f64, dy: f64) -> (f64, f64) {
        match self.turns % 4 {
            0 => (dx, dy),
            1 => (dy, -dx),
            2 => (-dx, -dy),
            _ => (-dy, dx),
        }
    }

    pub fn deskew_point(&self, x: f64, y: f64) -> (f64, f64) {
        if self.skew == 0.0 {
            return (x, y);
        }
        let (w, h) = self.turned_size();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let (s, c) = self.skew.sin_cos();
        let (rx, ry) = (x - cx, y - cy);
        (cx + rx * c + ry * s, cy - rx * s + ry * c)
    }

    pub fn reskew_point(&self, x: f64, y: f64) -> (f64, f64) {
        if self.skew == 0.0 {
            return (x, y);
        }
        let (w, h) = self.turned_size();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let (s, c) = self.skew.sin_cos();
        let (rx, ry) = (x - cx, y - cy);
        (cx + rx * c - ry * s, cy + rx * s + ry * c)
    }

    pub fn to_upright(&self, x: f64, y: f64) -> (f64, f64) {
        let (tx, ty) = self.turn_point(x, y);
        self.deskew_point(tx, ty)
    }

    pub fn to_scanned(&self, x: f64, y: f64) -> (f64, f64) {
        let (tx, ty) = self.reskew_point(x, y);
        self.unturn_point(tx, ty)
    }

    pub fn scanned_direction(&self, dx: f64, dy: f64) -> (f64, f64) {
        let (s, c) = self.skew.sin_cos();
        self.unturn_direction(dx * c - dy * s, dx * s + dy * c)
    }

    pub fn upright_bounds(&self) -> (f64, f64, f64, f64) {
        let (w, h) = self.turned_size();
        let (w, h) = (w as f64, h as f64);
        let corners =
            [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|(x, y)| self.deskew_point(x, y));
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (x, y) in corners {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        (x0, y0, x1, y1)
    }

    pub fn turn_box(&self, b: &BBox) -> BBox {
        let (w, h) = (self.width as i32, self.height as i32);
        match self.turns % 4 {
            0 => *b,
            1 => BBox {
                xmin: h - b.ymax,
                ymin: b.xmin,
                xmax: h - b.ymin,
                ymax: b.xmax,
            },
            2 => BBox {
                xmin: w - b.xmax,
                ymin: h - b.ymax,
                xmax: w - b.xmin,
                ymax: h - b.ymin,
            },
            _ => BBox {
                xmin: b.ymin,
                ymin: w - b.xmax,
                xmax: b.ymax,
                ymax: w - b.xmin,
            },
        }
    }

    pub fn turn_bitmap(&self, bitmap: BitImage) -> BitImage {
        let turns = self.turns % 4;
        if turns == 0 {
            return bitmap;
        }
        let (w, h) = (bitmap.width, bitmap.height);
        let (tw, th) = if turns % 2 == 1 { (h, w) } else { (w, h) };
        let mut out = BitImage::new(tw as u32, th as u32).expect("turned component fits");
        for (y, x0, x1) in row_spans(&bitmap) {
            for x in x0..x1 {
                if !bitmap.get_usize(x, y) {
                    continue;
                }
                let (tx, ty) = match turns {
                    1 => (h - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, w - 1 - x),
                };
                out.set_usize(tx, ty, true);
            }
        }
        out
    }
}

// Assumes a ten-inch page; tunes speck removal only, never geometry.
pub fn analysis_dpi(height_px: usize) -> i32 {
    ((height_px as f32 / 10.0).round() as i32).clamp(72, 1200)
}

pub fn page_bitmap(pixels: &[u8], width: usize, height: usize) -> Result<BitImage> {
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| anyhow!("page dimensions overflow"))?;
    if pixels.len() < expected {
        return Err(anyhow!(
            "page buffer holds {} bytes, {}x{} needs {}",
            pixels.len(),
            width,
            height,
            expected
        ));
    }
    let logical: Vec<u8> = pixels[..expected]
        .iter()
        .map(|&v| u8::from(v <= 128))
        .collect();
    binary_pixels_to_bitimage(&logical, width, height).map_err(|e| anyhow!("{e}"))
}

pub fn detect_frame_of_pixels(pixels: &[u8], width: usize, height: usize, dpi: i32) -> PageFrame {
    let Ok(page) = page_bitmap(pixels, width, height) else {
        return PageFrame::identity(width as u32, height as u32);
    };
    let shapes = analyze_page(&page, dpi.max(72), 1).extract_shapes();
    detect_frame(&shapes, width as u32, height as u32)
}

pub fn detect_frame(shapes: &[(BitImage, BBox)], width: u32, height: u32) -> PageFrame {
    let mut frame = PageFrame::identity(width, height);
    let size = |b: &BBox| (b.xmax - b.xmin).max(b.ymax - b.ymin);
    let mut sizes: Vec<i32> = shapes.iter().map(|(_, b)| size(b)).collect();
    if sizes.len() < MIN_LAYOUT_COMPONENTS {
        return frame;
    }
    sizes.sort_unstable();
    let median = sizes[sizes.len() / 2] as f64;
    if median < MIN_ORIENTATION_COMPONENT_PX {
        return frame;
    }
    let text: Vec<&(BitImage, BBox)> = shapes
        .iter()
        .filter(|(_, b)| {
            let s = size(b) as f64;
            s >= median * TEXT_SIZE_MIN_RATIO && s <= median * TEXT_SIZE_MAX_RATIO
        })
        .collect();
    if text.len() < MIN_LAYOUT_COMPONENTS {
        return frame;
    }

    let (axis, range) = match text_axis(&text, median) {
        Some(axis) => (axis, AXIS_SEARCH_DEG),
        None => (0.0, SKEW_RANGE_DEG),
    };

    let coarse = angle_grid(0.0, range, SKEW_COARSE_STEP_DEG);
    let mut best = [(0.0f64, 0.0f64); 4];
    for turns in 0..4u8 {
        let candidate = PageFrame {
            turns,
            skew: axis,
            ..frame
        };
        let bottoms = glyph_bottoms(&candidate, &text);
        for &angle in &coarse {
            let score = baseline_sharpness(&bottoms, angle, ORIENTATION_WINDOW_PX);
            if score > best[turns as usize].0 {
                best[turns as usize] = (score, angle);
            }
        }
    }

    let horizontal = best[0].0.max(best[2].0) * SIDEWAYS_MARGIN >= best[1].0.max(best[3].0);
    frame.turns = if horizontal {
        if best[2].0 > best[0].0 * FLIP_MARGIN {
            2
        } else {
            0
        }
    } else if best[3].0 > best[1].0 {
        3
    } else {
        1
    };

    let candidate = PageFrame {
        skew: axis,
        ..frame
    };
    let bottoms = glyph_bottoms(&candidate, &text);
    let (_, coarse_angle) = best[frame.turns as usize];
    let mut fine_best = (
        baseline_sharpness(&bottoms, coarse_angle, SKEW_WINDOW_PX),
        coarse_angle,
    );
    for angle in angle_grid(coarse_angle, SKEW_COARSE_STEP_DEG, SKEW_FINE_STEP_DEG) {
        let score = baseline_sharpness(&bottoms, angle, SKEW_WINDOW_PX);
        if score > fine_best.0 {
            fine_best = (score, angle);
        }
    }
    let straight = baseline_sharpness(&glyph_bottoms(&frame, &text), 0.0, SKEW_WINDOW_PX);
    if fine_best.0 >= straight * SKEW_GAIN_MIN {
        frame.skew = axis + fine_best.1;
    }
    frame
}

fn angle_grid(centre_rad: f64, range_deg: f64, step_deg: f64) -> Vec<f64> {
    let n = (range_deg / step_deg).round() as i32;
    (-n..=n)
        .map(|i| centre_rad + (i as f64 * step_deg).to_radians())
        .collect()
}

fn text_axis(shapes: &[&(BitImage, BBox)], median_size: f64) -> Option<f64> {
    let centres: Vec<(f64, f64)> = shapes
        .iter()
        .map(|(_, b)| {
            (
                (b.xmin + b.xmax) as f64 / 2.0,
                (b.ymin + b.ymax) as f64 / 2.0,
            )
        })
        .collect();
    let reach = (median_size * AXIS_NEIGHBOUR_REACH).max(1.0);
    let cell_of = |x: f64, y: f64| ((x / reach).floor() as i32, (y / reach).floor() as i32);
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, &(x, y)) in centres.iter().enumerate() {
        grid.entry(cell_of(x, y)).or_default().push(i);
    }

    let bins = (90.0 / AXIS_BIN_DEG).round() as usize;
    let mut hist = vec![0u32; bins];
    let mut votes = 0u32;
    let reach2 = reach * reach;
    for (i, &(x, y)) in centres.iter().enumerate() {
        let nearest = nearest_neighbours(i, &centres, &grid, cell_of(x, y), reach2);
        for (_, j) in nearest {
            if j == usize::MAX {
                continue;
            }
            let (dx, dy) = (centres[j].0 - x, centres[j].1 - y);
            let deg = (dy.atan2(dx).to_degrees() + 45.0).rem_euclid(90.0) - 45.0;
            let bin = (((deg + 45.0) / AXIS_BIN_DEG).floor() as usize).min(bins - 1);
            hist[bin] += 1;
            votes += 1;
        }
    }
    if (votes as usize) < MIN_LAYOUT_COMPONENTS {
        return None;
    }
    let smooth: Vec<f64> = (0..bins)
        .map(|b| (hist[(b + bins - 1) % bins] + hist[b] + hist[(b + 1) % bins]) as f64)
        .collect();
    let (peak, &peak_value) = smooth
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let mean = smooth.iter().sum::<f64>() / bins as f64;
    if peak_value < mean * AXIS_PEAK_MIN_RATIO {
        return None;
    }
    let (left, right) = (smooth[(peak + bins - 1) % bins], smooth[(peak + 1) % bins]);
    let curvature = left - 2.0 * peak_value + right;
    let offset = if curvature.abs() > f64::EPSILON {
        (0.5 * (left - right) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let deg = -45.0 + (peak as f64 + 0.5 + offset) * AXIS_BIN_DEG;
    Some(deg.to_radians())
}

fn nearest_neighbours(
    i: usize,
    centres: &[(f64, f64)],
    grid: &HashMap<(i32, i32), Vec<usize>>,
    (gx, gy): (i32, i32),
    reach2: f64,
) -> [(f64, usize); AXIS_NEIGHBOURS] {
    let mut nearest = [(f64::MAX, usize::MAX); AXIS_NEIGHBOURS];
    for ny in gy - 1..=gy + 1 {
        for nx in gx - 1..=gx + 1 {
            let Some(list) = grid.get(&(nx, ny)) else {
                continue;
            };
            offer_neighbours(i, list, centres, reach2, &mut nearest);
        }
    }
    nearest
}

fn offer_neighbours(
    i: usize,
    list: &[usize],
    centres: &[(f64, f64)],
    reach2: f64,
    nearest: &mut [(f64, usize); AXIS_NEIGHBOURS],
) {
    let (x, y) = centres[i];
    for &j in list {
        if j == i {
            continue;
        }
        let (dx, dy) = (centres[j].0 - x, centres[j].1 - y);
        let d2 = dx * dx + dy * dy;
        if d2 > reach2 || d2 >= nearest[AXIS_NEIGHBOURS - 1].0 {
            continue;
        }
        let mut k = AXIS_NEIGHBOURS - 1;
        while k > 0 && nearest[k - 1].0 > d2 {
            nearest[k] = nearest[k - 1];
            k -= 1;
        }
        nearest[k] = (d2, j);
    }
}

fn glyph_bottoms(frame: &PageFrame, shapes: &[&(BitImage, BBox)]) -> Vec<(f64, f64)> {
    shapes
        .iter()
        .map(|(bitmap, b)| {
            if frame.skew == 0.0 {
                let t = frame.turn_box(b);
                return ((t.xmin + t.xmax) as f64 / 2.0, t.ymax as f64);
            }
            let (cx, _) = frame.to_upright(
                (b.xmin + b.xmax) as f64 / 2.0,
                (b.ymin + b.ymax) as f64 / 2.0,
            );
            let mut bottom = f64::MIN;
            let mut lowest = |x: f64, y: f64| bottom = bottom.max(frame.to_upright(x, y).1);
            let mut inked = false;
            for (y, x0, x1) in row_spans(bitmap) {
                inked = true;
                let y0 = (b.ymin + y as i32) as f64;
                let x0 = (b.xmin + x0 as i32) as f64;
                let x1 = (b.xmin + x1 as i32) as f64;
                lowest(x0, y0);
                lowest(x1, y0);
                lowest(x0, y0 + 1.0);
                lowest(x1, y0 + 1.0);
            }
            if !inked {
                for (x, y) in [
                    (b.xmin, b.ymin),
                    (b.xmax, b.ymin),
                    (b.xmin, b.ymax),
                    (b.xmax, b.ymax),
                ] {
                    lowest(x as f64, y as f64);
                }
            }
            (cx, bottom)
        })
        .collect()
}

pub fn row_spans(bitmap: &BitImage) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let stride = bitmap.width.div_ceil(32);
    let words = bitmap.packed_words();
    (0..bitmap.height).filter_map(move |y| {
        let row = &words[y * stride..(y + 1) * stride];
        let first = row.iter().position(|&w| w != 0)?;
        let last = row.iter().rposition(|&w| w != 0)?;
        let x0 = first * 32 + row[first].leading_zeros() as usize;
        let x1 = last * 32 + 32 - row[last].trailing_zeros() as usize;
        Some((y, x0, x1))
    })
}

// Squared counts over window-wide runs, so a pile straddling a bin edge scores the same.
fn baseline_sharpness(points: &[(f64, f64)], skew: f64, window: usize) -> f64 {
    let tan = skew.tan();
    let projected: Vec<i64> = points
        .iter()
        .map(|&(x, bottom)| (bottom - x * tan).round() as i64)
        .collect();
    let Some(&min) = projected.iter().min() else {
        return 0.0;
    };
    let max = *projected.iter().max().unwrap();
    let mut bins = vec![0u32; (max - min) as usize + window];
    for p in projected {
        bins[(p - min) as usize] += 1;
    }
    bins.windows(window)
        .map(|w| {
            let run = w.iter().sum::<u32>() as f64;
            run * run
        })
        .sum()
}

const LINE_FIT_MIN_GLYPHS: usize = 12;
// About 1.7 degrees; a steeper fit is not a baseline.
const LINE_FIT_MAX_SLOPE: f64 = 0.03;

// Theil-Sen, so descenders and punctuation cannot drag it. Baseline y = intercept + slope * x.
pub fn fit_baseline(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = points.len();
    if n < LINE_FIT_MIN_GLYPHS {
        return None;
    }
    let stride = (n * (n - 1) / 2).div_ceil(400).max(1);
    let mut slopes = Vec::new();
    let mut k = 0usize;
    for i in 0..n {
        for j in i + 1..n {
            let sampled = k % stride == 0;
            k += 1;
            if !sampled {
                continue;
            }
            let dx = points[j].0 - points[i].0;
            if dx.abs() >= 1.0 {
                slopes.push((points[j].1 - points[i].1) / dx);
            }
        }
    }
    if slopes.is_empty() {
        return None;
    }
    let slope = median(&mut slopes);
    if slope.abs() > LINE_FIT_MAX_SLOPE {
        return None;
    }
    let mut intercepts: Vec<f64> = points.iter().map(|&(x, y)| y - slope * x).collect();
    Some((slope, median(&mut intercepts)))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap(w: usize, h: usize, on: &[(usize, usize)]) -> BitImage {
        let mut b = BitImage::new(w as u32, h as u32).unwrap();
        for &(x, y) in on {
            b.set_usize(x, y, true);
        }
        b
    }

    fn text_page(turns: u8, skew: f64) -> (Vec<(BitImage, BBox)>, u32, u32) {
        let (w, h) = (1600u32, 2200u32);
        let mut shapes = Vec::new();
        let upright = PageFrame {
            width: w,
            height: h,
            turns: 0,
            skew: 0.0,
        };
        let widths = [8, 12, 14, 16, 20, 10, 15];
        for line in 0..40 {
            let mut x = 100 + (line * 7) % 13;
            for col in 0..60 {
                let width = widths[(col + line) % widths.len()];
                let baseline = 200.0 + line as f64 * 40.0 + (x as f64 - 800.0) * skew.tan();
                let bottom = baseline.round() as i32 + if col % 9 == 3 { 6 } else { 0 };
                let top =
                    bottom - if col % 3 == 0 { 26 } else { 18 } - if col % 9 == 3 { 6 } else { 0 };
                let b = BBox {
                    xmin: x as i32,
                    ymin: top,
                    xmax: (x + width) as i32,
                    ymax: bottom,
                };
                shapes.push((BitImage::new(width as u32, 18).unwrap(), b));
                x += width + 3;
            }
        }
        let inverse = PageFrame {
            turns: (4 - turns) % 4,
            ..upright
        };
        let shapes = shapes
            .into_iter()
            .map(|(bm, b)| (bm, inverse.turn_box(&b)))
            .collect();
        let (sw, sh) = inverse.turned_size();
        (shapes, sw, sh)
    }

    #[test]
    fn quarter_turns_round_trip_points_boxes_and_bitmaps() {
        for turns in 0..4u8 {
            let f = PageFrame {
                width: 30,
                height: 20,
                turns,
                skew: 0.0,
            };
            let (x, y) = f.turn_point(3.0, 7.0);
            assert_eq!(f.unturn_point(x, y), (3.0, 7.0), "turns {turns}");
            let b = BBox {
                xmin: 2,
                ymin: 5,
                xmax: 6,
                ymax: 9,
            };
            let t = f.turn_box(&b);
            let (tw, th) = f.turned_size();
            assert!(t.xmin >= 0 && t.ymin >= 0 && t.xmax <= tw as i32 && t.ymax <= th as i32);
            assert_eq!(t.xmax - t.xmin + t.ymax - t.ymin, 8);
            let (cx, cy) = f.turn_point(b.xmin as f64, b.ymin as f64);
            assert!(cx >= t.xmin as f64 && cx <= t.xmax as f64);
            assert!(cy >= t.ymin as f64 && cy <= t.ymax as f64);
        }
        let f = PageFrame {
            width: 10,
            height: 10,
            turns: 1,
            skew: 0.0,
        };
        let l = bitmap(3, 4, &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]);
        let t = f.turn_bitmap(l);
        assert_eq!((t.width, t.height), (4, 3));
        assert!(t.get_usize(3, 0) && t.get_usize(0, 2) && t.get_usize(0, 0));
        assert!(!t.get_usize(3, 2));
    }

    #[test]
    fn upright_straight_text_is_left_alone() {
        let (shapes, w, h) = text_page(0, 0.0);
        let f = detect_frame(&shapes, w, h);
        assert_eq!(f.turns, 0);
        assert_eq!(f.skew, 0.0);
    }

    #[test]
    fn skew_is_measured_to_a_few_hundredths_of_a_degree() {
        for deg in [-2.5, 0.7, 1.3] {
            let (shapes, w, h) = text_page(0, (deg as f64).to_radians());
            let f = detect_frame(&shapes, w, h);
            assert_eq!(f.turns, 0, "{deg}° page turned");
            assert!(
                (f.skew.to_degrees() - deg).abs() <= 0.05,
                "{deg}° measured as {}°",
                f.skew.to_degrees()
            );
            let mut bottoms: Vec<f64> = shapes[..60]
                .iter()
                .enumerate()
                .filter(|(col, _)| col % 9 != 3)
                .map(|(_, (_, b))| {
                    f.deskew_point((b.xmin + b.xmax) as f64 / 2.0, b.ymax as f64)
                        .1
                })
                .collect();
            bottoms.sort_by(|a, b| a.total_cmp(b));
            let spread = bottoms[bottoms.len() * 9 / 10] - bottoms[bottoms.len() / 10];
            assert!(spread <= 2.0, "levelled bottoms spread {spread}");
        }
    }

    #[test]
    fn turned_pages_are_recognized() {
        for turns in 1..4u8 {
            let (shapes, w, h) = text_page(turns, 0.0);
            let f = detect_frame(&shapes, w, h);
            assert_eq!(f.turns, turns, "page needing {turns} turns");
        }
    }

    #[test]
    fn an_all_capitals_page_is_not_flipped() {
        let (w, h) = (1600u32, 2200u32);
        let mut shapes = Vec::new();
        for line in 0..40 {
            for col in 0..60 {
                let x = 100 + col * 20;
                let bottom = 200 + line * 40;
                shapes.push((
                    BitImage::new(14, 24).unwrap(),
                    BBox {
                        xmin: x,
                        ymin: bottom - 24,
                        xmax: x + 14,
                        ymax: bottom,
                    },
                ));
            }
        }
        let f = detect_frame(&shapes, w, h);
        assert_eq!(f.turns, 0);
    }

    #[test]
    fn fine_illustration_texture_does_not_rotate_the_page() {
        let mut shapes = Vec::new();
        for row in 0..12 {
            for col in 0..12 {
                shapes.push((
                    BitImage::new(3, 4).unwrap(),
                    BBox {
                        xmin: 100 + row * 18,
                        ymin: 100 + col * 12,
                        xmax: 103 + row * 18,
                        ymax: 104 + col * 12,
                    },
                ));
            }
        }
        let f = detect_frame(&shapes, 1600, 2400);
        assert_eq!(f, PageFrame::identity(1600, 2400));
    }

    #[test]
    fn baseline_fit_ignores_descenders() {
        let points: Vec<(f64, f64)> = (0..30)
            .map(|i| {
                let x = i as f64 * 20.0;
                let y = 100.0 + x * 0.01 + if i % 5 == 2 { 7.0 } else { 0.0 };
                (x, y)
            })
            .collect();
        let (slope, intercept) = fit_baseline(&points).unwrap();
        assert!((slope - 0.01).abs() < 1e-9);
        assert!((intercept - 100.0).abs() < 1e-9);
        assert!(fit_baseline(&points[..5]).is_none());
    }

    fn rotated_page(deg: f64) -> (Vec<(BitImage, BBox)>, u32, u32) {
        let (upright, w, h) = text_page(0, 0.0);
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let (s, c) = deg.to_radians().sin_cos();
        let rot = |x: f64, y: f64| {
            let (rx, ry) = (x - cx, y - cy);
            (cx + rx * c - ry * s, cy + rx * s + ry * c)
        };
        let unrot = |x: f64, y: f64| {
            let (rx, ry) = (x - cx, y - cy);
            (cx + rx * c + ry * s, cy - rx * s + ry * c)
        };
        let shapes = upright
            .iter()
            .map(|(_, b)| rotated_box(b, &rot, &unrot))
            .collect();
        (shapes, w, h)
    }

    fn rotated_box(
        b: &BBox,
        rot: &impl Fn(f64, f64) -> (f64, f64),
        unrot: &impl Fn(f64, f64) -> (f64, f64),
    ) -> (BitImage, BBox) {
        let corners = [
            (b.xmin, b.ymin),
            (b.xmax, b.ymin),
            (b.xmin, b.ymax),
            (b.xmax, b.ymax),
        ]
        .map(|(x, y)| rot(x as f64, y as f64));
        let xmin = corners.iter().map(|c| c.0).fold(f64::MAX, f64::min).floor() as i32;
        let ymin = corners.iter().map(|c| c.1).fold(f64::MAX, f64::min).floor() as i32;
        let xmax = corners.iter().map(|c| c.0).fold(f64::MIN, f64::max).ceil() as i32;
        let ymax = corners.iter().map(|c| c.1).fold(f64::MIN, f64::max).ceil() as i32;
        let mut bm = BitImage::new((xmax - xmin) as u32, (ymax - ymin) as u32).unwrap();
        for py in ymin..ymax {
            for px in xmin..xmax {
                let (ux, uy) = unrot(px as f64 + 0.5, py as f64 + 0.5);
                if ux >= b.xmin as f64
                    && ux < b.xmax as f64
                    && uy >= b.ymin as f64
                    && uy < b.ymax as f64
                {
                    bm.set_usize((px - xmin) as usize, (py - ymin) as usize, true);
                }
            }
        }
        (
            bm,
            BBox {
                xmin,
                ymin,
                xmax,
                ymax,
            },
        )
    }

    #[test]
    fn text_at_any_angle_is_found() {
        for (deg, turns, skew) in [
            (20.0, 0u8, 20.0),
            (-35.0, 0, -35.0),
            (110.0, 3, 20.0),
            (200.0, 2, 20.0),
            (-80.0, 1, 10.0),
            (44.0, 0, 44.0),
        ] {
            let (shapes, w, h) = rotated_page(deg);
            let f = detect_frame(&shapes, w, h);
            assert_eq!(
                f.turns, turns,
                "page rotated {deg}° given {} turns",
                f.turns
            );
            assert!(
                (f.skew.to_degrees() - skew).abs() <= 0.05,
                "page rotated {deg}°: skew measured as {}°",
                f.skew.to_degrees()
            );
            let mut bottoms: Vec<f64> = shapes[..60]
                .iter()
                .enumerate()
                .filter(|(col, _)| col % 9 != 3)
                .map(|(_, (bm, b))| {
                    row_spans(bm)
                        .flat_map(|(y, x0, x1)| {
                            let y1 = (b.ymin + y as i32 + 1) as f64;
                            [
                                f.to_upright((b.xmin + x0 as i32) as f64, y1).1,
                                f.to_upright((b.xmin + x1 as i32) as f64, y1).1,
                            ]
                        })
                        .fold(f64::MIN, f64::max)
                })
                .collect();
            bottoms.sort_by(|a, b| a.total_cmp(b));
            let spread = bottoms[bottoms.len() * 9 / 10] - bottoms[bottoms.len() / 10];
            assert!(spread <= 2.0, "{deg}°: levelled bottoms spread {spread}");
        }
    }

    #[test]
    fn scanned_and_upright_are_inverses() {
        for turns in 0..4u8 {
            for skew in [-0.4, 0.0, 0.01, 0.7] {
                let f = PageFrame {
                    width: 300,
                    height: 500,
                    turns,
                    skew,
                };
                for (x, y) in [(0.0, 0.0), (17.5, 400.25), (299.0, 3.0)] {
                    let (ux, uy) = f.to_upright(x, y);
                    let (sx, sy) = f.to_scanned(ux, uy);
                    assert!(
                        (sx - x).abs() < 1e-9 && (sy - y).abs() < 1e-9,
                        "t{turns} s{skew}"
                    );
                    let (ux2, uy2) = (ux + 3.0, uy - 2.0);
                    let (sx2, sy2) = f.to_scanned(ux2, uy2);
                    let (dx, dy) = f.scanned_direction(3.0, -2.0);
                    assert!((sx2 - sx - dx).abs() < 1e-9 && (sy2 - sy - dy).abs() < 1e-9);
                }
                let (x0, y0, x1, y1) = f.upright_bounds();
                let (tw, th) = f.turned_size();
                assert!(x1 - x0 >= tw as f64 - 1e-9 && y1 - y0 >= th as f64 - 1e-9);
            }
        }
    }
}
