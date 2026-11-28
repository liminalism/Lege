//! A top-to-bottom, left-to-right sort interleaves columns. Full-width bands split the page into
//! sections; within one, regions group into columns read left to right, each top to bottom.

use crate::types::TextRegion;

const FULL_WIDTH_FRACTION: f32 = 0.65;

const COLUMN_OVERLAP_FRACTION: f32 = 0.30;

pub fn order_regions(regions: &[TextRegion], page_width: u32) -> Vec<usize> {
    let bboxes: Vec<_> = regions.iter().map(|region| region.bbox_highres).collect();
    order_bboxes(&bboxes, page_width)
}

pub fn order_bboxes(bboxes: &[[u32; 4]], page_width: u32) -> Vec<usize> {
    if bboxes.len() <= 1 {
        return (0..bboxes.len()).collect();
    }

    let full_width_threshold = page_width as f32 * FULL_WIDTH_FRACTION;

    let mut by_y: Vec<usize> = (0..bboxes.len()).collect();
    by_y.sort_by_key(|&i| (bboxes[i][1], bboxes[i][0]));

    let mut order = Vec::with_capacity(bboxes.len());
    let mut band: Vec<usize> = Vec::new();

    for &idx in &by_y {
        let bbox = bboxes[idx];
        let width = bbox[2].saturating_sub(bbox[0]) as f32;
        if width >= full_width_threshold {
            flush_band(&mut band, bboxes, &mut order);
            order.push(idx);
        } else {
            band.push(idx);
        }
    }
    flush_band(&mut band, bboxes, &mut order);

    order
}

fn flush_band(band: &mut Vec<usize>, bboxes: &[[u32; 4]], order: &mut Vec<usize>) {
    if band.is_empty() {
        return;
    }
    if band.len() == 1 {
        order.push(band.remove(0));
        return;
    }

    band.sort_by_key(|&i| (bboxes[i][0], bboxes[i][1]));

    struct Column {
        x_min: u32,
        x_max: u32,
        members: Vec<usize>,
    }
    let mut columns: Vec<Column> = Vec::new();

    for &idx in band.iter() {
        let bbox = bboxes[idx];
        let (x1, x2) = (bbox[0], bbox[2]);
        let mut placed = false;
        for col in columns.iter_mut() {
            if horizontal_overlap_ratio(col.x_min, col.x_max, x1, x2) >= COLUMN_OVERLAP_FRACTION {
                col.x_min = col.x_min.min(x1);
                col.x_max = col.x_max.max(x2);
                col.members.push(idx);
                placed = true;
                break;
            }
        }
        if !placed {
            columns.push(Column {
                x_min: x1,
                x_max: x2,
                members: vec![idx],
            });
        }
    }

    columns.sort_by_key(|c| c.x_min);
    for mut col in columns {
        col.members.sort_by_key(|&i| (bboxes[i][1], bboxes[i][0]));
        order.extend(col.members);
    }
    band.clear();
}

fn horizontal_overlap_ratio(a_min: u32, a_max: u32, b_min: u32, b_max: u32) -> f32 {
    let overlap = a_max.min(b_max).saturating_sub(a_min.max(b_min));
    let narrower = a_max.saturating_sub(a_min).min(b_max.saturating_sub(b_min));
    if narrower == 0 {
        0.0
    } else {
        overlap as f32 / narrower as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(id: usize, bbox: [u32; 4]) -> TextRegion {
        TextRegion {
            page_index: 0,
            region_id: id,
            class_name: Some("plain_text".to_string()),
            bbox_highres: bbox,
            confidence: 1.0,
        }
    }

    #[test]
    fn single_region_is_identity() {
        let regions = vec![region(0, [0, 0, 100, 50])];
        assert_eq!(order_regions(&regions, 100), vec![0]);
    }

    #[test]
    fn two_column_page_reads_left_column_first() {
        let page_w = 1000;
        let regions = vec![
            region(0, [0, 0, 480, 100]),
            region(1, [520, 0, 1000, 100]),
            region(2, [0, 120, 480, 220]),
            region(3, [520, 120, 1000, 220]),
        ];
        assert_eq!(order_regions(&regions, page_w), vec![0, 2, 1, 3]);
    }

    #[test]
    fn full_width_header_precedes_columns() {
        let page_w = 1000;
        let regions = vec![
            region(0, [0, 200, 480, 300]),
            region(1, [520, 200, 1000, 300]),
            region(2, [0, 0, 1000, 80]),
        ];
        assert_eq!(order_regions(&regions, page_w), vec![2, 0, 1]);
    }

    #[test]
    fn full_width_footer_follows_columns() {
        let page_w = 1000;
        let regions = vec![
            region(0, [0, 0, 480, 300]),
            region(1, [520, 0, 1000, 300]),
            region(2, [0, 320, 1000, 380]),
        ];
        assert_eq!(order_regions(&regions, page_w), vec![0, 1, 2]);
    }

    #[test]
    fn single_column_preserves_top_to_bottom() {
        let page_w = 1000;
        let regions = vec![
            region(0, [100, 300, 900, 400]),
            region(1, [100, 0, 900, 100]),
            region(2, [100, 150, 900, 250]),
        ];
        assert_eq!(order_regions(&regions, page_w), vec![1, 2, 0]);
    }
}
