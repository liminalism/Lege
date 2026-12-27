use liminalkit_raster::Rect;
use liminalkit_shell::Scale;

#[derive(Debug)]
pub struct Bands {
    pub left: Rect,
    pub right: Rect,
    pub status: Rect,
}

impl Bands {
    pub fn new(width: i32, height: i32, s: Scale) -> Self {
        let p = s.px(8);
        let gap = s.px(8);
        let row_gap = s.px(10);
        let w = (width - p * 2).max(1);
        let settings_h = s.px(252);
        let col = (w - gap) / 2;
        let left = Rect::new(p, p, col, settings_h);
        let right = Rect::new(p + col + gap, p, w - col - gap, settings_h);
        let status_y = left.bottom() + row_gap;
        let status = Rect::new(p, status_y, w, (height - status_y - p).max(1));
        Self {
            left,
            right,
            status,
        }
    }
}

pub struct PageCard {
    pub range_label: Rect,
    pub range: Rect,
    pub resolution_label: Rect,
    pub resolution: Rect,
    pub flatten: Rect,
    pub geometry: Rect,
    pub checks: Rect,
    pub check_row: i32,
    pub ocr: Rect,
    pub weight: Rect,
}

impl PageCard {
    pub fn new(a: Rect, s: Scale) -> Self {
        let range_w = s.px(140).min(a.w / 2);
        let resolution_w = s.px(80);
        let resolution_x = a.x + range_w + s.px(12);
        let flatten_x = resolution_x + resolution_w + s.px(12);
        let label_h = s.px(15);
        let field_y = a.y + s.px(16);
        let field_h = s.px(28);
        let geometry = Rect::new(a.x, field_y + s.px(36), a.w, s.px(30));
        let check_row = s.px(24);
        let checks = Rect::new(a.x, geometry.bottom() + s.px(8), a.w, check_row * 2);
        Self {
            range_label: Rect::new(a.x, a.y, range_w, label_h),
            range: Rect::new(a.x, field_y, range_w, field_h),
            resolution_label: Rect::new(resolution_x, a.y, resolution_w, label_h),
            resolution: Rect::new(resolution_x, field_y, resolution_w, field_h),
            flatten: Rect::new(flatten_x, field_y, (a.right() - flatten_x).max(1), field_h),
            geometry,
            checks,
            check_row,
            ocr: Rect::new(a.x, checks.bottom() + s.px(6), a.w, s.px(30)),
            weight: Rect::new(a.x, checks.bottom() + s.px(44), a.w, s.px(28)),
        }
    }
}

const LABEL_W: i32 = 84;

pub const SETTING_ROWS: i32 = 6;
const SUB_OPTION_H: i32 = 24;

pub struct ProcessingCard {
    pub rows: Rect,
    scale: Scale,
}

impl ProcessingCard {
    pub fn new(a: Rect, s: Scale) -> Self {
        Self {
            rows: Rect::new(a.x, a.y, a.w, s.px(SETTING_ROWS * 32 + SUB_OPTION_H)),
            scale: s,
        }
    }
    pub fn setting(&self, index: i32) -> (Rect, Rect) {
        let y = self.rows.y + self.scale.px(index * 32);
        let label_w = self.scale.px(LABEL_W);
        (
            Rect::new(self.rows.x, y, label_w, self.scale.px(30)),
            Rect::new(
                self.rows.x + label_w + self.scale.px(8),
                y,
                self.rows.w - label_w - self.scale.px(8),
                self.scale.px(30),
            ),
        )
    }
    pub fn sub_option(&self) -> Rect {
        let (_, control) = self.setting(SETTING_ROWS - 1);
        Rect::new(
            control.x,
            self.rows.y + self.scale.px(SETTING_ROWS * 32),
            control.w,
            self.scale.px(SUB_OPTION_H),
        )
    }
}

pub fn cells(area: Rect, count: usize, gap: i32) -> Vec<Rect> {
    let width = (area.w - gap * (count as i32 - 1)) / count as i32;
    (0..count)
        .map(|i| Rect::new(area.x + i as i32 * (width + gap), area.y, width, area.h))
        .collect()
}

pub struct Actions {
    pub utilities: Vec<Rect>,
    pub header_intake: [Rect; 2],
    pub output_dir: Rect,
    pub primary: Rect,
    pub inputs: Rect,
    pub shelf_divider: Rect,
    pub outputs: Rect,
    pub meter: Rect,
    pub queue: Rect,
    pub tooltip: Rect,
    pub empty_prompt: Rect,
    pub empty_intake: [Rect; 2],
}

impl Actions {
    pub fn new(status: Rect, s: Scale) -> Self {
        let header_h = s.px(24);
        let group_w = s.px(228).min(status.w);
        let utilities = cells(
            Rect::new(status.right() - group_w, status.y, group_w, header_h),
            3,
            s.px(6),
        );
        let intake_max = (utilities[0].x - status.x - s.px(8)).max(2);
        let intake_w = s.px(212).min(intake_max);
        let header_cells = cells(
            Rect::new(status.x, status.y, intake_w, header_h),
            2,
            s.px(6),
        );
        let header_intake = [header_cells[0], header_cells[1]];

        let footer_h = s.px(40);
        let footer_y = status.bottom() - footer_h;
        let footer_gap = s.px(12);
        let primary_w = s.px(260).min(((status.w - footer_gap) / 2).max(1));
        let primary = Rect::new(status.right() - primary_w, footer_y, primary_w, footer_h);
        let output_max = (primary.x - footer_gap - status.x).max(1);
        let output_w = s.px(360).min(output_max);
        let output_dir = Rect::new(status.x, footer_y, output_w, footer_h);

        let meter_h = s.px(22);
        let meter_y = footer_y - s.px(6) - meter_h;
        let meter = Rect::new(status.x, meter_y, status.w, meter_h);

        let tiles_h = s.px(crate::file_tiles::TILE_H);
        let tiles_y = meter_y - s.px(6) - tiles_h;
        let divider_w = s.px(24).min(status.w);
        let half_w = ((status.w - divider_w) / 2).max(0);
        let inputs = Rect::new(status.x, tiles_y, half_w, tiles_h);
        let shelf_divider = Rect::new(inputs.right(), tiles_y, divider_w, tiles_h);
        let outputs_x = shelf_divider.right();
        let outputs = Rect::new(
            outputs_x,
            tiles_y,
            (status.right() - outputs_x).max(0),
            tiles_h,
        );

        let tooltip_y = status.y + header_h + s.px(4);
        let tooltip_h = s.px(42);
        let tooltip = Rect::new(status.x, tooltip_y, status.w, tooltip_h);

        let queue_y = tooltip.bottom() + s.px(4);
        let queue = Rect::new(
            status.x,
            queue_y,
            status.w,
            (tiles_y - s.px(6) - queue_y).max(1),
        );

        let empty_top = tooltip.bottom() + s.px(4);
        let empty_bottom = footer_y - s.px(6);
        let empty_h = (empty_bottom - empty_top).max(1);
        let prompt_h = s.px(24);
        let btn_h = s.px(40);
        let pair_gap = s.px(12);
        let pair_w = s.px(420).min(status.w);
        let block_h = prompt_h + s.px(10) + btn_h;
        let block_y = empty_top + ((empty_h - block_h) / 2).max(0);
        let empty_prompt = Rect::new(status.x, block_y, status.w, prompt_h);
        let pair_x = status.x + (status.w - pair_w) / 2;
        let empty_cells = cells(
            Rect::new(pair_x, empty_prompt.bottom() + s.px(10), pair_w, btn_h),
            2,
            pair_gap,
        );
        let empty_intake = [empty_cells[0], empty_cells[1]];

        Self {
            utilities,
            header_intake,
            output_dir,
            primary,
            inputs,
            shelf_divider,
            outputs,
            meter,
            queue,
            tooltip,
            empty_prompt,
            empty_intake,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_fit_the_minimum_and_grow_without_an_aspect_lock() {
        for (w, h) in [(620, 620), (940, 700), (1400, 700), (800, 1200)] {
            for factor in [1.0, 1.5, 2.0] {
                let s = Scale(factor);
                let b = Bands::new(s.px(w), s.px(h), s);
                assert_eq!(b.left.y, s.px(8));
                assert_eq!(b.right.y, s.px(8));
                assert!(b.left.right() < b.right.x);
                assert_eq!(b.status.y - b.left.bottom(), s.px(10));
                assert_eq!(b.left.bottom(), b.right.bottom());
                assert!(b.status.h >= s.px(40));
                assert!(b.status.bottom() <= s.px(h));
            }
        }
    }

    #[test]
    fn controls_fit_their_panels() {
        for width in [720, 940, 1400] {
            let s = Scale(1.0);
            let bands = Bands::new(width, 700, s);
            let page = PageCard::new(bands.right.inset(8), s);
            assert!(page.range.right() < page.resolution.x);
            assert!(page.resolution.right() < page.flatten.x);
            assert_eq!(page.flatten.y, page.resolution.y);
            assert!(page.flatten.right() <= page.checks.right());
            assert!(
                page.flatten.w >= 72,
                "flatten {} at {width}",
                page.flatten.w
            );
            assert!(page.resolution.bottom() <= page.geometry.y);
            assert!(page.geometry.bottom() <= page.checks.y);
            assert_eq!(page.checks.h, page.check_row * 2);
            assert!(page.checks.bottom() <= page.ocr.y);
            assert!(page.ocr.bottom() <= page.weight.y);
            assert!(page.weight.bottom() <= bands.right.inset(8).bottom());
            let processing = ProcessingCard::new(bands.left.inset(8), s);
            let last = processing.setting(SETTING_ROWS - 1).1;
            assert!(last.bottom() <= processing.sub_option().y);
            assert_eq!(processing.sub_option().x, last.x);
            assert!(processing.sub_option().bottom() <= processing.rows.bottom());
            assert!(processing.rows.bottom() <= bands.left.inset(8).bottom());
            let status_in = bands.status.inset(8);
            let actions = Actions::new(status_in, s);
            assert!(actions.tooltip.bottom() <= actions.queue.y);
            assert!(actions.queue.bottom() <= actions.inputs.y);
            assert!(actions.inputs.bottom() <= actions.meter.y);
            assert!(actions.meter.bottom() <= actions.primary.y);
            assert!(actions.output_dir.right() < actions.primary.x);
            assert_eq!(actions.output_dir.y, actions.primary.y);
            assert_eq!(actions.primary.bottom(), status_in.bottom());
        }
    }

    fn overlaps(a: Rect, b: Rect) -> bool {
        a.x < b.right() && b.x < a.right() && a.y < b.bottom() && b.y < a.bottom()
    }

    #[test]
    fn shelf_owns_a_full_width_band_above_the_footer_clear_of_every_row() {
        for factor in [1.0, 1.5, 2.0] {
            let s = Scale(factor);
            for (w, h) in [(720, 660), (1040, 760), (1600, 1000)] {
                let bands = Bands::new(s.px(w), s.px(h), s);
                let status = bands.status.inset(s.px(8));
                let a = Actions::new(status, s);
                assert!(a.inputs.right() <= a.shelf_divider.x);
                assert!(a.shelf_divider.right() <= a.outputs.x);
                assert_eq!(a.inputs.x, status.x);
                assert_eq!(a.outputs.right(), status.right());
                assert_eq!(a.inputs.y, a.outputs.y);
                assert_eq!(a.inputs.bottom(), a.outputs.bottom());
                assert!(
                    a.inputs.w >= s.px(crate::file_tiles::TILE_W) * 2,
                    "{w}x{h}@{factor}: inputs.w={}",
                    a.inputs.w
                );
                assert!(
                    a.outputs.w >= s.px(crate::file_tiles::TILE_W) * 2,
                    "{w}x{h}@{factor}: outputs.w={}",
                    a.outputs.w
                );
                for zone in [
                    a.queue,
                    a.meter,
                    a.output_dir,
                    a.primary,
                    a.utilities[0],
                    a.utilities[2],
                    a.header_intake[0],
                    a.header_intake[1],
                ] {
                    assert!(
                        !overlaps(zone, a.inputs) && !overlaps(zone, a.outputs),
                        "{zone:?}"
                    );
                }
                assert!(!overlaps(a.output_dir, a.primary));
                assert!(!overlaps(a.header_intake[1], a.utilities[0]));
                assert!(!overlaps(a.empty_prompt, a.empty_intake[0]));
                assert!(!overlaps(a.empty_intake[0], a.output_dir));
                assert!(!overlaps(a.empty_intake[1], a.primary));
                assert!(
                    a.queue.bottom() <= a.inputs.y
                        && a.inputs.bottom() <= a.meter.y
                        && a.meter.bottom() <= a.primary.y
                );
                if (w, h) == (720, 660) {
                    assert!(a.queue.h >= s.px(20) * 5, "queue {} at minimum", a.queue.h);
                }
            }
        }
    }
}
