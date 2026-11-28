//! The canvas interaction state machine.
//!
//! Pointer-down decides the action, pointer-move updates a preview, and
//! pointer-up commits exactly one undoable edit. Tentative geometry lives in
//! the [`ToolState`] and never in the document until release.

use std::time::{Duration, Instant};

use liminalkit_shell::MouseButton;

use crate::annotation::commands::{Annotation, Edit, PageDoc, new_annotation_id};
use crate::annotation::geometry::{Box2, DragLimits, Handle, Point, apply_drag, apply_edge_drag};
use crate::annotation::labels::FIGURE;

const DOUBLE_CLICK: Duration = Duration::from_millis(500);

use super::hit_test::pick;
use super::pointer::{PointerEvent, PointerPhase};
use super::viewport::{CanvasRect, ViewTransform, ZoomMode, pan_grid};

#[derive(Clone, Debug, PartialEq)]
pub enum ToolState {
    Idle,
    Drawing {
        class_id: u8,
        origin: Point,
        current: Point,
    },
    Editing {
        annotation_id: String,
        handle: Handle,
        original: Box2,
        pointer_start: Point,
        screen_start: Point,
        preview: Box2,
        dragging: bool,
    },
    Panning {
        button: MouseButton,
        screen_start: Point,
        original_origin: Point,
    },
}

// All in physical screen pixels (the settings' hit_slop is logical and scaled).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub slop: f64,
    pub drag_threshold: f64,
    pub min_draw: f64,
    pub min_size: f64,
}

impl Params {
    pub fn for_dpi(scale_factor: f64, slop_logical: f64) -> Params {
        Params {
            slop: slop_logical * scale_factor,
            drag_threshold: 3.0 * scale_factor,
            min_draw: 3.0 * scale_factor,
            min_size: 3.0 * scale_factor,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub edited: bool,
    pub view_changed: bool,
    pub redraw: bool,
}

impl Outcome {
    pub fn merge(&mut self, o: Outcome) {
        self.edited |= o.edited;
        self.view_changed |= o.view_changed;
        self.redraw |= o.redraw;
    }
}

#[derive(Debug)]
pub struct Editor {
    pub state: ToolState,
    pub selected: Option<String>,
    pub active_class: u8,
    pub hover: Option<(String, Handle)>,
    pub space_held: bool,
    pub show_outlines: bool,
    pub zoom_mode: ZoomMode,
    pub params: Params,
    pub pointer: Point,
    last_click: Option<(String, Point, Instant)>,
}

impl Editor {
    pub fn new(params: Params) -> Editor {
        Editor {
            state: ToolState::Idle,
            selected: None,
            active_class: 0,
            hover: None,
            space_held: false,
            show_outlines: true,
            zoom_mode: ZoomMode::Fit,
            params,
            pointer: Point::default(),
            last_click: None,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.state != ToolState::Idle
    }

    pub fn reset_for_page(&mut self) {
        self.state = ToolState::Idle;
        self.selected = None;
        self.hover = None;
        self.last_click = None;
    }

    fn clicked(&mut self, id: &str, screen: Point, doc: &mut PageDoc) -> bool {
        let reach = self.params.drag_threshold.max(self.params.slop);
        let double = self.last_click.take().is_some_and(|(prev, at, when)| {
            prev == id
                && when.elapsed() <= DOUBLE_CLICK
                && (screen.x - at.x).hypot(screen.y - at.y) <= reach
        });
        if !double {
            self.last_click = Some((id.to_owned(), screen, Instant::now()));
            return false;
        }
        let Some(before) = doc.get(id).cloned() else {
            return false;
        };
        let page = Box2 {
            x0: 0.0,
            y0: 0.0,
            x1: doc.width,
            y1: doc.height,
        };
        if before.class_id != FIGURE || before.bbox == page {
            return false;
        }
        let mut after = before.clone();
        after.bbox = page;
        doc.apply(Edit::Modify { before, after })
    }

    fn limits(&self, doc: &PageDoc, view: &ViewTransform) -> DragLimits {
        DragLimits {
            min_size: (self.params.min_size / view.scale).max(1.0),
            bounds_w: doc.width,
            bounds_h: doc.height,
        }
    }

    pub fn preview_for(&self, id: &str) -> Option<Box2> {
        match &self.state {
            ToolState::Editing {
                annotation_id,
                preview,
                ..
            } if annotation_id == id => Some(*preview),
            _ => None,
        }
    }

    pub fn drawing_box(&self, doc: &PageDoc) -> Option<(u8, Box2)> {
        match &self.state {
            ToolState::Drawing {
                class_id,
                origin,
                current,
            } => Some((
                *class_id,
                Box2::from_corners(*origin, *current).clamp_to(doc.width, doc.height),
            )),
            _ => None,
        }
    }

    pub fn pointer(
        &mut self,
        ev: &PointerEvent,
        doc: &mut PageDoc,
        view: &mut ViewTransform,
        canvas: CanvasRect,
        image_ok: bool,
    ) -> Outcome {
        let screen = Point::new(ev.position.0, ev.position.1);
        self.pointer = screen;
        match ev.phase {
            PointerPhase::Down => self.pointer_down(ev, doc, view, image_ok),
            PointerPhase::Move => self.pointer_move(ev, doc, view, canvas, image_ok),
            PointerPhase::Up => self.pointer_up(ev, doc, view),
            PointerPhase::Cancel => {
                let mut out = Outcome::default();
                if self.cancel() {
                    out.redraw = true;
                }
                out
            }
        }
    }

    fn pointer_down(
        &mut self,
        ev: &PointerEvent,
        doc: &mut PageDoc,
        view: &mut ViewTransform,
        image_ok: bool,
    ) -> Outcome {
        let screen = Point::new(ev.position.0, ev.position.1);
        let mut out = Outcome::default();
        if self.state != ToolState::Idle {
            return out;
        }
        let button = ev.button.unwrap_or(MouseButton::Left);
        let pan = button == MouseButton::Middle || (button == MouseButton::Left && self.space_held);
        if pan {
            self.state = ToolState::Panning {
                button,
                screen_start: screen,
                // On the pan grid, every later origin is the grid origin plus whole pixels exactly (keeps scroll_page bit-exact).
                original_origin: Point::new(pan_grid(view.origin.x), pan_grid(view.origin.y)),
            };
            return out;
        }
        if button != MouseButton::Left || !image_ok {
            return out;
        }
        let image_pt = view.screen_to_image(screen);
        let hit = if self.show_outlines && !ev.modifiers.shift {
            pick(
                &doc.annotations,
                self.selected.as_deref(),
                view,
                screen,
                self.params.slop,
            )
        } else {
            None
        };
        match hit {
            Some(hit) => {
                let a = &doc.annotations[hit.index];
                if self.selected.as_deref() != Some(a.id.as_str()) {
                    out.redraw = true;
                }
                self.selected = Some(a.id.clone());
                self.state = ToolState::Editing {
                    annotation_id: a.id.clone(),
                    handle: hit.handle,
                    original: a.bbox,
                    pointer_start: image_pt,
                    screen_start: screen,
                    preview: a.bbox,
                    dragging: false,
                };
            }
            None => {
                if self.selected.take().is_some() {
                    out.redraw = true;
                }
                let p = Point::new(
                    image_pt.x.clamp(0.0, doc.width),
                    image_pt.y.clamp(0.0, doc.height),
                );
                self.state = ToolState::Drawing {
                    class_id: self.active_class,
                    origin: p,
                    current: p,
                };
            }
        }
        out
    }

    fn pointer_move(
        &mut self,
        ev: &PointerEvent,
        doc: &mut PageDoc,
        view: &mut ViewTransform,
        canvas: CanvasRect,
        image_ok: bool,
    ) -> Outcome {
        let screen = Point::new(ev.position.0, ev.position.1);
        let mut out = Outcome::default();
        let limits = self.limits(doc, view);
        match &mut self.state {
            ToolState::Idle => {
                let hover = if self.show_outlines && image_ok && canvas.contains(screen) {
                    pick(
                        &doc.annotations,
                        self.selected.as_deref(),
                        view,
                        screen,
                        self.params.slop,
                    )
                    .map(|h| (doc.annotations[h.index].id.clone(), h.handle))
                } else {
                    None
                };
                if hover != self.hover {
                    self.hover = hover;
                    out.redraw = true;
                }
            }
            ToolState::Drawing { current, .. } => {
                *current = view.screen_to_image(screen);
                out.redraw = true;
            }
            ToolState::Editing {
                handle,
                original,
                pointer_start,
                screen_start,
                preview,
                dragging,
                ..
            } => {
                if !*dragging {
                    let d = ((screen.x - screen_start.x).powi(2)
                        + (screen.y - screen_start.y).powi(2))
                    .sqrt();
                    if d >= self.params.drag_threshold {
                        *dragging = true;
                    }
                }
                if *dragging {
                    let now = view.screen_to_image(screen);
                    let delta = Point::new(now.x - pointer_start.x, now.y - pointer_start.y);
                    let next = if ev.modifiers.alt && handle.is_corner() {
                        let axis_x = delta.x.abs() >= delta.y.abs();
                        apply_edge_drag(*original, *handle, delta, axis_x, limits)
                    } else {
                        apply_drag(*original, *handle, delta, limits)
                    };
                    if next != *preview {
                        *preview = next;
                        out.redraw = true;
                    }
                }
            }
            ToolState::Panning {
                screen_start,
                original_origin,
                ..
            } => {
                view.origin = Point::new(
                    original_origin.x + screen.x - screen_start.x,
                    original_origin.y + screen.y - screen_start.y,
                );
                view.constrain(canvas, doc.width, doc.height, 64.0);
                self.zoom_mode = ZoomMode::Free;
                out.view_changed = true;
                out.redraw = true;
            }
        }
        out
    }

    fn pointer_up(
        &mut self,
        ev: &PointerEvent,
        doc: &mut PageDoc,
        view: &mut ViewTransform,
    ) -> Outcome {
        let screen = Point::new(ev.position.0, ev.position.1);
        let mut out = Outcome::default();
        let state = std::mem::replace(&mut self.state, ToolState::Idle);
        match state {
            ToolState::Drawing {
                class_id, origin, ..
            } => {
                self.last_click = None;
                // The release position is authoritative even if no move arrived.
                let current = view.screen_to_image(screen);
                let b = Box2::from_corners(origin, current).clamp_to(doc.width, doc.height);
                let min = self.params.min_draw / view.scale;
                if b.width() >= min && b.height() >= min {
                    let ann = Annotation {
                        id: new_annotation_id(),
                        class_id,
                        bbox: b,
                        is_ignore: false,
                        provenance_json: None,
                    };
                    self.selected = Some(ann.id.clone());
                    let index = doc.annotations.len();
                    out.edited = doc.apply(Edit::Add { index, ann });
                }
                out.redraw = true;
            }
            ToolState::Editing {
                annotation_id,
                handle,
                original,
                pointer_start,
                screen_start,
                dragging,
                ..
            } => {
                let travel = ((screen.x - screen_start.x).powi(2)
                    + (screen.y - screen_start.y).powi(2))
                .sqrt();
                if dragging || travel >= self.params.drag_threshold {
                    self.last_click = None;
                    let now = view.screen_to_image(screen);
                    let delta = Point::new(now.x - pointer_start.x, now.y - pointer_start.y);
                    let limits = self.limits(doc, view);
                    let finalb = if ev.modifiers.alt && handle.is_corner() {
                        let axis_x = delta.x.abs() >= delta.y.abs();
                        apply_edge_drag(original, handle, delta, axis_x, limits)
                    } else {
                        apply_drag(original, handle, delta, limits)
                    };
                    if let Some(before) = doc.get(&annotation_id).cloned() {
                        let mut after = before.clone();
                        after.bbox = finalb;
                        out.edited = doc.apply(Edit::Modify { before, after });
                    }
                } else {
                    out.edited = self.clicked(&annotation_id, screen, doc);
                }
                out.redraw = true;
            }
            ToolState::Panning { .. } | ToolState::Idle => {}
        }
        out
    }

    pub fn cancel(&mut self) -> bool {
        let was_busy = self.state != ToolState::Idle;
        self.state = ToolState::Idle;
        was_busy
    }

    pub fn choose_class(&mut self, class_id: u8, doc: &mut PageDoc) -> Outcome {
        let mut out = Outcome {
            redraw: true,
            ..Outcome::default()
        };
        self.active_class = class_id;
        if let ToolState::Drawing { class_id: c, .. } = &mut self.state {
            *c = class_id;
        }
        if let Some(id) = &self.selected {
            if let Some(before) = doc.get(id).cloned() {
                let mut after = before.clone();
                after.class_id = class_id;
                out.edited = doc.apply(Edit::Modify { before, after });
            }
        }
        out
    }

    pub fn delete_selected(&mut self, doc: &mut PageDoc) -> Outcome {
        let mut out = Outcome::default();
        if self.is_busy() {
            return out;
        }
        if let Some(id) = self.selected.take() {
            if let Some(index) = doc.index_of(&id) {
                let ann = doc.annotations[index].clone();
                out.edited = doc.apply(Edit::Remove { index, ann });
                out.redraw = true;
            }
        }
        self.hover = None;
        out
    }

    pub fn toggle_ignore(&mut self, doc: &mut PageDoc) -> Outcome {
        let mut out = Outcome::default();
        if let Some(id) = &self.selected {
            if let Some(before) = doc.get(id).cloned() {
                let mut after = before.clone();
                after.is_ignore = !after.is_ignore;
                out.edited = doc.apply(Edit::Modify { before, after });
                out.redraw = true;
            }
        }
        out
    }

    pub fn cycle_selection(&mut self, doc: &PageDoc, forward: bool) -> Outcome {
        if doc.annotations.is_empty() || self.is_busy() {
            return Outcome::default();
        }
        let mut order: Vec<usize> = (0..doc.annotations.len()).collect();
        order.sort_by(|&a, &b| {
            let (pa, pb) = (&doc.annotations[a].bbox, &doc.annotations[b].bbox);
            pa.y0.total_cmp(&pb.y0).then(pa.x0.total_cmp(&pb.x0))
        });
        let cur = self
            .selected
            .as_ref()
            .and_then(|id| order.iter().position(|&i| &doc.annotations[i].id == id));
        let n = order.len();
        let next = match (cur, forward) {
            (None, true) => 0,
            (None, false) => n - 1,
            (Some(c), true) => (c + 1) % n,
            (Some(c), false) => (c + n - 1) % n,
        };
        self.selected = Some(doc.annotations[order[next]].id.clone());
        Outcome {
            redraw: true,
            ..Outcome::default()
        }
    }

    pub fn nudge(&mut self, doc: &mut PageDoc, dx: f64, dy: f64, resize: bool) -> Outcome {
        let mut out = Outcome::default();
        if self.is_busy() {
            return out;
        }
        let Some(id) = &self.selected else { return out };
        let Some(before) = doc.get(id).cloned() else {
            return out;
        };
        let limits = DragLimits {
            min_size: 1.0,
            bounds_w: doc.width,
            bounds_h: doc.height,
        };
        let handle = if resize {
            Handle::BottomRight
        } else {
            Handle::Move
        };
        let mut after = before.clone();
        after.bbox = apply_drag(before.bbox, handle, Point::new(dx, dy), limits);
        out.edited = doc.apply(Edit::Modify { before, after });
        out.redraw = true;
        out
    }

    pub fn reconcile(&mut self, doc: &PageDoc) {
        if let Some(id) = &self.selected {
            if doc.index_of(id).is_none() {
                self.selected = None;
            }
        }
        if let Some((id, _)) = &self.hover {
            if doc.index_of(id).is_none() {
                self.hover = None;
            }
        }
        if let ToolState::Editing { annotation_id, .. } = &self.state {
            if doc.index_of(annotation_id).is_none() {
                self.state = ToolState::Idle;
            }
        }
    }
}
