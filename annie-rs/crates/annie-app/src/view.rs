//! The Galileo space in 3-D, live: ThoughtView built into the main window.
//!
//! Three chosen axes of the space (real or imaginary; every axis is kept, the
//! view only picks three) seen in perspective. Drag to rotate, scroll to
//! zoom, right-drag to pan, double-click to reset. Click a concept to switch
//! it on (Oresme): activation spreads at once and what lights up glows red.
//! While Delacroix thinks, the spreading activation is replayed cycle by cycle,
//! and concepts swinging in Fink's layer glow faintly.

use crate::app::AppState;
use crate::theme;
use eframe::egui::{self, Align2, Color32, FontId, PointerButton, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

/// How the space is looked at.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// Rotation applied to the three chosen axes.
    pub rotation: [[f64; 3]; 3],
    /// Size multiplier (scroll).
    pub zoom: f64,
    /// Pan in screen points.
    pub pan: Vec2,
    /// The axes shown as X, Y, Z (0-based; real axes first, then imaginary).
    pub dims: [usize; 3],
    /// Show concept names.
    pub labels: bool,
    /// Keep turning slowly.
    pub auto_rotate: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            // A slight turn so the third axis is visible from the start.
            rotation: mul(&rot(0, -0.35), &rot(1, 0.55)),
            zoom: 1.0,
            pan: Vec2::ZERO,
            dims: [0, 1, 2],
            labels: true,
            auto_rotate: false,
        }
    }
}

/// Distance from the eye to the centre, in units of the cloud's radius.
const EYE: f64 = 3.2;

fn rot(axis: usize, a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

impl Camera {
    /// Turn about the screen's X (0) or Y (1) axis.
    pub fn rotate(&mut self, axis: usize, angle: f64) {
        self.rotation = mul(&rot(axis, angle), &self.rotation);
    }

    /// Back to the starting view (the chosen axes and labels stay).
    pub fn reset(&mut self) {
        let keep = (self.dims, self.labels, self.auto_rotate);
        *self = Camera::default();
        (self.dims, self.labels, self.auto_rotate) = keep;
    }

    /// The chosen axes, kept inside a space of `dims` axes. The choice
    /// itself is kept, so a later, larger space shows the chosen axes again.
    pub fn shown_dims(&self, dims: usize) -> [usize; 3] {
        self.dims.map(|d| d.min(dims.saturating_sub(1)))
    }

    /// Project a point of the unit cloud: screen position (relative to the
    /// centre, y down, in units of the view's half size) and depth.
    pub fn project(&self, p: [f64; 3]) -> Option<(f64, f64, f64)> {
        let r = &self.rotation;
        let q = [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
        ];
        let depth = EYE - q[2];
        (depth > 0.1).then(|| {
            let persp = EYE / depth;
            (q[0] * persp, -q[1] * persp, depth)
        })
    }
}

/// An axis's name: real axes 1, 2, …; imaginary axes i1, i2, ….
pub fn axis_name(k: usize, real: usize) -> String {
    if k < real {
        format!("{}", k + 1)
    } else {
        format!("i{}", k - real + 1)
    }
}

/// The three chosen axes of every concept, zoomed by one factor so the
/// farthest is at distance 1 (missing axes count as 0). A view transform
/// only: the space itself is untouched and keeps its own origin.
pub fn cloud(rows: &[&[f64]], dims: [usize; 3]) -> Vec<[f64; 3]> {
    let get = |r: &[f64], d: usize| r.get(d).copied().unwrap_or(0.0);
    let mut pts: Vec<[f64; 3]> = rows.iter().map(|r| [get(r, dims[0]), get(r, dims[1]), get(r, dims[2])]).collect();
    let radius = pts.iter().map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()).fold(1e-12, f64::max);
    for p in &mut pts {
        p.iter_mut().for_each(|x| *x /= radius);
    }
    pts
}

/// Which labels to show: take the boxes in priority order and keep each one
/// that overlaps none kept before it. A uniform grid keeps this linear.
pub fn declutter(boxes: &[Rect]) -> Vec<bool> {
    const CELL: f32 = 32.0;
    let mut grid: std::collections::HashMap<(i32, i32), Vec<Rect>> = std::collections::HashMap::new();
    let cells = |b: &Rect| {
        let (x0, y0) = ((b.min.x / CELL).floor() as i32, (b.min.y / CELL).floor() as i32);
        let (x1, y1) = ((b.max.x / CELL).floor() as i32, (b.max.y / CELL).floor() as i32);
        (x0..=x1).flat_map(move |x| (y0..=y1).map(move |y| (x, y)))
    };
    boxes
        .iter()
        .map(|b| {
            let free = cells(b).all(|k| grid.get(&k).is_none_or(|v| v.iter().all(|o| !o.intersects(*b))));
            if free {
                cells(b).for_each(|k| grid.entry(k).or_default().push(*b));
            }
            free
        })
        .collect()
}

/// Draw the view and handle the mouse.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    egui::Frame::new().inner_margin(egui::Margin::symmetric(18, 12)).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading("ThoughtView");
            theme::note(ui, format!("{} concepts", st.engine.vocab().len()));
        });
        theme::note(ui, "Drag to rotate · Scroll to zoom · Click a concept to explore");
        if !st.oresme.selected.is_empty() {
            let engine = std::sync::Arc::clone(&st.engine);
            oresme_strip(ui, st, &engine);
        }
    });
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::CANVAS);
    let engine = std::sync::Arc::clone(&st.engine);
    let d = engine.dynamics();
    let n = d.n();
    if n == 0 {
        let msg = if st.worker.busy() { "Learning…" } else { "Nothing learned yet. Load training text in Settings." };
        painter.text(rect.center(), Align2::CENTER_CENTER, msg, FontId::proportional(14.0), theme::MUTED);
        return;
    }
    let shown = st.camera.shown_dims(d.dims());

    // Mouse: rotate, pan, zoom, reset.
    let cam = &mut st.camera;
    if response.dragged_by(PointerButton::Primary) {
        let delta = response.drag_delta();
        cam.rotate(1, delta.x as f64 * 0.008);
        cam.rotate(0, delta.y as f64 * 0.008);
    }
    if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle) {
        cam.pan += response.drag_delta();
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            cam.zoom = (cam.zoom * (scroll as f64 * 0.0015).exp()).clamp(0.15, 60.0);
        }
    }
    if response.double_clicked() {
        cam.reset();
    }
    if cam.auto_rotate {
        let dt = ui.input(|i| i.stable_dt).min(0.1) as f64;
        cam.rotate(1, 0.35 * dt);
        ui.ctx().request_repaint();
    }

    // Positions: gliding after a `test` command, else the current ones.
    let pts =
        if let Some((g, f)) = st.thinking.glide_frame(st.clock).filter(|(g, _)| g.from.len() == n && g.to.len() == n) {
            // Only interpolate the three displayed coordinates. The measured map keeps every axis.
            let projected: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    shown.map(|k| {
                        let x = g.from[i].get(k).copied().unwrap_or_default();
                        let y = g.to[i].get(k).copied().unwrap_or_default();
                        x + (y - x) * f
                    })
                })
                .collect();
            cloud(&projected.iter().map(|p| p.as_slice()).collect::<Vec<_>>(), [0, 1, 2])
        } else {
            cloud(&(0..n).map(|i| d.current.row(i)).collect::<Vec<_>>(), shown)
        };
    let px = rect.width().min(rect.height()) as f64 * 0.42 * st.camera.zoom;
    let centre = rect.center() + st.camera.pan;
    let to_screen = |x: f64, y: f64| centre + Vec2::new((x * px) as f32, (y * px) as f32);
    let projected: Vec<Option<(Pos2, f64)>> =
        pts.iter().map(|&p| st.camera.project(p).map(|(x, y, depth)| (to_screen(x, y), depth))).collect();

    // Click: switch the nearest concept on or off.
    // Only when the canvas itself is under the pointer (not a window over it).
    let hover = response.hover_pos();
    let nearest = |at: Pos2| {
        (0..n)
            .filter_map(|i| projected[i].map(|(p, _)| (i, p.distance(at))))
            .filter(|&(_, dist)| dist < 10.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };
    let hovered = hover.and_then(nearest);
    if response.clicked() {
        if let Some(i) = response.interact_pointer_pos().and_then(nearest) {
            let spread = st.oresme.toggle(i as u32, &engine);
            st.thinking.spread = None;
            if let Some(s) = spread {
                st.thinking.think(s, st.clock);
            }
        }
    }

    // What is lit: the replay of a thought, else Oresme's spread.
    let live = st.thinking.activation(st.clock).map(|(a, _)| a).filter(|a| a.len() == n);
    let levels: Vec<f32> = (0..n).map(|i| live.as_ref().map_or_else(|| st.oresme.level(i), |a| a[i])).collect();
    let lit = |i: usize| levels[i];
    let picked: Vec<u32> = st
        .last
        .as_ref()
        .map(|r| r.selected.iter().map(|&(i, _)| i).chain(r.highlight.iter().copied()).collect())
        .unwrap_or_default();

    draw_axes(&painter, &st.camera, shown, &to_screen, d.real_dims());
    draw_links(&painter, &projected, n, &lit, &engine.model().w);

    // Points, farthest first, as small squares (ThoughtView's cubes).
    let mut order: Vec<usize> = (0..n).filter(|&i| projected[i].is_some()).collect();
    order.sort_by(|&a, &b| {
        let (da, db) = (projected[a].map_or(0.0, |p| p.1), projected[b].map_or(0.0, |p| p.1));
        db.total_cmp(&da).then(a.cmp(&b))
    });
    let (near, far) = order.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &i| {
        let depth = projected[i].map_or(0.0, |p| p.1);
        (lo.min(depth), hi.max(depth))
    });
    let mut mesh = egui::Mesh::default();
    for &i in &order {
        let Some((p, depth)) = projected[i] else { continue };
        let t = if far > near { ((depth - near) / (far - near)) as f32 } else { 0.0 };
        let persp = (EYE / depth) as f32;
        let a = lit(i).clamp(0.0, 1.0);
        let on = st.oresme.selected.contains(&(i as u32));
        let hot = picked.contains(&(i as u32));
        if a > 0.02 || on {
            let r = (2.5 + 5.0 * a.max(on as u8 as f32 * 0.8)) * persp;
            painter.rect_filled(
                Rect::from_center_size(p, Vec2::splat(4.0 * r)),
                0.0,
                theme::accent_alpha((50.0 * a) as u8),
            );
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(2.0 * r)), theme::ACCENT);
        } else {
            let base = theme::DIM.lerp_to_gamma(Color32::from_rgb(0x32, 0x33, 0x37), 0.75 * t);
            let color = if hot {
                theme::ACCENT
            } else {
                base
            };
            let r = if hot { 2.4 } else { 1.6 } * persp;
            mesh.add_colored_rect(Rect::from_center_size(p, Vec2::splat(2.0 * r)), color);
        }
    }
    painter.add(egui::Shape::mesh(mesh));

    // Labels: switched-on, then lit and picked, then the nearest.
    if st.camera.labels {
        let mut first: Vec<usize> = st.oresme.selected.iter().map(|&i| i as usize).collect();
        let mut hot: Vec<usize> = (0..n).filter(|&i| lit(i) > 0.05 || picked.contains(&(i as u32))).collect();
        hot.sort_by(|&a, &b| lit(b).total_cmp(&lit(a)).then(a.cmp(&b)));
        first.extend(hot);
        first.extend(order.iter().rev());
        let mut seen = vec![false; n];
        first
            .retain(|&i| projected[i].is_some_and(|(p, _)| rect.contains(p)) && !std::mem::replace(&mut seen[i], true));
        first.truncate(500);
        let words = engine.vocab().words();
        let font = FontId::proportional(13.0);
        let galleys: Vec<_> = first
            .iter()
            .map(|&i| {
                let color = if st.oresme.selected.contains(&(i as u32)) {
                    theme::TEXT
                } else if lit(i) > 0.05 || picked.contains(&(i as u32)) {
                    theme::ACCENT
                } else {
                    theme::MUTED
                };
                painter.layout_no_wrap(words[i].clone(), font.clone(), color)
            })
            .collect();
        let boxes: Vec<Rect> = first
            .iter()
            .zip(&galleys)
            .map(|(&i, g)| {
                let p = projected[i].expect("kept only projected").0;
                Rect::from_min_size(p + Vec2::new(5.0, -g.size().y / 2.0), g.size())
            })
            .collect();
        for ((b, g), keep) in boxes.iter().zip(galleys).zip(declutter(&boxes)) {
            if keep {
                painter.galley(b.min, g, theme::TEXT);
            }
        }
    }
    if let Some(i) = hovered {
        let (p, _) = projected[i].expect("hovered points are projected");
        let g =
            painter.layout_no_wrap(engine.vocab().word(i as u32).to_string(), FontId::proportional(12.5), theme::TEXT);
        let b = Rect::from_min_size(p + Vec2::new(8.0, -g.size().y - 6.0), g.size()).expand(3.0);
        painter.rect_filled(b, 0.0, theme::RAISED);
        painter.rect_stroke(b, 0.0, Stroke::new(1.0, theme::ACCENT), StrokeKind::Inside);
        painter.galley(b.min + Vec2::splat(3.0), g, theme::TEXT);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
}

/// The three axes through the space's origin, named at their ends.
fn draw_axes(
    painter: &egui::Painter,
    cam: &Camera,
    dims: [usize; 3],
    to_screen: &dyn Fn(f64, f64) -> Pos2,
    real: usize,
) {
    // A reference plane in view coordinates makes depth visible during rotation.
    for tick in -4..=4 {
        let t = f64::from(tick) * 0.25;
        for (a, b) in [([t, 0.0, -1.0], [t, 0.0, 1.0]), ([-1.0, 0.0, t], [1.0, 0.0, t])] {
            if let (Some(a), Some(b)) = (cam.project(a), cam.project(b)) {
                painter
                    .line_segment([to_screen(a.0, a.1), to_screen(b.0, b.1)], Stroke::new(1.0, Color32::from_gray(34)));
            }
        }
    }
    let o = cam.project([0.0, 0.0, 0.0]);
    for (a, &dim) in dims.iter().enumerate() {
        let mut tip = [0.0; 3];
        tip[a] = 1.05;
        let mut tail = [0.0; 3];
        tail[a] = -1.05;
        if let (Some(t), Some(b)) = (cam.project(tip), cam.project(tail)) {
            let (pt, pb) = (to_screen(t.0, t.1), to_screen(b.0, b.1));
            painter.line_segment([pb, pt], Stroke::new(1.0, Color32::from_rgb(0x2c, 0x2d, 0x31)));
            let color = if dim < real { theme::MUTED } else { theme::ACCENT_DARK };
            painter.text(pt, Align2::CENTER_CENTER, axis_name(dim, real), FontId::proportional(11.0), color);
        }
    }
    if let Some(o) = o {
        painter.rect_filled(Rect::from_center_size(to_screen(o.0, o.1), Vec2::splat(3.0)), 0.0, theme::BORDER);
    }
}

/// Links brighten as they carry activation: `W_ij · a_i · a_j`.
fn draw_links(
    painter: &egui::Painter,
    projected: &[Option<(Pos2, f64)>],
    n: usize,
    lit: &dyn Fn(usize) -> f32,
    w: &annie_core::mat::Mat32,
) {
    let mut hot: Vec<usize> = (0..n).filter(|&i| lit(i) > 0.02 && projected[i].is_some()).collect();
    hot.sort_by(|&x, &y| lit(y).total_cmp(&lit(x)).then(x.cmp(&y)));
    hot.truncate(30);
    let mut links = Vec::new();
    for (k, &i) in hot.iter().enumerate() {
        for &j in &hot[k + 1..] {
            let s = w.get(i, j) * lit(i) * lit(j);
            if s > 0.0 {
                links.push((i, j, s));
            }
        }
    }
    let max = links.iter().map(|l| l.2).fold(0.0f32, f32::max);
    for (i, j, s) in links {
        let t = (s / max).sqrt();
        let (a, b) = (projected[i].expect("hot").0, projected[j].expect("hot").0);
        painter.line_segment([a, b], Stroke::new(0.5 + 1.5 * t, theme::accent_alpha((20.0 + 150.0 * t) as u8)));
    }
}

/// Oresme across the top of the view: what is switched on and what it lights up.
fn oresme_strip(ui: &mut egui::Ui, st: &mut AppState, engine: &annie_core::Engine) {
    if st.oresme.selected.is_empty() {
        if st.thinking.spread.is_some() || st.last.as_ref().is_some_and(|r| !r.highlight.is_empty()) {
            if ui.button("Clear highlights").clicked() {
                st.thinking.spread = None;
                st.last = None;
            }
        }
        return;
    }
    let v = engine.vocab();
    let on: Vec<&str> = st.oresme.selected.iter().map(|&i| v.word(i)).collect();
    let lit: Vec<String> = st.oresme.output.iter().take(6).map(|&(i, _)| v.word(i).to_owned()).collect();
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Selected").small().strong().color(theme::ACCENT));
        ui.add(egui::Label::new(egui::RichText::new(on.join(", ")).color(theme::TEXT)).truncate());
        ui.label(egui::RichText::new("→").color(theme::MUTED));
        let shown = if lit.is_empty() { "nothing else lights up".to_string() } else { lit.join(" · ") };
        ui.label(egui::RichText::new(shown).color(theme::ACCENT));
    });
    let (mut follow, mut clear) = (false, false);
    ui.horizontal(|ui| {
        follow = ui
            .add_enabled(!st.oresme.output.is_empty(), egui::Button::new("Explore related"))
            .on_hover_text("Feed what lit up back in as the new input")
            .clicked();
        clear = ui.button("Clear selection").clicked();
    });
    if follow {
        if let Some(s) = st.oresme.follow(engine) {
            st.thinking.think(s, st.clock);
        }
    }
    if clear {
        st.oresme.clear();
        st.thinking.spread = None;
        st.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_keeps_the_origin_and_fits_the_unit_ball() {
        let rows: Vec<Vec<f64>> = vec![vec![2.0, 0.0, 0.0, 9.0], vec![0.0, -4.0, 0.0, 1.0], vec![1.0, 1.0, 1.0, 0.0]];
        let refs: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
        let c = cloud(&refs, [0, 1, 2]);
        assert_eq!(c[1], [0.0, -1.0, 0.0], "the farthest point is at distance 1, origin kept");
        assert_eq!(c[0], [0.5, 0.0, 0.0]);
        let c = cloud(&refs, [3, 0, 7]);
        let r = 85f64.sqrt();
        assert_eq!(c[0], [9.0 / r, 2.0 / r, 0.0], "a missing axis counts as 0");
    }

    #[test]
    fn projection_is_perspective_and_rotation_turns() {
        let mut cam = Camera { rotation: rot(0, 0.0), ..Camera::default() };
        let (x, y, depth) = cam.project([0.0, 0.0, 0.0]).unwrap();
        assert_eq!((x, y, depth), (0.0, 0.0, EYE));
        let near = cam.project([0.5, 0.0, 1.0]).unwrap();
        let far = cam.project([0.5, 0.0, -1.0]).unwrap();
        assert!(near.0 > far.0 && near.2 < far.2, "nearer points spread wider");
        cam.rotate(1, std::f64::consts::FRAC_PI_2);
        let turned = cam.project([1.0, 0.0, 0.0]).unwrap();
        assert!(turned.0.abs() < 1e-12, "a quarter turn about Y sends X into depth");
        assert_eq!(axis_name(0, 2), "1");
        assert_eq!(axis_name(3, 2), "i2");
    }

    #[test]
    fn declutter_keeps_the_first_and_drops_overlaps() {
        let r = |x: f32| Rect::from_min_size(Pos2::new(x, 0.0), Vec2::new(40.0, 12.0));
        assert_eq!(declutter(&[r(0.0), r(20.0), r(60.0)]), vec![true, false, true]);
    }

    #[test]
    fn reset_keeps_the_chosen_axes() {
        let mut cam = Camera { dims: [2, 0, 5], zoom: 7.0, ..Camera::default() };
        cam.reset();
        assert_eq!((cam.dims, cam.zoom), ([2, 0, 5], 1.0));
        assert_eq!(cam.shown_dims(3), [2, 0, 2], "a smaller space shows its last axis");
        assert_eq!(cam.dims, [2, 0, 5], "and the choice comes back with a larger one");
    }
}
