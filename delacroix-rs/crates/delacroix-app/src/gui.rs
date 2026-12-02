//! The eframe application: a thin top bar, the conversation on the left, the
//! live 3-D space in the middle, Settings on the right when open, developer
//! panels at the bottom only when switched on, and a status line.

use crate::app::AppState;
use crate::{chat, inspector, settings, theme, view};
use eframe::egui::{self, Key, Modifiers, RichText, ViewportCommand};
use std::sync::Arc;

/// The Delacroix desktop application.
pub struct DelacroixApp {
    /// All state (testable without a window).
    pub state: AppState,
}

impl DelacroixApp {
    /// Create the app: apply the theme, greet, and train on the sample.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply(&cc.egui_ctx);
        let mut state = AppState::new(delacroix_core::Config::default());
        let ctx = cc.egui_ctx.clone();
        let waker: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        state.worker.set_waker(Arc::clone(&waker));
        state.replier.set_waker(waker);
        state.start_sample();
        DelacroixApp { state }
    }

    /// An app around existing state, without a native window (for offscreen
    /// rendering; [`DelacroixApp::new`] is the normal start).
    pub fn from_state(state: AppState) -> Self {
        DelacroixApp { state }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let st = &mut self.state;
        ui.horizontal(|ui| {
            let (mark, _) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
            let at = |x, y| mark.min + egui::vec2(x, y);
            let stroke = egui::Stroke::new(3.0, theme::ACCENT);
            for (a, b) in [((2., 23.), (13., 3.)), ((13., 3.), (24., 23.)), ((8., 16.), (18., 16.))] {
                ui.painter().line_segment([at(a.0, a.1), at(b.0, b.1)], stroke);
            }
            ui.label(RichText::new("Delacroix").strong().size(24.0).color(theme::TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let label = if st.settings_open { "Close settings" } else { "Settings" };
                if ui.selectable_label(st.settings_open, label).clicked() {
                    st.settings_open = !st.settings_open;
                }
            });
        });
    }

    fn status_line(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some((f, what)) = &self.state.progress {
                ui.add(egui::ProgressBar::new(*f).desired_width(120.0).corner_radius(0));
                ui.label(what);
            } else {
                ui.add(egui::Label::new(RichText::new(&self.state.status).color(theme::MUTED)).truncate())
                    .on_hover_text(&self.state.status);
            }
        });
    }

    /// F11 toggles fullscreen, Esc leaves it.
    fn keyboard(&mut self, ctx: &egui::Context) {
        let (f11, esc, actual) = ctx.input_mut(|i| {
            (i.consume_key(Modifiers::NONE, Key::F11), i.key_pressed(Key::Escape), i.viewport().fullscreen)
        });
        if let Some(fs) = actual {
            self.state.fullscreen = fs;
        }
        if f11 {
            let fs = self.state.toggle_fullscreen();
            ctx.send_viewport_cmd(ViewportCommand::Fullscreen(fs));
        }
        if esc && self.state.exit_fullscreen() {
            ctx.send_viewport_cmd(ViewportCommand::Fullscreen(false));
        }
    }

    fn windows(&mut self, ctx: &egui::Context) {
        let st = &mut self.state;
        if let Some((name, report)) = &st.known {
            let mut open = true;
            egui::Window::new(format!("Known answer: {name}")).open(&mut open).default_width(560.0).show(ctx, |ui| {
                egui::ScrollArea::vertical().max_height(480.0).show(ui, |ui| {
                    ui.label(RichText::new(report).monospace());
                });
            });
            if !open {
                st.known = None;
            }
        }
    }

    /// Draw one frame of the whole main window.
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.state.clock = ctx.input(|i| i.time);
        self.state.poll();
        self.keyboard(&ctx);
        let bar = egui::Frame::new().fill(theme::RAISED).inner_margin(egui::Margin::symmetric(18, 9));
        egui::Panel::top("top").frame(bar).show(ui, |ui| self.top_bar(ui));
        let line = egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::symmetric(18, 4));
        egui::Panel::bottom("status").frame(line).show(ui, |ui| self.status_line(ui));
        let side = egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::same(16));
        egui::Panel::left("conversation")
            .frame(side)
            .resizable(true)
            .default_size(380.0)
            .min_size(260.0)
            .show(ui, |ui| chat::show(ui, &mut self.state));
        if !self.state.panels.is_empty() {
            egui::Panel::bottom("panels")
                .frame(side)
                .resizable(true)
                .default_size(240.0)
                .min_size(100.0)
                .show(ui, |ui| inspector::show(ui, &mut self.state));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::CANVAS))
            .show(ui, |ui| view::show(ui, &mut self.state));
        if self.state.settings_open {
            let mut open = true;
            egui::Window::new("Settings")
                .open(&mut open)
                .anchor(egui::Align2::RIGHT_TOP, [-12.0, 60.0])
                .default_width(360.0)
                .default_height(560.0)
                .max_height((ctx.content_rect().height() - 120.0).max(180.0))
                .collapsible(false)
                .show(&ctx, |ui| settings::show(ui, &mut self.state));
            self.state.settings_open = open;
        }
        self.windows(&ctx);
        if self.state.live_dirty && !ctx.input(|i| i.pointer.any_down()) {
            self.state.live_dirty = false;
            self.state.sync_live_settings();
        }
        let st = &self.state;
        if st.thinking.animating(st.clock) {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
        if let Some(t) = st.retrain_at.filter(|_| !st.worker.busy()) {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64((t - st.clock).max(0.0)));
        }
    }
}

impl eframe::App for DelacroixApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}
