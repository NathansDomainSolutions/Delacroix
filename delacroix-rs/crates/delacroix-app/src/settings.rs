//! The Settings panel: training data, the model, the view, files, and the
//! advanced (developer) options, which are hidden until opened.

use crate::app::{training_ram_gb, AppState, Tab, MIN_NEURONS};
use crate::inspector::TABS;
use crate::theme;
use crate::view::axis_name;
use delacroix_core::Tag;
use eframe::egui::{self, RichText, ViewportCommand};

fn text_files() -> rfd::FileDialog {
    rfd::FileDialog::new().add_filter("Text", &["txt", "md", "docx"])
}

/// The Settings panel's contents.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.add_enabled_ui(!st.worker.busy(), |ui| training_data(ui, st));
        view(ui, st);
        files(ui, st);
        advanced(ui, st);
        ui.add_space(12.0);
    });
}

fn training_data(ui: &mut egui::Ui, st: &mut AppState) {
    theme::section(ui, "Training data");
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Import text…")
            .on_hover_text("Books, articles, notes (.txt, .md, .docx). Delacroix learns which words go together and the word order it speaks with.")
            .clicked()
        {
            if let Some(paths) = text_files().pick_files() {
                st.load_paths(paths, Tag::Text);
            }
        }
        if ui
            .button("Import a speaker…")
            .on_hover_text("One file per person, named after them (Mom.txt). Mom@3.txt counts three times as much.")
            .clicked()
        {
            if let Some(paths) = text_files().pick_files() {
                st.load_paths(paths, Tag::Other);
            }
        }
    });
    let mut remove = None;
    for (k, d) in st.documents.iter().enumerate() {
        ui.horizontal(|ui| {
            let kind = match d.tag {
                Tag::Text => "text",
                Tag::Author => "you",
                Tag::Other => "other",
            };
            let name = if crate::app::is_sample(d) { format!("{} (built-in sample)", d.name) } else { d.name.clone() };
            if ui.small_button("×").on_hover_text("Forget this and relearn").clicked() {
                remove = Some(k);
            }
            ui.label(RichText::new(kind).small().color(theme::MUTED));
            ui.label(name);
        });
    }
    if let Some(k) = remove {
        st.documents.remove(k);
        if st.documents.is_empty() {
            st.reset();
        } else {
            st.train();
        }
    }
    if ui
        .add_enabled(
            !st.replier.busy(),
            egui::Checkbox::new(&mut st.config.learn_from_chat, "Learn from the conversation"),
        )
        .changed()
    {
        st.sync_live_settings();
    }
    theme::note(ui, "Imported files are learned automatically.");
}

fn model(ui: &mut egui::Ui, st: &mut AppState) {
    theme::section(ui, "Model");
    ui.horizontal(|ui| {
        ui.label("Neurons");
        let mut neurons = st.config.max_neurons;
        if ui.add(egui::DragValue::new(&mut neurons).range(MIN_NEURONS..=usize::MAX).speed(10.0)).changed() {
            st.set_neurons(neurons);
        }
        let gb = training_ram_gb(st.config.max_neurons);
        let need = if gb >= 1.0 { format!("{gb:.1} GB") } else { format!("{:.0} MB", (gb * 1000.0).max(1.0)) };
        ui.label(RichText::new(format!("≈ {need} to train")).small().color(theme::MUTED));
    });
    theme::note(ui, "How many of the most frequent words become neurons. More keeps more of the text; memory grows with the square.");
    let mut on = st.config.use_self;
    if ui.checkbox(&mut on, "SELF concept").changed() {
        st.set_use_self(on);
    }
    theme::note(ui, "\u{201c}I\u{201d} in your writing and \u{201c}you\u{201d} from significant others become one concept, SELF, which messages and people can move.");
}

fn view(ui: &mut egui::Ui, st: &mut AppState) {
    theme::section(ui, "View");
    let mut fs = st.fullscreen;
    if ui.checkbox(&mut fs, "Fullscreen (F11)").changed() {
        st.fullscreen = fs;
        ui.ctx().send_viewport_cmd(ViewportCommand::Fullscreen(fs));
    }
    ui.checkbox(&mut st.camera.labels, "Concept names");
    ui.checkbox(&mut st.camera.auto_rotate, "Turn slowly");
    let (dims, real) = (st.engine.dynamics().dims(), st.engine.dynamics().real_dims());
    ui.horizontal(|ui| {
        ui.label("Axes");
        for (a, name) in ["x", "y", "z"].iter().enumerate() {
            let mut chosen = st.camera.dims[a];
            // The axis drawn now; a choice beyond this space returns on a larger one.
            let shown = st.camera.shown_dims(dims)[a];
            egui::ComboBox::from_id_salt(format!("axis_{a}"))
                .selected_text(format!("{name} {}", axis_name(shown, real)))
                .width(64.0)
                .show_ui(ui, |ui| {
                    for k in 0..dims {
                        ui.selectable_value(&mut chosen, k, axis_name(k, real));
                    }
                });
            st.camera.dims[a] = chosen;
        }
    });
    theme::note(ui, "Real axes are 1, 2, …; imaginary axes i1, i2, …. Every axis is kept; the view shows three.");
    if ui.button("Reset view").clicked() {
        st.camera.reset();
    }
}

fn files(ui: &mut egui::Ui, st: &mut AppState) {
    theme::section(ui, "File");
    ui.horizontal_wrapped(|ui| {
        if ui.button("Save state…").clicked() {
            let dialog = rfd::FileDialog::new().add_filter("Delacroix state", &["delacroix"]).set_file_name("state.delacroix");
            if let Some(p) = dialog.save_file() {
                st.save_state(&p);
            }
        }
        if ui.button("Load state…").clicked() {
            if let Some(p) = rfd::FileDialog::new().add_filter("Delacroix state", &["delacroix", "annie", "galileo"]).pick_file() {
                st.load_state(&p);
            }
        }
        if ui.button("Export .crd…").on_hover_text("The space as a ThoughtView coordinate file").clicked() {
            let dialog = rfd::FileDialog::new().add_filter("ThoughtView", &["crd"]).set_file_name("delacroix.crd");
            if let Some(p) = dialog.save_file() {
                st.export_crd(&p);
            }
        }
    });
    if ui.button(RichText::new("Reset (forget everything)").color(theme::ACCENT)).clicked() {
        st.reset();
    }
}

fn advanced(ui: &mut egui::Ui, st: &mut AppState) {
    ui.add_space(6.0);
    egui::CollapsingHeader::new(RichText::new("ADVANCED (DEVELOPER)").small().strong().color(theme::MUTED))
        .id_salt("advanced")
        .default_open(false)
        .show(ui, |ui| {
            theme::note(ui, st.summary());
            model(ui, st);
            ui.label(RichText::new("Panels").strong());
            ui.horizontal_wrapped(|ui| {
                for (tab, name) in TABS {
                    let mut on = st.panels.contains(&tab);
                    if ui.checkbox(&mut on, name).changed() {
                        if on {
                            st.panels.insert(tab);
                            st.tab = tab;
                        } else {
                            st.panels.remove(&tab);
                        }
                    }
                }
            });
            if !st.panels.is_empty() && ui.small_button("Hide all panels").clicked() {
                st.panels.clear();
                st.tab = Tab::default();
            }
            ui.checkbox(&mut st.notes, "System notes in the conversation");
            ui.separator();
            ui.separator();
            ui.label(RichText::new("Oresme").strong());
            ui.horizontal(|ui| {
                ui.label("Threshold");
                if ui.add(egui::DragValue::new(&mut st.oresme.threshold).range(0.0..=1.0).speed(0.01)).changed() {
                    let engine = std::sync::Arc::clone(&st.engine);
                    st.oresme.cycle(&engine);
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Criterion pair");
                let (mut a, mut b) = st.config.criterion_pair.clone().unwrap_or_default();
                let changed = ui.add(egui::TextEdit::singleline(&mut a).desired_width(70.0)).changed()
                    | ui.add(egui::TextEdit::singleline(&mut b).desired_width(70.0)).changed();
                if changed {
                    st.config.criterion_pair = (!a.trim().is_empty() || !b.trim().is_empty()).then_some((a, b));
                }
            });
            if let Some((a, b)) = &st.config.criterion_pair {
                let text = match st.engine.pair_distance(a, b) {
                    Some(d) if d > 0.0 => {
                        format!("{a}–{b} is {d:.2} apart; × {:.3} reads distances with this pair = 100.", 100.0 / d)
                    }
                    Some(_) => format!("{a} and {b} sit at the same point."),
                    None => format!("{a} or {b} is not a concept yet."),
                };
                theme::note(ui, text);
            }
            if ui
                .button("Check a known answer (distance table)…")
                .on_hover_text(
                    "Scale a CSV of distances whose answer you know; every axis is kept and the round trip is checked.",
                )
                .clicked()
            {
                if let Some(path) =
                    rfd::FileDialog::new().add_filter("Distance table", &["csv", "txt", "tsv"]).pick_file()
                {
                    st.check_known(&path);
                }
            }
        });
}
