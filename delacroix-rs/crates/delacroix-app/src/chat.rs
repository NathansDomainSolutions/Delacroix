//! The conversation pane: what you said and what Delacroix answered, and the
//! input box (Enter sends). System notes appear only when switched on in
//! Settings › Advanced.

use crate::app::{AppState, Who};
use crate::theme;
use eframe::egui::{self, Key, RichText};

/// Draw the conversation pane.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    ui.heading("Conversation");
    ui.separator();
    egui::CollapsingHeader::new("Next-word predictions").show(ui, |ui| {
        let model = st.engine.model();
        let tokenizer = delacroix_core::text::Tokenizer::new(st.engine.config());
        let predictions = model.grammar.predict(&st.input, &tokenizer, &model.vocab, 5);
        if st.engine.is_empty() || model.grammar.is_empty() {
            ui.label("Import training text to get predictions.");
        } else if predictions.is_empty() {
            ui.label("Type the start of a sentence in the message box.");
        } else {
            ui.horizontal_wrapped(|ui| {
                for (word, probability) in predictions {
                    ui.label(format!("{word} {:.1}%", probability * 100.0));
                }
            });
        }
    });
    let input_height = 50.0;
    egui::ScrollArea::vertical()
        .id_salt("history")
        .stick_to_bottom(true)
        .auto_shrink([false, false])
        .max_height((ui.available_height() - input_height).max(0.0))
        .show(ui, |ui| {
            ui.add_space(4.0);
            for line in &st.history {
                match line.who {
                    Who::You => {
                        ui.label(RichText::new("YOU").small().strong().color(theme::MUTED));
                        ui.label(RichText::new(&line.text).color(theme::TEXT));
                    }
                    Who::Delacroix => {
                        ui.label(RichText::new("DELACROIX").small().strong().color(theme::ACCENT));
                        ui.label(RichText::new(&line.text).color(theme::TEXT));
                    }
                    Who::Note if st.notes => {
                        ui.label(RichText::new(&line.text).small().color(theme::MUTED));
                    }
                    Who::Note => continue,
                }
                ui.add_space(8.0);
            }
            if st.replier.busy() {
                ui.label(RichText::new("…").color(theme::ACCENT));
            }
        });
    ui.add_space(4.0);
    let mut send = false;
    ui.horizontal(|ui| {
        let edit = ui.add(
            egui::TextEdit::singleline(&mut st.input)
                .hint_text("Message Delacroix…")
                .margin(egui::vec2(8.0, 6.0))
                .desired_width(ui.available_width() - 64.0),
        );
        if edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
            send = true;
            edit.request_focus();
        }
        send |= ui
            .add_enabled(
                !st.input.trim().is_empty(),
                egui::Button::new(RichText::new("Send").color(theme::TEXT))
                    .fill(theme::ACCENT_DARK)
                    .min_size(egui::vec2(56.0, 30.0)),
            )
            .clicked();
    });
    if send {
        st.send();
    }
}
