#![forbid(unsafe_code)]
// No console window behind the GUI in Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//! `delacroix`: fire together, wire together — applied to words.

use eframe::egui;

fn main() -> eframe::Result {
    // The geometry runs on an NVIDIA GPU when there is one (see delacroix-gpu).
    #[cfg(feature = "cuda")]
    if let Err(why) = delacroix_gpu::install() {
        eprintln!("Delacroix: using the CPU ({why})");
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Delacroix")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([820.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native("Delacroix", options, Box::new(|cc| Ok(Box::new(delacroix_app::gui::DelacroixApp::new(cc)))))
}
