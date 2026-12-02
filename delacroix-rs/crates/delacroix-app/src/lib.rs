#![forbid(unsafe_code)]
// Plain index loops mirror the maths; keep them readable.
#![allow(clippy::needless_range_loop)]
#![deny(missing_docs)]
//! The Delacroix desktop application. State ([`app::AppState`]) is kept apart
//! from drawing so that it can be tested without a window.

pub mod app;
pub mod chat;
pub mod gui;
pub mod inspector;
pub mod oresme;
pub mod settings;
pub mod theme;
pub mod think;
pub mod training;
pub mod view;
pub mod worker;
