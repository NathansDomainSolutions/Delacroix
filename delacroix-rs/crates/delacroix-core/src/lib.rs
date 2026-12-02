#![forbid(unsafe_code)]
// Plain index loops mirror the equations of the book; keep them readable.
#![allow(clippy::needless_range_loop)]
#![deny(missing_docs)]
//! # delacroix-core
//!
//! > **Neurons that fire together wire together, applied to words.**
//! > Every word is a neuron. Reading slides a window through the text; the
//! > words in the window fire; neurons that fire together strengthen their
//! > connection (Hebb's rule). Meaning is nothing more than the geometry of
//! > those connections, measured the way Joseph Woelfel measured human
//! > meaning: as distances between concepts in a multidimensional "Galileo
//! > space" that is allowed to be curved (non-Euclidean).
//!
//! Every learning rule here is a variant of firing together:
//!
//! | Rule | Neuroscience analogy | What it learns | Module |
//! |---|---|---|---|
//! | Co-occurrence in a window strengthens a symmetric link `W` | Hebb's rule | association, i.e. meaning | [`hebb`] |
//! | A word firing *before* another strengthens a forward link `F` | spike-timing-dependent plasticity | word order | [`hebb`] |
//! | "A is B" pushes A and B together as a force | — | beliefs | [`messages`], [`dynamics`] |
//! | Concepts that fired often resist being moved | consolidation | memory | [`dynamics`] |
//! | Which word follows which, small words included, is counted | sequence learning | grammar | [`grammar`] |
//!
//! Theory: J. Woelfel & E. L. Fink, *The Measurement of Communication
//! Processes: Galileo Theory and Method* (Academic Press, 1980), and the
//! Catpac II manual (The Galileo Company).
//!
//! The library is pure and deterministic: no randomness, no network, no
//! pretrained data. Everything is learned from the text it is given.

pub mod accel;
pub mod activation;
pub mod amg;
pub mod beliefs;
pub mod bench;
pub mod benchmark;
pub mod cluster;
pub mod compare;
pub mod config;
pub mod crd;
pub mod direction;
pub mod docs;
pub mod dynamics;
pub mod engine;
pub mod exclude;
pub mod fink;
pub mod grammar;
pub mod hebb;
pub mod index;
pub mod known;
pub mod mat;
pub mod messages;
pub mod preset;
pub mod reply;
pub mod retrain;
pub mod space;
pub mod store;
pub mod style;
pub mod text;
pub mod vocab;

pub use config::{Config, DistanceRule, Linkage, SpreadLinks, Transfer, WindowShape};
pub use docs::{Document, Tag};
pub use engine::{Engine, EngineError};
pub use reply::{Digest, Reply};
pub use text::SELF;
