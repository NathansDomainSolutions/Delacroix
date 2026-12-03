//! The measurement test bench: the numbers every change to measurement or
//! geometry is reported with (CLAUDE.md §9). Warp, the number of real and
//! imaginary axes, the round trip on every axis, split-half reliability, and
//! the nearest neighbours of a few concepts.
//!
//! **Split-half reliability.** Each document is cut into blocks of
//! `block` sentences; counting blocks across all documents in order, even
//! blocks form one half and odd blocks the other (so a corpus of short cases,
//! like Pony's cities, alternates case by case). Every block is its own
//! document, so the reading window never runs across the text left out. Both halves are measured separately with the
//! same settings, and the signed distances `sign(d²)·√|d²|` between the
//! concepts both halves share are correlated (Pearson). Nothing is rotated
//! or aligned: the correlation of distances does not depend on orientation.

use crate::compare::pearson;
use crate::config::Config;
use crate::docs::Document;
use crate::engine::{Engine, EngineError};
use crate::space::{signed_sqrt, RoundTrip};
use crate::text::sentences;

/// The geometry of one trained map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// Number of concepts.
    pub concepts: usize,
    /// Warp factor `Σ positive / Σ all eigenvalues` (1 = flat).
    pub warp: f64,
    /// Real axes (positive eigenvalues).
    pub real: usize,
    /// Imaginary axes (negative eigenvalues).
    pub imag: usize,
    /// Eigenvalues within the numerical tolerance of zero.
    pub zero: usize,
    /// Share of the spectrum's absolute size on the imaginary axes.
    pub imag_share: f64,
    /// The round trip on every axis.
    pub roundtrip: RoundTrip,
}

/// Summarise a trained engine's map.
pub fn summary(e: &Engine) -> Summary {
    let s = &e.model().space;
    let (real, imag, zero) = s.spectrum_counts();
    let total: f64 = s.eigenvalues.iter().map(|x| x.abs()).sum();
    let negative: f64 = s.eigenvalues.iter().filter(|&&x| x < 0.0).map(|x| x.abs()).sum();
    Summary {
        concepts: s.n(),
        warp: s.warp(),
        real,
        imag,
        zero,
        imag_share: if total > 0.0 { negative / total } else { 0.0 },
        roundtrip: e.model().roundtrip.clone(),
    }
}

/// The `k` concepts nearest `word` in the map (smallest signed squared
/// distance on every axis; an imaginary distance counts as nearer than any
/// real one), with their signed distances. `None` if `word` is not a concept.
pub fn neighbours(e: &Engine, word: &str, k: usize) -> Option<Vec<(String, f64)>> {
    let i = e.vocab().id(word)? as usize;
    let s = &e.model().space;
    let mut d: Vec<(usize, f64)> = (0..s.n()).filter(|&j| j != i).map(|j| (j, s.dist2(i, j))).collect();
    d.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    Some(d.into_iter().take(k).map(|(j, d2)| (e.vocab().word(j as u32).to_string(), signed_sqrt(d2))).collect())
}

/// Split-half reliability of a map (see the module documentation).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reliability {
    /// Concepts both halves share.
    pub shared: usize,
    /// Pairs of shared concepts correlated.
    pub pairs: usize,
    /// Pearson correlation of the two halves' signed distances.
    pub r: f64,
}

/// The two halves of some documents: alternate blocks of `block` sentences,
/// each block its own document.
pub fn halves(docs: &[Document], block: usize) -> (Vec<Document>, Vec<Document>) {
    let (mut even, mut odd) = (Vec::new(), Vec::new());
    let mut count = 0usize;
    for d in docs {
        let s = sentences(&d.text);
        for (k, chunk) in s.chunks(block.max(1)).enumerate() {
            let piece = Document { name: format!("{}#{k}", d.name), text: chunk.join(" "), ..d.clone() };
            if count % 2 == 0 {
                even.push(piece);
            } else {
                odd.push(piece);
            }
            count += 1;
        }
    }
    (even, odd)
}

/// Correlate the signed distances of the concepts two maps share.
pub fn agreement(a: &Engine, b: &Engine) -> Reliability {
    let shared: Vec<(usize, usize)> =
        a.vocab().words().iter().enumerate().filter_map(|(i, w)| b.vocab().id(w).map(|j| (i, j as usize))).collect();
    let (sa, sb) = (&a.model().space, &b.model().space);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for p in 0..shared.len() {
        for q in p + 1..shared.len() {
            let ((i1, j1), (i2, j2)) = (shared[p], shared[q]);
            x.push(signed_sqrt(sa.dist2(i1, i2)));
            y.push(signed_sqrt(sb.dist2(j1, j2)));
        }
    }
    Reliability { shared: shared.len(), pairs: x.len(), r: pearson(&x, &y) }
}

/// Measure the two halves separately and correlate them.
pub fn split_half(docs: &[Document], config: &Config, block: usize) -> Result<Reliability, EngineError> {
    let (even, odd) = halves(docs, block);
    let quiet = |_: f32, _: &str| {};
    let (a, b) = rayon::join(
        || Engine::train(even, config.clone(), None, &quiet),
        || Engine::train(odd, config.clone(), None, &quiet),
    );
    Ok(agreement(&a?, &b?))
}

