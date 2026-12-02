//! Shared helpers for the integration tests.
#![allow(dead_code)]

use delacroix_core::space::{Coords, Points};
use delacroix_core::{Config, Engine};

/// Positions on real axes only (no imaginary axes).
pub fn real_points(rows: &[Vec<f64>], dims: usize) -> Points {
    Points { coords: Coords::from_rows(rows, dims), real_dims: dims }
}

/// The standard dynamics (no Fink layer): the tests that use it check how a
/// message's impulse moves concepts on the map.
pub fn standard(mut config: Config) -> Config {
    config.fink.enabled = false;
    config
}

/// An engine whose concepts sit at the given 2-D (real) points, under the
/// standard dynamics (the layouts have no links, so no springs).
pub fn layout(words: &[&str], points: &[(f64, f64)], config: Config) -> Engine {
    let rows: Vec<Vec<f64>> = points.iter().map(|&(x, y)| vec![x, y]).collect();
    let real = Coords::from_rows(&rows, 2);
    Engine::with_layout(standard(config), words, real, Coords::zeros(words.len(), 0)).unwrap()
}

/// Position of a word.
pub fn pos(e: &Engine, word: &str) -> Vec<f64> {
    e.dynamics().current.row(e.vocab().id(word).unwrap() as usize).to_vec()
}

/// Euclidean length of a displacement (how far a point moved, as a number;
/// the layouts here have real axes only).
pub fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}
