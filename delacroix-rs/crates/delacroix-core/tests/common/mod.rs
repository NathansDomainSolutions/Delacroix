//! Shared helpers for the integration tests.
#![allow(dead_code)]

use delacroix_core::space::{Coords, Points};
use delacroix_core::{Config, Engine};

/// Positions on real axes only (no imaginary axes).
pub fn real_points(rows: &[Vec<f64>], dims: usize) -> Points {
    Points { coords: Coords::from_rows(rows, dims), real_dims: dims }
}

/// An engine whose concepts sit at the given 2-D (real) points (no links).
pub fn layout(words: &[&str], points: &[(f64, f64)], config: Config) -> Engine {
    let rows: Vec<Vec<f64>> = points.iter().map(|&(x, y)| vec![x, y]).collect();
    let real = Coords::from_rows(&rows, 2);
    Engine::with_layout(config, words, real, Coords::zeros(words.len(), 0)).unwrap()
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
