//! Positions of groups of concepts.

use crate::space::Points;

/// The centroid of some concepts on every axis: `c = (1/|s|) Σ x_i`.
pub fn centroid(concepts: &[u32], current: &Points) -> Vec<f64> {
    let mut m = vec![0.0; current.dims()];
    for &c in concepts {
        for (mk, x) in m.iter_mut().zip(current.row(c as usize)) {
            *mk += x / concepts.len() as f64;
        }
    }
    m
}
