//! Comparing Galileo spaces without rotating either one (CLAUDE.md §3).
//!
//! Differences between two spaces are the signal, not noise, so nothing here
//! rotates, reflects or translates one space onto another (no Procrustes).
//! Everything is measured with quantities that do not depend on the spaces'
//! orientation: signed distances and scalar products between concepts, the
//! eigenvalue spectrum and the warp factor. A concept's motion between two
//! trainings is the change in its distances to the other concepts both
//! spaces share.

use crate::space::{signed_sqrt, Points};

/// How one concept's relations changed between two spaces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConceptChange {
    /// Root-mean-square change of its signed distances to the other shared
    /// concepts (`sign(d²)·√|d²|`, so imaginary distances count too).
    pub rms: f64,
    /// Mean change: positive when it moved away from the others on average.
    pub mean: f64,
    /// The shared concept (index into `pairs`) whose distance to it changed
    /// most, and that change.
    pub most: Option<(usize, f64)>,
}

/// Signed distance between two concepts of one space.
fn sigma(p: &Points, i: usize, j: usize) -> f64 {
    signed_sqrt(p.dist2(i, j))
}

/// Per shared concept: the change of its distances to the other shared
/// concepts. `pairs` lists `(index in new, index in old)` for each concept
/// the two spaces share.
pub fn concept_changes(new: &Points, old: &Points, pairs: &[(usize, usize)]) -> Vec<ConceptChange> {
    let k = pairs.len();
    (0..k)
        .map(|a| {
            let (ia, ja) = pairs[a];
            let (mut sum, mut sum2, mut most) = (0.0, 0.0, None::<(usize, f64)>);
            for b in (0..k).filter(|&b| b != a) {
                let (ib, jb) = pairs[b];
                let delta = sigma(new, ia, ib) - sigma(old, ja, jb);
                sum += delta;
                sum2 += delta * delta;
                if most.is_none_or(|(_, m)| delta.abs() > m.abs()) {
                    most = Some((b, delta));
                }
            }
            let count = (k - 1).max(1) as f64;
            ConceptChange { rms: (sum2 / count).sqrt(), mean: sum / count, most }
        })
        .collect()
}

/// A whole-space comparison on the shared concepts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Comparison {
    /// Concepts both spaces share.
    pub shared: usize,
    /// Pairs of shared concepts compared.
    pub pairs: usize,
    /// Root-mean-square change of the signed distances.
    pub distance_rms: f64,
    /// Largest change of a signed distance.
    pub distance_max: f64,
    /// Pearson correlation of the two spaces' signed distances (1 = the same
    /// shape, whatever the orientation).
    pub correlation: f64,
    /// Root-mean-square change of the signed scalar products `⟨x_i, x_j⟩`
    /// (each space measured from its own centroid).
    pub scalar_rms: f64,
}

/// Compare two spaces on the concepts they share (see [`concept_changes`]
/// for `pairs`).
pub fn compare(new: &Points, old: &Points, pairs: &[(usize, usize)]) -> Comparison {
    let k = pairs.len();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut scalar2 = 0.0;
    for x in 0..k {
        for y in x + 1..k {
            let ((i1, j1), (i2, j2)) = (pairs[x], pairs[y]);
            a.push(sigma(new, i1, i2));
            b.push(sigma(old, j1, j2));
            let s_new = new.dot(new.row(i1), new.row(i2));
            let s_old = old.dot(old.row(j1), old.row(j2));
            scalar2 += (s_new - s_old).powi(2);
        }
    }
    let m = a.len();
    if m == 0 {
        return Comparison { shared: k, ..Comparison::default() };
    }
    let diffs: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    Comparison {
        shared: k,
        pairs: m,
        distance_rms: (diffs.iter().map(|d| d * d).sum::<f64>() / m as f64).sqrt(),
        distance_max: diffs.iter().fold(0.0f64, |acc, d| acc.max(d.abs())),
        correlation: pearson(&a, &b),
        scalar_rms: (scalar2 / m as f64).sqrt(),
    }
}

/// Pearson correlation (0 when either side has no variance).
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (ma, mb) = (a[..n].iter().sum::<f64>() / n as f64, b[..n].iter().sum::<f64>() / n as f64);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a[..n].iter().zip(&b[..n]) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Coords;

    fn pts(rows: &[Vec<f64>], real_dims: usize) -> Points {
        Points { coords: Coords::from_rows(rows, rows[0].len()), real_dims }
    }

    #[test]
    fn a_rotated_copy_has_not_moved() {
        // The same triangle, turned by 90° and shifted: no concept moved.
        let a = pts(&[vec![0.0, 0.0], vec![3.0, 0.0], vec![0.0, 4.0]], 2);
        let b = pts(&[vec![1.0, 1.0], vec![1.0, 4.0], vec![-3.0, 1.0]], 2);
        let pairs = [(0, 0), (1, 1), (2, 2)];
        for c in concept_changes(&a, &b, &pairs) {
            assert!(c.rms < 1e-12, "{c:?}");
        }
        let cmp = compare(&a, &b, &pairs);
        assert!(cmp.distance_rms < 1e-12 && (cmp.correlation - 1.0).abs() < 1e-12, "{cmp:?}");
    }

    #[test]
    fn the_concept_that_moved_is_found_and_imaginary_distances_count() {
        // Concept 2 moves along an imaginary axis: its distances change.
        let a = pts(&[vec![0.0, 0.0], vec![3.0, 0.0], vec![1.0, 2.0]], 1);
        let b = pts(&[vec![0.0, 0.0], vec![3.0, 0.0], vec![1.0, 0.5]], 1);
        let pairs = [(0, 0), (1, 1), (2, 2)];
        let c = concept_changes(&a, &b, &pairs);
        assert!(c[2].rms > c[0].rms && c[2].rms > c[1].rms, "{c:?}");
        assert!(c[2].mean < 0.0, "moving apart on an imaginary axis shrinks the signed distance");
        assert_eq!(c[0].most.map(|m| m.0), Some(2));
    }
}
