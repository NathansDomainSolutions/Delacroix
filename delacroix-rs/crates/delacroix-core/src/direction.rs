//! Direction: the asymmetric part of the network.
//!
//! "The distance from New to York is not the same as the distance from York
//! to New" (J. Woelfel, 2026). Commercial CATPAC averaged the two directions
//! away. Here the forward links `F` (word order, `F_ij` = i before j) are
//! split into a symmetric part `S = (F + Fᵀ)/2` and a skew part
//! `K = (F − Fᵀ)/2` (Gower 1977). The symmetric part is what the map shows;
//! the skew part says which way things flow:
//!
//! * **lead** of a concept: `Σ_j (F_ij − F_ji) / Σ_j (F_ij + F_ji)`, from −1
//!   (always comes after) to +1 (always comes first);
//! * **one-way pairs**: the pairs with the largest net direction, e.g.
//!   *new → york*;
//! * **flow arrow**: the average step from earlier to later concepts in the
//!   Galileo space, on every axis, `Σ max(K_ij, 0)(x_j − x_i) / Σ max(K_ij, 0)`.

use crate::mat::Mat32;
use crate::space::Points;

/// A pair read mostly in one order.
#[derive(Clone, Debug, PartialEq)]
pub struct OneWay {
    /// The concept that comes first.
    pub from: u32,
    /// The concept that follows.
    pub to: u32,
    /// Forward strength `F_from,to`.
    pub forward: f64,
    /// Backward strength `F_to,from`.
    pub backward: f64,
}

impl OneWay {
    /// Share of the pair's strength that runs forward (0.5 = no direction).
    pub fn share(&self) -> f64 {
        let total = self.forward + self.backward;
        if total > 0.0 {
            self.forward / total
        } else {
            0.5
        }
    }
}

/// The skew (directional) part of the word-order links.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Direction {
    /// Per concept: −1 (follows) … +1 (leads).
    pub lead: Vec<f64>,
    /// Strongest one-way pairs, strongest net direction first.
    pub pairs: Vec<OneWay>,
    /// The flow arrow on every axis, real then imaginary (empty if there is
    /// no order data).
    pub arrow: Vec<f64>,
    /// `‖K‖ / ‖F‖`: 0 for a symmetric network, up to 1 for pure one-way links.
    pub skew_share: f64,
}

impl Direction {
    /// Signed length of the flow arrow, `sign(⟨a,a⟩)·√|⟨a,a⟩|` with the
    /// space's signature (negative: the arrow points along imaginary axes).
    pub fn arrow_length(&self, at: &Points) -> f64 {
        crate::space::signed_sqrt(at.dot(&self.arrow, &self.arrow))
    }

    /// Each concept's position along the flow arrow (start pole negative):
    /// `⟨x, a⟩ / √|⟨a, a⟩|` with the signature. All zero for a null arrow.
    pub fn along_arrow(&self, at: &Points) -> Vec<f64> {
        let len = self.arrow_length(at).abs();
        if len == 0.0 || self.arrow.len() != at.dims() {
            return vec![0.0; at.n()];
        }
        (0..at.n()).map(|i| at.dot(at.row(i), &self.arrow) / len).collect()
    }
}

/// Split the forward links into their symmetric and skew parts; keep the
/// `top` strongest one-way pairs. `at` holds the concepts' positions on every axis.
pub fn analyze(f: &Mat32, at: &Points, top: usize) -> Direction {
    let n = f.n();
    let get = |i: usize, j: usize| f.get(i, j) as f64;
    let mut lead = vec![0.0; n];
    let (mut skew2, mut all2) = (0.0, 0.0);
    let mut pairs = Vec::new();
    let dims = if at.n() == n { at.dims() } else { 0 };
    let mut arrow = vec![0.0; dims];
    let mut weight = 0.0;
    for i in 0..n {
        let (mut out, mut total) = (0.0, 0.0);
        for j in 0..n {
            if i == j {
                continue;
            }
            let (fw, bw) = (get(i, j), get(j, i));
            out += fw - bw;
            total += fw + bw;
            skew2 += ((fw - bw) / 2.0).powi(2);
            all2 += fw * fw;
            let k = (fw - bw) / 2.0;
            if k > 0.0 {
                for (a, (xj, xi)) in arrow.iter_mut().zip(at.row(j).iter().zip(at.row(i))) {
                    *a += k * (xj - xi);
                }
                weight += k;
                pairs.push(OneWay { from: i as u32, to: j as u32, forward: fw, backward: bw });
            }
        }
        lead[i] = if total > 0.0 { out / total } else { 0.0 };
    }
    if weight > 0.0 {
        arrow.iter_mut().for_each(|a| *a /= weight);
    } else {
        arrow.clear();
    }
    pairs.sort_by(|a, b| (b.forward - b.backward).total_cmp(&(a.forward - a.backward)).then(a.from.cmp(&b.from)));
    pairs.truncate(top);
    let skew_share = if all2 > 0.0 { (skew2 / all2).sqrt() } else { 0.0 };
    Direction { lead, pairs, arrow, skew_share }
}

/// The rotation in the directed links: the skew-symmetric part
/// `K = (F − Fᵀ)/2` has purely imaginary eigenvalues `±iω`. This is a third
/// kind of "imaginary", with its own type: it is neither a geometric
/// imaginary axis (a negative eigenvalue of the map, [`crate::space::Points`])
/// nor an oscillator's phase. Each `ω` is the strength of one plane of
/// circulation (A → B → C → A).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SkewSpectrum {
    /// One `ω ≥ 0` per `±iω` pair, largest first.
    pub omega: Vec<f64>,
}

impl SkewSpectrum {
    /// The spectrum of the skew part of `F`: the eigenvalues of the
    /// symmetric `KᵀK = −K²` are the `ω²`, each twice.
    pub fn of(f: &Mat32) -> SkewSpectrum {
        let n = f.n();
        if n == 0 {
            return SkewSpectrum::default();
        }
        let k = |i: usize, j: usize| (f.get(i, j) as f64 - f.get(j, i) as f64) / 2.0;
        let mut ktk = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let v: f64 = (0..n).map(|m| k(m, i) * k(m, j)).sum();
                ktk[i * n + j] = v;
                ktk[j * n + i] = v;
            }
        }
        let Some((vals, _)) = crate::accel::current().symmetric_eigen(&ktk, n) else { return SkewSpectrum::default() };
        // KᵀK is positive semidefinite; float noise below zero is zero.
        let mut w: Vec<f64> = vals.iter().map(|&x| x.max(0.0).sqrt()).collect();
        w.sort_by(|a, b| b.total_cmp(a));
        SkewSpectrum { omega: w.chunks(2).map(|c| c[0]).collect() }
    }

    /// `Σ ω`, the total circulation.
    pub fn total(&self) -> f64 {
        self.omega.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cycle_has_one_rotation_plane() {
        // a → b → c → a: purely circular, one ±iω pair.
        let mut f = Mat32::zeros(3);
        f.set(0, 1, 1.0);
        f.set(1, 2, 1.0);
        f.set(2, 0, 1.0);
        let s = SkewSpectrum::of(&f);
        assert_eq!(s.omega.len(), 2);
        assert!((s.omega[0] - 0.5 * 3f64.sqrt()).abs() < 1e-9, "{:?}", s.omega);
        assert!(s.omega[1].abs() < 1e-9);
        assert_eq!(SkewSpectrum::of(&Mat32::from_fn(3, |_, _| 1.0)).total(), 0.0, "symmetric: no rotation");
    }

    #[test]
    fn new_leads_york() {
        // 0 = new, 1 = york, 2 = city; "new york city" read many times.
        let mut f = Mat32::zeros(3);
        f.set(0, 1, 1.0);
        f.set(1, 2, 0.8);
        f.set(0, 2, 0.4);
        f.set(1, 0, 0.1);
        let at =
            Points { coords: crate::space::Coords::from_rows(&[vec![0.0], vec![1.0], vec![2.0]], 1), real_dims: 1 };
        let d = analyze(&f, &at, 5);
        assert_eq!((d.pairs[0].from, d.pairs[0].to), (0, 1));
        assert!(d.pairs[0].share() > 0.9);
        assert!(d.lead[0] > 0.0 && d.lead[2] < 0.0, "{:?}", d.lead);
        assert!(d.arrow[0] > 0.0, "flow runs from new toward city");
        assert!(d.skew_share > 0.5);
        let along = d.along_arrow(&at);
        assert!(along[0] < along[2]);
    }
}
