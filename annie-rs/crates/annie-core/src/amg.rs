//! The Automatic Message Generator [Woelfel & Fink 1980, pp. 171–175].
//!
//! To move a concept S toward a target T, pair S with other concepts. A
//! message made of concepts `i` predicts the vector `p = (Σ m_i x_i / Σ m_i) − S`
//! (eqs. 9.10, 9.16). The best message has the smallest angle between `p` and
//! the target vector `t = T − S`, measured with the signed metric of a curved
//! space: `g = +1` on real axes and `−1` on imaginary axes (eq. 9.6).

use rayon::prelude::*;

/// The AMG works on [`Points`]: every axis, with the space's signed metric.
pub use crate::space::Points as SignedPoints;

/// One candidate message.
#[derive(Clone, Debug, PartialEq)]
pub struct AmgOption {
    /// The concepts to pair with S, ascending ids.
    pub concepts: Vec<u32>,
    /// Angle between predicted and target vectors, in degrees.
    pub angle: f64,
    /// Closest approach to T: `√⟨t,t⟩ · sin θ` (eq. 9.7).
    pub closest: f64,
    /// Percent of the advocated change needed: `100 ⟨p,t⟩ / ⟨p,p⟩` (eq. 9.9).
    pub percent: f64,
    /// The predicted vector `p`.
    pub predicted: Vec<f64>,
}

/// Settings of the generator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmgParams {
    /// Concepts per message (1…max).
    pub max_concepts: usize,
    /// Size of the candidate pool.
    pub candidates: usize,
    /// Numerical tolerance.
    pub tol: f64,
}

struct Problem<'a> {
    pts: &'a SignedPoints,
    mass: &'a [f64],
    s: Vec<f64>,
    t: Vec<f64>,
    tt: f64,
    tol: f64,
}

impl Problem<'_> {
    /// Evaluate a message from its running sums `Σ m x` and `Σ m`.
    fn evaluate(&self, concepts: Vec<u32>, sum_mx: &[f64], sum_m: f64) -> Option<AmgOption> {
        let p: Vec<f64> = sum_mx.iter().zip(&self.s).map(|(mx, s)| mx / sum_m - s).collect();
        let pp = self.pts.dot(&p, &p);
        if pp <= self.tol {
            return None;
        }
        let pt = self.pts.dot(&p, &self.t);
        let cos = pt / (pp * self.tt).sqrt();
        if cos.abs() > 1.0 + self.tol {
            return None; // undefined in curved space
        }
        let theta = cos.clamp(-1.0, 1.0).acos();
        Some(AmgOption {
            concepts,
            angle: theta.to_degrees(),
            closest: self.tt.sqrt() * theta.sin(),
            percent: 100.0 * pt / pp,
            predicted: p,
        })
    }

    fn add(&self, sum: &mut [f64], i: usize, sign: f64) {
        let m = self.mass[i] * sign;
        for (acc, x) in sum.iter_mut().zip(self.pts.coords.row(i)) {
            *acc += m * x;
        }
    }

    /// Depth-first enumeration of combinations with incremental sums.
    fn extend(&self, pool: &[usize], start: usize, max: usize, part: &mut Partial, out: &mut Vec<AmgOption>) {
        let mut ids: Vec<u32> = part.chosen.iter().map(|&i| i as u32).collect();
        ids.sort_unstable();
        out.extend(self.evaluate(ids, &part.sum, part.mass));
        if part.chosen.len() == max {
            return;
        }
        for k in start..pool.len() {
            let i = pool[k];
            self.add(&mut part.sum, i, 1.0);
            part.mass += self.mass[i];
            part.chosen.push(i);
            self.extend(pool, k + 1, max, part, out);
            part.chosen.pop();
            part.mass -= self.mass[i];
            self.add(&mut part.sum, i, -1.0);
        }
    }
}

/// A message under construction: its concepts and running sums.
struct Partial {
    chosen: Vec<usize>,
    sum: Vec<f64>,
    mass: f64,
}

fn order_key(o: &AmgOption) -> (i64, usize, Vec<u32>) {
    ((o.angle * 1e9).round() as i64, o.concepts.len(), o.concepts.clone())
}

/// All messages that move `s` toward `t`, best first (angle, then fewer
/// concepts, then concept ids). Empty if there are no options.
pub fn generate(pts: &SignedPoints, mass: &[f64], s: usize, t: usize, params: &AmgParams) -> Vec<AmgOption> {
    let c = &pts.coords;
    if s >= c.n || t >= c.n || params.max_concepts == 0 {
        return Vec::new();
    }
    let sv = c.row(s).to_vec();
    let tv: Vec<f64> = c.row(t).iter().zip(&sv).map(|(a, b)| a - b).collect();
    let tt = pts.dot(&tv, &tv);
    if tt <= params.tol {
        return Vec::new();
    }
    let prob = Problem { pts, mass, s: sv, t: tv, tt, tol: params.tol };
    let others: Vec<usize> = (0..c.n).filter(|&i| i != s && i != t).collect();
    // Pool: the best single-concept angles, topped up in index order.
    let mut singles: Vec<AmgOption> = others
        .par_iter()
        .filter_map(|&i| {
            let sum: Vec<f64> = c.row(i).iter().map(|x| x * mass[i]).collect();
            prob.evaluate(vec![i as u32], &sum, mass[i])
        })
        .collect();
    singles.sort_by_key(order_key);
    let mut pool: Vec<usize> = singles.iter().take(params.candidates).map(|o| o.concepts[0] as usize).collect();
    for &i in &others {
        if pool.len() >= params.candidates {
            break;
        }
        if !pool.contains(&i) {
            pool.push(i);
        }
    }
    pool.sort_unstable();
    let mut options: Vec<AmgOption> = (0..pool.len())
        .into_par_iter()
        .flat_map_iter(|k| {
            let i = pool[k];
            let mut part = Partial { chosen: vec![i], sum: vec![0.0; c.dims], mass: mass[i] };
            prob.add(&mut part.sum, i, 1.0);
            let mut out = Vec::new();
            prob.extend(&pool, k + 1, params.max_concepts, &mut part, &mut out);
            out
        })
        .collect();
    options.sort_by_key(order_key);
    options
}
