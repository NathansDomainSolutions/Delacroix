//! Spreading activation: thinking with the learned links (CATPAC manual).
//!
//! The query words are clamped on. Each cycle every neuron receives the
//! weighted activation of its neighbours, keeps `1 − decay` of its own, and is
//! squashed by the transfer function. Then the neurons compete: the best
//! `top_k − #clamped` keep their activation, the rest are inhibited.
//! Activation is bounded only by the transfer function, as in Pony's `cycle`;
//! nothing divides a neuron's input by the network's total activity.

use crate::config::{Config, Transfer};
use crate::mat::Mat32;
use rayon::prelude::*;

/// Parameters of one spreading run.
#[derive(Clone, Debug, PartialEq)]
pub struct SpreadParams {
    /// Number of cycles.
    pub cycles: usize,
    /// Activation lost per cycle.
    pub decay: f32,
    /// Competition winners (including the clamped inputs).
    pub top_k: usize,
    /// Losers keep `1 − inhibition`.
    pub inhibition: f32,
    /// Squashing function.
    pub transfer: Transfer,
    /// Inputs stay on.
    pub clamping: bool,
    /// Optional threshold: activations below it become 0 after each cycle.
    pub threshold: Option<f32>,
}

impl SpreadParams {
    /// The parameters given by a [`Config`] (no in-cycle threshold).
    pub fn from_config(c: &Config) -> Self {
        SpreadParams {
            cycles: c.cycles,
            decay: c.decay as f32,
            top_k: c.top_k,
            inhibition: c.inhibition as f32,
            transfer: c.transfer,
            clamping: c.clamping,
            threshold: None,
        }
    }
}

/// The activation of every neuron, cycle by cycle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spread {
    /// The clamped input neurons.
    pub inputs: Vec<u32>,
    /// `states[0]` is the input pattern, `states[k]` the state after cycle `k`.
    pub states: Vec<Vec<f32>>,
}

impl Spread {
    /// The final activations.
    pub fn last(&self) -> &[f32] {
        self.states.last().map_or(&[], |v| v.as_slice())
    }

    /// Is this neuron one of the clamped inputs?
    pub fn is_input(&self, i: u32) -> bool {
        self.inputs.contains(&i)
    }
}

/// `out = W · a`, using only the neurons that are active.
///
/// `W` is symmetric, so row `j` equals column `j`: the product is the sum of
/// the rows of the active neurons, each scaled by its activation.
pub fn mat_vec(w: &Mat32, a: &[f32], out: &mut [f32]) {
    let n = w.n();
    let active: Vec<(usize, f32)> = a.iter().enumerate().filter(|(_, &x)| x != 0.0).map(|(j, &x)| (j, x)).collect();
    let block = |start: usize, chunk: &mut [f32]| {
        chunk.fill(0.0);
        for &(j, aj) in &active {
            let row = &w.row(j)[start..start + chunk.len()];
            for (o, &wij) in chunk.iter_mut().zip(row) {
                *o += wij * aj;
            }
        }
    };
    const CHUNK: usize = 256;
    if n >= 1024 {
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(k, chunk)| block(k * CHUNK, chunk));
    } else {
        block(0, out);
    }
}

/// Run spreading activation from the clamped `inputs`.
pub fn spread(w: &Mat32, inputs: &[u32], p: &SpreadParams) -> Spread {
    spread_primed(w, inputs, &[], p)
}

/// Spreading activation that starts from a `prime` pattern as well as the
/// clamped inputs: the feedback loop feeds earlier output back in this way.
/// `prime` is ignored unless it has one value per neuron.
pub fn spread_primed(w: &Mat32, inputs: &[u32], prime: &[f32], p: &SpreadParams) -> Spread {
    let n = w.n();
    let mut inputs: Vec<u32> = inputs.iter().copied().filter(|&i| (i as usize) < n).collect();
    inputs.sort_unstable();
    inputs.dedup();
    let mut a = if prime.len() == n { prime.iter().map(|x| x.clamp(-1.0, 1.0)).collect() } else { vec![0.0f32; n] };
    for &i in &inputs {
        a[i as usize] = 1.0;
    }
    let mut states = vec![a.clone()];
    let mut net = vec![0.0f32; n];
    let clamped: &[u32] = if p.clamping { &inputs } else { &[] };
    for _ in 0..p.cycles {
        mat_vec(w, &a, &mut net);
        for i in 0..n {
            a[i] = p.transfer.apply(a[i] * (1.0 - p.decay) + net[i]);
        }
        compete(&mut a, clamped, p.top_k, p.inhibition);
        if let Some(t) = p.threshold {
            for x in a.iter_mut() {
                if *x < t {
                    *x = 0.0;
                }
            }
        }
        for &i in clamped {
            a[i as usize] = 1.0;
        }
        states.push(a.clone());
    }
    Spread { inputs, states }
}

/// Competition: the best `top_k − #clamped` non-clamped neurons win; the rest
/// keep `1 − inhibition` of their activation. Ties go to the lower index.
pub fn compete(a: &mut [f32], clamped: &[u32], top_k: usize, inhibition: f32) {
    let mut order: Vec<usize> = (0..a.len()).filter(|i| !clamped.contains(&(*i as u32))).collect();
    order.sort_by(|&x, &y| a[y].total_cmp(&a[x]).then(x.cmp(&y)));
    let winners = top_k.saturating_sub(clamped.len());
    for &i in order.iter().skip(winners) {
        a[i] *= 1.0 - inhibition;
    }
}

/// Neurons in rank order: activation descending, clamped inputs first among
/// equals, then index.
pub fn rank(spread: &Spread) -> Vec<u32> {
    let a = spread.last();
    let mut ids: Vec<u32> = (0..a.len() as u32).collect();
    ids.sort_by(|&x, &y| {
        a[y as usize].total_cmp(&a[x as usize]).then(spread.is_input(y).cmp(&spread.is_input(x))).then(x.cmp(&y))
    });
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> Mat32 {
        // 0 — 1 strongly, 1 — 2 weakly, 3 isolated.
        let mut w = Mat32::zeros(4);
        for (i, j, v) in [(0, 1, 0.8), (1, 2, 0.3)] {
            w.set(i, j, v);
            w.set(j, i, v);
        }
        w
    }

    #[test]
    fn activation_flows_along_links() {
        let p = SpreadParams::from_config(&Config::default());
        let s = spread(&chain(), &[0], &p);
        let a = s.last();
        assert_eq!(a[0], 1.0);
        assert!(a[1] > a[2] && a[2] > 0.0);
        assert_eq!(a[3], 0.0);
        assert_eq!(s.states.len(), p.cycles + 1);
        assert_eq!(rank(&s)[..2], [0, 1]);
    }

    #[test]
    fn a_prime_carries_earlier_output() {
        let p = SpreadParams::from_config(&Config::default());
        let plain = spread(&chain(), &[0], &p);
        let primed = spread_primed(&chain(), &[0], &[0.0, 0.0, 0.0, 0.9], &p);
        assert_eq!(plain.states[0][3], 0.0);
        assert!((primed.states[0][3] - 0.9).abs() < 1e-6, "the echo starts lit");
        assert_eq!(spread_primed(&chain(), &[0], &[1.0], &p), plain, "a prime of the wrong length is ignored");
    }

    #[test]
    fn competition_inhibits_losers() {
        let mut a = vec![1.0, 0.9, 0.5, 0.4];
        compete(&mut a, &[0], 2, 0.5);
        assert_eq!(a, vec![1.0, 0.9, 0.25, 0.2]);
    }

    #[test]
    fn parallel_mat_vec_matches_serial() {
        let n = 1100;
        let w = Mat32::from_fn(n, |i, j| if i == j { 0.0 } else { ((i * 7 + j * 7) % 13) as f32 / 13.0 });
        let a: Vec<f32> = (0..n).map(|i| if i % 5 == 0 { 0.5 } else { 0.0 }).collect();
        let mut out = vec![0.0; n];
        mat_vec(&w, &a, &mut out);
        for i in [0, 255, 256, 1099] {
            let expect: f32 = (0..n).map(|j| w.get(i, j) * a[j]).sum();
            assert!((out[i] - expect).abs() < 1e-3);
        }
    }
}
