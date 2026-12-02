//! Fink's dynamics: concepts as masses on springs that oscillate, and the
//! thinking in their swinging [Fink & Kaplowitz 1993; Fink, Kaplowitz &
//! Hubbard 2002; Woelfel & Fink 1980, pp. 146–159].
//!
//! Each concept is a vector with
//! * a **position**: its Galileo coordinates on every axis (slow; only
//!   learning changes them);
//! * a **mass**: its vector length, `√S(i,i)`, the square root of its
//!   self-link measured while reading (before centring);
//! * an **oscillation state** ([`Oscillation`]: amplitude and phase; fast;
//!   this is the thinking). The clock is the network's own cycles.
//!
//! **Every link is a spring**, `F = K·(d_eq − d)`. The rest length `d_eq` is
//! the two concepts' Galileo distance. The stiffness is the link's measured
//! strength times its **recency**, `K = κ·S(i,j)·e^(−(t − t_last)/τ)`: stiff
//! when fresh, slack when old, along Ebbinghaus's decelerating exponential
//! (Fink & Kaplowitz 1993 §II.A.2). Recency never touches the rest length.
//! A concept's effective `K` is the sum over its springs, and its natural
//! frequency is `√(K/m)`.
//!
//! The spring is Fink's linear spring on the signed distance
//! `σ = sign(d²)·√|d²|` (negative: imaginary), `U = ½K·(σ − σ_eq)²`, so
//! `F = K(d_eq − d)` exactly for real distances and the same law carries over
//! to imaginary ones. Its force `−∂U/∂x = −K(σ − σ_eq)·gΔ/|σ|` follows the
//! signature: it pulls along real axes and pushes along imaginary axes
//! (CLAUDE.md §6). Only at the light cone (`σ → 0`) is `|σ|` held at a small
//! floor. Only damping and the geometry's own nonlinearity bound the motion.
//!
//! Two formulations ([`Formulation`]):
//! * **A, springs**: each concept moves around its Galileo position in the
//!   full pseudo-Euclidean space; amplitude and phase are read from the
//!   motion along the concept's line of excursion.
//! * **B, Stuart–Landau**: one oscillator per concept,
//!   `ż = (μ + iω − |z|²)z + coupling`, `ω = √(K/m)`, `μ = −C/(2m)` (so an
//!   uncoupled concept is exactly Fink's damped spring, and a message gives
//!   its concepts a kick). Coupling runs through the
//!   springs: the activator (real part) is coupled through the map's centred
//!   scalar products, whose negative entries, produced by global centring,
//!   are the inhibition a Turing pattern needs; the inhibitor (imaginary
//!   part) is not coupled, so the two spread at different rates (Challenger,
//!   Burioni & Fanelli 2015; Koseska, Volkov & Kurths 2013).
//!
//! The oscillator's phase is its own type: it is never stored in, or mixed
//! with, the geometric imaginary axes of [`Points`].

use crate::space::{Coords, Points};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Which formulation of Fink's dynamics runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Formulation {
    /// A: Fink's spring motion in the full pseudo-Euclidean space.
    Springs,
    /// B: a Stuart–Landau oscillator per concept, coupled through the springs
    /// (the default, decided by Oscar).
    #[default]
    StuartLandau,
}

/// Settings of the Fink layer. On by default with formulation B (decided by
/// Oscar); A and the standard dynamics (layer off) can be chosen instead.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FinkConfig {
    /// Run the Fink layer when messages arrive (on by default). Off: the
    /// standard dynamics (an impulse toward the message, then a damped spring
    /// back to each concept's own rest position).
    pub enabled: bool,
    /// Which formulation.
    pub formulation: Formulation,
    /// `κ`: an anchoring spring's stiffness per unit of measured link.
    pub stiffness: f64,
    /// `κ_m`: a message spring's stiffness per unit of the speaker's link to
    /// `SELF` (no per-speaker weights: see [`credibility`]).
    pub message_stiffness: f64,
    /// `C`: damping per concept, `−C·v`.
    pub damping: f64,
    /// `τ`: recency time constant, in cycles.
    pub recency: f64,
    /// Longest settling, in cycles.
    pub max_cycles: f64,
    /// Most integration steps one settling or thought may take (a compute
    /// budget for a conversation: when it runs out the outcome is "still
    /// swinging" and the swinging carries on into the next reply).
    pub max_steps: usize,
    /// Cognitive responses at peak tension (Fink's resonance). Off by default.
    pub feedback: bool,
    /// How much a cognitive response strengthens the springs it reaffirms
    /// (a share of their measured strength).
    pub feedback_gain: f64,
    /// B: coupling strength through the springs.
    pub coupling: f64,
    /// Thinking about a query: how many cycles its concepts swing before
    /// the reply reads which concepts are in play (0: replies do not use the
    /// layer).
    pub think_cycles: f64,
}

impl Default for FinkConfig {
    fn default() -> Self {
        FinkConfig {
            enabled: true,
            formulation: Formulation::StuartLandau,
            stiffness: 1.0,
            message_stiffness: 1.0,
            damping: 0.05,
            recency: 50_000.0,
            max_cycles: 3000.0,
            max_steps: 20_000,
            feedback: false,
            feedback_gain: 0.25,
            coupling: 1.0,
            // A query's concepts swing for 20 cycles after the reply: the
            // thinking, which carries on into the next reply. The reply itself
            // is said from CATPAC's spreading activation (measured on six
            // corpora with the thinkbench of v0.2: letting the swinging prime
            // the reply lowered the share of expected associations from 0.54
            // to 0.40–0.52 and let hubs answer everything).
            think_cycles: 20.0,
        }
    }
}

/// An oscillator's state: how much a concept is in play right now, and where
/// it is in its swing. Not a geometric imaginary axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Oscillation {
    /// Amplitude (≥ 0).
    pub amplitude: f64,
    /// Phase, radians in (−π, π].
    pub phase: f64,
}

/// What a spring came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpringKind {
    /// A link learned from the training text: an anchoring spring.
    Anchor,
    /// A spring added by a message (something typed or said).
    Message,
}

/// One spring between two concepts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spring {
    /// One end.
    pub a: u32,
    /// The other end.
    pub b: u32,
    /// Signed squared rest length `d_eq²` (negative: an imaginary rest length).
    pub rest2: f64,
    /// `ℓ²`: the floor on `σ²` near the light cone.
    pub scale2: f64,
    /// Stiffness when fresh.
    pub strength: f64,
    /// The strength it was measured with (cognitive responses add a share of it).
    pub measured: f64,
    /// The cycle it was last strengthened.
    pub last: f64,
    /// Anchoring or message spring.
    pub kind: SpringKind,
}

impl Spring {
    /// The stiffness at cycle `clock`: strength times recency.
    pub fn stiffness(&self, clock: f64, tau: f64) -> f64 {
        let age = (clock - self.last).max(0.0);
        self.strength * (-age / tau.max(1e-12)).exp()
    }
}

/// How a settling ended.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// Damping: the swinging died out and the springs relaxed ("I calmed down").
    Damped,
    /// Oscillation death: the network froze the swinging with the concepts
    /// split into two stable camps ("the structure forced a split and I took
    /// a side").
    OscillationDeath {
        /// The two camps.
        camps: [Vec<u32>; 2],
    },
    /// Still swinging when the cycles ran out.
    Swinging,
}

/// The record of one settling.
#[derive(Clone, Debug, PartialEq)]
pub struct Settling {
    /// How it ended.
    pub outcome: Outcome,
    /// Cycles it took.
    pub cycles: f64,
    /// Sampling times (cycles).
    pub times: Vec<f64>,
    /// For each watched concept, its excursion at each sample.
    pub traces: Vec<Vec<f64>>,
    /// Cognitive responses fired (feedback at peak tension).
    pub responses: usize,
    /// Each concept's oscillation at the end.
    pub oscillation: Vec<Oscillation>,
}

impl Settling {
    /// Number of changes of direction of a trace, counting only reversals of
    /// at least `min` (Fink et al. used 4% of the scale).
    pub fn changes_of_direction(trace: &[f64], min: f64) -> usize {
        let mut count = 0;
        let (mut extreme, mut rising) = (trace.first().copied().unwrap_or(0.0), None::<bool>);
        for &x in trace.iter().skip(1) {
            match rising {
                None => {
                    if (x - extreme).abs() >= min {
                        rising = Some(x > extreme);
                        extreme = x;
                    }
                }
                Some(up) => {
                    if (up && x > extreme) || (!up && x < extreme) {
                        extreme = x;
                    } else if (x - extreme).abs() >= min {
                        count += 1;
                        rising = Some(!up);
                        extreme = x;
                    }
                }
            }
        }
        count
    }
}

/// The state of the Fink layer: positions, masses, springs, motion, clock.
#[derive(Clone, Debug, PartialEq)]
pub struct Mind {
    /// Galileo positions (every axis, with the signature).
    pub home: Points,
    /// Masses: vector lengths `√S(i,i)`.
    pub mass: Vec<f64>,
    /// Every spring.
    pub springs: Vec<Spring>,
    /// The network's clock, in cycles.
    pub clock: f64,
    /// A: current positions.
    pub at: Points,
    /// A: velocities.
    pub velocity: Coords,
    /// B: oscillator states (activator, inhibitor). Oscillator phase, not geometry.
    pub osc: Vec<[f64; 2]>,
    /// B: centred scalar products of the Galileo positions, `n × n` (the
    /// signed coupling; negative entries inhibit).
    pub centred: std::sync::Arc<Vec<f64>>,
    /// A: each concept's line of excursion (for its amplitude and phase).
    pub line: Vec<Vec<f64>>,
    /// The springs at each concept.
    by_concept: Vec<Vec<usize>>,
    /// The fastest local rate the springs had at the last step (A).
    rate: f64,
    /// Peak detection for cognitive responses: last tension, rising, and
    /// the largest excursion each concept has had.
    prev_tension: Vec<f64>,
    rising: Vec<bool>,
    peak: Vec<f64>,
    /// Cognitive responses fired so far.
    pub responses: usize,
    /// Concepts held in place (for idealised layouts in experiments).
    pub pinned: Vec<bool>,
    /// Recency changes over tens of thousands of cycles, not within a step:
    /// each spring's recency factor and stiffness, and each concept's summed
    /// stiffness, are cached and refreshed when the clock moves on or a
    /// spring changes.
    cache: StiffnessCache,
}

/// Recency factors as `e^(−(t − t_last)/τ) = e^(−(t₀ − t_last)/τ)·e^(−(t − t₀)/τ)`:
/// between refreshes every spring decays by the same factor, so the cache
/// holds the values at `t₀` and one exponential brings them to now, exactly.
#[derive(Clone, Debug, Default, PartialEq)]
struct StiffnessCache {
    ok: bool,
    clock: f64,
    tau: f64,
    rho: Vec<f64>,
    k: Vec<f64>,
    sum: Vec<f64>,
    /// B: the coupling of every pair at `t₀` (sparse rows: only pairs joined
    /// by a spring), its row sums, and the fastest coupling rate (which does
    /// not decay).
    couple: std::sync::Arc<Sparse>,
    couple_sum: Vec<f64>,
    couple_rate: f64,
    params: (f64, f64),
}

/// A sparse matrix by rows (compressed sparse rows).
#[derive(Clone, Debug, Default, PartialEq)]
struct Sparse {
    start: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

impl Sparse {
    /// `(A·x)_i`.
    fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let (a, b) = (self.start[i], self.start[i + 1]);
        self.col[a..b].iter().zip(&self.val[a..b]).map(|(&j, v)| v * x[j as usize]).sum()
    }
}

/// Masses from the measured self-links: `m_i = √S(i,i)`.
pub fn masses(links: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|i| links[i * n + i].max(0.0).sqrt().max(1e-9)).collect()
}

/// A speaker's credibility, emerging from what was learned: the speaker's
/// measured link to `SELF` (for the user's own words, `SELF`'s self-link, the
/// accumulated information behind the self). No parameter: a speaker the
/// user has never thought about together with themselves moves nothing.
pub fn credibility(link: impl Fn(usize, usize) -> f64, n: usize, speaker: Option<u32>, me: Option<u32>) -> f64 {
    match (speaker, me) {
        (Some(s), Some(m)) => link(s as usize, m as usize).max(0.0),
        (None, Some(m)) => link(m as usize, m as usize).max(0.0),
        // No self point: the mean self-link stands in for "the reader".
        (s, None) => {
            let mean = (0..n).map(|i| link(i, i)).sum::<f64>() / n.max(1) as f64;
            s.map_or(mean, |s| link(s as usize, s as usize).min(mean))
        }
    }
}

impl Mind {
    /// Build the layer from a map: `home` the Galileo positions, `links` the
    /// measured links (`n × n`, self-links on the diagonal), `last` the step
    /// each link was last strengthened, `clock` the steps read so far, and
    /// `unit` the fixed unit the map's scalar products carry (so the coupling
    /// is back in link units).
    pub fn new(home: Points, links: &[f64], last: &[u32], clock: f64, unit: f64, cfg: &FinkConfig) -> Mind {
        let n = home.n();
        let mass = masses(links, n);
        // Every pair's signed scalar product on every axis in one matrix
        // product (G = X·g·Xᵀ, on the GPU when there is one); squared
        // distances follow exactly: d²(i,j) = G(i,i) + G(j,j) − 2·G(i,j).
        let mut centred = crate::accel::current().signed_gram(&home.coords.data, n, home.dims(), home.real_dims);
        let g = &centred;
        let d2 = |i: usize, j: usize| g[i * n + i] + g[j * n + j] - 2.0 * g[i * n + j];
        // Near the light cone (σ → 0) |σ| is held at 10% of the mean
        // distance (1% of the mean squared distance).
        let pairs = (n * n.saturating_sub(1) / 2).max(1) as f64;
        // Rows in parallel, summed in row order: the same floor on every run.
        let rows: Vec<f64> = (0..n).into_par_iter().map(|i| (i + 1..n).map(|j| d2(i, j).abs()).sum::<f64>()).collect();
        let mean = rows.iter().sum::<f64>() / pairs;
        let floor2 = 1e-2 * mean.max(1e-300);
        let springs: Vec<Spring> = (0..n)
            .into_par_iter()
            .flat_map_iter(|i| {
                (i + 1..n).filter(move |&j| links[i * n + j] > 0.0).map(move |j| {
                    let s = links[i * n + j];
                    Spring {
                        a: i as u32,
                        b: j as u32,
                        rest2: d2(i, j),
                        scale2: floor2,
                        strength: cfg.stiffness * s,
                        measured: cfg.stiffness * s,
                        last: last.get(i * n + j).copied().unwrap_or(0) as f64,
                        kind: SpringKind::Anchor,
                    }
                })
            })
            .collect();
        let unit = unit.max(1e-300);
        centred.par_iter_mut().for_each(|c| *c /= unit);
        let centred = std::sync::Arc::new(centred);
        let dims = home.dims();
        let mut mind = Mind {
            at: home.clone(),
            velocity: Coords::zeros(n, dims),
            osc: vec![[0.0, 0.0]; n],
            line: vec![Vec::new(); n],
            home,
            mass,
            springs,
            clock,
            centred,
            by_concept: Vec::new(),
            rate: 0.0,
            prev_tension: vec![0.0; n],
            rising: vec![false; n],
            peak: vec![0.0; n],
            responses: 0,
            pinned: vec![false; n],
            cache: StiffnessCache::default(),
        };
        mind.reindex();
        mind
    }

    fn reindex(&mut self) {
        self.cache.ok = false;
        let mut by = vec![Vec::new(); self.home.n()];
        for (k, s) in self.springs.iter().enumerate() {
            by[s.a as usize].push(k);
            by[s.b as usize].push(k);
        }
        self.by_concept = by;
    }

    /// Number of concepts.
    pub fn n(&self) -> usize {
        self.home.n()
    }

    /// Add a message spring between `a` and `b` with the rest length the
    /// message implies (`rest2`, signed squared) and stiffness `k`. Its line
    /// is linear around the distance it has to bridge.
    pub fn add_message(&mut self, a: u32, b: u32, rest2: f64, k: f64) {
        let now = self.at.dist2(a as usize, b as usize);
        // The light-cone floor: 1% of the squared gap it bridges.
        let scale2 = (1e-2 * now.abs()).max(1e-2 * rest2.abs()).max(1e-24);
        self.springs.push(Spring {
            a,
            b,
            rest2,
            scale2,
            strength: k,
            measured: k,
            last: self.clock,
            kind: SpringKind::Message,
        });
        let k = self.springs.len() - 1;
        self.by_concept[a as usize].push(k);
        self.by_concept[b as usize].push(k);
        self.cache.ok = false;
        // Each end swings along the line toward the other; B's oscillators
        // get a nudge of opposite sign on the two ends.
        let delta: Vec<f64> = self.at.row(b as usize).iter().zip(self.at.row(a as usize)).map(|(x, y)| x - y).collect();
        self.line[a as usize] = delta.clone();
        self.line[b as usize] = delta.iter().map(|x| -x).collect();
        self.osc[a as usize][0] += 0.1;
        self.osc[b as usize][0] -= 0.1;
    }

    /// Rebuild when spring parameters change. Advancing the clock shares one exact exponential.
    fn ensure_cache(&mut self, cfg: &FinkConfig) {
        let tau = cfg.recency;
        let params = (cfg.coupling, cfg.stiffness);
        let c = &self.cache;
        if c.ok && c.tau == tau && c.k.len() == self.springs.len() && c.clock <= self.clock && c.params == params {
            return;
        }
        let n = self.n();
        let rho: Vec<f64> =
            self.springs.iter().map(|s| (-(self.clock - s.last).max(0.0) / tau.max(1e-12)).exp()).collect();
        let k: Vec<f64> = self.springs.iter().zip(&rho).map(|(s, r)| s.strength * r).collect();
        let sum = self.by_concept.iter().map(|ks| ks.iter().map(|&j| k[j]).sum()).collect();
        let (mut couple, mut couple_sum, mut couple_rate) = (Sparse::default(), Vec::new(), 0.0f64);
        if cfg.formulation == Formulation::StuartLandau {
            let rows: Vec<(Vec<(u32, f64)>, f64)> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let mut rate = 0.0;
                    let row: Vec<(u32, f64)> = self.by_concept[i]
                        .iter()
                        .map(|&q| {
                            let s = &self.springs[q];
                            let j = if s.a as usize == i { s.b as usize } else { s.a as usize };
                            let (g, r) = match s.kind {
                                // Anchors couple through the centred scalar products (signed).
                                SpringKind::Anchor => (
                                    cfg.coupling * cfg.stiffness * self.centred[i * n + j] * rho[q],
                                    cfg.stiffness * self.centred[i * n + j].abs(),
                                ),
                                // A message spring attracts (rest shorter than now) or repels.
                                SpringKind::Message => {
                                    let toward = if s.rest2 < self.home.dist2(i, j) { 1.0 } else { -1.0 };
                                    (cfg.coupling * toward * k[q], s.strength)
                                }
                            };
                            rate += r;
                            (j as u32, g)
                        })
                        .collect();
                    (row, cfg.coupling * rate / self.mass[i])
                })
                .collect();
            couple.start.push(0);
            for (row, rate) in rows {
                couple_sum.push(row.iter().map(|x| x.1).sum());
                couple_rate = couple_rate.max(rate);
                for (j, g) in row {
                    couple.col.push(j);
                    couple.val.push(g);
                }
                couple.start.push(couple.col.len());
            }
        }
        let couple = std::sync::Arc::new(couple);
        self.cache =
            StiffnessCache { ok: true, clock: self.clock, tau, rho, k, sum, couple, couple_sum, couple_rate, params };
    }

    fn cached(&self, tau: f64) -> bool {
        let c = &self.cache;
        c.ok && c.tau == tau && c.k.len() == self.springs.len() && c.clock <= self.clock
    }

    /// The common recency factor since the cache was filled.
    fn decay(&self, tau: f64) -> f64 {
        (-(self.clock - self.cache.clock).max(0.0) / tau.max(1e-12)).exp()
    }

    fn k_of(&self, k: usize, tau: f64) -> f64 {
        if self.cached(tau) {
            self.cache.k[k] * self.decay(tau)
        } else {
            self.springs[k].stiffness(self.clock, tau)
        }
    }

    fn rho_of(&self, k: usize, tau: f64) -> f64 {
        if self.cached(tau) {
            self.cache.rho[k] * self.decay(tau)
        } else {
            (-(self.clock - self.springs[k].last).max(0.0) / tau.max(1e-12)).exp()
        }
    }

    /// Effective stiffness of a concept: the sum over its springs.
    pub fn effective_stiffness(&self, i: usize, tau: f64) -> f64 {
        if self.cached(tau) {
            return self.cache.sum[i] * self.decay(tau);
        }
        self.by_concept[i].iter().map(|&k| self.springs[k].stiffness(self.clock, tau)).sum()
    }

    /// Natural frequency `√(K/m)` (radians per cycle).
    pub fn natural_frequency(&self, i: usize, tau: f64) -> f64 {
        (self.effective_stiffness(i, tau) / self.mass[i]).max(0.0).sqrt()
    }

    /// A spring's force factor `f` (force on `a` is `−f·g·Δ`, on `b` `+f·g·Δ`)
    /// and its tension `|K(d − d_eq)|` near rest.
    fn spring_force(&self, idx: usize, tau: f64, delta: &mut [f64]) -> (f64, f64) {
        let s = &self.springs[idx];
        let (a, b) = (s.a as usize, s.b as usize);
        for ((d, x), y) in delta.iter_mut().zip(self.at.row(a)).zip(self.at.row(b)) {
            *d = x - y;
        }
        let d2 = self.at.dot(delta, delta);
        let k = self.k_of(idx, tau);
        let (sigma, rest) = (crate::space::signed_sqrt(d2), crate::space::signed_sqrt(s.rest2));
        let ell = sigma.abs().max(s.scale2.sqrt());
        let f = k * (sigma - rest) / ell;
        (f, (k * (sigma - rest)).abs())
    }

    /// Forces on every concept (formulation A), each concept's tension, and
    /// the fastest local rate `√(Σ k_local / m)` (for the step size). Each
    /// concept sums its own springs, in parallel.
    fn forces(&self, tau: f64) -> (Coords, Vec<f64>, f64) {
        let (n, dims, r) = (self.n(), self.home.dims(), self.home.real_dims);
        let rows: Vec<(Vec<f64>, f64, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut f_i = vec![0.0; dims];
                let (mut tension, mut local) = (0.0, 0.0);
                let mut delta = vec![0.0; dims];
                for &k in &self.by_concept[i] {
                    let s = &self.springs[k];
                    let (f, t) = self.spring_force(k, tau, &mut delta);
                    tension += t;
                    // A bound on the spring's local stiffness:
                    // K·|Δ|²/ℓ²·(1 + |σ − σ_eq|/ℓ).
                    let d2 = self.at.dot(&delta, &delta);
                    let e2: f64 = delta.iter().map(|x| x * x).sum();
                    let ell = d2.abs().sqrt().max(s.scale2.sqrt());
                    let stretch = (crate::space::signed_sqrt(d2) - crate::space::signed_sqrt(s.rest2)).abs();
                    local += self.k_of(k, tau) * e2 / (ell * ell) * (1.0 + stretch / ell);
                    // Δ = x_a − x_b: the force on a is −f·g·Δ, on b +f·g·Δ.
                    let sign = if s.a as usize == i { -1.0 } else { 1.0 };
                    for kk in 0..dims {
                        let g = if kk < r { 1.0 } else { -1.0 };
                        f_i[kk] += sign * f * g * delta[kk];
                    }
                }
                (f_i, tension, (local / self.mass[i]).sqrt())
            })
            .collect();
        let mut force = Coords::zeros(n, dims);
        let mut tension = vec![0.0; n];
        let mut rate = 0.0f64;
        for (i, (f_i, t, q)) in rows.into_iter().enumerate() {
            force.row_mut(i).copy_from_slice(&f_i);
            tension[i] = t;
            rate = rate.max(q);
        }
        (force, tension, rate)
    }

    /// Tension of each concept in formulation B: the activator's pull through
    /// its couplings.
    fn sl_terms(&self, cfg: &FinkConfig) -> (Vec<[f64; 2]>, Vec<f64>) {
        let n = self.n();
        let tau = cfg.recency;
        let c = &self.cache;
        let sparse = self.cached(tau) && c.couple.start.len() == n + 1 && c.params == (cfg.coupling, cfg.stiffness);
        let f = self.decay(tau);
        let x: Vec<f64> = self.osc.iter().map(|z| z[0]).collect();
        // Small maps stay on one thread: there the threads cost more than they save.
        let terms: Vec<([f64; 2], f64)> = (0..n)
            .into_par_iter()
            .with_min_len(512)
            .map(|i| {
                let m = self.mass[i];
                let coupled = if sparse {
                    // Σ_j A_ij (x_j − x_i) = (A·x)_i − (Σ_j A_ij)·x_i, all decayed by f.
                    f * (c.couple.row_dot(i, &x) - c.couple_sum[i] * x[i]) / m
                } else {
                    let mut coupled = 0.0;
                    for &k in &self.by_concept[i] {
                        let s = &self.springs[k];
                        let j = if s.a as usize == i { s.b as usize } else { s.a as usize };
                        let g = match s.kind {
                            // Anchors couple through the centred scalar products (signed).
                            SpringKind::Anchor => {
                                cfg.coupling * cfg.stiffness * self.centred[i * n + j] * self.rho_of(k, tau)
                            }
                            // A message spring attracts (rest shorter than now) or repels.
                            SpringKind::Message => {
                                let toward = if s.rest2 < self.home.dist2(i, j) { 1.0 } else { -1.0 };
                                cfg.coupling * toward * self.k_of(k, tau)
                            }
                        };
                        coupled += g / m * (x[j] - x[i]);
                    }
                    coupled
                };
                let [a, b] = self.osc[i];
                let r2 = a * a + b * b;
                // Damped by C exactly as Fink's spring (μ = −C/2m): the coupling
                // alone can destabilise the rest state (a Turing instability).
                let mu = -cfg.damping / (2.0 * m);
                let w = if sparse { (c.sum[i] * f / m).max(0.0).sqrt() } else { self.natural_frequency(i, tau) };
                ([(mu - r2) * a - w * b + coupled, (mu - r2) * b + w * a], coupled.abs() + w * r2.sqrt())
            })
            .collect();
        terms.into_iter().unzip()
    }

    fn fastest(&self, cfg: &FinkConfig) -> f64 {
        let n = self.n();
        let w = (0..n).map(|i| self.natural_frequency(i, cfg.recency)).fold(0.0f64, f64::max);
        let damp = (0..n).map(|i| cfg.damping / self.mass[i]).fold(0.0f64, f64::max);
        // B's coupling sets its own rate.
        let couple = match cfg.formulation {
            Formulation::Springs => 0.0,
            Formulation::StuartLandau if self.cached(cfg.recency) && self.cache.couple.start.len() == n + 1 => {
                self.cache.couple_rate
            }
            Formulation::StuartLandau => (0..n)
                .into_par_iter()
                .map(|i| {
                    let sum: f64 = self.by_concept[i]
                        .iter()
                        .map(|&k| {
                            let s = &self.springs[k];
                            let j = if s.a as usize == i { s.b as usize } else { s.a as usize };
                            match s.kind {
                                SpringKind::Anchor => cfg.stiffness * self.centred[i * n + j].abs(),
                                SpringKind::Message => s.strength,
                            }
                        })
                        .sum();
                    cfg.coupling * sum / self.mass[i]
                })
                .reduce(|| 0.0f64, f64::max),
        };
        w.max(damp).max(couple).max(self.rate).max(1e-6)
    }

    /// One integration step of `dt` cycles; returns each concept's tension.
    pub fn step(&mut self, dt: f64, cfg: &FinkConfig) -> Vec<f64> {
        self.ensure_cache(cfg);
        match cfg.formulation {
            Formulation::Springs => {
                let (force, tension, rate) = self.forces(cfg.recency);
                self.rate = rate;
                for i in 0..self.n() {
                    if self.pinned[i] {
                        continue;
                    }
                    let m = self.mass[i];
                    let v = self.velocity.row_mut(i);
                    for k in 0..v.len() {
                        v[k] += dt * (force.row(i)[k] - cfg.damping * v[k]) / m;
                    }
                    let v = v.to_vec();
                    for (x, vk) in self.at.row_mut(i).iter_mut().zip(v) {
                        *x += dt * vk;
                    }
                }
                self.clock += dt;
                tension
            }
            Formulation::StuartLandau => {
                // Heun's method (second order) on the oscillator plane.
                let (k1, tension) = self.sl_terms(cfg);
                let start = self.osc.clone();
                for (z, d) in self.osc.iter_mut().zip(&k1) {
                    z[0] += dt * d[0];
                    z[1] += dt * d[1];
                }
                let (k2, _) = self.sl_terms(cfg);
                for ((z, s), (d1, d2)) in self.osc.iter_mut().zip(&start).zip(k1.iter().zip(&k2)) {
                    z[0] = s[0] + 0.5 * dt * (d1[0] + d2[0]);
                    z[1] = s[1] + 0.5 * dt * (d1[1] + d2[1]);
                }
                for (z, &p) in self.osc.iter_mut().zip(&self.pinned) {
                    if p {
                        *z = [0.0, 0.0];
                    }
                }
                self.clock += dt;
                tension
            }
        }
    }

    /// A concept's excursion: in A the displacement from its Galileo position
    /// along its line; in B the activator.
    pub fn excursion(&self, i: usize, cfg: &FinkConfig) -> (f64, f64) {
        match cfg.formulation {
            Formulation::Springs => {
                let line = &self.line[i];
                let len = line.iter().map(|x| x * x).sum::<f64>().sqrt();
                if len == 0.0 {
                    // No line yet: the size of the displacement, and how fast
                    // it grows.
                    let u: Vec<f64> = self.at.row(i).iter().zip(self.home.row(i)).map(|(x, h)| x - h).collect();
                    let size = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let rate = if size > 0.0 {
                        self.velocity.row(i).iter().zip(&u).map(|(v, x)| v * x).sum::<f64>() / size
                    } else {
                        0.0
                    };
                    return (size, rate);
                }
                let u: f64 = self.at.row(i).iter().zip(self.home.row(i)).zip(line).map(|((x, h), l)| (x - h) * l).sum();
                let v: f64 = self.velocity.row(i).iter().zip(line).map(|(v, l)| v * l).sum();
                (u / len, v / len)
            }
            Formulation::StuartLandau => (self.osc[i][0], self.osc[i][1]),
        }
    }

    /// Each concept's oscillation (amplitude and phase) now.
    pub fn oscillation(&self, cfg: &FinkConfig) -> Vec<Oscillation> {
        (0..self.n())
            .map(|i| match cfg.formulation {
                Formulation::Springs => {
                    let (s, v) = self.excursion(i, cfg);
                    let w = self.natural_frequency(i, cfg.recency).max(1e-12);
                    Oscillation { amplitude: (s * s + (v / w).powi(2)).sqrt(), phase: (-v / w).atan2(s) }
                }
                Formulation::StuartLandau => {
                    let [a, b] = self.osc[i];
                    Oscillation { amplitude: (a * a + b * b).sqrt(), phase: b.atan2(a) }
                }
            })
            .collect()
    }

    /// A cognitive response by concept `i` at the peak of its tension: it
    /// reaffirms its existing distance relations, strengthening its anchoring
    /// springs by a share of their measured strength and refreshing their
    /// recency (Fink & Kaplowitz 1993 §II.A.4 and note 7).
    fn respond(&mut self, i: usize, gain: f64) {
        for &k in &self.by_concept[i] {
            let s = &mut self.springs[k];
            if s.kind == SpringKind::Anchor {
                s.strength += gain * s.measured;
                s.last = self.clock;
            }
        }
        self.cache.ok = false;
        self.responses += 1;
    }

    /// One step with the cognitive responses: a concept whose tension has
    /// just peaked (the turning point of its swing, furthest from
    /// equilibrium) while its belief is still under threat (its excursion is
    /// at least a tenth of the largest it has had) responds.
    pub fn advance(&mut self, cfg: &FinkConfig) {
        let dt = (0.2 / self.fastest(cfg)).min(0.5);
        self.step_with_feedback(dt, cfg);
    }

    /// Let the layer swing until it settles (or `cfg.max_cycles` pass),
    /// watching `watch` (their excursions are recorded once per cycle).
    pub fn settle(&mut self, watch: &[u32], cfg: &FinkConfig) -> Settling {
        use std::sync::atomic::{AtomicU64, Ordering};
        let (start, responses) = (self.clock, self.responses);
        // What ended it? The same start with no damping: if the swinging
        // still stops, the network froze it (oscillation death); otherwise
        // the damping did. The twin runs at the same time as the settling,
        // as far as the settling went (at least one cycle): it reads the
        // settling's length once that is known and, if it ran past it, its
        // verdict is taken only up to that length, so the outcome is exactly
        // what running the two one after the other gives.
        let mut twin = self.clone();
        // Bounded only by the settling's length, as when it ran afterwards.
        let free = FinkConfig { damping: 0.0, max_cycles: f64::INFINITY, ..cfg.clone() };
        let limit = AtomicU64::new(f64::INFINITY.to_bits());
        let ((times, traces, still, _), (_, _, twin_still, twin_last)) = rayon::join(
            || {
                let run = self.run_until(watch, cfg, &|| f64::INFINITY);
                limit.store((self.clock - start).max(1.0).to_bits(), Ordering::Release);
                run
            },
            || twin.run_until(watch, &free, &|| f64::from_bits(limit.load(Ordering::Acquire))),
        );
        let cycles = self.clock - start;
        let outcome = if !still {
            Outcome::Swinging
        } else {
            let twin_still = twin_still && twin_last < cycles.max(1.0);
            let camps = self.camps(watch, cfg);
            match (twin_still, camps) {
                (true, Some(camps)) => Outcome::OscillationDeath { camps },
                _ => Outcome::Damped,
            }
        };
        Settling {
            outcome,
            cycles,
            times,
            traces,
            responses: self.responses - responses,
            oscillation: self.oscillation(cfg),
        }
    }

    /// Integrate until the swinging stops or the cycles run out; returns the
    /// sampling times, the watched excursions and whether it stopped. The
    /// swinging has stopped when, over the last four periods of the slowest
    /// watched concept, no watched excursion reverses by more than 0.1% of
    /// the largest excursion it has had: it rests, creeps (overdamped), or is
    /// frozen in a split that may still drift along a slow mode.
    /// It also stops once `limit()` cycles have passed (read every step); the
    /// last value returned is how far it had run before its final step.
    fn run_until(
        &mut self,
        watch: &[u32],
        cfg: &FinkConfig,
        limit: &(dyn Fn() -> f64 + Sync),
    ) -> (Vec<f64>, Vec<Vec<f64>>, bool, f64) {
        self.refresh_rate(cfg);
        let start = self.clock;
        for i in 0..self.n() {
            self.peak[i] = 0.0;
        }
        let fast = self.fastest(cfg);
        let sample = (0.25 / fast).min(1.0);
        let min_cycles = 4.0 * std::f64::consts::TAU / self.slowest_watched(watch, cfg).max(1e-6);
        let mut times = Vec::new();
        let mut traces = vec![Vec::new(); watch.len()];
        let window = ((min_cycles / sample) as usize).max(40);
        let mut next = start;
        let mut still = false;
        let mut steps = 0usize;
        let mut last = 0.0;
        while self.clock - start < cfg.max_cycles.min(limit()) && steps < cfg.max_steps {
            last = self.clock - start;
            self.advance(cfg);
            steps += 1;
            if self.clock >= next {
                times.push(self.clock - start);
                for (t, &i) in traces.iter_mut().zip(watch) {
                    t.push(self.excursion(i as usize, cfg).0);
                }
                next += sample;
                if traces.iter().any(|t| t.last().is_some_and(|x| !x.is_finite())) {
                    break; // blew up: reported as still swinging, never as settled
                }
                if self.clock - start > min_cycles && times.len() > window {
                    let quiet = traces.iter().all(|t| {
                        let big = t.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                        Settling::changes_of_direction(&t[t.len() - window..], 1e-3 * big.max(1e-300)) == 0
                    });
                    if quiet {
                        still = true;
                        break;
                    }
                }
            }
        }
        (times, traces, still, last)
    }

    /// Two camps, if the watched concepts and their neighbours ended on both
    /// sides: in A by the sign of each concept's displacement along the first
    /// watched concept's line, in B by the sign of its activator.
    fn camps(&self, watch: &[u32], cfg: &FinkConfig) -> Option<[Vec<u32>; 2]> {
        let line = watch.first().map(|&w| self.line[w as usize].clone()).unwrap_or_default();
        let (mut up, mut down) = (Vec::new(), Vec::new());
        for i in 0..self.n() {
            let x = match cfg.formulation {
                Formulation::Springs => {
                    self.at.row(i).iter().zip(self.home.row(i)).zip(&line).map(|((x, h), l)| (x - h) * l).sum::<f64>()
                }
                Formulation::StuartLandau => self.osc[i][0],
            };
            if x > 1e-6 {
                up.push(i as u32);
            } else if x < -1e-6 {
                down.push(i as u32);
            }
        }
        (!up.is_empty() && !down.is_empty()).then_some([up, down])
    }

    fn slowest_watched(&self, watch: &[u32], cfg: &FinkConfig) -> f64 {
        watch.iter().map(|&i| self.natural_frequency(i as usize, cfg.recency)).fold(f64::INFINITY, f64::min)
    }

    /// Measure the springs' local rate now, so the first step is sized right.
    fn refresh_rate(&mut self, cfg: &FinkConfig) {
        if cfg.formulation == Formulation::Springs {
            self.rate = self.forces(cfg.recency).2;
        }
    }

    /// [`Mind::advance`] with a given step.
    fn step_with_feedback(&mut self, dt: f64, cfg: &FinkConfig) {
        let tension = self.step(dt, cfg);
        if cfg.feedback {
            for i in 0..self.n() {
                let up = tension[i] > self.prev_tension[i];
                let (u, _) = self.excursion(i, cfg);
                self.peak[i] = self.peak[i].max(u.abs());
                if self.rising[i] && !up && u.abs() > 0.1 * self.peak[i] && self.peak[i] > 0.0 && !self.pinned[i] {
                    self.respond(i, cfg.feedback_gain);
                }
                self.rising[i] = up;
            }
        }
        self.prev_tension = tension;
    }

    /// Each concept's tension now.
    pub fn tension_now(&self, cfg: &FinkConfig) -> Vec<f64> {
        match cfg.formulation {
            Formulation::Springs => self.forces(cfg.recency).1,
            Formulation::StuartLandau => self.sl_terms(cfg).1,
        }
    }

    /// Think about some concepts: set them swinging and let the layer run
    /// for `cycles`; returns how much each concept was in play (the largest
    /// excursion it reached, from its Galileo position in A or of its
    /// oscillator in B), scaled so the most active concept is 1. Cognitive
    /// responses fire at peak tension when `cfg.feedback` is on.
    pub fn think(&mut self, concepts: &[u32], cycles: f64, cfg: &FinkConfig) -> Vec<f64> {
        let n = self.n();
        let mut play = vec![0.0f64; n];
        if concepts.is_empty() || n == 0 {
            return play;
        }
        let tau = cfg.recency;
        for &c in concepts {
            let c = c as usize;
            match cfg.formulation {
                Formulation::StuartLandau => self.osc[c][0] += 0.5,
                Formulation::Springs => {
                    // A push toward the concept's stiffest partner: the
                    // association it is pulled to first.
                    let partner = self.by_concept[c]
                        .iter()
                        .map(|&k| &self.springs[k])
                        .max_by(|x, y| x.stiffness(self.clock, tau).total_cmp(&y.stiffness(self.clock, tau)))
                        .map(|s| if s.a as usize == c { s.b as usize } else { s.a as usize });
                    if let Some(p) = partner {
                        let dir: Vec<f64> = self.at.row(p).iter().zip(self.at.row(c)).map(|(x, y)| x - y).collect();
                        let len = dir.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
                        self.line[c] = dir.clone();
                        let speed = 0.1 * len * self.natural_frequency(c, tau).max(1e-6);
                        for (v, d) in self.velocity.row_mut(c).iter_mut().zip(&dir) {
                            *v += speed * d / len;
                        }
                    }
                }
            }
        }
        self.refresh_rate(cfg);
        let start = self.clock;
        let home = self.home.clone();
        let size = |m: &Mind, i: usize| match cfg.formulation {
            Formulation::StuartLandau => (m.osc[i][0].powi(2) + m.osc[i][1].powi(2)).sqrt(),
            Formulation::Springs => {
                m.at.row(i).iter().zip(home.row(i)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt()
            }
        };
        // What was already swinging (left from earlier thoughts) counts too;
        // the query's own swing is the measure (1).
        let mut steps = 0usize;
        while self.clock - start < cycles && steps < cfg.max_steps {
            self.advance(cfg);
            steps += 1;
            for (i, p) in play.iter_mut().enumerate() {
                *p = p.max(size(self, i));
            }
        }
        let top = concepts.iter().map(|&c| play[c as usize]).fold(0.0f64, f64::max);
        let top = if top > 0.0 { top } else { play.iter().fold(0.0f64, |m, &x| m.max(x)) };
        // Scaled by the query's own swing; whatever swings harder still
        // counts as fully in play.
        let play: Vec<f64> = play.iter().map(|&x| if top > 0.0 { (x / top).min(1.0) } else { 0.0 }).collect();
        if play.iter().all(|x| x.is_finite()) {
            play
        } else {
            vec![0.0; n]
        }
    }

    /// The largest Lyapunov exponent (per cycle) of the layer's own motion,
    /// by Benettin's method: a twin started `1e-8` away, renormalised every
    /// cycle, for `cycles` cycles.
    pub fn lyapunov(&self, cfg: &FinkConfig, cycles: f64) -> f64 {
        let eps = 1e-8;
        let mut a = self.clone();
        a.refresh_rate(cfg);
        let mut b = a.clone();
        let flat = |m: &Mind| -> Vec<f64> {
            match cfg.formulation {
                Formulation::Springs => m.at.coords.data.iter().chain(&m.velocity.data).copied().collect(),
                Formulation::StuartLandau => m.osc.iter().flat_map(|z| [z[0], z[1]]).collect(),
            }
        };
        let set = |m: &mut Mind, s: &[f64]| match cfg.formulation {
            Formulation::Springs => {
                let k = m.at.coords.data.len();
                m.at.coords.data.copy_from_slice(&s[..k]);
                m.velocity.data.copy_from_slice(&s[k..]);
            }
            Formulation::StuartLandau => {
                for (z, c) in m.osc.iter_mut().zip(s.chunks(2)) {
                    *z = [c[0], c[1]];
                }
            }
        };
        let base = flat(&a);
        let len = base.len().max(1) as f64;
        let mut s = base.clone();
        for (k, x) in s.iter_mut().enumerate() {
            *x += eps * if k % 2 == 0 { 1.0 } else { -1.0 } / len.sqrt();
        }
        set(&mut b, &s);
        let (mut sum, mut t, mut next) = (0.0, 0.0, 1.0);
        let start = a.clock;
        while t < cycles {
            // Each copy responds to its own tension peaks: that is where the
            // responses' chaos comes from. Both take the same steps, so the
            // integration error is the same in both and only the
            // perturbation separates them.
            let dt = (0.2 / a.fastest(cfg).max(b.fastest(cfg))).min(0.5);
            a.step_with_feedback(dt, cfg);
            b.step_with_feedback(dt, cfg);
            t = a.clock - start;
            if t >= next {
                let (fa, fb) = (flat(&a), flat(&b));
                let d = fa.iter().zip(&fb).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
                if !d.is_finite() {
                    return f64::NAN; // the integration blew up: no exponent
                }
                let d = d.max(1e-300);
                sum += (d / eps).ln();
                let renorm: Vec<f64> = fa.iter().zip(&fb).map(|(x, y)| x + (y - x) * eps / d).collect();
                set(&mut b, &renorm);
                next += 1.0;
            }
        }
        sum / t.max(1e-12)
    }
}
