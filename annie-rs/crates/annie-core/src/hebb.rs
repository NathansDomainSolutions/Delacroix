//! Fire together, wire together.
//!
//! A window slides through each document. The words inside it fire
//! (activation 1); every neuron loses `decay` of its activation per step. Each
//! pair of neurons that is active at the same time strengthens its symmetric
//! link `W` by Hebb's rule, **including each neuron with itself**, as Pony's
//! `hebb` does since January 1993 (`win += av_i·av_j·h` with `i = j`):
//!
//! ```text
//! c_ij = a_i · a_j · b_ij
//! W_ij ← W_ij · (1 − weight_decay · (1 − c_ij)) + learning_rate · c_ij
//! ```
//!
//! The self-link `W_ii` is each concept's measured squared vector length, the
//! diagonal of the scalar-product matrix. Nothing clips the links (Pony does
//! not): a frequent concept is a long vector. `b_ij` is 1, or Huey's
//! sentence-boundary weight (`sentence_boundary_weight`, 0.25 in Huey) when
//! the two words were last read in different sentences.
//!
//! With no forgetting every step adds `learning_rate · a aᵀ` (the outer
//! product of the activation vector with itself), so `W` is a Gram matrix of
//! the reading history: `W_ii + W_jj − 2 W_ij = learning_rate · Σ_t (a_i − a_j)²`.
//!
//! With `spread_while_reading` (CATPAC's rule) activation also flows through
//! the links after the window fires, for `cycles` cycles: a neuron whose
//! input `x = a_j + Σᵢ W_ij aᵢ` exceeds the threshold takes `transfer(x)`,
//! the same rule replies use. Neurons in the window stay at 1 when clamped.
//!
//! The window can also have a smooth shape ([`WindowShape`]): instead of
//! firing at 1 for exactly `window_size` words, a word's activation follows a
//! fading profile `φ(age)` after it is read (temporal, Gaussian, tent, or a
//! jittered box). That is anti-aliasing applied to reading: a hard box counts a
//! word 7 places away fully and one 8 places away not at all; a smooth fade
//! does not. The text is read one word at a time; at each word every neuron
//! read recently has activation `φ(age)` (dropped below [`PROFILE_FLOOR`]),
//! and Hebb's rule wires the active pairs exactly as above.
//!
//! Word order is learned separately, like spike-timing-dependent plasticity: a
//! word that fires *before* another strengthens the forward link `F`.

use crate::config::{Config, WindowShape};
use crate::mat::Mat32;
use std::ops::Range;

/// The window positions of a stream of length `len`: starts `0, slide, ...`
/// while `start + window ≤ len`, and always at least one window.
pub fn windows(len: usize, window: usize, slide: usize) -> Vec<Range<usize>> {
    if len < window {
        return std::iter::once(0..len).collect();
    }
    (0..=len - window).step_by(slide.max(1)).map(|s| s..s + window).collect()
}

/// The sparse activation state of the reading neurons.
struct Firing {
    a: Vec<f64>,
    active: Vec<u32>,
    keep: f64,
    epsilon: f64,
    /// The sentence each neuron was last read in.
    sentence: Vec<u32>,
    /// Co-firing weight across a sentence boundary (1 = no boundary effect).
    boundary: f64,
}

impl Firing {
    fn new(n: usize, config: &Config) -> Self {
        Firing {
            a: vec![0.0; n],
            active: Vec::new(),
            keep: 1.0 - config.decay,
            epsilon: config.activation_epsilon,
            sentence: vec![0; n],
            boundary: config.sentence_boundary_weight,
        }
    }

    /// Silence every neuron (a new document starts from zero).
    fn reset(&mut self) {
        for &i in &self.active {
            self.a[i as usize] = 0.0;
        }
        self.active.clear();
    }

    /// `a *= (1 − decay)`; activations below epsilon become exactly 0.
    fn decay(&mut self) {
        let (a, keep, eps) = (&mut self.a, self.keep, self.epsilon);
        self.active.retain(|&i| {
            let x = &mut a[i as usize];
            *x *= keep;
            if *x < eps {
                *x = 0.0;
                false
            } else {
                true
            }
        });
    }

    /// The words in the window fire: `a = 1` (ids of `-1` are ignored);
    /// `sentences` gives each window position's sentence.
    fn fire(&mut self, window: &[i32], sentences: &[u32]) {
        for (k, &id) in window.iter().enumerate() {
            if id >= 0 {
                self.sentence[id as usize] = sentences.get(k).copied().unwrap_or(0);
                let x = &mut self.a[id as usize];
                if *x == 0.0 {
                    self.active.push(id as u32);
                }
                *x = 1.0;
            }
        }
        self.active.sort_unstable();
    }

    /// CATPAC: let activation spread through the current links for `cycles`
    /// synchronous cycles. `window` holds the clamped neurons.
    fn spread(&mut self, w: &LazyWeights, window: &[i32], config: &Config, net: &mut [f64]) {
        let threshold = config.activation_threshold;
        for _ in 0..config.cycles {
            net.iter_mut().for_each(|x| *x = 0.0);
            for &i in &self.active {
                let ai = self.a[i as usize];
                for (j, x) in net.iter_mut().enumerate() {
                    // A neuron does not feed itself (Pony's `cycle` skips j = k).
                    if j != i as usize {
                        *x += ai * w.get(i as usize, j);
                    }
                }
            }
            for (j, &input) in net.iter().enumerate() {
                if input == 0.0 || (config.clamping && window.contains(&(j as i32))) {
                    continue;
                }
                let x = self.a[j] + input;
                if x <= threshold {
                    continue;
                }
                let v = config.transfer.apply(x as f32) as f64;
                if v >= self.epsilon {
                    if self.a[j] == 0.0 {
                        self.active.push(j as u32);
                    }
                    self.a[j] = v;
                }
            }
            self.active.sort_unstable();
        }
    }
}

/// Links weaker than this are exactly zero. Long-unused links decay as
/// `(1 − weight_decay)^steps` and would otherwise become subnormal floats,
/// which are very slow to compute with; the change to `W` is below 1e-30.
pub const FLUSH: f64 = 1e-30;

fn flush(v: f64) -> f64 {
    if v.abs() < FLUSH {
        0.0
    } else {
        v
    }
}

/// `W = s · W̃`: a global scale makes the decay of every link O(1) per step.
struct LazyWeights {
    n: usize,
    scaled: Vec<f64>,
    scale: f64,
    /// The reading step at which each link was last strengthened (0: never).
    last: Vec<u32>,
    /// Reading steps so far (the network's own clock).
    step: u32,
}

impl LazyWeights {
    fn new(n: usize) -> Self {
        LazyWeights { n, scaled: vec![0.0; n * n], scale: 1.0, last: vec![0; n * n], step: 0 }
    }
}

impl LazyWeights {
    /// The true weight `W_ij`, self-links included (the upper triangle and
    /// the diagonal are stored).
    fn get(&self, i: usize, j: usize) -> f64 {
        let (lo, hi) = (i.min(j), i.max(j));
        self.scaled[lo * self.n + hi] * self.scale
    }

    /// Wire together: decay every link, then reinforce the co-active pairs,
    /// each neuron with itself included. No clipping.
    fn wire_together(&mut self, firing: &Firing, learning_rate: f64, weight_decay: f64) {
        let old_scale = self.scale;
        self.step += 1;
        self.scale *= 1.0 - weight_decay;
        let s = self.scale;
        let active = &firing.active;
        for (x, &i) in active.iter().enumerate() {
            let ai = firing.a[i as usize];
            let si = firing.sentence[i as usize];
            let row = i as usize * self.n;
            for &j in &active[x..] {
                let b = if firing.sentence[j as usize] == si { 1.0 } else { firing.boundary };
                let c = ai * firing.a[j as usize] * b;
                let cell = &mut self.scaled[row + j as usize];
                let w_old = *cell * old_scale;
                *cell += (weight_decay * c * w_old + learning_rate * c) / s;
                if c > 0.0 {
                    self.last[row + j as usize] = self.step;
                }
            }
        }
        if self.scale < 1e-6 {
            for v in &mut self.scaled {
                *v = flush(*v * self.scale);
            }
            self.scale = 1.0;
        }
    }

    /// The true weights as a symmetric `f64` matrix (row-major), self-links
    /// on the diagonal.
    fn into_links(self) -> Links {
        let n = self.n;
        let (mut w, mut last) = (vec![0.0; n * n], vec![0u32; n * n]);
        for i in 0..n {
            for j in i..n {
                let v = flush(self.scaled[i * n + j] * self.scale);
                w[i * n + j] = v;
                w[j * n + i] = v;
                last[i * n + j] = self.last[i * n + j];
                last[j * n + i] = self.last[i * n + j];
            }
        }
        Links { s: w, last, steps: self.step }
    }
}

/// Smooth window shapes drop a word once its activation falls below this.
pub const PROFILE_FLOOR: f64 = 0.01;

/// The jittered box's window length for the word at `position` of stream
/// `stream`: `window ± 2`, from a fixed hash (reproducible, no randomness).
pub fn jitter_length(window: usize, stream: usize, position: usize) -> usize {
    let mut z =
        (stream as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (position as u64).wrapping_add(0x632B_E59B_D9B4_E019);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (window + (z % 5) as usize).saturating_sub(2).max(1)
}

/// Learning-rate gain that gives a smooth window the same total co-firing as
/// CATPAC's box of the same size, so links (and the activation they spread
/// in replies) keep their strength: `Σ_g Σ_k φ(k)φ(k+g)` for the box over the
/// same for the shape. The measured distances do not depend on it.
pub fn shape_gain(shape: WindowShape, window: usize) -> f64 {
    if shape == WindowShape::Box || window < 2 {
        return 1.0;
    }
    let reach = 64 * window;
    let phi = |k: usize| {
        let v = shape.profile(k, window, window);
        if v >= PROFILE_FLOOR {
            v
        } else {
            0.0
        }
    };
    let total = |f: &dyn Fn(usize) -> f64| -> f64 {
        (1..reach).map(|g| (0..reach - g).map(|k| f(k) * f(k + g)).sum::<f64>()).sum()
    };
    let boxed = (window * (window - 1) / 2) as f64;
    let smooth = total(&phi);
    if smooth > 0.0 {
        boxed / smooth
    } else {
        1.0
    }
}

/// Learn the symmetric association matrix `W` from training streams, as
/// `f32` (see [`train_scalar_products`] for the full-precision matrix).
pub fn train_associations(streams: &[Vec<i32>], n: usize, config: &Config) -> Mat32 {
    let w = train_scalar_products(streams, &[], n, config);
    Mat32::from_vec(n, w.into_iter().map(|x| x as f32).collect()).expect("n × n")
}

/// Learn the symmetric links `W` with measured self-links on the diagonal,
/// in full precision: the scalar products the map is measured from.
///
/// Streams hold neuron ids; `-1` marks a word cut by the vocabulary cap.
/// `sentences[s][t]` is the sentence of word `t` of stream `s` (for the
/// sentence-boundary weight; missing entries count as one sentence).
pub fn train_scalar_products(streams: &[Vec<i32>], sentences: &[Vec<u32>], n: usize, config: &Config) -> Vec<f64> {
    train_links(streams, sentences, n, config).s
}

/// What Hebbian reading leaves behind: the links with their self-links, and
/// when each link was last strengthened (its recency, on the network's own
/// clock of reading steps).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Links {
    /// Symmetric `n × n` links, row-major, self-links on the diagonal.
    pub s: Vec<f64>,
    /// The reading step at which each link was last strengthened (0: never).
    pub last: Vec<u32>,
    /// Reading steps in all.
    pub steps: u32,
}

/// Learn the links and their recency (see [`train_scalar_products`]).
pub fn train_links(streams: &[Vec<i32>], sentences: &[Vec<u32>], n: usize, config: &Config) -> Links {
    if config.window_shape != WindowShape::Box {
        return train_faded(streams, sentences, n, config);
    }
    let mut firing = Firing::new(n, config);
    let mut weights = LazyWeights::new(n);
    let mut net = vec![0.0; if config.spread_while_reading { n } else { 0 }];
    let none: Vec<u32> = Vec::new();
    for (s, stream) in streams.iter().enumerate() {
        let sent = sentences.get(s).unwrap_or(&none);
        firing.reset();
        for range in windows(stream.len(), config.window_size, config.slide) {
            firing.decay();
            firing.fire(&stream[range.clone()], sent.get(range.clone()).unwrap_or(&[]));
            if config.spread_while_reading {
                firing.spread(&weights, &stream[range], config, &mut net);
            }
            weights.wire_together(&firing, config.learning_rate, config.weight_decay);
        }
    }
    weights.into_links()
}

/// Smooth reading windows: one word per step; every neuron read recently has
/// activation `φ(age)`; spreading (if on) lights up neighbours for that step
/// only; then Hebb's rule wires the active pairs.
fn train_faded(streams: &[Vec<i32>], sentences: &[Vec<u32>], n: usize, config: &Config) -> Links {
    let shape = config.window_shape;
    let learning_rate = config.learning_rate * shape_gain(shape, config.window_size);
    let mut firing = Firing::new(n, config);
    let mut weights = LazyWeights::new(n);
    let mut net = vec![0.0; if config.spread_while_reading { n } else { 0 }];
    // For each neuron: the step it was last read and that reading's window length.
    let mut last = vec![(0usize, 0usize); n];
    let mut recent: Vec<u32> = Vec::new();
    for (s, stream) in streams.iter().enumerate() {
        let sent = sentences.get(s);
        firing.reset();
        recent.clear();
        for (t, &id) in stream.iter().enumerate() {
            if id >= 0 {
                last[id as usize] = (t, jitter_length(config.window_size, s, t));
                firing.sentence[id as usize] = sent.and_then(|x| x.get(t)).copied().unwrap_or(0);
                if !recent.contains(&(id as u32)) {
                    recent.push(id as u32);
                }
            }
            firing.reset();
            recent.retain(|&i| {
                let (read, length) = last[i as usize];
                let v = shape.profile(t - read, config.window_size, length);
                if v >= PROFILE_FLOOR {
                    firing.a[i as usize] = v;
                    firing.active.push(i);
                    true
                } else {
                    false
                }
            });
            firing.active.sort_unstable();
            if config.spread_while_reading && id >= 0 {
                firing.spread(&weights, &[id], config, &mut net);
            }
            weights.wire_together(&firing, learning_rate, config.weight_decay);
        }
    }
    weights.into_links()
}

/// Learn the forward links `F` (word order) from the author's streams:
/// in every window, for positions `p < q`,
/// `F[id_p][id_q] += learning_rate · order_decay^(q − p − 1)`.
pub fn train_order(streams: &[&[i32]], n: usize, config: &Config) -> Mat32 {
    let mut f = vec![0.0f64; n * n];
    let powers: Vec<f64> = (0..config.window_size).map(|k| config.order_decay.powi(k as i32)).collect();
    for stream in streams {
        for range in windows(stream.len(), config.window_size, config.slide) {
            let win = &stream[range];
            for p in 0..win.len() {
                if win[p] < 0 {
                    continue;
                }
                let from = win[p] as usize * n;
                for q in p + 1..win.len() {
                    if win[q] >= 0 && win[q] != win[p] {
                        f[from + win[q] as usize] += config.learning_rate * powers[q - p - 1];
                    }
                }
            }
        }
    }
    Mat32::from_vec(n, f.into_iter().map(|x| x as f32).collect()).expect("n × n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The formula exactly as written, over every pair, every step.
    fn naive(streams: &[Vec<i32>], n: usize, c: &Config) -> Vec<f64> {
        let mut w = vec![0.0f64; n * n];
        for stream in streams {
            let mut a = vec![0.0f64; n];
            for range in windows(stream.len(), c.window_size, c.slide) {
                for x in a.iter_mut() {
                    *x *= 1.0 - c.decay;
                    if *x < c.activation_epsilon {
                        *x = 0.0;
                    }
                }
                for &id in &stream[range.clone()] {
                    if id >= 0 {
                        a[id as usize] = 1.0;
                    }
                }
                for _ in 0..if c.spread_while_reading { c.cycles } else { 0 } {
                    let net: Vec<f64> =
                        (0..n).map(|j| (0..n).filter(|&i| i != j).map(|i| a[i] * w[i * n + j]).sum()).collect();
                    for j in 0..n {
                        if net[j] == 0.0 || (c.clamping && stream[range.clone()].contains(&(j as i32))) {
                            continue;
                        }
                        let x = a[j] + net[j];
                        if x > c.activation_threshold {
                            let v = c.transfer.apply(x as f32) as f64;
                            if v >= c.activation_epsilon {
                                a[j] = v;
                            }
                        }
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        let cij = a[i] * a[j];
                        w[i * n + j] = w[i * n + j] * (1.0 - c.weight_decay * (1.0 - cij)) + c.learning_rate * cij;
                    }
                }
            }
        }
        w
    }

    /// Smooth windows as written: at every word, each neuron's activation is
    /// `φ(steps since it was last read)`, then Hebb's rule over every pair.
    fn naive_faded(streams: &[Vec<i32>], n: usize, c: &Config) -> Vec<f64> {
        let mut w = vec![0.0f64; n * n];
        let lr = c.learning_rate * shape_gain(c.window_shape, c.window_size);
        for (s, stream) in streams.iter().enumerate() {
            let mut last: Vec<Option<(usize, usize)>> = vec![None; n];
            for (t, &id) in stream.iter().enumerate() {
                if id >= 0 {
                    last[id as usize] = Some((t, jitter_length(c.window_size, s, t)));
                }
                let a: Vec<f64> = last
                    .iter()
                    .map(|r| match r {
                        Some((read, len)) => {
                            let v = c.window_shape.profile(t - read, c.window_size, *len);
                            if v >= PROFILE_FLOOR {
                                v
                            } else {
                                0.0
                            }
                        }
                        None => 0.0,
                    })
                    .collect();
                for i in 0..n {
                    for j in 0..n {
                        let cij = a[i] * a[j];
                        w[i * n + j] = w[i * n + j] * (1.0 - c.weight_decay * (1.0 - cij)) + lr * cij;
                    }
                }
            }
        }
        w
    }

    fn check(streams: Vec<Vec<i32>>, n: usize, c: &Config) {
        let fast = train_scalar_products(&streams, &[], n, c);
        let slow = if c.window_shape == WindowShape::Box { naive(&streams, n, c) } else { naive_faded(&streams, n, c) };
        for i in 0..n {
            for j in 0..n {
                let d = (fast[i * n + j] - slow[i * n + j]).abs();
                assert!(
                    d < 1e-6 * (1.0 + slow[i * n + j].abs()),
                    "W[{i}][{j}] fast {} naive {}",
                    fast[i * n + j],
                    slow[i * n + j]
                );
            }
        }
    }

    fn streams(n: i32) -> impl Strategy<Value = Vec<Vec<i32>>> {
        prop::collection::vec(prop::collection::vec(-1..n, 0..60), 1..4)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn fast_equals_naive(s in streams(9), window in 1usize..9, slide in 1usize..3) {
            let c = Config { window_size: window, slide, window_shape: WindowShape::Box, ..Config::default() };
            check(s, 9, &c);
        }

        #[test]
        fn smooth_windows_equal_naive(s in streams(9), window in 1usize..9, shape in 0usize..4) {
            let window_shape = [WindowShape::Temporal, WindowShape::Gaussian, WindowShape::Tent, WindowShape::Jittered][shape];
            let c = Config { window_size: window, window_shape, ..Config::default() };
            check(s, 9, &c);
        }

        #[test]
        fn fast_equals_naive_spreading_while_reading(s in streams(9), cycles in 1usize..4, clamp: bool) {
            // CATPAC's reading rule, with rates high enough for links to carry activation.
            let c = Config {
                spread_while_reading: true,
                cycles,
                clamping: clamp,
                learning_rate: 0.3,
                ..crate::preset::Preset::CatpacClassic.apply(&Config::default())
            };
            check(s, 9, &c);
        }

        #[test]
        fn fast_equals_naive_strong_rates(s in streams(6)) {
            // Large rates exercise clipping and the renormalisation of the scale.
            let c = Config { learning_rate: 0.6, weight_decay: 0.5, decay: 0.05, window_shape: WindowShape::Box, ..Config::default() };
            check(s.clone(), 6, &c);
            let c = Config { learning_rate: 0.6, weight_decay: 0.5, ..Config::default() };
            check(s, 6, &c);
        }
    }

    #[test]
    fn spreading_while_reading_wires_second_order_links() {
        // A–B learned first; then A is read next to C. Only spreading lights B
        // up through A, so only spreading links B with C (the manual's "second
        // and third order relationships").
        let streams = vec![[0, 1].repeat(50), vec![0, 2]];
        let classic = crate::preset::Preset::CatpacClassic.apply(&Config { window_size: 2, ..Config::default() });
        let off =
            train_associations(&streams, 3, &Config { spread_while_reading: false, window_size: 2, ..classic.clone() });
        let on = train_associations(&streams, 3, &Config { window_size: 2, ..classic });
        assert_eq!(off.get(1, 2), 0.0);
        assert!(on.get(1, 2) > 0.0, "B–C {}", on.get(1, 2));
    }

    #[test]
    fn smooth_windows_fade_with_distance() {
        // Word 0 is followed by 1 at gap 1 and by 2 at gap 6; the fade is
        // gradual, unlike the box, which weighs gaps 1 and 6 almost alike.
        let stream = vec![[0, 1, -1, -1, -1, -1, 2].to_vec(); 1];
        let w = train_associations(&stream, 3, &Config::default());
        assert!(w.get(0, 1) > 2.0 * w.get(0, 2) && w.get(0, 2) > 0.0, "{} {}", w.get(0, 1), w.get(0, 2));
        assert!(jitter_length(7, 0, 0) >= 5 && jitter_length(7, 0, 0) <= 9);
        assert_eq!(shape_gain(WindowShape::Box, 7), 1.0);
        let g = shape_gain(WindowShape::Temporal, 7);
        assert!(g > 2.0 && g < 4.0, "temporal gain {g}");
        let lens: std::collections::BTreeSet<usize> = (0..200).map(|p| jitter_length(7, 3, p)).collect();
        assert_eq!(lens.into_iter().collect::<Vec<_>>(), vec![5, 6, 7, 8, 9]);
    }

    #[test]
    fn each_concept_wires_with_itself_and_nothing_is_clipped() {
        // Pony's hebb since 1993: i = j is included, so the diagonal is each
        // concept's squared vector length, and frequent words grow long.
        let streams = vec![[0, 1, 0, 1, 2].repeat(400)];
        let c = Config { window_shape: WindowShape::Box, window_size: 2, ..Config::default() };
        let w = train_scalar_products(&streams, &[], 3, &c);
        assert!(w[0] > w[2 * 3 + 2] && w[2 * 3 + 2] > 0.0, "self-links measured: {:?}", w);
        assert!(w[0] > 1.0 && w[1] > 1.0, "no clip at 1: {:?}", &w[..3]);
        assert_eq!(w[1], w[3], "symmetric");
    }

    #[test]
    fn hebbian_links_are_a_gram_matrix_of_the_reading() {
        // Every step adds lr · a aᵀ, so W is positive semidefinite and the
        // triangle rule's d² = W_ii + W_jj − 2 W_ij is a sum of squares.
        let streams = vec![vec![0, 3, 1, 4, 2, 0, 5, 1, 3, 2, 5, 4, 0, 1, 2, 3, 4, 5]; 3];
        for shape in WindowShape::ALL {
            let c = Config { window_shape: shape, sentence_boundary_weight: 0.25, ..Config::default() };
            let sent: Vec<Vec<u32>> = streams.iter().map(|s| (0..s.len() as u32).map(|t| t / 5).collect()).collect();
            let w = train_scalar_products(&streams, &sent, 6, &c);
            let (vals, _) = crate::accel::current().symmetric_eigen(&w, 6).unwrap();
            let top = vals.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(vals.iter().all(|&x| x > -1e-12 * top), "{shape:?}: {vals:?}");
        }
    }

    #[test]
    fn sentence_boundaries_weaken_co_firing() {
        let streams = vec![vec![0, 1, 2, 3]];
        let sent = vec![vec![0, 0, 1, 1]];
        let plain = train_scalar_products(&streams, &sent, 4, &Config::default());
        let c = Config { sentence_boundary_weight: 0.25, ..Config::default() };
        let huey = train_scalar_products(&streams, &sent, 4, &c);
        assert!((huey[1] - plain[1]).abs() < 1e-15, "same sentence: unchanged");
        assert!((huey[2] - 0.25 * plain[2]).abs() < 1e-12 * plain[2], "across the boundary: × 0.25");
    }

    #[test]
    fn windows_cover_short_streams() {
        assert_eq!(windows(3, 7, 1), vec![0..3]);
        assert_eq!(windows(0, 7, 1), vec![0..0]);
        assert_eq!(windows(9, 7, 2), vec![0..7, 2..9]);
    }

    #[test]
    fn order_links_follow_reading_direction() {
        let c = Config::default();
        let f = train_order(&[&[0, 1, -1, 2]], 3, &c);
        assert!(f.get(0, 1) > f.get(1, 0));
        assert_eq!(f.get(1, 0), 0.0);
        assert!(f.zero_diagonal());
        assert!((f.get(0, 2) as f64 - c.learning_rate * 0.25).abs() < 1e-9);
    }
}
