//! Fire together, wire together.
//!
//! CATPAC's reading window slides through each document one word at a time.
//! At each step every neuron keeps `1 − decay` of its activation (an
//! activation below [`EPSILON`] becomes exactly zero), then the words inside
//! the window fire (activation 1). Each pair of *different* neurons that is
//! active strengthens its symmetric link by Hebb's rule:
//!
//! ```text
//! W_ij ← W_ij + learning_rate · a_i · a_j        (i ≠ j)
//! ```
//!
//! There are no self-links: a neuron is never wired to itself, so the
//! diagonal of `W` is zero. The map computes each concept's diagonal from
//! the links afterwards (Huey's rule, [`crate::space`]), which is what lets
//! the space be non-Euclidean. Nothing taken from the data rescales the links.
//!
//! Word order is learned separately, like spike-timing-dependent plasticity: a
//! word that fires *before* another strengthens the forward link `F`.

use crate::config::Config;
use crate::mat::Mat32;
use std::ops::Range;

/// The window positions of a stream of length `len`: starts `0, 1, ...`
/// while `start + window ≤ len`, and always at least one window.
pub fn windows(len: usize, window: usize) -> Vec<Range<usize>> {
    if len < window {
        return std::iter::once(0..len).collect();
    }
    (0..=len - window).map(|s| s..s + window).collect()
}

/// Activations below this are exactly zero.
pub const EPSILON: f64 = 1e-12;

/// Learn the symmetric links `W` (zero diagonal) from training streams, in
/// full precision, row-major. Streams hold neuron ids; `-1` marks a word cut
/// by the vocabulary cap.
pub fn train_links(streams: &[Vec<i32>], n: usize, config: &Config) -> Vec<f64> {
    let (keep, rate) = (1.0 - config.decay, config.learning_rate);
    // Upper triangle only; mirrored at the end.
    let mut w = vec![0.0f64; n * n];
    let mut a = vec![0.0f64; n];
    let mut active: Vec<u32> = Vec::new();
    for stream in streams {
        for &i in &active {
            a[i as usize] = 0.0;
        }
        active.clear();
        for range in windows(stream.len(), config.window_size) {
            active.retain(|&i| {
                let x = &mut a[i as usize];
                *x *= keep;
                if *x < EPSILON {
                    *x = 0.0;
                }
                *x > 0.0
            });
            for &id in &stream[range] {
                if id >= 0 {
                    if a[id as usize] == 0.0 {
                        active.push(id as u32);
                    }
                    a[id as usize] = 1.0;
                }
            }
            for (x, &i) in active.iter().enumerate() {
                let ai = a[i as usize];
                for &j in &active[x + 1..] {
                    let (lo, hi) = (i.min(j) as usize, i.max(j) as usize);
                    w[lo * n + hi] += rate * ai * a[j as usize];
                }
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            w[j * n + i] = w[i * n + j];
        }
    }
    w
}

/// [`train_links`] as an `f32` matrix.
pub fn train_associations(streams: &[Vec<i32>], n: usize, config: &Config) -> Mat32 {
    let w = train_links(streams, n, config);
    Mat32::from_vec(n, w.into_iter().map(|x| x as f32).collect()).expect("n × n")
}

/// Learn the forward links `F` (word order) from the streams: in every
/// window, for positions `p < q`,
/// `F[id_p][id_q] += learning_rate · order_decay^(q − p − 1)`.
pub fn train_order(streams: &[&[i32]], n: usize, config: &Config) -> Mat32 {
    let mut f = vec![0.0f64; n * n];
    let powers: Vec<f64> = (0..config.window_size).map(|k| config.order_decay.powi(k as i32)).collect();
    for stream in streams {
        for range in windows(stream.len(), config.window_size) {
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

    /// The rule exactly as written, over every pair, every step.
    fn naive(streams: &[Vec<i32>], n: usize, c: &Config) -> Vec<f64> {
        let mut w = vec![0.0f64; n * n];
        for stream in streams {
            let mut a = vec![0.0f64; n];
            for range in windows(stream.len(), c.window_size) {
                for x in a.iter_mut() {
                    *x *= 1.0 - c.decay;
                    if *x < EPSILON {
                        *x = 0.0;
                    }
                }
                for &id in &stream[range] {
                    if id >= 0 {
                        a[id as usize] = 1.0;
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        if i != j {
                            w[i * n + j] += c.learning_rate * a[i] * a[j];
                        }
                    }
                }
            }
        }
        w
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn fast_equals_naive(s in prop::collection::vec(prop::collection::vec(-1i32..9, 0..60), 1..4), window in 1usize..9) {
            let c = Config { window_size: window, ..Config::default() };
            let fast = train_links(&s, 9, &c);
            let slow = naive(&s, 9, &c);
            for k in 0..81 {
                prop_assert!((fast[k] - slow[k]).abs() < 1e-9 * (1.0 + slow[k].abs()), "{k}: {} {}", fast[k], slow[k]);
            }
        }
    }

    #[test]
    fn no_self_links_and_links_weaken_with_distance() {
        // Word 0 is followed by 1 at gap 1 and by 2 at gap 8 (outside the window).
        let w = train_associations(&[vec![0, 1, -1, -1, -1, -1, -1, -1, 2]], 3, &Config::default());
        assert!(w.zero_diagonal());
        assert!(w.is_symmetric());
        assert!(w.get(0, 1) > w.get(0, 2) && w.get(0, 2) > 0.0, "{} {}", w.get(0, 1), w.get(0, 2));
    }

    #[test]
    fn windows_cover_short_streams() {
        assert_eq!(windows(3, 7), vec![0..3]);
        assert_eq!(windows(0, 7), vec![0..0]);
        assert_eq!(windows(9, 7), vec![0..7, 1..8, 2..9]);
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
