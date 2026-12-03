//! Fire together, wire together.
//!
//! Every pair of *different* words read within `link_radius` (R) words of
//! each other strengthens its symmetric link by a sharp local kernel, the
//! tent:
//!
//! ```text
//! W_ij += learning_rate · max(0, 1 − |t_i − t_j| / R)
//! ```
//!
//! Neighbours get the strongest update, words two apart less, and past `R`
//! nothing at all: no tail bleeds across clauses (unlike an exponential
//! fade) and no word at the edge counts as much as a neighbour (unlike
//! CATPAC's flat box). Positions of words cut by the vocabulary cap still
//! count as distance.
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

/// Learn the symmetric links `W` (zero diagonal) from training streams, in
/// full precision, row-major. Streams hold neuron ids; `-1` marks a word cut
/// by the vocabulary cap.
pub fn train_links(streams: &[Vec<i32>], n: usize, config: &Config) -> Vec<f64> {
    let r = config.link_radius.max(1);
    let kernel: Vec<f64> = (0..r).map(|g| config.learning_rate * (1.0 - g as f64 / r as f64)).collect();
    // Upper triangle only; mirrored at the end.
    let mut w = vec![0.0f64; n * n];
    for stream in streams {
        for (t, &i) in stream.iter().enumerate() {
            if i < 0 {
                continue;
            }
            for (g, &k) in kernel.iter().enumerate().skip(1) {
                match stream.get(t + g) {
                    Some(&j) if j >= 0 && j != i => {
                        let (lo, hi) = (i.min(j) as usize, i.max(j) as usize);
                        w[lo * n + hi] += k;
                    }
                    Some(_) => {}
                    None => break,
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

    /// The rule exactly as written, over every pair of positions.
    fn naive(streams: &[Vec<i32>], n: usize, c: &Config) -> Vec<f64> {
        let mut w = vec![0.0f64; n * n];
        let r = c.link_radius as f64;
        for s in streams {
            for a in 0..s.len() {
                for b in 0..s.len() {
                    let k = (1.0 - (a as f64 - b as f64).abs() / r).max(0.0);
                    if s[a] >= 0 && s[b] >= 0 && s[a] != s[b] && a < b {
                        w[s[a] as usize * n + s[b] as usize] += c.learning_rate * k;
                        w[s[b] as usize * n + s[a] as usize] += c.learning_rate * k;
                    }
                }
            }
        }
        w
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn fast_equals_naive(s in prop::collection::vec(prop::collection::vec(-1i32..9, 0..60), 1..4), radius in 1usize..9) {
            let c = Config { link_radius: radius, ..Config::default() };
            let fast = train_links(&s, 9, &c);
            let slow = naive(&s, 9, &c);
            for k in 0..81 {
                prop_assert!((fast[k] - slow[k]).abs() < 1e-9 * (1.0 + slow[k].abs()), "{k}: {} {}", fast[k], slow[k]);
            }
        }
    }

    #[test]
    fn the_tent_kernel_has_finite_support() {
        // Radius 4: gap 1 gets 3/4, gap 3 gets 1/4, gap 4 and beyond nothing.
        let c = Config { link_radius: 4, learning_rate: 1.0, ..Config::default() };
        let w = train_associations(&[vec![0, 1, -1, 2, 3, -1, -1, 4]], 5, &c);
        assert!(w.zero_diagonal() && w.is_symmetric());
        assert_eq!((w.get(0, 1), w.get(0, 2), w.get(0, 3), w.get(0, 4)), (0.75, 0.25, 0.0, 0.0));
        assert_eq!(w.get(2, 3), 0.75);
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
