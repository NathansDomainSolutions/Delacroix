//! The phase channel: word order as Hebbian phase (Oscar's idea).
//!
//! Inside each sentence every word gets its slot number: a virtual START at
//! slot 0, the first word at 1, the second at 2, and so on, with the
//! sentence end (`END`) in the slot after the last word. Two words that fire
//! in the same sentence, `A` at slot `p` and `B` at slot `q > p` with
//! `q − p ≤ reach`, wire together with a *phase*: the link `A → B` adds, for
//! every color `m`,
//!
//! ```text
//! Z_m[A][B] += e^(i·θ_m(q − p)),        θ_m(g) = π·m·g / reach
//! ```
//!
//! so the link remembers how far apart the two words were, not just that
//! they met. Filling slot `k + 1` (the next slot is the slot count plus one),
//! every word already said, at slot `p`, votes for each word it is linked
//! to, its link turned back by the gap that word would now have:
//!
//! ```text
//! score(B) = Σ_p Σ_m Re( Z_m[A_p][B] · e^(−i·θ_m(k + 1 − p)) )
//! ```
//!
//! Links learned at exactly that gap add up in phase (resonance); the rest
//! cancel. Votes that agree also bind: every pair of words backing the same
//! word adds the product of their votes (`Σ_{k<l} v_k·v_l`), so a phrase
//! outweighs one loud word; nothing is divided. With `colors = reach` the colors tell every gap apart (the sum
//! over colors is `reach` for the right gap, at most 1 for a wrong one);
//! fewer colors blur neighbouring gaps.
//!
//! Learning is Hebbian (co-firing adds to a link; nothing is fitted or
//! back-propagated), and no score is divided by anything. The phase is its
//! own type: it is never stored in, or combined with, the geometric
//! imaginary axes of the Galileo space (CLAUDE.md §5).

use crate::grammar::Token;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Phase-coded word-order links between tokens, stored sparsely: for each
/// source token, its targets with one complex value per color.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Phase {
    /// Farthest gap (in slots) a link spans.
    pub reach: u32,
    /// Phase frequencies per link.
    pub colors: u32,
    /// `start[a]..start[a + 1]`: the links of source token `a`.
    pub start: Vec<u32>,
    /// Target token of each link.
    pub target: Vec<u32>,
    /// Per link, `colors` pairs `(re, im)`.
    pub z: Vec<f32>,
}

impl Phase {
    /// The angle of gap `g` for color `m`.
    fn theta(&self, m: u32, g: u32) -> f64 {
        std::f64::consts::PI * m as f64 * g as f64 / self.reach.max(1) as f64
    }

    /// Learn from token chains (sentences separated by `end`). `tokens` is
    /// the number of tokens; `skip` (words outside the vocabulary) is never
    /// wired. Slot 0 of every sentence is START, written as `end`.
    pub fn learn(chains: &[Vec<Token>], tokens: usize, end: Token, skip: Token, reach: u32, colors: u32) -> Phase {
        let mut p = Phase { reach: reach.max(1), colors: colors.max(1), ..Phase::default() };
        let c = p.colors as usize;
        // Rotation of every gap 1..=reach, per color.
        let turn: Vec<Vec<(f32, f32)>> = (0..=p.reach)
            .map(|g| (0..p.colors).map(|m| (p.theta(m, g).cos() as f32, p.theta(m, g).sin() as f32)).collect())
            .collect();
        let mut index: FxHashMap<u64, usize> = FxHashMap::default();
        let mut sums: Vec<f32> = Vec::new();
        let mut sentence: Vec<Token> = Vec::new();
        let mut wire = |s: &[Token]| {
            for q in 1..s.len() {
                if s[q] == skip {
                    continue;
                }
                for at in q.saturating_sub(p.reach as usize)..q {
                    if s[at] == skip {
                        continue;
                    }
                    let key = (s[at] as u64) << 32 | s[q] as u64;
                    let k = *index.entry(key).or_insert_with(|| {
                        sums.extend(std::iter::repeat(0.0).take(2 * c));
                        sums.len() / (2 * c) - 1
                    });
                    for (m, &(cos, sin)) in turn[q - at].iter().enumerate() {
                        sums[k * 2 * c + 2 * m] += cos;
                        sums[k * 2 * c + 2 * m + 1] += sin;
                    }
                }
            }
        };
        for chain in chains {
            sentence.clear();
            sentence.push(end);
            for &t in chain {
                sentence.push(t);
                if t == end {
                    wire(&sentence);
                    sentence.clear();
                    sentence.push(end);
                }
            }
            if sentence.len() > 1 {
                sentence.push(end);
                wire(&sentence);
            }
        }
        let mut keys: Vec<(u64, usize)> = index.into_iter().collect();
        keys.sort_unstable();
        p.start = vec![0; tokens + 1];
        for &(key, _) in &keys {
            p.start[(key >> 32) as usize + 1] += 1;
        }
        for a in 0..tokens {
            p.start[a + 1] += p.start[a];
        }
        p.target = keys.iter().map(|&(key, _)| key as u32).collect();
        p.z = keys.iter().flat_map(|&(_, k)| sums[k * 2 * c..(k + 1) * 2 * c].iter().copied()).collect();
        p
    }

    /// Is nothing learned?
    pub fn is_empty(&self) -> bool {
        self.target.is_empty()
    }

    /// Bytes the links take in memory.
    pub fn bytes(&self) -> usize {
        4 * (self.start.len() + self.target.len() + self.z.len())
    }

    /// The score of every token (`out`, one entry per token) to fill the
    /// next slot after `history`; the current sentence starts after the last
    /// `end` in it. A word `g` slots back votes `v` with weight
    /// `fade^(g − 1)` (a fixed constant per gap: nearer words count more),
    /// and votes that agree bind: the score is `Σ v_k + Σ_{k<l} v_k·v_l`.
    pub fn scores(&self, history: &[Token], end: Token, fade: f64, out: &mut [f64]) {
        out.iter_mut().for_each(|x| *x = 0.0);
        if self.is_empty() {
            return;
        }
        let from = history.iter().rposition(|&t| t == end).map_or(0, |i| i + 1);
        // The sentence so far with START in slot 0; the next slot is its length.
        let mut sentence = vec![end];
        sentence.extend_from_slice(&history[from..]);
        let next = sentence.len();
        let c = self.colors as usize;
        let (mut sum, mut sq) = (vec![0.0f64; out.len()], vec![0.0f64; out.len()]);
        for at in next.saturating_sub(self.reach as usize)..next {
            let a = sentence[at] as usize;
            if a + 1 >= self.start.len() {
                continue;
            }
            let gap = (next - at) as u32;
            let weight = fade.powi(gap as i32 - 1);
            let back: Vec<(f64, f64)> = (0..self.colors).map(|m| (self.theta(m, gap).cos(), self.theta(m, gap).sin())).collect();
            for k in self.start[a] as usize..self.start[a + 1] as usize {
                let z = &self.z[k * 2 * c..(k + 1) * 2 * c];
                // Re(z · e^(−iθ)) = re·cos θ + im·sin θ.
                let vote: f64 = back.iter().enumerate().map(|(m, &(cos, sin))| z[2 * m] as f64 * cos + z[2 * m + 1] as f64 * sin).sum();
                let t = self.target[k] as usize;
                if t < out.len() {
                    let v = weight * vote;
                    sum[t] += v;
                    sq[t] += v * v;
                }
            }
        }
        // Each vote, plus every pair of votes that agree: Σ v_k + Σ_{k<l} v_k v_l,
        // where Σ_{k<l} v_k v_l = ((Σ v)² − Σ v²) / 2. A word voting alone
        // adds nothing to the second term; two words backing the same word at
        // the right gaps multiply. Nothing is divided by anything.
        for t in 0..out.len() {
            out[t] = sum[t] + (sum[t] * sum[t] - sq[t]) / 2.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: Token = 9;
    const SKIP: Token = 10;

    fn best(p: &Phase, history: &[Token]) -> Token {
        let mut s = vec![0.0; 11];
        p.scores(history, END, 1.0, &mut s);
        (0..11).fold(0, |b, t| if s[t] > s[b] { t } else { b }) as Token
    }

    #[test]
    fn the_slot_after_the_last_says_the_next_word() {
        // "the pig was very fat" and "the cow was not fat": after "the pig
        // was very", slot 5 is "fat"; after "the", slot 2 is pig or cow.
        let (the, pig, was, very, fat, cow, not) = (0, 1, 2, 3, 4, 5, 6);
        let chains = vec![vec![the, pig, was, very, fat, END, the, cow, was, not, fat, END]];
        let p = Phase::learn(&chains, 11, END, SKIP, 8, 8);
        assert_eq!(best(&p, &[END, the, pig, was, very]), fat);
        assert_eq!(best(&p, &[END, the, pig, was]), very, "pig was → very, not not");
        assert_eq!(best(&p, &[END, the, cow, was]), not, "cow was → not");
        assert_eq!(best(&p, &[END, the, pig, was, very, fat]), END);
        assert_eq!(best(&p, &[END]), the, "START → the");
    }

    #[test]
    fn a_learned_gap_resonates_and_other_gaps_cancel() {
        // a is followed by b three slots later, always.
        let chains = vec![vec![0, 1, 2, 3, END]; 20];
        let p = Phase::learn(&chains, 11, END, SKIP, 8, 8);
        let mut s = vec![0.0; 11];
        // a at slot 1; after two more words the next slot is 4: gap 3, as learned.
        p.scores(&[END, 0, 1, 2], END, 1.0, &mut s);
        let right = s[3];
        p.scores(&[END, 0, 1], END, 1.0, &mut s);
        assert!(right > 4.0 * s[3].abs(), "gap 3 {right} vs gap 2 {}", s[3]);
    }

    #[test]
    fn words_outside_the_vocabulary_are_never_wired() {
        let p = Phase::learn(&[vec![0, SKIP, 1, END]], 11, END, SKIP, 8, 8);
        assert!(!p.target.contains(&SKIP));
        assert!(p.start[SKIP as usize] == p.start[SKIP as usize + 1]);
        assert_eq!(p.z.len(), p.target.len() * 16);
    }
}
