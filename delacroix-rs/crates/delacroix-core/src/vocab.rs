//! The vocabulary: one neuron per word, interned as `u32` ids.
//!
//! Words are ordered by frequency (descending), ties alphabetically, and capped
//! at `max_neurons`. `SELF` and included words are pinned: they are never capped
//! away (`SELF` replaces the last kept word if needed).

use crate::text::SELF;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Interned words with their training-corpus frequencies.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vocab {
    words: Vec<String>,
    counts: Vec<u64>,
    #[serde(skip)]
    index: FxHashMap<String, u32>,
}

impl Vocab {
    /// Build from tokenized documents in one counting pass.
    ///
    /// `pinned` words (e.g. `SELF`, the include list) are kept whenever they
    /// occur, even if the cap would otherwise drop them.
    pub fn build<S: AsRef<str>>(docs: &[Vec<S>], max_neurons: usize, pinned: &[String]) -> Vocab {
        let mut freq: FxHashMap<&str, u64> = FxHashMap::default();
        for doc in docs {
            for w in doc {
                *freq.entry(w.as_ref()).or_insert(0) += 1;
            }
        }
        let mut ranked: Vec<(&str, u64)> = freq.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let is_pinned = |w: &str| w == SELF || pinned.iter().any(|p| p == w);
        let n_pinned = ranked.iter().filter(|(w, _)| is_pinned(w)).count();
        let free_slots = max_neurons.saturating_sub(n_pinned);
        let mut kept_free = 0;
        let mut words = Vec::new();
        let mut counts = Vec::new();
        for (w, c) in ranked {
            if is_pinned(w) {
                words.push(w.to_string());
                counts.push(c);
            } else if kept_free < free_slots {
                kept_free += 1;
                words.push(w.to_string());
                counts.push(c);
            }
        }
        Vocab::from_parts(words, counts)
    }

    /// Rebuild from stored words and counts (used when loading state).
    pub fn from_parts(words: Vec<String>, counts: Vec<u64>) -> Vocab {
        let index = words.iter().enumerate().map(|(i, w)| (w.clone(), i as u32)).collect();
        Vocab { words, counts, index }
    }

    /// Restore the lookup table after deserialization.
    pub fn reindex(&mut self) {
        self.index = self.words.iter().enumerate().map(|(i, w)| (w.clone(), i as u32)).collect();
    }

    /// Number of neurons.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// No words at all?
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The word of a neuron.
    pub fn word(&self, id: u32) -> &str {
        &self.words[id as usize]
    }

    /// All words, in id order.
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// How often each word occurred in the training corpus.
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// The id of a word, if it is in the vocabulary.
    pub fn id(&self, word: &str) -> Option<u32> {
        self.index.get(word).copied()
    }

    /// The id of `SELF`, if the author's writing produced it.
    pub fn self_id(&self) -> Option<u32> {
        self.id(SELF)
    }

    /// Ids of the known tokens; unknown tokens are dropped.
    pub fn encode<S: AsRef<str>>(&self, tokens: &[S]) -> Vec<u32> {
        tokens.iter().filter_map(|t| self.id(t.as_ref())).collect()
    }

    /// A training stream: unknown (capped) words become `-1` so that window
    /// positions are preserved.
    pub fn stream<S: AsRef<str>>(&self, tokens: &[S]) -> Vec<i32> {
        tokens.iter().map(|t| self.id(t.as_ref()).map_or(-1, |i| i as i32)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_replaces_last_kept_word() {
        let docs = vec![vec!["a", "a", "a", "b", "b", "c", SELF]];
        let v = Vocab::build(&docs, 2, &[]);
        assert_eq!(v.words(), &["a".to_string(), SELF.to_string()]);
    }

    #[test]
    fn ties_are_alphabetical() {
        let docs = vec![vec!["pear", "apple", "fig"]];
        let v = Vocab::build(&docs, 10, &[]);
        assert_eq!(v.words(), &["apple", "fig", "pear"]);
    }
}
