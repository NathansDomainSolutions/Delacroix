//! Learning the user's sentences: skeletons and word order.
//!
//! A skeleton keeps the small words (stopwords, first-person words),
//! punctuation and spacing of one of the author's sentences, and turns every
//! content word into a slot `{}`. Composing fills the most frequent skeleton
//! that fits with the activated concepts, ordered by the forward links `F`.
//! This is template filling, not language generation.

use crate::mat::Mat32;
use crate::text::{word_regex, Tokenizer};
use crate::vocab::Vocab;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Prefix of every composed reply.
pub const MARKER: &str = "(composed in the text's style) ";

/// The slot placeholder.
pub const SLOT: &str = "{}";

/// A learned sentence skeleton.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skeleton {
    /// The template, e.g. `I {} the {} are like {}.`
    pub template: String,
    /// Number of slots.
    pub slots: usize,
    /// How many author sentences had this skeleton.
    pub count: usize,
}

/// The skeleton of one sentence and its number of slots.
pub fn skeleton(sentence: &str, tok: &Tokenizer) -> (String, usize) {
    let source: String = sentence.replace(['{', '}'], "").replace('\u{2019}', "'");
    let mut out = String::new();
    let mut slots = 0;
    let mut last = 0;
    for m in word_regex().find_iter(&source) {
        out.push_str(&source[last..m.start()]);
        let lower = m.as_str().to_lowercase();
        if tok.is_stopword(&lower) || tok.is_first_person(&lower) {
            out.push_str(m.as_str());
        } else {
            out.push_str(SLOT);
            slots += 1;
        }
        last = m.end();
    }
    out.push_str(&source[last..]);
    (out.trim().to_string(), slots)
}

/// Count the skeletons (1…`max_slots` slots) of the author's sentences, most
/// frequent first, ties by text.
pub fn learn<'a>(sentences: impl IntoIterator<Item = &'a str>, tok: &Tokenizer, max_slots: usize) -> Vec<Skeleton> {
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for s in sentences {
        let (template, slots) = skeleton(s, tok);
        if (1..=max_slots).contains(&slots) {
            counts.entry(template).or_insert((slots, 0)).1 += 1;
        }
    }
    let mut out: Vec<Skeleton> =
        counts.into_iter().map(|(template, (slots, count))| Skeleton { template, slots, count }).collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.template.cmp(&b.template)));
    out
}

/// Order concepts by a greedy path over the forward links: start with the
/// concept with the largest (out-sum − in-sum) within the set, then keep
/// following the strongest outgoing link. Ties keep the given order.
pub fn order_by_flow(concepts: &[u32], f: &Mat32) -> Vec<u32> {
    let link = |a: u32, b: u32| f.get(a as usize, b as usize) as f64;
    let mut left: Vec<u32> = concepts.to_vec();
    let mut path = Vec::with_capacity(left.len());
    let flow = |c: u32| concepts.iter().map(|&o| link(c, o) - link(o, c)).sum::<f64>();
    let mut best = 0;
    for k in 1..left.len() {
        if flow(left[k]) > flow(left[best]) {
            best = k;
        }
    }
    while !left.is_empty() {
        let cur = left.remove(best);
        path.push(cur);
        best = 0;
        for k in 1..left.len() {
            if link(cur, left[k]) > link(cur, left[best]) {
                best = k;
            }
        }
    }
    path
}

/// Compose a sentence from activated concepts (rank order) in the author's
/// style. `None` if no skeleton fits.
pub fn compose(ranked: &[u32], skeletons: &[Skeleton], f: &Mat32, vocab: &Vocab) -> Option<String> {
    let available: Vec<u32> = ranked.iter().copied().filter(|&c| Some(c) != vocab.self_id()).collect();
    // Prefer the most frequent skeleton with at least two slots: a book's most
    // frequent shape is a one-word sentence ("Percy."), which says nothing.
    let fits = |s: &&Skeleton| s.slots <= available.len();
    let sk = skeletons.iter().filter(fits).find(|s| s.slots >= 2).or_else(|| skeletons.iter().find(fits))?;
    let words = order_by_flow(&available[..sk.slots], f);
    let mut text = String::new();
    let mut rest = sk.template.as_str();
    for &c in &words {
        let (before, after) = rest.split_once(SLOT)?;
        text.push_str(before);
        text.push_str(vocab.word(c));
        rest = after;
    }
    text.push_str(rest);
    if sk.template.starts_with(SLOT) {
        let mut chars = text.chars();
        if let Some(first) = chars.next() {
            text = first.to_uppercase().chain(chars).collect();
        }
    }
    Some(format!("{MARKER}{text}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_keeps_small_words() {
        let t = Tokenizer::default();
        assert_eq!(skeleton("I think the stars are like lanterns.", &t), ("I {} the {} are like {}.".to_string(), 3)); // "like" is on the CATPAC exclude list
        assert_eq!(skeleton("Gardens {grow}.", &t), ("{} {}.".to_string(), 2));
    }

    #[test]
    fn flow_follows_forward_links() {
        let mut f = Mat32::zeros(3);
        f.set(2, 0, 1.0);
        f.set(0, 1, 1.0);
        assert_eq!(order_by_flow(&[0, 1, 2], &f), vec![2, 0, 1]);
    }
}
