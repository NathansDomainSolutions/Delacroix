//! Turning text into words and sentences.
//!
//! A word is a run of letters with optional internal apostrophes
//! (`[^\W\d_]+(?:'[^\W\d_]+)*`, Unicode-aware). Excluded words are dropped,
//! unless they are on the include list.

use crate::config::Config;
use regex::Regex;
use rustc_hash::FxHashSet;
use std::sync::OnceLock;

/// The compiled word pattern, shared by every tokenizer.
pub fn word_regex() -> &'static Regex {
    static WORD: OnceLock<Regex> = OnceLock::new();
    WORD.get_or_init(|| Regex::new(r"[^\W\d_]+(?:'[^\W\d_]+)*").expect("valid word regex"))
}

/// Lowercase text and normalize the typographic apostrophe.
pub fn normalize(text: &str) -> String {
    text.to_lowercase().replace('\u{2019}', "'")
}

/// Splits text into concept tokens according to a [`Config`].
#[derive(Clone, Debug)]
pub struct Tokenizer {
    stop: FxHashSet<String>,
    include: FxHashSet<String>,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer::new(&Config::default())
    }
}

impl Tokenizer {
    /// Build a tokenizer from the exclude and include lists.
    pub fn new(config: &Config) -> Self {
        let set = |words: &[String]| words.iter().map(|w| normalize(w)).collect();
        Tokenizer { stop: set(&config.stopwords), include: set(&config.include_words) }
    }

    /// Is this (lowercase) word excluded from the concepts?
    pub fn is_stopword(&self, word: &str) -> bool {
        self.stop.contains(word) && !self.include.contains(word)
    }

    /// Words on the include list, in sorted order.
    pub fn included(&self) -> Vec<String> {
        let mut v: Vec<String> = self.include.iter().cloned().collect();
        v.sort();
        v
    }

    /// Map one lowercase word to its concept, or `None` if it is excluded.
    pub fn concept(&self, word: &str) -> Option<String> {
        (!self.is_stopword(word)).then(|| word.to_string())
    }

    /// Tokenize: lowercase, find words, drop excluded words.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let lower = normalize(text);
        word_regex().find_iter(&lower).filter_map(|m| self.concept(m.as_str())).collect()
    }
}

/// Tokenize with the default configuration.
pub fn tokenize(text: &str) -> Vec<String> {
    Tokenizer::default().tokenize(text)
}

/// Split text into sentences: after `.`, `!` or `?` followed by whitespace, and
/// at every line break. Pieces are trimmed and empty ones dropped.
///
/// This is the regex `(?<=[.!?])\s+` written by hand, because the `regex` crate
/// has no lookbehind.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |piece: &str| {
        let piece = piece.trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
    };
    for line in text.split(['\n', '\r']) {
        let mut start = 0;
        let mut prev = None;
        for (i, c) in line.char_indices() {
            if c.is_whitespace() && matches!(prev, Some('.' | '!' | '?')) {
                push(&line[start..i]);
                start = i;
            }
            prev = Some(c);
        }
        push(&line[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_edges() {
        assert_eq!(sentences(""), Vec::<String>::new());
        assert_eq!(sentences("a.b c"), vec!["a.b c"]);
        assert_eq!(sentences("One.  Two?\r\n\r\nThree"), vec!["One.", "Two?", "Three"]);
    }

    #[test]
    fn person_words_are_ordinary_excluded_words() {
        assert_eq!(Tokenizer::default().tokenize("I think you are brave"), vec!["think", "brave"]);
    }

    #[test]
    fn include_overrides_stopword() {
        let t = Tokenizer::new(&Config { include_words: vec!["the".into()], ..Config::default() });
        assert_eq!(t.tokenize("the cat"), vec!["the", "cat"]);
    }
}
