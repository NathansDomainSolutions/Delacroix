//! Turning text into words and sentences.
//!
//! A word is a run of letters with optional internal apostrophes
//! (`[^\W\d_]+(?:'[^\W\d_]+)*`, Unicode-aware). Who is speaking decides what
//! becomes the concept [`SELF`] (Woelfel's self point, pp. 123–138): the
//! author's "I", a significant other's "you", or both when the user reports
//! what someone said ("Mom says I am brave"). Excluded words are dropped,
//! unless they are on the include list.

use crate::config::Config;
use regex::Regex;
use rustc_hash::FxHashSet;
use std::sync::OnceLock;

/// The concept that stands for the author ("I", "me", "my", ...).
pub const SELF: &str = "SELF";

/// The compiled word pattern, shared by every tokenizer.
pub fn word_regex() -> &'static Regex {
    static WORD: OnceLock<Regex> = OnceLock::new();
    WORD.get_or_init(|| Regex::new(r"[^\W\d_]+(?:'[^\W\d_]+)*").expect("valid word regex"))
}

/// Lowercase text and normalize the typographic apostrophe.
pub fn normalize(text: &str) -> String {
    text.to_lowercase().replace('\u{2019}', "'")
}

/// Who is speaking, which decides which words mean the user (`SELF`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Voice {
    /// Ordinary text: nobody is the user.
    #[default]
    Text,
    /// The user's own writing: first-person words are `SELF`.
    Author,
    /// A significant other speaking to the user: second-person words are `SELF`.
    Other,
    /// The user reporting what someone said: both are `SELF`.
    Reported,
}

impl Voice {
    /// The voice of the author flag used throughout the older API.
    pub fn from_author(author: bool) -> Voice {
        if author {
            Voice::Author
        } else {
            Voice::Text
        }
    }

    fn first_person_is_self(self) -> bool {
        matches!(self, Voice::Author | Voice::Reported)
    }

    fn second_person_is_self(self) -> bool {
        matches!(self, Voice::Other | Voice::Reported)
    }
}

/// Splits text into concept tokens according to a [`Config`].
#[derive(Clone, Debug)]
pub struct Tokenizer {
    stop: FxHashSet<String>,
    first_person: FxHashSet<String>,
    second_person: FxHashSet<String>,
    include: FxHashSet<String>,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer::new(&Config::default())
    }
}

impl Tokenizer {
    /// Build a tokenizer from the stopword, first-person and include lists.
    pub fn new(config: &Config) -> Self {
        let set = |words: &[String]| words.iter().map(|w| normalize(w)).collect();
        // Without SELF, no word is a person word; they fall back to ordinary words.
        let person = |words: &[String]| if config.use_self { set(words) } else { FxHashSet::default() };
        Tokenizer {
            stop: set(&config.stopwords),
            first_person: person(&config.first_person),
            second_person: person(&config.second_person),
            include: set(&config.include_words),
        }
    }

    /// Is this (lowercase) word excluded from the concepts?
    pub fn is_stopword(&self, word: &str) -> bool {
        self.stop.contains(word) && !self.include.contains(word)
    }

    /// Is this (lowercase) word a first-person word?
    pub fn is_first_person(&self, word: &str) -> bool {
        self.first_person.contains(word)
    }

    /// Is this (lowercase) word a first- or second-person word ("i", "you")?
    pub fn is_person_word(&self, word: &str) -> bool {
        self.first_person.contains(word) || self.second_person.contains(word)
    }

    /// Words on the include list, in sorted order.
    pub fn included(&self) -> Vec<String> {
        let mut v: Vec<String> = self.include.iter().cloned().collect();
        v.sort();
        v
    }

    /// Map one lowercase word to its concept, or `None` if it is dropped.
    pub fn concept(&self, word: &str, author: bool) -> Option<String> {
        self.concept_in(word, Voice::from_author(author))
    }

    /// Map one lowercase word to its concept in a given voice.
    pub fn concept_in(&self, word: &str, voice: Voice) -> Option<String> {
        if (voice.first_person_is_self() && self.is_first_person(word))
            || (voice.second_person_is_self() && self.second_person.contains(word))
        {
            Some(SELF.to_string())
        } else if self.is_stopword(word) {
            None
        } else {
            Some(word.to_string())
        }
    }

    /// Tokenize: lowercase, find words, map first-person words to `SELF` when
    /// `author`, drop stopwords.
    pub fn tokenize(&self, text: &str, author: bool) -> Vec<String> {
        self.tokenize_in(text, Voice::from_author(author))
    }

    /// Tokenize in a given voice.
    pub fn tokenize_in(&self, text: &str, voice: Voice) -> Vec<String> {
        let lower = normalize(text);
        word_regex().find_iter(&lower).filter_map(|m| self.concept_in(m.as_str(), voice)).collect()
    }
}

/// Tokenize with the default configuration.
pub fn tokenize(text: &str, author: bool) -> Vec<String> {
    Tokenizer::default().tokenize(text, author)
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
    fn voices_decide_who_is_self() {
        let t = Tokenizer::default();
        assert_eq!(t.tokenize_in("I think you are brave", Voice::Author), vec![SELF, "think", "brave"]);
        assert_eq!(t.tokenize_in("I think you are brave", Voice::Other), vec!["think", SELF, "brave"]);
        assert_eq!(t.tokenize_in("I think you are brave", Voice::Reported), vec![SELF, "think", SELF, "brave"]);
        assert_eq!(t.tokenize_in("I think you are brave", Voice::Text), vec!["think", "brave"]);
    }

    #[test]
    fn include_overrides_stopword() {
        let t = Tokenizer::new(&Config { include_words: vec!["the".into()], ..Config::default() });
        assert_eq!(t.tokenize("the cat", false), vec!["the", "cat"]);
    }
}
