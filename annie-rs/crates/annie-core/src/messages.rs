//! Messages as forces [Woelfel & Fink 1980, ch. 8].
//!
//! A small rule parser (regular expressions, no NLP library) turns assertions
//! into forces on concepts: "A is B" pulls A and B together, "A is not B"
//! pushes them apart, "A remains the same" adds mass.
//!
//! A message from a significant other about the user ("you are brave") is a
//! label: it pulls the self point toward the labelled role, while the role
//! itself stays put (Lemert's labelling, Woelfel & Fink 1980, pp. 166–167).

use crate::config::Config;
use crate::dynamics::Dynamics;
use crate::mat::Mat32;
use crate::text::{normalize, Tokenizer, Voice, SELF};
use crate::vocab::Vocab;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Which pattern a message matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    /// `A is/are B`.
    Existential,
    /// `A should/must/ought to be B` (weaker, p. 147).
    Hortatory,
    /// `A is not B`, `A is different from B`: push apart.
    Negation,
    /// `A is like B and C`: A moves to the midpoint of B and C.
    Like,
    /// `A remains the same`: more mass, no motion.
    Remains,
}

/// What a message does to the concepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    /// All concepts converge on their mass-weighted centre (eq. 8.4).
    Converge,
    /// All concepts are pushed away from their centre.
    Diverge,
    /// The subjects move toward the midpoint of the objects.
    Toward,
    /// The subjects gain mass.
    Mass,
}

/// A parsed message, with concepts as words so it survives retraining.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// The sentence it came from.
    pub text: String,
    /// The pattern.
    pub kind: Kind,
    /// Concepts of the A part.
    pub subjects: Vec<String>,
    /// Concepts of the B part.
    pub objects: Vec<String>,
    /// Impulse size (or mass added).
    pub force: f64,
    /// Who said it, for messages from significant others.
    #[serde(default)]
    pub speaker: Option<String>,
}

impl Message {
    /// What the message does.
    pub fn direction(&self) -> Direction {
        match self.kind {
            Kind::Existential | Kind::Hortatory => Direction::Converge,
            Kind::Negation => Direction::Diverge,
            Kind::Like => Direction::Toward,
            Kind::Remains => Direction::Mass,
        }
    }

    /// Is this a significant other's label for the user (a message from a
    /// speaker that names `SELF`)?
    pub fn is_label(&self) -> bool {
        self.speaker.is_some()
            && self.kind != Kind::Remains
            && self.subjects.iter().chain(&self.objects).any(|c| c == SELF)
    }

    /// The labels of a label message: every concept except `SELF`.
    pub fn labels(&self) -> Vec<String> {
        self.concepts().into_iter().filter(|c| c != SELF).collect()
    }

    /// Every concept the message names.
    pub fn concepts(&self) -> Vec<String> {
        let mut all = self.subjects.clone();
        all.extend(self.objects.iter().filter(|o| !self.subjects.contains(o)).cloned());
        all
    }
}

struct Patterns {
    remains: Regex,
    hortatory: Regex,
    existential: Regex,
    items: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        remains: Regex::new(r"^(?P<a>.+?)\s+(?:remains|remain|stays|stay)\s+the\s+same$").expect("regex"),
        hortatory: Regex::new(r"^(?P<a>.+?)\s+(?:should|must|ought\s+to)\s+be\s+(?P<b>.+)$").expect("regex"),
        existential: Regex::new(r"^(?P<a>.+?)\s+(?:is|are|am)\s+(?P<b>.+)$").expect("regex"),
        items: Regex::new(r"\s*(?:,|\band\b)\s*").expect("regex"),
    })
}

const QUESTION_WORDS: [&str; 7] = ["what", "who", "why", "how", "where", "when", "which"];

/// Parse one sentence. `voice` decides which words are `SELF`. Concepts must
/// be in the vocabulary; a sentence that matches no pattern yields `None`.
pub fn parse(sentence: &str, voice: Voice, tok: &Tokenizer, vocab: &Vocab, config: &Config) -> Option<Message> {
    let trimmed = sentence.trim();
    if trimmed.ends_with('?') {
        return None;
    }
    let lower = normalize(trimmed);
    let clean = lower.trim_end_matches(['.', '!', ';', ':', ' ']).split_whitespace().collect::<Vec<_>>().join(" ");
    if QUESTION_WORDS.iter().any(|q| clean.split(' ').next() == Some(q)) {
        return None;
    }
    let concepts = |phrase: &str| -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for t in tok.tokenize_in(phrase, voice) {
            if vocab.id(&t).is_some() && !out.contains(&t) {
                out.push(t);
            }
        }
        out
    };
    let p = patterns();
    if let Some(c) = p.remains.captures(&clean) {
        let subjects = concepts(&c["a"]);
        return (!subjects.is_empty()).then(|| Message {
            text: trimmed.to_string(),
            kind: Kind::Remains,
            subjects,
            objects: Vec::new(),
            force: config.message_force,
            speaker: None,
        });
    }
    let (caps, hortatory) = match p.hortatory.captures(&clean) {
        Some(c) => (c, true),
        None => (p.existential.captures(&clean)?, false),
    };
    let subjects = concepts(&caps["a"]);
    let mut b = caps["b"].to_string();
    let mut force = config.message_force;
    let (mut negated, mut like) = (false, false);
    loop {
        let first = b.split(' ').next().unwrap_or("").to_string();
        if let Some(rest) = b.strip_prefix("not ") {
            negated = true;
            b = rest.to_string();
        } else if let Some(rest) = b.strip_prefix("different from ") {
            negated = true;
            b = rest.to_string();
        } else if let Some(rest) = b.strip_prefix("like ") {
            like = true;
            b = rest.to_string();
        } else if let (Some(f), Some(rest)) = (config.adverbs.get(&first), b.split_once(' ')) {
            force *= f;
            b = rest.1.to_string();
        } else {
            break;
        }
    }
    let mut objects: Vec<String> = Vec::new();
    for item in p.items.split(&b) {
        for c in concepts(item) {
            if !objects.contains(&c) && !subjects.contains(&c) {
                objects.push(c);
            }
        }
    }
    if subjects.is_empty() || objects.is_empty() {
        return None;
    }
    if hortatory {
        force *= config.hortatory_factor;
    }
    let kind = if negated {
        force *= config.negation_factor;
        Kind::Negation
    } else if like {
        Kind::Like
    } else if hortatory {
        Kind::Hortatory
    } else {
        Kind::Existential
    };
    Some(Message { text: trimmed.to_string(), kind, subjects, objects, force, speaker: None })
}

/// Apply a message to the dynamics. Returns the concepts it implicated.
pub fn apply(msg: &Message, vocab: &Vocab, dynamics: &mut Dynamics, w: &Mat32, config: &Config) -> Vec<u32> {
    let ids = |words: &[String]| words.iter().filter_map(|x| vocab.id(x)).collect::<Vec<u32>>();
    let (subjects, objects) = (ids(&msg.subjects), ids(&msg.objects));
    let mut all = subjects.clone();
    all.extend(objects.iter().filter(|o| !subjects.contains(o)));
    if let (true, Some(me)) = (msg.is_label(), vocab.self_id()) {
        let labels: Vec<u32> = all.iter().copied().filter(|&c| c != me).collect();
        if !labels.is_empty() {
            let target = dynamics.centre(&labels);
            let force = if msg.kind == Kind::Negation { -msg.force } else { msg.force };
            dynamics.shift(&[me], &target, force, &labels, w, config.elasticity);
        }
        return all;
    }
    match msg.direction() {
        Direction::Converge => dynamics.converge_on(&all, msg.force, w, config.elasticity),
        Direction::Diverge => dynamics.converge_on(&all, -msg.force, w, config.elasticity),
        Direction::Toward if !objects.is_empty() => {
            let mut mid = vec![0.0; dynamics.dims()];
            for &o in &objects {
                for (m, x) in mid.iter_mut().zip(dynamics.current.row(o as usize)) {
                    *m += x / objects.len() as f64;
                }
            }
            dynamics.shift(&subjects, &mid, msg.force, &objects, w, config.elasticity);
        }
        Direction::Toward => {}
        Direction::Mass => {
            for &s in &subjects {
                dynamics.mass[s as usize] += msg.force;
            }
        }
    }
    all
}
