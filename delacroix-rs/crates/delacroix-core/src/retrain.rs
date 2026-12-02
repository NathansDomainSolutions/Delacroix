//! What carries over from one training to the next [Woelfel & Fink 1980,
//! pp. 116–119]: masses, the chat messages, and the motion of every concept
//! since the last training.
//!
//! The new map is used exactly as measured: it is **not** rotated onto the
//! previous one (no Procrustes, CLAUDE.md §3), and the space does not shrink
//! toward its centroid (Woelfel's shrinking-space forgetting is gone; in
//! Fink's model forgetting is the stiffness of old links decaying). A
//! concept's motion is the change in its distances to the concepts both maps
//! share, which does not depend on either map's orientation.

use crate::beliefs::imprint;
use crate::compare::concept_changes;
use crate::dynamics::Dynamics;
use crate::engine::{Engine, LoggedMessage, Model, Motion, Source, State};
use crate::messages::{Kind, Message};
use std::collections::{BTreeMap, BTreeSet};

/// Masses, rest positions, the message log, motion since the last training.
pub(crate) fn carry_over(
    model: &Model,
    prev: Option<&Engine>,
    text_messages: Vec<Message>,
    significance: &BTreeMap<String, f64>,
) -> State {
    let cfg = &model.config;
    let vocab = &model.vocab;
    let extra_mass = prev.map(|p| p.state().extra_mass.clone()).unwrap_or_default();
    // Mass is vector length: √(measured self-link), before centring.
    let n = vocab.len();
    let links: Vec<f64> = model.w.data().iter().map(|&x| x as f64).collect();
    let mut mass = crate::fink::masses(&links, n);
    for m in text_messages.iter().filter(|m| m.kind == Kind::Remains) {
        for id in m.subjects.iter().filter_map(|s| vocab.id(s)) {
            mass[id as usize] += m.force;
        }
    }
    for (word, extra) in &extra_mass {
        if let Some(id) = vocab.id(word) {
            mass[id as usize] += extra;
        }
    }
    let mut work = Dynamics::new(model.space.points(), mass.clone());
    let influences = imprint(&mut work, &text_messages, significance, vocab, &model.w, cfg);
    let dynamics = Dynamics::new(work.rest, mass);
    let _ = cfg;
    let mut messages: Vec<LoggedMessage> = prev
        .map(|p| p.state().messages.iter().filter(|m| m.source == Source::Chat).cloned().collect())
        .unwrap_or_default();
    messages.extend(text_messages.into_iter().map(|message| LoggedMessage { message, source: Source::Text }));
    let Some(p) = prev else {
        return State { dynamics, messages, extra_mass, influences, ..State::default() };
    };
    let pairs: Vec<(usize, usize)> =
        vocab.words().iter().enumerate().filter_map(|(i, w)| p.vocab().id(w).map(|j| (i, j as usize))).collect();
    let new_words = vocab.words().iter().filter(|w| p.vocab().id(w).is_none()).cloned().collect();
    let changes = concept_changes(&model.space.points(), &p.model().space.points(), &pairs);
    let word = |k: usize| vocab.word(pairs[k].0 as u32).to_string();
    let mut motion: Vec<Motion> = changes
        .into_iter()
        .enumerate()
        .map(|(k, c)| Motion {
            word: word(k),
            rms: c.rms,
            mean: c.mean,
            most: c.most.map(|(b, delta)| (word(b), delta)),
            free: p.state().free.contains(&word(k)),
        })
        .collect();
    motion.sort_by(|a, b| b.rms.total_cmp(&a.rms).then_with(|| a.word.cmp(&b.word)));
    // Message springs are tied to the old map's concepts; the messages stay in
    // the log. The clock restarts at the end of the new reading.
    State { dynamics, motion, new_words, messages, free: BTreeSet::new(), extra_mass, influences, ..State::default() }
}
