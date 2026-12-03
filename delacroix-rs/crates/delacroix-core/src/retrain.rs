//! What carries over from one training to the next [Woelfel & Fink 1980,
//! pp. 116–119]: masses, the chat messages, and the motion of every concept
//! since the last training.
//!
//! Assertions in the training text ("A is B") move the rest positions before
//! the map is shown, weighted by `text_force`: all act at once, from the same
//! starting positions, by the inertia rule ([`crate::dynamics`]), so the
//! result does not depend on the order of the sentences.
//!
//! The new map is used exactly as measured: it is **not** rotated onto the
//! previous one (no Procrustes, CLAUDE.md §3), and the space does not shrink
//! toward its centroid. A
//! concept's motion is the change in its distances to the concepts both maps
//! share, which does not depend on either map's orientation.

use crate::compare::concept_changes;
use crate::dynamics::Dynamics;
use crate::engine::{Engine, LoggedMessage, Model, Motion, Source, State};
use crate::messages::{self, Kind, Message};
use std::collections::BTreeSet;

/// Masses, rest positions, the message log, motion since the last training.
pub(crate) fn carry_over(
    model: &Model,
    prev: Option<&Engine>,
    text_messages: Vec<Message>,
    len2: &[f64],
) -> State {
    let cfg = &model.config;
    let vocab = &model.vocab;
    let extra_mass = prev.map(|p| p.state().extra_mass.clone()).unwrap_or_default();
    // Mass is vector length: √S_ii, the computed diagonal before centring.
    let mut mass: Vec<f64> = len2.iter().map(|x| x.max(0.0).sqrt().max(1e-9)).collect();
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
    for m in text_messages.iter().filter(|m| m.kind != Kind::Remains) {
        messages::apply(&Message { force: m.force * cfg.text_force, ..m.clone() }, vocab, &mut work);
    }
    work.move_to_destination(&model.w, cfg.elasticity);
    let dynamics = Dynamics::new(work.current, mass);
    let mut messages: Vec<LoggedMessage> = prev
        .map(|p| p.state().messages.iter().filter(|m| m.source == Source::Chat).cloned().collect())
        .unwrap_or_default();
    messages.extend(text_messages.into_iter().map(|message| LoggedMessage { message, source: Source::Text }));
    let Some(p) = prev else {
        return State { dynamics, messages, extra_mass, ..State::default() };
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
    State { dynamics, motion, new_words, messages, free: BTreeSet::new(), extra_mass }
}
