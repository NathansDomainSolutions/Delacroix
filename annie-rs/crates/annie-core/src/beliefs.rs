//! Long-term beliefs: what the training text asserts, and who the user is
//! told they are [Woelfel & Fink 1980, ch. 8, pp. 153, 166–167].
//!
//! Co-occurrence (Hebb's rule) places every concept at a rest position. Two
//! more kinds of information move those rest positions before the map is
//! shown:
//!
//! 1. **Assertions in the text.** "A is B" pulls A and B together, weighted
//!    by `text_force`, so beliefs stated in a book shape the map for good,
//!    not just until the next settle. All messages push at once, from the same
//!    starting positions, and the concepts then glide to a stop (no spring),
//!    so the result does not depend on the order of the sentences.
//! 2. **Significant others.** Each person's labels for the user ("you are
//!    brave") define their *expectation*: the mass-weighted centre of the
//!    labels. The self point is pulled toward the significance-weighted
//!    average of everyone's expectations (eq. 8.4 applied to people, p. 167):
//!    the self forms where the people who matter expect it to be.

use crate::dynamics::Dynamics;
use crate::mat::Mat32;
use crate::messages::{self, Kind, Message};
use crate::vocab::Vocab;
use crate::Config;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How one significant other pulled the self point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Influence {
    /// The speaker.
    pub name: String,
    /// How much they matter to the user.
    pub significance: f64,
    /// The concepts they labelled the user with.
    pub labels: Vec<String>,
    /// Signed distance from the self point to their expectation, before the
    /// pull (every axis; negative means an imaginary distance).
    pub before: f64,
    /// The same distance after the pull.
    pub after: f64,
}

/// Signed distance between two positions, every axis (negative: imaginary).
fn distance(at: &crate::space::Points, a: &[f64], b: &[f64]) -> f64 {
    crate::space::signed_sqrt(at.dist2_between(a, b))
}

/// Let the concepts glide to a stop with no spring back to rest.
fn glide(d: &mut Dynamics, config: &Config) {
    d.settle(config.dynamics_steps, config.time_step, config.damping, 0.0);
    d.velocity.data.fill(0.0);
}

/// Move the rest positions by the text's assertions and the significant
/// others' labels. Returns each significant other's influence on `SELF`.
pub fn imprint(
    rest: &mut Dynamics,
    text_messages: &[Message],
    significance: &BTreeMap<String, f64>,
    vocab: &Vocab,
    w: &Mat32,
    config: &Config,
) -> Vec<Influence> {
    let mut work = Dynamics::new(rest.rest.clone(), rest.mass.clone());
    let scaled = |m: &Message| Message { force: m.force * config.text_force, ..m.clone() };
    let mut moved = false;
    for m in text_messages.iter().filter(|m| !m.is_label() && m.kind != Kind::Remains) {
        messages::apply(&scaled(m), vocab, &mut work, w, config);
        moved = true;
    }
    if moved {
        glide(&mut work, config);
    }
    let influences = pull_self(&mut work, text_messages, significance, vocab, w, config);
    *rest = Dynamics::new(work.current, work.mass);
    influences
}

/// The pull of significant others on the self point.
fn pull_self(
    work: &mut Dynamics,
    text_messages: &[Message],
    significance: &BTreeMap<String, f64>,
    vocab: &Vocab,
    w: &Mat32,
    config: &Config,
) -> Vec<Influence> {
    let Some(me) = vocab.self_id() else { return Vec::new() };
    let mut labels: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for m in text_messages.iter().filter(|m| m.is_label() && m.kind != Kind::Negation) {
        let ids = labels.entry(m.speaker.clone().unwrap_or_default()).or_default();
        for id in m.labels().iter().filter_map(|l| vocab.id(l)) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    labels.retain(|_, ids| !ids.is_empty());
    if labels.is_empty() {
        return Vec::new();
    }
    let expectations: Vec<(String, f64, Vec<f64>, Vec<u32>)> = labels
        .into_iter()
        .map(|(name, ids)| {
            let s = significance.get(&name).copied().unwrap_or(1.0);
            (name, s, work.centre(&ids), ids)
        })
        .collect();
    let total: f64 = expectations.iter().map(|e| e.1).sum();
    let mut target = vec![0.0; work.dims()];
    for (_, s, e, _) in &expectations {
        for (t, x) in target.iter_mut().zip(e) {
            *t += s / total * x;
        }
    }
    let before: Vec<f64> =
        expectations.iter().map(|(_, _, e, _)| distance(&work.current, work.current.row(me as usize), e)).collect();
    let fixed: Vec<u32> = expectations.iter().flat_map(|e| e.3.iter().copied()).collect();
    work.pull(&[me], &target, config.message_force * config.others_force, &fixed, w, config.elasticity);
    glide(work, config);
    expectations
        .into_iter()
        .zip(before)
        .map(|((name, significance, e, ids), before)| Influence {
            name,
            significance,
            labels: ids.iter().map(|&i| vocab.word(i).to_string()).collect(),
            before,
            after: distance(&work.current, work.current.row(me as usize), &e),
        })
        .collect()
}
