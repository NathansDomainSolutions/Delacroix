//! Oresme: interactive, non-hierarchical clustering (CATPAC manual, ch. 3),
//! built into the 3-D view.
//!
//! Click concepts in the view to switch them on: activation spreads through
//! the links at once and what lights up glows. "Explore related" feeds what lit up
//! back in as the new input. Category names and members are treated alike,
//! and a concept can belong to many groups.

use delacroix_core::activation::{spread, Spread, SpreadParams};
use delacroix_core::vocab::Vocab;
use delacroix_core::Engine;
use std::collections::BTreeSet;

/// Concepts switched on in the view and what they light up.
#[derive(Clone, Debug, PartialEq)]
pub struct OresmeState {
    /// Concepts switched on.
    pub selected: BTreeSet<u32>,
    /// Lowest activation listed as lit (higher: fewer associations).
    pub threshold: f32,
    /// What lit up last time, strongest first.
    pub output: Vec<(u32, f32)>,
    /// The last spread.
    pub last: Option<Spread>,
}

impl Default for OresmeState {
    fn default() -> Self {
        OresmeState { selected: BTreeSet::new(), threshold: 0.005, output: Vec::new(), last: None }
    }
}

impl OresmeState {
    /// Switch a concept on or off and spread again; returns the spread to
    /// animate (none when nothing is on).
    pub fn toggle(&mut self, id: u32, engine: &Engine) -> Option<Spread> {
        if !self.selected.remove(&id) {
            self.selected.insert(id);
        }
        self.cycle(engine)
    }

    /// Switch everything off.
    pub fn clear(&mut self) {
        self.selected.clear();
        self.output.clear();
        self.last = None;
    }

    /// Keep the selection across a new vocabulary (after retraining or
    /// loading), matching concepts by word.
    pub fn remap(&mut self, old: &Vocab, new: &Vocab) {
        self.selected = self.selected.iter().filter_map(|&i| new.id(old.words().get(i as usize)?)).collect();
        self.output.clear();
        self.last = None;
    }

    /// Activate the selection and list what lights up, with levels.
    pub fn cycle(&mut self, engine: &Engine) -> Option<Spread> {
        if self.selected.is_empty() || engine.is_empty() {
            self.output.clear();
            self.last = None;
            return None;
        }
        let inputs: Vec<u32> = self.selected.iter().copied().collect();
        // The same spreading as a reply; the threshold only filters what is listed.
        let s = spread(engine.links(), &inputs, &SpreadParams::from_config(engine.config()));
        let a = s.last();
        self.output = (0..a.len() as u32)
            .filter(|i| !self.selected.contains(i) && a[*i as usize] > 0.0 && a[*i as usize] >= self.threshold)
            .map(|i| (i, a[i as usize]))
            .collect();
        self.output.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        self.last = Some(s.clone());
        Some(s)
    }

    /// Feed what lit up back in as the new input.
    pub fn follow(&mut self, engine: &Engine) -> Option<Spread> {
        if self.output.is_empty() {
            return None;
        }
        self.selected = self.output.iter().map(|&(i, _)| i).collect();
        self.cycle(engine)
    }

    /// The activation of each concept in the last spread (0 when none).
    pub fn level(&self, i: usize) -> f32 {
        self.last.as_ref().and_then(|s| s.last().get(i).copied()).unwrap_or(0.0)
    }
}
