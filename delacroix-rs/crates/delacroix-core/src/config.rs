//! Every tunable of the system, in one validated [`Config`].
//!
//! Defaults follow the CATPAC II manual and Woelfel & Fink (1980). An invalid
//! configuration is reported as a [`ConfigError`]; nothing here panics.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Agglomerative clustering methods offered by the CATPAC manual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Linkage {
    /// Nearest neighbour.
    Single,
    /// Furthest neighbour.
    Complete,
    /// Unweighted average linkage (UPGMA), the default.
    #[default]
    Average,
    /// Weighted average linkage (WPGMA).
    Weighted,
    /// Centroid linkage (UPGMC).
    Centroid,
    /// Median linkage (WPGMC).
    Median,
    /// Ward's minimum variance.
    Ward,
}

/// The single configuration of the whole system. See the README for meanings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Vocabulary cap (number of word neurons).
    pub max_neurons: usize,
    /// Words in the window the forward (word-order) links are learned in.
    pub window_size: usize,
    /// Radius of the tent kernel that wires the association links: words
    /// `g < link_radius` apart wire with weight `1 − g / link_radius`.
    pub link_radius: usize,
    /// Activation lost per spreading cycle.
    pub decay: f64,
    /// Hebbian increment.
    pub learning_rate: f64,
    /// Spreading-activation cycles at query time (and while reading, when
    /// `spread_while_reading` is on).
    pub cycles: usize,
    /// Number of competition winners.
    pub top_k: usize,
    /// Losers keep `1 - inhibition` of their activation.
    pub inhibition: f64,
    /// Minimum activation for a concept to count as selected.
    pub activation_threshold: f64,
    /// The Galileo distance unit.
    pub criterion_distance: f64,
    /// Optional Galileo criterion pair: two concepts whose distance is shown
    /// next to reported distances, for reading them in that pair's terms.
    /// Display only: the map itself is never rescaled by it.
    pub criterion_pair: Option<(String, String)>,
    /// Relative zero for eigenvalues.
    pub eigen_tolerance: f64,
    /// Scale of forces from messages found in training text (they shape the
    /// long-term rest positions, so they are gentler than chat messages).
    pub text_force: f64,
    /// Forward-link decay per gap between two words.
    pub order_decay: f64,
    /// Phase channel: the farthest gap, in words, a phase link spans.
    pub phase_reach: usize,
    /// Phase channel: phase frequencies ("colors") per link; as many as
    /// `phase_reach` tells every gap apart.
    pub phase_colors: usize,
    /// Maximum slots in a learned sentence skeleton.
    pub max_slots: usize,
    /// Impulse of an existential message.
    pub message_force: f64,
    /// "Should be" messages are weaker (p. 147).
    pub hortatory_factor: f64,
    /// "Is not" messages push apart, cautiously.
    pub negation_factor: f64,
    /// Adverb force multipliers.
    pub adverbs: BTreeMap<String, f64>,
    /// Drag through associations (0 = none, 1 = rigid).
    pub elasticity: f64,
    /// Concepts per generated message (Automatic Message Generator).
    pub amg_max_concepts: usize,
    /// Candidate pool size for the AMG.
    pub amg_candidates: usize,
    /// Excluded words (the CATPAC exclude list; see [`crate::exclude`]).
    pub stopwords: Vec<String>,
    /// Included words: always kept, even when frequent words would cap them away.
    pub include_words: Vec<String>,
    /// Clustering method for the dendrogram.
    pub linkage: Linkage,
    /// Add chat messages as author documents and retrain.
    pub learn_from_chat: bool,
    /// Speaking in its own words: how strongly the thought drives the next
    /// word, against the habit of the text's word order.
    pub speak_focus: f64,
    /// Speaking: sentences kept side by side while building.
    pub speak_beam: usize,
    /// Speaking: fewest words in a sentence.
    pub speak_min_words: usize,
    /// Speaking: most words in a sentence.
    pub speak_max_words: usize,
    /// Speaking: how many of the most fluent sentences the closest to the
    /// thought is chosen among.
    pub speak_choices: usize,
}

impl Default for Config {
    fn default() -> Self {
        let adverbs = [("very", 1.5), ("extremely", 2.0), ("really", 1.3), ("somewhat", 0.5), ("slightly", 0.3)]
            .into_iter()
            .map(|(w, f)| (w.to_string(), f))
            .collect();
        Config {
            max_neurons: 120,
            window_size: 7,
            link_radius: 3,
            decay: 0.2,
            learning_rate: 0.005,
            cycles: 4,
            top_k: 8,
            inhibition: 0.85,
            activation_threshold: 0.005,
            criterion_distance: 100.0,
            criterion_pair: None,
            eigen_tolerance: 1e-9,
            text_force: 0.5,
            order_decay: 0.5,
            phase_reach: 8,
            phase_colors: 8,
            max_slots: 6,
            message_force: 1.0,
            hortatory_factor: 0.5,
            negation_factor: 0.5,
            adverbs,
            elasticity: 0.5,
            amg_max_concepts: 4,
            amg_candidates: 12,
            stopwords: crate::exclude::exclude_words(),
            include_words: Vec::new(),
            linkage: Linkage::Average,
            learn_from_chat: false,
            speak_focus: 3.0,
            speak_beam: 96,
            speak_min_words: 5,
            speak_max_words: 18,
            speak_choices: 8,
        }
    }
}

/// Why a [`Config`] was rejected.
#[derive(Debug, Error, PartialEq)]
pub enum ConfigError {
    /// A count that must be a positive integer was zero.
    #[error("`{0}` must be a positive integer")]
    NotPositiveCount(&'static str),
    /// A rate fell outside `[0, 1]`.
    #[error("`{0}` must lie in [0, 1], got {1}")]
    RateOutOfRange(&'static str, f64),
    /// A distance or time step was not strictly positive.
    #[error("`{0}` must be positive and finite, got {1}")]
    NotPositive(&'static str, f64),
    /// A value was negative, infinite or NaN.
    #[error("`{0}` must be finite and nonnegative, got {1}")]
    NotFiniteNonnegative(String, f64),
}

impl Config {
    /// Check every field; returns the first problem found.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let counts = [
            ("max_neurons", self.max_neurons),
            ("window_size", self.window_size),
            ("link_radius", self.link_radius),
            ("cycles", self.cycles),
            ("top_k", self.top_k),
            ("max_slots", self.max_slots),
            ("phase_reach", self.phase_reach),
            ("phase_colors", self.phase_colors),
            ("amg_max_concepts", self.amg_max_concepts),
            ("amg_candidates", self.amg_candidates),
            ("speak_beam", self.speak_beam),
            ("speak_max_words", self.speak_max_words),
            ("speak_choices", self.speak_choices),
        ];
        for (name, value) in counts {
            if value == 0 {
                return Err(ConfigError::NotPositiveCount(name));
            }
        }
        let rates = [
            ("decay", self.decay),
            ("learning_rate", self.learning_rate),
            ("inhibition", self.inhibition),
            ("activation_threshold", self.activation_threshold),
            ("order_decay", self.order_decay),
            ("hortatory_factor", self.hortatory_factor),
            ("negation_factor", self.negation_factor),
            ("elasticity", self.elasticity),
            ("text_force", self.text_force),
        ];
        for (name, value) in rates {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConfigError::RateOutOfRange(name, value));
            }
        }
        for (name, value) in [("criterion_distance", self.criterion_distance)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(ConfigError::NotPositive(name, value));
            }
        }
        let others = [
            ("eigen_tolerance", self.eigen_tolerance),
            ("message_force", self.message_force),
            ("speak_focus", self.speak_focus),
        ];
        for (name, value) in others {
            check_nonnegative(name.to_string(), value)?;
        }
        for (word, factor) in &self.adverbs {
            check_nonnegative(format!("adverbs.{word}"), *factor)?;
        }
        Ok(())
    }
}

fn check_nonnegative(name: String, value: f64) -> Result<(), ConfigError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(ConfigError::NotFiniteNonnegative(name, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_valid() {
        assert_eq!(Config::default().validate(), Ok(()));
    }

    #[test]
    fn invalid_values_are_errors() {
        let c = Config { top_k: 0, ..Config::default() };
        assert_eq!(c.validate(), Err(ConfigError::NotPositiveCount("top_k")));
        let c = Config { decay: 1.5, ..Config::default() };
        assert!(matches!(c.validate(), Err(ConfigError::RateOutOfRange("decay", _))));
        let c = Config { criterion_distance: 0.0, ..Config::default() };
        assert!(matches!(c.validate(), Err(ConfigError::NotPositive("criterion_distance", _))));
        let c = Config { message_force: f64::NAN, ..Config::default() };
        assert!(c.validate().is_err());
    }

    #[test]
    fn partial_json_fills_defaults() {
        let c: Config = serde_json::from_str(r#"{"top_k": 5}"#).unwrap();
        assert_eq!(c.top_k, 5);
        assert_eq!(c.window_size, 7);
    }
}
