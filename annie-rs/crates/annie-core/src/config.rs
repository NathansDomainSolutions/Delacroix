//! Every tunable of the system, in one validated [`Config`].
//!
//! Defaults follow the CATPAC II manual and Woelfel & Fink (1980). An invalid
//! configuration is reported as a [`ConfigError`]; nothing here panics.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Neuron transfer (squashing) functions from the CATPAC manual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Transfer {
    /// Linear, clipped to `[0, 1]` (the default).
    #[default]
    Clip01,
    /// Logistic `1 / (1 + e^-x)`, range `(0, 1)`.
    Logistic01,
    /// Logistic rescaled to `(-1, 1)`: `2 / (1 + e^-x) - 1`.
    LogisticPm1,
    /// Hyperbolic tangent, range `(-1, 1)`.
    Tanh,
    /// Linear, clipped to `[-1, 1]`.
    Linear,
}

impl Transfer {
    /// Apply the transfer function to one net input.
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Transfer::Clip01 => x.clamp(0.0, 1.0),
            Transfer::Logistic01 => 1.0 / (1.0 + (-x).exp()),
            Transfer::LogisticPm1 => 2.0 / (1.0 + (-x).exp()) - 1.0,
            Transfer::Tanh => x.tanh(),
            Transfer::Linear => x.clamp(-1.0, 1.0),
        }
    }
}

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

/// Which links a thought spreads through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpreadLinks {
    /// The links centred on their grand mean, as Pony (CATPAC 4) spreads
    /// them (the default): below-average links are negative, inhibitory.
    /// Nothing is divided by anything taken from the data.
    #[default]
    #[serde(alias = "Measured")]
    Centred,
    /// The raw links `W`, as the original CATPAC spread them.
    Raw,
}

/// How the measured links become Galileo distances. Nothing taken from the
/// data rescales them (CLAUDE.md §2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DistanceRule {
    /// Oscar's route, the default: the links are scalar products with each
    /// concept's self-link measured while reading on the diagonal (no
    /// frequency adjustment), and Woelfel's triangle rule gives
    /// `d²(i,j) = S_ii + S_jj − 2 S_ij`. Negative `d²` is kept (imaginary).
    #[default]
    #[serde(alias = "Measured", alias = "Profile")]
    Triangle,
    /// The triangle rule on Huey's computed diagonal (`export_S`):
    /// `S_ii = √(Σ_k |λ_k| v_ik²)` from the zero-diagonal links. Comparison only.
    HueyRoot,
    /// Huey's computed diagonal without its square root: `S_ii = Σ_k |λ_k| v_ik²`.
    /// Comparison only.
    HueySquare,
    /// `D = criterion · (1 − W)`: the old measured rule without its
    /// normalisation, on a fixed standard (criterion = never together).
    /// Comparison only.
    Direct,
    /// Pony's (CATPAC 4's) own route: the links minus their grand mean
    /// (`norm`), squashed `sign(w)·ln(100·(|w| + 1))` (`squash`), times 100
    /// (`BIGEIG`), as scalar products; the triangle rule then gives exactly the
    /// distances of Pony's eigenvector coordinates. Comparison only.
    Pony,
}

impl DistanceRule {
    /// Every rule, default first, for menus and comparisons.
    pub const ALL: [DistanceRule; 5] = [
        DistanceRule::Triangle,
        DistanceRule::HueyRoot,
        DistanceRule::HueySquare,
        DistanceRule::Direct,
        DistanceRule::Pony,
    ];

    /// A display name.
    pub fn name(self) -> &'static str {
        match self {
            DistanceRule::Triangle => "Triangle rule, measured diagonal",
            DistanceRule::HueyRoot => "Huey's computed diagonal (√)",
            DistanceRule::HueySquare => "Huey's computed diagonal (no √)",
            DistanceRule::Direct => "Old rule, fixed standard",
            DistanceRule::Pony => "Pony (CATPAC 4) route",
        }
    }

    /// The command-line key.
    pub fn key(self) -> &'static str {
        match self {
            DistanceRule::Triangle => "triangle",
            DistanceRule::HueyRoot => "huey",
            DistanceRule::HueySquare => "huey-square",
            DistanceRule::Direct => "direct",
            DistanceRule::Pony => "pony",
        }
    }

    /// Parse a command-line key.
    pub fn parse(key: &str) -> Option<DistanceRule> {
        DistanceRule::ALL.into_iter().find(|r| r.key() == key.to_lowercase())
    }

    /// One line on what the rule does.
    pub fn help(self) -> &'static str {
        match self {
            DistanceRule::Triangle => {
                "d² = S(i,i) + S(j,j) − 2·S(i,j) from the links, each concept's self-link measured while reading (the default)."
            }
            DistanceRule::HueyRoot => "The triangle rule with Huey's eigenvector diagonal √(Σ|λ|v²). For comparison.",
            DistanceRule::HueySquare => "The triangle rule with Huey's diagonal without the square root, Σ|λ|v². For comparison.",
            DistanceRule::Direct => {
                "100 × (1 − link): the old measured rule without its normalisation. For comparison."
            }
            DistanceRule::Pony => {
                "Pony's norm (grand mean), squash (log) and ×100, as scalar products. For comparison with CATPAC 4."
            }
        }
    }
}

/// The shape of the reading window: how a word's activation fades as the
/// reader moves on. CATPAC's hard box makes a word count fully for 7 words and
/// then not at all, which aliases like a box filter in graphics; the smooth
/// shapes are anti-aliasing filters. Measured on two novels, smooth shapes
/// gave steadier maps (split-half reliability 0.51 → 0.65 and 0.33 → 0.40 for
/// the temporal fade).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowShape {
    /// CATPAC's window: the words in a `window_size` window fire at 1, then
    /// fade by `decay` per word after they leave it.
    Box,
    /// The box with a random length (`window_size ± 2`) for every word read:
    /// stochastic sampling, which turns aliasing into noise (Cook 1986).
    Jittered,
    /// Linear fade to zero over `window_size` words (the tent filter).
    Tent,
    /// Bell-shaped fade, standard deviation `window_size / 2`.
    Gaussian,
    /// Exponential fade with time constant `window_size / 2`: temporal
    /// accumulation, the idea behind temporal anti-aliasing and Huey's
    /// temporal Hebbian model. The default.
    #[default]
    Temporal,
}

impl WindowShape {
    /// Every shape, for menus.
    pub const ALL: [WindowShape; 5] =
        [WindowShape::Temporal, WindowShape::Gaussian, WindowShape::Tent, WindowShape::Jittered, WindowShape::Box];

    /// A display name.
    pub fn name(self) -> &'static str {
        match self {
            WindowShape::Box => "Box (CATPAC classic)",
            WindowShape::Jittered => "Jittered box",
            WindowShape::Tent => "Tent (linear fade)",
            WindowShape::Gaussian => "Gaussian",
            WindowShape::Temporal => "Temporal fade",
        }
    }

    /// Parse a command-line name.
    pub fn parse(name: &str) -> Option<WindowShape> {
        WindowShape::ALL.into_iter().find(|s| {
            let n = name.to_lowercase();
            format!("{s:?}").to_lowercase() == n || s.name().to_lowercase().starts_with(&n)
        })
    }

    /// Activation of a word `age` words after it was read (`age = 0` is the
    /// word just read), for a window of `window` words. `length` is this
    /// reading's own window length (only the jittered box varies it).
    pub fn profile(self, age: usize, window: usize, length: usize) -> f64 {
        let half = window.max(1) as f64 / 2.0;
        let age = age as f64;
        match self {
            WindowShape::Box => f64::from(age < window as f64),
            WindowShape::Jittered => f64::from(age < length as f64),
            WindowShape::Tent => (1.0 - age / window.max(1) as f64).max(0.0),
            WindowShape::Gaussian => (-age * age / (2.0 * half * half)).exp(),
            WindowShape::Temporal => (-age / half).exp(),
        }
    }
}

/// The single configuration of the whole system. See the README for meanings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Vocabulary cap (number of word neurons).
    pub max_neurons: usize,
    /// Words in the reading window.
    pub window_size: usize,
    /// Window step.
    pub slide: usize,
    /// Activation lost per step (training) and per cycle (spreading).
    pub decay: f64,
    /// Hebbian increment.
    pub learning_rate: f64,
    /// Forgetting of unused links per word read. 0 by default, as in the
    /// CATPAC manuals (links never fade): at 0.001 a link's half-life is
    /// about 700 words, so a book's map would only reflect its last pages.
    pub weight_decay: f64,
    /// Activations below this are exactly zero (sparse firing).
    pub activation_epsilon: f64,
    /// Co-firing weight of two words last read in different sentences
    /// (Huey's boundary weakening is 0.25). 1 by default: CATPAC and Pony
    /// read straight across sentence ends.
    pub sentence_boundary_weight: f64,
    /// Spreading-activation cycles at query time (and while reading, when
    /// `spread_while_reading` is on).
    pub cycles: usize,
    /// CATPAC's reading rule: after the window's words fire, activation also
    /// spreads through the links for `cycles` cycles, so words *not* in the
    /// window can light up and be wired in (Catpac for Windows manual,
    /// pp. 21–22). Off: only the words in the window (and their fading
    /// activation) fire, which is much faster on large vocabularies.
    pub spread_while_reading: bool,
    /// Number of competition winners.
    pub top_k: usize,
    /// Losers keep `1 - inhibition` of their activation.
    pub inhibition: f64,
    /// Minimum activation for a concept to count as selected.
    pub activation_threshold: f64,
    /// Neuron transfer function.
    pub transfer: Transfer,
    /// Input neurons stay on during spreading.
    pub clamping: bool,
    /// The Galileo distance unit.
    pub criterion_distance: f64,
    /// How links become distances.
    pub distance: DistanceRule,
    /// Optional Galileo criterion pair: two concepts whose distance is shown
    /// next to reported distances, for reading them in that pair's terms.
    /// Display only: the map itself is never rescaled by it.
    pub criterion_pair: Option<(String, String)>,
    /// Shape of the reading window (anti-aliasing).
    pub window_shape: WindowShape,
    /// Relative zero for eigenvalues.
    pub eigen_tolerance: f64,
    /// Weight of the self-fit term when choosing a reply (0 disables).
    pub self_weight: f64,
    /// Is there a `SELF` concept (Woelfel & Fink's self point)? When off,
    /// "I" and "you" are never turned into `SELF`: no self point, no self-fit
    /// in replies, and significant others pull nothing.
    pub use_self: bool,
    /// Words mapped to the concept `SELF` in the author's own writing.
    pub first_person: Vec<String>,
    /// Words mapped to `SELF` in what significant others say to the user.
    pub second_person: Vec<String>,
    /// Scale of forces from messages found in training text (they shape the
    /// long-term rest positions, so they are gentler than chat messages).
    pub text_force: f64,
    /// Scale of the pull of significant others on `SELF` (pp. 153, 167).
    pub others_force: f64,
    /// Forward-link decay per gap between two words.
    pub order_decay: f64,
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
    /// Damping `C` of the concept oscillator.
    pub damping: f64,
    /// Stiffness `K`: the spring to the rest position.
    pub stiffness: f64,
    /// Drag through associations (0 = none, 1 = rigid).
    pub elasticity: f64,
    /// Integrator time step.
    pub time_step: f64,
    /// Integration steps per settle.
    pub dynamics_steps: usize,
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
    /// Which links a thought spreads through.
    pub spread_links: SpreadLinks,
    /// Speaking in its own words: how strongly the thought drives the next
    /// word, against the habit of the text's word order.
    pub speak_focus: f64,
    /// Speaking: sentences kept side by side while building.
    pub speak_beam: usize,
    /// Speaking: fewest words in a sentence.
    pub speak_min_words: usize,
    /// Speaking: most words in a sentence.
    pub speak_max_words: usize,
    /// Speaking: how many of the most fluent sentences the self rule
    /// chooses among.
    pub speak_choices: usize,
    /// Fink's dynamics (springs, mass, recency, oscillation).
    pub fink: crate::fink::FinkConfig,
}

impl Default for Config {
    fn default() -> Self {
        let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        let adverbs = [("very", 1.5), ("extremely", 2.0), ("really", 1.3), ("somewhat", 0.5), ("slightly", 0.3)]
            .into_iter()
            .map(|(w, f)| (w.to_string(), f))
            .collect();
        Config {
            max_neurons: 120,
            window_size: 7,
            slide: 1,
            decay: 0.2,
            learning_rate: 0.005,
            weight_decay: 0.0,
            activation_epsilon: 1e-12,
            sentence_boundary_weight: 1.0,
            cycles: 4,
            spread_while_reading: false,
            top_k: 8,
            inhibition: 0.85,
            activation_threshold: 0.05,
            transfer: Transfer::Clip01,
            clamping: true,
            criterion_distance: 100.0,
            distance: DistanceRule::Triangle,
            criterion_pair: None,
            window_shape: WindowShape::Temporal,
            eigen_tolerance: 1e-9,
            self_weight: 0.3,
            use_self: true,
            first_person: words("i me my myself mine we us our ours ourselves"),
            second_person: words("you your yours yourself yourselves"),
            text_force: 0.5,
            others_force: 1.0,
            order_decay: 0.5,
            max_slots: 6,
            message_force: 1.0,
            hortatory_factor: 0.5,
            negation_factor: 0.5,
            adverbs,
            damping: 2.0,
            stiffness: 1.0,
            elasticity: 0.5,
            time_step: 0.05,
            dynamics_steps: 40,
            amg_max_concepts: 4,
            amg_candidates: 12,
            stopwords: crate::exclude::exclude_words(),
            include_words: Vec::new(),
            linkage: Linkage::Average,
            learn_from_chat: false,
            spread_links: SpreadLinks::Centred,
            speak_focus: 3.0,
            speak_beam: 96,
            speak_min_words: 5,
            speak_max_words: 18,
            speak_choices: 8,
            fink: crate::fink::FinkConfig { enabled: false, ..crate::fink::FinkConfig::default() },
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
    /// Production map and dynamics. Experimental map rules remain available to the measurement bench.
    pub fn check_application_method(&self) -> Result<(), &'static str> {
        if self.distance != DistanceRule::Triangle
            || self.window_shape != WindowShape::Temporal
            || self.spread_links != SpreadLinks::Centred
        {
            return Err("This configuration uses a research method. Import the original text to build a Delacroix map.");
        }
        Ok(())
    }

    /// Check every field; returns the first problem found.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let counts = [
            ("max_neurons", self.max_neurons),
            ("window_size", self.window_size),
            ("slide", self.slide),
            ("cycles", self.cycles),
            ("top_k", self.top_k),
            ("max_slots", self.max_slots),
            ("dynamics_steps", self.dynamics_steps),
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
            ("weight_decay", self.weight_decay),
            ("inhibition", self.inhibition),
            ("activation_threshold", self.activation_threshold),
            ("order_decay", self.order_decay),
            ("hortatory_factor", self.hortatory_factor),
            ("negation_factor", self.negation_factor),
            ("elasticity", self.elasticity),
            ("text_force", self.text_force),
            ("sentence_boundary_weight", self.sentence_boundary_weight),
        ];
        for (name, value) in rates {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConfigError::RateOutOfRange(name, value));
            }
        }
        for (name, value) in [("criterion_distance", self.criterion_distance), ("time_step", self.time_step)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(ConfigError::NotPositive(name, value));
            }
        }
        let others = [
            ("activation_epsilon", self.activation_epsilon),
            ("eigen_tolerance", self.eigen_tolerance),
            ("self_weight", self.self_weight),
            ("message_force", self.message_force),
            ("others_force", self.others_force),
            ("damping", self.damping),
            ("stiffness", self.stiffness),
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
        let c = Config { time_step: 0.0, ..Config::default() };
        assert!(matches!(c.validate(), Err(ConfigError::NotPositive("time_step", _))));
        let c = Config { damping: f64::NAN, ..Config::default() };
        assert!(c.validate().is_err());
    }

    #[test]
    fn partial_json_fills_defaults() {
        let c: Config = serde_json::from_str(r#"{"top_k": 5}"#).unwrap();
        assert_eq!(c.top_k, 5);
        assert_eq!(c.window_size, 7);
    }
}
