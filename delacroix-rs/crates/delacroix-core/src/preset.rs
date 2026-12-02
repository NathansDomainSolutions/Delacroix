//! Named presets of the network settings.
//!
//! **CATPAC classic** uses the defaults of the Catpac for Windows manual
//! (Woelfel 1994–98, pp. 20–25): each neuron "will lose 90% of its activation
//! each cycle" (decay 0.9), one spreading cycle, learning rate 0.01, the
//! sigmoid transfer function on (−1, +1), threshold 0 and clamping on, with a
//! 7-word window sliding one word at a time. Connections only ever
//! strengthen: the manuals document no forgetting of links, so
//! `weight_decay` is 0. Clusters use the diameter (complete-linkage) method,
//! which the 1993 CATPAC manual runs automatically. Use it to compare results
//! with the original program.
//!
//! The manuals' printouts also show "RESTORING FORCE 0.100" where the decay
//! would go. It is never defined; it matches the share of activation *kept*
//! (1 − 0.9), so it is not a separate setting here.
//!
//! Replies spread through the raw links, as CATPAC did; the Galileo preset
//! spreads through the links centred on their grand mean, as Pony does.
//!
//! Activation also spreads through the network *while reading*, for `cycles`
//! cycles, as CATPAC did (`spread_while_reading`), so cycles, transfer and
//! threshold shape the links, not only the replies. This is slower: its cost
//! grows with the square of the vocabulary.

use crate::config::{Config, Linkage, SpreadLinks, Transfer, WindowShape};
use serde::{Deserialize, Serialize};

/// A named starting configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Preset {
    /// The defaults of this program.
    #[default]
    Galileo,
    /// The Catpac II manual's defaults.
    CatpacClassic,
}

impl Preset {
    /// Every preset, for menus.
    pub const ALL: [Preset; 2] = [Preset::Galileo, Preset::CatpacClassic];

    /// A display name.
    pub fn name(self) -> &'static str {
        match self {
            Preset::Galileo => "Galileo",
            Preset::CatpacClassic => "CATPAC classic",
        }
    }

    /// Parse a command-line name (`galileo`, `classic`, `catpac-classic`).
    pub fn parse(name: &str) -> Option<Preset> {
        match name.to_lowercase().as_str() {
            "galileo" | "default" => Some(Preset::Galileo),
            "classic" | "catpac" | "catpac-classic" | "catpac_classic" => Some(Preset::CatpacClassic),
            _ => None,
        }
    }

    /// Apply the preset's network settings to a configuration (other settings
    /// such as the exclude list are kept).
    pub fn apply(self, base: &Config) -> Config {
        let d = Config::default();
        let (decay, cycles, learning_rate, transfer, threshold, weight_decay, linkage) = match self {
            Preset::Galileo => {
                (d.decay, d.cycles, d.learning_rate, d.transfer, d.activation_threshold, d.weight_decay, d.linkage)
            }
            Preset::CatpacClassic => (0.9, 1, 0.01, Transfer::LogisticPm1, 0.0, 0.0, Linkage::Complete),
        };
        Config {
            spread_while_reading: self == Preset::CatpacClassic,
            weight_decay,
            linkage,
            decay,
            cycles,
            learning_rate,
            transfer,
            activation_threshold: threshold,
            clamping: true,
            window_shape: if self == Preset::CatpacClassic { WindowShape::Box } else { WindowShape::Temporal },
            spread_links: if self == Preset::CatpacClassic { SpreadLinks::Raw } else { SpreadLinks::Centred },
            window_size: 7,
            slide: 1,
            ..base.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_matches_the_manual_and_is_valid() {
        let c = Preset::CatpacClassic.apply(&Config::default());
        assert_eq!((c.decay, c.cycles, c.learning_rate), (0.9, 1, 0.01));
        assert_eq!(c.transfer, Transfer::LogisticPm1);
        assert_eq!((c.weight_decay, c.linkage), (0.0, Linkage::Complete), "links never fade; diameter clusters");
        assert!(c.spread_while_reading && !Config::default().spread_while_reading);
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(Preset::Galileo.apply(&c), Config { stopwords: c.stopwords.clone(), ..Config::default() });
        assert_eq!(Preset::parse("classic"), Some(Preset::CatpacClassic));
    }
}
