//! "Watch it think": spreading activation replayed cycle by cycle, and concept
//! motion after messages, `test` commands and training.

use delacroix_core::activation::Spread;

/// Seconds per spreading-activation cycle in the animation.
pub const CYCLE_SECS: f64 = 0.45;
/// Seconds for concepts to glide to their new positions.
pub const MOTION_SECS: f64 = 1.2;

/// Concepts gliding from old to new positions.
#[derive(Clone, Debug, PartialEq)]
pub struct Glide {
    /// Start positions (one row per concept).
    pub from: Vec<Vec<f64>>,
    /// End positions.
    pub to: Vec<Vec<f64>>,
    /// When it started (seconds).
    pub start: f64,
}

/// The animation state shared by the map and Oresme.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Thinking {
    /// The spread being replayed.
    pub spread: Option<Spread>,
    /// When the replay started.
    pub start: f64,
    /// Concept motion, if any.
    pub glide: Option<Glide>,
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Thinking {
    /// Replay a spread starting at `now`.
    pub fn think(&mut self, spread: Spread, now: f64) {
        self.spread = Some(spread);
        self.start = now;
    }

    /// Let concepts glide from `from` to `to` starting at `now`.
    pub fn glide(&mut self, from: Vec<Vec<f64>>, to: Vec<Vec<f64>>, now: f64) {
        self.glide = Some(Glide { from, to, start: now });
    }

    /// Total length of the activation replay.
    pub fn replay_secs(&self) -> f64 {
        self.spread.as_ref().map_or(0.0, |s| s.states.len().saturating_sub(1) as f64 * CYCLE_SECS)
    }

    /// Activation of every neuron at time `now` (interpolated between
    /// cycles) and the cycle number, while the replay runs.
    pub fn activation(&self, now: f64) -> Option<(Vec<f32>, usize)> {
        let s = self.spread.as_ref()?;
        let t = now - self.start;
        if t < 0.0 || s.states.is_empty() {
            return None;
        }
        let pos = t / CYCLE_SECS;
        let k = (pos.floor() as usize).min(s.states.len() - 1);
        let next = (k + 1).min(s.states.len() - 1);
        let f = ease(pos - k as f64) as f32;
        let a = s.states[k].iter().zip(&s.states[next]).map(|(x, y)| x + (y - x) * f).collect();
        Some((a, k))
    }

    /// Endpoints and interpolation fraction for the visible projection.
    pub fn glide_frame(&self, now: f64) -> Option<(&Glide, f64)> {
        let glide = self.glide.as_ref()?;
        let t = (now - glide.start) / MOTION_SECS;
        (0.0..=1.0).contains(&t).then(|| (glide, ease(t)))
    }

    /// Positions at time `now` while a glide runs.
    pub fn positions(&self, now: f64) -> Option<Vec<Vec<f64>>> {
        let g = self.glide.as_ref()?;
        let t = (now - g.start) / MOTION_SECS;
        if !(0.0..=1.0).contains(&t) {
            return None;
        }
        let f = ease(t);
        Some(g.from.iter().zip(&g.to).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + (y - x) * f).collect()).collect())
    }

    /// Is anything still moving?
    pub fn animating(&self, now: f64) -> bool {
        self.spread
            .as_ref()
            .is_some_and(|s| !s.states.is_empty() && (0.0..=self.replay_secs()).contains(&(now - self.start)))
            || self.glide.as_ref().is_some_and(|g| (0.0..=MOTION_SECS).contains(&(now - g.start)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_interpolates_cycles() {
        let mut t = Thinking::default();
        let spread = Spread { inputs: vec![0], states: vec![vec![1.0, 0.0], vec![1.0, 1.0]] };
        t.think(spread, 10.0);
        assert_eq!(t.activation(10.0).unwrap(), (vec![1.0, 0.0], 0));
        let (mid, k) = t.activation(10.0 + CYCLE_SECS / 2.0).unwrap();
        assert_eq!(k, 0);
        assert!((mid[1] - 0.5).abs() < 1e-6);
        assert_eq!(t.activation(100.0).unwrap(), (vec![1.0, 1.0], 1));
        assert!(!t.animating(100.0));
        t.glide(vec![vec![0.0]], vec![vec![2.0]], 0.0);
        assert_eq!(t.positions(MOTION_SECS / 2.0).unwrap(), vec![vec![1.0]]);
        assert!(t.positions(MOTION_SECS * 2.0).is_none());
    }
}
