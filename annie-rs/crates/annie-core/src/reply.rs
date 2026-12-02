//! Replies and commands.
//!
//! A reply spreads activation from the query words through the Hebbian
//! links (CATPAC's cycles: what the query names lights up its associations,
//! the halo of a Hebbian learner) and says the concepts that light up in
//! Annie's own words: sentences built from its own neurons only, the lit
//! concepts joined by grammar neurons in the word order it has heard
//! ([`crate::grammar`]). Of the most fluent sentences it says the one that
//! best fits both the thought and the self:
//! `|c_s − centroid| + self_weight · |c_s − SELF|`. What is chosen is what
//! fits the self, not what is rewarded [Woelfel & Fink 1980, pp. 163–165].
//!
//! Answering has two parts. [`Engine::answer`] is the reply itself, and is
//! quick. [`Engine::digest`] is what the input does to the mind afterwards:
//! its messages settle in Fink's layer and the concepts it named set the
//! oscillators swinging (the thinking, which carries on into the next
//! reply). In Fink's formulation B neither moves a concept's position nor
//! changes a link, so the reply is the same whether it is read before or
//! after the digesting.

use crate::activation::{rank, spread, Spread, SpreadParams};
use crate::amg::{generate, AmgOption, AmgParams};
use crate::engine::{Engine, LoggedMessage, Source};
use crate::grammar::Token;
use crate::messages::{parse, Message};
use crate::space::{signed_sqrt, Points};
use crate::text::{sentences, Tokenizer, Voice, SELF};
use regex::Regex;
use std::sync::OnceLock;

/// Everything about one answer, for display and animation.
#[derive(Clone, Debug, Default)]
pub struct Reply {
    /// The text to show.
    pub text: String,
    /// Activation cycle by cycle (for "watch it think").
    pub spread: Option<Spread>,
    /// Selected concepts with their activation, in rank order.
    pub selected: Vec<(u32, f32)>,
    /// Activation-weighted centroid of the selected concepts.
    pub centroid: Option<Vec<f64>>,
    /// Messages in the input (applied as forces when the input is digested).
    pub messages: Vec<LoggedMessage>,
    /// Positions before the input moved concepts (for animating motion).
    pub before: Option<Points>,
    /// Concepts named by a `move`/`test` command: X, Y and the message.
    pub highlight: Vec<u32>,
}

/// What an input still has to do to the mind once it is answered (see
/// [`Engine::digest`]).
#[derive(Clone, Debug, Default)]
pub struct Digest {
    /// Messages to settle in Fink's layer.
    pub messages: Vec<Message>,
    /// Concepts the input named: they set the oscillators swinging.
    pub named: Vec<u32>,
    /// The engine a `test` command already moved, if it did.
    pub moved: Option<Engine>,
}

fn reported_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)^\s*(?P<who>[\p{L}][\p{L}'\- ]{0,30}?)\s+(?:says|said|tells me|told me|thinks|thought)\s+(?:that\s+)?(?P<what>.+)$")
            .expect("regex")
    })
}

/// "Mom says I am brave" → (`Some("Mom")`, "I am brave"); anything else is
/// the user's own words.
pub fn reported(sentence: &str) -> (Option<&str>, &str) {
    match reported_regex().captures(sentence) {
        Some(c) => {
            let (who, what) = (c.name("who").expect("who"), c.name("what").expect("what"));
            (Some(who.as_str().trim()), &sentence[what.start()..])
        }
        None => (None, sentence),
    }
}

fn command_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^\s*(move|test)\s+(.+?)\s+toward\s+(.+?)\s*[.!]?\s*$").expect("regex"))
}

impl Engine {
    /// Answer an input and digest it: the reply, and the engine after it
    /// (messages settled, the thought swinging), if anything changed.
    pub fn respond(&self, input: &str) -> (Reply, Option<Engine>) {
        let (reply, digest) = self.answer(input);
        let moved = digest.map(|d| self.digest(&d));
        (reply, moved)
    }

    /// The reply to an input, and what the input still has to do to the
    /// mind ([`Engine::digest`]; `None` when it does nothing).
    pub fn answer(&self, input: &str) -> (Reply, Option<Digest>) {
        if self.is_empty() {
            let text = "I have not learned anything yet. Load some training text in Settings.".to_string();
            return (Reply { text, ..Reply::default() }, None);
        }
        if let Some(c) = command_regex().captures(input) {
            let test = c[1].eq_ignore_ascii_case("test");
            let (reply, moved) = self.strategy(&c[2], &c[3], test);
            return (reply, moved.map(|m| Digest { moved: Some(m), ..Digest::default() }));
        }
        let tok = Tokenizer::new(self.config());
        let messages: Vec<Message> = sentences(input)
            .iter()
            .filter_map(|s| {
                let (speaker, said) = reported(s);
                // "I think …" is the user's own message, not reported speech.
                let first_person =
                    |w: &&str| self.config().first_person.iter().any(|f| f.eq_ignore_ascii_case(w.trim()));
                let speaker = speaker.filter(|w| !first_person(w));
                let voice = if speaker.is_some() { Voice::Reported } else { Voice::Author };
                let msg = parse(said, voice, &tok, self.vocab(), self.config())?;
                Some(Message { speaker: speaker.map(str::to_string), ..msg })
            })
            .collect();
        let mut reply = self.reply(input);
        reply.messages = messages.iter().map(|m| LoggedMessage { message: m.clone(), source: Source::Chat }).collect();
        let named = self.named(input);
        let thinks = self.config().fink.enabled && self.config().fink.think_cycles > 0.0 && !named.is_empty();
        let digest = (!messages.is_empty() || thinks).then_some(Digest { messages, named, moved: None });
        (reply, digest)
    }

    /// What an input does to the mind after the reply: its messages settle
    /// in Fink's layer, then the concepts it named swing for
    /// `fink.think_cycles` cycles. The swinging carries on into the next reply.
    pub fn digest(&self, d: &Digest) -> Engine {
        let base = d.moved.as_ref().unwrap_or(self);
        let settled = if d.messages.is_empty() { None } else { Some(base.apply_messages(&d.messages)) };
        let base = settled.as_ref().unwrap_or(base);
        match base.thought_with_state(&d.named).2 {
            Some(after) => base.after_thought(after),
            None => base.clone(),
        }
    }

    /// The concepts an input names, in order, each once.
    fn named(&self, input: &str) -> Vec<u32> {
        let tok = Tokenizer::new(self.config());
        let mut ids: Vec<u32> = Vec::new();
        for id in self.vocab().encode(&tok.tokenize(input, true)) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    /// Spread activation from the query and say what lights up.
    pub fn reply(&self, input: &str) -> Reply {
        let cfg = self.config();
        let ids = self.named(input);
        if ids.is_empty() {
            let text = "None of those words are in my vocabulary yet. Try words from the training text.".to_string();
            return Reply { text, ..Reply::default() };
        }
        let s = spread(self.links(), &ids, &SpreadParams::from_config(cfg));
        let a = s.last();
        let selected: Vec<(u32, f32)> = rank(&s)
            .into_iter()
            .filter(|&i| a[i as usize] as f64 > cfg.activation_threshold)
            .take(cfg.top_k)
            .map(|i| (i, a[i as usize]))
            .collect();
        let centroid = self.activation_centroid(&selected);
        let text = self.say(&selected, &ids, a, centroid.as_deref()).unwrap_or_else(|| self.no_own_words());
        Reply { text, spread: Some(s), selected, centroid, ..Reply::default() }
    }

    /// Say the thought in Annie's own words ([`crate::grammar`]): build
    /// sentences from the lit concepts and the grammar neurons, keep those
    /// that say the most asked-about concepts, and of the `speak_choices`
    /// most fluent choose by Woelfel's rule, the one closest to the thought
    /// and to the self. If an asked-about concept is left unsaid, a second
    /// sentence runs on from the first and says it.
    fn say(&self, selected: &[(u32, f32)], asked: &[u32], a: &[f32], centroid: Option<&[f64]>) -> Option<String> {
        let me = self.vocab().self_id();
        let mut thought: Vec<(u32, f32)> = selected.iter().copied().filter(|&(c, _)| Some(c) != me).collect();
        for &c in asked {
            if Some(c) != me && !thought.iter().any(|&(t, _)| t == c) {
                thought.push((c, a.get(c as usize).copied().unwrap_or(0.0).max(f32::EPSILON)));
            }
        }
        let g = &self.model().grammar;
        let first = self.sentence(&thought, asked, &[], centroid)?;
        let mut text = g.render(&first, self.vocab());
        // A second sentence, running on from the first, says what was asked
        // about and the first left out.
        let rest: Vec<(u32, f32)> = thought.iter().copied().filter(|(c, _)| !first.contains(c)).collect();
        let wanted: Vec<u32> = asked.iter().copied().filter(|c| Some(*c) != me && !first.contains(c)).collect();
        if !wanted.is_empty() {
            if let Some(second) = self.sentence(&rest, &wanted, &first, centroid) {
                text.push(' ');
                text.push_str(&g.render(&second, self.vocab()));
            }
        }
        Some(text)
    }

    /// One sentence for a thought, chosen by the self rule among the most
    /// fluent that say the most of `asked`, running on from `before`.
    fn sentence(
        &self,
        thought: &[(u32, f32)],
        asked: &[u32],
        before: &[Token],
        centroid: Option<&[f64]>,
    ) -> Option<Vec<Token>> {
        let cfg = self.config();
        let g = &self.model().grammar;
        let me = self.vocab().self_id();
        let params = crate::grammar::SpeakParams {
            focus: cfg.speak_focus,
            beam: cfg.speak_beam,
            min_words: cfg.speak_min_words,
            max_words: cfg.speak_max_words,
        };
        let spoken = g.speak(thought, asked, before, &params);
        let most = spoken.first()?.covered;
        let choices = spoken.iter().take_while(|s| s.covered == most).take(cfg.speak_choices);
        let cur = &self.dynamics().current;
        // Signed distances on every axis (imaginary axes subtract).
        let fit = |concepts: &[u32]| -> f64 {
            let (Some(q), false) = (centroid, concepts.is_empty()) else { return 0.0 };
            let c = crate::index::centroid(concepts, cur);
            let to = |p: &[f64]| signed_sqrt(cur.dist2_between(&c, p));
            let to_self = me.filter(|&i| (i as usize) < cur.n()).map_or(0.0, |i| to(cur.row(i as usize)));
            to(q) + cfg.self_weight * to_self
        };
        let best = choices.min_by(|x, y| fit(&x.concepts).total_cmp(&fit(&y.concepts)))?;
        Some(best.tokens.clone())
    }

    fn no_own_words(&self) -> String {
        if self.model().grammar.is_empty() {
            "I have not heard any sentences yet, so I have no grammar to speak with.".to_string()
        } else {
            "I cannot put these thoughts into a sentence yet.".to_string()
        }
    }

    /// Activation-weighted mean of the selected concepts' current positions
    /// (every axis).
    pub fn activation_centroid(&self, selected: &[(u32, f32)]) -> Option<Vec<f64>> {
        let cur = &self.dynamics().current;
        let total: f64 = selected.iter().map(|&(_, a)| a as f64).sum();
        if selected.is_empty() || total <= 0.0 {
            return None;
        }
        let mut c = vec![0.0; cur.dims()];
        for &(i, a) in selected {
            for (ck, x) in c.iter_mut().zip(cur.row(i as usize)) {
                *ck += a as f64 * x / total;
            }
        }
        Some(c)
    }

    /// Resolve a phrase from a command to a concept.
    fn concept(&self, phrase: &str) -> Option<u32> {
        if phrase.trim().eq_ignore_ascii_case("self") {
            return self.vocab().id(SELF);
        }
        let tok = Tokenizer::new(self.config());
        self.vocab().encode(&tok.tokenize(phrase, true)).first().copied()
    }

    /// The best messages that move concept `x` toward `y` (AMG).
    pub fn strategies(&self, x: u32, y: u32) -> Vec<AmgOption> {
        let cfg = self.config();
        let params = AmgParams { max_concepts: cfg.amg_max_concepts, candidates: cfg.amg_candidates, tol: 1e-9 };
        generate(self.signed_points(), &self.dynamics().mass, x as usize, y as usize, &params)
    }

    /// `move X toward Y` and `test X toward Y`.
    fn strategy(&self, x: &str, y: &str, test: bool) -> (Reply, Option<Engine>) {
        let (Some(xi), Some(yi)) = (self.concept(x), self.concept(y)) else {
            let text = "Both strategy concepts must be in the training vocabulary.".to_string();
            return (Reply { text, ..Reply::default() }, None);
        };
        let (xw, yw) = (self.vocab().word(xi), self.vocab().word(yi));
        let options = self.strategies(xi, yi);
        let points = self.signed_points();
        let Some(best) = options.first() else {
            let target = points.dist2(xi as usize, yi as usize);
            let text = if target <= 0.0 && points.imag_dims() > 0 {
                format!(
                    "No message moves {xw} toward {yw} in this space: {yw} lies an imaginary (or null) distance                      from {xw} (d² = {target:.3}), so the signed angle to it is undefined. The imaginary axes are                      kept, so there is no real-axes-only answer."
                )
            } else {
                format!("No combination of concepts moves {xw} toward {yw} in this space.")
            };
            return (Reply { text, ..Reply::default() }, None);
        };
        let names = |o: &AmgOption| o.concepts.iter().map(|&c| self.vocab().word(c)).collect::<Vec<_>>().join(" + ");
        let mut highlight = vec![xi, yi];
        highlight.extend(&best.concepts);
        let mut text = format!(
            "To move {xw} toward {yw}, pair {xw} with: {}.\nAngle to target {:.3}° · closest approach {:.3} · {:.1}% of advocated change needed.",
            names(best),
            best.angle,
            best.closest,
            best.percent
        );
        for alt in options.iter().skip(1).take(2) {
            text.push_str(&format!("\nAlternative: {} ({:.3}°)", names(alt), alt.angle));
        }
        if !test {
            return (Reply { text, highlight, ..Reply::default() }, None);
        }
        let cfg = self.config();
        let mut state = self.state().clone();
        let mut concepts = vec![xi];
        concepts.extend(&best.concepts);
        state.dynamics.velocity.data.fill(0.0);
        state.dynamics.converge(&concepts, cfg.message_force, &self.model().w, cfg.elasticity);
        state.dynamics.move_to_destination(cfg.time_step);
        state.free.extend(concepts.iter().map(|&c| self.vocab().word(c).to_string()));
        let moved = self.with_state(state);
        let before = self.dynamics().current.row(xi as usize);
        let after = moved.dynamics().current.row(xi as usize);
        let delta: Vec<f64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        let distance = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
        text.push_str(&format!("\nApplied the message. {xw} moved {distance:.3} units."));
        text.push_str(&format!("\nPredicted-vs-observed angle: {}", observed_angle(&best.predicted, &delta, points)));
        let reply = Reply { text, before: Some(self.dynamics().current.clone()), highlight, ..Reply::default() };
        (reply, Some(moved))
    }
}

/// Angle between the predicted vector and the observed displacement, under
/// the signed metric on every axis (eq. 9.14). Undefined when either vector
/// is null or the cosine leaves [−1, 1]; then it says so.
fn observed_angle(predicted: &[f64], delta: &[f64], pts: &Points) -> String {
    if delta.iter().all(|x| x.abs() < 1e-12) {
        return "undefined (no motion)".to_string();
    }
    let (pp, dd, pd) = (pts.dot(predicted, predicted), pts.dot(delta, delta), pts.dot(predicted, delta));
    if pp <= 1e-12 || dd <= 1e-24 {
        return "undefined in this curved space (a null or imaginary displacement)".to_string();
    }
    let cos = pd / (pp * dd).sqrt();
    if cos.abs() > 1.0 + 1e-9 {
        return "undefined in this curved space (|cos| > 1)".to_string();
    }
    format!("{:.3}°", cos.clamp(-1.0, 1.0).acos().to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reported_speech() {
        assert_eq!(reported("Mom says I am brave"), (Some("Mom"), "I am brave"));
        assert_eq!(reported("my teacher told me that you are lazy"), (Some("my teacher"), "you are lazy"));
        assert_eq!(reported("Stars are lanterns"), (None, "Stars are lanterns"));
    }

    #[test]
    fn command_pattern() {
        let c = command_regex().captures("Move Learning toward knowledge.").unwrap();
        assert_eq!((&c[1], &c[2], &c[3]), ("Move", "Learning", "knowledge"));
        assert!(command_regex().captures("moving on").is_none());
    }
}
