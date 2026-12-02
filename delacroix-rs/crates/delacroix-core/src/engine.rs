//! The engine: everything learned from the text, as one immutable snapshot.
//!
//! Training returns a *new* [`Engine`]; the GUI swaps it in atomically. The
//! large learned parts live in an `Arc<Model>`, so a snapshot whose concepts
//! merely moved (after a message) is cheap to make.

use crate::cluster::Merge;
use crate::config::{Config, ConfigError};
use crate::docs::{Document, Tag};
use crate::dynamics::Dynamics;
use crate::hebb::{train_links, train_order};
use crate::mat::Mat32;
use crate::messages::{self, Kind, Message};
use crate::space::{self, Coords, Points, Space, SpaceError};
use crate::style::{self, Skeleton};
use crate::text::{sentences, Tokenizer, Voice};
use crate::vocab::Vocab;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use thiserror::Error;

/// Why training failed.
#[derive(Debug, Error, PartialEq)]
pub enum EngineError {
    /// The configuration is invalid.
    #[error("invalid configuration: {0}")]
    Config(#[from] ConfigError),
    /// The Galileo space could not be computed.
    #[error("{0}")]
    Space(#[from] SpaceError),
    /// Inconsistent inputs (e.g. coordinates that do not match the words).
    #[error("{0}")]
    Invalid(String),
}

/// One sentence of the training text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sentence {
    /// The sentence as written.
    pub text: String,
    /// Is it the user's own writing?
    pub author: bool,
    /// The significant other who said it, if any.
    #[serde(default)]
    pub speaker: Option<String>,
    /// Its concepts (unique, in order of appearance).
    pub concepts: Vec<u32>,
}

/// Where a logged message came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// Parsed from training text.
    Text,
    /// Typed in the conversation (applied as a force).
    Chat,
    /// Historical self-message stored by version 7.
    Feedback,
}

/// A message in the log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoggedMessage {
    /// The parsed message.
    pub message: Message,
    /// Text or chat.
    pub source: Source,
}

/// How far a concept moved between two trainings, measured without rotating
/// either map: the change in its signed distances to the concepts both maps
/// share (see [`crate::compare`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Motion {
    /// The concept.
    pub word: String,
    /// Root-mean-square change of its distances to the other shared concepts.
    pub rms: f64,
    /// Mean change: positive when it moved away from the others on average.
    pub mean: f64,
    /// The concept whose distance to it changed most, and by how much.
    pub most: Option<(String, f64)>,
    /// Was it named in a chat message since the previous training?
    pub free: bool,
}

/// Everything learned from the training text.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// The configuration used.
    pub config: Config,
    /// The training documents.
    pub documents: Vec<Document>,
    /// The neurons.
    pub vocab: Vocab,
    /// Symmetric association links, each concept's measured self-link on the
    /// diagonal (its squared vector length).
    pub w: Mat32,
    /// Forward (word order) links.
    pub f: Mat32,
    /// The reading step at which each link was last strengthened (`n × n`;
    /// its recency on the network's own clock).
    #[serde(default)]
    pub last_fired: Vec<u32>,
    /// Reading steps in all (the clock when reading ended).
    #[serde(default)]
    pub read_steps: u32,
    /// The Galileo space.
    pub space: Space,
    /// Per-concept triangle-inequality violations.
    pub inconsistency: Vec<f64>,
    /// How exactly the coordinates rebuild the measured distances.
    pub roundtrip: crate::space::RoundTrip,
    /// Dendrogram merges.
    pub merges: Vec<Merge>,
    /// Every sentence.
    pub sentences: Vec<Sentence>,
    /// Sentence skeletons learned from the training text and the chat.
    pub skeletons: Vec<Skeleton>,
    /// Word order with the small words kept: grammar neurons and counted
    /// transitions, learned from the training text and the chat.
    pub grammar: crate::grammar::Grammar,
    /// Fink's layer as the map builds it (springs, rest lengths, centred
    /// scalar products), built once per map and keyed by the anchoring
    /// stiffness it was built with; every reply starts from a copy.
    #[serde(skip)]
    pub mind_base: MindCache,
}

/// The cache behind [`Model::mind_base`]: derived from the model, so it is
/// neither saved nor compared.
#[derive(Clone, Debug, Default)]
pub struct MindCache(std::sync::OnceLock<(f64, Arc<crate::fink::Mind>)>);

impl PartialEq for MindCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The part of the engine that messages change.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// Positions, velocities, masses.
    pub dynamics: Dynamics,
    /// Displacement of each concept since the previous training.
    pub motion: Vec<Motion>,
    /// Concepts that did not exist before the last training.
    pub new_words: Vec<String>,
    /// Parsed messages (text and chat).
    pub messages: Vec<LoggedMessage>,
    /// Concepts named in chat messages since the last training.
    pub free: BTreeSet<String>,
    /// Mass added by "remains the same" in chat.
    pub extra_mass: BTreeMap<String, f64>,
    /// How each significant other's labels pulled the self point.
    pub influences: Vec<crate::beliefs::Influence>,
    /// Fink's layer: the message springs added since training.
    #[serde(default)]
    pub springs: Vec<crate::fink::Spring>,
    /// Fink's layer: the network's clock, in cycles (0: not started).
    #[serde(default)]
    pub clock: f64,
    /// Fink's layer: how each settling ended.
    #[serde(default)]
    pub settlings: Vec<SettlingReport>,
    /// Fink's layer, formulation B: each concept's oscillator (activator,
    /// inhibitor) as the last thought left it; empty at rest.
    #[serde(default)]
    pub osc: Vec<[f64; 2]>,
}

/// How one settling of Fink's layer ended (see [`crate::fink::Outcome`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettlingReport {
    /// "damping", "oscillation death" or "still swinging".
    pub ended_by: String,
    /// Cycles it took.
    pub cycles: f64,
    /// Cognitive responses fired.
    pub responses: usize,
    /// The two camps of an oscillation-death split (words).
    pub camps: Option<[Vec<String>; 2]>,
}

/// An immutable snapshot of everything Delacroix knows.
#[derive(Clone, Debug)]
pub struct Engine {
    model: Arc<Model>,
    state: State,
    links: Arc<Mat32>,
}

/// A progress callback: fraction done and a short description.
pub type Progress<'a> = &'a dyn Fn(f32, &str);

impl Engine {
    /// An engine that knows nothing yet.
    pub fn new(config: Config) -> Engine {
        Engine::assemble(Model { config, ..Model::default() }, State::default())
    }

    /// Build from parts (used when loading state).
    pub fn assemble(model: Model, state: State) -> Engine {
        let links = match model.config.spread_links {
            crate::config::SpreadLinks::Centred => space::centred_links(&model.w),
            crate::config::SpreadLinks::Raw => {
                // A neuron does not feed itself while spreading (Pony's `cycle`).
                Mat32::from_fn(model.w.n(), |i, j| if i == j { 0.0 } else { model.w.get(i, j) })
            }
        };
        Engine { model: Arc::new(model), state, links: Arc::new(links) }
    }

    /// Learn from documents. `previous` is used to report each concept's
    /// motion (change of its distances; the new map is never rotated onto
    /// the old one) and to carry chat messages and masses forward.
    pub fn train(
        documents: Vec<Document>,
        config: Config,
        previous: Option<&Engine>,
        progress: Progress,
    ) -> Result<Engine, EngineError> {
        config.validate()?;
        let tok = Tokenizer::new(&config);
        progress(0.02, "Reading the text");
        let Reading { vocab, streams, sentence_ids } = read(&documents, &config);
        let n = vocab.len();
        // Word order is learned from the training text and the chat; what
        // significant others say only moves the self point.
        let ordered: Vec<&[i32]> =
            streams.iter().zip(&documents).filter(|(_, d)| d.teaches_style()).map(|(s, _)| s.as_slice()).collect();
        progress(0.1, "Firing together, wiring together");
        let (learned, f) =
            rayon::join(|| train_links(&streams, &sentence_ids, n, &config), || train_order(&ordered, n, &config));
        let crate::hebb::Links { s: links, last: last_fired, steps: read_steps } = learned;
        let w = Mat32::from_vec(n, links.iter().map(|&x| x as f32).collect()).expect("n × n");
        progress(0.45, "Measuring the Galileo space");
        let d2 = space::squared_distances_by(&links, n, config.criterion_distance, config.distance);
        let space = Space::from_squared(&d2, n, config.eigen_tolerance)?;
        let roundtrip = space.round_trip(&d2);
        progress(0.7, "Clusters and inconsistency");
        let sigma: Vec<f64> = d2.iter().map(|&x| space::signed_sqrt(x)).collect();
        let tol = config.eigen_tolerance * config.criterion_distance;
        let (inconsistency, merges) = rayon::join(
            || space::inconsistency(&sigma, n, tol),
            || crate::cluster::cluster_dissimilarity(&sigma, n, config.linkage),
        );
        progress(0.85, "Sentences, style and messages");
        let sentences = split_sentences(&documents, &tok, &vocab);
        // Sentence skeletons come from the training text (and the chat).
        let style_text = sentences.iter().filter(|s| s.speaker.is_none()).map(|s| s.text.as_str());
        let skeletons = style::learn(style_text, &tok, config.max_slots);
        let heard = documents.iter().filter(|d| d.teaches_style()).map(|d| (d.text.as_str(), d.tag.voice()));
        let grammar = crate::grammar::Grammar::learn(heard, &tok, &vocab);
        let text_messages: Vec<Message> = sentences
            .iter()
            .filter_map(|s| {
                let voice = match (s.author, &s.speaker) {
                    (true, _) => Voice::Author,
                    (false, Some(_)) => Voice::Other,
                    (false, None) => Voice::Text,
                };
                let msg = messages::parse(&s.text, voice, &tok, &vocab, &config)?;
                Some(Message { speaker: s.speaker.clone(), ..msg })
            })
            .collect();
        let significance = significance_of(&documents);
        let model = Model {
            config,
            documents,
            vocab,
            w,
            f,
            last_fired,
            read_steps,
            space,
            inconsistency,
            roundtrip,
            merges,
            sentences,
            skeletons,
            grammar,
            mind_base: Default::default(),
        };
        progress(0.95, "Settling the concepts");
        let state =
            crate::retrain::carry_over(&model, previous.filter(|p| !p.is_empty()), text_messages, &significance);
        progress(1.0, "Done");
        Ok(Engine::assemble(model, state))
    }

    /// An engine with a known layout and no text, for experiments and tests:
    /// concepts at the given real and imaginary coordinates, masses all 1.
    pub fn with_layout(config: Config, words: &[&str], real: Coords, imag: Coords) -> Result<Engine, EngineError> {
        config.validate()?;
        if real.n != words.len() || imag.n != words.len() {
            return Err(EngineError::Invalid("one coordinate row per word is needed".into()));
        }
        let n = words.len();
        let vocab = Vocab::from_parts(words.iter().map(|w| w.to_string()).collect(), vec![0; n]);
        let mut eigenvalues = vec![0.0; n];
        eigenvalues.iter_mut().take(real.dims).for_each(|x| *x = 1.0);
        eigenvalues.iter_mut().rev().take(imag.dims).for_each(|x| *x = -1.0);
        let space = Space { eigenvalues, real, imag };
        let model = Model {
            config,
            vocab,
            w: Mat32::zeros(n),
            f: Mat32::zeros(n),
            space,
            inconsistency: vec![0.0; n],
            ..Model::default()
        };
        let state = State { dynamics: Dynamics::new(model.space.points(), vec![1.0; n]), ..State::default() };
        Ok(Engine::assemble(model, state))
    }

    /// A copy with a new state (positions moved by messages).
    /// A copy with other settings, keeping everything learned. Meant for the
    /// settings that need no retraining (Fink's layer, the feedback loop,
    /// replies); the map is not measured again.
    pub fn with_config(&self, config: Config) -> Engine {
        let model = Model { config, ..(*self.model).clone() };
        Engine::assemble(model, self.state.clone())
    }

    pub(crate) fn with_state(&self, state: State) -> Engine {
        Engine { model: Arc::clone(&self.model), state, links: Arc::clone(&self.links) }
    }

    /// Has nothing been learned yet?
    pub fn is_empty(&self) -> bool {
        self.model.vocab.is_empty()
    }
    /// The learned model.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// The links a thought spreads through (see
    /// [`SpreadLinks`](crate::config::SpreadLinks)).
    pub fn links(&self) -> &Mat32 {
        &self.links
    }
    /// The message-driven state.
    pub fn state(&self) -> &State {
        &self.state
    }
    /// The configuration.
    pub fn config(&self) -> &Config {
        &self.model.config
    }
    /// The neurons.
    pub fn vocab(&self) -> &Vocab {
        &self.model.vocab
    }
    /// Concept dynamics (current positions, masses).
    pub fn dynamics(&self) -> &Dynamics {
        &self.state.dynamics
    }
    /// Warp factor of the space.
    pub fn warp(&self) -> f64 {
        self.model.space.warp()
    }

    /// Current positions on every axis, with the space's signature.
    pub fn signed_points(&self) -> &Points {
        &self.state.dynamics.current
    }

    /// Apply chat messages as forces, then settle. Returns the new snapshot.
    pub fn apply_messages(&self, msgs: &[Message]) -> Engine {
        self.apply_messages_from(msgs, Source::Chat)
    }

    /// The directional (skew) part of the word-order links, with the flow
    /// arrow measured on the current positions (see [`crate::direction`]).
    pub fn direction(&self, top: usize) -> crate::direction::Direction {
        crate::direction::analyze(&self.model.f, &self.state.dynamics.current, top)
    }

    /// Measured distance between two concepts in the Galileo space (every
    /// axis, real and imaginary) as a signed distance `sign(d²)·√|d²|`: a
    /// negative value is an imaginary distance. `None` if a word is not a concept.
    pub fn pair_distance(&self, a: &str, b: &str) -> Option<f64> {
        let id = |w: &str| self.vocab().id(&w.trim().to_lowercase()).or_else(|| self.vocab().id(w.trim()));
        let (i, j) = (id(a)? as usize, id(b)? as usize);
        let s = &self.model.space;
        (i < s.n() && j < s.n()).then(|| space::signed_sqrt(s.dist2(i, j)))
    }

    /// Fink's layer for this engine: the Galileo positions on every axis,
    /// masses `√S(i,i)`, every link as an anchoring spring (stiffness from
    /// the measured link and its recency), the message springs added since
    /// training, and the current positions.
    pub fn mind(&self) -> crate::fink::Mind {
        let m = &self.model;
        let n = m.vocab.len();
        let clock = self.state.clock.max(m.read_steps as f64);
        let mut mind = (*self.mind_base()).clone();
        mind.clock = clock;
        // Stored message springs come back without their kick: the kick was
        // given once, when the message arrived, and lives on in `state.osc`.
        let resting = mind.osc.clone();
        for s in &self.state.springs {
            mind.add_message(s.a, s.b, s.rest2, s.strength);
            if let Some(added) = mind.springs.last_mut() {
                added.last = s.last;
                added.measured = s.measured;
            }
        }
        mind.osc = resting;
        let cur = &self.state.dynamics.current;
        if cur.n() == n && cur.dims() == mind.at.dims() {
            mind.at = cur.clone();
            let v = &self.state.dynamics.velocity;
            if v.n == n && v.dims == mind.at.dims() {
                mind.velocity = v.clone();
            }
        }
        if self.state.osc.len() == n {
            mind.osc = self.state.osc.clone();
        }
        for (k, extra) in self.state.extra_mass.iter() {
            if let Some(i) = m.vocab.id(k) {
                mind.mass[i as usize] += extra;
            }
        }
        mind
    }

    /// The map's part of Fink's layer, built once per map (see
    /// [`Model::mind_base`]).
    pub fn mind_base(&self) -> Arc<crate::fink::Mind> {
        let m = &self.model;
        let stiffness = self.config().fink.stiffness;
        let build = || {
            let n = m.vocab.len();
            let links: Vec<f64> = m.w.data().iter().map(|&x| x as f64).collect();
            let last = if m.last_fired.len() == n * n { m.last_fired.clone() } else { vec![m.read_steps; n * n] };
            let cfg = crate::fink::FinkConfig { stiffness, ..self.config().fink.clone() };
            let clock = m.read_steps as f64;
            Arc::new(crate::fink::Mind::new(m.space.points(), &links, &last, clock, m.config.criterion_distance, &cfg))
        };
        match m.mind_base.0.get() {
            Some((k, base)) if *k == stiffness => Arc::clone(base),
            Some(_) => build(),
            None => Arc::clone(&m.mind_base.0.get_or_init(|| (stiffness, build())).1),
        }
    }

    /// A message's springs in Fink's layer: `(a, b, rest², stiffness)`. The
    /// stiffness is `κ_m · force · credibility`, where credibility emerges
    /// from what was learned (the speaker's link to `SELF`; see
    /// [`crate::fink::credibility`]). "A is B" implies rest length 0; "A is
    /// not B" twice the current distance; a label pulls `SELF` to the labels.
    pub fn message_springs(&self, msg: &Message, mind: &crate::fink::Mind) -> Vec<(u32, u32, f64, f64)> {
        let v = self.vocab();
        let n = v.len();
        let ids = |words: &[String]| words.iter().filter_map(|x| v.id(x)).collect::<Vec<u32>>();
        let (subjects, objects) = (ids(&msg.subjects), ids(&msg.objects));
        let me = v.self_id();
        let speaker = msg.speaker.as_deref().and_then(|s| v.id(&crate::text::normalize(s.trim())));
        let w = &self.model.w;
        let cred = crate::fink::credibility(
            |i, j| w.get(i, j) as f64,
            n,
            speaker.or(if msg.speaker.is_some() { None } else { me }),
            me,
        );
        let cred = if msg.speaker.is_some() && speaker.is_none() { 0.0 } else { cred };
        let k = self.config().fink.message_stiffness * msg.force * cred;
        let mut out = Vec::new();
        let pair = |a: u32, b: u32, out: &mut Vec<(u32, u32, f64, f64)>| {
            if a == b {
                return;
            }
            let now = mind.at.dist2(a as usize, b as usize);
            let rest2 = if msg.kind == Kind::Negation { 4.0 * now.abs() } else { 0.0 };
            out.push((a, b, rest2, k));
        };
        if let (true, Some(me)) = (msg.is_label(), me) {
            for &c in subjects.iter().chain(&objects).filter(|&&c| c != me) {
                pair(me, c, &mut out);
            }
            return out;
        }
        for &a in &subjects {
            for &b in &objects {
                pair(a, b, &mut out);
            }
        }
        out
    }

    /// Apply messages as forces, logging where they came from.
    pub fn apply_messages_from(&self, msgs: &[Message], source: Source) -> Engine {
        if self.config().fink.enabled && !self.is_empty() {
            return self.apply_messages_fink(msgs, source);
        }
        let mut state = self.state.clone();
        let cfg = self.config();
        state.dynamics.velocity.data.fill(0.0);
        for m in msgs {
            messages::apply(m, self.vocab(), &mut state.dynamics);
            if m.kind == Kind::Remains {
                for s in &m.subjects {
                    *state.extra_mass.entry(s.clone()).or_insert(0.0) += m.force;
                }
            }
            state.free.extend(m.concepts());
            state.messages.push(LoggedMessage { message: m.clone(), source });
        }
        state.dynamics.move_to_destination(&self.model.w, cfg.elasticity);
        self.with_state(state)
    }
}

/// What reading the documents gives before any learning: the neurons, each
/// document as a stream of neuron ids (`-1` for words cut by the cap), and
/// the sentence each word was read in.
pub struct Reading {
    /// The neurons.
    pub vocab: Vocab,
    /// One stream of neuron ids per document.
    pub streams: Vec<Vec<i32>>,
    /// `sentence_ids[d][t]`: the sentence of word `t` of document `d`.
    pub sentence_ids: Vec<Vec<u32>>,
}

/// Read documents into neuron streams (see [`Reading`]).
pub fn read(documents: &[Document], config: &Config) -> Reading {
    let tok = Tokenizer::new(config);
    // A significant other is a concept too: they fire with everything they
    // say (the speaker's name opens each of their sentences), so their link
    // to SELF is learned like any other link.
    let speaker = |d: &Document| (d.tag == Tag::Other).then(|| crate::text::normalize(d.speaker()));
    let (tokens, sentence_ids): (Vec<Vec<String>>, Vec<Vec<u32>>) = documents
        .par_iter()
        .map(|d| {
            let (mut toks, mut ids) = (Vec::new(), Vec::new());
            let who = speaker(d);
            for (k, sentence) in sentences(&d.text).iter().enumerate() {
                if let Some(w) = &who {
                    toks.push(w.clone());
                    ids.push(k as u32);
                }
                for t in tok.tokenize_in(sentence, d.tag.voice()) {
                    toks.push(t);
                    ids.push(k as u32);
                }
            }
            (toks, ids)
        })
        .unzip();
    let mut pinned = tok.included();
    pinned.extend(documents.iter().filter_map(speaker));
    let vocab = Vocab::build(&tokens, config.max_neurons, &pinned);
    let streams = tokens.iter().map(|t| vocab.stream(t)).collect();
    Reading { vocab, streams, sentence_ids }
}

impl Engine {
    /// Messages through Fink's layer: each adds message springs, then the
    /// layer swings until it settles; the record says what ended it.
    fn apply_messages_fink(&self, msgs: &[Message], source: Source) -> Engine {
        let mut state = self.state.clone();
        // Cognitive responses, when on, fire at the peaks of tension (Fink's resonance).
        let cfg = crate::fink::FinkConfig { ..self.config().fink.clone() };
        let mut mind = self.mind();
        let mut watch: Vec<u32> = Vec::new();
        for m in msgs {
            if m.kind == Kind::Remains {
                for s in &m.subjects {
                    *state.extra_mass.entry(s.clone()).or_insert(0.0) += m.force;
                    if let Some(i) = self.vocab().id(s) {
                        mind.mass[i as usize] += m.force;
                    }
                }
            }
            for (a, b, rest2, k) in self.message_springs(m, &mind) {
                if k > 0.0 {
                    mind.add_message(a, b, rest2, k);
                    for c in [a, b] {
                        if !watch.contains(&c) {
                            watch.push(c);
                        }
                    }
                }
            }
            state.free.extend(m.concepts());
            state.messages.push(LoggedMessage { message: m.clone(), source });
        }
        if !watch.is_empty() {
            let settling = mind.settle(&watch, &cfg);
            let word = |i: &u32| self.vocab().word(*i).to_string();
            let (ended_by, camps) = match &settling.outcome {
                crate::fink::Outcome::Damped => ("damping", None),
                crate::fink::Outcome::OscillationDeath { camps } => (
                    "oscillation death",
                    Some([camps[0].iter().map(word).collect(), camps[1].iter().map(word).collect()]),
                ),
                crate::fink::Outcome::Swinging => ("still swinging", None),
            };
            state.settlings.push(SettlingReport {
                ended_by: ended_by.to_string(),
                cycles: settling.cycles,
                responses: settling.responses,
                camps,
            });
        }
        state.springs = mind.springs.iter().filter(|s| s.kind == crate::fink::SpringKind::Message).cloned().collect();
        state.clock = mind.clock;
        state.osc = mind.osc.clone();
        if cfg.formulation == crate::fink::Formulation::Springs {
            state.dynamics.current = mind.at.clone();
            state.dynamics.velocity = Coords::zeros(mind.n(), mind.at.dims());
        }
        self.with_state(state)
    }

    /// Think about a query in Fink's layer: its concepts swing for
    /// `fink.think_cycles` cycles and each concept's share of the swinging
    /// (0–1) says how much it is in play. Empty when the layer is off or
    /// `think_cycles` is 0. Cognitive responses, when on, fire at the swings'
    /// peaks of tension.
    pub fn think(&self, concepts: &[u32]) -> Vec<f32> {
        self.thinking(concepts).0
    }

    /// [`Engine::think`], also returning how many cognitive responses fired
    /// at peaks of tension while thinking (0 when the feedback loop is off).
    pub fn thinking(&self, concepts: &[u32]) -> (Vec<f32>, usize) {
        let (play, responses, _) = self.thought_with_state(concepts);
        (play, responses)
    }

    /// Think, and return the state the swinging leaves behind (so the next
    /// thought starts from it).
    pub fn thought_with_state(&self, concepts: &[u32]) -> (Vec<f32>, usize, Option<State>) {
        let cfg = self.config();
        if !cfg.fink.enabled || cfg.fink.think_cycles <= 0.0 || self.is_empty() {
            return (Vec::new(), 0, None);
        }
        let fink = cfg.fink.clone();
        let mut mind = self.mind();
        let play = mind.think(concepts, fink.think_cycles, &fink).into_iter().map(|x| x as f32).collect();
        let mut state = self.state.clone();
        state.clock = mind.clock;
        state.osc = mind.osc.clone();
        if fink.formulation == crate::fink::Formulation::Springs {
            state.dynamics.current = mind.at.clone();
            state.dynamics.velocity = mind.velocity.clone();
        }
        // Responses strengthened anchoring springs; message springs persist.
        state.springs = mind.springs.iter().filter(|s| s.kind == crate::fink::SpringKind::Message).cloned().collect();
        (play, mind.responses, Some(state))
    }

    /// The engine after a thought: the layer keeps swinging from where it is.
    pub(crate) fn after_thought(&self, state: State) -> Engine {
        self.with_state(state)
    }

    /// A concept's attitude: its signed distance to `SELF` now (every axis).
    pub fn attitude(&self, word: &str) -> Option<f64> {
        let (i, me) = (self.vocab().id(word)?, self.vocab().self_id()?);
        Some(self.state.dynamics.current.distance(i as usize, me as usize))
    }

    /// A decision: of the alternatives, the one nearest `SELF` now (smallest
    /// signed squared distance). Meant to be read once the swinging settles.
    pub fn decide<'a>(&self, alternatives: &[&'a str]) -> Option<&'a str> {
        let me = self.vocab().self_id()? as usize;
        let cur = &self.state.dynamics.current;
        alternatives
            .iter()
            .filter_map(|&w| self.vocab().id(w).map(|i| (w, cur.dist2(i as usize, me))))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(w, _)| w)
    }
}

fn split_sentences(documents: &[Document], tok: &Tokenizer, vocab: &Vocab) -> Vec<Sentence> {
    let mut out = Vec::new();
    for d in documents {
        for text in sentences(&d.text) {
            let mut concepts: Vec<u32> = Vec::new();
            for c in vocab.encode(&tok.tokenize_in(&text, d.tag.voice())) {
                if !concepts.contains(&c) {
                    concepts.push(c);
                }
            }
            let speaker = (d.tag == Tag::Other).then(|| d.speaker().to_string());
            out.push(Sentence { text, author: d.is_author(), speaker, concepts });
        }
    }
    out
}

/// How much each significant other matters: the largest significance given to
/// any of their documents.
fn significance_of(documents: &[Document]) -> BTreeMap<String, f64> {
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for d in documents.iter().filter(|d| d.tag == Tag::Other) {
        let s = out.entry(d.speaker().to_string()).or_insert(0.0);
        *s = s.max(d.significance);
    }
    out
}
