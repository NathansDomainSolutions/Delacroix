//! The engine: everything learned from the text, as one immutable snapshot.
//!
//! Training returns a *new* [`Engine`]; the GUI swaps it in atomically. The
//! large learned parts live in an `Arc<Model>`, so a snapshot whose concepts
//! merely moved (after a message) is cheap to make.

use crate::cluster::Merge;
use crate::config::{Config, ConfigError};
use crate::docs::Document;
use crate::dynamics::Dynamics;
use crate::hebb::{train_links, train_order};
use crate::mat::Mat32;
use crate::messages::{self, Kind, Message};
use crate::space::{self, Coords, Points, Space, SpaceError};
use crate::style::{self, Skeleton};
use crate::text::{sentences, Tokenizer};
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
    /// Symmetric association links (zero diagonal: no self-links).
    pub w: Mat32,
    /// Forward (word order) links.
    pub f: Mat32,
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
    /// Word order as Hebbian phase over the same tokens ([`crate::phase`]).
    pub phase: crate::phase::Phase,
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
        let links = space::centred_links(&model.w);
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
        let Reading { vocab, streams } = read(&documents, &config);
        let n = vocab.len();
        progress(0.1, "Firing together, wiring together");
        let ordered: Vec<&[i32]> = streams.iter().map(Vec::as_slice).collect();
        let (links, f) =
            rayon::join(|| train_links(&streams, n, &config), || train_order(&ordered, n, &config));
        let w = Mat32::from_vec(n, links.iter().map(|&x| x as f32).collect()).expect("n × n");
        progress(0.45, "Measuring the Galileo space");
        let (d2, len2) = space::squared_distances(&links, n, config.criterion_distance)?;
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
        let style_text = sentences.iter().map(|s| s.text.as_str());
        let skeletons = style::learn(style_text, &tok, config.max_slots);
        let grammar = crate::grammar::Grammar::learn(documents.iter().map(|d| d.text.as_str()), &tok, &vocab);
        let chains: Vec<Vec<crate::grammar::Token>> =
            documents.par_iter().map(|d| grammar.chain(&d.text, &tok, &vocab)).collect();
        let phase = crate::phase::Phase::learn(
            &chains,
            grammar.tokens(),
            grammar.end(),
            grammar.other(),
            config.phase_reach as u32,
            config.phase_colors as u32,
        );
        let text_messages: Vec<Message> =
            sentences.iter().filter_map(|s| messages::parse(&s.text, &tok, &vocab, &config)).collect();
        let model = Model {
            config,
            documents,
            vocab,
            w,
            f,
            space,
            inconsistency,
            roundtrip,
            merges,
            sentences,
            skeletons,
            grammar,
            phase,
        };
        progress(0.95, "Settling the concepts");
        let state = crate::retrain::carry_over(&model, previous.filter(|p| !p.is_empty()), text_messages, &len2);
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

    /// A copy with other settings, keeping everything learned. Meant for the
    /// settings that need no retraining (replies, messages); the map is not
    /// measured again.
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
    /// The links a thought spreads through: `W` centred on its grand mean
    /// (see [`space::centred_links`]).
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

    /// Apply messages as forces, logging where they came from.
    pub fn apply_messages_from(&self, msgs: &[Message], source: Source) -> Engine {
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

/// What reading the documents gives before any learning: the neurons, and
/// each document as a stream of neuron ids (`-1` for words cut by the cap).
pub struct Reading {
    /// The neurons.
    pub vocab: Vocab,
    /// One stream of neuron ids per document.
    pub streams: Vec<Vec<i32>>,
}

/// Read documents into neuron streams (see [`Reading`]).
pub fn read(documents: &[Document], config: &Config) -> Reading {
    let tok = Tokenizer::new(config);
    let tokens: Vec<Vec<String>> = documents.par_iter().map(|d| tok.tokenize(&d.text)).collect();
    let vocab = Vocab::build(&tokens, config.max_neurons, &tok.included());
    let streams = tokens.iter().map(|t| vocab.stream(t)).collect();
    Reading { vocab, streams }
}

fn split_sentences(documents: &[Document], tok: &Tokenizer, vocab: &Vocab) -> Vec<Sentence> {
    let mut out = Vec::new();
    for d in documents {
        for text in sentences(&d.text) {
            let mut concepts: Vec<u32> = Vec::new();
            for c in vocab.encode(&tok.tokenize(&text)) {
                if !concepts.contains(&c) {
                    concepts.push(c);
                }
            }
            out.push(Sentence { text, author: d.is_author(), concepts });
        }
    }
    out
}
