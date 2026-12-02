//! Application state, kept apart from drawing so that every action (send,
//! load training data, settings, the 3-D view, Oresme, files) can be tested
//! without a window.
//!
//! Training is automatic: loading training data trains at once, and a
//! setting that needs a new map (neurons, `SELF`) retrains shortly after the
//! last change. There is no Train button.

use crate::oresme::OresmeState;
use crate::think::Thinking;
use crate::view::Camera;
use crate::worker::Worker;
use delacroix_core::messages::Message;
use delacroix_core::reply::Digest;
use delacroix_core::{Config, Document, Engine, Reply, Tag};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The smallest neuron count offered in the window. There is no largest:
/// memory is the limit (see [`training_ram_gb`]).
pub const MIN_NEURONS: usize = 10;

/// Seconds after the last settings change before the automatic retraining.
pub const RETRAIN_DELAY: f64 = 0.8;

/// Peak memory of training `n` neurons, in GB: about 100 bytes per pair
/// (several dense n × n matrices; measured: 10.0 GB at 10,000 neurons).
pub fn training_ram_gb(n: usize) -> f64 {
    100.0 * (n as f64).powi(2) / 1e9
}

/// The built-in sample text, trained on first launch.
pub const SAMPLE: &str = include_str!("../../../sample.txt");

/// The first thing Delacroix says.
pub const GREETING: &str = "Ask me about the stars, gardens, or light. You can import your own text in Settings.";

/// Is this document the built-in sample (not training text of the user's)?
pub fn is_sample(d: &Document) -> bool {
    d.tag == Tag::Text && d.name == "sample.txt" && d.text == SAMPLE
}

/// Who said a line of the conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    /// The user.
    You,
    /// The engine.
    Delacroix,
    /// A system note (messages applied, training finished, errors).
    Note,
}

/// One line of the conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Speaker.
    pub who: Who,
    /// Text.
    pub text: String,
}

/// The developer panels (all hidden unless switched on in Settings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tab {
    /// Activation bars and what is swinging.
    #[default]
    Activations,
    /// Eigenvalues and warp.
    Eigen,
    /// Cluster merges.
    Clusters,
    /// Displacement since the last training.
    Motion,
    /// Distances from SELF, masses.
    SelfTab,
    /// Sentence skeletons.
    Style,
    /// Parsed messages.
    Messages,
    /// Which way word order flows (the asymmetric part).
    Direction,
    /// Grammar neurons and the word classes that emerge from word order.
    Grammar,
}

/// What the reply thread hands back.
pub enum Answer {
    /// The reply to a line, and what the line still has to do to the mind.
    Said {
        /// What was asked.
        text: String,
        /// The reply.
        reply: Box<Reply>,
        /// Messages to settle and concepts to swing.
        digest: Option<Box<Digest>>,
        /// How long it took.
        took: Duration,
    },
    /// The mind after digesting a line.
    Digested {
        /// What was digested (redone on the new engine if this one was replaced).
        digest: Box<Digest>,
        /// The engine after.
        engine: Box<Engine>,
        /// The engine it started from (it is used only if nothing replaced it).
        from: Arc<Engine>,
        /// How long it took.
        took: Duration,
    },
}

/// Everything the GUI shows and changes.
pub struct AppState {
    /// The current snapshot (swapped atomically).
    pub engine: Arc<Engine>,
    /// Configuration for the next training.
    pub config: Config,
    /// The training data.
    pub documents: Vec<Document>,
    /// The conversation.
    pub history: Vec<Line>,
    /// The input box.
    pub input: String,
    /// Lines typed while Delacroix was still thinking, answered in turn.
    pub queued: Vec<String>,
    /// Status bar message.
    pub status: String,
    /// Progress of background work.
    pub progress: Option<(f32, String)>,
    /// The training thread.
    pub worker: Worker,
    /// Is the main window fullscreen?
    pub fullscreen: bool,
    /// The last reply (for highlights and the Activations panel).
    pub last: Option<Reply>,
    /// "Watch it think" animation.
    pub thinking: Thinking,
    /// Concepts switched on in the view.
    pub oresme: OresmeState,
    /// The 3-D view's camera.
    pub camera: Camera,
    /// Developer panels switched on (none by default).
    pub panels: BTreeSet<Tab>,
    /// Selected developer panel.
    pub tab: Tab,
    /// Show system notes (messages applied, settlings) in the conversation.
    pub notes: bool,
    /// Current time in seconds (set by the GUI every frame).
    pub clock: f64,
    /// Live settings changed in the panel, applied once the mouse is let go.
    pub live_dirty: bool,
    /// Is the Settings panel open?
    pub settings_open: bool,
    /// When a settings change asks for a new map (seconds on `clock`).
    pub retrain_at: Option<f64>,
    /// The last known-answer check (title and report), shown in a window.
    pub known: Option<(String, String)>,
    /// Chat lines to learn from once the running training finishes.
    pub pending_documents: Vec<Document>,
    /// Chat messages applied while a training ran; they are applied again to
    /// the engine that training produces, which started before them.
    pub pending_messages: Vec<Message>,
    /// The reply thread: replies, then digesting.
    pub replier: Worker<Answer>,
    /// Is the worker settling queued chat messages into a finished training?
    pub(crate) settling: bool,
}

impl Default for AppState {
    fn default() -> Self {
        AppState::new(Config::default())
    }
}

fn is_command(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    (lower.starts_with("move ") || lower.starts_with("test ")) && lower.contains(" toward ")
}

impl AppState {
    /// An empty application (nothing learned).
    pub fn new(config: Config) -> Self {
        AppState {
            engine: Arc::new(Engine::new(config.clone())),
            config,
            documents: Vec::new(),
            history: Vec::new(),
            input: String::new(),
            queued: Vec::new(),
            status: "Ready.".into(),
            progress: None,
            worker: Worker::default(),
            fullscreen: false,
            last: None,
            thinking: Thinking::default(),
            oresme: OresmeState::default(),
            camera: Camera::default(),
            panels: BTreeSet::new(),
            tab: Tab::default(),
            notes: false,
            clock: 0.0,
            live_dirty: false,
            settings_open: false,
            retrain_at: None,
            known: None,
            pending_documents: Vec::new(),
            pending_messages: Vec::new(),
            replier: Worker::default(),
            settling: false,
        }
    }

    /// First launch: greet the user and train on the sample text.
    pub fn first_launch() -> Self {
        let mut s = AppState::new(Config::default());
        s.start_sample();
        s
    }

    /// Greet the user and start training on the built-in sample text.
    pub fn start_sample(&mut self) {
        self.documents = vec![Document::new("sample.txt", SAMPLE, Tag::Text)];
        self.say(Who::Delacroix, GREETING);
        self.train();
    }

    /// Is the training data still only the built-in sample?
    pub fn sample_only(&self) -> bool {
        self.documents.iter().any(is_sample) && self.documents.iter().all(|d| is_sample(d) || d.tag != Tag::Text)
    }

    /// Add a line to the conversation.
    pub fn say(&mut self, who: Who, text: impl Into<String>) {
        self.history.push(Line { who, text: text.into() });
    }

    /// A system note (shown only when notes are on).
    pub fn note(&mut self, text: impl Into<String>) {
        self.say(Who::Note, text);
    }

    /// Concepts, warp and the accelerator, for the status bar.
    pub fn summary(&self) -> String {
        let m = self.engine.model();
        let rt = &m.roundtrip;
        let check = if rt.pairs == 0 || rt.passes() { "" } else { " · round trip off" };
        format!(
            "{} concepts · {} real, {} imaginary axes · warp {:.4}{check} · {}",
            m.vocab.len(),
            self.engine.dynamics().real_dims(),
            self.engine.dynamics().dims() - self.engine.dynamics().real_dims(),
            self.engine.warp(),
            delacroix_core::accel::report()
        )
    }

    /// Settings that need no retraining (Fink's layer) take effect in the
    /// trained engine at once.
    pub fn sync_live_settings(&mut self) {
        if self.engine.config().fink != self.config.fink
            || self.engine.config().learn_from_chat != self.config.learn_from_chat
        {
            let live = Config {
                fink: self.config.fink.clone(),
                learn_from_chat: self.config.learn_from_chat,
                ..self.engine.config().clone()
            };
            self.engine = Arc::new(self.engine.with_config(live));
        }
    }

    /// Scale a distance table whose answer is known, and keep the report.
    pub fn check_known(&mut self, path: &std::path::Path) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let report = std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| delacroix_core::known::parse_csv(&text).map_err(|e| e.to_string()))
            .and_then(|table| delacroix_core::known::check(table).map_err(|e| e.to_string()))
            .map(|c| c.report())
            .unwrap_or_else(|e| format!("Could not check {name}: {e}"));
        self.known = Some((name, report));
    }

    /// Send the input box.
    pub fn send(&mut self) {
        let text = std::mem::take(&mut self.input);
        self.send_text(&text);
    }

    /// Ask for a new map shortly (settings that need one call this).
    pub fn retrain_soon(&mut self) {
        self.retrain_at = Some(self.clock + RETRAIN_DELAY);
    }

    /// Set how many words become neurons (retrains automatically).
    pub fn set_neurons(&mut self, n: usize) {
        self.config.max_neurons = n.max(MIN_NEURONS);
        self.status = format!("{} neurons: relearning…", self.config.max_neurons);
        self.retrain_soon();
    }

    /// Switch the SELF concept on or off (retrains automatically).
    pub fn set_use_self(&mut self, on: bool) {
        self.config.use_self = on;
        self.status = if on { "SELF on: relearning…".into() } else { "SELF off: relearning…".into() };
        self.retrain_soon();
    }

    /// Answer a line of text on the reply thread; [`AppState::poll`] shows
    /// the answer when it is ready. A line typed while Delacroix is still
    /// thinking waits its turn. Returns `false` if the line was empty.
    pub fn send_text(&mut self, text: &str) -> bool {
        let text = text.trim().to_string();
        if text.is_empty() {
            return false;
        }
        self.say(Who::You, text.clone());
        if self.replier.busy() {
            self.queued.push(text);
            return true;
        }
        self.start_answer(text);
        true
    }

    fn start_answer(&mut self, text: String) {
        let engine = Arc::clone(&self.engine);
        self.status = "Thinking…".into();
        self.replier.start(Box::new(move |_| {
            let start = Instant::now();
            let (reply, digest) = engine.answer(&text);
            Ok(Answer::Said { text, reply: Box::new(reply), digest: digest.map(Box::new), took: start.elapsed() })
        }));
    }

    /// Show a finished reply, then digest the line on the reply thread.
    pub(crate) fn finish_reply(&mut self, text: String, reply: Reply, digest: Option<Box<Digest>>, took: Duration) {
        self.say(Who::Delacroix, reply.text.clone());
        for m in &reply.messages {
            let msg = &m.message;
            self.note(format!(
                "Message ({:?}, force {:.2}): {}",
                msg.direction(),
                msg.force,
                msg.concepts().join(", ")
            ));
        }
        self.thinking.spread = None;
        if let Some(spread) = &reply.spread {
            self.thinking.think(spread.clone(), self.clock);
        }
        self.last = Some(reply);
        self.status = format!("Answered in {took:.1?}.");
        if let Some(d) = digest {
            self.start_digest(d);
        } else {
            self.next_queued();
        }
        if self.config.learn_from_chat && !is_command(&text) {
            let doc = Document::new("chat", text, Tag::Author);
            if self.worker.busy() {
                self.pending_documents.push(doc);
            } else {
                self.documents.push(doc);
                self.train();
            }
        }
    }

    /// Digest a line on the reply thread, from the current engine.
    fn start_digest(&mut self, digest: Box<Digest>) {
        let from = Arc::clone(&self.engine);
        self.replier.start(Box::new(move |_| {
            let start = Instant::now();
            let engine = Box::new(from.digest(&digest));
            Ok(Answer::Digested { digest, engine, from, took: start.elapsed() })
        }));
    }

    /// Take in the mind after a line was digested. If the engine was replaced
    /// meanwhile (live settings changed), the line is digested again on the
    /// new one, so its messages are never lost; a training still running
    /// started without them and gets them when it finishes.
    pub(crate) fn finish_digest(&mut self, digest: Box<Digest>, engine: Engine, from: Arc<Engine>, took: Duration) {
        if !Arc::ptr_eq(&from, &self.engine) {
            if digest.moved.is_none() && !self.engine.is_empty() {
                self.start_digest(digest);
                return;
            }
            if digest.moved.is_some() {
                self.say(
                    Who::Delacroix,
                    "The settings changed before that test settled, so it was not kept. Run it again.",
                );
            }
        } else {
            if self.worker.busy() {
                self.pending_messages.extend(digest.messages.iter().cloned());
            }
            if engine.state().settlings.len() > from.state().settlings.len() {
                if let Some(s) = engine.state().settlings.last() {
                    let camps = s
                        .camps
                        .as_ref()
                        .map_or(String::new(), |c| format!(" ({} | {})", c[0].join(", "), c[1].join(", ")));
                    self.note(format!(
                        "Settled by {}{camps} in {:.0} cycles, {} cognitive responses.",
                        s.ended_by, s.cycles, s.responses
                    ));
                }
            }
            if from.dynamics().current != engine.dynamics().current {
                self.thinking.glide(rows(&from.dynamics().current), rows(&engine.dynamics().current), self.clock);
            }
            self.engine = Arc::new(engine);
            self.status = format!("{} · thought for {took:.1?}.", self.status.trim_end_matches('.'));
        }
        self.next_queued();
    }

    fn next_queued(&mut self) {
        if !self.queued.is_empty() && !self.replier.busy() {
            let text = self.queued.remove(0);
            self.start_answer(text);
        }
    }

    /// F11: toggle fullscreen; returns the new setting.
    pub fn toggle_fullscreen(&mut self) -> bool {
        self.fullscreen = !self.fullscreen;
        self.fullscreen
    }

    /// Esc: leave fullscreen; returns `true` if anything changed.
    pub fn exit_fullscreen(&mut self) -> bool {
        std::mem::replace(&mut self.fullscreen, false)
    }

    /// Switch a concept on or off in the view (Oresme).
    pub fn toggle_concept(&mut self, id: u32) {
        let engine = Arc::clone(&self.engine);
        if let Some(s) = self.oresme.toggle(id, &engine) {
            self.thinking.think(s, self.clock);
        }
    }
}

/// The rows of a coordinate table.
pub fn rows(c: &delacroix_core::space::Points) -> Vec<Vec<f64>> {
    (0..c.n()).map(|i| c.row(i).to_vec()).collect()
}
