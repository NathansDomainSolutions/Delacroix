//! Background training and files: loading training data, training on the
//! worker thread (automatically: when data is loaded and when a setting
//! needs a new map), swapping in the new engine, saving, loading, resetting,
//! export.

use crate::app::{Answer, AppState, Who};
use crate::oresme::OresmeState;
use crate::think::Thinking;
use crate::view::Camera;
use crate::worker::{Event, Outcome};
use delacroix_core::crd::{self, CrdFile};
use delacroix_core::docs::{read_document, read_folder};
use delacroix_core::{store, Document, Engine, Tag};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Read files and folders into documents.
pub fn read_paths(paths: &[PathBuf], tag: Tag) -> Result<Vec<Document>, String> {
    let mut docs = Vec::new();
    for p in paths {
        if p.is_dir() {
            docs.extend(read_folder(p, tag).map_err(|e| e.to_string())?);
        } else {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            docs.push(Document::from_file(name, read_document(p).map_err(|e| e.to_string())?, tag));
        }
    }
    Ok(docs)
}

impl AppState {
    /// Start training on the current training data (on the worker thread).
    /// Called automatically; there is no Train button.
    pub fn train(&mut self) -> bool {
        self.retrain_at = None;
        let docs = self.documents.clone();
        self.start_training(Vec::new(), Tag::Text, docs, "Trained")
    }

    /// Read files or folders and train on them. Text files replace the
    /// built-in sample; everything else is added to the corpus.
    pub fn load_paths(&mut self, paths: Vec<PathBuf>, tag: Tag) -> bool {
        // New training text replaces the built-in sample; a speaker or your own
        // writing is added to it (they teach no grammar of their own).
        let base: Vec<Document> =
            self.documents.iter().filter(|d| tag != Tag::Text || !crate::app::is_sample(d)).cloned().collect();
        let what = match tag {
            Tag::Author => "Learned your writing",
            Tag::Other => "Learned what your significant others say",
            Tag::Text => "Loaded training text",
        };
        self.start_training(paths, tag, base, what)
    }

    fn start_training(&mut self, paths: Vec<PathBuf>, tag: Tag, base: Vec<Document>, what: &'static str) -> bool {
        if self.worker.busy() {
            self.status = "Still working; please wait.".into();
            return false;
        }
        let (config, previous) = (self.config.clone(), Arc::clone(&self.engine));
        self.progress = Some((0.0, "Starting".into()));
        self.worker.start(Box::new(move |progress| {
            let start = Instant::now();
            let mut documents = base;
            let added = read_paths(&paths, tag)?;
            if !paths.is_empty() && added.is_empty() {
                return Err("No .txt, .md or .docx files found there.".into());
            }
            let count = added.len();
            documents.extend(added);
            if documents.is_empty() {
                return Err("There is no text to train on yet.".into());
            }
            let engine =
                Engine::train(documents.clone(), config, Some(&previous), progress).map_err(|e| e.to_string())?;
            let files = if count > 0 { format!(" ({count} files)") } else { String::new() };
            let note = format!("{what}{files} in {:.2?}.", start.elapsed());
            Ok(Outcome { engine, documents, note })
        }))
    }

    /// Handle news from the worker (call every frame), and start the
    /// automatic retraining once settings have stopped changing.
    pub fn poll(&mut self) {
        let answers = self.replier.poll();
        self.handle_replies(answers);
        if self.retrain_at.is_some_and(|t| self.clock >= t) && !self.worker.busy() {
            self.train();
        }
        // A finished training waits until the reply in flight is shown: that
        // reply started from the current engine and would overwrite the new one.
        if !self.replier.busy() {
            let events = self.worker.poll();
            self.handle(events);
        }
    }

    /// Block until the reply being thought is shown and digested (for tests).
    pub fn wait_for_reply(&mut self) {
        while self.replier.busy() {
            let answers = self.replier.wait();
            self.handle_replies(answers);
        }
    }

    /// Block until background work is done (for tests).
    pub fn wait_for_worker(&mut self) {
        self.wait_for_reply();
        loop {
            let events = self.worker.wait();
            self.handle(events);
            if !self.settling {
                break;
            }
        }
    }

    fn handle_replies(&mut self, events: Vec<Event<Answer>>) {
        for e in events {
            match e {
                Event::Progress(..) => {}
                Event::Done(Ok(answer)) => match *answer {
                    Answer::Said { text, reply, digest, took } => self.finish_reply(text, *reply, digest, took),
                    Answer::Digested { digest, engine, from, took } => self.finish_digest(digest, *engine, from, took),
                },
                Event::Done(Err(e)) => {
                    self.status = format!("Error: {e}");
                    self.say(Who::Delacroix, format!("I could not answer: {e}"));
                }
            }
        }
    }

    fn handle(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::Progress(f, what) => self.progress = Some((f, what)),
                Event::Done(Ok(outcome)) => {
                    let msgs = std::mem::take(&mut self.pending_messages);
                    if !msgs.is_empty() {
                        // Chat messages sent while it trained: settling them
                        // takes seconds on a big brain, so the worker does it
                        // and the engine comes back here (messages sent
                        // meanwhile queue again).
                        let Outcome { engine, documents, note } = *outcome;
                        // Settled with the live Fink settings, as the chat engine was.
                        let live = delacroix_core::Config {
                            fink: self.config.fink.clone(),
                            learn_from_chat: self.config.learn_from_chat,
                            ..engine.config().clone()
                        };
                        let engine = engine.with_config(live);
                        self.settling = true;
                        self.progress = Some((1.0, "Applying chat messages".into()));
                        self.worker.start(Box::new(move |_| {
                            Ok(Outcome { engine: engine.apply_messages(&msgs), documents, note })
                        }));
                        continue;
                    }
                    self.settling = false;
                    self.progress = None;
                    // No glide from the old map to the new one: the two are
                    // measured separately and never rotated onto each other,
                    // so their axes are not comparable (CLAUDE.md section 3).
                    self.oresme.remap(self.engine.vocab(), outcome.engine.vocab());
                    self.thinking = Thinking::default();
                    self.oresme.cycle(&outcome.engine);
                    self.engine = Arc::new(outcome.engine);
                    // Live settings changed while it trained apply to the new engine too.
                    self.sync_live_settings();
                    self.documents = outcome.documents;
                    self.last = None;
                    self.status = outcome.note;
                    self.learn_pending();
                }
                Event::Done(Err(e)) => {
                    self.settling = false;
                    self.progress = None;
                    self.status = format!("Error: {e}");
                    self.say(Who::Delacroix, format!("I could not learn that: {e}"));
                    // The live engine already holds these messages.
                    self.pending_messages.clear();
                    self.learn_pending();
                }
            }
        }
    }

    /// Train on chat lines that arrived while a training was running.
    fn learn_pending(&mut self) {
        if !self.pending_documents.is_empty() {
            self.documents.append(&mut self.pending_documents);
            self.train();
        }
    }

    /// Drop the running training, the reply being thought, and anything
    /// queued for after them.
    fn cancel_training(&mut self) {
        self.worker.cancel();
        self.replier.cancel();
        self.settling = false;
        self.progress = None;
        self.pending_documents.clear();
        self.pending_messages.clear();
        self.queued.clear();
        self.retrain_at = None;
    }

    /// Save the engine to a state file.
    pub fn save_state(&mut self, path: &Path) {
        self.status = match store::save(&self.engine, path) {
            Ok(()) => format!("Saved state to {}.", path.display()),
            Err(e) => format!("Error: {e}"),
        };
    }

    /// Load an engine from a state file.
    pub fn load_state(&mut self, path: &Path) {
        match store::load(path) {
            Ok(engine) => {
                let mut config = engine.config().clone();
                config.fink.enabled = false;
                let engine = engine.with_config(config);
                if let Err(reason) = engine.config().check_application_method() {
                    self.status = reason.into();
                    return;
                }
                self.cancel_training();
                self.documents = engine.model().documents.clone();
                self.config = engine.config().clone();
                self.oresme.remap(self.engine.vocab(), engine.vocab());
                self.thinking = Thinking::default();
                self.oresme.cycle(&engine);
                self.engine = Arc::new(engine);
                self.last = None;
                self.status = format!("Loaded {}.", path.display());
            }
            Err(e) => self.status = format!("Error: {e}"),
        }
    }

    /// Forget everything.
    pub fn reset(&mut self) {
        self.cancel_training();
        self.engine = Arc::new(Engine::new(self.config.clone()));
        self.documents.clear();
        self.last = None;
        self.thinking = Thinking::default();
        self.oresme = OresmeState::default();
        self.camera = Camera::default();
        self.history.clear();
        self.say(Who::Delacroix, "Reset: I have forgotten everything. Load training text in Settings.");
        self.status = "Reset.".into();
    }

    /// Write the live space as a ThoughtView `.crd` file.
    pub fn export_crd(&mut self, path: &Path) {
        let file = match CrdFile::from_engine(&self.engine, "Galileo space") {
            Ok(f) => f,
            Err(e) => {
                self.status = format!("Error: {e}");
                return;
            }
        };
        self.status = match crd::save(&file, path) {
            Ok(()) => format!("Exported {} concepts to {}.", file.concepts, path.display()),
            Err(e) => format!("Error: {e}"),
        };
    }
}
