//! GUI state: every action works without a window.

use delacroix_app::app::{AppState, Tab, Who, RETRAIN_DELAY};
use delacroix_core::Tag;
use std::path::PathBuf;

fn ready() -> AppState {
    let mut s = AppState::first_launch();
    assert!(s.worker.busy(), "first launch trains in the background");
    s.wait_for_worker();
    assert!(!s.engine.is_empty(), "{}", s.status);
    s
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("delacroix-app-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn said(s: &AppState) -> &str {
    &s.history.iter().rev().find(|l| l.who == Who::Delacroix).expect("Delacroix said something").text
}

#[test]
fn first_launch_answers_in_its_own_words_and_runs_commands() {
    let mut s = ready();
    assert_eq!(s.history[0].who, Who::Delacroix);
    assert!(s.panels.is_empty() && !s.notes && !s.settings_open, "a clean window: nothing extra shown");
    s.send_text("stars light");
    s.wait_for_reply();
    let reply = said(&s).to_lowercase();
    assert!(reply.contains("star") || reply.contains("light"), "{reply}");
    for q in ["move learning toward knowledge", "test learning toward knowledge"] {
        s.send_text(q);
        s.wait_for_reply();
    }
    assert!(s.history.iter().any(|l| l.text.contains("pair learning with:")));
    assert!(s.history.iter().any(|l| l.text.contains("Predicted-vs-observed angle")));
}

#[test]
fn a_reply_comes_first_and_the_mind_digests_it_after() {
    let mut s = ready();
    s.input = "stars light".into();
    s.clock = 100.0;
    s.send();
    assert!(s.input.is_empty());
    s.wait_for_reply();
    assert!(s.last.as_ref().is_some_and(|r| !r.selected.is_empty()));
    assert!(s.thinking.activation(100.1).is_some(), "watch it think");
    assert!(s.thinking.activation(1100.0).is_some(), "the final activation stays visible");
    assert!(s.engine.state().osc.is_empty(), "a normal reply skips oscillators");
    let before = s.engine.dynamics().current.clone();
    s.notes = true;
    s.send_text("knowledge is very light");
    s.wait_for_reply();
    assert!(s.history.iter().any(|l| l.who == Who::Note && l.text.starts_with("Message")));
    assert_ne!(s.engine.dynamics().current, before, "the message moves concepts to their destination");
    assert!(s.engine.state().settlings.is_empty());
    assert!(s.engine.dynamics().velocity.data.iter().all(|v| *v == 0.0));
}

#[test]
fn lines_typed_while_thinking_are_answered_in_turn() {
    let mut s = ready();
    assert!(s.send_text("stars light"));
    assert!(s.send_text("water"), "a second line waits its turn");
    s.wait_for_reply();
    assert!(s.queued.is_empty());
    let answers = s.history.iter().filter(|l| l.who == Who::Delacroix).count();
    assert_eq!(answers, 3, "greeting and two answers");
}

#[test]
fn training_is_automatic() {
    let mut s = ready();
    let before = s.engine.vocab().len();
    s.clock = 10.0;
    s.set_neurons(30);
    s.poll();
    assert!(!s.worker.busy(), "it waits until the settings stop changing");
    s.clock = 10.0 + RETRAIN_DELAY + 0.01;
    s.poll();
    assert!(s.worker.busy(), "then it relearns on its own");
    s.wait_for_worker();
    assert!(s.engine.vocab().len() <= 30 && s.engine.vocab().len() < before);

    let dir = temp_dir("load");
    let file = dir.join("lanterns.txt");
    std::fs::write(&file, "Lanterns glow in the garden. The garden keeps its lanterns lit.").unwrap();
    assert!(s.load_paths(vec![file], Tag::Text), "importing data trains at once");
    s.wait_for_worker();
    assert!(s.engine.vocab().id("lanterns").is_some());
    assert!(
        !s.sample_only() && s.documents.iter().all(|d| d.name != "sample.txt"),
        "imported text replaces the sample"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn learn_from_chat_adds_author_documents() {
    let mut s = ready();
    s.config.learn_from_chat = true;
    s.send_text("my lanterns light the garden");
    s.wait_for_reply();
    s.wait_for_worker();
    assert!(s.documents.iter().any(|d| d.tag == Tag::Author && d.text == "my lanterns light the garden"));
}

#[test]
fn concepts_switch_on_in_the_view() {
    let mut s = ready();
    let garden = s.engine.vocab().id("garden").unwrap();
    s.toggle_concept(garden);
    assert!(s.oresme.selected.contains(&garden));
    assert!(!s.oresme.output.is_empty(), "switching garden on lights up its associations");
    assert!(s.thinking.spread.is_some(), "and the spread is replayed");
    let engine = std::sync::Arc::clone(&s.engine);
    s.oresme.follow(&engine);
    assert!(!s.oresme.selected.contains(&garden), "follow feeds what lit up back in");
    s.oresme.clear();
    assert!(s.oresme.selected.is_empty() && s.oresme.output.is_empty());
}

#[test]
fn panels_are_hidden_until_switched_on() {
    let mut s = ready();
    assert!(s.panels.is_empty());
    s.panels.insert(Tab::Eigen);
    assert!(s.panels.contains(&Tab::Eigen));
}

#[test]
fn save_load_reset_and_export() {
    let mut s = ready();
    let dir = temp_dir("store");
    let (state, crd) = (dir.join("s.galileo"), dir.join("s.crd"));
    s.save_state(&state);
    s.export_crd(&crd);
    assert!(crd.exists(), "{}", s.status);
    let words = s.engine.vocab().len();
    s.reset();
    assert!(s.engine.is_empty());
    s.load_state(&state);
    assert_eq!(s.engine.vocab().len(), words, "{}", s.status);
    assert!(!s.documents.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fullscreen_toggles() {
    let mut s = AppState::default();
    assert!(s.toggle_fullscreen());
    assert!(s.exit_fullscreen());
    assert!(!s.exit_fullscreen());
}

/// Start a training that only finishes when the returned sender fires, and
/// whose result is the current engine trained on the current documents (as a
/// real job would be, from a snapshot taken when it started).
fn held_training(s: &mut AppState) -> std::sync::mpsc::Sender<()> {
    use delacroix_app::worker::Outcome;
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let (engine, documents) = ((*s.engine).clone(), s.documents.clone());
    assert!(s.worker.start(Box::new(move |_| {
        let _ = wait.recv();
        Ok(Outcome { engine, documents, note: "Trained".into() })
    })));
    go
}

#[test]
fn chat_lines_sent_during_training_are_learned_afterwards() {
    let mut s = ready();
    s.config.learn_from_chat = true;
    let go = held_training(&mut s);
    s.send_text("gardens need patient water");
    s.wait_for_reply();
    assert_eq!(s.pending_documents.len(), 1, "queued, not lost");
    go.send(()).unwrap();
    s.wait_for_worker();
    assert!(s.worker.busy(), "a follow-up training learns the queued line");
    s.wait_for_worker();
    assert!(s.documents.iter().any(|d| d.text == "gardens need patient water"));
    assert!(s.pending_documents.is_empty());
}

#[test]
fn chat_messages_during_training_survive_the_new_engine() {
    let mut s = ready();
    let (a, b) = (s.engine.vocab().word(3).to_string(), s.engine.vocab().word(10).to_string());
    let go = held_training(&mut s);
    s.send_text(&format!("{a} is {b}"));
    s.wait_for_reply();
    assert!(!s.pending_messages.is_empty(), "{}", s.status);
    go.send(()).unwrap();
    s.wait_for_worker();
    let said = format!("{a} is {b}");
    assert!(s.engine.state().messages.iter().any(|m| m.message.text == said), "{said} survives");
    assert!(s.engine.state().free.contains(&a), "the message was applied to the new engine");
    assert!(s.pending_messages.is_empty());
}

#[test]
fn reset_and_load_are_not_undone_by_a_running_training() {
    let mut s = ready();
    let go = held_training(&mut s);
    s.reset();
    assert!(!s.worker.busy());
    go.send(()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    s.poll();
    assert!(s.engine.is_empty() && s.documents.is_empty(), "reset stays reset");

    let mut s = ready();
    let state = temp_dir("race").join("s.galileo");
    s.save_state(&state);
    let saved = s.documents.len();
    s.documents.push(delacroix_core::Document::new("extra", "stars shine.", Tag::Text));
    let go = held_training(&mut s);
    s.load_state(&state);
    go.send(()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    s.poll();
    assert_eq!(s.documents.len(), saved, "the loaded state stays loaded");
}

#[test]
fn a_training_waits_for_the_reply_in_flight() {
    let mut s = ready();
    let (a, b) = (s.engine.vocab().word(3).to_string(), s.engine.vocab().word(10).to_string());
    let go = held_training(&mut s);
    assert!(s.send_text(&format!("{a} is {b}")));
    go.send(()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    s.wait_for_reply();
    assert!(s.worker.busy(), "the finished training waited for the reply");
    s.wait_for_worker();
    let said = format!("{a} is {b}");
    assert!(s.engine.state().messages.iter().any(|m| m.message.text == said), "{said} survives");
}

#[test]
fn a_line_digested_while_the_live_settings_change_still_settles() {
    let mut s = ready();
    let (a, b) = (s.engine.vocab().word(3).to_string(), s.engine.vocab().word(10).to_string());
    let said = format!("{a} is {b}");
    s.send_text(&said);
    // The reply arrives and digesting starts; then a Fink setting changes,
    // replacing the engine the digest started from.
    while s.last.is_none() {
        s.poll();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    s.config.fink.damping += 0.1;
    s.sync_live_settings();
    s.wait_for_reply();
    assert!(s.engine.state().messages.iter().any(|m| m.message.text == said), "{said} was digested on the new engine");
    assert_eq!(s.engine.config().fink.damping, s.config.fink.damping);
}

#[test]
fn a_training_started_while_digesting_keeps_the_message() {
    let mut s = ready();
    let (a, b) = (s.engine.vocab().word(3).to_string(), s.engine.vocab().word(10).to_string());
    let said = format!("{a} is {b}");
    s.send_text(&said);
    while s.last.is_none() {
        s.poll();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let go = held_training(&mut s); // a retrain starts from an engine without the message
    s.wait_for_reply();
    go.send(()).unwrap();
    s.wait_for_worker();
    assert!(s.engine.state().messages.iter().any(|m| m.message.text == said), "{said} survives the retrain");
}

#[test]
fn fink_settings_changed_during_training_are_kept() {
    let mut s = ready();
    let go = held_training(&mut s);
    s.config.fink.think_cycles = 7.0;
    go.send(()).unwrap();
    s.wait_for_worker();
    assert_eq!(s.engine.config().fink.think_cycles, 7.0);
}

#[test]
fn importing_a_speaker_on_first_launch_keeps_the_sample() {
    let mut s = ready();
    let dir = temp_dir("speaker");
    let mom = dir.join("Mom.txt");
    std::fs::write(&mom, "You are brave. You shine like the stars.").unwrap();
    s.load_paths(vec![mom], Tag::Other);
    s.wait_for_worker();
    assert!(s.documents.iter().any(|d| d.name == "sample.txt"), "the sample still teaches the grammar");
    assert!(s.documents.iter().any(|d| d.tag == Tag::Other));
    s.send_text("stars light");
    s.wait_for_reply();
    assert!(!said(&s).starts_with("I cannot"), "{}", said(&s));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn training_text_replaces_the_sample_even_after_a_speaker() {
    let mut s = ready();
    let dir = temp_dir("speaker-then-text");
    let (mom, text) = (dir.join("Mom.txt"), dir.join("lanterns.txt"));
    std::fs::write(&mom, "You are brave. You shine like the stars.").unwrap();
    std::fs::write(&text, "Lanterns glow in the garden. The garden keeps its lanterns lit.").unwrap();
    s.load_paths(vec![mom], Tag::Other);
    s.wait_for_worker();
    assert!(s.sample_only(), "a speaker teaches no grammar: the sample stays");
    s.load_paths(vec![text], Tag::Text);
    s.wait_for_worker();
    assert!(!s.sample_only());
    assert!(
        s.documents.iter().all(|d| d.name != "sample.txt"),
        "{:?}",
        s.documents.iter().map(|d| &d.name).collect::<Vec<_>>()
    );
    assert!(s.documents.iter().any(|d| d.tag == Tag::Other), "the speaker is kept");
    std::fs::remove_dir_all(dir).unwrap();
}
