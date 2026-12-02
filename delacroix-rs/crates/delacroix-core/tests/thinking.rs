//! Is it thinking? Fink's layer end to end, with the default settings
//! (formulation B): replies come from spreading activation, and what the
//! input does to the mind (messages settling, the thought swinging) follows.

use delacroix_core::fink::Formulation;
use delacroix_core::{Config, Document, Engine, Tag};

fn engine(config: Config) -> Engine {
    let mut config = config;
    config.fink.enabled = true;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../sample.txt")).unwrap();
    Engine::train(vec![Document::new("sample", text, Tag::Text)], config, None, &|_, _| {}).unwrap()
}

#[test]
fn a_query_sets_the_concepts_swinging() {
    let e = engine(Config::default());
    let asked: Vec<u32> = ["stars", "light"].iter().map(|w| e.vocab().id(w).unwrap()).collect();
    let thought = e.think(&asked);
    assert!(asked.iter().any(|&i| thought[i as usize] > 0.9), "the query's concepts swing hardest");
    let others = (0..thought.len()).filter(|&i| !asked.contains(&(i as u32)) && thought[i] > 0.05).count();
    assert!(others >= 3, "the swinging spreads through the springs to {others} other concepts");
}

#[test]
fn the_reply_is_the_same_before_and_after_digesting() {
    // Formulation B moves no position and changes no link, so the reply can
    // be shown at once while the mind digests the input.
    let e = engine(Config::default());
    for input in ["stars light", "the garden is full of light", "water"] {
        let (reply, digest) = e.answer(input);
        let after = e.digest(&digest.expect("the input does something to the mind"));
        assert_eq!(after.reply(input).text, reply.text, "{input}");
        assert_eq!(after.dynamics().current, e.dynamics().current, "{input}: no concept moved");
    }
}

#[test]
fn cognitive_responses_fire_at_peak_tension() {
    for formulation in [Formulation::StuartLandau, Formulation::Springs] {
        let mut c = Config::default();
        c.fink.formulation = formulation;
        let off = engine(c.clone());
        c.fink.feedback = true;
        let on = engine(c);
        let ids: Vec<u32> = ["stars", "light"].iter().map(|w| off.vocab().id(w).unwrap()).collect();
        let (_, quiet) = off.thinking(&ids);
        let (_, answered) = on.thinking(&ids);
        assert_eq!(quiet, 0, "{formulation:?}: no responses with resonance off");
        assert!(answered > 0, "{formulation:?}: resonance answers its own peaks of tension");
    }
}

#[test]
fn thinking_twice_about_the_same_thing_moves_on() {
    // The layer keeps swinging between replies: asking the same thing again
    // is not a replay.
    let mut e = engine(Config::default());
    let mut swings = Vec::new();
    for _ in 0..3 {
        let (_, next) = e.respond("water");
        e = next.expect("a thought leaves the layer swinging");
        swings.push(e.state().osc.clone());
    }
    assert!(swings[0] != swings[1] && swings[1] != swings[2], "each thought starts where the last left off");
    assert!(e.state().clock > 0.0);
}

#[test]
fn a_settling_keeps_where_the_oscillators_ended() {
    let e = engine(Config::default());
    let (_, thought) = e.respond("stars light");
    let e = thought.expect("it thought");
    let msg = e.answer("the garden is full of light").1.expect("a message");
    let settled = e.apply_messages(&msg.messages);
    assert!(settled.state().clock > e.state().clock, "the settling took cycles");
    assert_ne!(settled.state().osc, e.state().osc, "the settled swing is kept, not the swing before it");
    // Rebuilding the mind starts from the settled swing, without replaying the message's kick.
    assert_eq!(settled.mind().osc, settled.state().osc);
}
