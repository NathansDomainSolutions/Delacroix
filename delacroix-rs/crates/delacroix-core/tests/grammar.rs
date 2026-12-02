//! Own words, grammar from exposure, and the hub problem.

use delacroix_core::grammar::Grammar;
use delacroix_core::{Config, Document, Engine, Tag};

const TEXT: &str = "The cat sat on the mat. The dog sat on the rug. A cat ran to the dog. \
    The dog ran to a cat. The bird flew over the house. A bird sang in the tree. \
    The cat slept on the rug. The dog slept on the mat. A bird flew to the tree. \
    The farmer fed the cat and the dog and the bird in the house by the tree every day. \
    The farmer walked to the house. The farmer sang in the house.";

fn engine() -> Engine {
    let cfg = Config { speak_min_words: 3, ..Config::default() };
    Engine::train(vec![Document::new("text", TEXT, Tag::Text)], cfg, None, &|_, _| {}).unwrap()
}

#[test]
fn own_words_are_only_neurons() {
    let e = engine();
    let g: &Grammar = &e.model().grammar;
    for q in ["cat", "dog", "bird", "farmer", "tree"] {
        let r = e.reply(q);
        let own = r.text.as_str();
        for w in own.split([' ', '.', ',', ';', ':']).filter(|w| !w.is_empty()) {
            let w = w.to_lowercase();
            assert!(e.vocab().id(&w).is_some() || g.grammar_token(&w).is_some(), "{w:?} in {own:?} is not a neuron");
        }
        assert!(own.to_lowercase().contains(q), "{own:?} does not say {q}");
    }
}

#[test]
fn no_hub_answers_everything() {
    let e = engine();
    let mut seen = Vec::new();
    for q in ["cat", "dog", "bird", "farmer"] {
        let s = e.reply(q).text;
        assert!(s.to_lowercase().contains(q), "{q}: {s}");
        seen.push(s);
    }
    seen.sort();
    seen.dedup();
    assert!(seen.len() >= 3, "different questions, different answers: {seen:?}");
}

#[test]
fn word_classes_emerge() {
    let e = engine();
    let g = &e.model().grammar;
    let classes = g.classes(12, 3);
    let class_of = |w: &str| {
        let t = e.vocab().id(w).or_else(|| g.grammar_token(w)).unwrap();
        classes.iter().position(|c| c.contains(&t)).unwrap()
    };
    assert_eq!(class_of("the"), class_of("a"), "{classes:?}");
    assert_eq!(class_of("cat"), class_of("dog"));
    assert_ne!(class_of("the"), class_of("cat"));
}

#[test]
fn grammar_survives_save_and_load() {
    let e = engine();
    let back = delacroix_core::store::from_bytes(&delacroix_core::store::to_bytes(&e).unwrap()).unwrap();
    assert_eq!(back.model().grammar, e.model().grammar);
}

#[test]
fn a_repeated_subject_can_finish_its_learned_clause() {
    let text = "Lanterns glow where lanterns hang.";
    let cfg = Config { speak_min_words: 5, speak_max_words: 5, ..Config::default() };
    let e = Engine::train(vec![Document::new("text", text, Tag::Text)], cfg, None, &|_, _| {}).unwrap();
    assert_eq!(e.reply("lanterns").text, text);
}

#[test]
fn any_sentence_opener_can_start_a_reply_in_a_one_file_corpus() {
    // The file's first word ("Zebras") opens none of the other sentences.
    let text = "Zebras run fast across the plain. The lion hunts at night near the river. \
                Birds sing near the river at dawn. The lion sleeps in the shade by day.";
    let cfg = Config { speak_min_words: 2, ..Config::default() };
    let e = Engine::train(vec![Document::new("one", text, Tag::Text)], cfg, None, &|_, _| {}).unwrap();
    for q in ["lion", "birds", "river"] {
        let r = e.reply(q).text;
        assert!(r.to_lowercase().contains(q), "{q}: {r}");
    }
}

#[test]
fn a_second_sentence_says_what_the_first_left_out() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../sample.txt")).unwrap();
    let e = Engine::train(vec![Document::new("sample", text, Tag::Text)], Config::default(), None, &|_, _| {}).unwrap();
    let r = e.reply("library pond stars").text.to_lowercase();
    for q in ["library", "pond", "stars"] {
        assert!(r.contains(q), "{q} missing from {r}");
    }
}

#[test]
fn i_think_is_the_users_own_message() {
    let e = Engine::train(vec![Document::new("t", TEXT, Tag::Text)], Config::default(), None, &|_, _| {}).unwrap();
    let (r, _) = e.answer("I think the cat is the dog");
    assert!(r.messages.iter().all(|m| m.message.speaker.is_none()), "{:?}", r.messages);
}

#[test]
fn predictions_use_the_sentence_prefix() {
    let e = engine();
    let g = &e.model().grammar;
    let tok = delacroix_core::text::Tokenizer::new(e.config());
    let predict = |prefix| g.predict(prefix, &tok, e.vocab(), 5);
    assert!(predict(" ").is_empty());
    let words = predict("Earlier sentence. The bird flew over the");
    assert_eq!(words, predict("The bird flew over the"));
    assert_eq!(words[0].0, "house");
    assert!(words.windows(2).all(|w| w[0].1 >= w[1].1));
}
