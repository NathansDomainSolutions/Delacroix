//! §9 Text: tokenizer, vocabulary, sentences, SELF.

use delacroix_core::text::{sentences, tokenize, SELF};
use delacroix_core::vocab::Vocab;

#[test]
fn tokenize_unicode_apostrophes_and_digits() {
    assert_eq!(tokenize("The CAFÉ and bird’s nest, 123!", false), vec!["café", "bird's", "nest"]);
}

#[test]
fn vocabulary_cap_and_encoding() {
    let docs = vec![tokenize("zebra apple zebra bird", false)];
    let v = Vocab::build(&docs, 2, &[]);
    assert_eq!(v.words(), &["zebra".to_string(), "apple".to_string()]);
    assert_eq!(v.encode(&["unknown", "apple", "zebra"]), vec![1, 0]);
    // Words cut by the cap keep their window position as -1.
    assert_eq!(v.stream(&docs[0]), vec![0, 1, 0, -1]);
}

#[test]
fn sentence_splitting() {
    assert_eq!(
        sentences("Hello world! Next thought.\nFinal line"),
        vec!["Hello world!", "Next thought.", "Final line"]
    );
}

#[test]
fn author_text_contains_self() {
    let text = "I think the stars are bright.";
    assert!(tokenize(text, true).iter().any(|t| t == SELF));
    assert!(!tokenize(text, false).iter().any(|t| t == SELF));
}

#[test]
fn self_can_be_switched_off() {
    use delacroix_core::text::{Tokenizer, Voice};
    use delacroix_core::{Config, Document, Engine, Tag};
    let off = Config { use_self: false, ..Config::default() };
    let tok = Tokenizer::new(&off);
    assert!(!tok.tokenize("I think my garden grows", true).iter().any(|t| t == SELF));
    assert!(!tok.tokenize_in("you are brave", Voice::Other).iter().any(|t| t == SELF));
    let docs = vec![Document::new("me.txt", "I love my garden. I water my garden.", Tag::Author)];
    let engine = Engine::train(docs, off, None, &|_, _| {}).unwrap();
    assert_eq!(engine.vocab().self_id(), None);
}
