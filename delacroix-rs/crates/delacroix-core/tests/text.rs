//! §9 Text: tokenizer, vocabulary, sentences.

use delacroix_core::text::{sentences, tokenize};
use delacroix_core::vocab::Vocab;

#[test]
fn tokenize_unicode_apostrophes_and_digits() {
    assert_eq!(tokenize("The CAFÉ and bird’s nest, 123!"), vec!["café", "bird's", "nest"]);
}

#[test]
fn vocabulary_cap_and_encoding() {
    let docs = vec![tokenize("zebra apple zebra bird")];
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
fn person_words_are_ordinary_excluded_words() {
    assert_eq!(tokenize("I think my garden grows"), vec!["think", "garden", "grows"]);
}
