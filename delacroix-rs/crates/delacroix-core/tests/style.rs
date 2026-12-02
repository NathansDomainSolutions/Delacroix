//! Sentence skeletons of the training text.

use delacroix_core::style::{learn, Skeleton};
use delacroix_core::text::Tokenizer;
use delacroix_core::{Config, Document, Engine, Tag};

const AUTHOR: &str = "I think the stars are like lanterns. I think the gardens are like forests.";

#[test]
fn skeletons_are_counted() {
    let t = Tokenizer::default();
    let s = learn(delacroix_core::text::sentences(AUTHOR).iter().map(|s| s.as_str()), &t, 6);
    assert_eq!(s, vec![Skeleton { template: "I {} the {} are like {}.".into(), slots: 3, count: 2 }]);
}

#[test]
fn training_text_gives_skeletons_but_significant_others_do_not() {
    let text = "The stars shine over the gardens. The gardens glow under the stars. Stars and gardens.";
    let e = Engine::train(vec![Document::new("t", text, Tag::Text)], Config::default(), None, &|_, _| {}).unwrap();
    assert!(e.model().skeletons.iter().any(|s| s.template == "The {} {} over the {}."), "{:?}", e.model().skeletons);

    let other = Document::new("Mom.txt", "You are brave. You shine like the stars.", Tag::Other);
    let e = Engine::train(vec![other], Config::default(), None, &|_, _| {}).unwrap();
    assert!(e.model().skeletons.is_empty(), "significant others do not teach style");
}
