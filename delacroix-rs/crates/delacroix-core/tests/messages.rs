//! §9 Messages: every pattern parses to the right concepts and force.

use delacroix_core::messages::{apply, parse, Direction, Kind};
mod common;
use delacroix_core::text::{Tokenizer, Voice};
use delacroix_core::vocab::Vocab;
use delacroix_core::{dynamics::Dynamics, mat::Mat32, Config, SELF};

fn vocab() -> Vocab {
    let words = ["stars", "lanterns", "candles", "bright", "night", SELF, "happy"];
    Vocab::from_parts(words.iter().map(|w| w.to_string()).collect(), vec![1; words.len()])
}

fn check(text: &str, kind: Kind, subjects: &[&str], objects: &[&str], force: f64) {
    let c = Config::default();
    let m =
        parse(text, Voice::Author, &Tokenizer::new(&c), &vocab(), &c).unwrap_or_else(|| panic!("{text} should parse"));
    assert_eq!(m.kind, kind, "{text}");
    assert_eq!(m.subjects, subjects, "{text}");
    assert_eq!(m.objects, objects, "{text}");
    assert!((m.force - force).abs() < 1e-12, "{text}: force {}", m.force);
}

#[test]
fn every_pattern_parses() {
    check("Stars are lanterns.", Kind::Existential, &["stars"], &["lanterns"], 1.0);
    check("The stars should be lanterns", Kind::Hortatory, &["stars"], &["lanterns"], 0.5);
    check("Stars must be lanterns", Kind::Hortatory, &["stars"], &["lanterns"], 0.5);
    check("Stars ought to be lanterns", Kind::Hortatory, &["stars"], &["lanterns"], 0.5);
    check("Stars are very bright!", Kind::Existential, &["stars"], &["bright"], 1.5);
    check("Stars are slightly bright", Kind::Existential, &["stars"], &["bright"], 0.3);
    check("Stars are not lanterns", Kind::Negation, &["stars"], &["lanterns"], 0.5);
    check("Stars are different from lanterns", Kind::Negation, &["stars"], &["lanterns"], 0.5);
    check("Stars are lanterns and candles", Kind::Existential, &["stars"], &["lanterns", "candles"], 1.0);
    check("Stars are like lanterns and candles", Kind::Like, &["stars"], &["lanterns", "candles"], 1.0);
    check("Stars remain the same.", Kind::Remains, &["stars"], &[], 1.0);
    check("I am happy", Kind::Existential, &[SELF], &["happy"], 1.0);
}

#[test]
fn other_sentences_yield_nothing() {
    let c = Config::default();
    let t = Tokenizer::new(&c);
    for s in
        ["Stars shine at night.", "What are stars?", "Are stars lanterns?", "Comets are lanterns.", "Stars are comets."]
    {
        assert!(parse(s, Voice::Author, &t, &vocab(), &c).is_none(), "{s}");
    }
}

#[test]
fn like_moves_only_the_subject_toward_the_midpoint() {
    let c = Config::default();
    let m = parse("stars are like lanterns and candles", Voice::Author, &Tokenizer::new(&c), &vocab(), &c).unwrap();
    assert_eq!(m.direction(), Direction::Toward);
    let rest = common::real_points(&[vec![0.0], vec![4.0], vec![8.0], vec![0.0], vec![0.0], vec![0.0], vec![0.0]], 1);
    let mut d = Dynamics::new(rest, vec![1.0; 7]);
    let mut w = Mat32::zeros(7);
    w.set(1, 0, 1.0);
    w.set(0, 1, 1.0);
    apply(&m, &vocab(), &mut d);
    d.move_to_destination(&w, c.elasticity);
    // Stars (mass 1, force 1) go halfway to the midpoint 6; the objects anchor
    // the pull, so the linked lanterns are not dragged.
    assert_eq!(d.current.row(0)[0], 3.0);
    assert_eq!(d.current.row(1)[0], 4.0);
    assert_eq!(d.current.row(2)[0], 8.0);
}

#[test]
fn negation_pushes_apart() {
    let c = Config::default();
    let m = parse("stars are not lanterns", Voice::Author, &Tokenizer::new(&c), &vocab(), &c).unwrap();
    let rest = common::real_points(&(0..7).map(|i| vec![i as f64]).collect::<Vec<_>>(), 1);
    let mut d = Dynamics::new(rest, vec![1.0; 7]);
    apply(&m, &vocab(), &mut d);
    d.move_to_destination(&Mat32::zeros(7), c.elasticity);
    assert!(d.current.row(0)[0] < 0.0 && d.current.row(1)[0] > 1.0);
}
