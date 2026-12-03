//! §9 Hebb: determinism and invariants of the learned links.
//! (The fast-versus-naive proptest lives in the `hebb` module's tests.)

use delacroix_core::hebb::train_associations;
use delacroix_core::text::tokenize;
use delacroix_core::vocab::Vocab;
use delacroix_core::Config;

fn corpus() -> (Vec<Vec<i32>>, usize) {
    let text = "Stars give light to the night. Gardens grow in the light of the sun. \
                Learning is the slow growth of knowledge, like a garden. Water reflects the stars.";
    let docs = vec![tokenize(text), tokenize("light water stars gardens knowledge")];
    let v = Vocab::build(&docs, 120, &[]);
    (docs.iter().map(|d| v.stream(d)).collect(), v.len())
}

#[test]
fn retraining_gives_identical_weights() {
    let (streams, n) = corpus();
    let c = Config::default();
    assert_eq!(train_associations(&streams, n, &c), train_associations(&streams, n, &c));
}

#[test]
fn weights_are_symmetric_without_self_links_and_no_clip() {
    let (streams, n) = corpus();
    let c = Config { learning_rate: 1.0, ..Config::default() };
    let w = train_associations(&streams, n, &c);
    assert!(w.is_symmetric());
    assert!(w.zero_diagonal(), "no concept is wired to itself");
    // A pair read together many times adds up past 1: nothing clips (Pony does not clip).
    let w = train_associations(&[[0, 1].repeat(20)], 2, &c);
    assert!(w.get(0, 1) > 1.0, "{}", w.get(0, 1));
    assert!(w.data().iter().all(|&x| x >= 0.0));
}
