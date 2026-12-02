//! §9 Hebb: determinism and invariants of the learned links.
//! (The fast-versus-naive proptest lives in the `hebb` module's tests.)

use delacroix_core::hebb::train_associations;
use delacroix_core::text::tokenize;
use delacroix_core::vocab::Vocab;
use delacroix_core::Config;

fn corpus() -> (Vec<Vec<i32>>, usize) {
    let text = "Stars give light to the night. Gardens grow in the light of the sun. \
                Learning is the slow growth of knowledge, like a garden. Water reflects the stars.";
    let docs = vec![tokenize(text, false), tokenize("light water stars gardens knowledge", false)];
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
fn weights_are_symmetric_with_measured_self_links_and_no_clip() {
    let (streams, n) = corpus();
    let c = Config { learning_rate: 0.9, ..Config::default() };
    let w = train_associations(&streams, n, &c);
    assert!(w.is_symmetric());
    assert!((0..n).all(|i| w.get(i, i) > 0.0), "every concept read has a self-link");
    assert!(w.data().iter().any(|&x| x > 1.0), "links are not clipped at 1 (Pony does not clip)");
    assert!(w.data().iter().all(|&x| x >= 0.0));
}
