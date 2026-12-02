//! The measurement standard, the round trip on trained text, direction,
//! and the collective self.

use delacroix_core::{Config, DistanceRule, Document, Engine, Tag, WindowShape, SELF};

const TEXT: &str = "New York is a big city. I moved to New York last year. New York never sleeps. \
    The big city is loud at night. We love the quiet park in the city. Our park has old trees. \
    The old trees shade the quiet park. New York has a quiet park and a loud street. \
    Trees grow in the park. The street is loud and the city is big.";

fn engine(config: Config) -> Engine {
    let docs = vec![
        Document::new("t", TEXT, Tag::Text),
        Document::new("me", "We love the park. Our city is big.", Tag::Author),
    ];
    Engine::train(docs, config, None, &|_, _| {}).unwrap()
}

#[test]
fn defaults_are_the_agreed_standard() {
    let c = Config::default();
    assert_eq!(c.distance, DistanceRule::Triangle);
    assert_eq!(c.sentence_boundary_weight, 1.0, "Huey's boundary weakening is off by default");
    assert_eq!(c.window_shape, WindowShape::Temporal);
    assert!(!c.fink.feedback, "cognitive responses are off by default");
    assert!(["we", "us", "our", "ours", "ourselves"].iter().all(|w| c.first_person.contains(&w.to_string())));
}

#[test]
fn the_default_map_is_the_triangle_rule_on_measured_self_links() {
    // d²(i,j) = S(i,i) + S(j,j) − 2·S(i,j), S the links (× the fixed unit,
    // 100) with each concept's self-link measured while reading. No
    // frequency adjustment, no division by anything from the data.
    let e = engine(Config::default());
    let (w, space) = (&e.model().w, &e.model().space);
    let n = space.n();
    for i in 0..n {
        assert!(w.get(i, i) > 0.0, "{}: measured self-link", e.vocab().word(i as u32));
        for j in i + 1..n {
            let s = |a: usize, b: usize| w.get(a, b) as f64;
            let want = 100.0 * (s(i, i) + s(j, j) - 2.0 * s(i, j));
            let got = space.dist2(i, j);
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1e-3), "{i},{j}: {got} vs {want}");
        }
    }
    assert!(e.pair_distance("new", "york").unwrap() < e.pair_distance("new", "trees").unwrap());
}

#[test]
fn hebbian_self_links_make_the_default_map_flat() {
    // Hebb's rule adds lr·a aᵀ every step, so S is a Gram matrix of the
    // reading history and d² = lr·Σ_t (a_i − a_j)² ≥ 0: no imaginary axes,
    // warp 1. (Imaginary axes, when they appear, come from other rules.)
    let e = engine(Config::default());
    let (pos, _, _) = e.model().space.spectrum_counts();
    assert!(e.model().space.eigenvalues.iter().all(|&x| x >= -1e-10));
    assert!(pos > 0 && (e.warp() - 1.0).abs() < 1e-9, "warp {}", e.warp());
}

#[test]
fn the_old_rule_sits_on_a_fixed_standard() {
    // Words that never fire together sit at exactly the criterion (100), and
    // nothing stretches the closest pair down to 0.
    let e = engine(Config { distance: DistanceRule::Direct, ..Config::default() });
    let space = &e.model().space;
    let n = space.n();
    let mut d = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            d.push(delacroix_core::space::signed_sqrt(space.dist2(i, j)));
        }
    }
    let max = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((max - 100.0).abs() < 1e-6, "pairs that never fire together are at 100 ({max})");
}

#[test]
fn training_reports_an_exact_round_trip() {
    for rule in DistanceRule::ALL {
        let e = engine(Config { distance: rule, ..Config::default() });
        let rt = &e.model().roundtrip;
        assert!(rt.pairs > 0);
        assert!(rt.passes(), "{rule:?}: {rt:?}");
    }
}

#[test]
fn new_comes_before_york() {
    let e = engine(Config::default());
    let d = e.direction(10);
    let id = |w: &str| e.vocab().id(w).unwrap();
    let pair = d.pairs.iter().find(|p| (p.from, p.to) == (id("new"), id("york"))).expect("new → york");
    assert!(pair.share() > 0.9, "{pair:?}");
    assert!(d.lead[id("new") as usize] > d.lead[id("york") as usize]);
}

#[test]
fn we_and_our_are_the_collective_self() {
    let e = engine(Config::default());
    assert!(e.vocab().id(SELF).is_some(), "we/our in the author's words become SELF");
    assert!(e.vocab().id("we").is_none() && e.vocab().id("our").is_none());
}
