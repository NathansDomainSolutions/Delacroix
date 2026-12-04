//! The map rule, the round trip on trained text, and direction.

use delacroix_core::space::{lengths, squared_distances, Space};
use delacroix_core::{Config, Document, Engine, Tag};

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
fn the_map_is_the_triangle_rule_on_hueys_computed_diagonal() {
    // d²(i,j) = S(i,i) + S(j,j) − 2·S(i,j), S the links × the fixed unit
    // (100) with S(i,i) = Σ_k |λ_k| v_ik² computed from the links. No
    // self-links, no division by anything from the data.
    let e = engine(Config::default());
    let (w, space) = (&e.model().w, &e.model().space);
    let n = space.n();
    assert!(w.zero_diagonal(), "no self-links");
    let links: Vec<f64> = w.data().iter().map(|&x| x as f64).collect();
    let len2 = lengths(&links, n).unwrap();
    for i in 0..n {
        for j in i + 1..n {
            let want = 100.0 * (len2[i] + len2[j] - 2.0 * w.get(i, j) as f64);
            let got = space.dist2(i, j);
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1e-3), "{i},{j}: {got} vs {want}");
        }
    }
    assert!(e.pair_distance("new", "york").unwrap() < e.pair_distance("new", "trees").unwrap());
}

#[test]
fn links_that_disagree_give_imaginary_axes() {
    // A path a–b–c–d: a and d never fire together, nor do a and c. A
    // diagonal measured while reading would make this flat; Huey's computed
    // diagonal lets the links' disagreement show as imaginary axes.
    let n = 4;
    let mut w = vec![0.0; n * n];
    for (i, j) in [(0, 1), (1, 2), (2, 3)] {
        w[i * n + j] = 1.0;
        w[j * n + i] = 1.0;
    }
    let (d2, _) = squared_distances(&w, n, 100.0).unwrap();
    let s = Space::from_squared(&d2, n, 1e-9).unwrap();
    let (_, imag, _) = s.spectrum_counts();
    assert!(imag > 0, "eigenvalues {:?}", s.eigenvalues);
    assert!(s.round_trip(&d2).passes());
}

#[test]
fn the_trained_map_is_not_flat_and_rebuilds_its_distances() {
    let e = engine(Config::default());
    let rt = &e.model().roundtrip;
    assert!(rt.pairs > 0 && rt.passes(), "{rt:?}");
    let ev = &e.model().space.eigenvalues;
    let top = ev.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let low = ev.iter().fold(0.0f64, |m, &x| m.min(x));
    eprintln!("small text: most negative eigenvalue {low:.3e}, largest {top:.3e}, warp {}", e.warp());
    // An imaginary axis well above rounding noise, on every platform.
    assert!(low < -1e-6 * top, "most negative {low:e}, largest {top:e}");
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
fn person_words_are_not_concepts() {
    let e = engine(Config::default());
    assert!(["we", "our", "i"].iter().all(|w| e.vocab().id(w).is_none()));
}

#[test]
fn unlinked_concepts_are_excluded_from_lengths_and_get_zero() {
    assert_eq!(lengths(&[], 0).unwrap(), Vec::<f64>::new());
    assert_eq!(lengths(&[5.0, 0.0, 0.0, 9.0], 2).unwrap(), vec![0.0, 0.0]);

    // Embed a 4-concept linked graph inside a matrix with mostly unlinked concepts.
    let sub = [
        0.0, 2.0, 0.5, 0.0,
        2.0, 0.0, 1.5, 0.0,
        0.5, 1.5, 0.0, 3.0,
        0.0, 0.0, 3.0, 0.0,
    ];
    let want = lengths(&sub, 4).unwrap();

    let n = 600;
    let slots = [3, 120, 411, 598];
    let mut big = vec![0.0; n * n];
    // Diagonal entries on unlinked concepts must still be ignored.
    big[0] = 42.0;
    for (a, &i) in slots.iter().enumerate() {
        for (b, &j) in slots.iter().enumerate() {
            big[i * n + j] = sub[a * 4 + b];
        }
    }
    let got = lengths(&big, n).unwrap();
    for i in 0..n {
        if let Some(a) = slots.iter().position(|&s| s == i) {
            assert!((got[i] - want[a]).abs() < 1e-12, "slot {i}: {} vs {}", got[i], want[a]);
        } else {
            assert_eq!(got[i], 0.0);
        }
    }
    let (d2, _) = squared_distances(&big, n, 100.0).unwrap();
    let space = Space::from_squared(&d2, n, 1e-9).unwrap();
    assert!(space.round_trip(&d2).passes());
}
