//! Small texts with answers known in advance (Woelfel: "measure something
//! where you know the answer"), run through the whole reading-to-map route.
//! Each case (a sentence) is its own document, so the reading window never
//! runs from one sentence into the next.

use delacroix_core::direction::SkewSpectrum;
use delacroix_core::space::signed_sqrt;
use delacroix_core::{Config, DistanceRule, Document, Engine, Tag, SELF};

fn cases(name: &str, tag: Tag) -> Vec<Document> {
    let path = format!("{}/../../examples/known/texts/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.replace("\r\n", "\n")
        .split("\n-1\n")
        .filter(|c| !c.trim().is_empty())
        .enumerate()
        .map(|(k, c)| Document::new(format!("{name}#{k}"), c.trim(), tag))
        .collect()
}

fn train(docs: Vec<Document>, rule: DistanceRule) -> Engine {
    Engine::train(docs, Config { distance: rule, ..Config::default() }, None, &|_, _| {}).unwrap()
}

fn d(e: &Engine, a: &str, b: &str) -> f64 {
    let id = |w: &str| e.vocab().id(w).unwrap_or_else(|| panic!("{w} is not a concept")) as usize;
    signed_sqrt(e.model().space.dist2(id(a), id(b)))
}

#[test]
fn ice_then_cream_is_common_cream_then_ice_is_rare() {
    let e = train(cases("ice_cream.txt", Tag::Text), DistanceRule::Triangle);
    let f = &e.model().f;
    let (ice, cream) = (e.vocab().id("ice").unwrap() as usize, e.vocab().id("cream").unwrap() as usize);
    let (forward, backward) = (f.get(ice, cream), f.get(cream, ice));
    assert!(forward > 5.0 * backward && backward > 0.0, "ice → cream {forward}, cream → ice {backward}");
    // The map holds the symmetric part; the direction is its own type.
    assert!((d(&e, "ice", "cream") - d(&e, "cream", "ice")).abs() < 1e-12);
    assert!(SkewSpectrum::of(f).total() > 0.0);
    let dir = e.direction(5);
    assert!(dir.lead[ice] > dir.lead[cream], "ice leads cream");
}

#[test]
fn hot_and_iced_tea_near_me_lukewarm_far() {
    let e = train(cases("tea.txt", Tag::Author), DistanceRule::Triangle);
    let (hot, iced, luke) = (d(&e, SELF, "hot"), d(&e, SELF, "iced"), d(&e, SELF, "lukewarm"));
    assert!(hot < luke && iced < luke, "SELF–hot {hot}, SELF–iced {iced}, SELF–lukewarm {luke}");
    // The measured route is a Gram matrix, so its map is flat: the tea
    // inconsistency that a judged distance table shows (examples/known/tea.csv)
    // cannot appear here as an imaginary axis.
    assert!(e.model().space.eigenvalues.iter().all(|&x| x >= -1e-10));
}

#[test]
fn jamaica_cuba_russia() {
    // Geography links Jamaica and Cuba, politics links Cuba and Russia, and
    // Jamaica and Russia never meet (Tversky's example).
    for rule in DistanceRule::ALL {
        let e = train(cases("islands.txt", Tag::Text), rule);
        let (jc, cr, jr) = (d(&e, "jamaica", "cuba"), d(&e, "cuba", "russia"), d(&e, "jamaica", "russia"));
        assert!(jc < jr && cr < jr, "{rule:?}: J–C {jc}, C–R {cr}, J–R {jr}");
        if rule == DistanceRule::Triangle {
            assert!(jr <= jc + cr + 1e-9, "a flat map keeps the triangle inequality");
        }
    }
}
