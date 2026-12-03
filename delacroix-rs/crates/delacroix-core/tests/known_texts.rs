//! Small texts with answers known in advance (Woelfel: "measure something
//! where you know the answer"), run through the whole reading-to-map route.
//! Each case (a sentence) is its own document, so the reading window never
//! runs from one sentence into the next.

use delacroix_core::direction::SkewSpectrum;
use delacroix_core::space::signed_sqrt;
use delacroix_core::{Config, Document, Engine, Tag};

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

fn train(docs: Vec<Document>) -> Engine {
    Engine::train(docs, Config::default(), None, &|_, _| {}).unwrap()
}

fn d(e: &Engine, a: &str, b: &str) -> f64 {
    let id = |w: &str| e.vocab().id(w).unwrap_or_else(|| panic!("{w} is not a concept")) as usize;
    signed_sqrt(e.model().space.dist2(id(a), id(b)))
}

#[test]
fn ice_then_cream_is_common_cream_then_ice_is_rare() {
    let e = train(cases("ice_cream.txt", Tag::Text));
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
fn hot_and_iced_tea_are_loved_lukewarm_is_not() {
    // Hot and iced tea both sit near "love", lukewarm far from it, though
    // lukewarm lies between hot and iced in temperature. No flat map can
    // place an ideal point that way; the curved map can.
    let e = train(cases("tea.txt", Tag::Text));
    let (hot, iced, luke) = (d(&e, "love", "hot"), d(&e, "love", "iced"), d(&e, "love", "lukewarm"));
    assert!(hot < luke && iced < luke, "love–hot {hot}, love–iced {iced}, love–lukewarm {luke}");
    let (_, imag, _) = e.model().space.spectrum_counts();
    let ev = &e.model().space.eigenvalues;
    let top = ev.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let low = ev.iter().fold(0.0f64, |m, &x| m.min(x));
    assert!(low < -1e-6 * top, "the tea map is curved, well above rounding: {low:e} vs {top:e}");
    eprintln!("tea: love–hot {hot:.3}, love–iced {iced:.3}, love–lukewarm {luke:.3}, hot–iced {:.3}, warp {:.4}, {imag} imaginary axes", d(&e, "hot", "iced"), e.warp());
}

#[test]
fn jamaica_cuba_russia() {
    // Geography links Jamaica and Cuba, politics links Cuba and Russia, and
    // Jamaica and Russia never meet (Tversky's example).
    let e = train(cases("islands.txt", Tag::Text));
    let (jc, cr, jr) = (d(&e, "jamaica", "cuba"), d(&e, "cuba", "russia"), d(&e, "jamaica", "russia"));
    assert!(jc < jr && cr < jr, "J–C {jc}, C–R {cr}, J–R {jr}");
}
