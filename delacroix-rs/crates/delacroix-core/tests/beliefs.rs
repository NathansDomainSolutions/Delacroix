//! Items from the fidelity review: text messages as forces, significant
//! others shaping SELF, the CATPAC classic preset, and the message generator
//! in curved spaces (every axis kept, no real-axes-only answer).

use delacroix_core::mat::Mat32;
use delacroix_core::preset::Preset;
use delacroix_core::space::{distances, signed_sqrt, Coords, Points, Space};
use delacroix_core::{Config, Document, Engine, Tag, SELF};

fn quiet(_: f32, _: &str) {}

/// Signed distance between two concepts' current positions, every axis.
fn dist(e: &Engine, a: &str, b: &str) -> f64 {
    let (i, j) = (e.vocab().id(a).unwrap() as usize, e.vocab().id(b).unwrap() as usize);
    e.dynamics().current.distance(i, j)
}

/// Signed distance between two words in some positions.
fn gap(e: &Engine, at: &Points, a: &str, b: &str) -> f64 {
    let (i, j) = (e.vocab().id(a).unwrap() as usize, e.vocab().id(b).unwrap() as usize);
    signed_sqrt(at.dist2(i, j))
}

/// Two groups of words; within a group every pair is linked weakly.
fn two_groups() -> Mat32 {
    let mut w = Mat32::zeros(6);
    for g in [[0, 1, 2], [3, 4, 5]] {
        for &i in &g {
            for &j in &g {
                if i != j {
                    w.set(i, j, 0.01);
                }
            }
        }
    }
    w
}

#[test]
fn direct_links_sit_on_the_fixed_standard() {
    // Nothing stretches tiny links over the full range: never together is
    // exactly the criterion, a weak link barely below it.
    let d = distances(&two_groups(), 100.0);
    assert!(d[1] > 98.9 && d[1] < 100.0 && d[3] == 100.0, "{} {}", d[1], d[3]);
    let space = Space::from_distances(&d, 6, 1e-9).unwrap();
    let d2: Vec<f64> = d.iter().map(|x| x * x).collect();
    assert!(space.round_trip(&d2).passes());
}

#[test]
fn assertions_in_training_text_move_the_map_for_good() {
    let base = "stars shine above dark water. lanterns glow beside wet roads. stars shine bright. \
                lanterns glow warm. dark water flows. wet roads wind. bright stars. warm lanterns.";
    let train = |extra: &str| {
        let docs = vec![Document::new("t", format!("{base} {extra}"), Tag::Text)];
        Engine::train(docs, Config::default(), None, &quiet).unwrap()
    };
    let plain = train("stars water lanterns roads.");
    let claimed = train("Stars are lanterns.");
    assert!(space_gap_of(&claimed) > 1.0, "they start apart");
    assert!(claimed.state().messages.iter().any(|m| m.message.text == "Stars are lanterns."));
    // The claim moved the rest positions (not just a transient push).
    let rest_gap = |e: &Engine| gap(e, &e.dynamics().rest, "stars", "lanterns");
    let space_gap = |e: &Engine| gap(e, &e.model().space.points(), "stars", "lanterns");
    assert!(rest_gap(&claimed) < space_gap(&claimed), "the assertion pulled them together");
    assert!((rest_gap(&plain) - space_gap(&plain)).abs() < 1e-9, "no assertion, no imprint");
}

#[test]
fn significant_others_pull_self_toward_their_average_expectation() {
    let mine = "I walk by the river. I read old books. I watch the stars at night.";
    let corpus = "Brave people climb mountains. Lazy people sleep late. Kind people help strangers. \
                  Mountains are steep. Strangers need help. Late nights are long.";
    let train = |others: Vec<Document>| {
        let mut docs = vec![Document::new("mine", mine, Tag::Author), Document::new("c", corpus, Tag::Text)];
        docs.extend(others);
        let c = Config { text_force: 0.0, ..Config::default() };
        Engine::train(docs, c, None, &quiet).unwrap()
    };
    let alone = train(Vec::new());
    assert!(alone.state().influences.is_empty());
    let mom = Document::other("Mom.txt", "You are brave.", 3.0);
    let coach = Document::other("Coach.txt", "You are lazy.", 1.0);
    let both = train(vec![mom, coach]);
    let infl = &both.state().influences;
    assert_eq!(infl.len(), 2);
    let by = |n: &str| infl.iter().find(|i| i.name == n).unwrap();
    assert_eq!(by("Mom").labels, vec!["brave"]);
    assert_eq!(by("Mom").significance, 3.0);
    assert!(infl.iter().all(|i| i.after < i.before), "SELF moved toward every expectation");
    // The more significant other wins: SELF ends nearer to "brave" than to "lazy".
    // Who matters more decides where SELF goes: weighting Coach more leaves
    // SELF nearer "lazy" and farther from "brave" than weighting Mom more.
    let swapped = train(vec![
        Document::other("Mom.txt", "You are brave.", 1.0),
        Document::other("Coach.txt", "You are lazy.", 3.0),
    ]);
    assert!(dist(&swapped, SELF, "lazy") < dist(&both, SELF, "lazy"));
    assert!(along(&swapped) > along(&both) + 0.05, "{} vs {}", along(&swapped), along(&both));
}

#[test]
fn reported_chat_labels_move_only_self() {
    let docs = vec![
        Document::new("mine", "I like quiet rivers. I read books.", Tag::Author),
        Document::new("c", "Brave people climb mountains. Mountains are steep and brave.", Tag::Text),
    ];
    let standard = {
        let mut c = Config::default();
        c.fink.enabled = false; // the standard dynamics move the map
        c
    };
    let e = Engine::train(docs, standard, None, &quiet).unwrap();
    let (reply, moved) = e.respond("Mom says I am brave");
    let moved = moved.expect("a label moves the self point");
    assert_eq!(reply.messages[0].message.speaker.as_deref(), Some("Mom"));
    assert!(dist(&moved, SELF, "brave") < dist(&e, SELF, "brave"));
    let brave = e.vocab().id("brave").unwrap() as usize;
    let (before, after) = (e.dynamics().current.row(brave), moved.dynamics().current.row(brave));
    let shift: f64 = before.iter().zip(after).map(|(a, b)| (a - b).abs()).sum();
    assert!(shift < 1e-6, "the label itself stays put");
}

#[test]
fn catpac_classic_preset_trains() {
    let c = Preset::CatpacClassic.apply(&Config::default());
    let docs = vec![Document::new("t", "stars light water. stars water light. gardens grow.", Tag::Text)];
    let e = Engine::train(docs, c, None, &quiet).unwrap();
    assert_eq!(e.config().decay, 0.9);
    assert!(!e.reply("stars").text.is_empty());
}

#[test]
fn message_generator_says_when_the_curved_space_has_no_answer() {
    // Target is an imaginary distance away: ⟨t,t⟩ = 1 − 4 < 0. Every axis is
    // kept, so the signed angle is undefined and there is no answer; the
    // generator says so instead of measuring on the real axes alone.
    let real = Coords::from_rows(&[vec![0.0], vec![1.0], vec![0.6], vec![-1.0]], 1);
    let imag = Coords::from_rows(&[vec![0.0], vec![2.0], vec![0.0], vec![0.0]], 1);
    let e = Engine::with_layout(Config::default(), &["s", "t", "near", "away"], real, imag).unwrap();
    assert!(e.strategies(0, 1).is_empty(), "undefined in the curved metric");
    let (reply, moved) = e.respond("move s toward t");
    assert!(moved.is_none());
    assert!(reply.text.contains("imaginary"), "{}", reply.text);
    assert!(!reply.text.contains("pair s with"), "{}", reply.text);
}

fn space_gap_of(e: &Engine) -> f64 {
    gap(e, &e.model().space.points(), "stars", "lanterns")
}

/// Where SELF sits along the line from "brave" (0) to "lazy" (1), measured
/// with the signed metric on every axis.
fn along(e: &Engine) -> f64 {
    let cur = &e.dynamics().current;
    let row = |w: &str| cur.row(e.vocab().id(w).unwrap() as usize).to_vec();
    let (me, a, b) = (row(SELF), row("brave"), row("lazy"));
    let ab: Vec<f64> = b.iter().zip(&a).map(|(x, y)| x - y).collect();
    let am: Vec<f64> = me.iter().zip(&a).map(|(m, y)| m - y).collect();
    cur.dot(&am, &ab) / cur.dot(&ab, &ab)
}
