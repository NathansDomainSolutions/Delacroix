//! The tests that decide whether Fink's layer works (see the Phase 3 brief).
//! Hypotheses the model does *not* reproduce are kept as ignored tests that
//! state Fink's prediction, so `cargo test -- --ignored` shows them failing.

use delacroix_core::bench::{adjusted_rand, swing_groups};
use delacroix_core::fink::{FinkConfig, Formulation, Mind, Outcome, Settling};
use delacroix_core::space::{Coords, Points};
use delacroix_core::{Config, DistanceRule, Document, Engine, Tag, SELF};

fn pts(rows: &[Vec<f64>], real: usize) -> Points {
    Points { coords: Coords::from_rows(rows, rows[0].len()), real_dims: real }
}

fn links(n: usize, diag: &[f64], off: &[(usize, usize, f64)]) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        s[i * n + i] = diag[i];
    }
    for &(i, j, v) in off {
        s[i * n + j] = v;
        s[j * n + i] = v;
    }
    s
}

/// Formulation A unless a test says otherwise.
fn cfg() -> FinkConfig {
    FinkConfig { damping: 0.05, max_cycles: 4000.0, formulation: Formulation::Springs, ..FinkConfig::default() }
}

/// Fink's one-belief layout: a concept on a line, an anchoring spring to a
/// fixed point, and a message spring toward a fixed message position.
fn belief(ka: f64, km: f64, discrepancy: f64, c: &FinkConfig) -> (Mind, Settling) {
    let home = pts(&[vec![0.0], vec![10.0], vec![20.0]], 1);
    let s = links(3, &[1.0, 1.0, 1.0], &[(0, 1, ka)]);
    let mut m = Mind::new(home, &s, &[0; 9], 0.0, 1.0, c);
    m.pinned = vec![true, false, true];
    m.add_message(1, 2, (10.0 - discrepancy).powi(2), km);
    let st = m.settle(&[1], c);
    (m, st)
}

/// Angular frequency from zero crossings around the final value.
fn frequency(st: &Settling) -> f64 {
    let (t, x) = (&st.times, &st.traces[0]);
    let last = *x.last().unwrap();
    let crossings: Vec<f64> = (1..x.len()).filter(|&k| (x[k - 1] - last) * (x[k] - last) < 0.0).map(|k| t[k]).collect();
    std::f64::consts::PI * (crossings.len() - 1) as f64 / (crossings[crossings.len() - 1] - crossings[0])
}

fn amplitude(st: &Settling) -> f64 {
    st.traces[0].iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

#[test]
fn the_equilibrium_is_finks_equation_2() {
    // ΔP = K_message·D / (K_anchor + K_message) (Fink, Kaplowitz & Hubbard
    // 2002, eq. 2), in the linear range (small discrepancy).
    for (ka, km) in [(1.0, 1.0), (3.0, 1.0), (1.0, 3.0)] {
        let d = 0.5;
        let (m, st) = belief(ka, km, d, &cfg());
        let moved = m.at.row(1)[0] - 10.0;
        let fink = km * d / (ka + km);
        assert_eq!(st.outcome, Outcome::Damped);
        assert!((moved - fink).abs() < 0.03 * fink.max(0.1), "K_a {ka} K_m {km}: moved {moved}, Fink {fink}");
    }
}

#[test]
fn frequency_rises_with_anchoring_stiffness() {
    // Hypothesis 1c: the stronger the anchoring, the faster the swing.
    let (_, soft) = belief(1.0, 1.0, 0.5, &cfg());
    let (_, stiff) = belief(3.0, 1.0, 0.5, &cfg());
    let (fs, fh) = (frequency(&soft), frequency(&stiff));
    assert!(fh > 1.2 * fs, "{fs} → {fh}");
    assert!((fh / fs - (4.0f64 / 2.0).sqrt()).abs() < 0.1, "√(K/m): {}", fh / fs);
}

#[test]
#[ignore = "not reproduced: with linear springs the frequency does not depend on discrepancy (as Fink's own data found: Kaplowitz et al. 1983; Fink et al. 2002); H2 needs his postulate that message stiffness falls with discrepancy, which would be a designed parameter"]
fn frequency_falls_with_discrepancy() {
    let (_, small) = belief(1.0, 1.0, 0.5, &cfg());
    let (_, large) = belief(1.0, 1.0, 4.0, &cfg());
    assert!(frequency(&large) < frequency(&small), "{} vs {}", frequency(&small), frequency(&large));
}

#[test]
fn amplitude_tracks_the_attitude_change() {
    // Hypothesis 3: the swing's amplitude grows with the final change.
    let mut last = (0.0, 0.0);
    for d in [0.5, 1.0, 2.0, 4.0] {
        let (m, st) = belief(1.0, 1.0, d, &cfg());
        let change = m.at.row(1)[0] - 10.0;
        let amp = amplitude(&st);
        assert!(change > last.0 && amp > last.1, "D {d}: change {change}, amplitude {amp}");
        assert!(
            (amp / change - 2.0).abs() < 0.15,
            "starting from rest, the swing reaches twice the change: {}",
            amp / change
        );
        last = (change, amp);
    }
}

/// SELF between two alternatives: in the continuous choice the alternatives
/// are compatible (a middle ground exists), in the dichotomous one they
/// inhibit each other.
fn choice(opposed: bool, form: Formulation) -> Settling {
    let rows = if opposed {
        vec![vec![0.0, 0.0], vec![6.0, 0.0], vec![-6.0, 0.0], vec![0.0, 5.0], vec![0.0, -5.0]]
    } else {
        vec![vec![0.0, -1.0], vec![4.0, 1.0], vec![-4.0, 1.0], vec![0.0, 4.0], vec![0.0, -5.0]]
    };
    let s = links(
        5,
        &[1.0; 5],
        &[(0, 1, 0.5), (0, 2, 0.5), (1, 2, 0.5), (0, 3, 0.2), (0, 4, 0.2), (1, 3, 0.1), (2, 4, 0.1), (3, 4, 0.1)],
    );
    let c = FinkConfig { formulation: form, ..cfg() };
    let mut m = Mind::new(pts(&rows, 2), &s, &[0; 25], 0.0, 100.0, &c);
    m.add_message(0, 1, 0.0, 0.5);
    m.add_message(0, 2, 0.0, 0.5);
    m.settle(&[0], &c)
}

#[test]
#[ignore = "not reproduced: in both formulations the opposed (dichotomous) choice settles sooner, not later, than the compatible one"]
fn difficult_two_way_choices_swing_more_and_longer() {
    // Hypothesis 10.
    for form in [Formulation::Springs, Formulation::StuartLandau] {
        let (hard, easy) = (choice(true, form), choice(false, form));
        let changes = |s: &Settling| Settling::changes_of_direction(&s.traces[0], 0.04 * amplitude(s).max(1e-12));
        assert!(changes(&hard) > changes(&easy) && hard.cycles > easy.cycles, "{form:?}");
    }
}

fn square() -> (Points, Vec<f64>) {
    let home = pts(&[vec![-5.0, -5.0], vec![5.0, -5.0], vec![-5.0, 5.0], vec![5.0, 5.0]], 2);
    let s = links(4, &[1.0, 2.0, 1.5, 3.0], &[(0, 1, 0.5), (1, 2, 0.3), (2, 3, 0.4), (0, 3, 0.2), (0, 2, 0.1)]);
    (home, s)
}

#[test]
fn feedback_at_peak_tension_makes_thinking_chaotic() {
    // Cognitive responses at the turning points (Fink's resonance) change the
    // stiffness mid-swing: the largest Lyapunov exponent rises. Fink et al.
    // (2002) found a median of about 0.30 in people's trajectories.
    for form in [Formulation::Springs, Formulation::StuartLandau] {
        let (home, s) = square();
        let exponent = |feedback: bool| {
            let c = FinkConfig { feedback, damping: 0.02, formulation: form, ..cfg() };
            let mut m = Mind::new(home.clone(), &s, &[0; 16], 0.0, 100.0, &c);
            m.add_message(0, 3, 4.0, 1.0);
            m.lyapunov(&c, 300.0)
        };
        let (off, on) = (exponent(false), exponent(true));
        eprintln!("{form:?}: largest Lyapunov exponent per cycle, feedback off {off:.3}, on {on:.3}");
        assert!(on > 0.05 && on > 1.5 * off.max(0.0) + 0.02, "{form:?}: off {off}, on {on}");
    }
}

/// Two clusters, strongly linked inside and weakly across; the message
/// says a concept of one cluster *is* a concept of the other.
fn contradiction(form: Formulation) -> (Settling, Mind) {
    let rows: Vec<Vec<f64>> =
        vec![vec![-10.0, 0.5], vec![-11.0, -0.5], vec![-9.0, 0.0], vec![10.0, 0.5], vec![11.0, -0.5], vec![9.0, 0.0]];
    let mut off = vec![];
    for g in [[0, 1, 2], [3, 4, 5]] {
        for x in 0..3 {
            for y in x + 1..3 {
                off.push((g[x], g[y], 1.0));
            }
        }
    }
    for x in 0..3 {
        for y in 3..6 {
            off.push((x, y, 0.05));
        }
    }
    let c = FinkConfig { formulation: form, ..cfg() };
    let mut m = Mind::new(pts(&rows, 2), &links(6, &[2.0; 6], &off), &[0; 36], 0.0, 100.0, &c);
    m.add_message(0, 3, 0.0, 2.0);
    (m.settle(&[0, 3], &c), m)
}

#[test]
fn a_contradicting_message_splits_the_concepts_into_two_camps() {
    // Formulation B: the inhibition of the centred links freezes the swing
    // with each cluster in its own camp (oscillation death).
    let (st, _) = contradiction(Formulation::StuartLandau);
    match st.outcome {
        Outcome::OscillationDeath { camps } => {
            let mut c = camps.clone();
            c.sort();
            assert_eq!(c, [vec![0, 1, 2], vec![3, 4, 5]], "{camps:?}");
        }
        other => panic!("expected oscillation death, got {other:?}"),
    }
    // Formulation A is a spring network: apart from its damping it conserves
    // energy, so nothing but the damping can stop it.
    let (st, _) = contradiction(Formulation::Springs);
    assert_eq!(st.outcome, Outcome::Damped);
}

#[test]
fn old_links_slacken_and_die_out_by_overdamping_with_rest_lengths_unchanged() {
    let home = pts(&[vec![0.0], vec![10.0], vec![20.0]], 1);
    let s = links(3, &[1.0, 1.0, 1.0], &[(0, 1, 1.0)]);
    let c = FinkConfig { recency: 300.0, damping: 0.3, ..cfg() };
    let run = |age: f64| {
        let mut m = Mind::new(home.clone(), &s, &[0; 9], age, 1.0, &c);
        m.pinned = vec![true, false, true];
        m.add_message(1, 2, 81.0, 1.0);
        m.springs[1].last = 0.0; // the message is as old as the anchors
        let st = m.settle(&[1], &c);
        let changes = Settling::changes_of_direction(&st.traces[0], 0.04 * amplitude(&st).max(1e-12));
        (m, st, changes)
    };
    let (fresh, _, swings) = run(0.0);
    let (old, st, none) = run(3000.0);
    assert!(swings >= 3, "fresh links oscillate ({swings} reversals)");
    assert_eq!(none, 0, "old links settle without swinging");
    assert_eq!(st.outcome, Outcome::Damped);
    let (k, m) = (old.effective_stiffness(1, c.recency), old.mass[1]);
    assert!(c.damping * c.damping > 4.0 * k * m, "overdamped: C² > 4Km");
    assert!(fresh.effective_stiffness(1, c.recency) > 1e3 * k);
    assert_eq!(old.springs[0].rest2, fresh.springs[0].rest2, "recency never moves the rest length");
}

fn train(docs: Vec<Document>, config: Config) -> Engine {
    Engine::train(docs, config, None, &|_, _| {}).unwrap()
}

fn fink_on(formulation: Formulation) -> Config {
    Config { fink: FinkConfig { enabled: true, formulation, ..cfg() }, ..Config::default() }
}

#[test]
fn credibility_emerges_from_the_link_to_self() {
    // No credibility parameter: the same label moves SELF more when it comes
    // from a speaker SELF is strongly linked to.
    // SELF is anchored to the brave things it reads about; mom is often
    // with SELF, the stranger once.
    let mine = "I call mom every day. Mom and I cook dinner. I love my mom. Mom helps me. \
                I read about brave people who climb steep mountains. I like quiet books. \
                Brave soldiers fight while I read old books. I met a stranger once.";
    let e = train(vec![Document::new("mine", mine, Tag::Author)], fink_on(Formulation::Springs));
    let pull = |who: &str| {
        let before = e.attitude("brave").unwrap();
        let (_, moved) = e.respond(&format!("{who} says I am brave"));
        before - moved.expect("a label moves SELF").attitude("brave").unwrap()
    };
    let (mom, stranger) = (pull("Mom"), pull("stranger"));
    eprintln!("SELF moved toward brave: from mom {mom:.3}, from the stranger {stranger:.3}");
    assert!(mom > 1.5 * stranger && mom > 0.0, "mom {mom}, stranger {stranger}");
    let id = |w: &str| e.vocab().id(w).unwrap() as usize;
    let n = e.vocab().len();
    let s = |a: usize, b: usize| e.model().w.data()[a * n + b];
    assert!(s(id("mom"), id(SELF)) > s(id("stranger"), id(SELF)), "the learned links are the only difference");
}

#[test]
fn every_settling_is_reported() {
    let docs =
        vec![Document::new("t", "stars light water. stars shine. water flows. lanterns glow bright.", Tag::Text)];
    for form in [Formulation::Springs, Formulation::StuartLandau] {
        let e = train(docs.clone(), fink_on(form));
        let (_, moved) = e.respond("stars are lanterns");
        let moved = moved.unwrap();
        let reports = &moved.state().settlings;
        assert_eq!(reports.len(), 1);
        assert!(["damping", "oscillation death", "still swinging"].contains(&reports[0].ended_by.as_str()));
    }
}

#[test]
fn the_round_trip_still_holds_after_learning() {
    // Learning moves positions only by retraining; every axis is kept.
    for rule in [DistanceRule::Triangle, DistanceRule::Pony] {
        let c = Config { distance: rule, learn_from_chat: true, ..fink_on(Formulation::Springs) };
        let first =
            train(vec![Document::new("t", "stars light water. stars shine. water flows.", Tag::Text)], c.clone());
        let (_, moved) = first.respond("stars are lanterns");
        let docs = vec![
            Document::new("t", "stars light water. stars shine. water flows.", Tag::Text),
            Document::new("chat", "stars are lanterns", Tag::Author),
        ];
        let second = Engine::train(docs, c, moved.as_ref(), &|_, _| {}).unwrap();
        assert!(second.model().roundtrip.passes(), "{rule:?}: {:?}", second.model().roundtrip);
    }
}

#[test]
fn groups_that_swing_in_step_match_galileos_clusters_on_the_cities() {
    // Pony's cities example lives in the reference bundle beside the
    // repository (never committed); skip when it is not there.
    let path = format!("{}/../../../../wolf-reference/woelfel/pony/CITIES.TXT", env!("CARGO_MANIFEST_DIR"));
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skipped: {path} not found");
        return;
    };
    let docs: Vec<Document> = text
        .replace("\r\n", "\n")
        .split("\n-1\n")
        .filter(|c| !c.trim().is_empty())
        .map(|c| Document::new("case", c.trim(), Tag::Text))
        .collect();
    // On the default (flat, frequency-dominated) map Galileo's own dendrogram
    // is degenerate on these short cases (one cluster holds nearly
    // everything), so the comparison that decides runs on Pony's route; the
    // rest is printed for the record. Formulation A does not reproduce the
    // clusters.
    for rule in [DistanceRule::Triangle, DistanceRule::Pony] {
        let e = train(docs.clone(), Config { distance: rule, ..Config::default() });
        // (Formulation A's numbers are in `delacroix-cli fink`; it is slow here.)
        let form = Formulation::StuartLandau;
        let (_, _, ari) = swing_groups(&e, &FinkConfig { formulation: form, ..cfg() }, 3, 400.0);
        eprintln!("cities, {rule:?} map, {form:?}: adjusted Rand index of swing groups vs Galileo clusters {ari:.3}");
        if rule == DistanceRule::Pony {
            assert!(ari > 0.5, "{ari}");
        }
    }
}

#[test]
fn adjusted_rand_index_is_sane() {
    assert_eq!(adjusted_rand(&[0, 0, 1, 1], &[1, 1, 0, 0]), 1.0);
    assert!(adjusted_rand(&[0, 1, 0, 1], &[0, 0, 1, 1]) < 0.0);
}
