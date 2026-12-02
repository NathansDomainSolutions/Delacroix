//! Developer panels (hidden unless switched on in Settings › Advanced):
//! activations, the eigenvalue spectrum and warp, clusters, motion, the
//! self, style, the message log, direction and grammar.

use crate::app::{AppState, Tab};
use crate::theme;
use crate::theme::bar;
use delacroix_core::cluster::members;
use delacroix_core::engine::Source;
use delacroix_core::{Engine, SELF};
use eframe::egui::{self, RichText};
use std::sync::{Arc, Mutex, Weak};

/// Most rows a panel draws per frame.
const ROWS: usize = 200;

/// Every developer panel with its name.
pub const TABS: [(Tab, &str); 9] = [
    (Tab::Activations, "Activations"),
    (Tab::Eigen, "Eigenvalues · warp"),
    (Tab::Clusters, "Clusters"),
    (Tab::Motion, "Motion"),
    (Tab::SelfTab, "Self"),
    (Tab::Style, "Style"),
    (Tab::Messages, "Messages"),
    (Tab::Direction, "Direction"),
    (Tab::Grammar, "Grammar"),
];

fn muted(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(RichText::new(text.into()).color(theme::MUTED));
}

/// Signed distance on every axis (negative: an imaginary distance).
fn dist(at: &delacroix_core::space::Points, a: &[f64], b: &[f64]) -> f64 {
    delacroix_core::space::signed_sqrt(at.dist2_between(a, b))
}

/// Draw the inspector: one tab per developer panel switched on in Settings.
pub fn show(ui: &mut egui::Ui, st: &mut AppState) {
    let shown: Vec<(Tab, &str)> = TABS.into_iter().filter(|(t, _)| st.panels.contains(t)).collect();
    if !shown.iter().any(|(t, _)| *t == st.tab) {
        if let Some(&(t, _)) = shown.first() {
            st.tab = t;
        }
    }
    ui.horizontal_wrapped(|ui| {
        for (tab, name) in &shown {
            ui.selectable_value(&mut st.tab, *tab, *name);
        }
    });
    ui.separator();
    let engine = Arc::clone(&st.engine);
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if engine.is_empty() {
            muted(ui, "Nothing learned yet.");
            return;
        }
        match st.tab {
            Tab::Activations => activations(ui, st, &engine),
            Tab::Eigen => eigen(ui, &engine),
            Tab::Clusters => clusters(ui, &engine),
            Tab::Motion => motion(ui, &engine),
            Tab::SelfTab => self_tab(ui, &engine),
            Tab::Style => style(ui, &engine),
            Tab::Messages => messages(ui, &engine),
            Tab::Direction => direction(ui, &engine),
            Tab::Grammar => grammar(ui, &engine),
        }
    });
}

fn activations(ui: &mut egui::Ui, st: &AppState, e: &Engine) {
    let Some(reply) = &st.last else { return muted(ui, "Ask something to see what lights up.") };
    if reply.selected.is_empty() {
        if let [x, y, via @ ..] = reply.highlight.as_slice() {
            let via: Vec<&str> = via.iter().map(|&c| e.vocab().word(c)).collect();
            return muted(
                ui,
                format!("Strategy: {} toward {} via {}.", e.vocab().word(*x), e.vocab().word(*y), via.join(" + ")),
            );
        }
        return muted(ui, "No concepts were activated by the last input.");
    }
    muted(ui, "Selected concepts, activation, and signed distance from the thought's centroid (every axis):");
    egui::Grid::new("act").num_columns(3).striped(true).show(ui, |ui| {
        for &(i, a) in &reply.selected {
            ui.label(e.vocab().word(i));
            bar(ui, a, 160.0);
            let cur = &e.dynamics().current;
            let d = reply.centroid.as_ref().map(|c| dist(cur, cur.row(i as usize), c));
            ui.label(format!("{a:.3}   d = {}", d.map_or("–".into(), |d| format!("{d:.2}"))));
            ui.end_row();
        }
    });
}

fn eigen(ui: &mut egui::Ui, e: &Engine) {
    let s = &e.model().space;
    let (pos, neg, zero) = s.spectrum_counts();
    ui.label(format!("Warp factor {:.6}  ({pos} real, {neg} imaginary, {zero} zero eigenvalues)", s.warp()));
    muted(ui, "Warp = Σ positive / Σ all eigenvalues: 1 for a Euclidean space; it grows as meaning curves (p. 160).");
    let rt = &e.model().roundtrip;
    if rt.pairs > 0 {
        let verdict = if rt.passes() { "PASS" } else { "FAIL" };
        ui.strong(format!("Round trip: {verdict}"));
        muted(
            ui,
            format!(
                "Woelfel's rule: on every axis the coordinates rebuild the signed squared distances to within \
                 {:.1e} of the largest (distances within {:.2e}, rms {:.2e}, {} pairs). Throwing the imaginary \
                 axes away would put distances off by up to {:.2}.",
                rt.relative(),
                rt.max_error,
                rt.rms_error,
                rt.pairs,
                rt.max_error_real_only
            ),
        );
    }
    let mut worst: Vec<(usize, f64)> = e.model().inconsistency.iter().copied().enumerate().collect();
    worst.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ui.strong("Most inconsistent concepts (share of broken triangles)");
    for (i, x) in worst.iter().take(8) {
        ui.label(format!("{:<20} {:.4}", e.vocab().word(*i as u32), x));
    }
    ui.strong("Spectrum");
    let max = s.eigenvalues.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    egui::Grid::new("eig").num_columns(3).striped(true).show(ui, |ui| {
        // A big map has thousands, and each row is drawn every frame: show the
        // largest real and the largest imaginary ones, with their axis numbers.
        let indexed = s.eigenvalues.iter().copied().enumerate();
        let reals: Vec<(usize, f64)> = indexed.clone().filter(|x| x.1 > 0.0).collect();
        let imags: Vec<(usize, f64)> = indexed.filter(|x| x.1 < 0.0).collect();
        let shown = reals.iter().take(ROWS / 2).chain(imags.iter().rev().take(ROWS / 2));
        for &(k, l) in shown {
            let kind = if l > 0.0 {
                "real"
            } else if l < 0.0 {
                "imaginary"
            } else {
                "zero"
            };
            ui.label(format!("{:>4}  {kind}", k + 1));
            bar(ui, (l.abs() / max) as f32, 160.0);
            ui.label(format!("{l:.4}"));
            ui.end_row();
        }
    });
    if pos > ROWS / 2 || neg > ROWS / 2 {
        muted(
            ui,
            format!(
                "Showing the {} largest real and {} largest imaginary of {} eigenvalues; every one is kept in the map.",
                pos.min(ROWS / 2),
                neg.min(ROWS / 2),
                s.eigenvalues.len()
            ),
        );
    }
}

/// Word classes are k-means over the whole grammar: computed once per
/// grammar. The cache holds the grammar it was computed for and compares it,
/// so a later model at the same address never reuses another's classes.
fn word_classes(e: &Engine) -> Vec<Vec<u32>> {
    type Cached = Option<(delacroix_core::grammar::Grammar, Vec<Vec<u32>>)>;
    static CACHE: Mutex<Cached> = Mutex::new(None);
    let g = &e.model().grammar;
    let mut c = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((cached, classes)) = c.as_ref() {
        if cached.total == g.total && cached.words == g.words && cached.unigram == g.unigram {
            return classes.clone();
        }
    }
    let classes = g.classes(300, 12);
    *c = Some((delacroix_core::grammar::Grammar { contexts: Vec::new(), ..g.clone() }, classes.clone()));
    classes
}

fn grammar(ui: &mut egui::Ui, e: &Engine) {
    let g = &e.model().grammar;
    if g.is_empty() {
        return muted(ui, "No sentences heard yet. Load some training text.");
    }
    let runs: Vec<String> =
        g.contexts.iter().enumerate().map(|(k, c)| format!("{} after {} word(s)", c.next.len(), k + 1)).collect();
    ui.label(format!(
        "{} concept neurons + {} grammar neurons · {} tokens heard · distinct runs: {}",
        g.neurons,
        g.words.len(),
        g.total,
        runs.join(", ")
    ));
    muted(
        ui,
        "Grammar is only counted: which word followed which. Nobody told Delacroix what a noun or a verb is. \
         The classes below are words that are heard between the same neighbours (Schütze 1995).",
    );
    for (k, class) in word_classes(e).iter().enumerate() {
        let words: Vec<&str> = class.iter().take(24).map(|&t| g.surface(t, e.vocab())).collect();
        ui.strong(format!("Class {} ({} words)", k + 1, class.len()));
        ui.label(words.join(" "));
    }
}

/// The direction analysis is O(n² · axes): computed once per engine snapshot,
/// not every frame (at 2000 concepts one takes seconds).
fn cached_direction(e: &Arc<Engine>) -> Arc<delacroix_core::direction::Direction> {
    // The Weak keeps the snapshot's address from being reused while cached.
    static CACHE: Mutex<Option<(Weak<Engine>, Arc<delacroix_core::direction::Direction>)>> = Mutex::new(None);
    let mut c = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((k, d)) = c.as_ref() {
        if k.as_ptr() == Arc::as_ptr(e) {
            return Arc::clone(d);
        }
    }
    let d = Arc::new(e.direction(20));
    *c = Some((Arc::downgrade(e), Arc::clone(&d)));
    d
}

fn direction(ui: &mut egui::Ui, e: &Arc<Engine>) {
    let d = cached_direction(e);
    if d.pairs.is_empty() {
        return muted(ui, "No word order learned yet. Load some training text.");
    }
    ui.label(format!(
        "Asymmetry: {:.0}% of the word-order network runs one way (New → York is not York → New).",
        100.0 * d.skew_share
    ));
    muted(ui, "CATPAC averaged the two directions; here the skew part K = (F − Fᵀ)/2 is kept and shown.");
    let mut lead: Vec<(usize, f64)> = d.lead.iter().copied().enumerate().collect();
    lead.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let words = |v: &[(usize, f64)]| v.iter().map(|(i, _)| e.vocab().word(*i as u32)).collect::<Vec<_>>().join(", ");
    ui.strong("Tend to come first");
    ui.label(words(&lead[..lead.len().min(10)]));
    ui.strong("Tend to come after");
    let tail: Vec<(usize, f64)> = lead.iter().rev().take(10).copied().collect();
    ui.label(words(&tail));
    ui.strong("Strongest one-way pairs");
    egui::Grid::new("oneway").num_columns(2).striped(true).show(ui, |ui| {
        for p in &d.pairs {
            ui.label(format!("{} → {}", e.vocab().word(p.from), e.vocab().word(p.to)));
            ui.label(format!("{:.0}% one way", 100.0 * p.share()));
            ui.end_row();
        }
    });
    let at = &e.dynamics().current;
    if d.arrow_length(at) != 0.0 {
        let along = d.along_arrow(at);
        let mut order: Vec<(usize, f64)> = along.into_iter().enumerate().collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        ui.strong(format!("Flow arrow in the map (signed length {:.2}, every axis)", d.arrow_length(at)));
        muted(ui, "Sentences tend to travel through the space from the start pole toward the end pole.");
        ui.label(format!("Start pole: {}", words(&order[..order.len().min(8)])));
        let end: Vec<(usize, f64)> = order.iter().rev().take(8).copied().collect();
        ui.label(format!("End pole: {}", words(&end)));
    }
}

fn clusters(ui: &mut egui::Ui, e: &Engine) {
    let n = e.vocab().len();
    let merges = &e.model().merges;
    muted(
        ui,
        format!("{:?}-linkage merges on the map's signed distances (every axis), closest first.", e.config().linkage),
    );
    let name = |c: usize| {
        let m = members(merges, n, c);
        let words: Vec<&str> = m.iter().take(4).map(|&i| e.vocab().word(i as u32)).collect();
        let more = if m.len() > 4 { format!(" …+{}", m.len() - 4) } else { String::new() };
        format!("[{}{more}]", words.join(" "))
    };
    egui::Grid::new("clu").num_columns(3).striped(true).show(ui, |ui| {
        for (k, m) in merges.iter().enumerate().take(ROWS) {
            ui.label(format!("{}", n + k));
            ui.label(format!("{} + {}", name(m.left), name(m.right)));
            ui.label(format!("{:.4}  ({} concepts)", m.distance, m.size));
            ui.end_row();
        }
    });
    if merges.len() > ROWS {
        muted(ui, format!("Showing the {ROWS} closest of {} merges.", merges.len()));
    }
}

fn motion(ui: &mut egui::Ui, e: &Engine) {
    let st = e.state();
    if st.motion.is_empty() {
        return muted(ui, "Import more training data to see how concepts moved since the last training.");
    }
    if !st.new_words.is_empty() {
        muted(ui, format!("New concepts: {}", st.new_words.join(", ")));
    }
    muted(
        ui,
        "Motion is the change of each concept's signed distances to the concepts both maps share. \
         The maps are never rotated onto each other.",
    );
    egui::Grid::new("mot").num_columns(5).striped(true).show(ui, |ui| {
        ui.strong("concept");
        ui.strong("rms change");
        ui.strong("mean change");
        ui.strong("most changed relative to");
        ui.strong("");
        ui.end_row();
        for m in &st.motion {
            ui.label(&m.word);
            ui.label(format!("{:.3}", m.rms));
            ui.label(format!("{:+.3}", m.mean));
            ui.label(m.most.as_ref().map_or(String::new(), |(w, d)| format!("{w} ({d:+.3})")));
            ui.label(if m.free { "named in a message" } else { "" });
            ui.end_row();
        }
    });
}

fn self_tab(ui: &mut egui::Ui, e: &Engine) {
    let cur = &e.dynamics().current;
    let mut heavy: Vec<(usize, f64)> = e.dynamics().mass.iter().copied().enumerate().collect();
    heavy.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    match e.vocab().self_id() {
        None => muted(
            ui,
            "No SELF yet: switch on Learn from the conversation in Settings (your I/me become SELF) or import significant others (their \"you\").",
        ),
        Some(me) => {
            let p = cur.row(me as usize);
            let mut d: Vec<(u32, f64)> =
                (0..cur.n() as u32).filter(|&i| i != me).map(|i| (i, dist(cur, cur.row(i as usize), p))).collect();
            d.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            if let Some(g) = e.vocab().id("good") {
                ui.label(format!("SELF → good: {:.3}", dist(cur, cur.row(g as usize), p)));
            }
            ui.columns(2, |c| {
                c[0].strong("Nearest to SELF");
                for (i, x) in d.iter().take(10) {
                    c[0].label(format!("{}  {x:.2}", e.vocab().word(*i)));
                }
                c[1].strong("Farthest from SELF");
                for (i, x) in d.iter().rev().take(10) {
                    c[1].label(format!("{}  {x:.2}", e.vocab().word(*i)));
                }
            });
        }
    }
    let influences = &e.state().influences;
    if !influences.is_empty() {
        ui.strong("Significant others (Woelfel & Fink, pp. 153, 167)");
        for i in influences {
            ui.label(format!(
                "{} ×{}: you are {} — SELF moved from {:.2} to {:.2} away",
                i.name,
                i.significance,
                i.labels.join(", "),
                i.before,
                i.after
            ));
        }
        ui.add_space(6.0);
    }
    ui.strong("Heaviest concepts (mass is memory)");
    for (i, m) in heavy.iter().take(10) {
        let w = e.vocab().word(*i as u32);
        ui.label(format!("{}  {m:.2}", if w == SELF { "SELF" } else { w }));
    }
}

fn style(ui: &mut egui::Ui, e: &Engine) {
    let sk = &e.model().skeletons;
    if sk.is_empty() {
        return muted(ui, "No sentence skeletons yet. Load some training text.");
    }
    muted(ui, "Sentence skeletons from the training text ({} marks a slot for a concept), most frequent first:");
    egui::Grid::new("sty").num_columns(2).striped(true).show(ui, |ui| {
        for s in sk.iter().take(40) {
            ui.label(format!("{}×", s.count));
            ui.label(&s.template);
            ui.end_row();
        }
    });
}

fn messages(ui: &mut egui::Ui, e: &Engine) {
    let log = &e.state().messages;
    if log.is_empty() {
        return muted(ui, "No messages yet. Try “stars are lanterns” in the conversation.");
    }
    egui::Grid::new("msg").num_columns(4).striped(true).show(ui, |ui| {
        // The log grows with the corpus (every parseable sentence of it).
        for m in log.iter().rev().take(500) {
            let msg = &m.message;
            ui.label(if m.source == Source::Chat { "chat" } else { "text" });
            ui.label(format!("{:?} · {:?}", msg.kind, msg.direction()));
            ui.label(format!("{} | {}", msg.subjects.join(" "), msg.objects.join(" ")));
            ui.label(format!("force {:.2}  “{}”", msg.force, msg.text));
            ui.end_row();
        }
    });
    if log.len() > 500 {
        muted(ui, format!("Showing the newest 500 of {} messages.", log.len()));
    }
}
