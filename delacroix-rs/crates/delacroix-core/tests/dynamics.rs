//! §9 Dynamics: messages move concepts like masses on springs.
#![allow(clippy::needless_range_loop)] // index loops mirror the equations

mod common;
use delacroix_core::dynamics::Dynamics;
use delacroix_core::mat::Mat32;
use delacroix_core::space::{Coords, Points};
use delacroix_core::Config;
use approx::assert_abs_diff_eq;
use common::{dist, layout, pos, real_points};

fn pair() -> delacroix_core::Engine {
    layout(&["alpha", "beta", "gamma"], &[(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)], Config::default())
}

#[test]
fn a_is_b_pulls_both_and_the_lighter_moves_farther() {
    let (_, heavy) = pair().respond("beta remains the same");
    let heavy = heavy.unwrap();
    let (_, moved) = heavy.respond("alpha is beta");
    let moved = moved.unwrap();
    let da = pos(&moved, "alpha")[0] - pos(&heavy, "alpha")[0];
    let db = pos(&moved, "beta")[0] - pos(&heavy, "beta")[0];
    assert!(da > 0.0 && db < 0.0, "toward each other: {da} {db}");
    assert!(da.abs() > db.abs(), "lighter alpha moves farther: {da} {db}");
}

#[test]
fn a_is_b_and_c_moves_each_concept_toward_the_mass_weighted_centre() {
    // Saltiel & Woelfel: x' = (m·x + F·P)/(m + F), P the mass-weighted centre.
    let rest = real_points(&[vec![0.0, 0.0], vec![6.0, 0.0], vec![0.0, 3.0]], 2);
    let mass = vec![1.0, 2.0, 3.0];
    let mut d = Dynamics::new(rest.clone(), mass.clone());
    d.converge_on(&[0, 1, 2], 1.0);
    d.move_to_destination(&Mat32::zeros(3), 0.5);
    let p = [(6.0 * 2.0) / 6.0, (3.0 * 3.0) / 6.0];
    for i in 0..3 {
        for k in 0..2 {
            let want = (mass[i] * rest.row(i)[k] + p[k]) / (mass[i] + 1.0);
            assert_abs_diff_eq!(d.current.row(i)[k], want, epsilon = 1e-12);
        }
    }
    // Through the parser too: all three concepts move.
    let (_, moved) = pair().respond("alpha is beta and gamma");
    let moved = moved.unwrap();
    for w in ["alpha", "beta", "gamma"] {
        assert!(dist(&pos(&moved, w), &pos(&pair(), w)) > 0.0, "{w} moved");
    }
}

#[test]
fn hortatory_moves_less_than_existential() {
    let base = pair();
    let (_, e1) = base.respond("alpha is beta");
    let (_, e2) = base.respond("alpha should be beta");
    let d1 = dist(&pos(&e1.unwrap(), "alpha"), &pos(&base, "alpha"));
    let d2 = dist(&pos(&e2.unwrap(), "alpha"), &pos(&base, "alpha"));
    assert!(d2 < d1 && d2 > 0.0, "{d2} < {d1}");
}

#[test]
fn remains_the_same_adds_mass_without_motion() {
    let base = pair();
    let (reply, e) = base.respond("Alpha remains the same.");
    let e = e.unwrap();
    assert_eq!(reply.messages.len(), 1);
    assert_eq!(e.dynamics().mass[0], base.dynamics().mass[0] + 1.0);
    assert_eq!(e.dynamics().current, base.dynamics().current);
}

/// One real and one imaginary axis.
fn signed(rows: &[Vec<f64>]) -> Points {
    Points { coords: Coords::from_rows(rows, 2), real_dims: 1 }
}

#[test]
fn a_is_b_pulls_on_real_axes_and_pushes_on_imaginary_axes() {
    // Two concepts apart on both axes. "A is B" shrinks their signed squared
    // distance: together on the real axis, apart on the imaginary axis.
    let rest = signed(&[vec![0.0, 0.0], vec![4.0, 1.0]]);
    let mut d = Dynamics::new(rest.clone(), vec![1.0, 1.0]);
    d.converge_on(&[0, 1], 1.0);
    d.move_to_destination(&Mat32::zeros(2), 0.0);
    let (x0, x1) = (d.current.row(0).to_vec(), d.current.row(1).to_vec());
    assert!(x0[0] > 0.0 && x1[0] < 4.0, "real: toward each other ({x0:?} {x1:?})");
    // Concept 0 sits below concept 1 on the imaginary axis: apart is down and up.
    assert!(x0[1] < 0.0 && x1[1] > 1.0, "imaginary: away from each other ({x0:?} {x1:?})");
    assert!(d.current.dist2(0, 1) < rest.dist2(0, 1), "the signed squared distance shrinks");
}

#[test]
fn elasticity_drags_linked_concepts() {
    let rest = real_points(&[vec![0.0], vec![10.0], vec![0.0]], 1);
    let mut w = Mat32::zeros(3);
    w.set(0, 2, 0.5);
    w.set(2, 0, 0.5);
    let mut d = Dynamics::new(rest, vec![1.0; 3]);
    d.converge_on(&[0, 1], 1.0);
    d.move_to_destination(&w, 0.5);
    // Concept 0 moves (5 − 0)/2 = 2.5; concept 2 follows by 0.5 · 0.5 of that.
    assert_abs_diff_eq!(d.current.row(0)[0], 2.5, epsilon = 1e-12);
    assert_abs_diff_eq!(d.current.row(2)[0], 0.5 * 0.5 * 2.5, epsilon = 1e-12);
}

#[test]
fn many_messages_at_once_never_overshoot_and_ignore_order() {
    // Thirty assertions pulling concept 0 toward concept 1: the weighted
    // average (m·x + Σ F·P)/(m + Σ F) stays between them.
    let rest = real_points(&[vec![0.0], vec![10.0]], 1);
    let mut d = Dynamics::new(rest, vec![1.0, 1e9]);
    for _ in 0..30 {
        d.converge_on(&[0, 1], 1.0);
    }
    d.move_to_destination(&Mat32::zeros(2), 0.0);
    let x = d.current.row(0)[0];
    assert!(x > 9.0 && x < 10.0, "{x}");
    assert!(d.velocity.data.iter().all(|&v| v == 0.0), "nothing left staged");
}
