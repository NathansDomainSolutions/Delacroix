//! §9 Dynamics: messages move concepts like masses on springs.
#![allow(clippy::needless_range_loop)] // index loops mirror the equations

mod common;
use annie_core::dynamics::Dynamics;
use annie_core::mat::Mat32;
use annie_core::space::{Coords, Points};
use annie_core::Config;
use approx::assert_abs_diff_eq;
use common::{dist, layout, pos, real_points};

fn pair() -> annie_core::Engine {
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
fn a_is_b_and_c_converges_on_the_mass_weighted_centre() {
    let rest = real_points(&[vec![0.0, 0.0], vec![6.0, 0.0], vec![0.0, 3.0]], 2);
    let mass = vec![1.0, 2.0, 3.0];
    let mut d = Dynamics::new(rest.clone(), mass.clone());
    d.converge(&[0, 1, 2], 1.0, &Mat32::zeros(3), 0.5);
    let p = [(6.0 * 2.0) / 6.0, (3.0 * 3.0) / 6.0];
    for i in 0..3 {
        for k in 0..2 {
            assert_abs_diff_eq!(d.velocity.row(i)[k], (p[k] - rest.row(i)[k]) / mass[i], epsilon = 1e-12);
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

#[test]
fn without_force_the_system_settles_to_rest_on_real_axes() {
    let rest = real_points(&[vec![0.0, 0.0], vec![5.0, 5.0]], 2);
    let mut d = Dynamics::new(rest.clone(), vec![1.0, 3.0]);
    d.current.row_mut(0)[0] = 4.0;
    d.velocity.row_mut(1)[1] = -2.0;
    d.settle(4000, 0.05, 2.0, 1.0);
    for (x, r) in d.current.coords.data.iter().zip(&rest.coords.data) {
        assert_abs_diff_eq!(x, r, epsilon = 1e-6);
    }
}

/// One real and one imaginary axis.
fn signed(rows: &[Vec<f64>]) -> Points {
    Points { coords: Coords::from_rows(rows, 2), real_dims: 1 }
}

#[test]
fn along_an_imaginary_axis_the_spring_pushes() {
    // Displaced by 1 from rest on each axis: pulled back on the real axis,
    // pushed further out on the imaginary axis (CLAUDE.md section 6). Nothing
    // flattens the imaginary axis; only the damping slows the push.
    let mut d = Dynamics::new(signed(&[vec![0.0, 0.0]]), vec![1.0]);
    d.current.row_mut(0).copy_from_slice(&[1.0, 1.0]);
    d.settle(1, 0.05, 0.0, 1.0);
    assert!(d.velocity.row(0)[0] < 0.0, "real axis: back toward rest");
    assert!(d.velocity.row(0)[1] > 0.0, "imaginary axis: away from rest");
    d.settle(200, 0.05, 2.0, 1.0);
    assert!(d.current.row(0)[0].abs() < 0.2, "the real displacement dies out: {:?}", d.current.row(0));
    assert!(d.current.row(0)[1] > 1.0, "the imaginary displacement grows: {:?}", d.current.row(0));
}

#[test]
fn a_is_b_pulls_on_real_axes_and_pushes_on_imaginary_axes() {
    // Two concepts apart on both axes. "A is B" shrinks their signed squared
    // distance: together on the real axis, apart on the imaginary axis.
    let rest = signed(&[vec![0.0, 0.0], vec![4.0, 1.0]]);
    let mut d = Dynamics::new(rest.clone(), vec![1.0, 1.0]);
    d.converge(&[0, 1], 1.0, &Mat32::zeros(2), 0.0);
    let (v0, v1) = (d.velocity.row(0).to_vec(), d.velocity.row(1).to_vec());
    assert!(v0[0] > 0.0 && v1[0] < 0.0, "real: toward each other");
    // Concept 0 sits below concept 1 on the imaginary axis: apart is down and up.
    assert!(v0[1] < 0.0 && v1[1] > 0.0, "imaginary: away from each other ({v0:?} {v1:?})");
    d.settle(1, 0.05, 0.0, 0.0);
    assert!(d.current.dist2(0, 1) < rest.dist2(0, 1), "the signed squared distance shrinks");
}

#[test]
fn elasticity_drags_linked_concepts() {
    let rest = real_points(&[vec![0.0], vec![10.0], vec![0.0]], 1);
    let mut w = Mat32::zeros(3);
    w.set(0, 2, 0.5);
    w.set(2, 0, 0.5);
    let mut d = Dynamics::new(rest, vec![1.0; 3]);
    d.converge(&[0, 1], 1.0, &w, 0.5);
    assert_abs_diff_eq!(d.velocity.row(2)[0], 0.5 * 0.5 * 5.0, epsilon = 1e-12);
}

#[test]
fn a_message_moves_each_concept_the_share_f_over_m_plus_f_in_one_step() {
    // Saltiel & Woelfel's inertia: x' = (m·x + F·P)/(m + F), axis by axis
    // with the signature: toward P on the real axis, away on the imaginary one.
    let rest = Points { coords: Coords::from_rows(&[vec![0.0, 0.0], vec![6.0, 4.0]], 2), real_dims: 1 };
    let mass = vec![1.0, 3.0];
    let mut d = Dynamics::new(rest.clone(), mass.clone());
    d.converge_on(&[0, 1], 2.0, &Mat32::zeros(2), 0.0);
    d.move_to_destination();
    let p = [(0.0 + 3.0 * 6.0) / 4.0, (0.0 + 3.0 * 4.0) / 4.0];
    for i in 0..2 {
        let share = 2.0 / (mass[i] + 2.0);
        assert_abs_diff_eq!(d.current.row(i)[0], rest.row(i)[0] + share * (p[0] - rest.row(i)[0]), epsilon = 1e-12);
        assert_abs_diff_eq!(d.current.row(i)[1], rest.row(i)[1] - share * (p[1] - rest.row(i)[1]), epsilon = 1e-12);
    }
    // No overshoot on the real axis, whatever the force, and nothing left staged.
    let mut big = Dynamics::new(rest.clone(), mass);
    big.converge_on(&[0, 1], 1e6, &Mat32::zeros(2), 0.0);
    big.move_to_destination();
    assert!(big.current.row(0)[0] <= p[0] && big.current.row(1)[0] >= p[0]);
    assert!(big.velocity.data.iter().all(|&v| v == 0.0));
}
