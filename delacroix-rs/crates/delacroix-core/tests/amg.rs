//! §9 AMG (masses all 1) and the `move` / `test` commands.

mod common;
use delacroix_core::amg::{generate, AmgParams, SignedPoints};
use delacroix_core::space::Coords;
use delacroix_core::Config;
use approx::assert_abs_diff_eq;
use common::{layout, pos};

fn params() -> AmgParams {
    AmgParams { max_concepts: 4, candidates: 12, tol: 1e-9 }
}

fn points(rows: &[Vec<f64>], real_dims: usize) -> SignedPoints {
    SignedPoints { coords: Coords::from_rows(rows, rows[0].len()), real_dims }
}

#[test]
fn case1_two_concepts_hit_the_target_exactly() {
    let p = points(&[vec![0.0, 0.0], vec![10.0, 0.0], vec![2.0, 2.0], vec![2.0, -2.0]], 2);
    let best = &generate(&p, &[1.0; 4], 0, 1, &params())[0];
    assert_eq!(best.concepts, vec![2, 3]);
    assert_eq!(best.angle, 0.0);
    assert_eq!(best.closest, 0.0);
    assert_abs_diff_eq!(best.percent, 500.0, epsilon = 1e-12);
}

#[test]
fn case2_imaginary_axis_uses_the_signed_metric() {
    let p = points(&[vec![0.0, 0.0, 0.0], vec![4.0, 0.0, 1.0], vec![2.0, 1.0, 0.5]], 2);
    let opts = generate(&p, &[1.0; 3], 0, 1, &params());
    assert_eq!(opts.len(), 1);
    let expect = (7.5 / (4.75f64 * 15.0).sqrt()).acos().to_degrees();
    assert_abs_diff_eq!(opts[0].angle, expect, epsilon = 1e-10);
    assert_abs_diff_eq!(opts[0].percent, 100.0 * 7.5 / 4.75, epsilon = 1e-10);
    // |cos θ| > 1: undefined in curved space, so no options.
    let p = points(&[vec![0.0, 0.0, 0.0], vec![4.0, 0.0, 1.0], vec![2.0, 0.0, 1.99]], 2);
    assert!(generate(&p, &[1.0; 3], 0, 1, &params()).is_empty());
}

fn case3() -> delacroix_core::Engine {
    let words = ["origin", "target", "near", "far", "behind"];
    let pts = [(0.0, 0.0), (4.0, 0.0), (2.0, 0.1), (2.0, 3.0), (-1.0, 0.0)];
    layout(&words, &pts, Config::default())
}

#[test]
fn case3_move_command_picks_near() {
    let e = case3();
    let best = &e.strategies(0, 1)[0];
    assert_eq!(best.concepts, vec![2]);
    assert_abs_diff_eq!(best.angle, 0.1f64.atan2(2.0).to_degrees(), epsilon = 1e-10);
    let (reply, moved) = e.respond("move origin toward target");
    assert!(reply.text.contains("pair origin with: near."), "{}", reply.text);
    assert!(reply.text.contains(&format!("Angle to target {:.3}°", best.angle)));
    assert!(moved.is_none());
}

#[test]
fn case3_unknown_or_degenerate_targets_give_no_concepts() {
    let e = case3();
    let (r, _) = e.respond("move origin toward comet");
    assert_eq!(r.text, "Both strategy concepts must be in the training vocabulary.");
    let (r, _) = e.respond("move origin toward origin");
    assert_eq!(r.text, "No combination of concepts moves origin toward origin in this space.");
    assert!(e.strategies(0, 0).is_empty());
}

#[test]
fn test_command_applies_the_message() {
    let cfg = Config { elasticity: 0.0, stiffness: 0.0, ..Config::default() };
    let words = ["origin", "target", "upper", "lower"];
    let e = layout(&words, &[(0.0, 0.0), (10.0, 0.0), (2.0, 2.0), (2.0, -2.0)], cfg);
    let (reply, moved) = e.respond("test origin toward target");
    assert!(reply.text.contains("pair origin with: upper + lower."), "{}", reply.text);
    assert!(reply.text.contains("Predicted-vs-observed angle: 0.000°"), "{}", reply.text);
    let moved = moved.expect("test returns the updated engine");
    assert!(pos(&moved, "origin")[0] > 0.0);
    assert!(reply.text.contains("Applied the message. origin moved"));
}
