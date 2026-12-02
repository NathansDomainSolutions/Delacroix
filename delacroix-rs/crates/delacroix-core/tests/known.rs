//! Woelfel's two rules, checked on answers known in advance:
//! "take your final result and try to regenerate your original data", and
//! "measure something where you know the answer".

use delacroix_core::known::{check, parse_csv};

fn load(name: &str) -> delacroix_core::known::Check {
    let path = format!("{}/../../examples/known/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    check(parse_csv(&text).unwrap()).unwrap()
}

/// Share of the spectrum's absolute size outside the first `k` real axes.
fn beyond(c: &delacroix_core::known::Check, k: usize) -> f64 {
    let total: f64 = c.space.eigenvalues.iter().map(|x| x.abs()).sum();
    let mut sorted: Vec<f64> = c.space.eigenvalues.iter().map(|x| x.abs()).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[k..].iter().sum::<f64>() / total
}

#[test]
fn a_room_is_flat_with_three_axes() {
    // The table is rounded to 0.01 cm, like any real measurement; rounding
    // leaves tiny extra axes (real and imaginary), a few millionths of the spectrum.
    let c = load("room.csv");
    assert!(beyond(&c, 3) < 1e-4, "three axes hold the room: {:?}", c.space.eigenvalues);
    assert!((c.space.warp() - 1.0).abs() < 1e-4, "warp {}", c.space.warp());
    assert_eq!(c.broken.0, 0);
    assert!(c.roundtrip.max_error < 1e-6, "{:?}", c.roundtrip);
}

#[test]
fn the_globe_through_the_earth_is_flat() {
    let c = load("globe_chord.csv");
    assert!(beyond(&c, 3) < 1e-6, "{:?}", c.space.eigenvalues);
    assert!(c.roundtrip.max_error < 1e-4, "{:?}", c.roundtrip);
}

#[test]
fn the_globe_along_its_surface_is_curved_and_still_exact() {
    let c = load("globe_surface.csv");
    let (_, negative, _) = c.space.spectrum_counts();
    assert!(negative >= 1, "surface distances need imaginary axes: {:?}", c.space.eigenvalues);
    assert!(c.space.warp() > 1.001, "warp {}", c.space.warp());
    assert!(c.roundtrip.max_error < 1e-4, "every axis kept: exact ({:?})", c.roundtrip);
    assert!(c.roundtrip.max_error_real_only > 100.0, "dropping imaginary axes distorts by > 100 km: {:?}", c.roundtrip);
}

#[test]
fn hot_and_iced_but_not_lukewarm_tea() {
    let c = load("tea.csv");
    assert!(c.broken.0 >= 1, "me–hot–lukewarm breaks the triangle inequality");
    assert!(c.space.spectrum_counts().1 >= 1, "an imaginary axis");
    assert!(c.roundtrip.max_error < 1e-9, "{:?}", c.roundtrip);
    assert!(c.roundtrip.max_error_real_only > 5.0, "{:?}", c.roundtrip);
    let report = c.report();
    assert!(report.contains("PASS") && report.contains("imaginary"), "{report}");
}
