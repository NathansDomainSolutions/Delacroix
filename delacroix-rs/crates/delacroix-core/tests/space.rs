//! §9 Space: MDS, imaginary axes, warp, inconsistency, distances.

use delacroix_core::mat::Mat32;
use delacroix_core::space::{distances, inconsistency, Space};
use approx::assert_abs_diff_eq;

fn euclid(p: &[(f64, f64)]) -> Vec<f64> {
    let n = p.len();
    (0..n * n).map(|k| ((p[k / n].0 - p[k % n].0).powi(2) + (p[k / n].1 - p[k % n].1).powi(2)).sqrt()).collect()
}

#[test]
fn euclidean_points_are_reproduced() {
    let d = euclid(&[(0.0, 0.0), (3.0, 0.0), (0.0, 4.0), (2.0, 2.0)]);
    let s = Space::from_distances(&d, 4, 1e-9).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_abs_diff_eq!(s.dist2(i, j).sqrt(), d[i * 4 + j], epsilon = 1e-10);
        }
    }
    assert!(s.eigenvalues.iter().all(|&x| x >= -1e-12));
    assert_eq!(s.real.dims + s.imag.dims, 4);
    assert_abs_diff_eq!(s.warp(), 1.0, epsilon = 1e-12);
}

#[test]
fn small_imaginary_axis_survives_beside_large_real_axis() {
    let tiny = 1e-10;
    let d2 = [0., 4., 1. - tiny, 4., 0., 1. - tiny, 1. - tiny, 1. - tiny, 0.];
    let s = Space::from_squared(&d2, 3, 1e-6).unwrap();
    assert!(s.eigenvalues.iter().any(|&x| x < -tiny / 2.0));
    assert_eq!(s.real.dims + s.imag.dims, 3);
    let most_negative = s.eigenvalues.last().unwrap();
    let norm2: f64 = (0..3).map(|i| s.imag.row(i)[0].powi(2)).sum();
    assert_abs_diff_eq!(norm2, most_negative.abs(), epsilon = 1e-20);
    assert_abs_diff_eq!(s.dist2(0, 2), 1. - tiny, epsilon = 1e-14);
}

#[test]
fn curved_space_keeps_imaginary_axes() {
    let d = [0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0];
    let s = Space::from_distances(&d, 3, 1e-9).unwrap();
    assert!(s.eigenvalues.iter().any(|&x| x < 0.0));
    assert!(s.imag.dims >= 1);
    for i in 0..3 {
        for j in 0..3 {
            // real² − imaginary² reproduces D².
            assert_abs_diff_eq!(s.dist2(i, j), d[i * 3 + j].powi(2), epsilon = 1e-10);
        }
    }
    assert!(s.warp() > 1.0);
    let inc = inconsistency(&d, 3, 1e-9);
    assert!(inc.iter().all(|&x| x > 0.0), "{inc:?}");
}

#[test]
fn distances_from_links() {
    let w = Mat32::from_vec(3, vec![0.0, 0.5, -1.0, 0.5, 0.0, 0.0, -1.0, 0.0, 0.0]).unwrap();
    assert_eq!(distances(&w, 2.0), vec![0.0, 1.0, 4.0, 1.0, 0.0, 2.0, 4.0, 2.0, 0.0]);
}

#[test]
fn consistent_triangles_score_zero() {
    let d = euclid(&[(0.0, 0.0), (3.0, 0.0), (0.0, 4.0), (2.0, 2.0)]);
    assert_eq!(inconsistency(&d, 4, 1e-9), vec![0.0; 4]);
}
/// The definition, triangle by triangle, for checking the fast version.
fn naive_inconsistency(d: &[f64], n: usize, tol: f64) -> Vec<f64> {
    let mut c = vec![0u32; n];
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let (a, b, e) = (d[i * n + j], d[i * n + k], d[j * n + k]);
                if 2.0 * a.max(b).max(e) > a + b + e + tol {
                    c[i] += 1;
                    c[j] += 1;
                    c[k] += 1;
                }
            }
        }
    }
    let t = ((n - 1) * (n - 2) / 2) as f64;
    c.into_iter().map(|x| x as f64 / t).collect()
}

proptest::proptest! {
    #[test]
    fn inconsistency_matches_definition(n in 3usize..24, seed in 0u64..1000) {
        // Few distinct values, so ties and exactly degenerate triangles are common.
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            for j in i + 1..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = [0.0, 50.0, 100.0, 150.0, 200.0, 37.5][(s >> 33) as usize % 6];
                d[i * n + j] = v;
                d[j * n + i] = v;
            }
        }
        proptest::prop_assert_eq!(inconsistency(&d, n, 1e-7), naive_inconsistency(&d, n, 1e-7));
    }
}
