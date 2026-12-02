//! Hierarchical clustering of the concepts (CATPAC manual).
//!
//! Agglomerative clustering on the dissimilarity `1 − W`. Average linkage is
//! the default; the manual's other methods use the Lance–Williams update. The
//! result is a list of merges `[left, right, dissimilarity, size]`: leaves are
//! `0..n` and the k-th merge creates cluster `n + k`.

use crate::config::Linkage;
use crate::mat::Mat32;
use serde::{Deserialize, Serialize};

/// One merge of the dendrogram.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Merge {
    /// The smaller cluster id.
    pub left: usize,
    /// The larger cluster id.
    pub right: usize,
    /// Dissimilarity at which they merge.
    pub distance: f64,
    /// Number of concepts in the new cluster.
    pub size: usize,
}

/// Cluster the concepts of `W` on the dissimilarity `1 − W`.
pub fn cluster(w: &Mat32, linkage: Linkage) -> Vec<Merge> {
    let n = w.n();
    let d: Vec<f64> = (0..n * n).map(|k| 1.0 - w.data()[k] as f64).collect();
    cluster_dissimilarity(&d, n, linkage)
}

/// Methods whose Lance–Williams update works on squared distances.
fn squared(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::Centroid | Linkage::Median | Linkage::Ward)
}

/// Lance–Williams: dissimilarity between cluster `k` and the union of `i`, `j`.
fn update(l: Linkage, dik: f64, djk: f64, dij: f64, ni: f64, nj: f64, nk: f64) -> f64 {
    match l {
        Linkage::Single => dik.min(djk),
        Linkage::Complete => dik.max(djk),
        Linkage::Average => (ni * dik + nj * djk) / (ni + nj),
        Linkage::Weighted => 0.5 * (dik + djk),
        Linkage::Centroid => (ni * dik + nj * djk) / (ni + nj) - ni * nj * dij / ((ni + nj) * (ni + nj)),
        Linkage::Median => 0.5 * dik + 0.5 * djk - 0.25 * dij,
        Linkage::Ward => ((ni + nk) * dik + (nj + nk) * djk - nk * dij) / (ni + nj + nk),
    }
}

/// Cluster from a full `n × n` dissimilarity matrix (row-major).
///
/// Each live cluster caches its nearest neighbour, so a merge costs O(n) plus
/// a rescan of the rows whose neighbour disappeared.
pub fn cluster_dissimilarity(d: &[f64], n: usize, linkage: Linkage) -> Vec<Merge> {
    let sq = squared(linkage);
    let mut d: Vec<f64> = d.iter().map(|&x| if sq { x * x } else { x }).collect();
    let mut alive = vec![true; n];
    let mut size = vec![1usize; n];
    let mut id: Vec<usize> = (0..n).collect();
    let mut nn = vec![usize::MAX; n];
    let mut nnd = vec![f64::INFINITY; n];
    let rescan = |i: usize, d: &[f64], alive: &[bool], nn: &mut [usize], nnd: &mut [f64]| {
        nn[i] = usize::MAX;
        nnd[i] = f64::INFINITY;
        for j in 0..n {
            if j != i && alive[j] && d[i * n + j] < nnd[i] {
                nn[i] = j;
                nnd[i] = d[i * n + j];
            }
        }
    };
    for i in 0..n {
        rescan(i, &d, &alive, &mut nn, &mut nnd);
    }
    let mut merges = Vec::with_capacity(n.saturating_sub(1));
    for k in 0..n.saturating_sub(1) {
        let mut a = usize::MAX;
        for i in 0..n {
            if alive[i] && nn[i] != usize::MAX && (a == usize::MAX || nnd[i] < nnd[a]) {
                a = i;
            }
        }
        if a == usize::MAX {
            break;
        }
        let (a, b) = (a.min(nn[a]), a.max(nn[a]));
        let dab = d[a * n + b];
        let (na, nb) = (size[a] as f64, size[b] as f64);
        for c in 0..n {
            if alive[c] && c != a && c != b {
                let v = update(linkage, d[a * n + c], d[b * n + c], dab, na, nb, size[c] as f64);
                d[a * n + c] = v;
                d[c * n + a] = v;
            }
        }
        alive[b] = false;
        merges.push(Merge {
            left: id[a].min(id[b]),
            right: id[a].max(id[b]),
            distance: if sq { dab.max(0.0).sqrt() } else { dab },
            size: size[a] + size[b],
        });
        size[a] += size[b];
        id[a] = n + k;
        for c in 0..n {
            if !alive[c] {
                continue;
            }
            if c == a || nn[c] == a || nn[c] == b {
                rescan(c, &d, &alive, &mut nn, &mut nnd);
            } else if d[c * n + a] < nnd[c] {
                nn[c] = a;
                nnd[c] = d[c * n + a];
            }
        }
    }
    merges
}

/// The leaves (concept ids) inside cluster `cluster` of a dendrogram over `n`.
pub fn members(merges: &[Merge], n: usize, cluster: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack = vec![cluster];
    while let Some(c) = stack.pop() {
        if c < n {
            out.push(c);
        } else if let Some(m) = merges.get(c - n) {
            stack.push(m.right);
            stack.push(m.left);
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> (Vec<f64>, usize) {
        // Points on a line at 0, 1, 5, 6.
        let x = [0.0, 1.0, 5.0, 6.0f64];
        let d = (0..16).map(|k| (x[k / 4] - x[k % 4]).abs()).collect();
        (d, 4)
    }

    #[test]
    fn average_linkage_on_a_line() {
        let (d, n) = line();
        let m = cluster_dissimilarity(&d, n, Linkage::Average);
        assert_eq!(m.len(), 3);
        assert_eq!((m[0].left, m[0].right, m[0].distance, m[0].size), (0, 1, 1.0, 2));
        assert_eq!((m[1].left, m[1].right, m[1].distance, m[1].size), (2, 3, 1.0, 2));
        assert_eq!((m[2].left, m[2].right, m[2].size), (4, 5, 4));
        assert!((m[2].distance - 5.0).abs() < 1e-12);
        assert_eq!(members(&m, n, 5), vec![2, 3]);
    }

    #[test]
    fn every_method_produces_a_full_tree() {
        let (d, n) = line();
        for l in [
            Linkage::Single,
            Linkage::Complete,
            Linkage::Average,
            Linkage::Weighted,
            Linkage::Centroid,
            Linkage::Median,
            Linkage::Ward,
        ] {
            let m = cluster_dissimilarity(&d, n, l);
            assert_eq!(m.len(), 3, "{l:?}");
            assert_eq!(m[2].size, 4, "{l:?}");
        }
        let single = cluster_dissimilarity(&d, n, Linkage::Single);
        let complete = cluster_dissimilarity(&d, n, Linkage::Complete);
        assert_eq!(single[2].distance, 4.0);
        assert_eq!(complete[2].distance, 6.0);
    }
}
