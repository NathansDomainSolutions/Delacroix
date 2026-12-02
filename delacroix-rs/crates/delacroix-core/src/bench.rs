//! The measurement test bench: the numbers every change to measurement or
//! geometry is reported with (CLAUDE.md §9). Warp, the number of real and
//! imaginary axes, the round trip on every axis, split-half reliability, and
//! the nearest neighbours of a few concepts.
//!
//! **Split-half reliability.** Each document is cut into blocks of
//! `block` sentences; counting blocks across all documents in order, even
//! blocks form one half and odd blocks the other (so a corpus of short cases,
//! like Pony's cities, alternates case by case). Every block is its own
//! document, so the reading window never runs across the text left out. Both halves are measured separately with the
//! same settings, and the signed distances `sign(d²)·√|d²|` between the
//! concepts both halves share are correlated (Pearson). Nothing is rotated
//! or aligned: the correlation of distances does not depend on orientation.

use crate::compare::pearson;
use crate::config::{Config, DistanceRule};
use crate::docs::Document;
use crate::engine::{read, Engine, EngineError};
use crate::space::{signed_sqrt, squared_distances_by, RoundTrip, Space, SpaceError};
use crate::text::sentences;

/// The geometry of one trained map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// Number of concepts.
    pub concepts: usize,
    /// Warp factor `Σ positive / Σ all eigenvalues` (1 = flat).
    pub warp: f64,
    /// Real axes (positive eigenvalues).
    pub real: usize,
    /// Imaginary axes (negative eigenvalues).
    pub imag: usize,
    /// Eigenvalues within the numerical tolerance of zero.
    pub zero: usize,
    /// Share of the spectrum's absolute size on the imaginary axes.
    pub imag_share: f64,
    /// The round trip on every axis.
    pub roundtrip: RoundTrip,
}

/// Summarise a trained engine's map.
pub fn summary(e: &Engine) -> Summary {
    let s = &e.model().space;
    let (real, imag, zero) = s.spectrum_counts();
    let total: f64 = s.eigenvalues.iter().map(|x| x.abs()).sum();
    let negative: f64 = s.eigenvalues.iter().filter(|&&x| x < 0.0).map(|x| x.abs()).sum();
    Summary {
        concepts: s.n(),
        warp: s.warp(),
        real,
        imag,
        zero,
        imag_share: if total > 0.0 { negative / total } else { 0.0 },
        roundtrip: e.model().roundtrip.clone(),
    }
}

/// The `k` concepts nearest `word` in the map (smallest signed squared
/// distance on every axis; an imaginary distance counts as nearer than any
/// real one), with their signed distances. `None` if `word` is not a concept.
pub fn neighbours(e: &Engine, word: &str, k: usize) -> Option<Vec<(String, f64)>> {
    let i = e.vocab().id(word)? as usize;
    let s = &e.model().space;
    let mut d: Vec<(usize, f64)> = (0..s.n()).filter(|&j| j != i).map(|j| (j, s.dist2(i, j))).collect();
    d.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    Some(d.into_iter().take(k).map(|(j, d2)| (e.vocab().word(j as u32).to_string(), signed_sqrt(d2))).collect())
}

/// Split-half reliability of a map (see the module documentation).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reliability {
    /// Concepts both halves share.
    pub shared: usize,
    /// Pairs of shared concepts correlated.
    pub pairs: usize,
    /// Pearson correlation of the two halves' signed distances.
    pub r: f64,
}

/// The two halves of some documents: alternate blocks of `block` sentences,
/// each block its own document.
pub fn halves(docs: &[Document], block: usize) -> (Vec<Document>, Vec<Document>) {
    let (mut even, mut odd) = (Vec::new(), Vec::new());
    let mut count = 0usize;
    for d in docs {
        let s = sentences(&d.text);
        for (k, chunk) in s.chunks(block.max(1)).enumerate() {
            let piece = Document { name: format!("{}#{k}", d.name), text: chunk.join(" "), ..d.clone() };
            if count % 2 == 0 {
                even.push(piece);
            } else {
                odd.push(piece);
            }
            count += 1;
        }
    }
    (even, odd)
}

/// Correlate the signed distances of the concepts two maps share.
pub fn agreement(a: &Engine, b: &Engine) -> Reliability {
    let shared: Vec<(usize, usize)> =
        a.vocab().words().iter().enumerate().filter_map(|(i, w)| b.vocab().id(w).map(|j| (i, j as usize))).collect();
    let (sa, sb) = (&a.model().space, &b.model().space);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for p in 0..shared.len() {
        for q in p + 1..shared.len() {
            let ((i1, j1), (i2, j2)) = (shared[p], shared[q]);
            x.push(signed_sqrt(sa.dist2(i1, i2)));
            y.push(signed_sqrt(sb.dist2(j1, j2)));
        }
    }
    Reliability { shared: shared.len(), pairs: x.len(), r: pearson(&x, &y) }
}

/// Measure the two halves separately and correlate them.
pub fn split_half(docs: &[Document], config: &Config, block: usize) -> Result<Reliability, EngineError> {
    let (even, odd) = halves(docs, block);
    let quiet = |_: f32, _: &str| {};
    let (a, b) = rayon::join(
        || Engine::train(even, config.clone(), None, &quiet),
        || Engine::train(odd, config.clone(), None, &quiet),
    );
    Ok(agreement(&a?, &b?))
}

/// Huey's lagged temporal Hebbian rule (`huey_time.py`, `update_doc`,
/// `method = "lagged"`): for each word and each later word `lag` places on
/// (lags `1..=max_lag`, counting only words that are neurons), the forward
/// link `W[i][j] += eta_fwd · e^(−lag/tau)` and the backward link
/// `W[j][i] += eta_fb · e^(−lag/tau)`, times `boundary` when a sentence end
/// lies between them. No self-links (`allow_self = False`). The per-document
/// `l2_decay` is left out: every corpus here is read as one pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueyParams {
    /// Longest lag.
    pub max_lag: usize,
    /// Distance decay.
    pub tau: f64,
    /// Forward learning rate.
    pub eta_fwd: f64,
    /// Backward (feedback) learning rate.
    pub eta_fb: f64,
    /// Weight across a sentence boundary.
    pub boundary: f64,
}

impl Default for HueyParams {
    fn default() -> Self {
        HueyParams { max_lag: 8, tau: 3.0, eta_fwd: 0.01, eta_fb: 0.002, boundary: 0.25 }
    }
}

/// Huey's directed `W` (row = earlier word, column = later word), row-major.
pub fn huey_lagged(streams: &[Vec<i32>], sentence_ids: &[Vec<u32>], n: usize, p: &HueyParams) -> Vec<f64> {
    let mut w = vec![0.0; n * n];
    for (s, stream) in streams.iter().enumerate() {
        let none = Vec::new();
        let sent = sentence_ids.get(s).unwrap_or(&none);
        let idx: Vec<(usize, u32)> = stream
            .iter()
            .enumerate()
            .filter(|(_, &id)| id >= 0)
            .map(|(t, &id)| (id as usize, sent.get(t).copied().unwrap_or(0)))
            .collect();
        for t in 0..idx.len() {
            let (i, si) = idx[t];
            for lag in 1..=p.max_lag {
                let Some(&(j, sj)) = idx.get(t + lag) else { break };
                if i == j {
                    continue;
                }
                let k = (-(lag as f64) / p.tau).exp() * if si == sj { 1.0 } else { p.boundary };
                w[i * n + j] += p.eta_fwd * k;
                w[j * n + i] += p.eta_fb * k;
            }
        }
    }
    w
}

/// The symmetric part `(W + Wᵀ)/2` of a directed matrix.
pub fn symmetric_part(w: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = (w[i * n + j] + w[j * n + i]) / 2.0;
        }
    }
    s
}

/// Does averaging the two directions create warp? Huey's directed `W`
/// averaged, `(W + Wᵀ)/2`, against the same reading counted without
/// direction (both rates equal), each mapped by the triangle rule on Huey's
/// computed diagonal. Also Huey's own route (`S − mean(S)` eigendecomposed as
/// scalar products) for reference.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DirectionAveraging {
    /// `max |(W+Wᵀ)/2 − ((η_fwd+η_fb)/2)·C| / max |(W+Wᵀ)/2|`, C the undirected counts.
    pub proportional_error: f64,
    /// The averaged directed links, mapped.
    pub averaged: Summary,
    /// The undirected counts, mapped.
    pub undirected: Summary,
    /// `‖K‖/‖W‖` of Huey's directed `W`: how much direction there was.
    pub skew_share: f64,
    /// Huey's own route: warp, positive and negative eigenvalue counts.
    pub huey_route: (f64, usize, usize),
}

fn summary_of(space: &Space, d2: &[f64]) -> Summary {
    let (real, imag, zero) = space.spectrum_counts();
    let total: f64 = space.eigenvalues.iter().map(|x| x.abs()).sum();
    let negative: f64 = space.eigenvalues.iter().filter(|&&x| x < 0.0).map(|x| x.abs()).sum();
    Summary {
        concepts: space.n(),
        warp: space.warp(),
        real,
        imag,
        zero,
        imag_share: if total > 0.0 { negative / total } else { 0.0 },
        roundtrip: space.round_trip(d2),
    }
}

/// Map a symmetric matrix by a rule (see [`squared_distances_by`]).
pub fn map(s: &[f64], n: usize, config: &Config, rule: DistanceRule) -> Result<(Space, Vec<f64>), SpaceError> {
    let d2 = squared_distances_by(s, n, config.criterion_distance, rule);
    Ok((Space::from_squared(&d2, n, config.eigen_tolerance)?, d2))
}

/// Run the direction-averaging experiment on some documents.
pub fn direction_averaging(docs: &[Document], config: &Config) -> Result<DirectionAveraging, SpaceError> {
    let r = read(docs, config);
    let n = r.vocab.len();
    let p = HueyParams::default();
    let w = huey_lagged(&r.streams, &r.sentence_ids, n, &p);
    let half = (p.eta_fwd + p.eta_fb) / 2.0;
    let c = huey_lagged(&r.streams, &r.sentence_ids, n, &HueyParams { eta_fwd: half, eta_fb: half, ..p });
    let avg = symmetric_part(&w, n);
    let undirected = symmetric_part(&c, n);
    let top = avg.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-300);
    let proportional_error = avg.iter().zip(&undirected).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / top;
    let (sa, da) = map(&avg, n, config, DistanceRule::HueyRoot)?;
    let (su, du) = map(&undirected, n, config, DistanceRule::HueyRoot)?;
    let (mut k2, mut w2) = (0.0, 0.0);
    for i in 0..n {
        for j in 0..n {
            k2 += ((w[i * n + j] - w[j * n + i]) / 2.0).powi(2);
            w2 += w[i * n + j].powi(2);
        }
    }
    // Huey's own route: export_S (√ diagonal), S − mean(S), eigenvalues.
    let s = crate::space::huey_diagonal(&avg, n, true);
    let mean = s.iter().sum::<f64>() / (n * n).max(1) as f64;
    let centred: Vec<f64> = s.iter().map(|x| x - mean).collect();
    let (vals, _) = crate::accel::current().symmetric_eigen(&centred, n).ok_or(SpaceError::NoConvergence)?;
    let tol = 1e-9 * vals.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let pos: f64 = vals.iter().filter(|&&x| x > tol).sum();
    let all: f64 = vals.iter().filter(|&&x| x.abs() > tol).sum();
    let huey_route = (
        if all != 0.0 { pos / all } else { f64::NAN },
        vals.iter().filter(|&&x| x > tol).count(),
        vals.iter().filter(|&&x| x < -tol).count(),
    );
    Ok(DirectionAveraging {
        proportional_error,
        averaged: summary_of(&sa, &da),
        undirected: summary_of(&su, &du),
        skew_share: if w2 > 0.0 { (k2 / w2).sqrt() } else { 0.0 },
        huey_route,
    })
}

/// The two-position map: each word gets a position as "the word that comes
/// first" and one as "the word that follows", from the Galileo method on the
/// symmetric `2n × 2n` block matrix `[[0, F], [Fᵀ, 0]]` of the directed
/// word-order links `F` (triangle rule, Torgerson, every axis kept), against
/// one position per word plus the flow arrow.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TwoPositions {
    /// The two-position map's geometry.
    pub map: Summary,
    /// Sum of its positive and of its negative eigenvalues.
    pub positive_sum: f64,
    /// Sum of its negative eigenvalues (≤ 0).
    pub negative_sum: f64,
    /// The rotation in `F`: its own type, `±iω` pairs.
    pub skew: crate::direction::SkewSpectrum,
    /// One position plus a flow: correlation of each linked pair's skew
    /// link `K_ij` with the step `⟨x_j − x_i, arrow⟩` along the flow arrow.
    pub flow_r: f64,
    /// Linked pairs that correlation is over.
    pub flow_pairs: usize,
}

/// Build the two-position map of an engine's directed links.
pub fn two_positions(e: &Engine) -> Result<TwoPositions, SpaceError> {
    let f = &e.model().f;
    let n = f.n();
    let m = 2 * n;
    let mut b = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            let v = f.get(i, j) as f64;
            b[i * m + (n + j)] = v;
            b[(n + j) * m + i] = v;
        }
    }
    let (space, d2) = map(&b, m, e.config(), DistanceRule::Triangle)?;
    let positive_sum = space.eigenvalues.iter().filter(|&&x| x > 0.0).sum();
    let negative_sum = space.eigenvalues.iter().filter(|&&x| x < 0.0).sum();
    let d = e.direction(0);
    let at = e.signed_points();
    let (mut k, mut step) = (Vec::new(), Vec::new());
    if d.arrow.len() == at.dims() {
        for i in 0..n {
            for j in i + 1..n {
                let (fw, bw) = (f.get(i, j) as f64, f.get(j, i) as f64);
                if fw + bw > 0.0 {
                    k.push((fw - bw) / 2.0);
                    let delta: Vec<f64> = at.row(j).iter().zip(at.row(i)).map(|(a, b)| a - b).collect();
                    step.push(at.dot(&delta, &d.arrow));
                }
            }
        }
    }
    Ok(TwoPositions {
        map: summary_of(&space, &d2),
        positive_sum,
        negative_sum,
        skew: crate::direction::SkewSpectrum::of(f),
        flow_r: pearson(&k, &step),
        flow_pairs: k.len(),
    })
}

/// Compare a trained map with a coordinate file (for example Pony's own
/// `.crd` output) on the concepts both share, labels matched without regard
/// to case. Nothing is rotated: see [`crate::compare::compare`].
pub fn against_crd(e: &Engine, file: &crate::crd::CrdFile) -> crate::compare::Comparison {
    let rows: Vec<Vec<f64>> = (0..file.concepts).map(|i| file.point(i).to_vec()).collect();
    let theirs = crate::space::Points {
        coords: crate::space::Coords::from_rows(&rows, file.total_dims),
        real_dims: file.real_dims,
    };
    let pairs: Vec<(usize, usize)> = file
        .labels
        .iter()
        .enumerate()
        .filter_map(|(j, l)| e.vocab().id(&l.trim().to_lowercase()).map(|i| (i as usize, j)))
        .collect();
    crate::compare::compare(&e.model().space.points(), &theirs, &pairs)
}

/// Every distance rule on the same documents: the geometry, split-half
/// reliability, and the trained engine (for nearest neighbours).
pub fn rules(
    docs: &[Document],
    config: &Config,
    block: usize,
) -> Result<Vec<(DistanceRule, Summary, Reliability, Engine)>, EngineError> {
    let quiet = |_: f32, _: &str| {};
    DistanceRule::ALL
        .iter()
        .map(|&rule| {
            let c = Config { distance: rule, ..config.clone() };
            let e = Engine::train(docs.to_vec(), c.clone(), None, &quiet)?;
            let rel = split_half(docs, &c, block)?;
            Ok((rule, summary(&e), rel, e))
        })
        .collect()
}

/// Cut a dendrogram over `n` leaves into `k` groups: a group label per leaf.
pub fn cut(merges: &[crate::cluster::Merge], n: usize, k: usize) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..2 * n).collect();
    fn find(p: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while p[r] != r {
            r = p[r];
        }
        let mut y = x;
        while p[y] != r {
            let next = p[y];
            p[y] = r;
            y = next;
        }
        r
    }
    for (step, m) in merges.iter().enumerate().take(n.saturating_sub(k.max(1))) {
        let id = n + step;
        let (a, b) = (find(&mut parent, m.left), find(&mut parent, m.right));
        parent[a] = id;
        parent[b] = id;
    }
    let mut roots: Vec<usize> = Vec::new();
    (0..n)
        .map(|i| {
            let r = find(&mut parent, i);
            roots.iter().position(|&x| x == r).unwrap_or_else(|| {
                roots.push(r);
                roots.len() - 1
            })
        })
        .collect()
}

/// Adjusted Rand index of two labelings (1 = identical, about 0 = chance).
pub fn adjusted_rand(a: &[usize], b: &[usize]) -> f64 {
    let n = a.len().min(b.len());
    let (ka, kb) = (a.iter().max().map_or(0, |m| m + 1), b.iter().max().map_or(0, |m| m + 1));
    let mut table = vec![0f64; ka * kb];
    for i in 0..n {
        table[a[i] * kb + b[i]] += 1.0;
    }
    let c2 = |x: f64| x * (x - 1.0) / 2.0;
    let sum_ij: f64 = table.iter().map(|&x| c2(x)).sum();
    let rows: f64 = (0..ka).map(|i| c2((0..kb).map(|j| table[i * kb + j]).sum())).sum();
    let cols: f64 = (0..kb).map(|j| c2((0..ka).map(|i| table[i * kb + j]).sum())).sum();
    let expected = rows * cols / c2(n as f64).max(1.0);
    let max = (rows + cols) / 2.0;
    if (max - expected).abs() < 1e-12 {
        1.0
    } else {
        (sum_ij - expected) / (max - expected)
    }
}

/// Which concepts swing in step? Every concept is drawn 1% toward the map's
/// centre (formulation A) or given the same small push (B), the layer swings
/// for `cycles`, and the concepts' excursions are correlated; average-linkage
/// clusters of `1 − r`, cut into `k` groups, are compared with the map's own
/// clusters cut into `k` (adjusted Rand index). Groups are read out, never
/// imposed.
pub fn swing_groups(e: &Engine, cfg: &crate::fink::FinkConfig, k: usize, cycles: f64) -> (Vec<usize>, Vec<usize>, f64) {
    let mut mind = e.mind();
    let n = mind.n();
    for i in 0..n {
        let home = mind.home.row(i).to_vec();
        mind.line[i] = home.clone();
        match cfg.formulation {
            crate::fink::Formulation::Springs => {
                for (x, h) in mind.at.row_mut(i).iter_mut().zip(&home) {
                    *x = 0.99 * h;
                }
            }
            crate::fink::Formulation::StuartLandau => mind.osc[i] = [0.1, 0.0],
        }
    }
    let watch: Vec<u32> = (0..n as u32).collect();
    let run = crate::fink::FinkConfig { max_cycles: cycles, feedback: false, ..cfg.clone() };
    let settling = mind.settle(&watch, &run);
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                d[i * n + j] = 1.0 - pearson(&settling.traces[i], &settling.traces[j]);
            }
        }
    }
    let swing = cut(&crate::cluster::cluster_dissimilarity(&d, n, crate::config::Linkage::Average), n, k);
    let galileo = cut(&e.model().merges, n, k);
    let ari = adjusted_rand(&swing, &galileo);
    (swing, galileo, ari)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::docs::Tag;

    #[test]
    fn halves_alternate_blocks_and_keep_every_sentence() {
        let text = (0..10).map(|k| format!("Sentence {k}.")).collect::<Vec<_>>().join(" ");
        let (a, b) = halves(&[Document::new("t", text, Tag::Text)], 3);
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 2);
        assert!(a[0].text.starts_with("Sentence 0.") && b[0].text.starts_with("Sentence 3."));
        let words: usize = a.iter().chain(&b).map(|d| d.text.split_whitespace().count()).sum();
        assert_eq!(words, 20);
    }

    #[test]
    fn a_text_agrees_with_itself() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../sample.txt")).unwrap();
        let docs = vec![Document::new("s", text, Tag::Text)];
        let quiet = |_: f32, _: &str| {};
        let e = Engine::train(docs.clone(), Config::default(), None, &quiet).unwrap();
        let same = agreement(&e, &e);
        assert!((same.r - 1.0).abs() < 1e-12 && same.shared == e.vocab().len());
        let half = split_half(&docs, &Config::default(), 10).unwrap();
        assert!(half.shared >= 5 && half.r.is_finite(), "{half:?}");
        let s = summary(&e);
        assert_eq!(s.real + s.imag + s.zero, s.concepts);
        assert!(neighbours(&e, e.vocab().word(0), 3).unwrap().len() == 3);
    }
}
