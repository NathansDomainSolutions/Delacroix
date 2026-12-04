//! Criterion benchmarks (§10): Hebbian training on ~1 MB, MDS at n = 250,
//! 1000 and 2000, one reply, the AMG, and the inconsistency scan.

use delacroix_core::docs::synthetic_text;
use delacroix_core::hebb::train_associations;
use delacroix_core::mat::Mat32;
use delacroix_core::space::{inconsistency, signed_sqrt, squared_distances, Space};
use delacroix_core::text::Tokenizer;
use delacroix_core::vocab::Vocab;
use delacroix_core::{Config, Document, Engine, Tag};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use std::time::Duration;

/// A deterministic symmetric link matrix with entries in [0, 0.5) (zero diagonal).
fn links(n: usize) -> Mat32 {
    let mut w = Mat32::zeros(n);
    let mut s: u64 = 42;
    for i in 0..n {
        for j in i + 1..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((s >> 40) as f32 / (1u64 << 24) as f32).powi(4) * 0.5;
            w.set(i, j, v);
            w.set(j, i, v);
        }
    }
    w
}

fn hebb(c: &mut Criterion) {
    let text = synthetic_text(1_000_000);
    let mut g = c.benchmark_group("hebb_1mb");
    g.sample_size(10).measurement_time(Duration::from_secs(20));
    for neurons in [120, 2000] {
        let config = Config { max_neurons: neurons, ..Config::default() };
        let tokens = vec![Tokenizer::new(&config).tokenize(&text)];
        let vocab = Vocab::build(&tokens, neurons, &[]);
        let streams = vec![vocab.stream(&tokens[0])];
        g.bench_with_input(BenchmarkId::from_parameter(neurons), &streams, |b, s| {
            b.iter(|| black_box(train_associations(s, vocab.len(), &config)))
        });
    }
    g.finish();
}

/// The map's signed squared distances for a link matrix.
fn d2(w: &Mat32) -> Vec<f64> {
    let s: Vec<f64> = w.data().iter().map(|&x| x as f64).collect();
    squared_distances(&s, w.n(), 100.0).expect("eigensolver converged").0
}

fn mds(c: &mut Criterion) {
    let mut g = c.benchmark_group("mds");
    g.sample_size(10).measurement_time(Duration::from_secs(30));
    for n in [250, 1000, 2000] {
        let w = links(n);
        g.bench_with_input(BenchmarkId::from_parameter(n), &w, |b, w| {
            b.iter(|| black_box(Space::from_squared(&d2(w), n, 1e-9).unwrap()))
        });
    }
    g.finish();
}

fn inconsistency_scan(c: &mut Criterion) {
    let mut g = c.benchmark_group("inconsistency");
    g.sample_size(10).measurement_time(Duration::from_secs(20));
    for n in [250, 1000, 2000] {
        let d: Vec<f64> = d2(&links(n)).into_iter().map(signed_sqrt).collect();
        g.bench_with_input(BenchmarkId::from_parameter(n), &d, |b, d| b.iter(|| black_box(inconsistency(d, n, 1e-7))));
    }
    g.finish();
}

fn reply_and_amg(c: &mut Criterion) {
    let text = synthetic_text(1_000_000);
    for neurons in [120, 2000] {
        let config = Config { max_neurons: neurons, ..Config::default() };
        let docs = vec![Document::new("bench", text.clone(), Tag::Text)];
        let engine = Engine::train(docs, config, None, &|_, _| {}).unwrap();
        let query = format!("{} {}", engine.vocab().word(3), engine.vocab().word(10));
        c.bench_function(&format!("reply_n{neurons}"), |b| b.iter(|| black_box(engine.answer(&query))));
        c.bench_function(&format!("amg_pool12_max4_n{neurons}"), |b| b.iter(|| black_box(engine.strategies(1, 2))));
    }
}

criterion_group!(benches, hebb, mds, inconsistency_scan, reply_and_amg);
criterion_main!(benches);
