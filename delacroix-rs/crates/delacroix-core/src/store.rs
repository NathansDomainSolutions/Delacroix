//! Saving and loading the whole engine.
//!
//! Layout: magic bytes `GALILEO\0`, a little-endian `u32` format version, a
//! `u32` length and the config as JSON, then the arrays in bincode. Writes are
//! atomic (temporary file plus rename). Loading validates every shape and
//! invariant; a corrupt file is an error, never a panic.

use crate::cluster::Merge;
use crate::config::{Config, ConfigError};
use crate::docs::Document;
use crate::engine::{Engine, Model, Sentence, State};
use crate::grammar::Grammar;
use crate::mat::Mat32;
use crate::space::{Coords, RoundTrip, Space};
use crate::style::Skeleton;
use crate::vocab::Vocab;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

/// File signature.
pub const MAGIC: &[u8; 8] = b"GALILEO\0";
/// Current format version (2 added the distance rule, significant others
/// and text-message imprinting; 3 added the round-trip check, measured
/// distances and smooth reading windows; 4 added grammar neurons and the
/// speaking settings; 5 moves concepts on every axis, real and imaginary, and
/// measures motion without Procrustes; 6 measures self-links while reading
/// and maps by the triangle rule; 7 adds link recency and Fink's layer;
/// 8 adds the five-token grammar; version 7 grammar is rebuilt from saved text).
pub const VERSION: u32 = 8;

/// Why a state file could not be saved or loaded.
#[derive(Debug, Error)]
pub enum StoreError {
    /// File system error.
    #[error("file error: {0}")]
    Io(#[from] std::io::Error),
    /// Not an Delacroix state file.
    #[error("not an Delacroix state file (wrong magic bytes)")]
    BadMagic,
    /// Written by an incompatible version.
    #[error("this state file is format version {0}, but Delacroix reads version {VERSION}; retrain from your texts and save again")]
    BadVersion(u32),
    /// The stored configuration is invalid.
    #[error("stored configuration is invalid: {0}")]
    Config(#[from] ConfigError),
    /// Damaged or inconsistent content.
    #[error("corrupt state file: {0}")]
    Corrupt(String),
}

#[derive(Serialize, Deserialize)]
struct StoredMap {
    documents: Vec<Document>,
    words: Vec<String>,
    counts: Vec<u64>,
    w: Vec<f32>,
    f: Vec<f32>,
    last_fired: Vec<u32>,
    read_steps: u32,
    eigenvalues: Vec<f64>,
    real: Coords,
    imag: Coords,
    inconsistency: Vec<f64>,
    roundtrip: RoundTrip,
    merges: Vec<Merge>,
    sentences: Vec<Sentence>,
    skeletons: Vec<Skeleton>,
}

// Bincode writes struct fields consecutively. Versions 7 and 8 have the
// same map prefix and dynamic state, with different grammar tables between.
#[derive(Deserialize)]
struct GrammarV7 {
    _neurons: u32,
    _words: Vec<String>,
    _capital: Vec<bool>,
    _unigram: Vec<u32>,
    _follows: Vec<u32>,
    _bigram: Vec<(u32, u32, u32)>,
    _trigram: Vec<(u32, u32, u32, u32)>,
    _total: u64,
}

fn bincode_config() -> impl bincode::config::Config {
    bincode::config::standard().with_limit::<{ 1 << 31 }>()
}

/// Serialize an engine to bytes.
pub fn to_bytes(engine: &Engine) -> Result<Vec<u8>, StoreError> {
    let m = engine.model();
    let json = serde_json::to_vec(&m.config).map_err(|e| StoreError::Corrupt(e.to_string()))?;
    let body = StoredMap {
        documents: m.documents.clone(),
        words: m.vocab.words().to_vec(),
        counts: m.vocab.counts().to_vec(),
        w: m.w.data().to_vec(),
        f: m.f.data().to_vec(),
        last_fired: m.last_fired.clone(),
        read_steps: m.read_steps,
        eigenvalues: m.space.eigenvalues.clone(),
        real: m.space.real.clone(),
        imag: m.space.imag.clone(),
        inconsistency: m.inconsistency.clone(),
        roundtrip: m.roundtrip.clone(),
        merges: m.merges.clone(),
        sentences: m.sentences.clone(),
        skeletons: m.skeletons.clone(),
    };
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    let encoded = bincode::serde::encode_to_vec((&body, &m.grammar, engine.state()), bincode_config())
        .map_err(|e| StoreError::Corrupt(e.to_string()))?;
    out.extend_from_slice(&encoded);
    Ok(out)
}

/// Deserialize and validate an engine.
pub fn from_bytes(bytes: &[u8]) -> Result<Engine, StoreError> {
    let corrupt = |s: &str| StoreError::Corrupt(s.to_string());
    if bytes.len() < 8 || &bytes[..8] != MAGIC {
        return Err(StoreError::BadMagic);
    }
    let word = |at: usize| -> Result<u32, StoreError> {
        let b = bytes.get(at..at + 4).ok_or_else(|| corrupt("truncated header"))?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let version = word(8)?;
    if version != 7 && version != VERSION {
        return Err(StoreError::BadVersion(version));
    }
    let json_len = word(12)? as usize;
    let json = bytes.get(16..16 + json_len).ok_or_else(|| corrupt("truncated configuration"))?;
    let mut config: Config = serde_json::from_slice(json).map_err(|e| StoreError::Corrupt(e.to_string()))?;
    // Self-replies are historical observations, never new training exposures.
    if version == 7 {
        config.fink.feedback = false;
    }
    config.validate()?;
    let rest = &bytes[16 + json_len..];
    let decode_error = |e: bincode::error::DecodeError| StoreError::Corrupt(e.to_string());
    let ((body, grammar, state), used) = if version == 7 {
        let ((map, _, state), used): ((StoredMap, GrammarV7, State), _) =
            bincode::serde::decode_from_slice(rest, bincode_config()).map_err(decode_error)?;
        let vocab = Vocab::from_parts(map.words.clone(), map.counts.clone());
        let texts = map.documents.iter().filter(|d| d.teaches_style()).map(|d| (d.text.as_str(), d.tag.voice()));
        let grammar = Grammar::learn(texts, &crate::text::Tokenizer::new(&config), &vocab);
        ((map, grammar, state), used)
    } else {
        bincode::serde::decode_from_slice(rest, bincode_config()).map_err(decode_error)?
    };
    if used != rest.len() {
        return Err(corrupt("trailing bytes"));
    }
    validate(&body, &grammar, &state).map_err(StoreError::Corrupt)?;
    let n = body.words.len();
    let model = Model {
        config,
        documents: body.documents,
        vocab: Vocab::from_parts(body.words, body.counts),
        w: Mat32::from_vec(n, body.w).ok_or_else(|| corrupt("W shape"))?,
        f: Mat32::from_vec(n, body.f).ok_or_else(|| corrupt("F shape"))?,
        last_fired: body.last_fired,
        read_steps: body.read_steps,
        space: Space { eigenvalues: body.eigenvalues, real: body.real, imag: body.imag },
        inconsistency: body.inconsistency,
        roundtrip: body.roundtrip,
        merges: body.merges,
        sentences: body.sentences,
        skeletons: body.skeletons,
        grammar,
        mind_base: Default::default(),
    };
    Ok(Engine::assemble(model, state))
}

fn check(ok: bool, what: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(what.to_string())
    }
}

fn coords_ok(c: &Coords, n: usize) -> bool {
    c.n == n && c.dims.checked_mul(n) == Some(c.data.len()) && c.data.iter().all(|x| x.is_finite())
}

fn grammar_ok(g: &Grammar, n: usize) -> Result<(), String> {
    if g.is_empty() && g.unigram.is_empty() {
        return Ok(());
    }
    let t = g.tokens();
    check(g.neurons as usize == n, "grammar neurons")?;
    check(g.words.windows(2).all(|w| w[0] < w[1]), "grammar words must be sorted and unique")?;
    check(g.capital.len() == t && g.unigram.len() == t, "grammar counts length")?;
    check(g.total == g.unigram.iter().map(|&c| c as u64).sum::<u64>(), "grammar total")?;
    check(g.contexts.len() == crate::grammar::ORDER - 1, "grammar context lengths")?;
    for (k, c) in g.contexts.iter().enumerate() {
        let len = c.keys.len();
        check(c.total.len() == len && c.start.len() == len + 1, "grammar context table shape")?;
        check(c.keys.windows(2).all(|w| w[0] < w[1]), "grammar contexts must be sorted and unique")?;
        // Every packed token of a k-token context must be a token.
        let fits = |key: u128| {
            (0..=k).all(|i| ((key >> (32 * i)) as u32 as usize) < t)
                && key.checked_shr(32 * (k as u32 + 1)).unwrap_or(0) == 0
        };
        check(c.keys.iter().all(|&key| fits(key)), "grammar context tokens")?;
        check(c.start.first() == Some(&0) && c.start.last() == Some(&(c.next.len() as u32)), "grammar context ranges")?;
        check(c.start.windows(2).all(|w| w[0] < w[1]), "grammar context ranges must grow")?;
        for i in 0..len {
            let next = &c.next[c.start[i] as usize..c.start[i + 1] as usize];
            check(next.windows(2).all(|w| w[0].0 < w[1].0), "grammar followers must be sorted")?;
            check(next.iter().all(|x| (x.0 as usize) < t && x.1 > 0), "grammar follower tokens")?;
            check(next.iter().map(|x| x.1 as u64).sum::<u64>() == c.total[i] as u64, "grammar context totals")?;
        }
    }
    Ok(())
}

fn validate(b: &StoredMap, grammar: &Grammar, state: &State) -> Result<(), String> {
    let n = b.words.len();
    let mut seen = std::collections::BTreeSet::new();
    check(b.words.iter().all(|w| !w.is_empty() && seen.insert(w)), "words must be unique and non-empty")?;
    check(b.counts.len() == n, "counts length")?;
    let w = Mat32::from_vec(n, b.w.clone()).ok_or("W must be n × n")?;
    check(w.all_finite() && w.is_symmetric(), "W must be finite and symmetric")?;
    check((0..n).all(|i| w.get(i, i) >= 0.0), "W's self-links must be nonnegative")?;
    check(b.last_fired.is_empty() || b.last_fired.len() == n * n, "recency must be n × n")?;
    check(state.springs.iter().all(|s| (s.a as usize) < n && (s.b as usize) < n), "springs")?;
    check(state.osc.is_empty() || state.osc.len() == n, "oscillators")?;
    let f = Mat32::from_vec(n, b.f.clone()).ok_or("F must be n × n")?;
    check(f.all_finite() && f.zero_diagonal(), "F must be finite with zero diagonal")?;
    check(b.eigenvalues.len() == n && b.eigenvalues.iter().all(|x| x.is_finite()), "eigenvalues")?;
    check(coords_ok(&b.real, n) && coords_ok(&b.imag, n), "space coordinates")?;
    check(b.inconsistency.len() == n && b.inconsistency.iter().all(|x| (0.0..=1.0).contains(x)), "inconsistency")?;
    check(b.merges.is_empty() || b.merges.len() + 1 == n, "number of merges")?;
    for (k, m) in b.merges.iter().enumerate() {
        check(m.left < m.right && m.right < n + k && m.size >= 2 && m.distance.is_finite(), "merge")?;
    }
    check(b.sentences.iter().all(|s| s.concepts.iter().all(|&c| (c as usize) < n)), "sentence concepts")?;
    check(b.skeletons.iter().all(|s| s.slots >= 1 && s.template.matches("{}").count() == s.slots), "skeletons")?;
    grammar_ok(grammar, n)?;
    let d = &state.dynamics;
    let points_ok = |p: &crate::space::Points| coords_ok(&p.coords, n) && p.real_dims <= p.dims();
    check(points_ok(&d.rest) && points_ok(&d.current) && coords_ok(&d.velocity, n), "dynamics shapes")?;
    check(
        d.rest.dims() == d.current.dims()
            && d.current.dims() == d.velocity.dims
            && d.rest.real_dims == d.current.real_dims,
        "dynamics axes",
    )?;
    check(d.mass.len() == n && d.mass.iter().all(|m| m.is_finite() && *m > 0.0), "masses")?;
    check(state.motion.iter().all(|m| m.rms.is_finite() && m.mean.is_finite()), "motion")?;
    Ok(())
}

/// Save atomically: write a temporary file, then rename it over `path`.
pub fn save(engine: &Engine, path: &Path) -> Result<(), StoreError> {
    let bytes = to_bytes(engine)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Load and validate a state file.
pub fn load(path: &Path) -> Result<Engine, StoreError> {
    from_bytes(&std::fs::read(path)?)
}
