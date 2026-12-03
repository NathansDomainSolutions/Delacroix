//! The accuracy benchmark: can the model regenerate text it has not seen?
//!
//! Woelfel's rule (see [`crate::space::RoundTrip`]): "write yourself a little
//! algorithm that takes your final result and tries to regenerate your
//! original data from it." Here the original data is held-out text, and the
//! model regenerates it word by word.
//!
//! Every measure is a **ranking**: which candidate the model puts first, and
//! where it puts the word the text actually has. No score is divided by a
//! total or turned into a probability, so a Hebbian model and a
//! back-propagation model are judged by the same rule (a softmax model ranks
//! exactly as its logits do). Ties count as if broken at random: a hit shared
//! by `t` tied candidates is a hit with chance `1/t`.
//!
//! Scorers (every token gets a score; higher is more expected):
//! * `ngram`: the counted word order, `P(w | last four tokens)` ([`Grammar`]).
//! * `hebbian_phase`: Oscar's slot numbering as Hebbian phase: every word
//!   said so far in the sentence votes for the next slot through its
//!   phase-coded links ([`crate::phase`]). Every token, small words included.
//! * `hebbian_forward`: the forward links `F` learned by co-firing in word
//!   order, `Σ_q F[c_q, w] · order_decay^(gap − 1)` over the content words
//!   just said, the weights reading gave them. Content words only.
//! * `hebbian_spread`: CATPAC spreading activation through the learned links
//!   from the content words of the sentence so far (the clamped words
//!   themselves are not candidates). Content words only.
//! * `combined`: what Delacroix speaks with, `ln P(w) + focus · a(w)`
//!   ([`Grammar::speak`]).
//!
//! Tasks:
//! * **A, next token**: every word and punctuation mark (`ngram`, `combined`).
//! * **B, next content word**: positions whose next token is a concept;
//!   candidates are the concepts only (every scorer).
//! * **Reconstruction**: each held-out sentence from its first `prompt`
//!   tokens, always taking the best candidate, scored position by position
//!   against the original. The content-only scorers rebuild the sentence's
//!   content words from its first one.

use crate::activation::{spread, SpreadParams};
use crate::engine::Engine;
use crate::grammar::{Grammar, Token};
use crate::text::Tokenizer;
use rayon::prelude::*;
use serde::Serialize;

/// The scorers, in report order. The first three score every token.
pub const SCORERS: [&str; 5] = ["ngram", "combined", "hebbian_phase", "hebbian_forward", "hebbian_spread"];
const EVERY_TOKEN: usize = 3;
const NONE: f64 = f64::NEG_INFINITY;

/// Settings of one benchmark run.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Tokens of each sentence given before reconstruction starts.
    pub prompt: usize,
    /// Positions and sentences kept for the viewer.
    pub show: usize,
    /// Candidates kept per shown position.
    pub top: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { prompt: 2, show: 400, top: 5 }
    }
}

/// Rank measures of one scorer on one task.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Ranks {
    /// Positions scored.
    pub positions: usize,
    /// Share with the true token first.
    pub top1: f64,
    /// Share with the true token among the first five.
    pub top5: f64,
    /// Mean reciprocal rank of the true token.
    pub mrr: f64,
}

/// Reconstruction measures of one scorer.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Rebuilt {
    /// Sentences rebuilt.
    pub sentences: usize,
    /// Share of regenerated positions equal to the original.
    pub token_accuracy: f64,
    /// Share of sentences regenerated exactly.
    pub exact: f64,
    /// Mean share of each sentence right before the first mistake.
    pub prefix: f64,
}

/// One scorer's results.
#[derive(Clone, Debug, Serialize)]
pub struct ScorerResult {
    /// The scorer ([`SCORERS`]).
    pub name: String,
    /// Task A (absent for content-only scorers).
    pub next_token: Option<Ranks>,
    /// Task B.
    pub next_content_word: Ranks,
    /// Reconstruction.
    pub reconstruction: Rebuilt,
}

/// One held-out position, for the viewer: per scorer its top candidates
/// (word, raw score) and the target's expected rank.
#[derive(Clone, Debug, Serialize)]
pub struct Shown {
    /// The sentence so far.
    pub context: String,
    /// The token the text has next.
    pub target: String,
    /// Per scorer: name, top candidates (word, raw score), the target's expected rank.
    pub models: Vec<(String, Vec<(String, f64)>, Option<f64>)>,
}

/// One reconstructed sentence, for the viewer: per scorer what it said.
#[derive(Clone, Debug, Serialize)]
pub struct Sentence {
    /// The original sentence.
    pub original: String,
    /// Per scorer: name and what it said.
    pub models: Vec<(String, String)>,
}

/// Bytes the scorers' learned tables take: the budget for a comparison model.
#[derive(Clone, Debug, Serialize)]
pub struct Memory {
    /// Counted word order.
    pub ngram_bytes: usize,
    /// Phase-coded word-order links.
    pub phase_bytes: usize,
    /// Forward links `F`.
    pub forward_links_bytes: usize,
    /// Links spreading activation runs through.
    pub spread_links_bytes: usize,
    /// All of them.
    pub total_bytes: usize,
}

/// The whole report (the comparison model writes the same shape).
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    /// Which model wrote it.
    pub model: String,
    /// Memory the scorers use.
    pub memory: Memory,
    /// Held-out tokens scored.
    pub tokens_scored: usize,
    /// Share of held-out tokens that are `OTHER` (not scored).
    pub out_of_vocabulary: f64,
    /// Per scorer.
    pub results: Vec<ScorerResult>,
    /// The first positions with their candidates.
    pub positions: Vec<Shown>,
    /// The first reconstructed sentences.
    pub sentences: Vec<Sentence>,
}

/// The same tokens and the same split, for a comparison model.
#[derive(Clone, Debug, Serialize)]
pub struct Tokens {
    /// Written form of every token: `0..content` concepts, then grammar
    /// words, then `end` (".") and `other`.
    pub surfaces: Vec<String>,
    /// Number of concept tokens.
    pub content: u32,
    /// The sentence-end token.
    pub end: u32,
    /// The token for a word outside the vocabulary.
    pub other: u32,
    /// Bytes the Delacroix scorers take: the comparison model's budget.
    pub budget_bytes: usize,
    /// Tokens given before reconstruction.
    pub prompt: usize,
    /// The training text as tokens.
    pub train: Vec<u32>,
    /// The held-out text as tokens.
    pub test: Vec<u32>,
}

/// Bytes each part of the scorers' tables takes.
pub fn memory(engine: &Engine) -> Memory {
    let n2 = engine.vocab().len().pow(2) * 4;
    let ngram_bytes = engine.model().grammar.bytes();
    let phase_bytes = engine.model().phase.bytes();
    Memory {
        ngram_bytes,
        phase_bytes,
        forward_links_bytes: n2,
        spread_links_bytes: n2,
        total_bytes: ngram_bytes + phase_bytes + 2 * n2,
    }
}

/// The training text and the held-out text as token chains.
pub fn tokens(engine: &Engine, test_text: &str, prompt: usize) -> Tokens {
    let g = &engine.model().grammar;
    let (tok, vocab) = (Tokenizer::new(engine.config()), engine.vocab());
    let train = engine
        .model()
        .documents
        .iter()
        .flat_map(|d| g.chain(&d.text, &tok, vocab))
        .collect();
    let mut surfaces: Vec<String> = (0..g.end()).map(|t| g.surface(t, vocab).to_string()).collect();
    surfaces.extend([".".to_string(), "<other>".to_string()]);
    Tokens {
        surfaces,
        content: g.neurons,
        end: g.end(),
        other: g.other(),
        budget_bytes: memory(engine).total_bytes,
        prompt,
        train,
        test: g.chain(test_text, &tok, vocab),
    }
}

struct Scorer<'a> {
    engine: &'a Engine,
    g: &'a Grammar,
    n: usize,
    params: SpreadParams,
}

impl Scorer<'_> {
    /// The scores of the scorers `which` (indices into [`SCORERS`]) after
    /// `history`, whose current sentence starts at `start`. Shared pieces
    /// (`P`, the spread) are computed once.
    fn scores(&self, which: &[usize], history: &[Token], start: usize) -> Vec<Vec<f64>> {
        let n = self.n;
        let wants = |k: usize| which.contains(&k);
        let p = (wants(0) || wants(1)).then(|| self.g.next_p(history));
        let sentence: Vec<u32> = history[start..].iter().copied().filter(|&t| (t as usize) < n).collect();
        let a = (wants(1) || wants(4)).then(|| {
            if sentence.is_empty() {
                vec![0.0f32; n]
            } else {
                spread(self.engine.links(), &sentence, &self.params).last().to_vec()
            }
        });
        let candidate = |w: usize| !sentence.contains(&(w as u32));
        which
            .iter()
            .map(|&k| match k {
                0 => p.clone().expect("computed"),
                1 => {
                    let (p, a) = (p.as_ref().expect("computed"), a.as_ref().expect("computed"));
                    let focus = self.engine.config().speak_focus;
                    p.iter()
                        .enumerate()
                        .map(|(w, pw)| pw.ln() + if w < n && candidate(w) { focus * a[w] as f64 } else { 0.0 })
                        .collect()
                }
                2 => {
                    let mut v = vec![0.0; self.g.tokens()];
                    self.engine.model().phase.scores(history, self.g.end(), self.engine.config().order_decay, &mut v);
                    v
                }
                3 => self.forward(history),
                _ => {
                    let a = a.as_ref().expect("computed");
                    (0..n).map(|w| if candidate(w) { a[w] as f64 } else { NONE }).collect()
                }
            })
            .collect()
    }

    /// `Σ_q F[c_q, w] · order_decay^(gap − 1)` over the last content words.
    fn forward(&self, history: &[Token]) -> Vec<f64> {
        let cfg = self.engine.config();
        let f = &self.engine.model().f;
        let mut s = vec![0.0; self.n];
        let recent = history.iter().rev().filter(|&&t| (t as usize) < self.n);
        let mut weight = 1.0;
        for &c in recent.take(cfg.window_size.saturating_sub(1)) {
            for (sw, &fw) in s.iter_mut().zip(f.row(c as usize)) {
                *sw += weight * fw as f64;
            }
            weight *= cfg.order_decay;
        }
        s
    }
}

/// Chance of a top-1 hit, of a top-5 hit, and the reciprocal rank, of
/// `target` among candidates `0..len` (ties broken at random), plus the
/// expected rank.
fn rank_of(scores: &[f64], target: usize) -> (f64, f64, f64, f64) {
    let t = scores[target];
    let above = scores.iter().filter(|&&s| s > t).count();
    let tied = scores.iter().filter(|&&s| s == t).count() - 1;
    let within = |k: usize| if above >= k { 0.0 } else { ((k - above) as f64 / (tied + 1) as f64).min(1.0) };
    let rr = (0..=tied).map(|j| 1.0 / (above + 1 + j) as f64).sum::<f64>() / (tied + 1) as f64;
    (within(1), within(5), rr, 1.0 + above as f64 + tied as f64 / 2.0)
}

fn best(scores: &[f64]) -> usize {
    (0..scores.len()).fold(0, |b, c| if scores[c] > scores[b] { c } else { b })
}

fn mean(v: &[(f64, f64, f64, f64)]) -> Ranks {
    let m = v.len().max(1) as f64;
    Ranks {
        positions: v.len(),
        top1: v.iter().map(|x| x.0).sum::<f64>() / m,
        top5: v.iter().map(|x| x.1).sum::<f64>() / m,
        mrr: v.iter().map(|x| x.2).sum::<f64>() / m,
    }
}

/// Run the benchmark on held-out text.
pub fn run(engine: &Engine, test_text: &str, settings: &Settings) -> Report {
    let g = &engine.model().grammar;
    let sc = Scorer { engine, g, n: (g.neurons as usize).min(engine.vocab().len()), params: SpreadParams::from_config(engine.config()) };
    let n = sc.n;
    let chain = tokens(engine, test_text, settings.prompt).test;
    let (end, other) = (g.end() as usize, g.other() as usize);
    let word = |t: usize| if t == end { ".".to_string() } else { g.surface(t as Token, engine.vocab()).to_string() };
    let words = |ts: &[usize]| ts.iter().map(|&t| word(t)).collect::<Vec<_>>().join(" ");
    // OTHER is never a candidate: its score is pinned to NONE.
    let prune = |mut s: Vec<f64>| {
        if s.len() > other {
            s[other] = NONE;
        }
        s
    };

    let starts: Vec<usize> = (0..chain.len()).filter(|&i| i == 0 || chain[i - 1] as usize == end).collect();
    let start_of = |i: usize| starts[starts.partition_point(|&s| s <= i) - 1];
    let scored: Vec<usize> = (0..chain.len()).filter(|&i| chain[i] as usize != other).collect();

    // Next-token and next-content-word ranks, every position in parallel.
    let all: Vec<usize> = (0..SCORERS.len()).collect();
    let per_position: Vec<(Vec<Option<(f64, f64, f64, f64)>>, Vec<Option<(f64, f64, f64, f64)>>, Option<Shown>)> = scored
        .par_iter()
        .enumerate()
        .map(|(k, &i)| {
            let target = chain[i] as usize;
            let start = start_of(i);
            let scores: Vec<Vec<f64>> = sc.scores(&all, &chain[..i], start).into_iter().map(prune).collect();
            let a = scores.iter().enumerate().map(|(j, s)| (j < EVERY_TOKEN).then(|| rank_of(s, target))).collect();
            let b = scores.iter().map(|s| (target < n).then(|| rank_of(&s[..n], target))).collect();
            let shown = (k < settings.show).then(|| Shown {
                context: words(&chain[start..i].iter().map(|&t| t as usize).collect::<Vec<_>>()),
                target: word(target),
                models: scores
                    .iter()
                    .enumerate()
                    .map(|(j, s)| {
                        let mut order: Vec<usize> = (0..s.len()).filter(|&c| s[c] > NONE).collect();
                        order.sort_by(|&x, &y| s[y].total_cmp(&s[x]).then(x.cmp(&y)));
                        let top = order.into_iter().take(settings.top).map(|c| (word(c), s[c])).collect();
                        let rank = (j < EVERY_TOKEN || target < n).then(|| rank_of(s, target).3);
                        (SCORERS[j].to_string(), top, rank)
                    })
                    .collect(),
            });
            (a, b, shown)
        })
        .collect();

    // Reconstruction, every sentence in parallel.
    let sentences: Vec<(usize, usize)> = starts
        .iter()
        .map(|&s| (s, (s..chain.len()).find(|&i| chain[i] as usize == end).unwrap_or(chain.len())))
        .collect();
    let rebuild = |j: usize| -> Vec<(usize, usize, bool, f64, String, String)> {
        sentences
            .par_iter()
            .filter_map(|&(from, to)| {
                let sentence: Vec<usize> = chain[from..to].iter().map(|&t| t as usize).collect();
                let (mut history, start, prompt, want) = if j < EVERY_TOKEN {
                    if sentence.len() <= settings.prompt || sentence.contains(&other) {
                        return None;
                    }
                    let mut h: Vec<Token> = chain[..from].to_vec();
                    h.extend(chain[from..from + settings.prompt].iter());
                    let want: Vec<usize> = sentence[settings.prompt..].iter().copied().chain([end]).collect();
                    (h, from, sentence[..settings.prompt].to_vec(), want)
                } else {
                    let content: Vec<usize> = sentence.iter().copied().filter(|&t| t < n).collect();
                    if content.len() < 2 {
                        return None;
                    }
                    let mut h: Vec<Token> = chain[..from].iter().copied().filter(|&t| (t as usize) < n).collect();
                    let start = h.len();
                    h.push(content[0] as Token);
                    (h, start, content[..1].to_vec(), content[1..].to_vec())
                };
                let mut said = Vec::with_capacity(want.len());
                while said.len() < want.len() {
                    let s = prune(sc.scores(&[j], &history, start).swap_remove(0));
                    let next = best(&s);
                    said.push(next);
                    history.push(next as Token);
                    if next == end {
                        break;
                    }
                }
                let right = want.iter().zip(&said).filter(|(a, b)| a == b).count();
                let prefix = want.iter().zip(&said).take_while(|(a, b)| a == b).count() as f64 / want.len() as f64;
                let lead = words(&prompt);
                Some((right, want.len(), said == want, prefix, format!("{lead} {}", words(&want)), format!("{lead} {}", words(&said))))
            })
            .collect()
    };

    let mut results = Vec::new();
    let mut shown_sentences: Vec<Sentence> = Vec::new();
    for (j, name) in SCORERS.iter().enumerate() {
        let rebuilt = rebuild(j);
        if j < EVERY_TOKEN {
            for (k, r) in rebuilt.iter().take(settings.show).enumerate() {
                if k == shown_sentences.len() {
                    shown_sentences.push(Sentence { original: r.4.clone(), models: Vec::new() });
                }
                shown_sentences[k].models.push((name.to_string(), r.5.clone()));
            }
        }
        let m = rebuilt.len().max(1) as f64;
        let a: Vec<_> = per_position.iter().filter_map(|p| p.0[j]).collect();
        let b: Vec<_> = per_position.iter().filter_map(|p| p.1[j]).collect();
        results.push(ScorerResult {
            name: name.to_string(),
            next_token: (j < EVERY_TOKEN).then(|| mean(&a)),
            next_content_word: mean(&b),
            reconstruction: Rebuilt {
                sentences: rebuilt.len(),
                token_accuracy: rebuilt.iter().map(|r| r.0).sum::<usize>() as f64 / rebuilt.iter().map(|r| r.1).sum::<usize>().max(1) as f64,
                exact: rebuilt.iter().filter(|r| r.2).count() as f64 / m,
                prefix: rebuilt.iter().map(|r| r.3).sum::<f64>() / m,
            },
        });
    }
    Report {
        model: "delacroix".into(),
        memory: memory(engine),
        tokens_scored: scored.len(),
        out_of_vocabulary: 1.0 - scored.len() as f64 / chain.len().max(1) as f64,
        results,
        positions: per_position.into_iter().filter_map(|p| p.2).collect(),
        sentences: shown_sentences,
    }
}
