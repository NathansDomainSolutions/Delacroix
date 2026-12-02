//! Grammar from exposure: which word follows which.
//!
//! Delacroix's concepts are the content words. The small words CATPAC drops
//! ("the", "of", "was", "he", "I") carry the grammar, so here they become
//! **grammar neurons**, and so do the commas, semicolons and colons that
//! break a sentence into phrases. Every document of the training text (and
//! the chat) is read as one chain of tokens:
//!
//! * a content neuron (a concept),
//! * a grammar neuron (a word on the exclude list, a person word, or `,` `;` `:`),
//! * `END` between sentences (the chain runs on across them, so what one
//!   sentence ends with shapes how the next begins),
//! * `OTHER` for a word that is neither (a rare content word beyond the
//!   neuron limit); `OTHER` is heard but never said.
//!
//! The model counts what follows what, up to [`ORDER`] tokens long. Nothing
//! is rewarded or punished and nothing is fitted: the counts are only what
//! the text taught, the time-ordered version of "fire together, wire
//! together". The chance of the next token after a history `h` is the
//! interpolated Witten–Bell estimate (Witten & Bell 1991), built up from the
//! shortest context to the longest:
//!
//! `P_k(w | h_k) = (N(h_k w) + T(h_k)·P_{k−1}(w | h_{k−1})) / (N(h_k) + T(h_k))`,
//! `P_0(w) = N(w) / N`,
//!
//! where `h_k` is the last `k` tokens, `N(h_k)` how often that context was
//! heard and `T(h_k)` how many different tokens followed it. How far a
//! longer context is trusted is itself learned from the counts: a context
//! heard often with few different continuations receives more weight; a context followed by everything defers to the shorter one.
//!
//! **Speaking** ([`Grammar::speak`]) builds a sentence one token at a time.
//! The next neuron to fire is the one with the most input: input from the
//! words just said (`ln P`, the habit of the text's word order) and input
//! from the current thought (`focus · a_w`, the activation spread from the
//! query). Adjacent tokens must have been heard together. Lit concepts get extra input,
//! and other learned words can complete the phrase. A sentence may end only
//! after it has said at least one of the concepts that were asked about.
//! Many sentences are kept side by side (a beam), and the engine chooses
//! among the finished ones by Woelfel's rule: the one that fits the thought
//! and the self.
//!
//! **Word classes** ([`Grammar::classes`]) show the grammar that emerges:
//! each word is described by the words heard just before and just after it
//! (Schütze 1995; Finch & Chater 1992), and words with similar neighbours are
//! grouped by k-means. Determiners, prepositions, pronouns, past-tense verbs
//! and nouns separate without being told what any of them are.

use crate::text::{normalize, sentences, Tokenizer, Voice, SELF};
use crate::vocab::Vocab;
use regex::Regex;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// One token of the chain: a content neuron (its concept id), a grammar
/// neuron, the end of a sentence, or a word that is neither.
pub type Token = u32;

/// The longest run of tokens counted: a token and the four before it.
pub const ORDER: usize = 5;

/// Punctuation inside a sentence, heard and said as grammar neurons.
const PUNCTUATION: [&str; 3] = [",", ";", ":"];

/// Words and in-sentence punctuation, in order.
fn piece_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"[^\W\d_]+(?:'[^\W\d_]+)*|[,;:]").expect("valid regex"))
}

/// Every context of one length `k` that was heard, with what followed it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Contexts {
    /// The contexts, `k` tokens packed 32 bits each, sorted.
    pub keys: Vec<u128>,
    /// `N(h)`: how often each context was followed by anything.
    pub total: Vec<u32>,
    /// Where each context's followers start in `next` (one more entry than
    /// `keys`).
    pub start: Vec<u32>,
    /// `(w, N(h w))` for each context, sorted by token.
    pub next: Vec<(Token, u32)>,
}

impl Contexts {
    /// `N(h)` and what followed `h`, if `h` was heard.
    fn find(&self, key: u128) -> Option<(u32, &[(Token, u32)])> {
        let i = self.keys.binary_search(&key).ok()?;
        Some((self.total[i], &self.next[self.start[i] as usize..self.start[i + 1] as usize]))
    }
}

/// A heard context: `N(h)` and what followed `h`.
type Heard<'a> = Option<(u32, &'a [(Token, u32)])>;

/// Pack the last `k` tokens of a history (padded with `pad` at the start).
fn pack(history: &[Token], k: usize, pad: Token) -> u128 {
    (0..k).fold(0u128, |key, back| {
        let t = history.len().checked_sub(k - back).map_or(pad, |i| history[i]);
        (key << 32) | t as u128
    })
}

/// How word order was learned: grammar words and counted transitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Grammar {
    /// Content neurons when the grammar was learned (tokens `0..neurons`).
    pub neurons: u32,
    /// Grammar words and punctuation, sorted (tokens `neurons..neurons + words.len()`).
    pub words: Vec<String>,
    /// Is each token usually written with a capital in mid-sentence ("I",
    /// "Percy")? One flag per token.
    pub capital: Vec<bool>,
    /// `N(w)` per token.
    pub unigram: Vec<u32>,
    /// Contexts of length `1..ORDER` (index `k − 1`).
    pub contexts: Vec<Contexts>,
    /// All tokens counted.
    pub total: u64,
}

/// Settings for [`Grammar::speak`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakParams {
    /// How strongly the thought drives the next word, against the habit of
    /// the text's word order.
    pub focus: f64,
    /// Sentences kept side by side while building.
    pub beam: usize,
    /// Fewest words in a sentence.
    pub min_words: usize,
    /// Most words in a sentence.
    pub max_words: usize,
}

/// A finished sentence in Delacroix's own words.
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    /// The tokens, without the sentence ends.
    pub tokens: Vec<Token>,
    /// The content neurons said, in order.
    pub concepts: Vec<u32>,
    /// How many of the asked-about concepts it says.
    pub covered: usize,
    /// Mean input per token (`ln P + focus · a`), sentence end included.
    pub input: f64,
    /// Mean `ln P` per token, sentence end included: how much it sounds like
    /// the text's own word order.
    pub fluency: f64,
}

struct Building {
    tokens: Vec<Token>,
    input: f64,
    log_p: f64,
    covered: usize,
}

impl Grammar {
    /// The sentence-end token.
    pub fn end(&self) -> Token {
        self.neurons + self.words.len() as u32
    }

    /// The token for a word that is neither a neuron nor a grammar word.
    pub fn other(&self) -> Token {
        self.end() + 1
    }

    /// Number of distinct tokens.
    pub fn tokens(&self) -> usize {
        self.other() as usize + 1
    }

    /// Has any word order been learned?
    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    /// Is this token a grammar neuron?
    pub fn is_grammar(&self, t: Token) -> bool {
        t >= self.neurons && t < self.end()
    }

    /// Is this token in-sentence punctuation?
    pub fn is_punctuation(&self, t: Token) -> bool {
        self.is_grammar(t) && PUNCTUATION.contains(&self.words[(t - self.neurons) as usize].as_str())
    }

    /// The grammar neuron for a word, if it is one.
    pub fn grammar_token(&self, word: &str) -> Option<Token> {
        self.words.binary_search_by(|w| w.as_str().cmp(word)).ok().map(|k| self.neurons + k as u32)
    }

    /// Learn from documents, each with the voice it was written in. `vocab`
    /// gives the content neurons.
    pub fn learn<'a>(texts: impl IntoIterator<Item = (&'a str, Voice)>, tok: &Tokenizer, vocab: &Vocab) -> Grammar {
        // Pieces as written, per sentence, per document: (lowercase, starts
        // with a capital).
        type Sentence = Vec<(String, bool)>;
        let mut docs: Vec<(Vec<Sentence>, Voice)> = Vec::new();
        for (text, voice) in texts {
            let mut said = Vec::new();
            for s in sentences(text) {
                let s = s.replace('\u{2019}', "'");
                let pieces: Sentence = piece_regex()
                    .find_iter(&s)
                    .map(|m| (normalize(m.as_str()), m.as_str().chars().next().is_some_and(char::is_uppercase)))
                    .skip_while(|(w, _)| PUNCTUATION.contains(&w.as_str()))
                    .collect();
                if !pieces.is_empty() {
                    said.push(pieces);
                }
            }
            docs.push((said, voice));
        }
        let content = |w: &str, voice: Voice| -> Option<u32> {
            tok.concept_in(w, voice).filter(|c| c != SELF).and_then(|c| vocab.id(&c))
        };
        let is_small = |w: &str| tok.is_stopword(w) || tok.is_person_word(w) || PUNCTUATION.contains(&w);
        let mut small: Vec<String> = docs
            .iter()
            .flat_map(|(ss, v)| ss.iter().flatten().map(move |p| (p, *v)))
            .filter(|((w, _), v)| content(w, *v).is_none() && is_small(w))
            .map(|((w, _), _)| w.clone())
            .collect();
        small.sort();
        small.dedup();
        let mut g = Grammar { neurons: vocab.len() as u32, words: small, ..Grammar::default() };
        let (end, other, n) = (g.end(), g.other(), g.tokens());
        let token = |w: &str, voice: Voice| content(w, voice).or_else(|| g.grammar_token(w)).unwrap_or(other);
        let mut uni = vec![0u32; n];
        let mut caps = vec![(0u32, 0u32); n];
        let mut counts: Vec<FxHashMap<(u128, Token), u32>> = vec![FxHashMap::default(); ORDER - 1];
        let mut total = 0u64;
        for (said, voice) in &docs {
            let mut chain: Vec<Token> = Vec::new();
            for s in said {
                for (k, (w, cap)) in s.iter().enumerate() {
                    let t = token(w, *voice);
                    if k > 0 {
                        let c = &mut caps[t as usize];
                        c.0 += *cap as u32;
                        c.1 += 1;
                    }
                    chain.push(t);
                }
                chain.push(end);
            }
            for i in 0..chain.len() {
                let (history, w) = (&chain[..i], chain[i]);
                uni[w as usize] += 1;
                total += 1;
                for (k, table) in counts.iter_mut().enumerate() {
                    *table.entry((pack(history, k + 1, end), w)).or_insert(0) += 1;
                }
            }
        }
        // "I" is always a capital, even if every "I" began a sentence.
        if let Some(i) = g.grammar_token("i") {
            caps[i as usize] = (1, 1);
        }
        g.capital = caps.iter().map(|&(up, all)| all > 0 && 2 * up > all).collect();
        g.unigram = uni;
        g.contexts = counts
            .into_iter()
            .map(|table| {
                let mut pairs: Vec<((u128, Token), u32)> = table.into_iter().collect();
                pairs.sort_unstable_by_key(|p| p.0);
                let mut c = Contexts::default();
                for ((key, w), count) in pairs {
                    if c.keys.last() != Some(&key) {
                        c.keys.push(key);
                        c.total.push(0);
                        c.start.push(c.next.len() as u32);
                    }
                    *c.total.last_mut().expect("pushed") += count;
                    c.next.push((w, count));
                }
                c.start.push(c.next.len() as u32);
                c
            })
            .collect();
        g.total = total;
        g
    }

    /// Every heard pair `(v, w, N(v w))`.
    pub fn bigrams(&self) -> impl Iterator<Item = (Token, Token, u32)> + '_ {
        let c = self.contexts.first();
        c.into_iter().flat_map(|c| {
            c.keys.iter().enumerate().flat_map(move |(i, &v)| {
                c.next[c.start[i] as usize..c.start[i + 1] as usize].iter().map(move |&(w, n)| (v as Token, w, n))
            })
        })
    }

    /// What was heard after each context of the history, shortest first.
    fn heard_after(&self, history: &[Token]) -> Vec<Heard<'_>> {
        let end = self.end();
        self.contexts.iter().enumerate().map(|(k, c)| c.find(pack(history, k + 1, end))).collect()
    }

    /// `P(w | history)` from the contexts [`Grammar::heard_after`] found.
    fn p_after(&self, heard: &[Heard<'_>], w: Token) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let mut p = self.unigram.get(w as usize).copied().unwrap_or(0) as f64 / self.total as f64;
        for (total, next) in heard.iter().flatten() {
            let n_hw = next.binary_search_by_key(&w, |x| x.0).map_or(0, |i| next[i].1) as f64;
            let t = next.len() as f64;
            p = (n_hw + t * p) / (*total as f64 + t);
        }
        p
    }

    /// `P(w | history)`, interpolated (Witten–Bell) over every context length.
    pub fn p(&self, history: &[Token], w: Token) -> f64 {
        self.p_after(&self.heard_after(history), w)
    }

    /// A text as the chain of tokens [`Grammar::learn`] reads: every sentence's
    /// pieces (leading punctuation skipped), then `END`. A word that is
    /// neither a neuron nor a grammar word of this grammar becomes `OTHER`.
    pub fn chain(&self, text: &str, voice: Voice, tok: &Tokenizer, vocab: &Vocab) -> Vec<Token> {
        let mut chain = Vec::new();
        for s in sentences(text) {
            let s = s.replace('\u{2019}', "'");
            let before = chain.len();
            for w in piece_regex()
                .find_iter(&s)
                .map(|m| normalize(m.as_str()))
                .skip_while(|w| PUNCTUATION.contains(&w.as_str()))
            {
                let t = tok
                    .concept_in(&w, voice)
                    .filter(|c| c != SELF)
                    .and_then(|c| vocab.id(&c))
                    .or_else(|| self.grammar_token(&w))
                    .unwrap_or_else(|| self.other());
                chain.push(t);
            }
            if chain.len() > before {
                chain.push(self.end());
            }
        }
        chain
    }

    /// `P(w | history)` for every token `w` (`0..tokens()`), the counts'
    /// own interpolated estimate; nothing else is applied to it.
    pub fn next_p(&self, history: &[Token]) -> Vec<f64> {
        let heard = self.heard_after(history);
        (0..self.tokens() as Token).map(|w| self.p_after(&heard, w)).collect()
    }

    /// Bytes the counted word order takes in memory (contexts, followers, unigrams).
    pub fn bytes(&self) -> usize {
        let contexts: usize = self.contexts.iter().map(|c| c.keys.len() * 16 + c.total.len() * 4 + c.start.len() * 4 + c.next.len() * 8).sum();
        contexts + self.unigram.len() * 4
    }

    /// Rank possible next words using the same learned probabilities as reply composition.
    pub fn predict<'a>(&'a self, prefix: &str, tok: &Tokenizer, vocab: &'a Vocab, limit: usize) -> Vec<(&'a str, f64)> {
        let normalized = prefix.replace('\u{2019}', "'");
        let context = normalized.rsplit(['.', '!', '?', '\n']).next().unwrap_or_default();
        let mut history = vec![self.end()];
        for piece in piece_regex().find_iter(context) {
            let word = normalize(piece.as_str());
            let token = tok.concept_in(&word, Voice::Author)
                .filter(|w| w != SELF)
                .and_then(|w| vocab.id(&w))
                .or_else(|| self.grammar_token(&word))
                .unwrap_or_else(|| self.other());
            history.push(token);
        }
        if history.len() == 1 || self.is_empty() || limit == 0 {
            return Vec::new();
        }
        let heard = self.heard_after(&history);
        let mut words: Vec<_> = (0..self.end())
            .filter(|&t| !self.is_punctuation(t))
            .map(|t| (self.surface(t, vocab), self.p_after(&heard, t)))
            .filter(|&(word, p)| word != SELF && p > 0.0)
            .collect();
        words.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        words.truncate(limit);
        words
    }

    /// The written form of a token.
    pub fn surface<'a>(&'a self, t: Token, vocab: &'a Vocab) -> &'a str {
        if t < self.neurons {
            vocab.word(t)
        } else if self.is_grammar(t) {
            &self.words[(t - self.neurons) as usize]
        } else {
            ""
        }
    }

    /// Write tokens as a sentence: a capital first, learned capitals for
    /// names and "I", punctuation against the word before it, a full stop at
    /// the end.
    pub fn render(&self, tokens: &[Token], vocab: &Vocab) -> String {
        let capitalize = |w: &str| {
            let mut c = w.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect::<String>()).unwrap_or_default()
        };
        let mut out = String::new();
        for (k, &t) in tokens.iter().enumerate() {
            let w = self.surface(t, vocab);
            if k > 0 && !self.is_punctuation(t) {
                out.push(' ');
            }
            if k == 0 || self.capital.get(t as usize).copied().unwrap_or(false) {
                out.push_str(&capitalize(w));
            } else {
                out.push_str(w);
            }
        }
        out.push('.');
        out
    }

    /// Say a thought in Delacroix's own words: sentences drawn from heard transitions, best first.
    ///
    /// `thought` is (concept, activation); `asked` are the concepts the input
    /// named; `before` is what was just said (the chain runs on from it).
    /// Finished sentences are ordered by how many asked-about concepts they
    /// say, then by fluency (mean `ln P` per token).
    pub fn speak(&self, thought: &[(u32, f32)], asked: &[u32], before: &[Token], params: &SpeakParams) -> Vec<Spoken> {
        if self.is_empty() || thought.is_empty() {
            return Vec::new();
        }
        let top = thought.iter().map(|&(_, a)| a).fold(0.0f32, f32::max).max(f32::EPSILON) as f64;
        let mut lit = vec![0.0f64; self.neurons as usize];
        for &(c, a) in thought {
            if c < self.neurons && a > 0.0 {
                lit[c as usize] = a as f64 / top;
            }
        }
        let asked: Vec<u32> = asked.iter().copied().filter(|&c| c < self.neurons && lit[c as usize] > 0.0).collect();
        let (end, other) = (self.end(), self.other());
        let mut start: Vec<Token> = before.iter().rev().take(ORDER - 1).rev().copied().collect();
        if start.last() != Some(&end) {
            start.push(end);
        }
        // A sentence ends only where its context makes the full stop at least
        // as likely as it is on average: where the text itself ends sentences.
        let end_rate = self.unigram[end as usize] as f64 / self.total as f64;
        let mut beams = vec![Building { tokens: Vec::new(), input: 0.0, log_p: 0.0, covered: 0 }];
        let mut done: Vec<Spoken> = Vec::new();
        let mut history: Vec<Token> = Vec::new();
        for _ in 0..=params.max_words {
            let mut next: Vec<Building> = Vec::new();
            for b in &beams {
                history.clear();
                history.extend(&start);
                history.extend(&b.tokens);
                let heard = self.heard_after(&history);
                // A single ambiguous word can splice two incompatible clauses.
                // Keep the preceding word as well whenever that pair was heard.
                // Witten–Bell still scores these successors with all four suffix lengths.
                // At a sentence start the pair (last word, END) is the one place
                // the text went next; every sentence opener is in (END) alone.
                let candidates = if history.last() == Some(&end) {
                    heard.first().copied().flatten()
                } else {
                    heard.iter().take(2).rev().flatten().next().copied()
                };
                let Some((_, followers)) = candidates else { continue };
                let last = b.tokens.last().copied();
                for &(w, _) in followers {
                    if w == other {
                        continue;
                    }
                    let is_content = w < self.neurons;
                    // Repetition can be grammatical ("the night ... the night").
                    // Count the concept's drive and question coverage only on first mention.
                    let first_mention = is_content && !b.tokens.contains(&w);
                    // Punctuation sits between words: never first, never twice
                    // running, never right before the full stop.
                    let punct = self.is_punctuation(w);
                    if punct && last.is_none_or(|t| self.is_punctuation(t)) {
                        continue;
                    }
                    if w == end && last.is_some_and(|t| self.is_punctuation(t)) {
                        continue;
                    }
                    let p = self.p_after(&heard, w);
                    if p <= 0.0 {
                        continue;
                    }
                    let drive = if first_mention { params.focus * lit[w as usize] } else { 0.0 };
                    let log_word = p.ln();
                    let log_p = b.log_p + log_word;
                    let input = b.input + log_word + drive;
                    if w == end {
                        if p < end_rate {
                            continue;
                        }
                        let words = b.tokens.iter().filter(|&&t| !self.is_punctuation(t)).count();
                        if words >= params.min_words && (b.covered > 0 || asked.is_empty()) {
                            let concepts: Vec<u32> = b.tokens.iter().copied().filter(|&t| t < self.neurons).collect();
                            done.push(Spoken {
                                tokens: b.tokens.clone(),
                                concepts,
                                covered: b.covered,
                                input: input / (b.tokens.len() + 1) as f64,
                                fluency: log_p / (b.tokens.len() + 1) as f64,
                            });
                        }
                        continue;
                    }
                    if b.tokens.len() == params.max_words {
                        continue;
                    }
                    let mut tokens = b.tokens.clone();
                    tokens.push(w);
                    let covered = b.covered + usize::from(first_mention && asked.contains(&w));
                    next.push(Building { tokens, input, log_p, covered });
                }
            }
            if next.is_empty() {
                break;
            }
            let order = |a: &Building, b: &Building| b.input.total_cmp(&a.input).then_with(|| a.tokens.cmp(&b.tokens));
            if next.len() > params.beam {
                next.select_nth_unstable_by(params.beam, order);
                next.truncate(params.beam);
            }
            next.sort_unstable_by(order);
            beams = next;
        }
        done.sort_by(|a, b| {
            b.covered.cmp(&a.covered).then(b.fluency.total_cmp(&a.fluency)).then_with(|| a.tokens.cmp(&b.tokens))
        });
        done.dedup_by(|a, b| a.tokens == b.tokens);
        done
    }

    /// Word classes that emerge from word order: the `top` most frequent
    /// tokens, each described by its left and right neighbours, grouped
    /// into `k` classes by k-means. Each class lists its tokens, most
    /// frequent first; classes are largest first.
    pub fn classes(&self, top: usize, k: usize) -> Vec<Vec<Token>> {
        let (end, other) = (self.end(), self.other());
        let mut freq: Vec<Token> =
            (0..self.tokens() as Token).filter(|&t| t != end && t != other && self.unigram[t as usize] > 0).collect();
        freq.sort_by(|a, b| self.unigram[*b as usize].cmp(&self.unigram[*a as usize]).then(a.cmp(b)));
        let words: Vec<Token> = freq.iter().copied().take(top).collect();
        if words.len() < 2 || k == 0 {
            return vec![words];
        }
        // Context features: the most frequent tokens, plus the sentence end.
        let mut features: Vec<Token> = freq.iter().copied().take(100).collect();
        features.push(end);
        let slot: BTreeMap<Token, usize> = features.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let f = features.len();
        let row: BTreeMap<Token, usize> = words.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let mut x = vec![vec![0.0f64; 2 * f]; words.len()];
        for (a, b, c) in self.bigrams() {
            if let (Some(&r), Some(&s)) = (row.get(&b), slot.get(&a)) {
                x[r][s] += c as f64; // what comes before b
            }
            if let (Some(&r), Some(&s)) = (row.get(&a), slot.get(&b)) {
                x[r][f + s] += c as f64; // what comes after a
            }
        }
        for v in &mut x {
            v.iter_mut().for_each(|e| *e = e.ln_1p());
            let norm = v.iter().map(|e| e * e).sum::<f64>().sqrt();
            if norm > 0.0 {
                v.iter_mut().for_each(|e| *e /= norm);
            }
        }
        let labels = kmeans(&x, k.min(words.len()));
        let mut groups: Vec<Vec<Token>> = vec![Vec::new(); k.min(words.len())];
        for (i, &l) in labels.iter().enumerate() {
            groups[l].push(words[i]);
        }
        groups.retain(|g| !g.is_empty());
        groups.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
        groups
    }
}

fn dist2(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Deterministic k-means: start from the first point, then repeatedly the
/// point farthest from every centre chosen so far; 50 rounds at most.
fn kmeans(x: &[Vec<f64>], k: usize) -> Vec<usize> {
    let mut centres: Vec<Vec<f64>> = vec![x[0].clone()];
    while centres.len() < k {
        let far = (0..x.len())
            .max_by(|&a, &b| {
                let da = centres.iter().map(|c| dist2(&x[a], c)).fold(f64::INFINITY, f64::min);
                let db = centres.iter().map(|c| dist2(&x[b], c)).fold(f64::INFINITY, f64::min);
                da.total_cmp(&db).then(b.cmp(&a))
            })
            .unwrap_or(0);
        centres.push(x[far].clone());
    }
    let mut labels = vec![0usize; x.len()];
    for _ in 0..50 {
        let mut changed = false;
        for (i, v) in x.iter().enumerate() {
            let best = (0..k).min_by(|&a, &b| dist2(v, &centres[a]).total_cmp(&dist2(v, &centres[b]))).unwrap_or(0);
            if labels[i] != best {
                labels[i] = best;
                changed = true;
            }
        }
        for (c, centre) in centres.iter_mut().enumerate() {
            let members: Vec<&Vec<f64>> = x.iter().zip(&labels).filter(|(_, &l)| l == c).map(|(v, _)| v).collect();
            if members.is_empty() {
                continue;
            }
            for (d, e) in centre.iter_mut().enumerate() {
                *e = members.iter().map(|m| m[d]).sum::<f64>() / members.len() as f64;
            }
        }
        if !changed {
            break;
        }
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (Grammar, Vocab) {
        let vocab = Vocab::from_parts(vec!["cat".into(), "dog".into(), "sat".into(), "mat".into()], vec![3, 2, 3, 2]);
        let text = "The cat sat on the mat. The dog sat on the mat, quietly. The cat sat.";
        let g = Grammar::learn([(text, Voice::Text)], &Tokenizer::default(), &vocab);
        (g, vocab)
    }

    #[test]
    fn counts_what_follows_what() {
        let (g, _) = tiny();
        let the = g.grammar_token("the").unwrap();
        let cat = 0;
        // "the cat" twice; "the" is followed 5 times in all.
        let after_the = g.contexts[0].find(pack(&[the], 1, g.end())).unwrap();
        assert_eq!(after_the.0, 5);
        assert_eq!(after_the.1.iter().find(|x| x.0 == cat).map(|x| x.1), Some(2));
        for history in [vec![], vec![the], vec![g.end(), the, cat]] {
            let total: f64 = (0..g.tokens() as Token).map(|w| g.p(&history, w)).sum();
            assert!((total - 1.0).abs() < 1e-9, "probabilities sum to one after {history:?}: {total}");
        }
    }

    #[test]
    fn longer_contexts_decide_fixed_phrases() {
        let (g, _) = tiny();
        let (the, on, sat) = (g.grammar_token("the").unwrap(), g.grammar_token("on").unwrap(), 2);
        // "sat on the" is always followed by "mat"; "the" alone is not.
        let mat = 3;
        assert!(g.p(&[sat, on, the], mat) > g.p(&[the], mat));
    }

    #[test]
    fn speaks_only_lit_neurons_and_grammar() {
        let (g, vocab) = tiny();
        let params = SpeakParams { focus: 3.0, beam: 16, min_words: 3, max_words: 8 };
        let said = g.speak(&[(1, 1.0), (2, 0.5), (3, 0.4)], &[1], &[], &params);
        let best = said.first().expect("a sentence");
        assert_eq!(best.covered, 1);
        assert!(best.tokens.iter().all(|&t| t == 1 || t == 2 || t == 3 || g.is_grammar(t)));
        assert_eq!(g.render(&best.tokens, &vocab), "The dog sat on the mat.");
    }

    #[test]
    fn punctuation_is_grammar() {
        let (g, vocab) = tiny();
        let comma = g.grammar_token(",").expect("a comma neuron");
        assert!(g.is_punctuation(comma));
        let the = g.grammar_token("the").unwrap();
        assert_eq!(g.render(&[the, 1, comma, 2], &vocab), "The dog, sat.");
    }
}
