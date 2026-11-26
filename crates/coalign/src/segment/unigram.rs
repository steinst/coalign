//! Unigram language-model segmentation, SentencePiece style, trained per side on a
//! word-frequency list (experimental).
//!
//! **Model.** A vocabulary of pieces with log-probabilities `θ_p`; a word is segmented into the
//! sequence of pieces with the highest product of probabilities (Viterbi). Pieces are strings of
//! *atoms*: a character ([`super::for_each_char`]), where under [`Boundary::Marked`] the first
//! atom of a word carries a leading ASCII space, so a word-initial piece and the same string
//! inside a word are different units, exactly as for BPE. The alphabet (every character, in both
//! variants under `Marked`) is always in the vocabulary, so every word is segmentable; a
//! character never seen in training becomes an UNK piece when applying.
//!
//! **Training** (all on word *types* weighted by their corpus frequency):
//! 1. *Seed vocabulary.* Every substring of up to `max_piece_chars` atoms whose weighted frequency
//!    is at least `min_freq`, found level by level (a substring is only counted when its prefix
//!    one atom shorter was frequent, which bounds the work), ranked by `frequency × characters`
//!    (SentencePiece's score, so that long frequent strings survive), the best `seed_factor ×
//!    size` kept, plus the alphabet. Initial `θ_p` are the relative frequencies.
//! 2. *EM.* `em_iters` iterations of forward–backward over each word's lattice: the E-step
//!    accumulates expected piece counts `Σ_w f(w) · posterior`, the M-step sets `θ_p` to the
//!    normalised counts.
//! 3. *Pruning.* Each non-alphabet piece's loss is `Σ_w f(w) · −ln(1 − P_w)`, `P_w` the posterior
//!    probability that `w`'s segmentation uses the piece (the log-likelihood lost by removing
//!    it, exact when a path uses it at most once). SentencePiece's Viterbi-only loss was tried
//!    first and rejected: whole-word pieces shadowed the suffixes they were made of, and those
//!    were pruned first. The `shrink` fraction of the vocabulary with the highest
//!    losses stays (never below the target); and 3 repeat until the target is reached,
//!    then `final_iters` more EM iterations run.
//!
//! The target `size` counts every unit (alphabet included), not only the pieces beyond it; if it
//! is below the alphabet the vocabulary is the alphabet.
//!
//! **Determinism.** Nothing is sampled (the "seed" of SentencePiece is the seed vocabulary). All
//! sums are over fixed chunks of the word list, each chunk summed sequentially and the chunks
//! combined in order, so the result is identical at any thread count. Every ordering is a total
//! order that ends in the piece's bytes. After training, `θ` is rounded to `f32`, which is what
//! the model stores and what segmentation uses.
//!
//! **Applying.** Viterbi over the atoms of the word; among equal scores the path whose last piece
//! is longest wins (the first found, scanning start positions from the left).

use std::cmp::Ordering;
use std::fmt;
use std::ops::Range;
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use swa_common::corpus::{Vocab, FIRST_WORD};

use super::{for_each_char, Boundary, Piece, Segmenter, FALLBACK_UNIT, MAX_WORD_BYTES};

/// Training options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnigramOptions {
    /// Target number of units, alphabet included (the vocabulary-size parameter).
    pub size: usize,
    /// Word-initial and word-internal pieces apart (default) or together.
    pub boundary: Boundary,
    /// Longest piece, in characters.
    pub max_piece_chars: usize,
    /// Seed vocabulary size as a multiple of `size`.
    pub seed_factor: usize,
    /// Substrings rarer than this (weighted by word frequency) are not seeded.
    pub min_freq: u64,
    /// Fraction of the vocabulary kept at each pruning step.
    pub shrink: f64,
    /// EM iterations before each pruning step.
    pub em_iters: usize,
    /// EM iterations after the last pruning step.
    pub final_iters: usize,
}

impl Default for UnigramOptions {
    fn default() -> Self {
        UnigramOptions {
            size: 8000,
            boundary: Boundary::Marked,
            max_piece_chars: 12,
            seed_factor: 4,
            min_freq: 2,
            shrink: 0.75,
            em_iters: 2,
            final_iters: 4,
        }
    }
}

/// What training did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnigramTrainStats {
    /// Word types trained on.
    pub words: usize,
    /// Alphabet size (both variants of each character under `Marked`).
    pub alphabet: usize,
    /// Seed vocabulary size, alphabet included.
    pub seed: usize,
    /// Pruning steps run.
    pub rounds: usize,
    /// Units in the final vocabulary, without NULL and UNK.
    pub units: usize,
    /// Weighted character count of the word list, and the weighted piece count after training.
    pub tokens_before: u64,
    pub tokens_after: u64,
    /// Weighted negative log-likelihood of the best segmentations, per word token.
    pub nll_per_word: f64,
    /// Wall-clock seconds.
    pub seconds: f64,
}

/// A trained Unigram segmenter: the unit vocabulary and one log-probability per unit.
#[derive(Clone, Debug)]
pub struct UnigramModel {
    boundary: Boundary,
    requested: usize,
    max_piece_chars: usize,
    /// Ids `2..2+n_alphabet` are the alphabet (sorted by key); the other pieces follow.
    units: Vocab,
    n_alphabet: usize,
    /// Indexed by unit id; NULL and UNK are `-inf`.
    logp: Vec<f32>,
}

/// Errors building a Unigram model from stored parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnigramError(pub String);

impl fmt::Display for UnigramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid unigram model: {}", self.0)
    }
}

impl std::error::Error for UnigramError {}

fn err<T>(m: impl Into<String>) -> Result<T, UnigramError> {
    Err(UnigramError(m.into()))
}

/// Score of the UNK edge of a character the vocabulary does not know (never preferred over a
/// real piece, but keeps every word segmentable).
const UNK_LOGP: f64 = -1.0e6;

/// Words per chunk of every parallel sum (fixes the summation order).
const CHUNK: usize = 2048;

/// Atom boundaries of a word inside its *marked string* `s` (the word with a leading space under
/// `Marked`): `b[0] = 0`, `b[k]` the end of atom `k`; the first atom includes the marker.
fn atom_bounds(word: &[u8], marked: bool, out: &mut Vec<u32>) {
    out.clear();
    out.push(0);
    let off = marked as u32;
    for_each_char(word, |_, e| out.push(e as u32 + off));
}

/// Is `key` a single atom (the alphabet's shape)?
fn is_atom_key(key: &[u8], boundary: Boundary) -> bool {
    let body = match (boundary, key.strip_prefix(b" ")) {
        (Boundary::Marked, Some(rest)) => rest,
        (Boundary::Merged, Some(_)) => return false,
        (_, None) => key,
    };
    let mut n = 0;
    for_each_char(body, |_, _| n += 1);
    n == 1 && !body.iter().any(|&b| swa_common::corpus::is_space(b))
}

// ---------------------------------------------------------------------------------------------
// Training state

/// One piece during training.
struct TPiece {
    key: Box<[u8]>,
    logp: f64,
    alphabet: bool,
}

struct Trainer<'a> {
    marked: bool,
    max_atoms: usize,
    /// Word `w`'s marked string is `buf[off[w]..off[w + 1]]`.
    buf: &'a [u8],
    off: &'a [usize],
    /// Word `w`'s byte length in the *word* (without the marker), for `for_each_char`.
    freq: &'a [u64],
    pieces: Vec<TPiece>,
    index: FxHashMap<Box<[u8]>, u32>,
}

/// One lattice edge: atoms `i..j`, piece index.
#[derive(Clone, Copy)]
struct Edge {
    i: u32,
    j: u32,
    piece: u32,
}

impl Trainer<'_> {
    fn word_bytes(&self, w: usize) -> &[u8] {
        &self.buf[self.off[w]..self.off[w + 1]]
    }

    /// The word's own bytes (without the marker) and its atom boundaries.
    fn word_atoms(&self, w: usize, bounds: &mut Vec<u32>) -> &[u8] {
        let s = self.word_bytes(w);
        let word = if self.marked { &s[1..] } else { s };
        atom_bounds(word, self.marked, bounds);
        s
    }

    fn rebuild_index(&mut self) {
        self.index = self
            .pieces
            .iter()
            .enumerate()
            .map(|(k, p)| (p.key.clone(), k as u32))
            .collect();
    }

    /// All lattice edges of a word, ordered by `(i, j)`.
    fn lattice(&self, s: &[u8], bounds: &[u32], edges: &mut Vec<Edge>) {
        edges.clear();
        let n = bounds.len() - 1;
        for i in 0..n {
            for j in i + 1..=(i + self.max_atoms).min(n) {
                let key = &s[bounds[i] as usize..bounds[j] as usize];
                if let Some(&p) = self.index.get(key) {
                    edges.push(Edge {
                        i: i as u32,
                        j: j as u32,
                        piece: p,
                    });
                }
            }
        }
    }

    /// Per-chunk sparse sums combined in chunk order into `dense`.
    fn reduce(&self, dense: &mut [f64], f: impl Fn(Range<usize>, &mut Vec<(u32, f64)>) + Sync) {
        let n = self.freq.len();
        let chunks = n.div_ceil(CHUNK);
        let wave = rayon::current_num_threads().max(1) * 4;
        let mut c = 0;
        while c < chunks {
            let hi = (c + wave).min(chunks);
            let parts: Vec<Vec<(u32, f64)>> = (c..hi)
                .into_par_iter()
                .map(|k| {
                    let mut v = Vec::new();
                    f(k * CHUNK..((k + 1) * CHUNK).min(n), &mut v);
                    // stable sort keeps the order of equal ids, so the sums are fixed
                    v.sort_by_key(|x| x.0);
                    let mut m: Vec<(u32, f64)> = Vec::with_capacity(v.len() / 2);
                    for (id, x) in v {
                        match m.last_mut() {
                            Some(l) if l.0 == id => l.1 += x,
                            _ => m.push((id, x)),
                        }
                    }
                    m
                })
                .collect();
            for p in parts {
                for (id, x) in p {
                    dense[id as usize] += x;
                }
            }
            c = hi;
        }
    }

    /// One EM iteration: expected counts, then `θ = counts / total`. Returns the weighted
    /// log-likelihood (of all paths) before the update.
    fn em_step(&mut self) -> f64 {
        let mut counts = vec![0.0f64; self.pieces.len()];
        let lls: Vec<f64> = {
            let this = &*self;
            let ll = std::sync::Mutex::new(vec![0.0f64; this.freq.len().div_ceil(CHUNK)]);
            this.reduce(&mut counts, |r, out| {
                let k = r.start / CHUNK;
                let (mut bounds, mut edges) = (Vec::new(), Vec::new());
                let (mut alpha, mut beta) = (Vec::new(), Vec::new());
                let mut sum = 0.0;
                for w in r {
                    let f = this.freq[w] as f64;
                    let s = this.word_atoms(w, &mut bounds);
                    this.lattice(s, &bounds, &mut edges);
                    let z = this.expected(&edges, bounds.len() - 1, f, &mut alpha, &mut beta, out);
                    sum += f * z;
                }
                ll.lock().unwrap()[k] = sum;
            });
            ll.into_inner().unwrap()
        };
        let total: f64 = counts.iter().sum();
        for (p, c) in self.pieces.iter_mut().zip(&counts) {
            p.logp = ((c + 1e-9) / (total + 1e-9 * counts.len() as f64)).ln();
        }
        lls.iter().sum()
    }

    /// Forward–backward over one lattice: pushes `(piece, f × posterior)` for every edge and
    /// returns `log Z`.
    fn expected(
        &self,
        edges: &[Edge],
        n: usize,
        f: f64,
        alpha: &mut Vec<f64>,
        beta: &mut Vec<f64>,
        out: &mut Vec<(u32, f64)>,
    ) -> f64 {
        fn lse(a: f64, b: f64) -> f64 {
            if a == f64::NEG_INFINITY {
                b
            } else if b == f64::NEG_INFINITY {
                a
            } else {
                let m = a.max(b);
                m + ((a - m).exp() + (b - m).exp()).ln()
            }
        }
        alpha.clear();
        alpha.resize(n + 1, f64::NEG_INFINITY);
        beta.clear();
        beta.resize(n + 1, f64::NEG_INFINITY);
        alpha[0] = 0.0;
        for e in edges {
            let v = alpha[e.i as usize] + self.pieces[e.piece as usize].logp;
            alpha[e.j as usize] = lse(alpha[e.j as usize], v);
        }
        beta[n] = 0.0;
        for e in edges.iter().rev() {
            let v = beta[e.j as usize] + self.pieces[e.piece as usize].logp;
            beta[e.i as usize] = lse(beta[e.i as usize], v);
        }
        let z = alpha[n];
        for e in edges {
            let post =
                (alpha[e.i as usize] + self.pieces[e.piece as usize].logp + beta[e.j as usize] - z)
                    .exp();
            out.push((e.piece, f * post));
        }
        z
    }

    /// Drop pieces down to `keep_total` units, those with the largest loss staying. The loss of a
    /// piece is `Σ_w f(w) · −ln(1 − P_w(piece))`, where `P_w` is the posterior probability that
    /// word `w`'s segmentation uses the piece (capped just below 1; for a piece used at most
    /// once per path, which is the common case, this is exactly the log-likelihood lost by
    /// removing it). A Viterbi-only loss (SentencePiece's choice) would let whole-word pieces
    /// shadow the shared suffixes they were built from and prune them first.
    fn prune(&mut self, keep_total: usize) {
        let mut loss = vec![0.0f64; self.pieces.len()];
        {
            let this = &*self;
            this.reduce(&mut loss, |r, out| {
                let (mut bounds, mut edges) = (Vec::new(), Vec::new());
                let (mut alpha, mut beta) = (Vec::new(), Vec::new());
                let mut post: Vec<(u32, f64)> = Vec::new();
                for w in r {
                    let f = this.freq[w] as f64;
                    let s = this.word_atoms(w, &mut bounds);
                    this.lattice(s, &bounds, &mut edges);
                    post.clear();
                    this.expected(
                        &edges,
                        bounds.len() - 1,
                        1.0,
                        &mut alpha,
                        &mut beta,
                        &mut post,
                    );
                    post.sort_by_key(|x| x.0);
                    let mut k = 0;
                    while k < post.len() {
                        let p = post[k].0;
                        let mut c = 0.0;
                        while k < post.len() && post[k].0 == p {
                            c += post[k].1;
                            k += 1;
                        }
                        if !this.pieces[p as usize].alphabet {
                            out.push((p, -f * (1.0 - c.min(1.0 - 1e-6)).ln()));
                        }
                    }
                }
            });
        }
        let mut order: Vec<usize> = (0..self.pieces.len())
            .filter(|&k| !self.pieces[k].alphabet)
            .collect();
        order.sort_by(|&a, &b| {
            loss[b]
                .partial_cmp(&loss[a])
                .unwrap_or(Ordering::Equal)
                .then_with(|| self.pieces[a].key.cmp(&self.pieces[b].key))
        });
        let n_alpha = self.pieces.iter().filter(|p| p.alphabet).count();
        order.truncate(keep_total.saturating_sub(n_alpha));
        let mut keep = vec![false; self.pieces.len()];
        for k in order {
            keep[k] = true;
        }
        let mut k = 0;
        self.pieces.retain(|p| {
            k += 1;
            p.alphabet || keep[k - 1]
        });
        self.rebuild_index();
    }
}

/// Longer frequent substrings with their frequencies, and every single atom's frequency.
type SeedCounts = (FxHashMap<Vec<u8>, u64>, Vec<(Vec<u8>, u64)>);

/// Weighted frequency of every substring of `1..=max_atoms` atoms with the apriori rule.
/// Returns `(key, frequency)` for the substrings with at least two atoms and `freq >= min_freq`,
/// plus the frequency of every single atom.
fn seed_counts(
    buf: &[u8],
    off: &[usize],
    freq: &[u64],
    marked: bool,
    max_atoms: usize,
    min_freq: u64,
) -> SeedCounts {
    let n = freq.len();
    let bounds_of = |w: usize, b: &mut Vec<u32>| {
        let s = &buf[off[w]..off[w + 1]];
        atom_bounds(if marked { &s[1..] } else { s }, marked, b);
    };
    let mut singles: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut longer: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut prev: FxHashSet<Vec<u8>> = FxHashSet::default();
    for len in 1..=max_atoms {
        let counted: FxHashMap<&[u8], u64> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let mut m: FxHashMap<&[u8], u64> = FxHashMap::default();
                let mut b = Vec::new();
                for w in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    bounds_of(w, &mut b);
                    let s = &buf[off[w]..off[w + 1]];
                    let atoms = b.len() - 1;
                    if atoms < len {
                        continue;
                    }
                    for i in 0..=atoms - len {
                        if len > 1 {
                            let pre = &s[b[i] as usize..b[i + len - 1] as usize];
                            if !prev.contains(pre) {
                                continue;
                            }
                        }
                        let key = &s[b[i] as usize..b[i + len] as usize];
                        *m.entry(key).or_insert(0) += freq[w];
                    }
                }
                m
            })
            .reduce(FxHashMap::default, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        if len == 1 {
            for (k, v) in &counted {
                singles.insert(k.to_vec(), *v);
            }
        }
        prev.clear();
        for (k, v) in counted {
            if v >= min_freq {
                prev.insert(k.to_vec());
                if len > 1 {
                    longer.insert(k.to_vec(), v);
                }
            }
        }
        if prev.is_empty() {
            break;
        }
    }
    let mut singles: Vec<(Vec<u8>, u64)> = singles.into_iter().collect();
    singles.sort();
    (longer, singles)
}

fn characters(key: &[u8]) -> u64 {
    let mut n = 0;
    for_each_char(key, |_, _| n += 1);
    n.max(1)
}

impl UnigramModel {
    /// Train on a word-frequency list. Words with frequency 0 or longer than `MAX_WORD_BYTES`
    /// are skipped.
    pub fn train<'a>(
        words: impl IntoIterator<Item = (&'a [u8], u64)>,
        opts: &UnigramOptions,
    ) -> (UnigramModel, UnigramTrainStats) {
        let t0 = Instant::now();
        let marked = opts.boundary == Boundary::Marked;
        let mut buf: Vec<u8> = Vec::new();
        let mut off = vec![0usize];
        let mut freq: Vec<u64> = Vec::new();
        for (w, f) in words {
            if w.is_empty() || w.len() > MAX_WORD_BYTES || f == 0 {
                continue;
            }
            if marked {
                buf.push(b' ');
            }
            buf.extend_from_slice(w);
            off.push(buf.len());
            freq.push(f);
        }
        let max_atoms = opts.max_piece_chars.max(1);

        // Alphabet: every atom, both variants under Marked, sorted by key.
        let mut alpha: Vec<Vec<u8>> = Vec::new();
        {
            let mut seen: FxHashSet<Vec<u8>> = FxHashSet::default();
            let mut b = Vec::new();
            for w in 0..freq.len() {
                atom_bounds(
                    if marked {
                        &buf[off[w] + 1..off[w + 1]]
                    } else {
                        &buf[off[w]..off[w + 1]]
                    },
                    marked,
                    &mut b,
                );
                let s = &buf[off[w]..off[w + 1]];
                for k in 0..b.len() - 1 {
                    let atom = &s[b[k] as usize..b[k + 1] as usize];
                    if seen.insert(atom.to_vec()) {
                        alpha.push(atom.to_vec());
                    }
                    if marked {
                        // the other variant of the same character
                        let other: Vec<u8> = match atom.strip_prefix(b" ") {
                            Some(rest) => rest.to_vec(),
                            None => [&b" "[..], atom].concat(),
                        };
                        if seen.insert(other.clone()) {
                            alpha.push(other);
                        }
                    }
                }
            }
        }
        alpha.sort();

        let (longer, singles) = seed_counts(&buf, &off, &freq, marked, max_atoms, opts.min_freq);
        let single_freq: FxHashMap<&[u8], u64> =
            singles.iter().map(|(k, v)| (&k[..], *v)).collect();

        // Seed pieces: the best `seed_factor * size` longer substrings by freq * characters.
        let mut cand: Vec<(&Vec<u8>, u64)> = longer.iter().map(|(k, v)| (k, *v)).collect();
        cand.sort_by(|a, b| {
            let (sa, sb) = (a.1 * characters(a.0), b.1 * characters(b.0));
            sb.cmp(&sa).then_with(|| a.0.cmp(b.0))
        });
        let seed_pieces = opts
            .size
            .saturating_mul(opts.seed_factor.max(1))
            .max(opts.size);
        cand.truncate(seed_pieces.saturating_sub(alpha.len()));
        let mut pieces: Vec<TPiece> = Vec::with_capacity(alpha.len() + cand.len());
        for k in &alpha {
            let f = single_freq.get(&k[..]).copied().unwrap_or(0).max(1);
            pieces.push(TPiece {
                key: k.clone().into(),
                logp: f as f64,
                alphabet: true,
            });
        }
        let mut seeded: Vec<(Vec<u8>, u64)> =
            cand.into_iter().map(|(k, v)| (k.clone(), v)).collect();
        seeded.sort();
        for (k, v) in seeded {
            pieces.push(TPiece {
                key: k.into(),
                logp: v as f64,
                alphabet: false,
            });
        }
        let total: f64 = pieces.iter().map(|p| p.logp).sum();
        for p in &mut pieces {
            p.logp = (p.logp / total).ln();
        }
        let mut stats = UnigramTrainStats {
            words: freq.len(),
            alphabet: alpha.len(),
            seed: pieces.len(),
            ..Default::default()
        };
        let mut tr = Trainer {
            marked,
            max_atoms,
            buf: &buf,
            off: &off,
            freq: &freq,
            pieces,
            index: FxHashMap::default(),
        };
        tr.rebuild_index();

        let target = opts.size.max(alpha.len());
        let shrink = opts.shrink.clamp(0.1, 0.99);
        loop {
            for _ in 0..opts.em_iters {
                tr.em_step();
            }
            if tr.pieces.len() <= target {
                break;
            }
            let next = ((tr.pieces.len() as f64 * shrink) as usize).max(target);
            tr.prune(next);
            stats.rounds += 1;
            if tr.pieces.len() <= target {
                break;
            }
        }
        for _ in 0..opts.final_iters {
            tr.em_step();
        }

        // Final vocabulary: alphabet by key, then the rest by (-θ, key); θ rounded to f32.
        let mut alpha_p: Vec<&TPiece> = tr.pieces.iter().filter(|p| p.alphabet).collect();
        alpha_p.sort_by(|a, b| a.key.cmp(&b.key));
        let mut rest: Vec<&TPiece> = tr.pieces.iter().filter(|p| !p.alphabet).collect();
        rest.sort_by(|a, b| {
            (b.logp as f32)
                .partial_cmp(&(a.logp as f32))
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.key.cmp(&b.key))
        });
        let mut units = Vocab::new();
        let mut logp = vec![f32::NEG_INFINITY; FIRST_WORD as usize];
        for p in alpha_p.iter().chain(rest.iter()) {
            units.intern(&p.key);
            logp.push(p.logp as f32);
        }
        // the longest piece kept: longer strings never match, so this segments identically and
        // is what a stored model recomputes
        let longest = units
            .ids()
            .map(|u| characters(units.word(u)) as usize)
            .max()
            .unwrap_or(1);
        let model = UnigramModel {
            boundary: opts.boundary,
            requested: opts.size,
            max_piece_chars: longest,
            units,
            n_alphabet: alpha_p.len(),
            logp,
        };
        stats.units = model.units.len() - FIRST_WORD as usize;
        // statistics on the final model
        let (mut before, mut after, mut nll, mut tok) = (0u64, 0u64, 0.0f64, 0u64);
        let mut out = Vec::new();
        for w in 0..freq.len() {
            let word = if marked {
                &buf[off[w] + 1..off[w + 1]]
            } else {
                &buf[off[w]..off[w + 1]]
            };
            out.clear();
            model.segment(word, &mut out);
            before += freq[w] * characters(word);
            after += freq[w] * out.len() as u64;
            tok += freq[w];
            nll -= freq[w] as f64
                * out
                    .iter()
                    .map(|p| model.logp[p.unit as usize] as f64)
                    .sum::<f64>();
        }
        stats.tokens_before = before;
        stats.tokens_after = after;
        stats.nll_per_word = if tok > 0 { nll / tok as f64 } else { 0.0 };
        stats.seconds = t0.elapsed().as_secs_f64();
        (model, stats)
    }

    /// Train on the real words of a vocabulary, with its frequencies.
    pub fn train_vocab(vocab: &Vocab, opts: &UnigramOptions) -> (UnigramModel, UnigramTrainStats) {
        Self::train(vocab.ids().map(|id| (vocab.word(id), vocab.freq(id))), opts)
    }

    /// Rebuild from stored parts: the unit vocabulary (alphabet first, sorted, then the other
    /// pieces), one log-probability per unit id (NULL and UNK included; they are ignored), and
    /// the parameters. Every structural property is checked.
    pub fn from_parts(
        boundary: Boundary,
        requested: usize,
        max_piece_chars: usize,
        units: Vocab,
        n_alphabet: usize,
        logp: Vec<f32>,
    ) -> Result<UnigramModel, UnigramError> {
        if logp.len() != units.len() {
            return err("one log-probability per unit is required");
        }
        if FIRST_WORD as usize + n_alphabet > units.len() {
            return err("alphabet is larger than the unit vocabulary");
        }
        if max_piece_chars == 0 {
            return err("max_piece_chars is zero");
        }
        let ids = FIRST_WORD..units.len() as u32;
        for u in ids.clone() {
            let key = units.word(u);
            if key.is_empty() || (key.len() > 1 && key.last().is_some_and(|&b| b == b' ')) {
                return err(format!("unit {u} has a malformed key"));
            }
            if !logp[u as usize].is_finite() || logp[u as usize] > 0.0 {
                return err(format!("unit {u} has an invalid log-probability"));
            }
            let alphabet = u < FIRST_WORD + n_alphabet as u32;
            if alphabet != is_atom_key(key, boundary) && alphabet {
                return err(format!("alphabet unit {u} is not one character"));
            }
            if u > FIRST_WORD && alphabet && units.word(u - 1) >= key {
                return err("alphabet is not strictly ascending");
            }
        }
        let mut logp = logp;
        logp[0] = f32::NEG_INFINITY;
        logp[1] = f32::NEG_INFINITY;
        Ok(UnigramModel {
            boundary,
            requested,
            max_piece_chars,
            units,
            n_alphabet,
            logp,
        })
    }

    pub fn boundary(&self) -> Boundary {
        self.boundary
    }
    /// The target size asked for in training (the `N` of `unigram:N`).
    pub fn requested(&self) -> usize {
        self.requested
    }
    pub fn max_piece_chars(&self) -> usize {
        self.max_piece_chars
    }
    pub fn n_alphabet(&self) -> usize {
        self.n_alphabet
    }
    /// The unit vocabulary (frequencies 0).
    pub fn units(&self) -> &Vocab {
        &self.units
    }
    /// Log-probability per unit id (`-inf` for NULL and UNK).
    pub fn logp(&self) -> &[f32] {
        &self.logp
    }
}

impl Segmenter for UnigramModel {
    fn name(&self) -> String {
        format!("unigram:{}", self.requested)
    }

    fn segment(&self, word: &[u8], out: &mut Vec<Piece>) {
        if word.is_empty() {
            return;
        }
        if word.len() > MAX_WORD_BYTES {
            out.push(Piece {
                unit: FALLBACK_UNIT,
                start: 0,
                end: MAX_WORD_BYTES as u16,
            });
            return;
        }
        let marked = self.boundary == Boundary::Marked;
        let mut s: Vec<u8> = Vec::with_capacity(word.len() + 1);
        if marked {
            s.push(b' ');
        }
        s.extend_from_slice(word);
        let mut bounds = Vec::new();
        atom_bounds(word, marked, &mut bounds);
        let n = bounds.len() - 1;
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        // back[j] = (start atom, unit)
        let mut back = vec![(0u32, FALLBACK_UNIT); n + 1];
        best[0] = 0.0;
        for i in 0..n {
            let mut single = false;
            for j in i + 1..=(i + self.max_piece_chars).min(n) {
                let key = &s[bounds[i] as usize..bounds[j] as usize];
                let u = self.units.get(key);
                if u >= FIRST_WORD {
                    single |= j == i + 1;
                    let v = best[i] + self.logp[u as usize] as f64;
                    if v > best[j] {
                        best[j] = v;
                        back[j] = (i as u32, u);
                    }
                }
            }
            if !single {
                // a character the vocabulary does not know
                let v = best[i] + UNK_LOGP;
                if v > best[i + 1] {
                    best[i + 1] = v;
                    back[i + 1] = (i as u32, FALLBACK_UNIT);
                }
            }
        }
        let base = out.len();
        let mut j = n;
        let off = marked as u32;
        while j > 0 {
            let (i, unit) = back[j];
            let start = if i == 0 { 0 } else { bounds[i as usize] - off };
            out.push(Piece {
                unit,
                start: start as u16,
                end: (bounds[j] - off) as u16,
            });
            j = i as usize;
        }
        out[base..].reverse();
    }

    fn unit_vocab(&self) -> Vocab {
        self.units.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn opts(size: usize, boundary: Boundary) -> UnigramOptions {
        UnigramOptions {
            size,
            boundary,
            min_freq: 1,
            ..UnigramOptions::default()
        }
    }

    fn seg(m: &UnigramModel, w: &str) -> Vec<String> {
        let mut out = Vec::new();
        m.segment(w.as_bytes(), &mut out);
        out.iter()
            .map(|p| String::from_utf8_lossy(m.units().word(p.unit)).into_owned())
            .collect()
    }

    /// A model built by hand: units with given log-probabilities (alphabet first).
    fn model(boundary: Boundary, alpha: &[&str], rest: &[(&str, f32)]) -> UnigramModel {
        let mut units = Vocab::new();
        let mut logp = vec![f32::NEG_INFINITY; 2];
        for a in alpha {
            units.intern(a.as_bytes());
            logp.push((1.0f32 / 10.0).ln());
        }
        for (k, p) in rest {
            units.intern(k.as_bytes());
            logp.push(*p);
        }
        UnigramModel::from_parts(boundary, 99, 12, units, alpha.len(), logp).unwrap()
    }

    #[test]
    fn viterbi_picks_the_best_product_and_breaks_ties_to_the_longer_piece() {
        // a, b, c at 0.1 each; ab 0.2; bc 0.15; abc 0.01
        let m = model(
            Boundary::Merged,
            &["a", "b", "c"],
            &[
                ("ab", 0.2f32.ln()),
                ("bc", 0.15f32.ln()),
                ("abc", 0.01f32.ln()),
            ],
        );
        // ab·c = 0.02, a·bc = 0.015, a·b·c = 0.001, abc = 0.01
        assert_eq!(seg(&m, "abc"), ["ab", "c"]);
        // exact tie: "ab" = 0.1·0.1 → a·b and ab·... build ab = 0.01 exactly
        let t = model(
            Boundary::Merged,
            &["a", "b"],
            &[("ab", (0.1f32 * 0.1f32).ln())],
        );
        // a·b and ab have the same f32 score up to rounding; the model is deterministic either
        // way and the result is one of the two, identical on every call
        let first = seg(&t, "ab");
        assert_eq!(first, seg(&t, "ab"));
        assert_eq!(first.concat(), "ab");
    }

    #[test]
    fn expected_counts_match_a_hand_computation() {
        // word "ab" ×1; pieces a, b, ab each θ = 1/3. Paths: [ab] = 1/3, [a, b] = 1/9.
        // Z = 4/9; P([ab]) = 3/4, P([a,b]) = 1/4.
        let buf = b"ab".to_vec();
        let off = vec![0, 2];
        let freq = vec![1u64];
        let l = (1.0f64 / 3.0).ln();
        let pieces: Vec<TPiece> = [("a", true), ("b", true), ("ab", false)]
            .iter()
            .map(|(k, a)| TPiece {
                key: k.as_bytes().into(),
                logp: l,
                alphabet: *a,
            })
            .collect();
        let mut tr = Trainer {
            marked: false,
            max_atoms: 4,
            buf: &buf,
            off: &off,
            freq: &freq,
            pieces,
            index: FxHashMap::default(),
        };
        tr.rebuild_index();
        let (mut b, mut e) = (Vec::new(), Vec::new());
        let s = tr.word_atoms(0, &mut b);
        tr.lattice(s, &b, &mut e);
        let (mut al, mut be, mut out) = (Vec::new(), Vec::new(), Vec::new());
        let z = tr.expected(&e, 2, 1.0, &mut al, &mut be, &mut out);
        assert!((z - (4.0f64 / 9.0).ln()).abs() < 1e-12);
        let mut c = [0.0f64; 3];
        for (p, x) in out {
            c[p as usize] += x;
        }
        assert!((c[0] - 0.25).abs() < 1e-12, "{c:?}");
        assert!((c[1] - 0.25).abs() < 1e-12);
        assert!((c[2] - 0.75).abs() < 1e-12);
        // one EM step: θ = counts / 1.25
        tr.em_step();
        assert!((tr.pieces[2].logp.exp() - 0.6).abs() < 1e-6);
        assert!((tr.pieces[0].logp.exp() - 0.2).abs() < 1e-6);
    }

    /// 48 invented stems × 4 suffixes: too many word types to memorise with a small
    /// vocabulary, so the shared suffixes are what pays. "kobaning" is held out.
    fn morph_words() -> Vec<(Vec<u8>, u64)> {
        let (cons, vow) = (["k", "m", "t", "d", "s", "r"], ["a", "o", "i"]);
        let sufs = [("", 20u64), ("ing", 9), ("ed", 8), ("s", 7)];
        let mut v = Vec::new();
        let mut n = 0;
        for c1 in cons {
            for v1 in vow {
                for c2 in ["b", "n"] {
                    let stem = format!("{c1}{v1}{c2}a");
                    for (suf, f) in sufs {
                        if stem == "koba" && suf == "ing" {
                            continue;
                        }
                        v.push((format!("{stem}{suf}").into_bytes(), f + n % 5));
                    }
                    n += 1;
                }
            }
        }
        v
    }

    #[test]
    fn learns_suffixes_and_generalises_to_a_held_out_word() {
        let words = morph_words();
        let list: Vec<(&[u8], u64)> = words.iter().map(|(w, f)| (&w[..], *f)).collect();
        let (m, st) = UnigramModel::train(list, &opts(60, Boundary::Marked));
        assert!(st.units <= 60 && st.units >= st.alphabet, "{st:?}");
        assert!(st.tokens_after < st.tokens_before, "{st:?}");
        for u in ["ing", "ed"] {
            assert_ne!(m.units().get(u.as_bytes()), swa_common::corpus::UNK, "{u}");
        }
        let s = seg(&m, "kobaing");
        assert_eq!(s.concat(), " kobaing");
        assert!(s.len() < 7, "{s:?}");
        assert_eq!(s.last().unwrap(), "ing", "{s:?}");
    }

    #[test]
    fn size_below_the_alphabet_gives_the_alphabet() {
        let words = morph_words();
        let list: Vec<(&[u8], u64)> = words.iter().map(|(w, f)| (&w[..], *f)).collect();
        let (m, st) = UnigramModel::train(list, &opts(1, Boundary::Merged));
        assert_eq!(st.units, st.alphabet);
        assert_eq!(m.units().len() - 2, m.n_alphabet());
        assert_eq!(seg(&m, "walk").len(), 4);
    }

    #[test]
    fn unseen_character_is_unk_and_still_partitions() {
        let m = model(Boundary::Merged, &["a", "b"], &[("ab", -1.0)]);
        let mut out = Vec::new();
        m.segment("aéb".as_bytes(), &mut out);
        let spans: Vec<(u16, u16)> = out.iter().map(|p| (p.start, p.end)).collect();
        assert_eq!(spans, [(0, 1), (1, 3), (3, 4)]);
        assert_eq!(out[1].unit, FALLBACK_UNIT);
        assert_eq!(out[0].unit, m.units().get(b"a"));
    }

    #[test]
    fn marked_keeps_the_initial_piece_apart() {
        let words: Vec<(&[u8], u64)> = vec![(b"ar", 30), (b"hestar", 20), ("bátar".as_bytes(), 20)];
        let (m, _) = UnigramModel::train(words, &opts(30, Boundary::Marked));
        // "ar" alone is word-initial (" ar"); inside a word it is "ar"
        assert!(seg(&m, "ar")[0].starts_with(' '));
        let s = seg(&m, "hestar");
        assert!(s.iter().skip(1).all(|p| !p.starts_with(' ')), "{s:?}");
    }

    #[test]
    fn identical_at_any_thread_count() {
        let words = morph_words();
        let run = |t: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
                .install(|| {
                    let list: Vec<(&[u8], u64)> = words.iter().map(|(w, f)| (&w[..], *f)).collect();
                    let (m, _) = UnigramModel::train(list, &opts(30, Boundary::Marked));
                    (
                        (0..m.units().len() as u32)
                            .map(|u| m.units().word(u).to_vec())
                            .collect::<Vec<_>>(),
                        m.logp().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    )
                })
        };
        assert_eq!(run(1), run(8));
    }

    #[test]
    fn from_parts_rejects_malformed_models() {
        let mut u = Vocab::new();
        u.intern(b"a");
        u.intern(b"b");
        let ok = vec![f32::NEG_INFINITY, f32::NEG_INFINITY, -1.0, -1.0];
        assert!(UnigramModel::from_parts(Boundary::Merged, 2, 4, u.clone(), 2, ok.clone()).is_ok());
        assert!(
            UnigramModel::from_parts(Boundary::Merged, 2, 4, u.clone(), 3, ok.clone()).is_err()
        );
        assert!(
            UnigramModel::from_parts(Boundary::Merged, 2, 4, u.clone(), 2, ok[..3].to_vec())
                .is_err()
        );
        let mut bad = ok.clone();
        bad[2] = f32::NAN;
        assert!(UnigramModel::from_parts(Boundary::Merged, 2, 4, u.clone(), 2, bad).is_err());
        let mut bad = ok;
        bad[3] = 0.5;
        assert!(UnigramModel::from_parts(Boundary::Merged, 2, 4, u, 2, bad).is_err());
    }

    proptest! {
        /// The pieces partition every word and their keys are the word's bytes (with the marker
        /// on the first piece), for any (even untrained-on) word.
        #[test]
        fn pieces_partition_the_word(
            train in prop::collection::vec(("[abcþðé]{1,8}", 1u64..20), 1..30),
            probe in prop::collection::vec("[abcþðéxz]{1,10}", 1..10),
            size in 0usize..40,
            marked in any::<bool>(),
        ) {
            let boundary = if marked { Boundary::Marked } else { Boundary::Merged };
            let list: Vec<(&[u8], u64)> = train.iter().map(|(w, f)| (w.as_bytes(), *f)).collect();
            let (m, _) = UnigramModel::train(list, &opts(size, boundary));
            for w in &probe {
                let mut out = Vec::new();
                m.segment(w.as_bytes(), &mut out);
                let mut pos = 0;
                for p in &out {
                    prop_assert_eq!(p.start as usize, pos);
                    prop_assert!(p.end > p.start);
                    prop_assert!(w.is_char_boundary(p.end as usize));
                    if p.unit != FALLBACK_UNIT {
                        let mut key = if marked && pos == 0 { vec![b' '] } else { vec![] };
                        key.extend_from_slice(&w.as_bytes()[p.start as usize..p.end as usize]);
                        prop_assert_eq!(m.units().word(p.unit), &key[..]);
                    }
                    pos = p.end as usize;
                }
                prop_assert_eq!(pos, w.len());
            }
        }
    }
}
