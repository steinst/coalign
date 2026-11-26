//! Morfessor Baseline (Creutz and Lagus 2002, 2005), experimental.
//!
//! **Model and cost.** A lexicon of morphs (constructions) and, for every training word, a
//! binary tree whose leaves are morphs. The cost is Morfessor 2.0's (Virpioja et al. 2013):
//! - *corpus*: `α · (N ln N − B ln B − Σ_m c_m ln c_m) + ln C(T−1, μ−1)`, with `c_m` the morph
//!   token counts, `T = Σ c_m`, `B` the number of word tokens (one boundary each),
//!   `N = T + B`, `μ` the number of morph types, and `α` the corpus weight;
//! - *lexicon*: the morph strings coded with a character distribution, `n ln n − μ ln μ −
//!   Σ_a c_a ln c_a − ln μ!  + ln C(A−1, k−1)`, with `c_a` the character counts over all morph
//!   types, `A = Σ c_a`, `n = A + μ` (one end mark per morph), `k` the number of distinct
//!   characters plus one.
//!
//! **Training** ("recursive" batch training): every word starts as one morph; in each epoch
//! the words are visited in a pseudo-random order (a fixed seed) and each is re-split
//! recursively: its counts are removed, the cost of every binary split (at character
//! boundaries) and of no split is computed, the best is kept (ties to the later split, as
//! `≤` in Morfessor's loop), and both halves are optimised the same way. Shared substrings are
//! shared tree nodes, so re-splitting one changes it everywhere. Training stops when an epoch
//! lowers the cost by less than `finish_threshold` per word, or after `max_epochs`. Words are
//! word *types*; their counts are dampened (`ones` by default, Creutz and Lagus's type-based
//! training), and only types with frequency `≥ min_freq` are trained on.
//!
//! **Applying.** A training word gets its trained analysis. Any other word is segmented by
//! Viterbi over the morph lexicon with costs `−ln(c_m / T)` (Morfessor 2.0's
//! `viterbi_segment`); a character that is no morph may be used alone at a high cost, and a
//! character never seen in training becomes UNK. Under [`Boundary::Marked`] a word's first
//! piece is the word-initial unit (leading space), as for BPE.
//!
//! **Determinism.** Training is sequential with a fixed shuffle (SplitMix64); every result is
//! identical at any thread count. The model is not stored in model files (experimental).

use rustc_hash::FxHashMap;
use swa_common::corpus::Vocab;

use super::{for_each_char, Boundary, Piece, Segmenter, FALLBACK_UNIT, MAX_WORD_BYTES};

/// How word-type counts are dampened before training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dampening {
    /// The corpus frequency.
    None,
    /// `round(log2(f + 1))`, at least 1.
    Log,
    /// 1 per type.
    #[default]
    Ones,
}

/// Training options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorfessorOptions {
    /// Corpus weight `α`: a larger weight favours fewer morph tokens per word (less
    /// splitting), a smaller one a smaller lexicon (more splitting).
    pub alpha: f64,
    pub boundary: Boundary,
    /// Train on word types with at least this frequency.
    pub min_freq: u64,
    pub dampening: Dampening,
    pub max_epochs: usize,
    /// Stop when an epoch lowers the cost by less than this per training word.
    pub finish_threshold: f64,
    pub seed: u64,
}

impl Default for MorfessorOptions {
    fn default() -> Self {
        MorfessorOptions {
            alpha: 1.0,
            boundary: Boundary::Marked,
            min_freq: 1,
            dampening: Dampening::Ones,
            max_epochs: 10,
            finish_threshold: 0.005,
            seed: 0,
        }
    }
}

/// What training did.
#[derive(Clone, Copy, Debug, Default)]
pub struct MorfessorTrainStats {
    pub words: usize,
    pub epochs: usize,
    pub morphs: usize,
    pub initial_cost: f64,
    pub cost: f64,
    pub seconds: f64,
}

/// `ln n!`: exact sums up to 1024, Stirling's series beyond (error below 1e-10).
fn ln_fact(n: u64) -> f64 {
    thread_local! {
        static T: Vec<f64> = {
            let mut t = vec![0.0f64; 1025];
            for k in 1..=1024usize {
                t[k] = t[k - 1] + (k as f64).ln();
            }
            t
        };
    }
    if n <= 1024 {
        return T.with(|t| t[n as usize]);
    }
    let x = n as f64;
    x * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI * x).ln() + 1.0 / (12.0 * x)
        - 1.0 / (360.0 * x * x * x)
}

/// `ln C(t−1, k−1)` (the frequency-distribution code), 0 for `k < 2`.
fn fd_cost(tokens: u64, types: u64) -> f64 {
    if types < 2 || tokens < types {
        return 0.0;
    }
    ln_fact(tokens - 1) - ln_fact(types - 1) - ln_fact(tokens - types)
}

fn xlnx(c: u64) -> f64 {
    if c == 0 {
        0.0
    } else {
        let x = c as f64;
        x * x.ln()
    }
}

/// A character as a key (its UTF-8 bytes, or one invalid byte, packed little-endian).
fn atom_key(b: &[u8]) -> u32 {
    b.iter()
        .enumerate()
        .fold(0u32, |k, (i, &x)| k | (x as u32) << (8 * i))
}

/// Byte offsets where characters start (0 included).
fn char_starts(s: &[u8], out: &mut Vec<usize>) {
    out.clear();
    for_each_char(s, |a, _| out.push(a));
}

#[derive(Clone, Copy, Debug)]
struct Node {
    rcount: u64,
    count: u64,
    /// Byte split position (0: a leaf, i.e. a morph).
    split: u32,
}

struct Trainer {
    alpha: f64,
    nodes: FxHashMap<Box<[u8]>, Node>,
    // corpus coding
    tokens: u64,
    boundaries: u64,
    logsum: f64,
    // lexicon coding
    types: u64,
    atoms: FxHashMap<u32, u64>,
    atom_tokens: u64,
    atom_logsum: f64,
    starts: Vec<usize>,
}

impl Trainer {
    fn cost(&self) -> f64 {
        let corpus = if self.boundaries == 0 {
            0.0
        } else {
            let n = self.tokens + self.boundaries;
            self.alpha * (xlnx(n) - xlnx(self.boundaries) - self.logsum)
                + fd_cost(self.tokens, self.types)
        };
        let lexicon = if self.types == 0 {
            0.0
        } else {
            let n = self.atom_tokens + self.types;
            xlnx(n) - xlnx(self.types) - self.atom_logsum - ln_fact(self.types)
                + fd_cost(self.atom_tokens, self.atoms.len() as u64 + 1)
        };
        corpus + lexicon
    }

    fn lex_change(&mut self, c: &[u8], add: bool) {
        if add {
            self.types += 1;
        } else {
            self.types -= 1;
        }
        let mut keys = Vec::new();
        for_each_char(c, |a, b| keys.push(atom_key(&c[a..b])));
        for k in keys {
            let e = self.atoms.entry(k).or_insert(0);
            let old = *e;
            let new = if add { old + 1 } else { old - 1 };
            *e = new;
            self.atom_logsum += xlnx(new) - xlnx(old);
            if add {
                self.atom_tokens += 1;
            } else {
                self.atom_tokens -= 1;
            }
            if new == 0 {
                self.atoms.remove(&k);
            }
        }
    }

    /// Add `d` to the count of construction `c` (and of its subtree, for a split node).
    fn modify(&mut self, c: &[u8], d: i64) {
        let (old, split) = match self.nodes.get_mut(c) {
            Some(n) => {
                let old = n.count;
                n.count = (old as i64 + d) as u64;
                (old, n.split)
            }
            None => {
                debug_assert!(d > 0);
                self.nodes.insert(
                    c.into(),
                    Node {
                        rcount: 0,
                        count: d as u64,
                        split: 0,
                    },
                );
                (0, 0)
            }
        };
        let new = (old as i64 + d) as u64;
        if new == 0 {
            self.nodes.remove(c);
        }
        if split != 0 {
            let s = split as usize;
            self.modify(&c[..s], d);
            self.modify(&c[s..], d);
        } else {
            if old == 0 && new > 0 {
                self.lex_change(c, true);
            } else if old > 0 && new == 0 {
                self.lex_change(c, false);
            }
            self.logsum += xlnx(new) - xlnx(old);
            self.tokens = (self.tokens as i64 + new as i64 - old as i64) as u64;
        }
    }

    fn recursive_split(&mut self, c: &[u8]) {
        let mut starts = std::mem::take(&mut self.starts);
        char_starts(c, &mut starts);
        if starts.len() <= 1 {
            self.starts = starts;
            return;
        }
        let Some(&node) = self.nodes.get(c) else {
            self.starts = starts;
            return;
        };
        let (rcount, count) = (node.rcount, node.count as i64);
        self.modify(c, -count);
        self.modify(c, count);
        let mut best = self.cost();
        self.modify(c, -count);
        let mut split = 0usize;
        for &k in &starts[1..] {
            self.modify(&c[..k], count);
            self.modify(&c[k..], count);
            let cost = self.cost();
            self.modify(&c[..k], -count);
            self.modify(&c[k..], -count);
            if cost <= best {
                best = cost;
                split = k;
            }
        }
        self.starts = starts;
        if split != 0 {
            self.nodes.insert(
                c.into(),
                Node {
                    rcount,
                    count: count as u64,
                    split: split as u32,
                },
            );
            self.modify(&c[..split], count);
            self.modify(&c[split..], count);
            let (p, s) = (c[..split].to_vec(), c[split..].to_vec());
            self.recursive_split(&p);
            if s != p {
                self.recursive_split(&s);
            }
        } else {
            self.nodes.insert(
                c.into(),
                Node {
                    rcount,
                    count: 0,
                    split: 0,
                },
            );
            self.modify(c, count);
        }
    }

    fn leaves(&self, c: &[u8], out: &mut Vec<u16>, base: usize) {
        match self.nodes.get(c) {
            Some(n) if n.split != 0 => {
                let s = n.split as usize;
                self.leaves(&c[..s], out, base);
                self.leaves(&c[s..], out, base + s);
            }
            _ => out.push((base + c.len()) as u16),
        }
    }
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A trained Morfessor Baseline segmenter.
#[derive(Clone, Debug)]
pub struct MorfessorModel {
    alpha: f64,
    boundary: Boundary,
    units: Vocab,
    /// Trained words → end offsets of their morphs.
    analyses: FxHashMap<Box<[u8]>, Vec<u16>>,
    /// Morph → `−ln(c_m / T)`.
    cost: FxHashMap<Box<[u8]>, f64>,
    /// Cost of a character used alone when it is not a morph.
    unknown_cost: f64,
    longest: usize,
}

impl MorfessorModel {
    /// Train on the word types of `vocab` (frequencies from the vocabulary).
    pub fn train_vocab(
        vocab: &Vocab,
        o: &MorfessorOptions,
    ) -> (MorfessorModel, MorfessorTrainStats) {
        let t0 = std::time::Instant::now();
        let mut words: Vec<(&[u8], u64)> = vocab
            .ids()
            .filter(|&w| vocab.freq(w) >= o.min_freq.max(1) && !vocab.word(w).is_empty())
            .filter(|&w| vocab.word(w).len() <= MAX_WORD_BYTES)
            .map(|w| {
                let f = vocab.freq(w);
                let c = match o.dampening {
                    Dampening::None => f,
                    Dampening::Log => ((f as f64 + 1.0).log2().round() as u64).max(1),
                    Dampening::Ones => 1,
                };
                (vocab.word(w), c)
            })
            .collect();
        words.sort_unstable();
        let mut t = Trainer {
            alpha: o.alpha,
            nodes: FxHashMap::default(),
            tokens: 0,
            boundaries: 0,
            logsum: 0.0,
            types: 0,
            atoms: FxHashMap::default(),
            atom_tokens: 0,
            atom_logsum: 0.0,
            starts: Vec::new(),
        };
        for &(w, c) in &words {
            t.boundaries += c;
            match t.nodes.get_mut(w) {
                Some(n) => n.rcount += c,
                None => {
                    t.nodes.insert(
                        w.into(),
                        Node {
                            rcount: c,
                            count: 0,
                            split: 0,
                        },
                    );
                }
            }
            t.modify(w, c as i64);
        }
        let mut st = MorfessorTrainStats {
            words: words.len(),
            initial_cost: t.cost(),
            ..MorfessorTrainStats::default()
        };
        let mut order: Vec<usize> = (0..words.len()).collect();
        let mut old = st.initial_cost;
        let mut rng = o.seed;
        for _ in 0..o.max_epochs {
            for k in (1..order.len()).rev() {
                let r = (splitmix(&mut rng) % (k as u64 + 1)) as usize;
                order.swap(k, r);
            }
            for &k in &order {
                t.recursive_split(words[k].0);
            }
            st.epochs += 1;
            let new = t.cost();
            let done = old - new < o.finish_threshold * words.len().max(1) as f64;
            old = new;
            if done {
                break;
            }
        }
        st.cost = old;
        // Trained analyses, morph costs.
        let mut analyses = FxHashMap::default();
        for &(w, _) in &words {
            let mut ends = Vec::new();
            t.leaves(w, &mut ends, 0);
            analyses.insert(Box::<[u8]>::from(w), ends);
        }
        let total = t.tokens.max(1) as f64;
        let mut morphs: Vec<(&[u8], u64)> = t
            .nodes
            .iter()
            .filter(|(_, n)| n.split == 0 && n.count > 0)
            .map(|(k, n)| (&k[..], n.count))
            .collect();
        morphs.sort_unstable();
        st.morphs = morphs.len();
        let cost: FxHashMap<Box<[u8]>, f64> = morphs
            .iter()
            .map(|&(m, c)| (Box::<[u8]>::from(m), total.ln() - (c as f64).ln()))
            .collect();
        let longest = morphs
            .iter()
            .map(|(m, _)| {
                let mut n = 0;
                for_each_char(m, |_, _| n += 1);
                n
            })
            .max()
            .unwrap_or(1);
        // Units: every morph and every character, word-initial and inner under Marked.
        let marked = o.boundary == Boundary::Marked;
        let mut keys: Vec<Vec<u8>> = Vec::new();
        let mut push = |s: &[u8]| {
            keys.push(s.to_vec());
            if marked {
                let mut k = vec![b' '];
                k.extend_from_slice(s);
                keys.push(k);
            }
        };
        for &(m, _) in &morphs {
            push(m);
        }
        for &(w, _) in &words {
            for_each_char(w, |a, b| push(&w[a..b]));
        }
        keys.sort_unstable();
        keys.dedup();
        let n = keys.len();
        let units = Vocab::from_words(keys, vec![0; n]).expect("distinct unit keys");
        st.seconds = t0.elapsed().as_secs_f64();
        (
            MorfessorModel {
                alpha: o.alpha,
                boundary: o.boundary,
                units,
                analyses,
                cost,
                unknown_cost: 3.0 * total.ln() + 10.0,
                longest,
            },
            st,
        )
    }

    /// Number of morphs in the lexicon (without the alphabet-only units).
    pub fn n_morphs(&self) -> usize {
        self.cost.len()
    }

    /// End offsets of the morphs of `word` (trained analysis, else Viterbi).
    pub fn split_ends(&self, word: &[u8]) -> Vec<u16> {
        if let Some(a) = self.analyses.get(word) {
            return a.clone();
        }
        let mut starts = Vec::new();
        char_starts(word, &mut starts);
        let n = starts.len();
        starts.push(word.len());
        let mut best = vec![f64::INFINITY; n + 1];
        let mut back = vec![0usize; n + 1];
        best[0] = 0.0;
        for e in 1..=n {
            let lo = e.saturating_sub(self.longest);
            for s in lo..e {
                if !best[s].is_finite() {
                    continue;
                }
                let piece = &word[starts[s]..starts[e]];
                let c = match self.cost.get(piece) {
                    Some(&c) => c,
                    None if e - s == 1 => self.unknown_cost,
                    None => continue,
                };
                let v = best[s] + c;
                if v < best[e] {
                    best[e] = v;
                    back[e] = s;
                }
            }
        }
        let mut ends = Vec::new();
        let mut e = n;
        while e > 0 {
            ends.push(starts[e] as u16);
            e = back[e];
        }
        ends.reverse();
        ends
    }
}

impl Segmenter for MorfessorModel {
    fn name(&self) -> String {
        format!("morfessor:{}", self.alpha)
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
        let mut key = Vec::with_capacity(word.len() + 1);
        let mut start = 0usize;
        for e in self.split_ends(word) {
            let e = e as usize;
            key.clear();
            if marked && start == 0 {
                key.push(b' ');
            }
            key.extend_from_slice(&word[start..e]);
            out.push(Piece {
                unit: self.units.get(&key),
                start: start as u16,
                end: e as u16,
            });
            start = e;
        }
    }

    fn unit_vocab(&self) -> Vocab {
        self.units.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use swa_common::corpus::FIRST_WORD;

    fn vocab(words: &[(&str, u64)]) -> Vocab {
        let w: Vec<Vec<u8>> = words.iter().map(|x| x.0.as_bytes().to_vec()).collect();
        Vocab::from_words(w, words.iter().map(|x| x.1).collect()).unwrap()
    }

    fn pieces(m: &MorfessorModel, w: &str) -> Vec<String> {
        let mut out = Vec::new();
        m.segment(w.as_bytes(), &mut out);
        out.iter()
            .map(|p| {
                String::from_utf8(w.as_bytes()[p.start as usize..p.end as usize].to_vec()).unwrap()
            })
            .collect()
    }

    #[test]
    fn stirling_matches_the_exact_sum() {
        let exact: f64 = (1..=2000u64).map(|k| (k as f64).ln()).sum();
        assert!((ln_fact(2000) - exact).abs() < 1e-8);
        assert_eq!(ln_fact(0), 0.0);
    }

    fn data() -> Vocab {
        let mut w = Vec::new();
        for stem in ["hest", "hund", "kött", "bíl", "fisk", "orm", "lamb", "kálf"] {
            for suf in ["", "ur", "ar", "inn", "inum", "ana", "um"] {
                w.push((format!("{stem}{suf}"), 1));
            }
        }
        let refs: Vec<(&str, u64)> = w.iter().map(|(a, b)| (a.as_str(), *b)).collect();
        vocab(&refs)
    }

    #[test]
    fn learns_stems_and_suffixes_and_partitions_words() {
        let v = data();
        let (m, st) = MorfessorModel::train_vocab(&v, &MorfessorOptions::default());
        assert!(st.cost < st.initial_cost);
        assert!(st.morphs < st.words);
        // the shared suffixes are split off
        assert_eq!(
            pieces(&m, "hestinum").first().map(String::as_str),
            Some("hest")
        );
        assert_eq!(pieces(&m, "hundar").concat(), "hundar");
        // a new word by Viterbi over the lexicon
        assert_eq!(pieces(&m, "hestana").concat(), "hestana");
        assert!(pieces(&m, "ormana").len() >= 2);
        // every word's pieces partition it and have known units (or UNK for unseen chars)
        for w in v.ids() {
            let mut out = Vec::new();
            m.segment(v.word(w), &mut out);
            assert_eq!(out[0].start, 0);
            assert_eq!(out.last().unwrap().end as usize, v.word(w).len());
            assert!(out.windows(2).all(|p| p[0].end == p[1].start));
            assert!(out.iter().all(|p| p.unit >= FIRST_WORD));
        }
    }

    #[test]
    fn training_is_deterministic() {
        let v = data();
        let (a, sa) = MorfessorModel::train_vocab(&v, &MorfessorOptions::default());
        let (b, sb) = MorfessorModel::train_vocab(&v, &MorfessorOptions::default());
        assert_eq!(sa.cost.to_bits(), sb.cost.to_bits());
        for w in v.ids() {
            assert_eq!(a.split_ends(v.word(w)), b.split_ends(v.word(w)));
        }
    }

    #[test]
    fn a_large_corpus_weight_splits_less() {
        let v = data();
        let n = |alpha: f64| {
            let (m, _) = MorfessorModel::train_vocab(
                &v,
                &MorfessorOptions {
                    alpha,
                    ..MorfessorOptions::default()
                },
            );
            v.ids()
                .map(|w| m.split_ends(v.word(w)).len())
                .sum::<usize>()
        };
        assert!(n(50.0) <= n(0.5));
    }
}
