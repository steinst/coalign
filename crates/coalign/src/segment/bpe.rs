//! Byte-pair encoding over UTF-8 characters, trained per side on a word-frequency list
//!
//!
//! **Symbols.** A word starts as its characters ([`super::for_each_char`]): valid UTF-8
//! sequences are never split, and bytes outside a valid sequence are single symbols. With
//! [`Boundary::Marked`] the first symbol of a word is a word-initial symbol, a different symbol
//! from the same character inside a word; its key in the unit vocabulary has a leading ASCII
//! space. The alphabet holds every character seen in training, in both variants, so a character
//! seen in training is never UNK; characters never seen become UNK pieces when applying.
//!
//! **Training.** The frequency of an adjacent symbol pair is `Σ_w f(w) · (number of positions
//! i with (s_i, s_{i+1}) = pair)` over the word list (overlapping positions count: `a a a`
//! holds the pair `(a, a)` twice). Each step merges the most frequent pair everywhere, left to
//! right without overlaps (`a a a` → `aa a`). **Ties** in frequency go to the pair whose
//! `(left key, right key)` is lexicographically smallest as byte strings (word-initial keys
//! start with a space and so sort first). Training stops after `merges` merges, when no pair is
//! left, or when the best pair's frequency is below `min_freq` (default 2: a pair seen once
//! only memorises one word). Pair counts are kept incrementally: every pair has the list of
//! words that contain it, a merge recounts only the words that contained the merged pair, and a
//! max-heap with lazy deletion finds the next pair. The loop is sequential, so the merges cannot
//! depend on the thread count.
//!
//! **Applying.** A word is split into characters and then, repeatedly, the adjacent pair with
//! the lowest merge rank is merged everywhere left to right, until no adjacent pair is a merge.
//! On a training word this replays training exactly (tested).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::rc::Rc;
use std::time::Instant;

use rustc_hash::FxHashMap;
use swa_common::corpus::{is_space, Vocab, FIRST_WORD};

use super::{for_each_char, Boundary, Piece, Segmenter, FALLBACK_UNIT, MAX_WORD_BYTES};

/// Training options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpeOptions {
    /// Number of merges (the vocabulary-size parameter swept in the experiments).
    pub merges: usize,
    /// Stop when the most frequent pair is rarer than this.
    pub min_freq: u64,
    /// Word-initial and word-internal pieces apart (default) or together.
    pub boundary: Boundary,
}

impl Default for BpeOptions {
    fn default() -> Self {
        BpeOptions {
            merges: 8000,
            min_freq: 2,
            boundary: Boundary::Marked,
        }
    }
}

/// What training did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BpeTrainStats {
    /// Word types trained on (with a positive frequency and at most `MAX_WORD_BYTES` bytes).
    pub words: usize,
    /// Alphabet size (both variants of each character under `Marked`).
    pub alphabet: usize,
    /// Merges learnt (fewer than requested if training stopped early).
    pub merges: usize,
    /// Units in the vocabulary, without NULL and UNK (alphabet + distinct merge results).
    pub units: usize,
    /// Frequency of the last merge learnt.
    pub last_freq: u64,
    /// Weighted symbol count of the word list before and after training.
    pub tokens_before: u64,
    pub tokens_after: u64,
    /// Wall-clock seconds.
    pub seconds: f64,
}

/// A trained BPE segmenter: the unit vocabulary and the ranked merges.
#[derive(Clone, Debug)]
pub struct BpeModel {
    boundary: Boundary,
    min_freq: u64,
    requested: usize,
    /// Ids 2..2+n_alphabet are the alphabet (sorted by key); merge results follow.
    units: Vocab,
    n_alphabet: usize,
    /// `(left, right, result)` unit ids, in rank order.
    merges: Vec<[u32; 3]>,
    /// `(left << 32 | right)` → `(rank, result)`.
    index: FxHashMap<u64, (u32, u32)>,
    /// Packed character → `(word-initial unit, word-internal unit)`.
    chars: FxHashMap<u64, (u32, u32)>,
}

/// Errors building a BPE model from stored parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeError(pub String);

impl fmt::Display for BpeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid BPE model: {}", self.0)
    }
}

impl std::error::Error for BpeError {}

fn err<T>(m: impl Into<String>) -> Result<T, BpeError> {
    Err(BpeError(m.into()))
}

#[inline]
fn pair_key(a: u32, b: u32) -> u64 {
    (a as u64) << 32 | b as u64
}

/// A character (1–4 bytes) packed into a `u64`: length in the top byte, bytes below.
#[inline]
fn pack_char(c: &[u8]) -> u64 {
    debug_assert!((1..=4).contains(&c.len()));
    let mut k = (c.len() as u64) << 56;
    for &b in c {
        k = k << 8 | b as u64;
    }
    k
}

/// Is `key` one alphabet symbol (one character or one invalid byte, optionally with the
/// word-initial marker under `Marked`)?
fn is_alphabet_key(key: &[u8], boundary: Boundary) -> bool {
    let body = match (boundary, key.strip_prefix(b" ")) {
        (Boundary::Marked, Some(rest)) => rest,
        (Boundary::Merged, Some(_)) => return false,
        (_, None) => key,
    };
    let mut n = 0;
    for_each_char(body, |_, _| n += 1);
    n == 1 && !body.iter().any(|&b| is_space(b))
}

/// Max-heap entry: higher count first, then the lexicographically smallest key pair.
struct Cand {
    count: u64,
    a: u32,
    b: u32,
    ka: Rc<[u8]>,
    kb: Rc<[u8]>,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.count
            .cmp(&o.count)
            .then_with(|| (&o.ka, &o.kb).cmp(&(&self.ka, &self.kb)))
    }
}

/// Word list in flat form: each word's symbols live in `sym[start..start + len]` and shrink
/// in place as merges apply.
struct Words {
    sym: Vec<u32>,
    start: Vec<usize>,
    len: Vec<u32>,
    freq: Vec<u64>,
}

impl Words {
    fn get(&self, w: usize) -> &[u32] {
        &self.sym[self.start[w]..self.start[w] + self.len[w] as usize]
    }
}

impl BpeModel {
    /// Train on a word-frequency list. Words with frequency 0 or longer than `MAX_WORD_BYTES`
    /// are skipped (the alphabet still includes the characters of zero-frequency words).
    pub fn train<'a>(
        words: impl IntoIterator<Item = (&'a [u8], u64)>,
        opts: &BpeOptions,
    ) -> (BpeModel, BpeTrainStats) {
        let t0 = Instant::now();
        let words: Vec<(&[u8], u64)> = words
            .into_iter()
            .filter(|(w, _)| !w.is_empty() && w.len() <= MAX_WORD_BYTES)
            .collect();
        let marked = opts.boundary == Boundary::Marked;

        // Alphabet: every character, in both variants under Marked, sorted by key.
        let mut alpha: Vec<Box<[u8]>> = Vec::new();
        {
            let mut seen: FxHashMap<u64, ()> = FxHashMap::default();
            for (w, _) in &words {
                for_each_char(w, |a, b| {
                    if seen.insert(pack_char(&w[a..b]), ()).is_none() {
                        alpha.push(w[a..b].into());
                        if marked {
                            let mut k = vec![b' '];
                            k.extend_from_slice(&w[a..b]);
                            alpha.push(k.into());
                        }
                    }
                });
            }
        }
        alpha.sort_unstable();
        let mut model = BpeModel::empty(opts.boundary, opts.min_freq, opts.merges, alpha);

        // Initial symbols.
        let mut ws = Words {
            sym: Vec::new(),
            start: Vec::new(),
            len: Vec::new(),
            freq: Vec::new(),
        };
        for (w, f) in &words {
            if *f == 0 {
                continue;
            }
            let s = ws.sym.len();
            let mut first = true;
            for_each_char(w, |a, b| {
                let (init, cont) = model.chars[&pack_char(&w[a..b])];
                ws.sym.push(if first { init } else { cont });
                first = false;
            });
            ws.start.push(s);
            ws.len.push((ws.sym.len() - s) as u32);
            ws.freq.push(*f);
        }
        let n_words = ws.freq.len();
        let tokens =
            |ws: &Words| -> u64 { (0..n_words).map(|w| ws.freq[w] * ws.len[w] as u64).sum() };
        let tokens_before = tokens(&ws);

        // Keys for tie-breaking, indexed by unit id.
        let mut keys: Vec<Rc<[u8]>> = (0..model.units.len() as u32)
            .map(|u| Rc::from(model.units.word(u)))
            .collect();

        // Initial pair counts and the pair → words index.
        let mut counts: FxHashMap<u64, u64> = FxHashMap::default();
        let mut where_: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
        for w in 0..n_words {
            let s = ws.get(w);
            for p in s.windows(2) {
                let k = pair_key(p[0], p[1]);
                *counts.entry(k).or_insert(0) += ws.freq[w];
                let list = where_.entry(k).or_default();
                if list.last() != Some(&(w as u32)) {
                    list.push(w as u32);
                }
            }
        }
        let cand = |k: u64, count: u64, keys: &[Rc<[u8]>]| {
            let (a, b) = ((k >> 32) as u32, k as u32);
            Cand {
                count,
                a,
                b,
                ka: keys[a as usize].clone(),
                kb: keys[b as usize].clone(),
            }
        };
        let mut heap: BinaryHeap<Cand> = counts.iter().map(|(&k, &c)| cand(k, c, &keys)).collect();

        let mut last_freq = 0;
        let mut delta: FxHashMap<u64, i64> = FxHashMap::default();
        let mut old: Vec<u32> = Vec::new();
        while model.merges.len() < opts.merges {
            let Some(top) = heap.pop() else { break };
            let k = pair_key(top.a, top.b);
            if counts.get(&k).copied() != Some(top.count) {
                continue; // stale entry
            }
            if top.count < opts.min_freq.max(1) {
                break;
            }
            last_freq = top.count;
            let (a, b) = (top.a, top.b);
            let c = model.push_merge(a, b);
            if c as usize == keys.len() {
                keys.push(Rc::from(model.units.word(c)));
            }

            let mut affected = where_.remove(&k).unwrap_or_default();
            affected.sort_unstable();
            affected.dedup();
            delta.clear();
            for &w in &affected {
                let w = w as usize;
                let f = ws.freq[w] as i64;
                let (st, n) = (ws.start[w], ws.len[w] as usize);
                old.clear();
                old.extend_from_slice(&ws.sym[st..st + n]);
                // merge left to right, in place
                let (mut i, mut o) = (0, 0);
                while i < n {
                    if i + 1 < n && old[i] == a && old[i + 1] == b {
                        ws.sym[st + o] = c;
                        i += 2;
                    } else {
                        ws.sym[st + o] = old[i];
                        i += 1;
                    }
                    o += 1;
                }
                if o == n {
                    continue; // the index was stale for this word
                }
                ws.len[w] = o as u32;
                for p in old.windows(2) {
                    *delta.entry(pair_key(p[0], p[1])).or_insert(0) -= f;
                }
                let new = &ws.sym[st..st + o];
                for p in new.windows(2) {
                    let pk = pair_key(p[0], p[1]);
                    *delta.entry(pk).or_insert(0) += f;
                    if p[0] == c || p[1] == c {
                        let list = where_.entry(pk).or_default();
                        if list.last() != Some(&(w as u32)) {
                            list.push(w as u32);
                        }
                    }
                }
            }
            counts.remove(&k);
            // Apply in key order so that heap contents never depend on hash-map order.
            let mut changed: Vec<(u64, i64)> = delta
                .iter()
                .filter(|(&pk, &d)| d != 0 && pk != k)
                .map(|(&pk, &d)| (pk, d))
                .collect();
            changed.sort_unstable();
            for (pk, d) in changed {
                let e = counts.entry(pk).or_insert(0);
                let v = *e as i64 + d;
                debug_assert!(v >= 0, "negative pair count");
                if v <= 0 {
                    counts.remove(&pk);
                    where_.remove(&pk);
                } else {
                    *e = v as u64;
                    heap.push(cand(pk, v as u64, &keys));
                }
            }
        }

        let stats = BpeTrainStats {
            words: n_words,
            alphabet: model.n_alphabet,
            merges: model.merges.len(),
            units: model.units.len() - FIRST_WORD as usize,
            last_freq,
            tokens_before,
            tokens_after: tokens(&ws),
            seconds: t0.elapsed().as_secs_f64(),
        };
        (model, stats)
    }

    /// Train on the real words of a vocabulary, with its frequencies.
    pub fn train_vocab(vocab: &Vocab, opts: &BpeOptions) -> (BpeModel, BpeTrainStats) {
        Self::train(vocab.ids().map(|id| (vocab.word(id), vocab.freq(id))), opts)
    }

    fn empty(boundary: Boundary, min_freq: u64, requested: usize, alpha: Vec<Box<[u8]>>) -> Self {
        let n_alphabet = alpha.len();
        let mut units = Vocab::new();
        let mut chars: FxHashMap<u64, (u32, u32)> = FxHashMap::default();
        for k in &alpha {
            let id = units.intern(k);
            let (body, initial) = match k.strip_prefix(b" ") {
                Some(rest) if boundary == Boundary::Marked => (rest, true),
                _ => (&k[..], false),
            };
            let e = chars.entry(pack_char(body)).or_insert((id, id));
            if boundary == Boundary::Marked {
                if initial {
                    e.0 = id;
                } else {
                    e.1 = id;
                }
            }
        }
        BpeModel {
            boundary,
            min_freq,
            requested,
            units,
            n_alphabet,
            merges: Vec::new(),
            index: FxHashMap::default(),
            chars,
        }
    }

    /// Record merge `(a, b)`; returns the result's unit id (new or existing).
    fn push_merge(&mut self, a: u32, b: u32) -> u32 {
        let mut key = self.units.word(a).to_vec();
        key.extend_from_slice(self.units.word(b));
        let c = self.units.intern(&key);
        let rank = self.merges.len() as u32;
        self.merges.push([a, b, c]);
        self.index.insert(pair_key(a, b), (rank, c));
        c
    }

    /// Rebuild from stored parts: the alphabet keys (sorted, strictly ascending) and the merges
    /// as key pairs in rank order. Every structural property is checked.
    pub fn from_keys(
        boundary: Boundary,
        min_freq: u64,
        requested: usize,
        alphabet: Vec<Box<[u8]>>,
        merges: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<BpeModel, BpeError> {
        if alphabet.windows(2).any(|w| w[0] >= w[1]) {
            return err("alphabet is not strictly ascending");
        }
        if let Some(k) = alphabet.iter().find(|k| !is_alphabet_key(k, boundary)) {
            return err(format!("alphabet entry {k:?} is not one character"));
        }
        // Under Merged no two alphabet entries can share a character; under Marked each
        // character has at most one entry per variant (guaranteed by strict ordering of keys).
        let mut m = BpeModel::empty(boundary, min_freq, requested, alphabet);
        for (l, r) in merges {
            let a = m.units.get(l);
            let b = m.units.get(r);
            if a < FIRST_WORD || b < FIRST_WORD {
                return err("a merge uses a symbol that does not exist yet");
            }
            if boundary == Boundary::Marked && r.first() == Some(&b' ') {
                return err("a merge has a word-initial symbol on its right");
            }
            if m.index.contains_key(&pair_key(a, b)) {
                return err("a merge is repeated");
            }
            m.push_merge(a, b);
        }
        Ok(m)
    }

    /// Rebuild from a unit vocabulary (alphabet first, then merge results) and merges as id
    /// triples; checks that replaying the merges gives exactly this vocabulary and these ids.
    pub fn from_ids(
        boundary: Boundary,
        min_freq: u64,
        requested: usize,
        units: &Vocab,
        n_alphabet: usize,
        merges: &[[u32; 3]],
    ) -> Result<BpeModel, BpeError> {
        if FIRST_WORD as usize + n_alphabet > units.len() {
            return err("alphabet is larger than the unit vocabulary");
        }
        let alpha: Vec<Box<[u8]>> = (0..n_alphabet as u32)
            .map(|k| units.word(FIRST_WORD + k).into())
            .collect();
        let n = units.len() as u32;
        let mut pairs = Vec::with_capacity(merges.len());
        for &[a, b, _] in merges {
            if a < FIRST_WORD || b < FIRST_WORD || a >= n || b >= n {
                return err("a merge refers to a unit id out of range");
            }
            pairs.push((units.word(a).to_vec(), units.word(b).to_vec()));
        }
        let m = Self::from_keys(boundary, min_freq, requested, alpha, &pairs)?;
        if m.merges != merges || m.units.len() != units.len() {
            return err("merges do not reproduce the unit vocabulary");
        }
        if (0..n).any(|u| m.units.word(u) != units.word(u)) {
            return err("merges do not reproduce the unit vocabulary");
        }
        Ok(m)
    }

    pub fn boundary(&self) -> Boundary {
        self.boundary
    }
    pub fn min_freq(&self) -> u64 {
        self.min_freq
    }
    /// Merges asked for in training (the `N` of `bpe:N`).
    pub fn requested(&self) -> usize {
        self.requested
    }
    /// The merges learnt, `(left, right, result)` unit ids in rank order.
    pub fn merges(&self) -> &[[u32; 3]] {
        &self.merges
    }
    pub fn n_alphabet(&self) -> usize {
        self.n_alphabet
    }
    /// The unit vocabulary (frequencies 0).
    pub fn units(&self) -> &Vocab {
        &self.units
    }

    /// Write the merges in the text format read by [`BpeModel::read_codes`]:
    ///
    /// ```text
    /// #coalign-bpe 1
    /// #boundary marked
    /// #min_freq 2
    /// #requested 8000
    /// #alphabet K          then K lines, one alphabet key each
    /// #merges M            then M lines, LEFT<TAB>RIGHT
    /// ```
    ///
    /// Keys are raw bytes; a word-initial key starts with a space. Words contain no whitespace,
    /// so the space and the tab are unambiguous.
    pub fn write_codes(&self, mut w: impl std::io::Write) -> std::io::Result<()> {
        writeln!(w, "#coalign-bpe 1")?;
        writeln!(w, "#boundary {}", self.boundary)?;
        writeln!(w, "#min_freq {}", self.min_freq)?;
        writeln!(w, "#requested {}", self.requested)?;
        writeln!(w, "#alphabet {}", self.n_alphabet)?;
        for k in 0..self.n_alphabet as u32 {
            w.write_all(self.units.word(FIRST_WORD + k))?;
            w.write_all(b"\n")?;
        }
        writeln!(w, "#merges {}", self.merges.len())?;
        for &[a, b, _] in &self.merges {
            w.write_all(self.units.word(a))?;
            w.write_all(b"\t")?;
            w.write_all(self.units.word(b))?;
            w.write_all(b"\n")?;
        }
        Ok(())
    }

    /// Read the format written by [`BpeModel::write_codes`].
    pub fn read_codes(bytes: &[u8]) -> Result<BpeModel, BpeError> {
        let mut lines = bytes.split(|&b| b == b'\n');
        let mut header = |name: &str| -> Result<String, BpeError> {
            let l = lines.next().unwrap_or_default();
            let l = std::str::from_utf8(l).map_err(|_| BpeError("header is not UTF-8".into()))?;
            l.strip_prefix('#')
                .and_then(|l| l.strip_prefix(name))
                .and_then(|l| l.strip_prefix(' '))
                .map(str::to_string)
                .ok_or_else(|| BpeError(format!("expected the #{name} header line")))
        };
        if header("coalign-bpe")? != "1" {
            return err("unsupported codes version");
        }
        let boundary: Boundary = header("boundary")?.parse().map_err(BpeError)?;
        let num = |s: String| s.parse::<u64>().map_err(|_| BpeError("bad number".into()));
        let min_freq = num(header("min_freq")?)?;
        let requested = num(header("requested")?)? as usize;
        let k = num(header("alphabet")?)?;
        drop(header);
        let mut alpha = Vec::new();
        for _ in 0..k {
            let l = lines
                .next()
                .ok_or_else(|| BpeError("truncated alphabet".into()))?;
            alpha.push(l.into());
        }
        let m = {
            let l = lines.next().unwrap_or_default();
            std::str::from_utf8(l)
                .ok()
                .and_then(|l| l.strip_prefix("#merges "))
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or_else(|| BpeError("expected the #merges header line".into()))?
        };
        let mut merges = Vec::new();
        for _ in 0..m {
            let l = lines
                .next()
                .ok_or_else(|| BpeError("truncated merges".into()))?;
            let tab = l
                .iter()
                .position(|&b| b == b'\t')
                .ok_or_else(|| BpeError("a merge line has no tab".into()))?;
            merges.push((l[..tab].to_vec(), l[tab + 1..].to_vec()));
        }
        if lines.any(|l| !l.is_empty()) {
            return err("unexpected lines after the merges");
        }
        Self::from_keys(boundary, min_freq, requested, alpha, &merges)
    }
}

impl Segmenter for BpeModel {
    fn name(&self) -> String {
        format!("bpe:{}", self.requested)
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
        let base = out.len();
        let mut first = true;
        for_each_char(word, |a, b| {
            let unit = match self.chars.get(&pack_char(&word[a..b])) {
                Some(&(init, cont)) => {
                    if first {
                        init
                    } else {
                        cont
                    }
                }
                None => FALLBACK_UNIT,
            };
            first = false;
            out.push(Piece {
                unit,
                start: a as u16,
                end: b as u16,
            });
        });
        loop {
            let s = &out[base..];
            let mut best: Option<(u32, u32, u32)> = None; // (rank, a, b)
            for p in s.windows(2) {
                if let Some(&(rank, _)) = self.index.get(&pair_key(p[0].unit, p[1].unit)) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, p[0].unit, p[1].unit));
                    }
                }
            }
            let Some((rank, a, b)) = best else { break };
            let c = self.merges[rank as usize][2];
            let n = out.len() - base;
            let (mut i, mut o) = (0, 0);
            while i < n {
                let cur = out[base + i];
                if i + 1 < n && cur.unit == a && out[base + i + 1].unit == b {
                    out[base + o] = Piece {
                        unit: c,
                        start: cur.start,
                        end: out[base + i + 1].end,
                    };
                    i += 2;
                } else {
                    out[base + o] = cur;
                    i += 1;
                }
                o += 1;
            }
            out.truncate(base + o);
        }
    }

    fn unit_vocab(&self) -> Vocab {
        self.units.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn opts(merges: usize, boundary: Boundary) -> BpeOptions {
        BpeOptions {
            merges,
            min_freq: 1,
            boundary,
        }
    }

    fn keys(m: &BpeModel) -> Vec<(String, String)> {
        m.merges()
            .iter()
            .map(|&[a, b, _]| {
                (
                    String::from_utf8_lossy(m.units().word(a)).into_owned(),
                    String::from_utf8_lossy(m.units().word(b)).into_owned(),
                )
            })
            .collect()
    }

    fn seg(m: &BpeModel, w: &str) -> Vec<String> {
        let mut out = Vec::new();
        m.segment(w.as_bytes(), &mut out);
        out.iter()
            .map(|p| String::from_utf8_lossy(m.units().word(p.unit)).into_owned())
            .collect()
    }

    /// Hand-computed, Merged boundary. Word list: low ×5, lower ×2, newest ×6, widest ×3.
    /// Pair frequencies at the start: (e,s) 9, (s,t) 9, (w,e) 8, (l,o) 7, (o,w) 7, (n,e) 6,
    /// (e,w) 6, (i,d) 3, (d,e) 3, (w,i) 3, (e,r) 2.
    /// 1. (e,s) and (s,t) tie at 9: "e","s" < "s","t", so (e,s) → "es".
    ///    Now (es,t) 9, (w,es) 6, (w,e) 2 (lower), (d,es) 3, (e,w) 6, (n,e) 6 ...
    /// 2. (es,t) 9 → "est".
    /// 3. (l,o) 7 and (o,w) 7 tie: "l","o" < "o","w", so (l,o) → "lo".
    #[test]
    fn hand_computed_three_merges() {
        let words: Vec<(&[u8], u64)> =
            vec![(b"low", 5), (b"lower", 2), (b"newest", 6), (b"widest", 3)];
        let (m, st) = BpeModel::train(words, &opts(3, Boundary::Merged));
        assert_eq!(
            keys(&m),
            [
                ("e".into(), "s".into()),
                ("es".into(), "t".into()),
                ("l".into(), "o".into())
            ]
        );
        assert_eq!(st.merges, 3);
        assert_eq!(st.last_freq, 7);
        // alphabet d e i l n o r s t w
        assert_eq!(st.alphabet, 10);
        assert_eq!(seg(&m, "lowest"), ["lo", "w", "est"]);
        assert_eq!(seg(&m, "newest"), ["n", "e", "w", "est"]);
        // tokens: 3*5 + 5*2 + 6*6 + 6*3 = 79 before; after: low 2*5, lower 4*2, newest 4*6,
        // widest 4*3 = 54
        assert_eq!((st.tokens_before, st.tokens_after), (79, 54));
    }

    /// Under Marked, word-initial symbols are distinct and their keys (leading space) sort
    /// first in ties.
    #[test]
    fn marked_boundary_keeps_initial_pieces_apart() {
        // "ar" as a word ×3 and as a suffix in "hestar" ×3: pairs ( ▁a,r) 3 and (a,r) 3 tie;
        // " a" < "a", so the word-initial pair wins.
        let words: Vec<(&[u8], u64)> = vec![(b"ar", 3), (b"hestar", 3)];
        let (m, _) = BpeModel::train(words, &opts(1, Boundary::Marked));
        assert_eq!(keys(&m), [(" a".into(), "r".into())]);
        assert_eq!(seg(&m, "ar"), [" ar"]);
        assert_eq!(seg(&m, "hestar"), [" h", "e", "s", "t", "a", "r"]);
        let (m2, _) = BpeModel::train(
            vec![(&b"ar"[..], 3u64), (&b"hestar"[..], 3)],
            &opts(2, Boundary::Marked),
        );
        // second merge: five pairs tie at 3; (▁h, e) is smallest because of the marker space
        assert_eq!(keys(&m2)[1], (" h".into(), "e".into()));
        // with "ar" frequent as a suffix too, both units are learnt and they differ
        let (m3, _) = BpeModel::train(
            vec![(&b"ar"[..], 3u64), (&b"hestar"[..], 3), (&b"kattar"[..], 3)],
            &opts(20, Boundary::Marked),
        );
        assert_eq!(
            keys(&m3)[0],
            ("a".into(), "r".into()),
            "(a,r) has frequency 6"
        );
        let (wi, wm) = (m3.units().get(b" ar"), m3.units().get(b"ar"));
        assert!(wi >= FIRST_WORD && wm >= FIRST_WORD);
        assert_ne!(wi, wm, "word-initial and internal 'ar' are different units");
    }

    #[test]
    fn tie_breaking_on_a_constructed_tie() {
        // ab, ba, cd each ×4 and nothing else: all three pairs tie at 4.
        let w: Vec<(&[u8], u64)> = vec![(b"cd", 4), (b"ba", 4), (b"ab", 4)];
        let (m, _) = BpeModel::train(w.clone(), &opts(3, Boundary::Merged));
        assert_eq!(
            keys(&m),
            [
                ("a".into(), "b".into()),
                ("b".into(), "a".into()),
                ("c".into(), "d".into())
            ]
        );
        // input order does not matter
        let mut r = w;
        r.reverse();
        assert_eq!(
            keys(&BpeModel::train(r, &opts(3, Boundary::Merged)).0),
            keys(&m)
        );
    }

    #[test]
    fn overlapping_pairs_and_min_freq() {
        // "aaa" holds (a,a) twice; the merge gives "aa a".
        let (m, st) = BpeModel::train(vec![(&b"aaa"[..], 1u64)], &opts(5, Boundary::Merged));
        assert_eq!(keys(&m)[0], ("a".into(), "a".into()));
        assert_eq!(seg(&m, "aaa"), ["aaa"]);
        assert_eq!(st.merges, 2);
        let o = BpeOptions {
            merges: 5,
            min_freq: 3,
            boundary: Boundary::Merged,
        };
        let (m, st) = BpeModel::train(vec![(&b"aaa"[..], 1u64)], &o);
        assert_eq!(st.merges, 0, "best pair has frequency 2 < 3");
        assert_eq!(seg(&m, "aaa"), ["a", "a", "a"]);
    }

    #[test]
    fn icelandic_characters_are_never_split() {
        let words: Vec<(&[u8], u64)> = vec![
            ("þróun".as_bytes(), 4),
            ("hugbúnaðar".as_bytes(), 3),
            ("ölvaður".as_bytes(), 2),
            ("æðarfugl".as_bytes(), 2),
            ("á".as_bytes(), 9),
        ];
        let (m, _) = BpeModel::train(words, &opts(10, Boundary::Marked));
        for w in [
            "hugbúnaðarþróun",
            "þróun",
            "ölvaður",
            "æðarfugl",
            "á",
            "ÞÐÆÖÁ",
        ] {
            let mut out = Vec::new();
            m.segment(w.as_bytes(), &mut out);
            let mut pos = 0;
            for p in &out {
                assert_eq!(p.start as usize, pos);
                assert!(
                    w.get(p.start as usize..p.end as usize).is_some(),
                    "piece splits a character"
                );
                pos = p.end as usize;
            }
            assert_eq!(pos, w.len());
        }
        // upper-case Icelandic letters were never seen: one UNK piece per character
        let mut out = Vec::new();
        m.segment("ÞÐ".as_bytes(), &mut out);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|p| p.unit == FALLBACK_UNIT));
    }

    #[test]
    fn invalid_utf8_falls_back_to_single_bytes() {
        let bad: &[u8] = &[b'x', 0xC3, b'y', 0xFF, 0xFF];
        let (m, _) = BpeModel::train(vec![(bad, 5u64)], &opts(10, Boundary::Marked));
        let mut out = Vec::new();
        m.segment(bad, &mut out);
        let joined: Vec<u8> = out
            .iter()
            .flat_map(|p| bad[p.start as usize..p.end as usize].to_vec())
            .collect();
        assert_eq!(joined, bad);
        assert!(out.iter().all(|p| p.unit != FALLBACK_UNIT));
        // one word ×5 with 5 symbols: every pair has frequency 5, so it becomes one unit
        assert_eq!(out.len(), 1);
        // the codes round-trip with the raw bytes
        let mut buf = Vec::new();
        m.write_codes(&mut buf).unwrap();
        let m2 = BpeModel::read_codes(&buf).unwrap();
        assert_eq!(m2.merges(), m.merges());
    }

    #[test]
    fn long_words_are_one_fallback_piece() {
        let w = vec![b'a'; MAX_WORD_BYTES + 1];
        let (m, st) = BpeModel::train(vec![(&w[..], 1u64)], &opts(10, Boundary::Marked));
        assert_eq!(st.words, 0);
        let mut out = Vec::new();
        m.segment(&w, &mut out);
        assert_eq!(
            out,
            [Piece {
                unit: FALLBACK_UNIT,
                start: 0,
                end: u16::MAX
            }]
        );
    }

    #[test]
    fn codes_and_ids_round_trip_and_reject_bad_input() {
        let words: Vec<(&[u8], u64)> = vec![
            ("hestur".as_bytes(), 5),
            ("hestar".as_bytes(), 4),
            ("hesta".as_bytes(), 3),
            ("ar".as_bytes(), 2),
        ];
        let (m, _) = BpeModel::train(words, &opts(8, Boundary::Marked));
        let mut buf = Vec::new();
        m.write_codes(&mut buf).unwrap();
        let r = BpeModel::read_codes(&buf).unwrap();
        assert_eq!(r.merges(), m.merges());
        assert_eq!(r.units().len(), m.units().len());
        let r2 = BpeModel::from_ids(
            m.boundary(),
            m.min_freq(),
            m.requested(),
            m.units(),
            m.n_alphabet(),
            m.merges(),
        )
        .unwrap();
        assert_eq!(r2.merges(), m.merges());
        let mut bad = m.merges().to_vec();
        bad[0][2] = bad[1][2];
        assert!(BpeModel::from_ids(m.boundary(), 1, 8, m.units(), m.n_alphabet(), &bad).is_err());
        for n in 0..buf.len() {
            let _ = BpeModel::read_codes(&buf[..n]); // never panics
        }
        assert!(BpeModel::read_codes(b"#coalign-bpe 2\n").is_err());
        // a merge whose right side is word-initial is impossible under Marked
        let alpha: Vec<Box<[u8]>> = vec![b" a".to_vec().into(), b"a".to_vec().into()];
        assert!(BpeModel::from_keys(
            Boundary::Marked,
            1,
            1,
            alpha,
            &[(b"a".to_vec(), b" a".to_vec())]
        )
        .is_err());
    }

    #[test]
    fn identical_at_any_thread_count() {
        let words: Vec<(Vec<u8>, u64)> = (0..3000u64)
            .map(|i| {
                let w = format!("w{}x{}", i % 97, (i * 7919) % 1013);
                (w.into_bytes(), 1 + i % 13)
            })
            .collect();
        let run = |k: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .unwrap()
                .install(|| {
                    BpeModel::train(
                        words.iter().map(|(w, f)| (&w[..], *f)),
                        &BpeOptions::default(),
                    )
                    .0
                    .merges()
                    .to_vec()
                })
        };
        assert_eq!(run(1), run(8));
    }

    proptest! {
        /// Applying the model to the training words reproduces the trainer's final state, and
        /// the pieces always partition the word.
        #[test]
        fn apply_replays_training(
            words in prop::collection::vec(("[abcþðé]{1,8}", 1u64..20), 1..30),
            merges in 0usize..40,
            marked in any::<bool>(),
        ) {
            let boundary = if marked { Boundary::Marked } else { Boundary::Merged };
            let list: Vec<(&[u8], u64)> = words.iter().map(|(w, f)| (w.as_bytes(), *f)).collect();
            let (m, st) = BpeModel::train(list.clone(), &opts(merges, boundary));
            // replay: the weighted symbol count after training equals the applier's
            let mut tokens = 0;
            let mut out = Vec::new();
            for (w, f) in &list {
                out.clear();
                m.segment(w, &mut out);
                tokens += f * out.len() as u64;
                let mut pos = 0;
                for p in &out {
                    prop_assert_eq!(p.start as usize, pos);
                    prop_assert!(p.unit >= FIRST_WORD);
                    let mut key = if marked && pos == 0 { vec![b' '] } else { vec![] };
                    key.extend_from_slice(&w[p.start as usize..p.end as usize]);
                    prop_assert_eq!(m.units().word(p.unit), &key[..]);
                    pos = p.end as usize;
                }
                prop_assert_eq!(pos, w.len());
            }
            prop_assert_eq!(tokens, st.tokens_after);
        }
    }
}
