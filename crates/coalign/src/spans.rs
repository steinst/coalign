//! Span units (experiment E14): multiword units learned from the corpus, span links
//! scored from links over the corpus at the unit level, and the conflicts between a span link and
//! the word links it overlaps resolved as a maximum-weight independent set.
//!
//! - **Inventory** ([`learn`], [`Merges`]): a word-level BPE. Units start as the words of one
//!   side; adjacent unit pairs are counted over the corpus and the most frequent pairs that pass
//!   the cohesion filters are merged into one unit, in batches (counts are recomputed after every
//!   batch), until the requested number of merges is reached. Filters (each optional):
//!   *internal NPMI* of the pair; *branching entropy*, the smaller of the entropies (bits) of the
//!   unit before the pair and of the unit after it (a unit-like span has varied contexts at both
//!   boundaries); and *recurring adjacent links*, the share of the pair's occurrences in which
//!   both parts are linked (in a word-level alignment of the corpus) to partners at most one
//!   position apart. A merged unit never has more than [`LearnOptions::max_words`] words.
//!   Segmentation applies the merges in rank order (lowest rank first, every non-overlapping
//!   occurrence left to right), as BPE does; [`learn`] segments with the same function, so the
//!   segmentation of the training text is exactly what [`Merges::segment`] gives.
//! - **Merged text**: the words of a unit joined by [`JOINER`] (`‿`, which no corpus here
//!   contains; [`check_no_joiner`] refuses text that does). One token per unit, so the unit
//!   pipeline (training, Moore rounds) runs on it unchanged; a unit link projects to every word
//!   pair of the two units.
//! - **Resolution** ([`resolve`]): per sentence pair, the candidates are the word links of the
//!   word-level system (weight: their fitness) and the span links (a pair of units at least one of
//!   which has several words) whose unit-level score exceeds a threshold (weight: `γ` × score).
//!   Two candidates conflict when they claim a common word on either side. The selected set is a
//!   maximum-weight independent set of the conflict graph, solved per connected component by
//!   [`Mwis::Exact`] (branch and bound, the reference, for components of at most `exact_max`
//!   nodes), [`Mwis::Greedy`] (heaviest first) or [`Mwis::Replicator`] (replicator dynamics on the
//!   weighted Motzkin–Straus program of Bomze, Pelillo and Stix 2000; the replicator equation is
//!   the Lotka–Volterra competition equation in other coordinates, so candidates claiming the same
//!   word compete softly until one survives). The output is the union of the selected
//!   candidates' word links.
//!
//! Everything here is computed in a fixed order or by exact integer sums, so learning,
//! segmentation and resolution give the same result at any thread count.

use std::fmt;
use std::str::FromStr;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Joins the words of a unit in merged text.
pub const JOINER: &str = "\u{203F}";

/// A unit id that never merges (a word the merges do not know).
pub const OTHER: u32 = u32::MAX;

/// Context id for "no unit before" / "no unit after" in branching entropy.
const BOS: u32 = u32::MAX;
const EOS: u32 = u32::MAX - 1;

/// Refuse a token that contains the joiner (merged text could not be split back).
pub fn check_no_joiner(token: &[u8]) -> Result<(), String> {
    let j = JOINER.as_bytes();
    if token.windows(j.len()).any(|w| w == j) {
        return Err(format!(
            "the token {:?} contains the span joiner {JOINER:?}",
            String::from_utf8_lossy(token)
        ));
    }
    Ok(())
}

/// Number of words of a merged-text token.
pub fn words_in(token: &[u8]) -> usize {
    let j = JOINER.as_bytes();
    1 + token.windows(j.len()).filter(|w| *w == j).count()
}

/// The merges of one side, in rank order, with the units they build.
#[derive(Clone, Debug, Default)]
pub struct Merges {
    /// Word strings of the base units (ids `0..words.len()` are single-word units).
    words: Vec<Vec<u8>>,
    word_id: FxHashMap<Vec<u8>, u32>,
    /// Word ids of every unit (single-word units first, in word-id order, then merged ones as
    /// they are created; a single-word unit's id is its word id).
    units: Vec<Vec<u32>>,
    unit_of: FxHashMap<Vec<u32>, u32>,
    /// `(left, right) → (rank, merged)`.
    rank: FxHashMap<(u32, u32), (u32, u32)>,
    /// `(left, right, merged)` by rank.
    list: Vec<(u32, u32, u32)>,
}

impl Merges {
    /// No merges, no words.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of merges.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Whether there are no merges.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// The single-word unit of `word`, created if new.
    pub fn intern_word(&mut self, word: &[u8]) -> u32 {
        if let Some(&id) = self.word_id.get(word) {
            return id;
        }
        assert_eq!(
            self.words.len(),
            self.units.len(),
            "words are interned before any merge"
        );
        let id = self.words.len() as u32;
        self.words.push(word.to_vec());
        self.word_id.insert(word.to_vec(), id);
        self.units.push(vec![id]);
        self.unit_of.insert(vec![id], id);
        id
    }

    /// The single-word unit of `word`, or [`OTHER`] if no merge uses it.
    pub fn word(&self, word: &[u8]) -> u32 {
        self.word_id.get(word).copied().unwrap_or(OTHER)
    }

    /// Number of words of unit `u` (1 for [`OTHER`]).
    pub fn n_words(&self, u: u32) -> usize {
        if u == OTHER {
            1
        } else {
            self.units[u as usize].len()
        }
    }

    /// Number of units (single words and merged).
    pub fn n_units(&self) -> usize {
        self.units.len()
    }

    /// The text of unit `u` (words joined by [`JOINER`]).
    pub fn unit_text(&self, u: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for (k, &w) in self.units[u as usize].iter().enumerate() {
            if k > 0 {
                out.extend_from_slice(JOINER.as_bytes());
            }
            out.extend_from_slice(&self.words[w as usize]);
        }
        out
    }

    /// The merges in rank order as `(left, right, merged)` unit ids.
    pub fn list(&self) -> &[(u32, u32, u32)] {
        &self.list
    }

    /// Add the merge `(a, b)` with the next rank; returns the merged unit.
    pub fn push(&mut self, a: u32, b: u32) -> u32 {
        assert!(!self.rank.contains_key(&(a, b)), "duplicate merge");
        let mut seq = self.units[a as usize].clone();
        seq.extend_from_slice(&self.units[b as usize]);
        let m = match self.unit_of.get(&seq) {
            Some(&m) => m,
            None => {
                let m = self.units.len() as u32;
                self.units.push(seq.clone());
                self.unit_of.insert(seq, m);
                m
            }
        };
        self.rank.insert((a, b), (self.list.len() as u32, m));
        self.list.push((a, b, m));
        m
    }

    /// The unit whose text is `text` (words joined by [`JOINER`]); single words are interned,
    /// a multiword unit must already have been built by an earlier merge.
    fn unit_of_text(&mut self, text: &[u8]) -> Result<u32, String> {
        let j = JOINER.as_bytes();
        let mut ids = Vec::new();
        let mut rest = text;
        loop {
            match rest.windows(j.len()).position(|w| w == j) {
                Some(k) => {
                    ids.push(&rest[..k]);
                    rest = &rest[k + j.len()..];
                }
                None => {
                    ids.push(rest);
                    break;
                }
            }
        }
        if ids.iter().any(|w| w.is_empty()) {
            return Err(format!(
                "empty word in unit {:?}",
                String::from_utf8_lossy(text)
            ));
        }
        if ids.len() == 1 {
            return Ok(self.intern_word(ids[0]));
        }
        let seq: Vec<u32> = ids.iter().map(|w| self.word(w)).collect();
        if seq.contains(&OTHER) {
            return Err(format!(
                "unit {:?} is used before a merge builds it",
                String::from_utf8_lossy(text)
            ));
        }
        self.unit_of.get(&seq).copied().ok_or_else(|| {
            format!(
                "unit {:?} is used before a merge builds it",
                String::from_utf8_lossy(text)
            )
        })
    }

    /// Read merges written by [`Merges::write`] (`LEFT<TAB>RIGHT[<TAB>...]` per line, in rank
    /// order; lines starting with `#` are comments).
    pub fn parse(text: &[u8]) -> Result<Merges, String> {
        let mut m = Merges::new();
        // Single words first (they must get ids before any merged unit), then the merges.
        let lines: Vec<&[u8]> = text
            .split(|&b| b == b'\n')
            .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
            .filter(|l| !l.is_empty() && !l.starts_with(b"#"))
            .collect();
        let j = JOINER.as_bytes();
        for (k, line) in lines.iter().enumerate() {
            let mut cols = line.split(|&b| b == b'\t');
            let (a, b) = match (cols.next(), cols.next()) {
                (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => (a, b),
                _ => return Err(format!("merges line {}: expected LEFT<TAB>RIGHT", k + 1)),
            };
            for side in [a, b] {
                let mut rest = side;
                loop {
                    match rest.windows(j.len()).position(|w| w == j) {
                        Some(p) => {
                            if p > 0 {
                                m.intern_word(&rest[..p]);
                            }
                            rest = &rest[p + j.len()..];
                        }
                        None => {
                            if !rest.is_empty() {
                                m.intern_word(rest);
                            }
                            break;
                        }
                    }
                }
            }
        }
        for (k, line) in lines.iter().enumerate() {
            let mut cols = line.split(|&b| b == b'\t');
            let (a, b) = (cols.next().unwrap(), cols.next().unwrap());
            let at = |e: String| format!("merges line {}: {e}", k + 1);
            let ua = m.unit_of_text(a).map_err(at)?;
            let ub = m.unit_of_text(b).map_err(at)?;
            if m.rank.contains_key(&(ua, ub)) {
                return Err(at("duplicate merge".into()));
            }
            m.push(ua, ub);
        }
        Ok(m)
    }

    /// Write the merges, one per line: `LEFT<TAB>RIGHT`, then the columns of `stats` if given.
    pub fn write(&self, stats: Option<&[MergeStats]>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"# coalign span merges: LEFT\tRIGHT");
        if stats.is_some() {
            out.extend_from_slice(b"\tcount\tnpmi\tentropy_left\tentropy_right\tlink_rate");
        }
        out.push(b'\n');
        for (k, &(a, b, _)) in self.list.iter().enumerate() {
            out.extend_from_slice(&self.unit_text(a));
            out.push(b'\t');
            out.extend_from_slice(&self.unit_text(b));
            if let Some(s) = stats {
                let s = &s[k];
                let f = |x: Option<f64>| x.map_or("-".to_string(), |v| format!("{v:.4}"));
                out.extend_from_slice(
                    format!(
                        "\t{}\t{:.4}\t{}\t{}\t{}",
                        s.count,
                        s.npmi,
                        f(s.entropy.map(|e| e.0)),
                        f(s.entropy.map(|e| e.1)),
                        f(s.link_rate)
                    )
                    .as_bytes(),
                );
            }
            out.push(b'\n');
        }
        out
    }

    /// Segment a sequence of single-word units (from [`Merges::word`]; [`OTHER`] never merges)
    /// into `out`, applying the merges in rank order.
    pub fn segment(&self, words: &[u32], out: &mut Vec<u32>) {
        out.clear();
        out.extend_from_slice(words);
        if self.list.is_empty() {
            return;
        }
        loop {
            let mut best = u32::MAX;
            for w in out.windows(2) {
                if let Some(&(r, _)) = self.rank.get(&(w[0], w[1])) {
                    best = best.min(r);
                }
            }
            if best == u32::MAX {
                return;
            }
            let (a, b, m) = self.list[best as usize];
            let (mut i, mut w) = (0, 0);
            while i < out.len() {
                if i + 1 < out.len() && out[i] == a && out[i + 1] == b {
                    out[w] = m;
                    i += 2;
                } else {
                    out[w] = out[i];
                    i += 1;
                }
                w += 1;
            }
            out.truncate(w);
        }
    }

    /// Segment a line of text: the number of words of each unit, in order.
    pub fn segment_line(&self, line: &[u8], out: &mut Vec<u32>) -> Vec<usize> {
        let ids: Vec<u32> = swa_common::corpus::tokens(line)
            .map(|t| self.word(t))
            .collect();
        self.segment(&ids, out);
        out.iter().map(|&u| self.n_words(u)).collect()
    }
}

/// The merged text of one line: the tokens of each unit joined by [`JOINER`], units separated
/// by one space.
pub fn merge_line(merges: &Merges, line: &[u8]) -> Result<Vec<u8>, String> {
    let toks: Vec<&[u8]> = swa_common::corpus::tokens(line).collect();
    for t in &toks {
        check_no_joiner(t)?;
    }
    let mut units = Vec::new();
    let lens = merges.segment_line(line, &mut units);
    let mut out = Vec::with_capacity(line.len() + 8);
    let mut k = 0;
    for (u, &n) in lens.iter().enumerate() {
        if u > 0 {
            out.push(b' ');
        }
        for x in 0..n {
            if x > 0 {
                out.extend_from_slice(JOINER.as_bytes());
            }
            out.extend_from_slice(toks[k]);
            k += 1;
        }
    }
    Ok(out)
}

/// Learning options.
#[derive(Clone, Debug)]
pub struct LearnOptions {
    /// Number of merges (at most).
    pub merges: usize,
    /// Merges per batch (counts are recomputed after each batch).
    pub batch: usize,
    /// A pair must occur at least this often.
    pub min_count: u64,
    /// A merged unit has at most this many words.
    pub max_words: usize,
    /// Keep a pair only if its internal NPMI is at least this.
    pub npmi: Option<f64>,
    /// Keep a pair only if both its boundary entropies (bits) are at least this.
    pub entropy: Option<f64>,
    /// Keep a pair only if at least this share of its occurrences has adjacent links.
    pub link_rate: Option<f64>,
}

impl Default for LearnOptions {
    fn default() -> Self {
        LearnOptions {
            merges: 1000,
            batch: 100,
            min_count: 2,
            max_words: 4,
            npmi: None,
            entropy: None,
            link_rate: None,
        }
    }
}

/// What was known about a pair when it was merged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergeStats {
    pub count: u64,
    pub npmi: f64,
    /// (left, right) boundary entropy in bits, when computed.
    pub entropy: Option<(f64, f64)>,
    pub link_rate: Option<f64>,
}

/// Normalised PMI of a pair seen `ab` times among `n2` adjacent pairs, its parts `a` and `b`
/// times among `n1` units. In `[-1, 1]`; 1 when the parts only occur together.
pub fn npmi(ab: u64, a: u64, b: u64, n1: u64, n2: u64) -> f64 {
    if ab == 0 || a == 0 || b == 0 || n1 == 0 || n2 == 0 {
        return -1.0;
    }
    let pab = ab as f64 / n2 as f64;
    let (pa, pb) = (a as f64 / n1 as f64, b as f64 / n1 as f64);
    let h = -pab.ln();
    if h <= 0.0 {
        return 1.0;
    }
    ((pab / (pa * pb)).ln() / h).clamp(-1.0, 1.0)
}

/// Entropy (bits) of a count distribution given as sorted runs.
fn entropy(counts: &[u64]) -> f64 {
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return 0.0;
    }
    let mut h = 0.0;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / n as f64;
            h -= p * p.log2();
        }
    }
    h
}

/// Sorted `(key, count)` runs of `keys` (sorted in place).
fn runs(keys: &mut [u64]) -> Vec<(u64, u64)> {
    keys.par_sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &k in keys.iter() {
        match out.last_mut() {
            Some((last, c)) if *last == k => *c += 1,
            _ => out.push((k, 1)),
        }
    }
    out
}

/// Learn the merges of one side from its `lines`. With `links` (one alignment per line, word
/// positions `(this side, other side)`), the recurring-adjacent-links rate can be used as a
/// filter. Returns the merges and, per merge, its statistics.
pub fn learn(
    lines: &[Vec<u8>],
    links: Option<&[Vec<(u16, u16)>]>,
    opts: &LearnOptions,
) -> Result<(Merges, Vec<MergeStats>), String> {
    if opts.link_rate.is_some() && links.is_none() {
        return Err("the link-rate filter needs links".into());
    }
    if let Some(l) = links {
        if l.len() != lines.len() {
            return Err(format!(
                "the links have {} lines but the text has {}",
                l.len(),
                lines.len()
            ));
        }
    }
    let mut m = Merges::new();
    let mut words: Vec<Vec<u32>> = Vec::with_capacity(lines.len());
    for line in lines {
        let mut s = Vec::new();
        for t in swa_common::corpus::tokens(line) {
            check_no_joiner(t)?;
            s.push(m.intern_word(t));
        }
        words.push(s);
    }
    let mut stats = Vec::new();
    let batch = opts.batch.max(1);
    while m.len() < opts.merges {
        let seg: Vec<Vec<u32>> = words
            .par_iter()
            .map_init(Vec::new, |buf, w| {
                m.segment(w, buf);
                buf.clone()
            })
            .collect();
        // Unit counts and adjacent-pair counts (exact integer sums).
        let n_units = m.n_units();
        let mut ids: Vec<u64> = seg.par_iter().flatten().map(|&u| u as u64).collect();
        let mut uc = vec![0u64; n_units];
        for (u, c) in runs(&mut ids) {
            uc[u as usize] = c;
        }
        drop(ids);
        let n1: u64 = uc.iter().sum();
        let mut keys: Vec<u64> = seg
            .par_iter()
            .flat_map_iter(|s| {
                s.windows(2)
                    .filter(|w| m.n_words(w[0]) + m.n_words(w[1]) <= opts.max_words)
                    .map(|w| ((w[0] as u64) << 32) | w[1] as u64)
                    .collect::<Vec<_>>()
            })
            .collect();
        let n2: u64 = seg.iter().map(|s| s.len().saturating_sub(1) as u64).sum();
        let pairs = runs(&mut keys);
        drop(keys);
        // Candidates: frequent enough, by count (ties: key), NPMI filter.
        let mut cands: Vec<(u64, u64, f64)> = pairs
            .into_iter()
            .filter(|&(_, c)| c >= opts.min_count)
            .map(|(k, c)| {
                let (a, b) = ((k >> 32) as usize, (k & 0xFFFF_FFFF) as usize);
                (k, c, npmi(c, uc[a], uc[b], n1, n2))
            })
            .filter(|&(_, _, x)| opts.npmi.is_none_or(|t| x >= t))
            .collect();
        cands.sort_unstable_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
        let want = batch.min(opts.merges - m.len());
        let slow = opts.entropy.is_some() || opts.link_rate.is_some();
        // The pool for the slower filters: a few times the batch.
        let pool = if slow {
            cands.len().min(want * 8)
        } else {
            cands.len().min(want)
        };
        cands.truncate(pool);
        if cands.is_empty() {
            break;
        }
        let index: FxHashMap<u64, u32> = cands
            .iter()
            .enumerate()
            .map(|(k, c)| (c.0, k as u32))
            .collect();
        let ent: Option<Vec<(f64, f64)>> = opts.entropy.map(|_| {
            let side = |left: bool| -> Vec<f64> {
                let mut keys: Vec<u64> = seg
                    .par_iter()
                    .flat_map_iter(|s| {
                        let mut v = Vec::new();
                        for i in 0..s.len().saturating_sub(1) {
                            let k = ((s[i] as u64) << 32) | s[i + 1] as u64;
                            if let Some(&c) = index.get(&k) {
                                let ctx = if left {
                                    if i == 0 {
                                        BOS
                                    } else {
                                        s[i - 1]
                                    }
                                } else if i + 2 < s.len() {
                                    s[i + 2]
                                } else {
                                    EOS
                                };
                                v.push(((c as u64) << 32) | ctx as u64);
                            }
                        }
                        v
                    })
                    .collect();
                let r = runs(&mut keys);
                let mut out = vec![0.0; cands.len()];
                let mut k = 0;
                while k < r.len() {
                    let c = (r[k].0 >> 32) as usize;
                    let mut counts = Vec::new();
                    while k < r.len() && (r[k].0 >> 32) as usize == c {
                        counts.push(r[k].1);
                        k += 1;
                    }
                    out[c] = entropy(&counts);
                }
                out
            };
            let (l, r) = (side(true), side(false));
            l.into_iter().zip(r).collect()
        });
        let rate: Option<Vec<f64>> = match (opts.link_rate, links) {
            (Some(_), Some(links)) => {
                let events: Vec<u64> = seg
                    .par_iter()
                    .zip(links.par_iter())
                    .fold(
                        || vec![0u64; cands.len()],
                        |mut acc, (s, ls)| {
                            let mut start = Vec::with_capacity(s.len() + 1);
                            let mut p = 0usize;
                            for &u in s {
                                start.push(p);
                                p += m.n_words(u);
                            }
                            start.push(p);
                            let partners = |a: usize, b: usize| -> Vec<u16> {
                                ls.iter()
                                    .filter(|&&(i, _)| (i as usize) >= a && (i as usize) < b)
                                    .map(|&(_, j)| j)
                                    .collect()
                            };
                            for i in 0..s.len().saturating_sub(1) {
                                let k = ((s[i] as u64) << 32) | s[i + 1] as u64;
                                if let Some(&c) = index.get(&k) {
                                    let pa = partners(start[i], start[i + 1]);
                                    let pb = partners(start[i + 1], start[i + 2]);
                                    if pa.iter().any(|&x| pb.iter().any(|&y| x.abs_diff(y) <= 1)) {
                                        acc[c as usize] += 1;
                                    }
                                }
                            }
                            acc
                        },
                    )
                    .reduce(
                        || vec![0u64; cands.len()],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                            a
                        },
                    );
                Some(
                    events
                        .iter()
                        .zip(&cands)
                        .map(|(&e, c)| e as f64 / c.1 as f64)
                        .collect(),
                )
            }
            _ => None,
        };
        let mut added = 0;
        for (k, &(key, count, np)) in cands.iter().enumerate() {
            if added == want {
                break;
            }
            let e = ent.as_ref().map(|v| v[k]);
            if let (Some(t), Some((l, r))) = (opts.entropy, e) {
                if l.min(r) < t {
                    continue;
                }
            }
            let r = rate.as_ref().map(|v| v[k]);
            if let (Some(t), Some(r)) = (opts.link_rate, r) {
                if r < t {
                    continue;
                }
            }
            let (a, b) = ((key >> 32) as u32, (key & 0xFFFF_FFFF) as u32);
            m.push(a, b);
            stats.push(MergeStats {
                count,
                npmi: np,
                entropy: e,
                link_rate: r,
            });
            added += 1;
        }
        if added == 0 {
            break;
        }
    }
    Ok((m, stats))
}

// ---------------------------------------------------------------------------------------------
// Maximum-weight independent set

/// How a conflict component is solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mwis {
    /// Branch and bound (the reference); components above the size limit fall back to greedy.
    Exact,
    /// Heaviest candidate first, skipping conflicts.
    Greedy,
    /// Replicator dynamics on the weighted Motzkin–Straus program, then a greedy read-out.
    Replicator,
}

impl fmt::Display for Mwis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Mwis::Exact => "exact",
            Mwis::Greedy => "greedy",
            Mwis::Replicator => "replicator",
        })
    }
}

impl FromStr for Mwis {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "exact" => Ok(Mwis::Exact),
            "greedy" => Ok(Mwis::Greedy),
            "replicator" => Ok(Mwis::Replicator),
            _ => Err(format!(
                "unknown span solver {s:?} (exact, greedy or replicator)"
            )),
        }
    }
}

/// Largest component the exact solver takes (bit masks).
pub const EXACT_LIMIT: usize = 64;

/// Counters of one resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MwisStats {
    pub components: u64,
    /// Components with more than one candidate.
    pub nontrivial: u64,
    /// Exact components that fell back to greedy (too large).
    pub fallbacks: u64,
}

impl MwisStats {
    pub fn add(&mut self, o: &MwisStats) {
        self.components += o.components;
        self.nontrivial += o.nontrivial;
        self.fallbacks += o.fallbacks;
    }
}

/// A maximum-weight independent set of the graph with `weights` (> 0) and the conflict
/// relation `conflict(a, b)`: the selected node indices, ascending. Solved per connected
/// component; `exact_max` is the largest component [`Mwis::Exact`] solves exactly.
pub fn mwis(
    weights: &[f64],
    conflict: impl Fn(usize, usize) -> bool,
    solver: Mwis,
    exact_max: usize,
    stats: &mut MwisStats,
) -> Vec<usize> {
    let n = weights.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for a in 0..n {
        for b in a + 1..n {
            if conflict(a, b) {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    // Components in order of their smallest node.
    let mut comp = vec![usize::MAX; n];
    let mut out = Vec::new();
    for s in 0..n {
        if comp[s] != usize::MAX {
            continue;
        }
        let mut nodes = vec![s];
        comp[s] = s;
        let mut k = 0;
        while k < nodes.len() {
            let v = nodes[k];
            for &u in &adj[v] {
                if comp[u] == usize::MAX {
                    comp[u] = s;
                    nodes.push(u);
                }
            }
            k += 1;
        }
        nodes.sort_unstable();
        stats.components += 1;
        if nodes.len() == 1 {
            out.push(s);
            continue;
        }
        stats.nontrivial += 1;
        let local: FxHashMap<usize, usize> =
            nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let w: Vec<f64> = nodes.iter().map(|&v| weights[v]).collect();
        let nb: Vec<Vec<usize>> = nodes
            .iter()
            .map(|&v| adj[v].iter().map(|u| local[u]).collect())
            .collect();
        let pick = match solver {
            Mwis::Exact if nodes.len() <= exact_max.min(EXACT_LIMIT) => exact_component(&w, &nb),
            Mwis::Exact => {
                stats.fallbacks += 1;
                greedy_component(&w, &nb)
            }
            Mwis::Greedy => greedy_component(&w, &nb),
            Mwis::Replicator => replicator_component(&w, &nb),
        };
        out.extend(pick.into_iter().map(|i| nodes[i]));
    }
    out.sort_unstable();
    out
}

/// Nodes by weight, heaviest first (ties: lower index first).
fn by_weight(w: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
    order
}

/// Take nodes in `order` that conflict with nothing taken so far.
fn take_in_order(order: &[usize], nb: &[Vec<usize>], taken: &mut [bool]) {
    for &v in order {
        if !taken[v] && nb[v].iter().all(|&u| !taken[u]) {
            taken[v] = true;
        }
    }
}

fn greedy_component(w: &[f64], nb: &[Vec<usize>]) -> Vec<usize> {
    let mut taken = vec![false; w.len()];
    take_in_order(&by_weight(w), nb, &mut taken);
    (0..w.len()).filter(|&v| taken[v]).collect()
}

/// Branch and bound over bit masks (at most 64 nodes), heaviest node first; ties keep the first
/// set found (the one that includes heavier nodes), so the result is deterministic.
fn exact_component(w: &[f64], nb: &[Vec<usize>]) -> Vec<usize> {
    let n = w.len();
    assert!(n <= EXACT_LIMIT);
    let order = by_weight(w);
    let pos: Vec<usize> = {
        let mut p = vec![0; n];
        for (k, &v) in order.iter().enumerate() {
            p[v] = k;
        }
        p
    };
    // In heaviest-first positions.
    let ws: Vec<f64> = order.iter().map(|&v| w[v]).collect();
    let masks: Vec<u64> = order
        .iter()
        .map(|&v| nb[v].iter().fold(0u64, |m, &u| m | (1u64 << pos[u])))
        .collect();
    struct Search<'a> {
        ws: &'a [f64],
        masks: &'a [u64],
        best: f64,
        best_mask: u64,
    }
    impl Search<'_> {
        fn go(&mut self, avail: u64, cur: f64, mask: u64) {
            if avail == 0 {
                if cur > self.best + 1e-12 {
                    self.best = cur;
                    self.best_mask = mask;
                }
                return;
            }
            let mut bound = cur;
            let mut a = avail;
            while a != 0 {
                bound += self.ws[a.trailing_zeros() as usize];
                a &= a - 1;
            }
            if bound <= self.best + 1e-12 {
                return;
            }
            let v = avail.trailing_zeros() as usize;
            let bit = 1u64 << v;
            self.go(avail & !bit & !self.masks[v], cur + self.ws[v], mask | bit);
            self.go(avail & !bit, cur, mask);
        }
    }
    let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let mut s = Search {
        ws: &ws,
        masks: &masks,
        best: f64::NEG_INFINITY,
        best_mask: 0,
    };
    s.go(all, 0.0, 0);
    let mut out: Vec<usize> = (0..n)
        .filter(|&k| s.best_mask & (1u64 << k) != 0)
        .map(|k| order[k])
        .collect();
    out.sort_unstable();
    out
}

/// Iterations of the replicator dynamics (at most).
pub const REPLICATOR_ITERS: usize = 2000;

/// Replicator dynamics for the weighted Motzkin–Straus program (Bomze, Pelillo and Stix 2000):
/// minimise `x'Cx` over the simplex with `C_ii = 1/(2 w_i)`, `C_ij = C_ii + C_jj` for
/// conflicting `i, j` and 0 otherwise; its strict local minimisers are the (scaled)
/// characteristic vectors of maximal independent sets, the global one of a maximum-weight set.
/// From the barycentre, `x_i ← x_i (M − (Cx)_i) / (M − x'Cx)`; then the nodes are read out by
/// decreasing `x` (ties: heavier, then lower index) and made maximal greedily.
fn replicator_component(w: &[f64], nb: &[Vec<usize>]) -> Vec<usize> {
    let n = w.len();
    let cd: Vec<f64> = w.iter().map(|&x| 1.0 / (2.0 * x.max(1e-12))).collect();
    let mut m_max: f64 = 0.0;
    for i in 0..n {
        m_max = m_max.max(cd[i]);
        for &j in &nb[i] {
            m_max = m_max.max(cd[i] + cd[j]);
        }
    }
    let big = 2.0 * m_max;
    let mut x = vec![1.0 / n as f64; n];
    let mut cx = vec![0.0; n];
    for _ in 0..REPLICATOR_ITERS {
        for i in 0..n {
            let mut s = cd[i] * x[i];
            for &j in &nb[i] {
                s += (cd[i] + cd[j]) * x[j];
            }
            cx[i] = s;
        }
        let f: f64 = x.iter().zip(&cx).map(|(a, b)| a * b).sum();
        let den = big - f;
        let mut delta: f64 = 0.0;
        let mut total = 0.0;
        for i in 0..n {
            let nx = x[i] * (big - cx[i]) / den;
            delta = delta.max((nx - x[i]).abs());
            x[i] = nx;
            total += nx;
        }
        for v in x.iter_mut() {
            *v /= total;
        }
        if delta < 1e-12 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        x[b].total_cmp(&x[a])
            .then(w[b].total_cmp(&w[a]))
            .then(a.cmp(&b))
    });
    let mut taken = vec![false; n];
    // Read out the support first, then fill greedily by weight.
    let support: Vec<usize> = order.iter().copied().filter(|&v| x[v] > 1e-6).collect();
    take_in_order(&support, nb, &mut taken);
    take_in_order(&by_weight(w), nb, &mut taken);
    (0..n).filter(|&v| taken[v]).collect()
}

/// Total weight of a node set.
pub fn weight_of(weights: &[f64], set: &[usize]) -> f64 {
    set.iter().map(|&v| weights[v]).sum()
}

// ---------------------------------------------------------------------------------------------
// Resolution of one sentence pair

/// One candidate: word ranges `[s0, s1)` × `[t0, t1)` and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub s0: u16,
    pub s1: u16,
    pub t0: u16,
    pub t1: u16,
    pub weight: f64,
    /// A span link (not a word link of the word-level system).
    pub span: bool,
}

impl Candidate {
    fn conflicts(&self, o: &Candidate) -> bool {
        (self.s0 < o.s1 && o.s0 < self.s1) || (self.t0 < o.t1 && o.t0 < self.t1)
    }
}

/// What [`resolve`] selects.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    /// The word links of the selected candidates (sorted, deduplicated).
    pub links: Vec<(u16, u16)>,
    /// Indices of the selected candidates, ascending.
    pub picked: Vec<usize>,
    /// How many selected candidates are span links.
    pub spans: usize,
    /// Total weight of the selected candidates.
    pub weight: f64,
}

/// Select candidates with an MWIS solver and project them to word links.
pub fn resolve(
    cands: &[Candidate],
    solver: Mwis,
    exact_max: usize,
    stats: &mut MwisStats,
) -> Resolved {
    let w: Vec<f64> = cands.iter().map(|c| c.weight).collect();
    let picked = mwis(
        &w,
        |a, b| cands[a].conflicts(&cands[b]),
        solver,
        exact_max,
        stats,
    );
    let mut links = Vec::new();
    let mut spans = 0;
    for &k in &picked {
        let c = &cands[k];
        spans += c.span as usize;
        for i in c.s0..c.s1 {
            for j in c.t0..c.t1 {
                links.push((i, j));
            }
        }
    }
    links.sort_unstable();
    links.dedup();
    let weight = weight_of(&w, &picked);
    Resolved {
        links,
        picked,
        spans,
        weight,
    }
}

/// The surviving links at the unit level: every selected candidate whose two sides are whole
/// units (a span link, or a word link between single-word units), as unit indices; word links
/// that touch a multiword unit survive only at the word level. Sorted, deduplicated.
pub fn surviving_units(
    cands: &[Candidate],
    picked: &[usize],
    us: &[Unit],
    ut: &[Unit],
) -> Vec<(u16, u16)> {
    let find = |units: &[Unit], a: u16, b: u16| -> Option<u16> {
        let k = units.partition_point(|u| u.start < a);
        let u = units.get(k)?;
        (u.start == a && u.start + u.len == b).then_some(k as u16)
    };
    let mut out: Vec<(u16, u16)> = picked
        .iter()
        .filter_map(|&k| {
            let c = &cands[k];
            Some((find(us, c.s0, c.s1)?, find(ut, c.t0, c.t1)?))
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

// ---------------------------------------------------------------------------------------------
// Units of word-id sentences and the span lexicon

/// One side's merges over a word vocabulary: segments sentences of word ids into units with
/// ids in the *span id space*: a single-word unit keeps its word id, a multiword unit `u` of
/// the merges is `n_vocab + u`.
#[derive(Clone, Debug)]
pub struct SideUnits {
    merges: Merges,
    /// Word id → single-word unit of the merges ([`OTHER`] if no merge uses the word).
    base: Vec<u32>,
    n_vocab: u32,
}

/// A unit of a sentence: span-space id, first word, number of words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub id: u32,
    pub start: u16,
    pub len: u16,
}

impl SideUnits {
    /// `word(id)` gives the text of every word id `0..n_vocab`.
    pub fn new<'a>(merges: Merges, n_vocab: usize, word: impl Fn(u32) -> &'a [u8]) -> Self {
        let base = (0..n_vocab as u32).map(|w| merges.word(word(w))).collect();
        SideUnits {
            merges,
            base,
            n_vocab: n_vocab as u32,
        }
    }

    /// Size of the span id space.
    pub fn n_ids(&self) -> usize {
        self.n_vocab as usize + self.merges.n_units()
    }

    /// The merges.
    pub fn merges(&self) -> &Merges {
        &self.merges
    }

    /// The units of a sentence of word ids, in order, into `out` (`buf` is scratch).
    pub fn units(&self, words: &[u32], buf: &mut (Vec<u32>, Vec<u32>), out: &mut Vec<Unit>) {
        out.clear();
        let (ids, seg) = buf;
        ids.clear();
        ids.extend(
            words
                .iter()
                .map(|&w| self.base.get(w as usize).copied().unwrap_or(OTHER)),
        );
        self.merges.segment(ids, seg);
        let mut pos = 0usize;
        for &u in seg.iter() {
            let len = self.merges.n_words(u);
            let id = if len == 1 {
                words[pos]
            } else {
                self.n_vocab + u
            };
            out.push(Unit {
                id,
                start: pos as u16,
                len: len as u16,
            });
            pos += len;
        }
    }
}

/// Link and co-occurrence counts of unit pairs over a corpus (the feedback counts of
/// [`crate::feedback`], over units instead of words).
#[derive(Clone, Debug)]
pub struct SpanLexicon {
    pub src: SideUnits,
    pub tgt: SideUnits,
    pub counts: crate::feedback::FeedbackCounts,
}

impl SpanLexicon {
    /// Count the unit links `links` (per corpus pair, unit positions) over the corpus pairs
    /// `0..n` (`pair(p)` gives word ids; `units` their units on each side).
    ///
    /// # Errors
    /// If a count exceeds `u64` ([`crate::feedback::FeedbackCounts::count`]).
    pub fn count(
        src: SideUnits,
        tgt: SideUnits,
        units: &[(Vec<u32>, Vec<u32>)],
        links: &[Vec<crate::solve::Link>],
    ) -> Result<SpanLexicon, String> {
        use crate::pipeline::{Alignments, FlatLinks, Selection};
        let mut joint = FlatLinks::default();
        for l in links {
            joint.push(l);
        }
        let mut empty = FlatLinks::default();
        empty.pad_to(units.len());
        let al = Alignments {
            directions: crate::solve::Directions::Joint,
            fwd: empty.clone(),
            inv: empty,
            joint,
        };
        let counts = crate::feedback::FeedbackCounts::count(
            units.len(),
            |p| (&units[p].0[..], &units[p].1[..]),
            |_| 1,
            &al,
            Selection::Joint,
            src.n_ids(),
            tgt.n_ids(),
        )?;
        Ok(SpanLexicon { src, tgt, counts })
    }

    /// The span candidates of one sentence pair (its units on each side): every pair of units
    /// at least one of which has several words, whose score exceeds `theta`, at weight
    /// `gamma × score`.
    pub fn candidates(
        &self,
        us: &[Unit],
        ut: &[Unit],
        score: crate::feedback::FeedbackScore,
        theta: f64,
        gamma: f64,
        out: &mut Vec<Candidate>,
    ) {
        out.clear();
        for a in us {
            for b in ut {
                if a.len == 1 && b.len == 1 {
                    continue;
                }
                let l = self.counts.links_of(a.id, b.id);
                if l == 0 {
                    continue;
                }
                let c = self.counts.cooc_of(a.id, b.id);
                let x = crate::feedback::FeedbackCounts::score(l, c, score) as f64;
                if x > theta {
                    out.push(Candidate {
                        s0: a.start,
                        s1: a.start + a.len,
                        t0: b.start,
                        t1: b.start + b.len,
                        weight: gamma * x,
                        span: true,
                    });
                }
            }
        }
    }
}

/// Map word links to unit links: `(i, j)` → (the unit containing `i`, the unit containing `j`),
/// sorted and deduplicated.
pub fn links_to_units(
    links: &[crate::solve::Link],
    us: &[Unit],
    ut: &[Unit],
) -> Vec<crate::solve::Link> {
    let index = |units: &[Unit]| -> Vec<u16> {
        let mut v = Vec::new();
        for (k, u) in units.iter().enumerate() {
            for _ in 0..u.len {
                v.push(k as u16);
            }
        }
        v
    };
    let (is, it) = (index(us), index(ut));
    let mut out: Vec<crate::solve::Link> = links
        .iter()
        .filter_map(|&(i, j)| Some((*is.get(i as usize)?, *it.get(j as usize)?)))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &str) -> Vec<Vec<u8>> {
        text.lines().map(|l| l.as_bytes().to_vec()).collect()
    }

    #[test]
    fn npmi_by_hand() {
        // Parts only ever together: NPMI 1 (clamped).
        assert_eq!(npmi(10, 10, 10, 40, 30), 1.0);
        // Independent: p(ab) = p(a) p(b) gives 0.
        let x = npmi(1, 10, 10, 100, 100);
        assert!(x.abs() < 1e-9, "{x}");
        assert_eq!(npmi(0, 3, 3, 10, 9), -1.0);
    }

    #[test]
    fn learns_the_most_frequent_pair_first() {
        let text = lines("new york is big\nnew york is old\nthe new car\nin new york\nis big");
        let opts = LearnOptions {
            merges: 2,
            batch: 1,
            min_count: 2,
            ..LearnOptions::default()
        };
        let (m, st) = learn(&text, None, &opts).unwrap();
        assert_eq!(m.len(), 2);
        let (a, b, _) = m.list()[0];
        assert_eq!(
            (m.unit_text(a), m.unit_text(b)),
            (b"new".to_vec(), b"york".to_vec())
        );
        assert_eq!(st[0].count, 3);
        // Then "is big" (2) before "new york is" ties: "is big" (2) vs "new‿york is" (2):
        // the lower key wins; both are legitimate, check it is one of them.
        let (a, b, _) = m.list()[1];
        let pair = (m.unit_text(a), m.unit_text(b));
        assert!(
            pair == (b"is".to_vec(), b"big".to_vec())
                || pair == ("new\u{203F}york".as_bytes().to_vec(), b"is".to_vec()),
            "{pair:?}"
        );
    }

    #[test]
    fn segmentation_round_trips_through_the_file() {
        let text = lines("a b c d\na b c\nb c d\na b c d e\nx a b");
        let opts = LearnOptions {
            merges: 3,
            batch: 1,
            ..LearnOptions::default()
        };
        let (m, st) = learn(&text, None, &opts).unwrap();
        let back = Merges::parse(&m.write(Some(&st))).unwrap();
        assert_eq!(back.len(), m.len());
        for line in &text {
            assert_eq!(
                merge_line(&m, line).unwrap(),
                merge_line(&back, line).unwrap()
            );
        }
        // Words the merges never saw stay single units.
        assert_eq!(
            merge_line(&back, b"zz a b").unwrap(),
            "zz a\u{203F}b".as_bytes()
        );
    }

    #[test]
    fn max_words_caps_units() {
        let text = lines(&"a b c d e f\n".repeat(5));
        let opts = LearnOptions {
            merges: 50,
            batch: 1,
            max_words: 2,
            ..LearnOptions::default()
        };
        let (m, _) = learn(&text, None, &opts).unwrap();
        for &(_, _, u) in m.list() {
            assert!(m.n_words(u) <= 2);
        }
        assert_eq!(m.len(), 3); // a‿b, c‿d, e‿f
    }

    #[test]
    fn filters_drop_pairs() {
        // "of the" is frequent but not cohesive against "new york".
        let mut t = String::new();
        for k in 0..30 {
            t.push_str(&format!("w{k} of the x{k}\n"));
            t.push_str(&format!("the y{k} of z{k}\n"));
        }
        for _ in 0..10 {
            t.push_str("new york\n");
        }
        let text = lines(&t);
        let opts = LearnOptions {
            merges: 1,
            batch: 1,
            npmi: Some(0.8),
            ..LearnOptions::default()
        };
        let (m, _) = learn(&text, None, &opts).unwrap();
        let (a, b, _) = m.list()[0];
        assert_eq!(m.unit_text(a), b"new");
        assert_eq!(m.unit_text(b), b"york");
        // Link rate: only pairs whose parts link next to each other.
        let links: Vec<Vec<(u16, u16)>> = text
            .iter()
            .map(|l| {
                if l.starts_with(b"new") {
                    vec![(0, 0), (1, 1)]
                } else {
                    vec![(1, 0), (2, 5)]
                }
            })
            .collect();
        let opts = LearnOptions {
            merges: 1,
            batch: 1,
            link_rate: Some(0.5),
            ..LearnOptions::default()
        };
        let (m, st) = learn(&text, Some(&links), &opts).unwrap();
        let (a, _, _) = m.list()[0];
        assert_eq!(m.unit_text(a), b"new");
        assert_eq!(st[0].link_rate, Some(1.0));
        // Branching entropy: "of the" always sits between varied words; "new york" never has
        // context (entropy 0 on both sides), so the entropy filter keeps "of the".
        let opts = LearnOptions {
            merges: 1,
            batch: 1,
            entropy: Some(1.0),
            ..LearnOptions::default()
        };
        let (m, st) = learn(&text, None, &opts).unwrap();
        let (a, b, _) = m.list()[0];
        assert_eq!(
            (m.unit_text(a), m.unit_text(b)),
            (b"of".to_vec(), b"the".to_vec())
        );
        assert!(st[0].entropy.unwrap().0 > 4.0);
    }

    #[test]
    fn joiner_is_refused() {
        assert!(learn(&lines("a\u{203F}b c"), None, &LearnOptions::default()).is_err());
        assert_eq!(words_in("a\u{203F}b\u{203F}c".as_bytes()), 3);
        assert_eq!(words_in(b"abc"), 1);
    }

    #[test]
    fn bad_merge_files_are_refused() {
        assert!(Merges::parse("a\u{203F}b\tc\n".as_bytes()).is_err());
        assert!(Merges::parse(b"a\tb\na\tb\n").is_err());
        assert!(Merges::parse(b"a b\n").is_err());
        let m = Merges::parse("# c\na\tb\na\u{203F}b\tc\n".as_bytes()).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(
            merge_line(&m, b"a b c a b").unwrap(),
            "a\u{203F}b\u{203F}c a\u{203F}b".as_bytes()
        );
    }

    /// Brute force over all subsets (n <= 16).
    fn brute(w: &[f64], conflict: &dyn Fn(usize, usize) -> bool) -> f64 {
        let n = w.len();
        let mut best: f64 = 0.0;
        for mask in 0u32..(1 << n) {
            let set: Vec<usize> = (0..n).filter(|&k| mask & (1 << k) != 0).collect();
            let ok = set
                .iter()
                .all(|&a| set.iter().all(|&b| a == b || !conflict(a, b)));
            if ok {
                best = best.max(weight_of(w, &set));
            }
        }
        best
    }

    fn random_graph(seed: u64, n: usize, p: f64) -> (Vec<f64>, Vec<Vec<bool>>) {
        let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let w: Vec<f64> = (0..n).map(|_| 0.05 + next()).collect();
        let mut c = vec![vec![false; n]; n];
        for a in 0..n {
            for b in a + 1..n {
                if next() < p {
                    c[a][b] = true;
                    c[b][a] = true;
                }
            }
        }
        (w, c)
    }

    fn is_independent(set: &[usize], c: &[Vec<bool>]) -> bool {
        set.iter().all(|&a| set.iter().all(|&b| a == b || !c[a][b]))
    }

    fn is_maximal(set: &[usize], c: &[Vec<bool>]) -> bool {
        (0..c.len()).all(|v| set.contains(&v) || set.iter().any(|&u| c[u][v]))
    }

    #[test]
    fn exact_equals_brute_force_and_heuristics_are_valid() {
        let mut ratio = [0.0f64; 2];
        let mut optimal = [0usize; 2];
        let trials = 300;
        for seed in 0..trials {
            let n = 2 + (seed as usize % 13);
            let (w, c) = random_graph(seed + 1, n, 0.15 + 0.05 * (seed % 8) as f64);
            let conflict = |a: usize, b: usize| c[a][b];
            let best = brute(&w, &conflict);
            let mut st = MwisStats::default();
            let ex = mwis(&w, conflict, Mwis::Exact, 64, &mut st);
            assert!(is_independent(&ex, &c));
            assert!((weight_of(&w, &ex) - best).abs() < 1e-9, "seed {seed}");
            assert_eq!(st.fallbacks, 0);
            for (k, solver) in [Mwis::Greedy, Mwis::Replicator].into_iter().enumerate() {
                let s = mwis(&w, conflict, solver, 64, &mut st);
                assert!(is_independent(&s, &c), "{solver} seed {seed}");
                assert!(is_maximal(&s, &c), "{solver} seed {seed}");
                let v = weight_of(&w, &s);
                assert!(v <= best + 1e-9);
                ratio[k] += v / best;
                optimal[k] += (v > best - 1e-9) as usize;
            }
        }
        let (g, r) = (ratio[0] / trials as f64, ratio[1] / trials as f64);
        // Both heuristics are close to the optimum on these graphs.
        assert!(g > 0.95, "greedy mean ratio {g}");
        assert!(r > 0.95, "replicator mean ratio {r}");
        assert!(optimal[0] > trials as usize / 2 && optimal[1] > trials as usize / 2);
    }

    #[test]
    fn replicator_beats_greedy_on_a_star() {
        // A heavy centre against two lighter leaves that together weigh more.
        let w = [3.0, 2.0, 2.0];
        let c = [
            [false, true, true],
            [true, false, false],
            [true, false, false],
        ];
        let conflict = |a: usize, b: usize| c[a][b];
        let mut st = MwisStats::default();
        assert_eq!(mwis(&w, conflict, Mwis::Greedy, 64, &mut st), [0]);
        assert_eq!(mwis(&w, conflict, Mwis::Exact, 64, &mut st), [1, 2]);
        assert_eq!(mwis(&w, conflict, Mwis::Replicator, 64, &mut st), [1, 2]);
        assert_eq!(st.components, 3);
        // Above the size limit the exact solver falls back to greedy (and says so).
        let mut st = MwisStats::default();
        assert_eq!(mwis(&w, conflict, Mwis::Exact, 2, &mut st), [0]);
        assert_eq!(st.fallbacks, 1);
    }

    #[test]
    fn span_wins_over_its_parts_only_when_heavier() {
        // Words 0,1 on the source, 0 on the target; word link (1,0) weight 0.5; the span
        // [0,2) × [0,1) at weight w.
        let word = Candidate {
            s0: 1,
            s1: 2,
            t0: 0,
            t1: 1,
            weight: 0.5,
            span: false,
        };
        for (w, want) in [(0.4, vec![(1, 0)]), (0.6, vec![(0, 0), (1, 0)])] {
            let span = Candidate {
                s0: 0,
                s1: 2,
                t0: 0,
                t1: 1,
                weight: w,
                span: true,
            };
            for solver in [Mwis::Exact, Mwis::Greedy, Mwis::Replicator] {
                let mut st = MwisStats::default();
                let r = resolve(&[word, span], solver, 64, &mut st);
                let (links, spans) = (r.links, r.spans);
                assert_eq!(links, want, "{solver} {w}");
                assert_eq!(spans, (w > 0.5) as usize);
            }
        }
        // A span that also claims a word linked elsewhere must beat both links.
        let other = Candidate {
            s0: 0,
            s1: 1,
            t0: 3,
            t1: 4,
            weight: 0.3,
            span: false,
        };
        let span = Candidate {
            s0: 0,
            s1: 2,
            t0: 0,
            t1: 1,
            weight: 0.7,
            span: true,
        };
        let mut st = MwisStats::default();
        let links = resolve(&[word, other, span], Mwis::Exact, 64, &mut st).links;
        assert_eq!(links, [(0, 3), (1, 0)]);
    }

    #[test]
    fn side_units_use_word_ids_and_span_ids() {
        let m = Merges::parse("new\tyork\n".as_bytes()).unwrap();
        let vocab: Vec<&[u8]> = vec![b"", b"", b"the", b"new", b"york", b"car"];
        let su = SideUnits::new(m, vocab.len(), |w| vocab[w as usize]);
        let mut buf = Default::default();
        let mut out = Vec::new();
        su.units(&[2, 3, 4, 3, 5], &mut buf, &mut out);
        let n_vocab = vocab.len() as u32;
        assert_eq!(
            out,
            [
                Unit {
                    id: 2,
                    start: 0,
                    len: 1
                },
                Unit {
                    id: n_vocab + 2,
                    start: 1,
                    len: 2
                },
                Unit {
                    id: 3,
                    start: 3,
                    len: 1
                },
                Unit {
                    id: 5,
                    start: 4,
                    len: 1
                },
            ]
        );
        assert_eq!(su.n_ids(), vocab.len() + 3);
        assert_eq!(
            links_to_units(&[(1, 0), (2, 0), (3, 2), (9, 9)], &out, &out),
            [(1, 0), (2, 1)]
        );
    }

    #[test]
    fn span_lexicon_scores_unit_pairs() {
        use crate::feedback::FeedbackScore;
        // Source "the new york" / target "nyc la": unit "new‿york" linked to "nyc" twice out
        // of two co-occurrences.
        let m = Merges::parse("new\tyork\n".as_bytes()).unwrap();
        let sv: Vec<&[u8]> = vec![b"", b"", b"the", b"new", b"york"];
        let tv: Vec<&[u8]> = vec![b"", b"", b"nyc", b"la"];
        let src = SideUnits::new(m, sv.len(), |w| sv[w as usize]);
        let tgt = SideUnits::new(Merges::new(), tv.len(), |w| tv[w as usize]);
        let mut buf = Default::default();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let sents = [(vec![2u32, 3, 4], vec![2u32, 3]), (vec![3, 4], vec![2])];
        let mut units = Vec::new();
        for (s, t) in &sents {
            src.units(s, &mut buf, &mut a);
            tgt.units(t, &mut buf, &mut b);
            units.push((
                a.iter().map(|u| u.id).collect(),
                b.iter().map(|u| u.id).collect(),
            ));
        }
        let links = vec![vec![(1u16, 0u16)], vec![(0, 0)]];
        let lex = SpanLexicon::count(src, tgt, &units, &links).unwrap();
        lex.src.units(&sents[0].0, &mut buf, &mut a);
        lex.tgt.units(&sents[0].1, &mut buf, &mut b);
        let mut c = Vec::new();
        lex.candidates(&a, &b, FeedbackScore::Lp, 0.0, 0.5, &mut c);
        assert_eq!(
            c,
            [Candidate {
                s0: 1,
                s1: 3,
                t0: 0,
                t1: 1,
                weight: 0.5,
                span: true
            }]
        );
        lex.candidates(&a, &b, FeedbackScore::Lp, 1.0, 0.5, &mut c);
        assert!(c.is_empty());
    }

    #[test]
    fn surviving_units_keep_whole_units_only() {
        // Source units: [0] [1,2]; target units: [0] [1].
        let us = [
            Unit {
                id: 5,
                start: 0,
                len: 1,
            },
            Unit {
                id: 9,
                start: 1,
                len: 2,
            },
        ];
        let ut = [
            Unit {
                id: 3,
                start: 0,
                len: 1,
            },
            Unit {
                id: 4,
                start: 1,
                len: 1,
            },
        ];
        let c = |s0, s1, t0, t1| Candidate {
            s0,
            s1,
            t0,
            t1,
            weight: 1.0,
            span: s1 - s0 > 1,
        };
        let cands = [c(0, 1, 0, 1), c(1, 3, 1, 2), c(2, 3, 0, 1)];
        assert_eq!(
            surviving_units(&cands, &[0, 1, 2], &us, &ut),
            [(0, 0), (1, 1)]
        );
    }
}
