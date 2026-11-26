//! One round of link-count feedback (Moore 2005, Methods 2 and 3).
//!
//! From a first-pass alignment of the whole training corpus (any solver, any evidence, as
//! long as it ends in word links), count for every type pair `(s, t)`:
//! - `links₁(s, t)`: the weighted number of first-pass links between tokens of `s` and `t`;
//! - `cooc(s, t)`: the weighted sum over sentence pairs containing both of
//!   `max(k_s, k_t)`, the larger of the two token counts (Moore's footnote 3,
//!   [`CountMode::MaxOccurrence`]), only for pairs with `links₁ > 0`.
//!
//! The second pass scores only the linked pairs (Moore: "for each pair of words linked in any
//! sentence pair by Method 1"), with `LP = links₁ / cooc` (Method 2) or the absolutely
//! discounted `LPd = (links₁ − d) / cooc` (Method 3, `d = 0.9`), clipped at 0. Other pairs
//! score 0. For one-to-one first passes `links₁ ≤ cooc`, so `LP ≤ 1`; first passes that link a
//! token several times (Max-θ, threshold-all, caps above 1) can give `LP > 1`, which is kept.
//!
//! Both counts are integer sums: links are collected per chunk of pairs, sorted and summed
//! (the sorted order does not depend on the chunking), and `cooc` is accumulated with atomic
//! integer additions, which commute. So the counts, and the scores computed from them entry by
//! entry, are identical at any thread count.
//!
//! Every count is a `u64` (review B5): a pair weight (`u32`) times a token count (`u32`) is
//! widened before multiplying, so one product cannot overflow, and every sum is checked, so an
//! aggregate past `u64::MAX` is an error rather than a wrapped count. The narrower `u32`
//! boundary of a [`CoocCounts`] table is crossed only in [`FeedbackCounts::lexicon`], which
//! returns an error instead of truncating.

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use crate::cooc::{CoocCounts, CountMode};
use crate::lexicon::Lexicon;
use crate::pipeline::{Alignments, SelectScratch, Selection, CHUNK};

/// Moore's discount for LPd.
pub const DEFAULT_DISCOUNT: f32 = 0.9;

/// The second-pass score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeedbackScore {
    /// `links₁ / cooc` (Method 2).
    Lp,
    /// `max(links₁ − d, 0) / cooc` (Method 3).
    Lpd(f32),
}

impl fmt::Display for FeedbackScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FeedbackScore::Lp => f.write_str("lp"),
            FeedbackScore::Lpd(d) => write!(f, "lpd{d}"),
        }
    }
}

impl FromStr for FeedbackScore {
    type Err = String;
    /// `lp`, `lpd` (d = 0.9) or `lpd:D`.
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "lp" => Ok(FeedbackScore::Lp),
            "lpd" => Ok(FeedbackScore::Lpd(DEFAULT_DISCOUNT)),
            _ => {
                let d = s
                    .strip_prefix("lpd:")
                    .ok_or_else(|| format!("unknown feedback score {s:?} (lp, lpd or lpd:D)"))?;
                let d: f32 = d
                    .parse()
                    .map_err(|_| format!("lpd:D needs a number, got {d:?}"))?;
                if !(d.is_finite() && d >= 0.0) {
                    return Err(format!("the discount must be finite and >= 0, got {d}"));
                }
                Ok(FeedbackScore::Lpd(d))
            }
        }
    }
}

/// Link counts and `MaxOccurrence` co-occurrence counts of the linked type pairs (CSR by
/// source type, targets ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeedbackCounts {
    /// Total pair weight.
    pub n: u64,
    pub row_ptr: Vec<u64>,
    pub cols: Vec<u32>,
    /// `links₁(s, t)`.
    pub links: Vec<u64>,
    /// `cooc(s, t)` (max-occurrence).
    pub cooc: Vec<u64>,
    /// Weighted token frequencies (the `MaxOccurrence` marginals).
    pub src_freq: Vec<u64>,
    pub tgt_freq: Vec<u64>,
}

/// Add `v` to `a`, recording in `overflow` a sum past `u64::MAX`. The first addition that
/// takes the exact sum past the maximum sees the exact partial sum, so any overflow is
/// recorded whatever the order of additions.
#[inline]
fn add_checked(a: &AtomicU64, v: u64, overflow: &AtomicBool) {
    if a.fetch_add(v, Ordering::Relaxed).checked_add(v).is_none() {
        overflow.store(true, Ordering::Relaxed);
    }
}

/// `x` as a `u32` at the boundary of a [`CoocCounts`] table.
fn narrow(x: u64, what: &str) -> Result<u32, String> {
    u32::try_from(x).map_err(|_| {
        format!(
            "feedback {what} {x} exceeds the {} of a count table",
            u32::MAX
        )
    })
}

impl FeedbackCounts {
    /// Count over pairs `0..n`: `pair(p)` gives the token ids, `weight(p)` the pair weight, and
    /// the links are `first`'s selection `sel` (which must pass [`Alignments::check`]). Type
    /// ids must be below `n_src`, `n_tgt`.
    ///
    /// # Errors
    /// If a count, or the total link or pair weight, exceeds `u64::MAX`.
    pub fn count<'a, P, W>(
        n: usize,
        pair: P,
        weight: W,
        first: &Alignments,
        sel: Selection,
        n_src: usize,
        n_tgt: usize,
    ) -> Result<FeedbackCounts, String>
    where
        P: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
        W: Fn(usize) -> u32 + Sync,
    {
        // 1. links₁: per chunk (s << 32 | t, w), then one global sort and sum.
        let mut keys: Vec<(u64, u32)> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map_init(
                || (SelectScratch::default(), Vec::new()),
                |(ss, buf), c| {
                    swa_common::cancel::check();
                    let mut v = Vec::new();
                    for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                        let (src, tgt) = pair(p);
                        first.select(p, src.len(), tgt.len(), sel, ss, buf);
                        let w = weight(p);
                        v.extend(buf.iter().map(|&(i, j)| {
                            (((src[i as usize] as u64) << 32) | tgt[j as usize] as u64, w)
                        }));
                    }
                    v
                },
            )
            .flatten()
            .collect();
        keys.par_sort_unstable_by_key(|x| x.0);
        let mut row_ptr = vec![0u64; n_src + 1];
        let mut cols = Vec::new();
        let mut links: Vec<u64> = Vec::new();
        let overflow = || "feedback link count exceeds u64".to_string();
        let mut all_links = 0u64;
        let mut k = 0;
        while k < keys.len() {
            let key = keys[k].0;
            let mut c = 0u64;
            while k < keys.len() && keys[k].0 == key {
                c = c.checked_add(u64::from(keys[k].1)).ok_or_else(overflow)?;
                k += 1;
            }
            // so that `n_links` cannot overflow either
            all_links = all_links.checked_add(c).ok_or_else(overflow)?;
            let (s, t) = ((key >> 32) as usize, key as u32);
            assert!(s < n_src && (t as usize) < n_tgt, "type id out of range");
            row_ptr[s + 1] += 1;
            cols.push(t);
            links.push(c);
        }
        drop(keys);
        for s in 0..n_src {
            row_ptr[s + 1] += row_ptr[s];
        }
        // 2. cooc (max-occurrence) of the linked pairs, and token frequencies.
        let cooc: Vec<AtomicU64> = (0..cols.len()).map(|_| AtomicU64::new(0)).collect();
        let sf: Vec<AtomicU64> = (0..n_src).map(|_| AtomicU64::new(0)).collect();
        let tf: Vec<AtomicU64> = (0..n_tgt).map(|_| AtomicU64::new(0)).collect();
        let total = AtomicU64::new(0);
        let over = AtomicBool::new(false);
        (0..n.div_ceil(CHUNK)).into_par_iter().for_each_init(
            || {
                (
                    Vec::<(u32, u32)>::new(),
                    Vec::<(u32, u32)>::new(),
                    Vec::<u32>::new(),
                )
            },
            |(ds, dt, tmp), c| {
                swa_common::cancel::check();
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (src, tgt) = pair(p);
                    // u32 × u32 < 2^64: the widened products below cannot overflow.
                    let w = u64::from(weight(p));
                    add_checked(&total, w, &over);
                    let runs = |x: &[u32], tmp: &mut Vec<u32>, out: &mut Vec<(u32, u32)>| {
                        tmp.clear();
                        tmp.extend_from_slice(x);
                        tmp.sort_unstable();
                        out.clear();
                        for &id in tmp.iter() {
                            match out.last_mut() {
                                Some((last, k)) if *last == id => *k += 1,
                                _ => out.push((id, 1)),
                            }
                        }
                    };
                    runs(src, tmp, ds);
                    runs(tgt, tmp, dt);
                    for &(s, ks) in ds.iter() {
                        add_checked(&sf[s as usize], w * u64::from(ks), &over);
                        let (a, b) = (
                            row_ptr[s as usize] as usize,
                            row_ptr[s as usize + 1] as usize,
                        );
                        if a == b {
                            continue;
                        }
                        let row = &cols[a..b];
                        for &(t, kt) in dt.iter() {
                            if let Ok(x) = row.binary_search(&t) {
                                add_checked(&cooc[a + x], w * u64::from(ks.max(kt)), &over);
                            }
                        }
                    }
                    for &(t, kt) in dt.iter() {
                        add_checked(&tf[t as usize], w * u64::from(kt), &over);
                    }
                }
            },
        );
        if over.into_inner() {
            return Err(
                "feedback co-occurrence count, token frequency or pair weight exceeds u64".into(),
            );
        }
        Ok(FeedbackCounts {
            n: total.into_inner(),
            row_ptr,
            cols,
            links,
            cooc: cooc.into_iter().map(|x| x.into_inner()).collect(),
            src_freq: sf.into_iter().map(|x| x.into_inner()).collect(),
            tgt_freq: tf.into_iter().map(|x| x.into_inner()).collect(),
        })
    }

    /// Number of linked type pairs.
    pub fn n_pairs(&self) -> usize {
        self.cols.len()
    }

    /// Total number of (weighted) first-pass links ([`Self::count`] checks that it fits).
    pub fn n_links(&self) -> u64 {
        self.links.iter().sum()
    }

    /// `links₁(s, t)` (0 if never linked).
    pub fn links_of(&self, s: u32, t: u32) -> u64 {
        self.find(s, t).map_or(0, |k| self.links[k])
    }

    /// `cooc(s, t)` of a linked pair (0 if never linked).
    pub fn cooc_of(&self, s: u32, t: u32) -> u64 {
        self.find(s, t).map_or(0, |k| self.cooc[k])
    }

    fn find(&self, s: u32, t: u32) -> Option<usize> {
        let a = *self.row_ptr.get(s as usize)? as usize;
        let b = *self.row_ptr.get(s as usize + 1)? as usize;
        self.cols[a..b].binary_search(&t).ok().map(|k| a + k)
    }

    /// The score of one linked pair.
    pub fn score(links: u64, cooc: u64, how: FeedbackScore) -> f32 {
        if cooc == 0 {
            return 0.0;
        }
        let num = match how {
            FeedbackScore::Lp => links as f64,
            FeedbackScore::Lpd(d) => (links as f64 - d as f64).max(0.0),
        };
        (num / cooc as f64) as f32
    }

    /// The second-pass lexicon: the linked pairs with their LP or LPd scores (a
    /// `MaxOccurrence` table, so no contingency metric can be materialised on it). The scores
    /// are computed from the `u64` counts.
    ///
    /// # Errors
    /// If the total pair weight, a token frequency or a kept `cooc` exceeds the `u32` of a
    /// count table.
    pub fn lexicon(&self, how: FeedbackScore) -> Result<Lexicon, String> {
        // Pairs with cooc 0 cannot occur when links and counts come from the same pairs;
        // drop them anyway so that the table stays valid.
        let n_src = self.row_ptr.len() - 1;
        let mut row_ptr = vec![0u64; n_src + 1];
        let mut cols = Vec::with_capacity(self.cols.len());
        let mut counts = Vec::with_capacity(self.cols.len());
        let mut scores = Vec::with_capacity(self.cols.len());
        for s in 0..n_src {
            for k in self.row_ptr[s] as usize..self.row_ptr[s + 1] as usize {
                if self.cooc[k] == 0 {
                    continue;
                }
                cols.push(self.cols[k]);
                counts.push(narrow(self.cooc[k], "co-occurrence count")?);
                scores.push(Self::score(self.links[k], self.cooc[k], how));
            }
            row_ptr[s + 1] = cols.len() as u64;
        }
        let freqs = |f: &[u64]| -> Result<Vec<u32>, String> {
            f.iter().map(|&x| narrow(x, "token frequency")).collect()
        };
        let cc = CoocCounts::from_parts_with_mode(
            CountMode::MaxOccurrence,
            narrow(self.n, "total pair weight")?,
            freqs(&self.src_freq)?,
            freqs(&self.tgt_freq)?,
            row_ptr,
            cols,
            counts,
        )
        .expect("feedback counts form a valid max-occurrence table");
        Ok(Lexicon::with_scores(cc, scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::FlatLinks;
    use crate::solve::{Directions, Link};

    fn joint(links: &[Vec<Link>]) -> Alignments {
        let mut j = FlatLinks::default();
        for l in links {
            j.push(l);
        }
        Alignments {
            directions: Directions::Joint,
            fwd: {
                let mut f = FlatLinks::default();
                f.pad_to(links.len());
                f
            },
            inv: {
                let mut f = FlatLinks::default();
                f.pad_to(links.len());
                f
            },
            joint: j,
        }
    }

    fn corpus() -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<u32>) {
        // pair 0: a a b / x y ; pair 1: a b / x x y ; pair 2: b / y (weight 2)
        (
            vec![vec![0, 0, 1], vec![0, 1], vec![1]],
            vec![vec![0, 1], vec![0, 0, 1], vec![1]],
            vec![1, 1, 2],
        )
    }

    #[test]
    fn counts_by_hand() {
        let (s, t, w) = corpus();
        let al = joint(&[vec![(0, 0), (2, 1)], vec![(0, 1), (1, 2)], vec![(0, 0)]]);
        let fc = FeedbackCounts::count(
            3,
            |p| (&s[p][..], &t[p][..]),
            |p| w[p],
            &al,
            Selection::Joint,
            2,
            2,
        )
        .unwrap();
        // links: (a,x) 1 (pair 0); (b,y) 1 + 1 + 2 = 4; (a,x) +1 (pair 1: (0,1) = a,x) = 2
        assert_eq!(fc.links_of(0, 0), 2);
        assert_eq!(fc.links_of(1, 1), 4);
        assert_eq!(fc.links_of(0, 1), 0);
        // cooc max: (a,x): pair 0 max(2,1)=2, pair 1 max(1,2)=2 → 4; (b,y): 1 + 1 + 2·1 = 4
        assert_eq!(fc.cooc_of(0, 0), 4);
        assert_eq!(fc.cooc_of(1, 1), 4);
        assert_eq!(fc.n, 4);
        assert_eq!(fc.src_freq, vec![3, 4]);
        assert_eq!(fc.tgt_freq, vec![3, 4]);
        let lp = fc.lexicon(FeedbackScore::Lp).unwrap();
        assert_eq!(lp.score(0, 0), 0.5);
        assert_eq!(lp.score(1, 1), 1.0);
        assert_eq!(lp.score(0, 1), 0.0);
        let lpd = fc.lexicon(FeedbackScore::Lpd(0.9)).unwrap();
        assert!((lpd.score(0, 0) - 1.1 / 4.0).abs() < 1e-6);
        assert!((lpd.score(1, 1) - 3.1 / 4.0).abs() < 1e-6);
    }

    #[test]
    fn lpd_with_zero_discount_equals_lp() {
        let (s, t, w) = corpus();
        let al = joint(&[
            vec![(0, 0), (1, 0), (2, 1)],
            vec![(0, 1), (1, 2)],
            vec![(0, 0)],
        ]);
        let fc = FeedbackCounts::count(
            3,
            |p| (&s[p][..], &t[p][..]),
            |p| w[p],
            &al,
            Selection::Joint,
            2,
            2,
        )
        .unwrap();
        let a = fc.lexicon(FeedbackScore::Lp).unwrap();
        let b = fc.lexicon(FeedbackScore::Lpd(0.0)).unwrap();
        assert_eq!(a.scores(), b.scores());
        assert!(a.scores().iter().any(|&x| x > 0.0));
        for (&l, &c) in fc.links.iter().zip(&fc.cooc) {
            assert_eq!(
                FeedbackCounts::score(l, c, FeedbackScore::Lp),
                FeedbackCounts::score(l, c, FeedbackScore::Lpd(0.0))
            );
        }
    }

    /// Review B5, the reviewer's probe: one pair of weight 2^20 with 4,096 copies of one source
    /// token, one target token and one link. Source frequency and `cooc` are 2^32; both used
    /// to wrap to 0 in `u32` (and `lexicon()` then dropped the pair). Now the counts are exact
    /// and the `u32` table boundary is a checked error.
    #[test]
    fn weighted_products_past_u32_are_exact_and_checked() {
        let src = vec![0u32; 4096];
        let tgt = [0u32];
        let al = joint(&[vec![(0, 0)]]);
        let fc = FeedbackCounts::count(
            1,
            |_| (&src[..], &tgt[..]),
            |_| 1 << 20,
            &al,
            Selection::Joint,
            1,
            1,
        )
        .unwrap();
        assert_eq!(fc.src_freq, vec![1 << 32]);
        assert_eq!(fc.tgt_freq, vec![1 << 20]);
        assert_eq!(fc.cooc_of(0, 0), 1 << 32);
        assert_eq!(fc.links_of(0, 0), 1 << 20);
        assert_eq!(fc.n, 1 << 20);
        // Scores read the u64 counts (span candidates use them directly).
        assert_eq!(
            FeedbackCounts::score(fc.links_of(0, 0), fc.cooc_of(0, 0), FeedbackScore::Lp),
            1.0 / 4096.0
        );
        let e = fc.lexicon(FeedbackScore::Lp).unwrap_err();
        assert_eq!(
            e,
            "feedback co-occurrence count 4294967296 exceeds the 4294967295 of a count table"
        );
        // One below the boundary is still a valid table.
        let src = vec![0u32; 4095];
        let fc = FeedbackCounts::count(
            1,
            |_| (&src[..], &tgt[..]),
            |_| 1 << 20,
            &al,
            Selection::Joint,
            1,
            1,
        )
        .unwrap();
        let lex = fc.lexicon(FeedbackScore::Lp).unwrap();
        assert_eq!(lex.score(0, 0), 1.0 / 4095.0);
    }

    /// Review B5: aggregate overflow, where every single product fits in `u32` but the sum
    /// does not. Two pairs of weight 2^31 give total weight, frequencies, `cooc` and links of
    /// 2^32: exact in the counts, and an error (not a wrap to 0) at the table boundary. The
    /// u64 sums themselves are checked by `add_checked` and `checked_add`.
    #[test]
    fn weighted_sums_past_u32_are_exact_and_checked() {
        let (src, tgt) = ([0u32], [0u32]);
        let al = joint(&[vec![(0, 0)], vec![(0, 0)]]);
        let count = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    FeedbackCounts::count(
                        2,
                        |_| (&src[..], &tgt[..]),
                        |_| 1 << 31,
                        &al,
                        Selection::Joint,
                        1,
                        1,
                    )
                })
                .unwrap()
        };
        let fc = count(1);
        assert_eq!(count(4), fc);
        assert_eq!(
            (fc.n, fc.links_of(0, 0), fc.cooc_of(0, 0)),
            (1 << 32, 1 << 32, 1 << 32)
        );
        assert_eq!(
            (fc.src_freq[0], fc.tgt_freq[0], fc.n_links()),
            (1 << 32, 1 << 32, 1 << 32)
        );
        assert!(fc
            .lexicon(FeedbackScore::Lp)
            .unwrap_err()
            .contains("exceeds"));
        // u64 sums: an addition past the maximum is recorded, in either order of additions.
        for order in [[u64::MAX - 5, 10], [10, u64::MAX - 5]] {
            let (a, over) = (AtomicU64::new(0), AtomicBool::new(false));
            for v in order {
                add_checked(&a, v, &over);
            }
            assert!(over.into_inner(), "{order:?}");
        }
        let (a, over) = (AtomicU64::new(0), AtomicBool::new(false));
        add_checked(&a, u64::MAX - 5, &over);
        add_checked(&a, 5, &over);
        assert!(!over.into_inner());
        assert_eq!(a.into_inner(), u64::MAX);
    }

    #[test]
    fn parse_scores() {
        assert_eq!("lp".parse::<FeedbackScore>().unwrap(), FeedbackScore::Lp);
        assert_eq!(
            "lpd".parse::<FeedbackScore>().unwrap(),
            FeedbackScore::Lpd(0.9)
        );
        assert_eq!(
            "lpd:0.5".parse::<FeedbackScore>().unwrap(),
            FeedbackScore::Lpd(0.5)
        );
        assert!("lpd:-1".parse::<FeedbackScore>().is_err());
        assert!("llr".parse::<FeedbackScore>().is_err());
    }

    /// Serial reference: every count straight from its definition, with hash maps.
    fn naive(
        s: &[Vec<u32>],
        t: &[Vec<u32>],
        w: &[u32],
        l: &[Vec<Link>],
        n_src: usize,
        n_tgt: usize,
    ) -> FeedbackCounts {
        use std::collections::BTreeMap;
        let mut links: BTreeMap<(u32, u32), u64> = BTreeMap::new();
        let (mut sf, mut tf) = (vec![0u64; n_src], vec![0u64; n_tgt]);
        for p in 0..s.len() {
            for &(i, j) in &l[p] {
                *links
                    .entry((s[p][i as usize], t[p][j as usize]))
                    .or_insert(0) += u64::from(w[p]);
            }
            for &x in &s[p] {
                sf[x as usize] += u64::from(w[p]);
            }
            for &y in &t[p] {
                tf[y as usize] += u64::from(w[p]);
            }
        }
        let mut row_ptr = vec![0u64; n_src + 1];
        let (mut cols, mut lk, mut cooc) = (Vec::new(), Vec::new(), Vec::new());
        for (&(a, b), &c) in &links {
            row_ptr[a as usize + 1] += 1;
            cols.push(b);
            lk.push(c);
            let mut co = 0;
            for p in 0..s.len() {
                let ka = s[p].iter().filter(|&&x| x == a).count() as u64;
                let kb = t[p].iter().filter(|&&y| y == b).count() as u64;
                if ka > 0 && kb > 0 {
                    co += u64::from(w[p]) * ka.max(kb);
                }
            }
            cooc.push(co);
        }
        for k in 0..n_src {
            row_ptr[k + 1] += row_ptr[k];
        }
        FeedbackCounts {
            n: w.iter().map(|&x| u64::from(x)).sum(),
            row_ptr,
            cols,
            links: lk,
            cooc,
            src_freq: sf,
            tgt_freq: tf,
        }
    }

    #[test]
    fn identical_at_any_thread_count() {
        // A pseudo-random corpus of 9000 pairs (more than one chunk and block) with random links.
        let mut x = 12345u64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let (mut s, mut t, mut w, mut l) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..9000 {
            let ls = 1 + next(12) as usize;
            let lt = 1 + next(12) as usize;
            let a: Vec<u32> = (0..ls).map(|_| next(40) as u32).collect();
            let b: Vec<u32> = (0..lt).map(|_| next(50) as u32).collect();
            let mut links: Vec<Link> = (0..next(8))
                .map(|_| (next(ls as u64) as u16, next(lt as u64) as u16))
                .collect();
            links.sort_unstable();
            links.dedup();
            s.push(a);
            t.push(b);
            w.push(1 + next(3) as u32);
            l.push(links);
        }
        let al = joint(&l);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    FeedbackCounts::count(
                        9000,
                        |p| (&s[p][..], &t[p][..]),
                        |p| w[p],
                        &al,
                        Selection::Joint,
                        40,
                        50,
                    )
                    .unwrap()
                })
        };
        let one = run(1);
        assert!(one.n_pairs() > 100);
        assert_eq!(one, naive(&s, &t, &w, &l, 40, 50));
        for th in [2, 4, 7] {
            assert_eq!(run(th), one);
        }
        assert_eq!(
            run(1).lexicon(FeedbackScore::Lpd(0.9)).unwrap().scores(),
            run(5).lexicon(FeedbackScore::Lpd(0.9)).unwrap().scores()
        );
    }
}
