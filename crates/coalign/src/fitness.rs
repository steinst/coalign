//! Link-fitness signals (experiment E12): score terms applied to a sentence pair's
//! word-level score matrix before any solver sees it.
//!
//! [`FitnessSource`] wraps a [`ScoreSource`] (the association lexicon, or the feedback round's
//! LP/LPd lexicon) and rewrites the matrix it fills with a list of [`Term`]s, in the order
//! given. Because it is itself a `ScoreSource`, every solver (Max-θ, threshold-all, greedy,
//! Moore) and both passes of a feedback run can use it, and an
//! [`crate::aggregate::WordSource`] turns it into an `EvidenceSource`. When the pipeline
//! 2D-normalises, it does so after the terms.
//!
//! Terms (`name:value` on the command line):
//! - **association beside LPd** (arm 0; needs the association lexicon `assoc`):
//!   - `backoff:B`: cells the inner source leaves at 0 get `B · A(i, j)`, where `A` is the
//!     2D-normalised association matrix of the pair;
//!   - `mix:M`: every cell becomes `(1 − M) · v + M · A(i, j)`.
//! - **competition / explaining away**:
//!   - `recip:B`: a cell `> 0` that is a maximum of both its row and its column is multiplied
//!     by `1 + B` (reciprocal-best bonus);
//!   - `hub:G`: `max(0, v − G · (r̄ᵢ + c̄ⱼ) / 2)`, with `r̄ᵢ`, `c̄ⱼ` the mean of row `i` and
//!     column `j` (a sentence-level CSLS-style hubness penalty: a word that matches everything
//!     has a high mean);
//!   - `sinkhorn:N[:NU]`: `N` Sinkhorn iterations towards a doubly stochastic matrix with a
//!     NULL row and column (each NULL cell starts at `NU` times the mean positive cell, default
//!     `NU = 1`), symmetrised as the geometric mean of the row-first and column-first runs;
//!     values end in `[0, 1]`, zeros stay zero.
//! - **position**:
//!   - `diag:L`: `v · exp(−L · |(i+½)/l − (j+½)/m|)` (fast_align's diagonal prior; a tiny
//!     `L` is a positional tie rule: of equal cells, the one nearer the diagonal wins);
//!   - `reldist:L`: `v · (P(d) / max P)^L`, with `P` the distribution of the relative
//!     displacement `d = (j+½)/m − (i+½)/l` learned from first-pass links ([`RelDist`]).
//! - **neighbour coherence**: `nbr:W`: `v + W · max(diag, anti)`, where `diag` is the mean of
//!   the cells at `(i−1, j−1)` and `(i+1, j+1)` and `anti` that of `(i−1, j+1)` and
//!   `(i+1, j−1)` (outside the matrix: 0), from the matrix before this term.
//! - **orthography**: `ortho:W`: `v + W · sim(eᵢ, fⱼ)`, where `sim` is 1 for identical
//!   (lower-cased) words and otherwise `1 − lev / max_len` of the lower-cased character
//!   sequences when both have at least 4 characters and that value is at least 0.5, else 0.
//! - **context similarity**: `ctx:W`: `v + W · sim(eᵢ, fⱼ)`, second-order association learned
//!   from links over a corpus ([`ContextSim`]).
//! - **word classes**: `cls:W`: `v + W · rate(class(eᵢ), class(fⱼ))`, the class-pair link rate
//!   ([`crate::classes::ClassPairs`]; classes from `coalign classes`).
//! - **cross-environment agreement**: `agree:W`: `v + W · votes / n`, the share of `n` other
//!   alignments of the same text that contain the link ([`Votes`]).
//! - **description length**: `mdl:W`: `max(0, v + W · tanh(Δ / 4))`, `Δ` the bits a link saves against
//!   NULL, net of the link's own cost ([`Mdl`]).
//!
//! The combined fitness ([`LogLinear`], `--loglinear`) computes features from the
//! same inner matrix and sums their weighted log-scores: `lpd`, `assoc`, `nbr`, `cls`, `ctx`,
//! `mdl`, `pos`, `stem` (the feedback score over stem
//! classes, [`crate::stems`], with a frequency back-off, [`StemFeature`]), `fert` (the
//! probability that a type is linked at all, [`Fert`]), `jump` (class-conditioned jumps,
//! [`Jump`]) and `mdlr` (MDL bits against the best rival, [`mdl_rival`]).
//!
//! The learned terms (`reldist`, `ctx`, `cls`, `mdl`) are estimated from links over a corpus:
//! the first-pass links of a feedback run, or `align --signal-links`.
//!
//! Every term is a pure function of the pair's matrix, the word ids or strings and what was
//! learned (sequentially, or by order-independent integer sums), so the result does not depend
//! on the thread count. Every term except `reldist` (whose `d` changes sign) is symmetric under
//! swapping the sides: the term on the transposed matrix is the transposed result, bit for bit
//! (see the tests); `reldist`, `ctx`, `cls` and `mdl` are symmetric when learned from the
//! swapped corpus and links, `agree` with the swapped votes.

use std::fmt;
use std::str::FromStr;

use crate::classes::ClassPairs;
use crate::matrix::{normalize_2d, FillScratch, ScoreMatrix, ScoreSource, SumScratch};
use crate::pipeline::Alignments;

/// One fitness term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Term {
    Backoff(f32),
    Mix(f32),
    Recip(f32),
    Hub(f32),
    Sinkhorn { iters: u32, nu: f32 },
    Diag(f32),
    RelDist(f32),
    Nbr(f32),
    Ortho(f32),
    Ctx(f32),
    Cls(f32),
    Agree(f32),
    Mdl(f32),
}

impl Term {
    /// Whether the term needs the association lexicon.
    pub fn needs_assoc(&self) -> bool {
        matches!(self, Term::Backoff(_) | Term::Mix(_))
    }
    /// Whether the term needs a learned [`RelDist`].
    pub fn needs_reldist(&self) -> bool {
        matches!(self, Term::RelDist(_))
    }
    /// Whether the term needs a learned [`ContextSim`].
    pub fn needs_ctx(&self) -> bool {
        matches!(self, Term::Ctx(_))
    }
    /// Whether the term needs learned [`ClassPairs`].
    pub fn needs_classes(&self) -> bool {
        matches!(self, Term::Cls(_))
    }
    /// Whether the term needs [`Votes`].
    pub fn needs_votes(&self) -> bool {
        matches!(self, Term::Agree(_))
    }
    /// Whether the term needs a learned [`Mdl`].
    pub fn needs_mdl(&self) -> bool {
        matches!(self, Term::Mdl(_))
    }
    /// Whether the term is learned from links (first-pass or `--signal-links`).
    pub fn needs_links(&self) -> bool {
        self.needs_reldist() || self.needs_ctx() || self.needs_classes() || self.needs_mdl()
    }
    /// Whether the term needs the word strings.
    pub fn needs_words(&self) -> bool {
        matches!(self, Term::Ortho(_))
    }
    /// Whether the term needs nothing but the matrix and its shape, so that it also applies to
    /// a unit-level matrix (unit positions) or to hybrid evidence after aggregation:
    /// `recip`, `hub`, `sinkhorn` and `diag`.
    pub fn matrix_only(&self) -> bool {
        matches!(
            self,
            Term::Recip(_) | Term::Hub(_) | Term::Sinkhorn { .. } | Term::Diag(_)
        )
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Backoff(x) => write!(f, "backoff:{x}"),
            Term::Mix(x) => write!(f, "mix:{x}"),
            Term::Recip(x) => write!(f, "recip:{x}"),
            Term::Hub(x) => write!(f, "hub:{x}"),
            Term::Sinkhorn { iters, nu } => write!(f, "sinkhorn:{iters}:{nu}"),
            Term::Diag(x) => write!(f, "diag:{x}"),
            Term::RelDist(x) => write!(f, "reldist:{x}"),
            Term::Nbr(x) => write!(f, "nbr:{x}"),
            Term::Ortho(x) => write!(f, "ortho:{x}"),
            Term::Ctx(x) => write!(f, "ctx:{x}"),
            Term::Cls(x) => write!(f, "cls:{x}"),
            Term::Agree(x) => write!(f, "agree:{x}"),
            Term::Mdl(x) => write!(f, "mdl:{x}"),
        }
    }
}

impl FromStr for Term {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let mut parts = s.split(':');
        let name = parts.next().unwrap_or("");
        let vals: Vec<&str> = parts.collect();
        let num = |k: usize| -> Result<f32, String> {
            let v = vals
                .get(k)
                .ok_or_else(|| format!("fitness term {s:?} needs a value (NAME:VALUE)"))?;
            let x: f32 = v
                .parse()
                .map_err(|_| format!("fitness term {s:?}: {v:?} is not a number"))?;
            if !(x.is_finite() && x >= 0.0) {
                return Err(format!(
                    "fitness term {s:?}: the value must be finite and >= 0"
                ));
            }
            Ok(x)
        };
        let arity = |n: usize| -> Result<(), String> {
            if vals.len() > n {
                Err(format!("fitness term {s:?}: too many values"))
            } else {
                Ok(())
            }
        };
        let t = match name {
            "backoff" => Term::Backoff(num(0)?),
            "mix" => {
                let m = num(0)?;
                if m > 1.0 {
                    return Err(format!("fitness term {s:?}: mix weight must be <= 1"));
                }
                Term::Mix(m)
            }
            "recip" => Term::Recip(num(0)?),
            "hub" => Term::Hub(num(0)?),
            "sinkhorn" => {
                arity(2)?;
                let n = num(0)?;
                if n.fract() != 0.0 || n > 1000.0 {
                    return Err(format!(
                        "fitness term {s:?}: iterations must be a whole number <= 1000"
                    ));
                }
                let nu = if vals.len() > 1 { num(1)? } else { 1.0 };
                return Ok(Term::Sinkhorn {
                    iters: n as u32,
                    nu,
                });
            }
            "diag" => Term::Diag(num(0)?),
            "reldist" => Term::RelDist(num(0)?),
            "nbr" => Term::Nbr(num(0)?),
            "ortho" => Term::Ortho(num(0)?),
            "ctx" => Term::Ctx(num(0)?),
            "cls" => Term::Cls(num(0)?),
            "agree" => Term::Agree(num(0)?),
            "mdl" => Term::Mdl(num(0)?),
            _ => {
                return Err(format!(
                    "unknown fitness term {s:?} (backoff, mix, recip, hub, sinkhorn, diag, \
                     reldist, nbr, ortho, ctx, cls, agree, mdl)"
                ))
            }
        };
        arity(1)?;
        Ok(t)
    }
}

// ---------------------------------------------------------------------------------------------
// The learned relative-displacement distribution

/// Number of bins of [`RelDist`] over `d ∈ (−1, 1)`: odd, centred on `d = 0`, so that
/// `bin(−d)` mirrors `bin(d)` exactly.
pub const RELDIST_BINS: usize = 41;

/// The distribution of the relative displacement `d = (j+½)/m − (i+½)/l` of links, in
/// [`RELDIST_BINS`] equal bins over `(−1, 1)` (the centre bin holds `|d| < 1/40`),
/// add-one smoothed.
#[derive(Clone, Debug, PartialEq)]
pub struct RelDist {
    /// Link counts per bin.
    pub counts: Vec<u64>,
    /// `(P(bin) / max P)` per bin.
    ratio: Vec<f64>,
}

fn rel_bin(i: usize, j: usize, l: usize, m: usize) -> usize {
    let d = (j as f64 + 0.5) / m as f64 - (i as f64 + 0.5) / l as f64;
    let c = RELDIST_BINS / 2;
    let k = ((d.abs() * c as f64 + 0.5) as usize).min(c);
    if d < 0.0 {
        c - k
    } else {
        c + k
    }
}

impl RelDist {
    /// From link counts per bin.
    pub fn from_counts(counts: Vec<u64>) -> RelDist {
        assert_eq!(counts.len(), RELDIST_BINS);
        let max = counts.iter().copied().max().unwrap_or(0) + 1;
        let ratio = counts
            .iter()
            .map(|&c| (c + 1) as f64 / max as f64)
            .collect();
        RelDist { counts, ratio }
    }

    /// Learn from the links `sel` of `al` over pairs `0..n` (`lens(p)` = sentence lengths).
    /// A sequential integer count, so the same at any thread count.
    pub fn learn(
        al: &Alignments,
        sel: crate::pipeline::Selection,
        n: usize,
        lens: impl Fn(usize) -> (usize, usize),
    ) -> RelDist {
        let mut counts = vec![0u64; RELDIST_BINS];
        let mut ss = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        for p in 0..n {
            let (l, m) = lens(p);
            al.select(p, l, m, sel, &mut ss, &mut buf);
            for &(i, j) in &buf {
                counts[rel_bin(i as usize, j as usize, l, m)] += 1;
            }
        }
        RelDist::from_counts(counts)
    }

    /// `P(bin(i, j)) / max P`.
    pub fn ratio(&self, i: usize, j: usize, l: usize, m: usize) -> f64 {
        self.ratio[rel_bin(i, j, l, m)]
    }
}

// ---------------------------------------------------------------------------------------------
// Context similarity (second-order association)

/// Context window of [`ContextSim`]: the words at distance 1..=`CTX_WINDOW` on each side.
pub const CTX_WINDOW: usize = 2;
/// [`ContextSim`] reads at most this many occurrences of a word type (the first ones, in
/// corpus order), so that frequent types cost no more than rare ones.
pub const CTX_MAX_OCC: usize = 100;

/// A sparse weighted vector over word types, sorted by type, with its Euclidean norm.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseVec {
    pub entries: Vec<(u32, f64)>,
    norm: f64,
}

impl SparseVec {
    /// From a list of type ids with repetitions: each type's count times `weight(type)`.
    pub fn from_ids(mut ids: Vec<u32>, weight: impl Fn(u32) -> f64) -> SparseVec {
        ids.sort_unstable();
        let mut counts: Vec<(u32, u32)> = Vec::new();
        for id in ids {
            match counts.last_mut() {
                Some((t, c)) if *t == id => *c += 1,
                _ => counts.push((id, 1)),
            }
        }
        let entries: Vec<(u32, f64)> = counts
            .into_iter()
            .map(|(t, c)| (t, c as f64 * weight(t)))
            .filter(|&(_, w)| w > 0.0)
            .collect();
        let norm = entries.iter().map(|&(_, w)| w * w).sum::<f64>().sqrt();
        SparseVec { entries, norm }
    }

    /// Cosine similarity; 0 when either is empty. Symmetric bit for bit (the dot product is
    /// accumulated in ascending type order, whichever argument comes first).
    pub fn cos(&self, o: &SparseVec) -> f64 {
        if self.norm == 0.0 || o.norm == 0.0 {
            return 0.0;
        }
        let (a, b) = (&self.entries, &o.entries);
        let (mut x, mut y, mut dot) = (0, 0, 0.0f64);
        while x < a.len() && y < b.len() {
            match a[x].0.cmp(&b[y].0) {
                std::cmp::Ordering::Less => x += 1,
                std::cmp::Ordering::Greater => y += 1,
                std::cmp::Ordering::Equal => {
                    dot += a[x].1 * b[y].1;
                    x += 1;
                    y += 1;
                }
            }
        }
        dot / (self.norm * o.norm)
    }
}

/// Inverse document frequency `ln(n / df)` per type (0 for a type with `df` 0 or `df ≥ n`),
/// the context-word weight of [`ContextSim`].
pub fn idf(df: &[u32], n: u32) -> Vec<f64> {
    df.iter()
        .map(|&d| {
            if d == 0 || d >= n {
                0.0
            } else {
                (n as f64 / d as f64).ln()
            }
        })
        .collect()
}

/// Context vectors of one word type: `own`, the words of its own language within the window
/// of its occurrences, and `trans`, the words of the other language linked to those.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CtxVecs {
    pub own: SparseVec,
    pub trans: SparseVec,
}

/// Second-order association (Rapp-style context similarity, signal 6), learned from
/// a corpus and links over it, for the word types of the text being aligned:
/// `sim(e, f) = ½ (cos(trans(e), own(f)) + cos(own(e), trans(f)))`: how well the linked
/// translations of `e`'s context words match `f`'s context words, and the other way round.
/// Context words are weighted by their [`idf`], so that frequent function words, which occur
/// in every context, do not make every pair similar.
/// Symmetric under swapping the sides (learned from the swapped corpus and links).
#[derive(Clone, Debug, Default)]
pub struct ContextSim {
    pub src: Vec<Option<CtxVecs>>,
    pub tgt: Vec<Option<CtxVecs>>,
    /// Similarities of the type pairs of the aligned text, sorted by pair.
    cache: Vec<((u32, u32), f32)>,
}

impl ContextSim {
    /// Learn the vectors of the types flagged in `need_src` / `need_tgt` (indexed by type id)
    /// from the links `sel` of `al` over pairs `0..n`, with context-word weights `idf_src` /
    /// `idf_tgt` (indexed by type id; missing: 0). A sequential scan, so the same at any thread
    /// count.
    #[allow(clippy::too_many_arguments)]
    pub fn learn<'a>(
        al: &Alignments,
        sel: crate::pipeline::Selection,
        n: usize,
        pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
        need_src: &[bool],
        need_tgt: &[bool],
        idf_src: &[f64],
        idf_tgt: &[f64],
    ) -> ContextSim {
        let mut occ_s = vec![0usize; need_src.len()];
        let mut occ_t = vec![0usize; need_tgt.len()];
        let mut acc_s: Vec<(Vec<u32>, Vec<u32>)> = vec![Default::default(); need_src.len()];
        let mut acc_t: Vec<(Vec<u32>, Vec<u32>)> = vec![Default::default(); need_tgt.len()];
        let mut ss = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        // links per position, as (offsets, partners), for each side
        let (mut s_off, mut s_to) = (Vec::new(), Vec::new());
        let (mut t_off, mut t_to) = (Vec::new(), Vec::new());
        let want = |need: &[bool], occ: &[usize], w: u32| {
            need.get(w as usize).copied().unwrap_or(false) && occ[w as usize] < CTX_MAX_OCC
        };
        for p in 0..n {
            let (src, tgt) = pair(p);
            let (l, m) = (src.len(), tgt.len());
            let hit_s = src.iter().any(|&w| want(need_src, &occ_s, w));
            let hit_t = tgt.iter().any(|&w| want(need_tgt, &occ_t, w));
            if !hit_s && !hit_t {
                continue;
            }
            al.select(p, l, m, sel, &mut ss, &mut buf);
            partners(l, &buf, false, &mut s_off, &mut s_to);
            partners(m, &buf, true, &mut t_off, &mut t_to);
            let side = |own: &[u32],
                        other: &[u32],
                        off: &[usize],
                        to: &[u32],
                        need: &[bool],
                        occ: &mut [usize],
                        acc: &mut [(Vec<u32>, Vec<u32>)]| {
                let len = own.len();
                for (i, &w) in own.iter().enumerate() {
                    if !want(need, occ, w) {
                        continue;
                    }
                    occ[w as usize] += 1;
                    let a = &mut acc[w as usize];
                    let lo = i.saturating_sub(CTX_WINDOW);
                    let hi = (i + CTX_WINDOW).min(len - 1);
                    for k in lo..=hi {
                        if k == i {
                            continue;
                        }
                        a.0.push(own[k]);
                        for &j in &to[off[k]..off[k + 1]] {
                            a.1.push(other[j as usize]);
                        }
                    }
                }
            };
            side(src, tgt, &s_off, &s_to, need_src, &mut occ_s, &mut acc_s);
            side(tgt, src, &t_off, &t_to, need_tgt, &mut occ_t, &mut acc_t);
        }
        let w = |idf: &[f64], t: u32| idf.get(t as usize).copied().unwrap_or(0.0);
        let fin = |need: &[bool],
                   acc: Vec<(Vec<u32>, Vec<u32>)>,
                   own_idf: &[f64],
                   other_idf: &[f64]|
         -> Vec<Option<CtxVecs>> {
            acc.into_iter()
                .zip(need)
                .map(|((own, trans), &nd)| {
                    nd.then(|| CtxVecs {
                        own: SparseVec::from_ids(own, |t| w(own_idf, t)),
                        trans: SparseVec::from_ids(trans, |t| w(other_idf, t)),
                    })
                })
                .collect()
        };
        ContextSim {
            src: fin(need_src, acc_s, idf_src, idf_tgt),
            tgt: fin(need_tgt, acc_t, idf_tgt, idf_src),
            cache: Vec::new(),
        }
    }

    /// The similarity, computed from the vectors (the scalar reference of [`Self::sim`]).
    pub fn sim_direct(&self, e: u32, f: u32) -> f32 {
        match (
            self.src.get(e as usize).and_then(|x| x.as_ref()),
            self.tgt.get(f as usize).and_then(|x| x.as_ref()),
        ) {
            (Some(a), Some(b)) => (0.5 * (a.trans.cos(&b.own) + a.own.cos(&b.trans))) as f32,
            _ => 0.0,
        }
    }

    /// Precompute the similarity of every type pair of the sentence pairs `0..n` (in parallel;
    /// each value is a pure function of the vectors, so the cache is the same at any thread
    /// count).
    pub fn precompute<'a>(&mut self, n: usize, pair: impl Fn(usize) -> (&'a [u32], &'a [u32])) {
        use rayon::prelude::*;
        let mut keys: Vec<(u32, u32)> = Vec::new();
        for p in 0..n {
            let (src, tgt) = pair(p);
            for &e in src {
                for &f in tgt {
                    keys.push((e, f));
                }
            }
        }
        keys.par_sort_unstable();
        keys.dedup();
        self.cache = keys
            .par_iter()
            .map(|&(e, f)| ((e, f), self.sim_direct(e, f)))
            .collect();
    }

    /// The number of precomputed pairs and the mean of their similarities.
    pub fn cache_stats(&self) -> (usize, f64) {
        let n = self.cache.len();
        let sum: f64 = self.cache.iter().map(|&(_, v)| v as f64).sum();
        (n, if n > 0 { sum / n as f64 } else { 0.0 })
    }

    /// The similarity of `(e, f)`: from the cache when precomputed, else computed.
    pub fn sim(&self, e: u32, f: u32) -> f32 {
        match self.cache.binary_search_by(|(k, _)| k.cmp(&(e, f))) {
            Ok(x) => self.cache[x].1,
            Err(_) => self.sim_direct(e, f),
        }
    }
}

/// Partners of each position of one side (`tgt_side`: target positions) as CSR arrays.
fn partners(
    len: usize,
    links: &[(u32, u32)],
    tgt_side: bool,
    off: &mut Vec<usize>,
    to: &mut Vec<u32>,
) {
    off.clear();
    off.resize(len + 1, 0);
    for &(i, j) in links {
        let k = if tgt_side { j } else { i } as usize;
        off[k + 1] += 1;
    }
    for k in 0..len {
        off[k + 1] += off[k];
    }
    to.clear();
    to.resize(links.len(), 0);
    let mut fill = off.clone();
    let mut sorted: Vec<(u32, u32)> = links.to_vec();
    if tgt_side {
        sorted.sort_unstable_by_key(|&(i, j)| (j, i));
    }
    for (i, j) in sorted {
        let (k, v) = if tgt_side { (j, i) } else { (i, j) };
        to[fill[k as usize]] = v;
        fill[k as usize] += 1;
    }
}

/// Everything the learned terms need, learned once per run.
#[derive(Default)]
pub struct Learned {
    pub reldist: Option<RelDist>,
    pub ctx: Option<ContextSim>,
    pub classes: Option<ClassPairs>,
    pub votes: Option<Votes>,
    pub mdl: Option<Mdl>,
    pub fert: Option<Fert>,
    pub jump: Option<Jump>,
}

/// Description length : the bits saved by encoding a word through a link
/// instead of as a NULL-generated word, in one currency with the cost of the link itself.
/// From links over a corpus: `links(e, f)`, `nl(e)` (links of type `e`), `u(e)` (tokens of `e`
/// without a link) and their totals. For target word `f` linked to source word `e` in a
/// sentence pair with `l` source words,
/// `Δ_f = log₂ P(f | e) − log₂ P(f | NULL) − log₂(l + 1)`, where
/// `P(f | e) = (links(e, f) + p(f)) / (nl(e) + 1)`, `P(f | NULL) = (u(f) + p(f)) / (U + 1)`,
/// `p(f)` the add-one unigram probability of `f`, and `log₂(l + 1)` the bits of the pointer to
/// the linked position (one of `l` words or NULL). `Δ_e` is the same from the other side. The
/// term uses `Δ = ½ (Δ_f + Δ_e)`, so it is symmetric under swapping the sides. Fertility above
/// one is not priced (the solvers it is used with link one-to-one).
#[derive(Clone, Debug, Default)]
pub struct Mdl {
    /// `log₂ P(f | e) − log₂ P(f | NULL)` and `log₂ P(e | f) − log₂ P(e | NULL)` of the type
    /// pairs of the aligned text, sorted by pair.
    pairs: Vec<((u32, u32), (f64, f64))>,
}

/// Per-type counts of one side for [`Mdl`].
struct MdlSide {
    tokens: Vec<u64>,
    links: Vec<u64>,
    unlinked: Vec<u64>,
    n_tokens: u64,
    n_unlinked: u64,
}

impl MdlSide {
    fn new(v: usize) -> MdlSide {
        MdlSide {
            tokens: vec![0; v],
            links: vec![0; v],
            unlinked: vec![0; v],
            n_tokens: 0,
            n_unlinked: 0,
        }
    }
    fn unigram(&self, w: u32) -> f64 {
        let c = self.tokens.get(w as usize).copied().unwrap_or(0);
        (c as f64 + 1.0) / (self.n_tokens as f64 + self.tokens.len() as f64)
    }
    fn get(v: &[u64], w: u32) -> f64 {
        v.get(w as usize).copied().unwrap_or(0) as f64
    }
    /// `log₂ P(w | partner) − log₂ P(w | NULL)` for `links` links of the pair, the partner
    /// side's link total `nl`.
    fn gain(&self, w: u32, links: u64, nl: f64) -> f64 {
        let p = self.unigram(w);
        let given = (links as f64 + p) / (nl + 1.0);
        let null = (Self::get(&self.unlinked, w) + p) / (self.n_unlinked as f64 + 1.0);
        given.log2() - null.log2()
    }
}

impl Mdl {
    /// Learn from the links `sel` of `al` over pairs `0..n` of a corpus with `vs`, `vt` types,
    /// for the type pairs of the `na` pairs of the aligned text (`apair`). Sequential integer
    /// counts, so the same at any thread count.
    #[allow(clippy::too_many_arguments)]
    pub fn learn<'a, 'b>(
        al: &Alignments,
        sel: crate::pipeline::Selection,
        n: usize,
        pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
        vs: usize,
        vt: usize,
        na: usize,
        apair: impl Fn(usize) -> (&'b [u32], &'b [u32]),
    ) -> Mdl {
        let mut keys: Vec<(u32, u32)> = Vec::new();
        for p in 0..na {
            let (s, t) = apair(p);
            for &e in s {
                for &f in t {
                    keys.push((e, f));
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();
        let mut pl = vec![0u64; keys.len()];
        let (mut ss_, mut ts_) = (MdlSide::new(vs), MdlSide::new(vt));
        let mut sc = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        let (mut ls, mut lt) = (Vec::new(), Vec::new());
        for p in 0..n {
            let (s, t) = pair(p);
            al.select(p, s.len(), t.len(), sel, &mut sc, &mut buf);
            ls.clear();
            ls.resize(s.len(), false);
            lt.clear();
            lt.resize(t.len(), false);
            for &(i, j) in &buf {
                let (e, f) = (s[i as usize], t[j as usize]);
                ls[i as usize] = true;
                lt[j as usize] = true;
                if let Some(x) = ss_.links.get_mut(e as usize) {
                    *x += 1;
                }
                if let Some(x) = ts_.links.get_mut(f as usize) {
                    *x += 1;
                }
                if let Ok(k) = keys.binary_search(&(e, f)) {
                    pl[k] += 1;
                }
            }
            for (side, ws, linked) in [(&mut ss_, s, &ls), (&mut ts_, t, &lt)] {
                for (&w, &lk) in ws.iter().zip(linked.iter()) {
                    side.n_tokens += 1;
                    if let Some(x) = side.tokens.get_mut(w as usize) {
                        *x += 1;
                    }
                    if !lk {
                        side.n_unlinked += 1;
                        if let Some(x) = side.unlinked.get_mut(w as usize) {
                            *x += 1;
                        }
                    }
                }
            }
        }
        let pairs = keys
            .into_iter()
            .zip(pl)
            .map(|((e, f), k)| {
                let gf = ts_.gain(f, k, MdlSide::get(&ss_.links, e));
                let ge = ss_.gain(e, k, MdlSide::get(&ts_.links, f));
                ((e, f), (gf, ge))
            })
            .collect();
        Mdl { pairs }
    }

    /// `(log₂ P(f | e) − log₂ P(f | NULL), log₂ P(e | f) − log₂ P(e | NULL))` of the pair;
    /// `None` when the pair was not learned.
    pub fn gains(&self, e: u32, f: u32) -> Option<(f64, f64)> {
        let k = self.pairs.binary_search_by(|(k, _)| k.cmp(&(e, f))).ok()?;
        Some(self.pairs[k].1)
    }

    /// `Δ` (bits) of the pair `(e, f)` in a sentence pair of lengths `l`, `m`; `None` when the
    /// pair was not learned.
    pub fn delta(&self, e: u32, f: u32, l: usize, m: usize) -> Option<f64> {
        let k = self.pairs.binary_search_by(|(k, _)| k.cmp(&(e, f))).ok()?;
        let (gf, ge) = self.pairs[k].1;
        let df = gf - ((l + 1) as f64).log2();
        let de = ge - ((m + 1) as f64).log2();
        Some(0.5 * (df + de))
    }
}

/// `mdl:W`: `max(0, v + W · tanh(Δ / 4))` ([`Mdl`]; a 4-bit saving moves a cell by `0.76 W`;
/// clipped at 0 like `hub`, since scores are non-negative).
pub fn mdl(src: &[u32], tgt: &[u32], v: &mut [f32], w: f32, md: &Mdl) {
    let (l, m) = (src.len(), tgt.len());
    for (i, &e) in src.iter().enumerate() {
        for (j, &f) in tgt.iter().enumerate() {
            if let Some(d) = md.delta(e, f, l, m) {
                let x = &mut v[i * m + j];
                *x = (*x as f64 + w as f64 * (d / 4.0).tanh()).max(0.0) as f32;
            }
        }
    }
}

/// Cross-environment agreement : for each sentence pair of the aligned
/// text, how many of `n_env` alignments of it (other directions, granularities, thresholds:
/// `align --vote-links`) contain each link. Sentence pairs are found by their content (the
/// token ids of both sides), so the votes reach the matrix through [`ScoreSource::fill`]; two
/// identical sentence pairs share the votes of the first.
#[derive(Clone, Debug, Default)]
pub struct Votes {
    pub n_env: usize,
    index: std::collections::HashMap<u64, Vec<usize>>,
    sents: Vec<(Vec<u32>, Vec<u32>, Vec<u16>)>,
}

fn content_hash(src: &[u32], tgt: &[u32]) -> u64 {
    // FNV-1a over both sides and their lengths (fixed, so the same in every run).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u32| {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(src.len() as u32);
    src.iter().for_each(|&x| eat(x));
    eat(tgt.len() as u32);
    tgt.iter().for_each(|&x| eat(x));
    h
}

impl Votes {
    /// From `n` sentence pairs and, per environment, the links of each pair
    /// (`links(env, p)`; invalid positions are an error of the caller).
    pub fn new<'a>(
        n: usize,
        pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
        n_env: usize,
        links: impl Fn(usize, usize) -> Vec<(u32, u32)>,
    ) -> Votes {
        let mut v = Votes {
            n_env,
            ..Default::default()
        };
        for p in 0..n {
            let (s, t) = pair(p);
            let h = content_hash(s, t);
            if v.find(s, t).is_some() {
                continue;
            }
            let m = t.len();
            let mut cnt = vec![0u16; s.len() * m];
            for env in 0..n_env {
                let mut ls = links(env, p);
                ls.sort_unstable();
                ls.dedup();
                for (i, j) in ls {
                    cnt[i as usize * m + j as usize] += 1;
                }
            }
            v.index.entry(h).or_default().push(v.sents.len());
            v.sents.push((s.to_vec(), t.to_vec(), cnt));
        }
        v
    }

    fn find(&self, src: &[u32], tgt: &[u32]) -> Option<&[u16]> {
        self.index
            .get(&content_hash(src, tgt))?
            .iter()
            .map(|&k| &self.sents[k])
            .find(|(s, t, _)| s == src && t == tgt)
            .map(|(_, _, c)| &c[..])
    }

    /// Votes of the sentence pair's cells (row-major), if the pair is known.
    pub fn of(&self, src: &[u32], tgt: &[u32]) -> Option<&[u16]> {
        self.find(src, tgt)
    }
}

/// `agree:W`: `v + W · votes / n_env`.
pub fn agree(src: &[u32], tgt: &[u32], v: &mut [f32], w: f32, votes: &Votes) {
    if votes.n_env == 0 {
        return;
    }
    if let Some(c) = votes.of(src, tgt) {
        let n = votes.n_env as f64;
        for (x, &k) in v.iter_mut().zip(c) {
            if k > 0 {
                *x = (*x as f64 + w as f64 * k as f64 / n) as f32;
            }
        }
    }
}

/// `cls:W`: `v + W · rate(class(e), class(f))` ([`ClassPairs`]).
pub fn cls(src: &[u32], tgt: &[u32], v: &mut [f32], w: f32, cp: &ClassPairs) {
    let m = tgt.len();
    for (i, &e) in src.iter().enumerate() {
        for (j, &f) in tgt.iter().enumerate() {
            let r = cp.rate(e, f);
            if r > 0.0 {
                let x = &mut v[i * m + j];
                *x = (*x as f64 + w as f64 * r as f64) as f32;
            }
        }
    }
}

/// `ctx:W`.
pub fn ctx(src: &[u32], tgt: &[u32], v: &mut [f32], w: f32, cs: &ContextSim) {
    let m = tgt.len();
    for (i, &e) in src.iter().enumerate() {
        for (j, &f) in tgt.iter().enumerate() {
            let sim = cs.sim(e, f);
            if sim > 0.0 {
                let x = &mut v[i * m + j];
                *x = (*x as f64 + w as f64 * sim as f64) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Orthographic similarity

/// Lower-cased characters of a word (bytes that are not UTF-8 count as one character each).
pub fn chars_lower(w: &[u8]) -> Vec<char> {
    match std::str::from_utf8(w) {
        Ok(s) => s.chars().flat_map(|c| c.to_lowercase()).collect(),
        Err(_) => w.iter().map(|&b| b as char).collect(),
    }
}

/// The orthographic similarity of [`Term::Ortho`].
pub fn ortho_sim(a: &[char], b: &[char]) -> f32 {
    if a == b {
        return 1.0;
    }
    if a.len() < 4 || b.len() < 4 {
        return 0.0;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (x, ca) in a.iter().enumerate() {
        cur[0] = x + 1;
        for (y, cb) in b.iter().enumerate() {
            let sub = prev[y] + usize::from(ca != cb);
            cur[y + 1] = sub.min(prev[y + 1] + 1).min(cur[y] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let lev = prev[b.len()];
    let s = 1.0 - lev as f64 / a.len().max(b.len()) as f64;
    if s >= 0.5 {
        s as f32
    } else {
        0.0
    }
}

/// Lower-cased character sequences of every word type, per side.
pub struct WordChars {
    pub src: Vec<Vec<char>>,
    pub tgt: Vec<Vec<char>>,
}

impl WordChars {
    /// From the two vocabularies.
    pub fn new(src: &swa_common::corpus::Vocab, tgt: &swa_common::corpus::Vocab) -> WordChars {
        let side =
            |v: &swa_common::corpus::Vocab| v.ids().map(|id| chars_lower(v.word(id))).collect();
        WordChars {
            src: side(src),
            tgt: side(tgt),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The terms on one matrix (row-major l × m)

/// Scratch for the terms.
#[derive(Default)]
pub struct TermScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    r: Vec<f64>,
    c: Vec<f64>,
    sums: SumScratch,
}

/// `backoff:B`: zero cells of `v` take `B · a` (`a` already 2D-normalised).
pub fn backoff(v: &mut [f32], a: &[f32], b: f32) {
    for (x, &y) in v.iter_mut().zip(a) {
        if *x == 0.0 {
            *x = b * y;
        }
    }
}

/// `mix:M`.
pub fn mix(v: &mut [f32], a: &[f32], mw: f32) {
    let (p, q) = (1.0 - mw as f64, mw as f64);
    for (x, &y) in v.iter_mut().zip(a) {
        *x = (p * *x as f64 + q * y as f64) as f32;
    }
}

/// `recip:B`.
pub fn recip(l: usize, m: usize, v: &mut [f32], b: f32, s: &mut TermScratch) {
    let (rmax, cmax) = (&mut s.a, &mut s.b);
    rmax.clear();
    rmax.resize(l, 0.0);
    cmax.clear();
    cmax.resize(m, 0.0);
    for i in 0..l {
        for j in 0..m {
            let x = v[i * m + j];
            rmax[i] = rmax[i].max(x);
            cmax[j] = cmax[j].max(x);
        }
    }
    let f = 1.0 + b;
    for i in 0..l {
        for j in 0..m {
            let x = &mut v[i * m + j];
            if *x > 0.0 && *x == rmax[i] && *x == cmax[j] {
                *x *= f;
            }
        }
    }
}

/// Row and column sums in f64, each accumulated in ascending index order.
fn sums(l: usize, m: usize, v: &[f32], r: &mut Vec<f64>, c: &mut Vec<f64>) {
    r.clear();
    r.resize(l, 0.0);
    c.clear();
    c.resize(m, 0.0);
    for i in 0..l {
        for j in 0..m {
            let x = v[i * m + j] as f64;
            r[i] += x;
            c[j] += x;
        }
    }
}

/// `hub:G`.
pub fn hub(l: usize, m: usize, v: &mut [f32], g: f32, s: &mut TermScratch) {
    sums(l, m, v, &mut s.r, &mut s.c);
    let g = g as f64;
    for i in 0..l {
        let ri = s.r[i] / m as f64;
        for j in 0..m {
            let cj = s.c[j] / l as f64;
            let x = &mut v[i * m + j];
            *x = (*x as f64 - g * 0.5 * (ri + cj)).max(0.0) as f32;
        }
    }
}

/// One alternating Sinkhorn run on `w` (l × m) with NULL column `nr` (per row) and NULL row
/// `nc` (per column); `row_first` picks the order.
fn sinkhorn_run(
    l: usize,
    m: usize,
    w: &mut [f64],
    nr: &mut [f64],
    nc: &mut [f64],
    iters: u32,
    row_first: bool,
) {
    let rows = |w: &mut [f64], nr: &mut [f64]| {
        for i in 0..l {
            let mut acc = nr[i];
            for j in 0..m {
                acc += w[i * m + j];
            }
            if acc > 0.0 {
                for j in 0..m {
                    w[i * m + j] /= acc;
                }
                nr[i] /= acc;
            }
        }
    };
    let cols = |w: &mut [f64], nc: &mut [f64]| {
        for j in 0..m {
            let mut acc = nc[j];
            for i in 0..l {
                acc += w[i * m + j];
            }
            if acc > 0.0 {
                for i in 0..l {
                    w[i * m + j] /= acc;
                }
                nc[j] /= acc;
            }
        }
    };
    for _ in 0..iters {
        if row_first {
            rows(w, nr);
            cols(w, nc);
        } else {
            cols(w, nc);
            rows(w, nr);
        }
    }
}

/// `sinkhorn:N:NU`.
pub fn sinkhorn(l: usize, m: usize, v: &mut [f32], iters: u32, nu: f32) {
    let (mut tot, mut cnt) = (0.0f64, 0usize);
    for &x in v.iter() {
        if x > 0.0 {
            tot += x as f64;
            cnt += 1;
        }
    }
    if cnt == 0 || iters == 0 {
        return;
    }
    let null = nu as f64 * tot / cnt as f64;
    let w0: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    let mut a = w0.clone();
    let (mut ar, mut ac) = (vec![null; l], vec![null; m]);
    sinkhorn_run(l, m, &mut a, &mut ar, &mut ac, iters, true);
    let mut b = w0;
    let (mut br, mut bc) = (vec![null; l], vec![null; m]);
    sinkhorn_run(l, m, &mut b, &mut br, &mut bc, iters, false);
    for ((x, &p), &q) in v.iter_mut().zip(&a).zip(&b) {
        *x = (p * q).sqrt() as f32;
    }
}

fn rel_dist(i: usize, j: usize, l: usize, m: usize) -> f64 {
    ((i as f64 + 0.5) / l as f64 - (j as f64 + 0.5) / m as f64).abs()
}

/// `diag:L`: every positive cell times `exp(−L·reldist(i, j))`.
///
/// The factors of sentence pairs up to [`DIAG_CACHE_LEN`] tokens a side are computed once per
/// `(L, l, m)` and cached for the process (`exp` was 8 % of the default's
/// CPU time). They are computed by the same expression as [`diag_direct`], so the result is
/// bitwise the same (tested).
pub fn diag(l: usize, m: usize, v: &mut [f32], lam: f32) {
    match diag_cache(lam) {
        Some(c) if l <= DIAG_CACHE_LEN && m <= DIAG_CACHE_LEN => {
            // The table of this `(L, l, m)` is built once, if the byte budget still has room
            // for it (otherwise this size is computed directly, the same expression).
            let f = c.tables[l * (DIAG_CACHE_LEN + 1) + m].get_or_init(|| {
                diag_reserve(l * m * std::mem::size_of::<f64>()).then(|| {
                    (0..l * m)
                        .map(|k| diag_factor(k / m, k % m, l, m, lam))
                        .collect()
                })
            });
            match f {
                Some(f) => {
                    for (x, &f) in v[..l * m].iter_mut().zip(f.iter()) {
                        if *x > 0.0 {
                            *x = (*x as f64 * f) as f32;
                        }
                    }
                }
                None => diag_direct(l, m, v, lam),
            }
        }
        _ => diag_direct(l, m, v, lam),
    }
}

/// Longest side (tokens) whose `diag` factors are cached; tables of all sizes up to it take at
/// most 35 MB per `L`.
pub const DIAG_CACHE_LEN: usize = 64;

/// The most bytes of factor tables the process keeps in all (the caches live as long as the
/// process). One `L` with every size up to [`DIAG_CACHE_LEN`] is 35 MB, so an ordinary run with
/// one prior is not affected; a process that meets many distinct `L` (a long-lived Python
/// session) stops caching beyond this and computes the rest directly (16 `L` took 528 MiB).
pub const DIAG_CACHE_BYTES: usize = 64 << 20;

/// Bytes of factor tables cached so far.
static DIAG_CACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Take `bytes` of the cache budget; false if it would exceed [`DIAG_CACHE_BYTES`].
fn diag_reserve(bytes: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let mut cur = DIAG_CACHED.load(Relaxed);
    loop {
        if cur + bytes > DIAG_CACHE_BYTES {
            return false;
        }
        match DIAG_CACHED.compare_exchange_weak(cur, cur + bytes, Relaxed, Relaxed) {
            Ok(_) => return true,
            Err(now) => cur = now,
        }
    }
}

/// Bytes of `diag` factor tables held by the process.
pub fn diag_cache_bytes() -> usize {
    DIAG_CACHED.load(std::sync::atomic::Ordering::Relaxed)
}

/// At most this many distinct `L` get a cache (beyond, `diag` computes directly).
const DIAG_CACHES: usize = 16;

/// The factor of cell `(i, j)` of an `l × m` matrix.
#[inline]
fn diag_factor(i: usize, j: usize, l: usize, m: usize, lam: f32) -> f64 {
    (-(lam as f64) * rel_dist(i, j, l, m)).exp()
}

/// Cached `diag` factors for one `L`: one lazily computed table per `(l, m)` (`None`: not
/// cached, the budget was spent).
struct DiagCache {
    lam_bits: u32,
    tables: Vec<std::sync::OnceLock<Option<Box<[f64]>>>>,
}

/// Times the registry's mutex was taken (a test counter: S3 was a lock per call for every `L`
/// beyond the sixteen).
static DIAG_REGISTRY_LOCKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The process-wide cache for `lam`, created on first use (`None` once [`DIAG_CACHES`] exist
/// and `lam` is not one of them).
///
/// The registry is a fixed array of atomic pointers, filled in order under a mutex and never
/// changed afterwards, so a lookup (hit or miss) reads at most [`DIAG_CACHES`] pointers without a
/// lock; the mutex is taken only to create a cache (S3: it was taken on every call with an `L`
/// beyond the sixteen, 73 ms against 3 ms for 500,000 calls on 32 threads).
fn diag_cache(lam: f32) -> Option<&'static DiagCache> {
    use std::sync::atomic::Ordering;
    use std::sync::{Mutex, OnceLock};
    static SLOTS: [OnceLock<&'static DiagCache>; DIAG_CACHES] =
        [const { OnceLock::new() }; DIAG_CACHES];
    static CREATE: Mutex<()> = Mutex::new(());
    let bits = lam.to_bits();
    // `Ok(cache or None)`: decided; `Err`: a free slot, `lam` may need a cache.
    let find = || {
        for slot in &SLOTS {
            match slot.get() {
                None => return Err(()),
                Some(c) if c.lam_bits == bits => return Ok(Some(*c)),
                Some(_) => {}
            }
        }
        Ok(None) // all slots taken, none is `lam`
    };
    if let Ok(found) = find() {
        return found;
    }
    DIAG_REGISTRY_LOCKS.fetch_add(1, Ordering::Relaxed);
    let _guard = CREATE.lock().unwrap_or_else(|e| e.into_inner());
    // Another thread may have created it meanwhile.
    if let Ok(found) = find() {
        return found;
    }
    let slot = SLOTS.iter().find(|s| s.get().is_none())?;
    let n = (DIAG_CACHE_LEN + 1) * (DIAG_CACHE_LEN + 1);
    let c: &'static DiagCache = Box::leak(Box::new(DiagCache {
        lam_bits: bits,
        tables: (0..n).map(|_| OnceLock::new()).collect(),
    }));
    slot.set(c).ok();
    Some(c)
}

/// Times [`diag`] took the cache registry's lock (test counter).
#[doc(hidden)]
pub fn diag_registry_locks() -> usize {
    DIAG_REGISTRY_LOCKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `diag:L` computed cell by cell (the implementation before ; the reference of
/// [`diag`]).
pub fn diag_direct(l: usize, m: usize, v: &mut [f32], lam: f32) {
    for i in 0..l {
        for j in 0..m {
            let x = &mut v[i * m + j];
            if *x > 0.0 {
                *x = (*x as f64 * (-(lam as f64) * rel_dist(i, j, l, m)).exp()) as f32;
            }
        }
    }
}

/// `reldist:L`.
pub fn reldist(l: usize, m: usize, v: &mut [f32], lam: f32, rd: &RelDist) {
    for i in 0..l {
        for j in 0..m {
            let x = &mut v[i * m + j];
            if *x > 0.0 {
                *x = (*x as f64 * rd.ratio(i, j, l, m).powf(lam as f64)) as f32;
            }
        }
    }
}

/// The neighbour support of every cell of `v` into `out`: `max(diag, anti)`, where `diag` is
/// the mean of the cells at `(i−1, j−1)` and `(i+1, j+1)` and `anti` that of `(i−1, j+1)` and
/// `(i+1, j−1)` (outside the matrix: 0).
pub fn nbr_support(l: usize, m: usize, v: &[f32], out: &mut Vec<f64>) {
    let at = |i: isize, j: isize| -> f64 {
        if i < 0 || j < 0 || i >= l as isize || j >= m as isize {
            0.0
        } else {
            v[i as usize * m + j as usize] as f64
        }
    };
    out.clear();
    for i in 0..l as isize {
        for j in 0..m as isize {
            let d = 0.5 * (at(i - 1, j - 1) + at(i + 1, j + 1));
            let a = 0.5 * (at(i - 1, j + 1) + at(i + 1, j - 1));
            out.push(d.max(a));
        }
    }
}

/// `nbr:W`.
pub fn nbr(l: usize, m: usize, v: &mut [f32], w: f32, s: &mut TermScratch) {
    let mut sup = std::mem::take(&mut s.r);
    nbr_support(l, m, v, &mut sup);
    for (x, &d) in v.iter_mut().zip(&sup) {
        *x = (*x as f64 + w as f64 * d) as f32;
    }
    s.r = sup;
}

/// `ortho:W`.
pub fn ortho(src: &[u32], tgt: &[u32], v: &mut [f32], w: f32, wc: &WordChars) {
    let m = tgt.len();
    let empty: Vec<char> = Vec::new();
    for (i, &e) in src.iter().enumerate() {
        let a = wc.src.get(e as usize).unwrap_or(&empty);
        for (j, &f) in tgt.iter().enumerate() {
            let b = wc.tgt.get(f as usize).unwrap_or(&empty);
            let sim = ortho_sim(a, b);
            if sim > 0.0 {
                let x = &mut v[i * m + j];
                *x = (*x as f64 + w as f64 * sim as f64) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// features: fertility, class-conditioned jumps, MDL against the best rival

/// Fertility: per word type, how many of its tokens have 0, 1, 2 and 3 or more
/// partners in links over a corpus, and the smoothed probability that a token of the type is
/// linked at all, `P(fert ≥ 1 | w) = (n₁₊(w) + a · p̄) / (n(w) + a)` with `p̄` the side's linked
/// share and `a = FERT_PRIOR`. The feature of a cell is `√(P(e) · P(f))` (symmetric). With
/// one-to-one links (Moore C) the bins above 1 stay empty and only `P(fert ≥ 1)` carries
/// information; the histogram is kept so that other links can use it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fert {
    pub src_hist: [u64; 4],
    pub tgt_hist: [u64; 4],
    src: Vec<f32>,
    tgt: Vec<f32>,
    src_prior: f32,
    tgt_prior: f32,
}

/// Pseudo-count of [`Fert`]'s smoothing towards the side's linked share.
pub const FERT_PRIOR: f64 = 2.0;

impl Fert {
    /// Learn from the links `sel` of `al` over pairs `0..n` of a corpus with `vs`, `vt` types.
    /// Sequential integer counts, so the same at any thread count.
    pub fn learn<'a>(
        al: &Alignments,
        sel: crate::pipeline::Selection,
        n: usize,
        pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
        vs: usize,
        vt: usize,
    ) -> Fert {
        let (mut ns, mut nt) = (vec![0u64; vs], vec![0u64; vt]);
        let (mut ls, mut lt) = (vec![0u64; vs], vec![0u64; vt]);
        let (mut hs, mut ht) = ([0u64; 4], [0u64; 4]);
        let mut sc = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        let (mut fs, mut ft) = (Vec::new(), Vec::new());
        for p in 0..n {
            let (s, t) = pair(p);
            al.select(p, s.len(), t.len(), sel, &mut sc, &mut buf);
            fs.clear();
            fs.resize(s.len(), 0usize);
            ft.clear();
            ft.resize(t.len(), 0usize);
            for &(i, j) in &buf {
                fs[i as usize] += 1;
                ft[j as usize] += 1;
            }
            for (ws, fv, tok, lk, h) in [
                (s, &fs, &mut ns, &mut ls, &mut hs),
                (t, &ft, &mut nt, &mut lt, &mut ht),
            ] {
                for (&w, &k) in ws.iter().zip(fv.iter()) {
                    h[k.min(3)] += 1;
                    if let Some(x) = tok.get_mut(w as usize) {
                        *x += 1;
                        if k > 0 {
                            lk[w as usize] += 1;
                        }
                    }
                }
            }
        }
        let probs = |tok: &[u64], lk: &[u64], h: &[u64; 4]| -> (Vec<f32>, f32) {
            let all: u64 = h.iter().sum();
            let prior = if all == 0 {
                0.5
            } else {
                (all - h[0]) as f64 / all as f64
            };
            let v = tok
                .iter()
                .zip(lk)
                .map(|(&n, &l)| ((l as f64 + FERT_PRIOR * prior) / (n as f64 + FERT_PRIOR)) as f32)
                .collect();
            (v, prior as f32)
        };
        let (src, src_prior) = probs(&ns, &ls, &hs);
        let (tgt, tgt_prior) = probs(&nt, &lt, &ht);
        Fert {
            src_hist: hs,
            tgt_hist: ht,
            src,
            tgt,
            src_prior,
            tgt_prior,
        }
    }

    /// `P(fert ≥ 1)` of source type `e` and target type `f` (unseen types: the side's prior).
    pub fn linked(&self, e: u32, f: u32) -> (f32, f32) {
        (
            self.src.get(e as usize).copied().unwrap_or(self.src_prior),
            self.tgt.get(f as usize).copied().unwrap_or(self.tgt_prior),
        )
    }
}

/// `fert`: `√(P(fert(e) ≥ 1) · P(fert(f) ≥ 1))` per cell ([`Fert`]).
pub fn fert_feature(src: &[u32], tgt: &[u32], fe: &Fert, out: &mut Vec<f32>) {
    out.clear();
    for &e in src {
        for &f in tgt {
            let (a, b) = fe.linked(e, f);
            out.push((a as f64 * b as f64).sqrt() as f32);
        }
    }
}

/// Largest jump |Δ| [`Jump`] distinguishes; larger jumps share the end bins.
pub const JUMP_MAX: i64 = 5;
const JUMP_BINS: usize = 2 * JUMP_MAX as usize + 1;
/// Pseudo-count of [`Jump`]'s back-off to the unconditioned jump distribution.
pub const JUMP_PRIOR: f64 = 10.0;

fn jump_bin(d: i64) -> usize {
    (d.clamp(-JUMP_MAX, JUMP_MAX) + JUMP_MAX) as usize
}

/// Class-conditioned jumps (Model 4's distortion with unsupervised
/// classes). From links over a corpus, in the source direction: for each link `(i, j)` (links
/// in order of `i`, then `j`), `Δ = j − j′`, where `j′` is the last target position linked to
/// the nearest preceding linked source position (`−1` at the start), counted per class pair
/// `(class(eᵢ), class(fⱼ))` in [`JUMP_BINS`] bins of `Δ` clipped to `±JUMP_MAX`. The target
/// direction is the same with the sides swapped. `P(Δ | c) = (n(c, Δ) + β P(Δ)) / (n(c) + β)`
/// with `P(Δ)` the add-one unconditioned distribution and `β = JUMP_PRIOR`; the tables hold
/// `P(Δ | c) / max_Δ P(Δ | c)`. Learned from the swapped corpus, the two tables swap.
#[derive(Clone, Debug, PartialEq)]
pub struct Jump {
    ks: usize,
    kt: usize,
    src_class: Vec<u32>,
    tgt_class: Vec<u32>,
    /// `[class(e) · kt + class(f)][bin]`, source direction.
    fwd: Vec<f32>,
    /// `[class(f) · ks + class(e)][bin]`, target direction.
    inv: Vec<f32>,
}

impl Jump {
    /// Learn from `n` pairs and their links (`links(p)`, any order) with the word classes of
    /// each side (unknown types: the last class). Sequential, so the same at any thread count.
    pub fn learn<'a>(
        src_class: Vec<u32>,
        tgt_class: Vec<u32>,
        n: usize,
        pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
        mut links: impl FnMut(usize) -> Vec<(u32, u32)>,
    ) -> Jump {
        let k_of = |v: &[u32]| v.iter().copied().max().map_or(1, |x| x as usize + 1);
        let (ks, kt) = (k_of(&src_class), k_of(&tgt_class));
        let cls = |v: &[u32], w: u32, k: usize| v.get(w as usize).map_or(k - 1, |&c| c as usize);
        let mut cf = vec![0u64; ks * kt * JUMP_BINS];
        let mut ci = vec![0u64; kt * ks * JUMP_BINS];
        // count one direction: links as (row, col), rows of class table a, cols of b
        let count = |ls: &mut Vec<(u32, u32)>,
                     cnt: &mut [u64],
                     ca: &dyn Fn(u32) -> usize,
                     cb: &dyn Fn(u32) -> usize,
                     kb: usize| {
            ls.sort_unstable();
            let mut prev: i64 = -1;
            let mut k = 0;
            while k < ls.len() {
                let row = ls[k].0;
                let mut last = prev;
                while k < ls.len() && ls[k].0 == row {
                    let col = ls[k].1;
                    let c = ca(row) * kb + cb(col);
                    cnt[c * JUMP_BINS + jump_bin(col as i64 - prev)] += 1;
                    last = col as i64;
                    k += 1;
                }
                prev = last;
            }
        };
        for p in 0..n {
            let (s, t) = pair(p);
            let mut l = links(p);
            let ce = |i: u32| cls(&src_class, s[i as usize], ks);
            let cf_ = |j: u32| cls(&tgt_class, t[j as usize], kt);
            count(&mut l, &mut cf, &ce, &cf_, kt);
            let mut lt: Vec<(u32, u32)> = l.iter().map(|&(i, j)| (j, i)).collect();
            count(&mut lt, &mut ci, &cf_, &ce, ks);
        }
        let table = |cnt: &[u64]| -> Vec<f32> {
            let mut marg = [0u64; JUMP_BINS];
            for c in cnt.chunks(JUMP_BINS) {
                for (m, &x) in marg.iter_mut().zip(c) {
                    *m += x;
                }
            }
            let tot: u64 = marg.iter().sum();
            let p0: Vec<f64> = marg
                .iter()
                .map(|&x| (x as f64 + 1.0) / (tot as f64 + JUMP_BINS as f64))
                .collect();
            let mut out = Vec::with_capacity(cnt.len());
            for c in cnt.chunks(JUMP_BINS) {
                let nc: u64 = c.iter().sum();
                let p: Vec<f64> = c
                    .iter()
                    .zip(&p0)
                    .map(|(&x, &q)| (x as f64 + JUMP_PRIOR * q) / (nc as f64 + JUMP_PRIOR))
                    .collect();
                let mx = p.iter().cloned().fold(0.0, f64::max);
                out.extend(p.iter().map(|&x| (x / mx) as f32));
            }
            out
        };
        Jump {
            ks,
            kt,
            fwd: table(&cf),
            inv: table(&ci),
            src_class,
            tgt_class,
        }
    }

    fn cs(&self, e: u32) -> usize {
        self.src_class
            .get(e as usize)
            .map_or(self.ks - 1, |&c| c as usize)
    }
    fn ct(&self, f: u32) -> usize {
        self.tgt_class
            .get(f as usize)
            .map_or(self.kt - 1, |&c| c as usize)
    }
}

/// One direction of the jump feature: rows `0..r` of `v` (`r × c`, row-major via `at`), class
/// rows `ra`, columns `cb`, table `tab` (`[ra · kb + cb][bin]`). For cell `(i, j)`, the soft
/// previous link is row `i′ < i` nearest to `i` with a positive sum, its cells weighting the
/// jumps `j − j′`; with none, the jump from the start, `j + 1`.
#[allow(clippy::too_many_arguments)]
fn jump_dir(
    r: usize,
    c: usize,
    at: &dyn Fn(usize, usize) -> f32,
    ra: &[usize],
    cb: &[usize],
    kb: usize,
    tab: &[f32],
    out: &mut dyn FnMut(usize, usize, f64),
) {
    let mut prev: Option<usize> = None;
    for i in 0..r {
        for j in 0..c {
            let t = &tab[(ra[i] * kb + cb[j]) * JUMP_BINS..][..JUMP_BINS];
            let x = match prev {
                None => t[jump_bin(j as i64 + 1)] as f64,
                Some(p) => {
                    let (mut acc, mut sum) = (0.0f64, 0.0f64);
                    for jj in 0..c {
                        let w = at(p, jj) as f64;
                        if w > 0.0 {
                            acc += w * t[jump_bin(j as i64 - jj as i64)] as f64;
                            sum += w;
                        }
                    }
                    acc / sum
                }
            };
            out(i, j, x);
        }
        if (0..c).any(|jj| at(i, jj) > 0.0) {
            prev = Some(i);
        }
    }
}

/// `jump`: `½ (F_src + F_tgt)` per cell, each direction as [`jump_dir`] over the inner matrix
/// `v` ([`Jump`]); symmetric under swapping the sides.
pub fn jump_feature(src: &[u32], tgt: &[u32], v: &[f32], jp: &Jump, out: &mut Vec<f32>) {
    let (l, m) = (src.len(), tgt.len());
    let ce: Vec<usize> = src.iter().map(|&e| jp.cs(e)).collect();
    let cf: Vec<usize> = tgt.iter().map(|&f| jp.ct(f)).collect();
    let mut fs = vec![0.0f64; l * m];
    jump_dir(
        l,
        m,
        &|i, j| v[i * m + j],
        &ce,
        &cf,
        jp.kt,
        &jp.fwd,
        &mut |i, j, x| fs[i * m + j] = x,
    );
    let mut ft = vec![0.0f64; l * m];
    jump_dir(
        m,
        l,
        &|j, i| v[i * m + j],
        &cf,
        &ce,
        jp.ks,
        &jp.inv,
        &mut |j, i, x| ft[i * m + j] = x,
    );
    out.clear();
    out.extend(fs.iter().zip(&ft).map(|(&a, &b)| (0.5 * (a + b)) as f32));
}

/// `mdlr`: MDL against the best rival. With `g_f(i, j) = log₂ P(fⱼ | eᵢ) −
/// log₂ P(fⱼ | NULL) − log₂(l + 1)` (the bits `mdl` saves for `fⱼ` through `eᵢ`), the rival of
/// cell `(i, j)` is the best of NULL (0 bits) and every other source word of a different type in
/// the column: `Δ_f = g_f(i, j) − max(0, max_{i′: e_{i′} ≠ eᵢ} g_f(i′, j))`; `Δ_e` the same over
/// the row, `Δ = ½ (Δ_f + Δ_e)`, mapped to `½ (1 + tanh(Δ / 4))`. Words of the same type are
/// not rivals (they are the same explanation; the tie rule places them). Unlearned pairs: `Δ`
/// = 0 for the cell, no rival.
pub fn mdl_rival(src: &[u32], tgt: &[u32], md: &Mdl, out: &mut Vec<f32>) {
    let (l, m) = (src.len(), tgt.len());
    let (pl, pm) = (((l + 1) as f64).log2(), ((m + 1) as f64).log2());
    let mut gf = vec![f64::NEG_INFINITY; l * m];
    let mut ge = vec![f64::NEG_INFINITY; l * m];
    let mut known = vec![false; l * m];
    for (i, &e) in src.iter().enumerate() {
        for (j, &f) in tgt.iter().enumerate() {
            if let Some((a, b)) = md.gains(e, f) {
                gf[i * m + j] = a - pl;
                ge[i * m + j] = b - pm;
                known[i * m + j] = true;
            }
        }
    }
    out.clear();
    for (i, &e) in src.iter().enumerate() {
        for (j, &f) in tgt.iter().enumerate() {
            let c = i * m + j;
            if !known[c] {
                out.push(0.5);
                continue;
            }
            let mut rf = 0.0f64;
            for (k, &e2) in src.iter().enumerate() {
                if e2 != e {
                    rf = rf.max(gf[k * m + j]);
                }
            }
            let mut re = 0.0f64;
            for (k, &f2) in tgt.iter().enumerate() {
                if f2 != f {
                    re = re.max(ge[i * m + k]);
                }
            }
            let d = 0.5 * ((gf[c] - rf) + (ge[c] - re));
            out.push((0.5 * (1.0 + (d / 4.0).tanh())) as f32);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The combined log-linear fitness

/// A feature of the combined fitness ([`LogLinear`]); every feature is `≥ 0` and is computed
/// from the same inner matrix, so their order does not matter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Feature {
    /// The inner source's score (LPd in a feedback run).
    Lpd,
    /// The 2D-normalised association score (arm 0).
    Assoc,
    /// Neighbour support of [`nbr`]: `max(diag, anti)` of the inner matrix.
    Nbr,
    /// The class-pair link rate ([`ClassPairs`]).
    Cls,
    /// Context similarity ([`ContextSim`]).
    Ctx,
    /// `σ(Δ / 2) = (1 + tanh(Δ / 4)) / 2` of the MDL bits ([`Mdl`]).
    Mdl,
    /// Closeness to the diagonal: `1 − |(i+½)/l − (j+½)/m|`.
    Pos,
    /// Stem evidence: the feedback score over stem classes
    /// ([`crate::stems::StemSource`]), backed off per [`StemFeature`].
    Stem,
    /// Fertility: `√(P(fert(e) ≥ 1) · P(fert(f) ≥ 1))` ([`Fert`]).
    Fert,
    /// Class-conditioned jumps ([`Jump`], [`jump_feature`]).
    Jump,
    /// MDL against the best rival ([`mdl_rival`]).
    MdlR,
}

impl Feature {
    const ALL: [Feature; 11] = [
        Feature::Lpd,
        Feature::Assoc,
        Feature::Nbr,
        Feature::Cls,
        Feature::Ctx,
        Feature::Mdl,
        Feature::Pos,
        Feature::Stem,
        Feature::Fert,
        Feature::Jump,
        Feature::MdlR,
    ];
    fn name(self) -> &'static str {
        match self {
            Feature::Lpd => "lpd",
            Feature::Assoc => "assoc",
            Feature::Nbr => "nbr",
            Feature::Cls => "cls",
            Feature::Ctx => "ctx",
            Feature::Mdl => "mdl",
            Feature::Pos => "pos",
            Feature::Stem => "stem",
            Feature::Fert => "fert",
            Feature::Jump => "jump",
            Feature::MdlR => "mdlr",
        }
    }
}

/// The combined fitness: the weighted geometric mean of the features, each raised by a floor
/// `ε` (so that a feature at 0 does not zero the cell), minus `ε`:
/// `v = exp(Σₖ wₖ ln(ε + fₖ) / Σₖ wₖ) − ε`, set to 0 when it is at most `10⁻⁹ ε` (rounding). Only the ratios of the weights
/// matter. A sum of weighted log-scores, so the features are combined in no particular order;
/// with features in `[0, 1]` the result is in `[0, 1]`, the scale of LPd (Moore's thresholds
/// keep their meaning). Written `lpd:1,assoc:0.2,…[,floor:E]` (default floor 0.05).
#[derive(Clone, Debug, PartialEq)]
pub struct LogLinear {
    pub weights: Vec<(Feature, f64)>,
    pub floor: f64,
}

impl FromStr for LogLinear {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let mut weights: Vec<(Feature, f64)> = Vec::new();
        let mut floor = 0.05;
        for part in s.split(',').filter(|x| !x.is_empty()) {
            let (k, v) = part
                .split_once(':')
                .ok_or_else(|| format!("--loglinear {part:?}: expected NAME:WEIGHT"))?;
            let x: f64 = v
                .parse()
                .map_err(|_| format!("--loglinear {part:?}: {v:?} is not a number"))?;
            if !(x.is_finite() && x >= 0.0) {
                return Err(format!("--loglinear {part:?}: must be finite and >= 0"));
            }
            if k == "floor" {
                if x <= 0.0 {
                    return Err("--loglinear floor must be > 0".into());
                }
                floor = x;
                continue;
            }
            let f = Feature::ALL
                .into_iter()
                .find(|f| f.name() == k)
                .ok_or_else(|| {
                    format!(
                        "--loglinear: unknown feature {k:?} (lpd, assoc, nbr, cls, ctx, mdl, pos, \
                         stem, fert, jump, mdlr)"
                    )
                })?;
            if weights.iter().any(|w| w.0 == f) {
                return Err(format!("--loglinear: {k} given twice"));
            }
            if x > 0.0 {
                weights.push((f, x));
            }
        }
        if weights.is_empty() {
            return Err("--loglinear needs a feature with a weight > 0".into());
        }
        weights.sort_by_key(|a| a.0);
        Ok(LogLinear { weights, floor })
    }
}

impl fmt::Display for LogLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (k, w) in &self.weights {
            write!(f, "{}:{w},", k.name())?;
        }
        write!(f, "floor:{}", self.floor)
    }
}

impl LogLinear {
    fn uses(&self, f: Feature) -> bool {
        self.weights.iter().any(|w| w.0 == f)
    }

    /// Combine the feature matrices `feats` (one per weight, in `weights` order) into `out`.
    pub fn combine(&self, feats: &[&[f32]], out: &mut [f32]) {
        let total: f64 = self.weights.iter().map(|w| w.1).sum();
        for (c, x) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for ((_, w), f) in self.weights.iter().zip(feats) {
                acc += w * (self.floor + f[c] as f64).ln();
            }
            let v = (acc / total).exp() - self.floor;
            // exp∘ln does not round-trip exactly: a cell whose features are all 0 must stay 0
            // (θ = 0 makes every cell > 0 a candidate).
            *x = if v <= self.floor * 1e-9 {
                0.0
            } else {
                v as f32
            };
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The source

/// A [`ScoreSource`] that applies [`Term`]s to the matrix of an inner source.
pub struct FitnessSource<'a> {
    inner: &'a dyn ScoreSource,
    assoc: Option<&'a dyn ScoreSource>,
    learned: &'a Learned,
    words: Option<&'a WordChars>,
    terms: Vec<Term>,
    loglinear: Option<LogLinear>,
    stem: Option<StemFeature<'a>>,
}

/// The `stem` feature's evidence: a source over word ids that scores by stem class
/// ([`crate::stems::StemSource`] over the stem-level feedback lexicon), and the frequency
/// back-off: with `k`, the feature is `λ S + (1 − λ) L`, `λ = k / (c + k)`, `S` the stem
/// score, `L` the word score (the `lpd` feature) and `c` the training frequency of the rarer
/// of the two words, so frequent words keep their own evidence; without `k`, it is `S`.
pub struct StemFeature<'a> {
    pub source: &'a dyn ScoreSource,
    pub backoff: Option<StemBackoff>,
}

/// [`StemFeature`]'s back-off constant and the word frequencies of both sides.
pub struct StemBackoff {
    pub k: f64,
    pub src_freq: Vec<u64>,
    pub tgt_freq: Vec<u64>,
}

impl StemBackoff {
    /// `λ = k / (c + k)` of the pair, `c` the smaller frequency (unknown words: 0).
    pub fn lambda(&self, e: u32, f: u32) -> f64 {
        let fe = self.src_freq.get(e as usize).copied().unwrap_or(0);
        let ff = self.tgt_freq.get(f as usize).copied().unwrap_or(0);
        self.k / (fe.min(ff) as f64 + self.k)
    }
}

impl<'a> FitnessSource<'a> {
    /// Terms over `inner`; `assoc`, the `learned` signals and `words` must be given when a term
    /// needs them.
    pub fn new(
        inner: &'a dyn ScoreSource,
        terms: Vec<Term>,
        assoc: Option<&'a dyn ScoreSource>,
        learned: &'a Learned,
        words: Option<&'a WordChars>,
    ) -> Result<FitnessSource<'a>, String> {
        for t in &terms {
            if t.needs_assoc() && assoc.is_none() {
                return Err(format!("fitness term {t} needs the association lexicon"));
            }
            if (t.needs_reldist() && learned.reldist.is_none())
                || (t.needs_ctx() && learned.ctx.is_none())
                || (t.needs_mdl() && learned.mdl.is_none())
            {
                return Err(format!(
                    "fitness term {t} needs first-pass links (a --feedback run)"
                ));
            }
            if t.needs_votes() && learned.votes.is_none() {
                return Err(format!("fitness term {t} needs --vote-links"));
            }
            if t.needs_classes() && learned.classes.is_none() {
                return Err(format!(
                    "fitness term {t} needs --classes and first-pass links (a --feedback run)"
                ));
            }
            if t.needs_words() && words.is_none() {
                return Err(format!("fitness term {t} needs the word strings"));
            }
        }
        Ok(FitnessSource {
            inner,
            assoc,
            learned,
            words,
            terms,
            loglinear: None,
            stem: None,
        })
    }

    /// The `stem` feature's evidence (needed when the combined fitness uses `stem`).
    pub fn with_stem(mut self, stem: StemFeature<'a>) -> Self {
        self.stem = Some(stem);
        self
    }

    /// Replace the terms' result by the combined fitness `ll` (computed from the inner
    /// matrix; any terms are applied first and become its `lpd` feature).
    pub fn with_loglinear(mut self, ll: LogLinear) -> Result<Self, String> {
        let need = |f: Feature, ok: bool, what: &str| {
            if ll.uses(f) && !ok {
                Err(format!("--loglinear {}: needs {what}", f.name()))
            } else {
                Ok(())
            }
        };
        need(
            Feature::Assoc,
            self.assoc.is_some(),
            "the association lexicon",
        )?;
        need(
            Feature::Cls,
            self.learned.classes.is_some(),
            "--classes and first-pass links",
        )?;
        need(Feature::Ctx, self.learned.ctx.is_some(), "first-pass links")?;
        need(Feature::Mdl, self.learned.mdl.is_some(), "first-pass links")?;
        need(
            Feature::MdlR,
            self.learned.mdl.is_some(),
            "first-pass links",
        )?;
        need(
            Feature::Fert,
            self.learned.fert.is_some(),
            "first-pass links",
        )?;
        need(
            Feature::Jump,
            self.learned.jump.is_some(),
            "--classes and first-pass links",
        )?;
        need(Feature::Stem, self.stem.is_some(), "--stem")?;
        self.loglinear = Some(ll);
        Ok(self)
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<(TermScratch, Vec<f32>)> =
        std::cell::RefCell::new((TermScratch::default(), Vec::new()));
}

/// Apply matrix-only terms ([`Term::matrix_only`]) in order to the `l × m` matrix `v`, exactly
/// as [`FitnessSource`] applies them (the same functions, the same order).
///
/// # Panics
/// If a term is not matrix-only.
pub fn apply_matrix_terms(terms: &[Term], l: usize, m: usize, v: &mut [f32]) {
    if terms.is_empty() || l == 0 || m == 0 {
        return;
    }
    SCRATCH.with(|c| {
        let (ts, _) = &mut *c.borrow_mut();
        for &t in terms {
            match t {
                Term::Recip(b) => recip(l, m, v, b, ts),
                Term::Hub(g) => hub(l, m, v, g, ts),
                Term::Sinkhorn { iters, nu } => sinkhorn(l, m, v, iters, nu),
                Term::Diag(x) => diag(l, m, v, x),
                _ => panic!("fitness term {t} is not matrix-only"),
            }
        }
    });
}

impl FitnessSource<'_> {
    /// Apply the terms to `out`, the inner source's matrix of the pair.
    fn apply(
        &self,
        src: &[u32],
        tgt: &[u32],
        out: &mut [f32],
        fill: &mut FillScratch,
        ts: &mut TermScratch,
        abuf: &mut Vec<f32>,
    ) {
        let (l, m) = (src.len(), tgt.len());
        let mut have_assoc = false;
        for &t in &self.terms {
            match t {
                Term::Backoff(_) | Term::Mix(_) => {
                    if !have_assoc {
                        let a = self.assoc.expect("checked in new");
                        abuf.clear();
                        abuf.resize(l * m, 0.0);
                        a.fill(src, tgt, abuf, fill);
                        let mut mat = ScoreMatrix::new(l, m, abuf);
                        normalize_2d(&mut mat, &mut ts.sums);
                        have_assoc = true;
                    }
                    match t {
                        Term::Backoff(b) => backoff(out, abuf, b),
                        Term::Mix(x) => mix(out, abuf, x),
                        _ => unreachable!(),
                    }
                }
                Term::Recip(b) => recip(l, m, out, b, ts),
                Term::Hub(g) => hub(l, m, out, g, ts),
                Term::Sinkhorn { iters, nu } => sinkhorn(l, m, out, iters, nu),
                Term::Diag(x) => diag(l, m, out, x),
                Term::RelDist(x) => reldist(
                    l,
                    m,
                    out,
                    x,
                    self.learned.reldist.as_ref().expect("checked"),
                ),
                Term::Ctx(w) => ctx(
                    src,
                    tgt,
                    out,
                    w,
                    self.learned.ctx.as_ref().expect("checked"),
                ),
                Term::Cls(w) => cls(
                    src,
                    tgt,
                    out,
                    w,
                    self.learned.classes.as_ref().expect("checked"),
                ),
                Term::Agree(w) => agree(
                    src,
                    tgt,
                    out,
                    w,
                    self.learned.votes.as_ref().expect("checked"),
                ),
                Term::Mdl(w) => mdl(
                    src,
                    tgt,
                    out,
                    w,
                    self.learned.mdl.as_ref().expect("checked"),
                ),
                Term::Nbr(w) => nbr(l, m, out, w, ts),
                Term::Ortho(w) => ortho(src, tgt, out, w, self.words.expect("checked")),
            }
        }
    }
}

thread_local! {
    static FEATS: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl FitnessSource<'_> {
    /// The combined fitness of `out` (the inner matrix after the terms).
    fn apply_loglinear(
        &self,
        ll: &LogLinear,
        src: &[u32],
        tgt: &[u32],
        out: &mut [f32],
        fill: &mut FillScratch,
        ts: &mut TermScratch,
    ) {
        let (l, m) = (src.len(), tgt.len());
        FEATS.with(|c| {
            let bufs = &mut *c.borrow_mut();
            bufs.resize(ll.weights.len(), Vec::new());
            for ((f, _), b) in ll.weights.iter().zip(bufs.iter_mut()) {
                b.clear();
                match f {
                    Feature::Lpd => b.extend_from_slice(out),
                    Feature::Assoc => {
                        b.resize(l * m, 0.0);
                        self.assoc.expect("checked").fill(src, tgt, b, fill);
                        let mut mat = ScoreMatrix::new(l, m, b);
                        normalize_2d(&mut mat, &mut ts.sums);
                    }
                    Feature::Nbr => {
                        let mut sup = std::mem::take(&mut ts.r);
                        nbr_support(l, m, out, &mut sup);
                        b.extend(sup.iter().map(|&x| x as f32));
                        ts.r = sup;
                    }
                    Feature::Cls => {
                        b.resize(l * m, 0.0);
                        cls(
                            src,
                            tgt,
                            b,
                            1.0,
                            self.learned.classes.as_ref().expect("checked"),
                        );
                    }
                    Feature::Ctx => {
                        b.resize(l * m, 0.0);
                        ctx(
                            src,
                            tgt,
                            b,
                            1.0,
                            self.learned.ctx.as_ref().expect("checked"),
                        );
                    }
                    Feature::Mdl => {
                        let md = self.learned.mdl.as_ref().expect("checked");
                        for &e in src {
                            for &f in tgt {
                                let d = md.delta(e, f, l, m).unwrap_or(0.0);
                                b.push((0.5 * (1.0 + (d / 4.0).tanh())) as f32);
                            }
                        }
                    }
                    Feature::Pos => {
                        for i in 0..l {
                            for j in 0..m {
                                b.push((1.0 - rel_dist(i, j, l, m)) as f32);
                            }
                        }
                    }
                    Feature::Stem => {
                        let st = self.stem.as_ref().expect("checked");
                        b.resize(l * m, 0.0);
                        st.source.fill(src, tgt, b, fill);
                        if let Some(bo) = &st.backoff {
                            for (i, &e) in src.iter().enumerate() {
                                for (j, &f) in tgt.iter().enumerate() {
                                    let c = i * m + j;
                                    let lam = bo.lambda(e, f);
                                    b[c] = (lam * b[c] as f64 + (1.0 - lam) * out[c] as f64) as f32;
                                }
                            }
                        }
                    }
                    Feature::Fert => {
                        fert_feature(src, tgt, self.learned.fert.as_ref().expect("checked"), b)
                    }
                    Feature::Jump => jump_feature(
                        src,
                        tgt,
                        out,
                        self.learned.jump.as_ref().expect("checked"),
                        b,
                    ),
                    Feature::MdlR => {
                        mdl_rival(src, tgt, self.learned.mdl.as_ref().expect("checked"), b)
                    }
                }
            }
            let refs: Vec<&[f32]> = bufs.iter().map(|b| &b[..]).collect();
            ll.combine(&refs, out);
        });
    }
}

impl ScoreSource for FitnessSource<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], scratch: &mut FillScratch) {
        self.inner.fill(src, tgt, out, scratch);
        if (self.terms.is_empty() && self.loglinear.is_none()) || src.is_empty() || tgt.is_empty() {
            return;
        }
        SCRATCH.with(|c| {
            let (ts, abuf) = &mut *c.borrow_mut();
            self.apply(src, tgt, out, scratch, ts, abuf);
            if let Some(ll) = &self.loglinear {
                self.apply_loglinear(ll, src, tgt, out, scratch, ts);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transpose(l: usize, m: usize, v: &[f32]) -> Vec<f32> {
        let mut t = vec![0.0; l * m];
        for i in 0..l {
            for j in 0..m {
                t[j * l + i] = v[i * m + j];
            }
        }
        t
    }

    fn rand_matrix(seed: u64, l: usize, m: usize, zeros: bool) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..l * m)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x % 1000) as f32 / 1000.0;
                if zeros && x % 3 == 0 {
                    0.0
                } else {
                    u
                }
            })
            .collect()
    }

    /// The cached `diag` equals the direct computation bit for bit, for cached and uncached
    /// sizes and several `L`.
    #[test]
    fn diag_cache_is_bitwise_identical() {
        use rayon::prelude::*;
        for lam in [0.5f32, 2.0, 3.7] {
            for (seed, l, m) in [
                (1, 1, 1),
                (2, 3, 9),
                (3, 17, 12),
                (4, DIAG_CACHE_LEN, DIAG_CACHE_LEN),
                (5, DIAG_CACHE_LEN + 1, 7),
                (6, 5, DIAG_CACHE_LEN + 20),
                (7, 17, 12),
            ] {
                let v = rand_matrix(seed, l, m, true);
                let (mut a, mut b) = (v.clone(), v);
                diag(l, m, &mut a, lam);
                diag_direct(l, m, &mut b, lam);
                let ab: Vec<u32> = a.iter().map(|x| x.to_bits()).collect();
                let bb: Vec<u32> = b.iter().map(|x| x.to_bits()).collect();
                assert_eq!(ab, bb, "λ {lam}, {l}×{m}");
            }
        }
        // From many threads at once (the tables are filled lazily by whichever comes first).
        let v = rand_matrix(9, 20, 30, false);
        let mut want = v.clone();
        diag_direct(20, 30, &mut want, 1.25);
        let got: Vec<Vec<f32>> = (0..16)
            .into_par_iter()
            .map(|_| {
                let mut x = v.clone();
                diag(20, 30, &mut x, 1.25);
                x
            })
            .collect();
        assert!(got.iter().all(|x| x == &want));
    }

    /// the cached factor tables stay within the byte budget, and a size that did not get a
    /// table is still bitwise the direct computation.
    #[test]
    fn diag_cache_respects_its_byte_budget() {
        let lams = [0.11f32, 0.22, 0.33];
        // 3 × 34.6 MB of tables if all were kept.
        for &lam in &lams {
            for l in 1..=DIAG_CACHE_LEN {
                for m in 1..=DIAG_CACHE_LEN {
                    let v = rand_matrix((l * 100 + m) as u64, l, m, true);
                    let (mut a, mut b) = (v.clone(), v);
                    diag(l, m, &mut a, lam);
                    diag_direct(l, m, &mut b, lam);
                    assert!(
                        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "λ {lam}, {l}×{m}"
                    );
                }
            }
        }
        assert!(diag_cache_bytes() <= DIAG_CACHE_BYTES);
    }

    /// S3: once sixteen priors have caches, a seventeenth takes the registry's lock no more,
    /// and its results are still bitwise the direct computation.
    #[test]
    fn diag_beyond_the_registry_takes_no_lock() {
        // Fill the registry (other tests may have used some of these; either way it is full).
        for k in 0..DIAG_CACHES {
            let mut v = vec![1.0f32; 4];
            diag(2, 2, &mut v, 7.5 + k as f32);
        }
        let lam = 123.456f32;
        let before = diag_registry_locks();
        use rayon::prelude::*;
        let results: Vec<Vec<u32>> = (0..64)
            .into_par_iter()
            .map(|k| {
                let v = rand_matrix(k, 4, 4, true);
                let (mut a, mut b) = (v.clone(), v);
                for _ in 0..500 {
                    a.copy_from_slice(&b);
                    diag(4, 4, &mut a, lam);
                }
                diag_direct(4, 4, &mut b, lam);
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
                a.iter().map(|x| x.to_bits()).collect()
            })
            .collect();
        assert_eq!(results.len(), 64);
        // 32,000 calls; other tests may create a cache or two meanwhile, none may lock per call.
        let locks = diag_registry_locks() - before;
        assert!(
            locks < 100,
            "{locks} lock acquisitions for 32,000 uncached calls"
        );
    }

    /// Every term except reldist: term(Vᵀ) = term(V)ᵀ, bit for bit.
    #[test]
    fn swap_sides_symmetry() {
        let wc = WordChars {
            src: vec![
                chars_lower(b"Paris"),
                chars_lower(b"nation"),
                chars_lower(b"1999"),
                chars_lower(b"the"),
            ],
            tgt: vec![
                chars_lower(b"paris"),
                chars_lower(b"nations"),
                chars_lower(b"1999"),
                chars_lower(b"le"),
            ],
        };
        // The swapped side needs the swapped vocabularies.
        let wc_t = WordChars {
            src: wc.tgt.clone(),
            tgt: wc.src.clone(),
        };
        let terms = [
            Term::Recip(0.5),
            Term::Hub(1.0),
            Term::Sinkhorn { iters: 5, nu: 1.0 },
            Term::Sinkhorn { iters: 1, nu: 0.3 },
            Term::Diag(3.0),
            Term::Nbr(0.7),
            Term::Ortho(0.4),
        ];
        let mut s = TermScratch::default();
        for (seed, l, m) in [(1, 5, 7), (2, 1, 4), (3, 6, 6), (4, 9, 3)] {
            let src: Vec<u32> = (0..l as u32).map(|k| k % 4).collect();
            let tgt: Vec<u32> = (0..m as u32).map(|k| (k + 1) % 4).collect();
            for zeros in [false, true] {
                let v = rand_matrix(seed, l, m, zeros);
                for t in terms {
                    let mut a = v.clone();
                    let mut b = transpose(l, m, &v);
                    let run = |x: &mut Vec<f32>, l, m, sw: bool, s: &mut TermScratch| match t {
                        Term::Recip(p) => recip(l, m, x, p, s),
                        Term::Hub(p) => hub(l, m, x, p, s),
                        Term::Sinkhorn { iters, nu } => sinkhorn(l, m, x, iters, nu),
                        Term::Diag(p) => diag(l, m, x, p),
                        Term::Nbr(p) => nbr(l, m, x, p, s),
                        Term::Ortho(p) => {
                            if sw {
                                ortho(&tgt, &src, x, p, &wc_t)
                            } else {
                                ortho(&src, &tgt, x, p, &wc)
                            }
                        }
                        _ => unreachable!(),
                    };
                    run(&mut a, l, m, false, &mut s);
                    run(&mut b, m, l, true, &mut s);
                    assert_eq!(transpose(l, m, &a), b, "{t} {l}x{m} zeros={zeros}");
                }
            }
        }
    }

    #[test]
    fn reldist_symmetric_when_learned_swapped() {
        let rd = RelDist::from_counts((0..RELDIST_BINS as u64).map(|k| k * k % 17).collect());
        let mut sw = rd.counts.clone();
        sw.reverse();
        let rd_t = RelDist::from_counts(sw);
        // d(i, j; l, m) = −d(j, i; m, l), and the bins mirror exactly.
        for (l, m) in [(5, 7), (3, 11), (8, 8)] {
            let v = rand_matrix(9, l, m, true);
            let mut a = v.clone();
            reldist(l, m, &mut a, 1.5, &rd);
            let mut b = transpose(l, m, &v);
            reldist(m, l, &mut b, 1.5, &rd_t);
            let at = transpose(l, m, &a);
            assert_eq!(at, b, "{l}x{m}");
        }
    }

    #[test]
    fn hand_computed_terms() {
        // [[4, 1], [2, 3]]
        let v = vec![4.0f32, 1.0, 2.0, 3.0];
        let mut s = TermScratch::default();
        let mut a = v.clone();
        recip(2, 2, &mut a, 1.0, &mut s);
        assert_eq!(a, vec![8.0, 1.0, 2.0, 6.0]);
        // row means 2.5, 2.5; column means 3, 2
        let mut a = v.clone();
        hub(2, 2, &mut a, 1.0, &mut s);
        assert_eq!(a, vec![4.0 - 2.75, 0.0, 0.0, 3.0 - 2.25]);
        // diag: 2×2 positions (½/2, ½/2) distance 0 on the diagonal, ½ off it
        let mut a = v.clone();
        diag(2, 2, &mut a, 2.0);
        let e = (-1.0f64).exp() as f32;
        assert_eq!(a, vec![4.0, 1.0 * e, 2.0 * e, 3.0]);
        // nbr on [[1,0],[0,0]] with W = 1: (1,1) gets ½·1 from its diagonal neighbour.
        let mut a = vec![1.0f32, 0.0, 0.0, 0.0];
        nbr(2, 2, &mut a, 1.0, &mut s);
        assert_eq!(a, vec![1.0, 0.0, 0.0, 0.5]);
        // anti-diagonal [[0,1],[0,0]] → (1,0) gets ½.
        let mut a = vec![0.0f32, 1.0, 0.0, 0.0];
        nbr(2, 2, &mut a, 1.0, &mut s);
        assert_eq!(a, vec![0.0, 1.0, 0.5, 0.0]);
        // backoff / mix
        let mut a = vec![0.0f32, 0.5];
        backoff(&mut a, &[0.8, 0.9], 0.5);
        assert_eq!(a, vec![0.4, 0.5]);
        let mut a = vec![0.0f32, 0.5];
        mix(&mut a, &[0.8, 0.9], 0.5);
        assert_eq!(a, vec![0.4, 0.7]);
    }

    #[test]
    fn sinkhorn_converges_to_stochastic_with_null() {
        let l = 4;
        let m = 5;
        let mut v = rand_matrix(7, l, m, true);
        let zero: Vec<bool> = v.iter().map(|&x| x == 0.0).collect();
        sinkhorn(l, m, &mut v, 200, 0.5);
        for (x, z) in v.iter().zip(&zero) {
            assert!(*x >= 0.0 && *x <= 1.0);
            assert_eq!(*x == 0.0, *z);
        }
        // Rows and columns (without their NULL cell) sum to at most 1.
        for i in 0..l {
            let r: f32 = v[i * m..(i + 1) * m].iter().sum();
            assert!(r <= 1.0 + 1e-4, "row {i}: {r}");
        }
        for j in 0..m {
            let c: f32 = (0..l).map(|i| v[i * m + j]).sum();
            assert!(c <= 1.0 + 1e-4, "col {j}: {c}");
        }
        // 0 iterations: unchanged
        let w = rand_matrix(8, 3, 3, false);
        let mut x = w.clone();
        sinkhorn(3, 3, &mut x, 0, 1.0);
        assert_eq!(x, w);
    }

    #[test]
    fn ortho_similarity() {
        let c = |s: &str| chars_lower(s.as_bytes());
        assert_eq!(ortho_sim(&c("1999"), &c("1999")), 1.0);
        assert_eq!(ortho_sim(&c(","), &c(",")), 1.0);
        assert_eq!(ortho_sim(&c("Paris"), &c("paris")), 1.0);
        assert_eq!(ortho_sim(&c("nation"), &c("nations")), 1.0 - 1.0 / 7.0);
        assert_eq!(ortho_sim(&c("the"), &c("thé")), 0.0); // too short
        assert_eq!(ortho_sim(&c("house"), &c("maison")), 0.0);
        assert_eq!(ortho_sim(&c("Ísland"), &c("ísland")), 1.0);
        assert_eq!(ortho_sim(&c("abcd"), &c("abxy")), 0.5);
    }

    fn joint(links: &[Vec<(u16, u16)>]) -> Alignments {
        use crate::pipeline::FlatLinks;
        use crate::solve::Directions;
        let mut j = FlatLinks::default();
        for v in links {
            j.push(v);
        }
        let mut e = FlatLinks::default();
        e.pad_to(links.len());
        Alignments {
            directions: Directions::Joint,
            fwd: e.clone(),
            inv: e,
            joint: j,
        }
    }

    #[test]
    fn sparse_cosine() {
        let one = |_| 1.0;
        let a = SparseVec::from_ids(vec![3, 1, 3, 7], one); // {1:1, 3:2, 7:1}
        let b = SparseVec::from_ids(vec![3, 7, 7, 9], one); // {3:1, 7:2, 9:1}
        assert_eq!(a.entries, vec![(1, 1.0), (3, 2.0), (7, 1.0)]);
        let want = (2.0 + 2.0) / (6.0f64.sqrt() * 6.0f64.sqrt());
        assert!((a.cos(&b) - want).abs() < 1e-12);
        assert_eq!(a.cos(&b), b.cos(&a));
        assert_eq!(a.cos(&SparseVec::default()), 0.0);
        assert!((a.cos(&a) - 1.0).abs() < 1e-12);
        // weights: type 3 weighs 0 and drops out
        let c = SparseVec::from_ids(vec![3, 1, 3, 7], |t| if t == 3 { 0.0 } else { 2.0 });
        assert_eq!(c.entries, vec![(1, 2.0), (7, 2.0)]);
        assert_eq!(idf(&[0, 1, 4, 4], 4), vec![0.0, 4.0f64.ln(), 0.0, 0.0]);
    }

    #[test]
    fn context_vectors_by_hand() {
        use crate::pipeline::Selection;
        // src "0 1 2", tgt "5 6 7", links 0-0 1-1 2-2; window 2.
        let src = [vec![0u32, 1, 2]];
        let tgt = [vec![5u32, 6, 7]];
        let al = joint(&[vec![(0, 0), (1, 1), (2, 2)]]);
        let cs = ContextSim::learn(
            &al,
            Selection::Joint,
            1,
            |p| (&src[p][..], &tgt[p][..]),
            &[true, true, true],
            &[false, false, false, false, false, true, true, true],
            &[1.0; 3],
            &[1.0; 8],
        );
        let e0 = cs.src[0].as_ref().unwrap();
        assert_eq!(e0.own.entries, vec![(1, 1.0), (2, 1.0)]);
        assert_eq!(e0.trans.entries, vec![(6, 1.0), (7, 1.0)]);
        let f6 = cs.tgt[6].as_ref().unwrap();
        assert_eq!(f6.own.entries, vec![(5, 1.0), (7, 1.0)]);
        assert_eq!(f6.trans.entries, vec![(0, 1.0), (2, 1.0)]);
        assert!(cs.tgt[4].is_none());
        // e0 and its partner f5 share all context: sim 1; e0 and f6 share half.
        assert!((cs.sim(0, 5) - 1.0).abs() < 1e-6);
        assert!((cs.sim(0, 6) - 0.5).abs() < 1e-6);
        assert_eq!(cs.sim(0, 4), 0.0);
    }

    type Corpus = (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<(u16, u16)>>);

    fn rand_corpus(seed: u64, n: usize) -> Corpus {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |k: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % k
        };
        let (mut s, mut t, mut a) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let l = 1 + next(9) as usize;
            let m = 1 + next(9) as usize;
            s.push((0..l).map(|_| next(12) as u32).collect());
            t.push((0..m).map(|_| next(15) as u32).collect());
            let mut v: Vec<(u16, u16)> = Vec::new();
            for i in 0..l.min(m) {
                if next(4) != 0 {
                    v.push((i as u16, next(m as u64) as u16));
                }
            }
            v.sort_unstable();
            v.dedup();
            a.push(v);
        }
        (s, t, a)
    }

    /// ctx on the swapped corpus and links is the transposed ctx, bit for bit, and the
    /// precomputed similarities equal the direct ones (the scalar reference).
    #[test]
    fn context_sim_swap_symmetry_and_cache() {
        use crate::pipeline::Selection;
        let (s, t, a) = rand_corpus(11, 300);
        let sw: Vec<Vec<(u16, u16)>> = a
            .iter()
            .map(|v| {
                let mut w: Vec<(u16, u16)> = v.iter().map(|&(i, j)| (j, i)).collect();
                w.sort_unstable();
                w
            })
            .collect();
        let (ns, nt) = (vec![true; 12], vec![true; 15]);
        let is: Vec<f64> = (0..12).map(|k| 0.3 + k as f64 * 0.17).collect();
        let it: Vec<f64> = (0..15).map(|k| 1.9 - k as f64 * 0.11).collect();
        let mut cs = ContextSim::learn(
            &joint(&a),
            Selection::Joint,
            s.len(),
            |p| (&s[p][..], &t[p][..]),
            &ns,
            &nt,
            &is,
            &it,
        );
        let mut cw = ContextSim::learn(
            &joint(&sw),
            Selection::Joint,
            s.len(),
            |p| (&t[p][..], &s[p][..]),
            &nt,
            &ns,
            &it,
            &is,
        );
        let mut nonzero = 0;
        for e in 0..12u32 {
            for f in 0..15u32 {
                assert_eq!(cs.sim(e, f), cw.sim(f, e), "{e} {f}");
                nonzero += usize::from(cs.sim(e, f) > 0.0);
            }
        }
        assert!(nonzero > 100);
        let direct: Vec<f32> = (0..20).map(|p| cs.sim_direct(s[p][0], t[p][0])).collect();
        cs.precompute(20, |p| (&s[p][..], &t[p][..]));
        cw.precompute(20, |p| (&t[p][..], &s[p][..]));
        assert!(!cs.cache.is_empty());
        for p in 0..20 {
            assert_eq!(cs.sim(s[p][0], t[p][0]), direct[p]);
            let (l, m) = (s[p].len(), t[p].len());
            let v = rand_matrix(p as u64, l, m, true);
            let mut x = v.clone();
            ctx(&s[p], &t[p], &mut x, 0.3, &cs);
            let mut y = transpose(l, m, &v);
            ctx(&t[p], &s[p], &mut y, 0.3, &cw);
            assert_eq!(transpose(l, m, &x), y);
        }
    }

    #[test]
    fn context_sim_reads_at_most_max_occurrences() {
        use crate::pipeline::Selection;
        let n = CTX_MAX_OCC + 5;
        let src: Vec<Vec<u32>> = (0..n).map(|k| vec![0, 1 + (k as u32 % 3)]).collect();
        let tgt: Vec<Vec<u32>> = (0..n).map(|_| vec![0, 1]).collect();
        let al = joint(&vec![vec![(0, 0), (1, 1)]; n]);
        let cs = ContextSim::learn(
            &al,
            Selection::Joint,
            n,
            |p| (&src[p][..], &tgt[p][..]),
            &[true; 4],
            &[true; 2],
            &[1.0; 4],
            &[1.0; 2],
        );
        let total: f64 = cs.src[0]
            .as_ref()
            .unwrap()
            .own
            .entries
            .iter()
            .map(|e| e.1)
            .sum();
        assert_eq!(total as usize, CTX_MAX_OCC);
    }

    #[test]
    fn votes_by_hand_and_swapped() {
        let src = [vec![1u32, 2], vec![3u32], vec![1u32, 2]];
        let tgt = [vec![7u32, 8, 9], vec![7u32], vec![7u32, 8, 9]];
        let env: [Vec<Vec<(u32, u32)>>; 2] = [
            vec![vec![(0, 0), (1, 2)], vec![(0, 0)], vec![(0, 1)]],
            vec![vec![(0, 0), (1, 1)], vec![], vec![]],
        ];
        let votes = Votes::new(
            3,
            |p| (&src[p][..], &tgt[p][..]),
            2,
            |e, p| env[e][p].clone(),
        );
        assert_eq!(votes.of(&src[0], &tgt[0]).unwrap(), &[2, 0, 0, 0, 1, 1]);
        // the third pair repeats the first: it shares the first's votes
        assert_eq!(votes.of(&src[2], &tgt[2]).unwrap(), &[2, 0, 0, 0, 1, 1]);
        assert!(votes.of(&[3], &[8]).is_none());
        let mut v = vec![0.0f32; 6];
        agree(&src[0], &tgt[0], &mut v, 0.5, &votes);
        assert_eq!(v, vec![0.5, 0.0, 0.0, 0.0, 0.25, 0.25]);
        // swapped sides: the transposed result
        let sw = Votes::new(
            3,
            |p| (&tgt[p][..], &src[p][..]),
            2,
            |e, p| env[e][p].iter().map(|&(i, j)| (j, i)).collect(),
        );
        let m0 = rand_matrix(5, 2, 3, true);
        let mut a = m0.clone();
        agree(&src[0], &tgt[0], &mut a, 0.3, &votes);
        let mut b = transpose(2, 3, &m0);
        agree(&tgt[0], &src[0], &mut b, 0.3, &sw);
        assert_eq!(transpose(2, 3, &a), b);
    }

    #[test]
    fn mdl_by_hand_and_swapped() {
        use crate::pipeline::Selection;
        // corpus: "a b" / "x y" twice, links a-x only; types a=0 b=1, x=0 y=1.
        let src = [vec![0u32, 1], vec![0u32, 1]];
        let tgt = [vec![0u32, 1], vec![0u32, 1]];
        let al = joint(&[vec![(0, 0)], vec![(0, 0)]]);
        let md = Mdl::learn(
            &al,
            Selection::Joint,
            2,
            |p| (&src[p][..], &tgt[p][..]),
            2,
            2,
            1,
            |p| (&src[p][..], &tgt[p][..]),
        );
        // f = x given a: links 2, nl(a) 2, p(x) = 3/6; P(x|a) = 2.5/3; unlinked x 0, U = 2:
        // P(x|NULL) = 0.5/3. gain = log2(5). Same for e. Pointer: log2(3).
        let want = 5f64.log2() - 3f64.log2();
        assert!((md.delta(0, 0, 2, 2).unwrap() - want).abs() < 1e-12);
        // b-y: never linked, both always unlinked: P(y|b) = 0.5/1, P(y|NULL) = 2.5/3.
        let want_by = (0.5f64).log2() - (2.5f64 / 3.0).log2() - 3f64.log2();
        assert!((md.delta(1, 1, 2, 2).unwrap() - want_by).abs() < 1e-12);
        assert!(md.delta(0, 0, 2, 2).unwrap() > 0.0 && want_by < 0.0);
        assert!(md.delta(5, 0, 2, 2).is_none());
        // swap symmetry on a random corpus, through the term
        let (s, t, a) = rand_corpus(13, 200);
        let sw: Vec<Vec<(u16, u16)>> = a
            .iter()
            .map(|v| {
                let mut w: Vec<(u16, u16)> = v.iter().map(|&(i, j)| (j, i)).collect();
                w.sort_unstable();
                w
            })
            .collect();
        let m1 = Mdl::learn(
            &joint(&a),
            Selection::Joint,
            s.len(),
            |p| (&s[p][..], &t[p][..]),
            12,
            15,
            30,
            |p| (&s[p][..], &t[p][..]),
        );
        let m2 = Mdl::learn(
            &joint(&sw),
            Selection::Joint,
            s.len(),
            |p| (&t[p][..], &s[p][..]),
            15,
            12,
            30,
            |p| (&t[p][..], &s[p][..]),
        );
        for p in 0..30 {
            let (l, m) = (s[p].len(), t[p].len());
            let v = rand_matrix(p as u64 + 3, l, m, true);
            let mut x = v.clone();
            mdl(&s[p], &t[p], &mut x, 0.4, &m1);
            let mut y = transpose(l, m, &v);
            mdl(&t[p], &s[p], &mut y, 0.4, &m2);
            assert_eq!(transpose(l, m, &x), y, "pair {p}");
        }
    }

    #[test]
    fn loglinear_parse_and_combine() {
        let ll: LogLinear = "lpd:1,mdl:0.5,cls:0,floor:0.1".parse().unwrap();
        assert_eq!(ll.weights, vec![(Feature::Lpd, 1.0), (Feature::Mdl, 0.5)]);
        assert_eq!(ll.floor, 0.1);
        assert_eq!(ll.to_string().parse::<LogLinear>().unwrap(), ll);
        assert!("lpd:1,lpd:2".parse::<LogLinear>().is_err());
        assert!("foo:1".parse::<LogLinear>().is_err());
        assert!("lpd:0".parse::<LogLinear>().is_err());
        assert!("lpd:1,floor:0".parse::<LogLinear>().is_err());
        // exp((1·ln(0.1 + 0.5) + 0.5·ln(0.1 + 0.9)) / 1.5) − 0.1 = 0.6^(2/3) − 0.1
        let mut out = vec![0.0f32; 2];
        ll.combine(&[&[0.5, 0.0], &[0.9, 0.0]], &mut out);
        let want = (0.6f64.ln() * 2.0 / 3.0).exp() - 0.1;
        assert!((out[0] as f64 - want).abs() < 1e-6);
        // all features 0 → 0 (after the floor comes off)
        assert_eq!(out[1], 0.0);
        // lpd alone is the identity (up to rounding)
        let one: LogLinear = "lpd:2".parse().unwrap();
        let v = rand_matrix(4, 5, 6, true);
        let mut o = vec![0.0f32; v.len()];
        one.combine(&[&v], &mut o);
        for (a, b) in v.iter().zip(&o) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    /// A score source from a table over (source id, target id).
    struct Table(usize, Vec<f32>, bool);
    impl ScoreSource for Table {
        fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], _s: &mut FillScratch) {
            let m = tgt.len();
            for (i, &e) in src.iter().enumerate() {
                for (j, &f) in tgt.iter().enumerate() {
                    let (a, b) = if self.2 { (f, e) } else { (e, f) };
                    out[i * m + j] = self.1[a as usize * self.0 + b as usize];
                }
            }
        }
    }

    /// The combined fitness with every feature, on the swapped sides (tables, classes, context,
    /// MDL, fertility and jumps learned from the swapped corpus and links, the stem back-off
    /// with the swapped frequencies), is the transposed result bit for bit, and the same at any
    /// thread count (it is a pure function of the pair).
    #[test]
    fn loglinear_swap_sides_symmetry() {
        use crate::classes::ClassPairs;
        use crate::pipeline::Selection;
        let (s, t, a) = rand_corpus(21, 200);
        let sw: Vec<Vec<(u16, u16)>> = a
            .iter()
            .map(|v| {
                let mut w: Vec<(u16, u16)> = v.iter().map(|&(i, j)| (j, i)).collect();
                w.sort_unstable();
                w
            })
            .collect();
        let lpd = rand_matrix(31, 12, 15, true);
        let asc = rand_matrix(32, 12, 15, false);
        let (ns, nt) = (vec![true; 12], vec![true; 15]);
        let (is, it) = (vec![1.0; 12], vec![0.7; 15]);
        let learn = |swapped: bool| -> Learned {
            let (al, side) = if swapped {
                (joint(&sw), true)
            } else {
                (joint(&a), false)
            };
            let pair = |p: usize| -> (&[u32], &[u32]) {
                if side {
                    (&t[p][..], &s[p][..])
                } else {
                    (&s[p][..], &t[p][..])
                }
            };
            let (vs, vt) = if side { (15, 12) } else { (12, 15) };
            let (n1, n2, i1, i2) = if side {
                (&nt, &ns, &it, &is)
            } else {
                (&ns, &nt, &is, &it)
            };
            let sc: Vec<u32> = (0..12).map(|k| k % 3).collect();
            let tc: Vec<u32> = (0..15).map(|k| k % 4).collect();
            let (c1, c2) = if side { (tc, sc) } else { (sc, tc) };
            let (c1b, c2b) = (c1.clone(), c2.clone());
            let links = |p: usize| -> Vec<(u32, u32)> {
                let v = if side { &sw[p] } else { &a[p] };
                v.iter().map(|&(i, j)| (i as u32, j as u32)).collect()
            };
            Learned {
                ctx: Some(ContextSim::learn(
                    &al,
                    Selection::Joint,
                    200,
                    pair,
                    n1,
                    n2,
                    i1,
                    i2,
                )),
                classes: Some(ClassPairs::learn(c1, c2, 200, pair, links)),
                mdl: Some(Mdl::learn(
                    &al,
                    Selection::Joint,
                    200,
                    pair,
                    vs,
                    vt,
                    200,
                    pair,
                )),
                fert: Some(Fert::learn(&al, Selection::Joint, 200, pair, vs, vt)),
                jump: Some(Jump::learn(c1b, c2b, 200, pair, links)),
                ..Default::default()
            }
        };
        let (l0, l1) = (learn(false), learn(true));
        let ll: LogLinear = "lpd:1,assoc:0.3,nbr:0.4,cls:0.2,ctx:0.3,mdl:0.5,pos:0.1,stem:0.6,\
                             fert:0.2,jump:0.3,mdlr:0.4,floor:0.05"
            .parse()
            .unwrap();
        let stm = rand_matrix(33, 12, 15, true);
        let (tl, ta) = (Table(15, lpd.clone(), false), Table(15, asc.clone(), false));
        let (tl2, ta2) = (Table(15, lpd, true), Table(15, asc, true));
        let (ts, ts2) = (Table(15, stm.clone(), false), Table(15, stm, true));
        let (fs_, ft_): (Vec<u64>, Vec<u64>) = (
            (0..12).map(|k| k * 7 % 5).collect(),
            (0..15).map(|k| k * 3 % 11).collect(),
        );
        let bo = |sw: bool| StemBackoff {
            k: 2.0,
            src_freq: if sw { ft_.clone() } else { fs_.clone() },
            tgt_freq: if sw { fs_.clone() } else { ft_.clone() },
        };
        let f0 = FitnessSource::new(&tl, vec![], Some(&ta), &l0, None)
            .unwrap()
            .with_stem(StemFeature {
                source: &ts,
                backoff: Some(bo(false)),
            })
            .with_loglinear(ll.clone())
            .unwrap();
        let f1 = FitnessSource::new(&tl2, vec![], Some(&ta2), &l1, None)
            .unwrap()
            .with_stem(StemFeature {
                source: &ts2,
                backoff: Some(bo(true)),
            })
            .with_loglinear(ll)
            .unwrap();
        let mut fs = FillScratch::default();
        for p in 0..40 {
            let (l, m) = (s[p].len(), t[p].len());
            let mut x = vec![0.0f32; l * m];
            f0.fill(&s[p], &t[p], &mut x, &mut fs);
            let mut y = vec![0.0f32; l * m];
            f1.fill(&t[p], &s[p], &mut y, &mut fs);
            assert_eq!(transpose(l, m, &x), y, "pair {p}");
            assert!(x.iter().all(|&v| (0.0..=1.5).contains(&v)));
        }
    }

    #[test]
    fn parse_terms() {
        assert_eq!("backoff:0.5".parse::<Term>().unwrap(), Term::Backoff(0.5));
        assert_eq!("mix:0.25".parse::<Term>().unwrap(), Term::Mix(0.25));
        assert!("mix:2".parse::<Term>().is_err());
        assert_eq!(
            "sinkhorn:3".parse::<Term>().unwrap(),
            Term::Sinkhorn { iters: 3, nu: 1.0 }
        );
        assert_eq!(
            "sinkhorn:3:0.5".parse::<Term>().unwrap(),
            Term::Sinkhorn { iters: 3, nu: 0.5 }
        );
        assert!("sinkhorn:2.5".parse::<Term>().is_err());
        assert!("diag".parse::<Term>().is_err());
        assert!("diag:-1".parse::<Term>().is_err());
        assert!("diag:1:2".parse::<Term>().is_err());
        assert!("foo:1".parse::<Term>().is_err());
        for t in [
            Term::Recip(0.5),
            Term::Hub(1.0),
            Term::Diag(2.0),
            Term::RelDist(1.0),
            Term::Nbr(0.3),
            Term::Ortho(0.1),
            Term::Ctx(0.25),
            Term::Cls(0.5),
            Term::Agree(0.5),
            Term::Mdl(0.5),
            Term::Sinkhorn { iters: 2, nu: 0.5 },
        ] {
            assert_eq!(t.to_string().parse::<Term>().unwrap(), t);
        }
    }

    #[test]
    fn reldist_learned_from_diagonal_links() {
        use crate::pipeline::{FlatLinks, Selection};
        use crate::solve::Directions;
        let mut j = FlatLinks::default();
        j.push(&[(0, 0), (1, 1), (2, 2)]);
        j.push(&[(0, 2)]);
        let mut e = FlatLinks::default();
        e.pad_to(2);
        let al = Alignments {
            directions: Directions::Joint,
            fwd: e.clone(),
            inv: e,
            joint: j,
        };
        let rd = RelDist::learn(&al, Selection::Joint, 2, |_| (3, 3));
        assert_eq!(rd.counts.iter().sum::<u64>(), 4);
        assert_eq!(rd.counts[RELDIST_BINS / 2], 3);
        assert_eq!(rd.ratio(1, 1, 3, 3), 1.0);
        assert_eq!(rd.ratio(2, 0, 3, 3), 1.0 / 4.0);
    }

    #[test]
    fn fert_counts_partners_and_smooths() {
        use crate::pipeline::Selection;
        // pair 0: src [2, 3], tgt [2, 3, 4]; links (0,0), (0,1): src 2 has 2 partners, 3 none
        // pair 1: src [2], tgt [4]; link (0,0)
        let al = joint(&[vec![(0, 0), (0, 1)], vec![(0, 0)]]);
        let s = [vec![2u32, 3], vec![2]];
        let t = [vec![2u32, 3, 4], vec![4]];
        let fe = Fert::learn(&al, Selection::Joint, 2, |p| (&s[p][..], &t[p][..]), 5, 5);
        assert_eq!(fe.src_hist, [1, 1, 1, 0]);
        assert_eq!(fe.tgt_hist, [1, 3, 0, 0]);
        // src: linked share 2/3; type 2: 2 tokens, both linked: (2 + 2·2/3) / (2 + 2)
        let (a, b) = fe.linked(2, 4);
        assert!((a as f64 - (2.0 + 2.0 * 2.0 / 3.0) / 4.0).abs() < 1e-6);
        // tgt type 4: 2 tokens, 1 linked; share 3/4
        assert!((b as f64 - (1.0 + 2.0 * 0.75) / 4.0).abs() < 1e-6);
        // unseen: the prior
        assert!((fe.linked(99, 99).0 as f64 - 2.0 / 3.0).abs() < 1e-6);
        let mut out = Vec::new();
        fert_feature(&[2], &[4], &fe, &mut out);
        assert!((out[0] as f64 - (a as f64 * b as f64).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn jump_learns_diagonal_and_scores_soft_previous_link() {
        // one class per side; monotone links: every jump is +1 (the first from −1 to 0)
        let s: Vec<Vec<u32>> = (0..50).map(|_| vec![2, 3, 4]).collect();
        let t = s.clone();
        let jp = Jump::learn(
            vec![0; 5],
            vec![0; 5],
            50,
            |p| (&s[p][..], &t[p][..]),
            |_| vec![(0, 0), (1, 1), (2, 2)],
        );
        let tab = &jp.fwd[..JUMP_BINS];
        assert_eq!(tab[jump_bin(1)], 1.0);
        assert!(tab[jump_bin(0)] < 0.05 && tab[jump_bin(-1)] < 0.05);
        assert_eq!(jp.fwd, jp.inv);
        // a matrix with row 0 sure at column 0: in row 1, column 1 (jump +1) wins
        let v = vec![1.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0];
        let mut out = Vec::new();
        jump_feature(&[2, 3, 4], &[2, 3, 4], &v, &jp, &mut out);
        assert!(out[4] > out[3] && out[4] > out[5]);
        // row 0 has no previous row: the jump from the start, j + 1 = 1, at column 0
        let src_dir = |j: usize| tab[jump_bin(j as i64 + 1)];
        assert!(src_dir(0) > src_dir(1));
    }

    #[test]
    fn mdl_rival_prices_against_the_best_other_word() {
        use crate::pipeline::Selection;
        // corpus: "a" (2) links to "x" (2) and "b" (3) links to "y" (3), often
        let s: Vec<Vec<u32>> = (0..40).map(|_| vec![2, 3]).collect();
        let t = s.clone();
        let al = joint(&vec![vec![(0, 0), (1, 1)]; 40]);
        let md = Mdl::learn(
            &al,
            Selection::Joint,
            40,
            |p| (&s[p][..], &t[p][..]),
            4,
            4,
            40,
            |p| (&s[p][..], &t[p][..]),
        );
        let mut r = Vec::new();
        mdl_rival(&[2, 3], &[2, 3], &md, &mut r);
        // the right cells score above the wrong ones (in this tiny corpus a link saves less
        // than its pointer costs, so even the right cells are below ½)
        assert!(r[0] > r[1] && r[0] > r[2] && r[3] > r[1] && r[3] > r[2]);
        assert_eq!(r[0], r[3]);
        // by hand for cell (0, 0)
        let (pl, pm) = (3f64.log2(), 3f64.log2());
        let g = |e, f| md.gains(e, f).unwrap();
        let df = (g(2, 2).0 - pl) - (g(3, 2).0 - pl).max(0.0);
        let de = (g(2, 2).1 - pm) - (g(2, 3).1 - pm).max(0.0);
        let want = 0.5 * (1.0 + (0.5 * (df + de) / 4.0).tanh());
        assert!((r[0] as f64 - want).abs() < 1e-6);
        // a repeated word is not its own rival
        let mut rr = Vec::new();
        mdl_rival(&[2, 2], &[2], &md, &mut rr);
        assert_eq!(rr[0], rr[1]);
        let mut one = Vec::new();
        mdl_rival(&[2], &[2], &md, &mut one);
        assert!(rr[0] < one[0], "pointer cost of l = 2 is larger");
    }

    #[test]
    fn stem_backoff_mixes_by_frequency() {
        let bo = StemBackoff {
            k: 10.0,
            src_freq: vec![0, 0, 10, 1000],
            tgt_freq: vec![0, 0, 5, 1000],
        };
        assert!((bo.lambda(2, 2) - 10.0 / 15.0).abs() < 1e-12);
        assert!((bo.lambda(3, 3) - 10.0 / 1010.0).abs() < 1e-12);
        assert_eq!(bo.lambda(99, 3), 1.0);
        // through the source: stem 0.8, lpd 0.2 → λ·0.8 + (1 − λ)·0.2
        let lpd = Table(
            4,
            vec![0.0; 4 * 4].into_iter().map(|_| 0.2).collect(),
            false,
        );
        let stm = Table(4, vec![0.8; 16], false);
        let learned = Learned::default();
        let ll: LogLinear = "stem:1,floor:0.05".parse().unwrap();
        let f = FitnessSource::new(&lpd, vec![], None, &learned, None)
            .unwrap()
            .with_stem(StemFeature {
                source: &stm,
                backoff: Some(bo),
            })
            .with_loglinear(ll)
            .unwrap();
        let mut out = vec![0.0f32; 2];
        f.fill(&[2], &[2, 3], &mut out, &mut FillScratch::default());
        let l1 = 10.0 / 15.0;
        let l2 = 10.0 / 20.0; // c = min(10, 1000)
        assert!((out[0] as f64 - (l1 * 0.8 + (1.0 - l1) * 0.2)).abs() < 1e-5);
        assert!((out[1] as f64 - (l2 * 0.8 + (1.0 - l2) * 0.2)).abs() < 1e-5);
        assert!("stem:1".parse::<LogLinear>().is_ok());
        let e = FitnessSource::new(&lpd, vec![], None, &learned, None)
            .unwrap()
            .with_loglinear("lpd:1,stem:1".parse().unwrap());
        assert!(e.is_err());
    }
}
