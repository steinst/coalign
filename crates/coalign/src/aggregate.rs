//! Architecture B: hybrid word/subword evidence (experiment C), and the
//! length-invariant aggregation of unit scores to word pairs that it shares with the re-solve
//! projection.
//!
//! The [`EvidenceAggregator`] builds one word-level matrix `W` per sentence pair from several
//! [`EvidenceSource`]s, and the normal word-level pipeline runs on it (2D normalisation, then
//! any solver), so the result is an ordinary word [`Alignments`]:
//!
//! 1. each source fills its raw word-pair scores `S_k` (`≥ 0`);
//! 2. each `S_k` is put on a common scale ([`Scaling`]): divided by its matrix maximum, or
//!    turned into ranks;
//! 3. `W[i,j] = Σ_k λ_k(i,j) · Ŝ_k(i,j)` with `Σ_k λ_k = 1` ([`Weighting`]): constant weights, or
//!    frequency-aware `λ_word = c/(c+κ)` with `c = min(df(e_i), df(f_j))` and the rest split
//!    between the other sources in proportion to their base weights.
//!
//! **Sources.** The word source (a word lexicon) is mandatory: it anchors the frequency-aware
//! weighting and is what a pair falls back to when it exceeds `max_units`. The subword source
//! aggregates a unit lexicon's scores over each word pair's unit block with a length-invariant
//! [`UnitAgg`]. Glossary and lemma sources implement the same trait and are added
//! with [`EvidenceAggregator::add`].
//!
//! **One effective source.** When the weights leave a single source (constant weights with one
//! non-zero weight, or `κ = 0`, which is word-only by definition), `W` is that source's raw
//! matrix under max scaling, and its rank matrix under rank scaling. Dividing one matrix by its
//! maximum changes nothing that 2D normalisation and the solvers see, so it is skipped: then
//! `κ = 0` gives exactly experiment A, and a single source with weight 1 reproduces that source.
//!
//! **Rank scaling** is the mean of the within-row and the within-column rank,
//! `½ (1 − r_row/m + 1 − r_col/l)` with `r` the number of cells in the row (column) with a
//! strictly larger score, and 0 for cells with score 0. names within-row ranks; the
//! symmetric version keeps the property that swapping the sides transposes the result.
//!
//! **Determinism.** Sums run in a fixed order (sources in the order added; units in ascending
//! position), and every pair's matrix depends only on that pair. Work is split into fixed
//! chunks joined in order, so the output is the same at any thread count.

use std::fmt;
use std::str::FromStr;
use std::time::Instant;

use rayon::prelude::*;

use crate::candidates::{generate, CandidateScratch, CandidateStrategy};
use crate::fitness::{apply_matrix_terms, Term};
use crate::matrix::{normalize_2d, FillScratch, ScoreMatrix, ScoreSource, SumScratch};
use crate::pipeline::{
    greedy_solver, word_caps, AlignConfig, AlignProfile, Alignments, FlatLinks, SolverConfig, CHUNK,
};
use crate::solve::{Directions, Links, MaxTheta, Solver, ThresholdAll};
use crate::subword::{check_max_units, UnitPairs, UnitStats};
use crate::units::{SegmentationTable, UnitBuf, UnitSentence};

// ---------------------------------------------------------------------------------------------
// Length-invariant aggregation of a unit block

/// How the unit scores of one word pair's block become one word-pair score. Both are
/// length-invariant: replacing every unit of a word by `k` identical copies leaves the score
/// unchanged (the length-bias property).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnitAgg {
    /// The symmetrised mean of best matches:
    /// `½ (1/n_i · Σ_{a∈i} max_{b∈j} s_ab + 1/n_j · Σ_{b∈j} max_{a∈i} s_ab)`.
    #[default]
    MeanBest,
    /// The block maximum `max_{a∈i, b∈j} s_ab`.
    Max,
}

impl fmt::Display for UnitAgg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            UnitAgg::MeanBest => "mean-best",
            UnitAgg::Max => "max",
        })
    }
}

impl FromStr for UnitAgg {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "mean-best" => Ok(UnitAgg::MeanBest),
            "max" => Ok(UnitAgg::Max),
            _ => Err(format!(
                "unknown unit aggregation {s:?} (expected mean-best or max)"
            )),
        }
    }
}

/// Scratch for [`aggregate_units`].
#[derive(Default)]
pub struct AggScratch {
    n_src: Vec<u32>,
    n_tgt: Vec<u32>,
    /// `row_best[a·m + j] = max_{b∈j} s_ab`.
    row_best: Vec<f32>,
    /// `col_best[b·l + i] = max_{a∈i} s_ab`.
    col_best: Vec<f32>,
    src_sum: Vec<f64>,
    tgt_sum: Vec<f64>,
}

/// Aggregate the unit matrix `u` (row-major, `src_parent.len() × tgt_parent.len()`, values
/// finite and `≥ 0`) to the `l × m` word matrix `out` with `agg`. `src_parent` / `tgt_parent`
/// give each unit's word (non-decreasing, every word has at least one unit). A word without
/// units gets a zero row or column.
///
/// Sums run in ascending unit order and `½(x + y)` is symmetric, so aggregating the transposed
/// unit matrix gives exactly the transposed word matrix.
#[allow(clippy::too_many_arguments)]
pub fn aggregate_units(
    agg: UnitAgg,
    src_parent: &[u16],
    tgt_parent: &[u16],
    l: usize,
    m: usize,
    u: &[f32],
    s: &mut AggScratch,
    out: &mut [f32],
) {
    let (lu, mu) = (src_parent.len(), tgt_parent.len());
    assert_eq!(u.len(), lu * mu, "unit matrix size");
    assert_eq!(out.len(), l * m, "word matrix size");
    match agg {
        UnitAgg::Max => {
            out.fill(0.0);
            for (a, &i) in src_parent.iter().enumerate() {
                let row = &u[a * mu..(a + 1) * mu];
                let dst = &mut out[i as usize * m..(i as usize + 1) * m];
                for (&x, &j) in row.iter().zip(tgt_parent) {
                    let o = &mut dst[j as usize];
                    if x > *o {
                        *o = x;
                    }
                }
            }
        }
        UnitAgg::MeanBest => {
            let count = |parent: &[u16], n: usize, v: &mut Vec<u32>| {
                v.clear();
                v.resize(n, 0);
                for &p in parent {
                    v[p as usize] += 1;
                }
            };
            count(src_parent, l, &mut s.n_src);
            count(tgt_parent, m, &mut s.n_tgt);
            s.row_best.clear();
            s.row_best.resize(lu * m, 0.0);
            s.col_best.clear();
            s.col_best.resize(mu * l, 0.0);
            for (a, &i) in src_parent.iter().enumerate() {
                let row = &u[a * mu..(a + 1) * mu];
                let rb = &mut s.row_best[a * m..(a + 1) * m];
                for (b, (&x, &j)) in row.iter().zip(tgt_parent).enumerate() {
                    let r = &mut rb[j as usize];
                    if x > *r {
                        *r = x;
                    }
                    let c = &mut s.col_best[b * l + i as usize];
                    if x > *c {
                        *c = x;
                    }
                }
            }
            s.src_sum.clear();
            s.src_sum.resize(l * m, 0.0);
            s.tgt_sum.clear();
            s.tgt_sum.resize(l * m, 0.0);
            for (a, &i) in src_parent.iter().enumerate() {
                let dst = &mut s.src_sum[i as usize * m..(i as usize + 1) * m];
                for (d, &x) in dst.iter_mut().zip(&s.row_best[a * m..(a + 1) * m]) {
                    *d += x as f64;
                }
            }
            for (b, &j) in tgt_parent.iter().enumerate() {
                let cb = &s.col_best[b * l..(b + 1) * l];
                for (i, &x) in cb.iter().enumerate() {
                    s.tgt_sum[i * m + j as usize] += x as f64;
                }
            }
            for i in 0..l {
                let ni = s.n_src[i] as f64;
                for j in 0..m {
                    let nj = s.n_tgt[j] as f64;
                    let k = i * m + j;
                    let a = if ni > 0.0 { s.src_sum[k] / ni } else { 0.0 };
                    let b = if nj > 0.0 { s.tgt_sum[k] / nj } else { 0.0 };
                    out[k] = (0.5 * (a + b)) as f32;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Scaling and weighting

/// How each source matrix is put on a common scale per sentence pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scaling {
    /// Divide by the matrix maximum (default).
    #[default]
    Max,
    /// Mean of within-row and within-column ranks (an arm of E-S4).
    Rank,
}

impl fmt::Display for Scaling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Scaling::Max => "max",
            Scaling::Rank => "rank",
        })
    }
}

impl FromStr for Scaling {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "max" => Ok(Scaling::Max),
            "rank" => Ok(Scaling::Rank),
            _ => Err(format!("unknown scaling {s:?} (expected max or rank)")),
        }
    }
}

/// Scratch for rank scaling.
#[derive(Default)]
pub struct RankScratch {
    order: Vec<(f32, u32)>,
    row: Vec<f64>,
    col: Vec<f64>,
}

/// `out[idx] = 1 − r/len` for every `(score, idx)` of `order` (positive scores of one line),
/// where `r` is the number of entries with a strictly larger score.
fn line_ranks(order: &mut [(f32, u32)], len: usize, out: &mut [f64]) {
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut first = 0;
    for k in 0..order.len() {
        if order[k].0 != order[first].0 {
            first = k;
        }
        out[order[k].1 as usize] = 1.0 - first as f64 / len as f64;
    }
}

/// Scale the `l × m` matrix `v` (finite, `≥ 0`) in place.
pub fn scale(scaling: Scaling, l: usize, m: usize, v: &mut [f32], s: &mut RankScratch) {
    debug_assert_eq!(v.len(), l * m);
    match scaling {
        Scaling::Max => {
            let mx = v.iter().copied().fold(0.0f32, f32::max);
            if mx > 0.0 {
                for x in v.iter_mut() {
                    *x /= mx;
                }
            }
        }
        Scaling::Rank => {
            s.row.clear();
            s.row.resize(l * m, 0.0);
            for i in 0..l {
                s.order.clear();
                s.order.extend(
                    v[i * m..(i + 1) * m]
                        .iter()
                        .enumerate()
                        .filter(|x| *x.1 > 0.0)
                        .map(|(j, &x)| (x, j as u32)),
                );
                line_ranks(&mut s.order, m, &mut s.row[i * m..(i + 1) * m]);
            }
            for j in 0..m {
                s.order.clear();
                s.order.extend(
                    (0..l)
                        .map(|i| (v[i * m + j], i as u32))
                        .filter(|x| x.0 > 0.0),
                );
                s.col.clear();
                s.col.resize(l, 0.0);
                line_ranks(&mut s.order, l, &mut s.col);
                for i in 0..l {
                    let k = i * m + j;
                    // Row part first, column part second: ½(x + y) = ½(y + x) exactly, so the
                    // transposed matrix gets exactly the transposed ranks.
                    v[k] = if v[k] > 0.0 {
                        (0.5 * (s.row[k] + s.col[i])) as f32
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// How the source weights `λ_k(i, j)` are set (RQ-S7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weighting {
    /// `λ_k` = base weight / sum of base weights, the same for every cell (the control arm).
    Constant,
    /// `λ_word = c/(c+κ)` with `c = min(df(e_i), df(f_j))` (0 for UNK); the other sources share
    /// `1 − λ_word` in proportion to their base weights (the word source's base weight is not
    /// used). `κ = 0` is word-only.
    FrequencyAware { kappa: f64 },
}

// ---------------------------------------------------------------------------------------------
// Sources

/// What a source sees of one sentence pair. The units are `None` for a pair over `max_units`.
pub struct PairEvidence<'a> {
    pub src_words: &'a [u32],
    pub tgt_words: &'a [u32],
    pub src_units: Option<UnitSentence<'a>>,
    pub tgt_units: Option<UnitSentence<'a>>,
}

/// Scratch shared by the sources of one thread (they fill one after another).
#[derive(Default)]
pub struct SourceScratch {
    pub fill: FillScratch,
    pub units: Vec<f32>,
    pub agg: AggScratch,
    /// Unit buffers of sources that expand words with their own tables ([`TableSource`]).
    pub bs: UnitBuf,
    pub bt: UnitBuf,
}

/// One kind of lexical evidence for word pairs (table: word, sub, gloss, morph).
pub trait EvidenceSource: Sync {
    /// Short name (for reports).
    fn name(&self) -> &str;
    /// Whether `fill` needs the units of the pair.
    fn needs_units(&self) -> bool {
        false
    }
    /// Write the raw scores `S(i, j)` (finite, `≥ 0`) of the pair into `out` (row-major
    /// `src_words.len() × tgt_words.len()`).
    fn fill(&self, pair: &PairEvidence<'_>, out: &mut [f32], s: &mut SourceScratch);
}

/// Word lexicon scores `score(e_i, f_j)`.
pub struct WordSource<'a>(pub &'a dyn ScoreSource);

impl EvidenceSource for WordSource<'_> {
    fn name(&self) -> &str {
        "word"
    }
    fn fill(&self, p: &PairEvidence<'_>, out: &mut [f32], s: &mut SourceScratch) {
        self.0.fill(p.src_words, p.tgt_words, out, &mut s.fill);
    }
}

/// Unit lexicon scores aggregated over each word pair's unit block.
pub struct SubwordSource<'a> {
    pub lex: &'a dyn ScoreSource,
    pub agg: UnitAgg,
}

impl EvidenceSource for SubwordSource<'_> {
    fn name(&self) -> &str {
        "sub"
    }
    fn needs_units(&self) -> bool {
        true
    }
    fn fill(&self, p: &PairEvidence<'_>, out: &mut [f32], s: &mut SourceScratch) {
        let (su, tu) = match (&p.src_units, &p.tgt_units) {
            (Some(a), Some(b)) => (a, b),
            _ => panic!("the subword source needs the pair's units"),
        };
        let n = su.len() * tu.len();
        if s.units.len() < n {
            s.units.resize(n, 0.0);
        }
        self.lex
            .fill(su.units, tu.units, &mut s.units[..n], &mut s.fill);
        aggregate_units(
            self.agg,
            su.parent,
            tu.parent,
            p.src_words.len(),
            p.tgt_words.len(),
            &s.units[..n],
            &mut s.agg,
            out,
        );
    }
}

/// Unit-lexicon scores over unit tables of the source's own, aggregated per word pair: the
/// lemma source (`score(lemma(e_i), lemma(f_j))`, the maximum over ambiguous
/// lemmas with [`UnitAgg::Max`]), or any granularity besides the aggregator's units. It needs
/// no units from the pair, so it also works where the pair has none (a word-level pass).
pub struct TableSource<'a> {
    pub name: &'a str,
    pub src: &'a SegmentationTable,
    pub tgt: &'a SegmentationTable,
    pub lex: &'a dyn ScoreSource,
    pub agg: UnitAgg,
}

impl EvidenceSource for TableSource<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn fill(&self, p: &PairEvidence<'_>, out: &mut [f32], s: &mut SourceScratch) {
        let SourceScratch {
            fill,
            units,
            agg,
            bs,
            bt,
        } = s;
        let su = self.src.expand(p.src_words, bs);
        let tu = self.tgt.expand(p.tgt_words, bt);
        let n = su.len() * tu.len();
        if units.len() < n {
            units.resize(n, 0.0);
        }
        self.lex.fill(su.units, tu.units, &mut units[..n], fill);
        aggregate_units(
            self.agg,
            su.parent,
            tu.parent,
            p.src_words.len(),
            p.tgt_words.len(),
            &units[..n],
            agg,
            out,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The aggregator

/// What the weights leave active.
#[derive(Clone, Debug, PartialEq)]
enum Plan {
    /// One source (index into `sources`, 0 = word).
    Single(usize),
    /// Constant `λ` per active source: `(index, λ)`.
    Constant(Vec<(usize, f64)>),
    /// Frequency-aware: `κ > 0`, and the other sources' shares of `1 − λ_word`.
    Frequency {
        kappa: f64,
        shares: Vec<(usize, f64)>,
    },
}

/// Builds the word-level matrix `W` from several evidence sources.
pub struct EvidenceAggregator<'a> {
    scaling: Scaling,
    weighting: Weighting,
    /// `sources[0]` is the word source; the base weights are parallel.
    sources: Vec<Box<dyn EvidenceSource + 'a>>,
    weights: Vec<f64>,
    src_df: &'a [u32],
    tgt_df: &'a [u32],
    /// Matrix-only fitness terms applied to `W` after aggregation (and to the word source's
    /// matrix of a fallback pair), before 2D normalisation.
    post: Vec<Term>,
}

/// Per-thread scratch for [`EvidenceAggregator::build`].
#[derive(Default)]
pub struct AggregatorScratch {
    pub source: SourceScratch,
    bufs: Vec<Vec<f32>>,
    rank: RankScratch,
}

impl<'a> EvidenceAggregator<'a> {
    /// An aggregator with the word source `word` (base weight `word_weight`) and the word
    /// document frequencies per side (indexed by word id; ids beyond count as 0).
    pub fn new(
        word: Box<dyn EvidenceSource + 'a>,
        word_weight: f64,
        src_df: &'a [u32],
        tgt_df: &'a [u32],
        scaling: Scaling,
        weighting: Weighting,
    ) -> Self {
        EvidenceAggregator {
            scaling,
            weighting,
            sources: vec![word],
            weights: vec![word_weight],
            src_df,
            tgt_df,
            post: Vec::new(),
        }
    }

    /// Apply these matrix-only fitness terms ([`Term::matrix_only`], e.g. the diagonal prior)
    /// to the aggregated matrix `W` of every pair, as the word-level pipeline applies them to
    /// the word matrix.
    ///
    /// # Panics
    /// If a term is not matrix-only.
    pub fn with_post(mut self, terms: Vec<Term>) -> Self {
        if let Some(t) = terms.iter().find(|t| !t.matrix_only()) {
            panic!("fitness term {t} is not matrix-only");
        }
        self.post = terms;
        self
    }

    /// Add a non-word source with base weight `weight`.
    pub fn add(mut self, source: Box<dyn EvidenceSource + 'a>, weight: f64) -> Self {
        self.sources.push(source);
        self.weights.push(weight);
        self
    }

    /// Check the weights.
    pub fn check(&self) -> Result<(), String> {
        if self.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
            return Err(format!(
                "source weights must be finite and >= 0: {:?}",
                self.weights
            ));
        }
        match self.weighting {
            Weighting::Constant => {
                if self.weights.iter().sum::<f64>() <= 0.0 {
                    return Err("at least one source weight must be > 0".into());
                }
            }
            Weighting::FrequencyAware { kappa } => {
                if !(kappa.is_finite() && kappa >= 0.0) {
                    return Err(format!("kappa must be finite and >= 0, got {kappa}"));
                }
            }
        }
        Ok(())
    }

    fn plan(&self) -> Plan {
        match self.weighting {
            Weighting::Constant => {
                let total: f64 = self.weights.iter().sum();
                let active: Vec<(usize, f64)> = self
                    .weights
                    .iter()
                    .enumerate()
                    .filter(|x| *x.1 > 0.0)
                    .map(|(k, &w)| (k, w / total))
                    .collect();
                if active.len() == 1 {
                    Plan::Single(active[0].0)
                } else {
                    Plan::Constant(active)
                }
            }
            Weighting::FrequencyAware { kappa } => {
                let other: f64 = self.weights[1..].iter().sum();
                if kappa == 0.0 || other <= 0.0 {
                    return Plan::Single(0);
                }
                let shares = (1..self.weights.len())
                    .filter(|&k| self.weights[k] > 0.0)
                    .map(|k| (k, self.weights[k] / other))
                    .collect();
                Plan::Frequency { kappa, shares }
            }
        }
    }

    /// Whether some source that the weights can activate needs units.
    pub fn needs_units(&self) -> bool {
        let used = |k: usize| self.sources[k].needs_units();
        match self.plan() {
            Plan::Single(k) => used(k),
            Plan::Constant(v) => v.iter().any(|x| used(x.0)),
            Plan::Frequency { shares, .. } => used(0) || shares.iter().any(|x| used(x.0)),
        }
    }

    /// The sources' names, word first.
    pub fn source_names(&self) -> Vec<&str> {
        self.sources.iter().map(|s| s.name()).collect()
    }

    /// Fill `out` (resized to `l·m`) with `W` for `pair`. Returns `true` when the pair fell
    /// back to the word source alone (raw) because it has no units and an active source needs
    /// them.
    ///
    /// # Panics
    /// If [`EvidenceAggregator::check`] fails.
    pub fn build(
        &self,
        pair: &PairEvidence<'_>,
        sc: &mut AggregatorScratch,
        out: &mut Vec<f32>,
    ) -> bool {
        self.build_with(&self.plan(), pair, sc, out)
    }

    fn build_with(
        &self,
        plan: &Plan,
        pair: &PairEvidence<'_>,
        sc: &mut AggregatorScratch,
        out: &mut Vec<f32>,
    ) -> bool {
        let fallback = self.build_raw(plan, pair, sc, out);
        apply_matrix_terms(&self.post, pair.src_words.len(), pair.tgt_words.len(), out);
        fallback
    }

    /// [`EvidenceAggregator::build_with`] without the post terms.
    fn build_raw(
        &self,
        plan: &Plan,
        pair: &PairEvidence<'_>,
        sc: &mut AggregatorScratch,
        out: &mut Vec<f32>,
    ) -> bool {
        let (l, m) = (pair.src_words.len(), pair.tgt_words.len());
        let n = l * m;
        out.clear();
        out.resize(n, 0.0);
        let have_units = pair.src_units.is_some() && pair.tgt_units.is_some();
        let fill_scaled =
            |k: usize, dst: &mut [f32], sc_src: &mut SourceScratch, rank: &mut RankScratch| {
                self.sources[k].fill(pair, dst, sc_src);
                scale(self.scaling, l, m, dst, rank);
            };
        let needs = |k: usize| self.sources[k].needs_units();
        let fallback = !have_units
            && match plan {
                Plan::Single(k) => needs(*k),
                Plan::Constant(v) => v.iter().any(|x| needs(x.0)),
                Plan::Frequency { shares, .. } => shares.iter().any(|x| needs(x.0)),
            };
        if fallback {
            self.sources[0].fill(pair, out, &mut sc.source);
            return true;
        }
        let AggregatorScratch { source, bufs, rank } = sc;
        if bufs.len() < self.sources.len() {
            bufs.resize_with(self.sources.len(), Vec::new);
        }
        match plan {
            Plan::Single(k) => {
                self.sources[*k].fill(pair, out, source);
                if self.scaling == Scaling::Rank {
                    scale(Scaling::Rank, l, m, out, rank);
                }
            }
            Plan::Constant(active) => {
                for &(k, _) in active {
                    bufs[k].clear();
                    bufs[k].resize(n, 0.0);
                    fill_scaled(k, &mut bufs[k], source, rank);
                }
                for (c, o) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for &(k, lam) in active {
                        acc += lam * bufs[k][c] as f64;
                    }
                    *o = acc as f32;
                }
            }
            Plan::Frequency { kappa, shares } => {
                for k in std::iter::once(0).chain(shares.iter().map(|x| x.0)) {
                    bufs[k].clear();
                    bufs[k].resize(n, 0.0);
                    fill_scaled(k, &mut bufs[k], source, rank);
                }
                let df = |v: &[u32], w: u32| v.get(w as usize).copied().unwrap_or(0) as f64;
                for (i, &e) in pair.src_words.iter().enumerate() {
                    let ce = df(self.src_df, e);
                    for (j, &f) in pair.tgt_words.iter().enumerate() {
                        let c = ce.min(df(self.tgt_df, f));
                        let lw = c / (c + kappa);
                        let k0 = i * m + j;
                        let mut rest = 0.0f64;
                        for &(k, share) in shares {
                            rest += share * bufs[k][k0] as f64;
                        }
                        out[k0] = (lw * bufs[0][k0] as f64 + (1.0 - lw) * rest) as f32;
                    }
                }
            }
        }
        false
    }
}

/// An aggregator whose sources need no units, as a [`ScoreSource`]: word-level passes (and
/// anything else that takes a matrix source) then run on the combined evidence `W`, e.g. word
/// association mixed with the glossary ("hybrid") or with lemma association. The
/// aggregator's post terms apply; a caller that adds the diagonal prior itself leaves them
/// empty. Per-thread scratch lives in a thread-local (the `ScoreSource` interface has no room
/// for it), which does not affect the result.
///
/// # Panics
/// In `fill`, if a source that the weights activate needs units.
pub struct AggSource<'a>(pub EvidenceAggregator<'a>);

thread_local! {
    static AGG_SCRATCH: std::cell::RefCell<(AggregatorScratch, Vec<f32>)> =
        std::cell::RefCell::new((AggregatorScratch::default(), Vec::new()));
}

impl ScoreSource for AggSource<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], _s: &mut FillScratch) {
        assert!(
            !self.0.needs_units(),
            "AggSource takes sources that need no units"
        );
        let pair = PairEvidence {
            src_words: src,
            tgt_words: tgt,
            src_units: None,
            tgt_units: None,
        };
        AGG_SCRATCH.with(|c| {
            let (sc, buf) = &mut *c.borrow_mut();
            self.0.build(&pair, sc, buf);
            out.copy_from_slice(buf);
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Aligning many pairs

/// Thread-time per stage of hybrid alignment (only with profiling on). `base.fill_ns` is the
/// whole evidence build (every source, scaling, combination).
#[derive(Clone, Copy, Debug, Default)]
pub struct HybridProfile {
    pub base: AlignProfile,
    /// Unit-matrix cells filled by unit-level sources.
    pub unit_cells: u64,
}

struct ChunkOut {
    fwd: FlatLinks,
    inv: FlatLinks,
    joint: FlatLinks,
    fallbacks: u64,
    prof: HybridProfile,
}

#[derive(Default)]
struct Scratch<S: Default> {
    solver: S,
    links: Links,
    agg: AggregatorScratch,
    mat: Vec<f32>,
    sums: SumScratch,
    bs: UnitBuf,
    bt: UnitBuf,
}

/// The evidence of pair `p`: units only when needed and within `max_units`.
fn evidence<'p, P: UnitPairs>(
    pairs: &'p P,
    p: usize,
    want_units: bool,
    max_units: usize,
    bs: &'p mut UnitBuf,
    bt: &'p mut UnitBuf,
) -> PairEvidence<'p> {
    let (ws, wt) = pairs.words(p);
    let (su, tu) = if want_units {
        let (su, tu) = pairs.units(p, bs, bt);
        if su.len().max(tu.len()) > max_units {
            (None, None)
        } else {
            (Some(su), Some(tu))
        }
    } else {
        (None, None)
    };
    PairEvidence {
        src_words: ws,
        tgt_words: wt,
        src_units: su,
        tgt_units: tu,
    }
}

fn run<P: UnitPairs, S: Solver>(
    pairs: &P,
    agg: &EvidenceAggregator,
    normalize: bool,
    max_units: usize,
    solver: &S,
    profile: bool,
) -> (Alignments, UnitStats, Option<HybridProfile>) {
    let n = pairs.len();
    let dirs = solver.directions();
    let plan = agg.plan();
    let want_units = agg.needs_units();
    let chunks: Vec<ChunkOut> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(Scratch::<S::Scratch>::default, |sc, c| {
            swa_common::cancel::check();
            let mut o = ChunkOut {
                fwd: FlatLinks::default(),
                inv: FlatLinks::default(),
                joint: FlatLinks::default(),
                fallbacks: 0,
                prof: HybridProfile::default(),
            };
            let Scratch {
                solver: ss,
                links,
                agg: asc,
                mat,
                sums,
                bs,
                bt,
            } = sc;
            for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                let t0 = profile.then(Instant::now);
                let ev = evidence(pairs, p, want_units, max_units, bs, bt);
                let (l, m) = (ev.src_words.len(), ev.tgt_words.len());
                if profile {
                    if let (Some(a), Some(b)) = (&ev.src_units, &ev.tgt_units) {
                        o.prof.unit_cells += (a.len() * b.len()) as u64;
                    }
                }
                o.fallbacks += u64::from(agg.build_with(&plan, &ev, asc, mat));
                let mut wm = ScoreMatrix::new(l, m, mat);
                let t1 = profile.then(Instant::now);
                if normalize {
                    normalize_2d(&mut wm, sums);
                }
                let t2 = profile.then(Instant::now);
                solver.solve_pair(&wm, ev.src_words, ev.tgt_words, ss, links);
                if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
                    let pr = &mut o.prof.base;
                    pr.fill_ns += (t1 - t0).as_nanos() as u64;
                    pr.normalize_ns += (t2 - t1).as_nanos() as u64;
                    pr.solve_ns += t2.elapsed().as_nanos() as u64;
                    pr.pairs += 1;
                    pr.cells += (l * m) as u64;
                }
                match dirs {
                    Directions::Both => {
                        o.fwd.push(&links.fwd);
                        o.inv.push(&links.inv);
                    }
                    Directions::Joint => o.joint.push(&links.joint),
                }
            }
            o
        })
        .collect();
    let mut al = Alignments {
        directions: dirs,
        fwd: FlatLinks::default(),
        inv: FlatLinks::default(),
        joint: FlatLinks::default(),
    };
    let mut stats = UnitStats::default();
    let mut prof = HybridProfile::default();
    for c in chunks {
        al.fwd.append(c.fwd);
        al.inv.append(c.inv);
        al.joint.append(c.joint);
        stats.fallbacks += c.fallbacks;
        prof.base.add(&c.prof.base);
        prof.unit_cells += c.prof.unit_cells;
    }
    for f in [&mut al.fwd, &mut al.inv, &mut al.joint] {
        f.pad_to(n);
    }
    (al, stats, profile.then_some(prof))
}

/// Align every pair of `pairs` on the aggregated word matrix (experiment C), on the current
/// rayon pool. Pairs with more than `max_units` units on a side use the word source alone
/// (counted in [`UnitStats::fallbacks`]).
///
/// # Panics
/// If the aggregator fails [`EvidenceAggregator::check`] or `max_units` fails
/// [`check_max_units`].
pub fn align_hybrid_many<P: UnitPairs>(
    pairs: &P,
    agg: &EvidenceAggregator,
    cfg: &AlignConfig,
    max_units: usize,
    profile: bool,
) -> (Alignments, UnitStats, Option<HybridProfile>) {
    if let Err(e) = agg.check().and_then(|()| check_max_units(max_units)) {
        panic!("{e}");
    }
    let normalize = cfg.normalize_2d();
    match cfg.solver {
        SolverConfig::MaxTheta { theta, ties } => run(
            pairs,
            agg,
            normalize,
            max_units,
            &MaxTheta { theta, ties },
            profile,
        ),
        SolverConfig::ThresholdAll { theta } => run(
            pairs,
            agg,
            normalize,
            max_units,
            &ThresholdAll { theta },
            profile,
        ),
        SolverConfig::Greedy(g) => {
            let solver = greedy_solver(g, |rule| {
                let (first, _, _) =
                    align_hybrid_many(pairs, agg, &AlignConfig::first_pass(rule), max_units, false);
                word_caps(&first, pairs.len(), |p| pairs.words(p).1, rule)
            });
            run(pairs, agg, normalize, max_units, &solver, profile)
        }
        SolverConfig::Moore(m) => run(
            pairs,
            agg,
            normalize,
            max_units,
            &crate::solve::Moore::new(m),
            profile,
        ),
    }
}

/// The candidate set of every pair (experiment E4) on the aggregated word matrix.
///
/// # Panics
/// If the aggregator fails [`EvidenceAggregator::check`] or `max_units` fails
/// [`check_max_units`].
pub fn candidates_hybrid_many<P: UnitPairs>(
    pairs: &P,
    agg: &EvidenceAggregator,
    normalize: bool,
    strategy: CandidateStrategy,
    max_units: usize,
) -> FlatLinks {
    if let Err(e) = agg.check().and_then(|()| check_max_units(max_units)) {
        panic!("{e}");
    }
    let n = pairs.len();
    let plan = agg.plan();
    let want_units = agg.needs_units();
    let chunks: Vec<FlatLinks> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || {
                (
                    AggregatorScratch::default(),
                    Vec::new(),
                    SumScratch::default(),
                    CandidateScratch::default(),
                    Vec::new(),
                    UnitBuf::default(),
                    UnitBuf::default(),
                )
            },
            |(asc, mat, sums, ts, cand, bs, bt), c| {
                let mut o = FlatLinks::default();
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let ev = evidence(pairs, p, want_units, max_units, bs, bt);
                    let (l, m) = (ev.src_words.len(), ev.tgt_words.len());
                    agg.build_with(&plan, &ev, asc, mat);
                    let mut wm = ScoreMatrix::new(l, m, mat);
                    if normalize {
                        normalize_2d(&mut wm, sums);
                    }
                    generate(&wm, strategy, ts, cand);
                    o.push(cand);
                }
                o
            },
        )
        .collect();
    let mut out = FlatLinks::default();
    for c in chunks {
        out.append(c);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The word + subword configuration of experiment C, as named on the command line

/// The weighting of the word + subword hybrid (experiment C).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HybridWeighting {
    /// Constant `λ_word = word`, `λ_sub = 1 − word`.
    Const { word: f64 },
    /// Frequency-aware `λ_word = c/(c+κ)`, `λ_sub = 1 − λ_word`.
    Freq { kappa: f64 },
}

/// A word + subword hybrid configuration: `const:L` or `freq:K`, optionally followed by
/// `:rank` (scaling, default max) and `:max` (unit aggregation, default mean-best), e.g.
/// `freq:100:rank`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridSpec {
    pub weighting: HybridWeighting,
    pub scaling: Scaling,
    pub agg: UnitAgg,
}

impl fmt::Display for HybridSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.weighting {
            HybridWeighting::Const { word } => write!(f, "const:{word}")?,
            HybridWeighting::Freq { kappa } => write!(f, "freq:{kappa}")?,
        }
        if self.scaling != Scaling::default() {
            write!(f, ":{}", self.scaling)?;
        }
        if self.agg != UnitAgg::default() {
            write!(f, ":{}", self.agg)?;
        }
        Ok(())
    }
}

impl FromStr for HybridSpec {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = |why: &str| {
            format!("hybrid {s:?}: {why} (expected const:L or freq:K, then optionally :rank and/or :max)")
        };
        let mut it = s.split(':');
        let kind = it.next().unwrap_or("");
        let v: f64 = it
            .next()
            .ok_or_else(|| bad("missing value"))?
            .parse()
            .map_err(|_| bad("value is not a number"))?;
        if !(v.is_finite() && v >= 0.0) {
            return Err(bad("value must be finite and >= 0"));
        }
        let weighting = match kind {
            "const" if v <= 1.0 => HybridWeighting::Const { word: v },
            "const" => return Err(bad("the constant word weight must be in [0, 1]")),
            "freq" => HybridWeighting::Freq { kappa: v },
            _ => return Err(bad("unknown weighting")),
        };
        let mut spec = HybridSpec {
            weighting,
            scaling: Scaling::default(),
            agg: UnitAgg::default(),
        };
        for t in it {
            match t {
                "max" => spec.agg = UnitAgg::Max,
                "mean-best" => spec.agg = UnitAgg::MeanBest,
                "rank" => spec.scaling = Scaling::Rank,
                "max-scaling" => spec.scaling = Scaling::Max,
                _ => return Err(bad(&format!("unknown option {t:?}"))),
            }
        }
        Ok(spec)
    }
}

impl HybridSpec {
    /// The aggregator for this configuration over a word lexicon `wlex` and a unit lexicon
    /// `ulex`, with the word document frequencies `src_df` / `tgt_df`.
    pub fn aggregator<'a>(
        &self,
        wlex: &'a dyn ScoreSource,
        ulex: &'a dyn ScoreSource,
        src_df: &'a [u32],
        tgt_df: &'a [u32],
    ) -> EvidenceAggregator<'a> {
        let (ww, weighting) = match self.weighting {
            HybridWeighting::Const { word } => (word, Weighting::Constant),
            HybridWeighting::Freq { kappa } => (0.0, Weighting::FrequencyAware { kappa }),
        };
        let sub_w = match self.weighting {
            HybridWeighting::Const { word } => 1.0 - word,
            HybridWeighting::Freq { .. } => 1.0,
        };
        EvidenceAggregator::new(
            Box::new(WordSource(wlex)),
            ww,
            src_df,
            tgt_df,
            self.scaling,
            weighting,
        )
        .add(
            Box::new(SubwordSource {
                lex: ulex,
                agg: self.agg,
            }),
            sub_w,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooc::{CoocCounts, CountMode};
    use crate::input::TrainingCorpus;
    use crate::lexicon::Lexicon;
    use crate::matrix::HybridLexicon;
    use crate::metric::Metric;
    use crate::pipeline::{align_many, candidates_many};
    use crate::project::Projection;
    use crate::segment::{BpeOptions, GranularitySpec};
    use crate::solve::topk::TopKMode;
    use crate::subword::tests::{bpe_setup, corpus};
    use crate::subword::{align_units_many, CorpusUnits, UnitAlignConfig};
    use crate::units::Granularity;
    use proptest::prelude::*;
    use swa_common::corpus::ReadOptions;

    fn agg_run(agg: UnitAgg, sp: &[u16], tp: &[u16], u: &[f32]) -> Vec<f32> {
        let l = sp.last().map_or(0, |&x| x as usize + 1);
        let m = tp.last().map_or(0, |&x| x as usize + 1);
        let mut out = vec![0.0; l * m];
        aggregate_units(agg, sp, tp, l, m, u, &mut AggScratch::default(), &mut out);
        out
    }

    #[test]
    fn hand_computed_aggregation() {
        // Source word 0 = units a0 a1, word 1 = a2; target word 0 = b0, word 1 = b1 b2.
        let sp = [0, 0, 1];
        let tp = [0, 1, 1];
        #[rustfmt::skip]
        let u = [0.2, 0.4, 0.0,
                 0.6, 0.1, 0.3,
                 0.0, 0.5, 0.7];
        let max = agg_run(UnitAgg::Max, &sp, &tp, &u);
        assert_eq!(max, vec![0.6, 0.4, 0.0, 0.7]);
        // (0,0): ½((0.2 + 0.6)/2 + 0.6) = 0.5; (0,1): ½((0.4 + 0.3)/2 + (0.4 + 0.3)/2) = 0.35;
        // (1,0): 0; (1,1): ½(0.7 + (0.5 + 0.7)/2) = 0.65.
        let mb = agg_run(UnitAgg::MeanBest, &sp, &tp, &u);
        for (a, b) in mb.iter().zip([0.5, 0.35, 0.0, 0.65]) {
            assert!((a - b).abs() < 1e-6, "{mb:?}");
        }
    }

    #[test]
    fn one_unit_words_give_the_unit_matrix() {
        let u: Vec<f32> = (0..12).map(|x| x as f32 * 0.37).collect();
        let sp: Vec<u16> = (0..3).collect();
        let tp: Vec<u16> = (0..4).collect();
        for agg in [UnitAgg::Max, UnitAgg::MeanBest] {
            assert_eq!(agg_run(agg, &sp, &tp, &u), u);
        }
    }

    /// Parents (non-decreasing, every word has ≥ 1 unit) and a matrix.
    fn arb_case() -> impl Strategy<Value = (Vec<u16>, Vec<u16>, Vec<f32>)> {
        let parents = || {
            prop::collection::vec(1usize..4, 1..5).prop_map(|ns| {
                ns.iter()
                    .enumerate()
                    .flat_map(|(w, &n)| std::iter::repeat_n(w as u16, n))
                    .collect::<Vec<u16>>()
            })
        };
        (parents(), parents()).prop_flat_map(|(sp, tp)| {
            let n = sp.len() * tp.len();
            (
                Just(sp),
                Just(tp),
                prop::collection::vec(prop_oneof![Just(0.0f32), 0.0f32..1.0], n),
            )
        })
    }

    fn transpose(l: usize, m: usize, v: &[f32]) -> Vec<f32> {
        let mut t = vec![0.0; l * m];
        for i in 0..l {
            for j in 0..m {
                t[j * l + i] = v[i * m + j];
            }
        }
        t
    }

    /// Replace every unit of source word `w` by `k` identical copies (rows duplicated).
    fn replicate_src(sp: &[u16], tp: &[u16], u: &[f32], w: u16, k: usize) -> (Vec<u16>, Vec<f32>) {
        let mu = tp.len();
        let (mut sp2, mut u2) = (Vec::new(), Vec::new());
        for (a, &p) in sp.iter().enumerate() {
            let reps = if p == w { k } else { 1 };
            for _ in 0..reps {
                sp2.push(p);
                u2.extend_from_slice(&u[a * mu..(a + 1) * mu]);
            }
        }
        (sp2, u2)
    }

    proptest! {
        /// the re-solve and subword-source aggregates are length-invariant.
        /// Replacing every unit of a word by k identical copies leaves every word-pair score
        /// unchanged (max: bitwise; mean-best: up to summation rounding), and splitting a
        /// one-unit word in two leaves it bitwise unchanged.
        #[test]
        fn aggregates_are_length_invariant((sp, tp, u) in arb_case(), w in 0u16..4, k in 2usize..4) {
            let l = *sp.last().unwrap() as usize + 1;
            let w = w % l as u16;
            let (sp2, u2) = replicate_src(&sp, &tp, &u, w, k);
            let a = agg_run(UnitAgg::Max, &sp, &tp, &u);
            prop_assert_eq!(&a, &agg_run(UnitAgg::Max, &sp2, &tp, &u2));
            let a = agg_run(UnitAgg::MeanBest, &sp, &tp, &u);
            let b = agg_run(UnitAgg::MeanBest, &sp2, &tp, &u2);
            for (x, y) in a.iter().zip(&b) {
                prop_assert!((x - y).abs() <= 1e-6 * x.abs().max(1.0), "{} vs {}", x, y);
            }
            if sp.iter().filter(|&&p| p == w).count() == 1 {
                let (sp3, u3) = replicate_src(&sp, &tp, &u, w, 2);
                prop_assert_eq!(&a, &agg_run(UnitAgg::MeanBest, &sp3, &tp, &u3));
            }
            // mean-best never exceeds the block maximum
            let mx = agg_run(UnitAgg::Max, &sp, &tp, &u);
            for (x, y) in a.iter().zip(&mx) {
                prop_assert!(x <= y);
            }
        }

        /// Aggregating the transposed unit matrix gives exactly the transposed word matrix.
        #[test]
        fn aggregation_commutes_with_transposition((sp, tp, u) in arb_case()) {
            let (l, m) = (*sp.last().unwrap() as usize + 1, *tp.last().unwrap() as usize + 1);
            let ut = transpose(sp.len(), tp.len(), &u);
            for agg in [UnitAgg::Max, UnitAgg::MeanBest] {
                let a = agg_run(agg, &sp, &tp, &u);
                let b = agg_run(agg, &tp, &sp, &ut);
                prop_assert_eq!(transpose(l, m, &a), b);
            }
        }

        /// Scaling: values in [0, 1], zeros stay zero, the maximum becomes 1 (max) or the best
        /// cell of its row and column gets 1 (rank); invariant under positive scaling of the
        /// input (bitwise for powers of two), and transposition-exact.
        #[test]
        fn scaling_properties((sp, tp, u) in arb_case()) {
            let (l, m) = (sp.len(), tp.len());
            for sc in [Scaling::Max, Scaling::Rank] {
                let mut a = u.clone();
                scale(sc, l, m, &mut a, &mut RankScratch::default());
                for (x, y) in a.iter().zip(&u) {
                    prop_assert!((0.0..=1.0).contains(x));
                    prop_assert_eq!(*x == 0.0, *y == 0.0);
                }
                if u.iter().any(|&x| x > 0.0) && sc == Scaling::Max {
                    prop_assert_eq!(a.iter().copied().fold(0.0f32, f32::max), 1.0);
                }
                for c in [4.0f32, 0.125] {
                    let mut b: Vec<f32> = u.iter().map(|x| x * c).collect();
                    scale(sc, l, m, &mut b, &mut RankScratch::default());
                    prop_assert_eq!(&a, &b);
                }
                let mut t = transpose(l, m, &u);
                scale(sc, m, l, &mut t, &mut RankScratch::default());
                prop_assert_eq!(transpose(l, m, &a), t);
            }
        }
    }

    #[test]
    fn hand_computed_ranks() {
        // [[3, 1, 0], [3, 2, 2]]: row ranks (m = 3): [1, 2/3, 0], [1, 2/3, 2/3];
        // column ranks (l = 2): [1, 1/2, 0], [1, 1, 1].
        let mut v = vec![3.0, 1.0, 0.0, 3.0, 2.0, 2.0];
        scale(Scaling::Rank, 2, 3, &mut v, &mut RankScratch::default());
        let want = [
            1.0,
            0.5 * (2.0 / 3.0 + 0.5),
            0.0,
            1.0,
            0.5 * (2.0 / 3.0 + 1.0),
            0.5 * (2.0 / 3.0 + 1.0),
        ];
        for (a, b) in v.iter().zip(want) {
            assert!((a - b as f32).abs() < 1e-7, "{v:?}");
        }
        // scaling by 3 does not change ranks
        let mut w = vec![9.0, 3.0, 0.0, 9.0, 6.0, 6.0];
        scale(Scaling::Rank, 2, 3, &mut w, &mut RankScratch::default());
        assert_eq!(v, w);
    }

    /// A source that multiplies another source's scores by `c` (the scaling-invariance test,
    /// and an example of a third kind of source).
    struct Scaled<'a> {
        inner: &'a dyn EvidenceSource,
        c: f32,
    }

    impl EvidenceSource for Scaled<'_> {
        fn name(&self) -> &str {
            "scaled"
        }
        fn needs_units(&self) -> bool {
            self.inner.needs_units()
        }
        fn fill(&self, p: &PairEvidence<'_>, out: &mut [f32], s: &mut SourceScratch) {
            self.inner.fill(p, out, s);
            out.iter_mut().for_each(|x| *x *= self.c);
        }
    }

    struct Setup {
        tc: TrainingCorpus,
        g: Granularity,
        wlex: Lexicon,
        ulex: Lexicon,
    }

    fn setup(seed: u64, lines: usize, merges: usize) -> Setup {
        let tc = corpus(seed, lines);
        let (g, wlex, ulex) = bpe_setup(&tc, merges);
        Setup { tc, g, wlex, ulex }
    }

    impl Setup {
        fn pairs(&self) -> CorpusUnits<'_> {
            CorpusUnits {
                corpus: &self.tc.corpus,
                src: &self.g.src,
                tgt: &self.g.tgt,
            }
        }
        fn agg(&self, spec: &str) -> EvidenceAggregator<'_> {
            let cc = self.wlex.counts();
            spec.parse::<HybridSpec>()
                .unwrap()
                .aggregator(&self.wlex, &self.ulex, &cc.src_df, &cc.tgt_df)
        }
        /// W of every pair.
        fn matrices(&self, agg: &EvidenceAggregator) -> Vec<Vec<f32>> {
            let pairs = self.pairs();
            let mut sc = AggregatorScratch::default();
            let (mut bs, mut bt) = (UnitBuf::default(), UnitBuf::default());
            (0..pairs.len())
                .map(|p| {
                    let ev = evidence(&pairs, p, true, 400, &mut bs, &mut bt);
                    let mut out = Vec::new();
                    assert!(!agg.build(&ev, &mut sc, &mut out));
                    out
                })
                .collect()
        }
        fn source_matrices(&self, src: &dyn EvidenceSource) -> Vec<Vec<f32>> {
            let pairs = self.pairs();
            let mut sc = SourceScratch::default();
            let (mut bs, mut bt) = (UnitBuf::default(), UnitBuf::default());
            (0..pairs.len())
                .map(|p| {
                    let ev = evidence(&pairs, p, true, 400, &mut bs, &mut bt);
                    let mut out = vec![0.0; ev.src_words.len() * ev.tgt_words.len()];
                    src.fill(&ev, &mut out, &mut sc);
                    out
                })
                .collect()
        }
        fn word_alignments(&self, cfg: &AlignConfig) -> Alignments {
            let c = &self.tc.corpus;
            align_many(c.n_pairs(), |p| c.pair(p), &self.wlex, cfg, false).0
        }
    }

    fn cfgs() -> Vec<AlignConfig> {
        vec![
            AlignConfig::default(),
            AlignConfig {
                normalize: false,
                solver: SolverConfig::MaxTheta {
                    theta: 0.0,
                    ties: crate::solve::Ties::First,
                },
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::ThresholdAll { theta: 0.1 },
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::Greedy(crate::solve::GreedyConfig {
                    src_cap: 2,
                    candidates: "union:3".parse().unwrap(),
                    ..crate::solve::GreedyConfig::with_min_gain(0.05)
                }),
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::Greedy(crate::solve::GreedyConfig {
                    alpha: 0.5,
                    lambda: Some(0.75),
                    word_caps: Some("at-least".parse().unwrap()),
                    ..crate::solve::GreedyConfig::with_min_gain(0.02)
                }),
            },
        ]
    }

    /// one source with weight 1 reproduces that source's matrix exactly (raw
    /// under max scaling, its ranks under rank scaling).
    #[test]
    fn one_source_with_weight_one_reproduces_it() {
        let s = setup(3, 800, 40);
        let word = s.source_matrices(&WordSource(&s.wlex));
        for agg in [UnitAgg::MeanBest, UnitAgg::Max] {
            let sub = s.source_matrices(&SubwordSource { lex: &s.ulex, agg });
            let tag = if agg == UnitAgg::Max { ":max" } else { "" };
            assert_eq!(s.matrices(&s.agg(&format!("const:0{tag}"))), sub);
            assert_eq!(s.matrices(&s.agg(&format!("const:1{tag}"))), word);
            // rank scaling: the source's rank matrix
            let ranked: Vec<Vec<f32>> = sub
                .iter()
                .enumerate()
                .map(|(p, v)| {
                    let (ws, wt) = s.tc.corpus.pair(p);
                    let mut v = v.clone();
                    scale(
                        Scaling::Rank,
                        ws.len(),
                        wt.len(),
                        &mut v,
                        &mut RankScratch::default(),
                    );
                    v
                })
                .collect();
            assert_eq!(s.matrices(&s.agg(&format!("const:0:rank{tag}"))), ranked);
        }
        // a sub source in the general (multi-source) path with weight 1 of 1 is the same
        let cc = s.wlex.counts();
        let sub = SubwordSource {
            lex: &s.ulex,
            agg: UnitAgg::MeanBest,
        };
        let a = EvidenceAggregator::new(
            Box::new(WordSource(&s.wlex)),
            0.0,
            &cc.src_df,
            &cc.tgt_df,
            Scaling::Max,
            Weighting::Constant,
        )
        .add(
            Box::new(SubwordSource {
                lex: &s.ulex,
                agg: UnitAgg::MeanBest,
            }),
            1.0,
        );
        assert_eq!(s.matrices(&a), s.source_matrices(&sub));
    }

    /// κ = 0 (and a constant word weight of 1) reproduces word-only alignment,
    /// i.e. experiment A, exactly, for every solver; so do the E4 candidates.
    #[test]
    fn kappa_zero_is_word_only() {
        let s = setup(5, 1200, 40);
        let pairs = s.pairs();
        for cfg in cfgs() {
            let a = s.word_alignments(&cfg);
            for spec in ["freq:0", "const:1", "freq:0:max"] {
                let agg = s.agg(spec);
                let (b, st, _) = align_hybrid_many(&pairs, &agg, &cfg, 400, false);
                assert_eq!(st.fallbacks, 0);
                assert_eq!(a, b, "{spec} {cfg:?}");
            }
        }
        let c = &s.tc.corpus;
        let a = candidates_many(
            c.n_pairs(),
            |p| c.pair(p),
            &s.wlex,
            true,
            CandidateStrategy::TopK(TopKMode::Union, 3),
        );
        let b = candidates_hybrid_many(
            &pairs,
            &s.agg("freq:0"),
            true,
            CandidateStrategy::TopK(TopKMode::Union, 3),
            400,
        );
        assert_eq!(a, b);
        assert!(!s.agg("freq:0").needs_units());
        assert!(s.agg("freq:10").needs_units());
    }

    /// Review B4: the public Rust entry points refuse unit caps outside 1..=65535 (unit
    /// positions are `u16`) with the same message as the CLI and Python, and accept both
    /// boundaries.
    #[test]
    fn unit_caps_outside_the_supported_range_panic() {
        use crate::subword::{candidates_units_many, MAX_UNITS_LIMIT};
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let s = setup(5, 300, 40);
        let pairs = s.pairs();
        let agg = s.agg("freq:10");
        let cfg = cfgs()[0];
        let st = CandidateStrategy::TopK(TopKMode::Union, 3);
        let ulex = &s.ulex;
        let ucfg = |max_units| UnitAlignConfig {
            align: cfg,
            projection: Projection::AnyLink,
            max_units,
            unit_symmetrize: None,
        };
        for cap in [0, MAX_UNITS_LIMIT + 1, 70_000] {
            #[allow(clippy::type_complexity)]
            let calls: [(&str, Box<dyn Fn()>); 4] = [
                (
                    "align_units_many",
                    Box::new(|| {
                        align_units_many(&pairs, ulex, Some(&s.wlex), &ucfg(cap), false);
                    }),
                ),
                (
                    "candidates_units_many",
                    Box::new(|| {
                        candidates_units_many(&pairs, ulex, Some(&s.wlex), true, st, cap);
                    }),
                ),
                (
                    "align_hybrid_many",
                    Box::new(|| {
                        align_hybrid_many(&pairs, &agg, &cfg, cap, false);
                    }),
                ),
                (
                    "candidates_hybrid_many",
                    Box::new(|| {
                        candidates_hybrid_many(&pairs, &agg, true, st, cap);
                    }),
                ),
            ];
            for (name, f) in calls {
                let e = catch_unwind(AssertUnwindSafe(f)).expect_err(name);
                let msg = e.downcast_ref::<String>().expect(name);
                assert_eq!(
                    msg,
                    &format!("max_units must be between 1 and 65535, got {cap}"),
                    "{name}"
                );
            }
        }
        // The upper boundary is accepted and, with no pair over 400 units, equals cap 400.
        let at = |cap| {
            (
                align_units_many(&pairs, ulex, Some(&s.wlex), &ucfg(cap), false).0,
                candidates_units_many(&pairs, ulex, Some(&s.wlex), true, st, cap),
                align_hybrid_many(&pairs, &agg, &cfg, cap, false).0,
                candidates_hybrid_many(&pairs, &agg, true, st, cap),
            )
        };
        assert_eq!(at(MAX_UNITS_LIMIT), at(400));
        // The lower boundary is accepted: every pair with words falls back to word level.
        let (_, stats, _) = align_hybrid_many(&pairs, &agg, &cfg, 1, false);
        assert!(stats.fallbacks > 0);
    }

    /// per-matrix scaling invariance. Multiplying a source's scores by a
    /// positive constant does not change W (bitwise for powers of two; for rank scaling with
    /// any constant here), under constant and frequency-aware weights.
    #[test]
    fn per_matrix_scaling_invariance() {
        let s = setup(7, 600, 40);
        let cc = s.wlex.counts();
        let word = WordSource(&s.wlex);
        let sub = SubwordSource {
            lex: &s.ulex,
            agg: UnitAgg::MeanBest,
        };
        let build = |cw: f32, cs: f32, scaling: Scaling, weighting: Weighting| {
            EvidenceAggregator::new(
                Box::new(Scaled {
                    inner: &word,
                    c: cw,
                }),
                0.6,
                &cc.src_df,
                &cc.tgt_df,
                scaling,
                weighting,
            )
            .add(Box::new(Scaled { inner: &sub, c: cs }), 0.4)
        };
        for weighting in [
            Weighting::Constant,
            Weighting::FrequencyAware { kappa: 20.0 },
        ] {
            for scaling in [Scaling::Max, Scaling::Rank] {
                let base = s.matrices(&build(1.0, 1.0, scaling, weighting));
                assert_eq!(base, s.matrices(&build(4.0, 0.125, scaling, weighting)));
                let other = s.matrices(&build(3.0, 7.0, scaling, weighting));
                for (x, y) in base.iter().flatten().zip(other.iter().flatten()) {
                    assert!(
                        (x - y).abs() <= 1e-6,
                        "{scaling:?} {weighting:?}: {x} vs {y}"
                    );
                }
            }
        }
        // W is a convex combination of the scaled sources: within [0, 1] under max scaling
        let w = s.matrices(&s.agg("const:0.5"));
        assert!(w.iter().flatten().all(|x| (0.0..=1.0).contains(x)));
        assert!(w.iter().flatten().any(|&x| x > 0.0));
    }

    /// Frequency-aware weights: hand-checked against the formula for one pair.
    #[test]
    fn frequency_aware_weights_follow_the_formula() {
        let s = setup(9, 600, 40);
        let kappa = 30.0;
        let cc = s.wlex.counts();
        let w = s.matrices(&s.agg(&format!("freq:{kappa}")));
        let word = s.source_matrices(&WordSource(&s.wlex));
        let sub = s.source_matrices(&SubwordSource {
            lex: &s.ulex,
            agg: UnitAgg::MeanBest,
        });
        let mut checked = 0;
        for p in (0..s.tc.corpus.n_pairs()).step_by(37) {
            let (ws, wt) = s.tc.corpus.pair(p);
            let mut a = word[p].clone();
            let mut b = sub[p].clone();
            scale(
                Scaling::Max,
                ws.len(),
                wt.len(),
                &mut a,
                &mut RankScratch::default(),
            );
            scale(
                Scaling::Max,
                ws.len(),
                wt.len(),
                &mut b,
                &mut RankScratch::default(),
            );
            for (i, &e) in ws.iter().enumerate() {
                for (j, &f) in wt.iter().enumerate() {
                    let c = (cc.src_df[e as usize].min(cc.tgt_df[f as usize])) as f64;
                    let lw = c / (c + kappa);
                    let k = i * wt.len() + j;
                    let want = (lw * a[k] as f64 + (1.0 - lw) * b[k] as f64) as f32;
                    assert_eq!(w[p][k], want);
                    checked += 1;
                }
            }
        }
        assert!(checked > 100);
    }

    /// identity control for C and for re-solve: with the identity segmenter
    /// the subword source is the word lexicon, so sub-only C (const:0) and re-solve (both
    /// aggregations) give experiment A exactly.
    #[test]
    fn identity_segmenter_gives_experiment_a() {
        let tc = corpus(4, 1000);
        let (g, _) = Granularity::train(
            &tc,
            GranularitySpec::Identity,
            &BpeOptions::default(),
            CountMode::Binary,
        )
        .unwrap();
        let wlex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        let ulex = Lexicon::with_metric(g.counts.clone(), Metric::Mi);
        let pairs = CorpusUnits {
            corpus: &tc.corpus,
            src: &g.src,
            tgt: &g.tgt,
        };
        let cc = wlex.counts();
        let c = &tc.corpus;
        for cfg in cfgs() {
            let a = align_many(c.n_pairs(), |p| c.pair(p), &wlex, &cfg, false).0;
            for spec in ["const:0", "const:0:max"] {
                let agg = spec
                    .parse::<HybridSpec>()
                    .unwrap()
                    .aggregator(&wlex, &ulex, &cc.src_df, &cc.tgt_df);
                assert_eq!(
                    a,
                    align_hybrid_many(&pairs, &agg, &cfg, 400, false).0,
                    "{spec}"
                );
            }
            for how in [UnitAgg::MeanBest, UnitAgg::Max] {
                let uc = UnitAlignConfig {
                    align: cfg,
                    projection: Projection::ReSolve { agg: how },
                    max_units: 400,
                    unit_symmetrize: None,
                };
                let (b, _, _) = align_units_many(&pairs, &ulex, None::<&Lexicon>, &uc, false);
                assert_eq!(a, b, "re-solve {how} {cfg:?}");
            }
        }
    }

    /// Identical output at any thread count, with word-level fallbacks (`max_units` small), and
    /// with the hybrid lexicon; fallback pairs get exactly the word pipeline's links. Re-solve
    /// likewise.
    #[test]
    fn identical_at_any_thread_count_with_fallbacks() {
        let s = setup(11, 3000, 40);
        let pairs = s.pairs();
        let a_word = s.word_alignments(&AlignConfig::default());
        for spec in ["const:0.5", "freq:10", "freq:100:rank", "const:0.3:max"] {
            for cfg in cfgs() {
                let agg = s.agg(spec);
                let run = |t: usize| {
                    crate::threads::with_threads(t, || {
                        align_hybrid_many(&pairs, &agg, &cfg, 12, t == 3)
                    })
                };
                let (a, sa, _) = run(1);
                assert!(sa.fallbacks > 0);
                for t in [2, 3, 8] {
                    let (b, sb, _) = run(t);
                    assert_eq!(a, b, "{spec} threads {t}");
                    assert_eq!(sa, sb);
                }
                let hw = HybridLexicon::new(&s.wlex, 5);
                let hu = HybridLexicon::new(&s.ulex, 5);
                let cc = s.wlex.counts();
                let agg2 = spec
                    .parse::<HybridSpec>()
                    .unwrap()
                    .aggregator(&hw, &hu, &cc.src_df, &cc.tgt_df);
                let (c, _, _) = crate::threads::with_threads(4, || {
                    align_hybrid_many(&pairs, &agg2, &cfg, 12, false)
                });
                assert_eq!(a, c, "hybrid lexicon");
                if cfg == AlignConfig::default() {
                    let mut bufs = (UnitBuf::default(), UnitBuf::default());
                    let mut n_fb = 0;
                    for p in 0..pairs.len() {
                        let (su, tu) = pairs.units(p, &mut bufs.0, &mut bufs.1);
                        if su.len().max(tu.len()) > 12 {
                            n_fb += 1;
                            assert_eq!(a.fwd.get(p), a_word.fwd.get(p));
                            assert_eq!(a.inv.get(p), a_word.inv.get(p));
                        }
                    }
                    assert_eq!(n_fb, sa.fallbacks);
                }
            }
            let cands = |t: usize| {
                crate::threads::with_threads(t, || {
                    candidates_hybrid_many(
                        &pairs,
                        &s.agg(spec),
                        true,
                        CandidateStrategy::TopK(TopKMode::Union, 3),
                        12,
                    )
                })
            };
            assert_eq!(cands(1), cands(8));
        }
        let submodular = AlignConfig {
            normalize: true,
            solver: SolverConfig::Greedy(crate::solve::GreedyConfig {
                alpha: 0.5,
                weights: crate::solve::greedy::Weights::Row,
                word_caps: Some("printed".parse().unwrap()),
                ..crate::solve::GreedyConfig::with_min_gain(0.0)
            }),
        };
        for (how, align) in [
            (UnitAgg::MeanBest, AlignConfig::default()),
            (UnitAgg::Max, AlignConfig::default()),
            (UnitAgg::MeanBest, submodular),
        ] {
            let uc = UnitAlignConfig {
                align,
                projection: Projection::ReSolve { agg: how },
                max_units: 12,
                unit_symmetrize: None,
            };
            let run = |t: usize| {
                crate::threads::with_threads(t, || {
                    align_units_many(&pairs, &s.ulex, Some(&s.wlex), &uc, t == 2)
                })
            };
            let (a, sa, _) = run(1);
            assert!(sa.fallbacks > 0);
            for t in [2, 8] {
                assert_eq!(a, run(t).0);
            }
            assert!(a.check(a.default_selection()).is_ok());
        }
    }

    /// Swapping the sides of the corpus transposes W exactly (every step is symmetric).
    #[test]
    fn swapping_sides_transposes_w() {
        let s = setup(13, 700, 40);
        let c = &s.tc.corpus;
        let line = |v: &swa_common::corpus::Vocab, ws: &[u32]| {
            ws.iter()
                .map(|&w| String::from_utf8_lossy(v.word(w)).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        };
        // every line (duplicates included, so the pair weights are the same)
        let lines: Vec<usize> = (0..c.n_lines()).filter_map(|k| c.pair_of_line(k)).collect();
        let src: Vec<String> = lines
            .iter()
            .map(|&p| line(&c.src_vocab, c.pair(p).0))
            .collect();
        let tgt: Vec<String> = lines
            .iter()
            .map(|&p| line(&c.tgt_vocab, c.pair(p).1))
            .collect();
        let swapped = TrainingCorpus::from_lines(&tgt, &src, &ReadOptions::default()).unwrap();
        assert_eq!(swapped.corpus.n_pairs(), c.n_pairs());
        let (g2, wlex2, ulex2) = bpe_setup(&swapped, 40);
        let s2 = Setup {
            tc: swapped,
            g: g2,
            wlex: wlex2,
            ulex: ulex2,
        };
        for spec in [
            "const:1",
            "const:0",
            "const:0.5",
            "freq:10:rank",
            "const:0.4:max",
        ] {
            let a = s.matrices(&s.agg(spec));
            let b = s2.matrices(&s2.agg(spec));
            for (k, &p) in lines.iter().enumerate() {
                let (ws, wt) = c.pair(p);
                let q = s2.tc.corpus.pair_of_line(k).expect("every line is a pair");
                assert_eq!(
                    transpose(ws.len(), wt.len(), &a[p]),
                    b[q],
                    "{spec} pair {p}"
                );
            }
        }
    }

    #[test]
    fn specs_parse_and_print() {
        for (s, canon) in [
            ("const:0.5", "const:0.5"),
            ("freq:100", "freq:100"),
            ("freq:100:rank", "freq:100:rank"),
            ("const:0.25:max:rank", "const:0.25:rank:max"),
            ("freq:0:mean-best:max-scaling", "freq:0"),
        ] {
            let x: HybridSpec = s.parse().unwrap();
            assert_eq!(x.to_string(), canon);
            assert_eq!(canon.parse::<HybridSpec>().unwrap(), x);
        }
        for bad in [
            "const",
            "const:1.5",
            "freq:-1",
            "freq:x",
            "const:0.5:foo",
            "mix:1",
        ] {
            assert!(bad.parse::<HybridSpec>().is_err(), "{bad}");
        }
        for (s, p) in [
            (
                "re-solve",
                Projection::ReSolve {
                    agg: UnitAgg::MeanBest,
                },
            ),
            ("re-solve:max", Projection::ReSolve { agg: UnitAgg::Max }),
        ] {
            assert_eq!(s.parse::<Projection>().unwrap(), p);
            assert_eq!(p.to_string(), s);
        }
        assert!("re-solve:min".parse::<Projection>().is_err());
    }

    #[test]
    fn invalid_weights_are_rejected() {
        let s = setup(1, 200, 20);
        let cc = s.wlex.counts();
        let mk = |ww: f64, sw: f64, weighting: Weighting| {
            EvidenceAggregator::new(
                Box::new(WordSource(&s.wlex)),
                ww,
                &cc.src_df,
                &cc.tgt_df,
                Scaling::Max,
                weighting,
            )
            .add(
                Box::new(SubwordSource {
                    lex: &s.ulex,
                    agg: UnitAgg::MeanBest,
                }),
                sw,
            )
            .check()
        };
        assert!(mk(0.0, 0.0, Weighting::Constant).is_err());
        assert!(mk(-1.0, 2.0, Weighting::Constant).is_err());
        assert!(mk(0.5, f64::NAN, Weighting::Constant).is_err());
        assert!(mk(0.0, 1.0, Weighting::FrequencyAware { kappa: f64::NAN }).is_err());
        assert!(mk(0.0, 1.0, Weighting::FrequencyAware { kappa: -1.0 }).is_err());
        assert!(mk(0.5, 0.5, Weighting::Constant).is_ok());
        // re-solve does not combine with unit-level symmetrisation
        let uc = UnitAlignConfig {
            align: AlignConfig::default(),
            projection: Projection::ReSolve {
                agg: UnitAgg::MeanBest,
            },
            max_units: 400,
            unit_symmetrize: Some(swa_common::symmetrize::Method::Union),
        };
        assert!(uc.check().is_err());
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;
    use crate::cooc::{CoocCounts, CountMode};
    use crate::input::TrainingCorpus;
    use crate::lexicon::Lexicon;
    use crate::metric::Metric;
    use crate::segment::Identity;
    use crate::units::UnitCorpus;
    use swa_common::corpus::ReadOptions;

    /// A source that must never be asked (weight 0) and one of constant scores.
    struct Never;
    impl EvidenceSource for Never {
        fn name(&self) -> &str {
            "never"
        }
        fn fill(&self, _: &PairEvidence<'_>, _: &mut [f32], _: &mut SourceScratch) {
            panic!("a source with weight 0 was filled");
        }
    }

    fn corpus() -> TrainingCorpus {
        TrainingCorpus::from_lines(
            &["a b c", "a c", "b d a", "d"],
            &["x y", "x z z", "y w x", "w"],
            &ReadOptions::default(),
        )
        .unwrap()
    }

    #[test]
    fn unused_extra_sources_leave_the_word_matrix_bitwise() {
        let tc = corpus();
        let mut lex = Lexicon::new(CoocCounts::count(&tc));
        lex.materialize(Metric::Dice);
        let c = &tc.corpus;
        let cc = lex.counts();
        let agg = EvidenceAggregator::new(
            Box::new(WordSource(&lex)),
            1.0,
            &cc.src_df,
            &cc.tgt_df,
            Scaling::Max,
            Weighting::Constant,
        )
        .add(Box::new(Never), 0.0);
        let src = AggSource(agg);
        let (mut fs, mut fa) = (FillScratch::default(), FillScratch::default());
        for p in 0..c.n_pairs() {
            let (s, t) = c.pair(p);
            let mut a = vec![0.0; s.len() * t.len()];
            let mut b = a.clone();
            lex.fill(s, t, &mut a, &mut fs);
            src.fill(s, t, &mut b, &mut fa);
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn a_table_source_over_identity_tables_is_the_word_source() {
        let tc = corpus();
        let c = &tc.corpus;
        let (ts, tt) = (
            SegmentationTable::build(&c.src_vocab, &Identity::new(&c.src_vocab)),
            SegmentationTable::build(&c.tgt_vocab, &Identity::new(&c.tgt_vocab)),
        );
        let uc = UnitCorpus::new(&tc, &ts, &tt).unwrap();
        let mut ulex = Lexicon::new(CoocCounts::count_units(&uc, CountMode::Binary).unwrap());
        ulex.materialize(Metric::Mi);
        let mut wlex = Lexicon::new(CoocCounts::count(&tc));
        wlex.materialize(Metric::Mi);
        let tsrc = TableSource {
            name: "lemma",
            src: &ts,
            tgt: &tt,
            lex: &ulex,
            agg: UnitAgg::Max,
        };
        let mut sc = SourceScratch::default();
        let mut fs = FillScratch::default();
        for p in 0..c.n_pairs() {
            let (s, t) = c.pair(p);
            let pe = PairEvidence {
                src_words: s,
                tgt_words: t,
                src_units: None,
                tgt_units: None,
            };
            let mut a = vec![0.0; s.len() * t.len()];
            let mut b = a.clone();
            wlex.fill(s, t, &mut a, &mut fs);
            tsrc.fill(&pe, &mut b, &mut sc);
            assert_eq!(a, b);
        }
    }
}
