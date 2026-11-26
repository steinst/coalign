//! Architecture A: direct subword 2D-Linking with projection (experiment B).
//!
//! Per sentence pair: words → units through each side's [`SegmentationTable`], the unit score
//! matrix from a lexicon over units, 2D normalisation, any solver on units, then
//! [`project`] to word links. The result is an ordinary word-level [`Alignments`], so every
//! output selection and writer of the word pipeline applies unchanged:
//!
//! - without unit-level symmetrisation, `fwd` and `inv` are the projections of the unit `fwd`
//!   and `inv` (a projected `fwd` can give a target word several links when it has several
//!   units), and symmetrisations run on the projected word links;
//! - with `unit_symmetrize`, the unit `fwd` and `inv` are symmetrised on the unit grid first and
//!   the projection of that one set is a joint alignment (an E-S2 arm).
//!
//! **Re-solve** ([`Projection::ReSolve`]): instead of projecting selected unit
//! links, the normalised unit matrix is aggregated over unit blocks to a word matrix
//! ([`crate::aggregate::aggregate_units`]) and the solver runs again at word level.
//!
//! **max_units** guards the unit matrix: a pair with more units than this on
//! either side is aligned at word level with the word lexicon instead, and counted.
//!
//! New text needs the segmenters as well as the tables: a word unknown to the word vocabulary
//! has no table entry, so [`UnitText::encode`] segments it with the side's segmenter.
//!
//! Work is split into fixed chunks joined in order, so output is identical at any thread count.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use swa_common::corpus::{Corpus, Vocab, UNK};
use swa_common::symmetrize::{symmetrize_with, Method, SymScratch};

use crate::aggregate::{aggregate_units, AggScratch};
use crate::candidates::{generate, CandidateScratch, CandidateStrategy};
use crate::cooc::CoocCounts;
use crate::input::EncodedText;
use crate::lexicon::Lexicon;
use crate::matrix::{ScoreMatrix, ScoreSource};
use crate::metric::Metric;
use crate::pipeline::{
    greedy_solver, word_caps, AlignConfig, AlignProfile, Alignments, FlatLinks, MatrixBufs,
    SolverConfig, CHUNK,
};
use crate::project::{project, ProjectScratch, Projection, ScoredLink};
use crate::segment::{for_each_char, Piece, Segmenter};
use crate::solve::{Directions, Link, Links, MaxTheta, Moore, Solver, ThresholdAll};
use crate::units::{SegmentationTable, UnitBuf, UnitSentence};

/// Largest `max_units` (unit positions are `u16`).
pub const MAX_UNITS_LIMIT: usize = u16::MAX as usize;

/// Check a unit cap against the supported range `1..=MAX_UNITS_LIMIT`: unit positions are
/// `u16`, so a larger cap would let positions past 65,535 wrap before projection. Every public
/// entry point taking a cap (CLI `--max-units`, Python `max_units`, the `*_many` functions)
/// applies this check.
pub fn check_max_units(max_units: usize) -> Result<(), String> {
    if max_units == 0 || max_units > MAX_UNITS_LIMIT {
        return Err(format!(
            "max_units must be between 1 and {MAX_UNITS_LIMIT}, got {max_units}"
        ));
    }
    Ok(())
}

/// Default `max_units` for a word limit `max_len` (`4 × max_len`).
pub fn default_max_units(max_len: usize) -> usize {
    (4 * max_len).min(MAX_UNITS_LIMIT)
}

/// Configuration of unit-level alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitAlignConfig {
    /// Normalisation and solver, applied to the unit matrix.
    pub align: AlignConfig,
    pub projection: Projection,
    /// Pairs with more units than this on a side are aligned at word level.
    pub max_units: usize,
    /// Symmetrise the unit `fwd`/`inv` with this method before projecting (joint output).
    pub unit_symmetrize: Option<Method>,
}

impl UnitAlignConfig {
    /// Check the combination of options.
    pub fn check(&self) -> Result<(), String> {
        check_max_units(self.max_units)?;
        if self.unit_symmetrize.is_some() && matches!(self.projection, Projection::ReSolve { .. }) {
            return Err(
                "re-solve aligns at word level; unit-level symmetrisation does not apply".into(),
            );
        }
        if let SolverConfig::Greedy(g) = self.align.solver {
            if g.word_caps.is_some() && !matches!(self.projection, Projection::ReSolve { .. }) {
                return Err(
                    "word-dependent caps (word_caps) need a word-level solver: use the \
                     re-solve projection or hybrid evidence"
                        .into(),
                );
            }
        }
        if self.unit_symmetrize.is_some() && self.align.solver.directions() != Directions::Both {
            return Err(format!(
                "unit-level symmetrisation needs a two-direction solver, not {}",
                self.align.solver.name()
            ));
        }
        Ok(())
    }

    /// Which outputs the result has.
    pub fn directions(&self) -> Directions {
        match (self.align.solver.directions(), self.unit_symmetrize) {
            (Directions::Both, None) => Directions::Both,
            _ => Directions::Joint,
        }
    }
}

/// Sentences of new text as units, with parents (the unit counterpart of [`EncodedText`]).
#[derive(Clone, Debug, Default)]
pub struct UnitText {
    units: Vec<u32>,
    parent: Vec<u16>,
    index: Vec<u16>,
    offsets: Vec<usize>,
    /// Word tokens that were not in the word vocabulary and were segmented directly.
    pub segmented_unknown: usize,
}

impl UnitText {
    /// Encode `lines` (split exactly as training splits them): a word in `vocab` takes its
    /// pieces from `table`; any other word is segmented by `seg` (UNK if that gives nothing).
    ///
    /// # Panics
    /// If a line has more than 65,536 words (check with [`EncodedText::max_len`] first).
    pub fn encode<S: AsRef<[u8]> + Sync>(
        lines: &[S],
        vocab: &Vocab,
        table: &SegmentationTable,
        seg: &dyn Segmenter,
    ) -> UnitText {
        // per line: (unit, parent, index) triples and the number of unknown words
        type Line = (Vec<(u32, u16, u16)>, usize);
        let per_line: Vec<Line> = lines
            .par_iter()
            .map_init(Vec::<Piece>::new, |pieces, l| {
                let mut out = Vec::new();
                let mut unknown = 0;
                for (i, w) in swa_common::corpus::tokens(l.as_ref()).enumerate() {
                    let i = u16::try_from(i).expect("a line has more than 65,536 words");
                    let id = vocab.get(w);
                    let ps: &[Piece] = if id != UNK {
                        table.pieces(id)
                    } else {
                        unknown += 1;
                        pieces.clear();
                        seg.segment(w, pieces);
                        if pieces.is_empty() {
                            pieces.push(Piece {
                                unit: UNK,
                                start: 0,
                                end: 0,
                            });
                        }
                        pieces
                    };
                    for (k, p) in ps.iter().enumerate() {
                        out.push((p.unit, i, k as u16));
                    }
                }
                (out, unknown)
            })
            .collect();
        let total = per_line.iter().map(|x| x.0.len()).sum();
        let mut t = UnitText {
            units: Vec::with_capacity(total),
            parent: Vec::with_capacity(total),
            index: Vec::with_capacity(total),
            offsets: Vec::with_capacity(lines.len() + 1),
            segmented_unknown: 0,
        };
        t.offsets.push(0);
        for (v, unknown) in per_line {
            for (u, p, k) in v {
                t.units.push(u);
                t.parent.push(p);
                t.index.push(k);
            }
            t.offsets.push(t.units.len());
            t.segmented_unknown += unknown;
        }
        t
    }

    /// Number of sentences.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Sentence `i` as units.
    pub fn sentence(&self, i: usize) -> UnitSentence<'_> {
        let (a, b) = (self.offsets[i], self.offsets[i + 1]);
        UnitSentence {
            units: &self.units[a..b],
            parent: &self.parent[a..b],
            index_in_parent: &self.index[a..b],
        }
    }
}

/// Sentence pairs as words and as units.
pub trait UnitPairs: Sync {
    /// Number of pairs.
    fn len(&self) -> usize;
    /// Whether there are no pairs.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Word ids of pair `p`.
    fn words(&self, p: usize) -> (&[u32], &[u32]);
    /// Units of pair `p`, possibly assembled in the given buffers.
    fn units<'a>(
        &'a self,
        p: usize,
        s: &'a mut UnitBuf,
        t: &'a mut UnitBuf,
    ) -> (UnitSentence<'a>, UnitSentence<'a>);
}

/// The pairs of a training corpus, expanded through its tables on the fly.
pub struct CorpusUnits<'c> {
    pub corpus: &'c Corpus,
    pub src: &'c SegmentationTable,
    pub tgt: &'c SegmentationTable,
}

impl UnitPairs for CorpusUnits<'_> {
    fn len(&self) -> usize {
        self.corpus.n_pairs()
    }
    fn words(&self, p: usize) -> (&[u32], &[u32]) {
        self.corpus.pair(p)
    }
    fn units<'a>(
        &'a self,
        p: usize,
        s: &'a mut UnitBuf,
        t: &'a mut UnitBuf,
    ) -> (UnitSentence<'a>, UnitSentence<'a>) {
        let (ws, wt) = self.corpus.pair(p);
        (self.src.expand(ws, s), self.tgt.expand(wt, t))
    }
}

/// New text: words and units encoded in advance.
pub struct TextUnits<'c> {
    pub src_words: &'c EncodedText,
    pub tgt_words: &'c EncodedText,
    pub src: &'c UnitText,
    pub tgt: &'c UnitText,
}

impl UnitPairs for TextUnits<'_> {
    fn len(&self) -> usize {
        self.src_words.len()
    }
    fn words(&self, p: usize) -> (&[u32], &[u32]) {
        (self.src_words.sentence(p), self.tgt_words.sentence(p))
    }
    fn units<'a>(
        &'a self,
        p: usize,
        _s: &'a mut UnitBuf,
        _t: &'a mut UnitBuf,
    ) -> (UnitSentence<'a>, UnitSentence<'a>) {
        (self.src.sentence(p), self.tgt.sentence(p))
    }
}

/// Number of pairs that exceed `max_units` on a side (and so need the word lexicon).
pub fn count_over_max_units(pairs: &impl UnitPairs, max_units: usize) -> usize {
    (0..pairs.len())
        .into_par_iter()
        .with_min_len(1024)
        .map_init(
            || (UnitBuf::default(), UnitBuf::default()),
            |(bs, bt), p| {
                let (s, t) = pairs.units(p, bs, bt);
                usize::from(s.len().max(t.len()) > max_units)
            },
        )
        .sum()
}

/// Unit filters (experiment arms of E-S3, off by default).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnitFilter {
    /// Drop units with fewer characters than this (a word-initial marker does not count).
    pub min_chars: usize,
    /// Drop units whose document frequency is above this share of the pairs (`c_u / N > ρ`).
    pub affix_cap: Option<f64>,
    /// Apply both filters to continuation pieces only: units with the word-initial mark are
    /// always kept (E-S3; meaningful with the marked word boundary, where whole words
    /// and word starts carry the mark).
    pub continuation_only: bool,
}

impl UnitFilter {
    /// Whether the filter drops anything.
    pub fn is_off(&self) -> bool {
        self.min_chars <= 1 && self.affix_cap.is_none()
    }

    /// Per unit id of `units`, whether it is kept, given its document frequencies `df` over `n`
    /// pairs. The reserved ids are kept.
    pub fn keep(&self, units: &Vocab, df: &[u32], n: u32) -> Vec<bool> {
        (0..units.len() as u32)
            .map(|u| {
                if u < swa_common::corpus::FIRST_WORD {
                    return true;
                }
                let full = units.word(u);
                let key = full.strip_prefix(b" ").unwrap_or(full);
                if self.continuation_only && key.len() < full.len() {
                    return true;
                }
                let mut chars = 0;
                for_each_char(key, |_, _| chars += 1);
                if chars < self.min_chars {
                    return false;
                }
                match self.affix_cap {
                    Some(rho) => {
                        let c = df.get(u as usize).copied().unwrap_or(0) as f64;
                        c / (n.max(1) as f64) <= rho
                    }
                    None => true,
                }
            })
            .collect()
    }
}

/// The unit lexicon of a granularity: its unit counts scored for `metric`, with `filter`
/// applied through [`Lexicon::mask`] over the units of `src` / `tgt`. Also returns the number of
/// source and target units the filter dropped. Fails if `metric` is undefined for the counts'
/// mode.
pub fn unit_lexicon(
    counts: impl Into<Arc<CoocCounts>>,
    src: &SegmentationTable,
    tgt: &SegmentationTable,
    metric: Metric,
    filter: &UnitFilter,
) -> Result<(Lexicon, (usize, usize)), String> {
    let mut lex = Lexicon::try_with_metric(counts, metric)?;
    if filter.is_off() {
        return Ok((lex, (0, 0)));
    }
    let cc = lex.counts();
    let ks = filter.keep(src.units(), &cc.src_df, cc.n);
    let kt = filter.keep(tgt.units(), &cc.tgt_df, cc.n);
    let dropped = |k: &[bool]| k.iter().filter(|&&x| !x).count();
    let d = (dropped(&ks), dropped(&kt));
    lex.mask(&ks, &kt);
    Ok((lex, d))
}

/// Counts from unit-level alignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitStats {
    /// Pairs aligned at word level because they exceeded `max_units`.
    pub fallbacks: u64,
}

/// Thread-time per stage of unit-level alignment (only with profiling on). `base` holds the
/// unit-level fill, normalisation and solve, with unit-matrix cells.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnitProfile {
    pub base: AlignProfile,
    pub project_ns: u64,
    /// Unit links projected.
    pub unit_links: u64,
}

impl UnitProfile {
    fn add(&mut self, o: &UnitProfile) {
        self.base.add(&o.base);
        self.project_ns += o.project_ns;
        self.unit_links += o.unit_links;
    }
}

struct ChunkOut {
    fwd: FlatLinks,
    inv: FlatLinks,
    joint: FlatLinks,
    fallbacks: u64,
    prof: UnitProfile,
}

#[derive(Default)]
struct Scratch<S: Default> {
    solver: S,
    links: Links,
    bs: UnitBuf,
    bt: UnitBuf,
    proj: ProjectScratch,
    scored: Vec<ScoredLink>,
    word_links: Vec<Link>,
    sym: SymScratch,
    a: Vec<(u32, u32)>,
    b: Vec<(u32, u32)>,
    unit_sym: Vec<Link>,
    agg: AggScratch,
    word_mat: Vec<f32>,
}

/// Scratch for [`sym_links`].
type SymBufs<'a> = (
    &'a mut SymScratch,
    &'a mut Vec<(u32, u32)>,
    &'a mut Vec<(u32, u32)>,
);

/// Symmetrise two link lists of an `l × m` grid into `out`.
fn sym_links(
    l: usize,
    m: usize,
    fwd: &[Link],
    inv: &[Link],
    method: Method,
    sc: SymBufs<'_>,
    out: &mut Vec<Link>,
) {
    let (sym, a, b) = sc;
    a.clear();
    a.extend(fwd.iter().map(|&(i, j)| (i as u32, j as u32)));
    b.clear();
    b.extend(inv.iter().map(|&(i, j)| (i as u32, j as u32)));
    let r = symmetrize_with(l, m, a, b, method, sym);
    out.clear();
    out.extend(r.iter().map(|&(i, j)| (i as u16, j as u16)));
}

fn run<P, U, W, S>(
    pairs: &P,
    ulex: &U,
    wlex: Option<&W>,
    cfg: &UnitAlignConfig,
    solver: &S,
    profile: bool,
) -> (Alignments, UnitStats, Option<UnitProfile>)
where
    P: UnitPairs,
    U: ScoreSource,
    W: ScoreSource,
    S: Solver,
{
    let n = pairs.len();
    let dirs = solver.directions();
    let out_dirs = cfg.directions();
    let normalize = cfg.align.normalize_2d();
    let chunks: Vec<ChunkOut> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || (MatrixBufs::new(profile), Scratch::<S::Scratch>::default()),
            |(mb, sc), c| {
                swa_common::cancel::check();
                let mut o = ChunkOut {
                    fwd: FlatLinks::default(),
                    inv: FlatLinks::default(),
                    joint: FlatLinks::default(),
                    fallbacks: 0,
                    prof: UnitProfile::default(),
                };
                mb.fill.lookup_ns = 0;
                mb.fill.lookups = 0;
                let Scratch {
                    solver: ss,
                    links,
                    bs,
                    bt,
                    proj,
                    scored,
                    word_links,
                    sym,
                    a,
                    b,
                    unit_sym,
                    agg,
                    word_mat,
                } = sc;
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (ws, wt) = pairs.words(p);
                    let (su, tu) = pairs.units(p, bs, bt);
                    if su.len().max(tu.len()) > cfg.max_units {
                        // Word-level fallback: the word pipeline's links, unchanged.
                        let wl = wlex.expect("a pair exceeds max_units but no word lexicon given");
                        let m = mb.build(ws, wt, wl, normalize, None);
                        solver.solve_pair(&m, ws, wt, ss, links);
                        o.fallbacks += 1;
                        match (dirs, cfg.unit_symmetrize) {
                            (Directions::Both, None) => {
                                o.fwd.push(&links.fwd);
                                o.inv.push(&links.inv);
                            }
                            (Directions::Both, Some(meth)) => {
                                sym_links(
                                    ws.len(),
                                    wt.len(),
                                    &links.fwd,
                                    &links.inv,
                                    meth,
                                    (sym, a, b),
                                    word_links,
                                );
                                o.joint.push(word_links);
                            }
                            (Directions::Joint, _) => o.joint.push(&links.joint),
                        }
                        continue;
                    }
                    let m = mb.build(
                        su.units,
                        tu.units,
                        ulex,
                        normalize,
                        profile.then_some(&mut o.prof.base),
                    );
                    if let Projection::ReSolve { agg: how } = cfg.projection {
                        // Re-solve: aggregate the unit matrix to words, then the word solver.
                        let t = profile.then(Instant::now);
                        let (l, mw) = (ws.len(), wt.len());
                        let wm = ScoreMatrix::new(l, mw, word_mat);
                        aggregate_units(how, su.parent, tu.parent, l, mw, m.v, agg, wm.v);
                        let t2 = profile.then(Instant::now);
                        solver.solve_pair(&wm, ws, wt, ss, links);
                        if let (Some(t), Some(t2)) = (t, t2) {
                            o.prof.project_ns += (t2 - t).as_nanos() as u64;
                            o.prof.base.solve_ns += t2.elapsed().as_nanos() as u64;
                        }
                        match dirs {
                            Directions::Both => {
                                o.fwd.push(&links.fwd);
                                o.inv.push(&links.inv);
                            }
                            Directions::Joint => o.joint.push(&links.joint),
                        }
                        continue;
                    }
                    let t = profile.then(Instant::now);
                    solver.solve_units(&m, su.units, tu.units, ss, links);
                    let t2 = profile.then(Instant::now);
                    if let (Some(t), Some(t2)) = (t, t2) {
                        o.prof.base.solve_ns += (t2 - t).as_nanos() as u64;
                    }
                    let mut proj_into = |ls: &[Link], dst: &mut FlatLinks, units: &mut u64| {
                        *units += ls.len() as u64;
                        project(
                            cfg.projection,
                            su.parent,
                            tu.parent,
                            ws.len(),
                            wt.len(),
                            ls,
                            |a, b| m.get(a, b),
                            proj,
                            scored,
                        );
                        word_links.clear();
                        word_links.extend(scored.iter().map(|x| (x.0, x.1)));
                        dst.push(word_links);
                    };
                    let mut ul = 0u64;
                    match (dirs, cfg.unit_symmetrize) {
                        (Directions::Both, None) => {
                            proj_into(&links.fwd, &mut o.fwd, &mut ul);
                            proj_into(&links.inv, &mut o.inv, &mut ul);
                        }
                        (Directions::Both, Some(meth)) => {
                            sym_links(
                                su.len(),
                                tu.len(),
                                &links.fwd,
                                &links.inv,
                                meth,
                                (sym, a, b),
                                unit_sym,
                            );
                            proj_into(unit_sym, &mut o.joint, &mut ul);
                        }
                        (Directions::Joint, _) => proj_into(&links.joint, &mut o.joint, &mut ul),
                    }
                    if let Some(t2) = t2 {
                        o.prof.project_ns += t2.elapsed().as_nanos() as u64;
                        o.prof.unit_links += ul;
                    }
                }
                o.prof.base.lookup_ns = mb.fill.lookup_ns;
                o.prof.base.lookups = mb.fill.lookups;
                o
            },
        )
        .collect();
    let mut al = Alignments {
        directions: out_dirs,
        fwd: FlatLinks::default(),
        inv: FlatLinks::default(),
        joint: FlatLinks::default(),
    };
    let mut stats = UnitStats::default();
    let mut prof = UnitProfile::default();
    for c in chunks {
        al.fwd.append(c.fwd);
        al.inv.append(c.inv);
        al.joint.append(c.joint);
        stats.fallbacks += c.fallbacks;
        prof.add(&c.prof);
    }
    for f in [&mut al.fwd, &mut al.inv, &mut al.joint] {
        f.pad_to(n);
    }
    (al, stats, profile.then_some(prof))
}

/// Align every pair of `pairs` at unit level and project to words, on the current rayon pool.
/// `wlex` (the word lexicon, same metric) is needed only if some pair exceeds `max_units`
/// ([`count_over_max_units`]).
///
/// # Panics
/// If `cfg` fails [`UnitAlignConfig::check`], or a pair exceeds `max_units` and `wlex` is
/// `None`.
pub fn align_units_many<P, U, W>(
    pairs: &P,
    ulex: &U,
    wlex: Option<&W>,
    cfg: &UnitAlignConfig,
    profile: bool,
) -> (Alignments, UnitStats, Option<UnitProfile>)
where
    P: UnitPairs,
    U: ScoreSource,
    W: ScoreSource,
{
    if let Err(e) = cfg.check() {
        panic!("{e}");
    }
    match cfg.align.solver {
        SolverConfig::MaxTheta { theta, ties } => {
            run(pairs, ulex, wlex, cfg, &MaxTheta { theta, ties }, profile)
        }
        SolverConfig::ThresholdAll { theta } => {
            run(pairs, ulex, wlex, cfg, &ThresholdAll { theta }, profile)
        }
        SolverConfig::Greedy(g) => {
            let solver = greedy_solver(g, |rule| {
                let first = UnitAlignConfig {
                    align: AlignConfig::first_pass(rule),
                    ..*cfg
                };
                let (al, _, _) = align_units_many(pairs, ulex, wlex, &first, false);
                word_caps(&al, pairs.len(), |p| pairs.words(p).1, rule)
            });
            run(pairs, ulex, wlex, cfg, &solver, profile)
        }
        SolverConfig::Moore(m) => run(pairs, ulex, wlex, cfg, &Moore::new(m), profile),
    }
}

/// The candidate set of every pair (experiment E4) at unit level, projected to words by
/// any-link. Pairs over `max_units` use word-level candidates (needs `wlex`).
///
/// # Panics
/// If `max_units` fails [`check_max_units`], or a pair exceeds `max_units` and `wlex` is
/// `None`.
#[allow(clippy::too_many_arguments)]
pub fn candidates_units_many<P, U, W>(
    pairs: &P,
    ulex: &U,
    wlex: Option<&W>,
    normalize: bool,
    strategy: CandidateStrategy,
    max_units: usize,
) -> FlatLinks
where
    P: UnitPairs,
    U: ScoreSource,
    W: ScoreSource,
{
    if let Err(e) = check_max_units(max_units) {
        panic!("{e}");
    }
    let n = pairs.len();
    let chunks: Vec<FlatLinks> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || {
                (
                    MatrixBufs::new(false),
                    CandidateScratch::default(),
                    Vec::new(),
                    UnitBuf::default(),
                    UnitBuf::default(),
                    ProjectScratch::default(),
                    Vec::new(),
                    Vec::new(),
                )
            },
            |(mb, ts, cand, bs, bt, ps, scored, wl), c| {
                let mut o = FlatLinks::default();
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (ws, wt) = pairs.words(p);
                    let (su, tu) = pairs.units(p, bs, bt);
                    if su.len().max(tu.len()) > max_units {
                        let w = wlex.expect("a pair exceeds max_units but no word lexicon given");
                        let m = mb.build(ws, wt, w, normalize, None);
                        generate(&m, strategy, ts, cand);
                        o.push(cand);
                        continue;
                    }
                    let m = mb.build(su.units, tu.units, ulex, normalize, None);
                    generate(&m, strategy, ts, cand);
                    project(
                        Projection::AnyLink,
                        su.parent,
                        tu.parent,
                        ws.len(),
                        wt.len(),
                        cand,
                        |a, b| m.get(a, b),
                        ps,
                        scored,
                    );
                    wl.clear();
                    wl.extend(scored.iter().map(|x: &ScoredLink| (x.0, x.1)));
                    o.push(wl);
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cooc::CountMode;
    use crate::input::TrainingCorpus;
    use crate::matrix::HybridLexicon;
    use crate::pipeline::{align_many, candidates_many, Selection, DEFAULT_THETA};
    use crate::segment::{BpeOptions, GranularitySpec};
    use crate::solve::topk::TopKMode;
    use crate::units::Granularity;
    use swa_common::corpus::ReadOptions;

    /// A synthetic corpus with morphology: source words are stems plus suffixes that co-occur
    /// with target words.
    pub(crate) fn corpus(seed: u64, lines: usize) -> TrainingCorpus {
        let mut x = seed;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let suf = ["", "ar", "um", "inn", "s"];
        let (mut src, mut tgt) = (Vec::new(), Vec::new());
        for k in 0..lines {
            let n = 1 + next(9) as usize;
            let mut s = Vec::new();
            let mut t = Vec::new();
            for _ in 0..n {
                let w = next(60);
                let f = next(5) as usize;
                s.push(format!("st{w}{}", suf[f]));
                t.push(format!("w{w}"));
                if f > 0 {
                    t.push(format!("the{f}"));
                }
            }
            if k % 97 == 0 {
                s = (0..30).map(|i| format!("long{i}xyzzy")).collect();
            }
            // shuffle the target a little
            let r = next(t.len() as u64) as usize;
            t.rotate_left(r);
            src.push(s.join(" "));
            tgt.push(t.join(" "));
        }
        TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap()
    }

    fn word_alignments(tc: &TrainingCorpus, lex: &Lexicon, cfg: &AlignConfig) -> Alignments {
        let c = &tc.corpus;
        align_many(c.n_pairs(), |p| c.pair(p), lex, cfg, false).0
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
        ]
    }

    fn ucfg(align: AlignConfig) -> UnitAlignConfig {
        UnitAlignConfig {
            align,
            projection: Projection::AnyLink,
            max_units: 400,
            unit_symmetrize: None,
        }
    }

    /// / : the identity segmenter reproduces experiment A exactly,
    /// for every solver and output, on training pairs and on new text.
    #[test]
    fn identity_reproduces_word_level() {
        let tc = corpus(3, 1500);
        let c = &tc.corpus;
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
            corpus: c,
            src: &g.src,
            tgt: &g.tgt,
        };
        for cfg in cfgs() {
            let a = word_alignments(&tc, &wlex, &cfg);
            let (b, st, _) = align_units_many(&pairs, &ulex, None::<&Lexicon>, &ucfg(cfg), false);
            assert_eq!(st.fallbacks, 0);
            assert_eq!(a, b, "{cfg:?}");
        }
        // new text, including words the model has never seen
        let src: Vec<String> = (0..c.n_pairs())
            .map(|p| {
                let mut s: Vec<String> = c
                    .src
                    .sentence(p)
                    .iter()
                    .map(|&w| String::from_utf8_lossy(c.src_vocab.word(w)).into_owned())
                    .collect();
                if p % 7 == 0 {
                    s.push("neverseen".into());
                }
                s.join(" ")
            })
            .collect();
        let tgt: Vec<String> = (0..c.n_pairs())
            .map(|p| {
                c.tgt
                    .sentence(p)
                    .iter()
                    .map(|&w| String::from_utf8_lossy(c.tgt_vocab.word(w)).into_owned())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let (es, et) = (
            EncodedText::new(&src, &c.src_vocab),
            EncodedText::new(&tgt, &c.tgt_vocab),
        );
        let (us, ut) = (
            UnitText::encode(&src, &c.src_vocab, &g.src, &g.src_segmenter),
            UnitText::encode(&tgt, &c.tgt_vocab, &g.tgt, &g.tgt_segmenter),
        );
        assert!(us.segmented_unknown > 0);
        let tp = TextUnits {
            src_words: &es,
            tgt_words: &et,
            src: &us,
            tgt: &ut,
        };
        let cfg = AlignConfig::default();
        let a = align_many(
            es.len(),
            |p| (es.sentence(p), et.sentence(p)),
            &wlex,
            &cfg,
            false,
        )
        .0;
        let (b, _, _) = align_units_many(&tp, &ulex, None::<&Lexicon>, &ucfg(cfg), false);
        assert_eq!(a, b);
        // and the E4 candidates
        for k in [1, 3] {
            let a = candidates_many(
                c.n_pairs(),
                |p| c.pair(p),
                &wlex,
                true,
                CandidateStrategy::TopK(TopKMode::Union, k),
            );
            let b = candidates_units_many(
                &pairs,
                &ulex,
                None::<&Lexicon>,
                true,
                CandidateStrategy::TopK(TopKMode::Union, k),
                400,
            );
            assert_eq!(a, b);
        }
    }

    pub(crate) fn bpe_setup(tc: &TrainingCorpus, merges: usize) -> (Granularity, Lexicon, Lexicon) {
        let (g, _) = Granularity::train(
            tc,
            GranularitySpec::Bpe { merges },
            &BpeOptions::default(),
            CountMode::Binary,
        )
        .unwrap();
        let wlex = Lexicon::with_metric(CoocCounts::count(tc), Metric::Mi);
        let ulex = Lexicon::with_metric(g.counts.clone(), Metric::Mi);
        (g, wlex, ulex)
    }

    #[test]
    fn identical_at_any_thread_count_and_with_hybrid_lexicon() {
        let tc = corpus(11, 3000);
        let (g, wlex, ulex) = bpe_setup(&tc, 40);
        let pairs = CorpusUnits {
            corpus: &tc.corpus,
            src: &g.src,
            tgt: &g.tgt,
        };
        for cfg in cfgs() {
            for projection in [
                Projection::AnyLink,
                Projection::MaxSupport,
                Projection::NormSupport { tau: 0.1 },
                Projection::Coverage { kappa: 0.5 },
            ] {
                let mut uc = ucfg(cfg);
                uc.projection = projection;
                uc.max_units = 12; // forces word-level fallbacks
                let run = |t: usize| {
                    crate::threads::with_threads(t, || {
                        align_units_many(&pairs, &ulex, Some(&wlex), &uc, t == 3)
                    })
                };
                let (a, sa, _) = run(1);
                assert!(sa.fallbacks > 0);
                for t in [2, 3, 8] {
                    let (b, sb, _) = run(t);
                    assert_eq!(a, b, "threads {t}");
                    assert_eq!(sa, sb);
                }
                let hy = HybridLexicon::new(&ulex, 5);
                let (c, _, _) = crate::threads::with_threads(4, || {
                    align_units_many(&pairs, &hy, Some(&wlex), &uc, false)
                });
                assert_eq!(a, c, "hybrid");
            }
        }
    }

    /// Word-dependent caps need word-level matrices: refused with a unit-level projection,
    /// accepted with re-solve.
    #[test]
    fn word_caps_need_a_word_level_solver() {
        let g = crate::solve::GreedyConfig {
            word_caps: Some("at-least".parse().unwrap()),
            ..crate::solve::GreedyConfig::with_min_gain(0.0)
        };
        let mut uc = ucfg(AlignConfig {
            normalize: true,
            solver: SolverConfig::Greedy(g),
        });
        assert!(uc.check().unwrap_err().contains("word-level"));
        uc.projection = Projection::ReSolve {
            agg: crate::aggregate::UnitAgg::Max,
        };
        assert!(uc.check().is_ok());
    }

    #[test]
    fn fallback_pairs_get_the_word_level_links() {
        let tc = corpus(5, 800);
        let (g, wlex, ulex) = bpe_setup(&tc, 30);
        let c = &tc.corpus;
        let pairs = CorpusUnits {
            corpus: c,
            src: &g.src,
            tgt: &g.tgt,
        };
        let mut uc = ucfg(AlignConfig::default());
        uc.max_units = 1; // every pair with 2+ units falls back
        let n_over = count_over_max_units(&pairs, uc.max_units);
        let (b, st, _) = align_units_many(&pairs, &ulex, Some(&wlex), &uc, false);
        assert_eq!(st.fallbacks as usize, n_over);
        let a = word_alignments(&tc, &wlex, &AlignConfig::default());
        let mut bufs = (UnitBuf::default(), UnitBuf::default());
        for p in 0..c.n_pairs() {
            let (s, t) = pairs.units(p, &mut bufs.0, &mut bufs.1);
            if s.len().max(t.len()) > 1 {
                assert_eq!(a.fwd.get(p), b.fwd.get(p));
                assert_eq!(a.inv.get(p), b.inv.get(p));
            }
        }
    }

    #[test]
    fn unit_symmetrisation_gives_a_joint_alignment() {
        let tc = corpus(9, 600);
        let (g, wlex, ulex) = bpe_setup(&tc, 30);
        let pairs = CorpusUnits {
            corpus: &tc.corpus,
            src: &g.src,
            tgt: &g.tgt,
        };
        let mut uc = ucfg(AlignConfig::default());
        uc.unit_symmetrize = Some(Method::Union);
        let (j, _, _) = align_units_many(&pairs, &ulex, Some(&wlex), &uc, false);
        assert_eq!(j.directions, Directions::Joint);
        assert!(j.check(Selection::Joint).is_ok());
        // any-link of the unit union = the union of the projected directions
        let (both, _, _) = align_units_many(
            &pairs,
            &ulex,
            Some(&wlex),
            &ucfg(AlignConfig::default()),
            false,
        );
        let mut s = crate::pipeline::SelectScratch::default();
        let mut out = Vec::new();
        for p in 0..pairs.len() {
            let (ws, wt) = pairs.words(p);
            both.select(
                p,
                ws.len(),
                wt.len(),
                Selection::Sym(Method::Union),
                &mut s,
                &mut out,
            );
            let jl: Vec<(u32, u32)> = j
                .joint
                .get(p)
                .iter()
                .map(|&(a, b)| (a as u32, b as u32))
                .collect();
            assert_eq!(out, jl);
        }
        let bad = UnitAlignConfig {
            align: AlignConfig {
                normalize: true,
                solver: SolverConfig::ThresholdAll {
                    theta: DEFAULT_THETA,
                },
            },
            ..uc
        };
        assert!(bad.check().is_err());
    }

    #[test]
    fn filters_mask_units() {
        let tc = corpus(2, 500);
        let (g, _, mut ulex) = bpe_setup(&tc, 30);
        let f = UnitFilter {
            min_chars: 3,
            affix_cap: Some(0.2),
            continuation_only: false,
        };
        let ks = f.keep(g.src.units(), &g.counts.src_df, g.counts.n);
        let kt = f.keep(g.tgt.units(), &g.counts.tgt_df, g.counts.n);
        assert!(ks.iter().any(|&k| !k) && kt.iter().any(|&k| !k));
        for (u, &k) in ks.iter().enumerate().skip(2) {
            let key = g.src.units().word(u as u32);
            let key = key.strip_prefix(b" ").unwrap_or(key);
            let df = g.counts.src_df[u] as f64 / g.counts.n as f64;
            assert_eq!(k, key.len() >= 3 && df <= 0.2, "unit {u}");
        }
        ulex.mask(&ks, &kt);
        let cc = ulex.counts();
        for s in 0..cc.n_src() as u32 {
            for &t in cc.row(s).0 {
                if !ks[s as usize] || !kt[t as usize] {
                    assert_eq!(ulex.score(s, t), 0.0);
                }
            }
        }
        // re-materialising restores the scores
        let full = Lexicon::with_metric(g.counts.clone(), Metric::Mi);
        ulex.materialize(Metric::Mi);
        assert_eq!(ulex.scores(), full.scores());
        assert!(UnitFilter::default().is_off());
        // continuation pieces only: marked units are kept, the others filtered as before
        let fc = UnitFilter {
            continuation_only: true,
            ..f
        };
        let kc = fc.keep(g.src.units(), &g.counts.src_df, g.counts.n);
        let mut marked_dropped = 0;
        for (u, (&k, &kf)) in kc.iter().zip(&ks).enumerate().skip(2) {
            let marked = g.src.units().word(u as u32).starts_with(b" ");
            assert_eq!(k, marked || kf, "unit {u}");
            marked_dropped += usize::from(marked && !kf);
        }
        assert!(
            marked_dropped > 0,
            "the fixture should drop some marked units"
        );
        assert!(kc.iter().any(|&k| !k), "and some continuation pieces");
    }
}
