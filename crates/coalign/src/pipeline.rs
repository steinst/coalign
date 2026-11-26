//! Aligning many sentence pairs: fill → (2D normalisation) → solver, in parallel, with
//! per-thread buffers reused across sentences.
//!
//! Work is split into fixed chunks of consecutive pairs. Each chunk writes its links into its
//! own flat buffers, and the chunks are joined in order, so the result is the same at any
//! thread count (and each pair's links depend only on that pair and the lexicon).
//!
//! Output selection follows gizapp: `fwd`, `inv`, `joint`, or a symmetrisation
//! of `fwd` and `inv` by `swa_common::symmetrize` (Max-θ's own result is `union`).

use std::io::{self, Write};
use std::str::FromStr;
use std::time::Instant;

use rayon::prelude::*;
use swa_common::symmetrize::{symmetrize_with, Method, SymScratch};

use crate::candidates::{generate, CandidateScratch, CandidateStrategy};
use crate::matrix::{normalize_2d, FillScratch, ScoreMatrix, ScoreSource, SumScratch};
use crate::solve::greedy::{FertilityCounts, Weights};
use crate::solve::moore::relabel;
use crate::solve::{
    union_sorted, Directions, Greedy, GreedyConfig, Link, Links, MaxTheta, Moore, MooreConfig,
    Solver, ThresholdAll, Ties, WordCapRule,
};

/// Pairs per parallel work item.
pub(crate) const CHUNK: usize = 256;

/// The link-selection algorithm and its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverConfig {
    /// Max-θ (`fwd`, `inv`, union): the published 2D-Linking method.
    MaxTheta { theta: f32, ties: Ties },
    /// Threshold-all (θ-Linking), a joint solver.
    ThresholdAll { theta: f32 },
    /// Greedy selection under fertility caps, a joint solver; θ is its minimum
    /// gain τ.
    Greedy(GreedyConfig),
    /// Moore's (2005) type-level competitive linking with token selection, a
    /// joint solver; θ is its score threshold.
    Moore(MooreConfig),
}

impl SolverConfig {
    /// Which outputs the solver produces.
    pub fn directions(&self) -> Directions {
        match self {
            SolverConfig::MaxTheta { .. } => Directions::Both,
            SolverConfig::ThresholdAll { .. }
            | SolverConfig::Greedy(_)
            | SolverConfig::Moore(_) => Directions::Joint,
        }
    }

    /// Name used on the command line.
    pub fn name(&self) -> &'static str {
        match self {
            SolverConfig::MaxTheta { .. } => "max-theta",
            SolverConfig::ThresholdAll { .. } => "threshold-all",
            SolverConfig::Greedy(_) => "greedy",
            SolverConfig::Moore(_) => "moore",
        }
    }

    /// The threshold θ (for greedy, the minimum gain τ).
    pub fn theta(&self) -> f32 {
        match *self {
            SolverConfig::MaxTheta { theta, .. } | SolverConfig::ThresholdAll { theta } => theta,
            SolverConfig::Greedy(g) => g.min_gain,
            SolverConfig::Moore(m) => m.theta,
        }
    }

    /// The same solver with another θ.
    pub fn with_theta(self, theta: f32) -> SolverConfig {
        match self {
            SolverConfig::MaxTheta { ties, .. } => SolverConfig::MaxTheta { theta, ties },
            SolverConfig::ThresholdAll { .. } => SolverConfig::ThresholdAll { theta },
            SolverConfig::Greedy(g) => SolverConfig::Greedy(GreedyConfig {
                min_gain: theta,
                ..g
            }),
            SolverConfig::Moore(m) => SolverConfig::Moore(MooreConfig { theta, ..m }),
        }
    }
}

/// Default θ (the paper's 20 on its 0–100 scale).
pub const DEFAULT_THETA: f32 = 0.2;

/// Per-sentence alignment configuration. The metric is chosen when the lexicon is built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignConfig {
    /// Apply 2D normalisation (the published method); `false` runs the solver on raw scores.
    pub normalize: bool,
    pub solver: SolverConfig,
}

impl AlignConfig {
    /// Whether the matrix is 2D-normalised before the solver: `normalize`, except for the
    /// greedy solver on row-normalised weights `R`, which start from the raw scores.
    pub fn normalize_2d(&self) -> bool {
        self.normalize
            && !matches!(self.solver, SolverConfig::Greedy(g) if g.weights == Weights::Row)
    }

    /// The first pass that word-dependent caps `k_j` are estimated from: published 2D-Linking
    /// (2D-normalised Max-θ, union of `fwd` and `inv`) at the rule's θ₁, independent of the
    /// second pass's θ, weights and normalisation.
    pub fn first_pass(rule: WordCapRule) -> AlignConfig {
        AlignConfig {
            normalize: true,
            solver: SolverConfig::MaxTheta {
                theta: rule.first_theta,
                ties: Ties::First,
            },
        }
    }
}

impl Default for AlignConfig {
    fn default() -> Self {
        AlignConfig {
            normalize: true,
            solver: SolverConfig::MaxTheta {
                theta: DEFAULT_THETA,
                ties: Ties::Positional,
            },
        }
    }
}

/// Links of many pairs in one flat array (`offsets` has one entry more than pairs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatLinks {
    offsets: Vec<usize>,
    links: Vec<Link>,
}

impl Default for FlatLinks {
    fn default() -> Self {
        FlatLinks {
            offsets: vec![0],
            links: Vec::new(),
        }
    }
}

impl FlatLinks {
    /// Links of pair `p`.
    pub fn get(&self, p: usize) -> &[Link] {
        &self.links[self.offsets[p]..self.offsets[p + 1]]
    }

    /// Number of pairs.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether there are no pairs.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total number of links.
    pub fn n_links(&self) -> usize {
        self.links.len()
    }

    /// Append the links of the next pair.
    pub fn push(&mut self, links: &[Link]) {
        self.links.extend_from_slice(links);
        self.offsets.push(self.links.len());
    }

    /// Give every pair up to `n` an entry (empty for pairs not pushed).
    pub fn pad_to(&mut self, n: usize) {
        self.offsets.resize(n + 1, self.links.len());
    }

    pub(crate) fn append(&mut self, other: FlatLinks) {
        let base = self.links.len();
        self.links.extend_from_slice(&other.links);
        self.offsets
            .extend(other.offsets[1..].iter().map(|&o| o + base));
    }
}

/// The result of [`align_many`]: per pair, `fwd` and `inv` for two-direction solvers, or
/// `joint` for joint solvers (the other lists are empty).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alignments {
    pub directions: Directions,
    pub fwd: FlatLinks,
    pub inv: FlatLinks,
    pub joint: FlatLinks,
}

/// What to output for each pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Fwd,
    Inv,
    /// The joint alignment of a joint solver.
    Joint,
    /// A symmetrisation of `fwd` and `inv` (only for two-direction solvers).
    Sym(Method),
}

impl FromStr for Selection {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "fwd" => Ok(Selection::Fwd),
            "inv" => Ok(Selection::Inv),
            "joint" => Ok(Selection::Joint),
            _ => s.parse().map(Selection::Sym),
        }
    }
}

impl Selection {
    /// The file-name part: `fwd`, `inv`, `joint` or the method name.
    pub fn name(&self) -> &'static str {
        match self {
            Selection::Fwd => "fwd",
            Selection::Inv => "inv",
            Selection::Joint => "joint",
            Selection::Sym(m) => m.name(),
        }
    }
}

/// Scratch for producing one pair's selected links.
#[derive(Default)]
pub struct SelectScratch {
    sym: SymScratch,
    a: Vec<(u32, u32)>,
    b: Vec<(u32, u32)>,
    u: Vec<Link>,
}

impl Alignments {
    /// Check that `sel` exists for this solver.
    pub fn check(&self, sel: Selection) -> Result<(), String> {
        match (self.directions, sel) {
            (Directions::Both, Selection::Joint) => Err(
                "this solver produces two directions: ask for fwd, inv or a symmetrisation \
                 (union is Max-θ's own result)"
                    .into(),
            ),
            (Directions::Joint, Selection::Joint) | (Directions::Both, _) => Ok(()),
            (Directions::Joint, _) => Err(format!(
                "this solver produces one joint alignment: '{}' is not available \
                 (use the joint output)",
                sel.name()
            )),
        }
    }

    /// The default selection: `grow-diag-final-and` for two-direction solvers (Max-θ), `joint`
    /// for joint solvers (revised 2026-11-19).
    pub fn default_selection(&self) -> Selection {
        match self.directions {
            Directions::Both => Selection::Sym(Method::GrowDiagFinalAnd),
            Directions::Joint => Selection::Joint,
        }
    }

    /// Selected links of pair `p` (lengths `l`, `m`) as `(u32, u32)`, sorted, into `out`.
    /// `sel` must have passed [`Alignments::check`].
    pub fn select(
        &self,
        p: usize,
        l: usize,
        m: usize,
        sel: Selection,
        s: &mut SelectScratch,
        out: &mut Vec<(u32, u32)>,
    ) {
        let wide = |x: &[Link], o: &mut Vec<(u32, u32)>| {
            o.clear();
            o.extend(x.iter().map(|&(i, j)| (i as u32, j as u32)));
        };
        match sel {
            Selection::Fwd => wide(self.fwd.get(p), out),
            Selection::Inv => wide(self.inv.get(p), out),
            Selection::Joint => wide(self.joint.get(p), out),
            Selection::Sym(Method::Union) => {
                union_sorted(self.fwd.get(p), self.inv.get(p), &mut s.u);
                wide(&s.u, out);
            }
            Selection::Sym(method) => {
                wide(self.fwd.get(p), &mut s.a);
                wide(self.inv.get(p), &mut s.b);
                *out = symmetrize_with(l, m, &s.a, &s.b, method, &mut s.sym);
            }
        }
    }
}

/// Time spent per stage, summed over all worker threads (only with profiling on).
#[derive(Clone, Copy, Debug, Default)]
pub struct AlignProfile {
    /// Matrix fill, including lookups.
    pub fill_ns: u64,
    /// Lexicon lookups alone (inside `fill_ns`).
    pub lookup_ns: u64,
    /// Number of `(source type, target type)` lookups.
    pub lookups: u64,
    pub normalize_ns: u64,
    pub solve_ns: u64,
    pub pairs: u64,
    pub cells: u64,
}

impl AlignProfile {
    pub(crate) fn add(&mut self, o: &AlignProfile) {
        self.fill_ns += o.fill_ns;
        self.lookup_ns += o.lookup_ns;
        self.lookups += o.lookups;
        self.normalize_ns += o.normalize_ns;
        self.solve_ns += o.solve_ns;
        self.pairs += o.pairs;
        self.cells += o.cells;
    }

    /// Thread-time of the measured stages.
    pub fn total_ns(&self) -> u64 {
        self.fill_ns + self.normalize_ns + self.solve_ns
    }
}

/// Buffers for building one matrix.
pub(crate) struct MatrixBufs {
    pub(crate) fill: FillScratch,
    sums: SumScratch,
    mat: Vec<f32>,
}

impl MatrixBufs {
    pub(crate) fn new(profile: bool) -> Self {
        MatrixBufs {
            fill: FillScratch::with_profile(profile),
            sums: SumScratch::default(),
            mat: Vec::new(),
        }
    }

    /// Fill (and normalise) the matrix of one pair.
    pub(crate) fn build(
        &mut self,
        src: &[u32],
        tgt: &[u32],
        lex: &impl ScoreSource,
        normalize: bool,
        prof: Option<&mut AlignProfile>,
    ) -> ScoreMatrix<'_> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        let mut mat = ScoreMatrix::new(src.len(), tgt.len(), &mut self.mat);
        lex.fill(src, tgt, mat.v, &mut self.fill);
        let t1 = prof.as_ref().map(|_| Instant::now());
        if normalize {
            normalize_2d(&mut mat, &mut self.sums);
        }
        if let (Some(p), Some(t0), Some(t1)) = (prof, t0, t1) {
            p.fill_ns += (t1 - t0).as_nanos() as u64;
            p.normalize_ns += t1.elapsed().as_nanos() as u64;
            p.pairs += 1;
            p.cells += (src.len() * tgt.len()) as u64;
        }
        mat
    }
}

struct ChunkOut {
    fwd: FlatLinks,
    inv: FlatLinks,
    joint: FlatLinks,
    prof: AlignProfile,
}

fn run<'a, S, F>(
    n: usize,
    pair: &F,
    lex: &impl ScoreSource,
    normalize: bool,
    solver: &S,
    profile: bool,
) -> (Alignments, Option<AlignProfile>)
where
    S: Solver,
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    let dirs = solver.directions();
    let chunks: Vec<ChunkOut> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || {
                (
                    MatrixBufs::new(profile),
                    S::Scratch::default(),
                    Links::default(),
                )
            },
            |(mb, sc, links), c| {
                swa_common::cancel::check();
                let mut o = ChunkOut {
                    fwd: FlatLinks::default(),
                    inv: FlatLinks::default(),
                    joint: FlatLinks::default(),
                    prof: AlignProfile::default(),
                };
                mb.fill.lookup_ns = 0;
                mb.fill.lookups = 0;
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (src, tgt) = pair(p);
                    let m = mb.build(src, tgt, lex, normalize, profile.then_some(&mut o.prof));
                    let t = profile.then(Instant::now);
                    solver.solve_pair(&m, src, tgt, sc, links);
                    if let Some(t) = t {
                        o.prof.solve_ns += t.elapsed().as_nanos() as u64;
                    }
                    match dirs {
                        Directions::Both => {
                            o.fwd.push(&links.fwd);
                            o.inv.push(&links.inv);
                        }
                        Directions::Joint => o.joint.push(&links.joint),
                    }
                }
                o.prof.lookup_ns = mb.fill.lookup_ns;
                o.prof.lookups = mb.fill.lookups;
                o
            },
        )
        .collect();
    let mut out = Alignments {
        directions: dirs,
        fwd: FlatLinks::default(),
        inv: FlatLinks::default(),
        joint: FlatLinks::default(),
    };
    let mut prof = AlignProfile::default();
    for c in chunks {
        out.fwd.append(c.fwd);
        out.inv.append(c.inv);
        out.joint.append(c.joint);
        prof.add(&c.prof);
    }
    // Every pair has an entry in each list, empty where the solver does not produce it.
    for f in [&mut out.fwd, &mut out.inv, &mut out.joint] {
        f.offsets.resize(n + 1, f.links.len());
    }
    (out, profile.then_some(prof))
}

/// Align pairs `0..n`, where `pair(p)` gives the source and target token ids of pair `p`, using
/// the current rayon pool. Every sentence must have at most 65,535 tokens. With `profile`,
/// per-stage thread-times are measured too (a small overhead).
pub fn align_many<'a, F>(
    n: usize,
    pair: F,
    lex: &impl ScoreSource,
    cfg: &AlignConfig,
    profile: bool,
) -> (Alignments, Option<AlignProfile>)
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    let normalize = cfg.normalize_2d();
    match cfg.solver {
        SolverConfig::MaxTheta { theta, ties } => {
            run(n, &pair, lex, normalize, &MaxTheta { theta, ties }, profile)
        }
        SolverConfig::ThresholdAll { theta } => {
            run(n, &pair, lex, normalize, &ThresholdAll { theta }, profile)
        }
        SolverConfig::Greedy(g) => {
            let solver = greedy_solver(g, |rule| {
                let fp = AlignConfig::first_pass(rule);
                let theta = fp.solver.theta();
                let (first, _) = run(n, &pair, lex, fp.normalize, &MaxTheta::first(theta), false);
                word_caps(&first, n, |p| pair(p).1, rule)
            });
            run(n, &pair, lex, normalize, &solver, profile)
        }
        SolverConfig::Moore(m) => run(n, &pair, lex, normalize, &Moore::new(m), profile),
    }
}

/// [`align_many`] with a solver built by the caller (e.g. Moore's oracle, which carries gold
/// links), on the raw or 2D-normalised matrix.
pub fn align_with<'a, F, S>(
    n: usize,
    pair: F,
    lex: &impl ScoreSource,
    normalize: bool,
    solver: &S,
    profile: bool,
) -> (Alignments, Option<AlignProfile>)
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
    S: Solver,
{
    run(n, &pair, lex, normalize, solver, profile)
}

/// Positional relabelling ([`relabel`]) of every pair's `fwd`, `inv` and `joint` links, given
/// the word ids of pair `p` (parallel; each pair depends only on itself).
pub fn relabel_alignments<'a, F>(al: &mut Alignments, n: usize, pair: F, max_states: usize)
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    let one = |fl: &FlatLinks| -> FlatLinks {
        let chunks: Vec<FlatLinks> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map_init(Vec::new, |buf, c| {
                let mut o = FlatLinks::default();
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (s, t) = pair(p);
                    relabel(s, t, fl.get(p), max_states, buf);
                    o.push(buf);
                }
                o
            })
            .collect();
        let mut out = FlatLinks::default();
        for c in chunks {
            out.append(c);
        }
        out
    };
    al.fwd = one(&al.fwd);
    al.inv = one(&al.inv);
    al.joint = one(&al.joint);
}

/// The greedy solver of `g`; with word-dependent caps, `caps` runs the first pass and returns
/// the cap table.
pub(crate) fn greedy_solver(g: GreedyConfig, caps: impl FnOnce(WordCapRule) -> Vec<u16>) -> Greedy {
    match g.word_caps {
        None => Greedy::new(g),
        Some(rule) => Greedy::with_tgt_caps(g, caps(rule).into()),
    }
}

/// Word-dependent target caps from a first-pass alignment of `n` pairs: the joint
/// links of a joint solver, the union of `fwd` and `inv` otherwise. `tgt(p)` gives the target
/// type ids of pair `p`. Sequential and integer-valued, so deterministic.
pub fn word_caps<'a>(
    first: &Alignments,
    n: usize,
    tgt: impl Fn(usize) -> &'a [u32],
    rule: WordCapRule,
) -> Vec<u16> {
    let mut fc = FertilityCounts::default();
    let mut u = Vec::new();
    for p in 0..n {
        let links = match first.directions {
            Directions::Joint => first.joint.get(p),
            Directions::Both => {
                union_sorted(first.fwd.get(p), first.inv.get(p), &mut u);
                &u
            }
        };
        fc.add_pair(tgt(p), links);
    }
    fc.caps(rule)
}

/// The candidate set of every pair (experiment E4), on the raw or normalised matrix.
pub fn candidates_many<'a, F>(
    n: usize,
    pair: F,
    lex: &impl ScoreSource,
    normalize: bool,
    strategy: CandidateStrategy,
) -> FlatLinks
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    let chunks: Vec<FlatLinks> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || {
                (
                    MatrixBufs::new(false),
                    CandidateScratch::default(),
                    Vec::new(),
                )
            },
            |(mb, ts, out), c| {
                let mut o = FlatLinks::default();
                for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    let (src, tgt) = pair(p);
                    let m = mb.build(src, tgt, lex, normalize, None);
                    generate(&m, strategy, ts, out);
                    o.push(out);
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

/// Format `n_blocks` blocks in parallel and write them in order, a bounded wave at a time: only
/// `WAVE_PER_THREAD` blocks per worker thread are ever held, so memory does not grow with the
/// output. `block(state, b)` appends block `b` to the buffer; a write error stops the run and
/// is returned. The bytes written do not depend on the thread count.
fn write_blocks<W, S, I, F>(mut w: W, n_blocks: usize, init: I, block: F) -> io::Result<()>
where
    W: Write,
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut Vec<u8>) + Sync,
{
    const WAVE_PER_THREAD: usize = 4;
    let wave = rayon::current_num_threads().max(1) * WAVE_PER_THREAD;
    let mut start = 0;
    while start < n_blocks {
        let end = (start + wave).min(n_blocks);
        let blocks: Vec<Vec<u8>> = (start..end)
            .into_par_iter()
            .map_init(&init, |s, b| {
                let mut buf = Vec::new();
                block(s, b, &mut buf);
                buf
            })
            .collect();
        for b in blocks {
            w.write_all(&b)?;
        }
        start = end;
    }
    w.flush()
}

/// One line per pair: the cells `> 0` of its score matrix (the matrix a word-level solver or
/// [`candidates_many`] sees, 2D-normalised if `normalize`) as `i-j:SCORE` (0-based), separated
/// by spaces; a pair without such a cell gives an empty line. `tgt_len(p)` is the target length
/// of pair `p`. For inspection (error attribution, experiment E11). Matrices are scored in
/// parallel and written in order a bounded batch at a time (never all of them at once), so the
/// bytes are identical at any thread count.
pub fn write_scores_many<'a, W, F>(
    w: W,
    n: usize,
    pair: F,
    tgt_len: impl Fn(usize) -> usize + Sync,
    lex: &impl ScoreSource,
    normalize: bool,
) -> io::Result<()>
where
    W: Write,
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    write_blocks(
        w,
        n.div_ceil(CHUNK),
        || MatrixBufs::new(false),
        |mb, c, buf| {
            for p in c * CHUNK..((c + 1) * CHUNK).min(n) {
                let (src, tgt) = pair(p);
                let m = tgt_len(p);
                let mut first = true;
                for (cell, &x) in mb
                    .build(src, tgt, lex, normalize, None)
                    .v
                    .iter()
                    .enumerate()
                {
                    if x > 0.0 {
                        let sep = if first { "" } else { " " };
                        let _ = write!(buf, "{sep}{}-{}:{x}", cell / m, cell % m);
                        first = false;
                    }
                }
                buf.push(b'\n');
            }
        },
    )
}

/// Write one Pharaoh line per input line. `line_pair(k)` gives the pair of line `k` (`None`
/// for a skipped line, written empty), `lens(p)` the lengths of pair `p`. Lines are formatted
/// in parallel and written in order, a bounded batch of blocks at a time.
pub fn write_pharaoh<W: Write>(
    w: W,
    n_lines: usize,
    line_pair: impl Fn(usize) -> Option<usize> + Sync,
    lens: impl Fn(usize) -> (usize, usize) + Sync,
    al: &Alignments,
    sel: Selection,
) -> io::Result<()> {
    const LINES: usize = 8192;
    write_blocks(
        w,
        n_lines.div_ceil(LINES),
        || (SelectScratch::default(), Vec::new()),
        |(s, links), b, buf| {
            for k in b * LINES..((b + 1) * LINES).min(n_lines) {
                if let Some(p) = line_pair(k) {
                    let (l, m) = lens(p);
                    al.select(p, l, m, sel, s, links);
                    for (n, &(i, j)) in links.iter().enumerate() {
                        if n > 0 {
                            buf.push(b' ');
                        }
                        let _ = write!(buf, "{i}-{j}");
                    }
                }
                buf.push(b'\n');
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooc::CoocCounts;
    use crate::input::TrainingCorpus;
    use crate::lexicon::Lexicon;
    use crate::matrix::HybridLexicon;
    use crate::metric::Metric;
    use swa_common::corpus::ReadOptions;

    fn corpus(seed: u64, lines: usize) -> TrainingCorpus {
        let mut x = seed;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let (mut src, mut tgt) = (Vec::new(), Vec::new());
        for k in 0..lines {
            let (ls, lt) = (next(14), next(14));
            let mut s: Vec<String> = (0..ls).map(|_| format!("s{}", next(80))).collect();
            let mut t: Vec<String> = (0..lt).map(|_| format!("t{}", next(80))).collect();
            // A signal: word sK tends to come with tK.
            if ls > 0 && lt > 0 {
                let w = next(40);
                s[0] = format!("s{w}");
                let pos = k % t.len();
                t[pos] = format!("t{w}");
            }
            if k % 50 == 0 {
                s = (0..120).map(|i| format!("s{i}")).collect(); // too long: skipped
            }
            src.push(s.join(" "));
            tgt.push(t.join(" "));
        }
        TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap()
    }

    fn align_with(
        tc: &TrainingCorpus,
        lex: &impl ScoreSource,
        cfg: &AlignConfig,
        threads: usize,
    ) -> Alignments {
        crate::threads::with_threads(threads, || {
            align_many(
                tc.corpus.n_pairs(),
                |p| tc.corpus.pair(p),
                lex,
                cfg,
                threads == 3,
            )
            .0
        })
    }

    #[test]
    fn identical_at_any_thread_count() {
        let tc = corpus(5, 3000);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        for cfg in [
            AlignConfig::default(),
            AlignConfig {
                normalize: false,
                solver: SolverConfig::MaxTheta {
                    theta: 0.0,
                    ties: Ties::First,
                },
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::ThresholdAll { theta: 0.1 },
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::Greedy(GreedyConfig {
                    src_cap: 2,
                    budget: Some(1.0),
                    ..GreedyConfig::with_min_gain(0.05)
                }),
            },
            AlignConfig {
                normalize: false,
                solver: SolverConfig::Greedy(GreedyConfig {
                    candidates: "union:2".parse().unwrap(),
                    src_cap: 1,
                    penalty: 0.01,
                    ..GreedyConfig::with_min_gain(0.0)
                }),
            },
            // one-sided with word-dependent caps (a first pass over the corpus), and
            // symmetric on row weights, full greedy.
            AlignConfig {
                normalize: true,
                solver: SolverConfig::Greedy(GreedyConfig {
                    alpha: 0.5,
                    word_caps: Some("at-least:0.8".parse().unwrap()),
                    ..GreedyConfig::with_min_gain(0.05)
                }),
            },
            AlignConfig {
                normalize: true,
                solver: SolverConfig::Greedy(GreedyConfig {
                    alpha: 0.25,
                    lambda: Some(0.5),
                    lazy: false,
                    weights: Weights::Row,
                    src_cap: 2,
                    ..GreedyConfig::with_min_gain(0.01)
                }),
            },
        ] {
            let a = align_with(&tc, &lex, &cfg, 1);
            assert!(a.fwd.n_links() + a.joint.n_links() > 0);
            for t in [2, 3, 8] {
                assert_eq!(align_with(&tc, &lex, &cfg, t), a, "threads {t}, {cfg:?}");
            }
            let hy = HybridLexicon::new(&lex, 10);
            assert_eq!(align_with(&tc, &hy, &cfg, 4), a, "hybrid lexicon");
        }
    }

    /// Word-dependent caps: θ_k = 0 under at-least gives b = 1 for every word, θ_k = 1 under
    /// printed gives b = 5, so they reproduce the global caps 1 and 5. In between, caps lie in
    /// 1..=5 and the output differs from both.
    #[test]
    fn word_caps_extremes_are_global_caps() {
        let tc = corpus(5, 3000);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        let c = &tc.corpus;
        let g = GreedyConfig {
            alpha: 0.5,
            ..GreedyConfig::with_min_gain(0.0)
        };
        let run = |g: GreedyConfig| {
            align_with(
                &tc,
                &lex,
                &AlignConfig {
                    normalize: true,
                    solver: SolverConfig::Greedy(g),
                },
                4,
            )
        };
        let rule = |s: &str| Some(s.parse::<WordCapRule>().unwrap());
        let cap1 = run(g);
        let cap5 = run(GreedyConfig { tgt_cap: 5, ..g });
        assert_eq!(
            run(GreedyConfig {
                word_caps: rule("at-least:0"),
                ..g
            }),
            cap1
        );
        assert_eq!(
            run(GreedyConfig {
                word_caps: rule("printed:1"),
                ..g
            }),
            cap5
        );
        let mid = run(GreedyConfig {
            word_caps: rule("at-least:0.8"),
            ..g
        });
        assert_ne!(mid, cap1);
        assert_ne!(mid, cap5);
        // The table itself, from the first pass.
        let (first, _) = align_many(
            c.n_pairs(),
            |p| c.pair(p),
            &lex,
            &AlignConfig::first_pass(rule("at-least").unwrap()),
            false,
        );
        let caps = word_caps(
            &first,
            c.n_pairs(),
            |p| c.pair(p).1,
            rule("at-least").unwrap(),
        );
        assert!(caps.iter().all(|&k| k <= 5));
        assert!(caps.contains(&1) && caps.iter().any(|&k| k >= 2));
    }

    #[test]
    fn written_output_identical_at_any_thread_count_and_one_line_per_input_line() {
        let tc = corpus(8, 2000);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        let c = &tc.corpus;
        let text = |threads: usize, sel: Selection| {
            crate::threads::with_threads(threads, || {
                let (al, _) = align_many(
                    c.n_pairs(),
                    |p| c.pair(p),
                    &lex,
                    &AlignConfig::default(),
                    false,
                );
                let mut buf = Vec::new();
                write_pharaoh(
                    &mut buf,
                    c.n_lines(),
                    |k| c.pair_of_line(k),
                    |p| {
                        let (a, b) = c.pair(p);
                        (a.len(), b.len())
                    },
                    &al,
                    sel,
                )
                .unwrap();
                buf
            })
        };
        for sel in [
            Selection::Fwd,
            Selection::Inv,
            Selection::Sym(Method::Union),
            Selection::Sym(Method::GrowDiagFinalAnd),
        ] {
            let a = text(1, sel);
            assert_eq!(a, text(6, sel));
            let s = String::from_utf8(a).unwrap();
            assert_eq!(s.lines().count(), c.n_lines());
            // Skipped (too long) lines are empty.
            assert_eq!(s.lines().next().unwrap(), "");
        }
    }

    #[test]
    fn per_pair_result_equals_direct_solve() {
        let tc = corpus(2, 400);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::MiPos);
        let cfg = AlignConfig::default();
        let (al, _) = align_many(
            tc.corpus.n_pairs(),
            |p| tc.corpus.pair(p),
            &lex,
            &cfg,
            false,
        );
        let mut mb = MatrixBufs::new(false);
        let mut links = Links::default();
        let mut sc = Default::default();
        for p in 0..tc.corpus.n_pairs() {
            let (s, t) = tc.corpus.pair(p);
            let m = mb.build(s, t, &lex, true, None);
            MaxTheta {
                theta: DEFAULT_THETA,
                ties: Ties::Positional,
            }
            .solve(&m, &mut sc, &mut links);
            assert_eq!(al.fwd.get(p), links.fwd);
            assert_eq!(al.inv.get(p), links.inv);
        }
    }

    #[test]
    fn selections_are_checked() {
        let tc = corpus(1, 100);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        let n = tc.corpus.n_pairs();
        let (a, _) = align_many(
            n,
            |p| tc.corpus.pair(p),
            &lex,
            &AlignConfig::default(),
            false,
        );
        assert!(a.check(Selection::Joint).is_err());
        assert!(a.check(Selection::Sym(Method::Intersection)).is_ok());
        assert_eq!(
            a.default_selection(),
            Selection::Sym(Method::GrowDiagFinalAnd)
        );
        let cfg = AlignConfig {
            normalize: true,
            solver: SolverConfig::ThresholdAll { theta: 0.2 },
        };
        let (b, _) = align_many(n, |p| tc.corpus.pair(p), &lex, &cfg, false);
        assert!(b.check(Selection::Fwd).is_err());
        assert!(b.check(Selection::Sym(Method::Union)).is_err());
        assert_eq!(b.default_selection(), Selection::Joint);
        assert_eq!(b.fwd.len(), n);
    }

    #[test]
    fn profile_counts_pairs_and_cells() {
        let tc = corpus(4, 500);
        let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
        let c = &tc.corpus;
        let (_, prof) = align_many(
            c.n_pairs(),
            |p| c.pair(p),
            &lex,
            &AlignConfig::default(),
            true,
        );
        let prof = prof.unwrap();
        assert_eq!(prof.pairs as usize, c.n_pairs());
        let cells: usize = (0..c.n_pairs())
            .map(|p| c.pair(p).0.len() * c.pair(p).1.len())
            .sum();
        assert_eq!(prof.cells as usize, cells);
        assert!(prof.lookups > 0 && prof.lookup_ns <= prof.fill_ns);
    }
}
