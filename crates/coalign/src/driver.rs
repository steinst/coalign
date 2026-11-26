//! The drivers shared by the command line and the Python bindings: word-level
//! passes with fitness terms, the feedback round (Moore's Methods 2/3 and everything the
//! fitness terms put on top of its second pass), solver configuration from options, and the
//! `spans learn` / `spans apply` file operations.
//!
//! This code used to live in the `coalign` binary. It reports through [`Report`] (the
//! binary prints stage times and counters to standard error; the bindings are [`Silent`]) and
//! takes every file as a path, as the command line does.

use std::fmt::Display;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use swa_common::symmetrize::{check_links, parse_pharaoh};

use crate::candidates::CandidateStrategy;
use crate::classes::ClassPairs;
use crate::feedback::{FeedbackCounts, FeedbackScore};
use crate::fitness::{
    idf, ContextSim, Feature, Fert, FitnessSource, Jump, Learned, LogLinear, Mdl, RelDist,
    StemBackoff, StemFeature, Term, Votes, WordChars,
};
use crate::input::EncodedText;
use crate::lexicon::{Lexicon, Prune};
use crate::matrix::{HybridLexicon, ScoreSource};
use crate::metric::Metric;
use crate::model_io::Model;
use crate::pipeline::{
    align_many, align_with, AlignConfig, AlignProfile, Alignments, FlatLinks, Selection,
    SolverConfig,
};
use crate::solve::greedy::{
    cap_from_count, check_alpha_lambda, check_budget_penalty, GreedyConfig, Weights, WordCapRule,
};
use crate::solve::moore::{Moore, MooreConfig, OracleGold, TokenSelect, DEFAULT_MAX_STATES};
use crate::solve::Ties;
use crate::spans::{
    merge_line, Candidate, LearnOptions, Merges, Mwis, MwisStats, SideUnits, SpanLexicon, Unit,
};
use crate::stems::{link_partners, StemRule, StemSide, StemSource, StemText};

// ---------------------------------------------------------------------------------------------
// Reporting

/// Where the drivers send stage times, counters and profiles.
pub trait Report {
    /// A stage finished (the time since the last one).
    fn lap(&mut self, stage: &str);
    /// A counter or statistic.
    fn info(&self, key: &str, value: &dyn Display);
    /// The per-stage thread time of one alignment run (`--profile`).
    fn profile(&mut self, p: &AlignProfile, wall_s: f64);
}

/// A [`Report`] that discards everything.
pub struct Silent;

impl Report for Silent {
    fn lap(&mut self, _: &str) {}
    fn info(&self, _: &str, _: &dyn Display) {}
    fn profile(&mut self, _: &AlignProfile, _: f64) {}
}

fn info(rep: &dyn Report, key: &str, value: impl Display) {
    rep.info(key, &value);
}

// ---------------------------------------------------------------------------------------------
// Solver options

/// Link-selection algorithm (the CLI's `--solver`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverName {
    /// Row and column argmaxes above θ (the published method).
    MaxTheta,
    /// Every cell above θ.
    ThresholdAll,
    /// Greedy selection under fertility caps.
    Greedy,
    /// Moore (2005): type-level competitive linking, then token selection.
    Moore,
}

impl SolverName {
    pub fn name(self) -> &'static str {
        match self {
            SolverName::MaxTheta => "max-theta",
            SolverName::ThresholdAll => "threshold-all",
            SolverName::Greedy => "greedy",
            SolverName::Moore => "moore",
        }
    }
}

impl std::str::FromStr for SolverName {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "max-theta" => Ok(SolverName::MaxTheta),
            "threshold-all" => Ok(SolverName::ThresholdAll),
            "greedy" => Ok(SolverName::Greedy),
            "moore" => Ok(SolverName::Moore),
            _ => Err(format!(
                "unknown solver {s:?} (expected 'max-theta', 'threshold-all', 'greedy' or 'moore')"
            )),
        }
    }
}

/// Everything that turns a θ into a [`SolverConfig`]: the CLI's solver flags, which `train` and
/// `align` share and the bindings take as keywords. `None` keeps the solver's default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverOpts {
    pub solver: SolverName,
    // Greedy
    pub candidates: Option<CandidateStrategy>,
    pub src_fertility: Option<usize>,
    pub tgt_fertility: Option<usize>,
    pub budget: Option<f64>,
    pub penalty: Option<f64>,
    pub alpha: Option<f64>,
    pub lambda: Option<f64>,
    pub full_greedy: bool,
    pub weights: Option<Weights>,
    pub word_caps: Option<WordCapRule>,
    /// Greedy: caps adaptive to the length ratio (E7).
    pub adaptive_caps: bool,
    /// Skip 2D normalisation (select on raw scores).
    pub raw: bool,
    /// Moore's token selection (default B).
    pub token_select: Option<TokenSelect>,
    /// Search limit of Moore B/C and of positional relabelling.
    pub max_states: Option<usize>,
    /// Max-θ's tie rule.
    pub ties: Ties,
    /// Feedback: the second-pass solver (default: `solver`, same options).
    pub fb_solver: Option<SolverName>,
    /// Feedback: second-pass normalisation (default: as the first pass).
    pub fb_normalize: Option<bool>,
    /// Feedback: the token selection of a Moore first pass (default A, Moore's Method 1:
    /// type-pair link counts are the same for A, B and the oracle). The default pipeline
    /// uses C.
    pub first_token_select: Option<TokenSelect>,
    /// The diagonal prior `exp(−κ·|i/l − j/m|)` on every word-level pass (the first pass and
    /// the feedback pass), applied to the scores before 2D normalisation, as `--fitness
    /// diag:κ` (it comes before any other fitness term).
    pub diag_prior: Option<f32>,
}

impl SolverOpts {
    /// The defaults of `coalign train`: Max-θ, positional ties.
    pub fn new() -> SolverOpts {
        SolverOpts {
            solver: SolverName::MaxTheta,
            candidates: None,
            src_fertility: None,
            tgt_fertility: None,
            budget: None,
            penalty: None,
            alpha: None,
            lambda: None,
            full_greedy: false,
            weights: None,
            word_caps: None,
            adaptive_caps: false,
            raw: false,
            token_select: None,
            max_states: None,
            ties: Ties::Positional,
            fb_solver: None,
            fb_normalize: None,
            first_token_select: None,
            diag_prior: None,
        }
    }

    /// Whether a greedy option is set.
    pub fn any_greedy(&self) -> bool {
        self.candidates.is_some()
            || self.src_fertility.is_some()
            || self.tgt_fertility.is_some()
            || self.budget.is_some()
            || self.penalty.is_some()
            || self.alpha.is_some()
            || self.lambda.is_some()
            || self.full_greedy
            || self.weights.is_some()
            || self.word_caps.is_some()
            || self.adaptive_caps
    }

    /// Search limit of Moore B/C and of positional relabelling.
    pub fn max_states(&self) -> usize {
        self.max_states.unwrap_or(DEFAULT_MAX_STATES)
    }

    /// The solver `name` at θ, with these options.
    pub fn solver_for(&self, name: SolverName, theta: f32) -> Result<SolverConfig, String> {
        if !(theta.is_finite() && theta >= 0.0) {
            return Err(format!("theta must be a finite number >= 0, got {theta}"));
        }
        Ok(match name {
            SolverName::MaxTheta => SolverConfig::MaxTheta {
                theta,
                ties: self.ties,
            },
            SolverName::ThresholdAll => SolverConfig::ThresholdAll { theta },
            SolverName::Greedy => {
                let d = GreedyConfig::with_min_gain(theta);
                let (budget, penalty) =
                    check_budget_penalty(self.budget.unwrap_or(0.0), self.penalty.unwrap_or(0.0))?;
                let (alpha, lambda) = check_alpha_lambda(self.alpha.unwrap_or(1.0), self.lambda)?;
                SolverConfig::Greedy(GreedyConfig {
                    candidates: self.candidates.unwrap_or(d.candidates),
                    src_cap: self.src_fertility.map_or(Ok(d.src_cap), cap_from_count)?,
                    tgt_cap: self.tgt_fertility.map_or(Ok(d.tgt_cap), cap_from_count)?,
                    budget,
                    penalty,
                    alpha,
                    lambda,
                    lazy: !self.full_greedy,
                    weights: self.weights.unwrap_or(d.weights),
                    word_caps: self.word_caps,
                    adaptive_caps: self.adaptive_caps,
                    ..d
                })
            }
            SolverName::Moore => SolverConfig::Moore(MooreConfig {
                max_states: self.max_states(),
                ..MooreConfig::new(theta, self.token_select.unwrap_or(TokenSelect::B))
            }),
        })
    }

    /// The configuration of a run without a feedback round, for one θ.
    pub fn config_for(&self, theta: f32) -> Result<AlignConfig, String> {
        Ok(AlignConfig {
            normalize: !self.raw,
            solver: self.solver_for(self.solver, theta)?,
        })
    }

    /// The first pass of a feedback run: as [`SolverOpts::config_for`], except that a Moore
    /// first pass uses `first_token_select`, by default Method 1 with token selection A:
    /// `token_select` applies to the second pass (Moore's 3B/3C select tokens in the last
    /// pass), and the link counts are per type pair, which A, B and the oracle share (A is the
    /// cheapest). Token selection C links down to its HI first and so changes the counts.
    pub fn first_pass_config_for(&self, theta: f32) -> Result<AlignConfig, String> {
        let mut cfg = self.config_for(theta)?;
        if let SolverConfig::Moore(m) = &mut cfg.solver {
            m.select = self.first_token_select.unwrap_or(TokenSelect::A);
        }
        Ok(cfg)
    }

    /// The second pass of a feedback run at θ (`select`: the token selection to use instead of
    /// `token_select`).
    pub fn fb_config_for(
        &self,
        theta: f32,
        select: Option<TokenSelect>,
    ) -> Result<AlignConfig, String> {
        let name = self.fb_solver.unwrap_or(self.solver);
        let mut solver = self.solver_for(name, theta)?;
        if let (Some(x), SolverConfig::Moore(m)) = (select, &mut solver) {
            m.select = x;
        }
        Ok(AlignConfig {
            normalize: self.fb_normalize.unwrap_or(!self.raw),
            solver,
        })
    }
}

impl Default for SolverOpts {
    fn default() -> Self {
        SolverOpts::new()
    }
}

/// `terms` with the diagonal prior `kappa` in front (the fitness terms of one word-level pass).
pub fn with_prior(kappa: Option<f32>, terms: &[Term]) -> Vec<Term> {
    kappa
        .map(Term::Diag)
        .into_iter()
        .chain(terms.iter().copied())
        .collect()
}

/// The fitness terms of a unit-level first pass (`hybrid`: hybrid evidence, else a
/// projection), shared by training and inference (CLI and Python) so that a saved model aligns
/// new text as training aligned its corpus. `fitness` holds the matrix-only `--fitness` terms
/// and applies only to a pass without a feedback round (`fb`), as on a word-level first pass.
///
/// - Hybrid evidence aligns the aggregated word matrix, a word-level pass: the diagonal prior
///   `kappa` ([`SolverOpts::diag_prior`]) comes first, then `fitness` ([`with_prior`]), with or
///   without feedback.
/// - A projection aligns the unit matrix (and word-level fallback pairs over the unit cap):
///   `fitness` alone; the prior is for word-level passes.
pub fn unit_pass_terms(hybrid: bool, kappa: Option<f32>, fitness: &[Term], fb: bool) -> Vec<Term> {
    let fitness = if fb { &[][..] } else { fitness };
    if hybrid {
        with_prior(kappa, fitness)
    } else {
        fitness.to_vec()
    }
}

// ---------------------------------------------------------------------------------------------
// The default configuration

/// The one default configuration for every language pair, chosen on the dev sets
/// of en-is, ro-en and en-fr by a rule fixed beforehand:
/// 2D-normalised association with a diagonal prior, Moore's competitive linking with token
/// selection C, one feedback round, and Moore C again on the feedback scores
/// (the word-level pipeline). `train` and `align` (CLI and Python) use it when no link-selection
/// option is given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DefaultPipeline {
    pub metric: Metric,
    /// κ of the diagonal prior, on both passes.
    pub diag_prior: f32,
    /// First pass: Moore C down to `first_hi`, then to `theta`.
    pub first_hi: f32,
    pub theta: f32,
    pub feedback: FeedbackScore,
    /// Second pass: 2D-normalised (`true`) or raw feedback scores, Moore C down to `hi`, then
    /// to `fb_theta`.
    pub fb_normalize: bool,
    pub hi: f32,
    pub fb_theta: f32,
}

/// The default: W(Dice, κ 2, T_en-is) ("Final
/// matrix"): Dice, κ 2, first pass c:0.3 down to θ 0.15, LPd 0.9, 2D-normalised second pass
/// c:0.8 down to θ 0.3.
pub const DEFAULT_PIPELINE: DefaultPipeline = DefaultPipeline {
    metric: Metric::Dice,
    diag_prior: 2.0,
    first_hi: 0.3,
    theta: 0.15,
    feedback: FeedbackScore::Lpd(0.9),
    fb_normalize: true,
    hi: 0.8,
    fb_theta: 0.3,
};

impl DefaultPipeline {
    /// The solver options of the pipeline (`theta`, `fb_theta`, the metric and the feedback
    /// score are separate, as on the command line).
    pub fn solver_opts(&self) -> SolverOpts {
        SolverOpts {
            solver: SolverName::Moore,
            token_select: Some(TokenSelect::C { hi: self.hi }),
            first_token_select: Some(TokenSelect::C { hi: self.first_hi }),
            fb_normalize: Some(self.fb_normalize),
            diag_prior: Some(self.diag_prior),
            ..SolverOpts::new()
        }
    }

    /// The same configuration as command-line options.
    pub fn args(&self) -> Vec<String> {
        let score = match self.feedback {
            FeedbackScore::Lp => "lp".to_string(),
            FeedbackScore::Lpd(d) => format!("lpd:{d}"),
        };
        [
            "--metric",
            &self.metric.name(),
            "--diag-prior",
            &self.diag_prior.to_string(),
            "--solver",
            "moore",
            "--first-token-select",
            &format!("c:{}", self.first_hi),
            "--theta",
            &self.theta.to_string(),
            "--feedback",
            &score,
            if self.fb_normalize {
                "--fb-2d"
            } else {
                "--fb-raw"
            },
            "--token-select",
            &format!("c:{}", self.hi),
            "--fb-theta",
            &self.fb_theta.to_string(),
        ]
        .iter()
        .map(|x| x.to_string())
        .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Options of the feedback round

/// Span units resolved against the feedback pass.
#[derive(Clone, Debug)]
pub struct SpanOptions {
    /// The merges `PREFIX.src.merges` and `PREFIX.tgt.merges` (`spans learn`).
    pub merges: String,
    /// Unit links over the feedback corpus (unit positions, or word positions with
    /// `from_words`).
    pub links: PathBuf,
    pub from_words: bool,
    /// The merges are over stems.
    pub stem: Option<StemRule>,
    /// The settings to resolve, in output order.
    pub set: Vec<SpanSetting>,
    /// Largest conflict component the exact solver takes.
    pub exact_max: usize,
    /// Return the surviving links at unit level too.
    pub want_units: bool,
}

impl SpanOptions {
    /// Check the settings and the stem rule.
    pub fn check(&self) -> Result<(), String> {
        if self.set.iter().any(|&(_, g, th, nu)| {
            !(g.is_finite() && g > 0.0 && th.is_finite() && nu.is_finite() && nu >= 0.0)
        }) {
            return Err(
                "--span-weight must be > 0, --span-theta finite and --span-null >= 0".into(),
            );
        }
        check_span_stem(self.stem)
    }
}

/// What the learned and combined fitness of a run uses, besides its first pass: the CLI's
/// `--fitness`, `--loglinear`, `--classes`, `--vote-links`, `--stem*`, `--feedback-links`,
/// `--feedback-corpus`, `--signal-links` and `--spans*` options.
#[derive(Clone, Default)]
pub struct RoundOptions {
    /// Keep the scores of source rows with at least this many entries in hash tables (0: off).
    pub hash_rows: usize,
    /// The diagonal prior κ of every word-level pass ([`SolverOpts::diag_prior`]).
    pub diag_prior: Option<f32>,
    pub profile: bool,
    /// Set every association score below this to 0.
    pub llr_cutoff: Option<f32>,
    /// Rare-pair, rare-word and partner-cap pruning of the association scores (E3).
    pub prune: Prune,
    /// The first-pass output whose links are counted (default: the solver's default).
    pub fb_from: Option<Selection>,
    pub fitness: Vec<Term>,
    pub loglinear: Option<LogLinear>,
    /// `PREFIX.src.cls` and `PREFIX.tgt.cls`.
    pub classes: Vec<PathBuf>,
    /// Pharaoh files over the aligned text, for `agree:W`.
    pub vote_links: Vec<PathBuf>,
    pub stem: Option<StemRule>,
    pub stem_k: Option<f64>,
    pub stem_safe: Option<f64>,
    pub stem_safe_links: Option<PathBuf>,
    /// Count the links of this Pharaoh file over `feedback_corpus` instead of running a first
    /// pass.
    pub feedback_links: Option<PathBuf>,
    pub feedback_corpus: Vec<PathBuf>,
    /// Links over the feedback corpus from which the learned signals are estimated.
    pub signal_links: Option<PathBuf>,
    pub spans: Option<SpanOptions>,
}

/// One result of the feedback round: the second pass at `cfg`, or (with spans) one span
/// setting's resolution of it.
pub struct RoundOut {
    pub score: FeedbackScore,
    pub cfg: AlignConfig,
    pub al: Alignments,
    pub span: Option<SpanOut>,
}

/// A span setting's result: the setting, its solver counters, the selected weight and number
/// of span links, and the surviving links at unit level (when asked for).
pub struct SpanOut {
    pub setting: SpanSetting,
    pub stats: MwisStats,
    pub weight: f64,
    pub spans: u64,
    pub units: FlatLinks,
}

/// Which learned signals the options need.
#[derive(Clone, Copy, Default)]
struct Wants {
    rd: bool,
    ctx: bool,
    cls: bool,
    mdl: bool,
    fert: bool,
    jump: bool,
    stem: bool,
}

// ---------------------------------------------------------------------------------------------
// The round

/// Raw lines of two line-aligned files, and their encoding with the model's vocabularies.
pub type Encoded = (Vec<Vec<u8>>, Vec<Vec<u8>>, EncodedText, EncodedText);

/// Read and encode two line-aligned files with the model's vocabularies.
pub fn encode_files(model: &Model, src: &Path, tgt: &Path) -> Result<Encoded, String> {
    let read = |p: &Path| swa_common::corpus::read_lines(p).map_err(|e| e.to_string());
    let (s, t) = (read(src)?, read(tgt)?);
    if s.len() != t.len() {
        return Err(format!(
            "source has {} lines but target has {}",
            s.len(),
            t.len()
        ));
    }
    let (es, et) = (
        EncodedText::new(&s, &model.src_vocab),
        EncodedText::new(&t, &model.tgt_vocab),
    );
    let longest = es.max_len().max(et.max_len());
    if longest > u16::MAX as usize {
        return Err(format!(
            "a sentence has {longest} tokens; at most {} are supported",
            u16::MAX
        ));
    }
    Ok((s, t, es, et))
}

/// Receives each result of a word-level pass.
pub type WordSink<'a> =
    dyn FnMut(&AlignConfig, Alignments, &mut dyn Report) -> Result<(), String> + 'a;

/// Receives each result of the feedback round.
pub type RoundSink<'a> = dyn FnMut(RoundOut, &mut dyn Report) -> Result<(), String> + 'a;

/// The signals a run learns once (votes, classes), and the options; the state of a run of
/// `coalign align` (or of the bindings' `align_many`) from its first pass to its output.
pub struct Round {
    pub opts: RoundOptions,
    wants: Wants,
    learned: Learned,
    classes: Option<(Vec<u32>, Vec<u32>)>,
    wc: Option<WordChars>,
}

impl Round {
    fn ll_uses(opts: &RoundOptions, f: Feature) -> bool {
        opts.loglinear
            .as_ref()
            .is_some_and(|ll| ll.weights.iter().any(|w| w.0 == f))
    }

    /// Check the options and read what is needed before the first pass: the vote links over the
    /// aligned text `(es, et)` and the word classes. `fb`: a feedback round follows;
    /// `unit_first`: the first pass is at unit level.
    pub fn new(
        opts: RoundOptions,
        model: &Model,
        (es, et): (&EncodedText, &EncodedText),
        fb: bool,
        unit_first: bool,
        rep: &mut dyn Report,
    ) -> Result<Round, String> {
        let n = es.len();
        let lens = |p: usize| (es.sentence(p).len(), et.sentence(p).len());
        let pair = |p: usize| (es.sentence(p), et.sentence(p));
        let ll_uses = |f: Feature| Round::ll_uses(&opts, f);
        if opts.loglinear.is_some() && !fb {
            return Err("--loglinear combines the features of a --feedback pass".into());
        }
        let wants = Wants {
            rd: opts.fitness.iter().any(|t| t.needs_reldist()),
            ctx: opts.fitness.iter().any(|t| t.needs_ctx()) || ll_uses(Feature::Ctx),
            cls: opts.fitness.iter().any(|t| t.needs_classes()) || ll_uses(Feature::Cls),
            mdl: opts.fitness.iter().any(|t| t.needs_mdl())
                || ll_uses(Feature::Mdl)
                || ll_uses(Feature::MdlR),
            fert: ll_uses(Feature::Fert),
            jump: ll_uses(Feature::Jump),
            stem: ll_uses(Feature::Stem),
        };
        if wants.stem != opts.stem.is_some() {
            return Err("--stem and the --loglinear stem feature go together".into());
        }
        if opts.fitness.iter().any(|t| t.needs_links()) && !fb {
            return Err(
                "--fitness reldist:L, ctx:W, cls:W and mdl:W need first-pass links (--feedback)"
                    .into(),
            );
        }
        if (wants.cls || wants.jump) && opts.classes.is_empty() {
            return Err("--fitness cls:W (or --loglinear cls, jump) needs --classes".into());
        }
        let want_votes = opts.fitness.iter().any(|t| t.needs_votes());
        if want_votes != !opts.vote_links.is_empty() {
            return Err("--fitness agree:W and --vote-links go together".into());
        }
        let mut learned = Learned::default();
        if want_votes {
            let mut envs: Vec<Vec<Vec<(u32, u32)>>> = Vec::new();
            for path in &opts.vote_links {
                let lines = swa_common::corpus::read_lines(path).map_err(|e| e.to_string())?;
                if lines.len() != n {
                    return Err(format!(
                        "{} has {} lines but the input has {n}",
                        path.display(),
                        lines.len()
                    ));
                }
                let mut env = Vec::with_capacity(n);
                for (p, line) in lines.iter().enumerate() {
                    let (l, m) = lens(p);
                    let at = |e: String| format!("{} line {}: {e}", path.display(), p + 1);
                    let text = std::str::from_utf8(line).map_err(|_| at("not UTF-8".into()))?;
                    let ls = parse_pharaoh(text).map_err(|e| at(e.to_string()))?;
                    check_links(l, m, &ls).map_err(|e| at(e.to_string()))?;
                    env.push(ls.iter().map(|&(i, j)| (i, j)).collect());
                }
                envs.push(env);
            }
            learned.votes = Some(Votes::new(n, pair, envs.len(), |e, p| envs[e][p].clone()));
            rep.lap("votes_read");
        }
        let classes = match &opts.classes[..] {
            [a, b] if wants.cls || wants.jump => {
                let (cs, ct) = (
                    read_classes(a, &model.src_vocab)?,
                    read_classes(b, &model.tgt_vocab)?,
                );
                check_class_dims(&cs, &ct)?;
                Some((cs, ct))
            }
            _ => None,
        };
        if !fb && unit_first {
            if let Some(t) = opts.fitness.iter().find(|t| !t.matrix_only()) {
                return Err(format!(
                    "--fitness {t} applies to a word-level pass: drop -g or add --feedback (a \
                     unit-level or hybrid pass takes the matrix-only terms recip, hub, \
                     sinkhorn and diag)"
                ));
            }
        }
        let wc = opts
            .fitness
            .iter()
            .any(|t| t.needs_words())
            .then(|| WordChars::new(&model.src_vocab, &model.tgt_vocab));
        Ok(Round {
            opts,
            wants,
            learned,
            classes,
            wc,
        })
    }

    /// The word-level first pass over `(es, et)` (with the fitness terms when there is no
    /// feedback round) at each of `cfgs`, handing each result to `f`.
    #[allow(clippy::too_many_arguments)]
    pub fn word_pass(
        &self,
        model: &mut Model,
        (es, et): (&EncodedText, &EncodedText),
        metric: Metric,
        cfgs: &[AlignConfig],
        fb: bool,
        oracle: Option<&Arc<OracleGold>>,
        rep: &mut dyn Report,
        f: &mut WordSink<'_>,
    ) -> Result<(), String> {
        let n = es.len();
        let pair = |p: usize| (es.sentence(p), et.sentence(p));
        model.lexicon.materialize(metric);
        if let Some(kept) = cut(&mut model.lexicon, self.opts.llr_cutoff, &self.opts.prune) {
            rep.info("pruned_pairs_kept", &format!("{kept:.6}"));
        }
        rep.lap("score");
        let s = Src::new(&model.lexicon, self.opts.hash_rows, rep, "");
        let terms = if fb {
            with_prior(self.opts.diag_prior, &[])
        } else {
            with_prior(self.opts.diag_prior, &self.opts.fitness)
        };
        let s = FitnessSource::new(&s, terms, Some(&s), &self.learned, self.wc.as_ref())?;
        for cfg in cfgs {
            let al = run_word(&s, n, pair, cfg, oracle, self.opts.profile, rep);
            f(cfg, al, rep)?;
        }
        Ok(())
    }

    /// The feedback round. `first` is the first pass over `(es, et)` (not needed, and not
    /// used, with `feedback_links`, which counts the links of a file over another corpus);
    /// `unit_first`: that pass was at unit level. Every `scores` × `cfgs` second pass (and,
    /// with spans, every span setting of each) is handed to `emit`.
    #[allow(clippy::too_many_arguments)]
    pub fn feedback(
        &mut self,
        model: &mut Model,
        (es, et): (&EncodedText, &EncodedText),
        first: Option<Alignments>,
        unit_first: bool,
        metric: Metric,
        scores: &[FeedbackScore],
        cfgs: &[AlignConfig],
        oracle: Option<&Arc<OracleGold>>,
        rep: &mut dyn Report,
        emit: &mut RoundSink<'_>,
    ) -> Result<(), String> {
        let n = es.len();
        let lens = |p: usize| (es.sentence(p).len(), et.sentence(p).len());
        let pair = |p: usize| (es.sentence(p), et.sentence(p));
        let opts = self.opts.clone();
        let wants = self.wants;
        let classes = self.classes.clone();
        let span_set: Vec<SpanSetting> = opts.spans.as_ref().map_or(Vec::new(), |s| s.set.clone());
        let mut first = first;
        let mut span_lex: Option<SpanLexicon> = None;
        let precounted = match &opts.feedback_links {
            Some(links) => {
                let (fc, cl, first) = feedback_from_file(
                    model,
                    links,
                    &opts.feedback_corpus,
                    model.meta.max_len as usize,
                    rep,
                )?;
                // The learned signals: from --signal-links, else from the first pass.
                let sig = match &opts.signal_links {
                    Some(p) => {
                        let a = cl.read(p)?;
                        rep.lap("signal_read");
                        Some(a)
                    }
                    None => None,
                };
                let sig = sig.as_ref().unwrap_or(&first);
                if wants.rd {
                    self.learned.reldist =
                        Some(RelDist::learn(sig, Selection::Joint, cl.n(), |p| {
                            cl.lens(p)
                        }));
                }
                if wants.ctx {
                    self.learned.ctx = Some(learn_ctx(
                        (model, es, et),
                        (sig, Selection::Joint),
                        cl.n(),
                        |p| cl.pair(p),
                        rep,
                    ));
                }
                if let Some((a, b)) = classes.clone() {
                    self.learned.classes = Some(learn_classes(
                        (a, b),
                        (sig, Selection::Joint),
                        cl.n(),
                        |p| cl.pair(p),
                        rep,
                    ));
                }
                if wants.mdl {
                    self.learned.mdl = Some(Mdl::learn(
                        sig,
                        Selection::Joint,
                        cl.n(),
                        |p| cl.pair(p),
                        model.src_vocab.len(),
                        model.tgt_vocab.len(),
                        n,
                        pair,
                    ));
                    rep.lap("mdl_learn");
                }
                if wants.fert {
                    self.learned.fert = Some(Fert::learn(
                        sig,
                        Selection::Joint,
                        cl.n(),
                        |p| cl.pair(p),
                        model.src_vocab.len(),
                        model.tgt_vocab.len(),
                    ));
                    rep.lap("fert_learn");
                }
                if let (true, Some((a, b))) = (wants.jump, classes.clone()) {
                    self.learned.jump =
                        Some(learn_jump((a, b), (sig, Selection::Joint), cl.n(), |p| {
                            cl.pair(p)
                        }));
                    rep.lap("jump_learn");
                }
                let stems = match opts.stem {
                    Some(rule) => {
                        let safe_links = match &opts.stem_safe_links {
                            Some(p) => Some(cl.read(p)?),
                            None => None,
                        };
                        let safe = opts
                            .stem_safe
                            .map(|tau| (tau, safe_links.as_ref().unwrap_or(sig)));
                        Some(learn_stems(
                            model,
                            rule,
                            safe,
                            cl.n(),
                            |p| cl.pair(p),
                            &first,
                            Selection::Joint,
                            rep,
                        )?)
                    }
                    None => None,
                };
                if let Some(sp) = &opts.spans {
                    let (ms, mt) = read_merges(&sp.merges)?;
                    let keys = |v: &swa_common::corpus::Vocab| -> Vec<Vec<u8>> {
                        (0..v.len() as u32)
                            .map(|w| match sp.stem {
                                Some(rule) => crate::stems::stem_key(v.word(w), rule),
                                None => v.word(w).to_vec(),
                            })
                            .collect()
                    };
                    let (ks, kt) = (keys(&model.src_vocab), keys(&model.tgt_vocab));
                    let su = SideUnits::new(ms, ks.len(), |w| &ks[w as usize]);
                    let tu = SideUnits::new(mt, kt.len(), |w| &kt[w as usize]);
                    span_lex = Some(span_lexicon(su, tu, &cl, &sp.links, sp.from_words)?);
                    rep.lap("span_count");
                    let sl = span_lex.as_ref().expect("just built");
                    info(rep, "span_unit_pairs", sl.counts.n_pairs());
                }
                Some((fc, stems))
            }
            None => None,
        };
        let precounted_path = precounted.is_some();
        let (fc, stems) = match precounted {
            Some(x) => x,
            None => {
                let first = first
                    .take()
                    .ok_or("the feedback round needs a first pass")?;
                if wants.rd || wants.ctx || wants.cls || wants.mdl || wants.fert || wants.jump {
                    let sel = opts.fb_from.unwrap_or(first.default_selection());
                    first.check(sel)?;
                    if wants.mdl {
                        self.learned.mdl = Some(Mdl::learn(
                            &first,
                            sel,
                            n,
                            pair,
                            model.src_vocab.len(),
                            model.tgt_vocab.len(),
                            n,
                            pair,
                        ));
                        rep.lap("mdl_learn");
                    }
                    if let Some((a, b)) = classes.clone() {
                        self.learned.classes =
                            Some(learn_classes((a, b), (&first, sel), n, pair, rep));
                    }
                    if wants.rd {
                        self.learned.reldist = Some(RelDist::learn(&first, sel, n, lens));
                    }
                    if wants.ctx {
                        self.learned.ctx =
                            Some(learn_ctx((model, es, et), (&first, sel), n, pair, rep));
                    }
                    if wants.fert {
                        self.learned.fert = Some(Fert::learn(
                            &first,
                            sel,
                            n,
                            pair,
                            model.src_vocab.len(),
                            model.tgt_vocab.len(),
                        ));
                    }
                    if let (true, Some((a, b))) = (wants.jump, classes.clone()) {
                        self.learned.jump = Some(learn_jump((a, b), (&first, sel), n, pair));
                    }
                }
                let stems = match opts.stem {
                    Some(rule) => {
                        let sel = opts.fb_from.unwrap_or(first.default_selection());
                        let safe = opts.stem_safe.map(|tau| (tau, &first));
                        Some(learn_stems(model, rule, safe, n, pair, &first, sel, rep)?)
                    }
                    None => None,
                };
                let fc = feedback_counts(
                    &first,
                    opts.fb_from,
                    n,
                    pair,
                    |_| 1,
                    model.src_vocab.len(),
                    model.tgt_vocab.len(),
                    rep,
                )?;
                (fc, stems)
            }
        };

        // Association beside LPd: the word lexicon under the metric.
        let need_assoc =
            opts.fitness.iter().any(|t| t.needs_assoc()) || Round::ll_uses(&opts, Feature::Assoc);
        if need_assoc && (precounted_path || unit_first) {
            model.lexicon.try_materialize(metric)?;
            if let Some(kept) = cut(&mut model.lexicon, opts.llr_cutoff, &opts.prune) {
                rep.info("pruned_pairs_kept", &format!("{kept:.6}"));
            }
            rep.lap("assoc_score");
        }
        let assoc = need_assoc.then(|| Src::new(&model.lexicon, opts.hash_rows, rep, ""));
        for &score in scores {
            let lex2 = fc.lexicon(score)?;
            rep.lap("feedback_score");
            let s2 = Src::new(&lex2, opts.hash_rows, rep, "feedback_");
            let slex = stems
                .as_ref()
                .map(|st| st.counts.lexicon(score))
                .transpose()?;
            let ssrc = slex
                .as_ref()
                .map(|l| Src::new(l, opts.hash_rows, rep, "stem_"));
            let sw = match (&stems, &ssrc) {
                (Some(st), Some(x)) => Some(StemSource {
                    inner: x,
                    src: &st.src,
                    tgt: &st.tgt,
                }),
                _ => None,
            };
            let s2 = FitnessSource::new(
                &s2,
                with_prior(opts.diag_prior, &opts.fitness),
                assoc.as_ref().map(|a| a as &dyn ScoreSource),
                &self.learned,
                self.wc.as_ref(),
            )?;
            let s2 = match &sw {
                Some(x) => s2.with_stem(StemFeature {
                    source: x,
                    backoff: opts.stem_k.map(|k| StemBackoff {
                        k,
                        src_freq: (0..model.src_vocab.len() as u32)
                            .map(|w| model.src_vocab.freq(w))
                            .collect(),
                        tgt_freq: (0..model.tgt_vocab.len() as u32)
                            .map(|w| model.tgt_vocab.freq(w))
                            .collect(),
                    }),
                }),
                None => s2,
            };
            let s2 = match &opts.loglinear {
                Some(ll) => s2.with_loglinear(ll.clone())?,
                None => s2,
            };
            // Span resolution: the fitness matrices of the sentences with span candidates,
            // kept when several outputs reuse them (gold-sized runs).
            let theta_min = span_set.iter().map(|x| x.2).fold(f64::INFINITY, f64::min);
            let mats = match &span_lex {
                Some(sl) if n <= SPAN_CACHE_PAIRS && cfgs.len() * span_set.len() > 1 => {
                    let m = span_mats(&s2, sl, n, pair, score, theta_min);
                    rep.lap("span_matrices");
                    Some(m)
                }
                _ => None,
            };
            for c2 in cfgs {
                let al = run_word(&s2, n, pair, c2, oracle, opts.profile, rep);
                match (&span_lex, &opts.spans) {
                    (Some(sl), Some(sp)) => {
                        if al.directions != crate::solve::Directions::Joint {
                            return Err("--spans needs a joint second-pass solver (moore \
                                        or greedy)"
                                .into());
                        }
                        let res = resolve_spans(
                            &al,
                            &s2,
                            mats.as_deref(),
                            sl,
                            n,
                            pair,
                            score,
                            &span_set,
                            sp.exact_max,
                            sp.want_units,
                        );
                        rep.lap("span_resolve");
                        for (&setting, (al2, stats, weight, spans, units)) in
                            span_set.iter().zip(res)
                        {
                            emit(
                                RoundOut {
                                    score,
                                    cfg: *c2,
                                    al: al2,
                                    span: Some(SpanOut {
                                        setting,
                                        stats,
                                        weight,
                                        spans,
                                        units,
                                    }),
                                },
                                rep,
                            )?;
                        }
                    }
                    _ => emit(
                        RoundOut {
                            score,
                            cfg: *c2,
                            al,
                            span: None,
                        },
                        rep,
                    )?,
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Matrix sources, word-level solving, feedback counts and the learned signals

/// A lexicon as matrix source: plain, or with per-row hash tables for long rows.
pub enum Src<'a> {
    Plain(&'a Lexicon),
    Hybrid(HybridLexicon<'a>),
}

impl ScoreSource for Src<'_> {
    fn fill(
        &self,
        src: &[u32],
        tgt: &[u32],
        out: &mut [f32],
        scratch: &mut crate::matrix::FillScratch,
    ) {
        match self {
            Src::Plain(l) => l.fill(src, tgt, out, scratch),
            Src::Hybrid(h) => h.fill(src, tgt, out, scratch),
        }
    }
}

impl<'a> Src<'a> {
    pub fn new(lex: &'a Lexicon, hash_rows: usize, rep: &mut dyn Report, what: &str) -> Src<'a> {
        if hash_rows == 0 {
            return Src::Plain(lex);
        }
        let hy = HybridLexicon::new(lex, hash_rows);
        info(rep, &format!("{what}hash_entries"), hy.hashed_entries());
        info(
            rep,
            &format!("{what}hash_mib"),
            format!("{:.1}", hy.hash_bytes() as f64 / 1048576.0),
        );
        rep.lap(&format!("{what}hash"));
        Src::Hybrid(hy)
    }
}

/// Run `align_many` on a matrix source, with timing and the optional profile report.
pub fn run_align<'a, F>(
    src: &impl ScoreSource,
    n: usize,
    pair: F,
    cfg: &AlignConfig,
    profile: bool,
    rep: &mut dyn Report,
) -> Alignments
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    let t0 = Instant::now();
    let (al, prof) = align_many(n, pair, src, cfg, profile);
    let wall = t0.elapsed().as_secs_f64();
    rep.lap("align");
    if let Some(p) = prof {
        rep.profile(&p, wall);
    }
    al
}

/// Run a word-level solver. Moore's oracle carries gold links, so it bypasses `align_many`.
pub fn run_word<'a, F>(
    src: &impl ScoreSource,
    n: usize,
    pair: F,
    cfg: &AlignConfig,
    oracle: Option<&Arc<OracleGold>>,
    profile: bool,
    rep: &mut dyn Report,
) -> Alignments
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    match (cfg.solver, oracle) {
        (SolverConfig::Moore(m), Some(g)) if m.select == TokenSelect::Oracle => {
            let solver = Moore::with_oracle(m, Arc::clone(g));
            let (al, _) = align_with(n, pair, src, cfg.normalize_2d(), &solver, false);
            rep.lap("align");
            al
        }
        _ => run_align(src, n, pair, cfg, profile, rep),
    }
}

/// [`run_word`] with the diagonal prior `kappa` ([`SolverOpts::diag_prior`]) on the scores,
/// when given (without it, exactly `run_word`).
#[allow(clippy::too_many_arguments)]
pub fn run_word_prior<'a, F>(
    src: &impl ScoreSource,
    kappa: Option<f32>,
    n: usize,
    pair: F,
    cfg: &AlignConfig,
    oracle: Option<&Arc<OracleGold>>,
    profile: bool,
    rep: &mut dyn Report,
) -> Result<Alignments, String>
where
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    Ok(match kappa {
        Some(k) => {
            let none = Learned::default();
            let f = FitnessSource::new(src, vec![Term::Diag(k)], None, &none, None)?;
            run_word(&f, n, pair, cfg, oracle, profile, rep)
        }
        None => run_word(src, n, pair, cfg, oracle, profile, rep),
    })
}

/// Link counts of a first-pass alignment for the feedback round.
#[allow(clippy::too_many_arguments)]
pub fn feedback_counts<'a, P, W>(
    first: &Alignments,
    from: Option<Selection>,
    n: usize,
    pair: P,
    weight: W,
    n_src: usize,
    n_tgt: usize,
    rep: &mut dyn Report,
) -> Result<FeedbackCounts, String>
where
    P: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
    W: Fn(usize) -> u32 + Sync,
{
    let sel = from.unwrap_or(first.default_selection());
    first.check(sel)?;
    let fc = FeedbackCounts::count(n, pair, weight, first, sel, n_src, n_tgt)?;
    rep.lap("feedback_count");
    info(rep, "feedback_linked_pairs", fc.n_pairs());
    info(rep, "feedback_links", fc.n_links());
    Ok(fc)
}

/// A training corpus with links read from Pharaoh files over it (`align --feedback-links`,
/// `--signal-links`). Pairs with an empty side or a side longer than `max_len` are skipped, as
/// in training; `keep[p]` is the corpus line of kept pair `p`.
pub struct CorpusLinks {
    pub es: EncodedText,
    pub et: EncodedText,
    pub keep: Vec<usize>,
}

impl CorpusLinks {
    pub fn new(model: &Model, corpus: &[PathBuf], max_len: usize) -> Result<CorpusLinks, String> {
        let [csrc, ctgt] = corpus else {
            return Err("--feedback-corpus takes SRC TGT".into());
        };
        let (_, _, es, et) = encode_files(model, csrc, ctgt)?;
        let keep = (0..es.len())
            .filter(|&k| {
                let (l, m) = (es.sentence(k).len(), et.sentence(k).len());
                l > 0 && m > 0 && l <= max_len && m <= max_len
            })
            .collect();
        Ok(CorpusLinks { es, et, keep })
    }

    pub fn n(&self) -> usize {
        self.keep.len()
    }

    pub fn pair(&self, p: usize) -> (&[u32], &[u32]) {
        (
            self.es.sentence(self.keep[p]),
            self.et.sentence(self.keep[p]),
        )
    }

    pub fn lens(&self, p: usize) -> (usize, usize) {
        let (a, b) = self.pair(p);
        (a.len(), b.len())
    }

    /// The links of a Pharaoh file with one line per corpus line, as a joint alignment of the
    /// kept pairs.
    pub fn read(&self, links: &Path) -> Result<Alignments, String> {
        let lines = swa_common::corpus::read_lines(links).map_err(|e| e.to_string())?;
        if lines.len() != self.es.len() {
            return Err(format!(
                "{} has {} lines but the corpus has {}",
                links.display(),
                lines.len(),
                self.es.len()
            ));
        }
        let mut joint = FlatLinks::default();
        for &k in &self.keep {
            let (l, m) = (self.es.sentence(k).len(), self.et.sentence(k).len());
            let text = std::str::from_utf8(&lines[k])
                .map_err(|_| format!("{} line {}: not UTF-8", links.display(), k + 1))?;
            let ls = parse_pharaoh(text)
                .map_err(|e| format!("{} line {}: {e}", links.display(), k + 1))?;
            check_links(l, m, &ls)
                .map_err(|e| format!("{} line {}: {e}", links.display(), k + 1))?;
            let mut v: Vec<(u16, u16)> = ls.iter().map(|&(i, j)| (i as u16, j as u16)).collect();
            v.sort_unstable();
            v.dedup();
            joint.push(&v);
        }
        let mut empty = FlatLinks::default();
        empty.pad_to(self.n());
        Ok(Alignments {
            directions: crate::solve::Directions::Joint,
            fwd: empty.clone(),
            inv: empty,
            joint,
        })
    }
}

/// First-pass links read from a Pharaoh file over a training corpus (`align
/// --feedback-links`). Returns the counts, the corpus, and the first-pass links.
pub fn feedback_from_file(
    model: &Model,
    links: &Path,
    corpus: &[PathBuf],
    max_len: usize,
    rep: &mut dyn Report,
) -> Result<(FeedbackCounts, CorpusLinks, Alignments), String> {
    let cl = CorpusLinks::new(model, corpus, max_len)?;
    let first = cl.read(links)?;
    rep.lap("feedback_read");
    let fc = feedback_counts(
        &first,
        Some(Selection::Joint),
        cl.n(),
        |p| cl.pair(p),
        |_| 1,
        model.src_vocab.len(),
        model.tgt_vocab.len(),
        rep,
    )?;
    Ok((fc, cl, first))
}

/// Context similarity ([`ContextSim`]) learned from `links` over the `nc` pairs of `cpair`,
/// for the word types of the aligned text `(es, et)`, with the similarities of its type pairs
/// precomputed.
pub fn learn_ctx<'a>(
    (model, es, et): (&Model, &EncodedText, &EncodedText),
    (links, sel): (&Alignments, Selection),
    nc: usize,
    cpair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
    rep: &mut dyn Report,
) -> ContextSim {
    let need = |vlen: usize, side: &EncodedText| {
        let mut v = vec![false; vlen];
        for p in 0..side.len() {
            for &w in side.sentence(p) {
                if let Some(x) = v.get_mut(w as usize) {
                    *x = true;
                }
            }
        }
        v
    };
    let (ns, nt) = (
        need(model.src_vocab.len(), es),
        need(model.tgt_vocab.len(), et),
    );
    let cc = model.lexicon.counts();
    let (is, it) = (idf(&cc.src_df, cc.n), idf(&cc.tgt_df, cc.n));
    let mut cs = ContextSim::learn(links, sel, nc, cpair, &ns, &nt, &is, &it);
    rep.lap("ctx_learn");
    cs.precompute(es.len(), |p| (es.sentence(p), et.sentence(p)));
    rep.lap("ctx_precompute");
    let (pairs, mean) = cs.cache_stats();
    info(rep, "ctx_pairs", pairs);
    info(rep, "ctx_mean_sim", format!("{mean:.4}"));
    cs
}

/// Class-pair link rates ([`ClassPairs`]) learned from `links` over the `nc` pairs of `cpair`.
pub fn learn_classes<'a>(
    (src_class, tgt_class): (Vec<u32>, Vec<u32>),
    (links, sel): (&Alignments, Selection),
    nc: usize,
    cpair: impl Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
    rep: &mut dyn Report,
) -> ClassPairs {
    let cp = ClassPairs::learn(src_class, tgt_class, nc, &cpair, |p| {
        let (s, t) = cpair(p);
        let mut ss = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        links.select(p, s.len(), t.len(), sel, &mut ss, &mut buf);
        buf
    });
    rep.lap("classes_learn");
    cp
}

/// Stem classes of both sides and the first-pass link counts over them (`--stem`).
pub struct Stems {
    pub src: StemSide,
    pub tgt: StemSide,
    pub counts: FeedbackCounts,
}

/// Build [`Stems`]: the classes of `rule` (split by the safety test at `safe` = (τ, links)),
/// and the feedback counts of the links `sel` of `first` over the `n` pairs of `pair` mapped
/// to classes.
#[allow(clippy::too_many_arguments)]
pub fn learn_stems<'a>(
    model: &Model,
    rule: StemRule,
    safe: Option<(f64, &Alignments)>,
    n: usize,
    pair: impl Fn(usize) -> (&'a [u32], &'a [u32]) + Sync + Copy,
    first: &Alignments,
    sel: Selection,
    rep: &mut dyn Report,
) -> Result<Stems, String> {
    let g = model.granularities.first();
    let (mut ss, mut st) = (
        StemSide::new(&model.src_vocab, rule, g.map(|g| &g.src))?,
        StemSide::new(&model.tgt_vocab, rule, g.map(|g| &g.tgt))?,
    );
    info(
        rep,
        "stem_classes",
        format!(
            "{} / {} (words {} / {})",
            ss.n_classes,
            st.n_classes,
            model.src_vocab.len(),
            model.tgt_vocab.len()
        ),
    );
    if let Some((tau, links)) = safe {
        let mut sc = crate::pipeline::SelectScratch::default();
        let mut buf = Vec::new();
        let (ps, pt) = link_partners(
            n,
            pair,
            |p| {
                let (s, t) = pair(p);
                links.select(p, s.len(), t.len(), Selection::Joint, &mut sc, &mut buf);
                buf.clone()
            },
            &ss,
            &st,
        );
        let (a, b) = (ss.split_unsafe(&ps, tau), st.split_unsafe(&pt, tau));
        for (side, x) in [("src", a), ("tgt", b)] {
            info(
                rep,
                &format!("stem_safe_{side}"),
                format!(
                    "multi {} tested {} split {} merged_share {:.4}",
                    x.multi,
                    x.tested,
                    x.split,
                    x.merged_share()
                ),
            );
        }
        rep.lap("stem_safe");
    }
    let (ts, tt) = (
        StemText::new(n, |p| pair(p).0, &ss),
        StemText::new(n, |p| pair(p).1, &st),
    );
    first.check(sel)?;
    let counts = FeedbackCounts::count(
        n,
        |p| (ts.sentence(p), tt.sentence(p)),
        |_| 1,
        first,
        sel,
        ss.n_classes,
        st.n_classes,
    )?;
    rep.lap("stem_count");
    info(rep, "stem_linked_pairs", counts.n_pairs());
    Ok(Stems {
        src: ss,
        tgt: st,
        counts,
    })
}

/// Class-conditioned jumps ([`Jump`]) learned from `links` over the `nc` pairs of `cpair`.
pub fn learn_jump<'a>(
    (src_class, tgt_class): (Vec<u32>, Vec<u32>),
    (links, sel): (&Alignments, Selection),
    nc: usize,
    cpair: impl Fn(usize) -> (&'a [u32], &'a [u32]) + Copy,
) -> Jump {
    let mut ss = crate::pipeline::SelectScratch::default();
    let mut buf = Vec::new();
    Jump::learn(src_class, tgt_class, nc, cpair, |p| {
        let (s, t) = cpair(p);
        links.select(p, s.len(), t.len(), sel, &mut ss, &mut buf);
        buf.clone()
    })
}

/// Apply --llr-cutoff to a scored lexicon.
/// `--llr-cutoff` and the E3 pruning; with pruning, the share of stored pairs that keep a
/// non-zero score.
pub fn cut(lex: &mut Lexicon, c: Option<f32>, prune: &Prune) -> Option<f64> {
    if let Some(c) = c {
        lex.cutoff(c);
    }
    (!prune.is_none()).then(|| lex.prune(prune) as f64 / lex.scores().len().max(1) as f64)
}

/// A span setting: solver, γ, θ, ν.
pub type SpanSetting = (Mwis, f64, f64, f64);

/// NULL candidates (weight `nu`) for the words that the span candidates `all[n_words..]` claim
/// and no word link `all[..n_words]` does: one per such word, claiming only that word (its
/// other side is empty, so it conflicts only with candidates claiming the word).
pub fn add_nulls(all: &mut Vec<Candidate>, n_words: usize, l: usize, m: usize, nu: f64) {
    let (mut ls, mut lt) = (vec![false; l], vec![false; m]);
    for c in &all[..n_words] {
        ls[c.s0 as usize] = true;
        lt[c.t0 as usize] = true;
    }
    let (mut ns, mut nt) = (vec![false; l], vec![false; m]);
    for c in &all[n_words..] {
        (c.s0..c.s1).for_each(|i| ns[i as usize] |= !ls[i as usize]);
        (c.t0..c.t1).for_each(|j| nt[j as usize] |= !lt[j as usize]);
    }
    let null = |s0: usize, s1: usize, t0: usize, t1: usize| Candidate {
        s0: s0 as u16,
        s1: s1 as u16,
        t0: t0 as u16,
        t1: t1 as u16,
        weight: nu,
        span: false,
    };
    for i in (0..l).filter(|&i| ns[i]) {
        all.push(null(i, i + 1, 0, 0));
    }
    for j in (0..m).filter(|&j| nt[j]) {
        all.push(null(0, 0, j, j + 1));
    }
}

/// Runs with at most this many pairs keep the span sentences' fitness matrices.
pub const SPAN_CACHE_PAIRS: usize = 200_000;

/// Scratch for segmenting one pair into units.
pub type UnitScratch = ((Vec<u32>, Vec<u32>), Vec<Unit>, Vec<Unit>);

/// The span lexicon: the corpus pairs of `cl` segmented into units, and the unit links of
/// `path` (unit positions, or word positions mapped to units with `from_words`) counted.
pub fn span_lexicon(
    su: SideUnits,
    tu: SideUnits,
    cl: &CorpusLinks,
    path: &Path,
    from_words: bool,
) -> Result<SpanLexicon, String> {
    use rayon::prelude::*;
    let lines = swa_common::corpus::read_lines(path).map_err(|e| e.to_string())?;
    if lines.len() != cl.es.len() {
        return Err(format!(
            "{} has {} lines but the corpus has {}",
            path.display(),
            lines.len(),
            cl.es.len()
        ));
    }
    type Row = ((Vec<u32>, Vec<u32>), Vec<(u16, u16)>);
    let rows: Vec<Result<Row, String>> = (0..cl.n())
        .into_par_iter()
        .map_init(
            || (Default::default(), Vec::new(), Vec::new()),
            |(buf, a, b): &mut UnitScratch, p| {
                let k = cl.keep[p];
                let (s, t) = cl.pair(p);
                su.units(s, buf, a);
                tu.units(t, buf, b);
                let at = |e: String| format!("{} line {}: {e}", path.display(), k + 1);
                let text = std::str::from_utf8(&lines[k]).map_err(|_| at("not UTF-8".into()))?;
                let raw = parse_pharaoh(text).map_err(|e| at(e.to_string()))?;
                let (l, m) = if from_words {
                    (s.len(), t.len())
                } else {
                    (a.len(), b.len())
                };
                check_links(l, m, &raw).map_err(|e| at(e.to_string()))?;
                let ls: Vec<(u16, u16)> = raw.iter().map(|&(i, j)| (i as u16, j as u16)).collect();
                let links = if from_words {
                    crate::spans::links_to_units(&ls, a, b)
                } else {
                    let mut v = ls;
                    v.sort_unstable();
                    v.dedup();
                    v
                };
                Ok((
                    (
                        a.iter().map(|u| u.id).collect(),
                        b.iter().map(|u| u.id).collect(),
                    ),
                    links,
                ))
            },
        )
        .collect();
    let mut units = Vec::with_capacity(rows.len());
    let mut links = Vec::with_capacity(rows.len());
    for r in rows {
        let (u, l) = r?;
        units.push(u);
        links.push(l);
    }
    SpanLexicon::count(su, tu, &units, &links)
}

pub type SpanScratch = (
    crate::matrix::FillScratch,
    (Vec<u32>, Vec<u32>),
    Vec<Unit>,
    Vec<Unit>,
    Vec<Candidate>,
);

/// Units of pair `p` and its span candidates at weight 1 (score > `theta`).
pub fn span_cands(
    sl: &SpanLexicon,
    (s, t): (&[u32], &[u32]),
    score: FeedbackScore,
    theta: f64,
    x: &mut SpanScratch,
) {
    let (_, buf, a, b, c) = x;
    sl.src.units(s, buf, a);
    sl.tgt.units(t, buf, b);
    sl.candidates(a, b, score, theta, 1.0, c);
}

/// The fitness matrices of the pairs with span candidates (`None` for the others).
pub fn span_mats<'a, S, F>(
    s2: &S,
    sl: &SpanLexicon,
    n: usize,
    pair: F,
    score: FeedbackScore,
    theta: f64,
) -> Vec<Option<Vec<f32>>>
where
    S: ScoreSource,
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    use rayon::prelude::*;
    (0..n)
        .into_par_iter()
        .map_init(SpanScratch::default, |x, p| {
            let (s, t) = pair(p);
            span_cands(sl, (s, t), score, theta, x);
            if x.4.is_empty() {
                return None;
            }
            let mut m = vec![0f32; s.len() * t.len()];
            s2.fill(s, t, &mut m, &mut x.0);
            Some(m)
        })
        .collect()
}

/// Per span setting `(solver, γ, θ)`: the word links of `al` and the span candidates resolved
/// as a maximum-weight independent set (word links weigh their fitness in `s2`), with the
/// solver counters, the selected weight and the number of selected span links.
#[allow(clippy::too_many_arguments)]
pub fn resolve_spans<'a, S, F>(
    al: &Alignments,
    s2: &S,
    mats: Option<&[Option<Vec<f32>>]>,
    sl: &SpanLexicon,
    n: usize,
    pair: F,
    score: FeedbackScore,
    set: &[SpanSetting],
    exact_max: usize,
    want_units: bool,
) -> Vec<(Alignments, MwisStats, f64, u64, FlatLinks)>
where
    S: ScoreSource,
    F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
{
    use rayon::prelude::*;
    type One = (Vec<(u16, u16)>, MwisStats, f64, u64, Vec<(u16, u16)>);
    let theta = set.iter().map(|x| x.2).fold(f64::INFINITY, f64::min);
    let per: Vec<Vec<One>> = (0..n)
        .into_par_iter()
        .map_init(
            || (SpanScratch::default(), Vec::new()),
            |(x, mat), p| {
                let (s, t) = pair(p);
                let wl = al.joint.get(p);
                span_cands(sl, (s, t), score, theta, x);
                if x.4.is_empty() {
                    let units = if want_units {
                        let all: Vec<Candidate> = wl
                            .iter()
                            .map(|&(i, j)| Candidate {
                                s0: i,
                                s1: i + 1,
                                t0: j,
                                t1: j + 1,
                                weight: 1.0,
                                span: false,
                            })
                            .collect();
                        let picked: Vec<usize> = (0..all.len()).collect();
                        crate::spans::surviving_units(&all, &picked, &x.2, &x.3)
                    } else {
                        Vec::new()
                    };
                    return set
                        .iter()
                        .map(|_| (wl.to_vec(), MwisStats::default(), 0.0, 0, units.clone()))
                        .collect();
                }
                let m = t.len();
                let mm: &[f32] = match mats {
                    Some(c) => c[p].as_deref().expect("matrix kept for a span sentence"),
                    None => {
                        mat.clear();
                        mat.resize(s.len() * m, 0.0);
                        s2.fill(s, t, mat, &mut x.0);
                        mat
                    }
                };
                set.iter()
                    .map(|&(solver, g, th, nu)| {
                        let mut all: Vec<Candidate> = wl
                            .iter()
                            .map(|&(i, j)| Candidate {
                                s0: i,
                                s1: i + 1,
                                t0: j,
                                t1: j + 1,
                                weight: (mm[i as usize * m + j as usize] as f64).max(1e-9),
                                span: false,
                            })
                            .collect();
                        let n_words = all.len();
                        all.extend(x.4.iter().filter(|c| c.weight > th).map(|c| Candidate {
                            weight: g * c.weight,
                            ..*c
                        }));
                        if nu > 0.0 && all.len() > n_words {
                            add_nulls(&mut all, n_words, s.len(), m, nu);
                        }
                        let mut st = MwisStats::default();
                        let r = crate::spans::resolve(&all, solver, exact_max, &mut st);
                        let units = if want_units {
                            crate::spans::surviving_units(&all, &r.picked, &x.2, &x.3)
                        } else {
                            Vec::new()
                        };
                        (r.links, st, r.weight, r.spans as u64, units)
                    })
                    .collect()
            },
        )
        .collect();
    (0..set.len())
        .map(|k| {
            let mut joint = FlatLinks::default();
            let mut units = FlatLinks::default();
            let mut st = MwisStats::default();
            let (mut w, mut spans) = (0.0, 0);
            for one in &per {
                joint.push(&one[k].0);
                units.push(&one[k].4);
                st.add(&one[k].1);
                w += one[k].2;
                spans += one[k].3;
            }
            let mut empty = FlatLinks::default();
            empty.pad_to(n);
            (
                Alignments {
                    directions: crate::solve::Directions::Joint,
                    fwd: empty.clone(),
                    inv: empty,
                    joint,
                },
                st,
                w,
                spans,
                units,
            )
        })
        .collect()
}

/// Classes of every id of `vocab` read from a `classes` file (`word<TAB>class`). The labels in
/// the file are compacted to `0..k` in increasing label order (the tables built from them are
/// indexed by class, so a sparse label like 1000 must not size them); words not in the file
/// (and NULL, UNK) get the one extra class `k`, after the largest. Classes are equal under the
/// compaction exactly when their labels were equal, and their order is kept.
pub fn read_classes(path: &Path, vocab: &swa_common::corpus::Vocab) -> Result<Vec<u32>, String> {
    let lines = swa_common::corpus::read_lines(path).map_err(|e| e.to_string())?;
    let mut class = vec![u32::MAX; vocab.len()];
    let mut labels = std::collections::BTreeSet::new();
    for (n, line) in lines.iter().enumerate() {
        let bad = || format!("{} line {}: expected WORD<TAB>CLASS", path.display(), n + 1);
        let tab = line.iter().rposition(|&b| b == b'\t').ok_or_else(bad)?;
        let c: u32 = std::str::from_utf8(&line[tab + 1..])
            .ok()
            .and_then(|x| x.trim().parse().ok())
            .ok_or_else(bad)?;
        if c >= 1_000_000 {
            return Err(format!(
                "{} line {}: class too large",
                path.display(),
                n + 1
            ));
        }
        let id = vocab.get(&line[..tab]);
        if id != swa_common::corpus::UNK {
            class[id as usize] = c;
            labels.insert(c);
        }
    }
    let rank: std::collections::HashMap<u32, u32> = labels
        .iter()
        .enumerate()
        .map(|(k, &c)| (c, k as u32))
        .collect();
    let unknown = labels.len() as u32;
    for c in class.iter_mut() {
        *c = rank.get(c).copied().unwrap_or(unknown);
    }
    Ok(class)
}

/// Refuse class tables too large to build: `ks · kt` cells per grid (the jump table has
/// `JUMP_BINS` times as many).
pub fn check_class_dims(src: &[u32], tgt: &[u32]) -> Result<(), String> {
    let k = |v: &[u32]| v.iter().copied().max().map_or(1, |x| x as u64 + 1);
    let (ks, kt) = (k(src), k(tgt));
    if ks * kt > MAX_CLASS_CELLS {
        return Err(format!(
            "--classes: {ks} source and {kt} target classes need a {ks} x {kt} table; at most \
             {MAX_CLASS_CELLS} cells are supported"
        ));
    }
    Ok(())
}

/// Largest `source classes x target classes` the class tables accept (4096 x 4096).
const MAX_CLASS_CELLS: u64 = 1 << 24;

/// Span units over stems take a character rule.
pub fn check_span_stem(stem: Option<StemRule>) -> Result<(), String> {
    match stem {
        Some(StemRule::Bpe) => Err("span stems take first:N or last:N".into()),
        _ => Ok(()),
    }
}

/// Every token of every line replaced by its stem (tokens joined by one space).
pub fn stem_lines(lines: &[Vec<u8>], rule: StemRule) -> Vec<Vec<u8>> {
    use rayon::prelude::*;
    lines
        .par_iter()
        .map(|l| {
            let mut out = Vec::with_capacity(l.len());
            for (k, t) in swa_common::corpus::tokens(l).enumerate() {
                if k > 0 {
                    out.push(b' ');
                }
                out.extend_from_slice(&crate::stems::stem_key(t, rule));
            }
            out
        })
        .collect()
}

/// The merges of both sides of a `spans learn` prefix.
pub fn read_merges(prefix: &str) -> Result<(Merges, Merges), String> {
    let one = |side: &str| -> Result<Merges, String> {
        let path = format!("{prefix}.{side}.merges");
        let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        Merges::parse(&bytes).map_err(|e| format!("{path}: {e}"))
    };
    Ok((one("src")?, one("tgt")?))
}

/// `spans learn`: learn word-level merges per side from `src` and `tgt` (optionally guided by
/// Pharaoh `links` over them), write `OUTPUT.src.merges` and `OUTPUT.tgt.merges`. Run it in a
/// thread pool of the size wanted.
#[allow(clippy::too_many_arguments)]
pub fn spans_learn(
    src: &Path,
    tgt: &Path,
    output: &str,
    (ns, nt): (usize, usize),
    opts: &LearnOptions,
    links: Option<&Path>,
    stem: Option<StemRule>,
    rep: &mut dyn Report,
) -> Result<(), String> {
    check_span_stem(stem)?;
    let read = |p: &Path| swa_common::corpus::read_lines(p).map_err(|e| e.to_string());
    let (ls, lt) = (read(src)?, read(tgt)?);
    if ls.len() != lt.len() {
        return Err(format!(
            "source has {} lines but target has {}",
            ls.len(),
            lt.len()
        ));
    }
    let (ls, lt) = match stem {
        Some(rule) => (stem_lines(&ls, rule), stem_lines(&lt, rule)),
        None => (ls, lt),
    };
    let links: Option<Vec<Vec<(u16, u16)>>> = match links {
        Some(path) => {
            let lines = swa_common::corpus::read_lines(path).map_err(|e| e.to_string())?;
            if lines.len() != ls.len() {
                return Err(format!(
                    "{} has {} lines but the text has {}",
                    path.display(),
                    lines.len(),
                    ls.len()
                ));
            }
            let mut v = Vec::with_capacity(lines.len());
            for (k, line) in lines.iter().enumerate() {
                let at = |e: String| format!("{} line {}: {e}", path.display(), k + 1);
                let text = std::str::from_utf8(line).map_err(|_| at("not UTF-8".into()))?;
                let l = parse_pharaoh(text).map_err(|e| at(e.to_string()))?;
                let (a, b) = (
                    swa_common::corpus::token_count(&ls[k]),
                    swa_common::corpus::token_count(&lt[k]),
                );
                check_links(a, b, &l).map_err(|e| at(e.to_string()))?;
                v.push(l.iter().map(|&(i, j)| (i as u16, j as u16)).collect());
            }
            Some(v)
        }
        None => None,
    };
    rep.lap("read");
    for (side, lines, n) in [("src", &ls, ns), ("tgt", &lt, nt)] {
        let swapped: Option<Vec<Vec<(u16, u16)>>> = match (&links, side) {
            (Some(l), "tgt") => Some(
                l.iter()
                    .map(|x| x.iter().map(|&(i, j)| (j, i)).collect())
                    .collect(),
            ),
            _ => None,
        };
        let lk = swapped.as_deref().or(links.as_deref());
        let o = LearnOptions {
            merges: n,
            batch: if opts.batch == 0 {
                n.div_ceil(10).max(1)
            } else {
                opts.batch
            },
            ..opts.clone()
        };
        let (m, stats) = crate::spans::learn(lines, lk, &o)?;
        let path = format!("{output}.{side}.merges");
        std::fs::write(&path, m.write(Some(&stats))).map_err(|e| format!("{path}: {e}"))?;
        info(rep, &format!("{side}_merges"), m.len());
        rep.lap(&format!("learn_{side}"));
    }
    Ok(())
}

/// `spans apply`: write `OUTPUT.src` and `OUTPUT.tgt`, the texts with the merges of `merges`
/// applied (units joined by `_`... as `merge_line` writes them). Run it in a thread pool of the
/// size wanted.
pub fn spans_apply(
    merges: &str,
    src: &Path,
    tgt: &Path,
    output: &str,
    stem: Option<StemRule>,
) -> Result<(), String> {
    use rayon::prelude::*;
    check_span_stem(stem)?;
    let (ms, mt) = read_merges(merges)?;
    for (m, input, side) in [(&ms, src, "src"), (&mt, tgt, "tgt")] {
        let lines = swa_common::corpus::read_lines(input).map_err(|e| e.to_string())?;
        let lines = match stem {
            Some(rule) => stem_lines(&lines, rule),
            None => lines,
        };
        let out: Vec<Result<Vec<u8>, String>> =
            lines.par_iter().map(|l| merge_line(m, l)).collect();
        let path = PathBuf::from(format!("{output}.{side}"));
        let f = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut w = std::io::BufWriter::new(f);
        for (k, l) in out.into_iter().enumerate() {
            let l = l.map_err(|e| format!("{} line {}: {e}", input.display(), k + 1))?;
            w.write_all(&l)
                .and_then(|_| w.write_all(b"\n"))
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        w.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn class_file(dir: &Path, name: &str, text: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn class_labels_are_compacted_in_order_with_the_unknown_class_last() {
        let vocab = swa_common::corpus::Vocab::from_words(
            vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()],
            vec![1; 4],
        )
        .unwrap();
        let d = tempfile::tempdir().unwrap();
        // labels 1000, 7, 1000 and none: ranks 1, 0, 1; `d`, NULL and UNK take class 2 (`zzz`,
        // not in the vocabulary, takes none)
        let f = class_file(d.path(), "c", "a\t1000\nb\t7\nc\t1000\nzzz\t5\n");
        let got = read_classes(&f, &vocab).unwrap();
        // ids: NULL, UNK, a, b, c, d
        assert_eq!(got, vec![2, 2, 1, 0, 1, 2]);
        // the same file with small labels gives the same classes
        let g = class_file(d.path(), "g", "a\t2\nb\t1\nc\t2\nzzz\t0\n");
        assert_eq!(read_classes(&g, &vocab).unwrap(), got);
        assert!(check_class_dims(&got, &got).is_ok());
        let wide: Vec<u32> = (0..5000).collect();
        assert!(check_class_dims(&wide, &wide).is_err());
    }

    fn moore_opts() -> SolverOpts {
        SolverOpts {
            solver: SolverName::Moore,
            token_select: Some(TokenSelect::C { hi: 0.5 }),
            max_states: Some(77),
            ..SolverOpts::new()
        }
    }

    #[test]
    fn first_token_select_replaces_method_a_in_the_first_pass_only() {
        let so = SolverOpts {
            first_token_select: Some(TokenSelect::C { hi: 0.3 }),
            ..moore_opts()
        };
        let SolverConfig::Moore(first) = so.first_pass_config_for(0.15).unwrap().solver else {
            panic!("moore");
        };
        assert_eq!(
            (first.select, first.theta),
            (TokenSelect::C { hi: 0.3 }, 0.15)
        );
        let SolverConfig::Moore(second) = so.fb_config_for(0.0, None).unwrap().solver else {
            panic!("moore");
        };
        assert_eq!(second.select, TokenSelect::C { hi: 0.5 });
        // without feedback the pass is the configured one
        let SolverConfig::Moore(m) = so.config_for(0.2).unwrap().solver else {
            panic!("moore");
        };
        assert_eq!(m.select, TokenSelect::C { hi: 0.5 });
    }

    #[test]
    fn the_prior_comes_before_the_other_fitness_terms() {
        assert_eq!(
            with_prior(None, &[Term::Recip(1.0)]),
            vec![Term::Recip(1.0)]
        );
        assert_eq!(
            with_prior(Some(2.0), &[Term::Recip(1.0)]),
            vec![Term::Diag(2.0), Term::Recip(1.0)]
        );
    }

    /// Pre-release review B2: the terms of a unit-level first pass, as training and inference
    /// both build them.
    #[test]
    fn unit_pass_terms_put_the_prior_on_hybrid_passes_only() {
        let fit = [Term::Recip(1.0), Term::Hub(0.5)];
        let (k, d) = (Some(2.0), Term::Diag(2.0));
        // hybrid, first pass alone: prior, then the fitness terms in their order
        assert_eq!(
            unit_pass_terms(true, k, &fit, false),
            vec![d, Term::Recip(1.0), Term::Hub(0.5)]
        );
        // hybrid before feedback: the prior alone (fitness goes to the second pass)
        assert_eq!(unit_pass_terms(true, k, &fit, true), vec![d]);
        assert_eq!(unit_pass_terms(true, None, &fit, true), vec![]);
        assert_eq!(unit_pass_terms(true, None, &fit, false), fit.to_vec());
        // a projection: the fitness terms only, never the prior
        assert_eq!(unit_pass_terms(false, k, &fit, false), fit.to_vec());
        assert_eq!(unit_pass_terms(false, k, &fit, true), vec![]);
    }

    #[test]
    fn the_default_pipeline_as_options() {
        let d = DEFAULT_PIPELINE;
        let so = d.solver_opts();
        assert_eq!(so.solver, SolverName::Moore);
        assert_eq!(so.diag_prior, Some(d.diag_prior));
        assert_eq!(so.fb_normalize, Some(d.fb_normalize));
        let a = d.args();
        let at = |k: &str| a[a.iter().position(|x| x == k).unwrap() + 1].clone();
        assert_eq!(at("--metric"), d.metric.name());
        assert_eq!(at("--first-token-select"), format!("c:{}", d.first_hi));
        assert_eq!(at("--token-select"), format!("c:{}", d.hi));
        assert_eq!(at("--fb-theta").parse::<f32>().unwrap(), d.fb_theta);
        assert_eq!(at("--theta").parse::<f32>().unwrap(), d.theta);
        assert!(a.contains(
            &if d.fb_normalize {
                "--fb-2d"
            } else {
                "--fb-raw"
            }
            .to_string()
        ));
    }

    #[test]
    fn moore_first_pass_is_method_a_and_the_second_pass_keeps_the_selection() {
        let so = moore_opts();
        let SolverConfig::Moore(first) = so.first_pass_config_for(0.2).unwrap().solver else {
            panic!("moore");
        };
        assert_eq!((first.select, first.max_states), (TokenSelect::A, 77));
        let c2 = so.fb_config_for(0.0, None).unwrap();
        let SolverConfig::Moore(second) = c2.solver else {
            panic!("moore");
        };
        assert_eq!(
            (second.select, second.theta),
            (TokenSelect::C { hi: 0.5 }, 0.0)
        );
        // An explicit selection replaces it; --fb-raw / --fb-2d replace the normalisation.
        let SolverConfig::Moore(m) = so.fb_config_for(0.1, Some(TokenSelect::B)).unwrap().solver
        else {
            panic!("moore");
        };
        assert_eq!(m.select, TokenSelect::B);
        let raw = SolverOpts {
            raw: true,
            fb_normalize: Some(true),
            ..so
        };
        assert!(!raw.config_for(0.2).unwrap().normalize);
        assert!(raw.fb_config_for(0.0, None).unwrap().normalize);
    }

    #[test]
    fn the_second_pass_solver_defaults_to_the_first() {
        let so = SolverOpts {
            solver: SolverName::Greedy,
            src_fertility: Some(1),
            ..SolverOpts::new()
        };
        let SolverConfig::Greedy(g) = so.fb_config_for(0.0, None).unwrap().solver else {
            panic!("greedy");
        };
        assert_eq!(g.src_cap, 1);
        let other = SolverOpts {
            fb_solver: Some(SolverName::MaxTheta),
            ..so
        };
        assert_eq!(
            other.fb_config_for(0.0, None).unwrap().solver.name(),
            "max-theta"
        );
    }

    #[test]
    fn ties_and_theta_are_checked() {
        let first = SolverOpts {
            ties: Ties::First,
            ..SolverOpts::new()
        };
        assert!(matches!(
            first.config_for(0.2).unwrap().solver,
            SolverConfig::MaxTheta {
                ties: Ties::First,
                ..
            }
        ));
        assert!(SolverOpts::new().config_for(-0.1).is_err());
        assert!(SolverOpts::new().config_for(f32::NAN).is_err());
        let bad = SolverOpts {
            alpha: Some(0.0),
            solver: SolverName::Greedy,
            ..SolverOpts::new()
        };
        assert!(bad.config_for(0.1).is_err());
    }
}
