//! PyO3 layer over coalign. Exposed to Python as `coalign._core`.
//!
//! Thin on purpose, as gizapp's: the documented API lives in the Python package
//! (`coalign.Model`, `coalign.train`, ...), which normalises its inputs and calls
//! the classes and functions here. Every long computation runs without the GIL on a helper
//! thread while the calling thread polls for Ctrl-C (`run_interruptible`). The cancel request is
//! process-wide: it stops every coalign call running at that moment (`swa_common::cancel`).
//!
//! Everything numerical is `coalign::pipeline` and friends; nothing is re-implemented here.

use std::fs::File;
use std::io::BufWriter;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use coalign::aggregate::{align_hybrid_many, HybridSpec};
use coalign::candidates::CandidateStrategy;
use coalign::cooc::CountMode;
use coalign::driver::{
    self, feedback_counts, run_word_prior, Round, RoundOptions, Silent, SolverName, SolverOpts,
    SpanOptions, DEFAULT_PIPELINE,
};
use coalign::feedback::FeedbackScore;
use coalign::fitness::{FitnessSource, Learned, LogLinear, Term};
use coalign::input::{EncodedText, InputError, TrainingCorpus};
use coalign::lexicon::Lexicon;
use coalign::matrix::{FillScratch, HybridLexicon, ScoreSource, DEFAULT_HASH_ROWS};
use coalign::metric::Metric;
use coalign::model_io::{Model, ModelError};
use coalign::pipeline::{
    relabel_alignments, write_pharaoh, AlignConfig, Alignments, FlatLinks, SelectScratch,
    Selection, SolverConfig,
};
use coalign::project::Projection;
use coalign::segment::{Boundary, BpeOptions, UnitSpec};
use coalign::solve::greedy::{Weights, WordCapRule};
use coalign::solve::moore::TokenSelect;
use coalign::solve::{Directions, Ties};
use coalign::spans::{LearnOptions, Mwis};
use coalign::stems::StemRule;
use coalign::subword::{
    align_units_many, count_over_max_units, default_max_units, unit_lexicon, CorpusUnits,
    TextUnits, UnitAlignConfig, UnitFilter, UnitPairs, UnitText,
};
use coalign::units::Granularity;
use pyo3::exceptions::{
    PyFileNotFoundError, PyIndexError, PyKeyboardInterrupt, PyOSError, PyRuntimeError, PyTypeError,
    PyValueError,
};
use pyo3::prelude::*;
use pyo3::pymodule;
use pyo3::types::PyDict;
use rayon::prelude::*;
use swa_common::cancel;
use swa_common::corpus::{Corpus, CorpusError, ReadOptions, Vocab};
use swa_common::symmetrize::{check_links, format_pharaoh, symmetrize_with, Method, SymScratch};

type Links = Vec<(u32, u32)>;

/// Alignment runs of at least this many pairs use the hybrid lexicon (per-row hash tables, same
/// output, faster lookups). Measured on en-fr large, 2,000 pairs: building the tables takes 0.14 s
/// at 1 thread (0.015 s at 32) and saves 0.04 s (0.008 s), so they pay for themselves from about
/// 8,000 pairs (4,000), and smaller runs would only get slower.
const HYBRID_MIN_PAIRS: usize = 10_000;

// ---------------------------------------------------------------------------------------------
// Errors

fn io_err(e: &std::io::Error, what: String) -> PyErr {
    if e.kind() == std::io::ErrorKind::NotFound {
        PyFileNotFoundError::new_err(what)
    } else {
        PyOSError::new_err(what)
    }
}

fn corpus_err(e: CorpusError) -> PyErr {
    match &e {
        CorpusError::Io { source, .. } => io_err(source, e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn input_err(e: InputError) -> PyErr {
    match e {
        InputError::Corpus(c) => corpus_err(c),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn model_err(e: ModelError, path: &Path) -> PyErr {
    match &e {
        ModelError::Io(source) => io_err(source, format!("{}: {source}", path.display())),
        ModelError::Format(s) => PyValueError::new_err(format!("{}: {s}", path.display())),
    }
}

// ---------------------------------------------------------------------------------------------
// Interruptible execution (as gizapp-py)

/// Run `f` on a helper thread with the GIL released. The calling thread wakes every 50 ms to
/// check for pending signals; on Ctrl-C (or when `slot` receives an error from a callback) it
/// asks the computation to cancel and returns that error once the helper has unwound.
fn run_interruptible<T: Send>(
    py: Python<'_>,
    slot: &Mutex<Option<PyErr>>,
    f: impl FnOnce() -> T + Send,
) -> PyResult<T> {
    let _operation = cancel::begin();
    let (tx, rx) = mpsc::channel();
    let rx = Mutex::new(rx);
    let result = std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn_scoped(s, move || {
                let r = catch_unwind(AssertUnwindSafe(f));
                let _ = tx.send(r);
            })
            .map_err(|e| PyRuntimeError::new_err(format!("cannot start a thread: {e}")))?;
        loop {
            match py.detach(|| rx.lock().unwrap().recv_timeout(Duration::from_millis(50))) {
                Ok(r) => return Ok(r),
                Err(RecvTimeoutError::Timeout) => {
                    if !cancel::is_requested() {
                        if let Err(e) = py.check_signals() {
                            slot.lock().unwrap().get_or_insert(e);
                            cancel::request();
                        }
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(PyRuntimeError::new_err("worker thread died"))
                }
            }
        }
    });
    let r = result?;
    let pending = slot.lock().unwrap().take();
    match r {
        Ok(v) => match pending {
            Some(e) => Err(e),
            None => Ok(v),
        },
        Err(p) if cancel::is_cancelled(&*p) => {
            Err(pending.unwrap_or_else(|| PyKeyboardInterrupt::new_err("interrupted")))
        }
        Err(p) => resume_unwind(p),
    }
}

/// Run `f` inside a pool of `threads` threads (0: the global pool).
fn with_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> Result<T, String> {
    if threads == 0 {
        return Ok(f());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| format!("cannot create a pool of {threads} threads: {e}"))?;
    Ok(pool.install(f))
}

// ---------------------------------------------------------------------------------------------
// Inputs

/// A text argument: a file path or in-memory sentences (one whitespace-separated string each).
enum Text {
    File(PathBuf),
    Lines(Vec<String>),
}

fn text_arg(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Text> {
    if let Ok(p) = obj.extract::<PathBuf>() {
        return Ok(Text::File(p));
    }
    obj.extract::<Vec<String>>().map(Text::Lines).map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a file path or a list of sentences"))
    })
}

impl Text {
    /// The lines as the corpus readers see them: bytes, a leading UTF-8 byte order mark
    /// dropped, lines ending at `\n` only.
    fn into_lines(self) -> PyResult<Vec<Vec<u8>>> {
        match self {
            Text::File(p) => swa_common::corpus::read_lines(&p).map_err(corpus_err),
            Text::Lines(l) => Ok(l.into_iter().map(String::into_bytes).collect()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Configuration (the CLI's --metric, --theta, --solver, --raw)

/// The feedback round of a configuration (the CLI's `--feedback`, `--fb-theta`, `--fb-from`;
/// `fb_solver` and `fb_normalize` are in [`SolverOpts`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fb {
    score: FeedbackScore,
    /// Second-pass θ (default 0).
    theta: Option<f32>,
    /// The first-pass output whose links are counted.
    from: Option<Selection>,
}

/// Metric plus link-selection settings: what `train` was given and what a call overrides.
/// `align` (the first pass) and `align2` (the feedback pass) are derived by [`Config::finish`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    metric: Metric,
    so: SolverOpts,
    theta: f32,
    /// Set every association score below this to 0 after scoring.
    llr_cutoff: Option<f32>,
    /// Positional relabelling of the final links.
    positional: bool,
    fb: Option<Fb>,
    align: AlignConfig,
    align2: Option<AlignConfig>,
}

fn parse_metric(s: &str) -> PyResult<Metric> {
    Metric::from_str(s).map_err(PyValueError::new_err)
}

fn check_theta(theta: f64) -> PyResult<f32> {
    if !(theta.is_finite() && theta >= 0.0) {
        return Err(PyValueError::new_err(format!(
            "theta must be a finite number >= 0, got {theta}"
        )));
    }
    Ok(theta as f32)
}

/// The greedy solver's options (the CLI's --candidates, --src-fertility, --tgt-fertility,
/// --budget, --penalty, --alpha, --lambda, --full-greedy (`lazy=False`), --weights,
/// --word-caps); `None` keeps the current value. Caps, budget and penalty use 0 for
/// "none".
#[derive(Clone, Copy, Debug, Default)]
struct GreedyArgs<'a> {
    candidates: Option<&'a str>,
    src_fertility: Option<usize>,
    tgt_fertility: Option<usize>,
    budget: Option<f64>,
    penalty: Option<f64>,
    alpha: Option<f64>,
    lam: Option<f64>,
    lazy: Option<bool>,
    weights: Option<&'a str>,
    word_caps: Option<&'a str>,
}

impl GreedyArgs<'_> {
    fn any(&self) -> bool {
        self.candidates.is_some()
            || self.src_fertility.is_some()
            || self.tgt_fertility.is_some()
            || self.budget.is_some()
            || self.penalty.is_some()
            || self.alpha.is_some()
            || self.lam.is_some()
            || self.lazy.is_some()
            || self.weights.is_some()
            || self.word_caps.is_some()
    }

    /// Set these options in `so` (validated when the configuration is built).
    fn apply(&self, so: &mut SolverOpts) -> PyResult<()> {
        if let Some(c) = self.candidates {
            so.candidates = Some(CandidateStrategy::from_str(c).map_err(value_err)?);
        }
        if self.src_fertility.is_some() {
            so.src_fertility = self.src_fertility;
        }
        if self.tgt_fertility.is_some() {
            so.tgt_fertility = self.tgt_fertility;
        }
        if self.budget.is_some() {
            so.budget = self.budget;
        }
        if self.penalty.is_some() {
            so.penalty = self.penalty;
        }
        if self.alpha.is_some() {
            so.alpha = self.alpha;
        }
        if self.lam.is_some() {
            so.lambda = self.lam;
        }
        if let Some(l) = self.lazy {
            so.full_greedy = !l;
        }
        if let Some(w) = self.weights {
            so.weights = Some(Weights::from_str(w).map_err(value_err)?);
        }
        if let Some(r) = self.word_caps {
            so.word_caps = Some(WordCapRule::from_str(r).map_err(value_err)?);
        }
        Ok(())
    }
}

/// The solver-family keywords of one call (the `ext` dictionary of the Python layer): Moore's
/// options, Max-θ's tie rule, the cut-off, positional relabelling and the feedback round.
/// `None` keeps the current value.
#[derive(Clone, Copy, Debug, Default)]
struct Ext {
    token_select: Option<TokenSelect>,
    max_states: Option<usize>,
    llr_cutoff: Option<f32>,
    positional: Option<bool>,
    ties: Option<Ties>,
    /// `Some(None)`: `feedback="none"`, no feedback round.
    feedback: Option<Option<FeedbackScore>>,
    fb_solver: Option<SolverName>,
    fb_theta: Option<f32>,
    fb_normalize: Option<bool>,
    fb_from: Option<Selection>,
    first_token_select: Option<TokenSelect>,
    diag_prior: Option<f32>,
    /// `train` without link-selection keywords (set by the Python layer): the model file then
    /// records MI, not the default pipeline's metric, as `coalign train` does.
    default_pipeline: bool,
}

impl Ext {
    /// Whether any keyword is set.
    fn any(&self) -> bool {
        self.token_select.is_some()
            || self.max_states.is_some()
            || self.llr_cutoff.is_some()
            || self.positional.is_some()
            || self.ties.is_some()
            || self.feedback.is_some()
            || self.fb_solver.is_some()
            || self.fb_theta.is_some()
            || self.fb_normalize.is_some()
            || self.fb_from.is_some()
            || self.first_token_select.is_some()
            || self.diag_prior.is_some()
    }
}

impl Config {
    /// The default pipeline (`driver::DEFAULT_PIPELINE`): what `train` uses
    /// without link-selection keywords, and a loaded model without them.
    fn default_pipeline() -> Config {
        let d = DEFAULT_PIPELINE;
        let mut c = Config::initial(d.metric, d.theta, SolverName::Moore, true);
        c.so = d.solver_opts();
        c.fb = Some(Fb {
            score: d.feedback,
            theta: Some(d.fb_theta),
            from: None,
        });
        c
    }

    /// The configuration `train(metric, theta, solver, normalize)` starts from.
    fn initial(metric: Metric, theta: f32, solver: SolverName, normalize: bool) -> Config {
        let so = SolverOpts {
            solver,
            raw: !normalize,
            ..SolverOpts::new()
        };
        Config {
            metric,
            so,
            theta,
            llr_cutoff: None,
            positional: false,
            fb: None,
            align: AlignConfig::default(),
            align2: None,
        }
    }

    /// `base` with the given overrides applied (a `theta` alone keeps the solver kind, a
    /// `solver` alone keeps theta; greedy options keep the other greedy options, and need the
    /// greedy solver), checked.
    fn with_overrides(
        self,
        metric: Option<&str>,
        normalize: Option<bool>,
        solver: Option<&str>,
        theta: Option<f64>,
        greedy: &GreedyArgs,
        ext: &Ext,
    ) -> PyResult<Config> {
        let mut c = self;
        if let Some(m) = metric {
            c.metric = parse_metric(m)?;
        }
        if let Some(n) = normalize {
            c.so.raw = !n;
        }
        if let Some(t) = theta {
            c.theta = check_theta(t)?;
        }
        if let Some(s) = solver {
            c.so.solver = SolverName::from_str(s).map_err(value_err)?;
        }
        if let Some(s) = ext.fb_solver {
            c.so.fb_solver = Some(s);
        }
        if let Some(s) = ext.token_select {
            c.so.token_select = Some(s);
        }
        if let Some(n) = ext.max_states {
            c.so.max_states = Some(n);
        }
        if let Some(t) = ext.ties {
            c.so.ties = t;
        }
        if let Some(b) = ext.fb_normalize {
            c.so.fb_normalize = Some(b);
        }
        if let Some(x) = ext.first_token_select {
            c.so.first_token_select = Some(x);
        }
        if let Some(k) = ext.diag_prior {
            c.so.diag_prior = Some(k);
        }
        if let Some(x) = ext.llr_cutoff {
            c.llr_cutoff = Some(x);
        }
        if let Some(p) = ext.positional {
            c.positional = p;
        }
        match ext.feedback {
            Some(Some(score)) => {
                let old = c.fb;
                c.fb = Some(Fb {
                    score,
                    theta: old.and_then(|f| f.theta),
                    from: old.and_then(|f| f.from),
                });
            }
            Some(None) => {
                c.fb = None;
                c.so.fb_solver = None;
                c.so.fb_normalize = None;
            }
            None => {}
        }
        if ext.fb_theta.is_some() || ext.fb_from.is_some() {
            let Some(f) = c.fb.as_mut() else {
                return Err(value_err(
                    "fb_solver, fb_theta, fb_normalize and fb_from need feedback",
                ));
            };
            f.theta = ext.fb_theta.or(f.theta);
            f.from = ext.fb_from.or(f.from);
        }
        if c.fb.is_none() && (ext.fb_solver.is_some() || ext.fb_normalize.is_some()) {
            return Err(value_err(
                "fb_solver, fb_theta, fb_normalize and fb_from need feedback",
            ));
        }
        greedy.apply(&mut c.so)?;
        c.finish(greedy.any(), ext.token_select.is_some())
    }

    /// The solvers this configuration uses: the first pass, and the second pass with feedback.
    fn used_solvers(&self) -> Vec<SolverName> {
        let mut v = vec![self.so.solver];
        if self.fb.is_some() {
            v.push(self.so.fb_solver.unwrap_or(self.so.solver));
        }
        v
    }

    /// Check the combination and derive `align` and `align2`.
    /// `greedy_given`, `token_select_given`: the call itself set greedy options or a token
    /// selection (which then need their solver; ones the model was trained with are ignored
    /// when the call switches to another solver).
    fn finish(mut self, greedy_given: bool, token_select_given: bool) -> PyResult<Config> {
        let used = self.used_solvers();
        if greedy_given && !used.contains(&SolverName::Greedy) {
            return Err(value_err(
                "candidates, src_fertility, tgt_fertility, budget, penalty, alpha, lam, \
                 lazy, weights and word_caps need solver='greedy'",
            ));
        }
        if token_select_given && !used.contains(&SolverName::Moore) {
            return Err(value_err(
                "token_select needs solver='moore' (or fb_solver='moore')",
            ));
        }
        if self.so.token_select == Some(TokenSelect::Oracle)
            || self.so.first_token_select == Some(TokenSelect::Oracle)
        {
            return Err(value_err("token_select takes a, b or c:HI"));
        }
        if self.so.first_token_select.is_some()
            && (self.fb.is_none() || self.so.solver != SolverName::Moore)
        {
            return Err(value_err(
                "first_token_select needs solver='moore' and feedback",
            ));
        }
        if let Some(k) = self.so.diag_prior {
            if !(k.is_finite() && k >= 0.0) {
                return Err(value_err(format!(
                    "diag_prior must be finite and >= 0, got {k}"
                )));
            }
        }
        if self.so.max_states == Some(0) {
            return Err(value_err("max_states must be at least 1"));
        }
        if let Some(c) = self.llr_cutoff {
            if !(c.is_finite() && c >= 0.0) {
                return Err(value_err(format!(
                    "llr_cutoff must be finite and >= 0, got {c}"
                )));
            }
        }
        self.align = if self.fb.is_some() {
            self.so.first_pass_config_for(self.theta)
        } else {
            self.so.config_for(self.theta)
        }
        .map_err(value_err)?;
        self.align2 = match self.fb {
            Some(f) => Some(
                self.so
                    .fb_config_for(f.theta.unwrap_or(0.0), None)
                    .map_err(value_err)?,
            ),
            None => None,
        };
        Ok(self)
    }

    /// The solver that produces the final links.
    fn final_solver(&self) -> SolverConfig {
        self.align2.unwrap_or(self.align).solver
    }

    /// Text describing the configuration, e.g. `2d-linking metric=mi theta=0.2`.
    fn scheme(&self) -> String {
        let so = &self.so;
        let mut s = format!(
            "2d-linking metric={} theta={}",
            self.metric.name(),
            self.theta
        );
        // The solver as the user gave it (a feedback run's first pass is a variant of it).
        if let Ok(solver) = so.solver_for(so.solver, self.theta) {
            if !matches!(solver, SolverConfig::MaxTheta { .. }) {
                s.push_str(&format!(" solver={}", solver.name()));
            }
            if let SolverConfig::Greedy(g) = solver {
                for w in g.describe() {
                    s.push(' ');
                    s.push_str(&w);
                }
            }
        }
        let used = self.used_solvers();
        if used.contains(&SolverName::Moore) {
            if let Some(t) = so.token_select {
                s.push_str(&format!(" token_select={t}"));
            }
            if let Some(n) = so.max_states {
                s.push_str(&format!(" max_states={n}"));
            }
        }
        if self.fb.is_some() {
            if let Some(t) = so.first_token_select {
                s.push_str(&format!(" first_token_select={t}"));
            }
        }
        if let Some(k) = so.diag_prior {
            s.push_str(&format!(" diag_prior={k}"));
        }
        if used.contains(&SolverName::MaxTheta) && so.ties != Ties::Positional {
            s.push_str(&format!(" ties={}", so.ties));
        }
        if so.raw {
            s.push_str(" raw");
        }
        if let Some(c) = self.llr_cutoff {
            s.push_str(&format!(" llr_cutoff={c}"));
        }
        if self.positional {
            s.push_str(" positional");
        }
        if let Some(f) = self.fb {
            let score = match f.score {
                FeedbackScore::Lp => "lp".to_string(),
                FeedbackScore::Lpd(d) => format!("lpd:{d}"),
            };
            s.push_str(&format!(" feedback={score}"));
            if let Some(x) = so.fb_solver {
                s.push_str(&format!(" fb_solver={}", x.name()));
            }
            if let Some(t) = f.theta {
                s.push_str(&format!(" fb_theta={t}"));
            }
            if let Some(n) = so.fb_normalize {
                s.push_str(&format!(
                    " fb_normalize={}",
                    if n { "true" } else { "false" }
                ));
            }
            if let Some(x) = f.from {
                s.push_str(&format!(" fb_from={}", x.name()));
            }
        }
        s
    }
}

/// The options of `align` and `align_many` only (the CLI's `align`-only flags): fitness terms,
/// the learned signals' sources, stems and span units.
#[derive(Clone, Debug, Default)]
struct Extra {
    fitness: Vec<Term>,
    loglinear: Option<LogLinear>,
    classes: Vec<PathBuf>,
    vote_links: Vec<PathBuf>,
    signal_links: Option<PathBuf>,
    stem: Option<StemRule>,
    stem_k: Option<f64>,
    stem_safe: Option<f64>,
    stem_safe_links: Option<PathBuf>,
    feedback_links: Option<PathBuf>,
    feedback_corpus: Vec<PathBuf>,
    spans: Option<String>,
    span_links: Option<PathBuf>,
    span_from_words: bool,
    span_theta: Option<f64>,
    span_weight: Option<f64>,
    span_null: Option<f64>,
    span_solver: Option<Mwis>,
    span_stem: Option<StemRule>,
    span_exact_max: Option<usize>,
}

/// An error of the drivers, worded for Python: `--feedback-links` is `feedback_links`.
fn pyerr(e: String) -> PyErr {
    let mut out = String::with_capacity(e.len());
    let mut it = e.chars().peekable();
    while let Some(c) = it.next() {
        if c == '-' && it.peek() == Some(&'-') {
            let mut look = it.clone();
            look.next();
            if look.peek().is_some_and(|x| x.is_ascii_lowercase()) {
                it.next();
                while let Some(&x) = it.peek() {
                    if x.is_ascii_lowercase() || x.is_ascii_digit() || x == '-' {
                        out.push(if x == '-' { '_' } else { x });
                        it.next();
                    } else {
                        break;
                    }
                }
                continue;
            }
        }
        out.push(c);
    }
    PyValueError::new_err(out)
}

fn extract_paths(name: &str, v: &Bound<'_, PyAny>) -> PyResult<Vec<PathBuf>> {
    v.extract::<Vec<PathBuf>>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a list of paths")))
}

/// Parse the `ext` dictionary of the Python layer: the solver-family keywords ([`Ext`]) and the
/// `align`-only ones ([`Extra`]).
fn parse_ext(d: Option<&Bound<'_, PyDict>>) -> PyResult<(Ext, Extra)> {
    let (mut e, mut x) = (Ext::default(), Extra::default());
    let Some(d) = d else {
        return Ok((e, x));
    };
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        let s = || v.extract::<String>();
        let f = || v.extract::<f64>();
        let u = || v.extract::<usize>();
        match key.as_str() {
            "token_select" => e.token_select = Some(s()?.parse().map_err(pyerr)?),
            "max_states" => e.max_states = Some(u()?),
            "llr_cutoff" => e.llr_cutoff = Some(f()? as f32),
            "positional" => e.positional = Some(v.extract::<bool>()?),
            "ties" => e.ties = Some(s()?.parse().map_err(pyerr)?),
            "feedback" => {
                let name = s()?;
                e.feedback = Some(if name == "none" {
                    None
                } else {
                    Some(name.parse().map_err(pyerr)?)
                });
            }
            "fb_solver" => e.fb_solver = Some(s()?.parse().map_err(pyerr)?),
            "fb_theta" => e.fb_theta = Some(check_theta(f()?)?),
            "fb_normalize" => e.fb_normalize = Some(v.extract::<bool>()?),
            "fb_from" => e.fb_from = Some(s()?.parse().map_err(pyerr)?),
            "first_token_select" => e.first_token_select = Some(s()?.parse().map_err(pyerr)?),
            "diag_prior" => e.diag_prior = Some(f()? as f32),
            "_default_pipeline" => e.default_pipeline = v.extract::<bool>()?,
            "fitness" => {
                x.fitness = v
                    .extract::<Vec<String>>()?
                    .iter()
                    .map(|t| t.parse::<Term>().map_err(pyerr))
                    .collect::<PyResult<_>>()?;
            }
            "loglinear" => x.loglinear = Some(s()?.parse().map_err(pyerr)?),
            "classes" => x.classes = extract_paths("classes", &v)?,
            "vote_links" => x.vote_links = extract_paths("vote_links", &v)?,
            "signal_links" => x.signal_links = Some(v.extract()?),
            "stem" => x.stem = Some(s()?.parse().map_err(pyerr)?),
            "stem_k" => x.stem_k = Some(f()?),
            "stem_safe" => x.stem_safe = Some(f()?),
            "stem_safe_links" => x.stem_safe_links = Some(v.extract()?),
            "feedback_links" => x.feedback_links = Some(v.extract()?),
            "feedback_corpus" => x.feedback_corpus = extract_paths("feedback_corpus", &v)?,
            "spans" => x.spans = Some(s()?),
            "span_links" => x.span_links = Some(v.extract()?),
            "span_from_words" => x.span_from_words = v.extract::<bool>()?,
            "span_theta" => x.span_theta = Some(f()?),
            "span_weight" => x.span_weight = Some(f()?),
            "span_null" => x.span_null = Some(f()?),
            "span_solver" => x.span_solver = Some(s()?.parse().map_err(pyerr)?),
            "span_stem" => x.span_stem = Some(s()?.parse().map_err(pyerr)?),
            "span_exact_max" => x.span_exact_max = Some(u()?),
            _ => return Err(PyTypeError::new_err(format!("unexpected keyword {key:?}"))),
        }
    }
    Ok((e, x))
}

impl Extra {
    fn is_empty(&self) -> bool {
        self.fitness.is_empty()
            && self.loglinear.is_none()
            && self.classes.is_empty()
            && self.vote_links.is_empty()
            && self.signal_links.is_none()
            && self.stem.is_none()
            && self.stem_k.is_none()
            && self.stem_safe.is_none()
            && self.stem_safe_links.is_none()
            && self.feedback_links.is_none()
            && self.feedback_corpus.is_empty()
            && self.spans.is_none()
            && self.span_links.is_none()
            && !self.span_from_words
            && self.span_theta.is_none()
            && self.span_weight.is_none()
            && self.span_null.is_none()
            && self.span_solver.is_none()
            && self.span_stem.is_none()
            && self.span_exact_max.is_none()
    }

    /// The options of the feedback round, checked as the CLI's `requires` and the driver do.
    fn round_options(&self, cfg: &Config, n: usize) -> PyResult<RoundOptions> {
        let has_fb = cfg.fb.is_some();
        if self.feedback_links.is_some() != !self.feedback_corpus.is_empty() {
            return Err(value_err("feedback_links and feedback_corpus go together"));
        }
        if self.feedback_links.is_some() && !has_fb {
            return Err(value_err("feedback_links needs feedback"));
        }
        if (self.signal_links.is_some() || self.stem_safe_links.is_some())
            && self.feedback_links.is_none()
        {
            return Err(value_err(
                "signal_links and stem_safe_links need feedback_links",
            ));
        }
        if (self.stem_k.is_some() || self.stem_safe.is_some()) && self.stem.is_none() {
            return Err(value_err("stem_k and stem_safe need stem"));
        }
        if self.stem_safe_links.is_some() && self.stem_safe.is_none() {
            return Err(value_err("stem_safe_links needs stem_safe"));
        }
        let span_opt = self.span_links.is_some()
            || self.span_from_words
            || self.span_theta.is_some()
            || self.span_weight.is_some()
            || self.span_null.is_some()
            || self.span_solver.is_some()
            || self.span_stem.is_some()
            || self.span_exact_max.is_some();
        let spans = match &self.spans {
            Some(prefix) => {
                let (Some(links), true) = (&self.span_links, self.feedback_links.is_some()) else {
                    return Err(value_err("spans needs span_links and feedback_links"));
                };
                let sp = SpanOptions {
                    merges: prefix.clone(),
                    links: links.clone(),
                    from_words: self.span_from_words,
                    stem: self.span_stem,
                    set: vec![(
                        self.span_solver.unwrap_or(Mwis::Greedy),
                        self.span_weight.unwrap_or(1.0),
                        self.span_theta.unwrap_or(0.0),
                        self.span_null.unwrap_or(0.0),
                    )],
                    exact_max: self.span_exact_max.unwrap_or(24),
                    want_units: false,
                };
                sp.check().map_err(pyerr)?;
                Some(sp)
            }
            None if span_opt => {
                return Err(value_err(
                    "span_links, span_from_words, span_theta, span_weight, span_null, \
                     span_solver, span_stem and span_exact_max need spans",
                ))
            }
            None => None,
        };
        Ok(RoundOptions {
            hash_rows: if n >= HYBRID_MIN_PAIRS {
                DEFAULT_HASH_ROWS
            } else {
                0
            },
            profile: false,
            diag_prior: cfg.so.diag_prior,
            llr_cutoff: cfg.llr_cutoff,
            // The E3 pruning arms are CLI-only experiment options.
            prune: Default::default(),
            fb_from: cfg.fb.and_then(|f| f.from),
            fitness: self.fitness.clone(),
            loglinear: self.loglinear.clone(),
            classes: self.classes.clone(),
            vote_links: self.vote_links.clone(),
            stem: self.stem,
            stem_k: self.stem_k,
            stem_safe: self.stem_safe,
            stem_safe_links: self.stem_safe_links.clone(),
            feedback_links: self.feedback_links.clone(),
            feedback_corpus: self.feedback_corpus.clone(),
            signal_links: self.signal_links.clone(),
            spans,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Unit level (the CLI's --granularity, --projection, --hybrid, --max-units, --unit-symmetrize,
// --min-piece-chars, --affix-cap)

/// How unit evidence becomes word links: a projection of unit links (Architecture A, including
/// re-solve) or hybrid evidence (Architecture B). The CLI's `Mode`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Direct(Projection),
    Hybrid(HybridSpec),
}

impl Mode {
    /// The name in the model's `default_projection` (`any-link`, `hybrid:freq:100`, ...).
    fn label(&self) -> String {
        match self {
            Mode::Direct(p) => p.to_string(),
            Mode::Hybrid(h) => format!("hybrid:{h}"),
        }
    }

    /// Parse a projection, or `hybrid:SPEC`.
    fn parse(s: &str) -> Result<Mode, String> {
        match s.strip_prefix("hybrid:") {
            Some(h) => h.parse().map(Mode::Hybrid),
            None => s.parse().map(Mode::Direct),
        }
    }
}

fn value_err(e: impl Into<String>) -> PyErr {
    PyValueError::new_err(e.into())
}

/// The unit-level keywords of one call, parsed but not yet resolved against a model.
#[derive(Clone, Copy, Debug, Default)]
struct UnitArgs {
    granularity: Option<UnitSpec>,
    mode: Option<Mode>,
    max_units: Option<usize>,
    unit_symmetrize: Option<Method>,
    filter: UnitFilter,
}

impl UnitArgs {
    #[allow(clippy::too_many_arguments)]
    fn parse(
        granularity: Option<&str>,
        projection: Option<&str>,
        hybrid: Option<&str>,
        max_units: Option<usize>,
        unit_symmetrize: Option<&str>,
        min_piece_chars: Option<usize>,
        affix_cap: Option<f64>,
    ) -> PyResult<UnitArgs> {
        let mode = match (projection, hybrid) {
            (Some(_), Some(_)) => {
                return Err(value_err("give either projection or hybrid, not both"))
            }
            (Some(p), None) => Some(Mode::parse(p).map_err(value_err)?),
            (None, Some(h)) => Some(Mode::Hybrid(h.parse().map_err(value_err)?)),
            (None, None) => None,
        };
        if let Some(n) = max_units {
            coalign::subword::check_max_units(n).map_err(value_err)?;
        }
        if let Some(r) = affix_cap {
            if !(r.is_finite() && r > 0.0) {
                return Err(value_err(format!(
                    "affix_cap must be a number > 0, got {r}"
                )));
            }
        }
        Ok(UnitArgs {
            granularity: granularity
                .map(UnitSpec::from_str)
                .transpose()
                .map_err(value_err)?,
            mode,
            max_units,
            unit_symmetrize: unit_symmetrize
                .map(Method::from_str)
                .transpose()
                .map_err(value_err)?,
            filter: UnitFilter {
                min_chars: min_piece_chars.unwrap_or(1),
                affix_cap,
                continuation_only: false,
            },
        })
    }

    fn any_unit_option(&self) -> bool {
        self.mode.is_some()
            || self.max_units.is_some()
            || self.unit_symmetrize.is_some()
            || !self.filter.is_off()
    }

    /// Resolve against `model` as `coalign align` does: the granularity named (default:
    /// the model's), the projection or hybrid configuration given (default: the model's
    /// `default_projection`), `max_units` (default `4 × max_len` of training), checked.
    fn resolve(&self, model: &Model, align: &AlignConfig) -> PyResult<Plan> {
        let name = match self.granularity {
            Some(s) if s.is_word() => None,
            Some(s) => Some(s.to_string()),
            None if model.meta.default_granularity == "word" => None,
            None => Some(model.meta.default_granularity.clone()),
        };
        let Some(name) = name else {
            if self.any_unit_option() {
                return Err(value_err(
                    "projection, hybrid, max_units, unit_symmetrize, min_piece_chars and \
                     affix_cap need a unit granularity",
                ));
            }
            return Ok(Plan::Word);
        };
        let gi = model
            .granularities
            .iter()
            .position(|g| g.name() == name)
            .ok_or_else(|| {
                value_err(format!(
                    "the model has no granularity {name:?} (it has: word{})",
                    model
                        .granularities
                        .iter()
                        .map(|g| format!(", {}", g.name()))
                        .collect::<String>()
                ))
            })?;
        let mode = self.mode.unwrap_or_else(|| {
            Mode::parse(&model.meta.default_projection).unwrap_or(Mode::Direct(Projection::AnyLink))
        });
        if !model.granularities[gi].partitions() && matches!(mode, Mode::Direct(_)) {
            return Err(value_err(format!(
                "{}: character n-grams overlap, so they serve hybrid evidence only \
                 (give hybrid, not projection)",
                model.granularities[gi].name()
            )));
        }
        let plan = UnitPlan {
            gi,
            mode,
            max_units: self
                .max_units
                .unwrap_or(default_max_units(model.meta.max_len as usize)),
            unit_symmetrize: self.unit_symmetrize,
            filter: self.filter,
        };
        match mode {
            Mode::Direct(_) => plan.unit_config(align).check().map_err(value_err)?,
            Mode::Hybrid(_) if self.unit_symmetrize.is_some() => {
                return Err(value_err(
                    "hybrid aligns at word level; unit_symmetrize does not apply",
                ))
            }
            Mode::Hybrid(_) => {}
        }
        Ok(Plan::Units(plan))
    }
}

/// What one alignment call does: word level, or unit level with a granularity of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Plan {
    Word,
    Units(UnitPlan),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct UnitPlan {
    /// Index into `Model::granularities`.
    gi: usize,
    mode: Mode,
    max_units: usize,
    unit_symmetrize: Option<Method>,
    filter: UnitFilter,
}

impl UnitPlan {
    /// The configuration of a direct (projected) alignment.
    fn unit_config(&self, align: &AlignConfig) -> UnitAlignConfig {
        UnitAlignConfig {
            align: *align,
            projection: match self.mode {
                Mode::Direct(p) => p,
                Mode::Hybrid(_) => Projection::AnyLink,
            },
            max_units: self.max_units,
            unit_symmetrize: self.unit_symmetrize,
        }
    }

    /// The fitness terms of this first pass ([`coalign::driver::unit_pass_terms`], as
    /// on the command line): training and inference build them alike.
    fn first_pass_terms(&self, kappa: Option<f32>, fitness: &[Term], fb: bool) -> Vec<Term> {
        let hybrid = matches!(self.mode, Mode::Hybrid(_));
        coalign::driver::unit_pass_terms(hybrid, kappa, fitness, fb)
    }
}

impl Plan {
    /// Which outputs an alignment with this plan and configuration has: the feedback pass's
    /// when there is one (it is a word-level solver), else the first pass's.
    fn directions(&self, cfg: &Config) -> Directions {
        if let Some(c2) = &cfg.align2 {
            return c2.solver.directions();
        }
        match self {
            Plan::Units(
                u @ UnitPlan {
                    mode: Mode::Direct(_),
                    ..
                },
            ) => u.unit_config(&cfg.align).directions(),
            _ => cfg.align.solver.directions(),
        }
    }
}

/// A lexicon as matrix source: plain, or with per-row hash tables (same scores, faster lookups
/// over many pairs).
enum Src<'a> {
    Plain(&'a Lexicon),
    Hashed(HybridLexicon<'a>),
}

impl<'a> Src<'a> {
    fn new(lex: &'a Lexicon, pairs: usize) -> Src<'a> {
        if pairs >= HYBRID_MIN_PAIRS {
            Src::Hashed(HybridLexicon::new(lex, DEFAULT_HASH_ROWS))
        } else {
            Src::Plain(lex)
        }
    }
}

impl ScoreSource for Src<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], scratch: &mut FillScratch) {
        match self {
            Src::Plain(l) => l.fill(src, tgt, out, scratch),
            Src::Hashed(h) => h.fill(src, tgt, out, scratch),
        }
    }
}

/// Whether unit-level alignment of `pairs` needs the word lexicon: hybrid evidence, or a pair
/// over `max_units` (aligned at word level).
fn needs_word_lexicon(plan: &UnitPlan, pairs: &impl UnitPairs) -> bool {
    matches!(plan.mode, Mode::Hybrid(_)) || count_over_max_units(pairs, plan.max_units) > 0
}

/// Align `pairs` at unit level (`subword::align_units_many`) or with hybrid evidence
/// (`aggregate::align_hybrid_many`). `m.lexicon` must be scored for the metric of `ulex` when
/// `needs_word_lexicon`.
fn run_units(
    m: &Model,
    ulex: &Lexicon,
    plan: &UnitPlan,
    align: &AlignConfig,
    pairs: &impl UnitPairs,
    need_word: bool,
    terms: &[Term],
) -> PyResult<Alignments> {
    let us = Src::new(ulex, pairs.len());
    let ws = need_word.then(|| Src::new(&m.lexicon, pairs.len()));
    // Matrix-only fitness terms of a pass without feedback, as the CLI applies them: on the
    // unit matrix and word-level fallback pairs, or on the aggregated hybrid matrix.
    let none = Learned::default();
    Ok(match plan.mode {
        Mode::Direct(_) => {
            let uf = FitnessSource::new(&us, terms.to_vec(), None, &none, None).map_err(pyerr)?;
            let wf = match &ws {
                Some(w) => {
                    Some(FitnessSource::new(w, terms.to_vec(), None, &none, None).map_err(pyerr)?)
                }
                None => None,
            };
            align_units_many(pairs, &uf, wf.as_ref(), &plan.unit_config(align), false).0
        }
        Mode::Hybrid(h) => {
            let cc = m.lexicon.counts();
            let ws = ws.expect("hybrid needs the word lexicon");
            let agg = h
                .aggregator(&ws, &us, &cc.src_df, &cc.tgt_df)
                .with_post(terms.to_vec());
            align_hybrid_many(pairs, &agg, align, plan.max_units, false).0
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Output selection

/// The `symmetrize` / `direction` arguments of the Python API, parsed. `None`: the default.
fn parse_selection(
    symmetrize: Option<&str>,
    direction: Option<&str>,
) -> PyResult<Option<Selection>> {
    match (symmetrize, direction) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "give either symmetrize or direction, not both",
        )),
        (Some(m), None) => Method::from_str(m)
            .map(|m| Some(Selection::Sym(m)))
            .map_err(PyValueError::new_err),
        (None, Some("fwd")) => Ok(Some(Selection::Fwd)),
        (None, Some("inv")) => Ok(Some(Selection::Inv)),
        (None, Some("joint")) => Ok(Some(Selection::Joint)),
        (None, Some(d)) => Err(PyValueError::new_err(format!(
            "direction must be 'fwd', 'inv' or 'joint', not '{d}'"
        ))),
        (None, None) => Ok(None),
    }
}

/// The selection to produce for a solver, checked with `Alignments::check` (before any work is
/// done, using an `Alignments` with no pairs).
fn resolve_selection(dirs: Directions, sel: Option<Selection>) -> PyResult<Selection> {
    let stub = Alignments {
        directions: dirs,
        fwd: FlatLinks::default(),
        inv: FlatLinks::default(),
        joint: FlatLinks::default(),
    };
    let sel = sel.unwrap_or_else(|| stub.default_selection());
    stub.check(sel).map_err(PyValueError::new_err)?;
    Ok(sel)
}

// ---------------------------------------------------------------------------------------------
// Alignment results

/// A sequence of alignments, one list of `(source, target)` links per input line, stored flat.
#[pyclass(name = "Alignments", module = "coalign._core", frozen)]
struct PyAlignments {
    offsets: Vec<usize>,
    links: Links,
}

impl PyAlignments {
    fn line(&self, i: usize) -> &[(u32, u32)] {
        &self.links[self.offsets[i]..self.offsets[i + 1]]
    }

    fn n(&self) -> usize {
        self.offsets.len() - 1
    }
}

#[pymethods]
impl PyAlignments {
    fn __len__(&self) -> usize {
        self.n()
    }

    fn __getitem__(&self, py: Python<'_>, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        use pyo3::types::PySlice;
        if let Ok(slice) = index.cast::<PySlice>() {
            let ix = slice.indices(self.n() as isize)?;
            let mut out: Vec<Links> = Vec::with_capacity(ix.slicelength);
            let mut i = ix.start;
            for _ in 0..ix.slicelength {
                out.push(self.line(i as usize).to_vec());
                i += ix.step;
            }
            return Ok(out.into_pyobject(py)?.into_any().unbind());
        }
        let i: isize = index
            .extract()
            .map_err(|_| PyTypeError::new_err("indices must be integers or slices"))?;
        let n = self.n() as isize;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(PyIndexError::new_err("alignment index out of range"));
        }
        Ok(self
            .line(j as usize)
            .to_vec()
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    fn __iter__(slf: Py<Self>) -> AlignmentsIter {
        AlignmentsIter { src: slf, pos: 0 }
    }

    /// Pharaoh-format line of alignment `i` (`"0-0 1-2"`).
    fn pharaoh(&self, i: usize) -> PyResult<String> {
        if i >= self.n() {
            return Err(PyIndexError::new_err("alignment index out of range"));
        }
        Ok(format_pharaoh(self.line(i)))
    }

    /// All alignments as a list of lists of `(source, target)` pairs.
    fn to_list(&self) -> Vec<Links> {
        (0..self.n()).map(|i| self.line(i).to_vec()).collect()
    }

    /// Write the alignments in Pharaoh format, one line per sentence pair.
    fn write(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        use std::io::Write;
        py.detach(|| {
            let f =
                File::create(&path).map_err(|e| io_err(&e, format!("{}: {e}", path.display())))?;
            let mut w = BufWriter::with_capacity(1 << 20, f);
            (|| -> std::io::Result<()> {
                for i in 0..self.n() {
                    w.write_all(format_pharaoh(self.line(i)).as_bytes())?;
                    w.write_all(b"\n")?;
                }
                w.flush()
            })()
            .map_err(|e| io_err(&e, format!("{}: {e}", path.display())))
        })
    }
}

#[pyclass(module = "coalign._core")]
struct AlignmentsIter {
    src: Py<PyAlignments>,
    pos: usize,
}

#[pymethods]
impl AlignmentsIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<Links> {
        let a = self.src.get();
        let item = (self.pos < a.n()).then(|| a.line(self.pos).to_vec());
        self.pos += 1;
        item
    }
}

/// The selected links of every input line, in parallel and in line order. `line_pair(k)` gives
/// the pair of line `k` (`None`: a skipped line, no links), `lens(p)` the lengths of pair `p`.
fn collect_lines(
    al: &Alignments,
    sel: Selection,
    n_lines: usize,
    line_pair: impl Fn(usize) -> Option<usize> + Sync,
    lens: impl Fn(usize) -> (usize, usize) + Sync,
) -> PyAlignments {
    const LINES: usize = 4096;
    let blocks: Vec<(Vec<usize>, Links)> = (0..n_lines.div_ceil(LINES))
        .into_par_iter()
        .map_init(
            || (SelectScratch::default(), Vec::new()),
            |(s, tmp), b| {
                cancel::check();
                let (mut ends, mut links) = (Vec::new(), Vec::new());
                for k in b * LINES..((b + 1) * LINES).min(n_lines) {
                    if let Some(p) = line_pair(k) {
                        let (l, m) = lens(p);
                        al.select(p, l, m, sel, s, tmp);
                        links.extend_from_slice(tmp);
                    }
                    ends.push(links.len());
                }
                (ends, links)
            },
        )
        .collect();
    let mut out = PyAlignments {
        offsets: Vec::with_capacity(n_lines + 1),
        links: Vec::new(),
    };
    out.offsets.push(0);
    for (ends, links) in blocks {
        let base = out.links.len();
        out.offsets.extend(ends.into_iter().map(|e| e + base));
        out.links.extend(links);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Model

struct Inner {
    /// Counts and vocabularies. Scores are materialised for one metric at a time (the write
    /// lock is taken only to switch metric).
    model: RwLock<Model>,
    /// The configuration given to `train` (for a loaded model: the default pipeline).
    cfg: Config,
    /// A loaded model only: the configuration that calls with link-selection keywords start
    /// from (the file's metric, Max-θ, θ 0.2), as `coalign align` with options does.
    legacy: Option<Config>,
    /// The training corpus, right after `train`.
    train: Option<TrainingCorpus>,
    /// Worker threads for the training alignments (the `threads` given to `train`; 0: all).
    threads: usize,
    /// Training alignments of the last configuration asked for.
    cache: Mutex<Option<(Config, Plan, Arc<Alignments>)>>,
    /// The unit lexicon last built: granularity index, metric, filter.
    ulex: Mutex<Option<UnitLexKey>>,
}

type UnitLexKey = (usize, Metric, UnitFilter, Arc<Lexicon>);

impl Inner {
    /// Run `f` with the word lexicon scored for `metric`. Must not be called with the GIL held.
    fn with_lexicon<T>(&self, metric: Metric, f: impl FnOnce(&Model) -> T) -> T {
        loop {
            {
                let g = self.model.read().unwrap_or_else(|e| e.into_inner());
                if g.lexicon.metric() == Some(metric) && !g.lexicon.is_masked() {
                    return f(&g);
                }
            }
            let mut w = self.model.write().unwrap_or_else(|e| e.into_inner());
            w.lexicon.materialize(metric);
        }
    }

    /// As [`Inner::with_lexicon`], with every score below `cutoff` set to 0 while `f` runs (the
    /// model is locked for writing then, and its scores are restored afterwards).
    fn with_scored<T>(
        &self,
        metric: Metric,
        cutoff: Option<f32>,
        f: impl FnOnce(&Model) -> T,
    ) -> T {
        let Some(c) = cutoff else {
            return self.with_lexicon(metric, f);
        };
        let mut w = self.model.write().unwrap_or_else(|e| e.into_inner());
        w.lexicon.materialize(metric);
        w.lexicon.cutoff(c);
        let r = catch_unwind(AssertUnwindSafe(|| f(&w)));
        w.lexicon.materialize(metric);
        match r {
            Ok(v) => v,
            Err(e) => resume_unwind(e),
        }
    }

    /// Run `f` with the model, its word lexicon scored for `metric` (and cut at `cutoff`) if one
    /// is given.
    fn with_model<T>(
        &self,
        metric: Option<Metric>,
        cutoff: Option<f32>,
        f: impl FnOnce(&Model) -> T,
    ) -> T {
        match metric {
            Some(m) => self.with_scored(m, cutoff, f),
            None => f(&self.model.read().unwrap_or_else(|e| e.into_inner())),
        }
    }

    /// Run `f` with the model read.
    fn read<T>(&self, f: impl FnOnce(&Model) -> T) -> T {
        self.with_model(None, None, f)
    }

    /// The unit lexicon of granularity `gi` for `metric` and `filter` (built from a copy of the
    /// unit counts; the last one is kept).
    fn unit_lexicon(
        &self,
        m: &Model,
        gi: usize,
        metric: Metric,
        filter: &UnitFilter,
    ) -> PyResult<Arc<Lexicon>> {
        if let Some((g, me, f, lex)) = self.ulex.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        {
            if (*g, *me, f) == (gi, metric, filter) {
                return Ok(Arc::clone(lex));
            }
        }
        let g = &m.granularities[gi];
        let (lex, _) = unit_lexicon(g.counts.clone(), &g.src, &g.tgt, metric, filter)
            .map_err(PyValueError::new_err)?;
        let lex = Arc::new(lex);
        *self.ulex.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((gi, metric, *filter, Arc::clone(&lex)));
        Ok(lex)
    }

    /// The plan of a call: `args` resolved against the model.
    fn plan(&self, args: &UnitArgs, cfg: &Config) -> PyResult<Plan> {
        self.read(|m| args.resolve(m, &cfg.align))
    }

    /// The unit lexicon of `gi` (see [`Inner::unit_lexicon`]), with every score below `cutoff`
    /// set to 0 (on a copy: the kept one is not changed).
    fn unit_lexicon_cut(
        &self,
        m: &Model,
        gi: usize,
        cfg: &Config,
        filter: &UnitFilter,
    ) -> PyResult<Arc<Lexicon>> {
        let lex = self.unit_lexicon(m, gi, cfg.metric, filter)?;
        Ok(match cfg.llr_cutoff {
            Some(c) => {
                let mut l = (*lex).clone();
                l.cutoff(c);
                Arc::new(l)
            }
            None => lex,
        })
    }

    /// The feedback round and positional relabelling of the first pass `al` over pairs `0..n`
    /// of a corpus, as `coalign train --feedback --positional` does (`weight(p)` is the
    /// number of times pair `p` occurs).
    fn finish<'a, F, W>(
        &self,
        cfg: &Config,
        mut al: Alignments,
        n: usize,
        pair: F,
        weight: W,
    ) -> PyResult<Alignments>
    where
        F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
        W: Fn(usize) -> u32 + Sync,
    {
        if let (Some(fb), Some(c2)) = (cfg.fb, cfg.align2) {
            let (ns, nt) = self.read(|m| (m.src_vocab.len(), m.tgt_vocab.len()));
            let fc = feedback_counts(&al, fb.from, n, &pair, &weight, ns, nt, &mut Silent)
                .map_err(PyValueError::new_err)?;
            drop(al);
            cancel::check();
            let lex2 = fc.lexicon(fb.score).map_err(PyValueError::new_err)?;
            let rows = if n >= HYBRID_MIN_PAIRS {
                DEFAULT_HASH_ROWS
            } else {
                0
            };
            let s2 = driver::Src::new(&lex2, rows, &mut Silent, "");
            al = run_word_prior(
                &s2,
                cfg.so.diag_prior,
                n,
                &pair,
                &c2,
                None,
                false,
                &mut Silent,
            )
            .map_err(value_err)?;
        }
        if cfg.positional {
            relabel_alignments(&mut al, n, &pair, cfg.so.max_states());
        }
        Ok(al)
    }

    /// Align pairs `0..n` of new text (`lines` are the raw lines, already checked to be
    /// line-aligned) under `cfg` and `plan`, on the current pool. Returns the alignments and
    /// the encoded words (for lengths).
    ///
    /// Without a feedback round or `extra` options this is the first pass alone; otherwise it
    /// is `coalign align`: the first pass over this text (not over the training corpus),
    /// then the round, under the model's write lock.
    fn align_text(
        &self,
        cfg: &Config,
        extra: &Extra,
        plan: &Plan,
        src: Vec<Vec<u8>>,
        tgt: Vec<Vec<u8>>,
    ) -> PyResult<(Alignments, EncodedText, EncodedText)> {
        if cfg.fb.is_some() || !extra.is_empty() {
            return self.align_round(cfg, extra, plan, src, tgt);
        }
        let (al, es, et) = self.align_first(cfg, plan, src, tgt)?;
        let al = self.finish(
            cfg,
            al,
            es.len(),
            |p| (es.sentence(p), et.sentence(p)),
            |_| 1,
        )?;
        Ok((al, es, et))
    }

    /// The first pass alone over new text.
    fn align_first(
        &self,
        cfg: &Config,
        plan: &Plan,
        src: Vec<Vec<u8>>,
        tgt: Vec<Vec<u8>>,
    ) -> PyResult<(Alignments, EncodedText, EncodedText)> {
        let up = match plan {
            Plan::Word => {
                let (es, et) = self.read(|m| encode(m, &src, &tgt))?;
                let al = self.align(cfg, es.len(), |p| (es.sentence(p), et.sentence(p)));
                return Ok((al, es, et));
            }
            Plan::Units(u) => u,
        };
        let (es, et, us, ut, ulex) = self.read(|m| -> PyResult<_> {
            let (es, et) = encode(m, &src, &tgt)?;
            let g = &m.granularities[up.gi];
            let (us, ut) = rayon::join(
                || UnitText::encode(&src, &m.src_vocab, &g.src, &g.src_segmenter),
                || UnitText::encode(&tgt, &m.tgt_vocab, &g.tgt, &g.tgt_segmenter),
            );
            let ulex = self.unit_lexicon_cut(m, up.gi, cfg, &up.filter)?;
            Ok((es, et, us, ut, ulex))
        })?;
        cancel::check();
        let pairs = TextUnits {
            src_words: &es,
            tgt_words: &et,
            src: &us,
            tgt: &ut,
        };
        let need_word = needs_word_lexicon(up, &pairs);
        // As training builds them (pre-release review B2): the prior on a hybrid pass.
        let terms = up.first_pass_terms(cfg.so.diag_prior, &[], false);
        let al = self.with_model(need_word.then_some(cfg.metric), cfg.llr_cutoff, |m| {
            run_units(m, &ulex, up, &cfg.align, &pairs, need_word, &terms)
        })?;
        Ok((al, es, et))
    }

    /// `coalign align` over new text: the first pass, the feedback round and its learned
    /// signals, spans, positional relabelling.
    fn align_round(
        &self,
        cfg: &Config,
        extra: &Extra,
        plan: &Plan,
        src: Vec<Vec<u8>>,
        tgt: Vec<Vec<u8>>,
    ) -> PyResult<(Alignments, EncodedText, EncodedText)> {
        let (es, et) = self.read(|m| encode(m, &src, &tgt))?;
        let n = es.len();
        let ropts = extra.round_options(cfg, n)?;
        let up = match plan {
            Plan::Units(u) => Some(*u),
            Plan::Word => None,
        };
        let units = match &up {
            Some(up) => Some(self.read(|m| -> PyResult<_> {
                let g = &m.granularities[up.gi];
                let (us, ut) = rayon::join(
                    || UnitText::encode(&src, &m.src_vocab, &g.src, &g.src_segmenter),
                    || UnitText::encode(&tgt, &m.tgt_vocab, &g.tgt, &g.tgt_segmenter),
                );
                let ulex = self.unit_lexicon_cut(m, up.gi, cfg, &up.filter)?;
                Ok((us, ut, ulex))
            })?),
            None => None,
        };
        cancel::check();
        let mut guard = self.model.write().unwrap_or_else(|e| e.into_inner());
        let r = catch_unwind(AssertUnwindSafe(|| -> PyResult<Alignments> {
            let m = &mut *guard;
            let fb = cfg.fb.is_some();
            let mut round =
                Round::new(ropts, m, (&es, &et), fb, up.is_some(), &mut Silent).map_err(pyerr)?;
            let mut first: Option<Alignments> = None;
            if extra.feedback_links.is_none() {
                match (&up, &units) {
                    (Some(up), Some((us, ut, ulex))) => {
                        let pairs = TextUnits {
                            src_words: &es,
                            tgt_words: &et,
                            src: us,
                            tgt: ut,
                        };
                        let need_word = needs_word_lexicon(up, &pairs);
                        if need_word {
                            m.lexicon.materialize(cfg.metric);
                            if let Some(c) = cfg.llr_cutoff {
                                m.lexicon.cutoff(c);
                            }
                        }
                        let terms = up.first_pass_terms(cfg.so.diag_prior, &extra.fitness, fb);
                        first = Some(run_units(
                            m, ulex, up, &cfg.align, &pairs, need_word, &terms,
                        )?);
                    }
                    _ => round
                        .word_pass(
                            m,
                            (&es, &et),
                            cfg.metric,
                            &[cfg.align],
                            fb,
                            None,
                            &mut Silent,
                            &mut |_, al, _| {
                                first = Some(al);
                                Ok(())
                            },
                        )
                        .map_err(pyerr)?,
                }
            }
            let mut al = match cfg.align2 {
                Some(c2) => {
                    let mut out = None;
                    round
                        .feedback(
                            m,
                            (&es, &et),
                            first.take(),
                            up.is_some(),
                            cfg.metric,
                            &[cfg.fb.map(|f| f.score).expect("feedback is set")],
                            &[c2],
                            None,
                            &mut Silent,
                            &mut |o, _| {
                                out = Some(o.al);
                                Ok(())
                            },
                        )
                        .map_err(pyerr)?;
                    out.expect("one output")
                }
                None => first.expect("the first pass ran"),
            };
            if cfg.positional {
                relabel_alignments(
                    &mut al,
                    n,
                    |p| (es.sentence(p), et.sentence(p)),
                    cfg.so.max_states(),
                );
            }
            Ok(al)
        }));
        // Restore the scores a cut-off changed.
        if guard.lexicon.is_masked() {
            if let Some(mt) = guard.lexicon.metric() {
                guard.lexicon.materialize(mt);
            }
        }
        drop(guard);
        match r {
            Ok(al) => Ok((al?, es, et)),
            Err(e) => resume_unwind(e),
        }
    }

    /// Align pairs `0..n` (`pair(p)` gives token ids) with `cfg`'s first pass, on the current
    /// pool.
    fn align<'a, F>(&self, cfg: &Config, n: usize, pair: F) -> Alignments
    where
        F: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
    {
        let k = cfg.so.diag_prior;
        let prior = "a diagonal prior is a valid fitness term";
        self.with_scored(cfg.metric, cfg.llr_cutoff, |m| {
            if n >= HYBRID_MIN_PAIRS {
                let hy = HybridLexicon::new(&m.lexicon, DEFAULT_HASH_ROWS);
                run_word_prior(&hy, k, n, pair, &cfg.align, None, false, &mut Silent).expect(prior)
            } else {
                run_word_prior(&m.lexicon, k, n, pair, &cfg.align, None, false, &mut Silent)
                    .expect(prior)
            }
        })
    }

    /// Alignments of the training corpus under `cfg` and `plan` (computed once per
    /// configuration).
    fn training_alignments(
        &self,
        cfg: &Config,
        plan: &Plan,
    ) -> PyResult<(Arc<Alignments>, &TrainingCorpus)> {
        let tc = self.train.as_ref().ok_or_else(no_training_alignments)?;
        {
            let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((k, p, al)) = c.as_ref() {
                if k == cfg && p == plan {
                    return Ok((Arc::clone(al), tc));
                }
            }
        }
        let c = &tc.corpus;
        let first = match plan {
            Plan::Word => self.align(cfg, c.n_pairs(), |p| c.pair(p)),
            Plan::Units(up) => {
                fn pairs_of<'a>(c: &'a Corpus, m: &'a Model, gi: usize) -> CorpusUnits<'a> {
                    let g = &m.granularities[gi];
                    CorpusUnits {
                        corpus: c,
                        src: &g.src,
                        tgt: &g.tgt,
                    }
                }
                let (ulex, need_word) = self.read(|m| -> PyResult<_> {
                    let ulex = self.unit_lexicon_cut(m, up.gi, cfg, &up.filter)?;
                    Ok((ulex, needs_word_lexicon(up, &pairs_of(c, m, up.gi))))
                })?;
                // As `train --hybrid` on the command line: the diagonal prior applies to the
                // aggregated matrix of a hybrid first pass (not to a projection).
                let terms = up.first_pass_terms(cfg.so.diag_prior, &[], cfg.fb.is_some());
                self.with_model(need_word.then_some(cfg.metric), cfg.llr_cutoff, |m| {
                    run_units(
                        m,
                        &ulex,
                        up,
                        &cfg.align,
                        &pairs_of(c, m, up.gi),
                        need_word,
                        &terms,
                    )
                })?
            }
        };
        let al = self.finish(
            cfg,
            first,
            c.n_pairs(),
            |p| c.pair(p),
            |p| c.weights[p] as u32,
        )?;
        let al = Arc::new(al);
        *self.cache.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((*cfg, *plan, Arc::clone(&al)));
        Ok((al, tc))
    }
}

fn no_training_alignments() -> PyErr {
    PyValueError::new_err(
        "this model was loaded from a file and holds no training alignments; \
         use align() or align_many() to align sentences with it",
    )
}

/// A trained model: vocabularies, counts, and (right after training) the training corpus.
#[pyclass(name = "Model", module = "coalign._core", frozen)]
struct PyModel {
    inner: Arc<Inner>,
}

/// Encode two texts with the model's vocabularies (one pair per line, nothing skipped).
fn encode(model: &Model, src: &[Vec<u8>], tgt: &[Vec<u8>]) -> PyResult<(EncodedText, EncodedText)> {
    if src.len() != tgt.len() {
        return Err(PyValueError::new_err(format!(
            "source has {} sentences but target has {}",
            src.len(),
            tgt.len()
        )));
    }
    let (es, et) = (
        EncodedText::new(src, &model.src_vocab),
        EncodedText::new(tgt, &model.tgt_vocab),
    );
    let longest = es.max_len().max(et.max_len());
    if longest > u16::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "a sentence has {longest} tokens; at most {} are supported",
            u16::MAX
        )));
    }
    Ok((es, et))
}

fn vocab_size(v: &Vocab) -> usize {
    v.len() - 2
}

#[pymethods]
impl PyModel {
    /// Description of the default configuration, e.g. `"2d-linking metric=mi theta=0.2"`.
    #[getter]
    fn scheme(&self) -> String {
        let mut s = self.inner.cfg.scheme();
        self.inner.read(|m| {
            if m.meta.default_granularity != "word" {
                s.push_str(&format!(
                    " granularity={} projection={}",
                    m.meta.default_granularity, m.meta.default_projection
                ));
            }
        });
        s
    }

    /// The granularity alignment uses by default: `word`, or one of `granularities`.
    #[getter]
    fn default_granularity(&self) -> String {
        self.inner.read(|m| m.meta.default_granularity.clone())
    }

    /// The projection (or `hybrid:SPEC`) unit-level alignment uses by default.
    #[getter]
    fn default_projection(&self) -> String {
        self.inner.read(|m| m.meta.default_projection.clone())
    }

    /// `word` and the names of the model's unit granularities.
    #[getter]
    fn granularities(&self) -> Vec<String> {
        self.inner.read(|m| {
            std::iter::once("word".to_string())
                .chain(m.granularities.iter().map(Granularity::name))
                .collect()
        })
    }

    /// `("fwd", "inv")` for Max-θ, `("joint",)` for joint solvers.
    #[getter]
    fn directions(&self) -> Vec<&'static str> {
        match self.inner.cfg.final_solver().directions() {
            Directions::Both => vec!["fwd", "inv"],
            Directions::Joint => vec!["joint"],
        }
    }

    #[getter]
    fn src_vocab_size(&self) -> usize {
        let m = self.inner.model.read().unwrap_or_else(|e| e.into_inner());
        vocab_size(&m.src_vocab)
    }

    #[getter]
    fn tgt_vocab_size(&self) -> usize {
        let m = self.inner.model.read().unwrap_or_else(|e| e.into_inner());
        vocab_size(&m.tgt_vocab)
    }

    #[getter]
    fn has_training_alignments(&self) -> bool {
        self.inner.train.is_some()
    }

    /// `(lines, pairs, empty, too_long, duplicates)` of the training corpus, or `None` for a
    /// loaded model.
    fn corpus_stats(&self) -> Option<(usize, usize, usize, usize, usize)> {
        self.inner.train.as_ref().map(|t| {
            let s = &t.corpus.stats;
            (
                s.lines,
                t.corpus.n_pairs(),
                s.empty,
                s.too_long,
                s.duplicates,
            )
        })
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let inner = &self.inner;
        // The file's default metric is the model's: `train` sets it, and a loaded model's
        // configuration takes its metric from the file.
        py.detach(|| {
            let m = inner.model.read().unwrap_or_else(|e| e.into_inner());
            m.save(&path)
        })
        .map_err(|e| model_err(e, &path))
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<PyModel> {
        let model = py
            .detach(|| Model::load(&path))
            .map_err(|e| model_err(e, &path))?;
        let legacy = Config::initial(
            model.meta.default_metric,
            coalign::pipeline::DEFAULT_THETA,
            SolverName::MaxTheta,
            true,
        )
        .finish(false, false)?;
        let cfg = Config::default_pipeline().finish(false, false)?;
        Ok(PyModel {
            inner: Arc::new(Inner {
                model: RwLock::new(model),
                cfg,
                legacy: Some(legacy),
                train: None,
                threads: 0,
                cache: Mutex::new(None),
                ulex: Mutex::new(None),
            }),
        })
    }

    /// Alignments of the training corpus, one entry per input line.
    #[pyo3(signature = (symmetrize=None, direction=None, metric=None, normalize=None,
                        solver=None, theta=None, candidates=None, src_fertility=None,
                        tgt_fertility=None, budget=None, penalty=None, alpha=None, lam=None,
                        lazy=None, weights=None, word_caps=None,
                        granularity=None, projection=None, hybrid=None, max_units=None,
                        unit_symmetrize=None, min_piece_chars=None, affix_cap=None, ext=None))]
    #[allow(clippy::too_many_arguments)]
    fn training_alignments(
        &self,
        py: Python<'_>,
        symmetrize: Option<&str>,
        direction: Option<&str>,
        metric: Option<&str>,
        normalize: Option<bool>,
        solver: Option<&str>,
        theta: Option<f64>,
        candidates: Option<&str>,
        src_fertility: Option<usize>,
        tgt_fertility: Option<usize>,
        budget: Option<f64>,
        penalty: Option<f64>,
        alpha: Option<f64>,
        lam: Option<f64>,
        lazy: Option<bool>,
        weights: Option<&str>,
        word_caps: Option<&str>,
        granularity: Option<&str>,
        projection: Option<&str>,
        hybrid: Option<&str>,
        max_units: Option<usize>,
        unit_symmetrize: Option<&str>,
        min_piece_chars: Option<usize>,
        affix_cap: Option<f64>,
        ext: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyAlignments> {
        let inner = &self.inner;
        if inner.train.is_none() {
            return Err(no_training_alignments());
        }
        let greedy = GreedyArgs {
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        };
        let (ext, extra) = parse_ext(ext)?;
        if !extra.is_empty() {
            return Err(PyTypeError::new_err(
                "fitness, stem, span and feedback_links options are options of align() and \
                 align_many()",
            ));
        }
        let cfg = inner
            .cfg
            .with_overrides(metric, normalize, solver, theta, &greedy, &ext)?;
        let args = UnitArgs::parse(
            granularity,
            projection,
            hybrid,
            max_units,
            unit_symmetrize,
            min_piece_chars,
            affix_cap,
        )?;
        let plan = py.detach(|| inner.plan(&args, &cfg))?;
        let sel = resolve_selection(
            plan.directions(&cfg),
            parse_selection(symmetrize, direction)?,
        )?;
        let slot = Mutex::new(None);
        run_interruptible(py, &slot, || {
            with_pool(inner.threads, || -> PyResult<PyAlignments> {
                let (al, tc) = inner.training_alignments(&cfg, &plan)?;
                let c = &tc.corpus;
                Ok(collect_lines(
                    &al,
                    sel,
                    c.n_lines(),
                    |k| c.pair_of_line(k),
                    |p| {
                        let (a, b) = c.pair(p);
                        (a.len(), b.len())
                    },
                ))
            })
            .map_err(PyRuntimeError::new_err)?
        })?
    }

    /// Write the training alignments to `path` in Pharaoh format.
    #[pyo3(signature = (path, symmetrize=None, direction=None, metric=None, normalize=None,
                        solver=None, theta=None, candidates=None, src_fertility=None,
                        tgt_fertility=None, budget=None, penalty=None, alpha=None, lam=None,
                        lazy=None, weights=None, word_caps=None,
                        granularity=None, projection=None, hybrid=None, max_units=None,
                        unit_symmetrize=None, min_piece_chars=None, affix_cap=None, ext=None))]
    #[allow(clippy::too_many_arguments)]
    fn write_training_alignments(
        &self,
        py: Python<'_>,
        path: PathBuf,
        symmetrize: Option<&str>,
        direction: Option<&str>,
        metric: Option<&str>,
        normalize: Option<bool>,
        solver: Option<&str>,
        theta: Option<f64>,
        candidates: Option<&str>,
        src_fertility: Option<usize>,
        tgt_fertility: Option<usize>,
        budget: Option<f64>,
        penalty: Option<f64>,
        alpha: Option<f64>,
        lam: Option<f64>,
        lazy: Option<bool>,
        weights: Option<&str>,
        word_caps: Option<&str>,
        granularity: Option<&str>,
        projection: Option<&str>,
        hybrid: Option<&str>,
        max_units: Option<usize>,
        unit_symmetrize: Option<&str>,
        min_piece_chars: Option<usize>,
        affix_cap: Option<f64>,
        ext: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let inner = &self.inner;
        if inner.train.is_none() {
            return Err(no_training_alignments());
        }
        let greedy = GreedyArgs {
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        };
        let (ext, extra) = parse_ext(ext)?;
        if !extra.is_empty() {
            return Err(PyTypeError::new_err(
                "fitness, stem, span and feedback_links options are options of align() and \
                 align_many()",
            ));
        }
        let cfg = inner
            .cfg
            .with_overrides(metric, normalize, solver, theta, &greedy, &ext)?;
        let args = UnitArgs::parse(
            granularity,
            projection,
            hybrid,
            max_units,
            unit_symmetrize,
            min_piece_chars,
            affix_cap,
        )?;
        let plan = py.detach(|| inner.plan(&args, &cfg))?;
        let sel = resolve_selection(
            plan.directions(&cfg),
            parse_selection(symmetrize, direction)?,
        )?;
        let slot = Mutex::new(None);
        run_interruptible(py, &slot, || {
            with_pool(inner.threads, || -> PyResult<()> {
                let (al, tc) = inner.training_alignments(&cfg, &plan)?;
                let c = &tc.corpus;
                let f = File::create(&path)
                    .map_err(|e| io_err(&e, format!("{}: {e}", path.display())))?;
                write_pharaoh(
                    BufWriter::with_capacity(1 << 20, f),
                    c.n_lines(),
                    |k| c.pair_of_line(k),
                    |p| {
                        let (a, b) = c.pair(p);
                        (a.len(), b.len())
                    },
                    &al,
                    sel,
                )
                .map_err(|e| io_err(&e, format!("{}: {e}", path.display())))
            })
            .map_err(PyRuntimeError::new_err)?
        })?
    }

    /// Align new sentence pairs (file paths or lists of sentences). Nothing is skipped.
    #[pyo3(signature = (src, tgt, symmetrize=None, direction=None, threads=0, metric=None,
                        normalize=None, solver=None, theta=None, candidates=None,
                        src_fertility=None, tgt_fertility=None, budget=None, penalty=None, alpha=None, lam=None,
                        lazy=None, weights=None, word_caps=None,
                        granularity=None, projection=None, hybrid=None, max_units=None,
                        unit_symmetrize=None, min_piece_chars=None, affix_cap=None, ext=None))]
    #[allow(clippy::too_many_arguments)]
    fn align_many(
        &self,
        py: Python<'_>,
        src: &Bound<'_, PyAny>,
        tgt: &Bound<'_, PyAny>,
        symmetrize: Option<&str>,
        direction: Option<&str>,
        threads: usize,
        metric: Option<&str>,
        normalize: Option<bool>,
        solver: Option<&str>,
        theta: Option<f64>,
        candidates: Option<&str>,
        src_fertility: Option<usize>,
        tgt_fertility: Option<usize>,
        budget: Option<f64>,
        penalty: Option<f64>,
        alpha: Option<f64>,
        lam: Option<f64>,
        lazy: Option<bool>,
        weights: Option<&str>,
        word_caps: Option<&str>,
        granularity: Option<&str>,
        projection: Option<&str>,
        hybrid: Option<&str>,
        max_units: Option<usize>,
        unit_symmetrize: Option<&str>,
        min_piece_chars: Option<usize>,
        affix_cap: Option<f64>,
        ext: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyAlignments> {
        let inner = &self.inner;
        let greedy = GreedyArgs {
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        };
        let (ext, extra) = parse_ext(ext)?;
        // A loaded model: the default pipeline (at word level) without link-selection
        // keywords; with any, the file's metric and Max-θ as the starting point (the CLI's
        // `align` rule).
        let given = symmetrize.is_some()
            || direction.is_some()
            || metric.is_some()
            || normalize.is_some()
            || solver.is_some()
            || theta.is_some()
            || greedy.any()
            || ext.any()
            || !extra.is_empty()
            || granularity.is_some()
            || projection.is_some()
            || hybrid.is_some()
            || max_units.is_some()
            || unit_symmetrize.is_some()
            || min_piece_chars.is_some()
            || affix_cap.is_some();
        let base = match (&inner.legacy, given) {
            (Some(l), true) => *l,
            _ => inner.cfg,
        };
        let granularity = match (&inner.legacy, given) {
            (Some(_), false) => Some("word"),
            _ => granularity,
        };
        let cfg = base.with_overrides(metric, normalize, solver, theta, &greedy, &ext)?;
        let args = UnitArgs::parse(
            granularity,
            projection,
            hybrid,
            max_units,
            unit_symmetrize,
            min_piece_chars,
            affix_cap,
        )?;
        let plan = py.detach(|| inner.plan(&args, &cfg))?;
        let sel = resolve_selection(
            plan.directions(&cfg),
            parse_selection(symmetrize, direction)?,
        )?;
        let (src, tgt) = (text_arg(src, "src")?, text_arg(tgt, "tgt")?);
        let slot = Mutex::new(None);
        run_interruptible(py, &slot, || {
            // Files are read here, inside the pool and without the interpreter lock.
            with_pool(threads, || -> PyResult<PyAlignments> {
                let (src, tgt) = (src.into_lines()?, tgt.into_lines()?);
                let (al, es, et) = inner.align_text(&cfg, &extra, &plan, src, tgt)?;
                let n = es.len();
                Ok(collect_lines(&al, sel, n, Some, |p| {
                    (es.sentence(p).len(), et.sentence(p).len())
                }))
            })
            .map_err(PyRuntimeError::new_err)?
        })?
    }
}

// ---------------------------------------------------------------------------------------------
// Training

#[pyfunction]
#[pyo3(signature = (src, tgt, threads, max_len, metric, theta, solver, normalize, progress=None,
                    granularity="word", count_mode="binary", bpe_min_freq=2, boundary="marked",
                    candidates=None, src_fertility=None, tgt_fertility=None, budget=None,
                    penalty=None, alpha=None, lam=None, lazy=None, weights=None,
                    word_caps=None, ext=None))]
#[allow(clippy::too_many_arguments)]
fn train(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    tgt: &Bound<'_, PyAny>,
    threads: usize,
    max_len: usize,
    metric: &str,
    theta: f64,
    solver: &str,
    normalize: bool,
    progress: Option<Py<PyAny>>,
    granularity: &str,
    count_mode: &str,
    bpe_min_freq: u64,
    boundary: &str,
    candidates: Option<&str>,
    src_fertility: Option<usize>,
    tgt_fertility: Option<usize>,
    budget: Option<f64>,
    penalty: Option<f64>,
    alpha: Option<f64>,
    lam: Option<f64>,
    lazy: Option<bool>,
    weights: Option<&str>,
    word_caps: Option<&str>,
    ext: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyModel> {
    if max_len > u16::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "max_len must be at most {}",
            u16::MAX
        )));
    }
    let (ext, extra) = parse_ext(ext)?;
    if !extra.is_empty() {
        return Err(PyTypeError::new_err(
            "fitness, stem, span and feedback_links options are options of align() and \
             align_many()",
        ));
    }
    let cfg = Config::initial(
        parse_metric(metric)?,
        check_theta(theta)?,
        SolverName::from_str(solver).map_err(PyValueError::new_err)?,
        normalize,
    )
    .with_overrides(
        None,
        None,
        None,
        None,
        &GreedyArgs {
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        },
        &ext,
    )?;
    let spec = UnitSpec::from_str(granularity).map_err(PyValueError::new_err)?;
    let count_mode = CountMode::from_str(count_mode).map_err(PyValueError::new_err)?;
    let bpe = BpeOptions {
        merges: 0,
        min_freq: bpe_min_freq,
        boundary: Boundary::from_str(boundary).map_err(PyValueError::new_err)?,
    };
    if spec.is_word() && count_mode != CountMode::Binary {
        return Err(PyValueError::new_err(
            "count_mode needs a unit granularity (words are counted in binary mode)",
        ));
    }
    let (src, tgt) = (text_arg(src, "src")?, text_arg(tgt, "tgt")?);
    if let (Text::Lines(a), Text::Lines(b)) = (&src, &tgt) {
        if a.len() != b.len() {
            return Err(PyValueError::new_err(format!(
                "source has {} sentences but target has {}",
                a.len(),
                b.len()
            )));
        }
    }
    let slot: Mutex<Option<PyErr>> = Mutex::new(None);
    // Progress events: (direction, phase, iteration, iterations, perplexity, seconds, message).
    let emit = |phase: &'static str, seconds: f64| {
        let Some(cb) = &progress else { return };
        Python::attach(|py| {
            let args = (
                None::<&str>,
                phase,
                0u32,
                0u32,
                f64::NAN,
                seconds,
                None::<&str>,
            );
            if let Err(e) = cb.call1(py, args) {
                slot.lock().unwrap().get_or_insert(e);
                cancel::request();
            }
        });
    };
    let ropts = ReadOptions {
        max_len,
        ..ReadOptions::default()
    };
    run_interruptible(py, &slot, || {
        with_pool(threads, || -> PyResult<PyModel> {
            let t0 = Instant::now();
            let tc = match (src, tgt) {
                (Text::File(a), Text::File(b)) => {
                    TrainingCorpus::from_files(&a, &b, &ropts).map_err(input_err)?
                }
                (a, b) => {
                    let (a, b) = (a.into_lines()?, b.into_lines()?);
                    TrainingCorpus::from_lines(&a, &b, &ropts).map_err(input_err)?
                }
            };
            if tc.corpus.n_pairs() == 0 {
                return Err(PyValueError::new_err(
                    "the corpus has no usable sentence pairs",
                ));
            }
            emit("read", t0.elapsed().as_secs_f64());
            cancel::check();
            let t0 = Instant::now();
            let mut model = Model::train(&tc, &ropts);
            model.meta.default_metric = if ext.default_pipeline {
                Metric::Mi
            } else {
                cfg.metric
            };
            emit("count", t0.elapsed().as_secs_f64());
            if !spec.is_word() {
                // As `coalign train --granularity` without --projection or --hybrid.
                cancel::check();
                let t0 = Instant::now();
                let (g, _) = Granularity::train_sides(&tc, spec, &bpe, count_mode)
                    .map_err(PyValueError::new_err)?;
                model.meta.default_granularity = g.name();
                model.meta.default_projection = Mode::Direct(Projection::AnyLink).label();
                model
                    .add_granularity(g)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                emit("units", t0.elapsed().as_secs_f64());
            }
            Ok(PyModel {
                inner: Arc::new(Inner {
                    model: RwLock::new(model),
                    cfg,
                    legacy: None,
                    train: Some(tc),
                    threads,
                    cache: Mutex::new(None),
                    ulex: Mutex::new(None),
                }),
            })
        })
        .map_err(PyRuntimeError::new_err)?
    })?
}

// ---------------------------------------------------------------------------------------------
// Span units (`coalign spans learn` / `spans apply`)

/// Learn word-level merges per side and write `OUTPUT.src.merges` and
/// `OUTPUT.tgt.merges`.
#[pyfunction]
#[pyo3(signature = (src, tgt, output, threads=0, merges=(1000, 1000), batch=0, min_count=2,
                    max_words=4, npmi=None, entropy=None, link_rate=None, links=None,
                    stem=None))]
#[allow(clippy::too_many_arguments)]
fn spans_learn(
    py: Python<'_>,
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    threads: usize,
    merges: (usize, usize),
    batch: usize,
    min_count: u64,
    max_words: usize,
    npmi: Option<f64>,
    entropy: Option<f64>,
    link_rate: Option<f64>,
    links: Option<PathBuf>,
    stem: Option<&str>,
) -> PyResult<()> {
    let stem = stem
        .map(StemRule::from_str)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let opts = LearnOptions {
        merges: 0,
        batch,
        min_count,
        max_words,
        npmi,
        entropy,
        link_rate,
    };
    let slot = Mutex::new(None);
    run_interruptible(py, &slot, || {
        with_pool(threads, || {
            driver::spans_learn(
                &src,
                &tgt,
                &output,
                merges,
                &opts,
                links.as_deref(),
                stem,
                &mut Silent,
            )
        })
        .map_err(PyRuntimeError::new_err)?
        .map_err(pyerr)
    })?
}

/// Write `OUTPUT.src` and `OUTPUT.tgt`: the texts with the merges of `merges` applied.
#[pyfunction]
#[pyo3(signature = (merges, src, tgt, output, threads=0, stem=None))]
fn spans_apply(
    py: Python<'_>,
    merges: String,
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    threads: usize,
    stem: Option<&str>,
) -> PyResult<()> {
    let stem = stem
        .map(StemRule::from_str)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let slot = Mutex::new(None);
    run_interruptible(py, &slot, || {
        with_pool(threads, || {
            driver::spans_apply(&merges, &src, &tgt, &output, stem)
        })
        .map_err(PyRuntimeError::new_err)?
        .map_err(pyerr)
    })?
}

// ---------------------------------------------------------------------------------------------
// Symmetrisation

/// Symmetrise directional alignments pair by pair. `lengths` are the `(source, target)` token
/// counts of each pair; `fwd` / `inv` hold links in `(source, target)` orientation.
#[pyfunction]
fn symmetrize_many(
    py: Python<'_>,
    lengths: Vec<(usize, usize)>,
    fwd: Vec<Links>,
    inv: Vec<Links>,
    method: &str,
) -> PyResult<Vec<Links>> {
    let method = Method::from_str(method).map_err(PyValueError::new_err)?;
    if fwd.len() != lengths.len() || inv.len() != lengths.len() {
        return Err(PyValueError::new_err(format!(
            "lengths, fwd and inv must have the same size ({}, {}, {})",
            lengths.len(),
            fwd.len(),
            inv.len()
        )));
    }
    for (k, ((l, m), (f, i))) in lengths.iter().zip(fwd.iter().zip(&inv)).enumerate() {
        for links in [f, i] {
            check_links(*l, *m, links)
                .map_err(|e| PyValueError::new_err(format!("pair {k}: {e}")))?;
        }
    }
    Ok(py.detach(|| {
        (0..lengths.len())
            .into_par_iter()
            .map_init(SymScratch::default, |s, k| {
                symmetrize_with(lengths[k].0, lengths[k].1, &fwd[k], &inv[k], method, s)
            })
            .collect()
    }))
}

/// The default pipeline as the keywords of `train`.
#[pyfunction]
fn default_pipeline(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = DEFAULT_PIPELINE;
    let out = PyDict::new(py);
    out.set_item("metric", d.metric.name())?;
    out.set_item("solver", "moore")?;
    out.set_item("theta", d.theta)?;
    out.set_item("normalize", true)?;
    out.set_item("diag_prior", d.diag_prior)?;
    out.set_item("first_token_select", format!("c:{}", d.first_hi))?;
    out.set_item(
        "feedback",
        match d.feedback {
            FeedbackScore::Lp => "lp".to_string(),
            FeedbackScore::Lpd(x) => format!("lpd:{x}"),
        },
    )?;
    out.set_item("fb_normalize", d.fb_normalize)?;
    out.set_item("token_select", format!("c:{}", d.hi))?;
    out.set_item("fb_theta", d.fb_theta)?;
    Ok(out)
}

/// Parse a Pharaoh alignment line.
#[pyfunction]
fn parse_pharaoh(line: &str) -> PyResult<Links> {
    swa_common::symmetrize::parse_pharaoh(line).map_err(PyValueError::new_err)
}

#[pymodule]
mod _core {
    use pyo3::prelude::*;

    #[pymodule_export]
    use super::default_pipeline;
    #[pymodule_export]
    use super::parse_pharaoh;
    #[pymodule_export]
    use super::spans_apply;
    #[pymodule_export]
    use super::spans_learn;
    #[pymodule_export]
    use super::symmetrize_many;
    #[pymodule_export]
    use super::train;
    #[pymodule_export]
    use super::AlignmentsIter;
    #[pymodule_export]
    use super::PyAlignments;
    #[pymodule_export]
    use super::PyModel;

    /// Version of the Rust core, from Cargo metadata.
    #[pyfunction]
    fn version() -> &'static str {
        coalign::version()
    }

    /// Default theta (the paper's 20 on its 0-100 scale).
    #[pymodule_export]
    const DEFAULT_THETA: f32 = coalign::pipeline::DEFAULT_THETA;
}
