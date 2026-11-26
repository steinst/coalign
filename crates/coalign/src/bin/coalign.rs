//! `coalign`: command line. `train`, `align` and `symmetrize` follow gizapp's command
//! line; `stats`, `count`, `assoc` and `candidates` are for inspection and
//! experiments; `segment` trains and applies subword segmenters.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use clap::parser::ValueSource;
use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use coalign::aggregate::{
    align_hybrid_many, candidates_hybrid_many, EvidenceSource, HybridProfile, HybridSpec,
};
use coalign::candidates::CandidateStrategy;
use coalign::cooc::{CoocCounts, CountMode, CountTimes};
use coalign::driver::{
    self, check_span_stem, cut, encode_files, feedback_counts, DefaultPipeline, Report, Round,
    RoundOptions, RoundOut, SolverOpts, SpanOptions, SpanSetting, Src, DEFAULT_PIPELINE,
};
use coalign::feedback::FeedbackScore;
use coalign::fitness::{FitnessSource, Learned, LogLinear, Term};
use coalign::input::TrainingCorpus;
use coalign::lexicon::{Lexicon, Prune};
use coalign::matrix::ScoreSource;
use coalign::metric::Metric;
use coalign::model_io::Model;
use coalign::pipeline::FlatLinks;
use coalign::pipeline::{
    candidates_many, relabel_alignments, write_pharaoh, write_scores_many, AlignConfig,
    AlignProfile, Alignments, Selection, SolverConfig, DEFAULT_THETA,
};
use coalign::project::Projection;
use coalign::resources::{self, BlockMode, DynSource, ResourceOptions, Resources};
use coalign::segment::{Boundary, BpeModel, BpeOptions, BpeTrainStats, Segmenter, UnitSpec};
use coalign::solve::greedy::{BlockGreedy, Weights, WordCapRule};
use coalign::solve::moore::{search_fallbacks, OracleGold, TokenSelect};
use coalign::solve::topk::TopKMode;
use coalign::solve::{Greedy, Ties};
use coalign::spans::{LearnOptions, Mwis};
use coalign::stems::StemRule;
use coalign::subword::{
    align_units_many, candidates_units_many, check_max_units, count_over_max_units,
    default_max_units, CorpusUnits, TextUnits, UnitAlignConfig, UnitFilter, UnitPairs, UnitProfile,
    UnitText,
};
use coalign::threads::with_threads;
use coalign::units::{Granularity, UnitBuf, UnitCorpus};
use swa_common::corpus::ReadOptions;
use swa_common::symmetrize::{check_links, format_pharaoh, parse_pharaoh, symmetrize, Method};

#[derive(Parser)]
#[command(name = "coalign", version, about = "Association-based word alignment")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Read a parallel corpus exactly as training would, and print what was read.
    Stats {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Skip pairs with a side longer than this.
        #[arg(long, default_value_t = 100)]
        max_len: usize,
    },
    /// Count sentence-level co-occurrences and print table size, count distribution, stage
    /// times and a fingerprint (equal fingerprints = identical counts).
    Count {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Skip pairs with a side longer than this.
        #[arg(long, default_value_t = 100)]
        max_len: usize,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
        /// Count units instead of words: word, identity, bpe:N (N merges per side), or SRC/TGT
        /// with a different segmenter per side (e.g. identity/bpe:8000).
        #[arg(short, long, default_value = "word")]
        granularity: UnitSpec,
        /// Unit counting mode: binary, max-occurrence or frequency.
        #[arg(long, default_value = "binary")]
        count_mode: CountMode,
        #[command(flatten)]
        bpe: BpeArgs,
        /// Also save a model holding the word counts and this granularity.
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Train or apply a subword segmenter.
    #[command(subcommand)]
    Segment(SegmentCmd),
    /// Span units (`spans.rs`): learn word-level merges (multiword units) per side,
    /// or write text with them applied.
    #[command(subcommand)]
    Spans(SpansCmd),
    /// Train on a parallel corpus and write alignments (and optionally save the model).
    ///
    /// With no link-selection option, the default pipeline aligns the
    /// training text and writes PREFIX.joint.pharaoh: 2D-normalised association with a diagonal
    /// prior, Moore's competitive linking with token selection C, one feedback round and Moore
    /// C again (its options are printed as `pipeline`). Any link-selection option (--solver,
    /// --theta, --metric, --feedback, -g, -s, ...) turns it off, and the options not given
    /// take the defaults below (Max-θ, θ 0.2, MI).
    ///
    /// Max-θ writes PREFIX.fwd.pharaoh, PREFIX.inv.pharaoh and PREFIX.<METHOD>.pharaoh for every
    /// -s (grow-diag-final-and when no -s is given; union is Max-θ's published result). Threshold-all and
    /// greedy write PREFIX.joint.pharaoh.
    Train {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Output prefix (alignments are written only when given).
        #[arg(short, long)]
        output: Option<String>,
        /// Symmetrisation to write (repeatable): intersection, union, grow-diag,
        /// grow-diag-final, grow-diag-final-and.
        #[arg(short, long = "symmetrize", value_name = "METHOD")]
        symmetrize: Vec<Method>,
        /// Save the trained model here.
        #[arg(long)]
        save: Option<PathBuf>,
        /// Skip pairs with a side longer than this.
        #[arg(long, default_value_t = 100)]
        max_len: usize,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
        #[command(flatten)]
        opts: AlignOpts,
        /// Unit counting mode with --granularity: binary, max-occurrence or frequency (only the
        /// dice metric is defined on frequency counts).
        #[arg(long, default_value = "binary")]
        count_mode: CountMode,
        #[command(flatten)]
        bpe: BpeArgs,
        #[command(flatten)]
        res: ResourceArgs,
        /// No progress or timing output.
        #[arg(short, long)]
        quiet: bool,
    },
    /// Glossary-only alignment (experiment E-G1): align SRC and TGT with the
    /// glossary matrix alone, no corpus statistics. Writes PREFIX.t<THETA>.pharaoh per --theta
    /// (Max-theta: grow-diag-final-and; greedy: competitive linking, caps 1/1).
    GlossaryAlign {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Output prefix.
        #[arg(short, long)]
        output: String,
        /// Thresholds on the 2D-normalised glossary matrix (comma-separated).
        #[arg(long, value_delimiter = ',', default_value = "0")]
        theta: Vec<f32>,
        /// max-theta or greedy.
        #[arg(long, default_value = "max-theta")]
        solver: String,
        /// Select on the raw glossary matrix (no 2D normalisation).
        #[arg(long)]
        raw: bool,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
        #[command(flatten)]
        res: ResourceArgs,
        /// No progress or timing output.
        #[arg(short, long)]
        quiet: bool,
    },
    /// Align new sentence pairs with a saved model (one output line per input line).
    ///
    /// With no link-selection option, the default pipeline (see `train --help`). Its feedback
    /// round counts the first pass's links over the text being aligned, so align a large text
    /// (such as the training corpus), or give --feedback-links and --feedback-corpus with the
    /// pipeline's options to count a training run's links instead.
    Align {
        /// Model written by `train --save`.
        model: PathBuf,
        src: PathBuf,
        tgt: PathBuf,
        /// Output file (default: standard output).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Symmetrisation (default: grow-diag-final-and for Max-θ).
        #[arg(
            short,
            long = "symmetrize",
            value_name = "METHOD",
            conflicts_with = "direction"
        )]
        symmetrize: Option<Method>,
        /// Write one direction instead: fwd, inv, or joint (joint solvers).
        #[arg(long)]
        direction: Option<Dir>,
        /// Instead of one output, write every output this solver has to
        /// PREFIX.<fwd|inv|METHOD|joint>.pharaoh (for experiments). With several --theta or
        /// --projection values, every combination goes to PREFIX.t<THETA>.<PROJECTION>.<...>.pharaoh
        /// (PROJECTION is `word` at word level).
        #[arg(long, value_name = "PREFIX", conflicts_with_all = ["output", "symmetrize", "direction"])]
        write_all: Option<String>,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
        #[command(flatten)]
        opts: AlignOpts,
        /// No timing output.
        #[arg(short, long)]
        quiet: bool,
    },
    /// Word classes (`classes.rs`): exchange clustering of each side's word
    /// types on the bigram counts of SRC and TGT (the training text), writing PREFIX.src.cls
    /// and PREFIX.tgt.cls (`word<TAB>class`, every word of the model's vocabularies) for
    /// `align --classes`.
    Classes {
        /// Model written by `train --save` (its vocabularies and word frequencies).
        model: PathBuf,
        src: PathBuf,
        tgt: PathBuf,
        /// Number of classes.
        #[arg(short, default_value_t = 64)]
        k: usize,
        /// Maximum number of exchange passes.
        #[arg(long, default_value_t = 10)]
        iters: usize,
        /// Output prefix.
        #[arg(short, long)]
        output: PathBuf,
        /// Worker threads (0 = all cores).
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        #[arg(short, long)]
        quiet: bool,
    },
    /// Symmetrise two directional Pharaoh alignment files.
    Symmetrize {
        /// Forward alignments (Pharaoh).
        fwd: PathBuf,
        /// Inverse alignments (Pharaoh, source-target orientation).
        inv: PathBuf,
        /// Source text (for sentence lengths).
        src: PathBuf,
        /// Target text.
        tgt: PathBuf,
        /// Method.
        #[arg(short, long, default_value = "grow-diag-final-and")]
        method: Method,
        /// Output file (default: standard output).
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Write the candidate set of each sentence pair as Pharaoh links (experiment E4: its recall
    /// against gold is the ceiling for any solver restricted to it). Top-k by default; any
    /// strategy of the greedy solver's --candidates with --strategy.
    Candidates {
        /// Model written by `train --save`.
        model: PathBuf,
        src: PathBuf,
        tgt: PathBuf,
        /// Candidates per row/column.
        #[arg(short, default_value_t = 1)]
        k: usize,
        /// row, col or union.
        #[arg(long, default_value = "union")]
        mode: TopKMode,
        /// Candidate strategy instead of -k/--mode: none, threshold:THETA, row:K, col:K,
        /// union:K or reciprocal.
        #[arg(long, value_name = "STRATEGY", conflicts_with_all = ["k", "mode"])]
        strategy: Option<CandidateStrategy>,
        /// Association metric (default: the model's).
        #[arg(short, long)]
        metric: Option<Metric>,
        /// Rank raw scores instead of 2D-normalised ones.
        #[arg(long)]
        raw: bool,
        /// Rank unit pairs of this granularity of the model and project the candidates to words
        /// by any-link (default: the model's default granularity).
        #[arg(short, long)]
        granularity: Option<UnitSpec>,
        /// Pairs with more units than this on a side use word-level candidates (1 to 65535).
        #[arg(long, value_parser = parse_max_units)]
        max_units: Option<usize>,
        /// Rank the word pairs of hybrid evidence (experiment C) with this configuration
        /// (see `align --hybrid`) instead of unit pairs.
        #[arg(long)]
        hybrid: Option<HybridSpec>,
        /// Rank word pairs by the feedback round's lp, lpd or lpd:D scores, counted from
        /// --feedback-links over --feedback-corpus (see `align --feedback`).
        #[arg(long, requires_all = ["feedback_links", "feedback_corpus"])]
        feedback: Option<FeedbackScore>,
        /// First-pass alignment (Pharaoh) of --feedback-corpus.
        #[arg(long, value_name = "PHARAOH")]
        feedback_links: Option<PathBuf>,
        /// The corpus (SRC TGT) that --feedback-links aligns.
        #[arg(long, num_args = 2, value_names = ["SRC", "TGT"])]
        feedback_corpus: Vec<PathBuf>,
        /// Write the scored matrix instead of candidates: every cell with a score > 0 as
        /// `i-j:SCORE` (0-based), one line per pair (error attribution, experiment E11; word
        /// and feedback matrices only).
        #[arg(long, conflicts_with_all = ["k", "mode", "strategy", "hybrid"])]
        scores: bool,
        /// Output file (default: standard output).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
    },
    /// Print the top-scoring target words for source words, with their raw counts (debugging).
    /// Takes `SRC TGT WORDS...` (counts from text) or, with `--model`, just `WORDS...`.
    Assoc {
        /// `SRC TGT WORDS...`, or `WORDS...` with --model.
        #[arg(required = true)]
        args: Vec<String>,
        /// Use a saved model instead of counting SRC and TGT.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Association metric: mi, mi-pos, dice, ppmi, llr-pos.
        #[arg(short, long, default_value = "mi")]
        metric: Metric,
        /// How many targets to show per word.
        #[arg(short = 'k', long, default_value_t = 10)]
        top: usize,
        /// Skip pairs with a side longer than this (text input only).
        #[arg(long, default_value_t = 100)]
        max_len: usize,
    },
}

#[derive(Subcommand)]
enum SegmentCmd {
    /// Learn BPE merges per side from the word-frequency lists of a parallel corpus (read as
    /// training reads it: duplicates weighted, over-long pairs skipped), and write
    /// PREFIX.src.bpe and PREFIX.tgt.bpe.
    Train {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Output prefix.
        #[arg(short, long)]
        output: String,
        /// Number of merges per side.
        #[arg(short = 'n', long, default_value_t = 8000)]
        merges: usize,
        #[command(flatten)]
        bpe: BpeArgs,
        /// Skip pairs with a side longer than this.
        #[arg(long, default_value_t = 100)]
        max_len: usize,
    },
    /// Segment text with learnt merges: every word becomes its pieces separated by spaces, the
    /// first piece of a word marked with ▁ (remove the spaces, then turn ▁ into a space, to get
    /// the input back).
    Apply {
        /// Merges written by `segment train`.
        codes: PathBuf,
        /// Input text (default: standard input).
        input: Option<PathBuf>,
        /// Output file (default: standard output).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Worker threads (0 = all cores).
        #[arg(short, long, default_value_t = 0)]
        threads: usize,
    },
}

#[derive(Subcommand)]
enum SpansCmd {
    /// Learn word-level merges per side (a BPE over adjacent words: the most frequent adjacent
    /// unit pairs that pass the cohesion filters are merged, in batches) and write
    /// PREFIX.src.merges and PREFIX.tgt.merges (`LEFT<TAB>RIGHT` per merge, units' words joined
    /// by ‿, then the statistics of the pair when it was merged).
    Learn {
        /// Source-language text, one sentence per line.
        src: PathBuf,
        /// Target-language text, line-aligned with SRC.
        tgt: PathBuf,
        /// Output prefix.
        #[arg(short, long)]
        output: String,
        /// Merges per side: N, or N_SRC,N_TGT.
        #[arg(short = 'n', long, value_delimiter = ',', default_value = "1000")]
        merges: Vec<usize>,
        /// Merges per batch (counts are recomputed after each; 0 = a tenth of the merges).
        #[arg(long, default_value_t = 0)]
        batch: usize,
        /// A pair must occur at least this often.
        #[arg(long, default_value_t = 2)]
        min_count: u64,
        /// A unit has at most this many words.
        #[arg(long, default_value_t = 4)]
        max_words: usize,
        /// Cohesion filter: internal NPMI of the pair at least this.
        #[arg(long)]
        npmi: Option<f64>,
        /// Cohesion filter: branching entropy (bits) before and after the pair at least this.
        #[arg(long)]
        entropy: Option<f64>,
        /// Cohesion filter: share of the pair's occurrences whose parts are linked to partners at
        /// most one position apart (needs --links) at least this.
        #[arg(long, requires = "links")]
        link_rate: Option<f64>,
        /// Word alignment of SRC–TGT (Pharaoh, one line per line) for --link-rate.
        #[arg(long)]
        links: Option<PathBuf>,
        /// Learn over stems (`first:N` or `last:N`, as `align --stem`): every token is replaced by
        /// its stem first, so the units are stem sequences (use the same rule in `spans apply`
        /// and `align --span-stem`).
        #[arg(long, value_name = "RULE")]
        stem: Option<StemRule>,
        /// Worker threads (0 = all cores).
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        #[arg(short, long)]
        quiet: bool,
    },
    /// Write SRC and TGT with the merges applied (one token per unit, its words joined by ‿)
    /// to OUTPUT.src and OUTPUT.tgt.
    Apply {
        /// Merges prefix (PREFIX.src.merges, PREFIX.tgt.merges).
        merges: String,
        src: PathBuf,
        tgt: PathBuf,
        /// Output prefix.
        #[arg(short, long)]
        output: String,
        /// Stem every token first (the rule of `spans learn --stem`).
        #[arg(long, value_name = "RULE")]
        stem: Option<StemRule>,
        /// Worker threads (0 = all cores).
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
    },
}

/// BPE training options.
/// Optional resources (glossary, BÍN lemmas). They add evidence to the passes and
/// never turn the default pipeline off.
#[derive(Args, Clone)]
struct ResourceArgs {
    /// Bilingual glossary (IS-EN_glossary.tsv of CLARIN-IS 20.500.12537/144).
    #[arg(long, value_name = "TSV", help_heading = "Resources")]
    glossary: Option<PathBuf>,
    /// The glossary language of the corpus's source side: en or is.
    #[arg(
        long,
        default_value = "en",
        value_name = "LANG",
        help_heading = "Resources"
    )]
    glossary_src: String,
    /// Glossary matching: surface, lemma (entries are lemmas; needs --bin / --en-rules for
    /// inflected forms) or both (lemma readings weighted --glossary-rho).
    #[arg(
        long,
        default_value = "both",
        value_name = "MODE",
        help_heading = "Resources"
    )]
    glossary_match: String,
    /// Weight of a lemma reading under --glossary-match both.
    #[arg(
        long,
        default_value_t = 0.5,
        value_name = "RHO",
        help_heading = "Resources"
    )]
    glossary_rho: f32,
    /// Glossary entry weight: uniform (1) or score (mean of the two directional scores).
    #[arg(
        long,
        default_value = "uniform",
        value_name = "W",
        help_heading = "Resources"
    )]
    glossary_weight: String,
    /// Multiword entries: none, bonus (blocks in the glossary matrix) or links (block
    /// candidates in a greedy second pass, --fb-solver greedy).
    #[arg(
        long,
        default_value = "none",
        value_name = "MODE",
        help_heading = "Resources"
    )]
    glossary_blocks: BlockMode,
    /// Glossary weight in the first pass (0: unused).
    #[arg(
        long,
        default_value_t = 0.0,
        value_name = "GAMMA",
        help_heading = "Resources"
    )]
    gloss: f64,
    /// Glossary weight in the second (feedback) pass (0: unused).
    #[arg(
        long,
        default_value_t = 0.0,
        value_name = "GAMMA",
        help_heading = "Resources"
    )]
    gloss2: f64,
    /// BÍN form list in Sigrún's format (SHsnid.csv, CC BY-SA 4.0; never stored).
    #[arg(long, value_name = "CSV", help_heading = "Resources")]
    bin: Option<PathBuf>,
    /// The side BÍN analyses: src or tgt.
    #[arg(
        long,
        default_value = "tgt",
        value_name = "SIDE",
        help_heading = "Resources"
    )]
    bin_side: String,
    /// English suffix rules for lemmas on the other side.
    #[arg(long, help_heading = "Resources")]
    en_rules: bool,
    /// Weight of lemma association (lemma-level counts) in the first pass (0: unused).
    #[arg(
        long,
        default_value_t = 0.0,
        value_name = "L",
        help_heading = "Resources"
    )]
    lemma: f64,
}

impl ResourceArgs {
    fn options(&self) -> Result<ResourceOptions, String> {
        let bin_tgt = match self.bin_side.as_str() {
            "tgt" => true,
            "src" => false,
            s => return Err(format!("--bin-side must be src or tgt, got {s:?}")),
        };
        let o = ResourceOptions {
            glossary: self.glossary.clone(),
            glossary_src: self.glossary_src.clone(),
            glossary_match: self.glossary_match.clone(),
            glossary_rho: self.glossary_rho,
            glossary_weight: self.glossary_weight.clone(),
            glossary_blocks: self.glossary_blocks,
            gloss: self.gloss,
            gloss2: self.gloss2,
            bin: self.bin.clone(),
            bin_tgt,
            en_rules: self.en_rules,
            lemma: self.lemma,
        };
        o.check()?;
        Ok(o)
    }
}

#[derive(Args, Clone, Copy)]
struct BpeArgs {
    /// Stop when the most frequent pair is rarer than this.
    #[arg(long, default_value_t = 2)]
    min_freq: u64,
    /// marked: a word-initial piece and the same string inside a word are different units;
    /// merged: one unit.
    #[arg(long, default_value = "marked")]
    boundary: Boundary,
}

impl BpeArgs {
    fn options(&self, merges: usize) -> BpeOptions {
        BpeOptions {
            merges,
            min_freq: self.min_freq,
            boundary: self.boundary,
        }
    }
}

/// One direction of output.
#[derive(Clone, Copy, ValueEnum)]
enum Dir {
    Fwd,
    Inv,
    Joint,
}

/// Link-selection algorithm.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SolverName {
    /// Row and column argmaxes above θ (the published method).
    MaxTheta,
    /// Every cell above θ.
    ThresholdAll,
    /// Greedy selection under fertility caps: repeatedly the best feasible
    /// candidate whose gain is > θ (modular objective: the gain is the score).
    Greedy,
    /// Moore (2005): type-level competitive linking on scores > θ, then token selection
    /// (--token-select).
    Moore,
}

impl From<SolverName> for driver::SolverName {
    fn from(s: SolverName) -> Self {
        match s {
            SolverName::MaxTheta => driver::SolverName::MaxTheta,
            SolverName::ThresholdAll => driver::SolverName::ThresholdAll,
            SolverName::Greedy => driver::SolverName::Greedy,
            SolverName::Moore => driver::SolverName::Moore,
        }
    }
}

/// Options shared by `train` and `align`.
#[derive(Args)]
struct AlignOpts {
    /// Association metric: mi, mi-pos, dice, ppmi, llr-pos (align: default the model's).
    #[arg(short, long)]
    metric: Option<Metric>,
    /// Threshold θ on the 0-1 scale (the paper's θ = 20 is 0.2); links need a score > θ
    /// (greedy: a marginal gain > θ, the minimum gain τ). `align --write-all` accepts a
    /// comma-separated list.
    #[arg(long, value_delimiter = ',', default_values_t = [DEFAULT_THETA])]
    theta: Vec<f32>,
    /// Link selection (max-theta when a link-selection option is given; with none, the
    /// default pipeline: see `train --help`).
    #[arg(long, value_enum, default_value = "max-theta")]
    solver: SolverName,
    /// Greedy: candidate links: none (every cell, the default), threshold:THETA
    /// (score >= THETA), row:K, col:K, union:K (top-k per row, column, or both) or reciprocal
    /// (best of its row and of its column).
    #[arg(long, value_name = "STRATEGY")]
    candidates: Option<CandidateStrategy>,
    /// Greedy: at most N links per source word (0 = no cap, the default).
    #[arg(long, value_name = "N")]
    src_fertility: Option<usize>,
    /// Greedy: at most N links per target word (default 1; 0 = no cap).
    #[arg(long, value_name = "N")]
    tgt_fertility: Option<usize>,
    /// Greedy: caps adaptive to the length ratio (experiment E7): each source word takes at
    /// most max(1, ceil(m/l)) links and each target word max(1, ceil(l/m)), instead of
    /// --src-fertility and --tgt-fertility.
    #[arg(long)]
    adaptive_caps: bool,
    /// Greedy: at most ceil(BETA (l + m) / 2) links per sentence pair (0 = no budget, the
    /// default).
    #[arg(long, value_name = "BETA")]
    budget: Option<f64>,
    /// Greedy: per-link penalty (maximise F(A) - PI |A|; the same links as --theta PI, 0 = none,
    /// the default).
    #[arg(long, value_name = "PI")]
    penalty: Option<f64>,
    /// Greedy: concavity of the submodular objective, 0 < ALPHA <= 1 (1 = modular, the
    /// default). Without --lambda the one-sided objective sum_i r_i^ALPHA (Lin and Bilmes 2011).
    #[arg(long, value_name = "ALPHA")]
    alpha: Option<f64>,
    /// Greedy: the symmetric objective LAMBDA sum_i r_i^ALPHA + (1 - LAMBDA) sum_j k_j^ALPHA,
    /// 0 <= LAMBDA <= 1 (default: the one-sided objective).
    #[arg(long = "lambda", value_name = "LAMBDA")]
    lambda: Option<f64>,
    /// Greedy: full greedy (recompute every gain at every step) instead of lazy evaluation;
    /// the same links, slower.
    #[arg(long)]
    full_greedy: bool,
    /// Greedy: weights: matrix (the 2D-normalised matrix, or raw scores with --raw; the
    /// default) or row (raw scores normalised per source row, R).
    #[arg(long, value_name = "WEIGHTS")]
    weights: Option<Weights>,
    /// Greedy: word-dependent target caps k_j from a first pass (2D-normalised Max-theta
    /// union at THETA_1, default 0.2): RULE[:THETA_K[:THETA_1]], RULE at-least (smallest b in
    /// 1..5 with p_b >= THETA_K) or printed (largest b with p_b <= THETA_K, the paper's text);
    /// THETA_K default 0.8. Word level, re-solve or hybrid only.
    #[arg(long, value_name = "RULE")]
    word_caps: Option<WordCapRule>,
    /// Skip 2D normalisation (select on raw association scores; θ is then in metric units).
    #[arg(long)]
    raw: bool,
    /// Keep the scores of source rows with at least this many entries in per-row hash tables
    /// (identical output; 4x faster alignment on en-fr large for ~320 MiB; 0 = off).
    #[arg(long, value_name = "MIN_ROW", default_value_t = coalign::matrix::DEFAULT_HASH_ROWS)]
    hash_rows: usize,
    /// Measure per-stage thread time inside alignment (fill, lookups, normalisation, solver).
    #[arg(long)]
    profile: bool,
    /// Align at this granularity (Architecture A): word, identity, bpe:N (N merges
    /// per side) or SRC/TGT per side (e.g. identity/bpe:8000). train: trains the segmenters and
    /// counts units (default word); align: one of the model's granularities (default: the
    /// model's default).
    #[arg(short, long)]
    granularity: Option<UnitSpec>,
    /// How unit links become word links: any-link, max-support, norm-support:TAU or
    /// coverage:KAPPA (default any-link, or the model's). `align --write-all` accepts a
    /// comma-separated list.
    #[arg(long, value_delimiter = ',')]
    projection: Vec<Projection>,
    /// Hybrid word + subword evidence (experiment C) instead of a projection:
    /// const:L (word weight L, subword 1 - L) or freq:K (word weight c/(c+K), c = the smaller
    /// word document frequency), optionally followed by :rank (rank scaling instead of max)
    /// and :max (block maximum instead of the mean of best unit matches). Needs a unit
    /// --granularity. `align --write-all` accepts a comma-separated list (and --projection
    /// values next to it).
    #[arg(long, value_delimiter = ',')]
    hybrid: Vec<HybridSpec>,
    /// Pairs with more units than this on a side are aligned at word level (default 4 x
    /// max_len, 400 for align; 1 to 65535).
    #[arg(long, value_parser = parse_max_units)]
    max_units: Option<usize>,
    /// Symmetrise unit links with this method before projecting (gives one joint alignment).
    #[arg(long, value_name = "METHOD")]
    unit_symmetrize: Option<Method>,
    /// Unit filter: drop units with fewer characters than this (1 = off).
    #[arg(long, default_value_t = 1)]
    min_piece_chars: usize,
    /// Unit filter: drop units occurring in more than this share of the training pairs.
    #[arg(long, value_name = "RHO")]
    affix_cap: Option<f64>,
    /// Unit filters: apply --min-piece-chars and --affix-cap to continuation pieces only
    /// (units without the word-initial mark; use with the marked boundary)
    #[arg(long)]
    filter_continuation: bool,
    /// Moore: token selection a (random), b (least non-monotonic, the default), c:HI (type
    /// linking down to HI, then non-monotonicity-preserving token linking down to θ) or oracle
    /// (needs --oracle). With --feedback it applies to the second pass; a Moore first pass
    /// uses A (the link counts are the same for A, B and the oracle).
    #[arg(long, value_name = "SEL")]
    token_select: Option<TokenSelect>,
    /// Feedback with a Moore first pass: its token selection (default a; the default pipeline
    /// uses c:HI, which links types down to HI and then tokens down to --theta).
    #[arg(long, value_name = "SEL")]
    first_token_select: Option<TokenSelect>,
    /// The diagonal prior exp(-K |i/l - j/m|) on every word-level pass (the first pass, the
    /// aggregated word matrix of a --hybrid one included, and, with --feedback, the second),
    /// applied to the scores before 2D normalisation and before any --fitness term (the same
    /// as --fitness diag:K on each pass). Not on the unit matrix of a --projection.
    #[arg(long, value_name = "K")]
    diag_prior: Option<f32>,
    /// Set by [`AlignOpts::apply_default`]: the options are the default pipeline's.
    #[arg(skip)]
    default_pipeline: bool,
    /// Moore B/C and --positional: partial alignments searched per sentence pair before the
    /// search completes greedily (default 20000).
    #[arg(long, value_name = "N")]
    max_states: Option<usize>,
    /// Moore oracle token selection (experiments): gold links (`sent i j S|P`, 1-based, as
    /// reads them); the k-th gold sentence is line ORACLE_OFFSET + k of the
    /// aligned text. Word level only.
    #[arg(long, value_name = "GOLD")]
    oracle: Option<PathBuf>,
    /// Line offset of the first --oracle sentence.
    #[arg(long, default_value_t = 0)]
    oracle_offset: usize,
    /// Set every association score below C to 0 after scoring (Moore's LLR >= 1 cut-off is
    /// `--metric llr-pos --raw --llr-cutoff 1`).
    #[arg(long, value_name = "C")]
    llr_cutoff: Option<f32>,
    /// Experiment E3: drop association pairs that co-occur in fewer than K sentence pairs
    /// (scores set to 0 after scoring, like --llr-cutoff).
    #[arg(long, value_name = "K", default_value_t = 0)]
    min_cooc: u32,
    /// Experiment E3: drop every association pair of a word that occurs in fewer than K
    /// sentence pairs.
    #[arg(long, value_name = "K", default_value_t = 0)]
    min_df: u32,
    /// Experiment E3: keep an association pair only if its score is among the K largest of its
    /// source word's or of its target word's (ties kept; 0 = no cap).
    #[arg(long, value_name = "K", default_value_t = 0)]
    top_partners: u32,
    /// Positional relabelling of the final links: permute tokens of the same word type so
    /// that non-monotonicity is minimal (Moore's idea after any solver).
    #[arg(long)]
    positional: bool,
    /// Max-θ: how equal maxima of a row or column are broken: positional (nearest the
    /// diagonal, then lowest index; the default) or first (lowest index, the
    /// published method and gizapp's).
    #[arg(long, default_value = "positional", value_name = "RULE")]
    ties: Ties,
    /// One feedback round (Moore's Methods 2/3): count the first pass's links over
    /// the aligned corpus, then realign at word level on lp (links/cooc), lpd (d = 0.9) or
    /// lpd:D. `align --write-all` accepts a comma-separated list.
    #[arg(long, value_delimiter = ',')]
    feedback: Vec<FeedbackScore>,
    /// Feedback: second-pass solver (default: --solver, with the same solver options).
    #[arg(long, value_enum)]
    fb_solver: Option<SolverName>,
    /// Feedback with a Moore second pass: its token selections (a, b, c:HI), instead of
    /// --token-select; `align --write-all` accepts a list (every selection × every --fb-theta,
    /// written as PREFIX.tθ.SCORE.sSEL.OUTPUT.pharaoh when there are several).
    #[arg(long, value_delimiter = ',', value_name = "SEL")]
    fb_token_select: Vec<TokenSelect>,
    /// Feedback: second-pass θ (default 0). `align --write-all` accepts a list.
    #[arg(long, value_delimiter = ',')]
    fb_theta: Vec<f32>,
    /// Feedback: second pass on raw LP scores (default: as the first pass).
    #[arg(long, conflicts_with = "fb_2d")]
    fb_raw: bool,
    /// Feedback: second pass on 2D-normalised LP scores (default: as the first pass).
    #[arg(long)]
    fb_2d: bool,
    /// Feedback: the first-pass output whose links are counted (default: the solver's default
    /// output: grow-diag-final-and for Max-θ, joint for joint solvers).
    #[arg(long, value_name = "OUTPUT")]
    fb_from: Option<Selection>,
    /// Feedback (align only): do not run a first pass; count the links of this Pharaoh file,
    /// the first-pass alignment of --feedback-corpus (e.g. `train -o` output).
    #[arg(long, value_name = "PHARAOH", requires = "feedback_corpus")]
    feedback_links: Option<PathBuf>,
    /// Feedback (align only): the corpus (SRC TGT) that --feedback-links aligns; pairs with a
    /// side longer than the model's max_len, or empty, are skipped as in training.
    #[arg(long, num_args = 2, value_names = ["SRC", "TGT"], requires = "feedback_links")]
    feedback_corpus: Vec<PathBuf>,
    /// Link-fitness terms (`fitness.rs`), applied in order to the word-level matrix
    /// of the final pass (the second pass with --feedback) before any solver and any 2D
    /// normalisation: backoff:B, mix:M (association beside LPd: the --metric lexicon,
    /// 2D-normalised), recip:B, hub:G, sinkhorn:N[:NU], diag:L, reldist:L (learned from the
    /// first-pass links, or --signal-links; needs --feedback), nbr:W, ortho:W, ctx:W, cls:W
    /// (needs --classes) and mdl:W (learned like reldist), agree:W (needs --vote-links).
    /// Align only.
    #[arg(long, value_delimiter = ',', value_name = "TERM")]
    fitness: Vec<Term>,
    /// Links (Pharaoh) over --feedback-corpus from which the learned fitness signals
    /// (reldist, ctx) are estimated, instead of the first-pass links (e.g. a Moore token
    /// selection C output, when the first pass uses token selection A). Align only.
    #[arg(long, value_name = "PHARAOH", requires = "feedback_links")]
    signal_links: Option<PathBuf>,
    /// Word classes for the `cls:W` fitness term: the two files `classes -o PREFIX` writes
    /// (PREFIX.src.cls PREFIX.tgt.cls). Align only.
    #[arg(long, num_args = 2, value_names = ["SRC_CLS", "TGT_CLS"])]
    classes: Vec<PathBuf>,
    /// Alignments (Pharaoh, one line per input line) of the text being aligned by other
    /// environments (directions, granularities, thresholds), for the `agree:W` fitness term.
    /// Align only.
    #[arg(long, value_delimiter = ',', value_name = "PHARAOH")]
    vote_links: Vec<PathBuf>,
    /// The combined log-linear fitness of the --feedback pass (`fitness.rs`
    /// `LogLinear`): `lpd:W,assoc:W,nbr:W,cls:W,ctx:W,mdl:W,pos:W[,floor:E]`, the weighted
    /// geometric mean of the features (each + floor), minus the floor. Adds
    /// `stem:W` (needs --stem), `fert:W`, `jump:W` (needs --classes) and `mdlr:W`. Align only.
    #[arg(long, value_name = "SPEC")]
    loglinear: Option<LogLinear>,
    /// Stem evidence for the `stem` feature of --loglinear (`stems.rs`): the
    /// feedback score counted over stem classes from the same first-pass links. `first:N`
    /// (the first N characters of the lower-cased word), `last:N`, or `bpe` (the first unit of
    /// the word in the model's subword granularity). Align only.
    #[arg(long, value_name = "RULE")]
    stem: Option<StemRule>,
    /// Frequency back-off of the `stem` feature: `λ S + (1 − λ) L` with `λ = K / (c + K)`, c
    /// the training frequency of the rarer word (without it, the feature is the stem score S).
    #[arg(long, value_name = "K", requires = "stem")]
    stem_k: Option<f64>,
    /// Stem safety: split a stem class whose forms' link distributions (over the partner
    /// side's stem classes) diverge by more than TAU (normalised Jensen–Shannon, in [0, 1]).
    #[arg(long, value_name = "TAU", requires = "stem")]
    stem_safe: Option<f64>,
    /// Links (Pharaoh) over --feedback-corpus for the stem-safety test (default: the links the
    /// other learned signals use).
    #[arg(long, value_name = "PHARAOH", requires_all = ["stem_safe", "feedback_links"])]
    stem_safe_links: Option<PathBuf>,
    /// Span units (`spans.rs`): merges PREFIX.src.merges and PREFIX.tgt.merges
    /// (`spans learn`). The --feedback pass's links compete with span links (pairs of units, at
    /// least one with several words, scored like the feedback pass from --span-links) as a
    /// maximum-weight independent set; the output is the selected links projected to words.
    /// Align only.
    #[arg(long, value_name = "PREFIX", requires_all = ["span_links", "feedback_links"])]
    spans: Option<String>,
    /// Unit links over --feedback-corpus segmented with --spans (Pharaoh, one line per corpus
    /// line, unit positions), e.g. a unit-level alignment of `spans apply` text; with
    /// --span-from-words, word links over the corpus, mapped to the units containing them.
    #[arg(long, value_name = "PHARAOH", requires = "spans")]
    span_links: Option<PathBuf>,
    /// --span-links holds word positions (map each link to the units containing its words).
    #[arg(long, requires = "spans")]
    span_from_words: bool,
    /// Span candidates need a score above this. A comma-separated list with --write-all.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    span_theta: Vec<f64>,
    /// Weight γ of a span candidate: γ × its score (word links weigh their fitness). A
    /// comma-separated list with --write-all.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    span_weight: Vec<f64>,
    /// Maximum-weight independent set solver: exact (branch and bound; components above
    /// --span-exact-max candidates fall back to greedy), greedy or replicator. A
    /// comma-separated list with --write-all.
    #[arg(long, value_delimiter = ',', default_value = "greedy")]
    span_solver: Vec<Mwis>,
    /// Largest conflict component the exact solver takes (at most 64).
    #[arg(long, default_value_t = 24)]
    span_exact_max: usize,
    /// Print, per span setting, the selected weight, span links and solver counters to
    /// standard error (even with -q).
    #[arg(long, requires = "spans")]
    span_stats: bool,
    /// Write the surviving links at the unit level (selected span links, and word links between
    /// single-word units; unit positions of the aligned text segmented with --spans) to this
    /// file, for the next generation's --span-links. One span setting and one --fb-theta only.
    #[arg(long, value_name = "PHARAOH", requires = "spans")]
    span_unit_output: Option<PathBuf>,
    /// The --spans merges are over stems (`spans learn --stem RULE`): words are stemmed with
    /// RULE before they are segmented into units.
    #[arg(long, value_name = "RULE", requires = "spans")]
    span_stem: Option<StemRule>,
    /// NULL weight ν: a word left unlinked by the --feedback pass costs ν when a span link
    /// claims it (a span must beat leaving its new words unaligned). A comma-separated list with
    /// --write-all; 0 (the default) is no gate.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    span_null: Vec<f64>,
}

impl AlignOpts {
    /// The solvers this run uses: the first pass, and the second pass with --feedback.
    fn used_solvers(&self) -> Vec<SolverName> {
        let mut v = vec![self.solver];
        if !self.feedback.is_empty() {
            v.push(self.fb_solver.unwrap_or(self.solver));
        }
        v
    }

    /// Check option combinations that do not depend on θ.
    fn check_options(&self) -> Result<(), String> {
        let greedy_opt = self.candidates.is_some()
            || self.src_fertility.is_some()
            || self.tgt_fertility.is_some()
            || self.budget.is_some()
            || self.penalty.is_some()
            || self.alpha.is_some()
            || self.lambda.is_some()
            || self.full_greedy
            || self.weights.is_some()
            || self.word_caps.is_some()
            || self.adaptive_caps;
        let used = self.used_solvers();
        if greedy_opt && !used.contains(&SolverName::Greedy) {
            return Err(
                "--candidates, --src-fertility, --tgt-fertility, --budget, --penalty, \
                 --alpha, --lambda, --full-greedy, --weights and --word-caps need --solver \
                 greedy (or --fb-solver greedy)"
                    .into(),
            );
        }
        if self.token_select.is_some() && !used.contains(&SolverName::Moore) {
            return Err("--token-select needs --solver moore (or --fb-solver moore)".into());
        }
        if let Some(sel) = self.first_token_select {
            if self.feedback.is_empty() || self.solver != SolverName::Moore {
                return Err("--first-token-select needs --solver moore and --feedback".into());
            }
            if sel == TokenSelect::Oracle {
                return Err("--first-token-select takes a, b or c:HI".into());
            }
        }
        if let Some(k) = self.diag_prior {
            if !(k.is_finite() && k >= 0.0) {
                return Err(format!("--diag-prior must be finite and >= 0, got {k}"));
            }
        }
        let oracle_sel = self.token_select == Some(TokenSelect::Oracle);
        if oracle_sel != self.oracle.is_some() {
            return Err("--token-select oracle and --oracle GOLD go together".into());
        }
        if !self.fb_token_select.is_empty() {
            if self.fb_solver.unwrap_or(self.solver) != SolverName::Moore {
                return Err("--fb-token-select needs a Moore second pass".into());
            }
            if self.fb_token_select.contains(&TokenSelect::Oracle) {
                return Err(
                    "--fb-token-select takes a, b or c:HI (use --token-select oracle)".into(),
                );
            }
        }
        let fb_opt = self.fb_solver.is_some()
            || !self.fb_token_select.is_empty()
            || !self.fb_theta.is_empty()
            || self.fb_raw
            || self.fb_2d
            || self.fb_from.is_some()
            || self.feedback_links.is_some();
        if fb_opt && self.feedback.is_empty() {
            return Err(
                "--fb-solver, --fb-token-select, --fb-theta, --fb-raw, --fb-2d, --fb-from and \
                 --feedback-links need --feedback"
                    .into(),
            );
        }
        if let Some(c) = self.llr_cutoff {
            if !(c.is_finite() && c >= 0.0) {
                return Err(format!("--llr-cutoff must be finite and >= 0, got {c}"));
            }
        }
        if self.max_states == Some(0) {
            return Err("--max-states must be at least 1".into());
        }
        Ok(())
    }

    /// The E3 pruning of the association scores.
    fn prune(&self) -> Prune {
        Prune {
            min_cooc: self.min_cooc,
            min_df: self.min_df,
            top_k: self.top_partners,
        }
    }

    /// Search limit of Moore B/C and of --positional.
    fn max_states(&self) -> usize {
        self.solver_opts().max_states()
    }

    /// The solver options, as the library takes them.
    fn solver_opts(&self) -> SolverOpts {
        SolverOpts {
            solver: self.solver.into(),
            candidates: self.candidates,
            src_fertility: self.src_fertility,
            tgt_fertility: self.tgt_fertility,
            adaptive_caps: self.adaptive_caps,
            budget: self.budget,
            penalty: self.penalty,
            alpha: self.alpha,
            lambda: self.lambda,
            full_greedy: self.full_greedy,
            weights: self.weights,
            word_caps: self.word_caps,
            raw: self.raw,
            token_select: self.token_select,
            max_states: self.max_states,
            ties: self.ties,
            fb_solver: self.fb_solver.map(Into::into),
            fb_normalize: if self.fb_raw {
                Some(false)
            } else if self.fb_2d {
                Some(true)
            } else {
                None
            },
            first_token_select: self.first_token_select,
            diag_prior: self.diag_prior,
        }
    }

    /// Set the default pipeline: used when no link-selection option is given.
    fn apply_default(&mut self, d: &DefaultPipeline) {
        self.default_pipeline = true;
        self.granularity = Some(UnitSpec::WORD);
        self.metric = Some(d.metric);
        self.diag_prior = Some(d.diag_prior);
        self.solver = SolverName::Moore;
        self.first_token_select = Some(TokenSelect::C { hi: d.first_hi });
        self.theta = vec![d.theta];
        self.feedback = vec![d.feedback];
        self.fb_2d = d.fb_normalize;
        self.fb_raw = !d.fb_normalize;
        self.token_select = Some(TokenSelect::C { hi: d.hi });
        self.fb_theta = vec![d.fb_theta];
    }

    /// The solver's θ checked as the command line words it.
    fn check_theta(theta: f32) -> Result<(), String> {
        if !(theta.is_finite() && theta >= 0.0) {
            return Err(format!("--theta must be a finite number >= 0, got {theta}"));
        }
        Ok(())
    }

    /// The (first-pass) configuration for one θ.
    fn config_for(&self, theta: f32) -> Result<AlignConfig, String> {
        self.check_options()?;
        Self::check_theta(theta)?;
        self.solver_opts().config_for(theta)
    }

    /// The first pass of a feedback run: as [`AlignOpts::config`], except that a Moore first
    /// pass is Method 1 with token selection A: --token-select applies to the second pass
    /// (Moore's 3B/3C select tokens in the last pass), and the link counts are per type pair,
    /// which A, B and the oracle share (A is the cheapest).
    fn first_pass_config(&self) -> Result<AlignConfig, String> {
        match self.theta.as_slice() {
            [t] => {
                self.check_options()?;
                Self::check_theta(*t)?;
                self.solver_opts().first_pass_config_for(*t)
            }
            _ => Err("give one --theta value (lists are for align --write-all)".into()),
        }
    }

    /// Second-pass configurations of a feedback run, one per --fb-theta.
    fn fb_configs(&self) -> Result<Vec<AlignConfig>, String> {
        self.check_options()?;
        let thetas = if self.fb_theta.is_empty() {
            vec![0.0]
        } else {
            self.fb_theta.clone()
        };
        let sels: Vec<Option<TokenSelect>> = if self.fb_token_select.is_empty() {
            vec![None]
        } else {
            self.fb_token_select.iter().map(|&x| Some(x)).collect()
        };
        let so = self.solver_opts();
        let mut out = Vec::new();
        for sel in sels {
            for &t in &thetas {
                Self::check_theta(t)?;
                out.push(so.fb_config_for(t, sel)?);
            }
        }
        Ok(out)
    }

    /// The configuration, for a single θ.
    fn config(&self) -> Result<AlignConfig, String> {
        match self.theta.as_slice() {
            [t] => self.config_for(*t),
            _ => Err("give one --theta value (lists are for align --write-all)".into()),
        }
    }

    /// Every θ, checked.
    fn configs(&self) -> Result<Vec<AlignConfig>, String> {
        self.theta.iter().map(|&t| self.config_for(t)).collect()
    }

    /// The feedback round's options, as the library takes them.
    fn round_options(&self) -> Result<RoundOptions, String> {
        let spans = match &self.spans {
            Some(prefix) => {
                let mut set = Vec::new();
                for &solver in &self.span_solver {
                    for &g in &self.span_weight {
                        for &th in &self.span_theta {
                            for &nu in &self.span_null {
                                set.push((solver, g, th, nu));
                            }
                        }
                    }
                }
                Some(SpanOptions {
                    merges: prefix.clone(),
                    links: self
                        .span_links
                        .clone()
                        .ok_or("--spans needs --span-links")?,
                    from_words: self.span_from_words,
                    stem: self.span_stem,
                    set,
                    exact_max: self.span_exact_max,
                    want_units: self.span_unit_output.is_some(),
                })
            }
            None => None,
        };
        Ok(RoundOptions {
            hash_rows: self.hash_rows,
            diag_prior: self.diag_prior,
            profile: self.profile,
            llr_cutoff: self.llr_cutoff,
            prune: self.prune(),
            fb_from: self.fb_from,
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

    fn filter(&self) -> Result<UnitFilter, String> {
        if let Some(r) = self.affix_cap {
            if !(r.is_finite() && r > 0.0) {
                return Err(format!("--affix-cap must be a number > 0, got {r}"));
            }
        }
        Ok(UnitFilter {
            min_chars: self.min_piece_chars,
            affix_cap: self.affix_cap,
            continuation_only: self.filter_continuation,
        })
    }

    /// Unit options that only make sense at unit level.
    fn check_word_level(&self) -> Result<(), String> {
        if !self.projection.is_empty()
            || !self.hybrid.is_empty()
            || self.max_units.is_some()
            || self.unit_symmetrize.is_some()
            || !self.filter()?.is_off()
        {
            return Err(
                "--projection, --hybrid, --max-units, --unit-symmetrize, --min-piece-chars \
                        and --affix-cap need a unit --granularity"
                    .into(),
            );
        }
        Ok(())
    }
}

/// How unit evidence becomes word links: a projection of unit links (Architecture A, incl.
/// re-solve) or hybrid evidence (Architecture B).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Direct(Projection),
    Hybrid(HybridSpec),
}

impl Mode {
    /// The name in file names and in the model's `default_projection`.
    fn label(&self) -> String {
        match self {
            Mode::Direct(p) => p.to_string(),
            Mode::Hybrid(h) => format!("hybrid:{h}"),
        }
    }

    /// Parse a model's `default_projection`.
    fn parse(s: &str) -> Result<Mode, String> {
        match s.strip_prefix("hybrid:") {
            Some(h) => h.parse().map(Mode::Hybrid),
            None => s.parse().map(Mode::Direct),
        }
    }
}

/// Stage timings, printed to standard error as `time\tSTAGE\tSECONDS` unless quiet.
struct Timer {
    quiet: bool,
    t: Instant,
}

impl Timer {
    fn new(quiet: bool) -> Self {
        Timer {
            quiet,
            t: Instant::now(),
        }
    }
}

impl Report for Timer {
    fn lap(&mut self, stage: &str) {
        if !self.quiet {
            eprintln!("time\t{stage}\t{:.3}", self.t.elapsed().as_secs_f64());
        }
        self.t = Instant::now();
    }
    fn info(&self, key: &str, value: &dyn std::fmt::Display) {
        info(self.quiet, key, value);
    }
    fn profile(&mut self, p: &AlignProfile, wall_s: f64) {
        report_profile(p, wall_s);
    }
}

/// `--max-units`: a cap in the supported range (review B4).
fn parse_max_units(s: &str) -> Result<usize, String> {
    let n: usize = s.parse().map_err(|e| format!("{e}"))?;
    check_max_units(n)?;
    Ok(n)
}

fn info(quiet: bool, key: &str, value: impl std::fmt::Display) {
    if !quiet {
        eprintln!("{key}\t{value}");
    }
}

fn report_profile(p: &AlignProfile, wall_s: f64) {
    let ms = |ns: u64| ns as f64 / 1e6;
    let total = p.total_ns().max(1) as f64;
    let pct = |ns: u64| 100.0 * ns as f64 / total;
    eprintln!("profile\tpairs\t{}\tcells\t{}", p.pairs, p.cells);
    eprintln!(
        "profile\tlookups\t{}\t{:.1} ns/lookup",
        p.lookups,
        p.lookup_ns as f64 / p.lookups.max(1) as f64
    );
    eprintln!("profile\tthread_ms\tfill {:.0} ({:.1}%)\tof which lookups {:.0} ({:.1}%)\tnormalize {:.0} ({:.1}%)\tsolve {:.0} ({:.1}%)",
        ms(p.fill_ns), pct(p.fill_ns), ms(p.lookup_ns), pct(p.lookup_ns),
        ms(p.normalize_ns), pct(p.normalize_ns), ms(p.solve_ns), pct(p.solve_ns));
    eprintln!(
        "profile\tper_pair_us\t{:.2}\tpairs_per_s_wall\t{:.0}",
        total / 1e3 / p.pairs.max(1) as f64,
        p.pairs as f64 / wall_s.max(1e-9)
    );
}

/// Gold links for Moore's oracle: the k-th gold sentence (in order of first appearance, as
/// reads them) belongs to line `offset + k` of the aligned text.
fn load_oracle<'a>(
    path: &Path,
    offset: usize,
    n_lines: usize,
    line_pair: impl Fn(usize) -> Option<(&'a [u32], &'a [u32])>,
) -> Result<Arc<OracleGold>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut order: Vec<&str> = Vec::new();
    type SurePossible = (Vec<(u16, u16)>, Vec<(u16, u16)>);
    let mut links: std::collections::HashMap<&str, SurePossible> = std::collections::HashMap::new();
    for (k, line) in text.lines().enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        let bad = || format!("{} line {}: bad gold line", path.display(), k + 1);
        if parts.len() < 4 || !matches!(parts[3], "S" | "P") {
            return Err(bad());
        }
        let (i, j): (usize, usize) = (
            parts[1].parse().map_err(|_| bad())?,
            parts[2].parse().map_err(|_| bad())?,
        );
        let e = links.entry(parts[0]).or_insert_with(|| {
            order.push(parts[0]);
            (Vec::new(), Vec::new())
        });
        if i == 0 || j == 0 || i > u16::MAX as usize || j > u16::MAX as usize {
            continue;
        }
        let l = ((i - 1) as u16, (j - 1) as u16);
        if parts[3] == "S" {
            e.0.push(l);
        } else {
            e.1.push(l);
        }
    }
    let mut gold = OracleGold::default();
    for (k, sid) in order.iter().enumerate() {
        // A line beyond the corpus is an error; an in-range line the corpus skipped is not.
        let line = offset.checked_add(k).filter(|&l| l < n_lines).ok_or_else(|| {
            format!(
                "{}: sentence {sid} maps to line {} (--oracle-offset {offset}) beyond the {n_lines} lines of the corpus",
                path.display(),
                offset.saturating_add(k).saturating_add(1)
            )
        })?;
        let Some((src, tgt)) = line_pair(line) else {
            continue;
        };
        let (mut sure, mut poss) = links.remove(sid).expect("every sentence has an entry");
        if let Some(&(i, j)) = sure
            .iter()
            .chain(&poss)
            .find(|&&(i, j)| i as usize >= src.len() || j as usize >= tgt.len())
        {
            return Err(format!(
                "{}: sentence {sid} has link {}-{} beyond line {} ({} x {} tokens)",
                path.display(),
                i + 1,
                j + 1,
                line + 1,
                src.len(),
                tgt.len()
            ));
        }
        sure.sort_unstable();
        sure.dedup();
        poss.sort_unstable();
        poss.dedup();
        gold.insert(src, tgt, sure, poss);
    }
    Ok(Arc::new(gold))
}

/// Report B/C searches that hit --max-states since `before`.
fn report_fallbacks(quiet: bool, before: u64) {
    let n = search_fallbacks() - before;
    if n > 0 {
        info(quiet, "search_fallbacks", n);
    }
}

/// Hash rows for the word lexicon of word-level fallbacks: the hash tables pay for themselves
/// only over many pairs, and the output is the
/// same either way, so a few fallback pairs use the plain lexicon.
fn fallback_hash_rows(fallbacks: usize, hash_rows: usize) -> usize {
    if fallbacks >= 10_000 {
        hash_rows
    } else {
        0
    }
}

/// Unit-matrix cells per pair: mean and 95th percentile.
fn unit_cells(pairs: &impl UnitPairs) -> (f64, u64) {
    let mut cells: Vec<u64> = {
        use rayon::prelude::*;
        (0..pairs.len())
            .into_par_iter()
            .map_init(
                || (UnitBuf::default(), UnitBuf::default()),
                |(a, b), p| {
                    let (s, t) = pairs.units(p, a, b);
                    (s.len() * t.len()) as u64
                },
            )
            .collect()
    };
    if cells.is_empty() {
        return (0.0, 0);
    }
    let mean = cells.iter().sum::<u64>() as f64 / cells.len() as f64;
    cells.sort_unstable();
    let p95 = cells[((cells.len() as f64 * 0.95).ceil() as usize).clamp(1, cells.len()) - 1];
    (mean, p95)
}

/// Run unit-level alignment with timing, the fallback count and the optional profile report.
fn run_units<U: ScoreSource, W: ScoreSource>(
    pairs: &impl UnitPairs,
    ulex: &U,
    wlex: Option<&W>,
    cfg: &UnitAlignConfig,
    profile: bool,
    timer: &mut Timer,
) -> Alignments {
    let t0 = Instant::now();
    let (al, st, prof) = align_units_many(pairs, ulex, wlex, cfg, profile);
    let wall = t0.elapsed().as_secs_f64();
    timer.lap("align");
    info(timer.quiet, "word_level_fallbacks", st.fallbacks);
    if let Some(p) = prof {
        report_unit_profile(&p, wall, pairs);
    }
    al
}

/// Run hybrid alignment (experiment C) with timing, the fallback count and the profile.
#[allow(clippy::too_many_arguments)]
fn run_hybrid<'a>(
    pairs: &impl UnitPairs,
    spec: &HybridSpec,
    wlex: &'a Src,
    ulex: &'a Src,
    df: (&'a [u32], &'a [u32]),
    post: &[Term],
    extras: Vec<(Box<dyn EvidenceSource + 'a>, f64)>,
    cfg: &AlignConfig,
    max_units: usize,
    profile: bool,
    timer: &mut Timer,
) -> Result<Alignments, String> {
    let agg = resources::add_extras(spec.aggregator(wlex, ulex, df.0, df.1), extras)?
        .with_post(post.to_vec());
    let t0 = Instant::now();
    let (al, st, prof) = align_hybrid_many(pairs, &agg, cfg, max_units, profile);
    let wall = t0.elapsed().as_secs_f64();
    timer.lap("align");
    info(timer.quiet, "word_level_fallbacks", st.fallbacks);
    if let Some(p) = prof {
        report_hybrid_profile(&p, wall, pairs);
    }
    Ok(al)
}

fn report_hybrid_profile(p: &HybridProfile, wall_s: f64, pairs: &impl UnitPairs) {
    report_profile(&p.base, wall_s);
    eprintln!(
        "profile\tevidence_ms\t{:.0} (sources, scaling, combination; inside fill)\tunit_cells\t{}",
        p.base.fill_ns as f64 / 1e6,
        p.unit_cells
    );
    let (mean, p95) = unit_cells(pairs);
    eprintln!("profile\tunit_cells_per_pair\tmean {mean:.1}\tp95 {p95}");
}

fn report_unit_profile(p: &UnitProfile, wall_s: f64, pairs: &impl UnitPairs) {
    report_profile(&p.base, wall_s);
    let total = (p.base.total_ns() + p.project_ns).max(1) as f64;
    eprintln!(
        "profile\tproject_ms\t{:.0} ({:.1}% of fill+normalize+solve+project)\tunit_links\t{}",
        p.project_ns as f64 / 1e6,
        100.0 * p.project_ns as f64 / total,
        p.unit_links
    );
    let (mean, p95) = unit_cells(pairs);
    eprintln!("profile\tunit_cells_per_pair\tmean {mean:.1}\tp95 {p95}");
}

fn create(path: &Path) -> Result<BufWriter<File>, String> {
    File::create(path)
        .map(|f| BufWriter::with_capacity(1 << 20, f))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The single projection or hybrid configuration given (any-link when none is).
fn one_mode(opts: &AlignOpts) -> Result<Mode, String> {
    match (opts.projection.as_slice(), opts.hybrid.as_slice()) {
        ([], []) => Ok(Mode::Direct(Projection::AnyLink)),
        ([p], []) => Ok(Mode::Direct(*p)),
        ([], [h]) => Ok(Mode::Hybrid(*h)),
        _ => Err("give one --projection or one --hybrid (lists are for align --write-all)".into()),
    }
}

/// Split a granularity into its unit lexicon (scored for `metric`, unit filter applied) and the
/// rest.
fn unit_lexicon(
    g: Granularity,
    metric: Metric,
    filter: &UnitFilter,
    quiet: bool,
) -> Result<(Lexicon, Granularity), String> {
    let empty = Arc::new(
        CoocCounts::from_parts(0, vec![0; 2], vec![0; 2], vec![0; 3], vec![], vec![])
            .expect("an empty table is valid"),
    );
    let mut g = g;
    let counts = std::mem::replace(&mut g.counts, empty);
    let (lex, (ds, dt)) = coalign::subword::unit_lexicon(counts, &g.src, &g.tgt, metric, filter)?;
    if !filter.is_off() {
        info(quiet, "units_filtered", format!("src {ds} tgt {dt}"));
    }
    Ok((lex, g))
}

/// Output selections of `train` for a result with `dirs`.
fn train_selections(
    dirs: coalign::solve::Directions,
    symmetrize: &[Method],
    what: &str,
) -> Result<Vec<Selection>, String> {
    Ok(match dirs {
        coalign::solve::Directions::Both => {
            let mut v = vec![Selection::Fwd, Selection::Inv];
            if symmetrize.is_empty() {
                v.push(Selection::Sym(Method::GrowDiagFinalAnd));
            }
            v.extend(symmetrize.iter().map(|&m| Selection::Sym(m)));
            v
        }
        coalign::solve::Directions::Joint => {
            if !symmetrize.is_empty() {
                return Err(format!(
                    "{what} produces one joint alignment; -s does not apply"
                ));
            }
            vec![Selection::Joint]
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn train_cmd(
    src: PathBuf,
    tgt: PathBuf,
    output: Option<String>,
    symmetrize: Vec<Method>,
    save: Option<PathBuf>,
    max_len: usize,
    threads: usize,
    opts: AlignOpts,
    count_mode: CountMode,
    bpe: BpeArgs,
    res_opts: ResourceOptions,
    quiet: bool,
) -> Result<(), String> {
    if output.is_none() && save.is_none() {
        return Err("nothing to do: give -o PREFIX (alignments) and/or --save MODEL".into());
    }
    if max_len > u16::MAX as usize {
        return Err(format!("--max-len must be at most {}", u16::MAX));
    }
    let fb = !opts.feedback.is_empty();
    if !opts.fitness.is_empty() {
        return Err("--fitness is for align (for now)".into());
    }
    if opts.feedback_links.is_some()
        || opts.loglinear.is_some()
        || opts.signal_links.is_some()
        || !opts.classes.is_empty()
        || !opts.vote_links.is_empty()
    {
        return Err(
            "--feedback-links, --signal-links, --classes and --vote-links are for align; train \
             runs its own first pass"
                .into(),
        );
    }
    let cfg = if fb {
        opts.first_pass_config()?
    } else {
        opts.config()?
    };
    let fb_cfg = if fb {
        match (opts.feedback.as_slice(), opts.fb_configs()?.as_slice()) {
            ([score], [c2]) => Some((*score, *c2)),
            _ => {
                return Err(
                    "train takes one --feedback and one --fb-theta (lists are for align \
                     --write-all)"
                        .into(),
                )
            }
        }
    } else {
        None
    };
    let sym_first: &[Method] = if fb { &[] } else { &symmetrize };
    let metric = opts.metric.unwrap_or(Metric::Mi);
    let spec = opts.granularity.unwrap_or(UnitSpec::WORD);
    let mode = one_mode(&opts)?;
    let projection = match mode {
        Mode::Direct(p) => p,
        Mode::Hybrid(_) => Projection::AnyLink,
    };
    let ucfg = UnitAlignConfig {
        align: cfg,
        projection,
        max_units: opts.max_units.unwrap_or(default_max_units(max_len)),
        unit_symmetrize: opts.unit_symmetrize,
    };
    let sels = if spec.is_word() {
        opts.check_word_level()?;
        if count_mode != CountMode::Binary {
            return Err("--count-mode needs a unit --granularity".into());
        }
        train_selections(
            cfg.solver.directions(),
            sym_first,
            &format!("--solver {}", cfg.solver.name()),
        )?
    } else if let Mode::Hybrid(_) = mode {
        if opts.unit_symmetrize.is_some() {
            return Err("--hybrid aligns at word level; --unit-symmetrize does not apply".into());
        }
        train_selections(
            cfg.solver.directions(),
            sym_first,
            &format!("--solver {}", cfg.solver.name()),
        )?
    } else {
        ucfg.check()?;
        train_selections(ucfg.directions(), sym_first, "this configuration")?
    };
    let sels = match fb_cfg {
        Some((_, c2)) => train_selections(
            c2.solver.directions(),
            &symmetrize,
            &format!("the feedback pass (--solver {})", c2.solver.name()),
        )?,
        None => sels,
    };
    if opts.oracle.is_some() && !spec.is_word() && !fb {
        return Err("--token-select oracle needs word level (or the --feedback pass)".into());
    }
    let filter = opts.filter()?;
    with_threads(threads, || {
        info(quiet, "threads", rayon::current_num_threads());
        let mut timer = Timer::new(quiet);
        let ropts = ReadOptions {
            max_len,
            ..ReadOptions::default()
        };
        let tc = TrainingCorpus::from_files(&src, &tgt, &ropts).map_err(|e| e.to_string())?;
        timer.lap("read");
        let mut model = Model::train_deferred(&tc, &ropts);
        // The file records the metric asked for (MI when none is), not the default pipeline's:
        // `align` with options uses it.
        model.meta.default_metric = if opts.default_pipeline {
            Metric::Mi
        } else {
            metric
        };
        timer.lap("count");
        info(quiet, "pairs", tc.corpus.n_pairs());
        info(quiet, "nnz", model.lexicon.counts().nnz());
        if !spec.is_word() {
            let (g, st) = Granularity::train_sides(&tc, spec, &bpe.options(0), count_mode)?;
            if output.is_some() && !g.partitions() && !matches!(mode, Mode::Hybrid(_)) {
                return Err(format!(
                    "{spec}: character n-grams overlap, so they serve hybrid evidence only \
                     (give --hybrid)"
                ));
            }
            info(quiet, "segmenter_s", format!("{:.3}", st.segmenter_s));
            for (side, b) in [("src", &st.src_bpe), ("tgt", &st.tgt_bpe)] {
                if let Some(b) = b {
                    info(quiet, &format!("bpe_{side}_s"), format!("{:.3}", b.seconds));
                }
            }
            info(quiet, "table_s", format!("{:.3}", st.table_s));
            info(quiet, "unit_count_s", format!("{:.3}", st.count_s));
            info(
                quiet,
                "phi",
                format!(
                    "{:.4} {:.4}",
                    st.expansion.phi_src(),
                    st.expansion.phi_tgt()
                ),
            );
            info(quiet, "unit_nnz", g.counts.nnz());
            model.meta.default_granularity = g.name();
            model.meta.default_projection = mode.label();
            model.add_granularity(g).map_err(|e| e.to_string())?;
            timer.lap("units");
        }
        if let Some(path) = &save {
            model.fill_fingerprints(&tc);
            model.save(path).map_err(|e| e.to_string())?;
            timer.lap("save");
        }
        let Some(prefix) = output else {
            return Ok(());
        };
        let c = &tc.corpus;
        let oracle = match &opts.oracle {
            Some(path) => Some(load_oracle(path, opts.oracle_offset, c.n_lines(), |k| {
                c.pair_of_line(k).map(|p| c.pair(p))
            })?),
            None => None,
        };
        let fallbacks0 = search_fallbacks();
        // Optional resources; without resource options nothing is loaded and the
        // passes below run exactly as before.
        let res = Resources::load(
            &res_opts,
            (&c.src_vocab, &c.tgt_vocab),
            Some(&tc),
            metric,
            &mut timer,
        )?;
        let lsrc = res
            .lemma_lexicon()
            .map(|l| Src::new(l, opts.hash_rows, &mut timer, "lemma_"));
        let lemma_dyn = lsrc.as_ref().map(|x| x as &dyn ScoreSource);
        let al = if spec.is_word() {
            model.lexicon.materialize(metric);
            cut(&mut model.lexicon, opts.llr_cutoff, &opts.prune());
            timer.lap("score");
            let s = Src::new(&model.lexicon, opts.hash_rows, &mut timer, "");
            let mixed = resources::mix(&s, res.extras(false, lemma_dyn));
            match &mixed {
                Some(m) => driver::run_word_prior(
                    m,
                    opts.diag_prior,
                    c.n_pairs(),
                    |p| c.pair(p),
                    &cfg,
                    oracle.as_ref(),
                    opts.profile,
                    &mut timer,
                )?,
                None => driver::run_word_prior(
                    &s,
                    opts.diag_prior,
                    c.n_pairs(),
                    |p| c.pair(p),
                    &cfg,
                    oracle.as_ref(),
                    opts.profile,
                    &mut timer,
                )?,
            }
        } else {
            let g = model.granularities.pop().expect("granularity added above");
            let (mut ulex, g) = unit_lexicon(g, metric, &filter, quiet)?;
            cut(&mut ulex, opts.llr_cutoff, &opts.prune());
            let pairs = CorpusUnits {
                corpus: c,
                src: &g.src,
                tgt: &g.tgt,
            };
            let over = count_over_max_units(&pairs, ucfg.max_units);
            let hybrid = matches!(mode, Mode::Hybrid(_));
            if over > 0 || hybrid {
                model.lexicon.materialize(metric);
                cut(&mut model.lexicon, opts.llr_cutoff, &opts.prune());
            }
            timer.lap("score");
            let us = Src::new(&ulex, opts.hash_rows, &mut timer, "unit_");
            let ws = (over > 0 || hybrid).then(|| {
                let rows = if hybrid {
                    opts.hash_rows
                } else {
                    fallback_hash_rows(over, opts.hash_rows)
                };
                Src::new(&model.lexicon, rows, &mut timer, "")
            });
            match mode {
                Mode::Hybrid(h) => {
                    let cc = model.lexicon.counts();
                    // The diagonal prior applies to the aggregated matrix, as on a word-level
                    // first pass; `align` builds the same terms (pre-release review B2).
                    run_hybrid(
                        &pairs,
                        &h,
                        ws.as_ref().expect("word lexicon built for hybrid"),
                        &us,
                        (&cc.src_df, &cc.tgt_df),
                        &driver::unit_pass_terms(true, opts.diag_prior, &[], fb),
                        res.extras(false, lemma_dyn),
                        &cfg,
                        ucfg.max_units,
                        opts.profile,
                        &mut timer,
                    )?
                }
                Mode::Direct(_) => {
                    if !res.extras(false, lemma_dyn).is_empty() {
                        return Err("--gloss and --lemma join a word-level or --hybrid first \
                                    pass, not a projection"
                            .into());
                    }
                    run_units(&pairs, &us, ws.as_ref(), &ucfg, opts.profile, &mut timer)
                }
            }
        };
        let mut al = match fb_cfg {
            None => al,
            Some((score, c2)) => {
                // The first-pass model (the word lexicon: counts and scores) is not read again;
                // free it before the corpus-wide feedback vector is collected (pre-release
                // review ).
                drop(model);
                let fc = feedback_counts(
                    &al,
                    opts.fb_from,
                    c.n_pairs(),
                    |p| c.pair(p),
                    |p| c.weights[p] as u32,
                    c.src_vocab.len(),
                    c.tgt_vocab.len(),
                    &mut timer,
                )?;
                drop(al);
                let lex2 = fc.lexicon(score)?;
                timer.lap("feedback_score");
                let s2 = Src::new(&lex2, opts.hash_rows, &mut timer, "feedback_");
                let mixed = resources::mix(&s2, res.extras(true, None));
                let src2: &dyn ScoreSource = match &mixed {
                    Some(m) => m,
                    None => &s2,
                };
                match (res.block_finder(), c2.solver) {
                    (None, _) if mixed.is_none() => driver::run_word_prior(
                        &s2,
                        opts.diag_prior,
                        c.n_pairs(),
                        |p| c.pair(p),
                        &c2,
                        oracle.as_ref(),
                        opts.profile,
                        &mut timer,
                    )?,
                    (None, _) => driver::run_word_prior(
                        &DynSource(src2),
                        opts.diag_prior,
                        c.n_pairs(),
                        |p| c.pair(p),
                        &c2,
                        oracle.as_ref(),
                        opts.profile,
                        &mut timer,
                    )?,
                    (Some(f), SolverConfig::Greedy(g)) if g.word_caps.is_none() => {
                        let solver = BlockGreedy::new(Greedy::new(g), f)?;
                        let none = Learned::default();
                        let fs = FitnessSource::new(
                            src2,
                            driver::with_prior(opts.diag_prior, &[]),
                            None,
                            &none,
                            None,
                        )?;
                        let (al, _) = coalign::pipeline::align_with(
                            c.n_pairs(),
                            |p| c.pair(p),
                            &fs,
                            c2.normalize_2d(),
                            &solver,
                            false,
                        );
                        timer.lap("align");
                        al
                    }
                    (Some(_), _) => {
                        return Err("--glossary-blocks links needs a greedy second pass \
                                    (--fb-solver greedy) without --word-caps"
                            .into())
                    }
                }
            }
        };
        if opts.positional {
            relabel_alignments(&mut al, c.n_pairs(), |p| c.pair(p), opts.max_states());
            timer.lap("positional");
        }
        report_fallbacks(quiet, fallbacks0);
        for sel in sels {
            let path = PathBuf::from(format!("{prefix}.{}.pharaoh", sel.name()));
            let w = create(&path)?;
            write_pharaoh(
                w,
                c.n_lines(),
                |k| c.pair_of_line(k),
                |p| {
                    let (a, b) = c.pair(p);
                    (a.len(), b.len())
                },
                &al,
                sel,
            )
            .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        timer.lap("write");
        Ok(())
    })
}

/// The granularity `--granularity` (or the model's default) names: `None` for words, or its
/// index in the model.
fn find_granularity(model: &Model, spec: Option<UnitSpec>) -> Result<Option<usize>, String> {
    let name = match spec {
        Some(s) if s.is_word() => return Ok(None),
        Some(s) => s.to_string(),
        None if model.meta.default_granularity == "word" => return Ok(None),
        None => model.meta.default_granularity.clone(),
    };
    match model.granularities.iter().position(|g| g.name() == name) {
        Some(k) => Ok(Some(k)),
        None => Err(format!(
            "the model has no granularity {name:?} (it has: word{})",
            model
                .granularities
                .iter()
                .map(|g| format!(", {}", g.name()))
                .collect::<String>()
        )),
    }
}

/// Encode new text at unit level with granularity `g`.
fn unit_texts(
    g: &Granularity,
    model: &Model,
    s: &[Vec<u8>],
    t: &[Vec<u8>],
) -> (UnitText, UnitText) {
    rayon::join(
        || UnitText::encode(s, &model.src_vocab, &g.src, &g.src_segmenter),
        || UnitText::encode(t, &model.tgt_vocab, &g.tgt, &g.tgt_segmenter),
    )
}

#[allow(clippy::too_many_arguments)]
fn write_outputs(
    al: &Alignments,
    n: usize,
    lens: impl Fn(usize) -> (usize, usize) + Sync + Copy,
    write_all: Option<&str>,
    output: &Option<PathBuf>,
    symmetrize: Option<Method>,
    direction: Option<Dir>,
) -> Result<(), String> {
    if let Some(prefix) = write_all {
        let sels: Vec<Selection> = match al.directions {
            coalign::solve::Directions::Both => [Selection::Fwd, Selection::Inv]
                .into_iter()
                .chain(Method::ALL.into_iter().map(Selection::Sym))
                .collect(),
            coalign::solve::Directions::Joint => vec![Selection::Joint],
        };
        for sel in sels {
            let path = PathBuf::from(format!("{prefix}.{}.pharaoh", sel.name()));
            write_pharaoh(create(&path)?, n, Some, lens, al, sel)
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        return Ok(());
    }
    let sel = match (symmetrize, direction) {
        (Some(m), _) => Selection::Sym(m),
        (None, Some(Dir::Fwd)) => Selection::Fwd,
        (None, Some(Dir::Inv)) => Selection::Inv,
        (None, Some(Dir::Joint)) => Selection::Joint,
        (None, None) => al.default_selection(),
    };
    al.check(sel)?;
    let res = match output {
        Some(path) => write_pharaoh(create(path)?, n, Some, lens, al, sel),
        None => write_pharaoh(io::stdout().lock(), n, Some, lens, al, sel),
    };
    res.map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn align_cmd(
    model: PathBuf,
    src: PathBuf,
    tgt: PathBuf,
    output: Option<PathBuf>,
    symmetrize: Option<Method>,
    direction: Option<Dir>,
    write_all: Option<String>,
    threads: usize,
    opts: AlignOpts,
    quiet: bool,
) -> Result<(), String> {
    let fb = !opts.feedback.is_empty();
    let cfgs = if fb {
        vec![opts.first_pass_config()?]
    } else {
        opts.configs()?
    };
    let fb_cfgs = if fb { opts.fb_configs()? } else { Vec::new() };
    let filter = opts.filter()?;
    with_threads(threads, || {
        let mut timer = Timer::new(quiet);
        let mut model = Model::load(&model).map_err(|e| e.to_string())?;
        timer.lap("load");
        let gi = find_granularity(&model, opts.granularity)?;
        let modes: Vec<Mode> = if !opts.projection.is_empty() || !opts.hybrid.is_empty() {
            (opts.projection.iter().map(|&p| Mode::Direct(p)))
                .chain(opts.hybrid.iter().map(|&h| Mode::Hybrid(h)))
                .collect()
        } else {
            vec![Mode::parse(&model.meta.default_projection)
                .unwrap_or(Mode::Direct(Projection::AnyLink))]
        };
        // With --feedback-links the unit-level first pass is read, not run, so its mode is unused.
        if let (Some(k), None) = (gi, &opts.feedback_links) {
            if !model.granularities[k].partitions()
                && modes.iter().any(|m| matches!(m, Mode::Direct(_)))
            {
                return Err(format!(
                    "{}: character n-grams overlap, so they serve hybrid evidence only \
                     (give --hybrid, not --projection)",
                    model.granularities[k].name()
                ));
            }
        }
        let combos = cfgs.len() * if gi.is_some() { modes.len() } else { 1 };
        if fb && combos > 1 {
            return Err(
                "with --feedback, give one first-pass --theta and --projection/--hybrid \
                        (--fb-theta and --feedback take lists)"
                    .into(),
            );
        }
        let fb_combos = opts.feedback.len() * fb_cfgs.len();
        let round_opts = opts.round_options()?;
        let span_set: Vec<SpanSetting> = round_opts
            .spans
            .as_ref()
            .map_or(Vec::new(), |s| s.set.clone());
        if let Some(sp) = &round_opts.spans {
            sp.check()?;
        }
        if opts.span_unit_output.is_some() && fb_combos * span_set.len() != 1 {
            return Err("--span-unit-output takes one span setting and one --fb-theta".into());
        }
        if combos.max(fb_combos * span_set.len().max(1)) > 1 && write_all.is_none() {
            return Err(
                "several --theta, --projection, --fb-theta, --feedback or span values need \
                 --write-all PREFIX"
                    .into(),
            );
        }
        let (ls, lt, es, et) = encode_files(&model, &src, &tgt)?;
        timer.lap("read");
        let metric = opts.metric.unwrap_or(model.meta.default_metric);
        let n = es.len();
        let lens = |p: usize| (es.sentence(p).len(), et.sentence(p).len());
        let pair = |p: usize| (es.sentence(p), et.sentence(p));
        let oracle = match &opts.oracle {
            Some(path) => Some(load_oracle(path, opts.oracle_offset, n, |k| {
                (k < n).then(|| pair(k))
            })?),
            None => None,
        };
        if oracle.is_some() && gi.is_some() && !fb {
            return Err("--token-select oracle needs word level (or the --feedback pass)".into());
        }
        let fallbacks0 = search_fallbacks();
        let prefix_for = |theta: f32, label: &str, many: bool| -> Option<String> {
            write_all.as_ref().map(|w| {
                if many {
                    format!("{w}.t{theta}.{label}")
                } else {
                    w.clone()
                }
            })
        };
        // Final output of one configuration (positional relabelling, then write).
        let emit = |mut al: Alignments, prefix: Option<String>| -> Result<(), String> {
            if opts.positional {
                relabel_alignments(&mut al, n, pair, opts.max_states());
            }
            write_outputs(
                &al,
                n,
                lens,
                prefix.as_deref(),
                &output,
                symmetrize,
                direction,
            )
        };
        // The first pass: from a file, or computed here (and then either written or counted).
        let mut first: Option<Alignments> = None;
        let mut round = Round::new(round_opts, &model, (&es, &et), fb, gi.is_some(), &mut timer)?;
        if opts.feedback_links.is_none() {
            match gi {
                None => {
                    opts.check_word_level()?;
                    round.word_pass(
                        &mut model,
                        (&es, &et),
                        metric,
                        &cfgs,
                        fb,
                        oracle.as_ref(),
                        &mut timer,
                        &mut |cfg, al, timer| {
                            if fb {
                                first = Some(al);
                            } else {
                                emit(al, prefix_for(cfg_theta(cfg), "word", combos > 1))?;
                                timer.lap("write");
                            }
                            Ok(())
                        },
                    )?;
                }
                Some(k) => {
                    let g = model.granularities.swap_remove(k);
                    let (us, ut) = unit_texts(&g, &model, &ls, &lt);
                    info(
                        quiet,
                        "unknown_words_segmented",
                        us.segmented_unknown + ut.segmented_unknown,
                    );
                    timer.lap("segment");
                    let (mut ulex, g) = unit_lexicon(g, metric, &filter, quiet)?;
                    // Put the granularity (its counts now moved into the lexicon) back where it
                    // was: `--stem bpe` reads its segmenters.
                    model.granularities.push(g);
                    let last = model.granularities.len() - 1;
                    model.granularities.swap(k, last);
                    cut(&mut ulex, opts.llr_cutoff, &opts.prune());
                    let pairs = TextUnits {
                        src_words: &es,
                        tgt_words: &et,
                        src: &us,
                        tgt: &ut,
                    };
                    let max_units = opts
                        .max_units
                        .unwrap_or(default_max_units(model.meta.max_len as usize));
                    let over = count_over_max_units(&pairs, max_units);
                    let hybrid = modes.iter().any(|m| matches!(m, Mode::Hybrid(_)));
                    if over > 0 || hybrid {
                        model.lexicon.materialize(metric);
                        cut(&mut model.lexicon, opts.llr_cutoff, &opts.prune());
                    }
                    timer.lap("score");
                    let usrc = Src::new(&ulex, opts.hash_rows, &mut timer, "unit_");
                    let wsrc = (over > 0 || hybrid).then(|| {
                        let rows = if hybrid {
                            opts.hash_rows
                        } else {
                            fallback_hash_rows(over, opts.hash_rows)
                        };
                        Src::new(&model.lexicon, rows, &mut timer, "")
                    });
                    // Matrix-only fitness terms of a pass without feedback (Round::new checked
                    // them): on the unit matrix (unit positions) and on word-level fallback
                    // pairs for a projection, on the aggregated word matrix for hybrid evidence,
                    // there after the diagonal prior, as `train` builds them (review B2).
                    let terms = driver::unit_pass_terms(false, opts.diag_prior, &opts.fitness, fb);
                    let hterms = driver::unit_pass_terms(true, opts.diag_prior, &opts.fitness, fb);
                    let none = Learned::default();
                    let ufit = FitnessSource::new(&usrc, terms.clone(), None, &none, None)?;
                    let wfit = match &wsrc {
                        Some(w) => Some(FitnessSource::new(w, terms.clone(), None, &none, None)?),
                        None => None,
                    };
                    let cc = model.lexicon.counts();
                    for cfg in &cfgs {
                        for &mode in &modes {
                            let al = match mode {
                                Mode::Direct(projection) => {
                                    let ucfg = UnitAlignConfig {
                                        align: *cfg,
                                        projection,
                                        max_units,
                                        unit_symmetrize: opts.unit_symmetrize,
                                    };
                                    ucfg.check()?;
                                    run_units(
                                        &pairs,
                                        &ufit,
                                        wfit.as_ref(),
                                        &ucfg,
                                        opts.profile,
                                        &mut timer,
                                    )
                                }
                                Mode::Hybrid(h) => {
                                    if opts.unit_symmetrize.is_some() {
                                        return Err("--hybrid aligns at word level; \
                                                    --unit-symmetrize does not apply"
                                            .into());
                                    }
                                    run_hybrid(
                                        &pairs,
                                        &h,
                                        wsrc.as_ref().expect("word lexicon built for hybrid"),
                                        &usrc,
                                        (&cc.src_df, &cc.tgt_df),
                                        &hterms,
                                        Vec::new(),
                                        cfg,
                                        max_units,
                                        opts.profile,
                                        &mut timer,
                                    )?
                                }
                            };
                            if fb {
                                first = Some(al);
                            } else {
                                emit(al, prefix_for(cfg_theta(cfg), &mode.label(), combos > 1))?;
                                timer.lap("write");
                            }
                        }
                    }
                }
            }
        }
        if fb {
            round.feedback(
                &mut model,
                (&es, &et),
                first.take(),
                gi.is_some(),
                metric,
                &opts.feedback,
                &fb_cfgs,
                oracle.as_ref(),
                &mut timer,
                &mut |out: RoundOut, timer| {
                    let c2 = out.cfg;
                    let label = match c2.solver {
                        SolverConfig::Moore(m) if opts.fb_token_select.len() > 1 => {
                            format!("{}.s{}", out.score, m.select)
                        }
                        _ => out.score.to_string(),
                    };
                    match out.span {
                        None => emit(out.al, prefix_for(cfg_theta(&c2), &label, fb_combos > 1))?,
                        Some(sp) => {
                            let ((solver, g, th, nu), st, w, k, units) =
                                (sp.setting, sp.stats, sp.weight, sp.spans, sp.units);
                            let many = fb_combos > 1 || span_set.len() > 1;
                            if let Some(path) = &opts.span_unit_output {
                                let mut f = create(path)?;
                                for p in 0..n {
                                    let v: Vec<(u32, u32)> = units
                                        .get(p)
                                        .iter()
                                        .map(|&(i, j)| (i as u32, j as u32))
                                        .collect();
                                    writeln!(f, "{}", format_pharaoh(&v))
                                        .map_err(|e| format!("{}: {e}", path.display()))?;
                                }
                                f.flush().map_err(|e| format!("{}: {e}", path.display()))?;
                            }
                            let lab = if nu > 0.0 {
                                format!("{label}.span-{solver}-g{g}-s{th}-n{nu}")
                            } else {
                                format!("{label}.span-{solver}-g{g}-s{th}")
                            };
                            if opts.span_stats {
                                eprintln!(
                                    "span\t{}\t{lab}\t{w:.6}\t{k}\t{}\t{}\t{}",
                                    cfg_theta(&c2),
                                    st.components,
                                    st.nontrivial,
                                    st.fallbacks
                                );
                            }
                            emit(out.al, prefix_for(cfg_theta(&c2), &lab, many))?;
                        }
                    }
                    timer.lap("write");
                    Ok(())
                },
            )?;
        }
        report_fallbacks(quiet, fallbacks0);
        Ok(())
    })
}

/// `glossary-align`: alignment from the glossary matrix alone (experiment E-G1).
#[allow(clippy::too_many_arguments)]
fn glossary_align_cmd(
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    thetas: Vec<f32>,
    solver: String,
    raw: bool,
    threads: usize,
    res_opts: ResourceOptions,
    quiet: bool,
) -> Result<(), String> {
    if res_opts.glossary.is_none() {
        return Err("glossary-align needs --glossary".into());
    }
    let configs: Vec<AlignConfig> = thetas
        .iter()
        .map(|&theta| {
            if !(theta.is_finite() && theta >= 0.0) {
                return Err(format!("theta must be a finite number >= 0, got {theta}"));
            }
            let solver = match solver.as_str() {
                "max-theta" => SolverConfig::MaxTheta {
                    theta,
                    ties: Ties::Positional,
                },
                "greedy" => SolverConfig::Greedy(coalign::solve::GreedyConfig {
                    src_cap: 1,
                    tgt_cap: 1,
                    ..coalign::solve::GreedyConfig::with_min_gain(theta)
                }),
                s => return Err(format!("--solver must be max-theta or greedy, got {s:?}")),
            };
            Ok(AlignConfig {
                normalize: !raw,
                solver,
            })
        })
        .collect::<Result<_, _>>()?;
    with_threads(threads, || {
        let mut timer = Timer::new(quiet);
        let ropts = ReadOptions {
            max_len: u16::MAX as usize,
            ..ReadOptions::default()
        };
        let tc = TrainingCorpus::from_files(&src, &tgt, &ropts).map_err(|e| e.to_string())?;
        timer.lap("read");
        let c = &tc.corpus;
        let res = Resources::load(
            &res_opts,
            (&c.src_vocab, &c.tgt_vocab),
            None,
            Metric::Dice,
            &mut timer,
        )?;
        let g = res.glossary_source().ok_or("the glossary was not loaded")?;
        for (cfg, theta) in configs.iter().zip(&thetas) {
            let al = driver::run_word(
                &DynSource(g),
                c.n_pairs(),
                |p| c.pair(p),
                cfg,
                None,
                false,
                &mut timer,
            );
            let sel = al.default_selection();
            let path = PathBuf::from(format!("{output}.t{theta}.pharaoh"));
            let w = create(&path)?;
            write_pharaoh(
                w,
                c.n_lines(),
                |k| c.pair_of_line(k),
                |p| {
                    let (a, b) = c.pair(p);
                    (a.len(), b.len())
                },
                &al,
                sel,
            )
            .map_err(|e| format!("{}: {e}", path.display()))?;
            timer.lap("write");
        }
        Ok(())
    })
}

fn cfg_theta(cfg: &AlignConfig) -> f32 {
    cfg.solver.theta()
}

#[allow(clippy::too_many_arguments)]
fn candidates_cmd(
    model: PathBuf,
    src: PathBuf,
    tgt: PathBuf,
    strategy: CandidateStrategy,
    metric: Option<Metric>,
    raw: bool,
    granularity: Option<UnitSpec>,
    max_units: Option<usize>,
    hybrid: Option<HybridSpec>,
    feedback: Option<(FeedbackScore, PathBuf, Vec<PathBuf>)>,
    scores: bool,
    output: Option<PathBuf>,
    threads: usize,
) -> Result<(), String> {
    with_threads(threads, || {
        let mut model = Model::load(&model).map_err(|e| e.to_string())?;
        let (ls, lt, es, et) = encode_files(&model, &src, &tgt)?;
        let metric = metric.unwrap_or(model.meta.default_metric);
        let gi = find_granularity(&model, granularity)?;
        if scores {
            if gi.is_some() {
                return Err("--scores writes word-level matrices; drop -g".into());
            }
            let pair = |p| (es.sentence(p), et.sentence(p));
            let w = score_writer(output.as_deref())?;
            let tgt_len = |p| et.sentence(p).len();
            match feedback {
                Some((score, links, corpus)) => {
                    let mut timer = Timer::new(true);
                    let max_len = model.meta.max_len as usize;
                    let (fc, _, _) =
                        driver::feedback_from_file(&model, &links, &corpus, max_len, &mut timer)?;
                    write_scores_many(w, es.len(), pair, tgt_len, &fc.lexicon(score)?, !raw)
                }
                None => {
                    model.lexicon.materialize(metric);
                    write_scores_many(w, es.len(), pair, tgt_len, &model.lexicon, !raw)
                }
            }
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        if hybrid.is_some() && gi.is_none() {
            return Err("--hybrid needs a unit --granularity".into());
        }
        let fl: FlatLinks = match (gi, feedback) {
            (_, Some((score, links, corpus))) => {
                if granularity.is_some_and(|g| !g.is_word()) || hybrid.is_some() {
                    return Err("--feedback ranks word pairs; drop -g and --hybrid".into());
                }
                let mut timer = Timer::new(true);
                let max_len = model.meta.max_len as usize;
                let (fc, _, _) =
                    driver::feedback_from_file(&model, &links, &corpus, max_len, &mut timer)?;
                let lex2 = fc.lexicon(score)?;
                candidates_many(
                    es.len(),
                    |p| (es.sentence(p), et.sentence(p)),
                    &lex2,
                    !raw,
                    strategy,
                )
            }
            (None, None) => {
                model.lexicon.materialize(metric);
                candidates_many(
                    es.len(),
                    |p| (es.sentence(p), et.sentence(p)),
                    &model.lexicon,
                    !raw,
                    strategy,
                )
            }
            (Some(gi), None) => {
                let g = model.granularities.swap_remove(gi);
                let (us, ut) = unit_texts(&g, &model, &ls, &lt);
                let (ulex, _g) = unit_lexicon(g, metric, &UnitFilter::default(), true)?;
                let pairs = TextUnits {
                    src_words: &es,
                    tgt_words: &et,
                    src: &us,
                    tgt: &ut,
                };
                let max_units = max_units.unwrap_or(default_max_units(model.meta.max_len as usize));
                if let Some(h) = hybrid {
                    model.lexicon.materialize(metric);
                    let cc = model.lexicon.counts();
                    let agg = h.aggregator(&model.lexicon, &ulex, &cc.src_df, &cc.tgt_df);
                    candidates_hybrid_many(&pairs, &agg, !raw, strategy, max_units)
                } else {
                    let wl = if count_over_max_units(&pairs, max_units) > 0 {
                        model.lexicon.materialize(metric);
                        Some(&model.lexicon)
                    } else {
                        None
                    };
                    candidates_units_many(&pairs, &ulex, wl, !raw, strategy, max_units)
                }
            }
        };
        let mut w: Box<dyn Write> = match &output {
            Some(p) => Box::new(create(p)?),
            None => Box::new(BufWriter::new(io::stdout().lock())),
        };
        for p in 0..fl.len() {
            let links: Vec<(u32, u32)> = fl
                .get(p)
                .iter()
                .map(|&(i, j)| (i as u32, j as u32))
                .collect();
            writeln!(w, "{}", format_pharaoh(&links)).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())
    })
}

/// The `--scores` destination: the file, or standard output.
fn score_writer(output: Option<&Path>) -> Result<Box<dyn Write>, String> {
    Ok(match output {
        Some(p) => Box::new(create(p)?),
        None => Box::new(BufWriter::new(io::stdout().lock())),
    })
}

#[allow(clippy::too_many_arguments)]
fn classes_cmd(
    model: PathBuf,
    src: PathBuf,
    tgt: PathBuf,
    k: usize,
    iters: usize,
    output: PathBuf,
    threads: usize,
    quiet: bool,
) -> Result<(), String> {
    if k == 0 {
        return Err("-k must be at least 1".into());
    }
    with_threads(threads, || {
        let mut timer = Timer::new(quiet);
        let model = Model::load(&model).map_err(|e| e.to_string())?;
        let (_, _, es, et) = encode_files(&model, &src, &tgt)?;
        timer.lap("read");
        for (side, text, vocab) in [
            ("src", &es, &model.src_vocab),
            ("tgt", &et, &model.tgt_vocab),
        ] {
            let b = coalign::classes::bigrams(text.len(), |p| text.sentence(p));
            timer.lap(&format!("{side}_bigrams"));
            info(quiet, &format!("{side}_bigram_types"), b.len());
            let freq: Vec<u64> = (0..vocab.len() as u32).map(|id| vocab.freq(id)).collect();
            let (class, hist) = coalign::classes::exchange(vocab.len(), &freq, &b, k, iters);
            timer.lap(&format!("{side}_exchange"));
            info(
                quiet,
                &format!("{side}_objective"),
                hist.iter()
                    .map(|x| format!("{x:.1}"))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            let mut out = Vec::new();
            for id in vocab.ids() {
                out.extend_from_slice(vocab.word(id));
                out.extend_from_slice(format!("\t{}\n", class[id as usize]).as_bytes());
            }
            let path = PathBuf::from(format!("{}.{side}.cls", output.display()));
            std::fs::write(&path, out).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    })
}

fn symmetrize_cmd(
    fwd: PathBuf,
    inv: PathBuf,
    src: PathBuf,
    tgt: PathBuf,
    method: Method,
    output: Option<PathBuf>,
) -> Result<(), String> {
    let read =
        |p: &Path| swa_common::corpus::read_lines(p).map_err(|e| format!("{}: {e}", p.display()));
    let (f, i, s, t) = (read(&fwd)?, read(&inv)?, read(&src)?, read(&tgt)?);
    if !(f.len() == i.len() && i.len() == s.len() && s.len() == t.len()) {
        return Err(format!(
            "all four files must have the same number of lines (got {}, {}, {}, {})",
            f.len(),
            i.len(),
            s.len(),
            t.len()
        ));
    }
    let parse = |path: &Path,
                 k: usize,
                 line: &[u8],
                 l: usize,
                 m: usize|
     -> Result<Vec<(u32, u32)>, String> {
        let text = std::str::from_utf8(line)
            .map_err(|_| format!("{} line {}: not UTF-8", path.display(), k + 1))?;
        let links =
            parse_pharaoh(text).map_err(|e| format!("{} line {}: {e}", path.display(), k + 1))?;
        check_links(l, m, &links).map_err(|e| format!("{} line {}: {e}", path.display(), k + 1))?;
        Ok(links)
    };
    let mut out = String::new();
    for k in 0..f.len() {
        let (l, m) = (
            swa_common::corpus::token_count(&s[k]),
            swa_common::corpus::token_count(&t[k]),
        );
        let a = parse(&fwd, k, &f[k], l, m)?;
        let b = parse(&inv, k, &i[k], l, m)?;
        out.push_str(&format_pharaoh(&symmetrize(l, m, &a, &b, method)));
        out.push('\n');
    }
    match output {
        Some(p) => std::fs::write(&p, out).map_err(|e| format!("{}: {e}", p.display())),
        None => io::stdout()
            .lock()
            .write_all(out.as_bytes())
            .map_err(|e| e.to_string()),
    }
}

fn assoc(
    args: Vec<String>,
    model: Option<PathBuf>,
    metric: Metric,
    top: usize,
    max_len: usize,
) -> Result<(), String> {
    let (model, words) = match model {
        Some(path) => (Model::load(&path).map_err(|e| e.to_string())?, args),
        None => {
            if args.len() < 3 {
                return Err("assoc needs SRC TGT WORD... (or --model MODEL WORD...)".into());
            }
            let (src, tgt) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
            let opts = ReadOptions {
                max_len,
                ..ReadOptions::default()
            };
            let tc = TrainingCorpus::from_files(&src, &tgt, &opts).map_err(|e| e.to_string())?;
            (Model::train(&tc, &opts), args[2..].to_vec())
        }
    };
    let Model {
        src_vocab: sv,
        tgt_vocab: tv,
        lexicon,
        ..
    } = model;
    let lex = Lexicon::with_metric(lexicon.into_counts(), metric);
    let cc = lex.counts();
    for w in &words {
        let s = sv.get(w.as_bytes());
        if s == swa_common::corpus::UNK {
            println!("# {w}: not in the source vocabulary");
            continue;
        }
        let (cols, _) = cc.row(s);
        let mut scored: Vec<(f32, u32)> = cols.iter().map(|&t| (lex.score(s, t), t)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        println!(
            "# {w}  c_s={}  N={}  metric={metric}  (target, score, c_st, c_t, PMI)",
            cc.src_df[s as usize], cc.n
        );
        for &(v, t) in scored.iter().take(top) {
            let tab = lex.contingency(s, t).unwrap();
            let pmi = coalign::metric::pmi(&tab).unwrap_or(f64::NEG_INFINITY);
            println!(
                "{}\t{v:.6e}\t{}\t{}\t{pmi:.2}",
                String::from_utf8_lossy(tv.word(t)),
                tab.n11,
                tab.c_t()
            );
        }
    }
    Ok(())
}

fn read(src: &PathBuf, tgt: &PathBuf, max_len: usize) -> Result<TrainingCorpus, String> {
    let opts = ReadOptions {
        max_len,
        ..ReadOptions::default()
    };
    TrainingCorpus::from_files(src, tgt, &opts).map_err(|e| e.to_string())
}

fn print_counts(cc: &CoocCounts, count_s: f64, times: &CountTimes) {
    let s = cc.summary();
    let pct = |k: u64| 100.0 * k as f64 / s.nnz.max(1) as f64;
    println!("nnz\t{}", s.nnz);
    println!("count_1\t{}\t{:.1}%", s.count_1, pct(s.count_1));
    println!("count_2\t{}\t{:.1}%", s.count_2, pct(s.count_2));
    println!("count_sum\t{}", s.count_sum);
    println!("max_row\t{}", s.max_row);
    println!("table_mib\t{:.1}", s.memory_bytes as f64 / 1048576.0);
    println!("fingerprint\t{:016x}", s.fingerprint);
    println!(
        "count_s\t{count_s:.3}\t(type sets {:.3}, index {:.3}, row lengths {:.3}, fill {:.3})",
        times.type_sets, times.index, times.row_lengths, times.fill
    );
}

fn print_bpe(side: &str, st: &BpeTrainStats) {
    println!(
        "bpe_{side}\tseconds {:.3}\twords {}\talphabet {}\tmerges {}\tunits {}\tlast_freq {}\tsymbols {} -> {}",
        st.seconds, st.words, st.alphabet, st.merges, st.units, st.last_freq, st.tokens_before,
        st.tokens_after
    );
}

#[allow(clippy::too_many_arguments)]
fn count(
    src: PathBuf,
    tgt: PathBuf,
    max_len: usize,
    threads: usize,
    granularity: UnitSpec,
    mode: CountMode,
    bpe: BpeArgs,
    save: Option<PathBuf>,
) -> Result<(), String> {
    with_threads(threads, || {
        let t0 = Instant::now();
        let tc = read(&src, &tgt, max_len)?;
        let read_s = t0.elapsed().as_secs_f64();
        println!("threads\t{}", rayon::current_num_threads());
        println!("pairs\t{}\nn\t{}", tc.corpus.n_pairs(), tc.n);
        println!("read_s\t{read_s:.3}");
        println!("granularity\t{granularity}");
        if granularity.is_word() {
            if mode != CountMode::Binary {
                return Err(
                    "words are counted in binary mode; give --granularity identity \
                            for other modes"
                        .into(),
                );
            }
            let t0 = Instant::now();
            let (cc, times) = CoocCounts::count_timed(&tc);
            print_counts(&cc, t0.elapsed().as_secs_f64(), &times);
            if let Some(path) = save {
                let opts = ReadOptions {
                    max_len,
                    ..ReadOptions::default()
                };
                Model::train(&tc, &opts)
                    .save(&path)
                    .map_err(|e| e.to_string())?;
            }
            return Ok(());
        }
        let (g, st) = Granularity::train_sides(&tc, granularity, &bpe.options(0), mode)?;
        println!("count_mode\t{mode}");
        if let Some(a) = &st.src_bpe {
            print_bpe("src", a);
        }
        if let Some(b) = &st.tgt_bpe {
            print_bpe("tgt", b);
        }
        let c = &tc.corpus;
        let (wv_s, wv_t) = (c.src_vocab.len() - 2, c.tgt_vocab.len() - 2);
        println!(
            "table_s\t{:.3}\t(word types/s {:.0})",
            st.table_s,
            (wv_s + wv_t) as f64 / st.table_s.max(1e-9)
        );
        for (side, t, wv) in [("src", &g.src, wv_s), ("tgt", &g.tgt, wv_t)] {
            println!(
                "units_{side}\t{}\tused {}\tword types {wv}\ttable_kib {:.1}\tpieces {}",
                t.units().len() - 2,
                t.units_used(),
                t.memory_bytes() as f64 / 1024.0,
                t.all_pieces().len()
            );
        }
        let e = st.expansion;
        println!(
            "phi\tsrc {:.4}\ttgt {:.4}\t(units {} / {} words, {} / {})",
            e.phi_src(),
            e.phi_tgt(),
            e.src_units,
            e.src_words,
            e.tgt_units,
            e.tgt_words
        );
        // Throughput of assembling unit sentences (with parent mappings) from the tables.
        let uc = UnitCorpus::new(&tc, &g.src, &g.tgt)?;
        let t0 = Instant::now();
        // Every unit and mapping entry is read into a checksum, so no work can be skipped.
        let (units, checksum) = {
            use rayon::prelude::*;
            let digest = |u: coalign::units::UnitSentence| -> (u64, u64) {
                let mut h = 0u64;
                for k in 0..u.len() {
                    h = h.wrapping_mul(31).wrapping_add(
                        u.units[k] as u64
                            ^ (u.parent[k] as u64) << 32
                            ^ (u.index_in_parent[k] as u64) << 48,
                    );
                }
                (u.len() as u64, h)
            };
            (0..uc.n_pairs())
                .into_par_iter()
                .with_min_len(1024)
                .map_init(UnitBuf::default, |b, p| {
                    let (n1, h1) = digest(uc.src_sentence(p, b));
                    let (n2, h2) = digest(uc.tgt_sentence(p, b));
                    (n1 + n2, h1 ^ h2.rotate_left(1))
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 ^ b.1))
        };
        let expand_s = t0.elapsed().as_secs_f64();
        println!(
            "expand_s\t{expand_s:.3}\t(word tokens/s {:.0}, unit tokens {units}, checksum {checksum:016x})",
            (e.src_words + e.tgt_words) as f64 / expand_s.max(1e-9)
        );
        print_counts(&g.counts, st.count_s, &st.count_times);
        if let Some(path) = save {
            let opts = ReadOptions {
                max_len,
                ..ReadOptions::default()
            };
            let mut model = Model::train(&tc, &opts);
            model.add_granularity(g).map_err(|e| e.to_string())?;
            model.save(&path).map_err(|e| e.to_string())?;
            let size = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
            println!("model_mib\t{:.1}", size as f64 / 1048576.0);
        }
        Ok(())
    })
}

fn segment_train(
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    merges: usize,
    bpe: BpeArgs,
    max_len: usize,
) -> Result<(), String> {
    let tc = read(&src, &tgt, max_len)?;
    let o = bpe.options(merges);
    let c = &tc.corpus;
    let ((ms, ss), (mt, st)) = rayon::join(
        || BpeModel::train_vocab(&c.src_vocab, &o),
        || BpeModel::train_vocab(&c.tgt_vocab, &o),
    );
    for (side, m, stats) in [("src", &ms, &ss), ("tgt", &mt, &st)] {
        print_bpe(side, stats);
        let path = PathBuf::from(format!("{output}.{side}.bpe"));
        let mut w = create(&path)?;
        m.write_codes(&mut w)
            .and_then(|_| w.flush())
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

fn segment_apply(
    codes: PathBuf,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: usize,
) -> Result<(), String> {
    let bytes = std::fs::read(&codes).map_err(|e| format!("{}: {e}", codes.display()))?;
    let model = BpeModel::read_codes(&bytes).map_err(|e| format!("{}: {e}", codes.display()))?;
    let lines: Vec<Vec<u8>> = match &input {
        Some(p) => swa_common::corpus::read_lines(p).map_err(|e| e.to_string())?,
        None => {
            let mut buf = Vec::new();
            io::Read::read_to_end(&mut io::stdin().lock(), &mut buf).map_err(|e| e.to_string())?;
            swa_common::corpus::split_lines(&buf)
                .into_iter()
                .map(<[u8]>::to_vec)
                .collect()
        }
    };
    let out: Vec<Vec<u8>> = with_threads(threads, || {
        use rayon::prelude::*;
        lines
            .par_iter()
            .map_init(Vec::new, |pieces, line| {
                let mut o = Vec::with_capacity(line.len() * 2);
                for (k, word) in swa_common::corpus::tokens(line).enumerate() {
                    if k > 0 {
                        o.push(b' ');
                    }
                    pieces.clear();
                    model.segment(word, pieces);
                    for (i, p) in pieces.iter().enumerate() {
                        if i == 0 {
                            o.extend_from_slice("▁".as_bytes());
                        } else {
                            o.push(b' ');
                        }
                        o.extend_from_slice(&word[p.start as usize..p.end as usize]);
                    }
                }
                o.push(b'\n');
                o
            })
            .collect()
    });
    let mut w: Box<dyn Write> = match &output {
        Some(p) => Box::new(create(p)?),
        None => Box::new(BufWriter::new(io::stdout().lock())),
    };
    for l in out {
        w.write_all(&l).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spans_learn(
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    n: (usize, usize),
    opts: LearnOptions,
    links: Option<PathBuf>,
    stem: Option<StemRule>,
    threads: usize,
    quiet: bool,
) -> Result<(), String> {
    check_span_stem(stem)?;
    with_threads(threads, || {
        let mut timer = Timer::new(quiet);
        driver::spans_learn(
            &src,
            &tgt,
            &output,
            n,
            &opts,
            links.as_deref(),
            stem,
            &mut timer,
        )
    })
}

fn spans_apply(
    merges: String,
    src: PathBuf,
    tgt: PathBuf,
    output: String,
    stem: Option<StemRule>,
    threads: usize,
) -> Result<(), String> {
    check_span_stem(stem)?;
    with_threads(threads, || {
        driver::spans_apply(&merges, &src, &tgt, &output, stem)
    })
}

/// Whether a `train` or `align` command line gives a link-selection option: any option of
/// [`AlignOpts`] other than the ones that only change speed or reporting, or `-s` /
/// `--direction`. Without one, the command runs the default pipeline.
fn selection_given(m: &ArgMatches) -> bool {
    const NEUTRAL: [&str; 3] = ["hash_rows", "profile", "max_states"];
    let opts = AlignOpts::augment_args(clap::Command::new("opts"));
    let ids: Vec<String> = opts
        .get_arguments()
        .map(|a| a.get_id().as_str().to_string())
        .filter(|id| !NEUTRAL.contains(&id.as_str()))
        .chain(["symmetrize".to_string(), "direction".to_string()])
        .collect();
    ids.iter().any(|id| {
        matches!(m.try_contains_id(id), Ok(true))
            && m.value_source(id) == Some(ValueSource::CommandLine)
    })
}

/// `opts` with the default pipeline set when the command line gives no link-selection option.
fn with_default(mut opts: AlignOpts, m: Option<&ArgMatches>, quiet: bool) -> AlignOpts {
    if m.is_some_and(|m| !selection_given(m)) {
        opts.apply_default(&DEFAULT_PIPELINE);
        info(quiet, "pipeline", DEFAULT_PIPELINE.args().join(" "));
    }
    opts
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(c) => c,
        Err(e) => e.exit(),
    };
    let sub = matches.subcommand().map(|(_, m)| m);
    let result = match cli.command {
        Command::Stats { src, tgt, max_len } => read(&src, &tgt, max_len).map(|tc| {
            println!("{}", tc.summary());
        }),
        Command::Count {
            src,
            tgt,
            max_len,
            threads,
            granularity,
            count_mode,
            bpe,
            save,
        } => count(
            src,
            tgt,
            max_len,
            threads,
            granularity,
            count_mode,
            bpe,
            save,
        ),
        Command::Segment(SegmentCmd::Train {
            src,
            tgt,
            output,
            merges,
            bpe,
            max_len,
        }) => segment_train(src, tgt, output, merges, bpe, max_len),
        Command::Segment(SegmentCmd::Apply {
            codes,
            input,
            output,
            threads,
        }) => segment_apply(codes, input, output, threads),
        Command::Spans(SpansCmd::Learn {
            src,
            tgt,
            output,
            merges,
            batch,
            min_count,
            max_words,
            npmi,
            entropy,
            link_rate,
            links,
            stem,
            threads,
            quiet,
        }) => {
            let (ns, nt) = match merges[..] {
                [n] => (n, n),
                [a, b] => (a, b),
                _ => {
                    eprintln!("coalign: error: --merges takes N or N_SRC,N_TGT");
                    return ExitCode::FAILURE;
                }
            };
            let opts = LearnOptions {
                merges: 0,
                batch,
                min_count,
                max_words: max_words.max(2),
                npmi,
                entropy,
                link_rate,
            };
            spans_learn(
                src,
                tgt,
                output,
                (ns, nt),
                opts,
                links,
                stem,
                threads,
                quiet,
            )
        }
        Command::Spans(SpansCmd::Apply {
            merges,
            src,
            tgt,
            output,
            stem,
            threads,
        }) => spans_apply(merges, src, tgt, output, stem, threads),
        Command::Train {
            src,
            tgt,
            output,
            symmetrize,
            save,
            max_len,
            threads,
            opts,
            count_mode,
            bpe,
            res,
            quiet,
        } => {
            let opts = with_default(opts, sub, quiet);
            res.options().and_then(|res| {
                train_cmd(
                    src, tgt, output, symmetrize, save, max_len, threads, opts, count_mode, bpe,
                    res, quiet,
                )
            })
        }
        Command::GlossaryAlign {
            src,
            tgt,
            output,
            theta,
            solver,
            raw,
            threads,
            res,
            quiet,
        } => res.options().and_then(|res| {
            glossary_align_cmd(src, tgt, output, theta, solver, raw, threads, res, quiet)
        }),
        Command::Align {
            model,
            src,
            tgt,
            output,
            symmetrize,
            direction,
            write_all,
            threads,
            opts,
            quiet,
        } => {
            let opts = with_default(opts, sub, quiet);
            align_cmd(
                model, src, tgt, output, symmetrize, direction, write_all, threads, opts, quiet,
            )
        }
        Command::Symmetrize {
            fwd,
            inv,
            src,
            tgt,
            method,
            output,
        } => symmetrize_cmd(fwd, inv, src, tgt, method, output),
        Command::Classes {
            model,
            src,
            tgt,
            k,
            iters,
            output,
            threads,
            quiet,
        } => classes_cmd(model, src, tgt, k, iters, output, threads, quiet),
        Command::Candidates {
            model,
            src,
            tgt,
            k,
            mode,
            strategy,
            metric,
            raw,
            granularity,
            max_units,
            hybrid,
            feedback,
            feedback_links,
            feedback_corpus,
            scores,
            output,
            threads,
        } => candidates_cmd(
            model,
            src,
            tgt,
            strategy.unwrap_or(CandidateStrategy::TopK(mode, k)),
            metric,
            raw,
            granularity,
            max_units,
            hybrid,
            feedback.map(|f| {
                (
                    f,
                    feedback_links.expect("clap requires it"),
                    feedback_corpus,
                )
            }),
            scores,
            output,
            threads,
        ),
        Command::Assoc {
            args,
            model,
            metric,
            top,
            max_len,
        } => assoc(args, model, metric, top, max_len),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("coalign: error: {e}");
            ExitCode::FAILURE
        }
    }
}
