//! Optional resources in a run: the glossary and morphology options of
//! `coalign train` and `glossary-align`, loaded once and turned into evidence sources.
//!
//! Without any resource option nothing here runs, and the statistical pipeline is unchanged
//! byte for byte. With them:
//! - the glossary source (`--gloss γ`) and the lemma-association source (`--lemma L`) join the
//!   word association of the first pass, with constant weights: `W = (1 − γ − L)·Ŝ_word +
//!   γ·Ĝ + L·Ŝ_lemma`, each term divided by its matrix maximum ("hybrid", §9.6);
//!   on a hybrid first pass (`-g ... --hybrid`) they take `γ` and `L` and the word and subword
//!   weights are scaled by `1 − γ − L`;
//! - `--gloss2 γ₂` mixes the glossary into the second (feedback) pass the same way;
//! - `--glossary-blocks bonus` puts multiword blocks into the glossary matrix, and
//!   `--glossary-blocks links` gives a greedy second pass block candidates
//!   ([`crate::solve::greedy::BlockGreedy`]).
//!
//! The library modules are behind the cargo features `glossary` and `morph`; without them,
//! [`Resources::load`] refuses any resource option.

use std::path::PathBuf;

use crate::aggregate::{
    AggSource, EvidenceAggregator, EvidenceSource, Scaling, Weighting, WordSource,
};
use crate::driver::Report;
use crate::input::TrainingCorpus;
use crate::matrix::ScoreSource;
use crate::metric::Metric;
use crate::solve::greedy::BlockFinder;
use swa_common::corpus::Vocab;

/// What to do with multiword glossary entries (E-G3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockMode {
    /// Ignore them.
    #[default]
    None,
    /// Add each matched block to the glossary matrix.
    Bonus,
    /// Block candidates in a greedy second pass.
    Links,
}

impl std::str::FromStr for BlockMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(BlockMode::None),
            "bonus" => Ok(BlockMode::Bonus),
            "links" => Ok(BlockMode::Links),
            _ => Err(format!(
                "unknown --glossary-blocks {s:?} (none, bonus or links)"
            )),
        }
    }
}

/// The resource options (strings are parsed in [`Resources::load`], so that a build without
/// the features can still name them in its error).
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceOptions {
    pub glossary: Option<PathBuf>,
    /// The corpus source side's language in the glossary: `en` or `is`.
    pub glossary_src: String,
    /// `surface`, `lemma` or `both`.
    pub glossary_match: String,
    pub glossary_rho: f32,
    /// `uniform` or `score`.
    pub glossary_weight: String,
    pub glossary_blocks: BlockMode,
    /// Glossary weight in the first pass and in the second pass.
    pub gloss: f64,
    pub gloss2: f64,
    /// BÍN form list (`SHsnid.csv`) and the corpus side it analyses.
    pub bin: Option<PathBuf>,
    pub bin_tgt: bool,
    /// English suffix rules on the other side.
    pub en_rules: bool,
    /// Weight of lemma association in the first pass.
    pub lemma: f64,
}

impl Default for ResourceOptions {
    fn default() -> Self {
        ResourceOptions {
            glossary: None,
            glossary_src: "en".into(),
            glossary_match: "both".into(),
            glossary_rho: 0.5,
            glossary_weight: "uniform".into(),
            glossary_blocks: BlockMode::None,
            gloss: 0.0,
            gloss2: 0.0,
            bin: None,
            bin_tgt: true,
            en_rules: false,
            lemma: 0.0,
        }
    }
}

impl ResourceOptions {
    /// Whether any resource is asked for.
    pub fn any(&self) -> bool {
        self.glossary.is_some() || self.bin.is_some() || self.en_rules
    }

    /// Check the weights and that each weight has its resource.
    pub fn check(&self) -> Result<(), String> {
        for (name, w) in [
            ("--gloss", self.gloss),
            ("--gloss2", self.gloss2),
            ("--lemma", self.lemma),
        ] {
            if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
                return Err(format!("{name} must be in [0, 1], got {w}"));
            }
        }
        if self.gloss + self.lemma > 1.0 {
            return Err("--gloss + --lemma must be at most 1".into());
        }
        let uses_glossary =
            self.gloss > 0.0 || self.gloss2 > 0.0 || self.glossary_blocks != BlockMode::None;
        if uses_glossary && self.glossary.is_none() {
            return Err("--gloss, --gloss2 and --glossary-blocks need --glossary".into());
        }
        if self.lemma > 0.0 && self.bin.is_none() && !self.en_rules {
            return Err("--lemma needs --bin and/or --en-rules".into());
        }
        if !(self.glossary_rho.is_finite() && self.glossary_rho > 0.0) {
            return Err("--glossary-rho must be > 0".into());
        }
        Ok(())
    }
}

/// Lemma tables of both sides and the lemma-level counts' lexicon.
#[cfg(feature = "morph")]
pub struct LemmaEvidence {
    pub src: crate::units::SegmentationTable,
    pub tgt: crate::units::SegmentationTable,
    pub lex: crate::lexicon::Lexicon,
}

/// The loaded resources of a run.
pub struct Resources {
    pub opts: ResourceOptions,
    #[cfg(feature = "glossary")]
    pub glossary: Option<crate::glossary::GlossaryLexicon>,
    #[cfg(feature = "morph")]
    pub lemma: Option<LemmaEvidence>,
}

#[cfg(feature = "morph")]
fn info(rep: &dyn Report, key: &str, value: impl std::fmt::Display) {
    rep.info(key, &value);
}

impl Resources {
    /// No resources.
    pub fn none() -> Resources {
        Resources {
            opts: ResourceOptions::default(),
            #[cfg(feature = "glossary")]
            glossary: None,
            #[cfg(feature = "morph")]
            lemma: None,
        }
    }

    /// Load what `opts` asks for against the corpus vocabularies; `tc` (the training corpus)
    /// is needed for lemma counts (`--lemma`), counted for `metric`.
    #[allow(unused_variables)]
    pub fn load(
        opts: &ResourceOptions,
        (src_vocab, tgt_vocab): (&Vocab, &Vocab),
        tc: Option<&TrainingCorpus>,
        metric: Metric,
        rep: &mut dyn Report,
    ) -> Result<Resources, String> {
        opts.check()?;
        if !opts.any() {
            return Ok(Resources::none());
        }
        #[cfg(not(feature = "morph"))]
        return Err("built without the \"morph\" feature (glossary and BÍN options)".into());
        #[cfg(feature = "morph")]
        {
            use crate::morph::{english_rules, load_bin, Analyser, LemmaSegmenter};
            let mut r = Resources::none();
            r.opts = opts.clone();
            // BÍN for one side, English rules (restricted to the corpus vocabulary) for the
            // other, for lemma counting.
            let bin: Option<Analyser> = match &opts.bin {
                Some(p) => {
                    let v = if opts.bin_tgt { tgt_vocab } else { src_vocab };
                    let (a, st) = load_bin(p, v)?;
                    info(rep, "bin_lines", st.lines);
                    info(rep, "bin_analysed_words", st.analysed_words);
                    info(rep, "bin_ambiguous_words", st.ambiguous_words);
                    info(rep, "bin_lemmas", st.lemmas);
                    info(rep, "bin_load_s", format!("{:.3}", st.seconds));
                    info(
                        rep,
                        "bin_mib",
                        format!("{:.1}", a.memory_bytes() as f64 / 1048576.0),
                    );
                    rep.lap("bin");
                    Some(a)
                }
                None => None,
            };
            let other = if opts.bin_tgt { src_vocab } else { tgt_vocab };
            if opts.lemma > 0.0 {
                let tc = tc.ok_or("--lemma needs the training corpus")?;
                let rules = opts
                    .en_rules
                    .then(|| english_rules(other, |w| other.get(w) != swa_common::corpus::UNK));
                let (sp, tp): (Option<&dyn crate::morph::MorphologyProvider>, _) = if opts.bin_tgt {
                    (rules.as_ref().map(|a| a as _), bin.as_ref().map(|a| a as _))
                } else {
                    (bin.as_ref().map(|a| a as _), rules.as_ref().map(|a| a as _))
                };
                let (ss, ts) = rayon::join(
                    || LemmaSegmenter::new(src_vocab, sp).table(src_vocab),
                    || LemmaSegmenter::new(tgt_vocab, tp).table(tgt_vocab),
                );
                info(
                    rep,
                    "lemma_units",
                    format!("{} {}", ss.units().len(), ts.units().len()),
                );
                rep.lap("lemma_tables");
                let uc = crate::units::UnitCorpus::new(tc, &ss, &ts)?;
                let counts =
                    crate::cooc::CoocCounts::count_units(&uc, crate::cooc::CountMode::Binary)?;
                info(rep, "lemma_nnz", counts.nnz());
                info(
                    rep,
                    "lemma_counts_mib",
                    format!("{:.1}", counts.memory_bytes() as f64 / 1048576.0),
                );
                rep.lap("lemma_count");
                let mut lex = crate::lexicon::Lexicon::new(counts);
                lex.materialize(metric);
                rep.lap("lemma_score");
                r.lemma = Some(LemmaEvidence {
                    src: ss,
                    tgt: ts,
                    lex,
                });
            }
            if let Some(path) = &opts.glossary {
                #[cfg(not(feature = "glossary"))]
                return Err(format!(
                    "{}: built without the \"glossary\" feature",
                    path.display()
                ));
                #[cfg(feature = "glossary")]
                {
                    use crate::glossary::{
                        load_glossary, GlossaryKeys, GlossaryLexicon, GlossaryOptions,
                        SourceLanguage,
                    };
                    let source: SourceLanguage = opts.glossary_src.parse()?;
                    let gopts = GlossaryOptions {
                        source,
                        matching: opts.glossary_match.parse()?,
                        rho: opts.glossary_rho,
                        weight: opts.glossary_weight.parse()?,
                        blocks: opts.glossary_blocks == BlockMode::Bonus,
                    };
                    let (entries, st) = load_glossary(path)?;
                    info(rep, "glossary_entries", st.entries);
                    info(rep, "glossary_skipped", st.skipped);
                    info(rep, "glossary_load_s", format!("{:.3}", st.seconds));
                    let keys = GlossaryKeys::new(&entries, source);
                    // The English side's lemmas for matching: rules restricted to the
                    // glossary's English keys.
                    let en_is_src = source == SourceLanguage::English;
                    let en_vocab = if en_is_src { src_vocab } else { tgt_vocab };
                    let en_keys = if en_is_src { &keys.src } else { &keys.tgt };
                    let rules = opts.en_rules.then(|| {
                        english_rules(en_vocab, |w| en_keys.get(w) != swa_common::corpus::UNK)
                    });
                    // BÍN analyses the Icelandic side; it must be the side --bin-side names.
                    let is_tgt = en_is_src;
                    if bin.is_some() && is_tgt != opts.bin_tgt {
                        return Err(
                            "--bin-side must be the Icelandic side of --glossary-src".into()
                        );
                    }
                    let (sp, tp): (Option<&dyn crate::morph::MorphologyProvider>, _) = if en_is_src
                    {
                        (rules.as_ref().map(|a| a as _), bin.as_ref().map(|a| a as _))
                    } else {
                        (bin.as_ref().map(|a| a as _), rules.as_ref().map(|a| a as _))
                    };
                    let (lex, bs) = GlossaryLexicon::new(
                        &entries,
                        &keys,
                        gopts,
                        (src_vocab, tgt_vocab),
                        (sp, tp),
                    );
                    info(rep, "glossary_single_entries", bs.single_entries);
                    info(rep, "glossary_phrase_entries", bs.phrase_entries);
                    info(
                        rep,
                        "glossary_words",
                        format!(
                            "{} {} (lemma only {} {})",
                            bs.src_words, bs.tgt_words, bs.src_lemma_only, bs.tgt_lemma_only
                        ),
                    );
                    info(
                        rep,
                        "glossary_mib",
                        format!("{:.1}", bs.memory_bytes as f64 / 1048576.0),
                    );
                    rep.lap("glossary");
                    r.glossary = Some(lex);
                }
            }
            Ok(r)
        }
    }

    /// The glossary as a matrix source (glossary-only alignment).
    pub fn glossary_source(&self) -> Option<&dyn ScoreSource> {
        #[cfg(feature = "glossary")]
        if let Some(g) = &self.glossary {
            return Some(g);
        }
        None
    }

    /// The block finder of `--glossary-blocks links`.
    pub fn block_finder(&self) -> Option<&dyn BlockFinder> {
        if self.opts.glossary_blocks != BlockMode::Links {
            return None;
        }
        #[cfg(feature = "glossary")]
        if let Some(g) = &self.glossary {
            return Some(g);
        }
        None
    }

    /// The lemma lexicon (to wrap with per-row hash tables like the word lexicon).
    pub fn lemma_lexicon(&self) -> Option<&crate::lexicon::Lexicon> {
        #[cfg(feature = "morph")]
        if let Some(l) = &self.lemma {
            return Some(&l.lex);
        }
        None
    }

    /// The extra evidence of a pass with their weights: the glossary (`--gloss`, or
    /// `--gloss2` in the second pass) and, in the first pass, the lemma association scored by
    /// `lemma_lex` (the lemma lexicon, possibly with hash rows).
    #[allow(unused_variables)]
    pub fn extras<'a>(
        &'a self,
        second: bool,
        lemma_lex: Option<&'a dyn ScoreSource>,
    ) -> Vec<(Box<dyn EvidenceSource + 'a>, f64)> {
        #[allow(unused_mut)]
        let mut out: Vec<(Box<dyn EvidenceSource + 'a>, f64)> = Vec::new();
        #[cfg(feature = "glossary")]
        if let Some(g) = &self.glossary {
            let w = if second {
                self.opts.gloss2
            } else {
                self.opts.gloss
            };
            if w > 0.0 {
                out.push((Box::new(crate::glossary::GlossarySource(g)), w));
            }
        }
        #[cfg(feature = "morph")]
        if let (false, Some(le), Some(lex)) = (second, &self.lemma, lemma_lex) {
            if self.opts.lemma > 0.0 {
                out.push((
                    Box::new(crate::aggregate::TableSource {
                        name: "lemma",
                        src: &le.src,
                        tgt: &le.tgt,
                        lex,
                        agg: crate::aggregate::UnitAgg::Max,
                    }),
                    self.opts.lemma,
                ));
            }
        }
        out
    }
}

/// Word association mixed with `extras` (weights `λ_k`, the word source getting `1 − Σ λ_k`)
/// as one matrix source, or `None` without extras (then use `word` itself: unchanged output).
pub fn mix<'a>(
    word: &'a dyn ScoreSource,
    extras: Vec<(Box<dyn EvidenceSource + 'a>, f64)>,
) -> Option<AggSource<'a>> {
    if extras.is_empty() {
        return None;
    }
    let total: f64 = extras.iter().map(|x| x.1).sum();
    let mut agg = EvidenceAggregator::new(
        Box::new(WordSource(word)),
        (1.0 - total).max(0.0),
        &[],
        &[],
        Scaling::Max,
        Weighting::Constant,
    );
    for (s, w) in extras {
        agg = agg.add(s, w);
    }
    Some(AggSource(agg))
}

/// Add `extras` to a hybrid aggregator so that they get exactly their weights `λ_k` under
/// constant weighting (the aggregator's own sources scaled by `1 − Σ λ_k`); under
/// frequency-aware weighting they share `1 − λ_word` with the subword source in proportion
/// `λ_k / (1 − Σ λ_k)` to its 1.
pub fn add_extras<'a>(
    mut agg: EvidenceAggregator<'a>,
    extras: Vec<(Box<dyn EvidenceSource + 'a>, f64)>,
) -> Result<EvidenceAggregator<'a>, String> {
    let total: f64 = extras.iter().map(|x| x.1).sum();
    if extras.is_empty() {
        return Ok(agg);
    }
    if total >= 1.0 {
        return Err("on a hybrid pass, --gloss + --lemma must be below 1".into());
    }
    for (s, w) in extras {
        agg = agg.add(s, w / (1.0 - total));
    }
    Ok(agg)
}

/// A `&dyn ScoreSource` as a sized source (for functions that take `&impl ScoreSource`).
pub struct DynSource<'a>(pub &'a dyn ScoreSource);

impl ScoreSource for DynSource<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], s: &mut crate::matrix::FillScratch) {
        self.0.fill(src, tgt, out, s)
    }
}
