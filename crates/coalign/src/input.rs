//! Training input: a [`Corpus`] with integer pair weights, and a summary of what was read.
//!
//! `swa_common` stores the weight of a merged (deduplicated) sentence pair as `f32`. Exact
//! co-occurrence counting needs integers, so [`TrainingCorpus`] converts them once, checking
//! that every weight is a whole number that fits in a `u32`. Plain-text input always gives whole
//! weights (the reader refuses merged counts above 2^24, where `f32` stops being exact).

use std::fmt;
use std::path::Path;

use swa_common::corpus::{Corpus, CorpusError, ReadOptions};

/// Errors building a training corpus.
#[derive(Debug)]
pub enum InputError {
    /// The corpus reader failed.
    Corpus(CorpusError),
    /// A pair weight is not a positive whole number representable as `u32`.
    NonIntegerWeight { pair: usize, weight: f32 },
    /// The total weight (the `N` of the contingency tables) does not fit in a `u32`.
    TooManyPairs { total: u64 },
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InputError::Corpus(e) => write!(f, "{e}"),
            InputError::NonIntegerWeight { pair, weight } => write!(
                f,
                "sentence pair {pair} has weight {weight}, which is not a positive whole number; \
                 exact co-occurrence counting needs integer weights"
            ),
            InputError::TooManyPairs { total } => write!(
                f,
                "the corpus has {total} sentence pairs (counting duplicates), more than {}",
                u32::MAX
            ),
        }
    }
}

impl std::error::Error for InputError {}

impl From<CorpusError> for InputError {
    fn from(e: CorpusError) -> Self {
        InputError::Corpus(e)
    }
}

/// A corpus ready for counting: the `swa_common` corpus plus integer weights.
#[derive(Clone, Debug)]
pub struct TrainingCorpus {
    pub corpus: Corpus,
    /// Weight of each (deduplicated) pair, as an integer.
    pub weights: Vec<u32>,
    /// Sum of the weights: the number of sentence pairs `N` in the contingency tables.
    pub n: u32,
}

impl TrainingCorpus {
    /// Wrap a corpus, converting its weights to integers.
    pub fn new(corpus: Corpus) -> Result<Self, InputError> {
        let mut weights = Vec::with_capacity(corpus.n_pairs());
        let mut total: u64 = 0;
        for (pair, &w) in corpus.weights.iter().enumerate() {
            if !(w >= 1.0 && w.fract() == 0.0 && w <= u32::MAX as f32) {
                return Err(InputError::NonIntegerWeight { pair, weight: w });
            }
            let w = w as u32;
            total += u64::from(w);
            weights.push(w);
        }
        let n = u32::try_from(total).map_err(|_| InputError::TooManyPairs { total })?;
        Ok(TrainingCorpus { corpus, weights, n })
    }

    /// Read two line-aligned plain-text files.
    pub fn from_files(
        src: impl AsRef<Path>,
        tgt: impl AsRef<Path>,
        opts: &ReadOptions,
    ) -> Result<Self, InputError> {
        Self::new(Corpus::from_files(src, tgt, opts)?)
    }

    /// Build from in-memory line-aligned sentences.
    pub fn from_lines<S: AsRef<[u8]> + Sync>(
        src: &[S],
        tgt: &[S],
        opts: &ReadOptions,
    ) -> Result<Self, InputError> {
        Self::new(Corpus::from_lines(src, tgt, opts)?)
    }

    /// Summary statistics of the corpus as read.
    pub fn summary(&self) -> CorpusSummary {
        let c = &self.corpus;
        let tokens = |side: &swa_common::corpus::Side| -> u64 {
            (0..c.n_pairs())
                .map(|i| side.sentence(i).len() as u64)
                .sum()
        };
        CorpusSummary {
            lines: c.stats.lines,
            empty: c.stats.empty,
            too_long: c.stats.too_long,
            duplicates: c.stats.duplicates,
            pairs: c.n_pairs(),
            n: self.n,
            src_vocab: c.src_vocab.len() - 2,
            tgt_vocab: c.tgt_vocab.len() - 2,
            src_tokens: tokens(&c.src),
            tgt_tokens: tokens(&c.tgt),
            src_max_len: c.src.max_len(),
            tgt_max_len: c.tgt.max_len(),
        }
    }
}

/// Sentences of new text, encoded with an existing vocabulary (for aligning with a saved model):
/// one sentence per input line, nothing skipped or merged, unknown words as `UNK`.
#[derive(Clone, Debug)]
pub struct EncodedText {
    pub tokens: Vec<u32>,
    /// Sentence boundaries into `tokens`: always `len() + 1` entries, the first 0.
    pub offsets: Vec<usize>,
}

impl Default for EncodedText {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            offsets: vec![0],
        }
    }
}

impl EncodedText {
    /// Encode `lines` (split on ASCII whitespace exactly as training splits them) with `vocab`.
    pub fn new<S: AsRef<[u8]> + Sync>(lines: &[S], vocab: &swa_common::corpus::Vocab) -> Self {
        use rayon::prelude::*;
        let per_line: Vec<Vec<u32>> = lines
            .par_iter()
            .map(|l| {
                swa_common::corpus::tokens(l.as_ref())
                    .map(|w| vocab.get(w))
                    .collect()
            })
            .collect();
        let mut out = EncodedText {
            tokens: Vec::with_capacity(per_line.iter().map(Vec::len).sum()),
            offsets: Vec::with_capacity(lines.len() + 1),
        };
        out.offsets.push(0);
        for s in per_line {
            out.tokens.extend_from_slice(&s);
            out.offsets.push(out.tokens.len());
        }
        out
    }

    /// Number of sentences.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether there are no sentences.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Tokens of sentence `i`.
    pub fn sentence(&self, i: usize) -> &[u32] {
        &self.tokens[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Length of the longest sentence.
    pub fn max_len(&self) -> usize {
        self.offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
    }
}

/// What was read: line counts as in gizapp's `corpus_stats`, plus sizes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusSummary {
    /// Input lines.
    pub lines: usize,
    /// Lines skipped because a side was empty.
    pub empty: usize,
    /// Lines skipped because a side exceeded `max_len`.
    pub too_long: usize,
    /// Kept lines merged into an earlier identical pair.
    pub duplicates: usize,
    /// Distinct sentence pairs after merging.
    pub pairs: usize,
    /// Sentence pairs counting duplicates (`N`).
    pub n: u32,
    /// Distinct source words (without NULL and UNK).
    pub src_vocab: usize,
    /// Distinct target words (without NULL and UNK).
    pub tgt_vocab: usize,
    /// Source tokens over distinct pairs.
    pub src_tokens: u64,
    /// Target tokens over distinct pairs.
    pub tgt_tokens: u64,
    /// Longest source sentence.
    pub src_max_len: usize,
    /// Longest target sentence.
    pub tgt_max_len: usize,
}

impl fmt::Display for CorpusSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "lines\t{}", self.lines)?;
        writeln!(f, "empty\t{}", self.empty)?;
        writeln!(f, "too_long\t{}", self.too_long)?;
        writeln!(f, "duplicates\t{}", self.duplicates)?;
        writeln!(f, "pairs\t{}", self.pairs)?;
        writeln!(f, "n\t{}", self.n)?;
        writeln!(f, "src_vocab\t{}", self.src_vocab)?;
        writeln!(f, "tgt_vocab\t{}", self.tgt_vocab)?;
        writeln!(f, "src_tokens\t{}", self.src_tokens)?;
        writeln!(f, "tgt_tokens\t{}", self.tgt_tokens)?;
        writeln!(f, "src_max_len\t{}", self.src_max_len)?;
        write!(f, "tgt_max_len\t{}", self.tgt_max_len)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_encoded_text_is_empty() {
        let t = EncodedText::default();
        assert_eq!(t.len(), 0);
        assert!(t.is_empty());
        assert_eq!(t.max_len(), 0);
        let t = EncodedText::new::<&[u8]>(&[], &swa_common::corpus::Vocab::default());
        assert!(t.is_empty());
    }

    use super::*;

    fn opts() -> ReadOptions {
        ReadOptions::default()
    }

    #[test]
    fn duplicates_become_integer_weights() {
        let src = ["a b", "a b", "c", ""];
        let tgt = ["x y", "x y", "z", "w"];
        let tc = TrainingCorpus::from_lines(&src, &tgt, &opts()).unwrap();
        assert_eq!(tc.weights, vec![2, 1]);
        assert_eq!(tc.n, 3);
        let s = tc.summary();
        assert_eq!(
            (s.lines, s.empty, s.duplicates, s.pairs, s.n),
            (4, 1, 1, 2, 3)
        );
        assert_eq!((s.src_vocab, s.tgt_vocab), (3, 3));
        assert_eq!((s.src_tokens, s.tgt_tokens), (3, 3));
    }

    #[test]
    fn too_long_lines_are_counted_and_skipped() {
        let o = ReadOptions {
            max_len: 2,
            ..ReadOptions::default()
        };
        let tc = TrainingCorpus::from_lines(&["a b c", "a"], &["x", "y"], &o).unwrap();
        let s = tc.summary();
        assert_eq!((s.too_long, s.pairs, s.n), (1, 1, 1));
        assert_eq!(tc.corpus.pair_of_line(0), None);
        assert_eq!(tc.corpus.pair_of_line(1), Some(0));
    }

    #[test]
    fn encoding_new_text_with_a_vocabulary() {
        let tc = TrainingCorpus::from_lines(&["a b", "c"], &["x", "y"], &opts()).unwrap();
        let v = &tc.corpus.src_vocab;
        let e = EncodedText::new(&["b  a zz", "", "c\tc"], v);
        assert_eq!(e.len(), 3);
        assert_eq!(
            e.sentence(0),
            [v.get(b"b"), v.get(b"a"), swa_common::corpus::UNK]
        );
        assert!(e.sentence(1).is_empty());
        assert_eq!(e.sentence(2), [v.get(b"c"); 2]);
        assert_eq!(e.max_len(), 3);
    }

    #[test]
    fn fractional_weights_are_rejected() {
        let mut c = Corpus::from_lines(&["a"], &["x"], &opts()).unwrap();
        c.weights[0] = 1.5;
        assert!(matches!(
            TrainingCorpus::new(c),
            Err(InputError::NonIntegerWeight { pair: 0, .. })
        ));
    }
}
