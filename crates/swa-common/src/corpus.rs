//! Parallel corpus loading: tokenisation, vocabulary interning, flat sentence storage,
//! duplicate merging and GIZA++ `.vcb` / `.snt` interoperability.
//!
//! Tokens are raw byte strings split on ASCII whitespace, so any ASCII-compatible encoding
//! (UTF-8, Latin-1, ...) is handled without decoding. Word id 0 is NULL and id 1 is reserved
//! for unknown words, matching GIZA++ conventions; real words start at id 2.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Id of the empty (NULL) word.
pub const NULL: u32 = 0;
/// Id reserved for words not in the vocabulary (used by forced alignment).
pub const UNK: u32 = 1;
/// First id given to a real word.
pub const FIRST_WORD: u32 = 2;

/// `line_pair` entry for an input line that was not kept.
const SKIPPED: u32 = u32::MAX;

/// Errors from reading or writing corpora.
#[derive(Debug)]
pub enum CorpusError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    LineCountMismatch {
        src_lines: usize,
        tgt_lines: usize,
    },
    MissingSeparator {
        line: usize,
    },
    Format {
        path: PathBuf,
        line: usize,
        msg: String,
    },
    TooManyLines,
    /// Identical pairs whose summed weight cannot be counted exactly; `line` is the first
    /// (1-based) input line of the pair.
    WeightOverflow {
        line: usize,
    },
}

impl fmt::Display for CorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CorpusError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            CorpusError::LineCountMismatch {
                src_lines,
                tgt_lines,
            } => write!(
                f,
                "source and target have different line counts ({src_lines} vs {tgt_lines})"
            ),
            CorpusError::MissingSeparator { line } => {
                write!(f, "line {line}: missing ' ||| ' separator")
            }
            CorpusError::Format { path, line, msg } => {
                write!(f, "{}:{line}: {msg}", path.display())
            }
            CorpusError::TooManyLines => write!(f, "corpus has more than 2^32-1 lines"),
            CorpusError::WeightOverflow { line } => write!(
                f,
                "line {line}: identical sentence pairs add up to a weight that cannot be counted exactly"
            ),
        }
    }
}

impl std::error::Error for CorpusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CorpusError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

fn io_err(path: &Path) -> impl FnOnce(io::Error) -> CorpusError + '_ {
    move |source| CorpusError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Options for corpus loading.
#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// Pairs where either side has more tokens than this are skipped (GIZA++ `-ml`).
    pub max_len: usize,
    /// Merge identical sentence pairs into one pair with a summed weight.
    pub dedup: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            max_len: 100,
            dedup: true,
        }
    }
}

/// A vocabulary: word bytes ↔ dense `u32` ids, with corpus frequencies.
#[derive(Clone, Debug)]
pub struct Vocab {
    words: Vec<Box<[u8]>>,
    index: FxHashMap<Box<[u8]>, u32>,
    freq: Vec<u64>,
}

impl Default for Vocab {
    fn default() -> Self {
        Self::new()
    }
}

impl Vocab {
    /// An empty vocabulary holding only the reserved NULL and UNK ids.
    pub fn new() -> Self {
        Vocab {
            words: vec![b"NULL".to_vec().into(), b"UNK".to_vec().into()],
            index: FxHashMap::default(),
            freq: vec![0, 0],
        }
    }

    /// Rebuild a vocabulary from its words in id order (ids `FIRST_WORD..`) and their
    /// frequencies. Returns `None` if a word is repeated.
    pub fn from_words(words: Vec<Vec<u8>>, freq: Vec<u64>) -> Option<Self> {
        assert_eq!(words.len(), freq.len());
        let mut v = Vocab::new();
        for (w, &f) in words.iter().zip(&freq) {
            let before = v.len();
            let id = v.intern(w);
            if id as usize != before {
                return None;
            }
            v.freq[id as usize] = f;
        }
        Some(v)
    }

    /// Number of ids, including the two reserved ones.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// True when no real word has been added.
    pub fn is_empty(&self) -> bool {
        self.words.len() == FIRST_WORD as usize
    }

    /// Id of `word`, adding it if new.
    pub fn intern(&mut self, word: &[u8]) -> u32 {
        if let Some(&id) = self.index.get(word) {
            return id;
        }
        let id = u32::try_from(self.words.len()).expect("vocabulary exceeds u32 ids");
        let boxed: Box<[u8]> = word.into();
        self.words.push(boxed.clone());
        self.index.insert(boxed, id);
        self.freq.push(0);
        id
    }

    /// Id of `word`, or [`UNK`] if absent.
    pub fn get(&self, word: &[u8]) -> u32 {
        self.index.get(word).copied().unwrap_or(UNK)
    }

    /// Bytes of word `id` (`NULL` and `UNK` for the reserved ids).
    pub fn word(&self, id: u32) -> &[u8] {
        &self.words[id as usize]
    }

    /// Corpus frequency of word `id` (summed over sentence-pair weights).
    pub fn freq(&self, id: u32) -> u64 {
        self.freq[id as usize]
    }

    /// Ids of real words, in id order.
    pub fn ids(&self) -> std::ops::Range<u32> {
        FIRST_WORD..self.words.len() as u32
    }
}

/// One side of a corpus: all sentences as one flat token array plus offsets.
#[derive(Clone, Debug, Default)]
pub struct Side {
    tokens: Vec<u32>,
    offsets: Vec<usize>,
}

impl Side {
    fn from_parts(tokens: Vec<u32>, offsets: Vec<usize>) -> Self {
        debug_assert_eq!(offsets.first().copied(), Some(0));
        debug_assert_eq!(offsets.last().copied(), Some(tokens.len()));
        Side { tokens, offsets }
    }

    /// Number of sentences.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Tokens of sentence `i`.
    #[inline]
    pub fn sentence(&self, i: usize) -> &[u32] {
        &self.tokens[self.offsets[i]..self.offsets[i + 1]]
    }

    /// All tokens, concatenated.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Sentence offsets into [`Side::tokens`] (`len() + 1` entries).
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// A copy holding, of each sentence `i`, only its first `len(i)` tokens (`len(i)` at most
    /// the sentence length).
    pub fn truncated(&self, len: impl Fn(usize) -> usize) -> Side {
        let mut tokens = Vec::new();
        let mut offsets = Vec::with_capacity(self.offsets.len());
        offsets.push(0);
        for i in 0..self.len() {
            let s = self.sentence(i);
            tokens.extend_from_slice(&s[..len(i).min(s.len())]);
            offsets.push(tokens.len());
        }
        Side::from_parts(tokens, offsets)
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

/// Counts of input lines by what happened to them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadStats {
    /// Input lines read.
    pub lines: usize,
    /// Lines skipped because either side was empty.
    pub empty: usize,
    /// Lines skipped because either side exceeded `max_len`.
    pub too_long: usize,
    /// Kept lines merged into an earlier identical pair.
    pub duplicates: usize,
}

/// A parallel corpus of sentence pairs with weights.
#[derive(Clone, Debug)]
pub struct Corpus {
    pub src_vocab: Vocab,
    pub tgt_vocab: Vocab,
    pub src: Side,
    pub tgt: Side,
    /// Weight (occurrence count) of each pair.
    pub weights: Vec<f32>,
    /// Per input line: index of its pair, or `SKIPPED`.
    line_pair: Vec<u32>,
    pub stats: LoadStats,
}

impl Corpus {
    /// Number of (deduplicated) sentence pairs.
    pub fn n_pairs(&self) -> usize {
        self.weights.len()
    }

    /// Source and target tokens of pair `i`.
    #[inline]
    pub fn pair(&self, i: usize) -> (&[u32], &[u32]) {
        (self.src.sentence(i), self.tgt.sentence(i))
    }

    /// A 64-bit fingerprint of the training text as the models see it, saved in model files so
    /// that `resume` can tell whether it is given the same corpus.
    ///
    /// FNV-1a (64 bit: offset basis 0xcbf29ce484222325, prime 0x100000001b3) over, in order and
    /// as little-endian 64-bit words: the length of the longest sentence on either side, the
    /// number of pairs, and for every pair its weight bits (`f32::to_bits`), the length of the
    /// source sentence and its token ids, and the same for the target sentence. FNV-1a is
    /// specified here rather than taken from the standard library's hasher because that one is
    /// not stable across Rust versions.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut put = |x: u64| {
            for b in x.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        put(self.src.max_len().max(self.tgt.max_len()) as u64);
        put(self.n_pairs() as u64);
        for i in 0..self.n_pairs() {
            put(self.weights[i].to_bits() as u64);
            for side in [&self.src, &self.tgt] {
                let s = side.sentence(i);
                put(s.len() as u64);
                for &t in s {
                    put(t as u64);
                }
            }
        }
        h
    }

    /// Number of input lines, including skipped ones.
    pub fn n_lines(&self) -> usize {
        self.line_pair.len()
    }

    /// Pair index of input line `line` (0-based), or `None` if it was skipped.
    pub fn pair_of_line(&self, line: usize) -> Option<usize> {
        match self.line_pair[line] {
            SKIPPED => None,
            p => Some(p as usize),
        }
    }

    /// Read two line-aligned plain-text files.
    pub fn from_files(
        src: impl AsRef<Path>,
        tgt: impl AsRef<Path>,
        opts: &ReadOptions,
    ) -> Result<Corpus, CorpusError> {
        let (src, tgt) = (src.as_ref(), tgt.as_ref());
        let src_map = map_file(src)?;
        let tgt_map = map_file(tgt)?;
        let (sb, tb) = (src_map.bytes(), tgt_map.bytes());
        let (sl, tl) = rayon::join(|| line_starts(sb), || line_starts(tb));
        let (ns, nt) = (sl.len() - 1, tl.len() - 1);
        if ns != nt {
            return Err(CorpusError::LineCountMismatch {
                src_lines: ns,
                tgt_lines: nt,
            });
        }
        build(ns, |i| Ok((line_at(sb, &sl, i), line_at(tb, &tl, i))), opts)
    }

    /// Read a single file with lines of the form `source ||| target`.
    pub fn from_joined_file(
        path: impl AsRef<Path>,
        opts: &ReadOptions,
    ) -> Result<Corpus, CorpusError> {
        let map = map_file(path.as_ref())?;
        let bytes = map.bytes();
        let starts = line_starts(bytes);
        build(
            starts.len() - 1,
            |i| split_joined(line_at(bytes, &starts, i), i),
            opts,
        )
    }

    /// Build from in-memory line-aligned sentences (each a whitespace-separated string).
    pub fn from_lines<S: AsRef<[u8]> + Sync>(
        src: &[S],
        tgt: &[S],
        opts: &ReadOptions,
    ) -> Result<Corpus, CorpusError> {
        if src.len() != tgt.len() {
            return Err(CorpusError::LineCountMismatch {
                src_lines: src.len(),
                tgt_lines: tgt.len(),
            });
        }
        build(src.len(), |i| Ok((src[i].as_ref(), tgt[i].as_ref())), opts)
    }

    /// Build from in-memory `source ||| target` lines.
    pub fn from_joined_lines<S: AsRef<[u8]> + Sync>(
        lines: &[S],
        opts: &ReadOptions,
    ) -> Result<Corpus, CorpusError> {
        build(lines.len(), |i| split_joined(lines[i].as_ref(), i), opts)
    }

    /// The same corpus with source and target swapped (for the reverse direction).
    pub fn reversed(&self) -> Corpus {
        Corpus {
            src_vocab: self.tgt_vocab.clone(),
            tgt_vocab: self.src_vocab.clone(),
            src: self.tgt.clone(),
            tgt: self.src.clone(),
            weights: self.weights.clone(),
            line_pair: self.line_pair.clone(),
            stats: self.stats.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// File mapping and line splitting

enum Mapped {
    Empty,
    Map(memmap2::Mmap),
}

impl Mapped {
    fn bytes(&self) -> &[u8] {
        let b: &[u8] = match self {
            Mapped::Empty => &[],
            Mapped::Map(m) => m,
        };
        b.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(b)
    }
}

fn map_file(path: &Path) -> Result<Mapped, CorpusError> {
    let file = File::open(path).map_err(io_err(path))?;
    let len = file.metadata().map_err(io_err(path))?.len();
    if len == 0 {
        return Ok(Mapped::Empty);
    }
    // SAFETY: the file is opened read-only; as with any mmap, concurrent truncation by
    // another process is undefined behaviour, which is accepted for input corpora.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(io_err(path))?;
    Ok(Mapped::Map(map))
}

/// Start offsets of each line, plus a final sentinel one past the end (so `len() - 1` lines).
/// A trailing newline does not start an extra empty line.
fn line_starts(bytes: &[u8]) -> Vec<usize> {
    const CHUNK: usize = 1 << 22;
    let mut starts = vec![0usize];
    let parts: Vec<Vec<usize>> = bytes
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            memchr::memchr_iter(b'\n', chunk)
                .map(|p| c * CHUNK + p + 1)
                .collect()
        })
        .collect();
    for p in parts {
        starts.extend(p);
    }
    if *starts.last().unwrap() != bytes.len() {
        starts.push(bytes.len() + 1);
    }
    starts
}

/// Bytes of line `i` without its newline.
#[inline]
fn line_at<'a>(bytes: &'a [u8], starts: &[usize], i: usize) -> &'a [u8] {
    let end = (starts[i + 1] - 1).min(bytes.len());
    &bytes[starts[i]..end]
}

fn split_joined(line: &[u8], i: usize) -> Result<(&[u8], &[u8]), CorpusError> {
    match memchr::memmem::find(line, b"|||") {
        Some(p) => Ok((&line[..p], &line[p + 3..])),
        None => Err(CorpusError::MissingSeparator { line: i + 1 }),
    }
}

/// The bytes that separate tokens: space, tab, line feed, carriage return, vertical tab and
/// form feed. Nothing else does (a no-break space, for example, is part of a word).
#[inline]
pub fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

/// The tokens of one line: maximal runs of bytes that are not [`is_space`]. Training,
/// alignment of new text, symmetrisation and word clustering all split text with this.
#[inline]
pub fn tokens(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(|&b| is_space(b)).filter(|t| !t.is_empty())
}

/// Number of tokens in `line`.
pub fn token_count(line: &[u8]) -> usize {
    tokens(line).count()
}

/// Split on whitespace into `out`.
#[inline]
fn tokenize<'a>(line: &'a [u8], out: &mut Vec<&'a [u8]>) {
    out.clear();
    out.extend(tokens(line));
}

/// Split `bytes` into lines the way corpus files are split: lines end at `\n` only (a bare
/// `\r` does not end one), and a final newline does not start an extra empty line.
pub fn split_lines(bytes: &[u8]) -> Vec<&[u8]> {
    let starts = line_starts(bytes);
    (0..starts.len() - 1)
        .map(|i| line_at(bytes, &starts, i))
        .collect()
}

/// Read a text file as the lines [`Corpus`] readers see: a UTF-8 byte order mark at the start
/// is dropped, lines end at `\n` only, and the bytes are not decoded or changed.
pub fn read_lines(path: impl AsRef<Path>) -> Result<Vec<Vec<u8>>, CorpusError> {
    let map = map_file(path.as_ref())?;
    Ok(split_lines(map.bytes())
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect())
}

// ---------------------------------------------------------------------------
// Parallel build

/// Per-chunk result: tokens with chunk-local ids, in first-occurrence order.
#[derive(Default)]
struct LocalSide<'a> {
    words: Vec<&'a [u8]>,
    index: FxHashMap<&'a [u8], u32>,
    tokens: Vec<u32>,
    lens: Vec<u32>,
}

impl<'a> LocalSide<'a> {
    fn push(&mut self, toks: &[&'a [u8]]) {
        for &t in toks {
            let next = self.words.len() as u32;
            let id = *self.index.entry(t).or_insert_with(|| {
                self.words.push(t);
                next
            });
            self.tokens.push(id);
        }
        self.lens.push(toks.len() as u32);
    }
}

#[derive(Default)]
struct LocalChunk<'a> {
    src: LocalSide<'a>,
    tgt: LocalSide<'a>,
    kept: Vec<u32>,
    empty: usize,
    too_long: usize,
}

fn build<'a, F>(n_lines: usize, line: F, opts: &ReadOptions) -> Result<Corpus, CorpusError>
where
    F: Fn(usize) -> Result<(&'a [u8], &'a [u8]), CorpusError> + Sync,
{
    if n_lines >= SKIPPED as usize {
        return Err(CorpusError::TooManyLines);
    }
    let threads = rayon::current_num_threads();
    let chunk = n_lines.div_ceil(threads * 8).max(4096);
    let n_chunks = n_lines.div_ceil(chunk);

    // 1. Tokenise and intern each chunk with local ids.
    let chunks: Vec<LocalChunk<'a>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            crate::cancel::check();
            let mut out = LocalChunk::default();
            let (mut st, mut tt) = (Vec::new(), Vec::new());
            for i in c * chunk..((c + 1) * chunk).min(n_lines) {
                let (s, t) = line(i)?;
                tokenize(s, &mut st);
                tokenize(t, &mut tt);
                if st.is_empty() || tt.is_empty() {
                    out.empty += 1;
                } else if st.len() > opts.max_len || tt.len() > opts.max_len {
                    out.too_long += 1;
                } else {
                    out.src.push(&st);
                    out.tgt.push(&tt);
                    out.kept.push(i as u32);
                }
            }
            Ok(out)
        })
        .collect::<Result<_, CorpusError>>()?;

    // 2. Merge vocabularies in chunk order, so ids follow first occurrence in the input
    //    regardless of the thread count; remap tokens in parallel.
    let mut stats = LoadStats {
        lines: n_lines,
        ..LoadStats::default()
    };
    let mut kept = Vec::new();
    for c in &chunks {
        stats.empty += c.empty;
        stats.too_long += c.too_long;
        kept.extend_from_slice(&c.kept);
    }
    let (src_vocab, src) = merge_side(chunks.iter().map(|c| &c.src).collect());
    let (tgt_vocab, tgt) = merge_side(chunks.iter().map(|c| &c.tgt).collect());
    drop(chunks);
    let weights = vec![1.0f32; kept.len()];
    finish(
        src_vocab, tgt_vocab, src, tgt, weights, kept, stats, opts.dedup, true,
    )
    .map_err(|first| CorpusError::WeightOverflow { line: first + 1 })
}

fn merge_side(locals: Vec<&LocalSide<'_>>) -> (Vocab, Side) {
    let mut vocab = Vocab::new();
    let maps: Vec<Vec<u32>> = locals
        .iter()
        .map(|l| l.words.iter().map(|w| vocab.intern(w)).collect())
        .collect();

    // Token array: split into per-chunk output slices and remap in parallel.
    let total: usize = locals.iter().map(|l| l.tokens.len()).sum();
    let mut tokens = vec![0u32; total];
    let mut rest: &mut [u32] = &mut tokens;
    let mut outs = Vec::with_capacity(locals.len());
    for l in &locals {
        let (a, b) = rest.split_at_mut(l.tokens.len());
        outs.push(a);
        rest = b;
    }
    outs.into_par_iter()
        .zip(locals.par_iter())
        .zip(maps.par_iter())
        .for_each(|((out, l), map)| {
            for (o, &t) in out.iter_mut().zip(&l.tokens) {
                *o = map[t as usize];
            }
        });

    let n: usize = locals.iter().map(|l| l.lens.len()).sum();
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0usize);
    let mut acc = 0usize;
    for l in &locals {
        for &len in &l.lens {
            acc += len as usize;
            offsets.push(acc);
        }
    }
    (vocab, Side::from_parts(tokens, offsets))
}

/// Merge duplicate pairs, build the line map and (optionally) count frequencies.
#[allow(clippy::too_many_arguments)]
fn finish(
    mut src_vocab: Vocab,
    mut tgt_vocab: Vocab,
    src: Side,
    tgt: Side,
    weights: Vec<f32>,
    kept_lines: Vec<u32>,
    mut stats: LoadStats,
    dedup: bool,
    count_freq: bool,
) -> Result<Corpus, usize> {
    let n_lines = stats.lines;
    let mut line_pair = vec![SKIPPED; n_lines];
    let (src, tgt, weights) = if dedup {
        let mut seen: FxHashMap<(&[u32], &[u32]), u32> = FxHashMap::default();
        seen.reserve(kept_lines.len());
        // For each kept line, the index of the pair it merges into.
        let mut target = Vec::with_capacity(kept_lines.len());
        let mut firsts: Vec<usize> = Vec::new();
        for i in 0..kept_lines.len() {
            let key = (src.sentence(i), tgt.sentence(i));
            let next = firsts.len() as u32;
            let p = *seen.entry(key).or_insert(next);
            if p == next {
                firsts.push(i);
            }
            target.push(p);
        }
        drop(seen);
        stats.duplicates = kept_lines.len() - firsts.len();
        // Weights are summed in f64; a merged weight must stay finite, fit in an f32 and, when
        // every part is a whole number, stay at most 2^24 so that f32 counts add exactly.
        let mut sums = vec![0f64; firsts.len()];
        let mut parts = vec![0u32; firsts.len()];
        let mut whole = vec![true; firsts.len()];
        for (i, &p) in target.iter().enumerate() {
            let p = p as usize;
            sums[p] += weights[i] as f64;
            parts[p] += 1;
            whole[p] &= weights[i].fract() == 0.0;
            line_pair[kept_lines[i] as usize] = p as u32;
        }
        for (p, &sum) in sums.iter().enumerate() {
            if parts[p] > 1 && (sum > f32::MAX as f64 || (whole[p] && sum > 16_777_216.0)) {
                return Err(kept_lines[firsts[p]] as usize);
            }
        }
        let new_w: Vec<f32> = sums.iter().map(|&s| s as f32).collect();
        if stats.duplicates == 0 {
            (src, tgt, new_w)
        } else {
            (select(&src, &firsts), select(&tgt, &firsts), new_w)
        }
    } else {
        for (p, &l) in kept_lines.iter().enumerate() {
            line_pair[l as usize] = p as u32;
        }
        (src, tgt, weights)
    };
    if count_freq {
        count_frequencies(&mut src_vocab, &src, &weights);
        count_frequencies(&mut tgt_vocab, &tgt, &weights);
    }
    Ok(Corpus {
        src_vocab,
        tgt_vocab,
        src,
        tgt,
        weights,
        line_pair,
        stats,
    })
}

fn select(side: &Side, which: &[usize]) -> Side {
    let mut tokens = Vec::new();
    let mut offsets = Vec::with_capacity(which.len() + 1);
    offsets.push(0);
    for &i in which {
        tokens.extend_from_slice(side.sentence(i));
        offsets.push(tokens.len());
    }
    Side::from_parts(tokens, offsets)
}

fn count_frequencies(vocab: &mut Vocab, side: &Side, weights: &[f32]) {
    let mut freq = vec![0f64; vocab.len()];
    for (i, &w) in weights.iter().enumerate() {
        for &t in side.sentence(i) {
            freq[t as usize] += w as f64;
        }
    }
    vocab.freq = freq.into_iter().map(|f| f.round() as u64).collect();
}

// ---------------------------------------------------------------------------
// Monolingual text (word clustering)

/// Read one plain-text file with one sentence per line, as `mkcls` does: whitespace
/// tokenisation, no length limit, empty lines skipped. Frequencies are token counts.
pub fn read_monolingual(path: impl AsRef<Path>) -> Result<(Vocab, Side), CorpusError> {
    let path = path.as_ref();
    let map = map_file(path)?;
    Ok(monolingual_from_bytes(map.bytes()))
}

/// [`read_monolingual`] over in-memory lines.
pub fn monolingual_from_lines<S: AsRef<[u8]>>(lines: &[S]) -> (Vocab, Side) {
    let mut joined = Vec::new();
    for l in lines {
        joined.extend_from_slice(l.as_ref());
        joined.push(b'\n');
    }
    monolingual_from_bytes(&joined)
}

fn monolingual_from_bytes(bytes: &[u8]) -> (Vocab, Side) {
    let starts = line_starts(bytes);
    let mut vocab = Vocab::new();
    let mut tokens = Vec::new();
    let mut offsets = vec![0usize];
    let mut buf = Vec::new();
    for i in 0..starts.len() - 1 {
        tokenize(line_at(bytes, &starts, i), &mut buf);
        if buf.is_empty() {
            continue;
        }
        for t in &buf {
            let id = vocab.intern(t);
            vocab.freq[id as usize] += 1;
            tokens.push(id);
        }
        offsets.push(tokens.len());
    }
    (vocab, Side::from_parts(tokens, offsets))
}

// ---------------------------------------------------------------------------
// GIZA++ formats

/// Write a GIZA++ `.vcb` file: one `id word count` line per real word.
pub fn write_vcb(vocab: &Vocab, path: impl AsRef<Path>) -> Result<(), CorpusError> {
    let path = path.as_ref();
    let mut w = BufWriter::new(File::create(path).map_err(io_err(path))?);
    for id in vocab.ids() {
        w.write_all(format!("{id} ").as_bytes())
            .and_then(|_| w.write_all(vocab.word(id)))
            .and_then(|_| writeln!(w, " {}", vocab.freq(id)))
            .map_err(io_err(path))?;
    }
    w.flush().map_err(io_err(path))
}

/// Write a GIZA++ `.snt` file: per pair, a weight line, a source-id line and a target-id
/// line. With `reversed`, the two sides are swapped (the `t_s.snt` of the reverse direction).
pub fn write_snt(
    corpus: &Corpus,
    path: impl AsRef<Path>,
    reversed: bool,
) -> Result<(), CorpusError> {
    let path = path.as_ref();
    let mut w = BufWriter::new(File::create(path).map_err(io_err(path))?);
    let mut line = String::new();
    for i in 0..corpus.n_pairs() {
        let (s, t) = corpus.pair(i);
        let (a, b) = if reversed { (t, s) } else { (s, t) };
        line.clear();
        let wt = corpus.weights[i];
        if wt.fract() == 0.0 {
            line.push_str(&format!("{}\n", wt as u64));
        } else {
            line.push_str(&format!("{wt}\n"));
        }
        for side in [a, b] {
            for (k, id) in side.iter().enumerate() {
                if k > 0 {
                    line.push(' ');
                }
                line.push_str(&id.to_string());
            }
            line.push('\n');
        }
        w.write_all(line.as_bytes()).map_err(io_err(path))?;
    }
    w.flush().map_err(io_err(path))
}

/// Read a GIZA++ `.vcb` file. Returns the vocabulary (ids assigned in file order from
/// [`FIRST_WORD`]) and a map from file ids to vocabulary ids.
pub fn read_vcb(path: impl AsRef<Path>) -> Result<(Vocab, FxHashMap<u32, u32>), CorpusError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(io_err(path))?;
    parse_vcb(&bytes, path)
}

/// [`read_vcb`] on bytes already in memory; `path` is used only in error messages.
pub fn parse_vcb(bytes: &[u8], path: &Path) -> Result<(Vocab, FxHashMap<u32, u32>), CorpusError> {
    let mut vocab = Vocab::new();
    let mut map = FxHashMap::default();
    let fmt_err = |line: usize, msg: &str| CorpusError::Format {
        path: path.to_path_buf(),
        line,
        msg: msg.to_string(),
    };
    for (n, line) in bytes.split(|&b| b == b'\n').enumerate() {
        let mut fields = Vec::new();
        tokenize(line, &mut fields);
        if fields.is_empty() {
            continue;
        }
        if fields.len() != 3 {
            return Err(fmt_err(n + 1, "expected `id word count`"));
        }
        let file_id: u32 = parse(fields[0]).ok_or_else(|| fmt_err(n + 1, "bad id"))?;
        let count: u64 = parse(fields[2]).ok_or_else(|| fmt_err(n + 1, "bad count"))?;
        let before = vocab.len();
        let id = vocab.intern(fields[1]);
        if vocab.len() == before {
            return Err(fmt_err(n + 1, "duplicate word"));
        }
        if map.insert(file_id, id).is_some() {
            return Err(fmt_err(n + 1, "duplicate id"));
        }
        vocab.freq[id as usize] = count;
    }
    Ok((vocab, map))
}

fn parse<T: std::str::FromStr>(b: &[u8]) -> Option<T> {
    std::str::from_utf8(b).ok()?.parse().ok()
}

/// Read a corpus from GIZA++ `.vcb` and `.snt` files. Vocabulary frequencies come from the
/// `.vcb` files. Length limits, empty-sentence skipping and deduplication apply as for text.
pub fn read_snt(
    src_vcb: impl AsRef<Path>,
    tgt_vcb: impl AsRef<Path>,
    snt: impl AsRef<Path>,
    opts: &ReadOptions,
) -> Result<Corpus, CorpusError> {
    let (src_vocab, src_map) = read_vcb(src_vcb)?;
    let (tgt_vocab, tgt_map) = read_vcb(tgt_vcb)?;
    let path = snt.as_ref();
    let bytes = std::fs::read(path).map_err(io_err(path))?;
    parse_snt(src_vocab, &src_map, tgt_vocab, &tgt_map, &bytes, path, opts)
}

/// [`read_snt`] on a `.snt` file already in memory, with vocabularies from [`parse_vcb`];
/// `path` is used only in error messages.
pub fn parse_snt(
    src_vocab: Vocab,
    src_map: &FxHashMap<u32, u32>,
    tgt_vocab: Vocab,
    tgt_map: &FxHashMap<u32, u32>,
    bytes: &[u8],
    path: &Path,
    opts: &ReadOptions,
) -> Result<Corpus, CorpusError> {
    let fmt_err = |line: usize, msg: String| CorpusError::Format {
        path: path.to_path_buf(),
        line,
        msg,
    };
    let mut lines: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    if lines.len() % 3 != 0 {
        return Err(fmt_err(
            lines.len(),
            "line count is not a multiple of 3".into(),
        ));
    }
    let mut st = (Vec::new(), vec![0usize]);
    let mut tt = (Vec::new(), vec![0usize]);
    let mut weights = Vec::new();
    let mut kept = Vec::new();
    let mut stats = LoadStats {
        lines: lines.len() / 3,
        ..LoadStats::default()
    };
    if stats.lines >= SKIPPED as usize {
        return Err(CorpusError::TooManyLines);
    }
    let mut fields = Vec::new();
    let mut ids = [Vec::new(), Vec::new()];
    for (p, group) in lines.chunks(3).enumerate() {
        let ln = 3 * p + 1;
        let wline = std::str::from_utf8(group[0]).unwrap_or("").trim();
        let w: f32 = wline
            .parse()
            .ok()
            .filter(|w: &f32| w.is_finite() && *w > 0.0)
            .ok_or_else(|| {
                fmt_err(
                    ln,
                    format!("bad weight {wline:?} (must be a positive number)"),
                )
            })?;
        for (k, map) in [src_map, tgt_map].into_iter().enumerate() {
            tokenize(group[k + 1], &mut fields);
            ids[k].clear();
            for f in &fields {
                let fid: u32 = parse(f).ok_or_else(|| fmt_err(ln + k + 1, "bad word id".into()))?;
                let id = *map
                    .get(&fid)
                    .ok_or_else(|| fmt_err(ln + k + 1, format!("word id {fid} not in .vcb")))?;
                ids[k].push(id);
            }
        }
        if ids[0].is_empty() || ids[1].is_empty() {
            stats.empty += 1;
        } else if ids[0].len() > opts.max_len || ids[1].len() > opts.max_len {
            stats.too_long += 1;
        } else {
            st.0.extend_from_slice(&ids[0]);
            st.1.push(st.0.len());
            tt.0.extend_from_slice(&ids[1]);
            tt.1.push(tt.0.len());
            weights.push(w);
            kept.push(p as u32);
        }
    }
    finish(
        src_vocab,
        tgt_vocab,
        Side::from_parts(st.0, st.1),
        Side::from_parts(tt.0, tt.1),
        weights,
        kept,
        stats,
        opts.dedup,
        false,
    )
    .map_err(|p| {
        fmt_err(
            3 * p + 1,
            "identical pairs add up to a weight that cannot be counted exactly".into(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(v: &Vocab, s: &[u32]) -> Vec<String> {
        s.iter()
            .map(|&id| String::from_utf8_lossy(v.word(id)).into_owned())
            .collect()
    }

    fn lines(c: &Corpus, i: usize) -> (Vec<String>, Vec<String>) {
        let (s, t) = c.pair(i);
        (words(&c.src_vocab, s), words(&c.tgt_vocab, t))
    }

    #[test]
    fn line_splitting() {
        assert_eq!(line_starts(b"").len() - 1, 0);
        assert_eq!(line_starts(b"\n").len() - 1, 1);
        assert_eq!(line_starts(b"a\nb").len() - 1, 2);
        assert_eq!(line_starts(b"a\nb\n").len() - 1, 2);
        let b = b"a\n\nbc";
        let s = line_starts(b);
        assert_eq!(line_at(b, &s, 0), b"a");
        assert_eq!(line_at(b, &s, 1), b"");
        assert_eq!(line_at(b, &s, 2), b"bc");
    }

    #[test]
    fn basic_and_ids() {
        let c = Corpus::from_lines(
            &["the house", "the  green\thouse\r"],
            &["la maison", "la maison verte"],
            &ReadOptions::default(),
        )
        .unwrap();
        assert_eq!(c.n_pairs(), 2);
        assert_eq!(c.pair(0).0, &[2, 3]);
        assert_eq!(c.pair(1).0, &[2, 4, 3]);
        assert_eq!(lines(&c, 1).1, vec!["la", "maison", "verte"]);
        assert_eq!(c.src_vocab.freq(c.src_vocab.get(b"the")), 2);
        assert_eq!(c.src_vocab.get(b"nope"), UNK);
        assert_eq!(c.src_vocab.len(), 5);
    }

    #[test]
    fn empty_and_long_lines_keep_line_numbers() {
        let opts = ReadOptions {
            max_len: 3,
            dedup: true,
        };
        let c = Corpus::from_lines(
            &["a b", "", "a b c d", "c", "  ", "d"],
            &["x y", "x", "x", "y", "z", ""],
            &opts,
        )
        .unwrap();
        assert_eq!(c.n_pairs(), 2);
        assert_eq!(c.n_lines(), 6);
        assert_eq!(
            (0..6).map(|l| c.pair_of_line(l)).collect::<Vec<_>>(),
            vec![Some(0), None, None, Some(1), None, None]
        );
        assert_eq!(c.stats.empty, 3);
        assert_eq!(c.stats.too_long, 1);
        // Words only in skipped lines are not interned.
        assert_eq!(c.src_vocab.get(b"d"), UNK);
    }

    #[test]
    fn duplicates_merged_with_weights() {
        let c = Corpus::from_lines(
            &["a b", "c", "a b", "a  b", "a b"],
            &["x", "y", "x", "x", "z"],
            &ReadOptions::default(),
        )
        .unwrap();
        assert_eq!(c.n_pairs(), 3);
        assert_eq!(c.weights, vec![3.0, 1.0, 1.0]);
        assert_eq!(c.stats.duplicates, 2);
        let lp: Vec<_> = (0..5).map(|l| c.pair_of_line(l).unwrap()).collect();
        assert_eq!(lp, vec![0, 1, 0, 0, 2]);
        assert_eq!(
            lines(&c, 2),
            (vec!["a".into(), "b".into()], vec!["z".into()])
        );
        assert_eq!(c.src_vocab.freq(c.src_vocab.get(b"a")), 4);
        assert_eq!(c.tgt_vocab.freq(c.tgt_vocab.get(b"x")), 3);

        let nd = Corpus::from_lines(
            &["a b", "a b"],
            &["x", "x"],
            &ReadOptions {
                dedup: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(nd.n_pairs(), 2);
        assert_eq!(nd.weights, vec![1.0, 1.0]);
    }

    #[test]
    fn merged_weights_that_cannot_be_counted_are_errors() {
        let vcb = |w: &[&str]| {
            let text: String = w
                .iter()
                .enumerate()
                .map(|(i, w)| format!("{} {w} 1\n", i + 2))
                .collect();
            parse_vcb(text.as_bytes(), Path::new("t.vcb")).unwrap()
        };
        let read = |snt: &str| {
            let (sv, sm) = vcb(&["a", "b"]);
            let (tv, tm) = vcb(&["x"]);
            parse_snt(
                sv,
                &sm,
                tv,
                &tm,
                snt.as_bytes(),
                Path::new("t.snt"),
                &ReadOptions::default(),
            )
        };
        // Two records of weight 2e38 for the same pair add up to more than f32::MAX.
        let err = read("1\n3\n2\n2e38\n2\n2\n2e38\n2\n2\n").unwrap_err();
        assert!(
            matches!(err, CorpusError::Format { line: 4, .. }),
            "got {err}"
        );
        // Whole-number weights above 2^24 cannot be added exactly in f32.
        let err = read("10000000\n2\n2\n10000000\n2\n2\n").unwrap_err();
        assert!(
            matches!(err, CorpusError::Format { line: 1, .. }),
            "got {err}"
        );
        // Ordinary sums, fractional weights and a single large weight are fine.
        let c = read("2.5\n2\n2\n1.5\n2\n2\n2e38\n3\n2\n").unwrap();
        assert_eq!(c.weights, vec![4.0, 2e38]);
    }

    #[test]
    fn unicode_and_raw_bytes() {
        let src: Vec<&[u8]> = vec!["日本語 の\u{00A0}テキスト".as_bytes(), b"caf\xe9 cr\xe8me"];
        let tgt: Vec<&[u8]> = vec!["Ελληνικά κείμενο".as_bytes(), "ок ✓".as_bytes()];
        let c = Corpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        // Non-ASCII whitespace (U+00A0) is part of a token; only ASCII whitespace splits.
        assert_eq!(c.pair(0).0.len(), 2);
        assert_eq!(c.src_vocab.word(c.pair(0).0[0]), "日本語".as_bytes());
        // Latin-1 bytes pass through untouched.
        assert_eq!(c.src_vocab.word(c.pair(1).0[0]), b"caf\xe9");
        assert_eq!(c.tgt_vocab.word(c.pair(1).1[1]), "✓".as_bytes());
    }

    #[test]
    fn mismatched_line_counts_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let (s, t) = (dir.path().join("s"), dir.path().join("t"));
        std::fs::write(&s, "a\nb\nc\n").unwrap();
        std::fs::write(&t, "x\ny\n").unwrap();
        let err = Corpus::from_files(&s, &t, &ReadOptions::default()).unwrap_err();
        assert!(matches!(
            err,
            CorpusError::LineCountMismatch {
                src_lines: 3,
                tgt_lines: 2
            }
        ));
        assert!(err.to_string().contains("3 vs 2"));
        let err = Corpus::from_lines(&["a"], &[], &ReadOptions::default()).unwrap_err();
        assert!(matches!(err, CorpusError::LineCountMismatch { .. }));
        let missing = Corpus::from_files(dir.path().join("nope"), &t, &ReadOptions::default());
        assert!(matches!(missing, Err(CorpusError::Io { .. })));
    }

    #[test]
    fn files_and_joined_format_agree() {
        let dir = tempfile::tempdir().unwrap();
        let (s, t, j) = (
            dir.path().join("s"),
            dir.path().join("t"),
            dir.path().join("j"),
        );
        // BOM, CRLF line endings, an empty line, no final newline.
        std::fs::write(&s, "\u{FEFF}the house\r\n\r\ngreen house").unwrap();
        std::fs::write(&t, "la maison\r\nx\r\nmaison verte").unwrap();
        std::fs::write(
            &j,
            "the house ||| la maison\n ||| x\ngreen house|||maison verte\n",
        )
        .unwrap();
        let a = Corpus::from_files(&s, &t, &ReadOptions::default()).unwrap();
        let b = Corpus::from_joined_file(&j, &ReadOptions::default()).unwrap();
        for c in [&a, &b] {
            assert_eq!(c.n_lines(), 3);
            assert_eq!(c.n_pairs(), 2);
            assert_eq!(c.pair_of_line(1), None);
            assert_eq!(lines(c, 0).0, vec!["the", "house"]);
            assert_eq!(lines(c, 1).1, vec!["maison", "verte"]);
        }
        let empty = dir.path().join("e");
        std::fs::write(&empty, "").unwrap();
        let e = Corpus::from_files(&empty, &empty, &ReadOptions::default()).unwrap();
        assert_eq!((e.n_lines(), e.n_pairs()), (0, 0));

        std::fs::write(&j, "a ||| b\nno separator\n").unwrap();
        let err = Corpus::from_joined_file(&j, &ReadOptions::default()).unwrap_err();
        assert!(matches!(err, CorpusError::MissingSeparator { line: 2 }));
    }

    #[test]
    fn parallel_build_is_deterministic() {
        // Enough lines to span several chunks.
        let n = 50_000;
        let src: Vec<String> = (0..n)
            .map(|i| format!("w{} w{} common", i % 977, (i * 7) % 1311))
            .collect();
        let tgt: Vec<String> = (0..n)
            .map(|i| format!("v{} v{}", i % 501, i % 13))
            .collect();
        let build = |t| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
                .install(|| Corpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap())
        };
        let a = build(1);
        let b = build(7);
        assert_eq!(a.src.tokens(), b.src.tokens());
        assert_eq!(a.tgt.tokens(), b.tgt.tokens());
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.line_pair, b.line_pair);
        assert_eq!(a.src_vocab.word(2), b"w0");
        let (s, t) = lines(&a, a.pair_of_line(12_345).unwrap());
        assert_eq!(s.join(" "), src[12_345]);
        assert_eq!(t.join(" "), tgt[12_345]);
    }

    #[test]
    fn vcb_snt_roundtrip() {
        let c = Corpus::from_lines(
            &["a b", "c a", "a b", "", "b"],
            &["x", "y z", "x", "q", "z z"],
            &ReadOptions::default(),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let p = |n: &str| dir.path().join(n);
        write_vcb(&c.src_vocab, p("s.vcb")).unwrap();
        write_vcb(&c.tgt_vocab, p("t.vcb")).unwrap();
        write_snt(&c, p("s_t.snt"), false).unwrap();
        write_snt(&c, p("t_s.snt"), true).unwrap();
        assert_eq!(
            std::fs::read_to_string(p("s.vcb")).unwrap(),
            "2 a 3\n3 b 3\n4 c 1\n"
        );
        assert_eq!(
            std::fs::read_to_string(p("s_t.snt")).unwrap(),
            "2\n2 3\n2\n1\n4 2\n3 4\n1\n3\n4 4\n"
        );
        let r = read_snt(
            p("s.vcb"),
            p("t.vcb"),
            p("s_t.snt"),
            &ReadOptions::default(),
        )
        .unwrap();
        assert_eq!(r.n_pairs(), 3);
        assert_eq!(r.weights, c.weights);
        for i in 0..3 {
            assert_eq!(r.pair(i), c.pair(i));
        }
        assert_eq!(r.src_vocab.freq(2), 3);
        let rev = read_snt(
            p("t.vcb"),
            p("s.vcb"),
            p("t_s.snt"),
            &ReadOptions::default(),
        )
        .unwrap();
        assert_eq!(rev.pair(1), (c.pair(1).1, c.pair(1).0));

        std::fs::write(p("bad.snt"), "1\n2 99\n2\n").unwrap();
        let err = read_snt(
            p("s.vcb"),
            p("t.vcb"),
            p("bad.snt"),
            &ReadOptions::default(),
        );
        assert!(matches!(err, Err(CorpusError::Format { line: 2, .. })));
    }

    #[test]
    fn reads_mgiza_ids_with_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let p = |n: &str| dir.path().join(n);
        std::fs::write(p("s.vcb"), "7 foo 2\n2 bar 1\n").unwrap();
        std::fs::write(p("t.vcb"), "2 baz 1\n").unwrap();
        std::fs::write(p("x.snt"), "1\n7 2\n2\n1\n7\n2\n").unwrap();
        let c = read_snt(p("s.vcb"), p("t.vcb"), p("x.snt"), &ReadOptions::default()).unwrap();
        assert_eq!(c.n_pairs(), 2);
        assert_eq!(lines(&c, 0).0, vec!["foo", "bar"]);
        assert_eq!(c.src_vocab.freq(c.src_vocab.get(b"foo")), 2);
    }
}
