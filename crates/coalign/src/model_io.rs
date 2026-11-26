//! The model file: vocabularies and co-occurrence counts, versioned, atomically
//! saved and validated on load. Version 1 is frozen; `docs/MODEL-FORMAT.md` is the full
//! specification (this layout omits the unigram and character n-gram segmenter data) and
//! `tests/model_v1.rs` the test against the committed v1 files.
//!
//! ```text
//! magic    "TWODALGN"                     8 bytes
//! version  u32 LE                         1
//! meta     u64 length, UTF-8 JSON (a flat object), zero padding to 8 bytes
//! vocabs   source, then target: u64 n real words, then per word u64 byte length, bytes,
//!          u64 frequency (ids 0 NULL and 1 UNK are implicit; ids 2.. follow in order);
//!          zero padding to 8 bytes after each vocabulary
//! counts   u64 N, then src_df, tgt_df, row_ptr (u64), cols, counts: each a u64 element count,
//!          the little-endian elements, zero padding to 8 bytes
//! units    u64 number of extra-granularity sections (at most 64), then each section:
//!          u64 length, UTF-8 JSON (flat: name, kind, boundary, min_freq, requested, count_mode,
//!          corpus/counts/table fingerprints), zero padding to 8 bytes;
//!          per side (source, then target): for BPE, u64 alphabet size, the unit vocabulary
//!          (vocabulary format, frequencies = unit token counts), merges (u32 array of
//!          left/right/result triples); for identity nothing (units are the words); then the
//!          segmentation table: offsets (u32 array, one per word id + 1), piece units (u32
//!          array), piece spans (u32 array, start | end << 16);
//!          then the section's counts in the format of the word counts
//! end      "ENDTWODA"                     8 bytes
//! ```
//!
//! The metric and solver are align-time options; `meta.default_metric` records only the default
//! the model was saved with. The loader never allocates more than the file can hold, checks every
//! length against the bytes that remain, and ends with structural validation of the counts and a
//! comparison with the stored counts fingerprint, so bad input gives an [`ModelError`], not a
//! panic.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use swa_common::corpus::{ReadOptions, Vocab};

use crate::cooc::{CoocCounts, CountMode};
use crate::input::TrainingCorpus;
use crate::lexicon::Lexicon;
use crate::metric::Metric;
use crate::segment::{
    Boundary, BpeModel, ChargramModel, Identity, Piece, Segmenter, SegmenterModel, UnigramModel,
};
use crate::units::{words_fingerprint, Granularity, SegmentationTable};

pub const MAGIC: &[u8; 8] = b"TWODALGN";
pub const END_MARKER: &[u8; 8] = b"ENDTWODA";
pub const VERSION: u32 = 1;
const MAX_META_BYTES: u64 = 1 << 20;
/// Most extra-granularity sections a model may hold.
pub const MAX_GRANULARITIES: u64 = 64;

/// Why a model could not be saved or loaded.
#[derive(Debug)]
pub enum ModelError {
    Io(io::Error),
    /// The bytes are not a valid model of a supported version.
    Format(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "{e}"),
            ModelError::Format(m) => write!(f, "invalid model file: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<io::Error> for ModelError {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            ModelError::Format("file is truncated".into())
        } else {
            ModelError::Io(e)
        }
    }
}

fn bad<T>(msg: impl Into<String>) -> Result<T, ModelError> {
    Err(ModelError::Format(msg.into()))
}

/// What the model records about how it was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelMeta {
    pub tool_version: String,
    pub max_len: u64,
    pub dedup: bool,
    /// `Corpus::fingerprint` of the training text.
    pub corpus_fingerprint: u64,
    pub lines: u64,
    pub pairs: u64,
    pub empty: u64,
    pub too_long: u64,
    pub duplicates: u64,
    /// `CoocCounts::fingerprint`, checked on load.
    pub counts_fingerprint: u64,
    pub default_metric: Metric,
    /// The granularity `align` uses by default: `word`, or the name of one of the model's
    /// granularities. Stored only when it is not `word`.
    pub default_granularity: String,
    /// The projection `align` uses by default at unit level (`any-link`, ...). Stored only
    /// together with a non-word default granularity.
    pub default_projection: String,
}

impl ModelMeta {
    fn to_json(&self) -> String {
        let mut json = format!(
            "{{\"tool_version\":{},\"max_len\":{},\"dedup\":{},\"corpus_fingerprint\":\"{:016x}\",\
             \"lines\":{},\"pairs\":{},\"empty\":{},\"too_long\":{},\"duplicates\":{},\
             \"counts_fingerprint\":\"{:016x}\",\"default_metric\":\"{}\"}}",
            json_string(&self.tool_version),
            self.max_len,
            self.dedup,
            self.corpus_fingerprint,
            self.lines,
            self.pairs,
            self.empty,
            self.too_long,
            self.duplicates,
            self.counts_fingerprint,
            self.default_metric.name()
        );
        // Word-level models keep exactly the earlier meta (and bytes).
        if self.default_granularity != "word" {
            json.pop();
            json.push_str(&format!(
                ",\"default_granularity\":{},\"default_projection\":{}}}",
                json_string(&self.default_granularity),
                json_string(&self.default_projection)
            ));
        }
        json
    }

    fn from_json(text: &str) -> Result<ModelMeta, ModelError> {
        let obj = parse_flat_json(text).map_err(|e| ModelError::Format(format!("meta: {e}")))?;
        let get = |k: &str| {
            obj.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v)
                .ok_or_else(|| ModelError::Format(format!("meta: missing key {k:?}")))
        };
        let num = |k: &str| match get(k)? {
            Json::Num(n) => Ok(*n),
            _ => bad(format!("meta: {k:?} is not a number")),
        };
        let string = |k: &str| match get(k)? {
            Json::Str(s) => Ok(s.clone()),
            _ => bad(format!("meta: {k:?} is not a string")),
        };
        let hex = |k: &str| {
            u64::from_str_radix(&string(k)?, 16)
                .map_err(|_| ModelError::Format(format!("meta: {k:?} is not a hex number")))
        };
        let dedup = match get("dedup")? {
            Json::Bool(b) => *b,
            _ => return bad("meta: \"dedup\" is not a boolean"),
        };
        let default_metric = string("default_metric")?
            .parse::<Metric>()
            .map_err(|e| ModelError::Format(format!("meta: {e}")))?;
        Ok(ModelMeta {
            tool_version: string("tool_version")?,
            max_len: num("max_len")?,
            dedup,
            corpus_fingerprint: hex("corpus_fingerprint")?,
            lines: num("lines")?,
            pairs: num("pairs")?,
            empty: num("empty")?,
            too_long: num("too_long")?,
            duplicates: num("duplicates")?,
            counts_fingerprint: hex("counts_fingerprint")?,
            default_metric,
            default_granularity: match get("default_granularity") {
                Ok(_) => string("default_granularity")?,
                Err(_) => "word".into(),
            },
            default_projection: match get("default_projection") {
                Ok(_) => string("default_projection")?,
                Err(_) => "any-link".into(),
            },
        })
    }
}

/// A trained model: vocabularies and the lexicon (counts, and scores once materialised).
#[derive(Clone, Debug)]
pub struct Model {
    pub meta: ModelMeta,
    pub src_vocab: Vocab,
    pub tgt_vocab: Vocab,
    pub lexicon: Lexicon,
    /// Extra granularities (subword units), in the order they were added.
    pub granularities: Vec<Granularity>,
}

impl Model {
    /// Count a corpus (using the current rayon pool) and package the result, fingerprints
    /// included.
    pub fn train(tc: &TrainingCorpus, opts: &ReadOptions) -> Model {
        let mut m = Model::train_deferred(tc, opts);
        m.fill_fingerprints(tc);
        m
    }

    /// Like [`Model::train`], but `meta.corpus_fingerprint` and `meta.counts_fingerprint` are 0
    /// until [`Model::fill_fingerprints`] runs. For callers that only align (CLI `train -o`
    /// without `--save`): the two serial hashes cost 0.67 s on en-is (S1 of the pre-release
    /// review). A model must be given its fingerprints before it is saved or its metadata read.
    pub fn train_deferred(tc: &TrainingCorpus, opts: &ReadOptions) -> Model {
        let c = &tc.corpus;
        let counts = CoocCounts::count(tc);
        let (src_vocab, tgt_vocab) = rayon::join(|| c.src_vocab.clone(), || c.tgt_vocab.clone());
        let meta = ModelMeta {
            tool_version: crate::version().to_string(),
            max_len: opts.max_len as u64,
            dedup: opts.dedup,
            corpus_fingerprint: 0,
            lines: c.stats.lines as u64,
            pairs: c.n_pairs() as u64,
            empty: c.stats.empty as u64,
            too_long: c.stats.too_long as u64,
            duplicates: c.stats.duplicates as u64,
            counts_fingerprint: 0,
            default_metric: Metric::Mi,
            default_granularity: "word".into(),
            default_projection: "any-link".into(),
        };
        Model {
            meta,
            src_vocab,
            tgt_vocab,
            lexicon: Lexicon::new(counts),
            granularities: Vec::new(),
        }
    }

    /// Compute the two fingerprints of a model made by [`Model::train_deferred`] from the
    /// corpus it was counted on. They are serial hashes (0.3 s and 0.7 s on en-is) and run
    /// beside each other, giving the same values as one after the other.
    pub fn fill_fingerprints(&mut self, tc: &TrainingCorpus) {
        let counts = self.lexicon.counts();
        let (corpus, counts) = rayon::join(|| tc.corpus.fingerprint(), || counts.fingerprint());
        self.meta.corpus_fingerprint = corpus;
        self.meta.counts_fingerprint = counts;
    }

    /// Add a granularity. It must have been built over this model's vocabularies.
    pub fn add_granularity(&mut self, g: Granularity) -> Result<(), ModelError> {
        if g.src.n_words() != self.src_vocab.len() || g.tgt.n_words() != self.tgt_vocab.len() {
            return bad("the granularity was built over different vocabularies");
        }
        // Equal lengths are not enough: the tables must have been built over the same words in
        // the same order (the corpus fingerprint hashes encoded ids, not word bytes).
        let (sf, tf) = rayon::join(
            || words_fingerprint(&self.src_vocab),
            || words_fingerprint(&self.tgt_vocab),
        );
        if g.src.words_fingerprint() != sf || g.tgt.words_fingerprint() != tf {
            return bad("the granularity was built over different words");
        }
        if self.granularities.len() as u64 >= MAX_GRANULARITIES {
            return bad("too many granularities");
        }
        self.granularities.push(g);
        Ok(())
    }

    /// Write the model to `path` atomically (temporary file in the same directory, flushed,
    /// then renamed).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ModelError> {
        let path = path.as_ref();
        let (tmp, file) = create_tmp(path)?;
        let result = (|| {
            let mut w = BufWriter::with_capacity(1 << 20, file);
            self.write_to(&mut w)?;
            w.flush()?;
            w.get_ref().sync_all()?;
            std::fs::rename(&tmp, path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Write the model in the file format to any writer.
    pub fn write_to(&self, w: impl Write) -> Result<(), ModelError> {
        let mut w = Wr { w, pos: 0 };
        let cc = self.lexicon.counts();
        let mut meta = self.meta.clone();
        meta.counts_fingerprint = cc.fingerprint();
        w.put(MAGIC)?;
        w.put(&VERSION.to_le_bytes())?;
        let json = meta.to_json();
        w.put_u64(json.len() as u64)?;
        w.put(json.as_bytes())?;
        w.align8()?;
        for v in [&self.src_vocab, &self.tgt_vocab] {
            w.put_vocab(v)?;
        }
        w.put_counts(cc)?;
        w.put_u64(self.granularities.len() as u64)?;
        for g in &self.granularities {
            w.put_granularity(g)?;
        }
        w.put(END_MARKER)?;
        Ok(())
    }

    /// Load and validate a model file.
    pub fn load(path: impl AsRef<Path>) -> Result<Model, ModelError> {
        let file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        Self::read_from(BufReader::with_capacity(1 << 20, file), len)
    }

    /// Load a model from bytes in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Model, ModelError> {
        Self::read_from(bytes, bytes.len() as u64)
    }

    /// Read a model of exactly `len` bytes from `r`.
    pub fn read_from(r: impl Read, len: u64) -> Result<Model, ModelError> {
        let mut r = Rd { r, pos: 0, len };
        if &r.bytes(8)?[..] != MAGIC {
            return bad("bad magic (not a coalign model)");
        }
        let version = r.u32()?;
        if version != VERSION {
            return bad(format!(
                "unsupported version {version} (this build reads version {VERSION})"
            ));
        }
        let meta_len = r.u64()?;
        if meta_len > MAX_META_BYTES {
            return bad("meta section is implausibly large");
        }
        let meta_bytes = r.bytes(meta_len)?;
        let meta_text = std::str::from_utf8(&meta_bytes)
            .map_err(|_| ModelError::Format("meta is not UTF-8".into()))?;
        let meta = ModelMeta::from_json(meta_text)?;
        r.align8()?;
        let src_vocab = r.vocab("source")?;
        let tgt_vocab = r.vocab("target")?;

        let cc = r.counts(
            CountMode::Binary,
            src_vocab.len(),
            tgt_vocab.len(),
            meta.counts_fingerprint,
        )?;
        let n_units = r.u64()?;
        if n_units > MAX_GRANULARITIES {
            return bad(format!("{n_units} extra-granularity sections"));
        }
        let mut granularities = Vec::with_capacity(n_units as usize);
        for _ in 0..n_units {
            granularities.push(r.granularity(&src_vocab, &tgt_vocab)?);
        }
        if &r.bytes(8)?[..] != END_MARKER {
            return bad("missing end marker");
        }
        if r.pos != r.len {
            return bad("unexpected bytes after the end marker");
        }
        Ok(Model {
            meta,
            src_vocab,
            tgt_vocab,
            lexicon: Lexicon::new(cc),
            granularities,
        })
    }
}

/// Exclusively create a temporary file next to `path`, unique to this writer: the name carries
/// the process id, a per-process counter and the clock, and creation fails rather than reuses an
/// existing file, so concurrent writers (threads or processes) never share one.
fn create_tmp(path: &Path) -> io::Result<(PathBuf, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let base = path.file_name().unwrap_or_default().to_os_string();
    let mut last = None;
    for _ in 0..64 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let mut name = base.clone();
        name.push(format!(
            ".tmp{}.{}.{nanos:x}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let tmp = path.with_file_name(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| io::Error::other("could not create a temporary file")))
}

/// Writer that tracks its position, for padding.
struct Wr<W: Write> {
    w: W,
    pos: u64,
}

impl<W: Write> Wr<W> {
    fn put(&mut self, b: &[u8]) -> io::Result<()> {
        self.pos += b.len() as u64;
        self.w.write_all(b)
    }
    fn put_u64(&mut self, x: u64) -> io::Result<()> {
        self.put(&x.to_le_bytes())
    }
    fn align8(&mut self) -> io::Result<()> {
        let pad = (8 - self.pos % 8) % 8;
        self.put(&[0u8; 8][..pad as usize])
    }
    fn put_u32s(&mut self, v: &[u32]) -> io::Result<()> {
        self.put_u32_iter(v.len(), v.iter().copied())
    }
    fn put_u32_iter(&mut self, n: usize, it: impl Iterator<Item = u32>) -> io::Result<()> {
        self.put_u64(n as u64)?;
        let mut buf = Vec::with_capacity(4 << 15);
        let mut written = 0;
        for x in it {
            buf.extend_from_slice(&x.to_le_bytes());
            written += 1;
            if buf.len() >= 4 << 15 {
                self.put(&buf)?;
                buf.clear();
            }
        }
        debug_assert_eq!(written, n);
        self.put(&buf)?;
        self.align8()
    }
    fn put_vocab(&mut self, v: &Vocab) -> io::Result<()> {
        self.put_u64((v.len() - 2) as u64)?;
        for id in v.ids() {
            let word = v.word(id);
            self.put_u64(word.len() as u64)?;
            self.put(word)?;
            self.put_u64(v.freq(id))?;
        }
        self.align8()
    }
    fn put_counts(&mut self, cc: &CoocCounts) -> io::Result<()> {
        self.put_u64(cc.n as u64)?;
        self.put_u32s(&cc.src_df)?;
        self.put_u32s(&cc.tgt_df)?;
        self.put_u64(cc.row_ptr().len() as u64)?;
        for chunk in cc.row_ptr().chunks(1 << 14) {
            let mut buf = Vec::with_capacity(chunk.len() * 8);
            chunk
                .iter()
                .for_each(|x| buf.extend_from_slice(&x.to_le_bytes()));
            self.put(&buf)?;
        }
        self.put_u32s(cc.cols())?;
        self.put_u32s(cc.counts())
    }
    fn put_granularity(&mut self, g: &Granularity) -> io::Result<()> {
        let json = granularity_json(g);
        self.put_u64(json.len() as u64)?;
        self.put(json.as_bytes())?;
        self.align8()?;
        #[cfg(feature = "morph")]
        for seg in [&g.src_segmenter, &g.tgt_segmenter] {
            if let SegmenterModel::Morfessor(_) = seg {
                return Err(io::Error::other(
                    "Morfessor granularities are experimental and not stored in model files",
                ));
            }
        }
        for (seg, table) in [(&g.src_segmenter, &g.src), (&g.tgt_segmenter, &g.tgt)] {
            if let SegmenterModel::Chargram(_) = seg {
                self.put_vocab(table.units())?;
            }
            if let SegmenterModel::Unigram(m) = seg {
                self.put_u64(m.n_alphabet() as u64)?;
                self.put_vocab(table.units())?;
                self.put_u32_iter(m.logp().len(), m.logp().iter().map(|x| x.to_bits()))?;
            }
            if let SegmenterModel::Bpe(m) = seg {
                self.put_u64(m.n_alphabet() as u64)?;
                self.put_vocab(table.units())?;
                self.put_u32_iter(
                    m.merges().len() * 3,
                    m.merges().iter().flat_map(|t| t.iter().copied()),
                )?;
            }
            self.put_u32s(table.offsets())?;
            let p = table.all_pieces();
            self.put_u32_iter(p.len(), p.iter().map(|x| x.unit))?;
            self.put_u32_iter(
                p.len(),
                p.iter().map(|x| x.start as u32 | (x.end as u32) << 16),
            )?;
        }
        self.put_counts(&g.counts)
    }
}

/// The `(boundary, min_freq, requested)` header parameters of one side's segmenter.
fn side_params(m: &SegmenterModel) -> (Boundary, u64, usize) {
    match m {
        SegmenterModel::Bpe(m) => (m.boundary(), m.min_freq(), m.requested()),
        SegmenterModel::Unigram(m) => (m.boundary(), 0, m.requested()),
        // n-gram sizes as `min_n << 8 | max_n`
        SegmenterModel::Chargram(m) => (Boundary::Marked, m.min_freq(), m.min_n() << 8 | m.max_n()),
        _ => (Boundary::Marked, 0, 0),
    }
}

/// Recover a side's `requested` parameter from its segmenter name (`bpe:8000`, `unigram:8000`,
/// `chargram:2-4`, `chargram:3`, `identity`).
fn requested_from_name(part: &str) -> Option<usize> {
    let (kind, arg) = part.split_once(':').unwrap_or((part, ""));
    match kind {
        "chargram" => {
            let (a, b) = arg.split_once('-').unwrap_or((arg, arg));
            Some(a.parse::<usize>().ok()? << 8 | b.parse::<usize>().ok()?)
        }
        "bpe" | "unigram" => arg.parse().ok(),
        _ => Some(0),
    }
}

/// The flat JSON header of a granularity section.
fn granularity_json(g: &Granularity) -> String {
    let kind = |m: &SegmenterModel| match m {
        SegmenterModel::Identity(_) => "identity",
        SegmenterModel::Bpe(_) => "bpe",
        SegmenterModel::Unigram(_) => "unigram",
        SegmenterModel::Chargram(_) => "chargram",
        #[cfg(feature = "morph")]
        SegmenterModel::Morfessor(_) => "morfessor",
    };
    // Per-side parameters. The plain keys hold the source side's; `tgt_*` keys are written only
    // when the target side's differ, so that files with equal parameters on both sides (every
    // symmetric model) are byte-identical to those of earlier versions.
    let (boundary, min_freq, requested) = side_params(&g.src_segmenter);
    let (tb, tm, tr) = side_params(&g.tgt_segmenter);
    let tgt_params = if (tb, tm, tr) == (boundary, min_freq, requested) {
        String::new()
    } else {
        format!(",\"tgt_boundary\":\"{tb}\",\"tgt_min_freq\":{tm},\"tgt_requested\":{tr}")
    };
    let (sk, tk) = (kind(&g.src_segmenter), kind(&g.tgt_segmenter));
    // `tgt_kind` is written only when the sides differ, so that files with the same segmenter
    // on both sides are byte-identical to those of earlier versions.
    let tgt_kind = if sk == tk {
        String::new()
    } else {
        format!(",\"tgt_kind\":\"{tk}\"")
    };
    let tgt_kind = format!("{tgt_kind}{tgt_params}");
    format!(
        "{{\"name\":{},\"kind\":\"{sk}\"{tgt_kind},\"boundary\":\"{boundary}\",\"min_freq\":{min_freq},\
         \"requested\":{requested},\"count_mode\":\"{}\",\"corpus_fingerprint\":\"{:016x}\",\
         \"counts_fingerprint\":\"{:016x}\",\"src_table_fingerprint\":\"{:016x}\",\
         \"tgt_table_fingerprint\":\"{:016x}\"}}",
        json_string(&g.name()),
        g.counts.mode(),
        g.corpus_fingerprint,
        g.counts.fingerprint(),
        g.src.fingerprint(),
        g.tgt.fingerprint()
    )
}

/// Reader that knows the file length, so no length field can cause a large allocation.
struct Rd<R: Read> {
    r: R,
    pos: u64,
    len: u64,
}

impl<R: Read> Rd<R> {
    fn need(&self, n: u64) -> Result<(), ModelError> {
        if n > self.len - self.pos {
            return bad("file is truncated or a length field is corrupt");
        }
        Ok(())
    }
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>, ModelError> {
        self.need(n)?;
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf)?;
        self.pos += n;
        Ok(buf)
    }
    fn u32(&mut self) -> Result<u32, ModelError> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, ModelError> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn align8(&mut self) -> Result<(), ModelError> {
        let pad = (8 - self.pos % 8) % 8;
        if self.bytes(pad)?.iter().any(|&b| b != 0) {
            return bad("non-zero padding");
        }
        Ok(())
    }
    fn vocab(&mut self, side: &str) -> Result<Vocab, ModelError> {
        let n = self.u64()?;
        // every word takes at least 16 bytes (two length/frequency fields)
        if n > (self.len - self.pos) / 16 {
            return bad(format!("{side} vocabulary size exceeds the file"));
        }
        let (mut words, mut freq) = (
            Vec::with_capacity(n as usize),
            Vec::with_capacity(n as usize),
        );
        for _ in 0..n {
            let l = self.u64()?;
            words.push(self.bytes(l)?);
            freq.push(self.u64()?);
        }
        self.align8()?;
        Vocab::from_words(words, freq)
            .ok_or_else(|| ModelError::Format(format!("{side} vocabulary has a repeated word")))
    }
    /// A counts section with the given mode and dimensions, checked against `fingerprint`.
    fn counts(
        &mut self,
        mode: CountMode,
        n_src: usize,
        n_tgt: usize,
        fingerprint: u64,
    ) -> Result<CoocCounts, ModelError> {
        let n = self.u64()?;
        let n = u32::try_from(n).or_else(|_| bad("N does not fit in 32 bits"))?;
        let src_df = self.u32s()?;
        let tgt_df = self.u32s()?;
        if src_df.len() != n_src || tgt_df.len() != n_tgt {
            return bad("frequency tables do not match the vocabularies");
        }
        let row_ptr = self.u64s()?;
        let cols = self.u32s()?;
        let counts = self.u32s()?;
        let cc = CoocCounts::from_parts_with_mode(mode, n, src_df, tgt_df, row_ptr, cols, counts)
            .map_err(|e| ModelError::Format(format!("counts: {e}")))?;
        if cc.fingerprint() != fingerprint {
            return bad("counts do not match their stored fingerprint (corrupted file)");
        }
        Ok(cc)
    }

    fn granularity(&mut self, sv: &Vocab, tv: &Vocab) -> Result<Granularity, ModelError> {
        let meta_len = self.u64()?;
        if meta_len > MAX_META_BYTES {
            return bad("granularity header is implausibly large");
        }
        let text = String::from_utf8(self.bytes(meta_len)?)
            .map_err(|_| ModelError::Format("granularity header is not UTF-8".into()))?;
        self.align8()?;
        let obj = parse_flat_json(&text)
            .map_err(|e| ModelError::Format(format!("granularity header: {e}")))?;
        let get = |k: &str| {
            obj.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v)
                .ok_or_else(|| ModelError::Format(format!("granularity header: missing {k:?}")))
        };
        let string = |k: &str| match get(k)? {
            Json::Str(s) => Ok(s.clone()),
            _ => bad(format!("granularity header: {k:?} is not a string")),
        };
        let num = |k: &str| match get(k)? {
            Json::Num(n) => Ok(*n),
            _ => bad(format!("granularity header: {k:?} is not a number")),
        };
        let hex = |k: &str| {
            u64::from_str_radix(&string(k)?, 16)
                .map_err(|_| ModelError::Format(format!("granularity header: bad {k:?}")))
        };
        let fmt_err = |e: String| ModelError::Format(format!("granularity: {e}"));
        let name = string("name")?;
        let src_kind = string("kind")?;
        let tgt_kind = match get("tgt_kind") {
            Ok(_) => string("tgt_kind")?,
            Err(_) => src_kind.clone(),
        };
        let boundary0: Boundary = string("boundary")?.parse().map_err(fmt_err)?;
        let mode: CountMode = string("count_mode")?.parse().map_err(fmt_err)?;
        let (min_freq0, requested0) = (num("min_freq")?, num("requested")?);
        let requested0 = usize::try_from(requested0).or_else(|_| bad("requested is too large"))?;
        // Per-side parameters: `tgt_*` keys when the sides differ. A file with different sides (`/` in
        // the name) and no `tgt_*` keys was written before they existed, when one set of parameters
        // (taken from whichever side was BPE) stood for both: recover each side's `requested`
        // from the granularity name. Boundary and min_freq stay shared in that case.
        let (mut src_requested, mut tgt_requested) = (requested0, requested0);
        let (mut tgt_boundary, mut tgt_min_freq) = (boundary0, min_freq0);
        if get("tgt_requested").is_ok() {
            tgt_boundary = string("tgt_boundary")?.parse().map_err(fmt_err)?;
            tgt_min_freq = num("tgt_min_freq")?;
            tgt_requested = usize::try_from(num("tgt_requested")?)
                .or_else(|_| bad("tgt_requested is too large"))?;
        } else if let Some((a, b)) = name.split_once('/') {
            src_requested = requested_from_name(a)
                .ok_or_else(|| ModelError::Format("granularity: unreadable name".into()))?;
            tgt_requested = requested_from_name(b)
                .ok_or_else(|| ModelError::Format("granularity: unreadable name".into()))?;
        }
        let mut sides = Vec::with_capacity(2);
        for (vocab, fp_key, kind, boundary, min_freq, requested) in [
            (
                sv,
                "src_table_fingerprint",
                &src_kind,
                boundary0,
                min_freq0,
                src_requested,
            ),
            (
                tv,
                "tgt_table_fingerprint",
                &tgt_kind,
                tgt_boundary,
                tgt_min_freq,
                tgt_requested,
            ),
        ] {
            let (seg, units) = match kind.as_str() {
                "identity" => (
                    SegmenterModel::Identity(Identity::new(vocab)),
                    vocab.clone(),
                ),
                "bpe" => {
                    let n_alpha = self.u64()?;
                    let units = self.vocab("unit")?;
                    let flat = self.u32s()?;
                    if flat.len() % 3 != 0 || n_alpha > units.len() as u64 {
                        return bad("granularity: malformed merges");
                    }
                    let merges: Vec<[u32; 3]> =
                        flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                    let m = BpeModel::from_ids(
                        boundary,
                        min_freq,
                        requested,
                        &units,
                        n_alpha as usize,
                        &merges,
                    )
                    .map_err(|e| ModelError::Format(e.to_string()))?;
                    (SegmenterModel::Bpe(m), units)
                }
                "unigram" => {
                    let n_alpha = self.u64()?;
                    let units = self.vocab("unit")?;
                    let bits = self.u32s()?;
                    if n_alpha > units.len() as u64 {
                        return bad("granularity: malformed unigram model");
                    }
                    let logp: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
                    let longest = units
                        .ids()
                        .map(|u| {
                            let mut n = 0;
                            crate::segment::for_each_char(units.word(u), |_, _| n += 1);
                            n.max(1)
                        })
                        .max()
                        .unwrap_or(1);
                    let m = UnigramModel::from_parts(
                        boundary,
                        requested,
                        longest,
                        units.clone(),
                        n_alpha as usize,
                        logp,
                    )
                    .map_err(|e| ModelError::Format(e.to_string()))?;
                    (SegmenterModel::Unigram(m), units)
                }
                "chargram" => {
                    let units = self.vocab("unit")?;
                    let m = ChargramModel::from_parts(
                        requested >> 8,
                        requested & 0xff,
                        min_freq,
                        units.clone(),
                    )
                    .map_err(|e| ModelError::Format(format!("granularity: {e}")))?;
                    (SegmenterModel::Chargram(m), units)
                }
                _ => return bad(format!("unknown segmenter kind {kind:?}")),
            };
            let offsets = self.u32s()?;
            let unit_ids = self.u32s()?;
            let spans = self.u32s()?;
            if unit_ids.len() != spans.len() {
                return bad("granularity: piece arrays differ in length");
            }
            let pieces = unit_ids
                .iter()
                .zip(&spans)
                .map(|(&unit, &sp)| Piece {
                    unit,
                    start: sp as u16,
                    end: (sp >> 16) as u16,
                })
                .collect();
            let table = SegmentationTable::from_parts_with(
                seg.name(),
                vocab,
                units,
                offsets,
                pieces,
                seg.partitions(),
            )
            .map_err(fmt_err)?;
            if table.fingerprint() != hex(fp_key)? {
                return bad("segmentation table does not match its stored fingerprint");
            }
            sides.push((seg, table));
        }
        let (tgt_segmenter, tgt) = sides.pop().unwrap();
        let (src_segmenter, src) = sides.pop().unwrap();
        let g_name = if src_segmenter.name() == tgt_segmenter.name() {
            src_segmenter.name()
        } else {
            format!("{}/{}", src_segmenter.name(), tgt_segmenter.name())
        };
        if g_name != name {
            return bad(format!(
                "granularity header names {name:?} but its segmenters are {g_name:?}"
            ));
        }
        let counts = self.counts(
            mode,
            src.units().len(),
            tgt.units().len(),
            hex("counts_fingerprint")?,
        )?;
        Ok(Granularity {
            src_segmenter,
            tgt_segmenter,
            src,
            tgt,
            counts: counts.into(),
            corpus_fingerprint: hex("corpus_fingerprint")?,
        })
    }

    fn count(&mut self, elem: u64) -> Result<u64, ModelError> {
        let n = self.u64()?;
        match n.checked_mul(elem) {
            Some(b) if b <= self.len - self.pos => Ok(n),
            _ => bad("array length exceeds the file"),
        }
    }
    fn u32s(&mut self) -> Result<Vec<u32>, ModelError> {
        let n = self.count(4)?;
        let mut out = Vec::with_capacity(n as usize);
        let mut left = n;
        while left > 0 {
            let k = left.min(1 << 15);
            let b = self.bytes(k * 4)?;
            out.extend(
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
            );
            left -= k;
        }
        self.align8()?;
        Ok(out)
    }
    fn u64s(&mut self) -> Result<Vec<u64>, ModelError> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n as usize);
        let mut left = n;
        while left > 0 {
            let k = left.min(1 << 14);
            let b = self.bytes(k * 8)?;
            out.extend(
                b.chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap())),
            );
            left -= k;
        }
        self.align8()?;
        Ok(out)
    }
}

// ---- a minimal flat-JSON reader/writer, enough for `meta` (no dependency on serde_json) ----

#[derive(Debug, PartialEq)]
enum Json {
    Str(String),
    Num(u64),
    Bool(bool),
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_flat_json(text: &str) -> Result<Vec<(String, Json)>, String> {
    let b: Vec<char> = text.chars().collect();
    let mut i = 0;
    let ws = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let string = |i: &mut usize| -> Result<String, String> {
        if b.get(*i) != Some(&'"') {
            return Err("expected a string".into());
        }
        *i += 1;
        let mut out = String::new();
        loop {
            let c = *b.get(*i).ok_or("unterminated string")?;
            *i += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let e = *b.get(*i).ok_or("unterminated escape")?;
                    *i += 1;
                    match e {
                        '"' | '\\' | '/' => out.push(e),
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        'u' => {
                            let h: String = b
                                .get(*i..*i + 4)
                                .ok_or("short \\u escape")?
                                .iter()
                                .collect();
                            *i += 4;
                            let v = u32::from_str_radix(&h, 16).map_err(|_| "bad \\u escape")?;
                            out.push(char::from_u32(v).ok_or("bad \\u escape")?);
                        }
                        _ => return Err("unknown escape".into()),
                    }
                }
                c => out.push(c),
            }
        }
    };
    ws(&mut i);
    if b.get(i) != Some(&'{') {
        return Err("expected an object".into());
    }
    i += 1;
    let mut out: Vec<(String, Json)> = Vec::new();
    ws(&mut i);
    if b.get(i) == Some(&'}') {
        i += 1;
    } else {
        loop {
            ws(&mut i);
            let key = string(&mut i)?;
            ws(&mut i);
            if b.get(i) != Some(&':') {
                return Err("expected ':'".into());
            }
            i += 1;
            ws(&mut i);
            let val = match b.get(i) {
                Some('"') => Json::Str(string(&mut i)?),
                Some(c) if c.is_ascii_digit() => {
                    let start = i;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    let s: String = b[start..i].iter().collect();
                    Json::Num(s.parse().map_err(|_| "number out of range")?)
                }
                Some('t') if b[i..].starts_with(&['t', 'r', 'u', 'e']) => {
                    i += 4;
                    Json::Bool(true)
                }
                Some('f') if b[i..].starts_with(&['f', 'a', 'l', 's', 'e']) => {
                    i += 5;
                    Json::Bool(false)
                }
                _ => return Err("unsupported value".into()),
            };
            if out.iter().any(|(k, _)| *k == key) {
                return Err(format!("duplicate key {key:?}"));
            }
            out.push((key, val));
            ws(&mut i);
            match b.get(i) {
                Some(',') => i += 1,
                Some('}') => {
                    i += 1;
                    break;
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
    ws(&mut i);
    if i != b.len() {
        return Err("trailing characters".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn corpus() -> (TrainingCorpus, ReadOptions) {
        let opts = ReadOptions::default();
        let src = ["a b c", "a a d", "a b c", "ö é b", "d d e f"];
        let tgt = ["x y", "x z", "x y", "w ü", "z z q"];
        (TrainingCorpus::from_lines(&src, &tgt, &opts).unwrap(), opts)
    }

    fn model() -> Model {
        let (tc, opts) = corpus();
        Model::train(&tc, &opts)
    }

    fn bytes(m: &Model) -> Vec<u8> {
        let mut v = Vec::new();
        m.write_to(&mut v).unwrap();
        v
    }

    fn assert_same(a: &Model, b: &Model) {
        assert_eq!(a.meta, b.meta);
        assert_eq!(a.lexicon.counts(), b.lexicon.counts());
        assert_eq!(
            a.lexicon.counts().fingerprint(),
            b.lexicon.counts().fingerprint()
        );
        for (x, y) in [(&a.src_vocab, &b.src_vocab), (&a.tgt_vocab, &b.tgt_vocab)] {
            assert_eq!(x.len(), y.len());
            for id in 0..x.len() as u32 {
                assert_eq!(x.word(id), y.word(id));
                assert_eq!(x.freq(id), y.freq(id));
                if id >= 2 {
                    assert_eq!(y.get(x.word(id)), id);
                }
            }
        }
    }

    #[test]
    fn deferred_fingerprints_are_computed_on_request_and_equal_the_eager_ones() {
        let (tc, opts) = corpus();
        let eager = Model::train(&tc, &opts);
        let mut lazy = Model::train_deferred(&tc, &opts);
        assert_eq!(
            (lazy.meta.corpus_fingerprint, lazy.meta.counts_fingerprint),
            (0, 0)
        );
        assert_ne!(eager.meta.corpus_fingerprint, 0);
        assert_ne!(eager.meta.counts_fingerprint, 0);
        lazy.fill_fingerprints(&tc);
        assert_eq!(lazy.meta, eager.meta);
        assert_eq!(bytes(&lazy), bytes(&eager));
    }

    #[test]
    fn round_trip_in_memory_and_on_disk() {
        let m = model();
        let b = bytes(&m);
        assert_eq!(b.len() % 8, 0, "the file is 8-byte aligned throughout");
        assert_same(&m, &Model::from_bytes(&b).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.coal");
        m.save(&path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b);
        assert_same(&m, &Model::load(&path).unwrap());
        // only the model remains: the temporary file was renamed away
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        // saving again over an existing file replaces it
        m.save(&path).unwrap();
    }

    #[test]
    fn failed_save_leaves_no_file() {
        let m = model();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing-dir").join("m.coal");
        assert!(m.save(&path).is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn deterministic_bytes_at_any_thread_count() {
        let (tc, opts) = corpus();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| bytes(&Model::train(&tc, &opts)));
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap()
            .install(|| bytes(&Model::train(&tc, &opts)));
        assert_eq!(one, many);
    }

    #[test]
    fn every_truncation_is_an_error() {
        let b = bytes(&model());
        for n in 0..b.len() {
            assert!(
                Model::from_bytes(&b[..n]).is_err(),
                "prefix of {n} bytes loaded"
            );
        }
        let mut longer = b.clone();
        longer.push(0);
        assert!(Model::from_bytes(&longer).is_err());
    }

    #[test]
    fn wrong_magic_version_and_end_marker_are_errors() {
        let b = bytes(&model());
        let mut m = b.clone();
        m[0] ^= 1;
        assert!(Model::from_bytes(&m).is_err());
        for v in [0u32, 2, u32::MAX] {
            let mut m = b.clone();
            m[8..12].copy_from_slice(&v.to_le_bytes());
            let e = Model::from_bytes(&m).unwrap_err().to_string();
            assert!(e.contains("version"), "{e}");
        }
        let mut m = b.clone();
        let n = m.len();
        m[n - 1] ^= 1;
        assert!(Model::from_bytes(&m).is_err());
    }

    /// A model with an identity and two BPE granularities (one in each boundary mode, one with
    /// frequency counts).
    fn model_g() -> Model {
        let (tc, opts) = corpus();
        let mut m = Model::train(&tc, &opts);
        let o = crate::segment::BpeOptions {
            merges: 6,
            min_freq: 1,
            boundary: Boundary::Marked,
        };
        let specs = [
            (
                crate::segment::GranularitySpec::Identity,
                o,
                CountMode::Binary,
            ),
            (
                crate::segment::GranularitySpec::Bpe { merges: 6 },
                o,
                CountMode::Binary,
            ),
            (
                crate::segment::GranularitySpec::Bpe { merges: 3 },
                crate::segment::BpeOptions {
                    boundary: Boundary::Merged,
                    ..o
                },
                CountMode::Frequency,
            ),
            (
                crate::segment::GranularitySpec::Unigram { size: 30 },
                o,
                CountMode::Binary,
            ),
        ];
        for (spec, o, mode) in specs {
            let (g, _) = Granularity::train(&tc, spec, &o, mode).unwrap();
            m.add_granularity(g).unwrap();
        }
        // one side segmented, the other not
        let mixed: crate::segment::UnitSpec = "identity/bpe:4".parse().unwrap();
        let (g, _) = Granularity::train_sides(&tc, mixed, &o, CountMode::Binary).unwrap();
        assert_eq!(g.name(), "identity/bpe:4");
        m.add_granularity(g).unwrap();
        m
    }

    #[test]
    fn default_granularity_round_trips_and_word_models_keep_their_meta() {
        let mut m = model_g();
        let plain = bytes(&m);
        assert!(!String::from_utf8_lossy(&plain).contains("default_granularity"));
        m.meta.default_granularity = "bpe:6".into();
        m.meta.default_projection = "norm-support:0.1".into();
        let r = Model::from_bytes(&bytes(&m)).unwrap();
        assert_eq!(r.meta, m.meta);
        assert_eq!(
            Model::from_bytes(&plain).unwrap().meta.default_granularity,
            "word"
        );
    }

    fn assert_same_granularities(a: &Model, b: &Model) {
        assert_eq!(a.granularities.len(), b.granularities.len());
        for (x, y) in a.granularities.iter().zip(&b.granularities) {
            assert_eq!(x.name(), y.name());
            assert!(x.src == y.src && x.tgt == y.tgt);
            assert_eq!(x.counts, y.counts);
            assert_eq!(x.corpus_fingerprint, y.corpus_fingerprint);
            use crate::segment::Segmenter;
            for w in ["hestur", "abc", "öé", "zzz"] {
                let (mut p, mut q) = (Vec::new(), Vec::new());
                x.src_segmenter.segment(w.as_bytes(), &mut p);
                y.src_segmenter.segment(w.as_bytes(), &mut q);
                assert_eq!(p, q);
                let (mut p, mut q) = (Vec::new(), Vec::new());
                x.tgt_segmenter.segment(w.as_bytes(), &mut p);
                y.tgt_segmenter.segment(w.as_bytes(), &mut q);
                assert_eq!(p, q);
            }
        }
    }

    #[test]
    fn granularity_sections_round_trip() {
        let m = model_g();
        let b = bytes(&m);
        assert_eq!(b.len() % 8, 0);
        let r = Model::from_bytes(&b).unwrap();
        assert_same(&m, &r);
        assert_same_granularities(&m, &r);
        assert_eq!(
            bytes(&r),
            b,
            "re-saving a loaded model gives the same bytes"
        );
        // the identity granularity's counts are the word counts
        assert_eq!(*r.granularities[0].counts, *r.lexicon.counts());
        assert_eq!(r.granularities[2].counts.mode(), CountMode::Frequency);
        // a model without granularities is the word-only format, unchanged
        let w = bytes(&model());
        assert!(Model::from_bytes(&w).unwrap().granularities.is_empty());
    }

    #[test]
    fn granularity_bytes_identical_at_any_thread_count() {
        let run = |k| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .unwrap()
                .install(|| bytes(&model_g()))
        };
        assert_eq!(run(1), run(5));
    }

    #[test]
    fn granularity_truncation_and_corruption() {
        let b = bytes(&model_g());
        for n in 0..b.len() {
            assert!(Model::from_bytes(&b[..n]).is_err(), "prefix of {n} bytes");
        }
        for i in 0..b.len() {
            for x in [0x01u8, 0x80] {
                let mut m = b.clone();
                m[i] ^= x;
                let _ = Model::from_bytes(&m); // must not panic
            }
        }
        // too many sections
        let mut m = bytes(&model());
        let n = m.len();
        m[n - 16..n - 8].copy_from_slice(&(MAX_GRANULARITIES + 1).to_le_bytes());
        assert!(Model::from_bytes(&m).is_err());
        // a section claimed but absent
        let mut m = bytes(&model());
        m[n - 16..n - 8].copy_from_slice(&1u64.to_le_bytes());
        assert!(Model::from_bytes(&m).is_err());
    }

    #[test]
    fn character_ngram_granularity_round_trips() {
        let (tc, opts) = corpus();
        let mut m = Model::train(&tc, &opts);
        let spec: crate::segment::GranularitySpec = "chargram:3-4".parse().unwrap();
        let (g, _) = Granularity::train(
            &tc,
            spec,
            &crate::segment::BpeOptions::default(),
            CountMode::Binary,
        )
        .unwrap();
        assert!(!g.partitions());
        m.add_granularity(g).unwrap();
        let b = bytes(&m);
        let r = Model::from_bytes(&b).unwrap();
        assert_same_granularities(&m, &r);
        assert!(!r.granularities[0].partitions());
        assert_eq!(bytes(&r), b);
        for n in 0..b.len() {
            assert!(Model::from_bytes(&b[..n]).is_err());
        }
    }

    #[test]
    fn granularity_over_other_vocabularies_is_refused() {
        let mut m = model();
        let other = TrainingCorpus::from_lines(&["q"], &["r"], &ReadOptions::default()).unwrap();
        let (g, _) = Granularity::train(
            &other,
            crate::segment::GranularitySpec::Identity,
            &crate::segment::BpeOptions::default(),
            CountMode::Binary,
        )
        .unwrap();
        assert!(m.add_granularity(g).is_err());
    }

    #[test]
    fn single_byte_corruption_never_panics_and_counts_corruption_is_caught() {
        let b = bytes(&model());
        for i in 0..b.len() {
            for x in [0x01u8, 0x80, 0xff] {
                let mut m = b.clone();
                m[i] ^= x;
                let _ = Model::from_bytes(&m); // must not panic or hang
            }
        }
        // Corrupt every byte of the counts section's arrays: caught by validation or the
        // fingerprint (a corrupted vocabulary or the meta may be a valid different model).
        let n = b.len();
        let counts_start = n - 8 - 8 - 8 * 8; // inside the trailing arrays, conservative
        for i in counts_start..n {
            let mut m = b.clone();
            m[i] ^= 0x04;
            assert!(
                Model::from_bytes(&m).is_err(),
                "corruption at {i} was accepted"
            );
        }
    }

    #[test]
    fn huge_length_fields_do_not_allocate_or_panic() {
        let b = bytes(&model());
        // overwrite each aligned u64 with huge values
        for off in (0..b.len() - 8).step_by(8) {
            for v in [u64::MAX, 1 << 62, 1 << 40, u32::MAX as u64 + 1] {
                let mut m = b.clone();
                m[off..off + 8].copy_from_slice(&v.to_le_bytes());
                let _ = Model::from_bytes(&m);
            }
        }
        // and the unaligned meta length at offset 12
        let mut m = b.clone();
        m[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Model::from_bytes(&m).is_err());
    }

    #[test]
    fn garbage_and_empty_input() {
        assert!(Model::from_bytes(&[]).is_err());
        assert!(Model::from_bytes(b"TWODALGN").is_err());
        assert!(Model::from_bytes(&[0xff; 4096]).is_err());
    }

    #[test]
    fn model_with_bad_counts_is_rejected_even_with_a_valid_layout() {
        // Break an invariant (c_st > c_s) and fix the stored fingerprint, so only structural
        // validation can notice.
        let m = model();
        let cc = m.lexicon.counts();
        let mut counts = cc.counts().to_vec();
        counts[0] = cc.n + 5;
        assert!(CoocCounts::from_parts(
            cc.n,
            cc.src_df.clone(),
            cc.tgt_df.clone(),
            cc.row_ptr().to_vec(),
            cc.cols().to_vec(),
            counts
        )
        .is_err());
        let mut rp = cc.row_ptr().to_vec();
        rp.swap(2, 3);
        assert!(CoocCounts::from_parts(
            cc.n,
            cc.src_df.clone(),
            cc.tgt_df.clone(),
            rp,
            cc.cols().to_vec(),
            cc.counts().to_vec()
        )
        .is_err());
    }

    #[test]
    fn meta_json_round_trip_and_rejections() {
        let mut meta = model().meta;
        meta.tool_version = "1.0 \"quoted\" \\ é\n".into();
        assert_eq!(ModelMeta::from_json(&meta.to_json()).unwrap(), meta);
        for bad_text in [
            "",
            "{",
            "[]",
            "{\"a\":1,}",
            "{\"max_len\":-1}",
            "{\"a\":1}x",
        ] {
            assert!(ModelMeta::from_json(bad_text).is_err(), "{bad_text}");
        }
        let json = meta.to_json().replace("\"lines\"", "\"lines2\"");
        assert!(ModelMeta::from_json(&json).is_err());
    }

    proptest! {
        #[test]
        fn random_mutations_never_panic(
            edits in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
            cut in prop::option::of(any::<prop::sample::Index>()),
        ) {
            let mut m = bytes(&model());
            for (i, v) in edits {
                let k = i.index(m.len());
                m[k] = v;
            }
            if let Some(c) = cut {
                m.truncate(c.index(m.len() + 1));
            }
            let _ = Model::from_bytes(&m);
        }
    }
}
