//! Units and their mapping back to words.
//!
//! A [`SegmentationTable`] holds every word type of a vocabulary presegmented once (CSR: word id
//! → pieces), built in parallel with a result that does not depend on the thread count. A
//! sentence's units are its words' table slices concatenated into a reusable [`UnitBuf`]; the
//! resulting [`UnitSentence`] keeps, per unit, its parent word position and its index inside
//! that word. The byte span of a unit is in the table entry of its parent word type.
//!
//! The reserved word ids 0 (NULL) and 1 (UNK) map to the units 0 and 1 with an empty span: an
//! unknown word in new text has no bytes to segment.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use swa_common::corpus::{Vocab, FIRST_WORD};

use crate::cooc::{CoocCounts, CountMode, CountTimes};
use crate::input::TrainingCorpus;
use crate::segment::{
    BpeModel, BpeOptions, BpeTrainStats, ChargramModel, ChargramOptions, GranularitySpec, Identity,
    Piece, Segmenter, SegmenterModel, UnigramModel, UnigramOptions, UnitSpec, FALLBACK_UNIT,
};

/// Every word type of a vocabulary, presegmented once.
#[derive(Clone, Debug)]
pub struct SegmentationTable {
    offsets: Vec<u32>,
    pieces: Vec<Piece>,
    units: Vocab,
    name: String,
    /// [`words_fingerprint`] of the word vocabulary the table was built over.
    words_fp: u64,
}

/// A fingerprint of the ordered word bytes of a vocabulary (ids `FIRST_WORD..`; frequencies are
/// not included). It binds a segmentation table to the words it was built for. Computed in
/// fixed-size chunks that run in parallel and are combined in order, so the value does not
/// depend on the thread count.
pub fn words_fingerprint(vocab: &Vocab) -> u64 {
    const CHUNK: usize = 4096;
    const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let fnv = |mut h: u64, bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
        h
    };
    let n = vocab.len();
    let parts: Vec<u64> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|c| {
            let mut h = BASIS;
            for id in (c * CHUNK) as u32..((c + 1) * CHUNK).min(n) as u32 {
                if id >= FIRST_WORD {
                    let w = vocab.word(id);
                    h = fnv(h, &(w.len() as u64).to_le_bytes());
                    h = fnv(h, w);
                }
            }
            h
        })
        .collect();
    let mut h = fnv(BASIS, &(n as u64).to_le_bytes());
    for p in parts {
        h = fnv(h, &p.to_le_bytes());
    }
    h
}

impl PartialEq for SegmentationTable {
    fn eq(&self, o: &Self) -> bool {
        self.offsets == o.offsets
            && self.pieces == o.pieces
            && self.name == o.name
            && self.units.len() == o.units.len()
            && (0..self.units.len() as u32).all(|u| {
                self.units.word(u) == o.units.word(u) && self.units.freq(u) == o.units.freq(u)
            })
    }
}

/// Errors from table construction and validation.
pub type TableError = String;

impl SegmentationTable {
    /// Segment every word of `vocab` with `seg` (parallel; identical result at any thread
    /// count). Unit frequencies are recomputed as `Σ_w freq(w) · occurrences of the unit in w`.
    ///
    /// # Panics
    /// If the table would hold more than `u32::MAX` pieces.
    pub fn build(vocab: &Vocab, seg: &dyn Segmenter) -> SegmentationTable {
        let n = vocab.len();
        const CHUNK: usize = 4096;
        let chunks: Vec<(Vec<u32>, Vec<Piece>)> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let (a, b) = (c * CHUNK, ((c + 1) * CHUNK).min(n));
                let mut lens = Vec::with_capacity(b - a);
                let mut pieces = Vec::with_capacity((b - a) * 2);
                for id in a as u32..b as u32 {
                    let before = pieces.len();
                    if id < FIRST_WORD {
                        pieces.push(Piece {
                            unit: id,
                            start: 0,
                            end: 0,
                        });
                    } else {
                        seg.segment(vocab.word(id), &mut pieces);
                        if pieces.len() == before {
                            // an empty word (not produced by the corpus reader)
                            pieces.push(Piece {
                                unit: FALLBACK_UNIT,
                                start: 0,
                                end: 0,
                            });
                        }
                    }
                    lens.push((pieces.len() - before) as u32);
                }
                (lens, pieces)
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.1.len()).sum();
        assert!(
            total <= u32::MAX as usize,
            "segmentation table exceeds u32 offsets"
        );
        let mut offsets = Vec::with_capacity(n + 1);
        let mut pieces = Vec::with_capacity(total);
        offsets.push(0u32);
        for (lens, p) in chunks {
            for l in lens {
                offsets.push(offsets.last().unwrap() + l);
            }
            pieces.extend_from_slice(&p);
        }
        let base = seg.unit_vocab();
        let mut freq = vec![0u64; base.len()];
        for id in vocab.ids() {
            let f = vocab.freq(id);
            let (a, b) = (
                offsets[id as usize] as usize,
                offsets[id as usize + 1] as usize,
            );
            for p in &pieces[a..b] {
                freq[p.unit as usize] += f;
            }
        }
        let words: Vec<Vec<u8>> = base.ids().map(|u| base.word(u).to_vec()).collect();
        let units = Vocab::from_words(words, freq[FIRST_WORD as usize..].to_vec())
            .expect("a segmenter's unit vocabulary has distinct entries");
        SegmentationTable {
            offsets,
            pieces,
            units,
            name: seg.name(),
            words_fp: words_fingerprint(vocab),
        }
    }

    /// Rebuild from stored parts (model loading), checking every structural invariant against
    /// the word vocabulary: one offset per word plus one, monotone, at least one piece per
    /// word, unit ids inside the unit vocabulary, and spans that partition each word (reserved
    /// ids: one empty span; words longer than `MAX_WORD_BYTES`: one saturated span).
    pub fn from_parts(
        name: String,
        vocab: &Vocab,
        units: Vocab,
        offsets: Vec<u32>,
        pieces: Vec<Piece>,
    ) -> Result<SegmentationTable, TableError> {
        Self::from_parts_with(name, vocab, units, offsets, pieces, true)
    }

    /// As [`SegmentationTable::from_parts`]; with `partition = false` (character n-grams) the
    /// spans of a word need only be non-empty, inside the word, ordered by `(start, end)` and
    /// together cover it.
    pub fn from_parts_with(
        name: String,
        vocab: &Vocab,
        units: Vocab,
        offsets: Vec<u32>,
        pieces: Vec<Piece>,
        partition: bool,
    ) -> Result<SegmentationTable, TableError> {
        if offsets.len() != vocab.len() + 1 || offsets[0] != 0 {
            return Err("table offsets do not match the word vocabulary".into());
        }
        if *offsets.last().unwrap() as usize != pieces.len() {
            return Err("table offsets do not match the pieces".into());
        }
        if offsets.windows(2).any(|w| w[0] >= w[1]) {
            return Err("a word has no pieces, or offsets are not monotone".into());
        }
        let n_units = units.len() as u32;
        for id in 0..vocab.len() as u32 {
            let ps = &pieces[offsets[id as usize] as usize..offsets[id as usize + 1] as usize];
            if ps.iter().any(|p| p.unit >= n_units) {
                return Err(format!("word {id} has a unit id out of range"));
            }
            let len = if id < FIRST_WORD {
                0
            } else {
                vocab.word(id).len()
            };
            let len = len.min(crate::segment::MAX_WORD_BYTES);
            if partition {
                let mut pos = 0usize;
                for p in ps {
                    if p.start as usize != pos || p.end < p.start {
                        return Err(format!("word {id}: spans do not partition the word"));
                    }
                    pos = p.end as usize;
                }
                if pos != len {
                    return Err(format!("word {id}: spans do not cover the word"));
                }
            } else if id < FIRST_WORD {
                if ps.len() != 1 || ps[0].start != 0 || ps[0].end != 0 {
                    return Err(format!("reserved id {id}: one empty span expected"));
                }
            } else {
                let mut covered = 0usize;
                let mut prev = (0u16, 0u16);
                for p in ps {
                    if p.start >= p.end || p.end as usize > len || (p.start, p.end) < prev {
                        return Err(format!("word {id}: invalid n-gram span"));
                    }
                    if p.start as usize > covered {
                        return Err(format!("word {id}: spans do not cover the word"));
                    }
                    covered = covered.max(p.end as usize);
                    prev = (p.start, p.end);
                }
                if covered != len {
                    return Err(format!("word {id}: spans do not cover the word"));
                }
            }
        }
        Ok(SegmentationTable {
            offsets,
            pieces,
            units,
            name,
            words_fp: words_fingerprint(vocab),
        })
    }

    /// The pieces of word `word`.
    #[inline]
    pub fn pieces(&self, word: u32) -> &[Piece] {
        &self.pieces[self.offsets[word as usize] as usize..self.offsets[word as usize + 1] as usize]
    }

    /// Number of word types covered (the word vocabulary's length).
    pub fn n_words(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The unit vocabulary, with frequencies from the word vocabulary the table was built on.
    pub fn units(&self) -> &Vocab {
        &self.units
    }

    /// [`words_fingerprint`] of the word vocabulary this table was built over.
    pub fn words_fingerprint(&self) -> u64 {
        self.words_fp
    }

    /// The segmenter's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// CSR offsets (`n_words + 1`).
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// All pieces, word after word.
    pub fn all_pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// Bytes held by offsets and pieces (`4(V+1) + 8·pieces`; the unit vocabulary not included).
    pub fn memory_bytes(&self) -> usize {
        self.offsets.len() * 4 + self.pieces.len() * std::mem::size_of::<Piece>()
    }

    /// Units that some word of the table uses (without NULL and UNK unless a word maps to them).
    pub fn units_used(&self) -> usize {
        let mut seen = vec![false; self.units.len()];
        for p in &self.pieces[self.offsets[FIRST_WORD as usize] as usize..] {
            seen[p.unit as usize] = true;
        }
        seen.iter().filter(|&&s| s).count()
    }

    /// FNV-1a over the name, offsets, pieces and unit vocabulary.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut put = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        put(&(self.name.len() as u64).to_le_bytes());
        put(self.name.as_bytes());
        put(&(self.offsets.len() as u64).to_le_bytes());
        self.offsets.iter().for_each(|x| put(&x.to_le_bytes()));
        for p in &self.pieces {
            put(&p.unit.to_le_bytes());
            put(&p.start.to_le_bytes());
            put(&p.end.to_le_bytes());
        }
        put(&(self.units.len() as u64).to_le_bytes());
        for u in 0..self.units.len() as u32 {
            let w = self.units.word(u);
            put(&(w.len() as u64).to_le_bytes());
            put(w);
            put(&self.units.freq(u).to_le_bytes());
        }
        h
    }

    /// Expand a sentence of word ids into `buf` and view it as units.
    ///
    /// # Panics
    /// If the sentence has more than 65,536 words (parent positions are `u16`) or a word id is
    /// outside the table.
    pub fn expand<'b>(&self, words: &[u32], buf: &'b mut UnitBuf) -> UnitSentence<'b> {
        assert!(
            words.len() <= u16::MAX as usize + 1,
            "sentence too long for u16 positions"
        );
        buf.units.clear();
        buf.parent.clear();
        buf.index_in_parent.clear();
        for (i, &w) in words.iter().enumerate() {
            for (k, p) in self.pieces(w).iter().enumerate() {
                buf.units.push(p.unit);
                buf.parent.push(i as u16);
                buf.index_in_parent.push(k as u16);
            }
        }
        UnitSentence {
            units: &buf.units,
            parent: &buf.parent,
            index_in_parent: &buf.index_in_parent,
        }
    }

    /// Append the units of `words` to `out` (no mapping; used by counting).
    #[inline]
    pub fn extend_units(&self, words: &[u32], out: &mut Vec<u32>) {
        for &w in words {
            out.extend(self.pieces(w).iter().map(|p| p.unit));
        }
    }
}

/// Reusable per-thread storage for [`UnitSentence`]s; steady state does not allocate.
#[derive(Clone, Debug, Default)]
pub struct UnitBuf {
    units: Vec<u32>,
    parent: Vec<u16>,
    index_in_parent: Vec<u16>,
}

impl UnitBuf {
    /// Empty the buffer (keeping its capacity).
    pub fn clear(&mut self) {
        self.units.clear();
        self.parent.clear();
        self.index_in_parent.clear();
    }

    /// Append one unit of the word at position `parent`, as piece `index` of that word.
    #[inline]
    pub fn push(&mut self, unit: u32, parent: u16, index: u16) {
        self.units.push(unit);
        self.parent.push(parent);
        self.index_in_parent.push(index);
    }

    /// The buffer's content as a sentence.
    pub fn sentence(&self) -> UnitSentence<'_> {
        UnitSentence {
            units: &self.units,
            parent: &self.parent,
            index_in_parent: &self.index_in_parent,
        }
    }
}

/// A sentence as units, with the map back to words.
///
/// `index_in_parent` is `u16` (the design sketch had `u8`): a word of up to 65,535 bytes can
/// have that many pieces, and the field must not wrap.
#[derive(Clone, Copy, Debug)]
pub struct UnitSentence<'a> {
    pub units: &'a [u32],
    /// Position of each unit's word in the sentence (non-decreasing).
    pub parent: &'a [u16],
    /// Index of each unit within its word (0 for a word's first unit).
    pub index_in_parent: &'a [u16],
}

impl UnitSentence<'_> {
    pub fn len(&self) -> usize {
        self.units.len()
    }
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }
}

/// A training corpus seen through a segmentation table per side. Any granularity counts
/// through the same code; the word level is the identity table.
#[derive(Clone, Copy, Debug)]
pub struct UnitCorpus<'c> {
    pub corpus: &'c TrainingCorpus,
    pub src: &'c SegmentationTable,
    pub tgt: &'c SegmentationTable,
}

impl<'c> UnitCorpus<'c> {
    /// Check that the tables were built for this corpus's vocabularies and that sentences fit
    /// `u16` positions.
    pub fn new(
        corpus: &'c TrainingCorpus,
        src: &'c SegmentationTable,
        tgt: &'c SegmentationTable,
    ) -> Result<UnitCorpus<'c>, String> {
        let c = &corpus.corpus;
        if src.n_words() != c.src_vocab.len() || tgt.n_words() != c.tgt_vocab.len() {
            return Err("segmentation tables do not match the corpus vocabularies".into());
        }
        if c.src.max_len().max(c.tgt.max_len()) > u16::MAX as usize + 1 {
            return Err("a sentence has more than 65,536 words".into());
        }
        Ok(UnitCorpus { corpus, src, tgt })
    }

    pub fn n_pairs(&self) -> usize {
        self.corpus.corpus.n_pairs()
    }

    /// Source sentence `i` as units.
    pub fn src_sentence<'b>(&self, i: usize, buf: &'b mut UnitBuf) -> UnitSentence<'b> {
        self.src.expand(self.corpus.corpus.src.sentence(i), buf)
    }

    /// Target sentence `i` as units.
    pub fn tgt_sentence<'b>(&self, i: usize, buf: &'b mut UnitBuf) -> UnitSentence<'b> {
        self.tgt.expand(self.corpus.corpus.tgt.sentence(i), buf)
    }

    /// Unit tokens per side over distinct pairs, and the expansion factors `φ` (units per
    /// word) per side.
    pub fn expansion(&self) -> Expansion {
        let c = &self.corpus.corpus;
        let side = |s: &swa_common::corpus::Side, t: &SegmentationTable| -> (u64, u64) {
            (0..c.n_pairs())
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| {
                    let ws = s.sentence(i);
                    let u: usize = ws.iter().map(|&w| t.pieces(w).len()).sum();
                    (ws.len() as u64, u as u64)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        let (sw, su) = side(&c.src, self.src);
        let (tw, tu) = side(&c.tgt, self.tgt);
        Expansion {
            src_words: sw,
            src_units: su,
            tgt_words: tw,
            tgt_units: tu,
        }
    }
}

/// Token counts at word and unit level (over distinct pairs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Expansion {
    pub src_words: u64,
    pub src_units: u64,
    pub tgt_words: u64,
    pub tgt_units: u64,
}

impl Expansion {
    /// Source units per source word.
    pub fn phi_src(&self) -> f64 {
        self.src_units as f64 / self.src_words.max(1) as f64
    }
    /// Target units per target word.
    pub fn phi_tgt(&self) -> f64 {
        self.tgt_units as f64 / self.tgt_words.max(1) as f64
    }
}

/// One extra granularity of a model (`units`): a segmenter per side, its tables over
/// the model's word vocabularies, and the unit-level counts.
#[derive(Clone, Debug)]
pub struct Granularity {
    pub src_segmenter: SegmenterModel,
    pub tgt_segmenter: SegmenterModel,
    pub src: SegmentationTable,
    pub tgt: SegmentationTable,
    /// Shared with the unit lexicons built over them.
    pub counts: Arc<CoocCounts>,
    /// `Corpus::fingerprint` of the text the segmenters were trained and the units counted on.
    pub corpus_fingerprint: u64,
}

/// Costs of building a granularity, for the benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct GranularityStats {
    /// BPE training per side (absent for the identity segmenter).
    pub src_bpe: Option<BpeTrainStats>,
    pub tgt_bpe: Option<BpeTrainStats>,
    /// Training both segmenters (seconds; BPE, Unigram and n-gram vocabularies).
    pub segmenter_s: f64,
    /// Building both segmentation tables (seconds).
    pub table_s: f64,
    /// Unit-level counting (seconds) and its stages.
    pub count_s: f64,
    pub count_times: CountTimes,
    pub expansion: Expansion,
}

impl Granularity {
    /// Train the segmenters of `spec` on each side's word-frequency list (`bpe` gives
    /// `min_freq` and the boundary mode; its `merges` is replaced by the spec's), build the
    /// tables and count units in `mode`, on the current rayon pool.
    pub fn train(
        tc: &TrainingCorpus,
        spec: GranularitySpec,
        bpe: &BpeOptions,
        mode: CountMode,
    ) -> Result<(Granularity, GranularityStats), String> {
        Self::train_sides(
            tc,
            UnitSpec {
                src: spec,
                tgt: spec,
            },
            bpe,
            mode,
        )
    }

    /// As [`Granularity::train`], with a segmenter per side (`identity` on a side that is not
    /// segmented).
    pub fn train_sides(
        tc: &TrainingCorpus,
        spec: UnitSpec,
        bpe: &BpeOptions,
        mode: CountMode,
    ) -> Result<(Granularity, GranularityStats), String> {
        let c = &tc.corpus;
        let mut st = GranularityStats::default();
        if spec.is_word() {
            return Err("the word level is not an extra granularity".into());
        }
        let side = |g: GranularitySpec, v: &Vocab| -> (SegmenterModel, Option<BpeTrainStats>) {
            match g {
                GranularitySpec::Word | GranularitySpec::Identity => {
                    (SegmenterModel::Identity(Identity::new(v)), None)
                }
                GranularitySpec::Bpe { merges } => {
                    let o = BpeOptions { merges, ..*bpe };
                    let (m, s) = BpeModel::train_vocab(v, &o);
                    (SegmenterModel::Bpe(m), Some(s))
                }
                GranularitySpec::Unigram { size } => {
                    let o = UnigramOptions {
                        size,
                        boundary: bpe.boundary,
                        ..UnigramOptions::default()
                    };
                    let (m, _) = UnigramModel::train_vocab(v, &o);
                    (SegmenterModel::Unigram(m), None)
                }
                GranularitySpec::Chargram { min_n, max_n } => {
                    let o = ChargramOptions {
                        min_n: min_n as usize,
                        max_n: max_n as usize,
                        ..ChargramOptions::default()
                    };
                    let (m, _) = ChargramModel::train_vocab(v, &o);
                    (SegmenterModel::Chargram(m), None)
                }
                #[cfg(feature = "morph")]
                GranularitySpec::Morfessor {
                    alpha_milli,
                    min_freq,
                } => {
                    let o = crate::segment::MorfessorOptions {
                        alpha: alpha_milli as f64 / 1000.0,
                        boundary: bpe.boundary,
                        min_freq: min_freq as u64,
                        ..Default::default()
                    };
                    let (m, _) = crate::segment::MorfessorModel::train_vocab(v, &o);
                    (SegmenterModel::Morfessor(m), None)
                }
            }
        };
        let t0 = Instant::now();
        let ((src_segmenter, ss), (tgt_segmenter, ts)) = rayon::join(
            || side(spec.src, &c.src_vocab),
            || side(spec.tgt, &c.tgt_vocab),
        );
        st.src_bpe = ss;
        st.tgt_bpe = ts;
        st.segmenter_s = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let (src, tgt) = rayon::join(
            || SegmentationTable::build(&c.src_vocab, &src_segmenter),
            || SegmentationTable::build(&c.tgt_vocab, &tgt_segmenter),
        );
        st.table_s = t0.elapsed().as_secs_f64();
        let uc = UnitCorpus::new(tc, &src, &tgt)?;
        st.expansion = uc.expansion();
        let t0 = Instant::now();
        let (counts, times) = CoocCounts::count_units_timed(&uc, mode)?;
        st.count_s = t0.elapsed().as_secs_f64();
        st.count_times = times;
        Ok((
            Granularity {
                src_segmenter,
                tgt_segmenter,
                src,
                tgt,
                counts: counts.into(),
                corpus_fingerprint: c.fingerprint(),
            },
            st,
        ))
    }

    /// The granularity's name: the segmenter's (`identity`, `bpe:N`), or `SRC/TGT` when the
    /// sides differ (`identity/bpe:8000`). It is the `UnitSpec` that trains it.
    /// Whether both segmenters partition their words (false for character n-grams, whose
    /// tables serve Architecture B only and cannot be stored in a model file).
    pub fn partitions(&self) -> bool {
        self.src_segmenter.partitions() && self.tgt_segmenter.partitions()
    }

    pub fn name(&self) -> String {
        let (a, b) = (self.src_segmenter.name(), self.tgt_segmenter.name());
        if a == b {
            a
        } else {
            format!("{a}/{b}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{Boundary, MAX_WORD_BYTES};
    use proptest::prelude::*;
    use swa_common::corpus::{ReadOptions, UNK};

    fn corpus(src: &[&str], tgt: &[&str]) -> TrainingCorpus {
        TrainingCorpus::from_lines(src, tgt, &ReadOptions::default()).unwrap()
    }

    fn bpe(v: &Vocab, merges: usize) -> BpeModel {
        BpeModel::train_vocab(
            v,
            &BpeOptions {
                merges,
                ..BpeOptions::default()
            },
        )
        .0
    }

    #[test]
    fn identity_table_is_the_vocabulary() {
        let tc = corpus(&["a b c", "b c"], &["x", "y y"]);
        let v = &tc.corpus.src_vocab;
        let t = SegmentationTable::build(v, &Identity::new(v));
        assert_eq!(t.n_words(), v.len());
        for id in 0..v.len() as u32 {
            assert_eq!(t.pieces(id).len(), 1);
            assert_eq!(t.pieces(id)[0].unit, id);
            assert_eq!(t.units().word(id), v.word(id));
            assert_eq!(t.units().freq(id), v.freq(id));
        }
        assert_eq!(t.units_used(), v.len() - 2);
        assert_eq!(t.memory_bytes(), (v.len() + 1) * 4 + v.len() * 8);
    }

    #[test]
    fn unit_sentences_map_back_to_words() {
        let tc = corpus(
            &["hestur hestar hesta", "hestar ar"],
            &["horse horses", "horses"],
        );
        let v = &tc.corpus.src_vocab;
        let t = SegmentationTable::build(v, &bpe(v, 6));
        let mut buf = UnitBuf::default();
        let words = tc.corpus.src.sentence(0).to_vec();
        let us = t.expand(&words, &mut buf);
        assert_eq!(us.len(), us.parent.len());
        let mut rebuilt = vec![Vec::<u8>::new(); words.len()];
        for k in 0..us.len() {
            let i = us.parent[k] as usize;
            let p = t.pieces(words[i])[us.index_in_parent[k] as usize];
            assert_eq!(p.unit, us.units[k]);
            rebuilt[i].extend_from_slice(&v.word(words[i])[p.start as usize..p.end as usize]);
        }
        for (i, &w) in words.iter().enumerate() {
            assert_eq!(rebuilt[i], v.word(w));
        }
        // buffers are reused: a shorter sentence leaves no stale units
        let s1 = tc.corpus.src.sentence(1).to_vec();
        let n1 = t.expand(&s1, &mut buf).len();
        assert_eq!(n1, s1.iter().map(|&w| t.pieces(w).len()).sum::<usize>());
    }

    #[test]
    fn reserved_and_unknown_words() {
        let tc = corpus(&["a"], &["x"]);
        let v = &tc.corpus.src_vocab;
        let t = SegmentationTable::build(v, &bpe(v, 3));
        let mut buf = UnitBuf::default();
        let us = t.expand(&[UNK, v.get(b"a")], &mut buf);
        assert_eq!(us.units[0], UNK);
        assert_eq!(t.pieces(UNK)[0].start, t.pieces(UNK)[0].end);
    }

    #[test]
    fn identical_at_any_thread_count() {
        let mut lines = Vec::new();
        for i in 0..20000u64 {
            lines.push(format!("w{}ar þ{}ð{}", i % 911, (i * 31) % 577, i % 13));
        }
        let tc = TrainingCorpus::from_lines(&lines, &lines, &ReadOptions::default()).unwrap();
        let v = &tc.corpus.src_vocab;
        let m = bpe(v, 300);
        let run = |k: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .unwrap()
                .install(|| SegmentationTable::build(v, &m))
        };
        let (a, b) = (run(1), run(7));
        assert!(a == b);
        assert_eq!(a.fingerprint(), b.fingerprint());
    }

    #[test]
    fn from_parts_validates() {
        let tc = corpus(&["hestur hestar"], &["x"]);
        let v = &tc.corpus.src_vocab;
        let t = SegmentationTable::build(v, &bpe(v, 3));
        let ok = SegmentationTable::from_parts(
            t.name().into(),
            v,
            t.units().clone(),
            t.offsets().to_vec(),
            t.all_pieces().to_vec(),
        )
        .unwrap();
        assert!(ok == t);
        let mut p = t.all_pieces().to_vec();
        let last = p.len() - 1;
        p[last].end -= 1;
        assert!(SegmentationTable::from_parts(
            t.name().into(),
            v,
            t.units().clone(),
            t.offsets().to_vec(),
            p
        )
        .is_err());
        let mut p = t.all_pieces().to_vec();
        p[3].unit = t.units().len() as u32;
        assert!(SegmentationTable::from_parts(
            t.name().into(),
            v,
            t.units().clone(),
            t.offsets().to_vec(),
            p
        )
        .is_err());
    }

    #[test]
    fn long_word_gets_one_saturated_piece() {
        let long = "a".repeat(MAX_WORD_BYTES + 3);
        let tc = corpus(&[&long, "b"], &["x", "y"]);
        let v = &tc.corpus.src_vocab;
        for t in [
            SegmentationTable::build(v, &Identity::new(v)),
            SegmentationTable::build(v, &bpe(v, 5)),
        ] {
            let id = v.get(long.as_bytes());
            assert_eq!(t.pieces(id).len(), 1);
            assert_eq!(t.pieces(id)[0].end, u16::MAX);
            SegmentationTable::from_parts(
                t.name().into(),
                v,
                t.units().clone(),
                t.offsets().to_vec(),
                t.all_pieces().to_vec(),
            )
            .unwrap();
        }
    }

    proptest! {
        /// Mapping integrity: spans partition each word and concatenate back to
        /// it; every unit has a valid parent; parents are non-decreasing; indices within a
        /// parent count up from 0.
        #[test]
        fn mapping_integrity(
            sents in prop::collection::vec(
                prop::collection::vec("[a-dþðæöá]{1,7}|\\PC{1,4}", 1..8), 1..25),
            merges in 0usize..60,
            marked in any::<bool>(),
        ) {
            let lines: Vec<String> = sents.iter().map(|s| s.join(" ")).collect();
            let Ok(tc) = TrainingCorpus::from_lines(&lines, &lines, &ReadOptions::default()) else {
                return Ok(());
            };
            let v = &tc.corpus.src_vocab;
            let boundary = if marked { Boundary::Marked } else { Boundary::Merged };
            let m = BpeModel::train_vocab(v, &BpeOptions { merges, min_freq: 1, boundary }).0;
            let t = SegmentationTable::build(v, &m);
            let uc = UnitCorpus::new(&tc, &t, &t).unwrap();
            let mut buf = UnitBuf::default();
            for i in 0..uc.n_pairs() {
                let words = tc.corpus.src.sentence(i);
                let us = uc.src_sentence(i, &mut buf);
                let mut rebuilt = vec![Vec::<u8>::new(); words.len()];
                for k in 0..us.len() {
                    let i = us.parent[k] as usize;
                    prop_assert!(i < words.len());
                    if k > 0 {
                        prop_assert!(us.parent[k - 1] <= us.parent[k]);
                        let expect = if us.parent[k - 1] == us.parent[k] {
                            us.index_in_parent[k - 1] + 1
                        } else {
                            0
                        };
                        prop_assert_eq!(us.index_in_parent[k], expect);
                    } else {
                        prop_assert_eq!(us.index_in_parent[k], 0);
                    }
                    let p = t.pieces(words[i])[us.index_in_parent[k] as usize];
                    prop_assert_eq!(p.unit, us.units[k]);
                    prop_assert_eq!(p.start as usize, rebuilt[i].len());
                    rebuilt[i].extend_from_slice(&v.word(words[i])[p.start as usize..p.end as usize]);
                }
                for (i, &w) in words.iter().enumerate() {
                    prop_assert_eq!(&rebuilt[i][..], v.word(w));
                }
            }
        }
    }
}
