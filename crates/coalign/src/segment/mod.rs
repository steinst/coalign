//! Segmenters: word type → pieces (units) inside the word.
//!
//! A [`Segmenter`] maps the bytes of one word to a sequence of [`Piece`]s. Pieces never cross
//! a word boundary; for every segmenter here they partition the word: their byte spans are
//! contiguous, start at 0, end at the word's length, and their bytes concatenate back to the
//! word. Unit ids come from the segmenter's own unit vocabulary ([`Segmenter::unit_vocab`]),
//! separate from the word vocabulary, with ids 0 (NULL) and 1 (UNK) reserved as in words.
//!
//! **Long words.** Spans are `u16`. A word longer than [`MAX_WORD_BYTES`] bytes is one piece
//! with the span `0..MAX_WORD_BYTES` (saturated): the identity segmenter keeps its word unit, BPE
//! gives it UNK. No real corpus has such tokens; the rule exists so that no input can panic.

pub mod bpe;
pub mod chargram;
#[cfg(feature = "morph")]
pub mod morfessor;
pub mod unigram;

use std::fmt;
use std::str::FromStr;

use swa_common::corpus::{Vocab, UNK};

pub use bpe::{BpeModel, BpeOptions, BpeTrainStats};
pub use chargram::{ChargramModel, ChargramOptions, ChargramTrainStats};
#[cfg(feature = "morph")]
pub use morfessor::{MorfessorModel, MorfessorOptions, MorfessorTrainStats};
pub use unigram::{UnigramModel, UnigramOptions, UnigramTrainStats};

/// Longest word whose byte spans are exact (spans are `u16`).
pub const MAX_WORD_BYTES: usize = u16::MAX as usize;

/// One piece of a word: unit id plus its byte span `start..end` inside the word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub unit: u32,
    pub start: u16,
    pub end: u16,
}

/// Segments word *types*; never crosses a word boundary.
pub trait Segmenter: Send + Sync {
    /// Name with parameters, e.g. `identity` or `bpe:8000`.
    fn name(&self) -> String;
    /// Append the pieces of `word` to `out` (at least one piece for a non-empty word).
    fn segment(&self, word: &[u8], out: &mut Vec<Piece>);
    /// The unit vocabulary (ids 2.. in id order). Frequencies are those the segmenter knows,
    /// which may be zero; [`crate::units::SegmentationTable::build`] recomputes them.
    fn unit_vocab(&self) -> Vocab;
    /// Whether the pieces of a word partition it (contiguous, non-overlapping spans). Only the
    /// character n-gram segmenter does not; its tables serve Architecture B only.
    fn partitions(&self) -> bool {
        true
    }
}

/// The identity segmenter: every word is one unit, and unit ids are word ids. Under it, every
/// unit-level computation must reproduce the word-level one exactly.
#[derive(Clone, Debug)]
pub struct Identity {
    vocab: Vocab,
}

impl Identity {
    /// The identity over `vocab` (cloned): unit `w` is word `w`; unknown words are UNK.
    pub fn new(vocab: &Vocab) -> Identity {
        Identity {
            vocab: vocab.clone(),
        }
    }
}

impl Segmenter for Identity {
    fn name(&self) -> String {
        "identity".into()
    }

    fn segment(&self, word: &[u8], out: &mut Vec<Piece>) {
        if word.is_empty() {
            return;
        }
        out.push(Piece {
            unit: self.vocab.get(word),
            start: 0,
            end: word.len().min(MAX_WORD_BYTES) as u16,
        });
    }

    fn unit_vocab(&self) -> Vocab {
        self.vocab.clone()
    }
}

/// Whether a piece that starts a word and the same string inside a word are one unit
/// `Marked` (the default) keeps them apart, like SentencePiece's `▁`; in the unit
/// vocabulary a word-initial unit is stored with a leading ASCII space, which no word contains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Boundary {
    #[default]
    Marked,
    Merged,
}

impl Boundary {
    pub fn name(self) -> &'static str {
        match self {
            Boundary::Marked => "marked",
            Boundary::Merged => "merged",
        }
    }
}

impl fmt::Display for Boundary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Boundary {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "marked" => Ok(Boundary::Marked),
            "merged" => Ok(Boundary::Merged),
            _ => Err(format!(
                "unknown boundary mode {s:?} (expected marked or merged)"
            )),
        }
    }
}

/// Which segmenter a granularity uses, as given on the command line: `word` (no units),
/// `identity`, `bpe:N` (N merges per side), `unigram:N` (N units per side, alphabet included) or
/// `chargram:MIN-MAX` (character n-grams, Architecture B only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GranularitySpec {
    Word,
    Identity,
    Bpe {
        merges: usize,
    },
    Unigram {
        size: usize,
    },
    Chargram {
        min_n: u8,
        max_n: u8,
    },
    /// Morfessor Baseline with corpus weight `alpha_milli / 1000`, trained on word types of
    /// frequency `>= min_freq` (experimental; not stored in model files).
    #[cfg(feature = "morph")]
    Morfessor {
        alpha_milli: u32,
        min_freq: u32,
    },
}

/// Default `min_freq` of `morfessor:A` (types seen at least twice are trained on).
#[cfg(feature = "morph")]
pub const MORFESSOR_MIN_FREQ: u32 = 2;

impl fmt::Display for GranularitySpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GranularitySpec::Word => f.write_str("word"),
            GranularitySpec::Identity => f.write_str("identity"),
            GranularitySpec::Bpe { merges } => write!(f, "bpe:{merges}"),
            GranularitySpec::Unigram { size } => write!(f, "unigram:{size}"),
            GranularitySpec::Chargram { min_n, max_n } if min_n == max_n => {
                write!(f, "chargram:{min_n}")
            }
            GranularitySpec::Chargram { min_n, max_n } => write!(f, "chargram:{min_n}-{max_n}"),
            #[cfg(feature = "morph")]
            GranularitySpec::Morfessor {
                alpha_milli,
                min_freq,
            } => {
                write!(f, "morfessor:{}", *alpha_milli as f64 / 1000.0)?;
                if *min_freq != MORFESSOR_MIN_FREQ {
                    write!(f, ":{min_freq}")?;
                }
                Ok(())
            }
        }
    }
}

impl FromStr for GranularitySpec {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "word" => Ok(GranularitySpec::Word),
            "identity" => Ok(GranularitySpec::Identity),
            _ => {
                let count = |n: &str| n.replace('k', "000").parse::<usize>().ok();
                const EXPECTED: &str =
                    "expected word, identity, bpe:N, unigram:N or chargram:MIN-MAX";
                if let Some(n) = s.strip_prefix("bpe:").and_then(count) {
                    Ok(GranularitySpec::Bpe { merges: n })
                } else if let Some(n) = s.strip_prefix("unigram:").and_then(count) {
                    Ok(GranularitySpec::Unigram { size: n })
                } else if let Some(r) = s.strip_prefix("chargram:") {
                    let gram = |x: &str| x.parse::<u8>().ok().filter(|n| (1..=12).contains(n));
                    let (a, b) = match r.split_once('-') {
                        Some((a, b)) => (gram(a), gram(b)),
                        None => (gram(r), gram(r)),
                    };
                    match (a, b) {
                        (Some(min_n), Some(max_n)) if min_n <= max_n => {
                            Ok(GranularitySpec::Chargram { min_n, max_n })
                        }
                        _ => Err(format!(
                            "unknown granularity {s:?} (chargram:MIN-MAX, 1 <= MIN <= MAX <= 12)"
                        )),
                    }
                } else if let Some(r) = s.strip_prefix("morfessor:") {
                    morfessor_spec(s, r)
                } else {
                    Err(format!("unknown granularity {s:?} ({EXPECTED})"))
                }
            }
        }
    }
}

#[cfg(feature = "morph")]
fn morfessor_spec(s: &str, r: &str) -> Result<GranularitySpec, String> {
    let bad = || format!("unknown granularity {s:?} (morfessor:ALPHA or morfessor:ALPHA:MIN_FREQ)");
    let (a, f) = match r.split_once(':') {
        Some((a, f)) => (a, Some(f)),
        None => (r, None),
    };
    let alpha: f64 = a.parse().map_err(|_| bad())?;
    let alpha_milli = (alpha * 1000.0).round();
    if !(alpha.is_finite() && alpha_milli >= 1.0 && alpha_milli <= u32::MAX as f64) {
        return Err(bad());
    }
    let min_freq = match f {
        Some(f) => f.parse::<u32>().map_err(|_| bad())?.max(1),
        None => MORFESSOR_MIN_FREQ,
    };
    Ok(GranularitySpec::Morfessor {
        alpha_milli: alpha_milli as u32,
        min_freq,
    })
}

#[cfg(not(feature = "morph"))]
fn morfessor_spec(s: &str, _: &str) -> Result<GranularitySpec, String> {
    Err(format!("{s:?}: built without the \"morph\" feature"))
}

/// The segmenters of a granularity, per side: `X` uses `X` on both sides, `X/Y` uses `X` on
/// the source and `Y` on the target. `word` on both sides is the word level (no units); on one
/// side of `X/Y` it means that side is not segmented (the identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnitSpec {
    pub src: GranularitySpec,
    pub tgt: GranularitySpec,
}

impl UnitSpec {
    /// The word level.
    pub const WORD: UnitSpec = UnitSpec {
        src: GranularitySpec::Word,
        tgt: GranularitySpec::Word,
    };

    /// Whether this is the word level (no units on either side).
    pub fn is_word(&self) -> bool {
        self.src == GranularitySpec::Word && self.tgt == GranularitySpec::Word
    }
}

impl fmt::Display for UnitSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.src == self.tgt {
            write!(f, "{}", self.src)
        } else {
            write!(f, "{}/{}", self.src, self.tgt)
        }
    }
}

impl FromStr for UnitSpec {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let side = |x: &str| -> Result<GranularitySpec, String> {
            Ok(match x.parse()? {
                GranularitySpec::Word => GranularitySpec::Identity,
                g => g,
            })
        };
        match s.split_once('/') {
            None => {
                let g: GranularitySpec = s.parse()?;
                Ok(UnitSpec { src: g, tgt: g })
            }
            Some((a, b)) => {
                let (src, tgt) = (side(a)?, side(b)?);
                if src == GranularitySpec::Identity && tgt == GranularitySpec::Identity {
                    return Ok(UnitSpec {
                        src: GranularitySpec::Identity,
                        tgt: GranularitySpec::Identity,
                    });
                }
                Ok(UnitSpec { src, tgt })
            }
        }
    }
}

/// A trained segmenter of one of the built-in kinds (what a model file stores).
#[derive(Clone, Debug)]
pub enum SegmenterModel {
    Identity(Identity),
    Bpe(BpeModel),
    Unigram(UnigramModel),
    Chargram(ChargramModel),
    #[cfg(feature = "morph")]
    Morfessor(MorfessorModel),
}

impl Segmenter for SegmenterModel {
    fn name(&self) -> String {
        match self {
            SegmenterModel::Identity(s) => s.name(),
            SegmenterModel::Bpe(s) => s.name(),
            SegmenterModel::Unigram(s) => s.name(),
            SegmenterModel::Chargram(s) => s.name(),
            #[cfg(feature = "morph")]
            SegmenterModel::Morfessor(s) => s.name(),
        }
    }
    fn segment(&self, word: &[u8], out: &mut Vec<Piece>) {
        match self {
            SegmenterModel::Identity(s) => s.segment(word, out),
            SegmenterModel::Bpe(s) => s.segment(word, out),
            SegmenterModel::Unigram(s) => s.segment(word, out),
            SegmenterModel::Chargram(s) => s.segment(word, out),
            #[cfg(feature = "morph")]
            SegmenterModel::Morfessor(s) => s.segment(word, out),
        }
    }
    fn unit_vocab(&self) -> Vocab {
        match self {
            SegmenterModel::Identity(s) => s.unit_vocab(),
            SegmenterModel::Bpe(s) => s.unit_vocab(),
            SegmenterModel::Unigram(s) => s.unit_vocab(),
            SegmenterModel::Chargram(s) => s.unit_vocab(),
            #[cfg(feature = "morph")]
            SegmenterModel::Morfessor(s) => s.unit_vocab(),
        }
    }
    fn partitions(&self) -> bool {
        !matches!(self, SegmenterModel::Chargram(_))
    }
}

/// Split `word` into characters: valid UTF-8 sequences stay whole, and every byte that is not
/// part of a valid sequence is its own symbol. Calls `f(start, end)` per symbol, in order.
pub fn for_each_char(word: &[u8], mut f: impl FnMut(usize, usize)) {
    let mut pos = 0;
    for chunk in word.utf8_chunks() {
        for c in chunk.valid().chars() {
            let n = c.len_utf8();
            f(pos, pos + n);
            pos += n;
        }
        for _ in chunk.invalid() {
            f(pos, pos + 1);
            pos += 1;
        }
    }
}

/// How a unit is shown to people: a leading marker space becomes `▁`; invalid UTF-8 is replaced.
pub fn display_unit(key: &[u8]) -> String {
    match key.strip_prefix(b" ") {
        Some(rest) => format!("▁{}", String::from_utf8_lossy(rest)),
        None => String::from_utf8_lossy(key).into_owned(),
    }
}

/// The unit used when a word's pieces cannot be represented (see the module docs).
pub(crate) const FALLBACK_UNIT: u32 = UNK;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chars_keep_utf8_whole_and_split_invalid_bytes() {
        let mut v = Vec::new();
        for_each_char("það".as_bytes(), |a, b| v.push((a, b)));
        assert_eq!(v, [(0, 2), (2, 3), (3, 5)]);
        v.clear();
        // 'a', a lone continuation byte, a truncated 3-byte sequence (2 bytes), 'b'
        for_each_char(&[b'a', 0x80, 0xE2, 0x82, b'b'], |a, b| v.push((a, b)));
        assert_eq!(v, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
    }

    #[test]
    fn granularity_spec_parses() {
        assert_eq!("word".parse(), Ok(GranularitySpec::Word));
        assert_eq!("identity".parse(), Ok(GranularitySpec::Identity));
        assert_eq!(
            "bpe:8000".parse(),
            Ok(GranularitySpec::Bpe { merges: 8000 })
        );
        assert_eq!("bpe:8k".parse(), Ok(GranularitySpec::Bpe { merges: 8000 }));
        assert!("bpe".parse::<GranularitySpec>().is_err());
        assert!("bpe:x".parse::<GranularitySpec>().is_err());
        assert_eq!(GranularitySpec::Bpe { merges: 4 }.to_string(), "bpe:4");
    }

    #[test]
    fn unit_spec_parses_per_side() {
        let b = GranularitySpec::Bpe { merges: 8000 };
        let u: UnitSpec = "bpe:8k".parse().unwrap();
        assert_eq!((u.src, u.tgt), (b, b));
        assert_eq!(u.to_string(), "bpe:8000");
        let u: UnitSpec = "word/bpe:8000".parse().unwrap();
        assert_eq!((u.src, u.tgt), (GranularitySpec::Identity, b));
        assert_eq!(u.to_string(), "identity/bpe:8000");
        assert!("word".parse::<UnitSpec>().unwrap().is_word());
        assert!(!"identity".parse::<UnitSpec>().unwrap().is_word());
        assert_eq!(
            "word/identity".parse::<UnitSpec>().unwrap().to_string(),
            "identity"
        );
        assert!("bpe:1/bpe".parse::<UnitSpec>().is_err());
    }

    #[test]
    fn identity_is_word_ids() {
        let mut v = Vocab::new();
        let a = v.intern(b"hestur");
        let id = Identity::new(&v);
        let mut out = Vec::new();
        id.segment(b"hestur", &mut out);
        id.segment(b"unknown", &mut out);
        assert_eq!(
            out,
            [
                Piece {
                    unit: a,
                    start: 0,
                    end: 6
                },
                Piece {
                    unit: UNK,
                    start: 0,
                    end: 7
                }
            ]
        );
        assert_eq!(display_unit(b" ar"), "▁ar");
        assert_eq!(display_unit(b"ar"), "ar");
    }
}
