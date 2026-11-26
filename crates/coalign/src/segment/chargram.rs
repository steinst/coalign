//! Overlapping character n-grams with boundary marks (experimental fallback,
//! Architecture B only).
//!
//! A word becomes its n-grams for `n` in `min_n..=max_n` over the *marked word*: the word with
//! one ASCII space before and one after it (words contain no whitespace, so a mark cannot be
//! mistaken for a character). `abc` with `n = 3..=4` is `␣ab`, `abc`, `bc␣`, `␣abc`, `abc␣`. A
//! word whose marked form is shorter than `min_n` is one piece, the marked word itself.
//!
//! **The pieces overlap.** Their byte spans are inside the word (a mark has no bytes: a piece
//! that starts at the left mark starts at 0, one that ends at the right mark ends at the word's
//! length), they are listed by `(start, end)`, and together they cover the word, but they do not
//! partition it. [`Segmenter::partitions`] is `false`, which is why the CLI and the Python API
//! refuse a projection (Architecture A) on an n-gram granularity, and why the model file checks
//! such a table by the weaker rule above. Architecture B (hybrid evidence)
//! aggregates the unit scores of a word pair's block with a length-invariant rule and needs no
//! partition.
//!
//! **Vocabulary.** Fixed at training: every n-gram of a training word type whose weighted
//! frequency (summed over the words that contain it, once per word) is at least `min_freq`,
//! sorted by bytes. An n-gram that is not in the vocabulary is the UNK unit (with its span).
//! Nothing here is random, so the vocabulary is identical at any thread count.

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use swa_common::corpus::Vocab;

use super::{for_each_char, Piece, Segmenter, FALLBACK_UNIT, MAX_WORD_BYTES};

/// Options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargramOptions {
    pub min_n: usize,
    pub max_n: usize,
    /// N-grams rarer than this (weighted by word frequency) are not units.
    pub min_freq: u64,
}

impl Default for ChargramOptions {
    fn default() -> Self {
        ChargramOptions {
            min_n: 3,
            max_n: 4,
            min_freq: 2,
        }
    }
}

/// What training did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChargramTrainStats {
    pub words: usize,
    /// Units in the vocabulary, without NULL and UNK.
    pub units: usize,
    pub seconds: f64,
}

/// A character n-gram segmenter.
#[derive(Clone, Debug)]
pub struct ChargramModel {
    min_n: usize,
    max_n: usize,
    min_freq: u64,
    units: Vocab,
}

/// The n-grams of a word as `(key, start, end)` with spans inside the word, ordered by
/// `(start, end)`. Calls `f(key_start, key_end, start, end)` where the key is
/// `marked[key_start..key_end]` and `marked` is `" " + word + " "`.
fn for_each_gram(
    word: &[u8],
    min_n: usize,
    max_n: usize,
    mut f: impl FnMut(usize, usize, u16, u16),
) {
    // character boundaries of the marked word: the mark is one character at each end
    let mut b: Vec<usize> = Vec::with_capacity(word.len() + 3);
    b.push(0);
    b.push(1);
    for_each_char(word, |_, e| b.push(e + 1));
    b.push(word.len() + 2);
    let chars = b.len() - 1; // characters of the marked word, marks included
    let span = |i: usize, j: usize| -> (u16, u16) {
        // characters i..j of the marked word; character 0 and `chars - 1` are marks
        let s = if i == 0 { 0 } else { b[i] - 1 };
        let e = if j == chars { word.len() } else { b[j] - 1 };
        (s as u16, e as u16)
    };
    if chars < min_n {
        let (s, e) = span(0, chars);
        f(0, b[chars], s, e);
        return;
    }
    // ordered by (start, end): start position outermost, then length
    let mut grams: Vec<(u16, u16, usize, usize)> = Vec::new();
    for i in 0..chars {
        for n in min_n..=max_n.min(chars - i) {
            let (s, e) = span(i, i + n);
            if s == e {
                continue; // a mark alone (n = 1) covers no bytes
            }
            grams.push((s, e, b[i], b[i + n]));
        }
    }
    grams.sort_by_key(|g| (g.0, g.1, g.2, g.3));
    for (s, e, ks, ke) in grams {
        f(ks, ke, s, e);
    }
}

impl ChargramModel {
    /// Train on a word-frequency list. Words with frequency 0 or longer than `MAX_WORD_BYTES`
    /// are skipped. `min_n` is raised to 1 and `max_n` to `min_n` if smaller.
    pub fn train<'a>(
        words: impl IntoIterator<Item = (&'a [u8], u64)>,
        opts: &ChargramOptions,
    ) -> (ChargramModel, ChargramTrainStats) {
        let t0 = std::time::Instant::now();
        let min_n = opts.min_n.max(1);
        let max_n = opts.max_n.max(min_n);
        let list: Vec<(&[u8], u64)> = words
            .into_iter()
            .filter(|(w, f)| !w.is_empty() && w.len() <= MAX_WORD_BYTES && *f > 0)
            .collect();
        const CHUNK: usize = 4096;
        let counted: FxHashMap<Vec<u8>, u64> = list
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut m: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
                let mut marked = Vec::new();
                for &(w, f) in chunk {
                    marked.clear();
                    marked.push(b' ');
                    marked.extend_from_slice(w);
                    marked.push(b' ');
                    let mut keys: Vec<&[u8]> = Vec::new();
                    for_each_gram(w, min_n, max_n, |a, b, _, _| keys.push(&marked[a..b]));
                    // once per word
                    keys.sort_unstable();
                    keys.dedup();
                    for k in keys {
                        *m.entry(k.to_vec()).or_insert(0) += f;
                    }
                }
                m
            })
            .reduce(FxHashMap::default, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        let mut keys: Vec<(Vec<u8>, u64)> = counted
            .into_iter()
            .filter(|(_, v)| *v >= opts.min_freq)
            .collect();
        keys.sort();
        let (words_v, freq): (Vec<Vec<u8>>, Vec<u64>) = keys.into_iter().unzip();
        let units = Vocab::from_words(words_v, freq).expect("n-gram keys are distinct");
        let stats = ChargramTrainStats {
            words: list.len(),
            units: units.len() - 2,
            seconds: t0.elapsed().as_secs_f64(),
        };
        (
            ChargramModel {
                min_n,
                max_n,
                min_freq: opts.min_freq,
                units,
            },
            stats,
        )
    }

    /// Train on the real words of a vocabulary, with its frequencies.
    pub fn train_vocab(
        vocab: &Vocab,
        opts: &ChargramOptions,
    ) -> (ChargramModel, ChargramTrainStats) {
        Self::train(vocab.ids().map(|id| (vocab.word(id), vocab.freq(id))), opts)
    }

    /// Rebuild from stored parts (the unit vocabulary, sorted by bytes, and the parameters).
    pub fn from_parts(
        min_n: usize,
        max_n: usize,
        min_freq: u64,
        units: Vocab,
    ) -> Result<ChargramModel, String> {
        if min_n == 0 || max_n < min_n || max_n > 12 {
            return Err(format!("invalid n-gram range {min_n}..{max_n}"));
        }
        let ids = units.ids();
        for u in ids.clone() {
            let k = units.word(u);
            if k.is_empty() || (u > ids.start && units.word(u - 1) >= k) {
                return Err("n-gram units are not strictly ascending".into());
            }
        }
        Ok(ChargramModel {
            min_n,
            max_n,
            min_freq,
            units,
        })
    }

    pub fn min_n(&self) -> usize {
        self.min_n
    }
    pub fn max_n(&self) -> usize {
        self.max_n
    }
    pub fn min_freq(&self) -> u64 {
        self.min_freq
    }
    pub fn units(&self) -> &Vocab {
        &self.units
    }
}

impl Segmenter for ChargramModel {
    fn name(&self) -> String {
        if self.min_n == self.max_n {
            format!("chargram:{}", self.min_n)
        } else {
            format!("chargram:{}-{}", self.min_n, self.max_n)
        }
    }

    fn partitions(&self) -> bool {
        false
    }

    fn segment(&self, word: &[u8], out: &mut Vec<Piece>) {
        if word.is_empty() {
            return;
        }
        if word.len() > MAX_WORD_BYTES {
            out.push(Piece {
                unit: FALLBACK_UNIT,
                start: 0,
                end: MAX_WORD_BYTES as u16,
            });
            return;
        }
        let mut marked = Vec::with_capacity(word.len() + 2);
        marked.push(b' ');
        marked.extend_from_slice(word);
        marked.push(b' ');
        for_each_gram(word, self.min_n, self.max_n, |a, b, s, e| {
            out.push(Piece {
                unit: self.units.get(&marked[a..b]),
                start: s,
                end: e,
            });
        });
    }

    fn unit_vocab(&self) -> Vocab {
        self.units.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn grams(m: &ChargramModel, w: &str) -> Vec<(String, u16, u16)> {
        let mut out = Vec::new();
        m.segment(w.as_bytes(), &mut out);
        out.iter()
            .map(|p| {
                (
                    String::from_utf8_lossy(m.units().word(p.unit)).into_owned(),
                    p.start,
                    p.end,
                )
            })
            .collect()
    }

    fn model(min_n: usize, max_n: usize, words: &[&str]) -> ChargramModel {
        let list: Vec<(&[u8], u64)> = words.iter().map(|w| (w.as_bytes(), 1)).collect();
        ChargramModel::train(
            list,
            &ChargramOptions {
                min_n,
                max_n,
                min_freq: 1,
            },
        )
        .0
    }

    #[test]
    fn hand_computed_grams_and_spans() {
        let m = model(3, 4, &["abc"]);
        let g = grams(&m, "abc");
        let expect: Vec<(String, u16, u16)> = [
            (" ab", 0, 2),
            (" abc", 0, 3),
            ("abc", 0, 3),
            ("abc ", 0, 3),
            ("bc ", 1, 3),
        ]
        .iter()
        .map(|&(k, a, b)| (k.to_string(), a, b))
        .collect();
        assert_eq!(g, expect);
        assert!(!m.partitions());
        assert_eq!(m.name(), "chargram:3-4");
    }

    #[test]
    fn short_words_are_one_piece_and_multibyte_characters_stay_whole() {
        let m = model(4, 4, &["a", "það"]);
        assert_eq!(grams(&m, "a"), [(" a ".to_string(), 0, 1)]);
        // marked "␣það␣" has 5 characters: ␣það and það␣
        assert_eq!(
            grams(&m, "það"),
            [(" það".to_string(), 0, 5), ("það ".to_string(), 0, 5)]
        );
    }

    #[test]
    fn unseen_grams_are_unk_with_their_span() {
        let m = model(3, 3, &["abc"]);
        let mut out = Vec::new();
        m.segment(b"abd", &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].unit, m.units().get(b" ab"));
        assert_eq!(out[1].unit, FALLBACK_UNIT);
        assert_eq!((out[1].start, out[1].end), (0, 3));
    }

    #[test]
    fn min_freq_counts_each_word_once() {
        // " ab" occurs in two words, "bb" boundary grams only once each
        let list: Vec<(&[u8], u64)> = vec![(b"abab", 1), (b"abc", 1)];
        let (m, _) = ChargramModel::train(
            list,
            &ChargramOptions {
                min_n: 3,
                max_n: 3,
                min_freq: 2,
            },
        );
        // "aba" and "bab" occur once (abab) and "bab"/"aba" not in abc; " ab" twice
        assert_ne!(m.units().get(b" ab"), FALLBACK_UNIT);
        assert_eq!(m.units().get(b"aba"), FALLBACK_UNIT);
        assert_eq!(m.units().len() - 2, 1);
    }

    #[test]
    fn identical_at_any_thread_count() {
        let words: Vec<String> = (0..500)
            .map(|i| format!("w{}x{}", i % 37, i % 11))
            .collect();
        let run = |t: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
                .install(|| {
                    let list: Vec<(&[u8], u64)> = words.iter().map(|w| (w.as_bytes(), 1)).collect();
                    let (m, _) = ChargramModel::train(list, &ChargramOptions::default());
                    (0..m.units().len() as u32)
                        .map(|u| (m.units().word(u).to_vec(), m.units().freq(u)))
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(run(1), run(8));
    }

    proptest! {
        /// Every piece is a valid span inside the word on character boundaries, pieces are
        /// ordered by (start, end), and together they cover the word.
        #[test]
        fn pieces_cover_the_word_in_order(
            train in prop::collection::vec("[abcþðé]{1,8}", 1..20),
            probe in prop::collection::vec("[abcþðéxz]{1,10}", 1..10),
            min_n in 1usize..4,
            extra in 0usize..3,
        ) {
            let list: Vec<(&[u8], u64)> = train.iter().map(|w| (w.as_bytes(), 1)).collect();
            let (m, _) = ChargramModel::train(
                list,
                &ChargramOptions { min_n, max_n: min_n + extra, min_freq: 1 },
            );
            for w in &probe {
                let mut out = Vec::new();
                m.segment(w.as_bytes(), &mut out);
                prop_assert!(!out.is_empty());
                let mut covered = vec![false; w.len()];
                let mut prev = (0u16, 0u16);
                for p in &out {
                    prop_assert!(p.start < p.end && p.end as usize <= w.len());
                    prop_assert!(w.is_char_boundary(p.start as usize));
                    prop_assert!(w.is_char_boundary(p.end as usize));
                    prop_assert!((p.start, p.end) >= prev);
                    prev = (p.start, p.end);
                    for c in &mut covered[p.start as usize..p.end as usize] {
                        *c = true;
                    }
                }
                prop_assert!(covered.iter().all(|&c| c));
            }
        }
    }
}
