//! Stem evidence (experiment E15): word types grouped into stem classes, and the
//! feedback round's link score counted over stem classes instead of word types, as an evidence
//! source beside the whole words at the same word positions (nothing is projected back).
//!
//! - **Stem rule** ([`StemRule`]): `first:N` keeps the first `N` characters of the lower-cased
//!   word (eflomal's prefix stemming), `last:N` the last `N`, and `bpe` the first unit of the
//!   word's BPE segmentation in a model granularity (units in the same slot, so the two
//!   can be compared). Language-independent and unsupervised.
//! - **Stem safety without gold** ([`StemSide::split_unsafe`]): a class with several forms is
//!   kept only if its forms link to the same partners. From links over a corpus (the links after
//!   round 1), every form's distribution over the partner side's *stem classes* (so that
//!   inflected partners count as one partner) is taken; forms with at least
//!   [`SAFE_MIN_LINKS`] links are testable. When at least two forms are testable, their
//!   Jensen–Shannon divergence with uniform weights, normalised by `log₂` of their number (so it
//!   lies in `[0, 1]`), must be at most `τ`; otherwise every form of the class becomes its own
//!   class. Classes with fewer than two testable forms are kept (nothing speaks against them).
//! - **Stem text** ([`StemText`]) and **source** ([`StemSource`]): a corpus mapped to class ids,
//!   over which [`crate::feedback::FeedbackCounts`] counts links and co-occurrences exactly as it
//!   does for words; the source maps a sentence pair's word ids to class ids and asks that
//!   lexicon.
//!
//! Class ids are assigned sequentially in word-id order and the divergences are computed in a
//! fixed order, so everything here is the same at any thread count. Each side is mapped on its
//! own, so swapping the sides swaps the maps.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use swa_common::corpus::{Vocab, FIRST_WORD, UNK};

use crate::matrix::{FillScratch, ScoreSource};
use crate::units::SegmentationTable;

/// Testable forms of the stem-safety test have at least this many links.
pub const SAFE_MIN_LINKS: u64 = 5;

/// How a word type is mapped to its stem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemRule {
    /// The first `N` characters of the lower-cased word.
    First(usize),
    /// The last `N` characters of the lower-cased word.
    Last(usize),
    /// The first unit of the word's segmentation in the model's subword granularity.
    Bpe,
}

impl fmt::Display for StemRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StemRule::First(n) => write!(f, "first:{n}"),
            StemRule::Last(n) => write!(f, "last:{n}"),
            StemRule::Bpe => f.write_str("bpe"),
        }
    }
}

impl FromStr for StemRule {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        if s == "bpe" {
            return Ok(StemRule::Bpe);
        }
        let (k, v) = s
            .split_once(':')
            .ok_or_else(|| format!("stem rule {s:?}: expected first:N, last:N or bpe"))?;
        let n: usize = v
            .parse()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| format!("stem rule {s:?}: N must be a whole number >= 1"))?;
        match k {
            "first" => Ok(StemRule::First(n)),
            "last" => Ok(StemRule::Last(n)),
            _ => Err(format!("stem rule {s:?}: expected first:N, last:N or bpe")),
        }
    }
}

/// The stem key of a word under a character rule: lower-cased, then cut to `N` characters
/// (words of at most `N` characters are their own stem). Invalid UTF-8 is replaced.
pub fn stem_key(word: &[u8], rule: StemRule) -> Vec<u8> {
    let s = String::from_utf8_lossy(word).to_lowercase();
    let c: Vec<char> = s.chars().collect();
    let kept: &[char] = match rule {
        StemRule::First(n) => &c[..n.min(c.len())],
        StemRule::Last(n) => &c[c.len().saturating_sub(n)..],
        StemRule::Bpe => &c[..],
    };
    kept.iter().collect::<String>().into_bytes()
}

/// What [`StemSide::split_unsafe`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SafetyStats {
    /// Classes with at least two forms before the test.
    pub multi: usize,
    /// Of those, classes with at least two testable forms.
    pub tested: usize,
    /// Of the tested classes, those split into their forms.
    pub split: usize,
}

impl SafetyStats {
    /// The share of multi-form classes kept merged.
    pub fn merged_share(&self) -> f64 {
        if self.multi == 0 {
            1.0
        } else {
            (self.multi - self.split) as f64 / self.multi as f64
        }
    }
}

/// One side's map from word ids to stem-class ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StemSide {
    /// The class of every word id (the reserved ids NULL and UNK are classes of their own).
    pub class: Vec<u32>,
    pub n_classes: usize,
}

impl StemSide {
    /// Classes from one key per word id (ids `0..keys.len()`): ids in order of first
    /// appearance. The reserved ids get keys no word can have.
    pub fn from_keys(keys: impl IntoIterator<Item = Vec<u8>>) -> StemSide {
        let mut index: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut class = Vec::new();
        for (w, key) in keys.into_iter().enumerate() {
            let key = if (w as u32) < FIRST_WORD {
                vec![0xff, w as u8]
            } else {
                key
            };
            let next = index.len() as u32;
            class.push(*index.entry(key).or_insert(next));
        }
        StemSide {
            n_classes: index.len(),
            class,
        }
    }

    /// The map of `vocab` under a character rule, or (for [`StemRule::Bpe`]) under the first
    /// unit of each word's pieces in `table`.
    pub fn new(
        vocab: &Vocab,
        rule: StemRule,
        table: Option<&SegmentationTable>,
    ) -> Result<StemSide, String> {
        let n = vocab.len();
        match rule {
            StemRule::Bpe => {
                let t = table.ok_or("stem rule bpe needs a model with a subword granularity")?;
                if t.n_words() != n {
                    return Err("the granularity's table does not cover the vocabulary".into());
                }
                Ok(StemSide::from_keys((0..n as u32).map(|w| {
                    match t.pieces(w).first() {
                        // a unit key cannot collide with a word key: words are not prefixed
                        Some(p) => [&[0xfe][..], &p.unit.to_le_bytes()].concat(),
                        None => vocab.word(w).to_vec(),
                    }
                })))
            }
            _ => Ok(StemSide::from_keys(
                (0..n as u32).map(|w| stem_key(vocab.word(w), rule)),
            )),
        }
    }

    /// The class of word `w` (unknown ids: UNK's class).
    pub fn of(&self, w: u32) -> u32 {
        self.class
            .get(w as usize)
            .copied()
            .unwrap_or(self.class[UNK as usize])
    }

    /// The stem-safety test (module docs): `partners` holds `(word, partner class, links)`
    /// sorted by word then partner (as [`link_partners`] returns it). Classes whose testable
    /// forms diverge by more than `tau` are split into their forms (new class ids appended in
    /// word-id order).
    pub fn split_unsafe(&mut self, partners: &[(u32, u32, u64)], tau: f64) -> SafetyStats {
        let n = self.class.len();
        // partner lists per word (CSR)
        let mut off = vec![0usize; n + 1];
        for &(w, _, _) in partners {
            off[w as usize + 1] += 1;
        }
        for k in 0..n {
            off[k + 1] += off[k];
        }
        let total = |w: usize| -> u64 { partners[off[w]..off[w + 1]].iter().map(|x| x.2).sum() };
        // members per class, in word-id order
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); self.n_classes];
        for (w, &c) in self.class.iter().enumerate() {
            members[c as usize].push(w as u32);
        }
        let mut st = SafetyStats::default();
        let mut split_class = vec![false; self.n_classes];
        let mut mix: Vec<(u32, f64)> = Vec::new();
        for (c, ws) in members.iter().enumerate() {
            if ws.len() < 2 {
                continue;
            }
            st.multi += 1;
            let testable: Vec<usize> = ws
                .iter()
                .map(|&w| w as usize)
                .filter(|&w| total(w) >= SAFE_MIN_LINKS)
                .collect();
            if testable.len() < 2 {
                continue;
            }
            st.tested += 1;
            let k = testable.len() as f64;
            let mut mean_h = 0.0;
            mix.clear();
            for &w in &testable {
                let t = total(w) as f64;
                let mut h = 0.0;
                for &(_, p, x) in &partners[off[w]..off[w + 1]] {
                    let q = x as f64 / t;
                    h -= q * q.log2();
                    mix.push((p, q / k));
                }
                mean_h += h / k;
            }
            mix.sort_by_key(|a| a.0);
            let mut h_mix = 0.0;
            let mut i = 0;
            while i < mix.len() {
                let mut q = 0.0;
                let p = mix[i].0;
                while i < mix.len() && mix[i].0 == p {
                    q += mix[i].1;
                    i += 1;
                }
                if q > 0.0 {
                    h_mix -= q * q.log2();
                }
            }
            let js = ((h_mix - mean_h) / k.log2()).max(0.0);
            if js > tau {
                st.split += 1;
                split_class[c] = true;
            }
        }
        let mut next = self.n_classes as u32;
        let mut first_seen = vec![false; self.n_classes];
        for c in self.class.iter_mut() {
            let k = *c as usize;
            if split_class[k] {
                // the first form keeps the id, the others get new ones
                if first_seen[k] {
                    *c = next;
                    next += 1;
                } else {
                    first_seen[k] = true;
                }
            }
        }
        self.n_classes = next as usize;
        st
    }
}

/// For links over `n` sentence pairs (`links(p)` positions into `pair(p)`), each source word's
/// link counts per target stem class and each target word's per source stem class, sorted by
/// word then partner (the input of [`StemSide::split_unsafe`]). Sequential, so the same at any
/// thread count.
#[allow(clippy::type_complexity)]
pub fn link_partners<'a>(
    n: usize,
    pair: impl Fn(usize) -> (&'a [u32], &'a [u32]),
    mut links: impl FnMut(usize) -> Vec<(u32, u32)>,
    src: &StemSide,
    tgt: &StemSide,
) -> (Vec<(u32, u32, u64)>, Vec<(u32, u32, u64)>) {
    let (mut ks, mut kt): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
    for p in 0..n {
        let (s, t) = pair(p);
        for (i, j) in links(p) {
            let (e, f) = (s[i as usize], t[j as usize]);
            ks.push(((e as u64) << 32) | tgt.of(f) as u64);
            kt.push(((f as u64) << 32) | src.of(e) as u64);
        }
    }
    let sum = |mut k: Vec<u64>| {
        k.sort_unstable();
        let mut out: Vec<(u32, u32, u64)> = Vec::new();
        for x in k {
            let (w, c) = ((x >> 32) as u32, x as u32);
            match out.last_mut() {
                Some((a, b, n)) if *a == w && *b == c => *n += 1,
                _ => out.push((w, c, 1)),
            }
        }
        out
    };
    (sum(ks), sum(kt))
}

/// Sentences mapped to stem-class ids (flat tokens and offsets).
#[derive(Clone, Debug, Default)]
pub struct StemText {
    off: Vec<usize>,
    tok: Vec<u32>,
}

impl StemText {
    /// Map sentences `0..n` with `side`.
    pub fn new<'a>(n: usize, sentence: impl Fn(usize) -> &'a [u32], side: &StemSide) -> Self {
        let mut t = StemText {
            off: vec![0],
            tok: Vec::new(),
        };
        for p in 0..n {
            t.tok.extend(sentence(p).iter().map(|&w| side.of(w)));
            t.off.push(t.tok.len());
        }
        t
    }

    pub fn sentence(&self, p: usize) -> &[u32] {
        &self.tok[self.off[p]..self.off[p + 1]]
    }
}

thread_local! {
    static MAPPED: std::cell::RefCell<(Vec<u32>, Vec<u32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// A [`ScoreSource`] over word ids that asks `inner` (a source over stem-class ids) with the
/// sentence pair mapped to classes: the word positions are kept.
pub struct StemSource<'a> {
    pub inner: &'a dyn ScoreSource,
    pub src: &'a StemSide,
    pub tgt: &'a StemSide,
}

impl ScoreSource for StemSource<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], scratch: &mut FillScratch) {
        MAPPED.with(|c| {
            let (s, t) = &mut *c.borrow_mut();
            s.clear();
            s.extend(src.iter().map(|&w| self.src.of(w)));
            t.clear();
            t.extend(tgt.iter().map(|&w| self.tgt.of(w)));
            self.inner.fill(s, t, out, scratch);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(words: &[&str]) -> Vocab {
        let mut v = Vocab::new();
        for w in words {
            v.intern(w.as_bytes());
        }
        v
    }

    #[test]
    fn rules_parse_and_cut_characters() {
        for r in ["first:4", "last:3", "bpe"] {
            assert_eq!(r.parse::<StemRule>().unwrap().to_string(), r);
        }
        assert!("first:0".parse::<StemRule>().is_err());
        assert!("middle:3".parse::<StemRule>().is_err());
        assert!("first".parse::<StemRule>().is_err());
        assert_eq!(
            stem_key("Hestarnir".as_bytes(), StemRule::First(4)),
            b"hest"
        );
        // characters, not bytes
        assert_eq!(
            stem_key("Þjóðanna".as_bytes(), StemRule::First(4)),
            "þjóð".as_bytes()
        );
        assert_eq!(
            stem_key("þjóðanna".as_bytes(), StemRule::Last(4)),
            "anna".as_bytes()
        );
        assert_eq!(stem_key(b"le", StemRule::First(4)), b"le");
    }

    #[test]
    fn classes_in_order_of_first_appearance() {
        let v = vocab(&["house", "houses", "Housing", "cat", "hous"]);
        let s = StemSide::new(&v, StemRule::First(4), None).unwrap();
        // NULL, UNK, then hous ×4 (house, houses, Housing, hous) and cat
        assert_eq!(s.class, vec![0, 1, 2, 2, 2, 3, 2]);
        assert_eq!(s.n_classes, 4);
        assert_eq!(s.of(99), s.of(UNK));
        // last:2 gives se, es, ng, at, us (all different); last:1 gives e, s, g, t, s, so
        // houses and hous share a class
        let l = StemSide::new(&v, StemRule::Last(2), None).unwrap();
        assert_eq!(l.n_classes, 7);
        let l = StemSide::new(&v, StemRule::Last(1), None).unwrap();
        assert_eq!(l.of(3), l.of(6));
        assert_ne!(l.of(2), l.of(3));
    }

    #[test]
    fn safety_splits_divergent_classes_only() {
        // class A (words 2, 3) link to the same partner class; class B (4, 5) to different
        // ones; class C (6, 7) has one testable form.
        let mut s = StemSide {
            class: vec![0, 1, 2, 2, 3, 3, 4, 4],
            n_classes: 5,
        };
        let partners = vec![
            (2, 10, 6),
            (3, 10, 9),
            (4, 10, 6),
            (5, 11, 6),
            (6, 10, 6),
            (7, 11, 1),
        ];
        let mut a = s.clone();
        let st = a.split_unsafe(&partners, 0.5);
        assert_eq!(
            st,
            SafetyStats {
                multi: 3,
                tested: 2,
                split: 1
            }
        );
        assert_eq!(a.class, vec![0, 1, 2, 2, 3, 5, 4, 4]);
        assert_eq!(a.n_classes, 6);
        assert!((st.merged_share() - 2.0 / 3.0).abs() < 1e-12);
        // τ = 1 keeps everything (the normalised divergence is at most 1)
        let st = s.split_unsafe(&partners, 1.0);
        assert_eq!(st.split, 0);
        assert_eq!(s.class, vec![0, 1, 2, 2, 3, 3, 4, 4]);
    }

    #[test]
    fn divergence_of_identical_and_disjoint_forms() {
        // two forms, identical distributions → 0; disjoint → 1 (normalised)
        let mut s = StemSide {
            class: vec![0, 1, 2, 2],
            n_classes: 3,
        };
        let same = vec![(2, 7, 5), (2, 8, 5), (3, 7, 10), (3, 8, 10)];
        assert_eq!(s.clone().split_unsafe(&same, 0.0).split, 0);
        let disjoint = vec![(2, 7, 5), (3, 8, 5)];
        assert_eq!(s.clone().split_unsafe(&disjoint, 0.999).split, 1);
        assert_eq!(s.split_unsafe(&disjoint, 1.0).split, 0);
    }

    #[test]
    fn link_partners_count_stem_classes() {
        let src = StemSide {
            class: vec![0, 1, 2, 2],
            n_classes: 3,
        };
        let tgt = StemSide {
            class: vec![0, 1, 2, 3, 2],
            n_classes: 4,
        };
        let s = [vec![2u32, 3], vec![3]];
        let t = [vec![2u32, 4], vec![3]];
        let (ps, pt) = link_partners(
            2,
            |p| (&s[p][..], &t[p][..]),
            |p| {
                if p == 0 {
                    vec![(0, 0), (1, 1)]
                } else {
                    vec![(0, 0)]
                }
            },
            &src,
            &tgt,
        );
        assert_eq!(ps, vec![(2, 2, 1), (3, 2, 1), (3, 3, 1)]);
        assert_eq!(pt, vec![(2, 2, 1), (3, 2, 1), (4, 2, 1)]);
    }

    /// The stem source asks the inner source with class ids, at the word positions.
    #[test]
    fn stem_source_maps_ids() {
        struct Rec;
        impl ScoreSource for Rec {
            fn fill(&self, s: &[u32], t: &[u32], out: &mut [f32], _: &mut FillScratch) {
                for (i, &a) in s.iter().enumerate() {
                    for (j, &b) in t.iter().enumerate() {
                        out[i * t.len() + j] = (a * 10 + b) as f32;
                    }
                }
            }
        }
        let src = StemSide {
            class: vec![0, 1, 2, 2],
            n_classes: 3,
        };
        let tgt = StemSide {
            class: vec![0, 1, 3, 3],
            n_classes: 4,
        };
        let ss = StemSource {
            inner: &Rec,
            src: &src,
            tgt: &tgt,
        };
        let mut out = vec![0.0; 4];
        ss.fill(&[2, 3], &[3, 2], &mut out, &mut FillScratch::default());
        assert_eq!(out, vec![23.0, 23.0, 23.0, 23.0]);
        let st = StemText::new(
            2,
            |p| if p == 0 { &[2u32, 3][..] } else { &[3u32][..] },
            &src,
        );
        assert_eq!(st.sentence(0), &[2, 2]);
        assert_eq!(st.sentence(1), &[2]);
    }
}
