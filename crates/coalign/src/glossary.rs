//! A bilingual glossary as an optional resource.
//!
//! **Loading** ([`parse_glossary`], [`load_glossary`]). The English–Icelandic glossary
//! `IS-EN_glossary.tsv` (CLARIN-IS 20.500.12537/144, CC BY 4.0) has 13 tab-separated columns;
//! the loader reads columns 1, 2, 5, 12 and 13: Icelandic, English, unit type (`1to1`, `1ton`,
//! `nto1`, `nton`: number of Icelandic words, then English words) and the two directional
//! scores (IS→EN, EN→IS; each sums to 1 over the translations of one source item).
//!
//! **Keys and readings** ([`GlossaryLexicon`]). Every token of an entry side, lower-cased, is a
//! *key* of that side. A vocabulary word has *readings*: its lower-cased surface form when that
//! is a key (weight 1), and its lemmas ([`MorphologyProvider`]) that are keys. Entries are
//! lemmas, so lemma readings are how inflected forms match ([`Matching`]):
//! - `surface`: surface readings only;
//! - `lemma`: lemma readings only, weight 1 (a word without an analysis is its own lemma);
//! - `both`: surface readings with weight 1, other lemma readings with weight `ρ`.
//!
//! **Single-word entries** (one token on both sides) go into a CSR map `source key → [(target
//! key, g)]`, with `g = 1` (uniform) or the mean of the two directional scores ([`Weight`]).
//! The glossary matrix of a sentence pair ([`GlossaryLexicon::fill`], "glossary-only")
//! is `G(i, j) = max over matching reading pairs of min(r_i, r_j) · g`, divided by the number of
//! glossary links competing with the cell: `max(n_i, n_j)`, the non-zero cells in its row and
//! in its column. (the number of competing targets alone would do; taking both sides keeps the
//! matrix of the swapped pair the transpose.)
//!
//! **Multiword entries** (several tokens on a side) are never split into word translations.
//! They are stored as key sequences and found in a sentence by a trie over keys run from every
//! start position at once ([`GlossaryLexicon::blocks`]): the set of active trie states advances
//! by each reading of the next token, which is Aho–Corasick's goto function without failure
//! links. Failure links need one symbol per position; here a token has several readings
//! (ambiguous lemmas), and keeping every start active is exact for that case. Entries have at
//! most a few tokens, so the active set stays small. A source match and a target match of the
//! same entry form a *block* `(i₀..i₁) × (j₀..j₁)`, with weight `min r · g`.
//! Blocks either add their weight to the block's cells of `G` (a bonus, [`GlossaryOptions::
//! blocks`]) or become one candidate each in the greedy solver ([`crate::solve::greedy::
//! BlockGreedy`]).
//!
//! **Determinism.** Everything is built in a fixed order (keys in file order, readings in
//! vocabulary order), and a sentence's matrix depends only on that sentence.

use std::cell::RefCell;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use rustc_hash::FxHashMap;
use swa_common::corpus::{Vocab, FIRST_WORD, UNK};

use crate::aggregate::{EvidenceSource, PairEvidence, SourceScratch};
use crate::matrix::{FillScratch, ScoreSource};
use crate::morph::{lowercase, MorphologyProvider};
use crate::solve::greedy::{Block, BlockFinder};

// ---------------------------------------------------------------------------------------------
// Entries

/// Column 5: how many words each side has (Icelandic first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnitType {
    OneToOne,
    OneToN,
    NToOne,
    NToN,
}

impl FromStr for UnitType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "1to1" => Ok(UnitType::OneToOne),
            "1ton" => Ok(UnitType::OneToN),
            "nto1" => Ok(UnitType::NToOne),
            "nton" => Ok(UnitType::NToN),
            _ => Err(format!("unknown unit type {s:?}")),
        }
    }
}

/// One glossary row.
#[derive(Clone, Debug, PartialEq)]
pub struct GlossaryEntry {
    pub icelandic: String,
    pub english: String,
    pub unit: UnitType,
    /// Column 12: IS→EN score.
    pub is_en: f32,
    /// Column 13: EN→IS score.
    pub en_is: f32,
}

/// What loading found.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadStats {
    pub lines: u64,
    pub entries: u64,
    /// Rows with fewer than 13 columns, an unknown unit type, an empty side or a score that is
    /// not a number in `[0, 1]`.
    pub skipped: u64,
    /// Entries per unit type: 1to1, 1ton, nto1, nton.
    pub by_unit: [u64; 4],
    /// Entries whose unit type disagrees with the token counts of their sides (the token
    /// counts decide).
    pub unit_mismatch: u64,
    pub bytes: u64,
    pub seconds: f64,
}

/// Parse the glossary's TSV text.
pub fn parse_glossary(text: &[u8]) -> (Vec<GlossaryEntry>, LoadStats) {
    let mut st = LoadStats {
        bytes: text.len() as u64,
        ..LoadStats::default()
    };
    let mut out = Vec::new();
    for line in text.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        st.lines += 1;
        let Ok(line) = std::str::from_utf8(line) else {
            st.skipped += 1;
            continue;
        };
        let f: Vec<&str> = line.split('\t').collect();
        let score = |k: usize| {
            f.get(k)
                .and_then(|x| x.trim().parse::<f32>().ok())
                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
        };
        let parsed =
            (f.len() >= 13).then(|| (f[4].trim().parse::<UnitType>().ok(), score(11), score(12)));
        let (is, en) = match f.as_slice() {
            [a, b, ..] => (a.trim(), b.trim()),
            _ => ("", ""),
        };
        match parsed {
            Some((Some(unit), Some(is_en), Some(en_is))) if !is.is_empty() && !en.is_empty() => {
                let (ni, ne) = (is.split_whitespace().count(), en.split_whitespace().count());
                let expect = match unit {
                    UnitType::OneToOne => ni == 1 && ne == 1,
                    UnitType::OneToN => ni == 1 && ne > 1,
                    UnitType::NToOne => ni > 1 && ne == 1,
                    UnitType::NToN => ni > 1 && ne > 1,
                };
                st.unit_mismatch += (!expect) as u64;
                st.by_unit[unit as usize] += 1;
                st.entries += 1;
                out.push(GlossaryEntry {
                    icelandic: is.to_string(),
                    english: en.to_string(),
                    unit,
                    is_en,
                    en_is,
                });
            }
            _ => st.skipped += 1,
        }
    }
    (out, st)
}

/// Read and parse a glossary file.
pub fn load_glossary(path: &Path) -> Result<(Vec<GlossaryEntry>, LoadStats), String> {
    let t0 = Instant::now();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (e, mut st) = parse_glossary(&bytes);
    st.seconds = t0.elapsed().as_secs_f64();
    Ok((e, st))
}

// ---------------------------------------------------------------------------------------------
// Options

/// Which language the corpus's source side is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceLanguage {
    #[default]
    English,
    Icelandic,
}

impl FromStr for SourceLanguage {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "en" | "english" => Ok(SourceLanguage::English),
            "is" | "icelandic" => Ok(SourceLanguage::Icelandic),
            _ => Err(format!("unknown glossary source language {s:?} (en or is)")),
        }
    }
}

/// How a token matches an entry (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Matching {
    Surface,
    Lemma,
    #[default]
    Both,
}

impl FromStr for Matching {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "surface" => Ok(Matching::Surface),
            "lemma" => Ok(Matching::Lemma),
            "both" => Ok(Matching::Both),
            _ => Err(format!(
                "unknown glossary matching {s:?} (surface, lemma or both)"
            )),
        }
    }
}

impl std::fmt::Display for Matching {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Matching::Surface => "surface",
            Matching::Lemma => "lemma",
            Matching::Both => "both",
        })
    }
}

/// The weight `g` of an entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weight {
    /// 1 for every entry.
    #[default]
    Uniform,
    /// The mean of the two directional scores (columns 12 and 13).
    Score,
}

impl FromStr for Weight {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "uniform" => Ok(Weight::Uniform),
            "score" => Ok(Weight::Score),
            _ => Err(format!("unknown glossary weight {s:?} (uniform or score)")),
        }
    }
}

/// How the glossary is matched and weighted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlossaryOptions {
    pub source: SourceLanguage,
    pub matching: Matching,
    /// Weight of a lemma reading under [`Matching::Both`].
    pub rho: f32,
    pub weight: Weight,
    /// Add multiword blocks to the glossary matrix (the block bonus of E-G3).
    pub blocks: bool,
}

impl Default for GlossaryOptions {
    fn default() -> Self {
        GlossaryOptions {
            source: SourceLanguage::English,
            matching: Matching::Both,
            rho: 0.5,
            weight: Weight::Uniform,
            blocks: false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Keys

/// The keys of both sides (lower-cased entry tokens), built before the morphology providers so
/// that an English rule set can be restricted to them.
#[derive(Clone, Debug)]
pub struct GlossaryKeys {
    pub source: SourceLanguage,
    pub src: Vocab,
    pub tgt: Vocab,
}

impl GlossaryKeys {
    pub fn new(entries: &[GlossaryEntry], source: SourceLanguage) -> GlossaryKeys {
        let (mut src, mut tgt) = (Vocab::new(), Vocab::new());
        for e in entries {
            let (s, t) = sides(e, source);
            for w in s.split_whitespace() {
                src.intern(&lowercase(w.as_bytes()));
            }
            for w in t.split_whitespace() {
                tgt.intern(&lowercase(w.as_bytes()));
            }
        }
        GlossaryKeys { source, src, tgt }
    }
}

fn sides(e: &GlossaryEntry, source: SourceLanguage) -> (&str, &str) {
    match source {
        SourceLanguage::English => (&e.english, &e.icelandic),
        SourceLanguage::Icelandic => (&e.icelandic, &e.english),
    }
}

/// `g(source → target)` and `g(target → source)` of an entry.
fn scores(e: &GlossaryEntry, source: SourceLanguage) -> (f32, f32) {
    match source {
        SourceLanguage::English => (e.en_is, e.is_en),
        SourceLanguage::Icelandic => (e.is_en, e.en_is),
    }
}

// ---------------------------------------------------------------------------------------------
// The lexicon

/// A trie over key sequences; node 0 is the root.
#[derive(Clone, Debug, Default)]
struct Trie {
    /// Children of each node, sorted by key: `(key, node)`.
    children: Vec<Vec<(u32, u32)>>,
    /// The sequence id ending at each node (`u32::MAX`: none).
    ends: Vec<u32>,
}

impl Trie {
    fn new() -> Trie {
        Trie {
            children: vec![Vec::new()],
            ends: vec![u32::MAX],
        }
    }
    fn insert(&mut self, seq: &[u32], id: u32) {
        let mut node = 0usize;
        for &k in seq {
            node = match self.children[node].binary_search_by_key(&k, |x| x.0) {
                Ok(p) => self.children[node][p].1 as usize,
                Err(p) => {
                    let new = self.children.len() as u32;
                    self.children[node].insert(p, (k, new));
                    self.children.push(Vec::new());
                    self.ends.push(u32::MAX);
                    new as usize
                }
            };
        }
        self.ends[node] = id;
    }
    fn child(&self, node: u32, k: u32) -> Option<u32> {
        let c = &self.children[node as usize];
        c.binary_search_by_key(&k, |x| x.0).ok().map(|p| c[p].1)
    }
    fn memory_bytes(&self) -> usize {
        self.children
            .iter()
            .map(|c| 24 + c.len() * 8)
            .sum::<usize>()
            + self.ends.len() * 4
    }
}

/// One side of the lexicon: readings per vocabulary word, and the phrase trie.
#[derive(Clone, Debug, Default)]
struct Side {
    /// CSR over word ids: `(key, reading weight)`.
    off: Vec<u32>,
    readings: Vec<(u32, f32)>,
    trie: Trie,
}

impl Side {
    fn readings(&self, w: u32) -> &[(u32, f32)] {
        let w = w as usize;
        if w + 1 >= self.off.len() {
            return &[];
        }
        &self.readings[self.off[w] as usize..self.off[w + 1] as usize]
    }
}

/// A multiword entry: its source and target sequence ids and weight `g`.
#[derive(Clone, Copy, Debug)]
struct Phrase {
    src: u32,
    tgt: u32,
    g: f32,
}

/// What building the lexicon found (for the cost report).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildStats {
    pub single_entries: u64,
    pub phrase_entries: u64,
    /// Vocabulary words with at least one reading, per side.
    pub src_words: u64,
    pub tgt_words: u64,
    /// Of those, words whose only readings are lemma readings (inflected forms reached through
    /// morphology).
    pub src_lemma_only: u64,
    pub tgt_lemma_only: u64,
    pub memory_bytes: u64,
    pub seconds: f64,
}

/// The glossary integerised against two word vocabularies (`GlossaryLexicon`).
#[derive(Clone, Debug)]
pub struct GlossaryLexicon {
    opts: GlossaryOptions,
    src: Side,
    tgt: Side,
    /// Single-word entries, CSR over source keys: `(target key, g)` sorted by key.
    single_off: Vec<u32>,
    single: Vec<(u32, f32)>,
    phrases: Vec<Phrase>,
    /// Phrases by source sequence id (CSR).
    by_src_off: Vec<u32>,
    by_src: Vec<u32>,
}

/// The readings of every word of `vocab` against `keys`.
fn build_readings(
    vocab: &Vocab,
    keys: &Vocab,
    morph: Option<&dyn MorphologyProvider>,
    matching: Matching,
    rho: f32,
) -> (Vec<u32>, Vec<(u32, f32)>, u64, u64) {
    let mut off = Vec::with_capacity(vocab.len() + 1);
    let mut out: Vec<(u32, f32)> = Vec::new();
    let (mut words, mut lemma_only) = (0u64, 0u64);
    off.extend(std::iter::repeat_n(0u32, FIRST_WORD as usize + 1));
    let mut tmp: Vec<(u32, f32)> = Vec::new();
    for w in vocab.ids() {
        let word = vocab.word(w);
        let low = lowercase(word);
        let surface = keys.get(&low);
        tmp.clear();
        let mut lemma_keys: Vec<u32> = Vec::new();
        let analyses = morph.map_or(&[][..], |m| m.analyses(word));
        if analyses.is_empty() {
            lemma_keys.push(surface);
        } else {
            let m = morph.expect("analyses come from a provider");
            lemma_keys.extend(analyses.iter().map(|&l| keys.get(m.lemmas().word(l))));
        }
        lemma_keys.retain(|&k| k != UNK);
        match matching {
            Matching::Surface => {
                if surface != UNK {
                    tmp.push((surface, 1.0));
                }
            }
            Matching::Lemma => tmp.extend(lemma_keys.iter().map(|&k| (k, 1.0))),
            Matching::Both => {
                if surface != UNK {
                    tmp.push((surface, 1.0));
                }
                tmp.extend(
                    lemma_keys
                        .iter()
                        .filter(|&&k| k != surface)
                        .map(|&k| (k, rho)),
                );
            }
        }
        tmp.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        tmp.dedup_by_key(|x| x.0);
        if !tmp.is_empty() {
            words += 1;
            lemma_only += (surface == UNK || tmp.iter().all(|x| x.0 != surface)) as u64;
        }
        out.extend_from_slice(&tmp);
        off.push(out.len() as u32);
    }
    (off, out, words, lemma_only)
}

impl GlossaryLexicon {
    /// Integerise `entries` against the corpus vocabularies. `src_morph` / `tgt_morph` give the
    /// lemma readings of each side (none: a word's lemma is its lower-cased form).
    pub fn new(
        entries: &[GlossaryEntry],
        keys: &GlossaryKeys,
        opts: GlossaryOptions,
        (src_vocab, tgt_vocab): (&Vocab, &Vocab),
        (src_morph, tgt_morph): (
            Option<&dyn MorphologyProvider>,
            Option<&dyn MorphologyProvider>,
        ),
    ) -> (GlossaryLexicon, BuildStats) {
        let t0 = Instant::now();
        assert_eq!(
            keys.source, opts.source,
            "keys built for another source side"
        );
        let mut st = BuildStats::default();
        let (so, sr, sw, sl) =
            build_readings(src_vocab, &keys.src, src_morph, opts.matching, opts.rho);
        let (to, tr, tw, tl) =
            build_readings(tgt_vocab, &keys.tgt, tgt_morph, opts.matching, opts.rho);
        (
            st.src_words,
            st.src_lemma_only,
            st.tgt_words,
            st.tgt_lemma_only,
        ) = (sw, sl, tw, tl);
        let mut src = Side {
            off: so,
            readings: sr,
            trie: Trie::new(),
        };
        let mut tgt = Side {
            off: to,
            readings: tr,
            trie: Trie::new(),
        };
        let mut singles: FxHashMap<(u32, u32), f32> = FxHashMap::default();
        let mut seq_ids: [FxHashMap<Vec<u32>, u32>; 2] = Default::default();
        let mut phrases: FxHashMap<(u32, u32), f32> = FxHashMap::default();
        for e in entries {
            let (s, t) = sides(e, opts.source);
            let g = match opts.weight {
                Weight::Uniform => 1.0,
                Weight::Score => {
                    let (a, b) = scores(e, opts.source);
                    0.5 * (a + b)
                }
            };
            let ks: Vec<u32> = s
                .split_whitespace()
                .map(|w| keys.src.get(&lowercase(w.as_bytes())))
                .collect();
            let kt: Vec<u32> = t
                .split_whitespace()
                .map(|w| keys.tgt.get(&lowercase(w.as_bytes())))
                .collect();
            if ks.len() == 1 && kt.len() == 1 {
                let v = singles.entry((ks[0], kt[0])).or_insert(0.0);
                *v = v.max(g);
            } else {
                let mut id = |side: usize, seq: Vec<u32>, trie: &mut Trie| -> u32 {
                    let n = seq_ids[side].len() as u32;
                    *seq_ids[side].entry(seq.clone()).or_insert_with(|| {
                        trie.insert(&seq, n);
                        n
                    })
                };
                let a = id(0, ks, &mut src.trie);
                let b = id(1, kt, &mut tgt.trie);
                let v = phrases.entry((a, b)).or_insert(0.0);
                *v = v.max(g);
            }
        }
        let mut sv: Vec<((u32, u32), f32)> = singles.into_iter().collect();
        sv.sort_unstable_by_key(|x| x.0);
        st.single_entries = sv.len() as u64;
        let mut single_off = vec![0u32; keys.src.len() + 1];
        for ((s, _), _) in &sv {
            single_off[*s as usize + 1] += 1;
        }
        for k in 1..single_off.len() {
            single_off[k] += single_off[k - 1];
        }
        let single: Vec<(u32, f32)> = sv.iter().map(|&((_, t), g)| (t, g)).collect();
        let mut pv: Vec<Phrase> = phrases
            .into_iter()
            .map(|((src, tgt), g)| Phrase { src, tgt, g })
            .collect();
        pv.sort_unstable_by_key(|p| (p.src, p.tgt));
        st.phrase_entries = pv.len() as u64;
        let n_src_seq = seq_ids[0].len();
        let mut by_src_off = vec![0u32; n_src_seq + 1];
        for p in &pv {
            by_src_off[p.src as usize + 1] += 1;
        }
        for k in 1..by_src_off.len() {
            by_src_off[k] += by_src_off[k - 1];
        }
        let by_src: Vec<u32> = (0..pv.len() as u32).collect();
        let lex = GlossaryLexicon {
            opts,
            src,
            tgt,
            single_off,
            single,
            phrases: pv,
            by_src_off,
            by_src,
        };
        st.memory_bytes = lex.memory_bytes() as u64;
        st.seconds = t0.elapsed().as_secs_f64();
        (lex, st)
    }

    pub fn options(&self) -> &GlossaryOptions {
        &self.opts
    }

    /// Approximate heap bytes.
    pub fn memory_bytes(&self) -> usize {
        let side = |s: &Side| s.off.len() * 4 + s.readings.len() * 8 + s.trie.memory_bytes();
        side(&self.src)
            + side(&self.tgt)
            + self.single_off.len() * 4
            + self.single.len() * 8
            + self.phrases.len() * 12
            + self.by_src_off.len() * 4
            + self.by_src.len() * 4
    }

    fn singles(&self, key: u32) -> &[(u32, f32)] {
        let k = key as usize;
        if k + 1 >= self.single_off.len() {
            return &[];
        }
        &self.single[self.single_off[k] as usize..self.single_off[k + 1] as usize]
    }

    /// Matches of the side's phrase sequences in `words`: `(sequence id, start, end, r)`,
    /// sorted.
    fn matches(side: &Side, words: &[u32], st: &mut Vec<(u32, u32, f32)>, out: &mut Vec<Match>) {
        out.clear();
        st.clear();
        let mut next: Vec<(u32, u32, f32)> = Vec::new();
        for (k, &w) in words.iter().enumerate() {
            let rs = side.readings(w);
            next.clear();
            st.push((0, k as u32, 1.0));
            for &(node, start, r) in st.iter() {
                for &(key, rr) in rs {
                    if let Some(c) = side.trie.child(node, key) {
                        next.push((c, start, r.min(rr)));
                    }
                }
            }
            next.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(b.2.total_cmp(&a.2)));
            next.dedup_by_key(|x| (x.0, x.1));
            for &(node, start, r) in &next {
                let id = side.trie.ends[node as usize];
                if id != u32::MAX {
                    out.push(Match {
                        seq: id,
                        start,
                        end: k as u32 + 1,
                        r,
                    });
                }
            }
            std::mem::swap(st, &mut next);
        }
        out.sort_by_key(|a| (a.seq, a.start, a.end));
    }

    /// The multiword blocks of a sentence pair: every source match and target match of one
    /// entry, with weight `min(r_src, r_tgt) · g`; sorted, without duplicates (the larger
    /// weight kept).
    pub fn find_blocks(&self, src: &[u32], tgt: &[u32], out: &mut Vec<(Block, f32)>) {
        GSCRATCH.with(|c| {
            let sc = &mut *c.borrow_mut();
            self.find_blocks_with(src, tgt, sc, out)
        })
    }

    fn find_blocks_with(
        &self,
        src: &[u32],
        tgt: &[u32],
        sc: &mut GScratch,
        out: &mut Vec<(Block, f32)>,
    ) {
        out.clear();
        if self.phrases.is_empty() {
            return;
        }
        Self::matches(&self.src, src, &mut sc.states, &mut sc.ms);
        if sc.ms.is_empty() {
            return;
        }
        Self::matches(&self.tgt, tgt, &mut sc.states, &mut sc.mt);
        for a in &sc.ms {
            let s = a.seq as usize;
            for &pi in &self.by_src[self.by_src_off[s] as usize..self.by_src_off[s + 1] as usize] {
                let p = self.phrases[pi as usize];
                let lo = sc.mt.partition_point(|m| m.seq < p.tgt);
                for b in sc.mt[lo..].iter().take_while(|m| m.seq == p.tgt) {
                    out.push((
                        Block {
                            i0: a.start as u16,
                            i1: a.end as u16,
                            j0: b.start as u16,
                            j1: b.end as u16,
                        },
                        a.r.min(b.r) * p.g,
                    ));
                }
            }
        }
        out.sort_by(|x, y| x.0.cmp(&y.0).then(y.1.total_cmp(&x.1)));
        out.dedup_by_key(|x| x.0);
    }

    /// The glossary matrix `G` of a sentence pair (module docs) into `out` (row-major
    /// `src.len() × tgt.len()`).
    pub fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32]) {
        GSCRATCH.with(|c| {
            let sc = &mut *c.borrow_mut();
            self.fill_with(src, tgt, sc, out)
        })
    }

    fn fill_with(&self, src: &[u32], tgt: &[u32], sc: &mut GScratch, out: &mut [f32]) {
        let (l, m) = (src.len(), tgt.len());
        debug_assert_eq!(out.len(), l * m);
        out.fill(0.0);
        sc.tk.clear();
        for (j, &w) in tgt.iter().enumerate() {
            for &(k, r) in self.tgt.readings(w) {
                sc.tk.push((k, j as u32, r));
            }
        }
        let mut any = false;
        if !sc.tk.is_empty() {
            sc.tk.sort_unstable_by_key(|a| (a.0, a.1));
            for (i, &w) in src.iter().enumerate() {
                for &(ks, rs) in self.src.readings(w) {
                    for &(kt, g) in self.singles(ks) {
                        let lo = sc.tk.partition_point(|x| x.0 < kt);
                        for &(_, j, rt) in sc.tk[lo..].iter().take_while(|x| x.0 == kt) {
                            let v = rs.min(rt) * g;
                            let c = &mut out[i * m + j as usize];
                            if v > *c {
                                *c = v;
                                any = true;
                            }
                        }
                    }
                }
            }
        }
        if any {
            sc.nr.clear();
            sc.nr.resize(l, 0);
            sc.nc.clear();
            sc.nc.resize(m, 0);
            for i in 0..l {
                for j in 0..m {
                    if out[i * m + j] > 0.0 {
                        sc.nr[i] += 1;
                        sc.nc[j] += 1;
                    }
                }
            }
            for i in 0..l {
                for j in 0..m {
                    let c = &mut out[i * m + j];
                    if *c > 0.0 {
                        *c /= sc.nr[i].max(sc.nc[j]) as f32;
                    }
                }
            }
        }
        if self.opts.blocks {
            let mut blocks = std::mem::take(&mut sc.blocks);
            self.find_blocks_with(src, tgt, sc, &mut blocks);
            for (b, w) in &blocks {
                for i in b.i0 as usize..b.i1 as usize {
                    for j in b.j0 as usize..b.j1 as usize {
                        let c = &mut out[i * m + j];
                        *c = c.max(*w);
                    }
                }
            }
            sc.blocks = blocks;
        }
    }
}

/// One match of a phrase sequence: tokens `start..end`, reading weight `r`.
#[derive(Clone, Copy, Debug)]
struct Match {
    seq: u32,
    start: u32,
    end: u32,
    r: f32,
}

/// Per-thread scratch (the [`ScoreSource`] interface has no room for it).
#[derive(Default)]
struct GScratch {
    tk: Vec<(u32, u32, f32)>,
    nr: Vec<u32>,
    nc: Vec<u32>,
    states: Vec<(u32, u32, f32)>,
    ms: Vec<Match>,
    mt: Vec<Match>,
    blocks: Vec<(Block, f32)>,
}

thread_local! {
    static GSCRATCH: RefCell<GScratch> = RefCell::new(GScratch::default());
}

impl ScoreSource for GlossaryLexicon {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], _s: &mut FillScratch) {
        GlossaryLexicon::fill(self, src, tgt, out)
    }
}

/// The glossary as an [`EvidenceSource`] ("gloss").
pub struct GlossarySource<'a>(pub &'a GlossaryLexicon);

impl EvidenceSource for GlossarySource<'_> {
    fn name(&self) -> &str {
        "gloss"
    }
    fn fill(&self, p: &PairEvidence<'_>, out: &mut [f32], _s: &mut SourceScratch) {
        self.0.fill(p.src_words, p.tgt_words, out)
    }
}

impl BlockFinder for GlossaryLexicon {
    fn blocks(&self, src: &[u32], tgt: &[u32], out: &mut Vec<(Block, f32)>) {
        self.find_blocks(src, tgt, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morph::bin_from_reader;

    const TSV: &str = "\
hús\thouse\tNoun\tNoun\t1to1\t0\t0\t0\t0\t0\t0\t0.5\t1.0
hús\tbuilding\tNoun\tNoun\t1to1\t0\t0\t0\t0\t0\t0\t0.5\t0.25
skrifborðsstóll\tdesk chair\tNULL\tNULL\t1ton\t0\t0\t0\t0\t0\t0\t1.0\t1.0
heilbrigðis starfsmaður\thealthcare professional\tNULL\tNULL\tnton\t0\t0\t0\t0\t0\t0\t1.0\t1.0
bad\trow
x\ty\tN\tN\t9to9\t0\t0\t0\t0\t0\t0\t1\t1
";

    const BIN: &str = "\
hús;1;hk;alm;húsinu;ÞGFETgr
hús;1;hk;alm;hús;NFET
starfsmaður;2;kk;alm;starfsmenn;NFFT
";

    fn vocab(words: &[&str]) -> Vocab {
        let mut v = Vocab::new();
        for w in words {
            v.intern(w.as_bytes());
        }
        v
    }

    proptest::proptest! {
        /// The parser takes any bytes (in place of a fuzz target): it never
        /// panics, and every entry it returns has both sides and scores in [0, 1].
        #[test]
        fn parser_accepts_any_bytes(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..400),
            rows in proptest::collection::vec("[a-z\t 01.n]{0,40}", 0..6),
        ) {
            let mut text = bytes.clone();
            for r in &rows {
                text.extend_from_slice(r.as_bytes());
                text.push(b'\n');
            }
            for input in [&bytes[..], &text[..]] {
                let (e, st) = parse_glossary(input);
                proptest::prop_assert_eq!(e.len() as u64, st.entries);
                proptest::prop_assert_eq!(st.entries + st.skipped, st.lines);
                for x in &e {
                    proptest::prop_assert!(!x.icelandic.is_empty() && !x.english.is_empty());
                    proptest::prop_assert!((0.0..=1.0).contains(&x.is_en));
                    proptest::prop_assert!((0.0..=1.0).contains(&x.en_is));
                }
            }
        }
    }

    #[test]
    fn parser_reads_the_used_columns_and_skips_bad_rows() {
        let (e, st) = parse_glossary(TSV.as_bytes());
        assert_eq!(st.lines, 6);
        assert_eq!(st.entries, 4);
        assert_eq!(st.skipped, 2);
        assert_eq!(st.by_unit, [2, 1, 0, 1]);
        assert_eq!(st.unit_mismatch, 0);
        assert_eq!(e[1].english, "building");
        assert_eq!((e[1].is_en, e[1].en_is), (0.5, 0.25));
        assert_eq!(e[2].unit, UnitType::OneToN);
    }

    fn lexicon(opts: GlossaryOptions, sv: &Vocab, tv: &Vocab) -> GlossaryLexicon {
        let (e, _) = parse_glossary(TSV.as_bytes());
        let keys = GlossaryKeys::new(&e, opts.source);
        let (bin, _) = bin_from_reader(BIN.as_bytes(), tv).unwrap();
        GlossaryLexicon::new(&e, &keys, opts, (sv, tv), (None, Some(&bin))).0
    }

    fn mat(lex: &GlossaryLexicon, sv: &Vocab, tv: &Vocab, s: &[&str], t: &[&str]) -> Vec<f32> {
        let s: Vec<u32> = s.iter().map(|w| sv.get(w.as_bytes())).collect();
        let t: Vec<u32> = t.iter().map(|w| tv.get(w.as_bytes())).collect();
        let mut out = vec![0.0; s.len() * t.len()];
        lex.fill(&s, &t, &mut out);
        out
    }

    #[test]
    fn surface_and_lemma_matching() {
        let sv = vocab(&["the", "House", "building"]);
        let tv = vocab(&["húsinu", "hús", "og"]);
        let s = ["the", "House"];
        let t = ["húsinu", "og"];
        let opts = |matching| GlossaryOptions {
            matching,
            ..GlossaryOptions::default()
        };
        // surface: "húsinu" is not an entry
        let g = mat(
            &lexicon(opts(Matching::Surface), &sv, &tv),
            &sv,
            &tv,
            &s,
            &t,
        );
        assert_eq!(g, [0.0; 4]);
        // lemma: húsinu → hús matches house (case-folded) with weight 1
        let g = mat(&lexicon(opts(Matching::Lemma), &sv, &tv), &sv, &tv, &s, &t);
        assert_eq!(g, [0.0, 0.0, 1.0, 0.0]);
        // both: a lemma reading has weight rho
        let g = mat(&lexicon(opts(Matching::Both), &sv, &tv), &sv, &tv, &s, &t);
        assert_eq!(g, [0.0, 0.0, 0.5, 0.0]);
        // the surface form hús matches under every mode with weight 1
        let lex = lexicon(opts(Matching::Both), &sv, &tv);
        assert_eq!(mat(&lex, &sv, &tv, &["House"], &["hús"]), [1.0]);
    }

    #[test]
    fn competition_divides_by_the_larger_count_and_transposes() {
        let sv = vocab(&["house", "building"]);
        let tv = vocab(&["hús"]);
        let lex = lexicon(GlossaryOptions::default(), &sv, &tv);
        // two sources compete for one target: each 1/2
        assert_eq!(
            mat(&lex, &sv, &tv, &["house", "building"], &["hús", "hús"]),
            [0.5; 4]
        );
        let sw = GlossaryOptions {
            source: SourceLanguage::Icelandic,
            ..GlossaryOptions::default()
        };
        let lt = lexicon_rev(sw, &tv, &sv);
        assert_eq!(
            mat(&lt, &tv, &sv, &["hús", "hús"], &["house", "building"]),
            [0.5; 4]
        );
    }

    fn lexicon_rev(opts: GlossaryOptions, sv: &Vocab, tv: &Vocab) -> GlossaryLexicon {
        let (e, _) = parse_glossary(TSV.as_bytes());
        let keys = GlossaryKeys::new(&e, opts.source);
        let (bin, _) = bin_from_reader(BIN.as_bytes(), sv).unwrap();
        GlossaryLexicon::new(&e, &keys, opts, (sv, tv), (Some(&bin), None)).0
    }

    #[test]
    fn score_weights_use_both_directions() {
        let sv = vocab(&["building"]);
        let tv = vocab(&["hús"]);
        let lex = lexicon(
            GlossaryOptions {
                weight: Weight::Score,
                ..GlossaryOptions::default()
            },
            &sv,
            &tv,
        );
        assert_eq!(mat(&lex, &sv, &tv, &["building"], &["hús"]), [0.375]);
    }

    #[test]
    fn multiword_entries_become_blocks_never_single_links() {
        let sv = vocab(&["a", "desk", "chair", "healthcare", "professionals"]);
        let tv = vocab(&["skrifborðsstóll", "heilbrigðis", "starfsmenn"]);
        let opts = GlossaryOptions::default();
        let lex = lexicon(opts, &sv, &tv);
        let ids = |v: &Vocab, ws: &[&str]| -> Vec<u32> {
            ws.iter().map(|w| v.get(w.as_bytes())).collect()
        };
        let s = ids(&sv, &["a", "desk", "chair"]);
        let t = ids(&tv, &["skrifborðsstóll"]);
        let mut b = Vec::new();
        lex.find_blocks(&s, &t, &mut b);
        assert_eq!(
            b,
            [(
                Block {
                    i0: 1,
                    i1: 3,
                    j0: 0,
                    j1: 1
                },
                1.0
            )]
        );
        // no single-word link from a multiword entry
        assert_eq!(mat(&lex, &sv, &tv, &["desk"], &["skrifborðsstóll"]), [0.0]);
        // the block bonus puts the block into the matrix
        let lb = lexicon(
            GlossaryOptions {
                blocks: true,
                ..opts
            },
            &sv,
            &tv,
        );
        assert_eq!(
            mat(&lb, &sv, &tv, &["a", "desk", "chair"], &["skrifborðsstóll"]),
            [0.0, 1.0, 1.0]
        );
        // an n-to-n entry matched through a lemma (starfsmenn → starfsmaður), "professionals"
        // has no reading (no English rules here), so nothing matches
        let s = ids(&sv, &["healthcare", "professionals"]);
        let t = ids(&tv, &["heilbrigðis", "starfsmenn"]);
        lex.find_blocks(&s, &t, &mut b);
        assert!(b.is_empty());
    }

    #[test]
    fn ambiguous_readings_follow_every_trie_path() {
        // a phrase whose second token is reachable only through one of two readings
        let (e, _) = parse_glossary("a b\tx\tN\tN\tnto1\t0\t0\t0\t0\t0\t0\t1\t1\n".as_bytes());
        let keys = GlossaryKeys::new(&e, SourceLanguage::Icelandic);
        let sv = vocab(&["a", "bb"]);
        let tv = vocab(&["x"]);
        let bin = "c;1;x;y;bb;T\nb;2;x;y;bb;T\n";
        let (an, _) = bin_from_reader(bin.as_bytes(), &sv).unwrap();
        let opts = GlossaryOptions {
            source: SourceLanguage::Icelandic,
            matching: Matching::Lemma,
            ..GlossaryOptions::default()
        };
        let (lex, st) = GlossaryLexicon::new(&e, &keys, opts, (&sv, &tv), (Some(&an), None));
        assert_eq!(st.phrase_entries, 1);
        let mut b = Vec::new();
        lex.find_blocks(&[2, 3], &[2], &mut b);
        assert_eq!(b.len(), 1);
        assert_eq!((b[0].0.i0, b[0].0.i1), (0, 2));
    }
}
