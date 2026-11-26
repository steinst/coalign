//! Morphology as an optional resource.
//!
//! A [`MorphologyProvider`] maps a token to the set of its lemma ids. Ambiguity is kept: a form
//! can have several lemmas (*á* → {*á*, *eiga*}). Lemmatisation is a per-token lookup, so it
//! never changes positions: one token stays one token.
//!
//! **Providers.** Both are restricted to a word vocabulary (the model's), so that only the
//! forms that occur are kept in memory:
//! - [`load_bin`]: the Database of Icelandic Morphology (BÍN/DMII) in Sigrún's format
//!   (`SHsnid.csv`, `lemma;id;class;domain;form;tag`, CC BY-SA 4.0). A vocabulary word gets the
//!   lemmas of its own form and of its lower-cased form (a sentence-initial *Ég* is *ég*).
//!   The file is read here and never stored: no index built from it is written anywhere.
//! - [`english_rules`]: a few inflectional suffix rules and irregular forms for English, each
//!   candidate kept only when a given predicate accepts it (a known lemma list: the glossary's
//!   English side, or the corpus vocabulary). This is "simple lemma list".
//!
//! Lemmas are lower-cased (Unicode) in both providers.
//!
//! **Lemma-level counting** goes through the unit machinery: [`LemmaSegmenter`]
//! is a [`Segmenter`] whose "pieces" of a word are its lemmas, each spanning the whole word
//! (like character n-grams, they do not partition it), so a [`SegmentationTable`] built from
//! it turns sentences into lemma units, and binary unit counting gives exactly "a sentence
//! contains lemma ℓ if any token has ℓ among its analyses". A word without an analysis is its
//! own lemma (its lower-cased form), so names, numbers and punctuation are still counted.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use swa_common::corpus::{Vocab, FIRST_WORD};

use crate::segment::{Piece, Segmenter, MAX_WORD_BYTES};
use crate::units::SegmentationTable;

/// A lemma id in a provider's lemma vocabulary (ids from [`FIRST_WORD`]).
pub type LemmaId = u32;

/// Token → lemma ids. One token may have several lemmas.
pub trait MorphologyProvider: Sync {
    /// Short name for reports (`bin`, `en-rules`).
    fn name(&self) -> &str;
    /// The lemma ids of `token` (sorted, without duplicates; empty if unknown).
    fn analyses(&self, token: &[u8]) -> &[LemmaId];
    /// The lemma strings (lower-cased), by id.
    fn lemmas(&self) -> &Vocab;
}

/// Lower-case a token (Unicode); bytes that are not UTF-8 are returned unchanged.
pub fn lowercase(token: &[u8]) -> Vec<u8> {
    match std::str::from_utf8(token) {
        Ok(s) if s.bytes().any(|b| b.is_ascii_uppercase()) || !s.is_ascii() => {
            s.to_lowercase().into_bytes()
        }
        _ => token.to_vec(),
    }
}

/// A form and its lemma strings.
type FormLemmas = (Box<[u8]>, Vec<Vec<u8>>);

/// A provider restricted to a fixed set of forms: `form → lemma ids`.
#[derive(Clone, Debug)]
pub struct Analyser {
    name: String,
    lemmas: Vocab,
    index: FxHashMap<Box<[u8]>, (u32, u32)>,
    ids: Vec<LemmaId>,
}

impl Analyser {
    /// Build from `(form, lemma strings)` pairs. Lemma ids follow the byte order of the lemma
    /// strings, so the result does not depend on the order of `forms`.
    fn from_forms(name: &str, forms: Vec<FormLemmas>) -> Analyser {
        let mut all: Vec<&[u8]> = forms
            .iter()
            .flat_map(|(_, ls)| ls.iter().map(|l| l.as_slice()))
            .collect();
        all.sort_unstable();
        all.dedup();
        let lemmas =
            Vocab::from_words(all.iter().map(|l| l.to_vec()).collect(), vec![0; all.len()])
                .expect("distinct lemmas");
        let mut index = FxHashMap::default();
        let mut ids = Vec::new();
        for (form, ls) in forms {
            let a = ids.len() as u32;
            let mut v: Vec<u32> = ls.iter().map(|l| lemmas.get(l)).collect();
            v.sort_unstable();
            v.dedup();
            ids.extend_from_slice(&v);
            index.insert(form, (a, ids.len() as u32));
        }
        Analyser {
            name: name.to_string(),
            lemmas,
            index,
            ids,
        }
    }

    /// Number of forms with at least one analysis.
    pub fn n_forms(&self) -> usize {
        self.index.len()
    }

    /// Number of (form, lemma) analyses.
    pub fn n_analyses(&self) -> usize {
        self.ids.len()
    }

    /// Approximate heap bytes (hash table at capacity, keys, ids, lemma strings).
    pub fn memory_bytes(&self) -> usize {
        let keys: usize = self.index.keys().map(|k| k.len()).sum();
        let lem: usize = self
            .lemmas
            .ids()
            .map(|l| self.lemmas.word(l).len() + 40)
            .sum();
        self.index.capacity() * (16 + 8 + 1) + keys + self.ids.len() * 4 + lem
    }
}

impl MorphologyProvider for Analyser {
    fn name(&self) -> &str {
        &self.name
    }
    fn analyses(&self, token: &[u8]) -> &[LemmaId] {
        match self.index.get(token) {
            Some(&(a, b)) => &self.ids[a as usize..b as usize],
            None => &[],
        }
    }
    fn lemmas(&self) -> &Vocab {
        &self.lemmas
    }
}

// ---------------------------------------------------------------------------------------------
// BÍN

/// What loading BÍN found (for the cost report).
#[derive(Clone, Copy, Debug, Default)]
pub struct BinStats {
    /// Lines read and lines without the five fields needed.
    pub lines: u64,
    pub malformed: u64,
    /// Rows whose form is a vocabulary word (or its lower-cased form).
    pub matched_rows: u64,
    /// Vocabulary words with at least one analysis, and of those, with more than one lemma.
    pub analysed_words: u64,
    pub ambiguous_words: u64,
    /// Distinct lemmas of the analysed words.
    pub lemmas: u64,
    pub bytes: u64,
    pub seconds: f64,
}

/// Load the BÍN form list (Sigrún's format: `lemma;id;class;domain;form;tag`, one form per
/// line) for the words of `vocab`. A vocabulary word gets the lemmas listed for its own form
/// and for its lower-cased form; lemmas are lower-cased.
pub fn load_bin(path: &Path, vocab: &Vocab) -> Result<(Analyser, BinStats), String> {
    let t0 = Instant::now();
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut st = BinStats {
        bytes,
        ..BinStats::default()
    };
    let (mut an, s) = bin_from_reader(BufReader::with_capacity(1 << 20, file), vocab)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    an.name = "bin".into();
    st.lines = s.lines;
    st.malformed = s.malformed;
    st.matched_rows = s.matched_rows;
    st.analysed_words = s.analysed_words;
    st.ambiguous_words = s.ambiguous_words;
    st.lemmas = s.lemmas;
    st.seconds = t0.elapsed().as_secs_f64();
    Ok((an, st))
}

/// [`load_bin`] over any reader (for tests).
pub fn bin_from_reader(r: impl BufRead, vocab: &Vocab) -> std::io::Result<(Analyser, BinStats)> {
    let mut st = BinStats::default();
    // The forms we look for: every vocabulary word and its lower-cased form.
    let mut want: FxHashSet<Box<[u8]>> = FxHashSet::default();
    let lowered: Vec<Vec<u8>> = vocab.ids().map(|w| lowercase(vocab.word(w))).collect();
    for w in vocab.ids() {
        want.insert(vocab.word(w).into());
        want.insert(lowered[(w - FIRST_WORD) as usize].as_slice().into());
    }
    let mut found: FxHashMap<Box<[u8]>, Vec<Vec<u8>>> = FxHashMap::default();
    let mut line = Vec::new();
    let mut r = r;
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        st.lines += 1;
        let l = line.strip_suffix(b"\n").unwrap_or(&line);
        let l = l.strip_suffix(b"\r").unwrap_or(l);
        if l.is_empty() {
            continue;
        }
        let mut f = l.split(|&b| b == b';');
        let lemma = f.next().unwrap_or(&[]);
        let form = f.nth(3);
        let form = match form {
            Some(x) if !x.is_empty() && !lemma.is_empty() => x,
            _ => {
                st.malformed += 1;
                continue;
            }
        };
        if want.contains(form) {
            st.matched_rows += 1;
            let lem = lowercase(lemma);
            let v = found.entry(form.into()).or_default();
            if !v.contains(&lem) {
                v.push(lem);
            }
        }
    }
    let mut forms = Vec::new();
    for w in vocab.ids() {
        let word = vocab.word(w);
        let low = &lowered[(w - FIRST_WORD) as usize];
        let mut ls: Vec<Vec<u8>> = Vec::new();
        for key in [word, low.as_slice()] {
            if let Some(v) = found.get(key) {
                for l in v {
                    if !ls.contains(l) {
                        ls.push(l.clone());
                    }
                }
            }
        }
        if !ls.is_empty() {
            st.analysed_words += 1;
            st.ambiguous_words += (ls.len() > 1) as u64;
            forms.push((Box::<[u8]>::from(word), ls));
        }
    }
    let an = Analyser::from_forms("bin", forms);
    st.lemmas = (an.lemmas.len() - FIRST_WORD as usize) as u64;
    Ok((an, st))
}

// ---------------------------------------------------------------------------------------------
// English rules

const IRREGULAR: &[(&str, &str)] = &[
    ("am", "be"),
    ("is", "be"),
    ("are", "be"),
    ("was", "be"),
    ("were", "be"),
    ("been", "be"),
    ("being", "be"),
    ("has", "have"),
    ("had", "have"),
    ("having", "have"),
    ("does", "do"),
    ("did", "do"),
    ("done", "do"),
    ("goes", "go"),
    ("went", "go"),
    ("gone", "go"),
    ("men", "man"),
    ("women", "woman"),
    ("children", "child"),
    ("people", "person"),
    ("feet", "foot"),
    ("teeth", "tooth"),
    ("mice", "mouse"),
    ("said", "say"),
    ("made", "make"),
    ("took", "take"),
    ("taken", "take"),
    ("came", "come"),
    ("saw", "see"),
    ("seen", "see"),
    ("got", "get"),
    ("gotten", "get"),
    ("gave", "give"),
    ("given", "give"),
    ("knew", "know"),
    ("known", "know"),
    ("thought", "think"),
    ("told", "tell"),
    ("found", "find"),
    ("left", "leave"),
    ("felt", "feel"),
    ("kept", "keep"),
    ("brought", "bring"),
    ("bought", "buy"),
    ("began", "begin"),
    ("begun", "begin"),
    ("wrote", "write"),
    ("written", "write"),
    ("spoke", "speak"),
    ("spoken", "speak"),
    ("ran", "run"),
    ("sat", "sit"),
    ("stood", "stand"),
    ("held", "hold"),
    ("heard", "hear"),
    ("meant", "mean"),
    ("met", "meet"),
    ("paid", "pay"),
    ("sent", "send"),
    ("built", "build"),
    ("lost", "lose"),
    ("better", "good"),
    ("best", "good"),
    ("worse", "bad"),
    ("worst", "bad"),
];

/// Candidate lemmas of a lower-cased English word by suffix rules (the word itself first).
pub fn english_candidates(w: &str) -> Vec<String> {
    let mut out = vec![w.to_string()];
    if let Some(&(_, l)) = IRREGULAR.iter().find(|x| x.0 == w) {
        out.push(l.to_string());
    }
    let n = w.chars().count();
    if !w.is_ascii() || n < 3 {
        return out;
    }
    let undouble = |s: &str| -> Option<String> {
        let b = s.as_bytes();
        let k = b.len();
        (k >= 2 && b[k - 1] == b[k - 2] && !b"aeiouls".contains(&b[k - 1]))
            .then(|| s[..k - 1].to_string())
    };
    if let Some(s) = w.strip_suffix("ies").filter(|s| s.len() >= 2) {
        out.push(format!("{s}y"));
    }
    if let Some(s) = w.strip_suffix("ves").filter(|s| s.len() >= 2) {
        out.push(format!("{s}f"));
        out.push(format!("{s}fe"));
    }
    if let Some(s) = w.strip_suffix("es").filter(|s| s.len() >= 2) {
        out.push(s.to_string());
    }
    if let Some(s) = w.strip_suffix('s') {
        if !s.ends_with('s') && !s.ends_with('u') && !s.ends_with('i') && s.len() >= 2 {
            out.push(s.to_string());
        }
    }
    if let Some(s) = w.strip_suffix("ied").filter(|s| s.len() >= 2) {
        out.push(format!("{s}y"));
    }
    for suf in ["ed", "ing"] {
        if let Some(s) = w.strip_suffix(suf).filter(|s| s.len() >= 2) {
            out.push(s.to_string());
            out.push(format!("{s}e"));
            if let Some(u) = undouble(s) {
                out.push(u);
            }
        }
    }
    let mut seen = FxHashSet::default();
    out.retain(|c| seen.insert(c.clone()));
    out
}

/// English lemmas by [`english_candidates`] for the words of `vocab`: a word's analyses are the
/// candidates (the lower-cased word included) that `known` accepts.
pub fn english_rules(vocab: &Vocab, known: impl Fn(&[u8]) -> bool) -> Analyser {
    let mut forms = Vec::new();
    for w in vocab.ids() {
        let word = vocab.word(w);
        let Ok(low) = std::str::from_utf8(word).map(|s| s.to_lowercase()) else {
            continue;
        };
        let ls: Vec<Vec<u8>> = english_candidates(&low)
            .into_iter()
            .filter(|c| known(c.as_bytes()))
            .map(String::into_bytes)
            .collect();
        if !ls.is_empty() {
            forms.push((Box::<[u8]>::from(word), ls));
        }
    }
    Analyser::from_forms("en-rules", forms)
}

// ---------------------------------------------------------------------------------------------
// Lemma units

/// A [`Segmenter`] whose pieces of a word are its lemmas (each spanning the whole word), or the
/// lower-cased word itself when the provider has no analysis. The pieces do not partition the
/// word, so its tables serve evidence sources only (like character n-grams).
#[derive(Clone, Debug)]
pub struct LemmaSegmenter {
    name: String,
    units: Vocab,
    /// word bytes → unit ids (sorted).
    map: FxHashMap<Box<[u8]>, Vec<u32>>,
}

impl LemmaSegmenter {
    /// The lemma units of every word of `vocab` under `provider` (`None`: every word is its
    /// lower-cased form, i.e. lower-casing only). Unit ids: the provider's lemmas in their id
    /// order, then lower-cased words without an analysis in vocabulary order.
    pub fn new(vocab: &Vocab, provider: Option<&dyn MorphologyProvider>) -> LemmaSegmenter {
        let mut units = Vocab::new();
        if let Some(p) = provider {
            for l in p.lemmas().ids() {
                units.intern(p.lemmas().word(l));
            }
        }
        let mut map = FxHashMap::default();
        for w in vocab.ids() {
            let word = vocab.word(w);
            let mut ids: Vec<u32> = match provider {
                Some(p) => p
                    .analyses(word)
                    .iter()
                    .map(|&l| units.get(p.lemmas().word(l)))
                    .collect(),
                None => Vec::new(),
            };
            if ids.is_empty() {
                ids.push(units.intern(&lowercase(word)));
            }
            ids.sort_unstable();
            ids.dedup();
            map.insert(Box::<[u8]>::from(word), ids);
        }
        let name = match provider {
            Some(p) => format!("lemma:{}", p.name()),
            None => "lemma:lower".into(),
        };
        LemmaSegmenter { name, units, map }
    }

    /// The lemma table over `vocab` (built in parallel; identical at any thread count).
    pub fn table(&self, vocab: &Vocab) -> SegmentationTable {
        SegmentationTable::build(vocab, self)
    }
}

impl Segmenter for LemmaSegmenter {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn segment(&self, word: &[u8], out: &mut Vec<Piece>) {
        if word.is_empty() {
            return;
        }
        let end = word.len().min(MAX_WORD_BYTES) as u16;
        match self.map.get(word) {
            Some(ids) => out.extend(ids.iter().map(|&unit| Piece {
                unit,
                start: 0,
                end,
            })),
            None => out.push(Piece {
                unit: self.units.get(&lowercase(word)),
                start: 0,
                end,
            }),
        }
    }
    fn unit_vocab(&self) -> Vocab {
        self.units.clone()
    }
    fn partitions(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooc::{CoocCounts, CountMode};
    use crate::input::TrainingCorpus;
    use crate::units::UnitCorpus;
    use swa_common::corpus::{ReadOptions, UNK};

    const BIN: &str = "\
hús;1;hk;alm;hús;NFET
hús;1;hk;alm;húsinu;ÞGFETgr
hús;1;hk;alm;húsin;NFFTgr
á;2;kvk;alm;á;NFET
á;3;fs;alm;á;FS
eiga;4;so;alm;á;GM-FH-NT-1P-ET
eiga;4;so;alm;átti;GM-FH-ÞT-1P-ET
Jón;5;kk;ism;Jón;NFET
ég;6;pfn;alm;ég;NF
malformed line
";

    fn vocab(words: &[&str]) -> Vocab {
        let mut v = Vocab::new();
        for w in words {
            v.intern(w.as_bytes());
        }
        v
    }

    fn lemma_strings(a: &Analyser, w: &str) -> Vec<String> {
        a.analyses(w.as_bytes())
            .iter()
            .map(|&l| String::from_utf8(a.lemmas().word(l).to_vec()).unwrap())
            .collect()
    }

    proptest::proptest! {
        /// The BÍN reader takes any bytes without panicking (in place of a fuzz
        /// target), and every lemma it returns is non-empty.
        #[test]
        fn bin_reader_accepts_any_bytes(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..400),
        ) {
            let v = vocab(&["a", "b;c", "Á"]);
            let (a, st) = bin_from_reader(&bytes[..], &v).unwrap();
            proptest::prop_assert!(st.malformed <= st.lines);
            for w in ["a", "b;c", "Á"] {
                for &l in a.analyses(w.as_bytes()) {
                    proptest::prop_assert!(!a.lemmas().word(l).is_empty());
                }
            }
        }
    }

    #[test]
    fn bin_loader_keeps_ambiguity_and_lowercases() {
        let v = vocab(&["húsinu", "á", "Ég", "Jón", "átti", "xyz", "Húsin"]);
        let (a, st) = bin_from_reader(BIN.as_bytes(), &v).unwrap();
        assert_eq!(st.lines, 10);
        assert_eq!(st.malformed, 1);
        assert_eq!(lemma_strings(&a, "húsinu"), ["hús"]);
        // ambiguous: noun/preposition á and verb eiga, sorted by lemma bytes
        assert_eq!(lemma_strings(&a, "á"), ["eiga", "á"]);
        // sentence-initial capital falls back to the lower-cased form
        assert_eq!(lemma_strings(&a, "Ég"), ["ég"]);
        assert_eq!(lemma_strings(&a, "Húsin"), ["hús"]);
        // a proper noun keeps its own form; its lemma is lower-cased
        assert_eq!(lemma_strings(&a, "Jón"), ["jón"]);
        assert!(a.analyses(b"xyz").is_empty());
        assert_eq!(st.analysed_words, 6);
        assert_eq!(st.ambiguous_words, 1);
        // only forms of the vocabulary are kept
        assert!(a.analyses("hús".as_bytes()).is_empty());
    }

    #[test]
    fn bin_loader_ignores_vocab_order() {
        let a1 = bin_from_reader(BIN.as_bytes(), &vocab(&["á", "átti", "húsinu"]))
            .unwrap()
            .0;
        let a2 = bin_from_reader(BIN.as_bytes(), &vocab(&["húsinu", "átti", "á"]))
            .unwrap()
            .0;
        for w in ["á", "átti", "húsinu"] {
            assert_eq!(lemma_strings(&a1, w), lemma_strings(&a2, w));
        }
        assert_eq!(a1.lemmas().len(), a2.lemmas().len());
    }

    #[test]
    fn english_rules_need_a_known_lemma() {
        let known: FxHashSet<&[u8]> = [&b"dog"[..], b"stop", b"make", b"be", b"city", b"run"]
            .into_iter()
            .collect();
        let v = vocab(&[
            "dogs", "Stopped", "making", "was", "cities", "running", "xyzs",
        ]);
        let a = english_rules(&v, |w| known.contains(w));
        assert_eq!(lemma_strings(&a, "dogs"), ["dog"]);
        assert_eq!(lemma_strings(&a, "Stopped"), ["stop"]);
        assert_eq!(lemma_strings(&a, "making"), ["make"]);
        assert_eq!(lemma_strings(&a, "was"), ["be"]);
        assert_eq!(lemma_strings(&a, "cities"), ["city"]);
        assert_eq!(lemma_strings(&a, "running"), ["run"]);
        assert!(a.analyses(b"xyzs").is_empty());
    }

    #[test]
    fn lemma_units_count_sentences_containing_a_lemma() {
        let tc = TrainingCorpus::from_lines(
            &["the house", "a house", "the river"],
            &["húsinu á", "húsin", "á"],
            &ReadOptions::default(),
        )
        .unwrap();
        let c = &tc.corpus;
        let (an, _) = bin_from_reader(BIN.as_bytes(), &c.tgt_vocab).unwrap();
        let seg = LemmaSegmenter::new(&c.tgt_vocab, Some(&an));
        assert!(!seg.partitions());
        let tt = seg.table(&c.tgt_vocab);
        let st = LemmaSegmenter::new(&c.src_vocab, None).table(&c.src_vocab);
        let uc = UnitCorpus::new(&tc, &st, &tt).unwrap();
        let cc = CoocCounts::count_units(&uc, CountMode::Binary).unwrap();
        assert_eq!(tt.units().get(b"hus".as_slice()), UNK);
        let hus = tt.units().get("hús".as_bytes());
        let eiga = tt.units().get(b"eiga".as_slice());
        let house = st.units().get(b"house".as_slice());
        // hús is in sentences 1 and 2; eiga (from the ambiguous á) in 1 and 3
        assert_eq!(cc.tgt_df[hus as usize], 2);
        assert_eq!(cc.tgt_df[eiga as usize], 2);
        assert_eq!(cc.get(house, hus), 2);
        // every unit of a word spans the whole word
        let w = c.tgt_vocab.get("á".as_bytes());
        assert_eq!(tt.pieces(w).len(), 2);
        assert!(tt.pieces(w).iter().all(|p| p.start == 0 && p.end == 2));
    }
}
