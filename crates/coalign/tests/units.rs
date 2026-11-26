//! Unit-level counting: the identity regression, the reference counter for
//! every count mode, hand-computed modes, metric/mode refusal and thread-count determinism.

use std::collections::HashMap;
use std::path::PathBuf;

use coalign::cooc::{CoocCounts, CountMode};
use coalign::input::TrainingCorpus;
use coalign::lexicon::Lexicon;
use coalign::metric::Metric;
use coalign::pipeline::{align_many, write_pharaoh, AlignConfig, Selection};
use coalign::segment::{
    Boundary, BpeModel, BpeOptions, ChargramModel, ChargramOptions, Identity, Segmenter,
    UnigramModel, UnigramOptions,
};
use coalign::units::{SegmentationTable, UnitBuf, UnitCorpus};
use proptest::prelude::*;
use swa_common::corpus::ReadOptions;

fn corpus<S: AsRef<str>>(src: &[S], tgt: &[S]) -> TrainingCorpus {
    let s: Vec<&str> = src.iter().map(|x| x.as_ref()).collect();
    let t: Vec<&str> = tgt.iter().map(|x| x.as_ref()).collect();
    TrainingCorpus::from_lines(&s, &t, &ReadOptions::default()).unwrap()
}

fn identity_tables(tc: &TrainingCorpus) -> (SegmentationTable, SegmentationTable) {
    let (sv, tv) = (&tc.corpus.src_vocab, &tc.corpus.tgt_vocab);
    (
        SegmentationTable::build(sv, &Identity::new(sv)),
        SegmentationTable::build(tv, &Identity::new(tv)),
    )
}

fn bpe_tables(
    tc: &TrainingCorpus,
    merges: usize,
    boundary: Boundary,
) -> (SegmentationTable, SegmentationTable) {
    let o = BpeOptions {
        merges,
        min_freq: 1,
        boundary,
    };
    let (sv, tv) = (&tc.corpus.src_vocab, &tc.corpus.tgt_vocab);
    (
        SegmentationTable::build(sv, &BpeModel::train_vocab(sv, &o).0),
        SegmentationTable::build(tv, &BpeModel::train_vocab(tv, &o).0),
    )
}

/// A pseudo-random corpus with Icelandic characters, repeated words and duplicate lines.
fn synthetic(lines: usize, seed: u64) -> TrainingCorpus {
    let mut x = seed;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let stems = ["hest", "þró", "búnað", "æð", "ö", "kött", "á", "land"];
    let ends = ["", "ur", "ar", "a", "um", "inu", "s"];
    let (mut src, mut tgt) = (Vec::new(), Vec::new());
    for _ in 0..lines {
        let ls = 1 + next(12);
        let lt = 1 + next(12);
        let s: Vec<String> = (0..ls)
            .map(|_| {
                format!(
                    "{}{}",
                    stems[next(stems.len() as u64) as usize],
                    ends[next(ends.len() as u64) as usize]
                )
            })
            .collect();
        let t: Vec<String> = (0..lt).map(|_| format!("t{}", next(60))).collect();
        src.push(s.join(" "));
        tgt.push(t.join(" "));
    }
    corpus(&src, &tgt)
}

#[test]
fn identity_units_reproduce_word_counts_byte_for_byte() {
    for tc in [synthetic(3000, 7), synthetic(500, 99)] {
        let words = CoocCounts::count(&tc);
        let (s, t) = identity_tables(&tc);
        let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
        let units = CoocCounts::count_units(&uc, CountMode::Binary).unwrap();
        assert_eq!(units, words);
        assert_eq!(units.fingerprint(), words.fingerprint());
        assert_eq!(units.row_ptr(), words.row_ptr());
        assert_eq!(units.cols(), words.cols());
        assert_eq!(units.counts(), words.counts());
    }
}

#[test]
fn identity_units_reproduce_word_alignments_byte_for_byte() {
    let tc = synthetic(2000, 3);
    let (s, t) = identity_tables(&tc);
    let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
    let wl = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
    let ul = Lexicon::with_metric(
        CoocCounts::count_units(&uc, CountMode::Binary).unwrap(),
        Metric::Mi,
    );
    assert_eq!(wl.scores(), ul.scores());
    let c = &tc.corpus;
    // Unit sentences, materialised (under identity they are the word sentences).
    let (mut bs, mut bt) = (UnitBuf::default(), UnitBuf::default());
    let unit_pairs: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_pairs())
        .map(|p| {
            (
                uc.src_sentence(p, &mut bs).units.to_vec(),
                uc.tgt_sentence(p, &mut bt).units.to_vec(),
            )
        })
        .collect();
    let cfg = AlignConfig::default();
    let (aw, _) = align_many(c.n_pairs(), |p| c.pair(p), &wl, &cfg, false);
    let (au, _) = align_many(
        c.n_pairs(),
        |p| (&unit_pairs[p].0[..], &unit_pairs[p].1[..]),
        &ul,
        &cfg,
        false,
    );
    let out = |al| {
        let mut v = Vec::new();
        write_pharaoh(
            &mut v,
            c.n_lines(),
            |k| c.pair_of_line(k),
            |p| (c.pair(p).0.len(), c.pair(p).1.len()),
            al,
            Selection::Sym(swa_common::symmetrize::Method::GrowDiagFinalAnd),
        )
        .unwrap();
        v
    };
    let (ow, ou) = (out(&aw), out(&au));
    assert!(!ow.is_empty());
    assert_eq!(ow, ou);
}

/// The identity regression on the real en-fr tiny corpus, when it is present.
#[test]
fn identity_regression_on_enfr_tiny_if_present() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/data/corpora/enfr");
    let (s, t) = (dir.join("tiny.src"), dir.join("tiny.tgt"));
    if !s.exists() {
        eprintln!("skipped: {} not present", s.display());
        return;
    }
    let tc = TrainingCorpus::from_files(&s, &t, &ReadOptions::default()).unwrap();
    let (a, b) = identity_tables(&tc);
    let uc = UnitCorpus::new(&tc, &a, &b).unwrap();
    assert_eq!(
        CoocCounts::count_units(&uc, CountMode::Binary).unwrap(),
        CoocCounts::count(&tc)
    );
}

/// Reference counter on materialised unit sentences: hash maps, per mode.
#[allow(clippy::type_complexity)]
fn reference(
    uc: &UnitCorpus,
    mode: CountMode,
) -> (
    HashMap<(u32, u32), u64>,
    HashMap<u32, u64>,
    HashMap<u32, u64>,
) {
    let (mut joint, mut fs, mut ft) = (HashMap::new(), HashMap::new(), HashMap::new());
    let (mut bs, mut bt) = (UnitBuf::default(), UnitBuf::default());
    for p in 0..uc.n_pairs() {
        let w = uc.corpus.weights[p] as u64;
        let mult = |units: &[u32]| {
            let mut m: HashMap<u32, u64> = HashMap::new();
            for &u in units {
                *m.entry(u).or_insert(0) += 1;
            }
            m
        };
        let ks = mult(uc.src_sentence(p, &mut bs).units);
        let kt = mult(uc.tgt_sentence(p, &mut bt).units);
        let marg = |k: u64| if mode == CountMode::Binary { 1 } else { k };
        for (&u, &a) in &ks {
            *fs.entry(u).or_insert(0) += w * marg(a);
            for (&v, &b) in &kt {
                let c = match mode {
                    CountMode::Binary => 1,
                    CountMode::MaxOccurrence => a.max(b),
                    CountMode::Frequency => a.min(b),
                };
                *joint.entry((u, v)).or_insert(0) += w * c;
            }
        }
        for (&v, &b) in &kt {
            *ft.entry(v).or_insert(0) += w * marg(b);
        }
    }
    (joint, fs, ft)
}

fn assert_matches_reference(uc: &UnitCorpus, mode: CountMode) {
    let cc = CoocCounts::count_units(uc, mode).unwrap();
    cc.validate().unwrap();
    assert_eq!(cc.mode(), mode);
    let (joint, fs, ft) = reference(uc, mode);
    assert_eq!(cc.nnz(), joint.len(), "{mode}");
    for (&(u, v), &c) in &joint {
        assert_eq!(cc.get(u, v) as u64, c, "{mode} c({u},{v})");
    }
    for u in 0..cc.n_src() as u32 {
        assert_eq!(
            cc.src_df[u as usize] as u64,
            fs.get(&u).copied().unwrap_or(0)
        );
    }
    for v in 0..cc.n_tgt() as u32 {
        assert_eq!(
            cc.tgt_df[v as usize] as u64,
            ft.get(&v).copied().unwrap_or(0)
        );
    }
    assert_eq!(cc.n, uc.corpus.n);
}

#[test]
fn every_mode_matches_the_reference_on_bpe_units() {
    let tc = synthetic(1500, 11);
    for boundary in [Boundary::Marked, Boundary::Merged] {
        let (s, t) = bpe_tables(&tc, 25, boundary);
        let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
        for mode in CountMode::ALL {
            assert_matches_reference(&uc, mode);
        }
    }
}

/// Pair 1: `a a b` / `x x x` (weight 1). Pair 2: `a` / `x y` (weight 2, a duplicated line).
/// k: pair 1 a:2 b:1 x:3; pair 2 a:1 x:1 y:1.
#[test]
fn hand_computed_modes() {
    let tc = corpus(&["a a b", "a", "a"], &["x x x", "x y", "x y"]);
    let (s, t) = identity_tables(&tc);
    let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
    let id = |side: &swa_common::corpus::Vocab, w: &str| side.get(w.as_bytes());
    let (sv, tv) = (&tc.corpus.src_vocab, &tc.corpus.tgt_vocab);
    let (a, b, x, y) = (id(sv, "a"), id(sv, "b"), id(tv, "x"), id(tv, "y"));
    let get = |m: CountMode| {
        let cc = CoocCounts::count_units(&uc, m).unwrap();
        (
            [cc.get(a, x), cc.get(a, y), cc.get(b, x), cc.get(b, y)],
            [cc.src_df[a as usize], cc.src_df[b as usize]],
            [cc.tgt_df[x as usize], cc.tgt_df[y as usize]],
        )
    };
    // Binary: c(a,x) = 1 + 2, c(a,y) = 2, c(b,x) = 1; c_a = 3, c_b = 1, c_x = 3, c_y = 2.
    assert_eq!(get(CountMode::Binary), ([3, 2, 1, 0], [3, 1], [3, 2]));
    // MaxOccurrence: c(a,x) = max(2,3) + 2·max(1,1) = 5, c(a,y) = 2, c(b,x) = max(1,3) = 3;
    // token marginals f_a = 2 + 2, f_b = 1, f_x = 3 + 2, f_y = 2.
    assert_eq!(
        get(CountMode::MaxOccurrence),
        ([5, 2, 3, 0], [4, 1], [5, 2])
    );
    // Frequency: c(a,x) = min(2,3) + 2·min(1,1) = 4, c(a,y) = 2, c(b,x) = min(1,3) = 1.
    assert_eq!(get(CountMode::Frequency), ([4, 2, 1, 0], [4, 1], [5, 2]));
    // token Dice on Frequency counts: 2·4 / (4 + 5)
    let lex = Lexicon::try_with_metric(
        CoocCounts::count_units(&uc, CountMode::Frequency).unwrap(),
        Metric::Dice,
    )
    .unwrap();
    assert!((lex.score(a, x) - 8.0 / 9.0).abs() < 1e-6);
}

#[test]
fn metrics_without_a_contingency_table_are_refused() {
    let tc = synthetic(200, 5);
    let (s, t) = bpe_tables(&tc, 10, Boundary::Marked);
    let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
    let freq = CoocCounts::count_units(&uc, CountMode::Frequency).unwrap();
    let maxo = CoocCounts::count_units(&uc, CountMode::MaxOccurrence).unwrap();
    for m in Metric::ALL {
        assert_eq!(
            Lexicon::try_with_metric(freq.clone(), m).is_ok(),
            m == Metric::Dice,
            "{m} on frequency counts"
        );
        assert!(Lexicon::try_with_metric(maxo.clone(), m).is_err(), "{m}");
    }
    let e = Lexicon::try_with_metric(freq.clone(), Metric::Mi).unwrap_err();
    assert!(e.contains("undefined"), "{e}");
    assert!(freq.contingency(2, 2).is_err());
    // different modes never share a fingerprint
    let bin = CoocCounts::count_units(&uc, CountMode::Binary).unwrap();
    assert_ne!(bin.fingerprint(), freq.fingerprint());
    assert_ne!(maxo.fingerprint(), freq.fingerprint());
}

#[test]
#[should_panic(expected = "undefined")]
fn materialize_panics_on_an_invalid_combination() {
    let tc = synthetic(50, 1);
    let (s, t) = identity_tables(&tc);
    let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
    let mut l = Lexicon::new(CoocCounts::count_units(&uc, CountMode::Frequency).unwrap());
    l.materialize(Metric::Mi);
}

#[test]
fn unit_counting_is_identical_at_any_thread_count() {
    let tc = synthetic(4000, 21);
    let (s, t) = bpe_tables(&tc, 40, Boundary::Marked);
    let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
    for mode in CountMode::ALL {
        let runs: Vec<CoocCounts> = [1, 3, 8]
            .iter()
            .map(|&k| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .unwrap()
                    .install(|| CoocCounts::count_units(&uc, mode).unwrap())
            })
            .collect();
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
    }
}

#[test]
fn tables_must_match_the_corpus() {
    let tc = synthetic(100, 2);
    let other = synthetic(100, 3);
    let (s, _) = identity_tables(&tc);
    let (_, t2) = identity_tables(&other);
    let (_, t) = identity_tables(&tc);
    assert!(UnitCorpus::new(&tc, &s, &t).is_ok());
    if t2.n_words() != t.n_words() {
        assert!(UnitCorpus::new(&tc, &s, &t2).is_err());
    }
    // a source table on the target side
    if s.n_words() != t.n_words() {
        assert!(UnitCorpus::new(&tc, &t, &s).is_err());
    }
}

#[test]
fn bpe_segmenter_name_and_units() {
    let tc = synthetic(300, 4);
    let v = &tc.corpus.src_vocab;
    let (m, st) = BpeModel::train_vocab(
        v,
        &BpeOptions {
            merges: 30,
            ..BpeOptions::default()
        },
    );
    assert_eq!(m.name(), "bpe:30");
    assert_eq!(st.merges, 30);
    let t = SegmentationTable::build(v, &m);
    assert_eq!(t.units().len(), m.unit_vocab().len());
    // unit frequencies are token frequencies: Σ over units = Σ over words of freq × pieces
    let total_units: u64 = t.units().ids().map(|u| t.units().freq(u)).sum();
    let expect: u64 = v.ids().map(|w| v.freq(w) * t.pieces(w).len() as u64).sum();
    assert_eq!(total_units, expect);
}

fn line(words: &[u32], prefix: &str) -> String {
    words
        .iter()
        .map(|k| format!("{prefix}{k}"))
        .collect::<Vec<_>>()
        .join(" ")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    /// Every mode equals the reference counter on random corpora and random BPE tables, and the
    /// identity table equals word counting.
    #[test]
    fn units_match_reference_counter(
        pairs in prop::collection::vec(
            (prop::collection::vec(0u32..15, 0..8), prop::collection::vec(0u32..15, 0..8)),
            1..40,
        ),
        merges in 0usize..20,
        marked in any::<bool>(),
    ) {
        let src: Vec<String> = pairs.iter().map(|(s, _)| line(s, "þa")).collect();
        let tgt: Vec<String> = pairs.iter().map(|(_, t)| line(t, "ta")).collect();
        let s: Vec<&str> = src.iter().map(|x| x.as_str()).collect();
        let t: Vec<&str> = tgt.iter().map(|x| x.as_str()).collect();
        if let Ok(tc) = TrainingCorpus::from_lines(&s, &t, &ReadOptions::default()) {
            let (a, b) = identity_tables(&tc);
            let uc = UnitCorpus::new(&tc, &a, &b).unwrap();
            prop_assert_eq!(CoocCounts::count_units(&uc, CountMode::Binary).unwrap(), CoocCounts::count(&tc));
            let boundary = if marked { Boundary::Marked } else { Boundary::Merged };
            let (a, b) = bpe_tables(&tc, merges, boundary);
            let uc = UnitCorpus::new(&tc, &a, &b).unwrap();
            for mode in CountMode::ALL {
                assert_matches_reference(&uc, mode);
            }
        }
    }
}

/// Tables from the experimental segmenters: unigram (a partition) and character n-grams
/// (overlapping, Architecture B only).
fn experimental_tables(tc: &TrainingCorpus) -> Vec<(SegmentationTable, SegmentationTable)> {
    let (sv, tv) = (&tc.corpus.src_vocab, &tc.corpus.tgt_vocab);
    let uo = UnigramOptions {
        size: 60,
        min_freq: 1,
        ..UnigramOptions::default()
    };
    let co = ChargramOptions {
        min_freq: 1,
        ..ChargramOptions::default()
    };
    vec![
        (
            SegmentationTable::build(sv, &UnigramModel::train_vocab(sv, &uo).0),
            SegmentationTable::build(tv, &UnigramModel::train_vocab(tv, &uo).0),
        ),
        (
            SegmentationTable::build(sv, &ChargramModel::train_vocab(sv, &co).0),
            SegmentationTable::build(tv, &ChargramModel::train_vocab(tv, &co).0),
        ),
    ]
}

#[test]
fn every_mode_matches_the_reference_on_unigram_and_chargram_units() {
    let tc = synthetic(1200, 31);
    for (s, t) in experimental_tables(&tc) {
        let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
        for mode in CountMode::ALL {
            assert_matches_reference(&uc, mode);
        }
    }
}

#[test]
fn unigram_and_chargram_counting_is_identical_at_any_thread_count() {
    let tc = synthetic(3000, 41);
    for (s, t) in experimental_tables(&tc) {
        let uc = UnitCorpus::new(&tc, &s, &t).unwrap();
        let run = |k: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .unwrap()
                .install(|| CoocCounts::count_units(&uc, CountMode::Binary).unwrap())
        };
        assert_eq!(run(1), run(8));
    }
}

/// Mapping integrity: parents never decrease along a sentence; the partitioning
/// segmenter's table is accepted by the loader's validation, the overlapping one's is not.
#[test]
fn mapping_integrity_and_partition_validation() {
    let tc = synthetic(500, 51);
    let tables = experimental_tables(&tc);
    for (k, (s, _)) in tables.iter().enumerate() {
        let v = &tc.corpus.src_vocab;
        for p in 0..tc.corpus.n_pairs() {
            let mut buf = UnitBuf::default();
            let sent = s.expand(tc.corpus.pair(p).0, &mut buf);
            assert!(sent.parent.windows(2).all(|w| w[0] <= w[1]));
        }
        let rebuilt = SegmentationTable::from_parts(
            s.name().into(),
            v,
            s.units().clone(),
            s.offsets().to_vec(),
            s.all_pieces().to_vec(),
        );
        assert_eq!(rebuilt.is_ok(), k == 0, "table {k}: {rebuilt:?}");
    }
}
