//! Regression tests for the pre-release review findings B1, B3, B7,
//! through the public Rust API.

use std::sync::{Arc, Barrier};

use coalign::cooc::CountMode;
use coalign::input::TrainingCorpus;
use coalign::model_io::Model;
use coalign::segment::{Boundary, BpeOptions, GranularitySpec, Segmenter, UnitSpec};
use coalign::units::Granularity;
use swa_common::corpus::ReadOptions;

fn corpus(src: &[&str], tgt: &[&str]) -> TrainingCorpus {
    TrainingCorpus::from_lines(src, tgt, &ReadOptions::default()).unwrap()
}

fn bpe_options() -> BpeOptions {
    BpeOptions {
        merges: 6,
        min_freq: 1,
        boundary: Boundary::Marked,
    }
}

fn granularity(tc: &TrainingCorpus, spec: &str) -> Granularity {
    let spec: UnitSpec = spec.parse().unwrap();
    Granularity::train_sides(tc, spec, &bpe_options(), CountMode::Binary)
        .unwrap()
        .0
}

fn assert_same_granularity(a: &Granularity, b: &Granularity) {
    assert_eq!(a.name(), b.name());
    assert!(a.src == b.src && a.tgt == b.tgt);
    assert_eq!(a.counts, b.counts);
    for w in ["a", "b", "c", "x", "y", "z", "abc", "zzzz", "unseen", "öé"] {
        for (p, q) in [
            (&a.src_segmenter, &b.src_segmenter),
            (&a.tgt_segmenter, &b.tgt_segmenter),
        ] {
            let (mut u, mut v) = (Vec::new(), Vec::new());
            p.segment(w.as_bytes(), &mut u);
            q.segment(w.as_bytes(), &mut v);
            assert_eq!(u, v, "segmentation of {w:?} differs after reload");
        }
    }
}

/// B1: the sides' segmenter parameters differ; the model must reload and segment like before.
#[test]
fn asymmetric_granularities_survive_save_and_load() {
    let tc = corpus(&["a b", "c"], &["x y", "z"]);
    let dir = tempfile::tempdir().unwrap();
    for spec in [
        "bpe:2/bpe:3",
        "bpe:2/chargram:2-3",
        "chargram:2-3/bpe:2",
        "unigram:8/bpe:3",
        "identity/bpe:4",
        "bpe:4/identity",
        "chargram:2-3/chargram:3",
        "bpe:2",
    ] {
        let mut m = Model::train(&tc, &ReadOptions::default());
        m.add_granularity(granularity(&tc, spec)).unwrap();
        let path = dir.path().join("m.coal");
        m.save(&path).unwrap();
        let back = Model::load(&path).unwrap_or_else(|e| panic!("{spec}: reload failed: {e}"));
        assert_same_granularity(&m.granularities[0], &back.granularities[0]);
        // saving the reloaded model gives the same bytes
        let (mut x, mut y) = (Vec::new(), Vec::new());
        m.write_to(&mut x).unwrap();
        back.write_to(&mut y).unwrap();
        assert!(x == y, "{spec}: re-saved bytes differ");
    }
}

/// B1: a file written before per-side parameters existed (one shared set, no `tgt_*` keys)
/// still loads, with each side's `requested` recovered from the granularity name.
#[test]
fn asymmetric_files_without_per_side_keys_are_recovered_from_the_name() {
    let tc = corpus(&["a b", "c"], &["x y", "z"]);
    for spec in ["bpe:2/bpe:3", "bpe:2/chargram:2-3"] {
        let mut m = Model::train(&tc, &ReadOptions::default());
        m.add_granularity(granularity(&tc, spec)).unwrap();
        let mut bytes = Vec::new();
        m.write_to(&mut bytes).unwrap();
        // Rewrite the granularity header the way an earlier version wrote it.
        let at = bytes
            .windows(9)
            .position(|w| w == b"{\"name\":\"")
            .expect("granularity header");
        let len = u64::from_le_bytes(bytes[at - 8..at].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&bytes[at..at + len])
            .unwrap()
            .to_string();
        // Earlier versions wrote one set of parameters (the first BPE side's, here the source
        // side's) and no `tgt_*` keys.
        let old = match json.find(",\"tgt_boundary\"") {
            Some(i) => {
                let k = json.find("\"tgt_requested\":").unwrap();
                let j = json[k..].find([',', '}']).unwrap() + k;
                format!("{}{}", &json[..i], &json[j..])
            }
            None => json.clone(),
        };
        assert!(
            !old.contains("tgt_requested")
                && old.contains("tgt_kind") == (json.contains("tgt_kind"))
        );
        let pad_old = (8 - len % 8) % 8;
        let pad_new = (8 - old.len() % 8) % 8;
        let mut out = bytes[..at - 8].to_vec();
        out.extend_from_slice(&(old.len() as u64).to_le_bytes());
        out.extend_from_slice(old.as_bytes());
        out.extend(std::iter::repeat_n(0u8, pad_new));
        out.extend_from_slice(&bytes[at + len + pad_old..]);
        let back = Model::from_bytes(&out)
            .unwrap_or_else(|e| panic!("{spec}: old-style file did not load: {e}"));
        assert_same_granularity(&m.granularities[0], &back.granularities[0]);
    }
}

/// B3: several writers saving to one destination all succeed and leave one complete model.
#[test]
fn concurrent_saves_to_one_path_all_succeed() {
    let tc = corpus(
        &["a b c d e f", "c d", "e f g h", "a h"],
        &["x y z w", "z w", "v u t s", "x s"],
    );
    let mut m = Model::train(&tc, &ReadOptions::default());
    m.add_granularity(granularity(&tc, "bpe:4")).unwrap();
    let m = Arc::new(m);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.coal");
    let n = 8;
    let barrier = Arc::new(Barrier::new(n));
    let handles: Vec<_> = (0..n)
        .map(|_| {
            let (m, b, p) = (m.clone(), barrier.clone(), path.clone());
            std::thread::spawn(move || {
                b.wait();
                m.save(&p)
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap().expect("a concurrent save failed");
    }
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, vec![std::ffi::OsString::from("m.coal")], "{names:?}");
    let back = Model::load(&path).unwrap();
    assert_same_granularity(&m.granularities[0], &back.granularities[0]);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    m.write_to(&mut x).unwrap();
    back.write_to(&mut y).unwrap();
    assert!(x == y);
}

/// B7: a table built over other words is refused even when the vocabulary lengths and the
/// encoded-corpus fingerprints are equal.
#[test]
fn granularity_over_different_words_of_equal_length_is_refused() {
    let a = corpus(&["ab", "cd"], &["xy", "zw"]);
    let b = corpus(&["ef", "gh"], &["rs", "tu"]);
    assert_eq!(
        a.corpus.fingerprint(),
        b.corpus.fingerprint(),
        "the two corpora encode to the same ids"
    );
    let mut m = Model::train(&a, &ReadOptions::default());
    let g = Granularity::train(
        &b,
        GranularitySpec::Bpe { merges: 2 },
        &bpe_options(),
        CountMode::Binary,
    )
    .unwrap()
    .0;
    assert!(m.add_granularity(g).is_err());
    // the matching table is still accepted
    let ok = Granularity::train(
        &a,
        GranularitySpec::Bpe { merges: 2 },
        &bpe_options(),
        CountMode::Binary,
    )
    .unwrap()
    .0;
    m.add_granularity(ok).unwrap();
}
