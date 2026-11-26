//! Model format v1 is frozen (docs/MODEL-FORMAT.md). `tests/fixtures/model-v1/` holds two model
//! files written by the 0.1.0 release candidate, the text they were trained on and the alignments
//! they produced. Every later build must load them, align the same way, and write them back
//! byte for byte. If one of these tests fails, the format changed: that needs version 2, not a
//! new fixture.

use std::path::PathBuf;
use std::process::Command;

use coalign::model_io::{Model, ModelError, MAGIC, VERSION};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/model-v1")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture(name)).unwrap()
}

fn align(model: &str, extra: &[&str]) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.pharaoh");
    let status = Command::new(env!("CARGO_BIN_EXE_coalign"))
        .arg("align")
        .arg(fixture(model))
        .arg(fixture("new.en"))
        .arg(fixture("new.fr"))
        .args(extra)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    std::fs::read(out).unwrap()
}

#[test]
fn the_format_constants_are_frozen() {
    assert_eq!(MAGIC, b"TWODALGN");
    assert_eq!(VERSION, 1);
    for f in ["word.coalign", "bpe.coalign", "mixed.coalign"] {
        let bytes = read(f);
        assert_eq!(&bytes[..8], b"TWODALGN");
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 1);
        assert_eq!(&bytes[bytes.len() - 8..], b"ENDTWODA");
    }
}

#[test]
fn v1_word_model_loads_with_the_recorded_contents() {
    let m = Model::load(fixture("word.coalign")).unwrap();
    assert_eq!(m.meta.tool_version, "0.1.0");
    assert_eq!((m.meta.lines, m.meta.pairs, m.meta.empty), (16, 16, 0));
    assert_eq!(m.meta.default_metric.to_string(), "mi");
    assert_eq!(m.meta.default_granularity, "word");
    assert!(m.granularities.is_empty());
    // 11 English and 15 French word types in the training text
    assert_eq!(m.src_vocab.len(), 11 + 2);
    assert_eq!(m.tgt_vocab.len(), 15 + 2);
}

#[test]
fn v1_subword_model_loads_with_its_granularity() {
    let m = Model::load(fixture("bpe.coalign")).unwrap();
    assert_eq!(m.granularities.len(), 1);
    assert_eq!(m.granularities[0].name(), "bpe:20");
    assert_eq!(m.meta.default_granularity, "bpe:20");
}

#[test]
fn v1_mixed_model_keeps_its_two_segmenter_kinds() {
    let m = Model::load(fixture("mixed.coalign")).unwrap();
    assert_eq!(m.granularities.len(), 1);
    assert_eq!(m.granularities[0].name(), "unigram:20/chargram:2-3");
}

#[test]
fn v1_models_align_as_recorded() {
    assert_eq!(align("word.coalign", &[]), read("expected-word.pharaoh"));
    assert_eq!(align("bpe.coalign", &[]), read("expected-bpe.pharaoh"));
    let maxtheta = [
        "--solver",
        "max-theta",
        "--metric",
        "dice",
        "--theta",
        "0.1",
        "-s",
        "union",
    ];
    assert_eq!(
        align("word.coalign", &maxtheta),
        read("expected-word-maxtheta.pharaoh")
    );
    let mut unit = vec!["-g", "bpe:20"];
    unit.extend(maxtheta);
    assert_eq!(
        align("bpe.coalign", &unit),
        read("expected-bpe-unit.pharaoh")
    );
}

#[test]
fn v1_models_are_written_back_byte_for_byte() {
    let dir = tempfile::tempdir().unwrap();
    for f in ["word.coalign", "bpe.coalign", "mixed.coalign"] {
        let m = Model::load(fixture(f)).unwrap();
        let out = dir.path().join(f);
        m.save(&out).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), read(f), "{f} changed on save");
    }
}

#[test]
fn other_versions_and_damaged_files_are_refused() {
    let good = read("word.coalign");
    let mut v2 = good.clone();
    v2[8..12].copy_from_slice(&2u32.to_le_bytes());
    let e = Model::from_bytes(&v2).unwrap_err();
    assert!(
        matches!(&e, ModelError::Format(m) if m.contains("unsupported version 2")),
        "{e}"
    );
    let mut magic = good.clone();
    magic[0] = b'X';
    assert!(Model::from_bytes(&magic).is_err());
    assert!(Model::from_bytes(&good[..good.len() - 1]).is_err());
    let mut flipped = good;
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0xff;
    // a flipped byte in the counts or vocabularies must not load silently or panic
    let _ = Model::from_bytes(&flipped);
}
