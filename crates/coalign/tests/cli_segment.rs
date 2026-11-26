//! Command line: `segment train|apply` and `count --granularity`.

use std::path::{Path, PathBuf};
use std::process::Command;

use coalign::model_io::Model;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 5;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let stems = ["hest", "þróun", "hugbúnað", "æðar", "kött", "land", "fugl"];
    let ends = ["", "ur", "ar", "a", "um", "inu", "s"];
    let (mut src, mut tgt) = (String::new(), String::new());
    for _ in 0..800 {
        let n = 1 + next(10) as usize;
        let s: Vec<String> = (0..n)
            .map(|_| format!("{}{}", stems[next(7) as usize], ends[next(7) as usize]))
            .collect();
        let t: Vec<String> = (0..n).map(|_| format!("w{}", next(40))).collect();
        src.push_str(&s.join(" "));
        src.push('\n');
        tgt.push_str(&t.join(" "));
        tgt.push('\n');
    }
    let (a, b) = (dir.join("c.is"), dir.join("c.en"));
    std::fs::write(&a, src).unwrap();
    std::fs::write(&b, tgt).unwrap();
    (a, b)
}

fn run(args: &[&str]) -> String {
    let out = Command::new(BIN).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn field<'a>(out: &'a str, key: &str) -> &'a str {
    out.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}\t")))
        .unwrap_or_else(|| panic!("no {key} in\n{out}"))
        .split('\t')
        .next()
        .unwrap()
}

#[test]
fn segment_train_and_apply_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(dir.path());
    let prefix = dir.path().join("codes");
    run(&[
        "segment",
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&prefix),
        "-n",
        "50",
    ]);
    let codes = dir.path().join("codes.src.bpe");
    assert!(std::fs::read(&codes)
        .unwrap()
        .starts_with(b"#coalign-bpe 1\n"));
    let out = dir.path().join("seg.txt");
    run(&[
        "segment",
        "apply",
        s(&codes),
        s(&src),
        "-o",
        s(&out),
        "-t",
        "3",
    ]);
    let seg = std::fs::read_to_string(&out).unwrap();
    let orig = std::fs::read_to_string(&src).unwrap();
    assert_eq!(seg.lines().count(), orig.lines().count());
    let mut split = false;
    for (a, b) in seg.lines().zip(orig.lines()) {
        split |= a.split(' ').count() > b.split(' ').count();
        let back = a.replace(' ', "").replace('▁', " ");
        assert_eq!(back.trim_start(), b);
    }
    assert!(split, "50 merges leave some words in several pieces");
    // deterministic: training again gives the same file
    let p2 = dir.path().join("again");
    run(&[
        "segment",
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p2),
        "-n",
        "50",
    ]);
    assert_eq!(
        std::fs::read(&codes).unwrap(),
        std::fs::read(dir.path().join("again.src.bpe")).unwrap()
    );
}

#[test]
fn count_identity_equals_words_and_bpe_is_thread_independent() {
    let dir = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(dir.path());
    let words = run(&["count", s(&src), s(&tgt)]);
    let ident = run(&["count", s(&src), s(&tgt), "-g", "identity"]);
    assert_eq!(field(&words, "fingerprint"), field(&ident, "fingerprint"));
    assert_eq!(field(&ident, "phi"), "src 1.0000");
    let one = run(&["count", s(&src), s(&tgt), "-g", "bpe:40", "-t", "1"]);
    let many = run(&["count", s(&src), s(&tgt), "-g", "bpe:40", "-t", "6"]);
    assert_eq!(field(&one, "fingerprint"), field(&many, "fingerprint"));
    assert_ne!(field(&one, "fingerprint"), field(&words, "fingerprint"));
    let freq = run(&[
        "count",
        s(&src),
        s(&tgt),
        "-g",
        "bpe:40",
        "--count-mode",
        "frequency",
    ]);
    assert_eq!(field(&freq, "count_mode"), "frequency");
    // words are always counted in binary mode
    let out = Command::new(BIN)
        .args(["count", s(&src), s(&tgt), "--count-mode", "frequency"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn count_save_writes_a_model_with_the_granularity() {
    let dir = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(dir.path());
    let m = dir.path().join("m.coal");
    let out = run(&[
        "count",
        s(&src),
        s(&tgt),
        "-g",
        "bpe:30",
        "--boundary",
        "merged",
        "--save",
        s(&m),
    ]);
    let model = Model::load(&m).unwrap();
    assert_eq!(model.granularities.len(), 1);
    let g = &model.granularities[0];
    assert_eq!(g.name(), "bpe:30");
    assert_eq!(
        format!("{:016x}", g.counts.fingerprint()),
        field(&out, "fingerprint")
    );
    // the saved model still aligns at word level
    let o = run(&["align", s(&m), s(&src), s(&tgt), "-q"]);
    assert_eq!(o.lines().count(), 800);
}
