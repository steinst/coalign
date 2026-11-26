//! The experiment options added for the word-level ablation: the E3 pruning arms
//! (`--min-cooc`, `--min-df`, `--top-partners`), the smoothed PPMI metric (`ppmi-s:K`) and
//! the E7 length-ratio caps (`--adaptive-caps`). Output must not depend on the thread count,
//! `train -o` and `align` from the saved model must agree, and each option must change
//! something on a corpus where it applies.

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 41;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1500 {
        let n = 2 + next(12) as usize;
        let ws: Vec<u64> = (0..n).map(|_| next(60) * next(60) / 60).collect();
        let s: Vec<String> = ws.iter().map(|w| format!("s{w}")).collect();
        let mut t: Vec<String> = ws.iter().map(|w| format!("t{w}")).collect();
        if k % 4 == 0 {
            // a two-word rendering of the first word: something for caps > 1 to link
            t.insert(1, format!("u{}", ws[0]));
        }
        if next(5) == 0 {
            t.push(format!("t{}", next(90)));
        }
        src.push_str(&s.join(" "));
        src.push('\n');
        tgt.push_str(&t.join(" "));
        tgt.push('\n');
    }
    let (a, b) = (dir.join("c.src"), dir.join("c.tgt"));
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

fn fails(args: &[&str]) -> String {
    let out = Command::new(BIN).args(args).output().unwrap();
    assert!(!out.status.success(), "{args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn ablation_options_are_thread_independent_and_change_the_output() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    let align = |threads: &str, extra: &[&str]| {
        let mut a = vec![
            "align",
            s(&model),
            s(&src),
            s(&tgt),
            "-t",
            threads,
            "-q",
            "--theta",
            "0.05",
        ];
        a.extend_from_slice(extra);
        run(&a)
    };
    let plain = align("1", &[]);
    let configs: Vec<Vec<&str>> = vec![
        vec!["--min-cooc", "3"],
        vec!["--min-df", "20"],
        vec!["--top-partners", "2"],
        vec!["--min-cooc", "2", "--min-df", "5", "--top-partners", "3"],
        vec!["-m", "ppmi-s:10"],
        vec![
            "--solver",
            "greedy",
            "--adaptive-caps",
            "--positional",
            "--budget",
            "1.0",
        ],
    ];
    for cfg in &configs {
        let one = align("1", cfg);
        assert_eq!(one, align("8", cfg), "{cfg:?}");
        assert_ne!(one, plain, "{cfg:?} changed nothing");
    }
    // `train -o` (the same options at training time) writes what `align` writes.
    let p = d.path().join("t");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p),
        "-q",
        "--theta",
        "0.05",
        "--top-partners",
        "2",
        "--min-cooc",
        "2",
        "-s",
        "grow-diag-final-and",
    ]);
    let written = std::fs::read_to_string(d.path().join("t.grow-diag-final-and.pharaoh")).unwrap();
    assert_eq!(
        written,
        align("4", &["--top-partners", "2", "--min-cooc", "2"])
    );
    // pruning to nothing links nothing; min-df 1 and top-partners 0 are no-ops
    assert!(align("2", &["--min-df", "1000000"])
        .lines()
        .all(|l| l.is_empty()));
    assert_eq!(align("2", &["--min-df", "1", "--top-partners", "0"]), plain);
}

#[test]
fn adaptive_caps_allow_one_to_many_only_on_the_short_side() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let out = run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&d.path().join("g")),
        "-q",
        "--solver",
        "greedy",
        "--adaptive-caps",
        "--theta",
        "0",
    ]);
    assert!(out.is_empty());
    let joint = std::fs::read_to_string(d.path().join("g.joint.pharaoh")).unwrap();
    let srcs = std::fs::read_to_string(&src).unwrap();
    let tgts = std::fs::read_to_string(&tgt).unwrap();
    let mut several = 0;
    for ((line, a), b) in joint.lines().zip(srcs.lines()).zip(tgts.lines()) {
        let (l, m) = (a.split_whitespace().count(), b.split_whitespace().count());
        let (cs, ct) = (m.div_ceil(l).max(1), l.div_ceil(m).max(1));
        let mut ns = vec![0usize; l];
        let mut nt = vec![0usize; m];
        for link in line.split_whitespace() {
            let (i, j) = link.split_once('-').unwrap();
            ns[i.parse::<usize>().unwrap()] += 1;
            nt[j.parse::<usize>().unwrap()] += 1;
        }
        assert!(ns.iter().all(|&k| k <= cs) && nt.iter().all(|&k| k <= ct));
        several += ns.iter().filter(|&&k| k > 1).count();
    }
    assert!(several > 0, "no source word took several links");
}

#[test]
fn bad_metric_and_conflicting_options_are_refused() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let o = d.path().join("o");
    let err = fails(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "-q",
        "-m",
        "ppmi-s:x",
    ]);
    assert!(err.contains("ppmi-s"), "{err}");
    let err = fails(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "-q",
        "--adaptive-caps",
    ]);
    assert!(err.contains("greedy") || err.contains("--solver"), "{err}");
}
