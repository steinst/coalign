//! End-to-end tests of Moore's pipeline on the command line: `--solver moore`, the feedback
//! round (`--feedback`), positional relabelling (`--positional`) and the oracle.

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

/// A corpus with repeated words (so that token selection matters) and some reordering.
fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 29;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1200 {
        let n = 2 + next(14) as usize;
        let ws: Vec<u64> = (0..n).map(|_| next(25) * next(25) / 25).collect();
        let s: Vec<String> = ws.iter().map(|w| format!("s{w}")).collect();
        let mut t: Vec<String> = ws.iter().map(|w| format!("t{w}")).collect();
        if n > 3 && k % 3 == 0 {
            t.swap(1, n - 1);
        }
        if next(4) == 0 {
            t.push(format!("t{}", next(40)));
        }
        if k % 101 == 0 {
            src.push('\n');
        } else {
            src.push_str(&s.join(" "));
            src.push('\n');
        }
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

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

const LLR: [&str; 6] = ["--metric", "llr-pos", "--raw", "--llr-cutoff", "1", "-q"];

fn train_joint(
    dir: &Path,
    src: &Path,
    tgt: &Path,
    name: &str,
    threads: &str,
    extra: &[&str],
) -> String {
    let p = dir.join(name);
    let mut args = vec!["train", s(src), s(tgt), "-o", s(&p), "-t", threads];
    args.extend_from_slice(&LLR);
    args.extend_from_slice(extra);
    run(&args);
    read(&dir.join(format!("{name}.joint.pharaoh")))
}

#[test]
fn moore_and_feedback_are_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let configs: Vec<Vec<&str>> = vec![
        vec!["--solver", "moore", "--token-select", "a"],
        vec!["--solver", "moore", "--token-select", "b"],
        vec![
            "--solver",
            "moore",
            "--token-select",
            "c:20",
            "--theta",
            "1",
        ],
        vec![
            "--solver",
            "moore",
            "--feedback",
            "lpd",
            "--fb-raw",
            "--fb-theta",
            "0.1",
        ],
        vec![
            "--solver",
            "moore",
            "--token-select",
            "c:20",
            "--feedback",
            "lpd:0.5",
            "--fb-raw",
            "--fb-theta",
            "0.05",
        ],
        vec![
            "--solver",
            "greedy",
            "--feedback",
            "lp",
            "--fb-theta",
            "0.1",
            "--positional",
        ],
        vec![
            "--solver",
            "greedy",
            "--alpha",
            "0.5",
            "--tgt-fertility",
            "2",
            "--positional",
        ],
    ];
    for (k, cfg) in configs.iter().enumerate() {
        let one = train_joint(d.path(), &src, &tgt, &format!("a{k}"), "1", cfg);
        let many = train_joint(d.path(), &src, &tgt, &format!("b{k}"), "8", cfg);
        assert_eq!(one, many, "{cfg:?}");
        assert_eq!(one.lines().count(), 1200);
        assert!(
            one.lines().filter(|l| !l.is_empty()).count() > 1000,
            "{cfg:?}"
        );
    }
}

#[test]
fn max_theta_feedback_and_positional_write_every_output_identically() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    for t in ["1", "8"] {
        let p = d.path().join(format!("m{t}"));
        run(&[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&p),
            "-t",
            t,
            "-q",
            "--feedback",
            "lpd",
            "--fb-theta",
            "0.2",
            "--positional",
            "-s",
            "union",
        ]);
    }
    for o in ["fwd", "inv", "union"] {
        assert_eq!(
            read(&d.path().join(format!("m1.{o}.pharaoh"))),
            read(&d.path().join(format!("m8.{o}.pharaoh"))),
            "{o}"
        );
    }
}

#[test]
fn feedback_from_a_links_file_reproduces_train_feedback() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    let first = d.path().join("first");
    let mut args = vec![
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&first),
        "--save",
        s(&model),
        "--solver",
        "moore",
    ];
    args.extend_from_slice(&LLR);
    run(&args);
    let fb = ["--feedback", "lpd", "--fb-raw", "--fb-theta", "0.1"];
    let mut targs = vec!["--solver", "moore"];
    targs.extend_from_slice(&fb);
    let trained = train_joint(d.path(), &src, &tgt, "fb", "4", &targs);
    let links = d.path().join("first.joint.pharaoh");
    let mut aargs = vec![
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--solver",
        "moore",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ];
    aargs.extend_from_slice(&fb);
    assert_eq!(run(&aargs), trained);
    // and from a first pass run by align itself over the same text
    let mut a2 = vec!["align", s(&model), s(&src), s(&tgt), "--solver", "moore"];
    a2.extend_from_slice(&LLR);
    a2.extend_from_slice(&fb);
    assert_eq!(run(&a2), trained);
    // LPd with d = 0 is LP
    let k = aargs.len() - 4;
    let mut lp = aargs.clone();
    lp[k] = "lp";
    let mut lpd0 = aargs.clone();
    lpd0[k] = "lpd:0";
    assert_eq!(run(&lp), run(&lpd0));
    // the candidates command ranks the same LPd lexicon
    let cand = run(&[
        "candidates",
        s(&model),
        s(&src),
        s(&tgt),
        "--strategy",
        "row:1",
        "--feedback",
        "lpd",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ]);
    assert_eq!(cand.lines().count(), 1200);
    // --scores writes that matrix: identical at any thread count, its row maxima are the
    // row:1 candidates (ties to the lower index), and raw differs from 2D-normalised.
    let scores = |raw: bool, t: &str| {
        let mut a = vec![
            "candidates",
            s(&model),
            s(&src),
            s(&tgt),
            "--scores",
            "--feedback",
            "lpd",
            "--feedback-links",
            s(&links),
            "--feedback-corpus",
            s(&src),
            s(&tgt),
            "-t",
            t,
        ];
        if raw {
            a.push("--raw");
        }
        run(&a)
    };
    let sc = scores(false, "1");
    assert_eq!(sc, scores(false, "8"));
    assert_ne!(sc, scores(true, "1"));
    assert_eq!(sc.lines().count(), 1200);
    for (sl, cl) in sc.lines().zip(cand.lines()) {
        let mut best: std::collections::BTreeMap<u32, (u32, f32)> = Default::default();
        for cell in sl.split_whitespace() {
            let (ij, x) = cell.split_once(':').unwrap();
            let (i, j) = ij.split_once('-').unwrap();
            let (i, j, x): (u32, u32, f32) =
                (i.parse().unwrap(), j.parse().unwrap(), x.parse().unwrap());
            assert!(x > 0.0);
            let e = best.entry(i).or_insert((j, x));
            if x > e.1 {
                *e = (j, x);
            }
        }
        let want: Vec<String> = best.iter().map(|(i, (j, _))| format!("{i}-{j}")).collect();
        assert_eq!(cl.split_whitespace().collect::<Vec<_>>(), want, "{sl}");
    }
}

#[test]
fn oracle_selection_reads_gold() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    // gold for the first 3 lines: the diagonal (where the corpus is not swapped)
    let srcs = read(&src);
    let mut gold = String::new();
    for (k, line) in srcs.lines().take(3).enumerate() {
        gold.push_str(&format!("{} 0 0 S\n", k + 1));
        for i in 0..line.split_whitespace().count() {
            gold.push_str(&format!("{} {} {} S\n", k + 1, i + 1, i + 1));
        }
    }
    let g = d.path().join("gold.txt");
    std::fs::write(&g, gold).unwrap();
    let mut args = vec![
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--solver",
        "moore",
        "--token-select",
        "oracle",
        "--oracle",
        s(&g),
    ];
    args.extend_from_slice(&LLR);
    let out = run(&args);
    assert_eq!(out.lines().count(), 1200);
    let e = fails(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--solver",
        "moore",
        "--token-select",
        "oracle",
    ]);
    assert!(e.contains("--oracle"), "{e}");
}

/// B8: an oracle offset that puts a gold sentence beyond the corpus is an error naming the
/// sentence and the line, not a panic (exit 101), on `train` and `align`.
#[test]
fn oracle_offset_beyond_the_corpus_is_an_error() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = (d.path().join("c.src"), d.path().join("c.tgt"));
    std::fs::write(&src, "a b\nc d\ne f\n").unwrap();
    std::fs::write(&tgt, "x y\nz w\nu v\n").unwrap();
    let g = d.path().join("gold.txt");
    std::fs::write(&g, "one 1 1 S\n").unwrap();
    let model = d.path().join("m.bin");
    let prefix = d.path().join("out");
    for offset in ["3", "18446744073709551615"] {
        let out = Command::new(BIN)
            .args([
                "train",
                s(&src),
                s(&tgt),
                "-o",
                s(&prefix),
                "--solver",
                "moore",
            ])
            .args(["--token-select", "oracle", "--oracle", s(&g)])
            .args(["--oracle-offset", offset, "--save", s(&model), "-q"])
            .output()
            .unwrap();
        let e = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "train offset {offset}: {e}");
        assert!(e.contains("sentence one") && e.contains("beyond"), "{e}");
    }
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    let out = Command::new(BIN)
        .args(["align", s(&model), s(&src), s(&tgt), "--solver", "moore"])
        .args([
            "--token-select",
            "oracle",
            "--oracle",
            s(&g),
            "--oracle-offset",
            "3",
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "align: {e}");
    assert!(e.contains("sentence one") && e.contains("beyond"), "{e}");
    // in range still works
    let ok = Command::new(BIN)
        .args(["align", s(&model), s(&src), s(&tgt), "--solver", "moore"])
        .args([
            "--token-select",
            "oracle",
            "--oracle",
            s(&g),
            "--oracle-offset",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
}

#[test]
fn moore_runs_at_unit_level_and_on_hybrid_evidence() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "--save",
        s(&model),
        "-g",
        "bpe:50",
        "-q",
    ]);
    for extra in [
        vec!["--projection", "any-link"],
        vec!["--hybrid", "const:0.5"],
        vec![
            "--hybrid",
            "const:0.5",
            "--feedback",
            "lpd",
            "--fb-theta",
            "0.1",
        ],
    ] {
        let mut a = vec![
            "align",
            s(&model),
            s(&src),
            s(&tgt),
            "-q",
            "-g",
            "bpe:50",
            "--solver",
            "moore",
            "--theta",
            "0.05",
        ];
        a.extend_from_slice(&extra);
        let one = run(&[a.clone(), vec!["-t", "1"]].concat());
        let many = run(&[a, vec!["-t", "8"]].concat());
        assert_eq!(one, many, "{extra:?}");
        assert!(
            one.lines().filter(|l| !l.is_empty()).count() > 1000,
            "{extra:?}"
        );
    }
}

#[test]
fn option_errors() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let o = d.path().join("x");
    let e = fails(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "--token-select",
        "b",
    ]);
    assert!(e.contains("--solver moore"), "{e}");
    let e = fails(&["train", s(&src), s(&tgt), "-o", s(&o), "--fb-theta", "0.1"]);
    assert!(e.contains("--feedback"), "{e}");
    let e = fails(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "--feedback",
        "lpd",
        "--fb-theta",
        "0.1,0.2",
    ]);
    assert!(e.contains("one --fb-theta"), "{e}");
    let e = fails(&["train", s(&src), s(&tgt), "-o", s(&o), "--feedback", "llr"]);
    assert!(e.contains("feedback score"), "{e}");
    // --alpha is fine when only the second pass is greedy
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "-q",
        "--feedback",
        "lpd",
        "--fb-solver",
        "greedy",
        "--alpha",
        "0.5",
    ]);
}
