//! End-to-end tests of span units (`spans learn`, `spans apply`, `align --spans`,
//! `spans.rs`): identical output at any thread count for every solver and filter, span
//! resolution without candidates equal to the plain run, merged text that splits back into the
//! input, and the option errors.

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

/// A corpus with recurring two-word phrases on the source side that translate as one target
/// word (`s1 s2` → `t12`), so that span links have something to find.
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
        let n = 2 + next(10) as usize;
        let mut s: Vec<String> = Vec::new();
        let mut t: Vec<String> = Vec::new();
        for _ in 0..n {
            let w = next(30) * next(30) / 30;
            if w % 7 == 0 {
                s.push(format!("s{w}"));
                s.push(format!("p{w}"));
                t.push(format!("t{w}x"));
            } else {
                s.push(format!("s{w}"));
                t.push(format!("t{w}"));
            }
        }
        if k % 3 == 0 && t.len() > 2 {
            t.swap(0, 1);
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

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

const MOORE: [&str; 7] = [
    "--solver",
    "moore",
    "--metric",
    "llr-pos",
    "--raw",
    "--llr-cutoff",
    "1",
];

/// A model trained with Moore's first pass, and its links over the corpus.
fn model(dir: &Path, src: &Path, tgt: &Path, name: &str) -> (PathBuf, PathBuf) {
    let m = dir.join(format!("{name}.bin"));
    let first = dir.join(name);
    let mut args = vec![
        "train",
        s(src),
        s(tgt),
        "-o",
        s(&first),
        "--save",
        s(&m),
        "-q",
    ];
    args.extend_from_slice(&MOORE);
    run(&args);
    (m, dir.join(format!("{name}.joint.pharaoh")))
}

#[test]
fn learn_and_apply_are_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (_, links) = model(d.path(), &src, &tgt, "w");
    for filters in [
        vec![],
        vec!["--npmi", "0.2"],
        vec!["--npmi", "0.1", "--entropy", "1"],
        vec!["--link-rate", "0.3", "--links", s(&links)],
    ] {
        let mut outs = Vec::new();
        for t in ["1", "4", "8"] {
            let pre = d.path().join(format!("m{t}"));
            let mut args = vec![
                "spans",
                "learn",
                s(&src),
                s(&tgt),
                "-o",
                s(&pre),
                "-n",
                "40,20",
                "--batch",
                "7",
                "-q",
                "-t",
                t,
            ];
            args.extend_from_slice(&filters);
            run(&args);
            let out = d.path().join(format!("a{t}"));
            run(&[
                "spans",
                "apply",
                s(&pre),
                s(&src),
                s(&tgt),
                "-o",
                s(&out),
                "-t",
                t,
            ]);
            let m = |side: &str| read(&d.path().join(format!("m{t}.{side}.merges")));
            let a = |side: &str| read(&d.path().join(format!("a{t}.{side}")));
            outs.push((m("src"), m("tgt"), a("src"), a("tgt")));
        }
        assert_eq!(outs[0], outs[1], "{filters:?}");
        assert_eq!(outs[0], outs[2], "{filters:?}");
        let (ms, mt, a, b) = &outs[0];
        assert!(ms.lines().count() > 1, "{filters:?}: no source merges");
        assert!(mt.lines().count() <= 21);
        // The merged text splits back into the input.
        let back = |x: &str| x.replace('\u{203F}', " ");
        assert_eq!(back(a), read(&src), "{filters:?}");
        assert_eq!(back(b), read(&tgt), "{filters:?}");
    }
    // Bad options.
    let pre = d.path().join("bad");
    fails(&[
        "spans",
        "learn",
        s(&src),
        s(&tgt),
        "-o",
        s(&pre),
        "-n",
        "1,2,3",
    ]);
    fails(&[
        "spans",
        "learn",
        s(&src),
        s(&tgt),
        "-o",
        s(&pre),
        "--link-rate",
        "0.5",
    ]);
}

/// Merges, the merged corpus, a unit-level model and its links: what `align --spans` needs.
struct Setup {
    _d: tempfile::TempDir,
    src: PathBuf,
    tgt: PathBuf,
    word: PathBuf,
    word_links: PathBuf,
    merges: PathBuf,
    unit_links: PathBuf,
}

fn setup() -> Setup {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (word, word_links) = model(d.path(), &src, &tgt, "w");
    let merges = d.path().join("sp");
    run(&[
        "spans",
        "learn",
        s(&src),
        s(&tgt),
        "-o",
        s(&merges),
        "-n",
        "30",
        "--npmi",
        "0.1",
        "-q",
    ]);
    let merged = d.path().join("mt");
    run(&[
        "spans",
        "apply",
        s(&merges),
        s(&src),
        s(&tgt),
        "-o",
        s(&merged),
    ]);
    let (msrc, mtgt) = (
        d.path().join("mt.src").to_path_buf(),
        d.path().join("mt.tgt").to_path_buf(),
    );
    let (_, unit_links) = model(d.path(), &msrc, &mtgt, "u");
    Setup {
        _d: d,
        src,
        tgt,
        word,
        word_links,
        merges,
        unit_links,
    }
}

fn fb_args(x: &Setup) -> Vec<String> {
    let mut v: Vec<String> = MOORE.iter().map(|a| a.to_string()).collect();
    v.extend(
        [
            "--feedback",
            "lpd",
            "--feedback-links",
            s(&x.word_links),
            "--feedback-corpus",
            s(&x.src),
            s(&x.tgt),
            "--fb-solver",
            "moore",
            "--fb-raw",
            "--fb-theta",
            "0.05",
            "--token-select",
            "c:0.5",
            "-q",
        ]
        .map(String::from),
    );
    v
}

#[test]
fn align_spans_is_identical_at_any_thread_count() {
    let x = setup();
    let base = fb_args(&x);
    let plain: Vec<&str> = [s(&x.word), s(&x.src), s(&x.tgt)]
        .into_iter()
        .chain(base.iter().map(String::as_str))
        .collect();
    let without = run(&[&["align"][..], &plain].concat());
    for (links, extra) in [
        (s(&x.unit_links), vec![]),
        (s(&x.word_links), vec!["--span-from-words"]),
    ] {
        for solver in ["exact", "greedy", "replicator"] {
            let mut outs = Vec::new();
            for t in ["1", "4", "8"] {
                let uo = x._d.path().join(format!("units{t}"));
                let mut args = vec!["align"];
                args.extend_from_slice(&plain);
                args.extend_from_slice(&[
                    "--spans",
                    s(&x.merges),
                    "--span-links",
                    links,
                    "--span-solver",
                    solver,
                    "--span-theta",
                    "0.05",
                    "--span-weight",
                    "1.5",
                    "--span-unit-output",
                    s(&uo),
                    "-t",
                    t,
                ]);
                args.extend_from_slice(&extra);
                outs.push((run(&args), read(&uo)));
            }
            assert_eq!(outs[0], outs[1], "{solver} {extra:?}");
            assert_eq!(outs[0], outs[2], "{solver} {extra:?}");
            // Spans were selected: the output differs from the plain run, and has links that
            // share a word.
            assert_ne!(outs[0].0, without, "{solver} {extra:?}");
            let shared = outs[0].0.lines().any(|l| {
                (0..2).any(|side| {
                    let ends: Vec<&str> = l
                        .split_whitespace()
                        .map(|x| x.split('-').nth(side).unwrap())
                        .collect();
                    let mut u = ends.clone();
                    u.sort_unstable();
                    u.dedup();
                    u.len() < ends.len()
                })
            });
            assert!(shared, "{solver} {extra:?}: no one-to-many links");
        }
    }
    // No candidate above the threshold: the plain output.
    let mut args = vec!["align"];
    args.extend_from_slice(&plain);
    args.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-theta",
        "1e9",
    ]);
    assert_eq!(run(&args), without);
}

#[test]
fn span_lists_reproduce_single_runs() {
    let x = setup();
    let base = fb_args(&x);
    let pre = x._d.path().join("all");
    let mut args: Vec<&str> = vec!["align", s(&x.word), s(&x.src), s(&x.tgt)];
    args.extend(base.iter().map(String::as_str));
    let common = args.clone();
    args.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-solver",
        "exact,replicator",
        "--span-weight",
        "0.5,2",
        "--span-theta",
        "0,0.1",
        "--write-all",
        s(&pre),
    ]);
    run(&args);
    for solver in ["exact", "replicator"] {
        for g in ["0.5", "2"] {
            for th in ["0", "0.1"] {
                let mut one = common.clone();
                one.extend_from_slice(&[
                    "--spans",
                    s(&x.merges),
                    "--span-links",
                    s(&x.unit_links),
                    "--span-solver",
                    solver,
                    "--span-weight",
                    g,
                    "--span-theta",
                    th,
                ]);
                let f = x._d.path().join(format!(
                    "all.t0.05.lpd0.9.span-{solver}-g{g}-s{th}.joint.pharaoh"
                ));
                assert_eq!(run(&one), read(&f), "{solver} {g} {th}");
            }
        }
    }
}

#[test]
fn span_option_errors() {
    let x = setup();
    let base = fb_args(&x);
    let mut args: Vec<&str> = vec!["align", s(&x.word), s(&x.src), s(&x.tgt)];
    args.extend(base.iter().map(String::as_str));
    let mut a = args.clone();
    a.extend_from_slice(&["--spans", s(&x.merges)]);
    fails(&a);
    let mut a = args.clone();
    a.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-weight",
        "1,2",
    ]);
    assert!(fails(&a).contains("--write-all"));
    let mut a = args.clone();
    a.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-weight",
        "0",
    ]);
    assert!(fails(&a).contains("span-weight"));
    let uo = x._d.path().join("uo");
    let mut a = args.clone();
    a.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-theta",
        "0,1",
        "--span-unit-output",
        s(&uo),
        "--write-all",
        s(&uo),
    ]);
    assert!(fails(&a).contains("span-unit-output"));
    // Unit links over the word positions are refused when they do not fit the units.
    let mut a = args.clone();
    a.extend_from_slice(&["--spans", s(&x.merges), "--span-links", s(&x.word_links)]);
    fails(&a);
}

#[test]
fn stemmed_spans_and_null_gate() {
    let x = setup();
    let base = fb_args(&x);
    let d = x._d.path();
    // Merges over stems; the merged stem text; a unit model on it.
    let sp = d.join("st");
    run(&[
        "spans",
        "learn",
        s(&x.src),
        s(&x.tgt),
        "-o",
        s(&sp),
        "-n",
        "30",
        "--stem",
        "first:2",
        "-q",
    ]);
    fails(&[
        "spans",
        "learn",
        s(&x.src),
        s(&x.tgt),
        "-o",
        s(&sp),
        "--stem",
        "bpe",
    ]);
    let mt = d.join("smt");
    run(&[
        "spans",
        "apply",
        s(&sp),
        s(&x.src),
        s(&x.tgt),
        "-o",
        s(&mt),
        "--stem",
        "first:2",
    ]);
    let merged = read(&d.join("smt.src"));
    assert!(merged.contains('\u{203F}'));
    assert!(
        !merged.contains("s1")
            || merged
                .split_whitespace()
                .all(|t| { t.split('\u{203F}').all(|w| w.chars().count() <= 2) })
    );
    let (_, ulinks) = model(d, &d.join("smt.src"), &d.join("smt.tgt"), "su");
    let mut common: Vec<&str> = vec!["align", s(&x.word), s(&x.src), s(&x.tgt)];
    common.extend(base.iter().map(String::as_str));
    let mut outs = Vec::new();
    for t in ["1", "4", "8"] {
        let mut a = common.clone();
        a.extend_from_slice(&[
            "--spans",
            s(&sp),
            "--span-links",
            s(&ulinks),
            "--span-stem",
            "first:2",
            "--span-solver",
            "exact",
            "--span-null",
            "0.05",
            "-t",
            t,
        ]);
        outs.push(run(&a));
    }
    assert_eq!(outs[0], outs[1]);
    assert_eq!(outs[0], outs[2]);
    // ν lists reproduce single runs; ν 0 is the run without the gate.
    let pre = d.join("nu");
    let mut a = common.clone();
    a.extend_from_slice(&[
        "--spans",
        s(&x.merges),
        "--span-links",
        s(&x.unit_links),
        "--span-null",
        "0,0.1,1e9",
        "--write-all",
        s(&pre),
    ]);
    run(&a);
    let mut plain_spans = common.clone();
    plain_spans.extend_from_slice(&["--spans", s(&x.merges), "--span-links", s(&x.unit_links)]);
    assert_eq!(
        run(&plain_spans),
        read(&d.join("nu.t0.05.lpd0.9.span-greedy-g1-s0.joint.pharaoh"))
    );
    let mut one = plain_spans.clone();
    one.extend_from_slice(&["--span-null", "0.1"]);
    assert_eq!(
        run(&one),
        read(&d.join("nu.t0.05.lpd0.9.span-greedy-g1-s0-n0.1.joint.pharaoh"))
    );
    // With an enormous ν no span claims a word the word links left unlinked: every linked
    // word of the output is linked in the plain output.
    let plain = run(&common);
    let huge = read(&d.join("nu.t0.05.lpd0.9.span-greedy-g1-s0-n1000000000.joint.pharaoh"));
    for (h, p) in huge.lines().zip(plain.lines()) {
        let ends = |l: &str, k: usize| -> std::collections::BTreeSet<String> {
            l.split_whitespace()
                .map(|x| x.split('-').nth(k).unwrap().to_string())
                .collect()
        };
        assert!(ends(h, 0).is_subset(&ends(p, 0)), "{h} / {p}");
        assert!(ends(h, 1).is_subset(&ends(p, 1)), "{h} / {p}");
    }
}
