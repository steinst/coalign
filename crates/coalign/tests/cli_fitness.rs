//! End-to-end tests of the link-fitness terms (`align --fitness`, `fitness.rs`):
//! identical output at any thread count, on every solver and in both kinds of feedback run,
//! and the option errors.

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

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

const LLR: [&str; 6] = ["--metric", "llr-pos", "--raw", "--llr-cutoff", "1", "-q"];

const TERMS: [&str; 13] = [
    "backoff:0.5",
    "mix:0.25",
    "recip:0.5",
    "hub:1",
    "sinkhorn:5",
    "sinkhorn:3:0.25",
    "diag:4",
    "reldist:1",
    "nbr:0.25",
    "ortho:0.25",
    "ctx:0.5",
    "mdl:0.5",
    "backoff:0.5,diag:2,recip:0.25",
];

fn model(dir: &Path, src: &Path, tgt: &Path) -> (PathBuf, PathBuf) {
    let m = dir.join("m.bin");
    let first = dir.join("first");
    let mut args = vec![
        "train",
        s(src),
        s(tgt),
        "-o",
        s(&first),
        "--save",
        s(&m),
        "--solver",
        "moore",
    ];
    args.extend_from_slice(&LLR);
    run(&args);
    (m, dir.join("first.joint.pharaoh"))
}

#[test]
fn fitness_terms_are_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let moore_fb: Vec<&str> = vec![
        "--solver",
        "moore",
        "--metric",
        "llr-pos",
        "--raw",
        "--llr-cutoff",
        "1",
        "--feedback",
        "lpd",
        "--fb-raw",
        "--fb-theta",
        "0.05",
        "--token-select",
        "c:0.5",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ];
    let greedy_fb: Vec<&str> = vec![
        "--solver",
        "greedy",
        "--feedback",
        "lp",
        "--fb-theta",
        "0.1",
        "--positional",
    ];
    let base_cfgs: Vec<(&str, Vec<&str>)> = vec![("moore-links", moore_fb), ("greedy", greedy_fb)];
    for (name, cfg) in &base_cfgs {
        let mut plain = vec!["align", s(&m), s(&src), s(&tgt), "-q", "-t", "4"];
        plain.extend_from_slice(cfg);
        let without = run(&plain);
        let mut changed = 0;
        for term in TERMS {
            let out = |threads: &str| {
                let mut a = vec!["align", s(&m), s(&src), s(&tgt), "-q", "-t", threads];
                a.extend_from_slice(cfg);
                a.extend_from_slice(&["--fitness", term]);
                run(&a)
            };
            let one = out("1");
            assert_eq!(one, out("4"), "{name} {term}");
            assert_eq!(one, out("8"), "{name} {term}");
            assert_eq!(one.lines().count(), 1200);
            changed += usize::from(one != without);
        }
        assert!(
            changed >= 5,
            "{name}: only {changed} terms changed the output"
        );
    }
    // Single-pass Max-θ and threshold-all (no reldist or ctx: they need first-pass links).
    for solver in ["max-theta", "threshold-all"] {
        for term in TERMS
            .iter()
            .filter(|t| !t.contains("reldist") && !t.contains("ctx") && !t.contains("mdl"))
        {
            let out = |threads: &str| {
                run(&[
                    "align",
                    s(&m),
                    s(&src),
                    s(&tgt),
                    "-q",
                    "-t",
                    threads,
                    "--solver",
                    solver,
                    "--theta",
                    "0.1",
                    "--fitness",
                    term,
                ])
            };
            assert_eq!(out("1"), out("8"), "{solver} {term}");
        }
    }
}

#[test]
fn fitness_from_own_first_pass_matches_links_file() {
    // reldist learned from align's own first pass equals reldist learned from the same links
    // read back from a file (align's Moore first pass uses token selection A).
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, _) = model(d.path(), &src, &tgt);
    let links = d.path().join("first_a.pharaoh");
    let mut fa = vec![
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "-o",
        s(&links),
        "--solver",
        "moore",
    ];
    fa.extend_from_slice(&["--token-select", "a"]);
    fa.extend_from_slice(&LLR);
    run(&fa);
    let common = [
        "--solver",
        "moore",
        "--metric",
        "llr-pos",
        "--raw",
        "--llr-cutoff",
        "1",
        "--feedback",
        "lpd",
        "--fb-raw",
        "--fb-theta",
        "0.05",
        "--fitness",
        "reldist:1,backoff:0.5,ortho:0.1,ctx:0.25,mdl:0.25",
    ];
    let mut own = vec!["align", s(&m), s(&src), s(&tgt), "-q"];
    own.extend_from_slice(&common);
    let mut file = own.clone();
    file.extend_from_slice(&[
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ]);
    assert_eq!(run(&own), run(&file));
}

#[test]
fn tie_rule_breaks_max_theta_ties_by_position() {
    // "a a" / "x x": every cell ties. First-index ties link both source tokens to x₀ (fwd) and
    // both target tokens to a₀ (inv), a fan; the positional tie rule links a₀–x₀ and a₁–x₁.
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = (d.path().join("s"), d.path().join("t"));
    std::fs::write(&src, "a a\nb\na a b\n").unwrap();
    std::fs::write(&tgt, "x x\ny\nx x y\n").unwrap();
    let m = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&m), "-q"]);
    let al = |extra: &[&str]| {
        let mut a = vec![
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-s",
            "union",
            "--theta",
            "0",
        ];
        a.extend_from_slice(extra);
        run(&a)
    };
    // First-index ties (the published rule) fan; the default positional rule does not, and
    // neither does diag:1e-05 term on top of first-index ties.
    let first = al(&["--ties", "first"]);
    let tie = al(&["--ties", "first", "--fitness", "diag:1e-05"]);
    let default = al(&[]);
    assert_eq!(first.lines().next().unwrap(), "0-0 0-1 1-0");
    assert_eq!(tie.lines().next().unwrap(), "0-0 1-1");
    assert_eq!(default.lines().next().unwrap(), "0-0 1-1");
    assert_eq!(al(&["--ties", "positional"]), default);
}

#[test]
fn fitness_option_errors() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, _) = model(d.path(), &src, &tgt);
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "reldist:1"]);
    assert!(e.contains("first-pass links"), "{e}");
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "ctx:1"]);
    assert!(e.contains("first-pass links"), "{e}");
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "mdl:1"]);
    assert!(e.contains("first-pass links"), "{e}");
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "foo:1"]);
    assert!(e.contains("unknown fitness term"), "{e}");
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "diag"]);
    assert!(e.contains("needs a value"), "{e}");
    let e = fails(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&d.path().join("x")),
        "--fitness",
        "diag:1",
    ]);
    assert!(e.contains("for align"), "{e}");
}

#[test]
fn fb_token_select_list_reproduces_single_runs() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let base = vec![
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "-q",
        "--solver",
        "moore",
        "--feedback",
        "lpd",
        "--fb-raw",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
        "--fitness",
        "backoff:0.5",
    ];
    let prefix = d.path().join("all");
    let mut a = base.clone();
    a.extend_from_slice(&[
        "--write-all",
        s(&prefix),
        "--fb-token-select",
        "b,c:0.5",
        "--fb-theta",
        "0,0.1",
    ]);
    run(&a);
    for sel in ["b", "c:0.5"] {
        for t in ["0", "0.1"] {
            let mut one = base.clone();
            one.extend_from_slice(&["--token-select", sel, "--fb-theta", t]);
            let file = d
                .path()
                .join(format!("all.t{t}.lpd0.9.s{sel}.joint.pharaoh"));
            let got = std::fs::read_to_string(&file).unwrap();
            assert_eq!(run(&one), got, "{sel} {t}");
        }
    }
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--feedback",
        "lpd",
        "--fb-token-select",
        "c:0.5",
    ]);
    assert!(e.contains("Moore second pass"), "{e}");
}

/// A Moore token-selection C pass over the corpus (the kind of links `--signal-links` takes).
fn c_links(dir: &Path, m: &Path, src: &Path, tgt: &Path) -> PathBuf {
    let out = dir.join("c.pharaoh");
    let mut a = vec![
        "align",
        s(m),
        s(src),
        s(tgt),
        "-o",
        s(&out),
        "--solver",
        "moore",
        "--token-select",
        "c:0.5",
        "--theta",
        "0",
    ];
    a.extend_from_slice(&LLR);
    run(&a);
    out
}

/// `links` mirrored (j → m − 1 − j, m from the target text).
fn mirrored(dir: &Path, links: &Path, tgt: &Path) -> PathBuf {
    let mirror = dir.join("mirror.pharaoh");
    let tl = std::fs::read_to_string(tgt).unwrap();
    let cl = std::fs::read_to_string(links).unwrap();
    let mut mtext = String::new();
    for (links_line, t) in cl.lines().zip(tl.lines()) {
        let mlen = t.split_whitespace().count();
        let v: Vec<String> = links_line
            .split_whitespace()
            .map(|x| {
                let (i, j) = x.split_once('-').unwrap();
                format!("{i}-{}", mlen - 1 - j.parse::<usize>().unwrap())
            })
            .collect();
        mtext.push_str(&v.join(" "));
        mtext.push('\n');
    }
    std::fs::write(&mirror, mtext).unwrap();
    mirror
}

#[test]
fn signal_links_learn_the_signals() {
    // --signal-links equal to the first-pass links changes nothing; other links are read, give
    // the same output at any thread count, and change the output of a learned term.
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let c = c_links(d.path(), &m, &src, &tgt);
    // The C links mirrored: a displacement distribution unlike the first pass's.
    let mirror = mirrored(d.path(), &c, &tgt);
    let al = |term: &str, sig: Option<&Path>, threads: &str| {
        let mut a = vec![
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-q",
            "-t",
            threads,
            "--solver",
            "moore",
            "--metric",
            "llr-pos",
            "--raw",
            "--llr-cutoff",
            "1",
            "--feedback",
            "lpd",
            "--fb-raw",
            "--fb-theta",
            "0.05",
            "--token-select",
            "c:0.5",
            "--feedback-links",
            s(&links),
            "--feedback-corpus",
            s(&src),
            s(&tgt),
            "--fitness",
            term,
        ];
        if let Some(p) = sig {
            a.extend_from_slice(&["--signal-links", s(p)]);
        }
        run(&a)
    };
    for term in ["reldist:2", "ctx:1", "mdl:1"] {
        let own = al(term, None, "4");
        assert_eq!(own, al(term, Some(&links), "4"), "{term}");
        let one = al(term, Some(&mirror), "1");
        assert_eq!(one, al(term, Some(&mirror), "4"), "{term}");
        assert_eq!(one, al(term, Some(&mirror), "8"), "{term}");
        assert_eq!(al(term, Some(&c), "1"), al(term, Some(&c), "8"), "{term}");
        // (The toy corpus's words are random, so their contexts are alike and ctx changes
        // nothing here.)
        if !term.starts_with("ctx") {
            assert_ne!(one, own, "{term}: the signal links changed nothing");
        }
    }
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--signal-links", s(&c)]);
    assert!(e.contains("feedback-links"), "{e}");
}

#[test]
fn classes_and_cls_term_are_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let cls = |threads: &str| {
        let pre = d.path().join(format!("cls{threads}"));
        run(&[
            "classes",
            s(&m),
            s(&src),
            s(&tgt),
            "-k",
            "6",
            "-o",
            s(&pre),
            "-q",
            "-t",
            threads,
        ]);
        let read =
            |side: &str| std::fs::read_to_string(format!("{}.{side}.cls", pre.display())).unwrap();
        (read("src"), read("tgt"), pre)
    };
    let (s1, t1, pre) = cls("1");
    for threads in ["4", "8"] {
        let (a, b, _) = cls(threads);
        assert_eq!((&a, &b), (&s1, &t1), "classes at {threads} threads");
    }
    assert!(s1
        .lines()
        .all(|l| l.split('\t').nth(1).unwrap().parse::<u32>().unwrap() < 6));
    let (sc, tc) = (
        format!("{}.src.cls", pre.display()),
        format!("{}.tgt.cls", pre.display()),
    );
    let common = [
        "--solver",
        "moore",
        "--metric",
        "llr-pos",
        "--raw",
        "--llr-cutoff",
        "1",
        "--feedback",
        "lpd",
        "--fb-raw",
        "--fb-theta",
        "0.05",
        "--token-select",
        "c:0.5",
        "--fitness",
        "cls:2",
        "--classes",
        &sc,
        &tc,
    ];
    let al = |threads: &str, file: bool| {
        let mut a = vec!["align", s(&m), s(&src), s(&tgt), "-q", "-t", threads];
        a.extend_from_slice(&common);
        if file {
            a.extend_from_slice(&[
                "--feedback-links",
                s(&links),
                "--feedback-corpus",
                s(&src),
                s(&tgt),
            ]);
        }
        run(&a)
    };
    let one = al("1", true);
    assert_eq!(one, al("4", true));
    assert_eq!(one, al("8", true));
    assert_eq!(al("1", false), al("8", false));
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--feedback",
        "lpd",
        "--fitness",
        "cls:1",
    ]);
    assert!(e.contains("--classes"), "{e}");
}

#[test]
fn agree_term_is_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let c = c_links(d.path(), &m, &src, &tgt);
    let mirror = mirrored(d.path(), &c, &tgt);
    // Two environments; the mirrored one disagrees with the first pass everywhere.
    let votes = format!("{},{}", s(&mirror), s(&mirror));
    let al = |threads: &str, term: Option<&str>| {
        let mut a = vec![
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-q",
            "-t",
            threads,
            "--solver",
            "moore",
            "--metric",
            "llr-pos",
            "--raw",
            "--llr-cutoff",
            "1",
            "--feedback",
            "lpd",
            "--fb-raw",
            "--fb-theta",
            "0.3",
            "--token-select",
            "c:0.5",
            "--feedback-links",
            s(&links),
            "--feedback-corpus",
            s(&src),
            s(&tgt),
        ];
        if let Some(t) = term {
            a.extend_from_slice(&["--fitness", t, "--vote-links", &votes]);
        }
        run(&a)
    };
    let one = al("1", Some("agree:2"));
    assert_eq!(one, al("4", Some("agree:2")));
    assert_eq!(one, al("8", Some("agree:2")));
    assert_ne!(one, al("4", None), "agree changed nothing");
    // Max-θ as well
    let mx = |threads: &str| {
        run(&[
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-q",
            "-t",
            threads,
            "--theta",
            "0.1",
            "--fitness",
            "agree:0.5",
            "--vote-links",
            &votes,
        ])
    };
    assert_eq!(mx("1"), mx("8"));
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--fitness", "agree:1"]);
    assert!(e.contains("--vote-links"), "{e}");
    let short = d.path().join("short.pharaoh");
    std::fs::write(&short, "0-0\n").unwrap();
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--fitness",
        "agree:1",
        "--vote-links",
        s(&short),
    ]);
    assert!(e.contains("lines"), "{e}");
}

#[test]
fn loglinear_is_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let c = c_links(d.path(), &m, &src, &tgt);
    let pre = d.path().join("cls");
    run(&[
        "classes",
        s(&m),
        s(&src),
        s(&tgt),
        "-k",
        "5",
        "-o",
        s(&pre),
        "-q",
    ]);
    let (sc, tc) = (
        format!("{}.src.cls", pre.display()),
        format!("{}.tgt.cls", pre.display()),
    );
    let al = |threads: &str, ll: &str| {
        run(&[
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-q",
            "-t",
            threads,
            "--solver",
            "moore",
            "--metric",
            "llr-pos",
            "--raw",
            "--llr-cutoff",
            "1",
            "--feedback",
            "lpd",
            "--fb-raw",
            "--fb-theta",
            "0.05",
            "--token-select",
            "c:0.5",
            "--feedback-links",
            s(&links),
            "--feedback-corpus",
            s(&src),
            s(&tgt),
            "--signal-links",
            s(&c),
            "--classes",
            &sc,
            &tc,
            "--loglinear",
            ll,
        ])
    };
    let all = "lpd:1,assoc:0.3,nbr:0.3,cls:0.3,ctx:0.2,mdl:0.5,pos:0.2,floor:0.05";
    let one = al("1", all);
    assert_eq!(one, al("4", all));
    assert_eq!(one, al("8", all));
    let lpd = al("4", "lpd:1");
    assert_ne!(one, lpd, "the features changed nothing");
    let e = fails(&["align", s(&m), s(&src), s(&tgt), "--loglinear", "lpd:1"]);
    assert!(e.contains("--feedback"), "{e}");
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--feedback",
        "lpd",
        "--loglinear",
        "lpd:1,cls:1",
    ]);
    assert!(e.contains("--classes"), "{e}");
}

/// the stem evidence (with back-off and the safety test), fertility, class-conditioned
/// jumps and MDL against the best rival give identical output at 1, 4 and 8 threads, and each
/// changes the output.
#[test]
fn m17d_features_are_identical_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (m, links) = model(d.path(), &src, &tgt);
    let c = c_links(d.path(), &m, &src, &tgt);
    let pre = d.path().join("cls");
    run(&[
        "classes",
        s(&m),
        s(&src),
        s(&tgt),
        "-k",
        "5",
        "-o",
        s(&pre),
        "-q",
    ]);
    let (sc, tc) = (
        format!("{}.src.cls", pre.display()),
        format!("{}.tgt.cls", pre.display()),
    );
    let al = |threads: &str, ll: &str, stem: &[&str]| {
        let mut a = vec![
            "align",
            s(&m),
            s(&src),
            s(&tgt),
            "-q",
            "-t",
            threads,
            "--solver",
            "moore",
            "--metric",
            "llr-pos",
            "--raw",
            "--llr-cutoff",
            "1",
            "--feedback",
            "lpd",
            "--fb-raw",
            "--fb-theta",
            "0.05",
            "--token-select",
            "c:0.5",
            "--feedback-links",
            s(&links),
            "--feedback-corpus",
            s(&src),
            s(&tgt),
            "--signal-links",
            s(&c),
            "--classes",
            &sc,
            &tc,
            "--loglinear",
            ll,
        ];
        a.extend_from_slice(stem);
        run(&a)
    };
    let stem = [
        "--stem",
        "first:3",
        "--stem-k",
        "5",
        "--stem-safe",
        "0.5",
        "--stem-safe-links",
        s(&c),
    ];
    let all = "lpd:1,nbr:0.3,cls:0.3,mdl:0.5,pos:0.2,stem:1,fert:0.5,jump:0.5,mdlr:0.5";
    let one = al("1", all, &stem);
    assert_eq!(one, al("4", all, &stem));
    assert_eq!(one, al("8", all, &stem));
    let base = al("4", "lpd:1,nbr:0.3,cls:0.3,mdl:0.5,pos:0.2", &[]);
    for (f, st) in [
        ("stem:1", &stem[..2]),
        ("fert:1", &[][..]),
        ("jump:1", &[][..]),
        ("mdlr:1", &[][..]),
    ] {
        let ll = format!("lpd:1,nbr:0.3,cls:0.3,mdl:0.5,pos:0.2,{f}");
        let x = al("1", &ll, st);
        assert_eq!(x, al("8", &ll, st), "{f}");
        assert_ne!(x, base, "{f} changed nothing");
    }
    // each set of stem options alone (on this small corpus they need not change the output)
    for n in [2, 4, 6, 8] {
        let x = al("1", "lpd:1,stem:1", &stem[..n]);
        assert_eq!(x, al("8", "lpd:1,stem:1", &stem[..n]), "{:?}", &stem[..n]);
    }
    // --stem and the stem feature go together
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--solver",
        "moore",
        "--feedback",
        "lpd",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
        "--loglinear",
        "lpd:1",
        "--stem",
        "first:3",
    ]);
    assert!(e.contains("--stem"), "{e}");
    let e = fails(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "--solver",
        "moore",
        "--feedback",
        "lpd",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
        "--loglinear",
        "lpd:1,jump:1",
    ]);
    assert!(e.contains("--classes"), "{e}");
}
