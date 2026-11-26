//! Optional resources: the glossary and BÍN options of `train`, and
//! `glossary-align`. The statistical output must not change while the resources are loaded but
//! unused, and every pass that uses them must give the same output at any thread count.
#![cfg(all(feature = "glossary", feature = "morph"))]

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

/// A corpus whose target words are inflected (`t5`, `t5a`, `t5b` are forms of lemma `t5`),
/// with a glossary for some words, a multiword entry and a BÍN-format form list.
fn fixtures(dir: &Path) -> [PathBuf; 4] {
    let mut x: u64 = 11;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1200 {
        let n = 2 + next(10) as usize;
        let ws: Vec<u64> = (0..n).map(|_| next(25) * next(25) / 25).collect();
        let s: Vec<String> = ws.iter().map(|w| format!("s{w}")).collect();
        let mut t: Vec<String> = ws
            .iter()
            .map(|w| format!("t{w}{}", ["", "a", "b"][next(3) as usize]))
            .collect();
        if n > 3 && k % 4 == 0 {
            t.swap(0, n - 1);
        }
        src.push_str(&s.join(" "));
        src.push('\n');
        tgt.push_str(&t.join(" "));
        tgt.push('\n');
    }
    let mut gl = String::new();
    for w in [1, 3, 5, 8, 13] {
        gl.push_str(&format!(
            "t{w}\ts{w}\tN\tN\t1to1\t0\t0\t0\t0\t0\t0\t1.0\t1.0\n"
        ));
    }
    gl.push_str("t2 t4\ts2 s4\tN\tN\tnton\t0\t0\t0\t0\t0\t0\t1.0\t1.0\n");
    gl.push_str("t6\ts6 s7\tN\tN\t1ton\t0\t0\t0\t0\t0\t0\t1.0\t1.0\n");
    let mut bin = String::new();
    for w in 0..25 {
        for suf in ["", "a", "b"] {
            bin.push_str(&format!("t{w};{w};kk;alm;t{w}{suf};NFET\n"));
        }
    }
    let p = [
        dir.join("c.src"),
        dir.join("c.tgt"),
        dir.join("g.tsv"),
        dir.join("bin.csv"),
    ];
    std::fs::write(&p[0], src).unwrap();
    std::fs::write(&p[1], tgt).unwrap();
    std::fs::write(&p[2], gl).unwrap();
    std::fs::write(&p[3], bin).unwrap();
    p
}

fn run(args: &[&str]) -> String {
    let out = Command::new(BIN).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stderr).unwrap()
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

/// `train` (the default pipeline) with extra arguments; returns its joint output.
fn train(dir: &Path, name: &str, f: &[PathBuf; 4], extra: &[&str]) -> String {
    let prefix = dir.join(name);
    let mut args = vec!["train", s(&f[0]), s(&f[1]), "-o", s(&prefix), "-q"];
    args.extend_from_slice(extra);
    run(&args);
    read(&dir.join(format!("{name}.joint.pharaoh")))
}

#[test]
fn loaded_but_unused_resources_leave_the_output_byte_identical() {
    let d = tempfile::tempdir().unwrap();
    let f = fixtures(d.path());
    let plain = train(d.path(), "plain", &f, &[]);
    assert!(!plain.trim().is_empty());
    let loaded = train(
        d.path(),
        "loaded",
        &f,
        &[
            "--glossary",
            s(&f[2]),
            "--bin",
            s(&f[3]),
            "--en-rules",
            "--gloss",
            "0",
            "--gloss2",
            "0",
            "--lemma",
            "0",
        ],
    );
    assert_eq!(plain, loaded);
    // the same with options of a non-default pipeline (Max-θ union)
    let a = d.path().join("a");
    let b = d.path().join("b");
    run(&[
        "train",
        s(&f[0]),
        s(&f[1]),
        "-o",
        s(&a),
        "-q",
        "-s",
        "union",
    ]);
    run(&[
        "train",
        s(&f[0]),
        s(&f[1]),
        "-o",
        s(&b),
        "-q",
        "-s",
        "union",
        "--glossary",
        s(&f[2]),
        "--bin",
        s(&f[3]),
    ]);
    assert_eq!(
        read(&d.path().join("a.union.pharaoh")),
        read(&d.path().join("b.union.pharaoh"))
    );
}

#[test]
fn resource_passes_are_thread_count_invariant() {
    let d = tempfile::tempdir().unwrap();
    let f = fixtures(d.path());
    let arms: [&[&str]; 4] = [
        &["--glossary", "G", "--bin", "B", "--gloss", "0.3"],
        &["--bin", "B", "--en-rules", "--lemma", "0.4"],
        &[
            "--glossary",
            "G",
            "--bin",
            "B",
            "--gloss2",
            "0.2",
            "--glossary-blocks",
            "bonus",
        ],
        &[
            "--glossary",
            "G",
            "--glossary-blocks",
            "links",
            "--fb-solver",
            "greedy",
            "--src-fertility",
            "1",
            "--metric",
            "dice",
            "--diag-prior",
            "2",
            "--solver",
            "moore",
            "--first-token-select",
            "c:0.3",
            "--theta",
            "0.15",
            "--feedback",
            "lpd:0.9",
            "--fb-theta",
            "0.3",
        ],
    ];
    let plain = train(d.path(), "plain", &f, &[]);
    for (k, arm) in arms.iter().enumerate() {
        let args: Vec<&str> = arm
            .iter()
            .map(|a| match *a {
                "G" => s(&f[2]),
                "B" => s(&f[3]),
                x => x,
            })
            .collect();
        let mut a1 = args.clone();
        a1.extend(["-t", "1"]);
        let mut a8 = args.clone();
        a8.extend(["-t", "8"]);
        let o1 = train(d.path(), &format!("r{k}t1"), &f, &a1);
        let o8 = train(d.path(), &format!("r{k}t8"), &f, &a8);
        assert_eq!(o1, o8, "arm {k}");
        if k < 3 {
            assert_ne!(o1, plain, "arm {k} should change the alignment");
        }
    }
}

#[test]
fn block_links_need_a_greedy_second_pass() {
    let d = tempfile::tempdir().unwrap();
    let f = fixtures(d.path());
    let e = fails(&[
        "train",
        s(&f[0]),
        s(&f[1]),
        "-o",
        s(&d.path().join("x")),
        "--glossary",
        s(&f[2]),
        "--glossary-blocks",
        "links",
    ]);
    assert!(e.contains("greedy second pass"), "{e}");
    let e = fails(&["train", s(&f[0]), s(&f[1]), "-o", "x", "--gloss", "0.2"]);
    assert!(e.contains("need --glossary"), "{e}");
}

#[test]
fn glossary_only_alignment_links_only_glossary_pairs() {
    let d = tempfile::tempdir().unwrap();
    let f = fixtures(d.path());
    let out = d.path().join("g");
    for (matching, n_lemma) in [("surface", false), ("lemma", true)] {
        run(&[
            "glossary-align",
            s(&f[0]),
            s(&f[1]),
            "-o",
            s(&out),
            "--glossary",
            s(&f[2]),
            "--bin",
            s(&f[3]),
            "--glossary-match",
            matching,
            "--theta",
            "0",
            "-q",
        ]);
        let al = read(&d.path().join("g.t0.pharaoh"));
        let src = read(&f[0]);
        let tgt = read(&f[1]);
        let mut inflected = false;
        for ((a, sl), tl) in al.lines().zip(src.lines()).zip(tgt.lines()) {
            let sw: Vec<&str> = sl.split_whitespace().collect();
            let tw: Vec<&str> = tl.split_whitespace().collect();
            for l in a.split_whitespace() {
                let (i, j) = l.split_once('-').unwrap();
                let (e, t) = (
                    sw[i.parse::<usize>().unwrap()],
                    tw[j.parse::<usize>().unwrap()],
                );
                let lemma = t.trim_end_matches(['a', 'b']);
                assert!(["s1", "s3", "s5", "s8", "s13"].contains(&e), "{e}-{t}");
                assert_eq!(&e[1..], &lemma[1..], "{e}-{t}");
                inflected |= lemma != t;
            }
        }
        // inflected forms are linked only through their lemmas
        assert_eq!(inflected, n_lemma, "{matching}");
    }
}
