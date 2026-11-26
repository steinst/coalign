//! End-to-end tests of unit-level alignment on the command line (`--granularity`,
//! `--projection`).

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

/// A corpus with inflected source words: stem + suffix ↔ target word + a function word.
fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 23;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let suf = ["", "ar", "um", "inn", "sins"];
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1200 {
        let n = 1 + next(8) as usize;
        let (mut s, mut t) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let w = next(50);
            let f = next(5) as usize;
            s.push(format!("hest{w}{}", suf[f]));
            if f > 0 {
                t.push(format!("the{f}"));
            }
            t.push(format!("horse{w}"));
        }
        if k % 89 == 0 {
            s.clear(); // empty line: skipped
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

fn output(args: &[&str]) -> std::process::Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn run(args: &[&str]) -> String {
    let out = output(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stderr).unwrap()
}

fn fails(args: &[&str], msg: &str) {
    let out = output(args);
    assert!(!out.status.success(), "{args:?} succeeded");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(msg), "{args:?}: {err}");
}

fn read(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn info<'a>(err: &'a str, key: &str) -> &'a str {
    err.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}\t")))
        .unwrap_or_else(|| panic!("no {key} in {err}"))
}

/// B with the identity segmenter reproduces A byte for byte.
#[test]
fn identity_granularity_writes_the_word_level_files() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (w, i) = (d.path().join("w"), d.path().join("i"));
    for (p, extra) in [(&w, vec![]), (&i, vec!["-g", "identity"])] {
        let mut a = vec![
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(p),
            "-q",
            "-s",
            "grow-diag-final-and",
            "-s",
            "union",
            "-s",
            "intersection",
        ];
        a.extend(extra);
        run(&a);
    }
    for f in ["fwd", "inv", "grow-diag-final-and", "union", "intersection"] {
        let name = |p: &Path| PathBuf::from(format!("{}.{f}.pharaoh", p.display()));
        assert_eq!(read(&name(&w)), read(&name(&i)), "{f}");
    }
}

/// A model trained at a granularity aligns at it by default, and `align` on the training
/// lines gives exactly what `train -o` wrote; any thread count gives the same files.
#[test]
fn bpe_train_save_align_round_trip() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    let p1 = d.path().join("one");
    let p8 = d.path().join("eight");
    for (p, t) in [(&p1, "1"), (&p8, "8")] {
        let err = run(&[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(p),
            "--save",
            s(&model),
            "-g",
            "bpe:40",
            "--projection",
            "max-support",
            "-t",
            t,
        ]);
        assert_eq!(info(&err, "word_level_fallbacks"), "0");
    }
    for f in ["fwd", "inv", "grow-diag-final-and"] {
        let name = |p: &Path| PathBuf::from(format!("{}.{f}.pharaoh", p.display()));
        assert_eq!(read(&name(&p1)), read(&name(&p8)), "{f}");
    }
    let out = d.path().join("aligned");
    // with an option, the model's own granularity and projection (no option: D7's pipeline)
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-o",
        s(&out),
        "-q",
        "--theta",
        "0.2",
    ]);
    // Lines skipped by training are empty in train's output; align aligns them (they are
    // empty source lines here, so they have no links either).
    assert_eq!(
        read(&out),
        read(&PathBuf::from(format!(
            "{}.grow-diag-final-and.pharaoh",
            p1.display()
        )))
    );
    // Word level from the same model is the plain word pipeline, and differs here.
    let wout = d.path().join("word");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-o",
        s(&wout),
        "-g",
        "word",
        "-q",
    ]);
    assert_ne!(read(&out), read(&wout));
    fails(
        &["align", s(&model), s(&src), s(&tgt), "-g", "bpe:7"],
        "no granularity \"bpe:7\"",
    );
}

#[test]
fn sweeps_write_one_file_set_per_combination() {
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
        "identity/bpe:30",
        "-q",
    ]);
    let pre = d.path().join("h");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--write-all",
        s(&pre),
        "--theta",
        "0,0.2",
        "--projection",
        "any-link,coverage:0.5",
        "-q",
    ]);
    for t in ["0", "0.2"] {
        for p in ["any-link", "coverage:0.5"] {
            for o in ["fwd", "inv", "union", "grow-diag-final-and"] {
                let f = PathBuf::from(format!("{}.t{t}.{p}.{o}.pharaoh", pre.display()));
                assert!(f.exists(), "{}", f.display());
            }
        }
    }
    // a single combination of the sweep equals the plain call
    let one = d.path().join("one");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--theta",
        "0.2",
        "--projection",
        "coverage:0.5",
        "--direction",
        "fwd",
        "-o",
        s(&one),
        "-q",
    ]);
    assert_eq!(
        read(&one),
        read(&PathBuf::from(format!(
            "{}.t0.2.coverage:0.5.fwd.pharaoh",
            pre.display()
        )))
    );
    fails(
        &["align", s(&model), s(&src), s(&tgt), "--theta", "0,0.2"],
        "need --write-all",
    );
}

#[test]
fn unit_options_are_checked() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let o = d.path().join("o");
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&o),
            "--projection",
            "max-support",
        ],
        "need a unit --granularity",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&o),
            "-g",
            "bpe:20",
            "--count-mode",
            "frequency",
        ],
        "undefined for frequency counts",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&o),
            "-g",
            "bpe:20",
            "--solver",
            "threshold-all",
            "--unit-symmetrize",
            "union",
        ],
        "two-direction solver",
    );
    // unit-level symmetrisation gives a joint alignment
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "-g",
        "bpe:20",
        "--unit-symmetrize",
        "grow-diag-final-and",
        "-q",
    ]);
    assert!(PathBuf::from(format!("{}.joint.pharaoh", o.display())).exists());
    // frequency counts with token Dice train and align
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&o),
        "-g",
        "bpe:20",
        "--count-mode",
        "frequency",
        "--metric",
        "dice",
        "--min-piece-chars",
        "2",
        "--affix-cap",
        "0.5",
        "-q",
    ]);
}

/// Pairs over --max-units fall back to word level, and those pairs' links are the word
/// pipeline's.
#[test]
fn max_units_falls_back_to_word_level() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (w, u) = (d.path().join("w"), d.path().join("u"));
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&w),
        "-q",
        "--solver",
        "max-theta",
    ]);
    let err = run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&u),
        "-g",
        "bpe:40",
        "--max-units",
        "1",
    ]);
    let fallbacks: usize = info(&err, "word_level_fallbacks").parse().unwrap();
    assert!(fallbacks > 0);
    // with max_units 1 every pair with more than one unit on a side falls back; pairs of one
    // unit each have at most one link, so the whole output equals the word level wherever a
    // fallback happened, and the fwd files can differ only on one-unit pairs
    let wf =
        String::from_utf8(read(&PathBuf::from(format!("{}.fwd.pharaoh", w.display())))).unwrap();
    let uf =
        String::from_utf8(read(&PathBuf::from(format!("{}.fwd.pharaoh", u.display())))).unwrap();
    let src_text = std::fs::read_to_string(&src).unwrap();
    for ((a, b), line) in wf.lines().zip(uf.lines()).zip(src_text.lines()) {
        if line.split_whitespace().count() > 1 {
            assert_eq!(a, b);
        }
    }
}

#[test]
fn candidates_at_unit_level() {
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
        "identity",
        "-q",
    ]);
    let (a, b) = (d.path().join("a"), d.path().join("b"));
    run(&[
        "candidates",
        s(&model),
        s(&src),
        s(&tgt),
        "-k",
        "3",
        "-g",
        "word",
        "-o",
        s(&a),
    ]);
    run(&[
        "candidates",
        s(&model),
        s(&src),
        s(&tgt),
        "-k",
        "3",
        "-o",
        s(&b),
    ]);
    assert_eq!(read(&a), read(&b), "identity candidates = word candidates");
}

/// Experiment C on the command line: `train --hybrid` is deterministic across thread counts,
/// the model remembers the configuration, and `align` of the training lines reproduces
/// `train -o`. With the identity segmenter, sub-only hybrid, `freq:0` and re-solve all give
/// the word-level files.
#[test]
fn hybrid_and_re_solve_on_the_command_line() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    let (p1, p8) = (d.path().join("one"), d.path().join("eight"));
    for (p, t) in [(&p1, "1"), (&p8, "8")] {
        let err = run(&[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(p),
            "--save",
            s(&model),
            "-g",
            "bpe:40",
            "--hybrid",
            "freq:5:rank",
            "-t",
            t,
            "--profile",
        ]);
        assert_eq!(info(&err, "word_level_fallbacks"), "0");
        assert!(err.contains("evidence_ms"), "{err}");
    }
    let name = |p: &Path, f: &str| PathBuf::from(format!("{}.{f}.pharaoh", p.display()));
    for f in ["fwd", "inv", "grow-diag-final-and"] {
        assert_eq!(read(&name(&p1, f)), read(&name(&p8, f)), "{f}");
    }
    let out = d.path().join("aligned");
    // with an option, the model's own granularity and projection (no option: D7's pipeline)
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-o",
        s(&out),
        "-q",
        "--theta",
        "0.2",
    ]);
    assert_eq!(read(&out), read(&name(&p1, "grow-diag-final-and")));
    // the same model, direct projection, differs
    let direct = d.path().join("direct");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-o",
        s(&direct),
        "--projection",
        "any-link",
        "-q",
    ]);
    assert_ne!(read(&out), read(&direct));
    // one sweep holds projections and hybrid configurations side by side
    let pre = d.path().join("h");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--write-all",
        s(&pre),
        "--theta",
        "0,0.2",
        "--projection",
        "any-link,re-solve:max",
        "--hybrid",
        "const:0.5,freq:5:rank",
        "-q",
    ]);
    for t in ["0", "0.2"] {
        for m in [
            "any-link",
            "re-solve:max",
            "hybrid:const:0.5",
            "hybrid:freq:5:rank",
        ] {
            let f = PathBuf::from(format!("{}.t{t}.{m}.intersection.pharaoh", pre.display()));
            assert!(f.exists(), "{}", f.display());
        }
    }
    assert_eq!(
        read(&PathBuf::from(format!(
            "{}.t0.2.hybrid:freq:5:rank.grow-diag-final-and.pharaoh",
            pre.display()
        ))),
        read(&out)
    );

    // identity controls
    let w = d.path().join("w");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&w),
        "-q",
        "--solver",
        "max-theta",
    ]);
    for (tag, extra) in [
        ("i-sub", vec!["--hybrid", "const:0"]),
        ("i-freq0", vec!["--hybrid", "freq:0"]),
        ("i-resolve", vec!["--projection", "re-solve"]),
    ] {
        let p = d.path().join(tag);
        let mut a = vec![
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&p),
            "-q",
            "-g",
            "identity",
        ];
        a.extend(extra);
        run(&a);
        for f in ["fwd", "inv", "grow-diag-final-and"] {
            assert_eq!(read(&name(&w, f)), read(&name(&p, f)), "{tag} {f}");
        }
    }

    // hybrid candidates (E4) at freq:0 are the word-level candidates
    let wm = d.path().join("w.bin");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "--save",
        s(&wm),
        "-g",
        "identity",
        "-q",
    ]);
    let (cw, ch) = (d.path().join("cw"), d.path().join("ch"));
    run(&[
        "candidates",
        s(&wm),
        s(&src),
        s(&tgt),
        "-k",
        "3",
        "-g",
        "word",
        "-o",
        s(&cw),
    ]);
    run(&[
        "candidates",
        s(&wm),
        s(&src),
        s(&tgt),
        "-k",
        "3",
        "--hybrid",
        "freq:0",
        "-o",
        s(&ch),
    ]);
    assert_eq!(read(&cw), read(&ch));

    // option checks
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&w),
            "--hybrid",
            "const:0.5",
        ],
        "need a unit --granularity",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&w),
            "-g",
            "bpe:20",
            "--hybrid",
            "const:0.5",
            "--projection",
            "any-link",
        ],
        "one --projection or one --hybrid",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&w),
            "-g",
            "bpe:20",
            "--hybrid",
            "const:0.5",
            "--unit-symmetrize",
            "union",
        ],
        "does not apply",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&w),
            "-g",
            "bpe:20",
            "--projection",
            "re-solve",
            "--unit-symmetrize",
            "union",
        ],
        "does not apply",
    );
    fails(
        &[
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&w),
            "-g",
            "bpe:20",
            "--hybrid",
            "const:2",
        ],
        "[0, 1]",
    );
    fails(
        &[
            "candidates",
            s(&wm),
            s(&src),
            s(&tgt),
            "-g",
            "word",
            "--hybrid",
            "freq:0",
        ],
        "needs a unit --granularity",
    );
}

/// The greedy solver at unit level (projection, re-solve) and on hybrid evidence: identical at
/// any thread count, `align` with the saved model reproduces training, and the identity
/// segmenter reproduces word-level greedy.
#[test]
fn greedy_at_unit_level_and_on_hybrid_evidence() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let greedy = [
        "--solver",
        "greedy",
        "--src-fertility",
        "2",
        "--candidates",
        "union:3",
        "--theta",
        "0.02",
    ];
    let joint = |p: &Path| read(&PathBuf::from(format!("{}.joint.pharaoh", p.display())));
    for (k, mode) in [
        &["--projection", "any-link"][..],
        &["--projection", "max-support"],
        &["--projection", "re-solve:max"],
        &["--hybrid", "freq:5:rank"],
        &["--hybrid", "const:0.5:max"],
    ]
    .iter()
    .enumerate()
    {
        let model = d.path().join(format!("m{k}"));
        let (p1, p8) = (
            d.path().join(format!("a{k}")),
            d.path().join(format!("b{k}")),
        );
        for (p, t) in [(&p1, "1"), (&p8, "8")] {
            let mut args = vec![
                "train",
                s(&src),
                s(&tgt),
                "-o",
                s(p),
                "-q",
                "-g",
                "bpe:40",
                "-t",
                t,
                "--save",
                s(&model),
            ];
            args.extend(greedy);
            args.extend(*mode);
            run(&args);
        }
        let a = joint(&p1);
        assert_eq!(a, joint(&p8), "{mode:?}");
        assert!(!a.is_empty());
        let out = d.path().join(format!("o{k}"));
        let mut args = vec!["align", s(&model), s(&src), s(&tgt), "-o", s(&out), "-q"];
        args.extend(greedy);
        args.extend(*mode);
        run(&args);
        assert_eq!(read(&out), a, "{mode:?}");
    }
    // Identity units = words, for greedy too.
    let (pw, pi) = (d.path().join("w"), d.path().join("i"));
    let mut args = vec!["train", s(&src), s(&tgt), "-o", s(&pw), "-q"];
    args.extend(greedy);
    run(&args);
    let mut args = vec![
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pi),
        "-q",
        "-g",
        "identity",
    ];
    args.extend(greedy);
    run(&args);
    assert_eq!(joint(&pw), joint(&pi));
    // Greedy is a joint solver: no unit-level symmetrisation.
    let mut args = vec![
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pi),
        "-q",
        "-g",
        "bpe:40",
        "--unit-symmetrize",
        "union",
    ];
    args.extend(greedy);
    fails(&args, "two-direction solver");
    // submodular greedy with word-dependent caps on re-solve and hybrid evidence,
    // identical at any thread count; refused with a unit-level projection.
    let sub = [
        "--solver",
        "greedy",
        "--alpha",
        "0.5",
        "--lambda",
        "0.75",
        "--word-caps",
        "at-least:0.9",
        "--theta",
        "0.01",
    ];
    for (k, mode) in [
        &["--projection", "re-solve"][..],
        &["--hybrid", "const:0.5"],
    ]
    .iter()
    .enumerate()
    {
        let (p1, p8) = (
            d.path().join(format!("s{k}")),
            d.path().join(format!("t{k}")),
        );
        for (p, t) in [(&p1, "1"), (&p8, "8")] {
            let mut args = vec![
                "train",
                s(&src),
                s(&tgt),
                "-o",
                s(p),
                "-q",
                "-g",
                "bpe:40",
                "-t",
                t,
            ];
            args.extend(sub);
            args.extend(*mode);
            run(&args);
        }
        let a = joint(&p1);
        assert!(!a.is_empty());
        assert_eq!(a, joint(&p8), "{mode:?}");
    }
    let mut args = vec![
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pi),
        "-q",
        "-g",
        "bpe:40",
        "--projection",
        "any-link",
    ];
    args.extend(sub);
    fails(&args, "word-level solver");
}

/// matrix-only fitness terms (the diagonal prior) on a unit-level or hybrid pass.
/// The identity segmenter and `hybrid const:1` must give the word-level pass with the same
/// terms byte for byte (Max-θ sweep and Moore C); on BPE units the prior must change the
/// output, identically at 1 and 8 threads; terms that need more than the matrix are refused.
#[test]
fn matrix_only_fitness_on_unit_and_hybrid_passes() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (mi, mb) = (d.path().join("i.bin"), d.path().join("b.bin"));
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "--save",
        s(&mi),
        "-g",
        "identity",
        "-q",
    ]);
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "--save",
        s(&mb),
        "-g",
        "bpe:40",
        "-q",
    ]);
    let files = |dir: &Path| -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| {
                let p = e.unwrap().path();
                let name = p.file_name().unwrap().to_str().unwrap().to_string();
                // the projection / hybrid label differs from `word`; compare the rest
                let key = name
                    .replace(".any-link.", ".X.")
                    .replace(".hybrid:const:1.", ".X.")
                    .replace(".word.", ".X.");
                (key, read(&p))
            })
            .collect();
        v.sort();
        v
    };
    let sweep = |model: &Path, name: &str, extra: &[&str], threads: &str| -> PathBuf {
        let dir = d.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("h");
        let mut a = vec![
            "align",
            s(model),
            s(&src),
            s(&tgt),
            "--write-all",
            s(&prefix),
            "-q",
            "-t",
            threads,
        ];
        a.extend_from_slice(extra);
        run(&a);
        dir
    };
    let maxt: &[&str] = &["--theta", "0,0.1,0.3", "--ties", "first"];
    let moore: &[&str] = &[
        "--solver",
        "moore",
        "--token-select",
        "c:0.3",
        "--theta",
        "0,0.1",
    ];
    for (k, (solver, diag)) in [(maxt, "diag:1"), (moore, "diag:2"), (maxt, "recip:1")]
        .into_iter()
        .enumerate()
    {
        let fit = ["--fitness", diag];
        fn with<'a>(g: &[&'a str], solver: &[&'a str], fit: &[&'a str]) -> Vec<&'a str> {
            [g, solver, fit].concat()
        }
        let w = sweep(
            &mi,
            &format!("w{k}"),
            &with(&["-g", "word"], solver, &fit),
            "8",
        );
        let i = sweep(
            &mi,
            &format!("i{k}"),
            &with(&["-g", "identity"], solver, &fit),
            "8",
        );
        let h = sweep(
            &mi,
            &format!("h{k}"),
            &with(&["-g", "identity", "--hybrid", "const:1"], solver, &fit),
            "8",
        );
        let hb = sweep(
            &mb,
            &format!("hb{k}"),
            &with(&["-g", "bpe:40", "--hybrid", "const:1"], solver, &fit),
            "8",
        );
        assert_eq!(files(&w), files(&i), "identity, {diag}");
        assert_eq!(files(&w), files(&h), "identity hybrid const:1, {diag}");
        // const:1 uses the word source alone, whatever the units
        assert_eq!(files(&w), files(&hb), "bpe hybrid const:1, {diag}");
    }
    // the prior changes BPE-unit and hybrid passes, and does not depend on the thread count
    for (k, g) in [
        vec!["-g", "bpe:40"],
        vec!["-g", "bpe:40", "--projection", "re-solve"],
        vec!["-g", "bpe:40", "--hybrid", "freq:5"],
    ]
    .into_iter()
    .enumerate()
    {
        let base = sweep(&mb, &format!("b{k}"), &[&g[..], moore].concat(), "8");
        let with = [&g[..], moore, &["--fitness", "diag:3"]].concat();
        let one = sweep(&mb, &format!("d1-{k}"), &with, "1");
        let eight = sweep(&mb, &format!("d8-{k}"), &with, "8");
        assert_eq!(files(&one), files(&eight), "{g:?}: threads");
        assert_ne!(
            files(&base),
            files(&one),
            "{g:?}: the prior changed nothing"
        );
    }
    for (m, g) in [(&mi, "identity"), (&mb, "bpe:40")] {
        fails(
            &[
                "align",
                s(m),
                s(&src),
                s(&tgt),
                "-g",
                g,
                "--fitness",
                "diag:1,ortho:1",
            ],
            "applies to a word-level pass",
        );
    }
}

#[test]
fn chargram_model_accepts_a_read_first_pass() {
    // With --feedback-links the unit-level first pass is read from a file, so the second
    // (word-level) pass of a chargram model needs no --hybrid, and its output is the same
    // as without -g; without the links the refusal still holds.
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let m = d.path().join("c.bin");
    let links = d.path().join("first.pharaoh");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "--save",
        s(&m),
        "-g",
        "chargram:3-4",
        "-q",
    ]);
    let first = output(&[
        "align",
        s(&m),
        s(&src),
        s(&tgt),
        "-g",
        "word",
        "-q",
        "--theta",
        "0.1",
    ]);
    assert!(first.status.success());
    std::fs::write(&links, &first.stdout).unwrap();
    let fb = [
        "--feedback",
        "lpd:0.9",
        "--feedback-links",
        s(&links),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
        "--solver",
        "moore",
        "--token-select",
        "c:0.5",
        "--fitness",
        "diag:1",
        "-q",
    ];
    let go = |g: &[&str]| {
        let mut a = vec!["align", s(&m), s(&src), s(&tgt)];
        a.extend_from_slice(g);
        a.extend_from_slice(&fb);
        let out = output(&a);
        assert!(
            out.status.success(),
            "{a:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    let word = go(&["-g", "word"]);
    assert!(!word.is_empty());
    assert_eq!(go(&["-g", "chargram:3-4"]), word);
    fails(
        &["align", s(&m), s(&src), s(&tgt), "-g", "chargram:3-4", "-q"],
        "serve hybrid evidence only",
    );
}

/// Pre-release review B2: `align` on a saved model builds the hybrid first pass as `train`
/// did, diagonal prior included (it used to drop it): the first pass alone and before a
/// feedback round, at 1 and 8 threads.
#[test]
fn hybrid_align_on_a_saved_model_equals_train_with_a_diagonal_prior() {
    let d = tempfile::tempdir().unwrap();
    // The review's reproduction (B1's corpus): train linked 0-0 1-1, align 0-0 0-1.
    let (ts, tt) = (d.path().join("t.src"), d.path().join("t.tgt"));
    std::fs::write(&ts, "a b\nc\n").unwrap();
    std::fs::write(&tt, "x y\nz\n").unwrap();
    let (src, tgt) = corpus(d.path());
    let mut k = 0;
    let mut check = |src: &Path, tgt: &Path, g: &str, hybrid: &str, opts: &[&str]| {
        k += 1;
        let model = d.path().join(format!("m{k}.bin"));
        let tr = d.path().join(format!("tr{k}"));
        let mut a = vec![
            "train",
            s(src),
            s(tgt),
            "-g",
            g,
            "--hybrid",
            hybrid,
            "--save",
            s(&model),
            "-o",
            s(&tr),
            "-q",
        ];
        a.extend_from_slice(opts);
        run(&a);
        let mut got = Vec::new();
        for threads in ["1", "8"] {
            let al = d.path().join(format!("al{k}.{threads}"));
            let mut a = vec![
                "align",
                s(&model),
                s(src),
                s(tgt),
                "-g",
                g,
                "--hybrid",
                hybrid,
                "--write-all",
                s(&al),
                "-q",
                "-t",
                threads,
            ];
            a.extend_from_slice(opts);
            run(&a);
            // every output train wrote (fwd, inv, grow-diag-final-and; joint for Moore)
            let mut outs: Vec<String> = std::fs::read_dir(d.path())
                .unwrap()
                .filter_map(|e| {
                    let name = e.unwrap().file_name().into_string().unwrap();
                    name.strip_prefix(&format!("tr{k}.")).map(|o| o.to_string())
                })
                .collect();
            outs.sort();
            assert!(!outs.is_empty());
            for o in outs {
                let t = read(&d.path().join(format!("tr{k}.{o}")));
                let n = read(&PathBuf::from(format!("{}.{o}", al.display())));
                assert_eq!(t, n, "{g} {hybrid} {opts:?} -t {threads}: {o}");
                got.push(t);
            }
        }
        got.swap_remove(0)
    };
    let tiny: &[&str] = &[
        "--metric",
        "dice",
        "--solver",
        "max-theta",
        "--theta",
        "0.01",
        "--ties",
        "first",
        "--diag-prior",
        "50",
    ];
    let fwd = check(&ts, &tt, "identity", "const:1", tiny);
    assert_eq!(String::from_utf8(fwd).unwrap(), "0-0 1-1\n0-0\n");
    let fb = [tiny, &["--feedback", "lpd"]].concat();
    check(&ts, &tt, "identity", "const:1", &fb);
    // A corpus where the prior matters: BPE units, word and unit evidence mixed.
    let moore: &[&str] = &["--solver", "moore", "--token-select", "c:0.3"];
    for hybrid in ["const:1", "freq:5"] {
        for fb in [&[][..], &["--feedback", "lpd"][..]] {
            let with = check(
                &src,
                &tgt,
                "bpe:40",
                hybrid,
                &[moore, fb, &["--diag-prior", "3"]].concat(),
            );
            let without = check(&src, &tgt, "bpe:40", hybrid, &[moore, fb].concat());
            assert_ne!(with, without, "{hybrid} {fb:?}: the prior changed nothing");
        }
    }
}

/// Review B4: unit positions are `u16`, so every `--max-units` (train, align, candidates,
/// direct and hybrid) must lie in 1..=65535. The review's case: a `bpe:0` Dice model of
/// `aa ↔ x`, `b ↔ z`, and 32,768 copies of `aa` then `b` against `z` (65,537 units, the
/// matching `b` unit at position 65,536). Supported caps use the word fallback (`32768-0`);
/// a cap of 70,000 used to be accepted and wrap the unit position to `0-0`.
#[test]
fn max_units_outside_the_supported_range_is_refused_everywhere() {
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n);
    std::fs::write(p("s"), "aa\nb\n").unwrap();
    std::fs::write(p("t"), "x\nz\n").unwrap();
    let mut long = vec!["aa"; 32768];
    long.push("b");
    std::fs::write(p("ls"), long.join(" ") + "\n").unwrap();
    std::fs::write(p("lt"), "z\n").unwrap();
    let (src, tgt, ls, lt, model) = (p("s"), p("t"), p("ls"), p("lt"), p("m.bin"));
    let (src, tgt, ls, lt, model) = (s(&src), s(&tgt), s(&ls), s(&lt), s(&model));
    run(&[
        "train", src, tgt, "-g", "bpe:0", "-m", "dice", "--save", model, "-q",
    ]);
    let out = p("out");
    let out = s(&out);
    let cand = |cap: &str| {
        run(&[
            "candidates",
            model,
            ls,
            lt,
            "--strategy",
            "threshold:0.1",
            "--max-units",
            cap,
            "-o",
            out,
        ]);
        String::from_utf8(std::fs::read(out).unwrap()).unwrap()
    };
    // The word fallback below and at the upper boundary.
    assert_eq!(cand("400"), "32768-0\n");
    assert_eq!(cand("65535"), "32768-0\n");
    // Under the cap, the unit path: `b` (word 1) ↔ `z`.
    std::fs::write(p("ss"), "aa b\n").unwrap();
    let ss = p("ss");
    run(&[
        "candidates",
        model,
        s(&ss),
        lt,
        "--strategy",
        "threshold:0.1",
        "--max-units",
        "65535",
        "-o",
        out,
    ]);
    assert_eq!(std::fs::read(out).unwrap(), b"1-0\n");
    let cmds: [&[&str]; 6] = [
        &["train", src, tgt, "-g", "bpe:0", "-m", "dice", "-o", out],
        &[
            "train", src, tgt, "-g", "bpe:0", "--hybrid", "const:1", "-o", out,
        ],
        &["align", model, src, tgt, "-o", out],
        &["align", model, src, tgt, "--hybrid", "const:1", "-o", out],
        &["candidates", model, src, tgt, "-k", "1", "-o", out],
        &[
            "candidates",
            model,
            src,
            tgt,
            "--hybrid",
            "const:1",
            "-o",
            out,
        ],
    ];
    for cmd in cmds {
        for cap in ["1", "65535"] {
            run(&[cmd, &["--max-units", cap]].concat());
        }
        for cap in ["0", "65536", "70000"] {
            let args = [cmd, &["--max-units", cap]].concat();
            fails(
                &args,
                &format!("max_units must be between 1 and 65535, got {cap}"),
            );
        }
    }
}
