//! End-to-end tests of the command line: `train -o`, `align`, `symmetrize`, `candidates`.

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 17;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1500 {
        let n = 1 + next(12) as usize;
        let ws: Vec<u64> = (0..n).map(|_| next(60) * next(60) / 60).collect();
        let s: Vec<String> = ws.iter().map(|w| format!("s{w}")).collect();
        // Target: mostly the translation of each word, shuffled a little, plus noise.
        let mut t: Vec<String> = ws.iter().map(|w| format!("t{w}")).collect();
        if n > 2 {
            t.swap(0, 1 + k % (n - 1));
        }
        if next(3) == 0 {
            t.push(format!("t{}", next(90)));
        }
        if k % 97 == 0 {
            src.push('\n'); // empty line: skipped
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

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn train_writes_gizapp_files_identically_at_any_thread_count() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let p1 = d.path().join("one");
    let p8 = d.path().join("eight");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p1),
        "-t",
        "1",
        "-q",
        "-s",
        "grow-diag-final-and",
        "-s",
        "union",
    ]);
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p8),
        "-t",
        "8",
        "-q",
        "-s",
        "grow-diag-final-and",
        "-s",
        "union",
    ]);
    for name in ["fwd", "inv", "union", "grow-diag-final-and"] {
        let a = read(&d.path().join(format!("one.{name}.pharaoh")));
        assert_eq!(
            a,
            read(&d.path().join(format!("eight.{name}.pharaoh"))),
            "{name}"
        );
        assert_eq!(a.lines().count(), 1500);
        assert!(a.lines().filter(|l| !l.is_empty()).count() > 1400);
    }
    // Max-θ without -s writes grow-diag-final-and (revised), and only it. (With
    // no option at all, train runs the default pipeline of : tests/cli_default.rs.)
    let p = d.path().join("def");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p),
        "-q",
        "--solver",
        "max-theta",
    ]);
    assert_eq!(
        read(&d.path().join("def.grow-diag-final-and.pharaoh")),
        read(&d.path().join("one.grow-diag-final-and.pharaoh"))
    );
    assert!(!d.path().join("def.union.pharaoh").exists());
}

#[test]
fn align_with_a_saved_model_reproduces_training_output() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (pre, model) = (d.path().join("t"), d.path().join("m.bin"));
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pre),
        "--save",
        s(&model),
        "-q",
        "--theta",
        "0.1",
    ]);
    let gdfa = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--theta",
        "0.1",
        "--hash-rows",
        "0",
    ]);
    // Skipped (empty) lines are empty in both.
    assert_eq!(gdfa, read(&d.path().join("t.grow-diag-final-and.pharaoh")));
    let hashed = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--theta",
        "0.1",
        "--hash-rows",
        "5",
    ]);
    assert_eq!(hashed, gdfa);
    let fwd = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--theta",
        "0.1",
        "--direction",
        "fwd",
    ]);
    assert_eq!(fwd, read(&d.path().join("t.fwd.pharaoh")));
    // symmetrize reproduces what train/align compute internally.
    let (f, i) = (
        d.path().join("t.fwd.pharaoh"),
        d.path().join("t.inv.pharaoh"),
    );
    let gd = run(&[
        "symmetrize",
        s(&f),
        s(&i),
        s(&src),
        s(&tgt),
        "-m",
        "grow-diag",
    ]);
    let gd2 = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--theta",
        "0.1",
        "-s",
        "grow-diag",
    ]);
    assert_eq!(gd, gd2);
    // top-1 union candidates on the 2D matrix = Max-θ union at θ = 0 with first-index ties
    // (candidates keep the published tie rule).
    let c1 = run(&["candidates", s(&model), s(&src), s(&tgt), "-k", "1"]);
    let u0 = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--theta",
        "0",
        "-s",
        "union",
        "--ties",
        "first",
    ]);
    assert_eq!(c1, u0);
    // --scores: the same 2D matrix; its row maxima are the row:1 candidates, and the output is
    // identical at any thread count.
    let sc = run(&[
        "candidates",
        s(&model),
        s(&src),
        s(&tgt),
        "--scores",
        "-t",
        "1",
    ]);
    assert_eq!(
        sc,
        run(&[
            "candidates",
            s(&model),
            s(&src),
            s(&tgt),
            "--scores",
            "-t",
            "4"
        ])
    );
    let r1 = run(&[
        "candidates",
        s(&model),
        s(&src),
        s(&tgt),
        "--strategy",
        "row:1",
    ]);
    for (sl, cl) in sc.lines().zip(r1.lines()) {
        let mut best: std::collections::BTreeMap<u32, (u32, f32)> = Default::default();
        for cell in sl.split_whitespace() {
            let (ij, x) = cell.split_once(':').unwrap();
            let (i, j) = ij.split_once('-').unwrap();
            let (i, j, x): (u32, u32, f32) =
                (i.parse().unwrap(), j.parse().unwrap(), x.parse().unwrap());
            let e = best.entry(i).or_insert((j, x));
            if x > e.1 {
                *e = (j, x);
            }
        }
        let want: Vec<String> = best.iter().map(|(i, (j, _))| format!("{i}-{j}")).collect();
        assert_eq!(cl.split_whitespace().collect::<Vec<_>>(), want);
    }
}

/// Links per line, with the two sides exchanged if `swap`, sorted.
fn links(text: &str, swap: bool) -> Vec<Vec<(u32, u32)>> {
    text.lines()
        .map(|l| {
            let mut v: Vec<(u32, u32)> = l
                .split_whitespace()
                .map(|t| {
                    let (a, b) = t.split_once('-').unwrap();
                    let (a, b) = (a.parse().unwrap(), b.parse().unwrap());
                    if swap {
                        (b, a)
                    } else {
                        (a, b)
                    }
                })
                .collect();
            v.sort();
            v
        })
        .collect()
}

#[test]
fn swapping_sides_swaps_fwd_and_inv() {
    // Dice is exactly symmetric in floating point (MI agrees only to ~1e-12, which can move
    // ties), so the swapped corpus gives bitwise transposed matrices.
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let (a, b) = (d.path().join("ab"), d.path().join("ba"));
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&a),
        "-q",
        "--metric",
        "dice",
        "-s",
        "union",
    ]);
    run(&[
        "train",
        s(&tgt),
        s(&src),
        "-o",
        s(&b),
        "-q",
        "--metric",
        "dice",
        "-s",
        "union",
    ]);
    let r = |p: &str| read(&d.path().join(p));
    assert_eq!(
        links(&r("ab.fwd.pharaoh"), false),
        links(&r("ba.inv.pharaoh"), true)
    );
    assert_eq!(
        links(&r("ab.inv.pharaoh"), false),
        links(&r("ba.fwd.pharaoh"), true)
    );
    assert_eq!(
        links(&r("ab.union.pharaoh"), false),
        links(&r("ba.union.pharaoh"), true)
    );
}

#[test]
fn joint_solver_writes_joint_and_refuses_symmetrisation() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let p = d.path().join("j");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&p),
        "-q",
        "--solver",
        "threshold-all",
    ]);
    assert_eq!(
        read(&d.path().join("j.joint.pharaoh")).lines().count(),
        1500
    );
    assert!(!d.path().join("j.fwd.pharaoh").exists());
    let out = Command::new(BIN)
        .args([
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&p),
            "-q",
            "--solver",
            "threshold-all",
            "-s",
            "union",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("joint"));
    let out = Command::new(BIN)
        .args(["train", s(&src), s(&tgt), "--theta", "-1", "-o", s(&p)])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

fn caps_hold(text: &str, src_cap: usize, tgt_cap: usize) -> bool {
    text.lines().all(|line| {
        let mut si = std::collections::HashMap::new();
        let mut tj = std::collections::HashMap::new();
        for t in line.split_whitespace() {
            let (a, b) = t.split_once('-').unwrap();
            *si.entry(a.to_string()).or_insert(0) += 1;
            *tj.entry(b.to_string()).or_insert(0) += 1;
        }
        si.values().all(|&n| n <= src_cap) && tj.values().all(|&n| n <= tgt_cap)
    })
}

#[test]
fn greedy_solver_on_the_command_line() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("g.model");
    let greedy = [
        "--solver",
        "greedy",
        "--src-fertility",
        "1",
        "--tgt-fertility",
        "1",
        "--candidates",
        "union:2",
        "--theta",
        "0.05",
    ];
    let (p1, p8) = (d.path().join("g1"), d.path().join("g8"));
    for (p, t) in [(&p1, "1"), (&p8, "8")] {
        let mut args = vec!["train", s(&src), s(&tgt), "-o", s(p), "-q", "-t", t];
        args.extend(greedy);
        args.extend(["--save", s(&model)]);
        run(&args);
    }
    let joint = |p: &Path| read(&PathBuf::from(format!("{}.joint.pharaoh", p.display())));
    let a = joint(&p1);
    assert_eq!(a, joint(&p8), "identical at any thread count");
    assert_eq!(a.lines().count(), 1500);
    assert!(caps_hold(&a, 1, 1));
    assert!(!d.path().join("g1.fwd.pharaoh").exists());
    // align with the saved model gives the training output (on lines training did not skip).
    let out = d.path().join("aligned");
    let mut args = vec!["align", s(&model), s(&src), s(&tgt), "-o", s(&out), "-q"];
    args.extend(greedy);
    run(&args);
    for (k, (x, y)) in read(&out).lines().zip(a.lines()).enumerate() {
        if k % 97 != 0 {
            assert_eq!(x, y, "line {k}");
        }
    }
    // Default caps: target 1, source unlimited.
    let pd = d.path().join("gd");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pd),
        "-q",
        "--solver",
        "greedy",
    ]);
    let def = joint(&pd);
    assert!(caps_hold(&def, usize::MAX, 1));
    assert!(!caps_hold(&def, 1, 1), "some source word gets two links");
    // Penalty π gives the links of --theta π.
    let (pp, pt) = (d.path().join("pp"), d.path().join("pt"));
    for (p, extra) in [
        (&pp, ["--theta", "0", "--penalty", "0.3"]),
        (&pt, ["--theta", "0.3", "--penalty", "0"]),
    ] {
        let mut args = vec![
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(p),
            "-q",
            "--solver",
            "greedy",
            "--tgt-fertility",
            "0",
        ];
        args.extend(extra);
        run(&args);
    }
    assert_eq!(joint(&pp), joint(&pt));
    // A budget limits the links per line.
    let pb = d.path().join("pb");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&pb),
        "-q",
        "--solver",
        "greedy",
        "--theta",
        "0",
        "--tgt-fertility",
        "0",
        "--budget",
        "0.5",
    ]);
    let (s_text, t_text) = (read(&src), read(&tgt));
    for ((line, a), b) in joint(&pb).lines().zip(s_text.lines()).zip(t_text.lines()) {
        let (l, m) = (a.split_whitespace().count(), b.split_whitespace().count());
        // ⌈0.5 (l + m) / 2⌉
        assert!(line.split_whitespace().count() <= (l + m).div_ceil(4));
    }
    // Errors.
    let fails = |args: &[&str], msg: &str| {
        let o = Command::new(BIN).args(args).output().unwrap();
        assert!(!o.status.success(), "{args:?}");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(msg), "{args:?}: {e}");
    };
    let base = ["train", s(&src), s(&tgt), "-o", s(&pd), "-q"];
    for extra in [
        &["--src-fertility", "1"][..],
        &["--candidates", "row:1"],
        &["--budget", "1"],
        &["--penalty", "0.1"],
        &["--solver", "threshold-all", "--tgt-fertility", "2"],
    ] {
        fails(&[&base[..], extra].concat(), "need --solver greedy");
    }
    fails(
        &[&base[..], &["--solver", "greedy", "-s", "union"]].concat(),
        "joint",
    );
    fails(
        &[&base[..], &["--solver", "greedy", "--budget=-1"]].concat(),
        "budget",
    );
    fails(
        &[&base[..], &["--solver", "greedy", "--candidates", "top:3"]].concat(),
        "candidate strategy",
    );
}

/// the submodular objectives, lazy and full greedy, row weights and word-dependent
/// caps on the command line.
#[test]
fn submodular_greedy_on_the_command_line() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let joint = |p: &Path| read(&PathBuf::from(format!("{}.joint.pharaoh", p.display())));
    let train = |name: &str, extra: &[&str]| {
        let p = d.path().join(name);
        let mut args = vec![
            "train",
            s(&src),
            s(&tgt),
            "-o",
            s(&p),
            "-q",
            "--solver",
            "greedy",
        ];
        args.extend(extra);
        run(&args);
        joint(&p)
    };
    let sub = [
        "--alpha",
        "0.5",
        "--lambda",
        "0.5",
        "--weights",
        "row",
        "--word-caps",
        "at-least",
        "--theta",
        "0",
    ];
    let a = train("s1", &[&sub[..], &["-t", "1"]].concat());
    assert_eq!(a, train("s8", &[&sub[..], &["-t", "8"]].concat()));
    assert_eq!(
        a,
        train("sf", &[&sub[..], &["--full-greedy", "-t", "4"]].concat())
    );
    assert!(caps_hold(&a, usize::MAX, 5));
    assert!(
        !caps_hold(&a, usize::MAX, 1),
        "some target word gets k_j >= 2"
    );
    // α = 1 is the modular objective, with or without λ; α < 1 changes the links.
    let modular = train("m", &["--theta", "0.05"]);
    assert_eq!(modular, train("m1", &["--theta", "0.05", "--alpha", "1"]));
    assert_eq!(
        modular,
        train(
            "m2",
            &["--theta", "0.05", "--alpha", "1", "--lambda", "0.3"]
        )
    );
    assert_ne!(modular, train("h", &["--theta", "0.05", "--alpha", "0.5"]));
    // Row weights skip 2D normalisation, so --raw makes no difference.
    let r = train("r", &["--theta", "0.1", "--weights", "row"]);
    assert_eq!(
        r,
        train("rr", &["--theta", "0.1", "--weights", "row", "--raw"])
    );
    assert_ne!(r, train("d", &["--theta", "0.1"]));
    // Errors.
    let fails = |args: &[&str], msg: &str| {
        let o = Command::new(BIN).args(args).output().unwrap();
        assert!(!o.status.success(), "{args:?}");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(msg), "{args:?}: {e}");
    };
    let pd = d.path().join("e");
    let base = ["train", s(&src), s(&tgt), "-o", s(&pd), "-q"];
    for extra in [
        &["--alpha", "0.5"][..],
        &["--lambda", "0.5"],
        &["--full-greedy"],
        &["--weights", "row"],
        &["--word-caps", "printed"],
    ] {
        fails(&[&base[..], extra].concat(), "need --solver greedy");
    }
    let g = [&base[..], &["--solver", "greedy"]].concat();
    fails(&[&g[..], &["--alpha", "0"]].concat(), "alpha");
    fails(&[&g[..], &["--alpha", "1.5"]].concat(), "alpha");
    fails(&[&g[..], &["--lambda", "2"]].concat(), "lambda");
    fails(&[&g[..], &["--weights", "d"]].concat(), "weights");
    fails(&[&g[..], &["--word-caps", "most"]].concat(), "word-cap");
}

#[test]
fn candidates_strategies_on_the_command_line() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    let cands = |extra: &[&str]| {
        let mut args = vec!["candidates", s(&model), s(&src), s(&tgt)];
        args.extend(extra);
        run(&args)
    };
    assert_eq!(
        cands(&["--strategy", "union:2"]),
        cands(&["-k", "2", "--mode", "union"])
    );
    assert_eq!(cands(&["--strategy", "row:1"]), cands(&["--mode", "row"]));
    let all = cands(&["--strategy", "none"]);
    let (st, tt) = (read(&src), read(&tgt));
    for ((c, a), b) in all.lines().zip(st.lines()).zip(tt.lines()) {
        let n = a.split_whitespace().count() * b.split_whitespace().count();
        assert_eq!(c.split_whitespace().count(), n);
    }
    // Reciprocal-best ⊆ top-1 union; a threshold keeps fewer as it rises.
    let rec = cands(&["--strategy", "reciprocal"]);
    let u1 = cands(&["-k", "1"]);
    for (r, u) in rec.lines().zip(u1.lines()) {
        let u: Vec<&str> = u.split_whitespace().collect();
        assert!(r.split_whitespace().all(|x| u.contains(&x)));
    }
    let count = |t: &str| t.split_whitespace().count();
    let (t1, t5) = (
        cands(&["--strategy", "threshold:0.1"]),
        cands(&["--strategy", "threshold:0.5"]),
    );
    assert!(count(&t5) < count(&t1) && count(&t1) < count(&all));
    let o = Command::new(BIN)
        .args([
            "candidates",
            s(&model),
            s(&src),
            s(&tgt),
            "-k",
            "2",
            "--strategy",
            "row:1",
        ])
        .output()
        .unwrap();
    assert!(!o.status.success());
}
