//! The default pipeline: `train` and `align` without link-selection
//! options run it, and it equals three commands (a first pass with the diagonal
//! prior and Moore C, then the feedback pass over that first pass's links).

use std::path::{Path, PathBuf};
use std::process::Command;

use coalign::driver::DEFAULT_PIPELINE;
use coalign::feedback::FeedbackScore;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

/// A corpus with repeated words, some reordering, an extra word now and then, an empty line
/// and duplicated pairs.
fn corpus(dir: &Path) -> (PathBuf, PathBuf) {
    let mut x: u64 = 7;
    let mut next = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let (mut src, mut tgt) = (String::new(), String::new());
    for k in 0..1500 {
        let n = 2 + next(12) as usize;
        let ws: Vec<u64> = (0..n).map(|_| next(30) * next(30) / 30).collect();
        let s: Vec<String> = ws.iter().map(|w| format!("s{w}")).collect();
        let mut t: Vec<String> = ws.iter().map(|w| format!("t{w}")).collect();
        if n > 3 && k % 3 == 0 {
            t.swap(0, n - 1);
        }
        if next(3) == 0 {
            t.push(format!("t{}", next(50)));
        }
        if k == 77 {
            src.push('\n');
        } else {
            src.push_str(&s.join(" "));
            src.push('\n');
        }
        tgt.push_str(&t.join(" "));
        tgt.push('\n');
        if k % 250 == 0 {
            src.push_str(&s.join(" "));
            src.push('\n');
            tgt.push_str(&t.join(" "));
            tgt.push('\n');
        }
    }
    let (a, b) = (dir.join("c.src"), dir.join("c.tgt"));
    std::fs::write(&a, src).unwrap();
    std::fs::write(&b, tgt).unwrap();
    (a, b)
}

fn run(args: &[&str]) -> (String, String) {
    let out = Command::new(BIN).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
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

/// form of the default: (first-pass options, second-pass options).
fn three_command_form() -> (Vec<String>, Vec<String>) {
    let d = DEFAULT_PIPELINE;
    let base = vec![
        "--metric".to_string(),
        d.metric.name(),
        "--fitness".into(),
        format!("diag:{}", d.diag_prior),
        "--solver".into(),
        "moore".into(),
    ];
    let mut first = base.clone();
    first.extend([
        "--token-select".into(),
        format!("c:{}", d.first_hi),
        "--theta".into(),
        d.theta.to_string(),
    ]);
    let score = match d.feedback {
        FeedbackScore::Lp => "lp".to_string(),
        FeedbackScore::Lpd(x) => format!("lpd:{x}"),
    };
    let mut second = base;
    second.extend([
        "--feedback".into(),
        score,
        if d.fb_normalize {
            "--fb-2d"
        } else {
            "--fb-raw"
        }
        .into(),
        "--token-select".into(),
        format!("c:{}", d.hi),
        "--fb-theta".into(),
        d.fb_theta.to_string(),
    ]);
    (first, second)
}

#[test]
fn train_and_align_without_options_run_the_default_pipeline() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    let def = d.path().join("def");
    let (_, err) = run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&def),
        "--save",
        s(&model),
        "-t",
        "4",
    ]);
    assert!(err.contains("pipeline\t--metric"), "{err}");
    let out = read(&d.path().join("def.joint.pharaoh"));
    assert!(!d.path().join("def.fwd.pharaoh").exists());
    assert_eq!(out.lines().count(), read(&src).lines().count());
    assert!(out.lines().filter(|l| !l.is_empty()).count() > 1000);

    // the same at 1 and 8 threads
    let one = d.path().join("one");
    run(&["train", s(&src), s(&tgt), "-o", s(&one), "-t", "1", "-q"]);
    assert_eq!(read(&d.path().join("one.joint.pharaoh")), out);
    let eight = d.path().join("eight");
    run(&["train", s(&src), s(&tgt), "-o", s(&eight), "-t", "8", "-q"]);
    assert_eq!(read(&d.path().join("eight.joint.pharaoh")), out);

    // the explicit options the pipeline prints
    let explicit = d.path().join("explicit");
    let mut args: Vec<String> = ["train", s(&src), s(&tgt), "-o", s(&explicit), "-q"]
        .iter()
        .map(|x| x.to_string())
        .collect();
    args.extend(DEFAULT_PIPELINE.args());
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    run(&a);
    assert_eq!(read(&d.path().join("explicit.joint.pharaoh")), out);

    // three commands: a first pass with the prior, then the feedback pass
    let (first_opts, second_opts) = three_command_form();
    let first = d.path().join("first.pharaoh");
    let mut a1 = vec!["align", s(&model), s(&src), s(&tgt), "-o", s(&first), "-q"];
    a1.extend(first_opts.iter().map(String::as_str));
    run(&a1);
    let mut a2 = vec![
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "--feedback-links",
        s(&first),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ];
    a2.extend(second_opts.iter().map(String::as_str));
    assert_eq!(run(&a2).0, out);

    // align without options: the pipeline over the text being aligned
    assert_eq!(
        run(&["align", s(&model), s(&src), s(&tgt), "-q", "-t", "3"]).0,
        out
    );
    // a speed option keeps the default
    assert_eq!(
        run(&[
            "align",
            s(&model),
            s(&src),
            s(&tgt),
            "-q",
            "--hash-rows",
            "0"
        ])
        .0,
        out
    );
}

#[test]
fn any_selection_option_turns_the_default_off() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    for opt in [
        &["--theta", "0.2"][..],
        &["-s", "union"],
        &["--metric", "mi"],
        &["--solver", "max-theta"],
    ] {
        let p = d.path().join("x");
        let mut a = vec!["train", s(&src), s(&tgt), "-o", s(&p), "-q"];
        a.extend_from_slice(opt);
        let (_, err) = run(&a);
        assert!(!err.contains("pipeline"));
        assert!(d.path().join("x.fwd.pharaoh").exists(), "{opt:?}");
        assert!(d.path().join("x.inv.pharaoh").exists(), "{opt:?}");
        std::fs::remove_file(d.path().join("x.fwd.pharaoh")).unwrap();
    }
    // Max-θ with θ 0.2 and grow-diag-final-and, as before the default changed
    let (a, _) = run(&["align", s(&model), s(&src), s(&tgt), "--theta", "0.2", "-q"]);
    let (b, _) = run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "--solver",
        "max-theta",
        "-s",
        "grow-diag-final-and",
        "-q",
    ]);
    assert_eq!(a, b);
}

#[test]
fn diag_prior_is_the_diag_fitness_term_on_every_pass() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    let one = |extra: &[&str]| {
        let mut a = vec!["align", s(&model), s(&src), s(&tgt), "-q", "--theta", "0.1"];
        a.extend_from_slice(extra);
        run(&a).0
    };
    let p = one(&["--diag-prior", "1.5"]);
    assert_eq!(p, one(&["--fitness", "diag:1.5"]));
    assert_ne!(p, one(&[]));
    // first pass: train with the prior equals align with the diag term
    let t = d.path().join("t");
    run(&[
        "train",
        s(&src),
        s(&tgt),
        "-o",
        s(&t),
        "-q",
        "--diag-prior",
        "1.5",
        "--theta",
        "0.1",
        "-s",
        "intersection",
    ]);
    assert_eq!(
        read(&d.path().join("t.intersection.pharaoh")),
        one(&["--fitness", "diag:1.5", "-s", "intersection"])
    );
}

#[test]
fn first_token_select_needs_a_moore_feedback_run() {
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = corpus(d.path());
    let model = d.path().join("m.bin");
    run(&["train", s(&src), s(&tgt), "--save", s(&model), "-q"]);
    let base = ["align", s(&model), s(&src), s(&tgt), "-q"];
    let mut a = base.to_vec();
    a.extend_from_slice(&["--solver", "moore", "--first-token-select", "c:0.3"]);
    assert!(fails(&a).contains("--first-token-select needs"));
    let mut b = base.to_vec();
    b.extend_from_slice(&["--feedback", "lp", "--first-token-select", "c:0.3"]);
    assert!(fails(&b).contains("--first-token-select needs"));
    let mut c = base.to_vec();
    c.extend_from_slice(&["--diag-prior", "inf"]);
    assert!(fails(&c).contains("--diag-prior"));
    // A and the default (no --first-token-select) are the same first pass
    let mut x = base.to_vec();
    x.extend_from_slice(&[
        "--solver",
        "moore",
        "--feedback",
        "lp",
        "--token-select",
        "c:0.5",
    ]);
    let mut y = x.clone();
    y.extend_from_slice(&["--first-token-select", "a"]);
    let mut z = x.clone();
    z.extend_from_slice(&["--first-token-select", "c:0.3"]);
    assert_eq!(run(&x).0, run(&y).0);
    // C in the first pass equals a separate first pass with --token-select c:0.3
    let first = d.path().join("first.pharaoh");
    run(&[
        "align",
        s(&model),
        s(&src),
        s(&tgt),
        "-q",
        "-o",
        s(&first),
        "--solver",
        "moore",
        "--token-select",
        "c:0.3",
    ]);
    let mut w = base.to_vec();
    w.extend_from_slice(&[
        "--solver",
        "moore",
        "--feedback",
        "lp",
        "--token-select",
        "c:0.5",
        "--feedback-links",
        s(&first),
        "--feedback-corpus",
        s(&src),
        s(&tgt),
    ]);
    assert_eq!(run(&z).0, run(&w).0);
}
