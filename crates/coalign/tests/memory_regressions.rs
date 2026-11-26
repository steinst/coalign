//! Pre-release review and : memory regressions, measured at the CLI.
//!
//! Peak RSS comes from `/usr/bin/time -f %M` (skipped where it is absent). Margins are far
//! below the effects measured on the unfixed code.

use std::path::Path;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

fn time_available() -> bool {
    Path::new("/usr/bin/time").exists()
}

/// Run the CLI under `/usr/bin/time`; return (stdout, stderr of the tool, peak RSS in KiB).
fn run_rss(args: &[&str]) -> (Vec<u8>, String, u64) {
    let d = tempfile::tempdir().unwrap();
    let tf = d.path().join("time");
    let out = Command::new("/usr/bin/time")
        .args(["-f", "%M", "-o"])
        .arg(&tf)
        .arg(BIN)
        .args(args)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{args:?}: {err}");
    let kib = std::fs::read_to_string(&tf)
        .unwrap()
        .lines()
        .last()
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    (out.stdout, err, kib)
}

/// the numeric value of a class label does not change the output or the memory.
#[test]
fn sparse_class_labels_do_not_inflate_the_class_tables() {
    if !time_available() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n);
    std::fs::write(p("s"), "a b\na\nb\n").unwrap();
    std::fs::write(p("t"), "x y\nx\ny\n").unwrap();
    let model = p("m.bin");
    let (_, _, _) = run_rss(&[
        "train",
        p("s").to_str().unwrap(),
        p("t").to_str().unwrap(),
        "-o",
        p("first").to_str().unwrap(),
        "--save",
        model.to_str().unwrap(),
        "-q",
    ]);
    let mut results = Vec::new();
    for label in [0u32, 1000] {
        std::fs::write(p("s.cls"), format!("a\t{label}\n")).unwrap();
        std::fs::write(p("t.cls"), format!("x\t{label}\n")).unwrap();
        let (out, _, kib) = run_rss(&[
            "align",
            model.to_str().unwrap(),
            p("s").to_str().unwrap(),
            p("t").to_str().unwrap(),
            "-q",
            "-t",
            "1",
            "--solver",
            "moore",
            "--metric",
            "dice",
            "--feedback",
            "lpd",
            "--fitness",
            "cls:2",
            "--classes",
            p("s.cls").to_str().unwrap(),
            p("t.cls").to_str().unwrap(),
        ]);
        results.push((kib, out));
    }
    assert!(!results[0].1.is_empty());
    assert_eq!(
        results[0].1, results[1].1,
        "the output depends on the label"
    );
    assert!(
        results[1].0 < results[0].0 + 8 * 1024,
        "peak RSS {} KiB with label 1000 against {} KiB with label 0",
        results[1].0,
        results[0].0
    );
}

/// Resident set size of a running process in MiB (Linux `/proc`).
fn rss_mib(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let kib: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib / 1024)
}

/// the first-pass model is freed before the feedback counts are collected. The process RSS
/// is read as the CLI reports the end of the first selection (`time align`) and of feedback
/// counting (`time feedback_count`); the stage lines are printed in order, so the second reading
/// is taken after the model would have been dropped. Both words of a pair are one type, so the
/// first-pass lexicon (about 100 MiB here) is far larger than the feedback links.
#[test]
fn the_first_pass_model_is_freed_before_feedback_counting() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    if !Path::new("/proc/self/status").exists() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let (src, tgt) = (d.path().join("s"), d.path().join("t"));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let (mut s, mut t) = (String::new(), String::new());
    for _ in 0..4000 {
        let mut a = Vec::new();
        for _ in 0..40 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            a.push((state >> 33) % 20000);
        }
        s.push_str(&a.iter().map(|w| format!("w{w} ")).collect::<String>());
        t.push_str(&a.iter().map(|w| format!("v{w} ")).collect::<String>());
        s.push('\n');
        t.push('\n');
    }
    std::fs::write(&src, s).unwrap();
    std::fs::write(&tgt, t).unwrap();
    let mut child = Command::new(BIN)
        .args(["train"])
        .arg(&src)
        .arg(&tgt)
        .arg("-o")
        .arg(d.path().join("o"))
        .args(["-t", "2"])
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    let (mut after_align, mut after_feedback) = (None, None);
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        let line = line.unwrap();
        if line.starts_with("time\talign") && after_align.is_none() {
            after_align = rss_mib(pid);
        } else if line.starts_with("time\tfeedback_count") {
            after_feedback = rss_mib(pid);
        }
    }
    assert!(child.wait().unwrap().success());
    let (a, f) = (after_align.unwrap(), after_feedback.unwrap());
    // measured: 128 MiB after the first selection; 130 MiB (kept) against 22 MiB (freed)
    assert!(
        a >= 80,
        "the first pass holds {a} MiB, the test needs a larger corpus"
    );
    assert!(
        f * 2 < a,
        "{f} MiB resident after feedback counting against {a} MiB after the first selection"
    );
}

/// `candidates --scores` writes its lines as the matrices are scored. 10,000 pairs of
/// unknown 64-word sentences have no cell above zero (the output is empty lines) but their
/// dense matrices were 156 MiB when all of them were kept.
#[test]
fn candidate_scores_are_written_without_keeping_every_matrix() {
    if !time_available() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n);
    let s = |n: &str| p(n).to_str().unwrap().to_owned();
    std::fs::write(p("s"), "a b\na\nb\na b\n").unwrap();
    std::fs::write(p("t"), "x y\nx\ny\ny x\n").unwrap();
    let model = s("m.bin");
    run_rss(&[
        "train",
        &s("s"),
        &s("t"),
        "-o",
        &s("first"),
        "--save",
        &model,
        "-q",
    ]);

    let row = |pre: &str| {
        (0..64)
            .map(|i| format!("{pre}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (us, ut) = (row("q") + "\n", row("r") + "\n");
    std::fs::write(p("us"), us.repeat(10_000)).unwrap();
    std::fs::write(p("ut"), ut.repeat(10_000)).unwrap();
    let mut outs = Vec::new();
    for threads in ["1", "4"] {
        let (out, _, kib) = run_rss(&[
            "candidates",
            &model,
            &s("us"),
            &s("ut"),
            "--scores",
            "-t",
            threads,
        ]);
        assert_eq!(out, "\n".repeat(10_000).into_bytes());
        assert!(kib < 64 * 1024, "{threads} threads: peak RSS {kib} KiB");
        outs.push(out);
    }
    assert_eq!(outs[0], outs[1]);

    // Known words: non-empty lines, mixed with empty ones, identical at any thread count.
    let mixed = "a b\nq q\nb\n\na\n".repeat(3000);
    let other = "x y\nr r\ny\nx\nx\n".repeat(3000);
    std::fs::write(p("ms"), &mixed).unwrap();
    std::fs::write(p("mt"), &other).unwrap();
    let args = |t: &'static str| {
        [
            "candidates",
            &model,
            &s("ms"),
            &s("mt"),
            "--scores",
            "-t",
            t,
        ]
        .map(String::from)
    };
    let run = |t| {
        let a = args(t);
        run_rss(&a.iter().map(String::as_str).collect::<Vec<_>>()).0
    };
    let (one, eight) = (run("1"), run("8"));
    assert_eq!(one, eight);
    let text = String::from_utf8(one).unwrap();
    assert_eq!(text.lines().count(), 15_000);
    assert!(text.lines().next().unwrap().contains(':'));
    assert_eq!(text.lines().nth(1).unwrap(), "");
}

/// a write error in either output path is an error exit, not a silent truncation.
#[test]
fn output_write_errors_are_reported() {
    if !Path::new("/dev/full").exists() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n).to_str().unwrap().to_owned();
    std::fs::write(p("s"), "a b\na\nb\n".repeat(50_000)).unwrap();
    std::fs::write(p("t"), "x y\nx\ny\n".repeat(50_000)).unwrap();
    let model = p("m.bin");
    run_rss(&[
        "train",
        &p("s"),
        &p("t"),
        "-o",
        &p("o"),
        "--save",
        &model,
        "-q",
    ]);
    let (s, t) = (p("s"), p("t"));
    for args in [
        vec!["align", &model, &s, &t, "-q"],
        vec!["candidates", &model, &s, &t, "--scores"],
    ] {
        let full = std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/full")
            .unwrap();
        let out = Command::new(BIN).args(&args).stdout(full).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?}: exit 0 on a full disk");
        assert!(err.contains("space"), "{args:?}: {err}");
    }
}

/// the `diag` factor tables are cached up to a byte budget. Sixteen distinct `diag:L`
/// terms over every length pair up to 64 kept 528 MiB of tables for the life of the process.
/// The output does not depend on whether a table was cached or on the thread count.
#[test]
fn diagonal_factor_tables_stay_within_a_byte_budget() {
    if !time_available() {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n).to_str().unwrap().to_owned();
    std::fs::write(p("s"), "a b\na\nb\n").unwrap();
    std::fs::write(p("t"), "x y\nx\ny\n").unwrap();
    let model = p("m.bin");
    run_rss(&[
        "train",
        &p("s"),
        &p("t"),
        "-o",
        &p("o"),
        "--save",
        &model,
        "-q",
    ]);
    let (mut src, mut tgt) = (String::new(), String::new());
    let words = |pre: &str, n: usize| {
        (0..n)
            .map(|i| format!("{pre}{}", i % 5))
            .collect::<Vec<_>>()
            .join(" ")
    };
    for l in 1..=64 {
        for m in 1..=64 {
            src.push_str(&(words("a", l) + "\n"));
            tgt.push_str(&(words("x", m) + "\n"));
        }
    }
    std::fs::write(p("ds"), src).unwrap();
    std::fs::write(p("dt"), tgt).unwrap();
    let terms: Vec<String> = (1..=16)
        .map(|k| format!("diag:{}", k as f32 / 10.0))
        .collect();
    let terms = terms.join(",");
    let mut runs = Vec::new();
    for t in ["1", "8"] {
        let (out, _, kib) = run_rss(&[
            "align",
            &model,
            &p("ds"),
            &p("dt"),
            "-q",
            "-t",
            t,
            "--fitness",
            &terms,
        ]);
        assert!(!out.is_empty());
        assert!(kib < 200 * 1024, "{t} threads: peak RSS {kib} KiB");
        runs.push(out);
    }
    assert_eq!(runs[0], runs[1]);
}
