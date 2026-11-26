//! Symmetrisation must reproduce Moses `symal`.
//!
//! `identical_to_symal_fixture` always runs, on the committed pairs in `tests/data/symal`.
//! The two large tests compare on MGIZA's own directional alignments; they need the reference
//! baseline runs (`reference/`, gitignored) and skip if those are absent.

use std::path::{Path, PathBuf};

use swa_common::symmetrize::{format_pharaoh, parse_pharaoh, symmetrize, Method};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn lines(p: &Path) -> Vec<String> {
    let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut v: Vec<String> = bytes
        .split(|&b| b == b'\n')
        .map(|l| String::from_utf8_lossy(l).into_owned())
        .collect();
    if bytes.ends_with(b"\n") {
        v.pop();
    }
    v
}

/// Compares our symmetrisation with the expected files, line by line; returns the lines compared.
/// Lines whose pair was shortened by the length-ratio rule are skipped when `skip_ratio` is set
/// (MGIZA's A3 links then refer to a truncated sentence).
fn compare(
    label: &str,
    src: &[String],
    tgt: &[String],
    fwd: &[String],
    inv: &[String],
    expected: &dyn Fn(Method) -> Vec<String>,
    skip_ratio: bool,
) -> usize {
    assert_eq!(
        src.len(),
        tgt.len(),
        "{label}: source and target line counts"
    );
    assert_eq!(
        src.len(),
        fwd.len(),
        "{label}: source and forward line counts"
    );
    assert_eq!(
        src.len(),
        inv.len(),
        "{label}: source and inverse line counts"
    );
    let mut compared_min = usize::MAX;
    for m in Method::ALL {
        let want = expected(m);
        assert_eq!(
            src.len(),
            want.len(),
            "{label} {m}: source and expected line counts"
        );
        let mut bad = 0;
        let mut n = 0;
        let mut skipped = 0;
        for k in 0..src.len() {
            let l = src[k].split_ascii_whitespace().count();
            let mm = tgt[k].split_ascii_whitespace().count();
            if skip_ratio && l.max(mm) > 9 * l.min(mm) {
                skipped += 1;
                continue;
            }
            n += 1;
            let got = format_pharaoh(&symmetrize(
                l,
                mm,
                &parse_pharaoh(&fwd[k]).unwrap(),
                &parse_pharaoh(&inv[k]).unwrap(),
                m,
            ));
            // symal prints links in an internal order; compare as sets (ours is sorted).
            let mut w = parse_pharaoh(&want[k]).unwrap();
            w.sort_unstable();
            let want_s = format_pharaoh(&w);
            if got != want_s {
                if bad < 3 {
                    eprintln!("{label} {m} line {k}: got '{got}' want '{want_s}'");
                }
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{label} {m}: {bad} of {n} lines differ from symal");
        assert!(n > 0, "{label} {m}: no lines were compared");
        eprintln!("{label} {m}: {n} lines identical to symal ({skipped} ratio>9 lines skipped)");
        compared_min = compared_min.min(n);
    }
    compared_min
}

fn check(pair: &str, size: &str) {
    let corp = root().join("reference/data/corpora").join(pair);
    let run = root()
        .join("reference/runs")
        .join(pair)
        .join(size)
        .join("mgiza-t20");
    if !run.join("fwd.final.pharaoh").exists() {
        eprintln!("skipping {pair}/{size}: no reference run");
        return;
    }
    let src = lines(&corp.join(format!("{size}.src")));
    let tgt = lines(&corp.join(format!("{size}.tgt")));
    let fwd = lines(&run.join("fwd.final.pharaoh"));
    let inv = lines(&run.join("inv.final.pharaoh"));
    compare(
        &format!("{pair}/{size}"),
        &src,
        &tgt,
        &fwd,
        &inv,
        &|m| lines(&run.join(format!("sym.final.{}.pharaoh", m.name()))),
        true,
    );
}

#[test]
fn identical_to_symal_fixture() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/symal");
    let n = compare(
        "fixture",
        &lines(&dir.join("src.txt")),
        &lines(&dir.join("tgt.txt")),
        &lines(&dir.join("fwd.pharaoh")),
        &lines(&dir.join("inv.pharaoh")),
        &|m| lines(&dir.join(format!("expected.{}", m.name()))),
        false,
    );
    assert!(n >= 30, "only {n} lines compared");
    eprintln!("fixture: {n} lines compared per method");
}

#[test]
fn identical_to_symal_enfr_medium() {
    check("enfr", "medium");
}

#[test]
fn identical_to_symal_roen_medium() {
    check("roen", "medium");
}
