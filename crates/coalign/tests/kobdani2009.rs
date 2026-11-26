//! The worked example of Kobdani, Fraser & Schütze 2009 (Tables 3 and 4), from
//! `tests/fixtures/kobdani2009/`: 2D normalisation of the printed MI matrix reproduces
//! the printed decision matrix within the tolerances of `expected.txt`, and Max-θ gives exactly
//! the 12 bold links for θ ∈ {0, 0.1, 0.2}; modular greedy with caps 1/1 gives Table 5's
//! competitive links.

use std::path::PathBuf;

use coalign::matrix::{normalize_2d, ScoreMatrix, SumScratch};
use coalign::solve::{Greedy, GreedyConfig, Link, Links, MaxTheta, Solver};

fn fixture(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/kobdani2009")
        .join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// A tab-separated matrix with a header row and a label column; `#` lines are comments.
fn read_tsv(name: &str) -> (usize, usize, Vec<f32>) {
    let text = fixture(name);
    let mut rows = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let m = rows.next().unwrap().split('\t').count() - 1;
    let mut v = Vec::new();
    let mut l = 0;
    for r in rows {
        let cells: Vec<f32> = r
            .split('\t')
            .skip(1)
            .map(|x| x.trim().parse().unwrap())
            .collect();
        assert_eq!(cells.len(), m, "row {r}");
        v.extend(cells);
        l += 1;
    }
    (l, m, v)
}

fn expected(key: &str) -> Vec<Link> {
    let text = fixture("expected.txt");
    let line = text.lines().find(|l| l.starts_with(key)).unwrap();
    let mut links: Vec<Link> = line
        .split_whitespace()
        .skip(1)
        .map(|t| {
            let (a, b) = t.split_once('-').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect();
    links.sort();
    links
}

fn normalised() -> (usize, usize, Vec<f32>, Vec<f32>) {
    let (l, m, raw) = read_tsv("M.tsv");
    assert_eq!((l, m), (11, 9));
    let mut d = raw.clone();
    normalize_2d(
        &mut ScoreMatrix::new(l, m, &mut d),
        &mut SumScratch::default(),
    );
    (l, m, raw, d)
}

#[test]
fn normalisation_reproduces_table_4() {
    let (l, m, raw, d) = normalised();
    let (l2, m2, paper) = read_tsv("D.tsv");
    assert_eq!((l, m), (l2, m2));
    let row_sum = |i: usize| raw[i * m..(i + 1) * m].iter().sum::<f32>();
    let col_sum = |j: usize| (0..l).map(|i| raw[i * m + j]).sum::<f32>();
    let mut worst = 0f32;
    for i in 0..l {
        for j in 0..m {
            let ours = 100.0 * d[i * m + j]; // the paper's 0-100 scale
            let diff = (ours - paper[i * m + j]).abs();
            worst = worst.max(diff);
            assert!(
                diff <= 0.7,
                "cell ({i},{j}): ours {ours:.2}, paper {}",
                paper[i * m + j]
            );
            if row_sum(i) >= 2.0 && col_sum(j) >= 2.0 {
                assert!(
                    diff <= 0.1,
                    "cell ({i},{j}) with large sums: ours {ours:.2}, paper {}",
                    paper[i * m + j]
                );
            }
        }
    }
    eprintln!("largest difference from Table 4: {worst:.3} (0-100 scale)");
}

#[test]
fn max_theta_gives_the_12_bold_links() {
    let (l, m, _, mut d) = normalised();
    let want = expected("max_theta");
    assert_eq!(want.len(), 12);
    for theta in [0.0, 0.1, 0.2] {
        let mat = ScoreMatrix::new(l, m, &mut d);
        let mut out = Links::default();
        MaxTheta::first(theta).solve(&mat, &mut Default::default(), &mut out);
        assert_eq!(out.joint, want, "θ = {theta}");
    }
    // Above the smallest linked value (21.4 on the paper's scale) links start to disappear.
    let mat = ScoreMatrix::new(l, m, &mut d);
    let mut out = Links::default();
    MaxTheta::first(0.22).solve(&mat, &mut Default::default(), &mut out);
    assert!(out.joint.len() < 12);
}

/// Modular greedy with caps 1/1 is competitive linking; on the raw matrix M it
/// gives the bold cells of Table 5, and so do candidate sets that keep them (top-1 rows ∪
/// columns does not: it drops "to"–"mich", (2,2)).
#[test]
fn greedy_caps_1_1_gives_the_competitive_links() {
    let (l, m, mut raw, _) = normalised();
    let want = expected("competitive");
    assert_eq!(want.len(), 9);
    for candidates in ["none", "threshold:0", "union:3"] {
        let cfg = GreedyConfig {
            src_cap: 1,
            tgt_cap: 1,
            candidates: candidates.parse().unwrap(),
            ..GreedyConfig::with_min_gain(0.0)
        };
        let mat = ScoreMatrix::new(l, m, &mut raw);
        let mut out = Links::default();
        Greedy::new(cfg).solve(&mat, &mut Default::default(), &mut out);
        assert_eq!(out.joint, want, "candidates {candidates}");
    }
}
