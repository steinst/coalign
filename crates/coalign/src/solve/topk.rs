//! Top-k candidate sets, for the candidate-recall ceiling of experiment E4.
//!
//! The candidate set is a set of links that a later solver may choose from. Its recall against
//! the gold sure links is the best recall any solver restricted to it can reach. Only cells with
//! a score `> 0` are candidates. Within a row (or column) cells are ranked by score, ties going
//! to the lower index, exactly as Max-θ breaks them, so top-1 rows ∪ top-1 columns at θ = 0 is
//! Max-θ's union.

use std::str::FromStr;

use super::Link;
use crate::matrix::ScoreMatrix;

/// Which top-k lists make up the candidate set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopKMode {
    /// The `k` best targets of each source position.
    Row,
    /// The `k` best sources of each target position.
    Col,
    /// Row ∪ column.
    Union,
}

impl FromStr for TopKMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "row" => Ok(TopKMode::Row),
            "col" => Ok(TopKMode::Col),
            "union" => Ok(TopKMode::Union),
            _ => Err(format!("unknown top-k mode {s:?} (row, col or union)")),
        }
    }
}

/// Scratch for [`topk`].
#[derive(Default)]
pub struct TopKScratch {
    idx: Vec<u16>,
    vals: Vec<f32>,
    mark: Vec<bool>,
}

/// The `k` best positions of `v` with value `> 0` (ties: lower index first), into `idx`.
fn best_k(v: &[f32], k: usize, idx: &mut Vec<u16>) {
    idx.clear();
    idx.extend(
        v.iter()
            .enumerate()
            .filter(|&(_, &x)| x > 0.0)
            .map(|(p, _)| p as u16),
    );
    // Stable sort by descending value keeps the lower index first among equal values.
    idx.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]));
    idx.truncate(k);
}

/// The top-k candidate set of `mat`, sorted by `(i, j)`.
pub fn topk(mat: &ScoreMatrix, k: usize, mode: TopKMode, s: &mut TopKScratch, out: &mut Vec<Link>) {
    out.clear();
    let (l, m) = (mat.l, mat.m);
    s.mark.clear();
    s.mark.resize(l * m, false);
    if matches!(mode, TopKMode::Row | TopKMode::Union) {
        for i in 0..l {
            best_k(mat.row(i), k, &mut s.idx);
            for &j in &s.idx {
                s.mark[i * m + j as usize] = true;
            }
        }
    }
    if matches!(mode, TopKMode::Col | TopKMode::Union) {
        for j in 0..m {
            s.vals.clear();
            s.vals.extend((0..l).map(|i| mat.get(i, j)));
            best_k(&s.vals, k, &mut s.idx);
            for &i in &s.idx {
                s.mark[i as usize * m + j] = true;
            }
        }
    }
    for (p, &b) in s.mark.iter().enumerate() {
        if b {
            out.push(((p / m) as u16, (p % m) as u16));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::{Links, MaxTheta, Solver};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn top1_union_is_max_theta_at_zero(
            (l, m, v) in (1usize..10, 1usize..10).prop_flat_map(|(l, m)| {
                let cell = prop_oneof![Just(0.0f32), Just(0.5f32), 0.0f32..1.0];
                (Just(l), Just(m), prop::collection::vec(cell, l * m))
            }),
            k in 1usize..5,
        ) {
            let mut buf = v.clone();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let mut s = TopKScratch::default();
            let mut out = Vec::new();
            topk(&mat, 1, TopKMode::Union, &mut s, &mut out);
            let mut links = Links::default();
            MaxTheta::first(0.0).solve(&mat, &mut Default::default(), &mut links);
            prop_assert_eq!(&out, &links.joint);
            topk(&mat, 1, TopKMode::Row, &mut s, &mut out);
            prop_assert_eq!(&out, &links.inv);
            topk(&mat, 1, TopKMode::Col, &mut s, &mut out);
            prop_assert_eq!(&out, &links.fwd);
            // Larger k only adds candidates, all with positive scores.
            let mut big = Vec::new();
            topk(&mat, k, TopKMode::Union, &mut s, &mut big);
            prop_assert!(links.joint.iter().all(|x| big.contains(x)));
            prop_assert!(big.iter().all(|&(i, j)| v[i as usize * m + j as usize] > 0.0));
            let mut row = Vec::new();
            topk(&mat, k, TopKMode::Row, &mut s, &mut row);
            for i in 0..l as u16 {
                prop_assert!(row.iter().filter(|x| x.0 == i).count() <= k);
            }
        }
    }
}
