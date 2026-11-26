//! Candidate generation: which links a solver may choose from.
//!
//! Pruning is a separate step from link selection and happens on the matrix the solver sees
//! (2D-normalised by default, so after normalisation; pruning before normalisation would change
//! the denominators and is a different algorithm, not implemented here). A candidate set is a
//! list of links sorted by `(i, j)`, without duplicates, so every solver reads candidates in the
//! same deterministic order.
//!
//! Strategies:
//!
//! - `none`: every cell, `l·m` candidates (zero cells included; a solver that adds only links
//!   with a positive gain never picks them).
//! - `threshold:θc`: cells with score `≥ θc` (writes `D ≥ θ_c`; non-strict, unlike
//!   the solvers' `> θ`).
//! - `row:K`, `col:K`, `union:K`: the `K` best targets of each source, the `K` best sources of
//!   each target, or both ([`crate::solve::topk`]; only cells `> 0`, ties to the lower index).
//! - `reciprocal`: cells that are the best of their row *and* of their column (`> 0`, ties to
//!   the lower index as in Max-θ), i.e. Max-θ's intersection at θ = 0.
//!
//! [`recall_ceiling`] measures on gold data the fraction of sure links a candidate set keeps:
//! the recall ceiling of any solver restricted to it (experiment E4).

use std::fmt;
use std::str::FromStr;

use crate::matrix::ScoreMatrix;
use crate::solve::topk::{topk, TopKMode, TopKScratch};
use crate::solve::Link;

/// A candidate-generation strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CandidateStrategy {
    /// Every cell.
    #[default]
    All,
    /// Cells with score `≥ θc`.
    Threshold(f32),
    /// Top-k per row, per column, or their union.
    TopK(TopKMode, usize),
    /// Best of its row and of its column.
    ReciprocalBest,
}

impl FromStr for CandidateStrategy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "unknown candidate strategy {s:?} (none, threshold:THETA, row:K, col:K, \
                 union:K or reciprocal)"
            )
        };
        match s {
            "none" => return Ok(CandidateStrategy::All),
            "reciprocal" => return Ok(CandidateStrategy::ReciprocalBest),
            _ => {}
        }
        let (name, arg) = s.split_once(':').ok_or_else(bad)?;
        match name {
            "threshold" => {
                let t: f32 = arg.parse().map_err(|_| bad())?;
                if !(t.is_finite() && t >= 0.0) {
                    return Err(format!(
                        "candidate threshold must be a finite number >= 0, got {arg}"
                    ));
                }
                Ok(CandidateStrategy::Threshold(t))
            }
            "row" | "col" | "union" => {
                let k: usize = arg.parse().map_err(|_| bad())?;
                if k == 0 {
                    return Err(format!("top-k candidates need k >= 1, got {s:?}"));
                }
                Ok(CandidateStrategy::TopK(name.parse()?, k))
            }
            _ => Err(bad()),
        }
    }
}

impl fmt::Display for CandidateStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CandidateStrategy::All => write!(f, "none"),
            CandidateStrategy::Threshold(t) => write!(f, "threshold:{t}"),
            CandidateStrategy::TopK(mode, k) => {
                let name = match mode {
                    TopKMode::Row => "row",
                    TopKMode::Col => "col",
                    TopKMode::Union => "union",
                };
                write!(f, "{name}:{k}")
            }
            CandidateStrategy::ReciprocalBest => write!(f, "reciprocal"),
        }
    }
}

/// Scratch for [`generate`], reused across sentences.
#[derive(Default)]
pub struct CandidateScratch {
    topk: TopKScratch,
    best: Vec<f32>,
    arg: Vec<u16>,
}

/// The candidate set of `mat` under `strategy`, sorted by `(i, j)`, into `out`.
pub fn generate(
    mat: &ScoreMatrix,
    strategy: CandidateStrategy,
    s: &mut CandidateScratch,
    out: &mut Vec<Link>,
) {
    out.clear();
    let (l, m) = (mat.l, mat.m);
    match strategy {
        CandidateStrategy::All => {
            for i in 0..l {
                out.extend((0..m).map(|j| (i as u16, j as u16)));
            }
        }
        CandidateStrategy::Threshold(t) => {
            for i in 0..l {
                for (j, &x) in mat.row(i).iter().enumerate() {
                    if x >= t {
                        out.push((i as u16, j as u16));
                    }
                }
            }
        }
        CandidateStrategy::TopK(mode, k) => topk(mat, k, mode, &mut s.topk, out),
        CandidateStrategy::ReciprocalBest => {
            if l == 0 || m == 0 {
                return;
            }
            // Column argmax, first row on ties (as Max-θ's fwd).
            s.best.clear();
            s.best.extend_from_slice(mat.row(0));
            s.arg.clear();
            s.arg.resize(m, 0);
            for i in 1..l {
                for ((b, a), &x) in s.best.iter_mut().zip(s.arg.iter_mut()).zip(mat.row(i)) {
                    if x > *b {
                        *b = x;
                        *a = i as u16;
                    }
                }
            }
            for i in 0..l {
                let r = mat.row(i);
                let (mut bj, mut bv) = (0usize, r[0]);
                for (j, &x) in r.iter().enumerate().skip(1) {
                    if x > bv {
                        bv = x;
                        bj = j;
                    }
                }
                if bv > 0.0 && s.arg[bj] as usize == i {
                    out.push((i as u16, bj as u16));
                }
            }
        }
    }
}

/// How many gold sure links a candidate set keeps (experiment E4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecallCeiling {
    /// Gold sure links.
    pub sure: u64,
    /// Gold sure links that are candidates.
    pub kept: u64,
    /// Candidates in total.
    pub candidates: u64,
}

impl RecallCeiling {
    /// `kept / sure`: the best recall any solver restricted to these candidates can reach
    /// (1 when there are no sure links).
    pub fn fraction(&self) -> f64 {
        if self.sure == 0 {
            1.0
        } else {
            self.kept as f64 / self.sure as f64
        }
    }
}

/// The recall ceiling of candidate sets against gold sure links, summed over pairs. Each item
/// is `(candidates, sure)` for one pair; both lists sorted by `(i, j)` without duplicates.
pub fn recall_ceiling<'a, I>(pairs: I) -> RecallCeiling
where
    I: IntoIterator<Item = (&'a [Link], &'a [Link])>,
{
    let mut r = RecallCeiling::default();
    for (cand, sure) in pairs {
        debug_assert!(cand.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(sure.windows(2).all(|w| w[0] < w[1]));
        r.candidates += cand.len() as u64;
        r.sure += sure.len() as u64;
        // Merge of two sorted lists.
        let (mut a, mut b) = (0, 0);
        while a < cand.len() && b < sure.len() {
            match cand[a].cmp(&sure[b]) {
                std::cmp::Ordering::Less => a += 1,
                std::cmp::Ordering::Greater => b += 1,
                std::cmp::Ordering::Equal => {
                    r.kept += 1;
                    a += 1;
                    b += 1;
                }
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::{Links, MaxTheta, Solver};
    use proptest::prelude::*;

    fn gen(l: usize, m: usize, v: &[f32], st: CandidateStrategy) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Vec::new();
        generate(&mat, st, &mut CandidateScratch::default(), &mut out);
        out
    }

    #[test]
    fn parse_and_display_round_trip() {
        for s in [
            "none",
            "threshold:0.1",
            "row:3",
            "col:1",
            "union:2",
            "reciprocal",
        ] {
            let c: CandidateStrategy = s.parse().unwrap();
            assert_eq!(c.to_string(), s);
        }
        for bad in [
            "",
            "row",
            "row:0",
            "threshold:-1",
            "threshold:x",
            "top:3",
            "row:-1",
        ] {
            assert!(bad.parse::<CandidateStrategy>().is_err(), "{bad}");
        }
    }

    #[test]
    fn small_example() {
        // 2 × 3:
        //   0.6 0.3 0.0
        //   0.5 0.1 0.4
        let v = [0.6, 0.3, 0.0, 0.5, 0.1, 0.4];
        assert_eq!(gen(2, 3, &v, CandidateStrategy::All).len(), 6);
        assert_eq!(
            gen(2, 3, &v, CandidateStrategy::Threshold(0.4)),
            [(0, 0), (1, 0), (1, 2)]
        );
        assert_eq!(
            gen(2, 3, &v, CandidateStrategy::Threshold(0.0)).len(),
            6,
            "θc = 0 keeps zero cells (≥)"
        );
        assert_eq!(
            gen(2, 3, &v, CandidateStrategy::TopK(TopKMode::Row, 1)),
            [(0, 0), (1, 0)]
        );
        assert_eq!(
            gen(2, 3, &v, CandidateStrategy::TopK(TopKMode::Col, 1)),
            [(0, 0), (0, 1), (1, 2)]
        );
        assert_eq!(gen(2, 3, &v, CandidateStrategy::ReciprocalBest), [(0, 0)]);
    }

    /// Synthetic gold with known ceilings.
    #[test]
    fn recall_ceiling_on_synthetic_gold() {
        // Pair 1: 3 × 3, diagonal gold; the off-diagonal (0,1) is row 0's best, so top-1 rows
        // miss (0,0). Pair 2: 2 × 2, gold (1,0), no positive score anywhere in row 1.
        let v1 = [0.4, 0.5, 0.1, 0.0, 0.7, 0.2, 0.1, 0.0, 0.9];
        let v2 = [0.3, 0.2, 0.0, 0.0];
        let gold1: Vec<Link> = vec![(0, 0), (1, 1), (2, 2)];
        let gold2: Vec<Link> = vec![(1, 0)];
        let ceil = |st: CandidateStrategy| {
            let c1 = gen(3, 3, &v1, st);
            let c2 = gen(2, 2, &v2, st);
            recall_ceiling([(&c1[..], &gold1[..]), (&c2[..], &gold2[..])])
        };
        let all = ceil(CandidateStrategy::All);
        assert_eq!((all.sure, all.kept, all.candidates), (4, 4, 13));
        assert_eq!(all.fraction(), 1.0);
        let row1 = ceil(CandidateStrategy::TopK(TopKMode::Row, 1));
        // Row bests: (0,1), (1,1), (2,2); pair 2: (0,0).
        assert_eq!((row1.kept, row1.candidates), (2, 4));
        assert_eq!(row1.fraction(), 0.5);
        let col1 = ceil(CandidateStrategy::TopK(TopKMode::Col, 1));
        // Column bests: (0,0), (1,1), (2,2); pair 2: (0,0), (0,1).
        assert_eq!((col1.kept, col1.candidates), (3, 5));
        assert_eq!(col1.fraction(), 0.75);
        let thr = ceil(CandidateStrategy::Threshold(0.45));
        // (0,1), (1,1), (2,2) in pair 1; nothing in pair 2.
        assert_eq!((thr.kept, thr.candidates), (2, 3));
        let rec = ceil(CandidateStrategy::ReciprocalBest);
        // (1,1), (2,2); pair 2: (0,0).
        assert_eq!((rec.kept, rec.candidates), (2, 3));
        // No sure links: ceiling 1.
        assert_eq!(recall_ceiling(std::iter::empty()).fraction(), 1.0);
    }

    fn arb_matrix() -> impl Strategy<Value = (usize, usize, Vec<f32>)> {
        (1usize..10, 1usize..10).prop_flat_map(|(l, m)| {
            let cell = prop_oneof![Just(0.0f32), Just(0.5f32), 0.0f32..1.0];
            (Just(l), Just(m), prop::collection::vec(cell, l * m))
        })
    }

    proptest! {
        #[test]
        fn strategies_are_consistent((l, m, v) in arb_matrix(), k in 1usize..4, t in 0.0f32..1.0) {
            let all = gen(l, m, &v, CandidateStrategy::All);
            prop_assert_eq!(all.len(), l * m);
            for st in [
                CandidateStrategy::All,
                CandidateStrategy::Threshold(t),
                CandidateStrategy::TopK(TopKMode::Row, k),
                CandidateStrategy::TopK(TopKMode::Col, k),
                CandidateStrategy::TopK(TopKMode::Union, k),
                CandidateStrategy::ReciprocalBest,
            ] {
                let c = gen(l, m, &v, st);
                prop_assert!(c.windows(2).all(|w| w[0] < w[1]), "sorted, no duplicates");
                prop_assert!(c.iter().all(|&(i, j)| (i as usize) < l && (j as usize) < m));
            }
            let thr = gen(l, m, &v, CandidateStrategy::Threshold(t));
            let want: Vec<Link> = all.iter().copied().filter(|&(i, j)| v[i as usize * m + j as usize] >= t).collect();
            prop_assert_eq!(thr, want);
            // Reciprocal-best = Max-θ's fwd ∩ inv at θ = 0.
            let mut buf = v.clone();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let mut links = Links::default();
            MaxTheta::first(0.0).solve(&mat, &mut Default::default(), &mut links);
            let inter: Vec<Link> = links.fwd.iter().copied().filter(|x| links.inv.contains(x)).collect();
            prop_assert_eq!(gen(l, m, &v, CandidateStrategy::ReciprocalBest), inter);
            // Union = row ∪ col.
            let mut u = gen(l, m, &v, CandidateStrategy::TopK(TopKMode::Row, k));
            u.extend(gen(l, m, &v, CandidateStrategy::TopK(TopKMode::Col, k)));
            u.sort();
            u.dedup();
            prop_assert_eq!(gen(l, m, &v, CandidateStrategy::TopK(TopKMode::Union, k)), u);
        }

        #[test]
        fn recall_ceiling_equals_naive_count(
            (l, m, v) in arb_matrix(),
            gold_bits in prop::collection::vec(any::<bool>(), 81),
            k in 1usize..3,
        ) {
            let gold: Vec<Link> = (0..l * m).filter(|&p| gold_bits[p]).map(|p| ((p / m) as u16, (p % m) as u16)).collect();
            let c = gen(l, m, &v, CandidateStrategy::TopK(TopKMode::Union, k));
            let r = recall_ceiling([(&c[..], &gold[..])]);
            let kept = gold.iter().filter(|g| c.contains(g)).count() as u64;
            prop_assert_eq!(r.kept, kept);
            prop_assert_eq!(r.sure, gold.len() as u64);
            prop_assert_eq!(r.candidates, c.len() as u64);
        }
    }
}
