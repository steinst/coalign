//! Max-θ and threshold-all linking (Kobdani et al. 2009, eqs. 10–12).
//!
//! - `inv`: each source `i` links to `argmax_j D[i,j]` if that maximum is `> θ`.
//! - `fwd`: each target `j` links to `argmax_i D[i,j]` if that maximum is `> θ`.
//! - Max-θ, the published method, is `fwd ∪ inv` (gizapp's `union`).
//! - Threshold-all (θ-Linking): every cell `> θ`.
//!
//! Comparisons are strict, so θ = 0 never links a zero cell. Ties (exactly equal `f32` values)
//! go to the lowest index ([`Ties::First`], the published method) or to the cell nearest the
//! diagonal, `|(i+½)/l − (j+½)/m|` smallest (compared exactly as the integer
//! `|(2i+1)·m − (2j+1)·l|`), then the lowest index ([`Ties::Positional`], the
//! default since : a token of a repeated word type links its nearest partner instead of
//! every token linking the first one).

/// How Max-θ breaks ties between equal maxima of a row or column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ties {
    /// Lowest index (Kobdani et al.; gizapp).
    First,
    /// Nearest the diagonal, then lowest index.
    #[default]
    Positional,
}

impl std::str::FromStr for Ties {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "first" => Ok(Ties::First),
            "positional" => Ok(Ties::Positional),
            _ => Err(format!("unknown tie rule {s:?} (first, positional)")),
        }
    }
}

impl std::fmt::Display for Ties {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Ties::First => "first",
            Ties::Positional => "positional",
        })
    }
}

/// Distance of cell `(i, j)` from the diagonal of an `l × m` matrix, scaled by the common
/// factor `2·l·m`: `|(i+½)/l − (j+½)/m| · 2lm = |(2i+1)·m − (2j+1)·l|`. Exact in integers, so
/// equidistant cells compare equal (the float form rounded them apart: one source token against
/// twelve targets linked 6 instead of the lower of the two equidistant 5 and 6).
///
/// Bound: positions and lengths are `u16` (at most 65,535), so each product is below
/// 131,071 · 65,535 < 2^34 and the difference fits `u64` (indeed `i64`) with room to spare.
fn diag_dist(i: usize, j: usize, l: usize, m: usize) -> u64 {
    debug_assert!(i < l && j < m && l <= u16::MAX as usize && m <= u16::MAX as usize);
    ((2 * i as u64 + 1) * m as u64).abs_diff((2 * j as u64 + 1) * l as u64)
}

use super::{union_sorted, Directions, Links, Solver};
use crate::matrix::ScoreMatrix;

/// Max-θ linking: row and column argmaxes above `theta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaxTheta {
    pub theta: f32,
    pub ties: Ties,
}

impl MaxTheta {
    /// First-index ties (the published method).
    pub fn first(theta: f32) -> MaxTheta {
        MaxTheta {
            theta,
            ties: Ties::First,
        }
    }
}

/// Scratch for [`MaxTheta`].
#[derive(Default)]
pub struct MaxThetaScratch {
    best: Vec<f32>,
    arg: Vec<u16>,
}

impl Solver for MaxTheta {
    type Scratch = MaxThetaScratch;

    fn directions(&self) -> Directions {
        Directions::Both
    }

    fn solve(&self, mat: &ScoreMatrix, s: &mut MaxThetaScratch, out: &mut Links) {
        out.clear();
        let (l, m) = (mat.l, mat.m);
        if l == 0 || m == 0 {
            return;
        }
        let pos = self.ties == Ties::Positional;
        // inv: row argmax; ties by the rule.
        for i in 0..l {
            let r = mat.row(i);
            let (mut bj, mut bv) = (0usize, r[0]);
            for (j, &x) in r.iter().enumerate().skip(1) {
                if x > bv || (pos && x == bv && diag_dist(i, j, l, m) < diag_dist(i, bj, l, m)) {
                    bv = x;
                    bj = j;
                }
            }
            if bv > self.theta {
                out.inv.push((i as u16, bj as u16));
            }
        }
        // fwd: column argmax, scanning rows in ascending order so the first index wins.
        s.best.clear();
        s.best.extend_from_slice(mat.row(0));
        s.arg.clear();
        s.arg.resize(m, 0);
        for i in 1..l {
            for (j, ((b, a), &x)) in s
                .best
                .iter_mut()
                .zip(s.arg.iter_mut())
                .zip(mat.row(i))
                .enumerate()
            {
                if x > *b
                    || (pos && x == *b && diag_dist(i, j, l, m) < diag_dist(*a as usize, j, l, m))
                {
                    *b = x;
                    *a = i as u16;
                }
            }
        }
        for j in 0..m {
            if s.best[j] > self.theta {
                out.fwd.push((s.arg[j], j as u16));
            }
        }
        out.fwd.sort_unstable();
        union_sorted(&out.fwd, &out.inv, &mut out.joint);
    }
}

/// Threshold-all (θ-Linking): every cell above `theta`. A joint solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThresholdAll {
    pub theta: f32,
}

impl Solver for ThresholdAll {
    type Scratch = ();

    fn directions(&self) -> Directions {
        Directions::Joint
    }

    fn solve(&self, mat: &ScoreMatrix, _: &mut (), out: &mut Links) {
        out.clear();
        for i in 0..mat.l {
            for (j, &x) in mat.row(i).iter().enumerate() {
                if x > self.theta {
                    out.joint.push((i as u16, j as u16));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{normalize_2d, SumScratch};
    use crate::solve::Link;
    use proptest::prelude::*;
    use swa_common::symmetrize::{symmetrize, Method};

    fn solve<S: Solver>(solver: &S, l: usize, m: usize, v: &[f32]) -> Links {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Links::default();
        solver.solve(&mat, &mut S::Scratch::default(), &mut out);
        out
    }

    #[test]
    fn all_zero_matrix_gives_no_links() {
        for theta in [0.0, 0.2] {
            let r = solve(&MaxTheta::first(theta), 3, 4, &[0.0; 12]);
            assert_eq!(r, Links::default());
            let r = solve(&ThresholdAll { theta }, 3, 4, &[0.0; 12]);
            assert_eq!(r, Links::default());
        }
    }

    #[test]
    fn strict_threshold() {
        let r = solve(&MaxTheta::first(0.5), 1, 2, &[0.5, 0.25]);
        assert!(r.joint.is_empty());
        let r = solve(&MaxTheta::first(0.4999), 1, 2, &[0.5, 0.25]);
        assert_eq!(r.inv, [(0, 0)]);
        assert_eq!(r.fwd, [(0, 0)]); // column 1's best (0.25) is below θ
        let r = solve(&ThresholdAll { theta: 0.25 }, 1, 2, &[0.5, 0.25]);
        assert_eq!(r.joint, [(0, 0)]);
    }

    #[test]
    fn one_token_sentences() {
        let r = solve(&MaxTheta::first(0.0), 1, 1, &[0.7]);
        assert_eq!(
            (r.fwd, r.inv, r.joint),
            (vec![(0, 0)], vec![(0, 0)], vec![(0, 0)])
        );
        let r = solve(&MaxTheta::first(0.0), 1, 3, &[0.1, 0.7, 0.7]);
        assert_eq!(r.inv, [(0, 1)]);
        assert_eq!(r.fwd, [(0, 0), (0, 1), (0, 2)]);
        let r = solve(&MaxTheta::first(0.0), 0, 3, &[]);
        assert_eq!(r, Links::default());
    }

    /// B6: one source token against twelve equal targets. Columns 5 and 6 are equally far from
    /// the midpoint (6.0 of 12), so the lower index, 5, wins; the float distance gave 6.
    #[test]
    fn positional_ties_are_exact_in_both_directions() {
        let p = MaxTheta {
            theta: 0.0,
            ties: Ties::Positional,
        };
        // 1 × 12: inv picks a column, fwd links every column to row 0.
        let r = solve(&p, 1, 12, &[1.0; 12]);
        assert_eq!(r.inv, [(0, 5)]);
        // 12 × 1: fwd picks a row (the transposed case), inv links every row.
        let r = solve(&p, 12, 1, &[1.0; 12]);
        assert_eq!(r.fwd, [(5, 0)]);
        // Both tie orders: the candidate arrives before and after the incumbent. Mirror the
        // equal pair in a 1 × 4 row (columns 1 and 2 equidistant): lower index again.
        let r = solve(&p, 1, 4, &[0.0, 1.0, 1.0, 0.0]);
        assert_eq!(r.inv, [(0, 1)]);
        let r = solve(&p, 4, 1, &[0.0, 1.0, 1.0, 0.0]);
        assert_eq!(r.fwd, [(1, 0)]);
        // A strictly nearer cell later in the scan still wins over an earlier farther one.
        let r = solve(&p, 1, 5, &[1.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(r.inv, [(0, 2)]);
        let r = solve(&p, 1, 5, &[0.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(r.inv, [(0, 2)]);
    }

    #[test]
    fn diag_dist_is_the_exact_integer_numerator() {
        assert_eq!(diag_dist(0, 5, 1, 12), 1); // |1·12 − 11·1|
        assert_eq!(diag_dist(0, 6, 1, 12), 1); // |1·12 − 13·1|
                                               // The largest supported lengths do not overflow.
        let n = u16::MAX as usize;
        assert_eq!(diag_dist(0, n - 1, n, n), (2 * n as u64 - 2) * n as u64);
    }

    #[test]
    fn repeated_types_tie_to_the_first_index() {
        // Source positions 0 and 2 are the same word: identical rows. Target positions 1 and 3
        // are the same word: identical columns.
        let row_a = [0.1, 0.6, 0.2, 0.6];
        let row_b = [0.3, 0.1, 0.5, 0.1];
        let v: Vec<f32> = [row_a, row_b, row_a].concat();
        let r = solve(&MaxTheta::first(0.0), 3, 4, &v);
        // inv: rows 0 and 2 both pick column 1 (first of the tied 1 and 3).
        assert_eq!(r.inv, [(0, 1), (1, 2), (2, 1)]);
        // fwd: columns 1 and 3 both pick row 0 (first of the tied 0 and 2); column 0 → row 1.
        assert_eq!(r.fwd, [(0, 1), (0, 3), (1, 0), (1, 2)]);
    }

    /// The definition, written out with no shared code.
    fn naive(theta: f32, l: usize, m: usize, v: &[f32]) -> (Vec<Link>, Vec<Link>) {
        let mut fwd = vec![];
        let mut inv = vec![];
        for i in 0..l {
            let mut b = 0;
            for j in 0..m {
                if v[i * m + j] > v[i * m + b] {
                    b = j;
                }
            }
            if v[i * m + b] > theta {
                inv.push((i as u16, b as u16));
            }
        }
        for j in 0..m {
            let mut b = 0;
            for i in 0..l {
                if v[i * m + j] > v[b * m + j] {
                    b = i;
                }
            }
            if v[b * m + j] > theta {
                fwd.push((b as u16, j as u16));
            }
        }
        fwd.sort();
        (fwd, inv)
    }

    fn arb_matrix() -> impl Strategy<Value = (usize, usize, Vec<f32>)> {
        (1usize..14, 1usize..14).prop_flat_map(|(l, m)| {
            // A few distinct values, so ties are common.
            let cell = prop_oneof![
                2 => Just(0.0f32),
                2 => prop::sample::select(vec![0.1f32, 0.25, 0.5]),
                4 => 0.0f32..1.0,
            ];
            (Just(l), Just(m), prop::collection::vec(cell, l * m))
        })
    }

    proptest! {
        #[test]
        fn max_theta_properties((l, m, v) in arb_matrix(), theta in prop_oneof![Just(0.0f32), 0.0f32..0.6]) {
            let r = solve(&MaxTheta::first(theta), l, m, &v);
            let (fwd, inv) = naive(theta, l, m, &v);
            prop_assert_eq!(&r.fwd, &fwd);
            prop_assert_eq!(&r.inv, &inv);
            for a in [&r.fwd, &r.inv, &r.joint].iter().flat_map(|x| x.iter()) {
                prop_assert!((a.0 as usize) < l && (a.1 as usize) < m);
                prop_assert!(v[a.0 as usize * m + a.1 as usize] > theta);
            }
            for x in [&r.fwd, &r.inv, &r.joint] {
                prop_assert!(x.windows(2).all(|w| w[0] < w[1]), "sorted, no duplicates");
            }
            // fwd: at most one link per target; inv: at most one per source.
            let mut seen_t = vec![false; m];
            for &(_, j) in &r.fwd { prop_assert!(!seen_t[j as usize]); seen_t[j as usize] = true; }
            let mut seen_s = vec![false; l];
            for &(i, _) in &r.inv { prop_assert!(!seen_s[i as usize]); seen_s[i as usize] = true; }
            // union: equal to gizapp's union symmetrisation of the two directions.
            let w = |x: &[Link]| x.iter().map(|&(i, j)| (i as u32, j as u32)).collect::<Vec<_>>();
            let sym = symmetrize(l, m, &w(&r.fwd), &w(&r.inv), Method::Union);
            prop_assert_eq!(sym, w(&r.joint));
        }

        #[test]
        fn swapping_sides_swaps_fwd_and_inv((l, m, v) in arb_matrix(), theta in 0.0f32..0.5, normalise in any::<bool>()) {
            let t: Vec<f32> = (0..m * l).map(|k| v[(k % l) * m + k / l]).collect();
            let (mut a, mut b) = (v.clone(), t.clone());
            if normalise {
                normalize_2d(&mut ScoreMatrix::new(l, m, &mut a), &mut SumScratch::default());
                normalize_2d(&mut ScoreMatrix::new(m, l, &mut b), &mut SumScratch::default());
            }
            let r = solve(&MaxTheta::first(theta), l, m, &a);
            let rt = solve(&MaxTheta::first(theta), m, l, &b);
            let flip = |x: &[Link]| { let mut y: Vec<Link> = x.iter().map(|&(i, j)| (j, i)).collect(); y.sort(); y };
            prop_assert_eq!(flip(&rt.inv), r.fwd);
            prop_assert_eq!(flip(&rt.fwd), r.inv);
            prop_assert_eq!(flip(&rt.joint), r.joint);
        }

        /// Positional ties against a naive reference (each direction's argmax by value, then
        /// distance from the diagonal, then index), and swapping the sides.
        #[test]
        fn positional_ties((l, m, v) in arb_matrix(), theta in prop_oneof![Just(0.0f32), 0.0f32..0.6]) {
            let p = MaxTheta { theta, ties: Ties::Positional };
            let r = solve(&p, l, m, &v);
            let pick = |cells: Vec<(usize, usize)>| -> Option<(usize, usize)> {
                let mut best: Option<(usize, usize)> = None;
                for c in cells {
                    best = match best {
                        None => Some(c),
                        Some(b) => {
                            let (x, y) = (v[c.0 * m + c.1], v[b.0 * m + b.1]);
                            if x > y || (x == y && diag_dist(c.0, c.1, l, m) < diag_dist(b.0, b.1, l, m)) { Some(c) } else { Some(b) }
                        }
                    };
                }
                best.filter(|&(i, j)| v[i * m + j] > theta)
            };
            let inv: Vec<Link> = (0..l).filter_map(|i| pick((0..m).map(|j| (i, j)).collect())).map(|(i, j)| (i as u16, j as u16)).collect();
            let mut fwd: Vec<Link> = (0..m).filter_map(|j| pick((0..l).map(|i| (i, j)).collect())).map(|(i, j)| (i as u16, j as u16)).collect();
            fwd.sort();
            prop_assert_eq!(&r.inv, &inv);
            prop_assert_eq!(&r.fwd, &fwd);
            let t: Vec<f32> = (0..m * l).map(|k| v[(k % l) * m + k / l]).collect();
            let rt = solve(&p, m, l, &t);
            let flip = |x: &[Link]| { let mut y: Vec<Link> = x.iter().map(|&(i, j)| (j, i)).collect(); y.sort(); y };
            prop_assert_eq!(flip(&rt.inv), r.fwd);
            prop_assert_eq!(flip(&rt.fwd), r.inv);
            // without ties the rules agree
            if v.iter().filter(|&&x| x > 0.0).count() == {
                let mut u: Vec<u32> = v.iter().filter(|&&x| x > 0.0).map(|x| x.to_bits()).collect();
                u.sort_unstable();
                u.dedup();
                u.len()
            } {
                prop_assert_eq!(r.joint, solve(&MaxTheta::first(theta), l, m, &v).joint);
            }
        }

        #[test]
        fn threshold_all_is_every_cell_above_theta((l, m, v) in arb_matrix(), theta in 0.0f32..0.6) {
            let r = solve(&ThresholdAll { theta }, l, m, &v);
            let want: Vec<Link> = (0..l * m).filter(|&k| v[k] > theta).map(|k| ((k / m) as u16, (k % m) as u16)).collect();
            prop_assert_eq!(r.joint, want);
            prop_assert!(r.fwd.is_empty() && r.inv.is_empty());
        }
    }
}
