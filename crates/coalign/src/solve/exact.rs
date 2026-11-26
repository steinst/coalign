//! Brute-force optimum over feasible link subsets ("Exact reference"). Tests only:
//! it enumerates all `2^|E|` subsets of a candidate set with `|E| ≤ 20`.
//!
//! The objective is any function of the link set, so the same checker serves the modular
//! objective, the penalised `G(A) = F(A) − π|A|` and the submodular objectives.
//! Feasibility: at most `src_cap[i]` links on source `i`, `tgt_cap[j]` on target `j`, and at most
//! `max_links` links in total.

use super::Link;

/// Largest candidate set [`exact`] accepts.
pub const MAX_EXACT: usize = 20;

/// The optimum found by [`exact`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExactResult {
    /// An optimal link set, sorted (the first one enumerated among equal values).
    pub links: Vec<Link>,
    /// Its objective value.
    pub value: f64,
    /// Number of feasible subsets whose value is within `tol` of the optimum (1 = unique).
    pub n_optimal: usize,
}

/// Maximise `f` over the feasible subsets of `cands` (sorted by `(i, j)`, at most
/// [`MAX_EXACT`]). `f` receives each subset as a sorted slice. Values within `tol` of the best
/// count as ties in [`ExactResult::n_optimal`].
pub fn exact<F>(
    cands: &[Link],
    src_cap: &[u16],
    tgt_cap: &[u16],
    max_links: usize,
    tol: f64,
    mut f: F,
) -> ExactResult
where
    F: FnMut(&[Link]) -> f64,
{
    let n = cands.len();
    assert!(
        n <= MAX_EXACT,
        "exact solver: {n} candidates (at most {MAX_EXACT})"
    );
    let mut src_used = vec![0u16; src_cap.len()];
    let mut tgt_used = vec![0u16; tgt_cap.len()];
    let mut subset: Vec<Link> = Vec::with_capacity(n);
    let mut values: Vec<f64> = Vec::new();
    let mut best = ExactResult {
        links: Vec::new(),
        value: f64::NEG_INFINITY,
        n_optimal: 0,
    };
    'mask: for mask in 0u32..(1u32 << n) {
        if mask.count_ones() as usize > max_links {
            continue;
        }
        src_used.iter_mut().for_each(|x| *x = 0);
        tgt_used.iter_mut().for_each(|x| *x = 0);
        subset.clear();
        for (k, &(i, j)) in cands.iter().enumerate() {
            if mask >> k & 1 == 1 {
                let (i, j) = (i as usize, j as usize);
                src_used[i] += 1;
                tgt_used[j] += 1;
                if src_used[i] > src_cap[i] || tgt_used[j] > tgt_cap[j] {
                    continue 'mask;
                }
                subset.push(cands[k]);
            }
        }
        let v = f(&subset);
        values.push(v);
        if v > best.value {
            best.value = v;
            best.links.clone_from(&subset);
        }
    }
    // Count against the final optimum, not the running best (earlier values that were within
    // tolerance of a smaller running best may be outside it of the true one).
    best.n_optimal = values.iter().filter(|&&v| v >= best.value - tol).count();
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_example() {
        // 2 × 2, caps 1/1: the diagonal (0.9 + 0.8) beats the greedy-looking 1.0 + 0.1.
        let w = [0.9f64, 1.0, 0.1, 0.8];
        let cands: Vec<Link> = vec![(0, 0), (0, 1), (1, 0), (1, 1)];
        let f = |a: &[Link]| {
            a.iter()
                .map(|&(i, j)| w[i as usize * 2 + j as usize])
                .sum::<f64>()
        };
        let r = exact(&cands, &[1, 1], &[1, 1], usize::MAX, 1e-12, f);
        assert_eq!(r.links, [(0, 0), (1, 1)]);
        assert!((r.value - 1.7).abs() < 1e-12);
        assert_eq!(r.n_optimal, 1);
        // No caps: everything.
        let r = exact(&cands, &[9, 9], &[9, 9], usize::MAX, 1e-12, f);
        assert_eq!(r.links.len(), 4);
        // Budget of one link: the largest weight.
        let r = exact(&cands, &[9, 9], &[9, 9], 1, 1e-12, f);
        assert_eq!(r.links, [(0, 1)]);
        // Target cap 1 only: per-column best.
        let r = exact(&cands, &[9, 9], &[1, 1], usize::MAX, 1e-12, f);
        assert_eq!(r.links, [(0, 0), (0, 1)]);
    }

    #[test]
    fn ties_count_only_values_within_tolerance_of_the_final_optimum() {
        // Subset values 0, 0.6, 1.2, 1.8 (weights 0.6 and 1.2): with tolerance 1 only 1.2 and
        // 1.8 are within 1 of the optimum 1.8.
        let w = [0.6f64, 1.2];
        let cands: Vec<Link> = vec![(0, 0), (1, 1)];
        let f = |a: &[Link]| a.iter().map(|&(i, _)| w[i as usize]).sum::<f64>();
        let r = exact(&cands, &[1, 1], &[1, 1], usize::MAX, 1.0, f);
        assert_eq!(r.links, [(0, 0), (1, 1)]);
        assert_eq!(r.n_optimal, 2);
        let r = exact(&cands, &[1, 1], &[1, 1], usize::MAX, 0.0, f);
        assert_eq!(r.n_optimal, 1);
    }

    #[test]
    fn ties_are_counted_and_empty_set_is_feasible() {
        let cands: Vec<Link> = vec![(0, 0), (0, 1)];
        let r = exact(&cands, &[1], &[1, 1], usize::MAX, 1e-12, |a| a.len() as f64);
        assert_eq!(r.n_optimal, 2);
        assert_eq!(r.links, [(0, 0)]);
        // A negative objective: the empty set wins.
        let r = exact(&cands, &[1], &[1, 1], usize::MAX, 1e-12, |a| {
            -(a.len() as f64)
        });
        assert!(r.links.is_empty());
        assert_eq!(r.value, 0.0);
    }
}
