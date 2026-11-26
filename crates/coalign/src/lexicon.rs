//! The lexicon: co-occurrence counts plus scores materialised for one metric.
//!
//! Scores are computed once, in parallel, as `f32` parallel to the CSR `cols` array, so that
//! alignment time does no logarithms. Each entry depends only on its own counts, so the result
//! is identical at any thread count.
//!
//! **Row lookup.** Alignment needs, for one source type, the scores of the sorted distinct
//! target types of a sentence. [`Lexicon::row_scores_merge`] walks the row and the targets
//! together (`O(row + m)`), [`Lexicon::row_scores_bsearch`] searches the row once per target
//! (`O(m log row)`), and [`Lexicon::row_scores`] picks between them. The crossover constant
//! [`BSEARCH_FACTOR`] comes.

use rayon::prelude::*;
use std::sync::Arc;

use crate::cooc::CoocCounts;
use crate::metric::{Contingency, Metric};

/// Use binary search when `m · (log2(row) + 1) · BSEARCH_FACTOR < row`, else merge-walk.
/// Set from the crossover measurement.
pub const BSEARCH_FACTOR: f64 = 4.0;

/// Which association pairs to drop before alignment (experiment E3: rare pairs, rare words,
/// and a cap on the partners of frequent words). The default drops nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prune {
    /// Drop pairs that co-occur in fewer than this many sentence pairs (`c_st`).
    pub min_cooc: u32,
    /// Drop every pair of a word that occurs in fewer than this many sentence pairs (`c_s`,
    /// `c_t`).
    pub min_df: u32,
    /// Keep a pair only if its score is among the `top_k` largest of its source row or of its
    /// target column (0 = no cap). Ties with the `k`-th score are kept. Frequent words have the
    /// longest rows, so this caps their partners (and the entries a pruned lexicon stores).
    pub top_k: u32,
}

impl Prune {
    /// Whether nothing is dropped.
    pub fn is_none(&self) -> bool {
        self.min_cooc <= 1 && self.min_df <= 1 && self.top_k == 0
    }
}

/// Counts and (optionally) materialised scores for one metric.
#[derive(Clone, Debug)]
pub struct Lexicon {
    /// Shared: a clone of the lexicon (a cut-off copy, say) or one built over a model's counts
    /// does not copy them.
    counts: Arc<CoocCounts>,
    metric: Option<Metric>,
    scores: Vec<f32>,
    /// Whether [`Lexicon::mask`] zeroed some scores.
    masked: bool,
    /// Whether the scores were given directly ([`Lexicon::with_scores`]), not computed for a
    /// metric.
    external: bool,
}

impl Lexicon {
    /// A lexicon without scores (enough for saving and for [`Lexicon::contingency`]).
    pub fn new(counts: impl Into<Arc<CoocCounts>>) -> Lexicon {
        Lexicon {
            counts: counts.into(),
            metric: None,
            scores: Vec::new(),
            masked: false,
            external: false,
        }
    }

    /// A lexicon whose scores (parallel to `counts.cols()`, finite and `>= 0`) were computed
    /// elsewhere, e.g. the LP/LPd scores of a feedback round ([`crate::feedback`]).
    ///
    /// # Panics
    /// If the lengths differ or a score is negative or not finite.
    pub fn with_scores(counts: impl Into<Arc<CoocCounts>>, scores: Vec<f32>) -> Lexicon {
        let counts = counts.into();
        assert_eq!(counts.nnz(), scores.len(), "one score per stored pair");
        assert!(
            scores.iter().all(|x| x.is_finite() && *x >= 0.0),
            "scores must be finite and >= 0"
        );
        Lexicon {
            counts,
            metric: None,
            scores,
            masked: false,
            external: true,
        }
    }

    /// Set every score below `min` to 0 (Moore's LLR >= 1 cut-off, applied after
    /// materialising; re-materialising restores the scores).
    pub fn cutoff(&mut self, min: f32) {
        self.assert_scored();
        self.scores.par_iter_mut().for_each(|x| {
            if *x < min {
                *x = 0.0;
            }
        });
        self.masked = true;
    }

    /// A lexicon with scores for `metric`, using the current rayon pool.
    pub fn with_metric(counts: impl Into<Arc<CoocCounts>>, metric: Metric) -> Lexicon {
        let mut l = Lexicon::new(counts);
        l.materialize(metric);
        l
    }

    /// Whether the scores were changed after materialising ([`Lexicon::cutoff`],
    /// [`Lexicon::mask`]); materialising again restores them.
    pub fn is_masked(&self) -> bool {
        self.masked
    }

    /// The underlying counts.
    pub fn counts(&self) -> &CoocCounts {
        &self.counts
    }

    /// Give back the counts, dropping the scores (a copy if another holder shares them).
    pub fn into_counts(self) -> CoocCounts {
        Arc::try_unwrap(self.counts).unwrap_or_else(|a| (*a).clone())
    }

    /// The metric the scores were computed for, if any.
    pub fn metric(&self) -> Option<Metric> {
        self.metric
    }

    /// The materialised scores, parallel to `counts().cols()`.
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// Bytes held by the scores.
    pub fn scores_bytes(&self) -> usize {
        self.scores.len() * 4
    }

    /// A lexicon with scores for `metric`, or an error if the metric is undefined for the
    /// counts' [`CountMode`](crate::cooc::CountMode).
    pub fn try_with_metric(
        counts: impl Into<Arc<CoocCounts>>,
        metric: Metric,
    ) -> Result<Lexicon, String> {
        let mut l = Lexicon::new(counts);
        l.try_materialize(metric)?;
        Ok(l)
    }

    /// Compute the scores of every stored pair for `metric` (parallel, deterministic).
    /// Replaces earlier scores. A no-op if they are already for `metric`.
    ///
    /// # Panics
    /// If `metric` is undefined for the counts' mode (see [`Lexicon::try_materialize`]).
    pub fn materialize(&mut self, metric: Metric) {
        if let Err(e) = self.try_materialize(metric) {
            panic!("{e}");
        }
    }

    /// As [`Lexicon::materialize`], but refuses a metric that the counts' mode does not
    /// support: every metric needs `Binary` counts, except Dice, which on
    /// `Frequency` counts is token Dice `2·c_uv / (f_u + f_v)`. `MaxOccurrence` counts have no
    /// metric yet (they are LP's denominators).
    pub fn try_materialize(&mut self, metric: Metric) -> Result<(), String> {
        let mode = self.counts.mode();
        if !metric.supports(mode) {
            return Err(format!(
                "metric {metric} is undefined for {mode} counts (no valid contingency table)"
            ));
        }
        if self.metric == Some(metric) && !self.masked {
            return Ok(());
        }
        let token_dice = mode == crate::cooc::CountMode::Frequency;
        let cc = &self.counts;
        let (n, row_ptr) = (cc.n as u64, cc.row_ptr());
        let mut scores = vec![0f32; cc.nnz()];
        // Disjoint per-row output slices, as in counting.
        let mut slices = Vec::with_capacity(cc.n_src());
        let mut rest = scores.as_mut_slice();
        for s in 0..cc.n_src() {
            let (a, b) = rest.split_at_mut((row_ptr[s + 1] - row_ptr[s]) as usize);
            slices.push(a);
            rest = b;
        }
        slices
            .into_par_iter()
            .enumerate()
            .with_max_len(256)
            .for_each(|(s, out)| {
                swa_common::cancel::check();
                let (cols, counts) = cc.row(s as u32);
                let c_s = cc.src_df[s] as u64;
                for ((o, &t), &c) in out.iter_mut().zip(cols).zip(counts) {
                    let c_t = cc.tgt_df[t as usize] as u64;
                    if token_dice {
                        *o = (2.0 * c as f64 / (c_s + c_t) as f64) as f32;
                        continue;
                    }
                    // Cannot fail: the counts were validated when the table was built or loaded.
                    *o = Contingency::from_counts(c as u64, c_s, c_t, n)
                        .map_or(0.0, |tab| metric.score(&tab) as f32);
                }
            });
        self.scores = scores;
        self.metric = Some(metric);
        self.masked = false;
        self.external = false;
        Ok(())
    }

    /// Set the scores of source units with `keep_src[s] == false` and of target units with
    /// `keep_tgt[t] == false` to 0 (the unit filters). A zero row or column adds
    /// nothing to 2D normalisation and is never selected (selection is strict `> θ` with
    /// `θ ≥ 0`), so this is the same as removing those units from every matrix. Missing entries
    /// count as kept. Re-materialising restores the unmasked scores.
    ///
    /// # Panics
    /// If no metric was materialised.
    pub fn mask(&mut self, keep_src: &[bool], keep_tgt: &[bool]) {
        self.assert_scored();
        let cc = &self.counts;
        let rp = cc.row_ptr();
        let cols = cc.cols();
        let keep = |v: &[bool], x: usize| v.get(x).copied().unwrap_or(true);
        self.scores
            .par_iter_mut()
            .enumerate()
            .with_min_len(1 << 16)
            .for_each(|(k, o)| {
                if !keep(keep_tgt, cols[k] as usize) {
                    *o = 0.0;
                }
            });
        for s in 0..cc.n_src() {
            if !keep(keep_src, s) {
                self.scores[rp[s] as usize..rp[s + 1] as usize].fill(0.0);
            }
        }
        self.masked = true;
    }

    /// Rare/frequent handling of the materialised scores (experiment E3): set to 0
    /// the scores of pairs that `p` drops. Like [`Lexicon::cutoff`], this equals removing those
    /// pairs from the lexicon (a 0 never wins a link at `θ ≥ 0`); materialising again restores
    /// them. Returns the number of stored pairs with a non-zero score afterwards (the entries a
    /// pruned lexicon would keep). Identical at any thread count: every decision depends only on
    /// the counts and scores, and the column thresholds come from a sort with a total order.
    ///
    /// # Panics
    /// If no metric was materialised.
    pub fn prune(&mut self, p: &Prune) -> usize {
        self.assert_scored();
        if !p.is_none() {
            let cc = &self.counts;
            let rp = cc.row_ptr();
            let cols = cc.cols();
            let cnt = cc.counts();
            let k = p.top_k as usize;
            // Column thresholds: the k-th largest score of each target column (0 = keep all).
            let col_min: Vec<f32> = if k > 0 {
                let mut keys: Vec<u64> = cols
                    .par_iter()
                    .zip(self.scores.par_iter())
                    .filter(|(_, &x)| x > 0.0)
                    .map(|(&t, &x)| ((t as u64) << 32) | (u32::MAX - x.to_bits()) as u64)
                    .collect();
                keys.par_sort_unstable();
                let mut th = vec![0f32; cc.n_tgt()];
                let mut a = 0;
                while a < keys.len() {
                    let t = (keys[a] >> 32) as usize;
                    let mut b = a;
                    while b < keys.len() && (keys[b] >> 32) as usize == t {
                        b += 1;
                    }
                    if b - a > k {
                        th[t] = f32::from_bits(u32::MAX - (keys[a + k - 1] as u32));
                    }
                    a = b;
                }
                th
            } else {
                Vec::new()
            };
            let (src_df, tgt_df) = (&cc.src_df, &cc.tgt_df);
            let mut slices = Vec::with_capacity(cc.n_src());
            let mut rest = self.scores.as_mut_slice();
            for s in 0..cc.n_src() {
                let (a, b) = rest.split_at_mut((rp[s + 1] - rp[s]) as usize);
                slices.push(a);
                rest = b;
            }
            slices
                .into_par_iter()
                .enumerate()
                .with_max_len(256)
                .for_each(|(s, out)| {
                    let base = rp[s] as usize;
                    if src_df[s] < p.min_df {
                        out.fill(0.0);
                        return;
                    }
                    // Row threshold: the k-th largest score of the row.
                    let row_min = if k > 0 && out.iter().filter(|&&x| x > 0.0).count() > k {
                        let mut v: Vec<f32> = out.iter().copied().filter(|&x| x > 0.0).collect();
                        let (_, kth, _) = v.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
                        *kth
                    } else {
                        0.0
                    };
                    for (q, x) in out.iter_mut().enumerate() {
                        let t = cols[base + q] as usize;
                        let drop = cnt[base + q] < p.min_cooc
                            || tgt_df[t] < p.min_df
                            || (k > 0 && *x < row_min && *x < col_min[t]);
                        if drop {
                            *x = 0.0;
                        }
                    }
                });
            self.masked = true;
        }
        self.scores.par_iter().filter(|&&x| x > 0.0).count()
    }

    fn assert_scored(&self) {
        assert!(
            self.metric.is_some() || self.external,
            "Lexicon: scores were not materialised (call materialize first)"
        );
    }

    /// Score of `(s, t)`: 0 for pairs that never co-occur and for ids out of range.
    ///
    /// # Panics
    /// If no metric was materialised.
    pub fn score(&self, s: u32, t: u32) -> f32 {
        self.assert_scored();
        let rp = self.counts.row_ptr();
        let Some(&a) = rp.get(s as usize) else {
            return 0.0;
        };
        let a = a as usize;
        let cols = self.counts.row(s).0;
        cols.binary_search(&t).map_or(0.0, |k| self.scores[a + k])
    }

    /// The contingency table of `(s, t)` (for debugging and tests).
    pub fn contingency(&self, s: u32, t: u32) -> Result<Contingency, crate::metric::InvalidCounts> {
        self.counts.contingency(s, t)
    }

    /// Scores of row `s` and the sorted ascending `targets` into `out` (`out[i]` for
    /// `targets[i]`, 0 where absent), by merge-walk. Duplicate targets are allowed.
    pub fn row_scores_merge(&self, s: u32, targets: &[u32], out: &mut Vec<f32>) {
        self.assert_scored();
        out.clear();
        let Some(&a) = self.counts.row_ptr().get(s as usize) else {
            out.resize(targets.len(), 0.0);
            return;
        };
        let a = a as usize;
        let cols = self.counts.row(s).0;
        let mut j = 0;
        for &t in targets {
            while j < cols.len() && cols[j] < t {
                j += 1;
            }
            out.push(if j < cols.len() && cols[j] == t {
                self.scores[a + j]
            } else {
                0.0
            });
        }
    }

    /// As [`Lexicon::row_scores_merge`] but by one binary search per target, each limited to
    /// the part of the row after the previous hit (targets are sorted).
    pub fn row_scores_bsearch(&self, s: u32, targets: &[u32], out: &mut Vec<f32>) {
        self.assert_scored();
        out.clear();
        let Some(&a) = self.counts.row_ptr().get(s as usize) else {
            out.resize(targets.len(), 0.0);
            return;
        };
        let a = a as usize;
        let cols = self.counts.row(s).0;
        let mut lo = 0;
        for &t in targets {
            match cols[lo..].binary_search(&t) {
                Ok(k) => {
                    out.push(self.scores[a + lo + k]);
                    lo += k;
                }
                Err(k) => {
                    out.push(0.0);
                    lo += k;
                }
            }
        }
    }

    /// As [`Lexicon::row_scores_merge`], choosing merge-walk or binary search by row length
    /// and number of targets.
    pub fn row_scores(&self, s: u32, targets: &[u32], out: &mut Vec<f32>) {
        let row = self.counts.row(s).0.len();
        let m = targets.len() as f64;
        if m * ((row.max(1) as f64).log2() + 1.0) * BSEARCH_FACTOR < row as f64 {
            self.row_scores_bsearch(s, targets, out)
        } else {
            self.row_scores_merge(s, targets, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::TrainingCorpus;
    use proptest::prelude::*;
    use swa_common::corpus::ReadOptions;

    fn random_counts(seed: u64, lines: usize, vocab: u64) -> CoocCounts {
        let mut x = seed;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let (mut src, mut tgt) = (Vec::new(), Vec::new());
        for _ in 0..lines {
            let (ls, lt) = (1 + next(12), 1 + next(12));
            src.push(
                (0..ls)
                    .map(|_| format!("s{}", next(vocab)))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            tgt.push(
                (0..lt)
                    .map(|_| format!("t{}", next(vocab)))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        let tc = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        CoocCounts::count(&tc)
    }

    #[test]
    fn scores_equal_metric_on_contingency_for_every_entry() {
        let cc = random_counts(7, 2000, 150);
        for metric in Metric::ALL {
            let lex = Lexicon::with_metric(cc.clone(), metric);
            assert_eq!(lex.scores().len(), cc.nnz());
            for s in 0..cc.n_src() as u32 {
                let a = cc.row_ptr()[s as usize] as usize;
                let (cols, _) = cc.row(s);
                for (k, &t) in cols.iter().enumerate() {
                    let want = metric.score(&cc.contingency(s, t).unwrap()) as f32;
                    assert_eq!(lex.scores()[a + k].to_bits(), want.to_bits(), "{metric}");
                    assert_eq!(lex.score(s, t).to_bits(), want.to_bits());
                    assert_eq!(
                        lex.contingency(s, t).unwrap(),
                        cc.contingency(s, t).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn absent_pairs_and_out_of_range_ids_score_zero() {
        let cc = random_counts(3, 300, 60);
        let lex = Lexicon::with_metric(cc.clone(), Metric::Mi);
        let mut absent = 0;
        for s in 0..cc.n_src() as u32 {
            for t in 0..cc.n_tgt() as u32 {
                if cc.get(s, t) == 0 {
                    assert_eq!(lex.score(s, t), 0.0);
                    absent += 1;
                }
            }
        }
        assert!(absent > 0);
        assert_eq!(lex.score(1_000_000, 2), 0.0);
        assert_eq!(lex.score(2, 1_000_000), 0.0);
        let mut out = vec![9.0];
        lex.row_scores(1_000_000, &[2, 3], &mut out);
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn scores_identical_at_any_thread_count() {
        let cc = random_counts(11, 3000, 300);
        let runs: Vec<Vec<u32>> = [1, 3, 8]
            .iter()
            .map(|&k| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .unwrap()
                    .install(|| {
                        let l = Lexicon::with_metric(cc.clone(), Metric::LlrPos);
                        l.scores().iter().map(|x| x.to_bits()).collect()
                    })
            })
            .collect();
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
    }

    /// Obviously correct reference for [`Lexicon::prune`]: the rank of each score in its row
    /// and column, counted directly.
    fn prune_reference(cc: &CoocCounts, scores: &[f32], p: &Prune) -> Vec<f32> {
        let rp = cc.row_ptr();
        let mut entries = Vec::new(); // (s, t, c_st, score, index)
        for (s, &start) in rp.iter().take(cc.n_src()).enumerate() {
            let (cols, cnt) = cc.row(s as u32);
            for (q, (&t, &c)) in cols.iter().zip(cnt).enumerate() {
                let k = start as usize + q;
                entries.push((s, t as usize, c, scores[k], k));
            }
        }
        let k = p.top_k as usize;
        let mut out = scores.to_vec();
        for &(s, t, c, x, idx) in &entries {
            let above_row = entries
                .iter()
                .filter(|e| e.0 == s && e.3 > x && e.3 > 0.0)
                .count();
            let above_col = entries
                .iter()
                .filter(|e| e.1 == t && e.3 > x && e.3 > 0.0)
                .count();
            let capped = k > 0 && above_row >= k && above_col >= k;
            if c < p.min_cooc || cc.src_df[s] < p.min_df || cc.tgt_df[t] < p.min_df || capped {
                out[idx] = 0.0;
            }
        }
        out
    }

    #[test]
    fn prune_matches_the_reference() {
        let cc = random_counts(21, 400, 40);
        for metric in [Metric::Mi, Metric::Dice, Metric::PpmiSmoothed(3)] {
            for p in [
                Prune::default(),
                Prune {
                    min_cooc: 2,
                    ..Prune::default()
                },
                Prune {
                    min_cooc: 3,
                    ..Prune::default()
                },
                Prune {
                    min_df: 5,
                    ..Prune::default()
                },
                Prune {
                    top_k: 1,
                    ..Prune::default()
                },
                Prune {
                    top_k: 3,
                    ..Prune::default()
                },
                Prune {
                    min_cooc: 2,
                    min_df: 3,
                    top_k: 2,
                },
            ] {
                let mut lex = Lexicon::with_metric(cc.clone(), metric);
                let want = prune_reference(&cc, lex.scores(), &p);
                let kept = lex.prune(&p);
                assert_eq!(lex.scores(), &want[..], "{metric} {p:?}");
                assert_eq!(kept, want.iter().filter(|&&x| x > 0.0).count());
                assert_eq!(lex.is_masked(), !p.is_none());
            }
        }
    }

    /// B9: scores of ids at and beyond the vocabulary size are zero.
    #[test]
    fn scores_of_out_of_range_ids_are_zero() {
        let src = ["a b", "b c", "c a"];
        let tgt = ["x y", "y z", "z x"];
        let tc = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        let cc = CoocCounts::count(&tc);
        let (n_s, n_t) = (cc.n_src() as u32, cc.n_tgt() as u32);
        let lex = Lexicon::with_metric(cc, Metric::Dice);
        assert!((0..n_s).any(|s| (0..n_t).any(|t| lex.score(s, t) > 0.0)));
        for s in [n_s, n_s + 1, u32::MAX] {
            assert_eq!(lex.score(s, 0), 0.0);
        }
        assert_eq!(lex.score(0, n_t), 0.0);
    }

    #[test]
    fn prune_hand_checked() {
        // Two source words that co-occur with t0 in different numbers of sentence pairs.
        let src = ["a b", "a b", "a", "c", "a c"];
        let tgt = ["x y", "x y", "x", "z", "x z"];
        let tc = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        let cc = CoocCounts::count(&tc);
        let mut lex = Lexicon::with_metric(cc.clone(), Metric::Dice);
        let sv = |w: &str| tc.corpus.src_vocab.get(w.as_bytes());
        let tv = |w: &str| tc.corpus.tgt_vocab.get(w.as_bytes());
        let (a, b, c) = (sv("a"), sv("b"), sv("c"));
        let (x, y, z) = (tv("x"), tv("y"), tv("z"));
        assert_eq!(lex.counts().get(a, z), 1);
        assert!(lex.score(a, z) > 0.0);
        lex.prune(&Prune {
            min_cooc: 2,
            ..Prune::default()
        });
        assert_eq!(lex.score(a, z), 0.0); // c_st = 1
        assert!(lex.score(a, x) > 0.0 && lex.score(b, y) > 0.0); // c_st >= 2
        lex.materialize(Metric::Dice);
        assert!(lex.score(c, z) > 0.0);
        lex.prune(&Prune {
            min_df: 3,
            ..Prune::default()
        });
        assert_eq!(lex.score(b, y), 0.0); // c_b = 2
        assert_eq!(lex.score(c, z), 0.0); // c_c = 2
        assert!(lex.score(a, x) > 0.0); // c_a = 4, c_x = 4
        lex.materialize(Metric::Dice);
        lex.prune(&Prune {
            top_k: 1,
            ..Prune::default()
        });
        // a's best partner is x (Dice 1); a–y is neither a's best nor y's best (b–y is 1)
        assert!(lex.score(a, x) > 0.0 && lex.score(b, y) > 0.0);
        assert_eq!(lex.score(a, y), 0.0);
    }

    #[test]
    fn prune_identical_at_any_thread_count() {
        let cc = random_counts(13, 3000, 300);
        let p = Prune {
            min_cooc: 2,
            min_df: 2,
            top_k: 4,
        };
        let runs: Vec<Vec<u32>> = [1, 3, 8]
            .iter()
            .map(|&k| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .unwrap()
                    .install(|| {
                        let mut l = Lexicon::with_metric(cc.clone(), Metric::Mi);
                        l.prune(&p);
                        l.scores().iter().map(|x| x.to_bits()).collect()
                    })
            })
            .collect();
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
    }

    #[test]
    fn rematerialising_replaces_scores() {
        let cc = random_counts(5, 500, 80);
        let mut lex = Lexicon::with_metric(cc, Metric::Mi);
        let a = lex.scores().to_vec();
        lex.materialize(Metric::Dice);
        assert_eq!(lex.metric(), Some(Metric::Dice));
        assert_ne!(a, lex.scores());
    }

    #[test]
    #[should_panic(expected = "not materialised")]
    fn scoring_without_materialising_panics_loudly() {
        let lex = Lexicon::new(random_counts(1, 50, 20));
        lex.score(2, 2);
    }

    proptest! {
        #[test]
        fn merge_and_bsearch_agree_with_score(
            seed in 0u64..50,
            targets in prop::collection::btree_set(0u32..90, 0..40),
            dup in 0usize..3,
        ) {
            let cc = random_counts(seed, 400, 70);
            let lex = Lexicon::with_metric(cc.clone(), Metric::MiPos);
            let mut tg: Vec<u32> = targets.into_iter().collect();
            if dup > 0 && !tg.is_empty() {
                tg.insert(0, tg[0]); // duplicates are allowed
            }
            let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
            for s in 0..cc.n_src() as u32 {
                lex.row_scores_merge(s, &tg, &mut a);
                lex.row_scores_bsearch(s, &tg, &mut b);
                lex.row_scores(s, &tg, &mut c);
                prop_assert_eq!(&a, &b);
                prop_assert_eq!(&a, &c);
                for (i, &t) in tg.iter().enumerate() {
                    prop_assert_eq!(a[i].to_bits(), lex.score(s, t).to_bits());
                }
            }
        }
    }
}
