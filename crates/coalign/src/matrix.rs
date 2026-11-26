//! The per-sentence score matrix: filling it from a lexicon, and 2D normalisation
//!
//!
//! A matrix is row-major `l × m` (`l` source positions, `m` target positions) in a caller-owned
//! buffer, so the per-sentence path does not allocate once the buffers are warm.
//!
//! **Fill.** [`ScoreSource::fill`] writes `M[i,j] = score(e_i, f_j)`, 0 for unknown words and
//! unseen pairs. The [`Lexicon`] implementation looks up each distinct source type once, against
//! the sorted distinct target types of the sentence ([`Lexicon::row_scores`]), and copies that row
//! to every position of the type. [`HybridLexicon`] adds a hash table for long rows
//! and gives bitwise the same matrix.
//!
//! **2D normalisation.** `D[i,j] = ½ (M[i,j]/rowsum_i + M[i,j]/colsum_j)`, with a zero row or
//! column contributing 0. Sums are accumulated in `f64` in ascending index order (rows over `j`,
//! columns over `i`), so normalising the transposed matrix gives exactly the transposed result.
//! Because a sum of non-negative terms is never smaller than any of its terms, each ratio is at
//! most 1 and `D ∈ [0, 1]` holds exactly, not just up to rounding.

use rustc_hash::FxHashMap;

use crate::lexicon::Lexicon;

/// A view of one sentence pair's matrix: `v[i * m + j]` for source `i`, target `j`.
pub struct ScoreMatrix<'a> {
    pub l: usize,
    pub m: usize,
    pub v: &'a mut [f32],
}

impl<'a> ScoreMatrix<'a> {
    /// Use the first `l·m` cells of `buf` (grown if needed) as an `l × m` matrix.
    pub fn new(l: usize, m: usize, buf: &'a mut Vec<f32>) -> ScoreMatrix<'a> {
        let n = l * m;
        if buf.len() < n {
            buf.resize(n, 0.0);
        }
        ScoreMatrix {
            l,
            m,
            v: &mut buf[..n],
        }
    }

    /// Cell `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.v[i * self.m + j]
    }

    /// Row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.v[i * self.m..(i + 1) * self.m]
    }
}

/// Scratch space for [`ScoreSource::fill`], reused across sentences.
#[derive(Default)]
pub struct FillScratch {
    /// `(type, position)` of the source sentence, sorted.
    src: Vec<(u32, u32)>,
    /// `(type, position)` of the target sentence, sorted.
    tgt: Vec<(u32, u32)>,
    /// Distinct target types, ascending.
    tgt_types: Vec<u32>,
    /// For each target position, the index of its type in `tgt_types`.
    tgt_idx: Vec<u32>,
    /// Scores of one source type against `tgt_types`.
    row: Vec<f32>,
    /// When set, time spent in lexicon lookups is added to `lookup_ns`.
    pub profile: bool,
    /// Accumulated lookup time in nanoseconds (only with `profile`).
    pub lookup_ns: u64,
    /// Number of `(source type, target type)` lookups made (only with `profile`).
    pub lookups: u64,
}

impl FillScratch {
    /// Scratch that measures lookup time when `profile` is set.
    pub fn with_profile(profile: bool) -> Self {
        FillScratch {
            profile,
            ..FillScratch::default()
        }
    }
}

/// What the score-matrix builder needs. Solvers never see it.
pub trait ScoreSource: Sync {
    /// Fill `out` (row-major `src.len() × tgt.len()`) for one sentence pair of token ids.
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], scratch: &mut FillScratch);
}

/// Distinct types per side and the type index of every target position.
fn prepare(src: &[u32], tgt: &[u32], s: &mut FillScratch) {
    s.src.clear();
    s.src
        .extend(src.iter().enumerate().map(|(i, &w)| (w, i as u32)));
    s.src.sort_unstable();
    s.tgt.clear();
    s.tgt
        .extend(tgt.iter().enumerate().map(|(j, &w)| (w, j as u32)));
    s.tgt.sort_unstable();
    s.tgt_types.clear();
    s.tgt_idx.clear();
    s.tgt_idx.resize(tgt.len(), 0);
    for &(w, j) in &s.tgt {
        if s.tgt_types.last() != Some(&w) {
            s.tgt_types.push(w);
        }
        s.tgt_idx[j as usize] = (s.tgt_types.len() - 1) as u32;
    }
}

/// Fill `out` given a function that scores one source type against `s.tgt_types` into `row`.
fn fill_with(
    m: usize,
    out: &mut [f32],
    s: &mut FillScratch,
    mut lookup: impl FnMut(u32, &[u32], &mut Vec<f32>),
) {
    let mut k = 0;
    while k < s.src.len() {
        let w = s.src[k].0;
        let first = s.src[k].1 as usize;
        if s.profile {
            let t0 = std::time::Instant::now();
            lookup(w, &s.tgt_types, &mut s.row);
            s.lookup_ns += t0.elapsed().as_nanos() as u64;
            s.lookups += s.tgt_types.len() as u64;
        } else {
            lookup(w, &s.tgt_types, &mut s.row);
        }
        let dst = &mut out[first * m..(first + 1) * m];
        for (o, &ti) in dst.iter_mut().zip(&s.tgt_idx) {
            *o = s.row[ti as usize];
        }
        k += 1;
        // Further positions of the same type get a copy of the row just written.
        while k < s.src.len() && s.src[k].0 == w {
            let i = s.src[k].1 as usize;
            out.copy_within(first * m..(first + 1) * m, i * m);
            k += 1;
        }
    }
}

impl ScoreSource for Lexicon {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], s: &mut FillScratch) {
        assert_eq!(out.len(), src.len() * tgt.len(), "matrix size");
        prepare(src, tgt, s);
        fill_with(tgt.len(), out, s, |w, t, row| self.row_scores(w, t, row));
    }
}

/// Default `min_row` of [`HybridLexicon`], chosen by measurement on en-fr large
/// as fast as hashing every row, at 85 % of its memory.
pub const DEFAULT_HASH_ROWS: usize = 1000;

/// Default dense-prefix length of [`HybridLexicon`].
pub const DEFAULT_DENSE_PREFIX: usize = 4096;

/// One hashed row: the scores of the `dense.len()` most frequent target types, indexed by
/// frequency rank (0 where the pair never co-occurs), and a hash table of the row's other
/// entries.
struct HashedRow {
    dense: Vec<f32>,
    map: FxHashMap<u32, f32>,
}

/// A [`Lexicon`] plus, for every source row with at least `min_row` entries, a hash table of
/// that row's scores keyed by target id (the hybrid of , with one
/// table per row so that they can be built in parallel). Other rows use
/// [`Lexicon::row_scores`]. The matrix is bitwise identical to the plain lexicon's.
///
/// **Dense prefix**. A hashed row with at least `dense` entries also keeps the
/// scores of the `dense` most frequent target types (by `c_t`, ties by id) in a plain array,
/// and its hash table holds only the rest. Most lookups are of frequent target words, and on
/// en-is the hash tables hold 85 M entries (1 GiB), so a hash lookup is nearly always a cache
/// miss while the dense prefix of a frequent row stays cached. Every value is a copy of the
/// lexicon's score, so the matrix is unchanged.
pub struct HybridLexicon<'a> {
    lex: &'a Lexicon,
    rows: Vec<Option<HashedRow>>,
    /// Frequency rank of every target id (`u32::MAX` beyond the dense prefix); empty when no
    /// row has a dense prefix.
    rank: Vec<u32>,
}

impl<'a> HybridLexicon<'a> {
    /// Build the tables for rows of at least `min_row` entries, with the default dense prefix
    /// ([`DEFAULT_DENSE_PREFIX`]).
    pub fn new(lex: &'a Lexicon, min_row: usize) -> HybridLexicon<'a> {
        Self::with_dense_prefix(lex, min_row, DEFAULT_DENSE_PREFIX)
    }

    /// Build the tables for rows of at least `min_row` entries (parallel; each table's content
    /// depends only on its row), with a dense prefix of `dense` target types in rows of at
    /// least `dense` entries (`dense` 0: hash tables only, the implementation).
    pub fn with_dense_prefix(lex: &'a Lexicon, min_row: usize, dense: usize) -> HybridLexicon<'a> {
        use rayon::prelude::*;
        let cc = lex.counts();
        let rp = cc.row_ptr();
        let scores = lex.scores();
        let dense = dense.min(cc.n_tgt());
        let min_row = min_row.max(1);
        let any_dense = dense > 0
            && (0..cc.n_src()).any(|s| {
                let len = (rp[s + 1] - rp[s]) as usize;
                len >= min_row && len >= dense
            });
        let rank = if any_dense {
            let mut order: Vec<u32> = (0..cc.n_tgt() as u32).collect();
            order.sort_unstable_by_key(|&t| (std::cmp::Reverse(cc.tgt_df[t as usize]), t));
            let mut rank = vec![u32::MAX; cc.n_tgt()];
            for (r, &t) in order[..dense].iter().enumerate() {
                rank[t as usize] = r as u32;
            }
            rank
        } else {
            Vec::new()
        };
        let rows = (0..cc.n_src())
            .into_par_iter()
            .with_max_len(64)
            .map(|s| {
                swa_common::cancel::check();
                let (a, b) = (rp[s] as usize, rp[s + 1] as usize);
                if b - a < min_row {
                    return None;
                }
                let cols = cc.row(s as u32).0;
                let entries = cols.iter().copied().zip(scores[a..b].iter().copied());
                if any_dense && b - a >= dense {
                    let mut d = vec![0.0f32; dense];
                    let mut map = FxHashMap::default();
                    for (t, x) in entries {
                        match rank[t as usize] {
                            u32::MAX => {
                                map.insert(t, x);
                            }
                            r => d[r as usize] = x,
                        }
                    }
                    map.shrink_to_fit();
                    Some(HashedRow { dense: d, map })
                } else {
                    let mut map =
                        FxHashMap::with_capacity_and_hasher(cols.len(), Default::default());
                    map.extend(entries);
                    Some(HashedRow {
                        dense: Vec::new(),
                        map,
                    })
                }
            })
            .collect();
        HybridLexicon { lex, rows, rank }
    }

    /// Entries held in hash tables or dense prefixes (stored pairs of the hashed rows).
    pub fn hashed_entries(&self) -> usize {
        let cc = self.lex.counts();
        let rp = cc.row_ptr();
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.is_some())
            .map(|(s, _)| (rp[s + 1] - rp[s]) as usize)
            .sum()
    }

    /// Entries held in hash tables only (not in a dense prefix).
    pub fn hash_only_entries(&self) -> usize {
        self.rows.iter().flatten().map(|r| r.map.len()).sum()
    }

    /// Approximate bytes of the tables (hashbrown: 8-byte slots plus a control byte, at each
    /// table's capacity; 4 bytes per dense-prefix cell; the rank array).
    pub fn hash_bytes(&self) -> usize {
        self.rows
            .iter()
            .flatten()
            .map(|r| r.map.capacity() * 9 + r.dense.len() * 4)
            .sum::<usize>()
            + self.rows.len() * std::mem::size_of::<Option<HashedRow>>()
            + self.rank.len() * 4
    }

    fn row(&self, w: u32, targets: &[u32], out: &mut Vec<f32>) {
        match self.rows.get(w as usize) {
            Some(Some(r)) if !r.dense.is_empty() => {
                out.clear();
                // Ids beyond the vocabulary (never in a row) fall through to the hash table.
                out.extend(targets.iter().map(|&t| {
                    match self.rank.get(t as usize).copied().unwrap_or(u32::MAX) {
                        u32::MAX => r.map.get(&t).copied().unwrap_or(0.0),
                        k => r.dense[k as usize],
                    }
                }));
            }
            Some(Some(r)) => {
                out.clear();
                out.extend(targets.iter().map(|t| r.map.get(t).copied().unwrap_or(0.0)));
            }
            _ => self.lex.row_scores(w, targets, out),
        }
    }
}

impl ScoreSource for HybridLexicon<'_> {
    fn fill(&self, src: &[u32], tgt: &[u32], out: &mut [f32], s: &mut FillScratch) {
        assert_eq!(out.len(), src.len() * tgt.len(), "matrix size");
        prepare(src, tgt, s);
        fill_with(tgt.len(), out, s, |w, t, row| self.row(w, t, row));
    }
}

/// Scratch space for [`normalize_2d`].
#[derive(Default)]
pub struct SumScratch {
    row: Vec<f64>,
    col: Vec<f64>,
}

/// Replace the raw scores of `mat` (all `≥ 0` and finite) by the 2D-normalised `D`
/// in place.
pub fn normalize_2d(mat: &mut ScoreMatrix, sums: &mut SumScratch) {
    let (l, m) = (mat.l, mat.m);
    sums.row.clear();
    sums.row.resize(l, 0.0);
    sums.col.clear();
    sums.col.resize(m, 0.0);
    for i in 0..l {
        let r = &mat.v[i * m..(i + 1) * m];
        let mut acc = 0.0f64;
        for (c, &x) in sums.col.iter_mut().zip(r) {
            debug_assert!(x >= 0.0 && x.is_finite(), "raw score {x}");
            acc += x as f64;
            *c += x as f64;
        }
        sums.row[i] = acc;
    }
    for i in 0..l {
        let rs = sums.row[i];
        let r = &mut mat.v[i * m..(i + 1) * m];
        for (x, &cs) in r.iter_mut().zip(&sums.col) {
            let v = *x as f64;
            // v > 0 implies both sums are > 0; v == 0 gives 0 whatever the sums are.
            *x = if v > 0.0 {
                (0.5 * (v / rs + v / cs)) as f32
            } else {
                0.0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooc::CoocCounts;
    use crate::input::TrainingCorpus;
    use crate::metric::Metric;
    use proptest::prelude::*;
    use swa_common::corpus::ReadOptions;

    fn norm(l: usize, m: usize, v: &[f32]) -> Vec<f32> {
        let mut buf = v.to_vec();
        let mut mat = ScoreMatrix::new(l, m, &mut buf);
        normalize_2d(&mut mat, &mut SumScratch::default());
        buf
    }

    #[test]
    fn hand_computed_normalisation() {
        // M = [[1, 3], [0, 2]]: row sums 4, 2; column sums 1, 5.
        // D = ½(R + C) = [[½(1/4 + 1), ½(3/4 + 3/5)], [0, ½(1 + 2/5)]].
        let d = norm(2, 2, &[1.0, 3.0, 0.0, 2.0]);
        let want = [0.625, 0.675, 0.0, 0.7];
        for (a, b) in d.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{d:?}");
        }
    }

    #[test]
    fn zero_rows_and_columns_contribute_nothing() {
        // Row 1 and column 2 are zero.
        let d = norm(3, 3, &[2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        // Cell (0,0): R = 1/2, C = 2/3; (0,1): R = 1/2, C = 1; (2,0): R = 1, C = 1/3.
        let want = [
            0.5 * (0.5 + 2.0 / 3.0),
            0.75,
            0.0,
            0.0,
            0.0,
            0.0,
            0.5 * (1.0 + 1.0 / 3.0),
            0.0,
            0.0,
        ];
        for (a, b) in d.iter().zip(want) {
            assert!((a - b as f32).abs() < 1e-7, "{d:?}");
        }
        assert!(norm(2, 3, &[0.0; 6]).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn one_by_one() {
        assert_eq!(norm(1, 1, &[0.3]), [1.0]);
        assert_eq!(norm(1, 1, &[0.0]), [0.0]);
    }

    #[test]
    fn single_cell_rows_and_columns_reach_exactly_one() {
        // A cell alone in its row and column is 1 exactly; scale is irrelevant.
        let d = norm(2, 2, &[1e-30, 0.0, 0.0, 7e20]);
        assert_eq!(d, [1.0, 0.0, 0.0, 1.0]);
    }

    fn arb_matrix() -> impl Strategy<Value = (usize, usize, Vec<f32>)> {
        (1usize..12, 1usize..12).prop_flat_map(|(l, m)| {
            let cell = prop_oneof![
                3 => Just(0.0f32),
                5 => 0.0f32..1.0,
                1 => 0.0f32..1e-6,
                1 => 1.0f32..1e6,
            ];
            (Just(l), Just(m), prop::collection::vec(cell, l * m))
        })
    }

    proptest! {
        #[test]
        fn normalised_values_lie_in_unit_interval((l, m, v) in arb_matrix()) {
            let d = norm(l, m, &v);
            for (k, &x) in d.iter().enumerate() {
                prop_assert!((0.0..=1.0).contains(&x), "cell {k} = {x}");
                prop_assert_eq!(x == 0.0, v[k] == 0.0);
            }
        }

        #[test]
        fn normalising_the_transpose_gives_the_transpose((l, m, v) in arb_matrix()) {
            let t: Vec<f32> = (0..m * l).map(|k| v[(k % l) * m + k / l]).collect();
            let (d, dt) = (norm(l, m, &v), norm(m, l, &t));
            for i in 0..l {
                for j in 0..m {
                    prop_assert_eq!(d[i * m + j].to_bits(), dt[j * l + i].to_bits());
                }
            }
        }

        #[test]
        fn scaling_does_not_change_much((l, m, v) in arb_matrix(), k in 1e-3f32..1e3) {
            let s: Vec<f32> = v.iter().map(|x| x * k).collect();
            for (a, b) in norm(l, m, &v).iter().zip(norm(l, m, &s)) {
                prop_assert!((a - b).abs() <= 1e-5, "{a} vs {b}");
            }
        }
    }

    fn lexicon(seed: u64) -> (Lexicon, Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let mut x = seed;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let (mut src, mut tgt) = (Vec::new(), Vec::new());
        for _ in 0..600 {
            let (ls, lt) = (1 + next(15), 1 + next(15));
            // Skewed vocabulary, so some rows are long and words repeat within sentences.
            let mut w = |p: &str, v: u64| {
                let a = next(v);
                format!("{p}{}", a * next(v.max(1)) / v)
            };
            src.push((0..ls).map(|_| w("s", 60)).collect::<Vec<_>>().join(" "));
            tgt.push((0..lt).map(|_| w("t", 60)).collect::<Vec<_>>().join(" "));
        }
        let tc = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        let (s, t) = (0..tc.corpus.n_pairs())
            .map(|p| {
                let (a, b) = tc.corpus.pair(p);
                (a.to_vec(), b.to_vec())
            })
            .unzip();
        (
            Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi),
            s,
            t,
        )
    }

    #[test]
    fn fill_equals_score_per_cell_including_unknown_ids() {
        let (lex, src, tgt) = lexicon(3);
        let mut s = FillScratch::default();
        let mut buf = Vec::new();
        let mut cases: Vec<(Vec<u32>, Vec<u32>)> = src.into_iter().zip(tgt).take(200).collect();
        // Unknown words (UNK = 1, and ids beyond the vocabulary) score 0.
        cases.push((vec![1, 2, 999_999, 2], vec![3, 1, 888_888]));
        for (a, b) in &cases {
            let mat = ScoreMatrix::new(a.len(), b.len(), &mut buf);
            lex.fill(a, b, mat.v, &mut s);
            for (i, &w) in a.iter().enumerate() {
                for (j, &t) in b.iter().enumerate() {
                    assert_eq!(mat.get(i, j).to_bits(), lex.score(w, t).to_bits());
                }
            }
        }
    }

    #[test]
    fn hybrid_fill_is_bitwise_identical() {
        let (lex, src, tgt) = lexicon(9);
        for (min_row, dense) in [
            (1, 0),
            (5, 0),
            (20, 0),
            (usize::MAX, 0),
            (1, 1),
            (1, 7),
            (5, 3),
            (5, 40),
            (20, 10),
            (1, usize::MAX),
        ] {
            let hy = HybridLexicon::with_dense_prefix(&lex, min_row, dense);
            let (mut s1, mut s2) = (FillScratch::default(), FillScratch::default());
            for (a, b) in src.iter().zip(&tgt) {
                let mut x = vec![0.0; a.len() * b.len()];
                let mut y = vec![1.0; a.len() * b.len()];
                lex.fill(a, b, &mut x, &mut s1);
                hy.fill(a, b, &mut y, &mut s2);
                let xb: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
                let yb: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
                assert_eq!(xb, yb);
            }
            if min_row == 1 {
                assert_eq!(hy.hashed_entries(), lex.counts().nnz());
            }
            // Ids beyond the vocabulary score 0, as in the plain lexicon.
            let big = lex.counts().n_tgt() as u32 + 3;
            let (a, b) = (&src[0], vec![tgt[0][0], big]);
            let mut x = vec![0.0; a.len() * 2];
            let mut y = vec![1.0; a.len() * 2];
            lex.fill(a, &b, &mut x, &mut s1);
            hy.fill(a, &b, &mut y, &mut s2);
            assert_eq!(x, y);
        }
    }
}
