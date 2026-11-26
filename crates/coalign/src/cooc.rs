//! Exact sentence-level co-occurrence counting.
//!
//! For every source type `s` and target type `t`, `c_st` is the weighted number of sentence
//! pairs that contain both at least once; `c_s` and `c_t` are the weighted numbers of pairs that
//! contain each. Weights are the integer duplicate counts of [`TrainingCorpus`].
//!
//! **Algorithm.** Each sentence pair is reduced to its sorted sets of distinct source and target
//! types. An inverted index lists, for every source type, the pairs that contain it. Row `s` of
//! the table is then the weighted union of the target sets of those pairs, accumulated in a
//! per-thread dense counter. Rows are independent and each is computed by one task, so integer
//! results cannot depend on thread scheduling. A first pass computes row lengths so that the
//! final CSR arrays are allocated once at their exact size; the second pass fills them. Work is
//! `Σ_pairs |types(src)|·|types(tgt)|` per pass.
//!
//! **Units**. [`CoocCounts::count_units`] runs the same algorithm over a
//! [`UnitCorpus`]: each sentence's word ids are replaced by their units from the side's
//! segmentation table before the sets are built. Under the identity table this is the word
//! count, byte for byte (tested). Three [`CountMode`]s exist; only `Binary` gives the 2×2
//! contingency tables that the association metrics need.

use std::fmt;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;
use swa_common::corpus::Side;

use crate::input::TrainingCorpus;
use crate::metric::{Contingency, InvalidCounts};
use crate::units::UnitCorpus;

/// How a sentence pair contributes to `c_uv` and to the marginals. `k_u(p)` is
/// the number of occurrences of `u` in pair `p`, `w_p` the pair's weight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CountMode {
    /// `c_uv += w_p·[u ∈ p ∧ v ∈ p]`, `c_u += w_p·[u ∈ p]`: a valid 2×2 table with total `N`.
    #[default]
    Binary,
    /// `c_uv += w_p·max(k_u, k_v)` when both occur (Moore 2005's `cooc`); marginals are token
    /// counts `Σ w_p·k_u`. For Moore's LP/LPd denominators only.
    MaxOccurrence,
    /// `c_uv += w_p·min(k_u, k_v)`, marginals `f_u = Σ w_p·k_u`. For token Dice only.
    Frequency,
}

impl CountMode {
    pub const ALL: [CountMode; 3] = [
        CountMode::Binary,
        CountMode::MaxOccurrence,
        CountMode::Frequency,
    ];

    pub fn name(self) -> &'static str {
        match self {
            CountMode::Binary => "binary",
            CountMode::MaxOccurrence => "max-occurrence",
            CountMode::Frequency => "frequency",
        }
    }

    fn code(self) -> u8 {
        match self {
            CountMode::Binary => 0,
            CountMode::MaxOccurrence => 1,
            CountMode::Frequency => 2,
        }
    }
}

impl fmt::Display for CountMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for CountMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        CountMode::ALL
            .into_iter()
            .find(|m| m.name() == s)
            .ok_or_else(|| {
                format!("unknown count mode {s:?} (expected binary, max-occurrence or frequency)")
            })
    }
}

/// Distinct types of every sentence, sorted, stored flat; with their multiplicities when the
/// count mode needs them.
struct TypeSets {
    offsets: Vec<usize>,
    ids: Vec<u32>,
    /// `k_u(p)` parallel to `ids`; empty in `Binary` mode.
    mult: Vec<u32>,
}

/// For every type, the sets containing it (ascending), with the type's multiplicity in each
/// set when multiplicities are kept.
struct Inverted {
    start: Vec<usize>,
    sets: Vec<u32>,
    mult: Vec<u32>,
}

impl TypeSets {
    fn build(side: &Side, n_pairs: usize) -> TypeSets {
        Self::build_with(n_pairs, false, |i, v| v.extend_from_slice(side.sentence(i)))
    }

    /// Sets from `fill(i, out)`, which appends the tokens of sentence `i` to `out`.
    fn build_with(
        n_pairs: usize,
        keep_mult: bool,
        fill: impl Fn(usize, &mut Vec<u32>) + Sync,
    ) -> TypeSets {
        let sets: Vec<(Vec<u32>, Vec<u32>)> = (0..n_pairs)
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| {
                let mut v = Vec::new();
                fill(i, &mut v);
                v.sort_unstable();
                if !keep_mult {
                    v.dedup();
                    return (v, Vec::new());
                }
                let mut ids = Vec::with_capacity(v.len());
                let mut mult: Vec<u32> = Vec::with_capacity(v.len());
                for &t in &v {
                    if ids.last() == Some(&t) {
                        *mult.last_mut().unwrap() += 1;
                    } else {
                        ids.push(t);
                        mult.push(1);
                    }
                }
                (ids, mult)
            })
            .collect();
        let mut offsets = Vec::with_capacity(n_pairs + 1);
        offsets.push(0);
        for s in &sets {
            offsets.push(offsets.last().unwrap() + s.0.len());
        }
        let total = *offsets.last().unwrap();
        let mut ids = Vec::with_capacity(total);
        let mut mult = Vec::with_capacity(if keep_mult { total } else { 0 });
        for s in &sets {
            ids.extend_from_slice(&s.0);
            mult.extend_from_slice(&s.1);
        }
        TypeSets { offsets, ids, mult }
    }

    #[inline]
    fn get(&self, i: usize) -> &[u32] {
        &self.ids[self.offsets[i]..self.offsets[i + 1]]
    }

    #[inline]
    fn mult(&self, i: usize) -> &[u32] {
        &self.mult[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Weighted number of sets containing each type (`Binary`), or weighted occurrences.
    fn document_frequencies(&self, weights: &[u32], n_types: usize) -> Vec<u32> {
        let mut df = vec![0u32; n_types];
        for (i, &w) in weights.iter().enumerate() {
            if self.mult.is_empty() {
                for &t in self.get(i) {
                    df[t as usize] += w;
                }
            } else {
                for (&t, &k) in self.get(i).iter().zip(self.mult(i)) {
                    df[t as usize] += w * k;
                }
            }
        }
        df
    }

    /// Weighted token total `Σ_p w_p·|p|` (for the overflow check of the non-binary modes).
    fn weighted_tokens(&self, weights: &[u32]) -> u64 {
        (0..weights.len())
            .map(|i| weights[i] as u64 * self.mult(i).iter().map(|&k| k as u64).sum::<u64>())
            .sum()
    }

    /// For every type, the indices of the sets containing it (ascending).
    fn inverted(&self, n_types: usize) -> Inverted {
        let mut start = vec![0usize; n_types + 1];
        for &t in &self.ids {
            start[t as usize + 1] += 1;
        }
        for k in 0..n_types {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut sets = vec![0u32; self.ids.len()];
        let mut mult = vec![0u32; self.mult.len()];
        for i in 0..self.offsets.len() - 1 {
            for (j, &t) in self.get(i).iter().enumerate() {
                sets[fill[t as usize]] = i as u32;
                if !mult.is_empty() {
                    mult[fill[t as usize]] = self.mult[self.offsets[i] + j];
                }
                fill[t as usize] += 1;
            }
        }
        Inverted { start, sets, mult }
    }
}

/// Per-thread scratch: a dense counter over target types and the list of touched types.
struct RowScratch {
    count: Vec<u32>,
    touched: Vec<u32>,
}

/// One [`RowScratch`] per worker thread of the current rayon pool, allocated on first use and
/// shared by both counting passes.
///
/// `map_init`/`for_each_init` call their initialiser once per *split* of the parallel
/// iterator, not once per thread. Each initialisation allocated and page-faulted a dense
/// `n_tgt`-sized counter (4.4 MiB on en-is), and with 32 threads work stealing splits so often
/// that counting ran 3× slower than at 8 threads. The pool
/// gives every thread one counter for the whole count. A scratch is always left zeroed and
/// empty, so which thread computes a row cannot change the result.
struct ScratchPool {
    n_tgt: usize,
    slots: Vec<Mutex<RowScratch>>,
}

impl ScratchPool {
    fn new(n_tgt: usize) -> ScratchPool {
        let slots = (0..rayon::current_num_threads().max(1))
            .map(|_| {
                Mutex::new(RowScratch {
                    count: Vec::new(),
                    touched: Vec::new(),
                })
            })
            .collect();
        ScratchPool { n_tgt, slots }
    }

    /// Run `f` with the calling thread's scratch. The lock is never contended: a slot belongs
    /// to one worker thread, and `f` starts no parallel work, so the thread cannot steal a job
    /// that would ask for the slot again. A thread outside the pool uses slot 0, which only
    /// happens when the pool has one thread.
    fn with<R>(&self, f: impl FnOnce(&mut RowScratch) -> R) -> R {
        let i = rayon::current_thread_index().unwrap_or(0) % self.slots.len();
        // A poisoned slot can only come from a cancelled count, whose result is discarded.
        let mut sc = self.slots[i].lock().unwrap_or_else(|e| e.into_inner());
        if sc.count.len() != self.n_tgt {
            sc.count = vec![0u32; self.n_tgt];
            sc.touched.clear();
        }
        f(&mut sc)
    }
}

/// Exact co-occurrence counts in compressed sparse row form, indexed by vocabulary ids
/// (ids 0 = NULL and 1 = UNK have empty rows and zero frequency).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoocCounts {
    /// Total weight `N` (sentence pairs counting duplicates).
    pub n: u32,
    /// `c_s` per source id.
    pub src_df: Vec<u32>,
    /// `c_t` per target id.
    pub tgt_df: Vec<u32>,
    row_ptr: Vec<u64>,
    cols: Vec<u32>,
    counts: Vec<u32>,
    mode: CountMode,
}

/// Timing of the counting stages, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CountTimes {
    pub type_sets: f64,
    pub index: f64,
    pub row_lengths: f64,
    pub fill: f64,
}

impl CoocCounts {
    /// Count a corpus, using the current rayon thread pool.
    pub fn count(tc: &TrainingCorpus) -> CoocCounts {
        Self::count_timed(tc).0
    }

    /// As [`CoocCounts::count`], also returning stage timings.
    pub fn count_timed(tc: &TrainingCorpus) -> (CoocCounts, CountTimes) {
        let c = &tc.corpus;
        let n_pairs = c.n_pairs();
        let t0 = Instant::now();
        let (src_sets, tgt_sets) = rayon::join(
            || TypeSets::build(&c.src, n_pairs),
            || TypeSets::build(&c.tgt, n_pairs),
        );
        let type_sets = t0.elapsed().as_secs_f64();
        let (cc, mut times) = Self::count_sets(
            tc,
            src_sets,
            tgt_sets,
            c.src_vocab.len(),
            c.tgt_vocab.len(),
            CountMode::Binary,
        );
        times.type_sets = type_sets;
        (cc, times)
    }

    /// Count a corpus at unit level: every word is replaced by its pieces' units before
    /// counting. Rows and columns are unit ids. Uses the current rayon pool;
    /// identical at any thread count.
    ///
    /// Fails only for the non-binary modes, if the weighted unit tokens of both sides together
    /// exceed `u32::MAX` (then a count could overflow).
    pub fn count_units(uc: &UnitCorpus, mode: CountMode) -> Result<CoocCounts, String> {
        Self::count_units_timed(uc, mode).map(|r| r.0)
    }

    /// As [`CoocCounts::count_units`], also returning stage timings (`type_sets` includes the
    /// expansion of words into units).
    pub fn count_units_timed(
        uc: &UnitCorpus,
        mode: CountMode,
    ) -> Result<(CoocCounts, CountTimes), String> {
        let tc = uc.corpus;
        let c = &tc.corpus;
        let n_pairs = c.n_pairs();
        let keep = mode != CountMode::Binary;
        let t0 = Instant::now();
        let (src_sets, tgt_sets) = rayon::join(
            || {
                TypeSets::build_with(n_pairs, keep, |i, v| {
                    uc.src.extend_units(c.src.sentence(i), v)
                })
            },
            || {
                TypeSets::build_with(n_pairs, keep, |i, v| {
                    uc.tgt.extend_units(c.tgt.sentence(i), v)
                })
            },
        );
        let type_sets = t0.elapsed().as_secs_f64();
        if keep {
            let total =
                src_sets.weighted_tokens(&tc.weights) + tgt_sets.weighted_tokens(&tc.weights);
            if total > u32::MAX as u64 {
                return Err(format!(
                    "{total} weighted unit tokens: {mode} counts could overflow 32 bits"
                ));
            }
        }
        let (cc, mut times) = Self::count_sets(
            tc,
            src_sets,
            tgt_sets,
            uc.src.units().len(),
            uc.tgt.units().len(),
            mode,
        );
        times.type_sets = type_sets;
        Ok((cc, times))
    }

    /// The counting algorithm proper, on prepared sets.
    fn count_sets(
        tc: &TrainingCorpus,
        src_sets: TypeSets,
        tgt_sets: TypeSets,
        n_src: usize,
        n_tgt: usize,
        mode: CountMode,
    ) -> (CoocCounts, CountTimes) {
        let mut times = CountTimes::default();

        let t0 = Instant::now();
        let ((src_df, tgt_df), inv) = rayon::join(
            || {
                rayon::join(
                    || src_sets.document_frequencies(&tc.weights, n_src),
                    || tgt_sets.document_frequencies(&tc.weights, n_tgt),
                )
            },
            || src_sets.inverted(n_src),
        );
        drop(src_sets);
        times.index = t0.elapsed().as_secs_f64();
        let (index_start, index) = (&inv.start, &inv.sets);

        let pool = ScratchPool::new(n_tgt);
        // Accumulate row `s` into the scratch; leaves touched types (unsorted) and their counts.
        let accumulate = |s: usize, sc: &mut RowScratch| {
            let range = index_start[s]..index_start[s + 1];
            match mode {
                CountMode::Binary => {
                    for &p in &index[range] {
                        let w = tc.weights[p as usize];
                        for &t in tgt_sets.get(p as usize) {
                            let slot = &mut sc.count[t as usize];
                            if *slot == 0 {
                                sc.touched.push(t);
                            }
                            *slot += w;
                        }
                    }
                }
                CountMode::MaxOccurrence | CountMode::Frequency => {
                    let pick_max = mode == CountMode::MaxOccurrence;
                    for (&p, &ku) in index[range.clone()].iter().zip(&inv.mult[range]) {
                        let w = tc.weights[p as usize];
                        let p = p as usize;
                        for (&t, &kv) in tgt_sets.get(p).iter().zip(tgt_sets.mult(p)) {
                            let k = if pick_max { ku.max(kv) } else { ku.min(kv) };
                            let slot = &mut sc.count[t as usize];
                            if *slot == 0 {
                                sc.touched.push(t);
                            }
                            *slot += w * k;
                        }
                    }
                }
            }
        };

        let (row_ptr, cols, counts) = count_rows(n_src, &pool, &accumulate, &mut times);

        (
            CoocCounts {
                n: tc.n,
                src_df,
                tgt_df,
                row_ptr,
                cols,
                counts,
                mode,
            },
            times,
        )
    }

    /// Rebuild a table from its raw arrays (model loading). Every structural invariant is
    /// checked, so corrupt input gives an error and never a table that can panic later.
    pub fn from_parts(
        n: u32,
        src_df: Vec<u32>,
        tgt_df: Vec<u32>,
        row_ptr: Vec<u64>,
        cols: Vec<u32>,
        counts: Vec<u32>,
    ) -> Result<CoocCounts, String> {
        Self::from_parts_with_mode(CountMode::Binary, n, src_df, tgt_df, row_ptr, cols, counts)
    }

    /// As [`CoocCounts::from_parts`], for counts made in `mode`.
    pub fn from_parts_with_mode(
        mode: CountMode,
        n: u32,
        src_df: Vec<u32>,
        tgt_df: Vec<u32>,
        row_ptr: Vec<u64>,
        cols: Vec<u32>,
        counts: Vec<u32>,
    ) -> Result<CoocCounts, String> {
        if row_ptr.len() != src_df.len() + 1 {
            return Err("row_ptr length does not match the source vocabulary".into());
        }
        if row_ptr[0] != 0 || row_ptr.windows(2).any(|w| w[0] > w[1]) {
            return Err("row_ptr does not start at 0 or is not monotone".into());
        }
        if cols.len() != counts.len() || *row_ptr.last().unwrap() != cols.len() as u64 {
            return Err("row_ptr end, cols and counts disagree".into());
        }
        let cc = CoocCounts {
            n,
            src_df,
            tgt_df,
            row_ptr,
            cols,
            counts,
            mode,
        };
        cc.validate()?;
        Ok(cc)
    }

    /// How the counts were made.
    pub fn mode(&self) -> CountMode {
        self.mode
    }

    /// CSR row pointers (`n_src + 1` entries).
    pub fn row_ptr(&self) -> &[u64] {
        &self.row_ptr
    }

    /// All target ids, row after row.
    pub fn cols(&self) -> &[u32] {
        &self.cols
    }

    /// All counts `c_st`, parallel to [`CoocCounts::cols`].
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    /// Source vocabulary size (number of rows).
    pub fn n_src(&self) -> usize {
        self.src_df.len()
    }

    /// Target vocabulary size.
    pub fn n_tgt(&self) -> usize {
        self.tgt_df.len()
    }

    /// Number of stored `(s, t)` pairs, i.e. pairs that co-occur at least once.
    pub fn nnz(&self) -> usize {
        self.cols.len()
    }

    /// Target ids (ascending) and their counts `c_st` in row `s`.
    pub fn row(&self, s: u32) -> (&[u32], &[u32]) {
        // `row_ptr` has `n_src + 1` entries: both ends of the row must exist, so `s == n_src`
        // (whose start is the end sentinel) is out of range too.
        let (Some(&a), Some(&b)) = (
            self.row_ptr.get(s as usize),
            self.row_ptr.get(s as usize + 1),
        ) else {
            return (&[], &[]);
        };
        let (a, b) = (a as usize, b as usize);
        (&self.cols[a..b], &self.counts[a..b])
    }

    /// `c_st`, 0 if the pair never co-occurs or an id is out of range.
    pub fn get(&self, s: u32, t: u32) -> u32 {
        let (cols, counts) = self.row(s);
        cols.binary_search(&t).map_or(0, |k| counts[k])
    }

    /// The contingency table of `(s, t)`; out-of-range ids count as never occurring. Only
    /// `Binary` counts form contingency tables: other modes always give an error.
    pub fn contingency(&self, s: u32, t: u32) -> Result<Contingency, InvalidCounts> {
        let c_s = self.src_df.get(s as usize).copied().unwrap_or(0) as u64;
        let c_t = self.tgt_df.get(t as usize).copied().unwrap_or(0) as u64;
        let (c_st, n) = (self.get(s, t) as u64, self.n as u64);
        if self.mode != CountMode::Binary {
            return Err(InvalidCounts { c_st, c_s, c_t, n });
        }
        Contingency::from_counts(c_st, c_s, c_t, n)
    }

    /// Bytes held by the arrays.
    pub fn memory_bytes(&self) -> usize {
        self.row_ptr.len() * 8
            + (self.cols.len() + self.counts.len() + self.src_df.len() + self.tgt_df.len()) * 4
    }

    /// Distribution summary used by the `count` command and the measurements.
    pub fn summary(&self) -> CoocSummary {
        let mut s = CoocSummary {
            nnz: self.nnz() as u64,
            ..CoocSummary::default()
        };
        for &c in &self.counts {
            match c {
                1 => s.count_1 += 1,
                2 => s.count_2 += 1,
                _ => {}
            }
            s.count_sum += c as u64;
        }
        for r in 0..self.n_src() {
            let len = self.row_ptr[r + 1] - self.row_ptr[r];
            s.max_row = s.max_row.max(len);
        }
        s.memory_bytes = self.memory_bytes() as u64;
        s.fingerprint = self.fingerprint();
        s
    }

    /// FNV-1a over all arrays (little-endian), to compare runs and thread counts.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut put = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        put(&self.n.to_le_bytes());
        if self.mode != CountMode::Binary {
            // Binary fingerprints stay those of the word-only format
            put(&[0xC0, self.mode.code()]);
        }
        for v in [&self.src_df, &self.tgt_df, &self.cols, &self.counts] {
            put(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| put(&x.to_le_bytes()));
        }
        self.row_ptr.iter().for_each(|x| put(&x.to_le_bytes()));
        h
    }

    /// Check every structural invariant; used by tests and debug builds.
    pub fn validate(&self) -> Result<(), String> {
        if self.row_ptr.len() != self.n_src() + 1 || self.row_ptr[0] != 0 {
            return Err("row_ptr has the wrong length or start".into());
        }
        if *self.row_ptr.last().unwrap() as usize != self.nnz() || self.counts.len() != self.nnz() {
            return Err("row_ptr end, cols and counts disagree".into());
        }
        for s in 0..self.n_src() as u32 {
            let (cols, counts) = self.row(s);
            if cols.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!("row {s} is not strictly ascending"));
            }
            for (&t, &c) in cols.iter().zip(counts) {
                if t as usize >= self.n_tgt() || c == 0 {
                    return Err(format!("row {s}: bad entry ({t}, {c})"));
                }
                let (fs, ft) = (
                    self.src_df[s as usize] as u64,
                    self.tgt_df[t as usize] as u64,
                );
                match self.mode {
                    CountMode::Binary => {
                        // The entry is in hand: no search of the row for it (S2: 352 ms → 42 ms
                        // on en-fr large). Same table as `self.contingency(s, t)`.
                        Contingency::from_counts(c as u64, fs, ft, self.n as u64)
                            .map_err(|e| format!("row {s}: {e}"))?;
                    }
                    CountMode::Frequency if c as u64 > fs.min(ft) => {
                        return Err(format!("row {s}: c_st {c} exceeds a token frequency"));
                    }
                    CountMode::MaxOccurrence if c as u64 > fs + ft => {
                        return Err(format!("row {s}: c_st {c} exceeds f_s + f_t"));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Rows of [`CoocCounts::count_sets`] in two passes over the index: row lengths, then each row
/// written into its slice of the exactly sized arrays.
///
/// tried one pass (blocks of rows into their own arrays, then copied): faster in the
/// `count` command (1.15 s against 1.41 s on en-is) but slower inside `train` (2.27 s against
/// 2.12 s for the count stage), so it was not kept.
fn count_rows(
    n_src: usize,
    pool: &ScratchPool,
    accumulate: &(impl Fn(usize, &mut RowScratch) + Sync),
    times: &mut CountTimes,
) -> (Vec<u64>, Vec<u32>, Vec<u32>) {
    // Pass 1: row lengths.
    let t0 = Instant::now();
    let lengths: Vec<u64> = (0..n_src)
        .into_par_iter()
        .with_max_len(64)
        .map(|s| {
            swa_common::cancel::check();
            pool.with(|sc| {
                accumulate(s, sc);
                let len = sc.touched.len() as u64;
                for &t in &sc.touched {
                    sc.count[t as usize] = 0;
                }
                sc.touched.clear();
                len
            })
        })
        .collect();
    let mut row_ptr = Vec::with_capacity(n_src + 1);
    row_ptr.push(0u64);
    for &l in &lengths {
        row_ptr.push(row_ptr.last().unwrap() + l);
    }
    drop(lengths);
    times.row_lengths = t0.elapsed().as_secs_f64();

    // Pass 2: fill the rows, each into its own disjoint slices.
    let t0 = Instant::now();
    let nnz = *row_ptr.last().unwrap() as usize;
    let mut cols = vec![0u32; nnz];
    let mut counts = vec![0u32; nnz];
    let mut slices = Vec::with_capacity(n_src);
    {
        let (mut rest_c, mut rest_n) = (cols.as_mut_slice(), counts.as_mut_slice());
        for s in 0..n_src {
            let len = (row_ptr[s + 1] - row_ptr[s]) as usize;
            let (a, b) = rest_c.split_at_mut(len);
            let (x, y) = rest_n.split_at_mut(len);
            slices.push((a, x));
            rest_c = b;
            rest_n = y;
        }
    }
    slices
        .into_par_iter()
        .enumerate()
        .with_max_len(64)
        .for_each(|(s, (out_cols, out_counts))| {
            swa_common::cancel::check();
            pool.with(|sc| {
                accumulate(s, sc);
                sc.touched.sort_unstable();
                debug_assert_eq!(sc.touched.len(), out_cols.len());
                for (k, &t) in sc.touched.iter().enumerate() {
                    out_cols[k] = t;
                    out_counts[k] = sc.count[t as usize];
                    sc.count[t as usize] = 0;
                }
                sc.touched.clear();
            })
        });
    times.fill = t0.elapsed().as_secs_f64();
    (row_ptr, cols, counts)
}

/// Size and count distribution of a co-occurrence table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoocSummary {
    /// Co-occurring type pairs.
    pub nnz: u64,
    /// Pairs with `c_st = 1`.
    pub count_1: u64,
    /// Pairs with `c_st = 2`.
    pub count_2: u64,
    /// `Σ c_st`.
    pub count_sum: u64,
    /// Longest row (most target types co-occurring with one source type).
    pub max_row: u64,
    /// Bytes of the table.
    pub memory_bytes: u64,
    /// [`CoocCounts::fingerprint`].
    pub fingerprint: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::{HashMap, HashSet};
    use swa_common::corpus::ReadOptions;

    /// B9: ids equal to the row count and above it give zero, never a panic.
    #[test]
    fn lookups_of_out_of_range_ids_are_zero() {
        let tc = corpus(&["a b", "b c", "c a"], &["x y", "y z", "z x"]);
        let c = CoocCounts::count(&tc);
        let (n_s, n_t) = (c.n_src() as u32, c.n_tgt() as u32);
        assert!((0..n_s)
            .flat_map(|s| (0..n_t).map(move |t| (s, t)))
            .any(|(s, t)| c.get(s, t) > 0));
        for s in [n_s, n_s + 1, u32::MAX] {
            assert_eq!(c.get(s, 0), 0);
            assert_eq!(c.row(s), (&[][..], &[][..]));
            assert!(c.contingency(s, 0).is_ok());
        }
        assert_eq!(c.get(0, n_t), 0);
        assert_eq!(c.get(n_s, n_t), 0);
    }

    fn corpus(src: &[&str], tgt: &[&str]) -> TrainingCorpus {
        TrainingCorpus::from_lines(src, tgt, &ReadOptions::default()).unwrap()
    }

    fn ids(tc: &TrainingCorpus, s: &str, t: &str) -> (u32, u32) {
        (
            tc.corpus.src_vocab.get(s.as_bytes()),
            tc.corpus.tgt_vocab.get(t.as_bytes()),
        )
    }

    /// Reference counter: per input line, sets of types, a hash map of pairs.
    #[allow(clippy::type_complexity)]
    fn naive(
        tc: &TrainingCorpus,
    ) -> (
        HashMap<(u32, u32), u32>,
        HashMap<u32, u32>,
        HashMap<u32, u32>,
    ) {
        let (mut joint, mut cs, mut ct) = (HashMap::new(), HashMap::new(), HashMap::new());
        for p in 0..tc.corpus.n_pairs() {
            let w = tc.weights[p];
            let (src, tgt) = tc.corpus.pair(p);
            let s: HashSet<u32> = src.iter().copied().collect();
            let t: HashSet<u32> = tgt.iter().copied().collect();
            for &a in &s {
                *cs.entry(a).or_insert(0) += w;
                for &b in &t {
                    *joint.entry((a, b)).or_insert(0) += w;
                }
            }
            for &b in &t {
                *ct.entry(b).or_insert(0) += w;
            }
        }
        (joint, cs, ct)
    }

    fn assert_matches_naive(tc: &TrainingCorpus, cc: &CoocCounts) {
        cc.validate().unwrap();
        let (joint, cs, ct) = naive(tc);
        assert_eq!(cc.nnz(), joint.len());
        for (&(s, t), &c) in &joint {
            assert_eq!(cc.get(s, t), c, "c_st for ({s}, {t})");
        }
        for s in 0..cc.n_src() as u32 {
            assert_eq!(cc.src_df[s as usize], cs.get(&s).copied().unwrap_or(0));
        }
        for t in 0..cc.n_tgt() as u32 {
            assert_eq!(cc.tgt_df[t as usize], ct.get(&t).copied().unwrap_or(0));
        }
        assert_eq!(cc.n, tc.n);
    }

    /// The `validate` of before S2: each Binary entry's contingency is looked up by search.
    fn validate_by_lookup(cc: &CoocCounts) -> Result<(), String> {
        for s in 0..cc.n_src() as u32 {
            let (cols, counts) = cc.row(s);
            for (&t, &c) in cols.iter().zip(counts) {
                if c > 0 {
                    cc.contingency(s, t).map_err(|e| format!("row {s}: {e}"))?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn validate_agrees_with_the_lookup_reference_on_valid_and_corrupt_counts() {
        let tc = corpus(
            &["a b", "a a c", "a b", "c d", "d a b"],
            &["x y", "x z", "x y", "z w", "w x y"],
        );
        let cc = CoocCounts::count(&tc);
        assert_eq!(cc.validate(), Ok(()));
        assert_eq!(validate_by_lookup(&cc), Ok(()));
        // Every entry in turn pushed past its document frequencies, and every frequency
        // lowered below its count: both must be refused with the reference's message.
        for i in 0..cc.nnz() {
            let mut bad = cc.clone();
            bad.counts[i] = bad.n + 1;
            let (a, b) = (bad.validate(), validate_by_lookup(&bad));
            assert!(a.is_err(), "entry {i} past n was accepted");
            assert_eq!(a, b, "entry {i}");
        }
        for s in 0..cc.n_src() {
            let mut bad = cc.clone();
            bad.src_df[s] = 0;
            let (a, b) = (bad.validate(), validate_by_lookup(&bad));
            assert_eq!(a.is_err(), !cc.row(s as u32).0.is_empty(), "source {s}");
            if a.is_err() {
                assert_eq!(a, b, "source {s}");
            }
        }
    }

    #[test]
    fn hand_counted_example() {
        // Line 3 duplicates line 1 (weight 2); "a" repeats in line 2 but counts once; line 4 is
        // empty on one side and skipped.
        let tc = corpus(
            &["a b", "a a c", "a b", "", "c"],
            &["x y", "x z", "x y", "w", "z"],
        );
        let cc = CoocCounts::count(&tc);
        assert_eq!(cc.n, 4);
        let g = |s, t| {
            let (s, t) = ids(&tc, s, t);
            cc.get(s, t)
        };
        assert_eq!(g("a", "x"), 3);
        assert_eq!(g("a", "y"), 2);
        assert_eq!(g("a", "z"), 1);
        assert_eq!(g("b", "y"), 2);
        assert_eq!(g("b", "z"), 0);
        assert_eq!(g("c", "z"), 2);
        assert_eq!(g("c", "x"), 1);
        let (a, x) = ids(&tc, "a", "x");
        let tab = cc.contingency(a, x).unwrap();
        // c_a = 3, c_x = 3, N = 4
        assert_eq!((tab.n11, tab.n10, tab.n01, tab.n00), (3, 0, 0, 1));
        // "w" only occurs in a skipped line: it is not in the vocabulary at all.
        assert_eq!(tc.corpus.tgt_vocab.get(b"w"), swa_common::corpus::UNK);
        assert_matches_naive(&tc, &cc);
    }

    #[test]
    fn reserved_ids_and_unknown_ids_are_empty() {
        let tc = corpus(&["a"], &["x"]);
        let cc = CoocCounts::count(&tc);
        for s in [0, 1] {
            assert_eq!(cc.row(s).0.len(), 0);
            assert_eq!(cc.src_df[s as usize], 0);
        }
        assert_eq!(cc.get(1_000_000, 2), 0);
        assert_eq!(cc.row(1_000_000).0.len(), 0);
        let t = cc.contingency(1_000_000, 2).unwrap();
        assert_eq!((t.n11, t.n10, t.n01, t.n00), (0, 0, 1, 0));
    }

    #[test]
    fn identical_on_any_thread_count() {
        let mut src = Vec::new();
        let mut tgt = Vec::new();
        let mut x: u64 = 12345;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        for _ in 0..3000 {
            let ls = 1 + next(15);
            let lt = 1 + next(15);
            src.push(
                (0..ls)
                    .map(|_| format!("s{}", next(400)))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            tgt.push(
                (0..lt)
                    .map(|_| format!("t{}", next(400)))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        let tc = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap();
        let runs: Vec<CoocCounts> = [1, 2, 7]
            .iter()
            .map(|&k| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .unwrap()
                    .install(|| CoocCounts::count(&tc))
            })
            .collect();
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
        assert_eq!(runs[0].fingerprint(), runs[2].fingerprint());
        assert_matches_naive(&tc, &runs[0]);
    }

    fn line(words: &[u32], prefix: char) -> String {
        words
            .iter()
            .map(|k| format!("{prefix}{k}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    proptest! {
        #[test]
        fn matches_reference_counter(
            pairs in prop::collection::vec(
                (prop::collection::vec(0u32..12, 0..8), prop::collection::vec(0u32..12, 0..8)),
                1..40,
            )
        ) {
            let src: Vec<String> = pairs.iter().map(|(s, _)| line(s, 's')).collect();
            let tgt: Vec<String> = pairs.iter().map(|(_, t)| line(t, 't')).collect();
            // A corpus whose every line has an empty side is rejected by the reader; that is
            // the reader's contract, not counting's.
            if let Ok(tc) = TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()) {
                let cc = CoocCounts::count(&tc);
                assert_matches_naive(&tc, &cc);
            }
        }
    }
}
