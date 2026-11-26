//! Greedy link selection under fertility caps.
//!
//! **Objectives** ([`Objective`]). For a link set `A`, `r_i(A) = Σ_{j:(i,j)∈A} w_ij` and
//! `k_j(A) = Σ_{i:(i,j)∈A} w_ij`.
//! - [`Modular`]: `F(A) = Σ w_ij` (the control; with caps 1/1, competitive linking).
//! - [`OneSided`]: `F(A) = Σ_i r_i(A)^α` (Lin and Bilmes 2011, concave side on source positions).
//! - [`Symmetric`]: `F(A) = λ Σ_i r_i(A)^α + (1−λ) Σ_j k_j(A)^α` (suggested by Lin and Bilmes,
//!   first evaluated here).
//!
//! The concave objectives use `w⁺ = max(w, 0)` (a power of a negative sum is undefined), and at
//! `α = 1` they *are* the modular objective: the gain is `w` itself, unclipped, and
//! [`Objective::is_modular`] holds, so α = 1 takes the same code path as [`Modular`] and gives
//! identical links. Accumulated weights are kept in `f64`.
//!
//! **The loop** ([`greedy`]). Repeatedly add the feasible candidate with the largest marginal
//! gain. A candidate is feasible while its source `i` has fewer than `src_cap[i]` links, its
//! target `j` fewer than `tgt_cap[j]`, and fewer than `max_links` links have been chosen. Ties
//! go to the smallest `(i, j)`. A link is added only if its gain is `> τ` (`min_gain`); `τ = 0`
//! is "gain > 0" rule (Lin and Bilmes's Algorithm 1). The loop stops at the first
//! best gain that is not above `τ`, or when the budget is used up, or when nothing is feasible.
//!
//! **Lazy greedy** ([`lazy_greedy`], Minoux 1978). A max-heap of `(gain, candidate, stamp)`,
//! ordered by gain (descending, `total_cmp`) and then by candidate index (ascending, i.e. by
//! `(i, j)`). The stamp is the number of links chosen when the gain was computed. Pop the top:
//! if it is infeasible, drop it (caps only fill up); if its stamp is current, its gain is exact
//! and it is taken; otherwise recompute its gain and push it back (or drop it if the gain is
//! `≤ τ`, which, by diminishing returns, it stays). With diminishing returns, stored gains are
//! upper bounds, so a current top beats every other candidate's current gain in the same order
//! that full greedy uses (gain, then `(i, j)`): the two choose the same sequence (tested byte
//! for byte). This needs the computed gains not to increase as `r_i`, `k_j` grow. That is exact
//! in real arithmetic; in `f64`, `(r+w)^α − r^α` could in principle rise by an ulp between two
//! states whose true gains differ by less than that, which never occurred in the tests.
//!
//! **Stopping**: minimum gain `τ`; link budget `B = ⌈β·(l+m)/2⌉`
//! ([`budget_links`]); per-link penalty `π`, which is the objective [`Penalized`]
//! `G(A) = F(A) − π|A|` and stops at the first non-positive gain. `π` and `τ = π` give the same
//! links: the penalty subtracts the same constant from every gain, and `g − π > 0 ⇔ g > π` holds
//! exactly in IEEE arithmetic.
//!
//! **Caps.** Per position, so that a global cap `b` and word-dependent caps `k_j`
//! ([`FertilityCounts`], [`WordCapRule`]) go through the same loop. `u16::MAX` means no cap.
//! Modular greedy with caps 1/1 is Melamed's competitive linking; with target cap 1 alone it is
//! the per-column argmax (Max-θ's `fwd`).
//!
//! **Modular fast path.** When [`Objective::is_modular`] is true, gains never change, so the
//! candidates with a gain `> τ` are sorted once by `(gain desc, (i, j))` and scanned. This gives
//! exactly the sequence of the general loop (tested), in `O(|E| log |E|)` instead of
//! `O(|A|·|E|)`. Both [`greedy`] and [`lazy_greedy`] use it.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use super::{Directions, Link, Links, Solver};
use crate::candidates::{generate, CandidateScratch, CandidateStrategy};
use crate::matrix::ScoreMatrix;

/// A set function maximised by [`greedy`], given through its marginal gains.
///
/// `value(A)` is the sum of the gains of A's links added one after another (in any order: the
/// sum telescopes), with `F(∅) = 0`.
pub trait Objective: Sync {
    /// Accumulated per-row/per-column state (e.g. `r_i(A)`, `k_j(A)`).
    type State: Default + Send;
    /// Prepare `st` for an empty link set on an `l × m` pair.
    fn reset(&self, l: usize, m: usize, st: &mut Self::State);
    /// Marginal gain of adding `(i, j)` with weight `w` to the current set.
    fn gain(&self, st: &Self::State, i: usize, j: usize, w: f32) -> f64;
    /// Record that `(i, j)` with weight `w` was added.
    fn add(&self, st: &mut Self::State, i: usize, j: usize, w: f32);
    /// True if gains never depend on the current set (then [`greedy`] sorts once).
    fn is_modular(&self) -> bool {
        false
    }
    /// The objective value of a whole link set; `w(i, j)` gives the weights.
    fn value(&self, l: usize, m: usize, links: &[Link], w: impl Fn(usize, usize) -> f32) -> f64 {
        let mut st = Self::State::default();
        self.reset(l, m, &mut st);
        let mut v = 0.0;
        for &(i, j) in links {
            let (i, j) = (i as usize, j as usize);
            let x = w(i, j);
            v += self.gain(&st, i, j, x);
            self.add(&mut st, i, j, x);
        }
        v
    }
}

/// The modular objective `Σ w_ij` (the `α = 1` control; with caps 1/1, competitive linking).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Modular;

impl Objective for Modular {
    type State = ();
    fn reset(&self, _: usize, _: usize, _: &mut ()) {}
    #[inline]
    fn gain(&self, _: &(), _: usize, _: usize, w: f32) -> f64 {
        w as f64
    }
    fn add(&self, _: &mut (), _: usize, _: usize, _: f32) {}
    fn is_modular(&self) -> bool {
        true
    }
}

/// Accumulated weights of the concave objectives: `r[i] = r_i(A)`, `c[j] = k_j(A)` (`c` is
/// left empty by [`OneSided`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowCol {
    pub r: Vec<f64>,
    pub c: Vec<f64>,
}

/// `max(w, 0)` in `f64` (NaN counts as 0).
#[inline]
fn pos(w: f32) -> f64 {
    if w > 0.0 {
        w as f64
    } else {
        0.0
    }
}

/// `(acc + w)^α − acc^α`.
#[inline]
fn concave_step(alpha: f64, acc: f64, w: f64) -> f64 {
    (acc + w).powf(alpha) - acc.powf(alpha)
}

/// `F(A) = Σ_i r_i(A)^α`, `0 < α ≤ 1` (Lin and Bilmes 2011): the concave function over source
/// positions. Monotone and submodular for `w ≥ 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneSided {
    pub alpha: f64,
}

impl Objective for OneSided {
    type State = RowCol;
    fn reset(&self, l: usize, _: usize, st: &mut RowCol) {
        st.r.clear();
        st.r.resize(l, 0.0);
        st.c.clear();
    }
    #[inline]
    fn gain(&self, st: &RowCol, i: usize, _: usize, w: f32) -> f64 {
        if self.alpha == 1.0 {
            return w as f64;
        }
        concave_step(self.alpha, st.r[i], pos(w))
    }
    fn add(&self, st: &mut RowCol, i: usize, _: usize, w: f32) {
        st.r[i] += pos(w);
    }
    fn is_modular(&self) -> bool {
        self.alpha == 1.0
    }
}

/// `F(A) = λ Σ_i r_i(A)^α + (1−λ) Σ_j k_j(A)^α`, `0 < α ≤ 1`, `0 ≤ λ ≤ 1`: the symmetric
/// objective. `λ = 1` is [`OneSided`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Symmetric {
    pub alpha: f64,
    pub lambda: f64,
}

impl Objective for Symmetric {
    type State = RowCol;
    fn reset(&self, l: usize, m: usize, st: &mut RowCol) {
        st.r.clear();
        st.r.resize(l, 0.0);
        st.c.clear();
        st.c.resize(m, 0.0);
    }
    #[inline]
    fn gain(&self, st: &RowCol, i: usize, j: usize, w: f32) -> f64 {
        if self.alpha == 1.0 {
            return w as f64;
        }
        let w = pos(w);
        self.lambda * concave_step(self.alpha, st.r[i], w)
            + (1.0 - self.lambda) * concave_step(self.alpha, st.c[j], w)
    }
    fn add(&self, st: &mut RowCol, i: usize, j: usize, w: f32) {
        let w = pos(w);
        st.r[i] += w;
        st.c[j] += w;
    }
    fn is_modular(&self) -> bool {
        self.alpha == 1.0
    }
}

/// `G(A) = F(A) − π|A|`: every gain minus `π` (per-link penalty).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalized<O> {
    pub inner: O,
    pub penalty: f64,
}

impl<O: Objective> Objective for Penalized<O> {
    type State = O::State;
    fn reset(&self, l: usize, m: usize, st: &mut O::State) {
        self.inner.reset(l, m, st)
    }
    #[inline]
    fn gain(&self, st: &O::State, i: usize, j: usize, w: f32) -> f64 {
        self.inner.gain(st, i, j, w) - self.penalty
    }
    fn add(&self, st: &mut O::State, i: usize, j: usize, w: f32) {
        self.inner.add(st, i, j, w)
    }
    fn is_modular(&self) -> bool {
        self.inner.is_modular()
    }
}

/// `⌈β·(l+m)/2⌉`, the link budget.
pub fn budget_links(beta: f64, l: usize, m: usize) -> usize {
    let b = (beta * (l + m) as f64 / 2.0).ceil();
    if b.is_finite() && b >= 0.0 {
        b as usize
    } else {
        usize::MAX
    }
}

/// An entry of the lazy-greedy heap: larger gain first, then smaller candidate index.
#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    gain: f64,
    k: u32,
    stamp: u32,
}

impl Ord for HeapEntry {
    fn cmp(&self, o: &Self) -> Ordering {
        self.gain.total_cmp(&o.gain).then(o.k.cmp(&self.k))
    }
}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for HeapEntry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for HeapEntry {}

/// Scratch for [`greedy`], reused across sentences.
#[derive(Default)]
pub struct GreedyScratch<S> {
    st: S,
    src_used: Vec<u16>,
    tgt_used: Vec<u16>,
    w: Vec<f32>,
    alive: Vec<bool>,
    order: Vec<(f64, u32)>,
    heap: BinaryHeap<HeapEntry>,
}

/// Full greedy maximisation of `obj` over `cands` (sorted by `(i, j)`, without duplicates)
/// under per-position caps, the minimum gain `min_gain` (a link needs a gain `> min_gain`) and
/// at most `max_links` links: every live candidate's gain is recomputed at every step. The
/// chosen links go to `out`, sorted by `(i, j)`.
#[allow(clippy::too_many_arguments)]
pub fn greedy<O: Objective>(
    obj: &O,
    mat: &ScoreMatrix,
    cands: &[Link],
    src_cap: &[u16],
    tgt_cap: &[u16],
    min_gain: f64,
    max_links: usize,
    s: &mut GreedyScratch<O::State>,
    out: &mut Vec<Link>,
) {
    select(
        obj, mat, cands, src_cap, tgt_cap, min_gain, max_links, false, s, out,
    )
}

/// [`greedy`] with lazy evaluation (Minoux): the same links, for objectives with diminishing
/// returns (every [`Objective`] in this module), with far fewer gain evaluations.
#[allow(clippy::too_many_arguments)]
pub fn lazy_greedy<O: Objective>(
    obj: &O,
    mat: &ScoreMatrix,
    cands: &[Link],
    src_cap: &[u16],
    tgt_cap: &[u16],
    min_gain: f64,
    max_links: usize,
    s: &mut GreedyScratch<O::State>,
    out: &mut Vec<Link>,
) {
    select(
        obj, mat, cands, src_cap, tgt_cap, min_gain, max_links, true, s, out,
    )
}

#[allow(clippy::too_many_arguments)]
fn select<O: Objective>(
    obj: &O,
    mat: &ScoreMatrix,
    cands: &[Link],
    src_cap: &[u16],
    tgt_cap: &[u16],
    min_gain: f64,
    max_links: usize,
    lazy: bool,
    s: &mut GreedyScratch<O::State>,
    out: &mut Vec<Link>,
) {
    out.clear();
    debug_assert!(cands.windows(2).all(|w| w[0] < w[1]));
    let (l, m) = (mat.l, mat.m);
    debug_assert!(src_cap.len() == l && tgt_cap.len() == m);
    s.src_used.clear();
    s.src_used.resize(l, 0);
    s.tgt_used.clear();
    s.tgt_used.resize(m, 0);
    s.w.clear();
    s.w.extend(cands.iter().map(|&(i, j)| mat.get(i as usize, j as usize)));
    obj.reset(l, m, &mut s.st);
    if max_links == 0 {
        return;
    }
    let feasible =
        |su: &[u16], tu: &[u16], i: usize, j: usize| su[i] < src_cap[i] && tu[j] < tgt_cap[j];

    if obj.is_modular() {
        // Static gains: one sort, then a scan. Gains `<= τ` are never added (the scan would stop
        // at the first of them), so they are dropped before sorting. `+ 0.0` turns −0 into +0,
        // so that the total order agrees with `>` (used by the general loop).
        s.order.clear();
        for (k, (&(i, j), &w)) in cands.iter().zip(&s.w).enumerate() {
            let g = obj.gain(&s.st, i as usize, j as usize, w) + 0.0;
            if g > min_gain {
                s.order.push((g, k as u32));
            }
        }
        s.order
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, k) in &s.order {
            let (i, j) = cands[k as usize];
            let (iu, ju) = (i as usize, j as usize);
            if !feasible(&s.src_used, &s.tgt_used, iu, ju) {
                continue;
            }
            s.src_used[iu] += 1;
            s.tgt_used[ju] += 1;
            obj.add(&mut s.st, iu, ju, s.w[k as usize]);
            out.push((i, j));
            if out.len() >= max_links {
                break;
            }
        }
    } else if lazy {
        // Lazy greedy: stale gains are upper bounds (diminishing returns), and a gain computed
        // at the current step (`stamp == now`) is exact. Gains `<= τ` stay `<= τ`, so they are
        // dropped. `+ 0.0` as above.
        s.heap.clear();
        for (k, (&(i, j), &w)) in cands.iter().zip(&s.w).enumerate() {
            let g = obj.gain(&s.st, i as usize, j as usize, w) + 0.0;
            if g > min_gain {
                s.heap.push(HeapEntry {
                    gain: g,
                    k: k as u32,
                    stamp: 0,
                });
            }
        }
        let mut now = 0u32;
        while let Some(e) = s.heap.pop() {
            let k = e.k as usize;
            let (i, j) = cands[k];
            let (iu, ju) = (i as usize, j as usize);
            if !feasible(&s.src_used, &s.tgt_used, iu, ju) {
                continue;
            }
            if e.stamp != now {
                let g = obj.gain(&s.st, iu, ju, s.w[k]) + 0.0;
                if g > min_gain {
                    s.heap.push(HeapEntry {
                        gain: g,
                        k: e.k,
                        stamp: now,
                    });
                }
                continue;
            }
            s.src_used[iu] += 1;
            s.tgt_used[ju] += 1;
            obj.add(&mut s.st, iu, ju, s.w[k]);
            out.push((i, j));
            now += 1;
            if out.len() >= max_links {
                break;
            }
        }
    } else {
        // Full greedy: rescan every live candidate at every step.
        s.alive.clear();
        s.alive.resize(cands.len(), true);
        loop {
            let mut best: Option<(usize, f64)> = None;
            for (k, &(i, j)) in cands.iter().enumerate() {
                if !s.alive[k] {
                    continue;
                }
                let (iu, ju) = (i as usize, j as usize);
                if !feasible(&s.src_used, &s.tgt_used, iu, ju) {
                    s.alive[k] = false;
                    continue;
                }
                let g = obj.gain(&s.st, iu, ju, s.w[k]);
                // Strict `>`: on equal gains the earlier, i.e. smaller (i, j), wins.
                if !g.is_nan() && best.is_none_or(|(_, bg)| g > bg) {
                    best = Some((k, g));
                }
            }
            let Some((k, g)) = best else { break };
            if g <= min_gain {
                break;
            }
            let (i, j) = cands[k];
            let (iu, ju) = (i as usize, j as usize);
            s.alive[k] = false;
            s.src_used[iu] += 1;
            s.tgt_used[ju] += 1;
            obj.add(&mut s.st, iu, ju, s.w[k]);
            out.push((i, j));
            if out.len() >= max_links {
                break;
            }
        }
    }
    out.sort_unstable();
}

/// No cap on a side.
pub const NO_CAP: u16 = u16::MAX;

/// Default target cap (one partition matroid on target fertility, `b = 1`).
pub const DEFAULT_TGT_CAP: u16 = 1;

/// Which weights the greedy solver maximises over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// The matrix as the pipeline gives it: `D` (2D-normalised), or raw `M` with `--raw`.
    Matrix,
    /// `R`: the raw association matrix normalised per source row, `R[i,j] = M⁺[i,j] / Σ_j'
    /// M⁺[i,j']` with `M⁺ = max(M, 0)` (a row without positive scores stays 0). The stand-in for
    /// Lin and Bilmes's per-source-normalised IBM 2 posteriors. 2D normalisation is skipped.
    Row,
}

impl FromStr for Weights {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "matrix" => Ok(Weights::Matrix),
            "row" => Ok(Weights::Row),
            _ => Err(format!("unknown weights {s:?} (matrix or row)")),
        }
    }
}

impl fmt::Display for Weights {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Weights::Matrix => "matrix",
            Weights::Row => "row",
        })
    }
}

/// Row-normalise `v` (`l × m`) in place: `max(v, 0) / Σ_row max(v, 0)` (sums in `f64`).
pub fn row_normalize(l: usize, m: usize, v: &mut [f32]) {
    debug_assert_eq!(v.len(), l * m);
    if m == 0 {
        return;
    }
    for row in v.chunks_exact_mut(m) {
        let sum: f64 = row.iter().map(|&x| pos(x)).sum();
        for x in row.iter_mut() {
            *x = if sum > 0.0 {
                (pos(*x) / sum) as f32
            } else {
                0.0
            };
        }
    }
}

/// Largest word-dependent cap considered (`b ∈ {1..5}`).
pub const MAX_WORD_CAP: u16 = 5;

/// Default `θ_k` of the word-dependent caps.
pub const DEFAULT_THETA_K: f32 = 0.8;

/// How `k_j` is read off the fertility distribution `p_b(f)` = share of the occurrences of
/// target type `f` with at most `b` links in the first pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapReading {
    /// The smallest `b ∈ {1..5}` with `p_b(f) ≥ θ_k` (5 if there is none): the intended rule.
    AtLeast,
    /// The largest `b ∈ {1..5}` with `p_b(f) ≤ θ_k` (1 if there is none): Lin and Bilmes's
    /// definition as printed, probably inverted.
    Printed,
}

/// Default θ₁ of the first pass behind word-dependent caps: the published 2D-Linking default
/// The first pass is 2D-normalised Max-θ (union) at θ₁, whatever the second pass
/// uses: at θ₁ = 0 on en-fr medium, 47 % of target tokens got `k_j ≥ 2`, at 0.2 3 %, against
/// Lin and Bilmes's "about 10 percent".
pub const DEFAULT_FIRST_THETA: f32 = 0.2;

/// The word-dependent target caps `k_j`: a reading, `θ_k` and the first pass's θ₁. On the
/// command line `READING[:THETA_K[:THETA_1]]`, READING `at-least` or `printed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordCapRule {
    pub reading: CapReading,
    pub theta_k: f32,
    pub first_theta: f32,
}

impl FromStr for WordCapRule {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let mut parts = s.split(':');
        let name = parts.next().unwrap_or("");
        let arg = parts.next();
        let arg1 = parts.next();
        if parts.next().is_some() {
            return Err(format!(
                "word-cap rule {s:?} has too many fields (READING[:THETA_K[:THETA_1]])"
            ));
        }
        let reading = match name {
            "at-least" => CapReading::AtLeast,
            "printed" => CapReading::Printed,
            _ => {
                return Err(format!(
                    "unknown word-cap rule {s:?} (at-least or printed, then [:THETA_K[:THETA_1]])"
                ))
            }
        };
        let theta_k = match arg {
            None => DEFAULT_THETA_K,
            Some(a) => {
                let t: f32 = a
                    .parse()
                    .map_err(|_| format!("bad THETA_K in word-cap rule {s:?}"))?;
                if !(t.is_finite() && (0.0..=1.0).contains(&t)) {
                    return Err(format!("THETA_K must be between 0 and 1, got {a}"));
                }
                t
            }
        };
        let first_theta = match arg1 {
            None => DEFAULT_FIRST_THETA,
            Some(a) => {
                let t: f32 = a
                    .parse()
                    .map_err(|_| format!("bad THETA_1 in word-cap rule {s:?}"))?;
                if !(t.is_finite() && t >= 0.0) {
                    return Err(format!("THETA_1 must be a finite number >= 0, got {a}"));
                }
                t
            }
        };
        Ok(WordCapRule {
            reading,
            theta_k,
            first_theta,
        })
    }
}

impl fmt::Display for WordCapRule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let name = match self.reading {
            CapReading::AtLeast => "at-least",
            CapReading::Printed => "printed",
        };
        write!(f, "{name}:{}:{}", self.theta_k, self.first_theta)
    }
}

/// Per target type, how many occurrences had 0, 1, …, 5 and more than 5 links in a first-pass
/// alignment. Integer counts, so the result does not depend on the order pairs are added in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FertilityCounts {
    hist: Vec<[u64; MAX_WORD_CAP as usize + 2]>,
    fert: Vec<u16>,
}

impl FertilityCounts {
    /// Add one pair: its target type ids and its links (any order, no duplicates).
    pub fn add_pair(&mut self, tgt: &[u32], links: &[Link]) {
        self.fert.clear();
        self.fert.resize(tgt.len(), 0);
        for &(_, j) in links {
            self.fert[j as usize] = self.fert[j as usize].saturating_add(1);
        }
        for (&t, &f) in tgt.iter().zip(&self.fert) {
            let t = t as usize;
            if self.hist.len() <= t {
                self.hist.resize(t + 1, [0; MAX_WORD_CAP as usize + 2]);
            }
            self.hist[t][(f as usize).min(MAX_WORD_CAP as usize + 1)] += 1;
        }
    }

    /// The cap of every type id under `rule` (0 for types never seen: use the global cap).
    pub fn caps(&self, rule: WordCapRule) -> Vec<u16> {
        let th = rule.theta_k as f64;
        self.hist
            .iter()
            .map(|h| {
                let n: u64 = h.iter().sum();
                if n == 0 {
                    return 0;
                }
                // p[b] = share with at most b links.
                let mut p = [0f64; MAX_WORD_CAP as usize + 1];
                let mut cum = 0;
                for b in 0..=MAX_WORD_CAP as usize {
                    cum += h[b];
                    p[b] = cum as f64 / n as f64;
                }
                let bs = 1..=MAX_WORD_CAP;
                match rule.reading {
                    CapReading::AtLeast => bs
                        .into_iter()
                        .find(|&b| p[b as usize] >= th)
                        .unwrap_or(MAX_WORD_CAP),
                    CapReading::Printed => bs
                        .into_iter()
                        .rev()
                        .find(|&b| p[b as usize] <= th)
                        .unwrap_or(1),
                }
            })
            .collect()
    }
}

/// Settings of the greedy solver (`--solver greedy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreedyConfig {
    /// Minimum gain `τ`: a link needs a gain `> τ` (on the command line, `--theta`).
    pub min_gain: f32,
    /// Candidate set (generated on the weights).
    pub candidates: CandidateStrategy,
    /// Links per source position (`NO_CAP` = none).
    pub src_cap: u16,
    /// Links per target position (`NO_CAP` = none); with `word_caps`, the cap of target types
    /// the first pass has no estimate for.
    pub tgt_cap: u16,
    /// Link budget `β`: at most `⌈β·(l+m)/2⌉` links (`None` = no budget).
    pub budget: Option<f32>,
    /// Per-link penalty `π` (0 = none).
    pub penalty: f32,
    /// Concavity `α ∈ (0, 1]`; 1 is the modular objective.
    pub alpha: f32,
    /// `None`: the one-sided objective; `Some(λ)`, `λ ∈ [0, 1]`: the symmetric one.
    pub lambda: Option<f32>,
    /// Lazy (true, the default) or full greedy: the same links.
    pub lazy: bool,
    /// Weights: the matrix (`D` or raw `M`) or the row-normalised `R`.
    pub weights: Weights,
    /// Word-dependent target caps `k_j` from a first-pass alignment (`None` = the global cap).
    pub word_caps: Option<WordCapRule>,
    /// Caps adaptive to the length ratio (experiment E7): every source word may take
    /// `max(1, ⌈m/l⌉)` links and every target word `max(1, ⌈l/m⌉)`, replacing `src_cap` and
    /// `tgt_cap` (word caps still take precedence for the target types they cover).
    pub adaptive_caps: bool,
}

impl GreedyConfig {
    /// The defaults for a given minimum gain: all candidates, target cap 1, no
    /// source cap, no budget, no penalty, the modular objective (`α = 1`), lazy evaluation,
    /// matrix weights, no word-dependent caps.
    pub fn with_min_gain(min_gain: f32) -> Self {
        GreedyConfig {
            min_gain,
            candidates: CandidateStrategy::All,
            src_cap: NO_CAP,
            tgt_cap: DEFAULT_TGT_CAP,
            budget: None,
            penalty: 0.0,
            alpha: 1.0,
            lambda: None,
            lazy: true,
            weights: Weights::Matrix,
            word_caps: None,
            adaptive_caps: false,
        }
    }

    /// The source and target caps for an `l × m` sentence pair.
    pub fn caps_for(&self, l: usize, m: usize) -> (u16, u16) {
        if self.adaptive_caps && l > 0 && m > 0 {
            let r = |a: usize, b: usize| a.div_ceil(b).clamp(1, u16::MAX as usize - 1) as u16;
            (r(m, l), r(l, m))
        } else {
            (self.src_cap, self.tgt_cap)
        }
    }

    /// The options that differ from [`GreedyConfig::with_min_gain`], as `key=value` words
    /// (for `scheme` strings).
    pub fn describe(&self) -> Vec<String> {
        let d = GreedyConfig::with_min_gain(self.min_gain);
        let cap = |c: u16| {
            if c == NO_CAP {
                "0".to_string()
            } else {
                c.to_string()
            }
        };
        let mut v = Vec::new();
        if self.candidates != d.candidates {
            v.push(format!("candidates={}", self.candidates));
        }
        if self.src_cap != d.src_cap {
            v.push(format!("src_fertility={}", cap(self.src_cap)));
        }
        if self.tgt_cap != d.tgt_cap {
            v.push(format!("tgt_fertility={}", cap(self.tgt_cap)));
        }
        if self.adaptive_caps {
            v.push("adaptive_caps".into());
        }
        if let Some(b) = self.budget {
            v.push(format!("budget={b}"));
        }
        if self.penalty != 0.0 {
            v.push(format!("penalty={}", self.penalty));
        }
        if self.alpha != d.alpha {
            v.push(format!("alpha={}", self.alpha));
        }
        if let Some(l) = self.lambda {
            v.push(format!("lam={l}"));
        }
        if self.lazy != d.lazy {
            v.push(format!("lazy={}", self.lazy));
        }
        if self.weights != d.weights {
            v.push(format!("weights={}", self.weights));
        }
        if let Some(r) = self.word_caps {
            v.push(format!("word_caps={r}"));
        }
        v
    }
}

/// A cap given as a count, 0 meaning none.
pub fn cap_from_count(n: usize) -> Result<u16, String> {
    match n {
        0 => Ok(NO_CAP),
        n if n < NO_CAP as usize => Ok(n as u16),
        _ => Err(format!(
            "a fertility cap must be below {NO_CAP} (0 = no cap), got {n}"
        )),
    }
}

/// Check a budget `β` and penalty `π` given as numbers (0 = off for both).
pub fn check_budget_penalty(budget: f64, penalty: f64) -> Result<(Option<f32>, f32), String> {
    if !(budget.is_finite() && budget >= 0.0) {
        return Err(format!(
            "budget must be a finite number >= 0 (0 = none), got {budget}"
        ));
    }
    if !(penalty.is_finite() && penalty >= 0.0) {
        return Err(format!(
            "penalty must be a finite number >= 0 (0 = none), got {penalty}"
        ));
    }
    Ok(((budget > 0.0).then_some(budget as f32), penalty as f32))
}

/// Check `α ∈ (0, 1]` and `λ ∈ [0, 1]`.
pub fn check_alpha_lambda(alpha: f64, lambda: Option<f64>) -> Result<(f32, Option<f32>), String> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(format!(
            "alpha must be a number in (0, 1] (1 = modular), got {alpha}"
        ));
    }
    if let Some(l) = lambda {
        if !(0.0..=1.0).contains(&l) {
            return Err(format!("lambda must be a number in [0, 1], got {l}"));
        }
    }
    Ok((alpha as f32, lambda.map(|l| l as f32)))
}

/// The greedy solver: weights, candidates, caps, then [`lazy_greedy`] or [`greedy`] with the
/// configured objective. A joint solver. With `tgt_caps` (from [`FertilityCounts::caps`],
/// indexed by target type id, 0 = no estimate), [`Solver::solve_pair`] uses the word-dependent
/// target caps; [`Solver::solve`], which has no ids, the global cap.
#[derive(Clone, Debug, PartialEq)]
pub struct Greedy {
    pub cfg: GreedyConfig,
    pub tgt_caps: Option<Arc<[u16]>>,
}

impl Greedy {
    /// The solver with global caps.
    pub fn new(cfg: GreedyConfig) -> Self {
        Greedy {
            cfg,
            tgt_caps: None,
        }
    }

    /// The solver with word-dependent target caps.
    pub fn with_tgt_caps(cfg: GreedyConfig, tgt_caps: Arc<[u16]>) -> Self {
        Greedy {
            cfg,
            tgt_caps: Some(tgt_caps),
        }
    }

    /// The per-position caps of an `l × m` pair (word-dependent target caps when the target
    /// ids are given and the solver has a table).
    fn fill_caps(
        &self,
        l: usize,
        m: usize,
        tgt: Option<&[u32]>,
        src_caps: &mut Vec<u16>,
        tgt_caps: &mut Vec<u16>,
    ) {
        let (src_cap, tgt_cap) = self.cfg.caps_for(l, m);
        src_caps.clear();
        src_caps.resize(l, src_cap);
        tgt_caps.clear();
        match (&self.tgt_caps, tgt) {
            (Some(tab), Some(t)) => {
                debug_assert_eq!(t.len(), m);
                tgt_caps.extend(t.iter().map(|&id| match tab.get(id as usize) {
                    Some(&k) if k > 0 => k,
                    _ => tgt_cap,
                }));
            }
            _ => tgt_caps.resize(m, tgt_cap),
        }
    }

    fn solve_with(
        &self,
        mat: &ScoreMatrix,
        tgt: Option<&[u32]>,
        s: &mut GreedySolverScratch,
        out: &mut Links,
    ) {
        out.clear();
        let c = &self.cfg;
        let mut wbuf = std::mem::take(&mut s.wbuf);
        let rm;
        let mat = match c.weights {
            Weights::Matrix => mat,
            Weights::Row => {
                wbuf.clear();
                wbuf.extend_from_slice(mat.v);
                let w = ScoreMatrix::new(mat.l, mat.m, &mut wbuf);
                row_normalize(w.l, w.m, w.v);
                rm = w;
                &rm
            }
        };
        generate(mat, c.candidates, &mut s.cand, &mut s.cands);
        self.fill_caps(mat.l, mat.m, tgt, &mut s.src_cap, &mut s.tgt_cap);
        let max_links = c
            .budget
            .map_or(usize::MAX, |b| budget_links(b as f64, mat.l, mat.m));
        let alpha = c.alpha as f64;
        let run = Run {
            cfg: c,
            mat,
            cands: &s.cands,
            src_cap: &s.src_cap,
            tgt_cap: &s.tgt_cap,
            max_links,
        };
        if alpha == 1.0 {
            run.go(Modular, &mut s.g0, &mut out.joint);
        } else {
            match c.lambda {
                None => run.go(OneSided { alpha }, &mut s.g1, &mut out.joint),
                Some(l) => run.go(
                    Symmetric {
                        alpha,
                        lambda: l as f64,
                    },
                    &mut s.g1,
                    &mut out.joint,
                ),
            }
        }
        s.wbuf = wbuf;
    }
}

/// One solver call's inputs, shared by every objective.
struct Run<'a, 'm> {
    cfg: &'a GreedyConfig,
    mat: &'a ScoreMatrix<'m>,
    cands: &'a [Link],
    src_cap: &'a [u16],
    tgt_cap: &'a [u16],
    max_links: usize,
}

impl Run<'_, '_> {
    fn go<O: Objective + Copy>(
        &self,
        obj: O,
        s: &mut GreedyScratch<O::State>,
        out: &mut Vec<Link>,
    ) {
        let tau = self.cfg.min_gain as f64;
        let lazy = self.cfg.lazy;
        let (mat, cands, sc, tc, ml) = (
            self.mat,
            self.cands,
            self.src_cap,
            self.tgt_cap,
            self.max_links,
        );
        if self.cfg.penalty > 0.0 {
            let p = Penalized {
                inner: obj,
                penalty: self.cfg.penalty as f64,
            };
            select(&p, mat, cands, sc, tc, tau, ml, lazy, s, out);
        } else {
            select(&obj, mat, cands, sc, tc, tau, ml, lazy, s, out);
        }
    }
}

/// Scratch for [`Greedy`].
#[derive(Default)]
pub struct GreedySolverScratch {
    cand: CandidateScratch,
    cands: Vec<Link>,
    src_cap: Vec<u16>,
    tgt_cap: Vec<u16>,
    wbuf: Vec<f32>,
    g0: GreedyScratch<()>,
    g1: GreedyScratch<RowCol>,
}

impl Solver for Greedy {
    type Scratch = GreedySolverScratch;

    fn directions(&self) -> Directions {
        Directions::Joint
    }

    fn solve(&self, mat: &ScoreMatrix, s: &mut GreedySolverScratch, out: &mut Links) {
        self.solve_with(mat, None, s, out)
    }

    fn solve_pair(
        &self,
        mat: &ScoreMatrix,
        _src: &[u32],
        tgt: &[u32],
        s: &mut GreedySolverScratch,
        out: &mut Links,
    ) {
        self.solve_with(mat, Some(tgt), s, out)
    }
}

// ---------------------------------------------------------------------------------------------
// Block candidates

/// A block of links `(i0..i1) × (j0..j1)` (exclusive ends): the words of a multiword glossary
/// entry on both sides. A block is never decomposed into word translations: it is accepted or
/// rejected as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Block {
    pub i0: u16,
    pub i1: u16,
    pub j0: u16,
    pub j1: u16,
}

/// Finds the block candidates of a sentence pair from its word ids (with a weight each, which
/// the solver does not use: a block's gain comes from the matrix).
pub trait BlockFinder: Sync {
    fn blocks(&self, src: &[u32], tgt: &[u32], out: &mut Vec<(Block, f32)>);
}

/// Modular greedy with block candidates (multiword entries (a)): every single cell
/// and every block is one candidate. A block's gain is the sum of its cells' weights; it is
/// feasible while none of its source and target words has a link, and once taken its words
/// take no other link. Single links follow the caps as in [`Greedy`]. Candidates are taken in
/// the order (gain descending, then the block `(i0, i1, j0, j1)` ascending, a single link
/// `(i, j)` being the block `(i, i+1, j, j+1)`) while the gain is `> τ`.
///
/// Only the modular objective with matrix weights and without budget or penalty takes
/// blocks. A pair without blocks is solved by the wrapped [`Greedy`] itself, so the links are
/// those of the plain solver.
pub struct BlockGreedy<'a> {
    greedy: Greedy,
    finder: &'a dyn BlockFinder,
}

impl<'a> BlockGreedy<'a> {
    pub fn new(greedy: Greedy, finder: &'a dyn BlockFinder) -> Result<BlockGreedy<'a>, String> {
        let c = &greedy.cfg;
        if c.alpha != 1.0 || c.penalty != 0.0 || c.budget.is_some() || c.weights != Weights::Matrix
        {
            return Err(
                "block candidates need the modular greedy objective with matrix \
                        weights, without budget or penalty"
                    .into(),
            );
        }
        Ok(BlockGreedy { greedy, finder })
    }
}

/// Scratch for [`BlockGreedy`].
#[derive(Default)]
pub struct BlockGreedyScratch {
    inner: GreedySolverScratch,
    blocks: Vec<(Block, f32)>,
    items: Vec<(f64, Block)>,
    src_n: Vec<u16>,
    tgt_n: Vec<u16>,
    src_blocked: Vec<bool>,
    tgt_blocked: Vec<bool>,
}

/// The scan of [`BlockGreedy`] (public for tests): `cands` are the single candidates,
/// `blocks` the block candidates.
#[allow(clippy::too_many_arguments)]
pub fn modular_with_blocks(
    mat: &ScoreMatrix,
    cands: &[Link],
    blocks: &[(Block, f32)],
    src_cap: &[u16],
    tgt_cap: &[u16],
    tau: f64,
    s: &mut BlockGreedyScratch,
    out: &mut Vec<Link>,
) {
    let m = mat.m;
    s.items.clear();
    for &(i, j) in cands {
        let g = mat.v[i as usize * m + j as usize] as f64;
        if g > tau {
            s.items.push((
                g,
                Block {
                    i0: i,
                    i1: i + 1,
                    j0: j,
                    j1: j + 1,
                },
            ));
        }
    }
    for &(b, _) in blocks {
        let mut g = 0.0f64;
        for i in b.i0 as usize..b.i1 as usize {
            for j in b.j0 as usize..b.j1 as usize {
                g += mat.v[i * m + j] as f64;
            }
        }
        if g > tau {
            s.items.push((g, b));
        }
    }
    s.items
        .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    s.src_n.clear();
    s.src_n.resize(mat.l, 0);
    s.tgt_n.clear();
    s.tgt_n.resize(m, 0);
    s.src_blocked.clear();
    s.src_blocked.resize(mat.l, false);
    s.tgt_blocked.clear();
    s.tgt_blocked.resize(m, false);
    out.clear();
    for &(_, b) in &s.items {
        let (r, c) = (b.i0 as usize..b.i1 as usize, b.j0 as usize..b.j1 as usize);
        if b.i1 - b.i0 == 1 && b.j1 - b.j0 == 1 && blocks.iter().all(|x| x.0 != b) {
            let (i, j) = (b.i0 as usize, b.j0 as usize);
            if s.src_blocked[i]
                || s.tgt_blocked[j]
                || s.src_n[i] >= src_cap[i]
                || s.tgt_n[j] >= tgt_cap[j]
            {
                continue;
            }
            s.src_n[i] += 1;
            s.tgt_n[j] += 1;
            out.push((b.i0, b.j0));
        } else {
            let free = r.clone().all(|i| s.src_n[i] == 0 && !s.src_blocked[i])
                && c.clone().all(|j| s.tgt_n[j] == 0 && !s.tgt_blocked[j]);
            if !free {
                continue;
            }
            for i in r.clone() {
                s.src_blocked[i] = true;
                for j in c.clone() {
                    out.push((i as u16, j as u16));
                }
            }
            for j in c {
                s.tgt_blocked[j] = true;
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

impl Solver for BlockGreedy<'_> {
    type Scratch = BlockGreedyScratch;

    fn directions(&self) -> Directions {
        Directions::Joint
    }

    fn solve(&self, mat: &ScoreMatrix, s: &mut BlockGreedyScratch, out: &mut Links) {
        self.greedy.solve(mat, &mut s.inner, out)
    }

    fn solve_pair(
        &self,
        mat: &ScoreMatrix,
        src: &[u32],
        tgt: &[u32],
        s: &mut BlockGreedyScratch,
        out: &mut Links,
    ) {
        self.finder.blocks(src, tgt, &mut s.blocks);
        s.blocks.retain(|(b, _)| {
            b.i0 < b.i1 && b.j0 < b.j1 && b.i1 as usize <= mat.l && b.j1 as usize <= mat.m
        });
        if s.blocks.is_empty() {
            return self.greedy.solve_pair(mat, src, tgt, &mut s.inner, out);
        }
        out.clear();
        let c = &self.greedy.cfg;
        let inner = &mut s.inner;
        generate(mat, c.candidates, &mut inner.cand, &mut inner.cands);
        self.greedy.fill_caps(
            mat.l,
            mat.m,
            Some(tgt),
            &mut inner.src_cap,
            &mut inner.tgt_cap,
        );
        let (cands, sc, tc) = (
            std::mem::take(&mut inner.cands),
            std::mem::take(&mut inner.src_cap),
            std::mem::take(&mut inner.tgt_cap),
        );
        let blocks = std::mem::take(&mut s.blocks);
        modular_with_blocks(
            mat,
            &cands,
            &blocks,
            &sc,
            &tc,
            c.min_gain as f64,
            s,
            &mut out.joint,
        );
        s.blocks = blocks;
        s.inner.cands = cands;
        s.inner.src_cap = sc;
        s.inner.tgt_cap = tc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::exact::exact;
    use crate::solve::topk::TopKMode;
    use crate::solve::{MaxTheta, ThresholdAll};
    use proptest::prelude::*;

    /// Modular, but through the general (rescanning) loop.
    struct SlowModular;
    impl Objective for SlowModular {
        type State = ();
        fn reset(&self, _: usize, _: usize, _: &mut ()) {}
        fn gain(&self, _: &(), _: usize, _: usize, w: f32) -> f64 {
            w as f64
        }
        fn add(&self, _: &mut (), _: usize, _: usize, _: f32) {}
    }

    #[allow(clippy::too_many_arguments)]
    fn run<O: Objective>(
        obj: &O,
        l: usize,
        m: usize,
        v: &[f32],
        cands: &[Link],
        sc: &[u16],
        tc: &[u16],
        tau: f64,
        max_links: usize,
    ) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Vec::new();
        greedy(
            obj,
            &mat,
            cands,
            sc,
            tc,
            tau,
            max_links,
            &mut GreedyScratch::default(),
            &mut out,
        );
        out
    }

    fn all_cells(l: usize, m: usize) -> Vec<Link> {
        (0..l * m)
            .map(|p| ((p / m) as u16, (p % m) as u16))
            .collect()
    }

    fn solve(cfg: GreedyConfig, l: usize, m: usize, v: &[f32]) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Links::default();
        Greedy::new(cfg).solve(&mat, &mut Default::default(), &mut out);
        assert!(out.fwd.is_empty() && out.inv.is_empty());
        out.joint
    }

    /// Competitive linking written out directly (Melamed 2000): repeatedly link the largest
    /// remaining cell whose row and column are both free, ties to the smallest (i, j), while it
    /// is > θ.
    fn competitive(l: usize, m: usize, v: &[f32], theta: f32) -> Vec<Link> {
        let (mut rf, mut cf) = (vec![true; l], vec![true; m]);
        let mut out = vec![];
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..l {
                for j in 0..m {
                    if rf[i] && cf[j] && best.is_none_or(|(bi, bj)| v[i * m + j] > v[bi * m + bj]) {
                        best = Some((i, j));
                    }
                }
            }
            match best {
                Some((i, j)) if v[i * m + j] > theta => {
                    rf[i] = false;
                    cf[j] = false;
                    out.push((i as u16, j as u16));
                }
                _ => break,
            }
        }
        out.sort();
        out
    }

    #[test]
    fn hand_example() {
        // 3 × 3:
        //   0.9 0.8 0.0
        //   0.85 0.1 0.0
        //   0.0 0.0 0.3
        let v = [0.9, 0.8, 0.0, 0.85, 0.1, 0.0, 0.0, 0.0, 0.3];
        let base = GreedyConfig::with_min_gain(0.0);
        // Caps 1/1: (0,0) first, then (2,2), then (1,1) with 0.1.
        let c11 = GreedyConfig { src_cap: 1, ..base };
        assert_eq!(solve(c11, 3, 3, &v), [(0, 0), (1, 1), (2, 2)]);
        // τ = 0.2 drops (1,1).
        let c = GreedyConfig {
            min_gain: 0.2,
            ..c11
        };
        assert_eq!(solve(c, 3, 3, &v), [(0, 0), (2, 2)]);
        // Target cap 1 only: column argmaxes.
        assert_eq!(solve(base, 3, 3, &v), [(0, 0), (0, 1), (2, 2)]);
        // Budget β = 0.3: ⌈0.3·6/2⌉ = 1 link.
        let c = GreedyConfig {
            budget: Some(0.3),
            ..base
        };
        assert_eq!(solve(c, 3, 3, &v), [(0, 0)]);
        // No caps, τ = 0.5: every cell above 0.5.
        let c = GreedyConfig {
            tgt_cap: NO_CAP,
            min_gain: 0.5,
            ..base
        };
        assert_eq!(solve(c, 3, 3, &v), [(0, 0), (0, 1), (1, 0)]);
        // Penalty 0.5 gives the same.
        let c = GreedyConfig {
            tgt_cap: NO_CAP,
            penalty: 0.5,
            ..base
        };
        assert_eq!(solve(c, 3, 3, &v), [(0, 0), (0, 1), (1, 0)]);
        // Reciprocal candidates: (0,0) and (2,2) only.
        let c = GreedyConfig {
            candidates: CandidateStrategy::ReciprocalBest,
            ..base
        };
        assert_eq!(solve(c, 3, 3, &v), [(0, 0), (2, 2)]);
        // Empty sides.
        assert!(solve(base, 0, 3, &[]).is_empty());
        assert!(solve(base, 3, 0, &[]).is_empty());
    }

    #[test]
    fn budget_links_rounds_up() {
        assert_eq!(budget_links(1.0, 2, 3), 3);
        assert_eq!(budget_links(1.0, 2, 2), 2);
        assert_eq!(budget_links(0.5, 10, 10), 5);
        assert_eq!(budget_links(f64::INFINITY, 1, 1), usize::MAX);
    }

    #[test]
    fn config_helpers() {
        assert_eq!(cap_from_count(0), Ok(NO_CAP));
        assert_eq!(cap_from_count(3), Ok(3));
        assert!(cap_from_count(70_000).is_err());
        assert_eq!(check_budget_penalty(0.0, 0.0), Ok((None, 0.0)));
        assert_eq!(check_budget_penalty(1.5, 0.1), Ok((Some(1.5), 0.1)));
        assert!(check_budget_penalty(-1.0, 0.0).is_err());
        assert!(check_budget_penalty(0.0, f64::NAN).is_err());
        let d = GreedyConfig::with_min_gain(0.2);
        assert!(d.describe().is_empty());
        let c = GreedyConfig {
            candidates: CandidateStrategy::TopK(TopKMode::Union, 3),
            src_cap: 1,
            tgt_cap: NO_CAP,
            budget: Some(1.0),
            penalty: 0.05,
            ..d
        };
        assert_eq!(
            c.describe(),
            [
                "candidates=union:3",
                "src_fertility=1",
                "tgt_fertility=0",
                "budget=1",
                "penalty=0.05"
            ]
        );
    }

    fn arb_matrix(max: usize) -> impl Strategy<Value = (usize, usize, Vec<f32>)> {
        (1..max, 1..max).prop_flat_map(|(l, m)| {
            // Few distinct values, so ties are common.
            let cell = prop_oneof![
                2 => Just(0.0f32),
                2 => prop::sample::select(vec![0.1f32, 0.25, 0.5]),
                4 => 0.0f32..1.0,
            ];
            (Just(l), Just(m), prop::collection::vec(cell, l * m))
        })
    }

    fn arb_strategy() -> impl Strategy<Value = CandidateStrategy> {
        prop_oneof![
            Just(CandidateStrategy::All),
            (0.0f32..0.6).prop_map(CandidateStrategy::Threshold),
            (1usize..4).prop_map(|k| CandidateStrategy::TopK(TopKMode::Row, k)),
            (1usize..4).prop_map(|k| CandidateStrategy::TopK(TopKMode::Col, k)),
            (1usize..4).prop_map(|k| CandidateStrategy::TopK(TopKMode::Union, k)),
            Just(CandidateStrategy::ReciprocalBest),
        ]
    }

    proptest! {
        #[test]
        fn caps_and_budget_are_never_exceeded(
            (l, m, v) in arb_matrix(14),
            caps in prop::collection::vec(0u16..4, 28),
            uniform in any::<bool>(),
            tau in prop_oneof![Just(0.0f64), 0.0f64..0.5],
            budget in prop::option::of(1usize..20),
        ) {
            let (sc, tc): (Vec<u16>, Vec<u16>) = if uniform {
                (vec![caps[0].max(1); l], vec![caps[1].max(1); m])
            } else {
                (caps[..l].to_vec(), caps[14..14 + m].to_vec())
            };
            let cands = all_cells(l, m);
            let max_links = budget.unwrap_or(usize::MAX);
            let out = run(&Modular, l, m, &v, &cands, &sc, &tc, tau, max_links);
            prop_assert!(out.windows(2).all(|w| w[0] < w[1]));
            prop_assert!(out.len() <= max_links);
            for (i, &cap) in sc.iter().enumerate() {
                prop_assert!(out.iter().filter(|x| x.0 as usize == i).count() <= cap as usize);
            }
            for (j, &cap) in tc.iter().enumerate() {
                prop_assert!(out.iter().filter(|x| x.1 as usize == j).count() <= cap as usize);
            }
            for &(i, j) in &out {
                prop_assert!(v[i as usize * m + j as usize] as f64 > tau);
            }
            // The fast path and the general loop agree, link for link.
            prop_assert_eq!(&out, &run(&SlowModular, l, m, &v, &cands, &sc, &tc, tau, max_links));
            // Maximal: without a budget, no positive feasible candidate is left out.
            if budget.is_none() {
                for &(i, j) in &cands {
                    let (iu, ju) = (i as usize, j as usize);
                    let free = out.iter().filter(|x| x.0 == i).count() < sc[iu] as usize
                        && out.iter().filter(|x| x.1 == j).count() < tc[ju] as usize;
                    prop_assert!(out.contains(&(i, j)) || !free || v[iu * m + ju] as f64 <= tau);
                }
            }
        }

        #[test]
        fn solver_respects_caps_for_every_candidate_strategy(
            (l, m, v) in arb_matrix(14),
            st in arb_strategy(),
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            theta in 0.0f32..0.4,
        ) {
            let cfg = GreedyConfig { candidates: st, src_cap, tgt_cap, ..GreedyConfig::with_min_gain(theta) };
            let out = solve(cfg, l, m, &v);
            let mut buf = v.clone();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let mut cands = Vec::new();
            generate(&mat, st, &mut CandidateScratch::default(), &mut cands);
            prop_assert!(out.iter().all(|x| cands.contains(x)), "links are candidates");
            for i in 0..l as u16 {
                prop_assert!(out.iter().filter(|x| x.0 == i).count() <= src_cap as usize);
            }
            for j in 0..m as u16 {
                prop_assert!(out.iter().filter(|x| x.1 == j).count() <= tgt_cap as usize);
            }
        }

        #[test]
        fn caps_1_1_is_competitive_linking((l, m, v) in arb_matrix(14), theta in prop_oneof![Just(0.0f32), 0.0f32..0.5]) {
            let cfg = GreedyConfig { src_cap: 1, tgt_cap: 1, ..GreedyConfig::with_min_gain(theta) };
            prop_assert_eq!(solve(cfg, l, m, &v), competitive(l, m, &v, theta));
        }

        #[test]
        fn target_cap_1_is_column_argmax((l, m, v) in arb_matrix(14), theta in prop_oneof![Just(0.0f32), 0.0f32..0.5]) {
            let mut buf = v.clone();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let mut mt = Links::default();
            MaxTheta::first(theta).solve(&mat, &mut Default::default(), &mut mt);
            let cfg = GreedyConfig::with_min_gain(theta); // target cap 1, no source cap
            prop_assert_eq!(&solve(cfg, l, m, &v), &mt.fwd);
            // And source cap 1 alone is the row argmax (Max-θ's inv).
            let cfg = GreedyConfig { src_cap: 1, tgt_cap: NO_CAP, ..cfg };
            prop_assert_eq!(&solve(cfg, l, m, &v), &mt.inv);
        }

        #[test]
        fn no_caps_is_threshold_all((l, m, v) in arb_matrix(14), theta in 0.0f32..0.6) {
            let mut buf = v.clone();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let mut ta = Links::default();
            ThresholdAll { theta }.solve(&mat, &mut (), &mut ta);
            let cfg = GreedyConfig { tgt_cap: NO_CAP, ..GreedyConfig::with_min_gain(theta) };
            prop_assert_eq!(solve(cfg, l, m, &v), ta.joint);
        }

        #[test]
        fn penalty_equals_min_gain(
            (l, m, v) in arb_matrix(14),
            pi in prop_oneof![prop::sample::select(vec![0.1f32, 0.25, 0.5]), 0.0f32..0.6],
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            budget in prop::option::of(0.2f32..2.0),
            st in arb_strategy(),
        ) {
            let base = GreedyConfig { candidates: st, src_cap, tgt_cap, budget, ..GreedyConfig::with_min_gain(0.0) };
            let with_tau = solve(GreedyConfig { min_gain: pi, ..base }, l, m, &v);
            let with_pi = solve(GreedyConfig { penalty: pi, ..base }, l, m, &v);
            prop_assert_eq!(with_tau, with_pi);
        }

        /// One partition matroid (caps on one side; with or without a budget, which truncates
        /// the matroid; with or without a penalty, which only changes weights): greedy on a
        /// modular objective is optimal, so it equals the exact optimum whenever that is
        /// unique. Caps on both sides (two matroids): greedy is within 1/2 of the optimum.
        #[test]
        fn greedy_equals_exact_when_the_optimum_is_unique(
            (l, m, v) in arb_matrix(5),
            side in 0u8..4,
            cap in 1u16..3,
            budget in prop::option::of(1usize..6),
            pi in prop_oneof![Just(0.0f64), 0.0f64..0.4],
        ) {
            let cands: Vec<Link> = all_cells(l, m).into_iter().take(20).collect();
            let (sc, tc) = match side {
                0 => (vec![NO_CAP; l], vec![cap; m]),
                1 => (vec![cap; l], vec![NO_CAP; m]),
                2 => (vec![NO_CAP; l], vec![NO_CAP; m]),
                _ => (vec![cap; l], vec![cap; m]),
            };
            let max_links = budget.unwrap_or(usize::MAX);
            let obj = Penalized { inner: Modular, penalty: pi };
            let g = run(&obj, l, m, &v, &cands, &sc, &tc, 0.0, max_links);
            let w = |i: usize, j: usize| v[i * m + j];
            let f = |a: &[Link]| obj.value(l, m, a, w);
            let ex = exact(&cands, &sc, &tc, max_links, 1e-9, f);
            let gv = f(&g);
            prop_assert!(gv <= ex.value + 1e-9);
            if side < 3 {
                if ex.n_optimal == 1 {
                    prop_assert_eq!(&g, &ex.links);
                } else {
                    prop_assert!((gv - ex.value).abs() <= 1e-6, "greedy {} vs optimum {}", gv, ex.value);
                }
            } else {
                prop_assert!(gv >= 0.5 * ex.value - 1e-9, "greedy {} vs optimum {}", gv, ex.value);
            }
        }
    }

    // ---- : concave objectives, lazy greedy, weights, word-dependent caps ----------

    #[allow(clippy::too_many_arguments)]
    fn run_lazy<O: Objective>(
        obj: &O,
        l: usize,
        m: usize,
        v: &[f32],
        cands: &[Link],
        sc: &[u16],
        tc: &[u16],
        tau: f64,
        max_links: usize,
    ) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Vec::new();
        lazy_greedy(
            obj,
            &mat,
            cands,
            sc,
            tc,
            tau,
            max_links,
            &mut GreedyScratch::default(),
            &mut out,
        );
        out
    }

    /// `F(A)` of the concave objectives computed directly from the definition (`lambda = None`
    /// is one-sided).
    fn concave_value(
        l: usize,
        m: usize,
        v: &[f32],
        a: &[Link],
        alpha: f64,
        lambda: Option<f64>,
    ) -> f64 {
        let (mut r, mut c) = (vec![0f64; l], vec![0f64; m]);
        for &(i, j) in a {
            let w = (v[i as usize * m + j as usize] as f64).max(0.0);
            r[i as usize] += w;
            c[j as usize] += w;
        }
        let s = |x: &[f64]| x.iter().map(|&y| y.powf(alpha)).sum::<f64>();
        match lambda {
            None => s(&r),
            Some(lam) => lam * s(&r) + (1.0 - lam) * s(&c),
        }
    }

    /// An objective chosen at random, as a closure-free enum for proptest.
    #[derive(Clone, Copy, Debug)]
    enum Obj {
        One(f64),
        Sym(f64, f64),
    }

    fn arb_obj() -> impl Strategy<Value = Obj> {
        let alpha = prop_oneof![prop::sample::select(vec![0.25f64, 0.5, 0.75]), 0.05f64..1.0];
        let lam = prop_oneof![
            prop::sample::select(vec![0.0f64, 0.25, 0.5, 0.75, 1.0]),
            0.0f64..=1.0
        ];
        prop_oneof![
            alpha.clone().prop_map(Obj::One),
            (alpha, lam).prop_map(|(a, l)| Obj::Sym(a, l)),
        ]
    }

    #[test]
    fn concave_hand_example() {
        // 2 × 2, target cap 1:
        //   0.9 0.4
        //   0.5 0.3
        // Modular: each column's best row, (0,0) and (0,1). One-sided α = 0.5: after (0,0)
        // (gain √0.9 = 0.949), (0,1) gains √1.3 − √0.9 = 0.191 but (1,1) gains √0.3 = 0.548.
        let v = [0.9, 0.4, 0.5, 0.3];
        let base = GreedyConfig::with_min_gain(0.0);
        assert_eq!(solve(base, 2, 2, &v), [(0, 0), (0, 1)]);
        let one = GreedyConfig { alpha: 0.5, ..base };
        assert_eq!(solve(one, 2, 2, &v), [(0, 0), (1, 1)]);
        assert_eq!(
            solve(GreedyConfig { lazy: false, ..one }, 2, 2, &v),
            [(0, 0), (1, 1)]
        );
        // τ = 0.6 stops after (0,0).
        assert_eq!(
            solve(
                GreedyConfig {
                    min_gain: 0.6,
                    ..one
                },
                2,
                2,
                &v
            ),
            [(0, 0)]
        );
        // Symmetric with λ = 0 is concave over target columns only: with a target cap of 1 a
        // column holds one link, so it is modular again.
        let sym0 = GreedyConfig {
            lambda: Some(0.0),
            ..one
        };
        assert_eq!(solve(sym0, 2, 2, &v), [(0, 0), (0, 1)]);
        // Negative weights count as 0 in a concave objective: never linked at τ = 0.
        let v = [-0.5, 0.2, 0.3, -0.1];
        assert_eq!(
            solve(
                GreedyConfig {
                    tgt_cap: NO_CAP,
                    ..one
                },
                2,
                2,
                &v
            ),
            [(0, 1), (1, 0)]
        );
    }

    #[test]
    fn row_weights() {
        // Raw rows (1, 3) and (−1, 0): R = (0.25, 0.75) and (0, 0).
        let mut v = vec![1.0f32, 3.0, -1.0, 0.0];
        row_normalize(2, 2, &mut v);
        assert_eq!(v, [0.25, 0.75, 0.0, 0.0]);
        let mut e: Vec<f32> = vec![];
        row_normalize(0, 3, &mut e);
        row_normalize(3, 0, &mut e);
        // Through the solver: with τ = 0.5 only R ≥ 0.75 survives; on the matrix both cells of
        // row 0 do.
        let v = [1.0, 3.0, -1.0, 0.0];
        let c = GreedyConfig {
            tgt_cap: NO_CAP,
            ..GreedyConfig::with_min_gain(0.5)
        };
        assert_eq!(solve(c, 2, 2, &v), [(0, 0), (0, 1)]);
        assert_eq!(
            solve(
                GreedyConfig {
                    weights: Weights::Row,
                    ..c
                },
                2,
                2,
                &v
            ),
            [(0, 1)]
        );
        assert_eq!("row".parse::<Weights>(), Ok(Weights::Row));
        assert_eq!("matrix".parse::<Weights>(), Ok(Weights::Matrix));
        assert!("d".parse::<Weights>().is_err());
    }

    #[test]
    fn word_cap_rules() {
        let r: WordCapRule = "at-least".parse().unwrap();
        assert_eq!(
            r,
            WordCapRule {
                reading: CapReading::AtLeast,
                theta_k: 0.8,
                first_theta: 0.2,
            }
        );
        assert_eq!(r.to_string(), "at-least:0.8:0.2");
        assert_eq!(r.to_string().parse::<WordCapRule>(), Ok(r));
        let r: WordCapRule = "printed:0.5:0".parse().unwrap();
        assert_eq!(r.first_theta, 0.0);
        assert!("printed:0.5:-1".parse::<WordCapRule>().is_err());
        assert!("printed:0.5:0.2:1".parse::<WordCapRule>().is_err());
        let r: WordCapRule = "printed:0.5".parse().unwrap();
        assert_eq!(
            r,
            WordCapRule {
                reading: CapReading::Printed,
                theta_k: 0.5,
                first_theta: 0.2,
            }
        );
        assert!("printed:1.5".parse::<WordCapRule>().is_err());
        assert!("most".parse::<WordCapRule>().is_err());
        assert!("at-least:x".parse::<WordCapRule>().is_err());

        // Type 0: fertility 1 in 7 of 10 occurrences, 2 in 2, 3 in 1 → p_1 = 0.7, p_2 = 0.9,
        // p_3 = 1. Type 2: always 1. Type 3: 0 links twice, 6 links (bucket "> 5") 3 times →
        // p_0..p_5 = 0.4. Type 1 never occurs.
        let mut fc = FertilityCounts::default();
        for f in [1, 1, 1, 1, 1, 1, 1, 2, 2, 3] {
            let links: Vec<Link> = (0..f).map(|i| (i, 0)).collect();
            fc.add_pair(&[0, 2], &[links, vec![(0, 1)]].concat());
        }
        for f in [0u16, 0, 6, 6, 6] {
            let links: Vec<Link> = (0..f).map(|i| (i, 0)).collect();
            fc.add_pair(&[3], &links);
        }
        let at = |t: f32| WordCapRule {
            reading: CapReading::AtLeast,
            theta_k: t,
            first_theta: 0.2,
        };
        let pr = |t: f32| WordCapRule {
            reading: CapReading::Printed,
            theta_k: t,
            first_theta: 0.2,
        };
        // At least 0.8: type 0 → 2, type 2 → 1, type 3 → none, so 5.
        assert_eq!(fc.caps(at(0.8)), [2, 0, 1, 5]);
        assert_eq!(fc.caps(at(0.7)), [1, 0, 1, 5]);
        // Printed, at most 0.8: type 0 → p_1 = 0.7 only, so 1; type 2 → p_1 = 1 > 0.8, none,
        // so 1; type 3 → every p_b = 0.4, so 5.
        assert_eq!(fc.caps(pr(0.8)), [1, 0, 1, 5]);
        assert_eq!(fc.caps(pr(0.95)), [2, 0, 1, 5]);
    }

    #[test]
    fn word_dependent_caps_through_solve_pair() {
        // 3 × 2: target 0 is type 7 (cap 2), target 1 is type 9 (no estimate: the global 1).
        let v = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
        let cfg = GreedyConfig::with_min_gain(0.0);
        let mut tab = vec![0u16; 10];
        tab[7] = 2;
        let g = Greedy::with_tgt_caps(cfg, tab.into());
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(3, 2, &mut buf);
        let mut out = Links::default();
        g.solve_pair(&mat, &[1, 2, 3], &[7, 9], &mut Default::default(), &mut out);
        assert_eq!(out.joint, [(0, 0), (0, 1), (1, 0)]);
        // `solve` has no ids: the global cap.
        g.solve(&mat, &mut Default::default(), &mut out);
        assert_eq!(out.joint, [(0, 0), (0, 1)]);
        // Ids beyond the table: the global cap.
        g.solve_pair(
            &mat,
            &[1, 2, 3],
            &[70, 90],
            &mut Default::default(),
            &mut out,
        );
        assert_eq!(out.joint, [(0, 0), (0, 1)]);
    }

    #[test]
    fn new_config_helpers() {
        assert_eq!(check_alpha_lambda(1.0, None), Ok((1.0, None)));
        assert_eq!(check_alpha_lambda(0.5, Some(0.25)), Ok((0.5, Some(0.25))));
        assert!(check_alpha_lambda(0.0, None).is_err());
        assert!(check_alpha_lambda(1.5, None).is_err());
        assert!(check_alpha_lambda(f64::NAN, None).is_err());
        assert!(check_alpha_lambda(0.5, Some(-0.1)).is_err());
        assert!(check_alpha_lambda(0.5, Some(f64::NAN)).is_err());
        let c = GreedyConfig {
            alpha: 0.5,
            lambda: Some(0.25),
            lazy: false,
            weights: Weights::Row,
            word_caps: Some("printed".parse().unwrap()),
            ..GreedyConfig::with_min_gain(0.0)
        };
        assert_eq!(
            c.describe(),
            [
                "alpha=0.5",
                "lam=0.25",
                "lazy=false",
                "weights=row",
                "word_caps=printed:0.8:0.2"
            ]
        );
    }

    /// Greedy against the exact optimum on random graphs with |E| ≤ 20, τ = 0, no budget: the
    /// concave objectives are monotone submodular, so greedy is within 1/2 of the optimum over
    /// one partition matroid (caps on one side) and within 1/3 over two (Fisher et al. 1978).
    /// Prints the worst and mean ratio per objective family and constraint.
    #[test]
    fn greedy_vs_exact_ratio() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut unif = move || (rnd() >> 11) as f64 / (1u64 << 53) as f64;
        // (family, two sides) → (worst, sum, count)
        let mut stats = std::collections::BTreeMap::<(&str, bool), (f64, f64, usize)>::new();
        for case in 0..480 {
            let l = 2 + (unif() * 4.0) as usize; // 2..=5
            let m = 2 + (unif() * 4.0) as usize;
            let v: Vec<f32> = (0..l * m)
                .map(|_| if unif() < 0.15 { 0.0 } else { unif() as f32 })
                .collect();
            let n_e = (6 + (unif() * 15.0) as usize).min(l * m).min(MAX_EXACT_E);
            // A random subset of n_e cells, sorted.
            let mut cells = all_cells(l, m);
            let nc = cells.len();
            for k in 0..nc {
                let r = k + (unif() * (nc - k) as f64) as usize;
                cells.swap(k, r.min(nc - 1));
            }
            let mut cands: Vec<Link> = cells[..n_e].to_vec();
            cands.sort();
            let two = case % 2 == 1;
            let cap = 1 + (unif() * 2.0) as u16;
            let (sc, tc) = if two {
                (vec![cap; l], vec![1 + (unif() * 2.0) as u16; m])
            } else {
                (vec![NO_CAP; l], vec![cap; m])
            };
            let alpha = [0.25, 0.5, 0.75][(case / 2) % 3];
            let fam = match (case / 6) % 2 {
                0 => ("one-sided", None),
                _ => ("symmetric", Some([0.25, 0.5, 0.75][(case / 12) % 3])),
            };
            let f = |a: &[Link]| concave_value(l, m, &v, a, alpha, fam.1);
            let g = match fam.1 {
                None => run_lazy(
                    &OneSided { alpha },
                    l,
                    m,
                    &v,
                    &cands,
                    &sc,
                    &tc,
                    0.0,
                    usize::MAX,
                ),
                Some(lambda) => run_lazy(
                    &Symmetric { alpha, lambda },
                    l,
                    m,
                    &v,
                    &cands,
                    &sc,
                    &tc,
                    0.0,
                    usize::MAX,
                ),
            };
            let ex = exact(&cands, &sc, &tc, usize::MAX, 1e-12, f);
            if ex.value <= 0.0 {
                continue;
            }
            let ratio = f(&g) / ex.value;
            assert!(ratio <= 1.0 + 1e-9);
            let e = stats.entry((fam.0, two)).or_insert((f64::INFINITY, 0.0, 0));
            e.0 = e.0.min(ratio);
            e.1 += ratio;
            e.2 += 1;
        }
        for ((fam, two), (worst, sum, n)) in &stats {
            let bound = if *two { 1.0 / 3.0 } else { 0.5 };
            println!(
                "greedy/exact {fam:9} {:9}: worst {worst:.4}, mean {:.4} over {n} graphs (bound {bound:.3})",
                if *two { "two caps" } else { "one cap" },
                sum / *n as f64
            );
            assert!(*n > 30);
            assert!(
                *worst >= bound,
                "{fam} two={two}: worst {worst} below {bound}"
            );
            assert!(sum / *n as f64 >= bound);
        }
    }

    const MAX_EXACT_E: usize = crate::solve::exact::MAX_EXACT;

    proptest! {
        #[test]
        fn objectives_have_diminishing_returns(
            (l, m, v) in arb_matrix(6),
            obj in arb_obj(),
            masks in (any::<u64>(), any::<u64>()),
            e in any::<prop::sample::Index>(),
            neg in any::<bool>(),
        ) {
            // Some negative weights (counted as 0) when `neg`.
            let v: Vec<f32> = v.iter().enumerate().map(|(k, &x)| if neg && k % 3 == 0 { -x } else { x }).collect();
            let cells = all_cells(l, m);
            let e = cells[e.index(cells.len())];
            let in_b = |k: usize| masks.0 >> (k % 64) & 1 == 1 && cells[k] != e;
            let in_a = |k: usize| in_b(k) && masks.1 >> (k % 64) & 1 == 1;
            let check = |o: &dyn Fn(&[Link], Link) -> f64| -> Result<(), TestCaseError> {
                let a: Vec<Link> = (0..cells.len()).filter(|&k| in_a(k)).map(|k| cells[k]).collect();
                let b: Vec<Link> = (0..cells.len()).filter(|&k| in_b(k)).map(|k| cells[k]).collect();
                let (ga, gb) = (o(&a, e), o(&b, e));
                prop_assert!(ga >= gb - 1e-12, "gain on A {} < gain on B ⊇ A {}", ga, gb);
                prop_assert!(gb >= -1e-15, "monotone: gain {}", gb);
                Ok(())
            };
            fn gain_after<O: Objective>(o: &O, l: usize, m: usize, v: &[f32], set: &[Link], e: Link) -> f64 {
                let mut st = O::State::default();
                o.reset(l, m, &mut st);
                for &(i, j) in set {
                    o.add(&mut st, i as usize, j as usize, v[i as usize * m + j as usize]);
                }
                let (i, j) = (e.0 as usize, e.1 as usize);
                o.gain(&st, i, j, v[i * m + j])
            }
            match obj {
                Obj::One(alpha) => check(&|s, e| gain_after(&OneSided { alpha }, l, m, &v, s, e))?,
                Obj::Sym(alpha, lambda) => check(&|s, e| gain_after(&Symmetric { alpha, lambda }, l, m, &v, s, e))?,
            }
            // The gains telescope to the definition of F.
            let b: Vec<Link> = (0..cells.len()).filter(|&k| in_b(k)).map(|k| cells[k]).collect();
            let w = |i: usize, j: usize| v[i * m + j];
            let (val, def) = match obj {
                Obj::One(alpha) => (OneSided { alpha }.value(l, m, &b, w), concave_value(l, m, &v, &b, alpha, None)),
                Obj::Sym(alpha, lambda) => (Symmetric { alpha, lambda }.value(l, m, &b, w), concave_value(l, m, &v, &b, alpha, Some(lambda))),
            };
            prop_assert!((val - def).abs() <= 1e-9 * (1.0 + def.abs()), "{} vs {}", val, def);
        }

        #[test]
        fn lazy_equals_full(
            (l, m, v) in arb_matrix(12),
            obj in arb_obj(),
            caps in prop::collection::vec(prop_oneof![Just(NO_CAP), 1u16..4], 24),
            tau in prop_oneof![Just(0.0f64), 0.0f64..0.3],
            pi in prop_oneof![Just(0.0f64), 0.0f64..0.2],
            budget in prop::option::of(1usize..15),
        ) {
            let (sc, tc) = (caps[..l].to_vec(), caps[12..12 + m].to_vec());
            let cands = all_cells(l, m);
            let ml = budget.unwrap_or(usize::MAX);
            let (full, lazy) = match obj {
                Obj::One(alpha) => {
                    let o = Penalized { inner: OneSided { alpha }, penalty: pi };
                    (run(&o, l, m, &v, &cands, &sc, &tc, tau, ml), run_lazy(&o, l, m, &v, &cands, &sc, &tc, tau, ml))
                }
                Obj::Sym(alpha, lambda) => {
                    let o = Penalized { inner: Symmetric { alpha, lambda }, penalty: pi };
                    (run(&o, l, m, &v, &cands, &sc, &tc, tau, ml), run_lazy(&o, l, m, &v, &cands, &sc, &tc, tau, ml))
                }
            };
            prop_assert_eq!(full, lazy);
        }

        #[test]
        fn solver_lazy_equals_full(
            (l, m, v) in arb_matrix(12),
            obj in arb_obj(),
            st in arb_strategy(),
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            theta in prop_oneof![Just(0.0f32), 0.0f32..0.3],
            row in any::<bool>(),
        ) {
            let (alpha, lambda) = match obj {
                Obj::One(a) => (a as f32, None),
                Obj::Sym(a, l) => (a as f32, Some(l as f32)),
            };
            let weights = if row { Weights::Row } else { Weights::Matrix };
            let cfg = GreedyConfig { candidates: st, src_cap, tgt_cap, alpha, lambda, weights, ..GreedyConfig::with_min_gain(theta) };
            let lazy = solve(cfg, l, m, &v);
            prop_assert_eq!(&lazy, &solve(GreedyConfig { lazy: false, ..cfg }, l, m, &v));
            for j in 0..m as u16 {
                prop_assert!(lazy.iter().filter(|x| x.1 == j).count() <= tgt_cap as usize);
            }
        }

        /// α = 1 is modular objective exactly, with either objective family, lazy
        /// or full, and through the generic loop too.
        #[test]
        fn alpha_1_reproduces_modular(
            (l, m, v) in arb_matrix(12),
            st in arb_strategy(),
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            theta in prop_oneof![Just(0.0f32), 0.0f32..0.4],
            lambda in prop::option::of(0.0f32..=1.0),
            lazy in any::<bool>(),
            pi in prop_oneof![Just(0.0f32), 0.0f32..0.2],
        ) {
            let base = GreedyConfig { candidates: st, src_cap, tgt_cap, penalty: pi, ..GreedyConfig::with_min_gain(theta) };
            let c = GreedyConfig { alpha: 1.0, lambda, lazy, ..base };
            prop_assert_eq!(solve(c, l, m, &v), solve(base, l, m, &v));
            let cands = all_cells(l, m);
            let (sc, tc) = (vec![src_cap; l], vec![tgt_cap; m]);
            let modular = run(&Modular, l, m, &v, &cands, &sc, &tc, theta as f64, usize::MAX);
            prop_assert_eq!(&run(&OneSided { alpha: 1.0 }, l, m, &v, &cands, &sc, &tc, theta as f64, usize::MAX), &modular);
            prop_assert_eq!(&run_lazy(&Symmetric { alpha: 1.0, lambda: 0.3 }, l, m, &v, &cands, &sc, &tc, theta as f64, usize::MAX), &modular);
        }

        /// The symmetric objective with λ = 1 is the one-sided objective.
        #[test]
        fn symmetric_lambda_1_is_one_sided(
            (l, m, v) in arb_matrix(12),
            alpha in 0.05f32..1.0,
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
        ) {
            let c = GreedyConfig { alpha, src_cap, tgt_cap, ..GreedyConfig::with_min_gain(0.0) };
            prop_assert_eq!(solve(GreedyConfig { lambda: Some(1.0), ..c }, l, m, &v), solve(c, l, m, &v));
        }

        /// Swapping source and target (matrix, caps, candidates) with λ = 0.5 transposes the
        /// result. Weights are distinct, so that the (i, j) tie-break, which is not symmetric,
        /// never decides.
        #[test]
        fn symmetric_half_transposes(
            (l, m) in (1usize..9, 1usize..9),
            seed in any::<u64>(),
            alpha in prop_oneof![prop::sample::select(vec![0.25f64, 0.5, 0.75]), 0.05f64..1.0],
            src_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tgt_cap in prop_oneof![Just(NO_CAP), 1u16..3],
            tau in prop_oneof![Just(0.0f64), 0.0f64..0.2],
            budget in prop::option::of(1usize..10),
        ) {
            // Distinct weights: a random permutation of k/(lm) for k = 1..=lm, as f32.
            let n = l * m;
            let mut perm: Vec<usize> = (1..=n).collect();
            let mut s = seed | 1;
            for k in (1..n).rev() {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                perm.swap(k, (s % (k as u64 + 1)) as usize);
            }
            let v: Vec<f32> = perm.iter().map(|&p| p as f32 / n as f32).collect();
            let vt: Vec<f32> = (0..n).map(|q| v[(q % l) * m + q / l]).collect(); // m × l
            let obj = Symmetric { alpha, lambda: 0.5 };
            let ml = budget.unwrap_or(usize::MAX);
            let a = run_lazy(&obj, l, m, &v, &all_cells(l, m), &vec![src_cap; l], &vec![tgt_cap; m], tau, ml);
            let b = run_lazy(&obj, m, l, &vt, &all_cells(m, l), &vec![tgt_cap; m], &vec![src_cap; l], tau, ml);
            let mut bt: Vec<Link> = b.iter().map(|&(i, j)| (j, i)).collect();
            bt.sort();
            prop_assert_eq!(a, bt);
        }
    }

    #[test]
    fn adaptive_caps_follow_the_length_ratio() {
        let g = GreedyConfig {
            adaptive_caps: true,
            ..GreedyConfig::with_min_gain(0.0)
        };
        assert_eq!(g.caps_for(2, 5), (3, 1));
        assert_eq!(g.caps_for(5, 2), (1, 3));
        assert_eq!(g.caps_for(4, 4), (1, 1));
        assert_eq!(g.caps_for(3, 4), (2, 1));
        let plain = GreedyConfig::with_min_gain(0.0);
        assert_eq!(plain.caps_for(2, 5), (plain.src_cap, plain.tgt_cap));
        assert!(g.describe().contains(&"adaptive_caps".to_string()));
        // On a 2 x 5 matrix where every cell is positive, the solver links each target word
        // once and each source word at most 3 times.
        let v: Vec<f32> = (0..10).map(|k| 1.0 + k as f32 / 10.0).collect();
        let links = solve(g, 2, 5, &v);
        assert_eq!(links.len(), 5);
        for i in 0..2 {
            assert!(links.iter().filter(|l| l.0 as usize == i).count() <= 3);
        }
        // without adaptive caps (source uncapped, target cap 1) the same five links
        assert_eq!(solve(plain, 2, 5, &v).len(), 5);
        // caps 1/1 link only two
        let one = GreedyConfig {
            src_cap: 1,
            ..plain
        };
        assert_eq!(solve(one, 2, 5, &v).len(), 2);
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;
    use proptest::prelude::*;

    struct Fixed(Vec<(Block, f32)>);
    impl BlockFinder for Fixed {
        fn blocks(&self, _: &[u32], _: &[u32], out: &mut Vec<(Block, f32)>) {
            out.clear();
            out.extend_from_slice(&self.0);
        }
    }

    fn run(
        cfg: GreedyConfig,
        blocks: Vec<(Block, f32)>,
        l: usize,
        m: usize,
        v: &[f32],
    ) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let f = Fixed(blocks);
        let s = BlockGreedy::new(Greedy::new(cfg), &f).unwrap();
        let mut out = Links::default();
        let (src, tgt) = (vec![2u32; l], vec![2u32; m]);
        s.solve_pair(&mat, &src, &tgt, &mut Default::default(), &mut out);
        out.joint
    }

    fn plain(cfg: GreedyConfig, l: usize, m: usize, v: &[f32]) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Links::default();
        Greedy::new(cfg).solve(&mat, &mut Default::default(), &mut out);
        out.joint
    }

    fn b(i0: u16, i1: u16, j0: u16, j1: u16) -> Block {
        Block { i0, i1, j0, j1 }
    }

    #[test]
    fn a_block_is_taken_whole_and_saturates_its_words() {
        let cfg = GreedyConfig {
            src_cap: 1,
            ..GreedyConfig::with_min_gain(0.2)
        };
        let v = [0.5, 0.4, 0.45, 0.3];
        // without the block: competitive linking takes (0,0) and (1,1)
        assert_eq!(plain(cfg, 2, 2, &v), [(0, 0), (1, 1)]);
        // the 1×2 block (row 0) has gain 0.9 and is taken first; column 1 and row 0 are then
        // closed, and so is column 0
        assert_eq!(
            run(cfg, vec![(b(0, 1, 0, 2), 1.0)], 2, 2, &v),
            [(0, 0), (0, 1)]
        );
        // a block below θ in total is not taken
        let low = [0.1, 0.05, 0.45, 0.3];
        assert_eq!(run(cfg, vec![(b(0, 1, 0, 2), 1.0)], 2, 2, &low), [(1, 0)]);
        // a block whose word is already linked by a better single is not taken
        // (block rows 0..2 × column 0 sums to 0.5; the single (1, 1) = 0.9 links row 1 first)
        let v2 = [0.3, 0.1, 0.2, 0.9];
        assert_eq!(
            run(cfg, vec![(b(0, 2, 0, 1), 1.0)], 2, 2, &v2),
            [(0, 0), (1, 1)]
        );
        // and with the block summing to more than any single, it wins
        let v3 = [0.3, 0.1, 0.0, 0.9];
        assert_eq!(
            run(cfg, vec![(b(0, 2, 1, 2), 1.0)], 2, 2, &v3),
            [(0, 1), (1, 1)]
        );
    }

    #[test]
    fn blocks_need_the_modular_objective() {
        let f = Fixed(vec![]);
        let cfg = GreedyConfig {
            alpha: 0.5,
            ..GreedyConfig::with_min_gain(0.0)
        };
        assert!(BlockGreedy::new(Greedy::new(cfg), &f).is_err());
    }

    proptest! {
        #[test]
        fn without_blocks_it_is_plain_modular_greedy(
            l in 1usize..6, m in 1usize..6,
            v in proptest::collection::vec(-0.2f32..1.0, 36),
            theta in 0.0f32..0.5, caps in 0usize..3,
        ) {
            let v = &v[..l * m];
            let (sc, tc) = [(1, 1), (NO_CAP, 1), (2, 2)][caps];
            let cfg = GreedyConfig { src_cap: sc, tgt_cap: tc, ..GreedyConfig::with_min_gain(theta) };
            let mut buf = v.to_vec();
            let mat = ScoreMatrix::new(l, m, &mut buf);
            let cands: Vec<Link> = (0..l * m).map(|p| ((p / m) as u16, (p % m) as u16)).collect();
            let mut out = Vec::new();
            modular_with_blocks(&mat, &cands, &[], &vec![sc; l], &vec![tc; m], theta as f64,
                &mut Default::default(), &mut out);
            prop_assert_eq!(out, plain(cfg, l, m, v));
        }
    }
}
