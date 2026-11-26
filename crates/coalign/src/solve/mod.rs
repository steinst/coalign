//! Link selection on a score matrix.
//!
//! A [`Solver`] reads a finished matrix (raw or 2D-normalised) and writes links into a
//! caller-owned [`Links`]. Solvers that decompose into two directions (Max-θ) fill `fwd` and
//! `inv`; joint solvers (threshold-all, greedy, and later submodular) fill `joint` only
//! Links are `(source, target)` positions, sorted by `(i, j)`, without duplicates.
//!
//! Candidate sets ([`crate::candidates`]) are part of a solver's configuration,
//! not of the interface: [`Greedy`] generates its candidates from the matrix inside `solve`,
//! Max-θ and threshold-all look at every cell. [`exact`] is the brute-force reference for tests.

pub mod exact;
pub mod greedy;
pub mod maxtheta;
pub mod moore;
pub mod topk;

use crate::matrix::ScoreMatrix;

pub use greedy::{Greedy, GreedyConfig, WordCapRule};
pub use maxtheta::{MaxTheta, ThresholdAll, Ties};
pub use moore::{Moore, MooreConfig, TokenSelect};

/// One link: `(source position, target position)`.
pub type Link = (u16, u16);

/// Which outputs a solver produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Directions {
    /// `fwd` (each target at most one link) and `inv` (each source at most one link); the
    /// solver's own combined result is their union.
    Both,
    /// One joint alignment in `joint`.
    Joint,
}

/// The output of a solver for one sentence pair.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Links {
    pub fwd: Vec<Link>,
    pub inv: Vec<Link>,
    pub joint: Vec<Link>,
}

impl Links {
    /// Empty all three lists (keeping their capacity).
    pub fn clear(&mut self) {
        self.fwd.clear();
        self.inv.clear();
        self.joint.clear();
    }
}

/// A link-selection algorithm.
pub trait Solver: Sync {
    /// Per-thread scratch space, reused across sentences.
    type Scratch: Default + Send;
    /// Which of `fwd`/`inv`/`joint` this solver fills.
    fn directions(&self) -> Directions;
    /// Select links on `m`. `out` is cleared first.
    fn solve(&self, m: &ScoreMatrix, s: &mut Self::Scratch, out: &mut Links);
    /// Select links on `m`, the matrix of a pair with these source and target type ids (one per
    /// row and column). Solvers that depend on word types (greedy with word-dependent caps
    /// `k_j`) override it; the default ignores the ids. Callers pass ids wherever the matrix is
    /// over word types (word level, hybrid evidence, re-solve, word fallback).
    fn solve_pair(
        &self,
        m: &ScoreMatrix,
        _src: &[u32],
        _tgt: &[u32],
        s: &mut Self::Scratch,
        out: &mut Links,
    ) {
        self.solve(m, s, out)
    }
    /// Select links on a unit matrix whose rows and columns are these unit ids. Only solvers
    /// that work on types (Moore's type-level competitive linking) override it; word-type
    /// dependent solvers must not see unit ids, so the default ignores them.
    fn solve_units(
        &self,
        m: &ScoreMatrix,
        _src: &[u32],
        _tgt: &[u32],
        s: &mut Self::Scratch,
        out: &mut Links,
    ) {
        self.solve(m, s, out)
    }
}

/// Sorted union of two sorted, duplicate-free link lists.
pub fn union_sorted(a: &[Link], b: &[Link], out: &mut Vec<Link>) {
    out.clear();
    let (mut x, mut y) = (0, 0);
    while x < a.len() && y < b.len() {
        match a[x].cmp(&b[y]) {
            std::cmp::Ordering::Less => {
                out.push(a[x]);
                x += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[y]);
                y += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[x]);
                x += 1;
                y += 1;
            }
        }
    }
    out.extend_from_slice(&a[x..]);
    out.extend_from_slice(&b[y..]);
}
