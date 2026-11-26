//! Moore's (2005) association pipeline: type-level competitive linking and positional token
//! selection (`docs/M0-FINDINGS.md` §3).
//!
//! **Type-level competitive linking** (Moore's Method 1 on LLR⁺, Methods 2–3 on LP/LPd from
//! [`crate::feedback`]). Within a sentence pair, word types carry counts of unlinked
//! instances. Repeatedly take the type pair with the highest score (`> θ`) whose two types
//! both have unlinked instances, and link `min(unlinked_s, unlinked_t)` instances (Moore links
//! one at a time, but the same pair stays on top until one side runs out). The score of a type
//! pair is the maximum over its token pairs (on word matrices all tokens of a type have the
//! same row and column, so this is the cell value). Ties between type pairs go to the pair
//! whose types occur first (source first). The result is a *type alignment*: type pairs with
//! link counts, one to one at the token level.
//!
//! **Token selection** ([`TokenSelect`]) turns it into token links:
//! - A: a random choice without replacement among the tokens of each type (seeded by the
//!   sentence pair, so deterministic).
//! - B: the least non-monotonic token alignment consistent with the type alignment
//!   ([`least_nonmonotonic`], best-first search).
//! - C: competitive linking stops at a high threshold `θ_hi`; all minimally non-monotonic token
//!   alignments of that type alignment are kept; linking then continues on tokens down to `θ`,
//!   adding a link to an alignment only where it does not increase non-monotonicity (Moore
//!   §6.3, implemented as written there).
//! - Oracle: Moore's footnote 2, for comparison with his "Oracle" column: in competitive
//!   linking order, prefer token pairs that are sure, then possible links in the gold standard.
//!
//! **Non-monotonicity** ([`nonmonotonicity`]): sort links by source then target position and
//! sum the backward jumps of the target sequence; `((1,1)(2,4)(2,5)(3,2))` has 3.
//!
//! **Positional relabelling** ([`relabel`]): the positional idea applied after any solver.
//! Tokens of the same word type are indistinguishable to a position-free scorer, so any
//! permutation of them within a type gives an alignment with the same scores. For one-to-one
//! link sets the least non-monotonic relabelling is found exactly (the same search as B, on
//! the type alignment the links imply); otherwise by pairwise swaps that strictly lower
//! non-monotonicity, until none does.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHasher};

use super::{Directions, Link, Links, Solver};
use crate::matrix::ScoreMatrix;

/// Non-monotonicity of a link set (Moore 2005, §6.2): the sum of backward jumps in the target
/// positions after sorting by `(source, target)`. Never decreases when links are added.
pub fn nonmonotonicity(links: &[Link]) -> u64 {
    let mut v: Vec<Link> = links.to_vec();
    v.sort_unstable();
    nonmono_sorted(&v)
}

/// [`nonmonotonicity`] of links already sorted by `(i, j)`.
pub fn nonmono_sorted(links: &[Link]) -> u64 {
    links
        .windows(2)
        .map(|w| (w[0].1 as u64).saturating_sub(w[1].1 as u64))
        .sum()
}

/// How a type alignment becomes a token alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TokenSelect {
    /// Random tokens (Moore's Method A).
    A,
    /// Least non-monotonic token alignment (Method B).
    B,
    /// Method C: type-level linking down to `hi`, then token-level linking that keeps
    /// non-monotonicity minimal down to θ.
    C { hi: f32 },
    /// The gold-standard oracle (needs [`OracleGold`]; experiments only).
    Oracle,
}

impl fmt::Display for TokenSelect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenSelect::A => f.write_str("a"),
            TokenSelect::B => f.write_str("b"),
            TokenSelect::C { hi } => write!(f, "c:{hi}"),
            TokenSelect::Oracle => f.write_str("oracle"),
        }
    }
}

impl FromStr for TokenSelect {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.to_ascii_lowercase();
        match s.as_str() {
            "a" => Ok(TokenSelect::A),
            "b" => Ok(TokenSelect::B),
            "oracle" => Ok(TokenSelect::Oracle),
            _ => match s.strip_prefix("c:") {
                Some(h) => {
                    let hi: f32 = h
                        .parse()
                        .map_err(|_| format!("token selection c:HI needs a number, got {h:?}"))?;
                    if !(hi.is_finite() && hi >= 0.0) {
                        return Err(format!("c:HI must be finite and >= 0, got {hi}"));
                    }
                    Ok(TokenSelect::C { hi })
                }
                None => Err(format!(
                    "unknown token selection {s:?} (a, b, c:HI or oracle)"
                )),
            },
        }
    }
}

/// Configuration of the Moore solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MooreConfig {
    /// Links need a score `> theta` (with C, the second, lower threshold).
    pub theta: f32,
    pub select: TokenSelect,
    /// Search limit for B and C: partial alignments created per sentence pair before the
    /// exact search falls back (see [`least_nonmonotonic`]; counted in [`search_fallbacks`]).
    pub max_states: usize,
    /// C: at most this many minimally non-monotonic alignments are kept.
    pub max_alternatives: usize,
    /// Seed of token selection A.
    pub seed: u64,
}

/// Default [`MooreConfig::max_states`].
pub const DEFAULT_MAX_STATES: usize = 20_000;
/// Default [`MooreConfig::max_alternatives`].
pub const DEFAULT_MAX_ALTERNATIVES: usize = 64;

impl MooreConfig {
    /// Method B at threshold θ, default limits.
    pub fn new(theta: f32, select: TokenSelect) -> Self {
        MooreConfig {
            theta,
            select,
            max_states: DEFAULT_MAX_STATES,
            max_alternatives: DEFAULT_MAX_ALTERNATIVES,
            seed: 0,
        }
    }
}

static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Number of B/C searches (and relabellings) in this process that hit
/// [`MooreConfig::max_states`] and were completed greedily. A sum, so the same at any thread
/// count.
pub fn search_fallbacks() -> u64 {
    FALLBACKS.load(AtomicOrdering::Relaxed)
}

/// Gold links per sentence pair, keyed by the pair's token ids (for the oracle).
#[derive(Clone, Debug, Default)]
pub struct OracleGold {
    map: FxHashMap<u64, (Vec<Link>, Vec<Link>)>,
}

fn pair_key(src: &[u32], tgt: &[u32]) -> u64 {
    let mut h = FxHasher::default();
    src.hash(&mut h);
    0xffff_ffffu32.hash(&mut h);
    tgt.hash(&mut h);
    h.finish()
}

impl OracleGold {
    /// Add the gold links (0-based, sure and possible-only) of the pair with these token ids.
    pub fn insert(&mut self, src: &[u32], tgt: &[u32], sure: Vec<Link>, possible: Vec<Link>) {
        self.map.insert(pair_key(src, tgt), (sure, possible));
    }

    /// Number of pairs with gold links.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether no pair has gold links.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn get(&self, src: &[u32], tgt: &[u32]) -> Option<&(Vec<Link>, Vec<Link>)> {
        self.map.get(&pair_key(src, tgt))
    }
}

/// The Moore solver: type-level competitive linking plus token selection. A joint solver.
/// Without type ids ([`Solver::solve`]) every position is its own type, which is token-level
/// competitive linking with ties to the first position.
#[derive(Clone, Debug)]
pub struct Moore {
    pub cfg: MooreConfig,
    oracle: Option<Arc<OracleGold>>,
}

impl Moore {
    pub fn new(cfg: MooreConfig) -> Self {
        Moore { cfg, oracle: None }
    }

    /// The oracle variant (token selection must be [`TokenSelect::Oracle`]).
    pub fn with_oracle(cfg: MooreConfig, gold: Arc<OracleGold>) -> Self {
        Moore {
            cfg,
            oracle: Some(gold),
        }
    }
}

/// Word types of one side of a sentence pair: a type index per position (types numbered in
/// order of first occurrence) and the positions of each type.
#[derive(Default, Debug)]
struct Types {
    of: Vec<u16>,
    start: Vec<usize>,
    pos: Vec<u16>,
    map: FxHashMap<u32, u16>,
}

impl Types {
    fn build(&mut self, ids: &[u32]) {
        self.map.clear();
        self.of.clear();
        let mut counts: Vec<usize> = Vec::new();
        for &w in ids {
            let n = self.map.len() as u16;
            let t = *self.map.entry(w).or_insert(n);
            if t as usize == counts.len() {
                counts.push(0);
            }
            counts[t as usize] += 1;
            self.of.push(t);
        }
        self.start.clear();
        self.start.push(0);
        for c in &counts {
            self.start.push(self.start.last().unwrap() + c);
        }
        self.pos.clear();
        self.pos.resize(ids.len(), 0);
        let mut fill: Vec<usize> = self.start[..counts.len()].to_vec();
        for (p, &t) in self.of.iter().enumerate() {
            self.pos[fill[t as usize]] = p as u16;
            fill[t as usize] += 1;
        }
    }

    fn n(&self) -> usize {
        self.start.len() - 1
    }

    fn positions(&self, t: usize) -> &[u16] {
        &self.pos[self.start[t]..self.start[t + 1]]
    }
}

/// One linked type pair: source type, target type, number of token links, score.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TypeLink {
    a: u16,
    b: u16,
    k: u16,
}

/// Scratch for [`Moore`].
#[derive(Default)]
pub struct MooreScratch {
    s: Types,
    t: Types,
    cand: Vec<(f32, u16, u16)>,
    tl: Vec<TypeLink>,
    ids_s: Vec<u32>,
    ids_t: Vec<u32>,
}

/// Type pairs `> theta` sorted by score (descending), then by first occurrence.
fn type_candidates(
    m: &ScoreMatrix,
    s: &Types,
    t: &Types,
    theta: f32,
    out: &mut Vec<(f32, u16, u16)>,
) {
    out.clear();
    for a in 0..s.n() {
        for b in 0..t.n() {
            let mut best = f32::NEG_INFINITY;
            for &i in s.positions(a) {
                let row = m.row(i as usize);
                for &j in t.positions(b) {
                    best = best.max(row[j as usize]);
                }
            }
            if best > theta {
                out.push((best, a as u16, b as u16));
            }
        }
    }
    out.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
}

/// Competitive linking over the sorted type candidates, stopping before the first score
/// `<= stop`. Returns the index of the first unprocessed candidate.
fn type_linking(
    cand: &[(f32, u16, u16)],
    stop: f32,
    rem_s: &mut [u16],
    rem_t: &mut [u16],
    out: &mut Vec<TypeLink>,
) -> usize {
    out.clear();
    for (n, &(score, a, b)) in cand.iter().enumerate() {
        if score <= stop {
            return n;
        }
        let k = rem_s[a as usize].min(rem_t[b as usize]);
        if k > 0 {
            rem_s[a as usize] -= k;
            rem_t[b as usize] -= k;
            out.push(TypeLink { a, b, k });
        }
    }
    cand.len()
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Token selection A: random tokens, without replacement, per type pair.
fn select_random(s: &Types, t: &Types, tl: &[TypeLink], seed: u64, out: &mut Vec<Link>) {
    let mut rng = seed;
    let mut free_s: Vec<Vec<u16>> = (0..s.n()).map(|a| s.positions(a).to_vec()).collect();
    let mut free_t: Vec<Vec<u16>> = (0..t.n()).map(|b| t.positions(b).to_vec()).collect();
    let draw = |v: &mut Vec<u16>, rng: &mut u64| {
        let k = (splitmix(rng) % v.len() as u64) as usize;
        v.swap_remove(k)
    };
    for x in tl {
        for _ in 0..x.k {
            let i = draw(&mut free_s[x.a as usize], &mut rng);
            let j = draw(&mut free_t[x.b as usize], &mut rng);
            out.push((i, j));
        }
    }
}

/// The oracle: in linking order, prefer sure, then possible gold links; ties to the first
/// `(i, j)`.
fn select_oracle(
    s: &Types,
    t: &Types,
    tl: &[TypeLink],
    gold: Option<&(Vec<Link>, Vec<Link>)>,
    out: &mut Vec<Link>,
) {
    let mut used_s = vec![false; s.of.len()];
    let mut used_t = vec![false; t.of.len()];
    let grade = |i: u16, j: u16| -> u8 {
        match gold {
            Some((sure, _)) if sure.binary_search(&(i, j)).is_ok() => 2,
            Some((_, poss)) if poss.binary_search(&(i, j)).is_ok() => 1,
            _ => 0,
        }
    };
    for x in tl {
        for _ in 0..x.k {
            let mut best: Option<(u8, Link)> = None;
            for &i in s.positions(x.a as usize) {
                if used_s[i as usize] {
                    continue;
                }
                for &j in t.positions(x.b as usize) {
                    if used_t[j as usize] {
                        continue;
                    }
                    let g = grade(i, j);
                    if best.is_none_or(|(bg, _)| g > bg) {
                        best = Some((g, (i, j)));
                    }
                }
            }
            let (_, (i, j)) = best.expect("type alignment has unlinked tokens");
            used_s[i as usize] = true;
            used_t[j as usize] = true;
            out.push((i, j));
        }
    }
}

/// The least non-monotonic token alignments consistent with a type alignment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchResult {
    /// Minimal alignments (each sorted by `(i, j)`); the first is the canonical choice.
    pub alignments: Vec<Vec<Link>>,
    /// Their non-monotonicity.
    pub cost: u64,
    /// Whether the exact search hit its state limit (then `alignments` has one alignment, from
    /// the order-preserving search or, if that hits its limit too, a greedy completion; not
    /// necessarily minimal).
    pub fallback: bool,
}

struct Node {
    d: u16,
    last: i32,
    g: u32,
    closed: bool,
    used: Vec<u64>,
    rem: Vec<u16>,
    preds: Vec<(u32, Option<Link>)>,
}

/// Best-first search (Moore 2005, §6.2) for the least non-monotonic token alignments in which
/// type pair `(src_type, tgt_type)` of `pairs` has exactly its count of one-to-one links.
/// `src_of[i]`, `tgt_of[j]` are the type indices of the positions. Decisions are made in
/// source order (link source `i` to a free target of an allowed type, or leave it unlinked), so
/// the cost of a partial alignment is its non-monotonicity, which only grows. States with the
/// same position, last target, used targets and remaining counts are merged, keeping every
/// predecessor of equal cost, so that up to `want` minimal alignments can be read back.
/// Ties are broken deterministically: deeper states first, then creation order (targets in
/// ascending order before leaving a token unlinked). The search is A* with an admissible,
/// consistent lower bound (below), so it is exact.
///
/// If more than `max_states` states are created, a deterministic beam search over the same
/// states takes over ([`FALLBACK_BEAM`] states per source position, ranked by the same lower
/// bound, ties in creation order); it is not guaranteed minimal. Counted in
/// [`search_fallbacks`].
pub fn least_nonmonotonic(
    src_of: &[u16],
    tgt_of: &[u16],
    pairs: &[(u16, u16, u16)],
    want: usize,
    max_states: usize,
) -> SearchResult {
    if let Some(links) = forced_alignment(src_of, tgt_of, pairs) {
        let cost = nonmono_sorted(&links);
        return SearchResult {
            alignments: vec![links],
            cost,
            fallback: false,
        };
    }
    if let Some(r) = search(src_of, tgt_of, pairs, want, max_states, 0) {
        return r;
    }
    FALLBACKS.fetch_add(1, AtomicOrdering::Relaxed);
    search(src_of, tgt_of, pairs, 1, 0, FALLBACK_BEAM).expect("beam search always completes")
}

/// The only alignment consistent with `pairs` when there is no choice to make:
/// every pair has count 1, and its source and target types each have exactly one position
/// and occur in no other pair. Then every alignment the search could return links exactly
/// those positions, so it is the search's single result (any `want`), sorted. `None` when
/// some pair leaves a choice; then the search runs. Tested against the search.
fn forced_alignment(
    src_of: &[u16],
    tgt_of: &[u16],
    pairs: &[(u16, u16, u16)],
) -> Option<Vec<Link>> {
    // Position of each type when it occurs once, `u16::MAX` when it occurs more often.
    const MANY: u16 = u16::MAX;
    const NONE: u16 = u16::MAX - 1;
    let only = |of: &[u16], ty: u16| -> u16 {
        let mut at = NONE;
        for (p, &x) in of.iter().enumerate() {
            if x == ty {
                if at != NONE {
                    return MANY;
                }
                at = p as u16;
            }
        }
        at
    };
    let mut links = Vec::with_capacity(pairs.len());
    for (k, &(a, b, c)) in pairs.iter().enumerate() {
        if c != 1 || pairs[..k].iter().any(|&(x, y, _)| x == a || y == b) {
            return None;
        }
        let (i, j) = (only(src_of, a), only(tgt_of, b));
        if i >= NONE || j >= NONE {
            return None;
        }
        links.push((i, j));
    }
    links.sort_unstable();
    Some(links)
}

/// Beam width of the fallback of [`least_nonmonotonic`].
pub const FALLBACK_BEAM: usize = 64;

/// The search of [`least_nonmonotonic`]: exact A* (`beam == 0`; `None` if more than
/// `max_states` states were created) or a beam search of width `beam` (always completes).
fn search(
    src_of: &[u16],
    tgt_of: &[u16],
    pairs: &[(u16, u16, u16)],
    want: usize,
    max_states: usize,
    beam: usize,
) -> Option<SearchResult> {
    let want = want.max(1);
    let ns = src_of.iter().map(|&a| a as usize + 1).max().unwrap_or(0);
    let nt = tgt_of.iter().map(|&b| b as usize + 1).max().unwrap_or(0);
    // pairs of each source type: (target type, index into rem)
    let mut of_a: Vec<Vec<(u16, usize)>> = vec![Vec::new(); ns];
    let mut links_a = vec![0usize; ns];
    let mut rem0 = Vec::with_capacity(pairs.len());
    for (k, &(a, b, c)) in pairs.iter().enumerate() {
        of_a[a as usize].push((b, k));
        links_a[a as usize] += c as usize;
        rem0.push(c);
    }
    let mut tpos: Vec<Vec<u16>> = vec![Vec::new(); nt];
    for (j, &b) in tgt_of.iter().enumerate() {
        tpos[b as usize].push(j as u16);
    }
    let dec: Vec<u16> = (0..src_of.len() as u16)
        .filter(|&i| links_a[src_of[i as usize] as usize] > 0)
        .collect();
    // remaining positions of the decision's type from d on (inclusive)
    let mut left = vec![0usize; dec.len()];
    {
        let mut cnt = vec![0usize; ns];
        for d in (0..dec.len()).rev() {
            let a = src_of[dec[d] as usize] as usize;
            cnt[a] += 1;
            left[d] = cnt[a];
        }
    }
    // A* lower bound. A source type all of whose tokens are linked (`links_a == tokens`) puts
    // every one of its positions into the target sequence, at a target in a known interval
    // [lo, hi] (the extent of its allowed target types). The real sequence contains these
    // positions as a subsequence, and removing elements never raises non-monotonicity, so the
    // least backward-jump sum over values x_e in [lo_e, hi_e] (after `last`) is a lower bound.
    // That least sum is found exactly by clamping: x_e = clamp(x_{e-1}, lo_e, hi_e) (going
    // lower than needed costs now what it can save later). The bound is consistent: choosing
    // the actual target is one feasible x_d, and starting δ higher costs at most δ more.
    let mut n_src_tok = vec![0usize; ns];
    for &a in src_of {
        n_src_tok[a as usize] += 1;
    }
    let extent: Vec<Option<(i32, i32)>> = (0..ns)
        .map(|a| {
            if links_a[a] == 0 || links_a[a] != n_src_tok[a] {
                return None;
            }
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            for &(b, _) in &of_a[a] {
                for &j in &tpos[b as usize] {
                    lo = lo.min(j as i32);
                    hi = hi.max(j as i32);
                }
            }
            Some((lo, hi))
        })
        .collect();
    let must: Vec<Option<(i32, i32)>> = dec
        .iter()
        .map(|&i| extent[src_of[i as usize] as usize])
        .collect();
    let h = |d: usize, last: i32| -> u32 {
        let mut x = last;
        let mut cost = 0u32;
        for &(lo, hi) in must[d..].iter().flatten() {
            if x < 0 || x < lo {
                x = lo;
            } else if x > hi {
                cost += (x - hi) as u32;
                x = hi;
            }
        }
        cost
    };
    let words = tgt_of.len().div_ceil(64).max(1);
    let key_of = |d: u16, last: i32, used: &[u64], rem: &[u16]| -> Vec<u64> {
        let mut k = Vec::with_capacity(2 + used.len() + rem.len().div_ceil(4));
        k.push(((d as u64) << 32) | (last as u32 as u64));
        k.extend_from_slice(used);
        for c in rem.chunks(4) {
            let mut x = 0u64;
            for (n, &r) in c.iter().enumerate() {
                x |= (r as u64) << (16 * n);
            }
            k.push(x);
        }
        k
    };
    // children of a state: (link or skip, new last, cost increment)
    let children = |d: usize, used: &[u64], rem: &[u16], out: &mut Vec<(Option<Link>, usize)>| {
        out.clear();
        let i = dec[d];
        let a = src_of[i as usize] as usize;
        let lrem: usize = of_a[a].iter().map(|&(_, k)| rem[k] as usize).sum();
        let mut opts: Vec<(u16, usize)> = Vec::new();
        for &(b, k) in &of_a[a] {
            if rem[k] == 0 {
                continue;
            }
            for &j in &tpos[b as usize] {
                if used[j as usize / 64] >> (j % 64) & 1 == 0 {
                    opts.push((j, k));
                }
            }
        }
        opts.sort_unstable();
        for (j, k) in opts {
            out.push((Some((i, j)), k));
        }
        if lrem < left[d] {
            out.push((None, usize::MAX));
        }
    };
    let step_cost = |last: i32, j: u16| -> u32 {
        if last >= 0 && (j as i32) < last {
            (last - j as i32) as u32
        } else {
            0
        }
    };

    if beam > 0 {
        // Beam search: per depth, distinct states (first, i.e. cheapest-then-earliest, kept),
        // ranked by g + h, ties in creation order.
        struct BeamState {
            g: u32,
            last: i32,
            used: Vec<u64>,
            rem: Vec<u16>,
            links: Vec<Link>,
        }
        let mut frontier = vec![BeamState {
            g: 0,
            last: -1,
            used: vec![0u64; words],
            rem: rem0,
            links: Vec::new(),
        }];
        let mut kids: Vec<(Option<Link>, usize)> = Vec::new();
        for d in 0..dec.len() {
            let mut next: Vec<BeamState> = Vec::new();
            let mut seen: FxHashMap<Vec<u64>, usize> = FxHashMap::default();
            for st in &frontier {
                children(d, &st.used, &st.rem, &mut kids);
                for &(link, k) in &kids {
                    let (mut nu, mut nr, mut nl, mut g) =
                        (st.used.clone(), st.rem.clone(), st.last, st.g);
                    let mut links = st.links.clone();
                    if let Some((i, j)) = link {
                        nu[j as usize / 64] |= 1 << (j % 64);
                        nr[k] -= 1;
                        g += step_cost(st.last, j);
                        nl = j as i32;
                        links.push((i, j));
                    }
                    let key = key_of((d + 1) as u16, nl, &nu, &nr);
                    match seen.get(&key) {
                        Some(&x) if next[x].g <= g => {}
                        Some(&x) => {
                            next[x] = BeamState {
                                g,
                                last: nl,
                                used: nu,
                                rem: nr,
                                links,
                            };
                        }
                        None => {
                            seen.insert(key, next.len());
                            next.push(BeamState {
                                g,
                                last: nl,
                                used: nu,
                                rem: nr,
                                links,
                            });
                        }
                    }
                }
            }
            let mut order: Vec<usize> = (0..next.len()).collect();
            order.sort_by_key(|&x| (next[x].g + h(d + 1, next[x].last), x));
            order.truncate(beam);
            let mut keep: Vec<Option<BeamState>> = next.into_iter().map(Some).collect();
            frontier = order
                .into_iter()
                .map(|x| keep[x].take().expect("once"))
                .collect();
        }
        let best = frontier
            .into_iter()
            .min_by_key(|st| st.g)
            .expect("a feasible completion always exists");
        let mut links = best.links;
        links.sort_unstable();
        return Some(SearchResult {
            alignments: vec![links],
            cost: best.g as u64,
            fallback: true,
        });
    }
    let mut nodes: Vec<Node> = Vec::new();
    let mut index: FxHashMap<Vec<u64>, u32> = FxHashMap::default();
    let mut heap: BinaryHeap<Reverse<(u32, Reverse<u16>, u32)>> = BinaryHeap::new();
    let root_used = vec![0u64; words];
    index.insert(key_of(0, -1, &root_used, &rem0), 0);
    nodes.push(Node {
        d: 0,
        last: -1,
        g: 0,
        closed: false,
        used: root_used,
        rem: rem0.clone(),
        preds: Vec::new(),
    });
    heap.push(Reverse((h(0, -1), Reverse(0), 0)));
    let mut goals: Vec<u32> = Vec::new();
    let mut best: Option<u32> = None;
    let mut kids: Vec<(Option<Link>, usize)> = Vec::new();
    let mut overflow = false;
    while let Some(Reverse((f, _, id))) = heap.pop() {
        if let Some(b) = best {
            if f > b {
                break;
            }
        }
        let n = &nodes[id as usize];
        if n.closed || n.g + h(n.d as usize, n.last) != f {
            continue;
        }
        let g = n.g;
        nodes[id as usize].closed = true;
        let (d, last) = (nodes[id as usize].d as usize, nodes[id as usize].last);
        if d == dec.len() {
            best = Some(g);
            goals.push(id);
            if want == 1 {
                break;
            }
            continue;
        }
        let used = nodes[id as usize].used.clone();
        let rem = nodes[id as usize].rem.clone();
        children(d, &used, &rem, &mut kids);
        for &(link, k) in &kids {
            let (mut nu, mut nr, mut nl, mut cost) = (used.clone(), rem.clone(), last, g);
            if let Some((_, j)) = link {
                nu[j as usize / 64] |= 1 << (j % 64);
                nr[k] -= 1;
                cost += step_cost(last, j);
                nl = j as i32;
            }
            let key = key_of((d + 1) as u16, nl, &nu, &nr);
            match index.get(&key) {
                Some(&c) => {
                    let node = &mut nodes[c as usize];
                    if node.closed {
                        if node.g == cost && node.preds.len() < want {
                            node.preds.push((id, link));
                        }
                        continue;
                    }
                    if cost < node.g {
                        node.g = cost;
                        node.preds.clear();
                        node.preds.push((id, link));
                        heap.push(Reverse((cost + h(d + 1, nl), Reverse((d + 1) as u16), c)));
                    } else if cost == node.g && node.preds.len() < want {
                        node.preds.push((id, link));
                    }
                }
                None => {
                    let c = nodes.len() as u32;
                    index.insert(key, c);
                    nodes.push(Node {
                        d: (d + 1) as u16,
                        last: nl,
                        g: cost,
                        closed: false,
                        used: nu,
                        rem: nr,
                        preds: vec![(id, link)],
                    });
                    heap.push(Reverse((cost + h(d + 1, nl), Reverse((d + 1) as u16), c)));
                }
            }
        }
        if nodes.len() > max_states {
            overflow = true;
            break;
        }
    }
    if overflow || goals.is_empty() {
        return None;
    }
    let cost = best.expect("goal found") as u64;
    // Read back up to `want` distinct minimal alignments.
    let mut alignments: Vec<Vec<Link>> = Vec::new();
    let mut stack: Vec<(u32, Vec<Link>)> = goals.iter().rev().map(|&g| (g, Vec::new())).collect();
    while let Some((id, acc)) = stack.pop() {
        if alignments.len() >= want {
            break;
        }
        let node = &nodes[id as usize];
        if node.preds.is_empty() {
            let mut a = acc;
            a.sort_unstable();
            if !alignments.contains(&a) {
                alignments.push(a);
            }
            continue;
        }
        for &(p, link) in node.preds.iter().rev() {
            let mut a = acc.clone();
            if let Some(l) = link {
                a.push(l);
            }
            stack.push((p, a));
        }
    }
    Some(SearchResult {
        alignments,
        cost,
        fallback: false,
    })
}

/// Method C's token phase: continue competitive linking on tokens over `rest` (type
/// candidates in score order), keeping only links that do not increase non-monotonicity.
fn c_token_phase(
    s: &Types,
    t: &Types,
    rest: &[(f32, u16, u16)],
    rem_s: &mut [u16],
    rem_t: &mut [u16],
    mut alts: Vec<Vec<Link>>,
) -> Vec<Link> {
    let nonmono_with = |a: &[Link], l: Link| -> u64 {
        let mut v = a.to_vec();
        let p = v.partition_point(|&x| x < l);
        v.insert(p, l);
        nonmono_sorted(&v)
    };
    let mut linked_s: Vec<Vec<bool>> = Vec::new();
    let mut linked_t: Vec<Vec<bool>> = Vec::new();
    for a in &alts {
        let mut ls = vec![false; s.of.len()];
        let mut lt = vec![false; t.of.len()];
        for &(i, j) in a {
            ls[i as usize] = true;
            lt[j as usize] = true;
        }
        linked_s.push(ls);
        linked_t.push(lt);
    }
    for &(_, a, b) in rest {
        loop {
            if rem_s[a as usize] == 0 || rem_t[b as usize] == 0 {
                break;
            }
            let mut added = vec![false; alts.len()];
            for (n, al) in alts.iter_mut().enumerate() {
                let base = nonmono_sorted(al);
                let mut pick = None;
                'search: for &i in s.positions(a as usize) {
                    if linked_s[n][i as usize] {
                        continue;
                    }
                    for &j in t.positions(b as usize) {
                        if linked_t[n][j as usize] {
                            continue;
                        }
                        if nonmono_with(al, (i, j)) == base {
                            pick = Some((i, j));
                            break 'search;
                        }
                    }
                }
                if let Some(l) = pick {
                    let p = al.partition_point(|&x| x < l);
                    al.insert(p, l);
                    linked_s[n][l.0 as usize] = true;
                    linked_t[n][l.1 as usize] = true;
                    added[n] = true;
                }
            }
            if !added.iter().any(|&x| x) {
                break;
            }
            if !added.iter().all(|&x| x) {
                let mut k = 0;
                alts.retain(|_| {
                    k += 1;
                    added[k - 1]
                });
                let mut k = 0;
                linked_s.retain(|_| {
                    k += 1;
                    added[k - 1]
                });
                let mut k = 0;
                linked_t.retain(|_| {
                    k += 1;
                    added[k - 1]
                });
            }
            rem_s[a as usize] -= 1;
            rem_t[b as usize] -= 1;
        }
    }
    alts.swap_remove(0)
}

fn search_pairs(tl: &[TypeLink]) -> Vec<(u16, u16, u16)> {
    tl.iter().map(|x| (x.a, x.b, x.k)).collect()
}

impl Moore {
    fn solve_typed(
        &self,
        m: &ScoreMatrix,
        src: &[u32],
        tgt: &[u32],
        sc: &mut MooreScratch,
        out: &mut Links,
    ) {
        out.clear();
        let (l, mm) = (m.l, m.m);
        if l == 0 || mm == 0 {
            return;
        }
        debug_assert_eq!(src.len(), l);
        debug_assert_eq!(tgt.len(), mm);
        sc.s.build(src);
        sc.t.build(tgt);
        let (s, t) = (&sc.s, &sc.t);
        type_candidates(m, s, t, self.cfg.theta, &mut sc.cand);
        let mut rem_s: Vec<u16> = (0..s.n()).map(|a| s.positions(a).len() as u16).collect();
        let mut rem_t: Vec<u16> = (0..t.n()).map(|b| t.positions(b).len() as u16).collect();
        let links = &mut out.joint;
        match self.cfg.select {
            TokenSelect::A => {
                type_linking(&sc.cand, self.cfg.theta, &mut rem_s, &mut rem_t, &mut sc.tl);
                let seed = pair_key(src, tgt) ^ self.cfg.seed;
                select_random(s, t, &sc.tl, seed, links);
            }
            TokenSelect::Oracle => {
                type_linking(&sc.cand, self.cfg.theta, &mut rem_s, &mut rem_t, &mut sc.tl);
                let gold = self.oracle.as_ref().and_then(|g| g.get(src, tgt));
                select_oracle(s, t, &sc.tl, gold, links);
            }
            TokenSelect::B => {
                type_linking(&sc.cand, self.cfg.theta, &mut rem_s, &mut rem_t, &mut sc.tl);
                let r =
                    least_nonmonotonic(&s.of, &t.of, &search_pairs(&sc.tl), 1, self.cfg.max_states);
                links.extend_from_slice(&r.alignments[0]);
            }
            TokenSelect::C { hi } => {
                let stop = hi.max(self.cfg.theta);
                let next = type_linking(&sc.cand, stop, &mut rem_s, &mut rem_t, &mut sc.tl);
                let r = least_nonmonotonic(
                    &s.of,
                    &t.of,
                    &search_pairs(&sc.tl),
                    self.cfg.max_alternatives,
                    self.cfg.max_states,
                );
                let a = c_token_phase(s, t, &sc.cand[next..], &mut rem_s, &mut rem_t, r.alignments);
                links.extend_from_slice(&a);
            }
        }
        links.sort_unstable();
    }
}

impl Solver for Moore {
    type Scratch = MooreScratch;

    fn directions(&self) -> Directions {
        Directions::Joint
    }

    fn solve(&self, m: &ScoreMatrix, sc: &mut MooreScratch, out: &mut Links) {
        // Every position its own type: token-level competitive linking.
        let mut ids_s = std::mem::take(&mut sc.ids_s);
        let mut ids_t = std::mem::take(&mut sc.ids_t);
        ids_s.clear();
        ids_s.extend(0..m.l as u32);
        ids_t.clear();
        ids_t.extend(0..m.m as u32);
        self.solve_typed(m, &ids_s, &ids_t, sc, out);
        sc.ids_s = ids_s;
        sc.ids_t = ids_t;
    }

    fn solve_pair(
        &self,
        m: &ScoreMatrix,
        src: &[u32],
        tgt: &[u32],
        sc: &mut MooreScratch,
        out: &mut Links,
    ) {
        self.solve_typed(m, src, tgt, sc, out)
    }

    fn solve_units(
        &self,
        m: &ScoreMatrix,
        src: &[u32],
        tgt: &[u32],
        sc: &mut MooreScratch,
        out: &mut Links,
    ) {
        self.solve_typed(m, src, tgt, sc, out)
    }
}

/// Positional relabelling of `links` (sorted, duplicate-free) of a pair with these token ids:
/// permute tokens within each word type so that non-monotonicity is minimal (exactly for
/// one-to-one link sets, by strictly improving pairwise swaps otherwise). Writes the result,
/// sorted, into `out`.
pub fn relabel(src: &[u32], tgt: &[u32], links: &[Link], max_states: usize, out: &mut Vec<Link>) {
    out.clear();
    out.extend_from_slice(links);
    if links.len() < 2 {
        return;
    }
    let (mut s, mut t) = (Types::default(), Types::default());
    s.build(src);
    t.build(tgt);
    let repeated = (0..s.n()).any(|a| s.positions(a).len() > 1)
        || (0..t.n()).any(|b| t.positions(b).len() > 1);
    if !repeated {
        return;
    }
    let one_to_one = {
        let mut ds = vec![0u8; src.len()];
        let mut dt = vec![0u8; tgt.len()];
        links.iter().all(|&(i, j)| {
            ds[i as usize] += 1;
            dt[j as usize] += 1;
            ds[i as usize] == 1 && dt[j as usize] == 1
        })
    };
    if one_to_one {
        let mut cnt: FxHashMap<(u16, u16), u16> = FxHashMap::default();
        for &(i, j) in links {
            *cnt.entry((s.of[i as usize], t.of[j as usize])).or_insert(0) += 1;
        }
        let mut pairs: Vec<(u16, u16, u16)> =
            cnt.into_iter().map(|((a, b), k)| (a, b, k)).collect();
        pairs.sort_unstable();
        let r = least_nonmonotonic(&s.of, &t.of, &pairs, 1, max_states);
        if r.cost < nonmono_sorted(links) {
            out.clear();
            out.extend_from_slice(&r.alignments[0]);
        }
        return;
    }
    // Pairwise swaps of the link sets of two tokens of one type, while one strictly helps.
    let mut cur = nonmono_sorted(out);
    let swap = |v: &[Link], side: u8, x: u16, y: u16| -> Vec<Link> {
        let mut w: Vec<Link> = v
            .iter()
            .map(|&(i, j)| {
                let f = |p: u16| {
                    if p == x {
                        y
                    } else if p == y {
                        x
                    } else {
                        p
                    }
                };
                if side == 0 {
                    (f(i), j)
                } else {
                    (i, f(j))
                }
            })
            .collect();
        w.sort_unstable();
        w
    };
    for _round in 0..64 {
        let mut improved = false;
        for (side, ty) in [(0u8, &s), (1u8, &t)] {
            for a in 0..ty.n() {
                let ps = ty.positions(a);
                for x in 0..ps.len() {
                    for y in x + 1..ps.len() {
                        let w = swap(out, side, ps[x], ps[y]);
                        let c = nonmono_sorted(&w);
                        if c < cur {
                            *out = w;
                            cur = c;
                            improved = true;
                        }
                    }
                }
            }
        }
        if !improved || cur == 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moore_links(
        cfg: MooreConfig,
        l: usize,
        m: usize,
        v: &[f32],
        src: &[u32],
        tgt: &[u32],
    ) -> Vec<Link> {
        let mut buf = v.to_vec();
        let mat = ScoreMatrix::new(l, m, &mut buf);
        let mut out = Links::default();
        Moore::new(cfg).solve_pair(&mat, src, tgt, &mut MooreScratch::default(), &mut out);
        out.joint
    }

    #[test]
    fn moore_example_has_nonmonotonicity_3() {
        // Moore 2005, §6.2: ((1,1)(2,4)(2,5)(3,2)) → target sequence (1,4,5,2) → 3.
        assert_eq!(nonmonotonicity(&[(1, 1), (2, 4), (2, 5), (3, 2)]), 3);
        assert_eq!(nonmonotonicity(&[(3, 2), (2, 5), (1, 1), (2, 4)]), 3);
        assert_eq!(nonmonotonicity(&[]), 0);
        assert_eq!(nonmonotonicity(&[(0, 3), (1, 2), (2, 1)]), 2);
    }

    #[test]
    fn nonmonotonicity_never_decreases_when_adding_links() {
        let base = vec![(0u16, 2u16), (2, 0), (3, 3)];
        let c = nonmonotonicity(&base);
        for i in 0..5u16 {
            for j in 0..5u16 {
                let mut v = base.clone();
                if !v.contains(&(i, j)) {
                    v.push((i, j));
                    assert!(nonmonotonicity(&v) >= c);
                }
            }
        }
    }

    /// Every token alignment consistent with the type alignment, by brute force.
    fn brute(src_of: &[u16], tgt_of: &[u16], pairs: &[(u16, u16, u16)]) -> Vec<Vec<Link>> {
        #[allow(clippy::too_many_arguments)]
        fn rec(
            i: usize,
            src_of: &[u16],
            tgt_of: &[u16],
            rem: &mut Vec<u16>,
            pairs: &[(u16, u16, u16)],
            used: &mut Vec<bool>,
            acc: &mut Vec<Link>,
            out: &mut Vec<Vec<Link>>,
        ) {
            if i == src_of.len() {
                if rem.iter().all(|&r| r == 0) {
                    out.push(acc.clone());
                }
                return;
            }
            // unlinked
            rec(i + 1, src_of, tgt_of, rem, pairs, used, acc, out);
            for (k, &(a, b, _)) in pairs.iter().enumerate() {
                if a != src_of[i] || rem[k] == 0 {
                    continue;
                }
                for j in 0..tgt_of.len() {
                    if tgt_of[j] == b && !used[j] {
                        used[j] = true;
                        rem[k] -= 1;
                        acc.push((i as u16, j as u16));
                        rec(i + 1, src_of, tgt_of, rem, pairs, used, acc, out);
                        acc.pop();
                        rem[k] += 1;
                        used[j] = false;
                    }
                }
            }
        }
        let mut out = Vec::new();
        let mut rem: Vec<u16> = pairs.iter().map(|p| p.2).collect();
        rec(
            0,
            src_of,
            tgt_of,
            &mut rem,
            pairs,
            &mut vec![false; tgt_of.len()],
            &mut Vec::new(),
            &mut out,
        );
        for a in &mut out {
            a.sort_unstable();
        }
        out
    }

    type Case = (Vec<u16>, Vec<u16>, Vec<(u16, u16, u16)>);

    fn rand_case(seed: &mut u64) -> Case {
        let l = 2 + (splitmix(seed) % 6) as usize;
        let m = 2 + (splitmix(seed) % 6) as usize;
        let ns = 1 + (splitmix(seed) % 3) as u16;
        let nt = 1 + (splitmix(seed) % 3) as u16;
        let src_of: Vec<u16> = (0..l)
            .map(|_| (splitmix(seed) % ns as u64) as u16)
            .collect();
        let tgt_of: Vec<u16> = (0..m)
            .map(|_| (splitmix(seed) % nt as u64) as u16)
            .collect();
        let cnt = |v: &[u16], x: u16| v.iter().filter(|&&y| y == x).count() as u16;
        let mut rs: Vec<u16> = (0..ns).map(|a| cnt(&src_of, a)).collect();
        let mut rt: Vec<u16> = (0..nt).map(|b| cnt(&tgt_of, b)).collect();
        let mut pairs = Vec::new();
        for a in 0..ns {
            for b in 0..nt {
                if splitmix(seed) % 2 == 0 {
                    let mx = rs[a as usize].min(rt[b as usize]);
                    if mx > 0 {
                        let k = 1 + (splitmix(seed) % mx as u64) as u16;
                        rs[a as usize] -= k;
                        rt[b as usize] -= k;
                        pairs.push((a, b, k));
                    }
                }
            }
        }
        (src_of, tgt_of, pairs)
    }

    #[test]
    fn least_nonmonotonic_matches_brute_force() {
        let mut seed = 7u64;
        let mut checked = 0;
        for _ in 0..600 {
            let (src_of, tgt_of, pairs) = rand_case(&mut seed);
            let all = brute(&src_of, &tgt_of, &pairs);
            assert!(!all.is_empty());
            let best = all.iter().map(|a| nonmono_sorted(a)).min().unwrap();
            let r = least_nonmonotonic(&src_of, &tgt_of, &pairs, 1, 1_000_000);
            assert!(!r.fallback);
            assert_eq!(r.cost, best, "{src_of:?} {tgt_of:?} {pairs:?}");
            assert_eq!(nonmono_sorted(&r.alignments[0]), best);
            assert!(all.contains(&r.alignments[0]), "result is consistent");
            // all minimal alignments
            let mut opt: Vec<Vec<Link>> = all
                .iter()
                .filter(|a| nonmono_sorted(a) == best)
                .cloned()
                .collect();
            opt.sort();
            opt.dedup();
            let r = least_nonmonotonic(&src_of, &tgt_of, &pairs, 10_000, 1_000_000);
            let mut got = r.alignments.clone();
            got.sort();
            assert_eq!(got, opt, "{src_of:?} {tgt_of:?} {pairs:?}");
            // the fallback beam gives a consistent alignment, never better than the optimum
            let r = search(&src_of, &tgt_of, &pairs, 1, 0, 4).unwrap();
            assert!(all.contains(&r.alignments[0]));
            assert!(r.cost >= best);
            assert_eq!(nonmono_sorted(&r.alignments[0]), r.cost);
            checked += 1;
        }
        assert_eq!(checked, 600);
    }

    /// The fast path equals the exact search wherever it applies, and declines otherwise
    /// (the search before the fast path is the reference).
    #[test]
    fn forced_alignment_equals_search() {
        let mut seed = 11u64;
        let (mut forced, mut declined) = (0, 0);
        for n in 0..4000 {
            // Sentence-like: many types with one token, some repeated.
            let l = 1 + (splitmix(&mut seed) % 12) as usize;
            let m = 1 + (splitmix(&mut seed) % 12) as usize;
            let ns = 1 + (splitmix(&mut seed) % l as u64) as u16;
            let nt = 1 + (splitmix(&mut seed) % m as u64) as u16;
            let src_of: Vec<u16> = (0..l)
                .map(|i| {
                    (i as u16)
                        .min(ns - 1)
                        .max((splitmix(&mut seed) % ns as u64) as u16 * (n % 2))
                })
                .collect();
            let tgt_of: Vec<u16> = (0..m)
                .map(|j| {
                    (j as u16)
                        .min(nt - 1)
                        .max((splitmix(&mut seed) % nt as u64) as u16 * (n % 2))
                })
                .collect();
            let cnt = |v: &[u16], x: u16| v.iter().filter(|&&y| y == x).count() as u16;
            let mut rs: Vec<u16> = (0..ns).map(|a| cnt(&src_of, a)).collect();
            let mut rt: Vec<u16> = (0..nt).map(|b| cnt(&tgt_of, b)).collect();
            let mut pairs = Vec::new();
            for a in 0..ns {
                for b in 0..nt {
                    if splitmix(&mut seed) % 3 == 0 {
                        let mx = rs[a as usize].min(rt[b as usize]);
                        if mx > 0 {
                            let k = 1 + (splitmix(&mut seed) % mx as u64) as u16;
                            rs[a as usize] -= k;
                            rt[b as usize] -= k;
                            pairs.push((a, b, k));
                        }
                    }
                }
            }
            match forced_alignment(&src_of, &tgt_of, &pairs) {
                Some(links) => {
                    forced += 1;
                    for want in [1, 5] {
                        let r = search(&src_of, &tgt_of, &pairs, want, 1_000_000, 0).unwrap();
                        assert_eq!(
                            r.alignments,
                            vec![links.clone()],
                            "{src_of:?} {tgt_of:?} {pairs:?}"
                        );
                        assert_eq!(r.cost, nonmono_sorted(&links));
                        assert_eq!(
                            least_nonmonotonic(&src_of, &tgt_of, &pairs, want, 1_000_000),
                            r
                        );
                    }
                }
                None => declined += 1,
            }
        }
        assert!(
            forced > 500 && declined > 500,
            "{forced} forced, {declined} declined"
        );
    }

    #[test]
    fn fallback_is_consistent_and_counted() {
        let src_of = vec![0u16; 12];
        let tgt_of = vec![0u16; 12];
        let before = search_fallbacks();
        let r = least_nonmonotonic(&src_of, &tgt_of, &[(0, 0, 6)], 1, 5);
        assert!(r.fallback);
        // the beam finds the monotone optimum here
        assert_eq!(r.cost, 0);
        assert!(search_fallbacks() > before);
        assert_eq!(r.alignments[0].len(), 6);
        assert_eq!(nonmono_sorted(&r.alignments[0]), r.cost);
    }

    #[test]
    fn type_level_competitive_linking_and_b_on_repeated_words() {
        // the cat the dog / le chat le chien: "the"↔"le" twice, B puts them on the diagonal.
        let src = [0u32, 1, 0, 2];
        let tgt = [10u32, 11, 10, 12];
        let mut v = vec![0f32; 16];
        let set = |v: &mut Vec<f32>, w: u32, u: u32, x: f32| {
            for i in 0..4 {
                for j in 0..4 {
                    if src[i] == w && tgt[j] == u {
                        v[i * 4 + j] = x;
                    }
                }
            }
        };
        set(&mut v, 0, 10, 5.0);
        set(&mut v, 1, 11, 4.0);
        set(&mut v, 2, 12, 3.0);
        set(&mut v, 1, 12, 1.0);
        let b = moore_links(MooreConfig::new(0.0, TokenSelect::B), 4, 4, &v, &src, &tgt);
        assert_eq!(b, vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
        // without type ids: token-level competitive linking, first index on ties
        let mut buf = v.clone();
        let mat = ScoreMatrix::new(4, 4, &mut buf);
        let mut out = Links::default();
        Moore::new(MooreConfig::new(0.0, TokenSelect::B)).solve(
            &mat,
            &mut MooreScratch::default(),
            &mut out,
        );
        assert_eq!(out.joint, vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
        // threshold: only the strongest pair
        let b = moore_links(MooreConfig::new(4.5, TokenSelect::B), 4, 4, &v, &src, &tgt);
        assert_eq!(b, vec![(0, 0), (2, 2)]);
        // A is a consistent random choice, deterministic
        let a1 = moore_links(MooreConfig::new(0.0, TokenSelect::A), 4, 4, &v, &src, &tgt);
        let a2 = moore_links(MooreConfig::new(0.0, TokenSelect::A), 4, 4, &v, &src, &tgt);
        assert_eq!(a1, a2);
        assert_eq!(a1.len(), 4);
        assert!(a1.contains(&(1, 1)) && a1.contains(&(3, 3)));
    }

    #[test]
    fn method_c_links_below_hi_only_without_extra_nonmonotonicity() {
        // a b / x y with a↔x strong; b↔y weaker and monotone → linked; a reversed weak pair
        // that would cross is not.
        let src = [0u32, 1, 2];
        let tgt = [0u32, 1, 2];
        #[rustfmt::skip]
        let v = vec![
            9.0, 0.0, 0.0,
            0.0, 0.0, 2.0,
            0.0, 3.0, 0.0,
        ];
        // B links everything above θ = 1, C with hi = 5 keeps (0,0), then (2,1) (score 3, no
        // jump: sequence 0,1) and refuses (1,2)? (1,2) after (2,1): sorted (0,0)(1,2)(2,1) → 1.
        let c = moore_links(
            MooreConfig::new(1.0, TokenSelect::C { hi: 5.0 }),
            3,
            3,
            &v,
            &src,
            &tgt,
        );
        assert_eq!(c, vec![(0, 0), (2, 1)]);
        let b = moore_links(MooreConfig::new(1.0, TokenSelect::B), 3, 3, &v, &src, &tgt);
        assert_eq!(b, vec![(0, 0), (1, 2), (2, 1)]);
        // C with hi below every score is B
        let c0 = moore_links(
            MooreConfig::new(1.0, TokenSelect::C { hi: 0.5 }),
            3,
            3,
            &v,
            &src,
            &tgt,
        );
        assert_eq!(c0, b);
    }

    #[test]
    fn oracle_prefers_sure_then_possible() {
        let src = [0u32, 0];
        let tgt = [5u32, 5];
        let v = vec![1.0f32; 4];
        let mut g = OracleGold::default();
        g.insert(&src, &tgt, vec![(0, 1)], vec![(1, 0)]);
        let mut buf = v.clone();
        let mat = ScoreMatrix::new(2, 2, &mut buf);
        let mut out = Links::default();
        Moore::with_oracle(MooreConfig::new(0.0, TokenSelect::Oracle), Arc::new(g)).solve_pair(
            &mat,
            &src,
            &tgt,
            &mut MooreScratch::default(),
            &mut out,
        );
        assert_eq!(out.joint, vec![(0, 1), (1, 0)]);
    }

    #[test]
    fn token_select_parses() {
        assert_eq!("b".parse::<TokenSelect>().unwrap(), TokenSelect::B);
        assert_eq!(
            "C:0.5".parse::<TokenSelect>().unwrap(),
            TokenSelect::C { hi: 0.5 }
        );
        assert!("c".parse::<TokenSelect>().is_err());
        assert!("d".parse::<TokenSelect>().is_err());
        for s in ["a", "b", "c:0.65", "oracle"] {
            assert_eq!(s.parse::<TokenSelect>().unwrap().to_string(), s);
        }
    }

    #[test]
    fn relabel_one_to_one_is_exact_and_many_to_many_improves() {
        // the1 the2 / le1 le2 linked crosswise → relabelled to the diagonal.
        let src = [0u32, 1, 0, 2];
        let tgt = [0u32, 1, 0, 2];
        let mut out = Vec::new();
        relabel(
            &src,
            &tgt,
            &[(0, 2), (1, 1), (2, 0), (3, 3)],
            1000,
            &mut out,
        );
        assert_eq!(out, vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
        // Max-θ-style fan from first-index ties: (0,0)(0,2)(2,0) has 2; best relabelling 0.
        let mut out2 = Vec::new();
        relabel(&src, &tgt, &[(0, 0), (0, 2), (2, 0)], 1000, &mut out2);
        assert!(nonmono_sorted(&out2) < 2);
        // no repeated words: unchanged
        let mut out3 = Vec::new();
        relabel(&[1, 2], &[3, 4], &[(0, 1), (1, 0)], 1000, &mut out3);
        assert_eq!(out3, vec![(0, 1), (1, 0)]);
    }
}
