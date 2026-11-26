//! Projection of unit links back to word links (Architecture A).
//!
//! The solver selects links between units; evaluation and output are over words. Let `L` be the
//! selected unit links with weights `w_ab` (the matrix value at `(a, b)`, normally the
//! 2D-normalised score), `π(a)` the parent word of unit `a`, `n_i` the number of units of word
//! `i`, and `L_ij = {(a, b) ∈ L : π(a) = i, π(b) = j}`. Only word pairs with `L_ij ≠ ∅` are ever
//! considered, so every rule's output is a subset of any-link's.
//!
//! | rule | emit `(i, j)` when |
//! |---|---|
//! | any-link | `L_ij ≠ ∅` |
//! | max support | `σ_ij = Σ_{L_ij} w_ab` is the maximum of row `i` or of column `j` (first index on ties) |
//! | normalised support | `σ̂_ij > τ` |
//! | coverage | `max(cov_s, cov_t) ≥ κ`, `cov_s = |{a ∈ i : ∃b ∈ j, (a,b) ∈ L}| / n_i`, `cov_t` likewise |
//!
//! **Normalised support** is the symmetrised mean of best links,
//! `σ̂_ij = ½ (1/n_i · Σ_{a∈i} max_{b:(a,b)∈L_ij} w_ab + 1/n_j · Σ_{b∈j} max_{a:(a,b)∈L_ij} w_ab)`
//! (a unit without a link in `L_ij` contributes 0). first wrote `σ_ij / √(n_i n_j)`,
//! which breaks the design's own length-bias property: splitting a one-unit word into two
//! identical copies, each linked with weight `w`, turns `w` into `2w/√2 = 1.41 w`. The mean of
//! best links is unchanged by that split, by replacing every unit of a word by `k` identical
//! copies, and by splitting both words of a link the same way (a diagonal `k`-to-`k` block of
//! weight `w` scores `w`). Coverage is the same measure with indicators instead of weights.
//!
//! **Length bias.** Any-link and raw support favour words with more units (more chances of a
//! link, a larger sum). That is why max support is not length-invariant, and why grouping and
//! scored output use `σ̂`: every emitted link carries `σ̂_ij` as its word-level score.
//!
//! **Determinism.** Sums are taken in a canonical order (weights sorted; per-unit maxima summed
//! in unit order), so projecting the transposed links gives exactly the transposed result.

use std::fmt;
use std::str::FromStr;

use crate::aggregate::UnitAgg;
use crate::solve::Link;

/// A projection rule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Projection {
    /// Every word pair with at least one unit link.
    #[default]
    AnyLink,
    /// Word pairs whose summed link weight is the maximum of their row or column.
    MaxSupport,
    /// Word pairs with normalised support `σ̂ > tau`.
    NormSupport { tau: f32 },
    /// Word pairs where the linked share of one word's units is at least `kappa`.
    Coverage { kappa: f32 },
    /// Re-solve (experimental): aggregate the normalised unit matrix over unit
    /// blocks to a word matrix with a length-invariant `agg` and run the word-level solver on
    /// it. Not a rule over selected unit links, so [`project`] does not take it;
    /// `subword::align_units_many` handles it.
    ReSolve { agg: UnitAgg },
}

impl fmt::Display for Projection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Projection::AnyLink => f.write_str("any-link"),
            Projection::MaxSupport => f.write_str("max-support"),
            Projection::NormSupport { tau } => write!(f, "norm-support:{tau}"),
            Projection::Coverage { kappa } => write!(f, "coverage:{kappa}"),
            Projection::ReSolve {
                agg: UnitAgg::MeanBest,
            } => f.write_str("re-solve"),
            Projection::ReSolve { agg } => write!(f, "re-solve:{agg}"),
        }
    }
}

impl FromStr for Projection {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let num = |x: &str, what: &str| -> Result<f32, String> {
            let v: f32 = x
                .parse()
                .map_err(|_| format!("projection {s:?}: {what} is not a number"))?;
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("projection {s:?}: {what} must be finite and >= 0"));
            }
            Ok(v)
        };
        match s.split_once(':') {
            None => match s {
                "any-link" => Ok(Projection::AnyLink),
                "max-support" => Ok(Projection::MaxSupport),
                "norm-support" => Ok(Projection::NormSupport { tau: 0.0 }),
                "coverage" => Ok(Projection::Coverage { kappa: 0.5 }),
                "re-solve" => Ok(Projection::ReSolve {
                    agg: UnitAgg::MeanBest,
                }),
                _ => Err(format!(
                    "unknown projection {s:?} (expected any-link, max-support, \
                     norm-support:TAU, coverage:KAPPA or re-solve[:max])"
                )),
            },
            Some(("norm-support", t)) => Ok(Projection::NormSupport {
                tau: num(t, "tau")?,
            }),
            Some(("coverage", k)) => {
                let kappa = num(k, "kappa")?;
                if kappa == 0.0 || kappa > 1.0 {
                    return Err(format!("projection {s:?}: kappa must be in (0, 1]"));
                }
                Ok(Projection::Coverage { kappa })
            }
            Some(("re-solve", a)) => Ok(Projection::ReSolve { agg: a.parse()? }),
            _ => Err(format!("unknown projection {s:?}")),
        }
    }
}

/// A projected word link with its normalised support `σ̂`.
pub type ScoredLink = (u16, u16, f32);

/// Reusable scratch for [`project`].
#[derive(Default)]
pub struct ProjectScratch {
    /// `(i, j, a, b, w)` of every unit link.
    items: Vec<(u16, u16, u16, u16, f32)>,
    n_src: Vec<u32>,
    n_tgt: Vec<u32>,
    /// One entry per word pair with links.
    blocks: Vec<Block>,
    weights: Vec<f32>,
    tgt_best: Vec<(u16, f32)>,
    row_best: Vec<u32>,
    col_best: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    i: u16,
    j: u16,
    sigma: f64,
    norm: f64,
    cov: f64,
}

/// Units per word, from a non-decreasing parent array.
fn units_per_word(parent: &[u16], n_words: usize, out: &mut Vec<u32>) {
    out.clear();
    out.resize(n_words, 0);
    for &p in parent {
        out[p as usize] += 1;
    }
}

/// Project the unit links `links` (unit positions, any order, no duplicates) of a pair whose
/// units have parents `src_parent` / `tgt_parent` (`n_src` / `n_tgt` words) to word links,
/// sorted by `(i, j)` and without duplicates, into `out`. `weight(a, b)` gives the weight of
/// a link (finite, ≥ 0).
///
/// # Panics
/// For [`Projection::ReSolve`], which is not a rule over selected links.
#[allow(clippy::too_many_arguments)]
pub fn project(
    rule: Projection,
    src_parent: &[u16],
    tgt_parent: &[u16],
    n_src: usize,
    n_tgt: usize,
    links: &[Link],
    weight: impl Fn(usize, usize) -> f32,
    s: &mut ProjectScratch,
    out: &mut Vec<ScoredLink>,
) {
    assert!(
        !matches!(rule, Projection::ReSolve { .. }),
        "re-solve is not a link projection (subword::align_units_many handles it)"
    );
    out.clear();
    if links.is_empty() {
        return;
    }
    units_per_word(src_parent, n_src, &mut s.n_src);
    units_per_word(tgt_parent, n_tgt, &mut s.n_tgt);
    s.items.clear();
    s.items.extend(links.iter().map(|&(a, b)| {
        let w = weight(a as usize, b as usize);
        debug_assert!(w >= 0.0 && w.is_finite(), "link weight {w}");
        (src_parent[a as usize], tgt_parent[b as usize], a, b, w)
    }));
    s.items.sort_unstable_by_key(|x| (x.0, x.1, x.2, x.3));
    s.blocks.clear();
    let mut k = 0;
    while k < s.items.len() {
        let (i, j) = (s.items[k].0, s.items[k].1);
        let end = k + s.items[k..]
            .iter()
            .take_while(|x| x.0 == i && x.1 == j)
            .count();
        let block = &s.items[k..end];
        // σ: sum of the weights in ascending order.
        s.weights.clear();
        s.weights.extend(block.iter().map(|x| x.4));
        s.weights.sort_unstable_by(|a, b| a.total_cmp(b));
        let sigma: f64 = s.weights.iter().map(|&w| w as f64).sum();
        // Source side: the block is sorted by a, so each source unit's links are consecutive.
        let (mut src_sum, mut src_cov) = (0.0f64, 0u32);
        let mut q = 0;
        while q < block.len() {
            let a = block[q].2;
            let mut best = block[q].4;
            q += 1;
            while q < block.len() && block[q].2 == a {
                best = best.max(block[q].4);
                q += 1;
            }
            src_sum += best as f64;
            src_cov += 1;
        }
        // Target side: per target unit, the best weight, summed in target-unit order.
        s.tgt_best.clear();
        s.tgt_best.extend(block.iter().map(|x| (x.3, x.4)));
        s.tgt_best.sort_unstable_by_key(|x| x.0);
        let (mut tgt_sum, mut tgt_cov) = (0.0f64, 0u32);
        let mut q = 0;
        while q < s.tgt_best.len() {
            let b = s.tgt_best[q].0;
            let mut best = s.tgt_best[q].1;
            q += 1;
            while q < s.tgt_best.len() && s.tgt_best[q].0 == b {
                best = best.max(s.tgt_best[q].1);
                q += 1;
            }
            tgt_sum += best as f64;
            tgt_cov += 1;
        }
        let (ni, nj) = (s.n_src[i as usize] as f64, s.n_tgt[j as usize] as f64);
        let (a, b) = (src_sum / ni, tgt_sum / nj);
        s.blocks.push(Block {
            i,
            j,
            sigma,
            // ½(a + b) and ½(b + a) are the same IEEE value, so transposition is exact.
            norm: 0.5 * (a + b),
            cov: (src_cov as f64 / ni).max(tgt_cov as f64 / nj),
        });
        k = end;
    }
    match rule {
        Projection::ReSolve { .. } => unreachable!("checked above"),
        Projection::AnyLink => out.extend(s.blocks.iter().map(|b| (b.i, b.j, b.norm as f32))),
        Projection::NormSupport { tau } => out.extend(
            s.blocks
                .iter()
                .filter(|b| b.norm > tau as f64)
                .map(|b| (b.i, b.j, b.norm as f32)),
        ),
        Projection::Coverage { kappa } => out.extend(
            s.blocks
                .iter()
                .filter(|b| b.cov >= kappa as f64)
                .map(|b| (b.i, b.j, b.norm as f32)),
        ),
        Projection::MaxSupport => {
            // Best block per row and per column; blocks are in (i, j) order, so a strict `>`
            // keeps the smallest j in a row and the smallest i in a column on ties.
            const NONE: u32 = u32::MAX;
            s.row_best.clear();
            s.row_best.resize(n_src, NONE);
            s.col_best.clear();
            s.col_best.resize(n_tgt, NONE);
            for (x, b) in s.blocks.iter().enumerate() {
                let r = &mut s.row_best[b.i as usize];
                if *r == NONE || b.sigma > s.blocks[*r as usize].sigma {
                    *r = x as u32;
                }
                let c = &mut s.col_best[b.j as usize];
                if *c == NONE || b.sigma > s.blocks[*c as usize].sigma {
                    *c = x as u32;
                }
            }
            for (x, b) in s.blocks.iter().enumerate() {
                if s.row_best[b.i as usize] == x as u32 || s.col_best[b.j as usize] == x as u32 {
                    out.push((b.i, b.j, b.norm as f32));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Source parents, target parents, and `(a, b, w)` unit links.
    type Case = (Vec<u16>, Vec<u16>, Vec<(u16, u16, f32)>);

    /// Project with weights from a list of `(a, b, w)`.
    fn run(rule: Projection, sp: &[u16], tp: &[u16], links: &[(u16, u16, f32)]) -> Vec<ScoredLink> {
        let n_src = sp.last().map_or(0, |&x| x as usize + 1);
        let n_tgt = tp.last().map_or(0, |&x| x as usize + 1);
        let l: Vec<Link> = links.iter().map(|x| (x.0, x.1)).collect();
        let w = |a: usize, b: usize| {
            links
                .iter()
                .find(|x| x.0 as usize == a && x.1 as usize == b)
                .unwrap()
                .2
        };
        let mut out = Vec::new();
        project(
            rule,
            sp,
            tp,
            n_src,
            n_tgt,
            &l,
            w,
            &mut ProjectScratch::default(),
            &mut out,
        );
        out
    }

    fn pairs(v: &[ScoredLink]) -> Vec<(u16, u16)> {
        v.iter().map(|x| (x.0, x.1)).collect()
    }

    /// The compound fixture, computed by hand.
    ///
    /// English (source) words and units:
    ///   0 the → a0 · 1 software → a1 soft, a2 ware · 2 development → a3 · 3 started → a4 start, a5 ed
    /// Icelandic (target):
    ///   0 hugbúnaðarþróun → b0 hug, b1 búnað, b2 ar, b3 þróun · 1 hófst → b4
    /// Unit links (weights): soft–hug .30, soft–búnað .40, ware–búnað .50, development–þróun .60,
    /// the–ar .10 (spurious), start–hófst .70, ed–ar .05 (spurious).
    ///
    /// Word blocks, σ, σ̂ and coverage:
    ///   (0,0) the–hbþ          σ .10   σ̂ ½(.10/1 + .10/4)       = .0625    cov max(1, 1/4) = 1
    ///   (1,0) software–hbþ     σ 1.20  σ̂ ½((.4+.5)/2 + (.3+.5)/4) = .325   cov max(1, 2/4) = 1
    ///   (2,0) development–hbþ  σ .60   σ̂ ½(.6/1 + .6/4)          = .375   cov 1
    ///   (3,0) started–hbþ      σ .05   σ̂ ½(.05/2 + .05/4)        = .01875 cov max(1/2, 1/4) = .5
    ///   (3,1) started–hófst    σ .70   σ̂ ½(.7/2 + .7/1)          = .525   cov 1
    /// Max support: row maxima (0,0) (1,0) (2,0) (3,1); column maxima (1,0) (3,1).
    fn compound() -> Case {
        let sp = vec![0, 1, 1, 2, 3, 3];
        let tp = vec![0, 0, 0, 0, 1];
        let links = vec![
            (1, 0, 0.30),
            (1, 1, 0.40),
            (2, 1, 0.50),
            (3, 3, 0.60),
            (0, 2, 0.10),
            (4, 4, 0.70),
            (5, 2, 0.05),
        ];
        (sp, tp, links)
    }

    #[test]
    fn compound_fixture_every_rule() {
        let (sp, tp, l) = compound();
        let all = vec![(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)];
        let any = run(Projection::AnyLink, &sp, &tp, &l);
        assert_eq!(pairs(&any), all);
        let expect_scores = [0.0625, 0.325, 0.375, 0.01875, 0.525];
        for (x, e) in any.iter().zip(expect_scores) {
            assert!((x.2 - e).abs() < 1e-6, "{x:?} vs {e}");
        }
        assert_eq!(
            pairs(&run(Projection::MaxSupport, &sp, &tp, &l)),
            [(0, 0), (1, 0), (2, 0), (3, 1)]
        );
        assert_eq!(
            pairs(&run(Projection::NormSupport { tau: 0.05 }, &sp, &tp, &l)),
            [(0, 0), (1, 0), (2, 0), (3, 1)]
        );
        // τ = 0.1 also drops the article: the compound links to both English words.
        assert_eq!(
            pairs(&run(Projection::NormSupport { tau: 0.1 }, &sp, &tp, &l)),
            [(1, 0), (2, 0), (3, 1)]
        );
        assert_eq!(
            pairs(&run(Projection::Coverage { kappa: 0.5 }, &sp, &tp, &l)),
            all
        );
        assert_eq!(
            pairs(&run(Projection::Coverage { kappa: 0.75 }, &sp, &tp, &l)),
            [(0, 0), (1, 0), (2, 0), (3, 1)]
        );
    }

    #[test]
    fn no_links_and_unaligned_units() {
        assert!(run(Projection::AnyLink, &[0, 1], &[0], &[]).is_empty());
        // word 1 and target unit 1 stay unaligned
        let out = run(Projection::AnyLink, &[0, 1], &[0, 0], &[(0, 0, 0.5)]);
        assert_eq!(pairs(&out), [(0, 0)]);
        assert!((out[0].2 - 0.5 * (0.5 + 0.25)).abs() < 1e-7);
    }

    #[test]
    fn parses_and_prints() {
        for s in [
            "any-link",
            "max-support",
            "norm-support:0.1",
            "coverage:0.5",
        ] {
            assert_eq!(s.parse::<Projection>().unwrap().to_string(), s);
        }
        assert!("coverage:0".parse::<Projection>().is_err());
        assert!("coverage:1.5".parse::<Projection>().is_err());
        assert!("norm-support:-1".parse::<Projection>().is_err());
        assert!("norm-support:x".parse::<Projection>().is_err());
        assert!("best".parse::<Projection>().is_err());
    }

    /// A random pair: units per word on each side, and a random link set with weights.
    fn arb_case() -> impl Strategy<Value = Case> {
        let side = prop::collection::vec(1usize..4, 1..6).prop_map(|ns| {
            ns.iter()
                .enumerate()
                .flat_map(|(i, &n)| std::iter::repeat_n(i as u16, n))
                .collect::<Vec<u16>>()
        });
        (side.clone(), side).prop_flat_map(|(sp, tp)| {
            let (ls, lt) = (sp.len(), tp.len());
            let cells = prop::collection::vec(
                (
                    prop::bool::weighted(0.35),
                    prop::sample::select(vec![0.0f32, 0.05, 0.1, 0.2, 0.25, 0.5, 0.7, 1.0]),
                ),
                ls * lt,
            );
            (Just(sp), Just(tp), cells).prop_map(move |(sp, tp, cells)| {
                let mut links = Vec::new();
                for (k, (on, w)) in cells.into_iter().enumerate() {
                    if on {
                        links.push(((k / lt) as u16, (k % lt) as u16, w));
                    }
                }
                (sp, tp, links)
            })
        })
    }

    fn rules() -> [Projection; 6] {
        [
            Projection::AnyLink,
            Projection::MaxSupport,
            Projection::NormSupport { tau: 0.0 },
            Projection::NormSupport { tau: 0.2 },
            Projection::Coverage { kappa: 0.5 },
            Projection::Coverage { kappa: 1.0 },
        ]
    }

    /// Replace every unit of source word `word` by `k` copies with the same links and weights.
    fn replicate(
        sp: &[u16],
        links: &[(u16, u16, f32)],
        word: u16,
        k: usize,
    ) -> (Vec<u16>, Vec<(u16, u16, f32)>) {
        let mut new_sp = Vec::new();
        let mut map: Vec<Vec<u16>> = Vec::new();
        for &p in sp {
            let copies = if p == word { k } else { 1 };
            map.push((0..copies).map(|c| (new_sp.len() + c) as u16).collect());
            new_sp.extend(std::iter::repeat_n(p, copies));
        }
        let mut new_links = Vec::new();
        for &(a, b, w) in links {
            for &a2 in &map[a as usize] {
                new_links.push((a2, b, w));
            }
        }
        (new_sp, new_links)
    }

    proptest! {
        /// no duplicates, sorted, in range; any-link ⊇ every other rule;
        /// transposing the input transposes the output exactly.
        #[test]
        fn projection_properties((sp, tp, links) in arb_case()) {
            let any = pairs(&run(Projection::AnyLink, &sp, &tp, &links));
            for rule in rules() {
                let out = run(rule, &sp, &tp, &links);
                let p = pairs(&out);
                prop_assert!(p.windows(2).all(|w| w[0] < w[1]), "sorted, no duplicates");
                prop_assert!(p.iter().all(|x| any.binary_search(x).is_ok()), "subset of any-link");
                for x in &out {
                    prop_assert!(x.2 >= 0.0 && x.2 <= 1.0 + 1e-6);
                }
                let tl: Vec<(u16, u16, f32)> = links.iter().map(|&(a, b, w)| (b, a, w)).collect();
                let mut back: Vec<ScoredLink> =
                    run(rule, &tp, &sp, &tl).into_iter().map(|(j, i, w)| (i, j, w)).collect();
                back.sort_by_key(|x| (x.0, x.1));
                prop_assert_eq!(&back, &out, "swapping sides commutes ({})", rule);
            }
        }

        /// The length-bias property: replacing every unit of a word by k
        /// identical copies (same links, same weights) does not raise its normalised support or
        /// coverage, so it never adds a link under those rules. For a one-unit word split into
        /// two copies the scores are bitwise unchanged.
        #[test]
        fn length_bias((sp, tp, links) in arb_case(), word in 0u16..6, k in 2usize..4) {
            let n_src = *sp.last().unwrap() + 1;
            let word = word % n_src;
            let (sp2, links2) = replicate(&sp, &links, word, k);
            let before = run(Projection::AnyLink, &sp, &tp, &links);
            let after = run(Projection::AnyLink, &sp2, &tp, &links2);
            prop_assert_eq!(pairs(&before), pairs(&after));
            let one_unit = sp.iter().filter(|&&p| p == word).count() == 1 && k == 2;
            for (x, y) in before.iter().zip(&after) {
                prop_assert!(y.2 <= x.2 * (1.0 + 1e-6) + 1e-9, "σ̂ raised: {x:?} -> {y:?}");
                if one_unit {
                    prop_assert_eq!(x.2, y.2);
                }
            }
            for rule in [
                Projection::NormSupport { tau: 0.2 },
                Projection::Coverage { kappa: 0.5 },
                Projection::Coverage { kappa: 1.0 },
            ] {
                let a = pairs(&run(rule, &sp, &tp, &links));
                let b = pairs(&run(rule, &sp2, &tp, &links2));
                prop_assert!(b.iter().all(|x| a.contains(x)), "{rule} gained a link");
            }
        }
    }

    /// Max support is not length-invariant: replicating a word's units can win it a column.
    #[test]
    fn max_support_is_length_biased() {
        // source words 0 and 1 (one unit each), target words 0 and 1 (one unit each)
        let (sp, tp) = (vec![0u16, 1], vec![0u16, 1]);
        let links = vec![(0, 0, 0.6), (1, 0, 0.4), (1, 1, 0.9)];
        assert_eq!(
            pairs(&run(Projection::MaxSupport, &sp, &tp, &links)),
            [(0, 0), (1, 1)]
        );
        // word 1 as two copies: σ(1,0) = 0.8 now wins column 0
        let (sp2, links2) = replicate(&sp, &links, 1, 2);
        assert_eq!(
            pairs(&run(Projection::MaxSupport, &sp2, &tp, &links2)),
            [(0, 0), (1, 0), (1, 1)]
        );
        // normalised support is unchanged by the same split
        let a = run(Projection::AnyLink, &sp, &tp, &links);
        let b = run(Projection::AnyLink, &sp2, &tp, &links2);
        assert_eq!(a, b);
    }
}
