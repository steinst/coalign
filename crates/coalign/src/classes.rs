//! Word classes: Brown-style exchange clustering of one
//! language's word types on bigram counts, and the class-pair link rate that lets rare word
//! pairs borrow strength from their class pair ([`ClassPairs`], the `cls:W` fitness term).
//!
//! The clustering maximises the class-bigram log-likelihood in the form of Kneser and Ney
//! (1993): `F = Σ_{a,b} N(a,b) ln N(a,b) − Σ_a NL(a) ln NL(a) − Σ_b NR(b) ln NR(b)`, where
//! `N(a, b)` counts bigrams whose first word is in class `a` and second in `b`, `NL(a)` is the
//! row sum (class `a` as predecessor) and `NR(b)` the column sum. Bigrams of a word with itself
//! are left out (they would make a move's gain depend on itself twice). Words are visited in
//! order of decreasing frequency; each moves to the class with the largest gain (ties: stay,
//! else the lowest class). Initial classes are the frequency rank modulo `k`. Everything is
//! sequential integer and f64 arithmetic in a fixed order, so the result does not depend on the
//! thread count; the bigram counts are collected by a parallel sort of integer keys, which is
//! deterministic too.

use rayon::prelude::*;

/// Bigram counts of one language: `(first, second, count)`, sorted, without self-bigrams.
pub fn bigrams<'a>(n: usize, sentence: impl Fn(usize) -> &'a [u32] + Sync) -> Vec<(u32, u32, u32)> {
    let mut keys: Vec<u64> = (0..n)
        .into_par_iter()
        .flat_map_iter(|p| {
            let s = sentence(p);
            s.windows(2)
                .filter(|w| w[0] != w[1])
                .map(|w| ((w[0] as u64) << 32) | w[1] as u64)
                .collect::<Vec<u64>>()
        })
        .collect();
    keys.par_sort_unstable();
    let mut out: Vec<(u32, u32, u32)> = Vec::new();
    for k in keys {
        let (u, v) = ((k >> 32) as u32, k as u32);
        match out.last_mut() {
            Some((a, b, c)) if *a == u && *b == v => *c += 1,
            _ => out.push((u, v, 1)),
        }
    }
    out
}

fn xlnx(x: i64) -> f64 {
    if x <= 0 {
        0.0
    } else {
        let x = x as f64;
        x * x.ln()
    }
}

/// The class-bigram state of [`exchange`].
struct State {
    k: usize,
    n: Vec<i64>,
    nl: Vec<i64>,
    nr: Vec<i64>,
}

impl State {
    fn objective(&self) -> f64 {
        let mut f = 0.0;
        for &x in &self.n {
            f += xlnx(x);
        }
        for &x in &self.nl {
            f -= xlnx(x);
        }
        for &x in &self.nr {
            f -= xlnx(x);
        }
        f
    }
}

/// Exchange clustering of `n_types` word types into `k` classes over the bigram counts
/// `bigrams` (as [`bigrams`] returns them), visiting words in order of decreasing `freq`
/// (ties: lower id first), for at most `iters` passes (fewer when a pass moves no word).
/// Returns the class of every type and the objective after each pass (non-decreasing).
pub fn exchange(
    n_types: usize,
    freq: &[u64],
    bigrams: &[(u32, u32, u32)],
    k: usize,
    iters: usize,
) -> (Vec<u32>, Vec<f64>) {
    assert!(k >= 1);
    // CSR of right neighbours (from bigrams sorted by first) and left neighbours.
    let mut r_off = vec![0usize; n_types + 1];
    let mut l_off = vec![0usize; n_types + 1];
    for &(u, v, _) in bigrams {
        r_off[u as usize + 1] += 1;
        l_off[v as usize + 1] += 1;
    }
    for t in 0..n_types {
        r_off[t + 1] += r_off[t];
        l_off[t + 1] += l_off[t];
    }
    let mut r_to = vec![(0u32, 0u32); bigrams.len()];
    let mut l_to = vec![(0u32, 0u32); bigrams.len()];
    {
        let (mut rf, mut lf) = (r_off.clone(), l_off.clone());
        for &(u, v, c) in bigrams {
            r_to[rf[u as usize]] = (v, c);
            rf[u as usize] += 1;
            l_to[lf[v as usize]] = (u, c);
            lf[v as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n_types as u32).collect();
    let fq = |t: u32| freq.get(t as usize).copied().unwrap_or(0);
    order.sort_by(|&a, &b| fq(b).cmp(&fq(a)).then(a.cmp(&b)));
    let mut class = vec![0u32; n_types];
    for (rank, &t) in order.iter().enumerate() {
        class[t as usize] = (rank % k) as u32;
    }
    let mut st = State {
        k,
        n: vec![0; k * k],
        nl: vec![0; k],
        nr: vec![0; k],
    };
    for &(u, v, c) in bigrams {
        let (a, b) = (class[u as usize] as usize, class[v as usize] as usize);
        st.n[a * k + b] += c as i64;
        st.nl[a] += c as i64;
        st.nr[b] += c as i64;
    }
    let mut history = vec![st.objective()];
    // Per-word class histograms (dense, with a touched list).
    let (mut rh, mut lh) = (vec![0i64; k], vec![0i64; k]);
    let (mut rt, mut lt): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for _ in 0..iters {
        let mut moved = 0usize;
        for &w in &order {
            let w = w as usize;
            let (rs, ls) = (&r_to[r_off[w]..r_off[w + 1]], &l_to[l_off[w]..l_off[w + 1]]);
            if rs.is_empty() && ls.is_empty() {
                continue;
            }
            for &(v, c) in rs {
                let b = class[v as usize] as usize;
                if rh[b] == 0 {
                    rt.push(b);
                }
                rh[b] += c as i64;
            }
            for &(u, c) in ls {
                let b = class[u as usize] as usize;
                if lh[b] == 0 {
                    lt.push(b);
                }
                lh[b] += c as i64;
            }
            rt.sort_unstable();
            lt.sort_unstable();
            let n_l: i64 = rt.iter().map(|&c| rh[c]).sum();
            let n_r: i64 = lt.iter().map(|&c| lh[c]).sum();
            let a = class[w] as usize;
            // remove w from a
            for &c in &rt {
                st.n[a * k + c] -= rh[c];
            }
            for &c in &lt {
                st.n[c * k + a] -= lh[c];
            }
            st.nl[a] -= n_l;
            st.nr[a] -= n_r;
            // gain of adding w to b
            let gain = |st: &State, b: usize| -> f64 {
                let kk = st.k;
                let mut g = 0.0;
                for &c in &rt {
                    if c != b {
                        let x = st.n[b * kk + c];
                        g += xlnx(x + rh[c]) - xlnx(x);
                    }
                }
                for &c in &lt {
                    if c != b {
                        let x = st.n[c * kk + b];
                        g += xlnx(x + lh[c]) - xlnx(x);
                    }
                }
                let x = st.n[b * kk + b];
                g += xlnx(x + rh[b] + lh[b]) - xlnx(x);
                g -= xlnx(st.nl[b] + n_l) - xlnx(st.nl[b]);
                g -= xlnx(st.nr[b] + n_r) - xlnx(st.nr[b]);
                g
            };
            let mut best = a;
            let mut best_g = gain(&st, a);
            for b in 0..k {
                if b == a {
                    continue;
                }
                let g = gain(&st, b);
                if g > best_g {
                    best = b;
                    best_g = g;
                }
            }
            // add w to best (the diagonal cell gets both its right and left bigrams)
            for &c in &rt {
                st.n[best * k + c] += rh[c];
            }
            for &c in &lt {
                // (u, w) with u in class c: cell (c, best); u in `best` itself after the
                // move only if c == best, which is the same cell either way.
                st.n[c * k + best] += lh[c];
            }
            st.nl[best] += n_l;
            st.nr[best] += n_r;
            if best != a {
                class[w] = best as u32;
                moved += 1;
            }
            for &c in &rt {
                rh[c] = 0;
            }
            for &c in &lt {
                lh[c] = 0;
            }
            rt.clear();
            lt.clear();
        }
        history.push(st.objective());
        if moved == 0 {
            break;
        }
    }
    (class, history)
}

/// The class-pair link rate: `links(a, b) / cooc(a, b)`, where `cooc` counts the token pairs of
/// the corpus whose source word is in class `a` and target word in `b` (over every sentence
/// pair) and `links` the links among them. Integer counts summed in any order, so the same at
/// any thread count; symmetric under swapping the sides (the table transposes).
#[derive(Clone, Debug, PartialEq)]
pub struct ClassPairs {
    pub src_class: Vec<u32>,
    pub tgt_class: Vec<u32>,
    pub ks: usize,
    pub kt: usize,
    pub rate: Vec<f32>,
}

impl ClassPairs {
    /// Learn from `n` sentence pairs and their links (`links(p)`, sorted or not).
    pub fn learn<'a, P, L>(
        src_class: Vec<u32>,
        tgt_class: Vec<u32>,
        n: usize,
        pair: P,
        links: L,
    ) -> ClassPairs
    where
        P: Fn(usize) -> (&'a [u32], &'a [u32]) + Sync,
        L: Fn(usize) -> Vec<(u32, u32)> + Sync,
    {
        let ks = src_class
            .iter()
            .copied()
            .max()
            .map_or(1, |x| x as usize + 1);
        let kt = tgt_class
            .iter()
            .copied()
            .max()
            .map_or(1, |x| x as usize + 1);
        let cls = |v: &[u32], w: u32, k: usize| v.get(w as usize).map_or(k - 1, |&c| c as usize);
        let (cooc, link) = (0..n)
            .into_par_iter()
            .fold(
                || (vec![0u64; ks * kt], vec![0u64; ks * kt]),
                |(mut co, mut li), p| {
                    let (s, t) = pair(p);
                    let hist = |ws: &[u32], v: &[u32], k: usize| {
                        let mut h: Vec<usize> = ws.iter().map(|&w| cls(v, w, k)).collect();
                        h.sort_unstable();
                        let mut out: Vec<(usize, u64)> = Vec::new();
                        for c in h {
                            match out.last_mut() {
                                Some((x, n)) if *x == c => *n += 1,
                                _ => out.push((c, 1)),
                            }
                        }
                        out
                    };
                    let ht = hist(t, &tgt_class, kt);
                    for (a, x) in hist(s, &src_class, ks) {
                        for &(b, y) in &ht {
                            co[a * kt + b] += x * y;
                        }
                    }
                    for (i, j) in links(p) {
                        let a = cls(&src_class, s[i as usize], ks);
                        let b = cls(&tgt_class, t[j as usize], kt);
                        li[a * kt + b] += 1;
                    }
                    (co, li)
                },
            )
            .reduce(
                || (vec![0u64; ks * kt], vec![0u64; ks * kt]),
                |(mut a, mut b), (c, d)| {
                    for (x, y) in a.iter_mut().zip(c) {
                        *x += y;
                    }
                    for (x, y) in b.iter_mut().zip(d) {
                        *x += y;
                    }
                    (a, b)
                },
            );
        let rate = cooc
            .iter()
            .zip(&link)
            .map(|(&c, &l)| {
                if c == 0 {
                    0.0
                } else {
                    (l as f64 / c as f64) as f32
                }
            })
            .collect();
        ClassPairs {
            src_class,
            tgt_class,
            ks,
            kt,
            rate,
        }
    }

    /// The rate of the class pair of `(e, f)` (an unknown type is in the last class).
    pub fn rate(&self, e: u32, f: u32) -> f32 {
        let a = self
            .src_class
            .get(e as usize)
            .map_or(self.ks - 1, |&c| c as usize);
        let b = self
            .tgt_class
            .get(f as usize)
            .map_or(self.kt - 1, |&c| c as usize);
        self.rate[a * self.kt + b]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bigram_counts() {
        let s = [vec![0u32, 1, 1, 2], vec![0, 1]];
        let b = bigrams(2, |p| &s[p][..]);
        assert_eq!(b, vec![(0, 1, 2), (1, 2, 1)]);
    }

    /// Two word groups that only follow each other (a b a b …): two classes separate them,
    /// from an initialisation that mixes them, and the objective never falls.
    #[test]
    fn exchange_separates_alternating_groups() {
        // a-words 0..4, b-words 4..8
        let mut x: u64 = 7;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let mut sents = Vec::new();
        for _ in 0..300 {
            let len = 2 + next(8) as usize;
            let s: Vec<u32> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        next(4) as u32
                    } else {
                        4 + next(4) as u32
                    }
                })
                .collect();
            sents.push(s);
        }
        let b = bigrams(sents.len(), |p| &sents[p][..]);
        let mut freq = vec![0u64; 8];
        for s in &sents {
            for &w in s {
                freq[w as usize] += 1;
            }
        }
        let (class, hist) = exchange(8, &freq, &b, 2, 10);
        for w in hist.windows(2) {
            assert!(w[1] >= w[0] - 1e-9, "{hist:?}");
        }
        let a = class[0];
        assert!(class[..4].iter().all(|&c| c == a), "{class:?}");
        assert!(class[4..].iter().all(|&c| c != a), "{class:?}");
    }

    /// The objective kept incrementally equals the one recomputed from the final classes.
    #[test]
    fn exchange_objective_matches_recount() {
        let mut x: u64 = 3;
        let mut next = |m: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        let sents: Vec<Vec<u32>> = (0..200)
            .map(|_| {
                (0..1 + next(10))
                    .map(|_| (next(6) * next(6)) as u32)
                    .collect()
            })
            .collect();
        let b = bigrams(sents.len(), |p| &sents[p][..]);
        let freq: Vec<u64> = (0..36)
            .map(|t| sents.iter().flatten().filter(|&&w| w == t).count() as u64)
            .collect();
        let k = 5;
        let (class, hist) = exchange(36, &freq, &b, k, 6);
        let mut st = State {
            k,
            n: vec![0; k * k],
            nl: vec![0; k],
            nr: vec![0; k],
        };
        for &(u, v, c) in &b {
            let (a, bb) = (class[u as usize] as usize, class[v as usize] as usize);
            st.n[a * k + bb] += c as i64;
            st.nl[a] += c as i64;
            st.nr[bb] += c as i64;
        }
        let last = *hist.last().unwrap();
        assert!((st.objective() - last).abs() < 1e-6 * last.abs().max(1.0));
        for w in hist.windows(2) {
            assert!(w[1] >= w[0] - 1e-9, "{hist:?}");
        }
    }

    #[test]
    fn class_pairs_by_hand_and_swapped() {
        // classes: src 0,1 → 0; 2 → 1. tgt 5 → 0; 6 → 1.
        let sc = vec![0, 0, 1];
        let tc = vec![0, 0, 0, 0, 0, 0, 1];
        let src = [vec![0u32, 2], vec![1u32]];
        let tgt = [vec![5u32, 6], vec![6u32]];
        let links = [vec![(0u32, 0u32), (1, 1)], vec![(0, 0)]];
        let cp = ClassPairs::learn(
            sc.clone(),
            tc.clone(),
            2,
            |p| (&src[p][..], &tgt[p][..]),
            |p| links[p].clone(),
        );
        // cooc: (0,0) 1, (0,1) 1 + 1, (1,0) 1, (1,1) 1; links (0,0) 1, (1,1) 1, (0,1) 1.
        assert_eq!(cp.rate(0, 5), 1.0);
        assert_eq!(cp.rate(1, 6), 0.5);
        assert_eq!(cp.rate(2, 5), 0.0);
        assert_eq!(cp.rate(2, 6), 1.0);
        let sw = ClassPairs::learn(
            tc,
            sc,
            2,
            |p| (&tgt[p][..], &src[p][..]),
            |p| links[p].iter().map(|&(i, j)| (j, i)).collect(),
        );
        for e in 0..3u32 {
            for f in 4..7u32 {
                assert_eq!(cp.rate(e, f), sw.rate(f, e));
            }
        }
    }
}
