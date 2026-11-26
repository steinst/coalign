//! Contingency tables and association metrics.
//!
//! All logarithms are natural.
//!
//! **Numerics.** `N·MI` is the Kullback–Leibler divergence between the observed counts `n_ab`
//! and the counts expected under independence, `E_ab = n_a· · n_·b / N`. Because both sum to `N`,
//! it can be written as a sum of non-negative terms,
//!
//! ```text
//! N·MI = Σ_ab [ n_ab·ln(n_ab/E_ab) − n_ab + E_ab ] = Σ_ab E_ab · h(x_ab),
//! h(x) = (1+x)·ln(1+x) − x ≥ 0,     x_ab = (n_ab − E_ab)/E_ab = ±Δ / (n_a· · n_·b),
//! ```
//!
//! with `Δ = n11·n00 − n10·n01` computed exactly in `i128` (plus sign for the diagonal cells).
//! Nothing cancels: the textbook sum adds four terms of size ~Δ that cancel to ~Δ², which loses
//! every digit near independence on large corpora. `h` uses its Taylor series for small `|x|`,
//! and `h(−1) = 1` covers empty cells (`0·ln 0 = 0`) without a special case.

use std::fmt;
use std::str::FromStr;

/// The 2×2 table of a source type `s` and a target type `t` over `N` sentence pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Contingency {
    /// Pairs containing both.
    pub n11: u64,
    /// Pairs containing `s` but not `t`.
    pub n10: u64,
    /// Pairs containing `t` but not `s`.
    pub n01: u64,
    /// Pairs containing neither.
    pub n00: u64,
}

/// Counts that cannot form a contingency table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidCounts {
    pub c_st: u64,
    pub c_s: u64,
    pub c_t: u64,
    pub n: u64,
}

impl fmt::Display for InvalidCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "inconsistent counts: c_st={} c_s={} c_t={} N={}",
            self.c_st, self.c_s, self.c_t, self.n
        )
    }
}

impl std::error::Error for InvalidCounts {}

impl Contingency {
    /// The table from joint count `c_st`, marginals `c_s`, `c_t` and total `n`.
    pub fn from_counts(c_st: u64, c_s: u64, c_t: u64, n: u64) -> Result<Self, InvalidCounts> {
        let bad = InvalidCounts { c_st, c_s, c_t, n };
        if c_st > c_s || c_st > c_t || c_s > n || c_t > n {
            return Err(bad);
        }
        // n00 = n - c_s - c_t + c_st >= 0
        let n00 = (n + c_st).checked_sub(c_s + c_t).ok_or(bad)?;
        Ok(Contingency {
            n11: c_st,
            n10: c_s - c_st,
            n01: c_t - c_st,
            n00,
        })
    }

    /// Total `N`.
    pub fn n(&self) -> u64 {
        self.n11 + self.n10 + self.n01 + self.n00
    }

    /// `c_s = n11 + n10`.
    pub fn c_s(&self) -> u64 {
        self.n11 + self.n10
    }

    /// `c_t = n11 + n01`.
    pub fn c_t(&self) -> u64 {
        self.n11 + self.n01
    }

    /// `Δ = n11·n00 − n10·n01`, exactly. Positive for positive association.
    pub fn delta(&self) -> i128 {
        self.n11 as i128 * self.n00 as i128 - self.n10 as i128 * self.n01 as i128
    }

    /// Whether `p(s,t) > p(s)·p(t)`, i.e. `Δ > 0` (Moore 2005's filter).
    pub fn is_positive(&self) -> bool {
        self.delta() > 0
    }

    /// The same table with source and target exchanged.
    pub fn transposed(&self) -> Self {
        Contingency {
            n10: self.n01,
            n01: self.n10,
            ..*self
        }
    }
}

/// `h(x) = (1+x)·ln(1+x) − x` for `x ≥ −1`, accurate also for tiny `|x|`.
#[inline]
fn h(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        // Σ_{k≥2} (−1)^k x^k / (k(k−1)); five terms give < 1e-18 relative error here.
        let x2 = x * x;
        x2 * (0.5 - x / 6.0 + x2 / 12.0 - x2 * x / 20.0 + x2 * x2 / 30.0)
    } else if x == -1.0 {
        1.0
    } else {
        (1.0 + x) * x.ln_1p() - x
    }
}

/// `E · h(x)` for one cell with marginals `row`, `col` (0 if a marginal is 0: then the cell
/// is empty and expected to be empty).
#[inline]
fn cell_term(row: u64, col: u64, n: f64, signed_delta: f64) -> f64 {
    if row == 0 || col == 0 {
        return 0.0;
    }
    let rc = row as f64 * col as f64;
    (rc / n) * h(signed_delta / rc)
}

/// `N · MI` in nats: the log-likelihood-ratio statistic as Moore (2004, 2005) and Kobdani et
/// al. (2009, eq. 5) define it. Dunning's G² is twice this. Never negative.
pub fn llr(c: &Contingency) -> f64 {
    let n = c.n();
    if n == 0 {
        return 0.0;
    }
    let (n, d) = (n as f64, c.delta() as f64);
    let (r1, r0) = (c.c_s(), c.n01 + c.n00);
    let (k1, k0) = (c.c_t(), c.n10 + c.n00);
    cell_term(r1, k1, n, d)
        + cell_term(r1, k0, n, -d)
        + cell_term(r0, k1, n, -d)
        + cell_term(r0, k0, n, d)
}

/// Expected mutual information of the two occurrence events, in nats (Kobdani et al. 2009,
/// eq. 6, which uses log2: divide by `ln 2` to compare). Never negative, also for negatively
/// associated pairs.
pub fn mi(c: &Contingency) -> f64 {
    let n = c.n();
    if n == 0 {
        return 0.0;
    }
    llr(c) / n as f64
}

/// Dunning's G² = `2 · N · MI`.
pub fn g2(c: &Contingency) -> f64 {
    2.0 * llr(c)
}

/// Dice coefficient `2·n11 / (c_s + c_t)` over sentence counts; 0 if both are 0.
pub fn dice(c: &Contingency) -> f64 {
    let d = c.c_s() + c.c_t();
    if d == 0 {
        0.0
    } else {
        2.0 * c.n11 as f64 / d as f64
    }
}

/// Pointwise mutual information `ln(n11·N / (c_s·c_t))`; `None` when `n11 = 0`.
pub fn pmi(c: &Contingency) -> Option<f64> {
    (c.n11 > 0).then(|| (c.delta() as f64 / (c.c_s() as f64 * c.c_t() as f64)).ln_1p())
}

/// `max(0, PMI)`, 0 when `n11 = 0`.
pub fn ppmi(c: &Contingency) -> f64 {
    pmi(c).map_or(0.0, |v| v.max(0.0))
}

/// PMI with additive smoothing `k` (experiment E3), clipped at 0:
/// `max(0, ln((n11 + k)·N / ((c_s + k)(c_t + k))))`, 0 when `n11 = 0`. `k = 0` is PPMI.
/// Larger `k` pulls rare pairs down more than frequent ones (a perfectly associated hapax pair
/// scores `ln(N / (1 + k))`, one seen together 1000 times `ln(N / (1000 + k))`): the gap
/// narrows but never reverses for perfectly associated pairs.
pub fn ppmi_smoothed(c: &Contingency, k: f64) -> f64 {
    if c.n11 == 0 {
        return 0.0;
    }
    let v = (c.n11 as f64 + k).ln() + (c.n() as f64).ln()
        - (c.c_s() as f64 + k).ln()
        - (c.c_t() as f64 + k).ln();
    v.max(0.0)
}

/// Interchangeable lexical association metrics. All scores are non-negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Expected mutual information, unfiltered (the faithful 2D-Linking baseline).
    Mi,
    /// MI, zero for pairs that are not positively associated.
    MiPos,
    /// Dice coefficient.
    Dice,
    /// Positive PMI.
    Ppmi,
    /// `N · MI`, zero for pairs that are not positively associated (Moore 2005's LLR).
    LlrPos,
    /// PPMI with additive smoothing `k` ([`ppmi_smoothed`]; `ppmi-s:K` on the command line,
    /// `K` a whole number). Not in [`Metric::ALL`]: an E3 arm, not a default.
    PpmiSmoothed(u32),
}

impl Metric {
    /// All metrics, in a fixed order.
    pub const ALL: [Metric; 5] = [
        Metric::Mi,
        Metric::MiPos,
        Metric::Dice,
        Metric::Ppmi,
        Metric::LlrPos,
    ];

    /// The score of one table.
    pub fn score(self, c: &Contingency) -> f64 {
        match self {
            Metric::Mi => mi(c),
            Metric::MiPos => {
                if c.is_positive() {
                    mi(c)
                } else {
                    0.0
                }
            }
            Metric::Dice => dice(c),
            Metric::Ppmi => ppmi(c),
            Metric::PpmiSmoothed(k) => ppmi_smoothed(c, k as f64),
            Metric::LlrPos => {
                if c.is_positive() {
                    llr(c)
                } else {
                    0.0
                }
            }
        }
    }

    /// Whether the metric is defined on counts made in `mode`: all need
    /// `Binary` counts, except Dice, which is token Dice on `Frequency` counts.
    pub fn supports(self, mode: crate::cooc::CountMode) -> bool {
        use crate::cooc::CountMode;
        match mode {
            CountMode::Binary => true,
            CountMode::Frequency => self == Metric::Dice,
            CountMode::MaxOccurrence => false,
        }
    }

    /// Name used in configuration and on the command line.
    pub fn name(self) -> String {
        match self {
            Metric::Mi => "mi".into(),
            Metric::MiPos => "mi-pos".into(),
            Metric::Dice => "dice".into(),
            Metric::Ppmi => "ppmi".into(),
            Metric::LlrPos => "llr-pos".into(),
            Metric::PpmiSmoothed(k) => format!("ppmi-s:{k}"),
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

impl FromStr for Metric {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        if let Some(k) = s.strip_prefix("ppmi-s:") {
            return k
                .parse::<u32>()
                .map(Metric::PpmiSmoothed)
                .map_err(|_| format!("ppmi-s:K needs a whole number K >= 0, got {k:?}"));
        }
        Metric::ALL
            .into_iter()
            .find(|m| m.name() == s)
            .ok_or_else(|| {
                let names: Vec<_> = Metric::ALL.iter().map(|m| m.name()).collect();
                format!(
                    "unknown metric {s:?} (expected one of {} or ppmi-s:K)",
                    names.join(", ")
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn t(c_st: u64, c_s: u64, c_t: u64, n: u64) -> Contingency {
        Contingency::from_counts(c_st, c_s, c_t, n).unwrap()
    }

    /// The textbook formula, term by term with plain logarithms.
    fn mi_naive(c: &Contingency) -> f64 {
        let n = c.n() as f64;
        let cells = [
            (c.n11, c.c_s(), c.c_t()),
            (c.n10, c.c_s(), c.n10 + c.n00),
            (c.n01, c.n01 + c.n00, c.c_t()),
            (c.n00, c.n01 + c.n00, c.n10 + c.n00),
        ];
        cells
            .iter()
            .filter(|(nab, _, _)| *nab > 0)
            .map(|&(nab, r, k)| {
                let p = nab as f64 / n;
                p * (p / ((r as f64 / n) * (k as f64 / n))).ln()
            })
            .sum()
    }

    #[test]
    fn contingency_cells() {
        let c = t(3, 5, 4, 10);
        assert_eq!((c.n11, c.n10, c.n01, c.n00), (3, 2, 1, 4));
        assert_eq!(c.n(), 10);
        assert_eq!(c.delta(), 3 * 4 - 2);
    }

    #[test]
    fn inconsistent_counts_are_rejected() {
        assert!(Contingency::from_counts(3, 2, 5, 10).is_err()); // c_st > c_s
        assert!(Contingency::from_counts(0, 6, 6, 10).is_err()); // n00 < 0
        assert!(Contingency::from_counts(1, 11, 1, 10).is_err()); // c_s > N
        assert!(Contingency::from_counts(0, 0, 0, 0).is_ok());
    }

    #[test]
    fn hand_computed_values() {
        // Perfect association in 4 pairs: s and t occur together in 2, neither in 2.
        let c = t(2, 2, 2, 4);
        assert!((mi(&c) - std::f64::consts::LN_2).abs() < 1e-15);
        assert!((llr(&c) - 4.0 * std::f64::consts::LN_2).abs() < 1e-14);
        assert!((g2(&c) - 8.0 * std::f64::consts::LN_2).abs() < 1e-14);
        assert_eq!(dice(&c), 1.0);
        assert!((pmi(&c).unwrap() - std::f64::consts::LN_2).abs() < 1e-15);
        // Independence: n11·n00 = n10·n01.
        let ind = t(1, 2, 2, 4);
        assert_eq!(ind.delta(), 0);
        assert_eq!(mi(&ind), 0.0);
        assert_eq!(pmi(&ind), Some(0.0));
        // Never co-occur.
        let neg = t(0, 2, 2, 4);
        assert_eq!(pmi(&neg), None);
        assert_eq!(ppmi(&neg), 0.0);
        assert!(
            mi(&neg) > 0.0,
            "MI is positive for negative association too"
        );
        assert_eq!(Metric::MiPos.score(&neg), 0.0);
        assert_eq!(Metric::LlrPos.score(&neg), 0.0);
    }

    #[test]
    fn degenerate_tables() {
        // s in every pair: no information.
        assert_eq!(mi(&t(3, 10, 3, 10)), 0.0);
        // empty corpus
        assert_eq!(mi(&t(0, 0, 0, 0)), 0.0);
        assert_eq!(dice(&t(0, 0, 0, 0)), 0.0);
        // one pair
        assert_eq!(mi(&t(1, 1, 1, 1)), 0.0);
    }

    #[test]
    fn near_independence_is_precise() {
        // Near independence MI ≈ φ²/2 with φ² = Δ² / (c_s·c_t·(N−c_s)·(N−c_t)). With N = 4e9
        // and |Δ| = 1, MI ≈ 3e-38, while the textbook terms are ~1e-10 each.
        let n = 4_000_000_000u64;
        let c = t(1_000_000_001, 2_000_000_001, 2_000_000_001, n);
        assert_eq!(c.delta(), -1);
        let phi2 =
            1.0 / (c.c_s() as f64 * c.c_t() as f64 * (n - c.c_s()) as f64 * (n - c.c_t()) as f64);
        let rel = (mi(&c) - phi2 / 2.0).abs() / (phi2 / 2.0);
        assert!(rel < 1e-6, "relative error {rel}");
        // A rare pair in a large corpus: one co-occurrence, both words seen twice.
        let c = t(1, 2, 2, 1_000_000);
        let rel = (mi(&c) - mi_naive(&c)).abs() / mi(&c);
        assert!(rel < 1e-6, "relative error {rel}");
    }

    #[test]
    fn h_series_matches_closed_form_at_the_switch() {
        for x in [9.99e-4, -9.99e-4] {
            let closed = (1.0 + x) * f64::ln_1p(x) - x;
            assert!((h(x) - closed).abs() <= 1e-9 * closed, "{x}");
        }
        assert_eq!(h(0.0), 0.0);
        assert_eq!(h(-1.0), 1.0);
    }

    #[test]
    fn metric_names_round_trip() {
        for m in Metric::ALL {
            assert_eq!(m.name().parse::<Metric>().unwrap(), m);
        }
        assert!("pmi".parse::<Metric>().is_err());
        assert_eq!("ppmi-s:10".parse::<Metric>(), Ok(Metric::PpmiSmoothed(10)));
        assert_eq!(Metric::PpmiSmoothed(10).name(), "ppmi-s:10");
        assert!("ppmi-s:x".parse::<Metric>().is_err());
        assert!("ppmi-s:-1".parse::<Metric>().is_err());
    }

    #[test]
    fn smoothed_ppmi_hand_computed() {
        // n11 = 2, c_s = 4, c_t = 2, N = 8: PMI = ln(2·8/8) = ln 2.
        let c = t(2, 4, 2, 8);
        assert!((ppmi_smoothed(&c, 0.0) - ppmi(&c)).abs() < 1e-15);
        // k = 1: ln(3·8 / (5·3)) = ln 1.6
        assert!((ppmi_smoothed(&c, 1.0) - 1.6f64.ln()).abs() < 1e-15);
        // clipped at 0, and 0 without co-occurrence
        assert_eq!(ppmi_smoothed(&t(1, 4, 4, 8), 0.0), 0.0);
        assert_eq!(ppmi_smoothed(&t(0, 4, 2, 8), 5.0), 0.0);
        // Smoothing lowers a perfect hapax pair by ln(1 + k) and a perfect pair seen 1000
        // times by only ln(1 + k/1000): the gap narrows, but the hapax stays ahead.
        let (hapax, freq) = (t(1, 1, 1, 100_000), t(1000, 1000, 1000, 100_000));
        let gap = |k: f64| ppmi_smoothed(&hapax, k) - ppmi_smoothed(&freq, k);
        assert!((gap(0.0) - 1000f64.ln()).abs() < 1e-12);
        assert!((gap(100.0) - (1100f64 / 101.0).ln()).abs() < 1e-12);
        assert!(gap(100.0) > 0.0 && gap(100.0) < gap(10.0) && gap(10.0) < gap(0.0));
    }

    fn table() -> impl Strategy<Value = Contingency> {
        (1u64..5000, 0u64..5000, 0u64..5000, 0u64..5000).prop_map(|(a, b, c, d)| Contingency {
            n11: a % 7 * (a / 7 % 2), // include zeros often
            n10: b,
            n01: c,
            n00: d,
        })
    }

    proptest! {
        #[test]
        fn mi_matches_textbook_formula(c in table()) {
            let (a, b) = (mi(&c), mi_naive(&c).max(0.0));
            prop_assert!((a - b).abs() <= 1e-12 + 1e-9 * b, "{a} vs {b} for {c:?}");
        }

        #[test]
        fn llr_is_n_times_mi(c in table()) {
            let n = c.n() as f64;
            prop_assert!((llr(&c) - n * mi(&c)).abs() <= 1e-9 * llr(&c).max(1e-300));
        }

        #[test]
        fn scores_are_non_negative_and_symmetric(c in table()) {
            for m in Metric::ALL.into_iter().chain([Metric::PpmiSmoothed(0), Metric::PpmiSmoothed(10)]) {
                let (x, y) = (m.score(&c), m.score(&c.transposed()));
                prop_assert!(x >= 0.0 && x.is_finite(), "{m} = {x} for {c:?}");
                prop_assert!((x - y).abs() <= 1e-12 * x.max(1.0), "{m} not symmetric");
            }
        }

        #[test]
        fn from_counts_round_trips(c in table()) {
            let back = Contingency::from_counts(c.n11, c.c_s(), c.c_t(), c.n()).unwrap();
            prop_assert_eq!(back, c);
        }
    }
}
