//! Alignment symmetrisation: intersection, union and the grow-diag family of Koehn, Och and
//! Marcu (2003), with the behaviour of Moses `symal` (verified against the `symal` binary on
//! MGIZA's own directional alignments, see the tests).
//!
//! Links are `(i, j)` pairs, 0-based, `i` a position in the first sentence ("source"), `j` in the
//! second ("target"); the two inputs are the source→target and the target→source alignments both
//! written in that orientation.

use std::fmt;
use std::str::FromStr;

/// Symmetrisation heuristic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Intersection,
    Union,
    GrowDiag,
    GrowDiagFinal,
    GrowDiagFinalAnd,
}

impl Method {
    pub const ALL: [Method; 5] = [
        Method::Intersection,
        Method::Union,
        Method::GrowDiag,
        Method::GrowDiagFinal,
        Method::GrowDiagFinalAnd,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Method::Intersection => "intersection",
            Method::Union => "union",
            Method::GrowDiag => "grow-diag",
            Method::GrowDiagFinal => "grow-diag-final",
            Method::GrowDiagFinalAnd => "grow-diag-final-and",
        }
    }
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Method {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let norm = s.trim().to_ascii_lowercase().replace('_', "-");
        let norm = match norm.as_str() {
            "intersect" => "intersection",
            "grow" => "grow-diag",
            n => n,
        };
        Method::ALL
            .into_iter()
            .find(|m| m.name() == norm)
            .ok_or_else(|| {
                format!(
                    "unknown symmetrisation '{s}' (use intersection, union, grow-diag, \
                     grow-diag-final or grow-diag-final-and)"
                )
            })
    }
}

/// Neighbour offsets `(di, dj)` in the order of the grow step: the four straight neighbours
/// first, then the diagonals.
const NEIGHBOURS: [(isize, isize); 8] = [
    (-1, 0),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

/// Reusable matrices for [`symmetrize_with`].
#[derive(Default)]
pub struct SymScratch {
    fwd: Vec<bool>,
    inv: Vec<bool>,
    cur: Vec<bool>,
    row: Vec<bool>,
    col: Vec<bool>,
}

/// Check that every link of `links` lies inside sentences of `l` (first side) and `m` (second
/// side) words. [`symmetrize`] itself ignores links outside the sentences; callers that read
/// alignments from files use this to turn a mismatch between text and alignments into an error.
pub fn check_links(l: usize, m: usize, links: &[(u32, u32)]) -> Result<(), String> {
    match links
        .iter()
        .find(|&&(a, b)| a as usize >= l || b as usize >= m)
    {
        Some((a, b)) => Err(format!(
            "link {a}-{b} is outside sentences of {l} and {m} words"
        )),
        None => Ok(()),
    }
}

/// Symmetrise one sentence pair of lengths `l` (first side) and `m` (second side). The result is
/// sorted by `(i, j)`.
pub fn symmetrize(
    l: usize,
    m: usize,
    fwd: &[(u32, u32)],
    inv: &[(u32, u32)],
    method: Method,
) -> Vec<(u32, u32)> {
    symmetrize_with(l, m, fwd, inv, method, &mut SymScratch::default())
}

/// [`symmetrize`] with caller-provided scratch space (no allocation per pair once warm).
pub fn symmetrize_with(
    l: usize,
    m: usize,
    fwd: &[(u32, u32)],
    inv: &[(u32, u32)],
    method: Method,
    s: &mut SymScratch,
) -> Vec<(u32, u32)> {
    let n = l * m;
    for v in [&mut s.fwd, &mut s.inv, &mut s.cur] {
        v.clear();
        v.resize(n, false);
    }
    for &(i, j) in fwd {
        if (i as usize) < l && (j as usize) < m {
            s.fwd[i as usize * m + j as usize] = true;
        }
    }
    for &(i, j) in inv {
        if (i as usize) < l && (j as usize) < m {
            s.inv[i as usize * m + j as usize] = true;
        }
    }
    let (fw, iv) = (&s.fwd, &s.inv);
    match method {
        Method::Union => {
            for k in 0..n {
                s.cur[k] = fw[k] || iv[k];
            }
        }
        _ => {
            for k in 0..n {
                s.cur[k] = fw[k] && iv[k];
            }
        }
    }
    if matches!(
        method,
        Method::GrowDiag | Method::GrowDiagFinal | Method::GrowDiagFinalAnd
    ) {
        s.row.clear();
        s.row.resize(l, false);
        s.col.clear();
        s.col.resize(m, false);
        for i in 0..l {
            for j in 0..m {
                if s.cur[i * m + j] {
                    s.row[i] = true;
                    s.col[j] = true;
                }
            }
        }
        // Grow: add union links adjacent (including diagonally) to a current link when
        // either of their words is still unaligned; repeat until nothing changes.
        loop {
            let mut added = false;
            // The second sentence is the outer loop, as in `symal` (the order matters).
            for idx in 0..l * m {
                let (i, j) = (idx % l, idx / l);
                {
                    if !s.cur[i * m + j] {
                        continue;
                    }
                    for (di, dj) in NEIGHBOURS {
                        let (ni, nj) = (i as isize + di, j as isize + dj);
                        if ni < 0 || nj < 0 || ni as usize >= l || nj as usize >= m {
                            continue;
                        }
                        let (ni, nj) = (ni as usize, nj as usize);
                        let k = ni * m + nj;
                        if !s.cur[k] && (fw[k] || iv[k]) && (!s.row[ni] || !s.col[nj]) {
                            s.cur[k] = true;
                            s.row[ni] = true;
                            s.col[nj] = true;
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }
        // Final: add remaining union links whose word(s) are unaligned.
        if method != Method::GrowDiag {
            let and = method == Method::GrowDiagFinalAnd;
            // `symal` makes two passes: first over the forward links, then over the inverse
            // ones; a link goes in if its words are unaligned at that moment.
            for src in [fw, iv] {
                for idx in 0..l * m {
                    let (i, j) = (idx / m, idx % m);
                    let k = i * m + j;
                    if !s.cur[k] && src[k] {
                        let ok = if and {
                            !s.row[i] && !s.col[j]
                        } else {
                            !s.row[i] || !s.col[j]
                        };
                        if ok {
                            s.cur[k] = true;
                            s.row[i] = true;
                            s.col[j] = true;
                        }
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    for i in 0..l {
        for j in 0..m {
            if s.cur[i * m + j] {
                out.push((i as u32, j as u32));
            }
        }
    }
    out
}

/// Parse a Pharaoh line (`"0-0 1-2"`) into links.
pub fn parse_pharaoh(line: &str) -> Result<Vec<(u32, u32)>, String> {
    line.split_ascii_whitespace()
        .map(|tok| {
            let (a, b) = tok
                .split_once('-')
                .ok_or_else(|| format!("bad link '{tok}'"))?;
            Ok((
                a.parse().map_err(|_| format!("bad link '{tok}'"))?,
                b.parse().map_err(|_| format!("bad link '{tok}'"))?,
            ))
        })
        .collect()
}

/// Format links as a Pharaoh line.
pub fn format_pharaoh(links: &[(u32, u32)]) -> String {
    let mut s = String::new();
    for (k, (i, j)) in links.iter().enumerate() {
        if k > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{i}-{j}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(l: usize, m: usize, f: &str, i: &str, method: Method) -> String {
        let r = symmetrize(
            l,
            m,
            &parse_pharaoh(f).unwrap(),
            &parse_pharaoh(i).unwrap(),
            method,
        );
        format_pharaoh(&r)
    }

    #[test]
    fn intersection_and_union() {
        let (f, i) = ("0-0 1-1 2-3", "0-0 1-2 2-3");
        assert_eq!(sym(3, 4, f, i, Method::Intersection), "0-0 2-3");
        assert_eq!(sym(3, 4, f, i, Method::Union), "0-0 1-1 1-2 2-3");
    }

    #[test]
    fn grow_diag_adds_neighbours_of_intersection_links() {
        // intersection {0-0, 2-2}; 1-1 is a diagonal neighbour with both words unaligned.
        assert_eq!(
            sym(3, 3, "0-0 1-1 2-2", "0-0 2-2", Method::GrowDiag),
            "0-0 1-1 2-2"
        );
        // 0-1 is adjacent to 0-0 and second word 1 is unaligned: grow adds it; 1-0 is then
        // blocked only if both of its words are aligned (word 1 is not), so it is added too.
        assert_eq!(
            sym(3, 3, "0-0 2-2", "0-0 0-1 1-0 2-2", Method::GrowDiag),
            "0-0 0-1 1-0 2-2"
        );
    }

    #[test]
    fn final_vs_final_and() {
        // 0-0 in both; 1-1 only forward; 1-2 only inverse (not adjacent-growable? it is
        // adjacent to 1-1 only after 1-1 is added). Use a case where final differs from
        // final-and: word 2 of the second sentence is unaligned, word 1 of the first is
        // aligned.
        let f = "0-0 1-0";
        let i = "0-0 1-2";
        // intersection = {0-0}; grow: 1-0 is adjacent to 0-0 but second word 0 is aligned
        // and first word 1 unaligned -> added. 1-2 is not adjacent to anything.
        assert_eq!(sym(2, 3, f, i, Method::GrowDiag), "0-0 1-0");
        // final: 1-2 has second word 2 unaligned -> added; final-and needs both unaligned,
        // but first word 1 is already aligned -> not added.
        assert_eq!(sym(2, 3, f, i, Method::GrowDiagFinal), "0-0 1-0 1-2");
        assert_eq!(sym(2, 3, f, i, Method::GrowDiagFinalAnd), "0-0 1-0");
    }

    #[test]
    fn empty_and_out_of_range() {
        assert_eq!(sym(0, 0, "", "", Method::GrowDiagFinalAnd), "");
        assert_eq!(sym(2, 2, "5-5", "0-0", Method::Union), "0-0");
    }

    #[test]
    fn method_names_round_trip() {
        for m in Method::ALL {
            assert_eq!(m.name().parse::<Method>().unwrap(), m);
        }
        assert_eq!("grow".parse::<Method>().unwrap(), Method::GrowDiag);
        assert!("bogus".parse::<Method>().is_err());
    }
}
