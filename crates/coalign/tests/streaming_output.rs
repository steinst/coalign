//! Pre-release review : the Pharaoh writer formats and writes a bounded batch at a time, in
//! input order, and a write error stops it and is returned.

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use coalign::cooc::CoocCounts;
use coalign::input::TrainingCorpus;
use coalign::lexicon::Lexicon;
use coalign::metric::Metric;
use coalign::pipeline::{align_many, write_pharaoh, AlignConfig, Selection};
use swa_common::corpus::ReadOptions;

fn tc() -> TrainingCorpus {
    let src = ["a b c", "a", "b c a", "", "c b"];
    let tgt = ["x y z", "x", "y z x", "x", "z y"];
    TrainingCorpus::from_lines(&src, &tgt, &ReadOptions::default()).unwrap()
}

/// Many more lines than one batch holds; every line `k` is pair `k % n_pairs` or skipped.
const LINES: usize = 8192 * 400;

fn run<W: Write + Send>(w: W, threads: usize, formatted: &AtomicUsize) -> io::Result<()> {
    let tc = tc();
    let c = &tc.corpus;
    let lex = Lexicon::with_metric(CoocCounts::count(&tc), Metric::Mi);
    let (al, _) = align_many(
        c.n_pairs(),
        |p| c.pair(p),
        &lex,
        &AlignConfig::default(),
        false,
    );
    let n = c.n_pairs();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
            write_pharaoh(
                w,
                LINES,
                |k| {
                    formatted.fetch_add(1, Ordering::Relaxed);
                    (k % 7 != 3).then_some(k % n)
                },
                |p| (c.pair(p).0.len(), c.pair(p).1.len()),
                &al,
                Selection::Sym(swa_common::symmetrize::Method::GrowDiagFinalAnd),
            )
        })
}

/// Records how many lines had been formatted when the first bytes arrived.
struct Probe<'a> {
    out: Vec<u8>,
    formatted: &'a AtomicUsize,
    at_first_write: Option<usize>,
}

impl Write for Probe<'_> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.at_first_write
            .get_or_insert_with(|| self.formatted.load(Ordering::Relaxed));
        self.out.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn pharaoh_is_written_in_bounded_batches_and_is_thread_count_independent() {
    let mut outputs = Vec::new();
    for threads in [1, 8] {
        let formatted = AtomicUsize::new(0);
        let mut probe = Probe {
            out: Vec::new(),
            formatted: &formatted,
            at_first_write: None,
        };
        run(&mut probe, threads, &formatted).unwrap();
        let first = probe.at_first_write.unwrap();
        assert!(
            first < LINES / 4,
            "{threads} threads: {first} of {LINES} lines were formatted before the first write"
        );
        assert_eq!(probe.out.iter().filter(|&&b| b == b'\n').count(), LINES);
        outputs.push(probe.out);
    }
    assert_eq!(outputs[0], outputs[1]);
    // Skipped lines are empty lines, in place.
    let lines: Vec<&[u8]> = outputs[0].split(|&b| b == b'\n').collect();
    assert!(lines[3].is_empty() && lines[10].is_empty());
    assert!(!lines[0].is_empty());
}

/// A writer that fails after `limit` bytes.
struct Failing {
    limit: usize,
    written: usize,
}

impl Write for Failing {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if self.written + b.len() > self.limit {
            return Err(io::Error::other("disk full"));
        }
        self.written += b.len();
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_mid_write_error_propagates_and_stops_the_run() {
    let formatted = AtomicUsize::new(0);
    let e = run(
        Failing {
            limit: 100_000,
            written: 0,
        },
        4,
        &formatted,
    )
    .unwrap_err();
    assert_eq!(e.to_string(), "disk full");
    assert!(
        formatted.load(Ordering::Relaxed) < LINES / 4,
        "formatting went on after the failed write"
    );
}
