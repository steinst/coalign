//! benchmark: model size, save/load time, materialisation per metric, and row-lookup
//! strategies. Run: `cargo run --release --example lexicon_bench -- SRC TGT [PAIRS_SAMPLED]`.
//! Results are recorded.

use std::time::Instant;

use coalign::input::TrainingCorpus;
use coalign::lexicon::Lexicon;
use coalign::metric::Metric;
use coalign::model_io::Model;
use rustc_hash::FxHashMap;
use swa_common::corpus::ReadOptions;

type RowFn<'a> = &'a dyn Fn(u32, &[u32], &mut Vec<f32>);

fn rss_mib() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
            / 1024.0
    };
    (get("VmRSS:"), get("VmHWM:"))
}

fn secs<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (src, tgt) = (&args[1], &args[2]);
    let sampled: usize = args.get(3).map_or(20000, |s| s.parse().unwrap());
    let opts = ReadOptions::default();
    let (tc, t_read) = secs(|| TrainingCorpus::from_files(src, tgt, &opts).unwrap());
    let (model, t_count) = secs(|| Model::train(&tc, &opts));
    let cc = model.lexicon.counts();
    println!("threads\t{}", rayon::current_num_threads());
    println!("read_s\t{t_read:.3}\ncount_s\t{t_count:.3}");
    println!("pairs\t{}\nnnz\t{}", tc.corpus.n_pairs(), cc.nnz());
    println!("counts_mib\t{:.1}", cc.memory_bytes() as f64 / 1048576.0);

    // ---- save / load ----
    let path = std::env::temp_dir().join("lexicon_bench.coal");
    let (_, t_save) = secs(|| model.save(&path).unwrap());
    let size = std::fs::metadata(&path).unwrap().len();
    let (loaded, t_load) = secs(|| Model::load(&path).unwrap());
    assert_eq!(loaded.lexicon.counts(), cc, "round trip must be exact");
    println!(
        "model_mib\t{:.1}\nsave_s\t{t_save:.3}\nload_s\t{t_load:.3}",
        size as f64 / 1048576.0
    );
    let (_, t_fp) = secs(|| cc.fingerprint());
    let (_, t_val) = secs(|| cc.validate().unwrap());
    println!("  of which fingerprint_s\t{t_fp:.3}\tvalidate_s\t{t_val:.3}");
    drop(loaded);
    let _ = std::fs::remove_file(&path);

    // ---- materialisation per metric, all threads and one thread ----
    let counts = model.lexicon.counts().clone();
    for m in Metric::ALL {
        let mut lex = Lexicon::new(counts.clone());
        let (_, t) = secs(|| lex.materialize(m));
        println!("materialize_{m}_s\t{t:.3}");
    }
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut lex = Lexicon::new(counts.clone());
    let (_, t) = one.install(|| secs(|| lex.materialize(Metric::Mi)));
    println!("materialize_mi_1thread_s\t{t:.3}");
    let lex = Lexicon::with_metric(counts, Metric::Mi);
    println!("scores_mib\t{:.1}", lex.scores_bytes() as f64 / 1048576.0);
    let (rss, hwm) = rss_mib();
    println!("rss_mib\t{rss:.0}\tpeak_rss_mib\t{hwm:.0}");

    // ---- real workload: per sampled sentence pair, one lookup row per distinct source type ----
    let cc = lex.counts();
    let n = tc.corpus.n_pairs();
    let step = (n / sampled).max(1);
    let mut work: Vec<(u32, Vec<u32>)> = Vec::new();
    for i in (0..n).step_by(step) {
        let (s, t) = tc.corpus.pair(i);
        let mut ts = t.to_vec();
        ts.sort_unstable();
        ts.dedup();
        let mut ss = s.to_vec();
        ss.sort_unstable();
        ss.dedup();
        for &a in &ss {
            work.push((a, ts.clone()));
        }
    }
    let queries: usize = work.iter().map(|(_, t)| t.len()).sum();
    println!("workload_rows\t{}\nworkload_lookups\t{queries}", work.len());
    let mut out = Vec::new();
    let mut run = |name: &str, f: RowFn| -> f32 {
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..3 {
            for (s, ts) in &work {
                f(*s, ts, &mut out);
                acc += out.iter().sum::<f32>();
            }
        }
        let dt = t.elapsed().as_secs_f64() / 3.0;
        println!(
            "lookup_{name}\t{:.1} M lookups/s\t{:.1} ns/lookup\t{:.1} us/row",
            queries as f64 / dt / 1e6,
            dt / queries as f64 * 1e9,
            dt / work.len() as f64 * 1e6
        );
        acc
    };
    let a = run("merge", &|s, t, o| lex.row_scores_merge(s, t, o));
    let b = run("bsearch", &|s, t, o| lex.row_scores_bsearch(s, t, o));
    let c = run("auto", &|s, t, o| lex.row_scores(s, t, o));
    assert!(a == b && b == c);

    let (map, t_map) = secs(|| {
        let mut m: FxHashMap<u64, f32> = FxHashMap::default();
        m.reserve(cc.nnz());
        for s in 0..cc.n_src() as u32 {
            let a = cc.row_ptr()[s as usize] as usize;
            for (k, &t) in cc.row(s).0.iter().enumerate() {
                m.insert((s as u64) << 32 | t as u64, lex.scores()[a + k]);
            }
        }
        m
    });
    let (rss, hwm) = rss_mib();
    println!(
        "hashmap_build_s\t{t_map:.3}\thashmap_mib\t{:.0}\tpeak_rss_mib\t{hwm:.0}",
        map.capacity() as f64 * 13.0 / 1048576.0
    );
    let _ = rss;
    let t = Instant::now();
    let mut acc = 0f32;
    for _ in 0..3 {
        for (s, ts) in &work {
            for &t in ts {
                acc += map
                    .get(&((*s as u64) << 32 | t as u64))
                    .copied()
                    .unwrap_or(0.0);
            }
        }
    }
    let dt = t.elapsed().as_secs_f64() / 3.0;
    assert_eq!(acc / 3.0 > 0.0, a > 0.0);
    println!(
        "lookup_fxhashmap\t{:.1} M lookups/s\t{:.1} ns/lookup\t{:.1} us/row",
        queries as f64 / dt / 1e6,
        dt / queries as f64 * 1e9,
        dt / work.len() as f64 * 1e6
    );
    drop(map);

    // ---- hybrid: a hash only for long rows, CSR (auto) for the rest ----
    for hot in [1000usize, 5000, 20000] {
        let share = |min: usize| -> (usize, f64) {
            let rows = (0..cc.n_src() as u32).filter(|&s| cc.row(s).0.len() >= min);
            let (k, e) = rows.fold((0usize, 0usize), |(k, e), s| (k + 1, e + cc.row(s).0.len()));
            (k, e as f64 / cc.nnz() as f64)
        };
        let (rows, frac) = share(hot);
        let mut is_hot = vec![false; cc.n_src()];
        let mut map: FxHashMap<u64, f32> = FxHashMap::default();
        for s in 0..cc.n_src() as u32 {
            if cc.row(s).0.len() >= hot {
                is_hot[s as usize] = true;
                let a = cc.row_ptr()[s as usize] as usize;
                for (k, &t) in cc.row(s).0.iter().enumerate() {
                    map.insert((s as u64) << 32 | t as u64, lex.scores()[a + k]);
                }
            }
        }
        let t = Instant::now();
        let mut acc = 0f32;
        for _ in 0..3 {
            for (s, ts) in &work {
                if is_hot[*s as usize] {
                    for &t in ts {
                        acc += map
                            .get(&((*s as u64) << 32 | t as u64))
                            .copied()
                            .unwrap_or(0.0);
                    }
                } else {
                    lex.row_scores(*s, ts, &mut out);
                    acc += out.iter().sum::<f32>();
                }
            }
        }
        let dt = t.elapsed().as_secs_f64() / 3.0;
        assert!(acc > 0.0);
        println!(
            "lookup_hybrid_hot>={hot}\t{:.1} M lookups/s\t{:.1} ns/lookup\t{rows} hot rows hold {:.1}% of entries, hash {:.0} MiB",
            queries as f64 / dt / 1e6,
            dt / queries as f64 * 1e9,
            frac * 100.0,
            map.len() as f64 * 16.0 * 8.0 / 7.0 / 1048576.0
        );
    }

    // ---- crossover: synthetic targets, row length x number of targets ----
    // For each row-length decade pick the source type whose row is closest to it; targets are
    // half taken from the row and half random, sorted.
    println!("crossover\t(ns per row: merge / bsearch)");
    let mut x: u64 = 88172645463325252;
    let mut rnd = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m.max(1)
    };
    let lens: Vec<usize> = (0..cc.n_src() as u32).map(|s| cc.row(s).0.len()).collect();
    for want in [
        30usize, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000,
    ] {
        let s = (0..lens.len())
            .min_by_key(|&s| lens[s].abs_diff(want))
            .unwrap() as u32;
        let row = cc.row(s).0;
        if row.len() < want / 2 {
            continue;
        }
        let mut line = format!("row={}", row.len());
        for m in [1usize, 2, 5, 10, 20, 50, 100] {
            let mut sets: Vec<Vec<u32>> = (0..64)
                .map(|_| {
                    let mut v: Vec<u32> = (0..m)
                        .map(|k| {
                            if k % 2 == 0 {
                                row[rnd(row.len() as u64) as usize]
                            } else {
                                2 + rnd(cc.n_tgt() as u64 - 2) as u32
                            }
                        })
                        .collect();
                    v.sort_unstable();
                    v.dedup();
                    v
                })
                .collect();
            sets.retain(|v| !v.is_empty());
            let reps = (2_000_000 / (row.len() + m)).clamp(20, 20000);
            let mut time = |f: &dyn Fn(&[u32], &mut Vec<f32>)| {
                let t = Instant::now();
                for r in 0..reps {
                    f(&sets[r % sets.len()], &mut out);
                }
                t.elapsed().as_secs_f64() / reps as f64 * 1e9
            };
            let tm = time(&|t, o| lex.row_scores_merge(s, t, o));
            let tb = time(&|t, o| lex.row_scores_bsearch(s, t, o));
            line += &format!("\tm={m}: {tm:.0}/{tb:.0}");
        }
        println!("{line}");
    }
}
