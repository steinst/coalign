//! Train a segmenter on one side of a corpus and print how it segments some words, with the
//! unit vocabulary size and expansion factor (a look at what a segmenter learned; the numbers in
//! come from it).
//!
//!     cargo run --release --example segdemo -- reference/data/corpora/enis/train.is unigram:32000 \
//!         hugbúnaðarþróun húsinu bátarnir
//!
//! The first argument is a text file (one sentence per line), the second a granularity
//! (`bpe:N`, `unigram:N`, `chargram:MIN-MAX`), the rest are words to segment.

use std::time::Instant;

use coalign::segment::{
    display_unit, BpeModel, BpeOptions, ChargramModel, ChargramOptions, GranularitySpec, Segmenter,
    UnigramModel, UnigramOptions,
};
use swa_common::corpus::{monolingual_from_lines, read_lines};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: segdemo TEXT GRANULARITY [WORD...]".into());
    }
    let spec: GranularitySpec = args[1].parse()?;
    let lines = read_lines(&args[0]).map_err(|e| e.to_string())?;
    let (vocab, side) = monolingual_from_lines(&lines);
    let t0 = Instant::now();
    let seg: Box<dyn Segmenter> = match spec {
        GranularitySpec::Bpe { merges } => Box::new(
            BpeModel::train_vocab(
                &vocab,
                &BpeOptions {
                    merges,
                    ..BpeOptions::default()
                },
            )
            .0,
        ),
        GranularitySpec::Unigram { size } => Box::new(
            UnigramModel::train_vocab(
                &vocab,
                &UnigramOptions {
                    size,
                    ..UnigramOptions::default()
                },
            )
            .0,
        ),
        GranularitySpec::Chargram { min_n, max_n } => Box::new(
            ChargramModel::train_vocab(
                &vocab,
                &ChargramOptions {
                    min_n: min_n as usize,
                    max_n: max_n as usize,
                    ..ChargramOptions::default()
                },
            )
            .0,
        ),
        _ => return Err("give bpe:N, unigram:N or chargram:MIN-MAX".into()),
    };
    let train_s = t0.elapsed().as_secs_f64();
    let units = seg.unit_vocab();
    // expansion factor over the corpus tokens
    let mut pieces = Vec::new();
    let (mut tokens, mut total) = (0u64, 0u64);
    for &w in side.tokens() {
        pieces.clear();
        seg.segment(vocab.word(w), &mut pieces);
        tokens += 1;
        total += pieces.len() as u64;
    }
    println!(
        "{}\ttrain_s {train_s:.1}\twords {}\tunits {}\tphi {:.4}",
        seg.name(),
        vocab.len() - 2,
        units.len() - 2,
        total as f64 / tokens.max(1) as f64
    );
    for w in &args[2..] {
        pieces.clear();
        seg.segment(w.as_bytes(), &mut pieces);
        let shown: Vec<String> = pieces
            .iter()
            .map(|p| {
                format!(
                    "{}@{}..{}",
                    display_unit(units.word(p.unit)),
                    p.start,
                    p.end
                )
            })
            .collect();
        println!("{w}\t{}", shown.join(" "));
    }
    Ok(())
}
