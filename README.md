# coalign

A CPU-only, non-neural, non-IBM statistical word aligner in Rust, with a Python API and a command
line. It aligns words using corpus-level association statistics (2D-Linking, Kobdani, Fraser and
Schütze 2009), then selects links combinatorially (Max-θ, Moore's competitive linking, or greedy
and submodular selection after Lin and Bilmes 2011), optionally with a feedback round and subword
evidence projected back to words. Inputs, outputs, Python API and command line follow
[gizapp-revisited](https://github.com/steinst/gizapp-revisited), so the two aligners can be
swapped in a pipeline.

**What to expect.** The default configuration is fast and precise: on English–Icelandic
(3.2 M sentence pairs) it is the most accurate of the tools measured (test AER 7.81, against 9.31
for eflomal-revisited and 13.71 for gizapp) in 8 s on 32 threads and 4.4 GiB. It is **not** the
most accurate aligner in general: on Romanian–English it is the worst of the tools measured
(31.74 against 24.23 for the best), and on English–French it is behind eflomal and
eflomal-revisited. Its output is one-to-one with very high precision and lower recall. Measure it
on your own gold data before relying on it. Details: [`docs/RESULTS.md`](docs/RESULTS.md).

## Install

Build from source (Rust 1.85 or newer, installed with [rustup](https://rustup.rs)):

```bash
git clone https://github.com/steinst/coalign && cd coalign
cargo build --release -p coalign                 # the command line: target/release/coalign
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release                        # the Python package, import name coalign
```

`maturin build --release` makes a wheel (abi3, Python 3.9 or newer). There is no PyPI release
yet. The repository's GitHub Actions workflow builds wheels for Linux (x86_64, aarch64), macOS
(x86_64, arm64) and Windows; the full test suite has been run on Linux x86_64 only.

## Use

Input is two line-aligned, tokenised text files, one sentence per line. Output is Pharaoh format
(0-based `source-target` links).

```bash
coalign train corpus.en corpus.fr -o out --save model.coalign     # writes out.joint.pharaoh
coalign align model.coalign new.en new.fr -o new.pharaoh
coalign train corpus.en corpus.fr -o out --solver max-theta -s union   # published 2D-Linking
coalign symmetrize fwd.pharaoh inv.pharaoh src.txt tgt.txt -m grow-diag-final-and
```

```python
import coalign
model = coalign.train("corpus.en", "corpus.fr")      # the default pipeline
model.save("model.coalign")
model.alignments()                                    # one list of links per training line
model.align(["the", "house"], ["la", "maison"])       # [(0, 0), (1, 1)]
coalign.Model.load("model.coalign").align_many("new.en", "new.fr")
coalign.train("corpus.en", "corpus.fr", solver="max-theta").alignments(symmetrize="union")
```

With **no link-selection option** `train` runs the default pipeline: 2D-normalised Dice
association with a diagonal prior, Moore's competitive linking, one feedback round, and Moore's
linking again, giving one joint alignment. Any link-selection option (`--solver`, `--theta`,
`--metric`, `-s`, ...) switches to the classical Max-θ configuration instead.
[`docs/PARAMETERS.md`](docs/PARAMETERS.md) explains every parameter that matters and how to set it.

Counts and alignments are byte-identical at any thread count (`-t N`, 0 = all cores).

## Accuracy and speed in brief

Test AER, lower is better; wall time at 32 threads on one machine; full tables, precision and
recall, settings and caveats in [`docs/RESULTS.md`](docs/RESULTS.md).

| pair (training pairs) | coalign | eflomal-revisited | gizapp | fast_align | coalign time | eflomal-revisited time |
|---|---:|---:|---:|---:|---:|---:|
| en-is (3.2 M) | **7.81** (glossary option 6.91) | 9.31 | 13.71 | 20.81 | 8.1 s | 60 s |
| en-fr large (1.13 M) | 8.68 | **6.78** | 6.95 | 15.54 | 2.5 s | 23 s |
| en-fr medium (100 k) | 10.10 | **7.13** | 10.30 | 16.97 | 0.3 s | 4.4 s |
| ro-en (48 k) | 31.74 | **24.23** | 28.47 | 30.56 | 0.2 s | 3.2 s |

Bold is the best of the tools in that row (MGIZA and eflomal are in `docs/RESULTS.md`).
The default is 7–16× faster than eflomal-revisited, the most accurate external tool. Per-pair
settings that beat the default on a pair's development set (ro-en 26.96–28.29, en-is with
glossary 6.91) are listed there too.

## Known limits

- **One-to-one output.** The default never produces 1-n, n-1 or n-m links; gold sets with many of
  them (82 % of English–French gold links) cap its recall.
- **Unseen words stay unlinked** (gizapp places them with its distortion and NULL models).
- **Feedback depends on the text being aligned.** `align` counts its first pass over the text it
  aligns, so aligning one sentence pair gives different links than aligning the training corpus.
- **Counting overflow past 2^32 (unchecked).** Word and binary unit counting add into `u32`
  without an overflow check, so a corpus with more than 2^32 weighted occurrences of one type
  would wrap. The largest corpus run is 3.17 M sentence pairs. Feedback counts are 64-bit and
  checked.
- **Limits:** sentences of at most 65,535 tokens; unit caps 1–65,535.
- **Evidence:** four main language pairs plus seven checked on development sets only, one corpus
  per pair, small gold sets, single runs of the stochastic baselines.
- **Optional en-is resources** (a glossary and the BÍN morphology data) are not distributed with
  the aligner; download them from their publishers (CLARIN-IS and BÍN) if you want to use them.
- **Platforms:** fully tested on Linux x86_64 only.

## Documentation

| document | contents |
|---|---|
| [`docs/PARAMETERS.md`](docs/PARAMETERS.md) | how to set the parameters |
| [`docs/RESULTS.md`](docs/RESULTS.md) | accuracy, speed, memory, per-pair options, caveats |
| [`docs/CLI.md`](docs/CLI.md) | the command line |
| [`docs/API.md`](docs/API.md) | the Python API and its differences from gizapp |
| [`docs/MODEL-FORMAT.md`](docs/MODEL-FORMAT.md) | the model file format (version 1, frozen) |

## Development

```bash
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
cargo clippy -p coalign --no-default-features --all-targets -- -D warnings
# Python: in a virtualenv with pytest and gizapp (pip install git+https://github.com/steinst/gizapp-revisited)
maturin develop --release && cargo build --release -p coalign && python -m pytest -q tests/python
```

Crates: `crates/swa-common` (corpus reading, vocabularies, symmetrisation and Pharaoh I/O, a copy
of gizapp-core at commit `f187a97` so that both aligners read data identically), `crates/coalign`
(the aligner and command line) and `crates/coalign-py` (the Python bindings).

Licensed under MIT OR Apache-2.0.
