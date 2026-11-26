# Command line

`coalign` has gizapp's `train`, `align` and `symmetrize` subcommands with the same
arguments and flags where they apply, plus the options of this aligner. `coalign COMMAND
--help` is the full reference for every flag; `docs/PARAMETERS.md` explains the ones that matter.
The flags listed below are stable. Research flags that only appear in `--help` (fitness terms,
stems, spans, pruning experiments) may change.

Install: `cargo install --path crates/coalign` (or `cargo build --release -p
coalign`, binary `target/release/coalign`). Input is two line-aligned text files,
one tokenised sentence per line, read exactly as gizapp reads them; output is Pharaoh format
(`0-0 1-2 ...`, 0-based, source-target).

## `train SRC TGT [-o PREFIX] [--save MODEL]`

Reads and counts the corpus, aligns it, and optionally saves the model.

| flag | meaning |
|---|---|
| `-o, --output PREFIX` | write alignments to `PREFIX.*` (none are written without it) |
| `--save MODEL` | save the model (`docs/MODEL-FORMAT.md`) |
| `-t, --threads N` | worker threads, 0 = all cores (output is byte-identical at any N) |
| `--max-len N` | skip pairs with a side longer than N (default 100) |
| `-s, --symmetrize METHOD` | Max-θ only; repeatable: `intersection`, `union`, `grow-diag`, `grow-diag-final`, `grow-diag-final-and` |
| `-q, --quiet` | no progress or timing lines |

**With no link-selection option** the default pipeline runs and writes
`PREFIX.joint.pharaoh`: 2D-normalised Dice with a diagonal prior, Moore's competitive linking with
token selection C, one feedback round, Moore C again. Its options are printed as `pipeline`.

**Any link-selection option** (`--solver`, `--theta`, `--metric`, `--feedback`, `-g`, `-s`, ...)
turns the default off, and options not given take the defaults Max-θ, θ 0.2, MI. Max-θ writes
`PREFIX.fwd.pharaoh`, `PREFIX.inv.pharaoh` and `PREFIX.METHOD.pharaoh` for each `-s` (grow-diag-final-and without
`-s`); `threshold-all`, `greedy` and `moore` write `PREFIX.joint.pharaoh`.

Link selection: `--metric mi|mi-pos|dice|ppmi|llr-pos`, `--theta T`, `--solver
max-theta|threshold-all|greedy|moore`, `--token-select`, `--first-token-select`, `--diag-prior K`,
`--feedback lpd:W`, `--fb-2d`, `--fb-theta T`, and for the greedy solver `--candidates`,
`--src-fertility`, `--tgt-fertility`, `--budget`, `--penalty`, `--alpha`, `--lambda`,
`--full-greedy`, `--weights`, `--word-caps`.
Units: `-g, --granularity word|bpe:N|unigram:N|SRC/TGT`, `--projection`, `--hybrid`,
`--count-mode`, `--min-freq`, `--boundary`, `--max-units`, `--unit-symmetrize`.
Optional resources (en-is; cargo features `glossary` and `morph`, on by default): `--glossary`,
`--bin`, `--en-rules`, `--gloss`, `--gloss2`, `--lemma`, `--glossary-blocks`.

## `align MODEL SRC TGT [-o OUT]`

Aligns new sentence pairs with a saved model, one output line per input line (standard output
without `-o`). Without options it runs the default pipeline; its feedback round counts the first
pass over the text being aligned, so align a large text. `--direction fwd|inv|joint`,
`-s METHOD`, `--write-all PREFIX` (several outputs at once) and every link-selection and unit
flag of `train` apply. A word that is not in the model is left unlinked. `align` never skips a
line for its length (only training does).

## `symmetrize FWD INV SRC TGT [-m METHOD] [-o OUT]`

gizapp's `symmetrize`: combines two directional Pharaoh files with `intersection`, `union`,
`grow-diag`, `grow-diag-final` or `grow-diag-final-and` (default), the same as Moses' `symal`
(tested against its output, `crates/swa-common/tests/symal_parity.rs`).

## Other subcommands

| command | purpose |
|---|---|
| `stats SRC TGT` | read the corpus as training would and print what was read (lines, pairs, empty, too long, duplicates) |
| `count SRC TGT` | count co-occurrences, print table size, distribution, stage times and a fingerprint |
| `segment` | train or apply a subword segmenter |
| `spans learn` / `spans apply` | learn word-level multiword units, or apply them |
| `glossary-align SRC TGT` | align with the glossary alone, no corpus |
| `candidates` | write each sentence's candidate set (for the recall ceiling of a solver) |
| `classes` | word classes for `align --classes` (an experimental fitness signal) |
| `assoc` | print top-scoring target words for source words (debugging) |

`train` and `align` with the same options give the same bytes at any `-t`, and `align_many` in
Python gives the CLI's output byte for byte (`tests/python/test_cli_parity.py`).

## Exit status and errors

0 on success. A bad flag, an unreadable or ragged input, or a bad model prints
`coalign: error: ...` to standard error and exits non-zero.
