# Python API (frozen, "API v1")

Package `coalign`, import name `coalign`. It has the shape of gizapp-revisited's
`gizapp` package, so that code written for one aligner can use the other. This page is the
contract; `help(coalign.train)` and the other docstrings describe every option, and
`docs/PARAMETERS.md` explains the ones that matter.

## What "frozen" means

- `tests/python/api_v1.json` is a snapshot of every public name, signature, constant and the
  fields of `Progress`. `tests/python/test_api_frozen.py` fails when the public API differs
  from it.
- `tests/python/test_conformance.py` runs one script against `gizapp` and `coalign` and
  fails on any difference that the table below does not list. `test_api_frozen.py` also
  checks that the only gizapp names missing here are `train_classes` and `write_classes`.
- Under the 0.x numbering of the first release, additions are allowed (regenerate the snapshot
  with `python tests/python/test_api_frozen.py --write`, which makes the addition visible in the
  diff). Renaming or removing a name, removing or reordering a positional parameter, or changing
  a default or a return type is an API break and needs a new major version.
- The aligner-specific keywords (`feedback`, `loglinear`, `spans`, ...) are in the snapshot and
  stable in name and signature, but they are experimental in the sense of the results tables:
  only the default pipeline and the options of `docs/RESULTS.md` ("Per-pair options") are recommended.
- The model file is frozen separately (`docs/MODEL-FORMAT.md`).

## Public names

| name | what it is |
|---|---|
| `train(src, tgt, threads=0, *, max_len=100, callback=None, ...)` | read and count a corpus, return a `Model`; with no link-selection keyword it prepares the default pipeline (`docs/PARAMETERS.md`) |
| `Model` | `load(path)`, `save(path)`, `alignments(...)`, `write_alignments(path, ...)`, `align(src, tgt, ...)`, `align_many(src, tgt, ...)`; properties `scheme`, `directions`, `src_vocab_size`, `tgt_vocab_size`, `has_training_alignments`, `corpus_stats`, `granularities`, `default_granularity`, `default_projection` |
| `Alignments` | read-only sequence of alignments; `pharaoh(i)`, `to_list()`, `write(path)` |
| `Link`, `Progress` | `(source, target)` tuple (0-based); the progress event passed to `callback` |
| `symmetrize`, `symmetrize_many`, `parse_pharaoh` | gizapp's functions, same behaviour |
| `default_pipeline()` | the default pipeline as keyword arguments |
| `spans_learn`, `spans_apply` | multiword-unit tools (no gizapp counterpart) |
| `METHODS`, `METRICS`, `SOLVERS` | valid values (`METRICS` and `SOLVERS` have no gizapp counterpart) |
| `__version__` | `x.y.z` |

Not provided, on purpose: `train_classes`, `write_classes` (there are no word classes), and
`score_sentence_pair` (below).

## Usage

```python
import coalign as t

# Inputs: a path, or any iterable of sentences (each a str or a list of tokens), as in gizapp.
model = t.train("corpus.en", "corpus.fr")        # default pipeline; threads=0 = all cores
model.save("en-fr.coalign")                    # the file format is frozen (MODEL-FORMAT.md)

links = model.alignments()                       # the training corpus: one list of links per line
links.write("train.pharaoh")                     # or model.write_alignments("train.pharaoh")
model = t.Model.load("en-fr.coalign")          # raises ValueError on a bad or other-version file
model.align(["the", "house"], ["la", "maison"])  # [(0, 0), (1, 1)]
model.align_many("new.en", "new.fr")             # many pairs; equals `coalign align`

# Max-θ with grow-diag-final-and, the published 2D-Linking is symmetrize="union":
m = t.train("corpus.en", "corpus.fr", solver="max-theta")
m.alignments(symmetrize="union")
```

Rules that differ from what one might assume :

- **The default is joint.** With no link-selection keyword, `directions == ("joint",)` and
  `symmetrize` is refused. Any link-selection keyword (`solver`, `theta`, `metric`, `feedback`,
  `granularity`, ...) turns the default off and gives Max-θ, θ 0.2, MI with `fwd`/`inv`
  directions, as the CLI does.
- **`train` only reads and counts.** Alignments of the training corpus are computed by
  `alignments()` or `write_alignments()`. A loaded model has no training corpus
  (`has_training_alignments` is false); align text with `align_many`.
- **The default's feedback round counts links over the text being aligned**, so `align_many`
  should get a large text, such as the training corpus (`docs/PARAMETERS.md`).
- **A word not in the training data is left unlinked** (gizapp places it with its distortion and
  NULL models).
- **Errors** have gizapp's types and messages (the conformance test compares them). Sentences
  of more than 65,535 tokens are refused (`ValueError`).
- **Threads:** `threads=0` uses all cores; results are byte-identical at any thread count.
  Long calls release the GIL and honour `KeyboardInterrupt`.
- **Logging and progress:** the `coalign` logger (a `NullHandler` by default) and the
  optional `callback(Progress)`; phases are `read`, `count` and, with a granularity, `units`.

## Differences from gizapp

`tests/python/test_conformance.py` runs one script against both packages and fails on any
difference not listed here (and on a listed one that disappears). Corpus reading, `corpus_stats`,
error types and messages, `Alignments`, `Progress` fields, `symmetrize*`, `parse_pharaoh` and the
logger behave the same.

| difference | reason |
|---|---|
| `train` has no `scheme`, `directions`, `classes`, `src_classes`, `tgt_classes`, `hmm_p0`, `p0`, `gather_cache`, `m3_null_model`, `m4_null_model`; `threads` is the third positional argument | those configure IBM-model EM training |
| `train`, `alignments`, `write_alignments`, `align`, `align_many` take keyword-only aligner options: `metric`, `theta`, `solver`, `normalize`; the greedy solver's `candidates`, `src_fertility`, `tgt_fertility`, `budget`, `penalty`, `alpha`, `lam`, `lazy`, `weights`, `word_caps`; Moore's pipeline `token_select`, `first_token_select`, `max_states`, `llr_cutoff`, `positional`, `ties`, `feedback`, `fb_solver`, `fb_theta`, `fb_normalize`, `fb_from`, `diag_prior`; and subword units `granularity`, `count_mode`, `bpe_min_freq`, `boundary`, `projection`, `hybrid`, `max_units`, `unit_symmetrize`, `min_piece_chars`, `affix_cap` | aligner-specific options |
| `align` and `align_many` also take `fitness`, `loglinear`, `classes`, `vote_links`, `signal_links`, `stem*`, `feedback_links`, `feedback_corpus` and `span*` keywords | the command line's `align`-only research flags; files are paths |
| `train(src, tgt)` with no link-selection keyword prepares the default pipeline, so `directions == ("joint",)` and the output is one joint alignment; any keyword gives the classical defaults (Max-θ, θ 0.2, MI) with `fwd`/`inv` directions. `default_pipeline()` returns the default as keywords | one default for every language pair (`docs/PARAMETERS.md`) |
| with `feedback`, `align` and `align_many` run the first pass over the text being aligned; `alignments` and `write_alignments` run it over the training corpus | the feedback round counts the links of its first pass |
| `Model.directions` is `("fwd", "inv")` or `("joint",)`; `symmetrize` with a joint solver raises `ValueError` | a joint solver has no directions |
| `Model.scheme` describes the configuration (metric, θ, solver and the options that differ from their defaults) | |
| `Model` has extra properties `granularities`, `default_granularity`, `default_projection` | subword units |
| `Progress` phases are `read`, `count` (and `units`); `direction` is `None`, `iteration`/`iterations` are 0, `perplexity` is NaN | nothing is iterated per direction |
| `write_alignments(format="a3")` raises `ValueError` | there is no EM alignment to write in GIZA++'s format |
| no `train_classes`, `write_classes`; extra `METRICS`, `SOLVERS`, `default_pipeline`, `spans_learn`, `spans_apply` | no word classes |
| `align` leaves a word that is not in the training data unlinked | gizapp places unknown words with its distortion and NULL models |

`align` and `align_many` never skip a line for length (only training skips, at `max_len`), so for
lines that training skipped, `align_many` gives links where `alignments()` gives none.

## `score_sentence_pair`: not provided

gizapp-revisited has no such function (the only names of its `__all__` that are missing here are
`train_classes` and `write_classes`, checked by `test_api_frozen.py`), and this aligner has no
validated definition of a sentence-level parallelism score:

- The obvious candidate, the normalised objective value of the selected alignment, was never
  evaluated for noisy-pair detection or corpus filtering. Every measurement here is link
  precision, recall and AER against gold alignments.
- The default is one-to-one and leaves 29–37 % of tokens unaligned where gold leaves 5–23 %
  (`docs/RESULTS.md`), so a score built on the fraction of aligned tokens or on link strength
  would measure that structure as much as parallelism, and its thresholds would be unvalidated.
- Adding it later would be an addition, which the freeze allows: define the score, build a
  filtering benchmark (clean pairs against shuffled or noised pairs, on development data), and
  report its separation and the effect of filtering.
