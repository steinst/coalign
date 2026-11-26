# Setting the parameters

Every option exists as a command-line flag (`coalign train|align --help` lists them all) and as
a keyword of the Python functions (`--diag-prior` is `diag_prior=`, `--token-select` is
`token_select=`, `--fb-theta` is `fb_theta=`, ...). This page explains the ones that matter and
when to change them. The measured effect of the main choices is in `docs/RESULTS.md`.

## 1. The default needs no parameters

```bash
coalign train corpus.en corpus.fr -o out        # writes out.joint.pharaoh
```
```python
model = coalign.train("corpus.en", "corpus.fr")
```

With **no link-selection option** this runs one fixed pipeline, chosen on development sets of
en-is, ro-en and en-fr and used for every language pair:

1. 2D-normalised Dice association with a diagonal prior (`--metric dice --diag-prior 2`).
2. Moore's competitive linking with token selection C (`--solver moore --first-token-select c:0.3
   --theta 0.15`).
3. One feedback round (`--feedback lpd:0.9`): the first pass's links are counted over the corpus
   and the text is aligned again on those counts.
4. Moore's linking again on the 2D-normalised feedback scores (`--fb-2d --token-select c:0.8
   --fb-theta 0.3`).

The result is one joint, one-to-one alignment. `coalign.default_pipeline()` returns these
options as a dictionary.

**Any link-selection option turns the default off.** Giving `--solver`, `--theta`, `--metric`,
`--feedback`, `-g` or `-s` (or the matching keyword) switches to the classical configuration, and
every option you did not give takes its own default: Max-θ, θ 0.2, mutual information. That
configuration writes `PREFIX.fwd.pharaoh`, `PREFIX.inv.pharaoh` and a symmetrised
`PREFIX.grow-diag-final-and.pharaoh` (add `-s union` for the published 2D-Linking result).

## 2. General options

| option | meaning |
|---|---|
| `-t, --threads N` / `threads=` | worker threads, 0 = all cores. Output is byte-identical at any N. |
| `--max-len N` / `max_len=` | training skips pairs with a side longer than N tokens (default 100). `align` never skips. |
| `-s METHOD` / `symmetrize=` | for two-direction output: `intersection`, `union`, `grow-diag`, `grow-diag-final`, `grow-diag-final-and` (default). Not for joint output. |
| `--save MODEL` / `Model.save` | write the model file (counts and vocabularies; see `docs/MODEL-FORMAT.md`). |

The model file stores the counts and the default metric, not the solver, thresholds or feedback
settings: those are options of `align` (a loaded model uses the defaults of section 1).

## 3. Association metric and thresholds

| option | values | notes |
|---|---|---|
| `--metric` | `mi`, `mi-pos`, `dice`, `ppmi`, `llr-pos` | The default pipeline uses Dice. The classical configuration uses `mi`. |
| `--theta T` | 0–1 | A link needs a score above T (the paper's θ = 20 is 0.2). A lower θ gives more links: higher recall, lower precision. |
| `--solver` | `max-theta`, `threshold-all`, `greedy`, `moore` | `max-theta` links a pair when it is the row and column maximum and above θ. `moore` is competitive linking. `greedy` is the submodular selection under fertility caps. |
| `--diag-prior K` | ≥ 0 | multiplies scores by exp(−K·\|i/l − j/m\|), preferring links near the diagonal. |
| `--ties` | `positional` (default), `first` | how equal maxima are broken in Max-θ. `first` is the published method and gizapp's. |
| `--positional` | flag | relabels tokens of the same word type to remove crossing links (Moore's idea). |

## 4. Moore's linking and the feedback round

`--solver moore` links word types competitively, then selects tokens.

| option | meaning |
|---|---|
| `--token-select a\|b\|c:HI` | `a` random, `b` least non-monotonic (default), `c:HI` links types down to score HI and then tokens down to θ. With `--feedback` it applies to the second pass. |
| `--first-token-select` | the same choice for the first pass when feedback is used (default pipeline: `c:0.3`). |
| `--feedback lp\|lpd\|lpd:D` | one feedback round: count the first pass's links and realign on link probability (`lpd` discounts with d = 0.9). |
| `--fb-theta T` | the second pass's θ. |
| `--fb-2d` | normalise the second pass's scores in 2D. |
| `--max-states N` | search limit per sentence pair for token selection B/C and `--positional` (default 20000). |

The feedback round counts the first pass over the text being aligned. With `align`, give a
large text (the training corpus, for instance): one sentence pair has too few links to count.

## 5. Subwords

Alignment can run on subword units (byte-pair encoding) and be projected back to words.

| option | meaning |
|---|---|
| `-g, --granularity` | `word` (default), `bpe:N` (N merges per side), `unigram:N`, or `SRC/TGT` per side (`identity/bpe:8000`). |
| `--projection` | how unit links become word links: `any-link` (default), `max-support`, `norm-support:TAU`, `coverage:KAPPA`. |
| `--hybrid const:L\|freq:K` | combine word and subword evidence instead of projecting. `const:L` gives the word evidence weight L. |
| `--count-mode` | `binary`, `max-occurrence`, `frequency` (Dice only). |
| `--min-freq`, `--boundary` | BPE: stop when the best pair is rarer than this (default 2); `marked` word boundaries (default) or `merged`. |
| `--max-units N` | pairs with more units than N on a side are aligned at word level (1–65535). |

Subwords helped on ro-en and en-is in the measurements and not on en-fr (`docs/RESULTS.md`);
they cost 1.7–1.8× the time and 1.8–2.3× the memory.

## 6. Glossary and morphology (optional, en-is)

`--glossary TSV` (a bilingual glossary), `--bin CSV` (BÍN morphological data), `--en-rules`
(English suffix rules), with weights `--gloss`, `--gloss2` (first and second pass), `--lemma`
and `--glossary-blocks bonus|links` for multiword entries. They add evidence without turning off
the default pipeline. Neither resource is distributed with this aligner. They are cargo features
(`glossary`, `morph`, on by default; build with `--no-default-features` to leave them out).

## 7. Which settings to try first

1. Run the default and score it on a small gold set of your own (AER, precision, recall).
2. If recall is the problem (the default is one-to-one and leaves many tokens unaligned), try
   `--solver max-theta -s union` or a lower `--theta` in the classical configuration, and compare.
3. For a small, morphologically rich pair, try a BPE first pass (section 5).
4. Choose thresholds on a development set, and score the final choice once on a separate test
   set.
5. Always compare with your own baseline: the default is the most accurate of the tools
   measured on en-is only (`docs/RESULTS.md`).
