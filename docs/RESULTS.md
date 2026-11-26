# Accuracy, speed and what they depend on

All numbers are test-set AER (lower is better) unless stated, measured on one machine (Intel
i9-14900K, 32 threads). Every threshold, α, λ, κ and default was chosen on development data only;
test numbers were computed once per chosen configuration. The gold sets are small (dev 100–220,
test 248–384 sentences), the en-fr corpora lost their French accents in preparation (so absolute
en-fr AER is not comparable with the literature, only between rows here), and each pair has one
corpus, so gaps under about 1 AER are not established. The corpora: en-is ParIce 21.10 (3.17 M
sentence pairs, gold dev 220 / test 384), ro-en 48 k pairs (gold 248), en-fr medium 100 k and large
1.13 M pairs (gold 447; dev the first 100, test the last 347).

## Comparison with seven other tools

Same corpora, gold, machine and scoring for every tool; no setting was chosen on test. Tools are
run with their documented defaults (gizapp: its 5-model pipeline), headline output
grow-diag-final-and, and for coalign its joint one-to-one output. P and R are test
precision and recall. Wall time is the median of three runs at 32 threads (gizapp and MGIZA: one
run). **Bold** is the lowest AER of the pair. Settings: gizapp `f187a972` (`train -s grow-diag-final-and`, scheme 1^5 H^5 3^3 4^3, 50 classes); MGIZA `6105035c` (the same pipeline); fast_align `cab1e9aa` (`-d -o -v`, 5 iterations, both directions, grow-diag-final-and); fastalign-revisited v0.2.0 (defaults); eflomal 1.0.0b2 (model 3, 3 samplers, grow-diag-final-and); eflomal-revisited 0.1.0 (defaults, which stem tokens to a corpus-size-dependent prefix). Stochastic tools were scored on one run, so differences of a few tenths of an AER point between them mean nothing. All tools get 32 threads; the machine was shared with one unrelated single-core job.

| tool | en-is AER (3.2 M pairs) | P / R | wall | ro-en AER (48 k) | P / R | wall |
|---|---:|---|---:|---:|---|---:|
| coalign, default | 7.81 | 92.2 / 92.2 | 8.1 s | 31.74 | 92.6 / 54.0 | 0.2 s |
| coalign, en-is glossary option | **6.91** | 92.8 / 93.5 | 11.2 s | – | | |
| gizapp | 13.71 | 80.8 / 94.8 | 336 s | 28.47 | 79.0 / 65.3 | 7.1 s |
| MGIZA | not run | | | 29.13 | 80.2 / 63.5 | 211 s |
| fast_align | 20.81 | 70.7 / 94.3 | 329 s | 30.56 | 71.0 / 67.9 | 11.0 s |
| fastalign-revisited | 20.83 | 70.7 / 94.3 | 83 s | 30.61 | 71.0 / 67.8 | 1.2 s |
| eflomal | 11.99 | 81.9 / 97.4 | 231 s | 26.01 | 84.5 / 65.8 | 10.8 s |
| eflomal-revisited | 9.31 | 86.3 / 97.0 | 60 s | **24.23** | 88.2 / 66.4 | 3.2 s |

| tool | en-fr medium AER (100 k) | P / R | wall | en-fr large AER (1.13 M) | P / R | wall |
|---|---:|---|---:|---:|---|---:|
| coalign, default | 10.10 | 92.4 / 86.8 | 0.3 s | 8.68 | 93.7 / 88.2 | 2.5 s |
| gizapp | 10.30 | 87.5 / 93.4 | 11.1 s | 6.95 | 91.9 / 95.0 | 103 s |
| MGIZA | 10.60 | 88.8 / 90.3 | 427 s | 7.38 | 92.2 / 93.3 | 5,132 s |
| fast_align | 16.97 | 78.7 / 91.7 | 14.7 s | 15.54 | 80.4 / 92.6 | 85 s |
| fastalign-revisited | 16.99 | 78.7 / 91.7 | 1.5 s | 15.56 | 80.3 / 92.6 | 10.3 s |
| eflomal | 8.35 | 90.2 / 94.0 | 17.0 s | 8.21 | 90.3 / 94.1 | 95 s |
| eflomal-revisited | **7.13** | 92.2 / 94.0 | 4.4 s | **6.78** | 92.3 / 94.6 | 23.3 s |

- **The default is the most accurate tool on en-is only** (second behind its own glossary option),
  by 1.5 AER over eflomal-revisited and 5.9 over gizapp, in 2–14 % of the others' wall time.
- **On ro-en it is the worst of the tools run** (31.74; fast_align 30.56, eflomal-revisited
  24.23). On en-fr medium it is behind eflomal-revisited (7.13) and eflomal (8.35), ahead of
  gizapp, MGIZA and the two fast_align builds. On en-fr large it is behind eflomal-revisited
  (6.78), gizapp (6.95), MGIZA (7.38) and eflomal (8.21), ahead of the two fast_align builds.
  (`eflomal-revisited --segment words`, not in the tables, is 25.10 on ro-en, 7.86 and 7.76 on
  en-fr: also ahead of the default.)
- **Why:** the default's output is one-to-one. Its precision is the highest on all four pairs, but
  its recall on ro-en and en-fr (54.0 and 88.2) is below the others' (62–68 and 93–95); it leaves
  29–37 % of tokens unaligned where gold leaves 5–23 %. Gold has 29 % (en-is), 51 % (ro-en) and
  82 % (en-fr) non-1-1 links, which a one-to-one output cannot produce. Its recall on rare
  words is also lower: at training frequency ≤ 1, ≤ 5 and ≤ 20 it is 33–47 % on ro-en against
  57–65 % for gizapp, MGIZA and eflomal-revisited.
- **Speed and memory:** 7–16× less wall time and 9–37× less CPU than eflomal-revisited, the most
  accurate external tool. Peak memory 4.4 GiB on en-is (eflomal 3.0, gizapp 7.9) and 1.2 GiB on
  en-fr large (gizapp 2.8, MGIZA 1.6). Single-thread time on en-is: 84 s.
- **Not measured:** MGIZA on en-is (several hours), run-to-run spread of the stochastic tools
  (eflomal, fast_align at 32 threads: one run scored), confidence intervals across tools.
- gizapp's published numbers come from a different machine and the full 447 en-fr gold
  sentences; compare only the rows here.

## How the default was chosen

The word-level ablation  found one winner on all three dev
pairs: 2D association with a diagonal prior, Moore's competitive linking with token selection C,
one feedback round, Moore C again. Pruning, smoothing and fertility caps above 1 did not help.
Subword first passes  helped on en-is (dev 5.45 against 6.12) and ro-en (27.96 against
29.38) and not on en-fr; BPE beat Unigram and character n-grams. The final matrix fixed one default for
every pair (dev 5.86 / 32.57 / 7.93 on en-is / ro-en / en-fr large; test 7.81 / 31.74 / 8.68),
which is significantly worse than the pair's own tuning on ro-en, so ro-en gets per-pair options
below rather than a size-dependent default. On seven further language pairs (cs-en, ja-en, en-hu, de-en, en-sv, en-et, en-sl; dev sets) the
default beats plain Max-θ on six (ja-en level), beats Moore's 3C on cs-en and en-sv, is level on
four and is worse on ja-en. The error analysis found that errors are recall on function
words and second partners; positional errors are 2.3–15.2 % of the default's, so neither positional
chaining nor many-to-many groups were built.

## Per-pair options and extras

The default's configuration is in `docs/PARAMETERS.md`. On en-is it takes 8.1 s and 4.4 GiB for
3.17 M sentence pairs at 32 threads (84 s on one thread).

The table lists only settings that beat the default on that pair's dev set with a paired 95 %
interval excluding 0. AER is on test.

| pair | option | test AER (default) | cost against the default on that pair |
|---|---|---|---|
| ro-en | `--metric mi --diag-prior 2 --first-token-select c:0.4 --theta 0 --feedback lpd:0.9 --fb-2d --token-select c:0.8 --fb-theta 0.025` (thresholds tuned on the ro-en dev set) | 28.29 (31.74) | ×1.2 time |
| ro-en | subword first pass: `train -g bpe:4000 --count-mode frequency`, then `align -g bpe:4000 --hybrid const:0.3 -m dice --fitness diag:2 --solver moore --token-select c:0.2 --theta 0` and the default's second pass | 26.96 (31.74) | ×1.7 time, ×2.3 memory |
| ro-en | subword first pass, Architecture A: BPE 4k, max-support, Dice on frequency counts | 27.28 (31.74) | ×1.8 time, ×1.8 memory |
| en-is | glossary and BÍN lemmas in the second pass: `train SRC TGT -o PREFIX --glossary IS-EN_glossary.tsv --bin SHsnid.csv --en-rules --gloss2 0.2 --glossary-blocks bonus` | 6.91 (7.81) | ×1.23 time, ×1.05 memory |
| en-is, ro-en, en-fr | the full research system (iterated feedback, log-linear fitness, stems, spans; the flags are in `coalign align --help`; not a recommended default) | en-is 5.07 (7.81), ro-en 25.60 (31.74), en-fr 6.80 (8.68) | ×13 time, ×4.8 memory on en-is (21.5 GiB); ×21 on en-fr |

**Optional resources (en-is; cargo features `glossary` and `morph`, on by default).** `train`
takes a bilingual glossary and a morphological analyser without turning the default pipeline
off:
- `--glossary IS-EN_glossary.tsv`: CLARIN-IS 20.500.12537/144, CC BY 4.0.
- `--bin SHsnid.csv`: BÍN in Sigrún's format, CC BY-SA 4.0. It is read at run time and nothing
  built from it is stored.
- `--en-rules`: English suffix rules.
- Weights: `--gloss γ` (first pass), `--gloss2 γ` (second pass), `--lemma L` (lemma-level
  association), and `--glossary-blocks bonus|links` for multiword entries.
- `coalign glossary-align SRC TGT -o PREFIX --glossary ... --bin ... --en-rules --glossary-match lemma`
  aligns with the glossary alone, with no corpus.
- Download both files yourself. Neither is distributed with the aligner.

On the seven other pairs the default beats plain Max-θ on six (ja-en is level). It beats
Moore's 3C on cs-en and en-sv, is level on four, and is worse on ja-en (dev).

