# Model file format, version 1 (frozen)

`Model.save()` and `coalign train --save` write this format; `Model.load()` and
`coalign align MODEL ...` read it. Version 1 is frozen: a file written by any release that
writes version 1 loads in every later release that reads version 1, and loading and saving it
again gives the same bytes. The loader refuses any other version with
`invalid model file: unsupported version N (this build reads version 1)`.

The committed test files are `tests/fixtures/model-v1/{word,bpe,mixed}.coalign`, with the text
they were trained on, the sentences they align and the alignments they must give. They were
written by 0.1.0 (`meta.tool_version`). Two tests hold the freeze:
`crates/coalign/tests/model_v1.rs` (loads, aligns, writes back byte for byte, refuses
version 2 and damaged files) and `tests/python/test_model_v1.py` (the same from Python). If one
of them fails, the format changed, and the change needs version 2 and a reader for version 1,
not a new fixture.

## What a model holds, and what it does not

It holds the vocabularies, the sentence-level co-occurrence counts, and for each trained subword
granularity the segmenters, the word-to-unit tables and the unit counts. It holds the default
*metric*, granularity and projection, **not** the solver, θ, `normalize`, feedback or any other
link-selection option: those are options of `align`, and a loaded model uses the defaults
(`docs/PARAMETERS.md`). Nothing is stored that was built from the optional resources (glossary,
BÍN). Morfessor granularities are experimental and cannot be saved.

## Layout

All integers are little-endian. "Pad" means zero bytes up to a multiple of 8 from the start of
the file.

| section | content |
|---|---|
| magic | `TWODALGN`, 8 bytes |
| version | `u32` = 1 |
| meta | `u64` length, UTF-8 JSON (a flat object, at most 1 MiB), pad |
| vocabularies | source, then target: `u64` n real words, then per word `u64` byte length, bytes, `u64` frequency; pad after each vocabulary. Ids 0 (NULL) and 1 (UNK) are implicit, ids 2.. follow in order |
| counts | `u64` N (pairs), then `src_df` and `tgt_df` (the document frequencies of the two sides, `u32` arrays), `row_ptr` (a `u64` array), `cols` and `counts` (`u32` arrays). An array is a `u64` element count, the little-endian elements, pad. Rows are source ids, columns target ids, in compressed sparse row form |
| units | `u64` number of extra granularities (at most 64), then that many sections (below) |
| end | `ENDTWODA`, 8 bytes |

**meta** keys: `tool_version`, `max_len`, `dedup`, `corpus_fingerprint` and `counts_fingerprint`
(16 hex digits), `lines`, `pairs`, `empty`, `too_long`, `duplicates`, `default_metric`
(`mi`, `mi-pos`, `dice`, `ppmi`, `llr-pos`). `default_granularity` and `default_projection` are
written only when the default granularity is not `word`, so that a word-level model is
byte-identical to the first files of this format. The reader accepts their absence.

**Granularity section**: `u64` length, UTF-8 JSON, pad; then for the source side and the target
side: the segmenter's own data and the segmentation table; then that granularity's counts, in the
format of the word counts above.
- JSON keys: `name`, `kind` (the segmenter: `identity`, `bpe`, `unigram` or `chargram`),
  `boundary`, `min_freq`, `requested`, `count_mode`, `corpus_fingerprint`, `counts_fingerprint`,
  `src_table_fingerprint` and `tgt_table_fingerprint` (each table's fingerprint covers the
  ordered words it was built for, so a table cannot be attached to other words). The plain keys
  hold the source side's parameters. `tgt_kind`, `tgt_boundary`, `tgt_min_freq` and
  `tgt_requested` are written only when the target side's differ (asymmetric models such as
  `bpe:2/bpe:3` or `unigram:20/chargram:2-3`).
- Segmenter data: `identity` has none. `bpe`: `u64` alphabet size, the unit vocabulary (the
  vocabulary format above, frequencies = unit token counts), the merges as a `u32` array of
  (left, right, result) triples. `unigram`: `u64` alphabet size, the unit vocabulary, the log
  probabilities as `u32` bit patterns of `f32`. `chargram`: the unit vocabulary.
- Segmentation table: offsets (`u32` array, one per word id + 1), piece units (`u32` array),
  piece spans (`u32` array, start | end << 16).
- `u32` arrays are written as a `u64` element count, the elements, pad.

## What the loader checks

It never allocates more than the bytes that remain, checks every length against them, refuses
a count of granularities above 64, validates the counts structurally (row pointers, column
order, ids in range) and compares them with `counts_fingerprint`, and checks each granularity's
tables against the words they were trained on. A truncated, damaged or foreign file gives an
error (`ValueError` in Python, `invalid model file: ...` in the CLI), never a panic.

## Compatibility rules

- A new field may be added to a JSON section only as an optional key that older readers of
  version 1 ignore and that is omitted when it has its default value, so that existing files do
  not change.
- Anything else (a new section, a changed layout, a different meaning of an existing field) is
  version 2. A version 2 reader must still read version 1.
- Saves are atomic (a uniquely named temporary file in the destination directory, synced, then
  renamed), so concurrent saves leave one complete model.
- Counts are `u32`. Training checks this for non-binary unit counts, and feedback counts are
  checked at the table boundary. Word counting and binary unit counting are not checked
  (README, "Known limits").
