# swa-common

Shared infrastructure for the `statwordalign` aligners:

- `corpus`: line-aligned corpus reading (bytes, ASCII-whitespace tokens, `max_len`, duplicate
  merging with weights), vocabularies (0 = NULL, 1 = UNK, words from 2), GIZA++ `.vcb`/`.snt` I/O.
- `symmetrize`: `intersection`, `union`, `grow-diag`, `grow-diag-final`, `grow-diag-final-and`,
  identical to Moses `symal` (tested against a fixture produced by `symal`), plus Pharaoh
  parsing and formatting.
- `cancel`: process-wide cooperative cancellation (Ctrl-C from Python).

**Provenance.** Copied verbatim from `gizapp-core` in
[gizapp-revisited](https://github.com/steinst/gizapp-revisited) at commit `f187a97`; only the
crate path in the integration test changed. gizapp-revisited is not modified and does not depend on
this crate. If a bug is fixed in either copy, port the fix to the other. A diff against that commit
should show no changes in `src/`.

Licensed under MIT OR Apache-2.0.
