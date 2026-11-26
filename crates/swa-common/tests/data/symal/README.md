# symal fixture

`cases.txt` holds 47 hand-made and seeded-random sentence pairs, as `source length target length |
forward links | inverse links` (0-based `i-j`), covering empty sides, one-word sentences, pairs with
no links, many-to-one links in both directions and crossing links. `src.txt`, `tgt.txt`,
`fwd.pharaoh` and `inv.pharaoh` are derived from it.

The `expected.*` files, one per symmetrisation method, were produced by the reference `symal`
(used as a black box) with `make_fixture.py MGIZA_DIR`: the directional links are written as A3
files, joined with `giza2bal.pl`, and run through `symal` with the options for each method. Pairs
with an empty side are not given to the reference tools; their expected line is empty. The
fixture is only needed to be rebuilt if `cases.txt` changes.
