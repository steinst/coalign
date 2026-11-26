#!/usr/bin/env python3
"""Rebuild the expected symmetrisation files from cases.txt with the reference `symal`.

usage: make_fixture.py MGIZA_DIR   (directory holding giza2bal.pl and symal)

Each line of cases.txt is `src_len tgt_len | forward links | inverse links` (links `i-j`, 0-based,
source-target). Forward links give each target word at most one source word, inverse links each
source word at most one target word, as real directional alignments do. Pairs with an empty side are
left out of the A3 files (the reference tools never see them); their expected line is empty.
"""
import subprocess, sys, tempfile
from pathlib import Path

METHODS = {
    "intersection": "intersect:no:no:no",
    "union": "union:no:no:no",
    "grow-diag": "grow:yes:no:no",
    "grow-diag-final": "grow:yes:yes:no",
    "grow-diag-final-and": "grow:yes:yes:yes",
}
here = Path(__file__).parent
mgiza = Path(sys.argv[1])
def parse(s):
    return [tuple(map(int, x.split("-"))) for x in s.split()]

cases = []
for ln in (here / "cases.txt").read_text().splitlines():
    if not ln.strip() or ln.startswith("#"):
        continue
    dims, fwd, inv = [p.strip() for p in ln.split("|")]
    ls, lt = map(int, dims.split())
    assert len({j for _, j in parse(fwd)}) == len(parse(fwd)), ln
    assert len({i for i, _ in parse(inv)}) == len(parse(inv)), ln
    cases.append((ls, lt, fwd, inv))

def a3(direction):
    out = []
    for n, (ls, lt, fwd, inv) in enumerate(cases, 1):
        if ls == 0 or lt == 0:
            continue
        if direction == "fwd":
            gen, cond, links = [f"t{j}" for j in range(lt)], [f"s{i}" for i in range(ls)], [(i, j) for i, j in parse(fwd)]
            gl, cl = lt, ls
        else:
            gen, cond, links = [f"s{i}" for i in range(ls)], [f"t{j}" for j in range(lt)], [(j, i) for i, j in parse(inv)]
            gl, cl = ls, lt
        # A3: line 2 is the generated sentence, line 3 the conditioning one with the positions it generates
        groups = {k: [] for k in range(len(cond) + 1)}
        placed = {j for _, j in links}
        for c, g in links:
            groups[c + 1].append(g + 1)
        groups[0] = [g + 1 for g in range(gl) if g not in placed]
        # sentence lines in A3: first the generated-from sentence, then the conditioning one with groups
        out.append(f"# Sentence pair ({n}) source length {cl} target length {gl} alignment score : 1e-05\n")
        out.append(" ".join(gen) + " \n")
        out.append(" ".join(["NULL ({ " + " ".join(map(str, groups[0])) + " })"] + [f"{cond[k]} ({{ " + " ".join(map(str, groups[k + 1])) + " })" for k in range(len(cond))]) + " \n")
    return "".join(out)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    (td / "fwd.A3").write_text(a3("fwd"))
    (td / "inv.A3").write_text(a3("inv"))
    bal = subprocess.run([str(mgiza / "giza2bal.pl"), "-d", str(td / "fwd.A3"), "-i", str(td / "inv.A3")],
                         capture_output=True, text=True, check=True).stdout
    (td / "in.bal").write_text(bal)
    present = [n for n, c in enumerate(cases) if c[0] and c[1]]
    for name, opts in METHODS.items():
        a, d, f, b = opts.split(":")
        raw = td / "sym.raw"
        raw.unlink(missing_ok=True)
        r = subprocess.run([str(mgiza / "symal"), f"-alignment={a}", f"-diagonal={d}", f"-final={f}", f"-both={b}",
                            f"-i={td / 'in.bal'}", f"-o={raw}"], capture_output=True, text=True)
        if r.returncode or not raw.exists() or raw.stat().st_size == 0:
            sys.exit(f"symal failed for {name}: {r.stderr}")
        lines = [l.rsplit("{##}", 1)[-1].strip() for l in raw.read_text().split("\n")[: len(present)]]
        by = dict(zip(present, lines))
        (here / f"expected.{name}").write_text("".join(by.get(n, "") + "\n" for n in range(len(cases))))
(here / "src.txt").write_text("".join(" ".join(f"s{i}" for i in range(c[0])) + "\n" for c in cases))
(here / "tgt.txt").write_text("".join(" ".join(f"t{j}" for j in range(c[1])) + "\n" for c in cases))
(here / "fwd.pharaoh").write_text("".join(c[2] + "\n" for c in cases))
(here / "inv.pharaoh").write_text("".join(c[3] + "\n" for c in cases))
print(len(cases), "cases")
