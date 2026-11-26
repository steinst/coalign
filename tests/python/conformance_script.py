"""Exercise the API shared by gizapp and coalign and print what was observed as JSON.

Usage: ``python conformance_script.py gizapp|coalign``. It is run once per package by
``test_conformance.py``, which compares the two outputs. Only structure is recorded (types,
names, counts, error types and messages), never the links themselves: the two aligners differ.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

PKG = sys.argv[1]
pkg = importlib.import_module(PKG)
obs: dict[str, object] = {}

# gizapp trains IBM models; keep its run short. coalign has no such argument; its default
# gives one joint alignment, so the comparison of the two-direction API uses
# Max-θ (lists the default as a difference).
TRAIN_KW = {"scheme": "1^2 H^2"} if PKG == "gizapp" else {"solver": "max-theta"}

SRC = [["a", "b", "c"], [], ["d"] * 5, ["a", "b", "c"], ["c", "b", "a"], ["b", "a"], ["a", "c"]] * 6
TGT = [
    ["x", "y", "z"],
    ["w"],
    ["v"] * 5,
    ["x", "y", "z"],
    ["z", "y", "x"],
    ["y", "x"],
    ["x", "z"],
] * 6


def err(fn):
    try:
        fn()
    except BaseException as e:  # noqa: BLE001
        return [type(e).__name__, str(e)]
    return ["no error", ""]


def kinds(fn, names):
    sig = inspect.signature(fn)
    return [
        [n, str(sig.parameters[n].kind), repr(sig.parameters[n].default)]
        for n in names
        if n in sig.parameters
    ]


# -- module surface -----------------------------------------------------------------------
obs["module.all"] = sorted(pkg.__all__)
obs["module.methods"] = list(pkg.METHODS)
obs["module.version_is_semver"] = pkg.__version__.count(".") == 2
obs["module.has_py_typed"] = os.path.exists(os.path.join(os.path.dirname(pkg.__file__), "py.typed"))
obs["model.public_names"] = sorted(n for n in dir(pkg.Model) if not n.startswith("_"))
obs["progress.fields"] = [f for f in pkg.Progress.__dataclass_fields__]
obs["null_handler"] = any(
    isinstance(h, logging.NullHandler) for h in logging.getLogger(PKG).handlers
)

# -- signatures ---------------------------------------------------------------------------
obs["sig.train.common"] = kinds(pkg.train, ["src", "tgt", "threads", "max_len", "callback"])
obs["sig.train.positional"] = [
    n
    for n, p in inspect.signature(pkg.train).parameters.items()
    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
]
obs["sig.train.keyword_only"] = [
    n for n, p in inspect.signature(pkg.train).parameters.items() if p.kind == p.KEYWORD_ONLY
]
for m in ("alignments", "write_alignments", "align", "align_many"):
    obs[f"sig.{m}.positional"] = [
        n
        for n, p in inspect.signature(getattr(pkg.Model, m)).parameters.items()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    obs[f"sig.{m}.keyword_only"] = [
        n
        for n, p in inspect.signature(getattr(pkg.Model, m)).parameters.items()
        if p.kind == p.KEYWORD_ONLY
    ]
    obs[f"sig.{m}.defaults"] = kinds(
        getattr(pkg.Model, m), ["symmetrize", "direction", "threads", "format"]
    )
for f in ("symmetrize", "symmetrize_many", "parse_pharaoh"):
    obs[f"sig.{f}"] = str(inspect.signature(getattr(pkg, f)))

# -- training, progress, logging ----------------------------------------------------------
events: list = []
records: list = []


class Collect(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())


logging.getLogger(PKG).addHandler(Collect())
logging.getLogger(PKG).setLevel(logging.INFO)
model = pkg.train(SRC, TGT, threads=2, max_len=4, callback=events.append, **TRAIN_KW)
obs["train.returns"] = type(model).__name__
obs["train.events_are_progress"] = all(isinstance(e, pkg.Progress) for e in events) and bool(events)
obs["train.event_types"] = sorted(
    {type(getattr(e, f)).__name__ for e in events for f in ("phase", "seconds", "iteration")}
)
obs["train.events_logged"] = len(records) >= len(events) > 0
obs["train.event_str_starts_with_bracket"] = all(str(e).startswith("[") for e in events)
obs["progress.frozen"] = err(lambda: setattr(events[0], "phase", "x"))[0]
obs["train.phases"] = sorted({e.phase for e in events})  # documented to differ

# -- introspection ------------------------------------------------------------------------
obs["model.directions"] = list(model.directions)
obs["model.directions_type"] = type(model.directions).__name__
obs["model.vocab"] = [model.src_vocab_size, model.tgt_vocab_size]
obs["model.has_training_alignments"] = model.has_training_alignments
obs["model.corpus_stats"] = model.corpus_stats
obs["model.scheme_type"] = type(model.scheme).__name__
obs["model.scheme"] = model.scheme  # documented to differ
obs["model.repr_prefix"] = repr(model).split(" ")[0]

# -- alignments ---------------------------------------------------------------------------
al = model.alignments()
obs["al.type"] = type(al).__name__
obs["al.len"] = len(al)
obs["al.skipped_empty"] = [al[1] == [], al[2] == []]
obs["al.duplicate_lines_equal"] = al[0] == al[3]
obs["al.item_types"] = [type(al[0]).__name__, type(al[0][0]).__name__ if al[0] else "empty"]
obs["al.sorted_and_in_range"] = all(
    links == sorted(links) and all(0 <= i < len(s) and 0 <= j < len(t) for i, j in links)
    for links, s, t in zip(al, SRC, TGT)
)
obs["al.protocol"] = [
    al[0] == next(iter(al)) == al.to_list()[0],
    al[-1] == al[len(al) - 1],
    al[1:3] == [al[1], al[2]],
    al.pharaoh(0) == " ".join(f"{i}-{j}" for i, j in al[0]),
    err(lambda: al[len(al)])[0],
    err(lambda: al["x"])[0],
    err(lambda: al.pharaoh(len(al)))[0],
]
for d in model.directions:
    obs[f"al.direction.{d}.len"] = len(model.alignments(direction=d))
for m in pkg.METHODS:
    obs[f"al.symmetrize.{m}.len"] = len(model.alignments(symmetrize=m))
obs["al.default_is_gdfa"] = al.to_list() == model.alignments("grow-diag-final-and").to_list()
fwd, inv = model.alignments(direction="fwd"), model.alignments(direction="inv")
obs["al.sym_matches_function"] = all(
    model.alignments(symmetrize=m)[k] == pkg.symmetrize(fwd[k], inv[k], len(SRC[k]), len(TGT[k]), m)
    for m in pkg.METHODS
    for k in (0, 4, 5)
)
obs["al.errors"] = [
    err(lambda: model.alignments(symmetrize="union", direction="fwd")),
    err(lambda: model.alignments(symmetrize="bogus"))[0],
    err(lambda: model.alignments(direction="sideways"))[0],
    err(lambda: model.write_alignments("/tmp/x", format="xml"))[0],
]

# -- write_alignments ---------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, "o.align")
    model.write_alignments(p, symmetrize="union")
    lines = Path(p).read_text().split("\n")
    obs["write.pharaoh_ok"] = lines.pop() == "" and lines == [
        model.alignments(symmetrize="union").pharaoh(i) for i in range(len(SRC))
    ]
    q = os.path.join(tmp, "w.align")
    al.write(q)
    obs["write.alignments_write_lines"] = Path(q).read_text().count("\n")
    obs["write.a3"] = err(
        lambda: model.write_alignments(os.path.join(tmp, "a3"), format="a3", direction="fwd")
    )[0]

    # -- save / load ----------------------------------------------------------------------
    path = os.path.join(tmp, "m.model")
    model.save(path)
    loaded = pkg.Model.load(path)
    obs["load.returns"] = type(loaded).__name__
    obs["load.directions"] = list(loaded.directions)
    obs["load.vocab_equal"] = [loaded.src_vocab_size, loaded.tgt_vocab_size] == obs["model.vocab"]
    obs["load.has_training_alignments"] = loaded.has_training_alignments
    obs["load.corpus_stats"] = loaded.corpus_stats
    obs["load.scheme_equal"] = loaded.scheme == model.scheme
    obs["load.alignments_error"] = err(lambda: loaded.alignments())[0]
    obs["load.alignments_message_has"] = (
        "no training alignments" in err(lambda: loaded.alignments())[1]
    )
    obs["load.write_error"] = err(lambda: loaded.write_alignments(os.path.join(tmp, "x")))[0]
    obs["load.missing"] = err(lambda: pkg.Model.load(os.path.join(tmp, "nope")))[0]
    bad = os.path.join(tmp, "bad.model")
    Path(bad).write_bytes(b"this is not a model file at all")
    obs["load.bad"] = [
        err(lambda: pkg.Model.load(bad))[0],
        "bad.model" in err(lambda: pkg.Model.load(bad))[1],
    ]
    data = Path(path).read_bytes()
    trunc = os.path.join(tmp, "trunc.model")
    Path(trunc).write_bytes(data[: len(data) // 2])
    obs["load.truncated"] = [
        err(lambda: pkg.Model.load(trunc))[0],
        "trunc.model" in err(lambda: pkg.Model.load(trunc))[1],
    ]
    obs["save.bad_dir"] = err(lambda: model.save(os.path.join(tmp, "no-dir", "m")))[0]

    # -- align / align_many ---------------------------------------------------------------
    s5, t5 = ["a", "b", "c"], ["x", "y", "z"]
    one = loaded.align(s5, t5)
    obs["align.type"] = [type(one).__name__, type(one[0]).__name__ if one else "empty"]
    obs["align.string_equals_tokens"] = loaded.align("a b c", "x y z") == one
    obs["align.symmetrize_and_direction_accepted"] = [
        type(loaded.align(s5, t5, symmetrize="union")).__name__,
        type(loaded.align(s5, t5, direction="fwd")).__name__,
    ]
    obs["align.empty"] = [loaded.align([], ["x"]), loaded.align(["a"], [])]
    obs["align.unknown_words_ok"] = type(loaded.align(["zzz", "a"], ["qqq", "x"])).__name__
    many = loaded.align_many(SRC, TGT)
    obs["align_many.type"] = type(many).__name__
    obs["align_many.len"] = len(many)
    sf, tf = os.path.join(tmp, "s.txt"), os.path.join(tmp, "t.txt")
    Path(sf).write_text("".join(" ".join(s) + "\n" for s in SRC))
    Path(tf).write_text("".join(" ".join(t) + "\n" for t in TGT))
    obs["align_many.files_equal_lists"] = (
        loaded.align_many(sf, tf, threads=1).to_list() == many.to_list()
    )
    obs["align_many.threads_equal"] = (
        loaded.align_many(SRC, TGT, threads=3).to_list() == many.to_list()
    )
    obs["align_many.matches_align"] = [
        many[0] == loaded.align(SRC[0], TGT[0]),
        many[4] == loaded.align(SRC[4], TGT[4]),
    ]
    obs["align_many.errors"] = [
        err(lambda: loaded.align_many(SRC[:2], TGT[:1])),
        err(lambda: loaded.align_many(SRC[:2], TGT[:2], threads=-2))[0],
        err(lambda: loaded.align([1, 2], ["a"])),
    ]
    obs["train.from_files_stats_equal"] = (
        pkg.train(sf, tf, max_len=4, **TRAIN_KW).corpus_stats == model.corpus_stats
    )

# -- training errors ----------------------------------------------------------------------
obs["train.errors"] = [
    err(lambda: pkg.train(SRC[:3], TGT[:2], **TRAIN_KW)),
    err(lambda: pkg.train([["a"], ["a b"]], [["x"], ["y"]], **TRAIN_KW)),
    err(lambda: pkg.train([["a"]], [[1]], **TRAIN_KW)),
    err(lambda: pkg.train(5, [["a"]], **TRAIN_KW)),
    err(lambda: pkg.train("does-not-exist.en", "does-not-exist.fr", **TRAIN_KW))[0],
    err(lambda: pkg.train([[]], [["a"]], **TRAIN_KW)),
    err(lambda: pkg.train(SRC[:5], TGT[:5], threads=-1, **TRAIN_KW)),
    err(lambda: pkg.train(SRC[:5], TGT[:5], max_len=0, **TRAIN_KW)),
    err(lambda: pkg.train(SRC[:5], TGT[:5], callback=3, **TRAIN_KW)),
]


class Boom(Exception):
    pass


def boom(_):
    raise Boom("stop")


obs["train.callback_exception"] = err(lambda: pkg.train(SRC, TGT, callback=boom, **TRAIN_KW))

# -- symmetrisation functions -------------------------------------------------------------
f_, i_ = [(0, 0), (1, 1), (2, 3)], [(0, 0), (1, 2), (2, 3), (3, 3)]
obs["symmetrize.results"] = {m: pkg.symmetrize(f_, i_, 4, 4, m) for m in pkg.METHODS}
obs["symmetrize.default"] = pkg.symmetrize(f_, i_, 4, 4) == pkg.symmetrize(
    f_, i_, 4, 4, "grow-diag-final-and"
)
obs["symmetrize_many.results"] = {
    m: pkg.symmetrize_many([f_, []], [i_, []], [4, 2], [4, 2], m) for m in pkg.METHODS
}
obs["symmetrize.errors"] = [
    err(lambda: pkg.symmetrize([(5, 0)], [], 2, 2)),
    err(lambda: pkg.symmetrize([], [], 2, 2, "bogus")),
    err(lambda: pkg.symmetrize_many([[]], [[]], [1, 2], [1], "union")),
    err(lambda: pkg.parse_pharaoh("0-x")),
]
obs["parse_pharaoh"] = [pkg.parse_pharaoh("0-1 2-3"), pkg.parse_pharaoh("")]

json.dump(obs, sys.stdout, sort_keys=True, default=str)
