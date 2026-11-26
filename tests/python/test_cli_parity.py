"""The Python API gives byte-identical output to the Rust CLI (same code path, same flags).

Needs the CLI binary (``cargo build --release -p coalign``, or ``COALIGN_BIN``). The
en-fr medium comparison also needs ``reference/data/corpora/enfr/`` and is skipped without it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import coalign
from conftest import make_corpus, noisy_corpus

ROOT = Path(__file__).resolve().parents[2]


def _binary() -> Path | None:
    env = os.environ.get("COALIGN_BIN")
    if env:
        return Path(env)
    for kind in ("release", "debug"):
        p = ROOT / "target" / kind / "coalign"
        if p.exists():
            return p
    return None


BIN = _binary()
pytestmark = pytest.mark.skipif(BIN is None, reason="the coalign CLI is not built")


def cli_train(src: Path, tgt: Path, prefix: Path, *args: str) -> None:
    subprocess.run(
        [str(BIN), "train", str(src), str(tgt), "-o", str(prefix), "-q", "-t", "2", *args],
        check=True,
    )


def write(path: Path, sentences) -> Path:
    path.write_text("".join(" ".join(s) + "\n" for s in sentences), encoding="utf-8")
    return path


CASES = [
    # (python train kwargs, CLI flags, [(python alignments kwargs, CLI output name)])
    # The default pipeline: no keyword, no flag.
    ({}, [], [({}, "joint"), ({"direction": "joint"}, "joint")]),
    (
        {"solver": "max-theta"},
        ["-s", "union", "-s", "intersection", "-s", "grow-diag-final-and"],
        [
            ({}, "grow-diag-final-and"),
            ({"symmetrize": "union"}, "union"),
            ({"symmetrize": "intersection"}, "intersection"),
            ({"direction": "fwd"}, "fwd"),
            ({"direction": "inv"}, "inv"),
        ],
    ),
    (
        {"metric": "dice", "theta": 0.05, "normalize": False},
        ["--metric", "dice", "--theta", "0.05", "--raw", "-s", "union"],
        [({"symmetrize": "union"}, "union"), ({"direction": "inv"}, "inv")],
    ),
    (
        {"solver": "threshold-all", "theta": 0.3},
        ["--solver", "threshold-all", "--theta", "0.3"],
        [({}, "joint"), ({"direction": "joint"}, "joint")],
    ),
    (
        {"metric": "llr-pos", "theta": 0.1},
        ["--metric", "llr-pos", "--theta", "0.1"],
        [({}, "grow-diag-final-and")],
    ),
    ({"solver": "greedy"}, ["--solver", "greedy"], [({}, "joint")]),
    (
        {"solver": "greedy", "src_fertility": 1, "candidates": "union:2", "theta": 0.05},
        ["--solver", "greedy", "--src-fertility", "1", "--candidates", "union:2"]
        + ["--theta", "0.05"],
        [({}, "joint"), ({"direction": "joint"}, "joint")],
    ),
    (
        {"solver": "greedy", "tgt_fertility": 0, "budget": 0.8, "penalty": 0.01},
        ["--solver", "greedy", "--tgt-fertility", "0", "--budget", "0.8", "--penalty", "0.01"],
        [({}, "joint")],
    ),
    (
        {"solver": "greedy", "normalize": False, "theta": 0.0, "candidates": "reciprocal"},
        ["--solver", "greedy", "--raw", "--theta", "0", "--candidates", "reciprocal"],
        [({}, "joint")],
    ),
    # submodular objectives, full greedy, row weights, word-dependent caps.
    (
        {"solver": "greedy", "alpha": 0.5, "theta": 0.02, "word_caps": "at-least"},
        ["--solver", "greedy", "--alpha", "0.5", "--theta", "0.02", "--word-caps", "at-least"],
        [({}, "joint")],
    ),
    (
        {"solver": "greedy", "alpha": 0.25, "lam": 0.5, "lazy": False, "weights": "row"},
        ["--solver", "greedy", "--alpha", "0.25", "--lambda", "0.5", "--full-greedy"]
        + ["--weights", "row"],
        [({}, "joint")],
    ),
]


@pytest.mark.parametrize("n_pairs", [600, 12_000])  # the larger run uses the hybrid lexicon
def test_train_outputs_equal_cli(tmp_path, n_pairs):
    sents = make_corpus(n=n_pairs, vocab=300, max_len=25, seed=4)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    for k, (py_kw, cli_flags, outputs) in enumerate(CASES):
        prefix = tmp_path / f"cli{k}"
        cli_train(src, tgt, prefix, *cli_flags)
        model = coalign.train(src, tgt, threads=2, **py_kw)
        for kw, name in outputs:
            out = tmp_path / f"py{k}.{name}"
            model.alignments(**kw).write(out)
            expected = Path(f"{prefix}.{name}.pharaoh").read_text()
            assert out.read_text() == expected, (py_kw, kw, name)


def test_saved_model_files_and_align_equal_cli(tmp_path):
    sents = make_corpus(n=12_000, vocab=300, max_len=25, seed=8)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    cli_model = tmp_path / "cli.model"
    cli_train(src, tgt, tmp_path / "t", "--save", str(cli_model), "--metric", "dice")
    py_model = tmp_path / "py.model"
    coalign.train(src, tgt, metric="dice").save(py_model)
    assert py_model.read_bytes() == cli_model.read_bytes()

    new_s, new_t = (
        write(tmp_path / "n.src", sents[0][:700]),
        write(tmp_path / "n.tgt", sents[1][:700]),
    )
    cli_out = tmp_path / "cli.align"
    subprocess.run(
        [str(BIN), "align", str(cli_model), str(new_s), str(new_t), "-o", str(cli_out), "-q"],
        check=True,
    )
    loaded = coalign.Model.load(py_model)
    out = tmp_path / "py.align"
    loaded.align_many(new_s, new_t).write(out)
    assert out.read_text() == cli_out.read_text()


MEDIUM = ROOT / "reference" / "data" / "corpora" / "enfr"


@pytest.mark.skipif(not (MEDIUM / "medium.src").exists(), reason="en-fr corpora not present")
def test_en_fr_medium_equals_cli(tmp_path):
    src, tgt = MEDIUM / "medium.src", MEDIUM / "medium.tgt"
    cli_train(src, tgt, tmp_path / "cli", "-s", "union", "-s", "grow-diag-final-and")
    model = coalign.train(src, tgt, threads=2, solver="max-theta")
    for kw, name in (
        ({"symmetrize": "union"}, "union"),
        ({}, "grow-diag-final-and"),
        ({"direction": "fwd"}, "fwd"),
        ({"direction": "inv"}, "inv"),
    ):
        out = tmp_path / f"py.{name}"
        model.alignments(**kw).write(out)
        assert out.read_text() == Path(f"{tmp_path}/cli.{name}.pharaoh").read_text(), name


# -- unit level (projections, hybrid evidence and re-solve) ----------------------------

#: Granularity training options: (python train kwargs, CLI train flags).
GRANULARITIES = {
    "bpe": ({"granularity": "bpe:60"}, ["--granularity", "bpe:60"]),
    "identity": ({"granularity": "identity"}, ["--granularity", "identity"]),
    "sides": ({"granularity": "identity/bpe:60"}, ["--granularity", "identity/bpe:60"]),
    "merged": (
        {"granularity": "bpe:60", "boundary": "merged", "bpe_min_freq": 3},
        ["--granularity", "bpe:60", "--boundary", "merged", "--min-freq", "3"],
    ),
    "frequency": (
        {"granularity": "identity", "count_mode": "frequency", "metric": "dice"},
        ["--granularity", "identity", "--count-mode", "frequency", "--metric", "dice"],
    ),
}

#: Pairs of the synthetic corpus have 3-25 words of 1-3 BPE units each, so max_units=30 sends
#: a part of them (not all) to the word-level fallback.
FALLBACK = 30

UNIT_CASES = [
    # (granularity key, python alignment kwargs, CLI flags, output names)
    (
        "bpe",
        {},
        ["-s", "union", "-s", "grow-diag-final-and"],
        ["fwd", "inv", "grow-diag-final-and", "union"],
    ),
    ("bpe", {"projection": "max-support"}, ["--projection", "max-support"], ["fwd", "inv"]),
    (
        "bpe",
        {"projection": "coverage:0.8", "metric": "dice"},
        ["--projection", "coverage:0.8", "--metric", "dice"],
        ["grow-diag-final-and", "inv"],
    ),
    ("bpe", {"projection": "norm-support:0.5"}, ["--projection", "norm-support:0.5"], ["fwd"]),
    ("bpe", {"projection": "re-solve"}, ["--projection", "re-solve"], ["fwd", "inv"]),
    (
        "bpe",
        {"projection": "re-solve:max", "solver": "threshold-all", "theta": 0.3},
        ["--projection", "re-solve:max", "--solver", "threshold-all", "--theta", "0.3"],
        ["joint"],
    ),
    ("bpe", {"unit_symmetrize": "grow-diag"}, ["--unit-symmetrize", "grow-diag"], ["joint"]),
    (
        "bpe",
        {"max_units": FALLBACK},
        ["--max-units", str(FALLBACK)],
        ["fwd", "inv", "grow-diag-final-and"],
    ),
    (
        "bpe",
        {"max_units": FALLBACK, "projection": "re-solve"},
        ["--max-units", str(FALLBACK), "--projection", "re-solve"],
        ["fwd", "inv"],
    ),
    ("bpe", {"hybrid": "const:0.2"}, ["--hybrid", "const:0.2"], ["fwd", "inv"]),
    # The diagonal prior applies to the aggregated matrix of a hybrid first pass.
    (
        "bpe",
        {"hybrid": "const:0.2", "diag_prior": 2.0},
        ["--hybrid", "const:0.2", "--diag-prior", "2"],
        ["fwd", "inv"],
    ),
    (
        "bpe",
        {"hybrid": "freq:10:rank:max"},
        ["--hybrid", "freq:10:rank:max"],
        ["grow-diag-final-and"],
    ),
    (
        "bpe",
        {"projection": "hybrid:const:0.2:rank", "max_units": FALLBACK},
        ["--hybrid", "const:0.2:rank", "--max-units", str(FALLBACK)],
        ["fwd", "inv"],
    ),
    (
        "bpe",
        {"min_piece_chars": 2, "affix_cap": 0.5},
        ["--min-piece-chars", "2", "--affix-cap", "0.5"],
        ["fwd", "inv"],
    ),
    # The greedy solver at unit level, with re-solve and on hybrid evidence.
    ("bpe", {"solver": "greedy"}, ["--solver", "greedy"], ["joint"]),
    (
        "bpe",
        {"solver": "greedy", "src_fertility": 1, "candidates": "union:3", "theta": 0.05},
        ["--solver", "greedy", "--src-fertility", "1", "--candidates", "union:3"]
        + ["--theta", "0.05"],
        ["joint"],
    ),
    (
        "bpe",
        {"solver": "greedy", "projection": "re-solve:max", "src_fertility": 2},
        ["--solver", "greedy", "--projection", "re-solve:max", "--src-fertility", "2"],
        ["joint"],
    ),
    (
        "bpe",
        {"solver": "greedy", "hybrid": "freq:10:rank", "budget": 1.0},
        ["--solver", "greedy", "--hybrid", "freq:10:rank", "--budget", "1"],
        ["joint"],
    ),
    (
        "bpe",
        {"solver": "greedy", "max_units": FALLBACK, "projection": "max-support"},
        ["--solver", "greedy", "--max-units", str(FALLBACK), "--projection", "max-support"],
        ["joint"],
    ),
    # submodular greedy at unit level, re-solve with word caps, hybrid evidence.
    (
        "bpe",
        {"solver": "greedy", "alpha": 0.5, "lam": 0.75, "theta": 0.01},
        ["--solver", "greedy", "--alpha", "0.5", "--lambda", "0.75", "--theta", "0.01"],
        ["joint"],
    ),
    (
        "bpe",
        {"solver": "greedy", "projection": "re-solve", "alpha": 0.5, "word_caps": "printed"},
        ["--solver", "greedy", "--projection", "re-solve", "--alpha", "0.5"]
        + ["--word-caps", "printed"],
        ["joint"],
    ),
    (
        "bpe",
        {
            "solver": "greedy",
            "hybrid": "const:0.5",
            "alpha": 0.75,
            "weights": "row",
            "word_caps": "at-least:0.9",
        },
        ["--solver", "greedy", "--hybrid", "const:0.5", "--alpha", "0.75", "--weights", "row"]
        + ["--word-caps", "at-least:0.9"],
        ["joint"],
    ),
    ("identity", {}, [], ["fwd", "inv", "grow-diag-final-and"]),
    (
        "identity",
        {"solver": "greedy", "src_fertility": 1},
        ["--solver", "greedy", "--src-fertility", "1"],
        ["joint"],
    ),
    ("identity", {"hybrid": "const:0.3"}, ["--hybrid", "const:0.3"], ["fwd"]),
    ("sides", {"projection": "max-support"}, ["--projection", "max-support"], ["fwd", "inv"]),
    ("merged", {}, [], ["fwd", "inv"]),
    ("frequency", {}, [], ["fwd", "inv"]),
]


@pytest.mark.parametrize("n_pairs", [600, 12_000])  # the larger run uses the hashed lexicons
def test_unit_training_alignments_equal_cli(tmp_path, n_pairs):
    sents = make_corpus(n=n_pairs, vocab=300, max_len=25, seed=5)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    models = {}
    fwd_outputs = {}
    for k, (gran, py_kw, cli_flags, names) in enumerate(UNIT_CASES):
        train_kw, train_flags = GRANULARITIES[gran]
        if gran not in models:
            models[gran] = coalign.train(src, tgt, threads=2, **train_kw)
        prefix = tmp_path / f"cli{k}"
        cli_train(src, tgt, prefix, *train_flags, *cli_flags)
        for name in names:
            kw = dict(py_kw)
            if name in ("fwd", "inv", "joint"):
                kw["direction"] = name
            else:
                kw["symmetrize"] = name
            out = tmp_path / f"py{k}.{name}"
            models[gran].alignments(**kw).write(out)
            expected = Path(f"{prefix}.{name}.pharaoh").read_text()
            assert out.read_text() == expected, (gran, py_kw, name)
            if name == "fwd" and gran == "bpe":
                fwd_outputs[k] = expected
    # Every bpe case is distinguishable (a keyword that was ignored would show here). Identity
    # cases are not: identity units are the words, so they equal word level by design; the
    # boundary and min_freq options show in the saved model (test_unit_training_options_saved).
    out = fwd_outputs
    same = [(a, b) for a in out for b in out if a < b and out[a] == out[b]]
    assert not same, same


def test_unit_fallbacks_happen(tmp_path):
    """FALLBACK sends some, not all, pairs of the synthetic corpus to word level."""
    sents = make_corpus(n=600, vocab=300, max_len=25, seed=5)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    out = subprocess.run(
        [str(BIN), "train", str(src), str(tgt), "-o", str(tmp_path / "x"), "-t", "2"]
        + ["--granularity", "bpe:60", "--max-units", str(FALLBACK)],
        check=True,
        capture_output=True,
        text=True,
    )
    fallbacks = int(next(ln for ln in out.stderr.splitlines() if "fallbacks" in ln).split()[1])
    assert 0 < fallbacks < 600, fallbacks


def new_text(tmp_path: Path, sents) -> tuple[Path, Path]:
    """700 training lines plus lines with words unknown to the model (segmented at unit
    level) and an empty side."""
    extra_s = [["s12x7", "s3", "zz9"], ["s1", "s2"], [], ["s5", "s5q", "s77"]]
    extra_t = [["t12", "t3y", "t9"], ["t1", "qq"], ["t4"], ["t5", "t77"]]
    return (
        write(tmp_path / "n.src", sents[0][:700] + extra_s),
        write(tmp_path / "n.tgt", sents[1][:700] + extra_t),
    )


def cli_align(model: Path, src: Path, tgt: Path, *args: str) -> None:
    subprocess.run(
        [str(BIN), "align", str(model), str(src), str(tgt), "-q", "-t", "2", *args], check=True
    )


ALL_OUTPUTS = ["fwd", "inv", *coalign.METHODS]


def output_kw(name: str) -> dict:
    return {"direction": name} if name in ("fwd", "inv", "joint") else {"symmetrize": name}


@pytest.mark.parametrize("max_units", [None, FALLBACK])
def test_unit_saved_model_and_align_equal_cli(tmp_path, max_units):
    sents = make_corpus(n=3000, vocab=300, max_len=25, seed=9)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    cli_model = tmp_path / "cli.model"
    cli_train(src, tgt, tmp_path / "t", "--save", str(cli_model), "--granularity", "bpe:60")
    py_model = tmp_path / "py.model"
    coalign.train(src, tgt, granularity="bpe:60").save(py_model)
    assert py_model.read_bytes() == cli_model.read_bytes()

    loaded = coalign.Model.load(py_model)
    assert loaded.granularities == ("word", "bpe:60")
    assert (loaded.default_granularity, loaded.default_projection) == ("bpe:60", "any-link")
    new_s, new_t = new_text(tmp_path, sents)
    mu_flags = [] if max_units is None else ["--max-units", str(max_units)]
    mu_kw = {} if max_units is None else {"max_units": max_units}

    # The model's default (any-link at bpe:60), as `align -o`.
    cli_out = tmp_path / "cli.default"
    cli_align(cli_model, new_s, new_t, "-o", str(cli_out), *mu_flags)
    out = tmp_path / "py.default"
    loaded.align_many(new_s, new_t, threads=2, **mu_kw).write(out)
    assert out.read_text() == cli_out.read_text()

    # A sweep of projections and hybrid configurations, as `align --write-all`.
    projections = ["any-link", "max-support", "coverage:0.8", "norm-support:0.5", "re-solve"]
    projections.append("re-solve:max")
    hybrids = ["const:0.2", "freq:1:rank"]
    cli_align(
        cli_model,
        new_s,
        new_t,
        "--write-all",
        str(tmp_path / "w"),
        "--projection",
        ",".join(projections),
        "--hybrid",
        ",".join(hybrids),
        *mu_flags,
    )
    modes = [({"projection": p}, p) for p in projections]
    modes += [({"hybrid": h}, f"hybrid:{h}") for h in hybrids]
    for kw, label in modes:
        for name in ALL_OUTPUTS:
            got = loaded.align_many(new_s, new_t, **kw, **mu_kw, **output_kw(name))
            expected = Path(f"{tmp_path}/w.t0.2.{label}.{name}.pharaoh").read_text()
            assert "".join(f"{got.pharaoh(i)}\n" for i in range(len(got))) == expected, (
                label,
                name,
            )

    # The greedy solver on new text: projection, re-solve and hybrid evidence, with a theta
    # sweep, as `align --write-all`.
    greedy_flags = ["--solver", "greedy", "--src-fertility", "2", "--candidates", "row:3"]
    greedy_kw = {"solver": "greedy", "src_fertility": 2, "candidates": "row:3"}
    cli_align(
        cli_model,
        new_s,
        new_t,
        "--write-all",
        str(tmp_path / "g"),
        "--theta",
        "0,0.1",
        "--projection",
        "any-link,re-solve",
        "--hybrid",
        "const:0.5",
        *greedy_flags,
        *mu_flags,
    )
    for theta in ("0", "0.1"):
        for kw, label in (
            ({"projection": "any-link"}, "any-link"),
            ({"projection": "re-solve"}, "re-solve"),
            ({"hybrid": "const:0.5"}, "hybrid:const:0.5"),
        ):
            got = loaded.align_many(new_s, new_t, theta=float(theta), **greedy_kw, **kw, **mu_kw)
            expected = Path(f"{tmp_path}/g.t{theta}.{label}.joint.pharaoh").read_text()
            assert "".join(f"{got.pharaoh(i)}\n" for i in range(len(got))) == expected, (
                theta,
                label,
            )

    # Unit-level symmetrisation gives one joint alignment.
    cli_out = tmp_path / "cli.usym"
    cli_align(cli_model, new_s, new_t, "-o", str(cli_out), "--unit-symmetrize", "union", *mu_flags)
    out = tmp_path / "py.usym"
    loaded.align_many(new_s, new_t, unit_symmetrize="union", **mu_kw).write(out)
    assert out.read_text() == cli_out.read_text()

    # Word level of the same model.
    cli_out = tmp_path / "cli.word"
    cli_align(cli_model, new_s, new_t, "-o", str(cli_out), "--granularity", "word")
    out = tmp_path / "py.word"
    loaded.align_many(new_s, new_t, granularity="word").write(out)
    assert out.read_text() == cli_out.read_text()

    # align() of one pair is align_many() of that pair.
    one = loaded.align(sents[0][3], sents[1][3], projection="re-solve", **mu_kw)
    assert one == loaded.align_many(new_s, new_t, projection="re-solve", **mu_kw)[3]


def test_cli_hybrid_default_projection_is_used(tmp_path):
    """A model saved by `train --hybrid` aligns with hybrid evidence by default."""
    sents = make_corpus(n=2000, vocab=300, max_len=25, seed=10)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    cli_model = tmp_path / "cli.model"
    cli_train(
        src,
        tgt,
        tmp_path / "t",
        "--save",
        str(cli_model),
        "--granularity",
        "identity/bpe:60",
        "--hybrid",
        "freq:10:max",
    )
    loaded = coalign.Model.load(cli_model)
    assert loaded.default_projection == "hybrid:freq:10:max"
    assert loaded.scheme.endswith("granularity=identity/bpe:60 projection=hybrid:freq:10:max")
    new_s, new_t = new_text(tmp_path, sents)
    for flags, kw in (
        ([], {}),
        (["--projection", "re-solve"], {"projection": "re-solve"}),
        (["--direction", "inv"], {"direction": "inv"}),
    ):
        cli_out = tmp_path / "cli.out"
        cli_align(cli_model, new_s, new_t, "-o", str(cli_out), *flags)
        out = tmp_path / "py.out"
        loaded.align_many(new_s, new_t, **kw).write(out)
        assert out.read_text() == cli_out.read_text(), flags


def test_unit_training_options_saved_equal_cli(tmp_path):
    """Every granularity training option reaches the model file exactly as the CLI's does."""
    sents = make_corpus(n=1500, vocab=300, max_len=25, seed=11)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    files = {}
    for key, (train_kw, flags) in GRANULARITIES.items():
        cli_model, py_model = tmp_path / f"cli.{key}", tmp_path / f"py.{key}"
        cli_train(src, tgt, tmp_path / "t", "--save", str(cli_model), *flags)
        coalign.train(src, tgt, **train_kw).save(py_model)
        files[key] = py_model.read_bytes()
        assert files[key] == cli_model.read_bytes(), key
    assert len(set(files.values())) == len(files)


# -- : Moore, feedback, positional selection, ties (training alignments) ---------------


#: A small search limit makes Moore B/C and the positional relabelling hit their fallback.
STEP8_CASES = [
    # (python train kwargs, CLI flags, [(python alignments kwargs, CLI output name)])
    (
        {"solver": "moore", "token_select": "a"},
        ["--solver", "moore", "--token-select", "a"],
        [({}, "joint")],
    ),
    (
        {"solver": "moore", "theta": 0.05},
        ["--solver", "moore", "--theta", "0.05"],
        [({}, "joint"), ({"direction": "joint"}, "joint")],
    ),
    (
        {"solver": "moore", "token_select": "b", "max_states": 40},
        ["--solver", "moore", "--token-select", "b", "--max-states", "40"],
        [({}, "joint")],
    ),
    (
        {"solver": "moore", "token_select": "c:0.6", "theta": 0.1, "max_states": 40},
        ["--solver", "moore", "--token-select", "c:0.6", "--theta", "0.1"] + ["--max-states", "40"],
        [({}, "joint")],
    ),
    (
        {
            "solver": "moore",
            "metric": "llr-pos",
            "normalize": False,
            "theta": 0.0,
            "llr_cutoff": 1.0,
        },
        ["--solver", "moore", "--metric", "llr-pos", "--raw", "--theta", "0"]
        + ["--llr-cutoff", "1"],
        [({}, "joint")],
    ),
    (
        {"ties": "first"},
        ["--ties", "first", "-s", "union"],
        [({"symmetrize": "union"}, "union"), ({"direction": "fwd"}, "fwd")],
    ),
    (
        {"ties": "positional", "positional": True, "max_states": 30},
        ["--positional", "--max-states", "30", "-s", "union"],
        [({"symmetrize": "union"}, "union"), ({"direction": "inv"}, "inv")],
    ),
    (
        {"solver": "greedy", "positional": True, "src_fertility": 1},
        ["--solver", "greedy", "--positional", "--src-fertility", "1"],
        [({}, "joint")],
    ),
    # The feedback round: Max-θ then Max-θ, greedy then Moore, Moore then greedy.
    (
        {"feedback": "lpd"},
        ["--feedback", "lpd", "-s", "union", "-s", "grow-diag-final-and"],
        [
            ({"symmetrize": "union"}, "union"),
            ({"direction": "fwd"}, "fwd"),
            ({"direction": "inv"}, "inv"),
            ({}, "grow-diag-final-and"),
        ],
    ),
    (
        {"feedback": "lp", "fb_theta": 0.02, "fb_from": "union", "metric": "dice"},
        ["--feedback", "lp", "--fb-theta", "0.02", "--fb-from", "union", "--metric", "dice"],
        [({}, "grow-diag-final-and")],
    ),
    (
        {"feedback": "lpd:0.5", "fb_normalize": True, "normalize": False, "theta": 0.01},
        ["--feedback", "lpd:0.5", "--fb-2d", "--raw", "--theta", "0.01"],
        [({}, "grow-diag-final-and")],
    ),
    (
        {"solver": "greedy", "feedback": "lpd", "fb_solver": "moore", "token_select": "c:0.5"},
        ["--solver", "greedy", "--feedback", "lpd", "--fb-solver", "moore"]
        + ["--token-select", "c:0.5"],
        [({}, "joint")],
    ),
    (
        {"solver": "moore", "feedback": "lp", "fb_theta": 0.01, "token_select": "b"},
        ["--solver", "moore", "--feedback", "lp", "--fb-theta", "0.01", "--token-select", "b"],
        [({}, "joint")],
    ),
    (
        {"solver": "moore", "feedback": "lpd", "fb_solver": "greedy", "positional": True},
        ["--solver", "moore", "--feedback", "lpd", "--fb-solver", "greedy", "--positional"],
        [({}, "joint")],
    ),
    (
        {"solver": "moore", "feedback": "lpd", "fb_solver": "max-theta", "fb_theta": 0.1},
        ["--solver", "moore", "--feedback", "lpd", "--fb-solver", "max-theta"]
        + ["--fb-theta", "0.1", "-s", "union"],
        [({"symmetrize": "union"}, "union"), ({"direction": "inv"}, "inv")],
    ),
]


@pytest.mark.parametrize("n_pairs", [600, 12_000])  # the larger run uses the hybrid lexicon
def test_step8_training_alignments_equal_cli(tmp_path, n_pairs):
    sents = noisy_corpus(n_pairs, 300, 25, 14)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    seen = set()
    for k, (py_kw, cli_flags, outputs) in enumerate(STEP8_CASES):
        prefix = tmp_path / f"cli{k}"
        cli_train(src, tgt, prefix, *cli_flags)
        model = coalign.train(src, tgt, threads=2, **py_kw)
        for kw, name in outputs:
            out = tmp_path / f"py{k}.{name}"
            model.alignments(**kw).write(out)
            expected = Path(f"{prefix}.{name}.pharaoh").read_text()
            assert out.read_text() == expected, (py_kw, kw, name)
            seen.add(expected)
    # The options change the result (an ignored keyword would show here).
    assert len(seen) >= len(STEP8_CASES) + 3


def test_step8_overrides_on_a_trained_model_equal_cli(tmp_path):
    """Keywords given to alignments() override what train() was given, as CLI flags do."""
    sents = noisy_corpus(2500, 300, 25, 15)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    model = coalign.train(src, tgt, threads=2, solver="moore", feedback="lpd")
    again = [
        # (python keywords, CLI flags, output name)
        ({"feedback": "none"}, ["--solver", "moore"], "joint"),
        (
            {"feedback": "lp", "token_select": "a"},
            ["--solver", "moore", "--feedback", "lp", "--token-select", "a"],
            "joint",
        ),
        (
            {"solver": "max-theta", "feedback": "none", "ties": "first", "symmetrize": "union"},
            ["--ties", "first", "-s", "union"],
            "union",
        ),
        (
            {"positional": True, "feedback": "none"},
            ["--solver", "moore", "--positional"],
            "joint",
        ),
    ]
    for k, (kw, flags, name) in enumerate(again):
        prefix = tmp_path / f"cli{k}"
        cli_train(src, tgt, prefix, *flags)
        out = tmp_path / f"py{k}"
        model.alignments(**kw).write(out)
        assert out.read_text() == Path(f"{prefix}.{name}.pharaoh").read_text(), kw


# -- on new text: `align` with Moore, feedback, positional, fitness, stems, spans ------


@pytest.fixture(scope="module")
def step8(tmp_path_factory):
    """A corpus, CLI-trained word and bpe:60 models, links and files the options read."""
    d = tmp_path_factory.mktemp("step8")
    sents = noisy_corpus(2500, 120, 22, 16)
    src, tgt = write(d / "c.src", sents[0]), write(d / "c.tgt", sents[1])
    words, units = d / "w.model", d / "u.model"
    cli_train(src, tgt, d / "t", "--save", str(words))
    cli_train(src, tgt, d / "tu", "--save", str(units), "--granularity", "bpe:60")
    # First-pass links over the corpus, for --feedback-links and --signal-links.
    cli_train(src, tgt, d / "trj", "--solver", "moore", "--token-select", "a")
    cli_train(src, tgt, d / "trc", "--solver", "moore", "--token-select", "c:0.5")
    subprocess.run(
        [str(BIN), "classes", str(words), str(src), str(tgt), "-o", str(d / "cls"), "-k", "8"]
        + ["-q", "-t", "2"],
        check=True,
    )
    new_s, new_t = new_text(d, sents)
    cli_align(words, new_s, new_t, "-o", str(d / "votes1"))
    cli_align(words, new_s, new_t, "-o", str(d / "votes2"), "--solver", "greedy")
    return {
        "dir": d,
        "src": src,
        "tgt": tgt,
        "new": (new_s, new_t),
        "models": {"word": words, "bpe": units},
        "links": d / "trj.joint.pharaoh",
        "links_c": d / "trc.joint.pharaoh",
        "classes": (d / "cls.src.cls", d / "cls.tgt.cls"),
        "votes": (d / "votes1", d / "votes2"),
    }


def _fb_corpus(s):
    return [str(s["src"]), str(s["tgt"])]


def align_cases(s):
    """(id, model, python keywords, CLI flags)."""
    fc = _fb_corpus(s)
    cls = [str(p) for p in s["classes"]]
    ll = "lpd:1,assoc:0.5,nbr:0.3,ctx:0.2,mdl:0.1,pos:0.2"
    return [
        (
            "moore-a",
            "word",
            {"solver": "moore", "token_select": "a"},
            ["--solver", "moore", "--token-select", "a"],
        ),
        (
            "moore-b",
            "word",
            {"solver": "moore", "max_states": 30},
            ["--solver", "moore", "--max-states", "30"],
        ),
        (
            "moore-c",
            "word",
            {"solver": "moore", "token_select": "c:0.5", "theta": 0.1},
            ["--solver", "moore", "--token-select", "c:0.5", "--theta", "0.1"],
        ),
        (
            "moore-cut",
            "word",
            {
                "solver": "moore",
                "metric": "llr-pos",
                "normalize": False,
                "theta": 0.0,
                "llr_cutoff": 1.0,
            },
            [
                "--solver",
                "moore",
                "--metric",
                "llr-pos",
                "--raw",
                "--theta",
                "0",
                "--llr-cutoff",
                "1",
            ],
        ),
        ("ties-first", "word", {"ties": "first"}, ["--ties", "first"]),
        ("positional", "word", {"positional": True}, ["--positional"]),
        (
            "greedy-positional",
            "word",
            {"solver": "greedy", "positional": True},
            ["--solver", "greedy", "--positional"],
        ),
        # feedback after Max-θ, greedy and Moore; first pass over the aligned text
        ("fb-maxtheta", "word", {"feedback": "lpd"}, ["--feedback", "lpd"]),
        (
            "fb-lp",
            "word",
            {"feedback": "lp", "fb_theta": 0.02, "fb_from": "union"},
            ["--feedback", "lp", "--fb-theta", "0.02", "--fb-from", "union"],
        ),
        (
            "fb-greedy",
            "word",
            {"solver": "greedy", "feedback": "lpd"},
            ["--solver", "greedy", "--feedback", "lpd"],
        ),
        (
            "fb-greedy-moore",
            "word",
            {"solver": "greedy", "feedback": "lpd", "fb_solver": "moore", "token_select": "c:0.5"},
            [
                "--solver",
                "greedy",
                "--feedback",
                "lpd",
                "--fb-solver",
                "moore",
                "--token-select",
                "c:0.5",
            ],
        ),
        (
            "fb-moore",
            "word",
            {"solver": "moore", "feedback": "lpd:0.5", "positional": True},
            ["--solver", "moore", "--feedback", "lpd:0.5", "--positional"],
        ),
        (
            "fb-raw",
            "word",
            {"feedback": "lp", "normalize": False, "fb_normalize": True, "theta": 0.01},
            ["--feedback", "lp", "--raw", "--fb-2d", "--theta", "0.01"],
        ),
        # after a subword or hybrid first pass
        ("bpe-moore", "bpe", {"solver": "moore"}, ["--solver", "moore"]),
        ("bpe-fb", "bpe", {"feedback": "lpd"}, ["--feedback", "lpd"]),
        (
            "bpe-resolve-fb",
            "bpe",
            {"projection": "re-solve", "feedback": "lp", "fb_solver": "moore"},
            ["--projection", "re-solve", "--feedback", "lp", "--fb-solver", "moore"],
        ),
        (
            "bpe-hybrid-fb",
            "bpe",
            {"hybrid": "const:0.3", "feedback": "lpd"},
            ["--hybrid", "const:0.3", "--feedback", "lpd"],
        ),
        (
            "bpe-hybrid-moore",
            "bpe",
            {
                "hybrid": "freq:10",
                "solver": "moore",
                "token_select": "a",
                "feedback": "lpd",
                "fb_solver": "greedy",
            },
            [
                "--hybrid",
                "freq:10",
                "--solver",
                "moore",
                "--token-select",
                "a",
                "--feedback",
                "lpd",
                "--fb-solver",
                "greedy",
            ],
        ),
        (
            "bpe-word-fb",
            "bpe",
            {"granularity": "word", "feedback": "lpd"},
            ["--granularity", "word", "--feedback", "lpd"],
        ),
        (
            "bpe-cut",
            "bpe",
            {
                "solver": "moore",
                "metric": "llr-pos",
                "normalize": False,
                "theta": 0.0,
                "llr_cutoff": 1.0,
                "max_units": 30,
            },
            [
                "--solver",
                "moore",
                "--metric",
                "llr-pos",
                "--raw",
                "--theta",
                "0",
                "--llr-cutoff",
                "1",
                "--max-units",
                "30",
            ],
        ),
        # fitness: terms of a word-level pass, learned terms, the combination
        (
            "fit-terms",
            "word",
            {"fitness": "backoff:0.1,diag:0.5,nbr:0.3"},
            ["--fitness", "backoff:0.1,diag:0.5,nbr:0.3"],
        ),
        (
            "fit-list",
            "word",
            {"fitness": ["recip:0.5", "hub:0.2"], "solver": "greedy"},
            ["--fitness", "recip:0.5,hub:0.2", "--solver", "greedy"],
        ),
        (
            "fit-fb",
            "word",
            {
                "feedback": "lpd",
                "fitness": "mix:0.5,reldist:0.5,ctx:0.3,mdl:0.2",
                "fb_solver": "greedy",
            },
            [
                "--feedback",
                "lpd",
                "--fitness",
                "mix:0.5,reldist:0.5,ctx:0.3,mdl:0.2",
                "--fb-solver",
                "greedy",
            ],
        ),
        (
            "loglinear",
            "word",
            {"feedback": "lpd", "loglinear": ll, "fb_solver": "moore"},
            ["--feedback", "lpd", "--loglinear", ll, "--fb-solver", "moore"],
        ),
        (
            "classes",
            "word",
            {
                "feedback": "lpd",
                "classes": cls,
                "fb_solver": "moore",
                "loglinear": "lpd:1,cls:0.3,jump:0.2,fert:0.2",
            },
            [
                "--feedback",
                "lpd",
                "--classes",
                *cls,
                "--fb-solver",
                "moore",
                "--loglinear",
                "lpd:1,cls:0.3,jump:0.2,fert:0.2",
            ],
        ),
        (
            "votes",
            "word",
            {
                "fitness": "agree:0.5",
                "vote_links": [str(p) for p in s["votes"]],
                "solver": "greedy",
            },
            [
                "--fitness",
                "agree:0.5",
                "--vote-links",
                ",".join(str(p) for p in s["votes"]),
                "--solver",
                "greedy",
            ],
        ),
        (
            "fb-file",
            "word",
            {
                "feedback": "lpd",
                "feedback_links": str(s["links"]),
                "feedback_corpus": fc,
                "fb_solver": "moore",
                "fitness": "reldist:0.5",
            },
            [
                "--feedback",
                "lpd",
                "--feedback-links",
                str(s["links"]),
                "--feedback-corpus",
                *fc,
                "--fb-solver",
                "moore",
                "--fitness",
                "reldist:0.5",
            ],
        ),
        (
            "fb-signal",
            "word",
            {
                "feedback": "lpd",
                "feedback_links": str(s["links"]),
                "feedback_corpus": fc,
                "signal_links": str(s["links_c"]),
                "fitness": "reldist:0.5,ctx:0.2",
            },
            [
                "--feedback",
                "lpd",
                "--feedback-links",
                str(s["links"]),
                "--feedback-corpus",
                *fc,
                "--signal-links",
                str(s["links_c"]),
                "--fitness",
                "reldist:0.5,ctx:0.2",
            ],
        ),
        # stems
        (
            "stem",
            "word",
            {
                "feedback": "lpd",
                "stem": "first:4",
                "stem_k": 5.0,
                "stem_safe": 0.5,
                "loglinear": "lpd:1,stem:0.5",
                "fb_solver": "moore",
            },
            [
                "--feedback",
                "lpd",
                "--stem",
                "first:4",
                "--stem-k",
                "5",
                "--stem-safe",
                "0.5",
                "--loglinear",
                "lpd:1,stem:0.5",
                "--fb-solver",
                "moore",
            ],
        ),
        (
            "stem-file",
            "word",
            {
                "feedback": "lpd",
                "feedback_links": str(s["links"]),
                "feedback_corpus": fc,
                "stem": "last:3",
                "stem_safe": 0.4,
                "stem_safe_links": str(s["links_c"]),
                "loglinear": "lpd:1,assoc:0.3,stem:0.5",
            },
            [
                "--feedback",
                "lpd",
                "--feedback-links",
                str(s["links"]),
                "--feedback-corpus",
                *fc,
                "--stem",
                "last:3",
                "--stem-safe",
                "0.4",
                "--stem-safe-links",
                str(s["links_c"]),
                "--loglinear",
                "lpd:1,assoc:0.3,stem:0.5",
            ],
        ),
        (
            "stem-bpe",
            "bpe",
            {"feedback": "lpd", "stem": "bpe", "loglinear": "lpd:1,stem:0.5"},
            ["--feedback", "lpd", "--stem", "bpe", "--loglinear", "lpd:1,stem:0.5"],
        ),
        # matrix-only terms (the diagonal prior) on a unit-level or hybrid pass
        (
            "unit-diag",
            "bpe",
            {"fitness": "diag:2", "solver": "moore", "token_select": "c:0.3", "theta": 0.1},
            ["--fitness", "diag:2", "--solver", "moore", "--token-select", "c:0.3"]
            + ["--theta", "0.1"],
        ),
        (
            "unit-nodiag",
            "bpe",
            {"solver": "moore", "token_select": "c:0.3", "theta": 0.1},
            ["--solver", "moore", "--token-select", "c:0.3", "--theta", "0.1"],
        ),
        (
            "hybrid-diag",
            "bpe",
            {"fitness": "diag:2", "hybrid": "freq:5", "theta": 0.1},
            ["--fitness", "diag:2", "--hybrid", "freq:5", "--theta", "0.1"],
        ),
        (
            "hybrid-nodiag",
            "bpe",
            {"hybrid": "freq:5", "theta": 0.1},
            ["--hybrid", "freq:5", "--theta", "0.1"],
        ),
    ]


def test_step8_align_equals_cli(step8):
    s, d = step8, step8["dir"]
    new_s, new_t = s["new"]
    models = {k: coalign.Model.load(v) for k, v in s["models"].items()}
    results = {}
    for name, key, py_kw, flags in align_cases(s):
        cli_out = d / f"cli.{name}"
        cli_align(s["models"][key], new_s, new_t, "-o", str(cli_out), *flags)
        got = models[key].align_many(new_s, new_t, threads=2, **py_kw)
        out = d / f"py.{name}"
        got.write(out)
        assert out.read_text() == cli_out.read_text(), name
        results[name] = out.read_text()
    # Keywords that were ignored would show: these pairs differ by design.
    for a, b in (
        ("moore-a", "moore-b"),
        ("fb-maxtheta", "fb-lp"),
        ("fit-terms", "fit-list"),
        ("loglinear", "classes"),
        ("fb-file", "fb-signal"),
        ("stem", "stem-file"),
        ("unit-diag", "unit-nodiag"),
        ("hybrid-diag", "hybrid-nodiag"),
    ):
        assert results[a] != results[b], (a, b)
    # An earlier cut-off does not leak into later calls on the same model.
    plain = models["word"].align_many(
        new_s, new_t, solver="moore", metric="llr-pos", normalize=False, theta=0.0
    )
    cut = models["word"].align_many(
        new_s, new_t, solver="moore", metric="llr-pos", normalize=False, theta=0.0, llr_cutoff=1.0
    )
    again = models["word"].align_many(
        new_s, new_t, solver="moore", metric="llr-pos", normalize=False, theta=0.0
    )
    assert plain.to_list() == again.to_list() and plain.to_list() != cut.to_list()


def test_step8_align_is_deterministic_across_threads(step8):
    s = step8
    new_s, new_t = s["new"]
    m = coalign.Model.load(s["models"]["word"])
    kw = {
        "solver": "moore",
        "feedback": "lpd",
        "positional": True,
        "loglinear": "lpd:1,assoc:0.5,nbr:0.3,ctx:0.2",
        "token_select": "c:0.5",
    }
    one = m.align_many(new_s, new_t, threads=1, **kw)
    many = m.align_many(new_s, new_t, threads=8, **kw)
    assert one.to_list() == many.to_list()


def test_step8_single_pair_equals_many(step8):
    s = step8
    m = coalign.Model.load(s["models"]["word"])
    sents = noisy_corpus(2500, 120, 22, 16)
    # A feedback round over one sentence pair counts that pair's links alone.
    one = m.align(sents[0][3], sents[1][3], feedback="lp", solver="moore")
    many = m.align_many([sents[0][3]], [sents[1][3]], feedback="lp", solver="moore")
    assert one == many[0]


# -- span units: `spans learn` / `spans apply` and `align --spans` ---------------


def phrase_corpus(n: int, vocab: int = 80, seed: int = 21):
    """Word-for-word sentences in which a two-word phrase (`sa sb`) is one word (`tm`) on the
    other side: the case span units are for."""
    import random

    rng = random.Random(seed)
    src, tgt = [], []
    for _ in range(n):
        words = [rng.randrange(vocab) for _ in range(rng.randint(3, 9))]
        s, t = [f"s{w}" for w in words], [f"t{w}" for w in words]
        if rng.random() < 0.6:
            i = rng.randrange(len(words) + 1)
            s[i:i] = ["sa", "sb"]
            t[i:i] = ["tm"]
        src.append(s)
        tgt.append(t)
    return src, tgt


def test_spans_functions_and_align_equal_cli(tmp_path):
    d = tmp_path
    sents = phrase_corpus(2500)
    src, tgt = write(d / "c.src", sents[0]), write(d / "c.tgt", sents[1])
    words = d / "w.model"
    cli_train(src, tgt, d / "t", "--save", str(words))
    cli_train(src, tgt, d / "trj", "--solver", "moore", "--token-select", "a")
    links = d / "trj.joint.pharaoh"
    new_s, new_t = new_text(d, sents)
    fc = [str(src), str(tgt)]
    cli_pre, py_pre = d / "sp", d / "py"
    subprocess.run(
        [str(BIN), "spans", "learn", str(src), str(tgt), "-o", str(cli_pre), "-n", "6,4"]
        + ["--min-count", "3", "-q", "-t", "2"],
        check=True,
    )
    coalign.spans_learn(src, tgt, str(py_pre), merges=(6, 4), min_count=3, threads=2)
    for side in ("src", "tgt"):
        mine = Path(f"{py_pre}.{side}.merges").read_bytes()
        assert mine == Path(f"{cli_pre}.{side}.merges").read_bytes()
        assert mine
    assert "sa‿sb" in Path(f"{py_pre}.src.merges").read_text()
    subprocess.run(
        [
            str(BIN),
            "spans",
            "apply",
            str(cli_pre),
            str(src),
            str(tgt),
            "-o",
            str(d / "spt"),
            "-t",
            "2",
        ],
        check=True,
    )
    coalign.spans_apply(str(py_pre), src, tgt, str(d / "pyspt"), threads=3)
    for side in ("src", "tgt"):
        assert Path(f"{d}/pyspt.{side}").read_bytes() == Path(f"{d}/spt.{side}").read_bytes()
    assert "sa‿sb" in Path(f"{d}/spt.src").read_text()

    # The unit-level alignment of the merged corpus: the links the spans compete with.
    um, ulinks = d / "um.model", d / "ulinks.pharaoh"
    spt = (Path(f"{d}/spt.src"), Path(f"{d}/spt.tgt"))
    cli_train(*spt, d / "ut", "--save", str(um), "--solver", "greedy")
    cli_align(um, *spt, "-o", str(ulinks), "--solver", "greedy")
    cases = [
        (
            {"span_solver": "exact", "span_null": 0.1},
            ["--span-solver", "exact", "--span-null", "0.1"],
        ),
        (
            {"span_solver": "greedy", "span_weight": 2.0, "span_theta": 0.05},
            ["--span-solver", "greedy", "--span-weight", "2", "--span-theta", "0.05"],
        ),
        (
            {"span_solver": "replicator", "span_exact_max": 8},
            ["--span-solver", "replicator", "--span-exact-max", "8"],
        ),
    ]
    base = {"feedback": "lpd", "fb_solver": "moore", "feedback_links": links, "feedback_corpus": fc}
    cli_base = [
        "--feedback",
        "lpd",
        "--fb-solver",
        "moore",
        "--feedback-links",
        str(links),
        "--feedback-corpus",
        *fc,
    ]
    m = coalign.Model.load(words)
    results = []
    for k, (kw, flags) in enumerate(cases):
        cli_out = d / f"cli.span{k}"
        cli_align(
            words,
            new_s,
            new_t,
            "-o",
            str(cli_out),
            *cli_base,
            "--spans",
            str(cli_pre),
            "--span-links",
            str(ulinks),
            *flags,
        )
        got = m.align_many(new_s, new_t, **base, spans=str(cli_pre), span_links=ulinks, **kw)
        out = d / f"py.span{k}"
        got.write(out)
        assert out.read_text() == cli_out.read_text(), kw
        results.append(out.read_text())
    plain = d / "cli.nospan"
    cli_align(words, new_s, new_t, "-o", str(plain), *cli_base)
    assert any(r != plain.read_text() for r in results)

    # --span-from-words: word links over the corpus, mapped to the units containing them.
    cli_out = d / "cli.fromwords"
    cli_align(
        words,
        new_s,
        new_t,
        "-o",
        str(cli_out),
        *cli_base,
        "--spans",
        str(cli_pre),
        "--span-links",
        str(links),
        "--span-from-words",
        "--span-solver",
        "exact",
    )
    got = m.align_many(
        new_s,
        new_t,
        **base,
        spans=str(cli_pre),
        span_links=links,
        span_from_words=True,
        span_solver="exact",
    )
    out = d / "py.fromwords"
    got.write(out)
    assert out.read_text() == cli_out.read_text()


def test_spans_functions_are_deterministic_across_threads(step8, tmp_path):
    s = step8
    for t in (1, 6):
        coalign.spans_learn(s["src"], s["tgt"], str(tmp_path / f"t{t}"), merges=50, threads=t)
        coalign.spans_apply(
            str(tmp_path / f"t{t}"), s["src"], s["tgt"], str(tmp_path / f"a{t}"), threads=t
        )
    for suffix in ("src.merges", "tgt.merges"):
        assert (tmp_path / f"t1.{suffix}").read_bytes() == (tmp_path / f"t6.{suffix}").read_bytes()
    for side in ("src", "tgt"):
        assert (tmp_path / f"a1.{side}").read_bytes() == (tmp_path / f"a6.{side}").read_bytes()


@pytest.mark.parametrize("feedback", [[], ["--feedback", "lpd"]])
def test_hybrid_prior_cli_train_equals_align_on_saved_models(tmp_path, feedback):
    """Pre-release review B2: `train --hybrid --diag-prior` on the command line, then align
    on the saved model, by the CLI and by Python (align_many on the CLI's model, the CLI's
    align on Python's): every route gives train's links."""
    sents = noisy_corpus(800, 60, 14, 5)
    src, tgt = write(tmp_path / "c.src", sents[0]), write(tmp_path / "c.tgt", sents[1])
    opts = ["-g", "bpe:40", "--hybrid", "const:0.5", "--solver", "moore"]
    opts += ["--token-select", "c:0.3", "--diag-prior", "3", *feedback]
    kw = dict(granularity="bpe:40", hybrid="const:0.5", solver="moore", token_select="c:0.3")
    kw.update(diag_prior=3.0, feedback=feedback[1] if feedback else None)
    cli_model = tmp_path / "cli.model"
    cli_train(src, tgt, tmp_path / "t", "--save", str(cli_model), *opts)
    expected = (tmp_path / "t.joint.pharaoh").read_text()
    py = coalign.train(sents[0], sents[1], granularity="bpe:40", threads=2)
    py_model = tmp_path / "py.model"
    py.save(py_model)
    py.alignments(**kw).write(tmp_path / "py.train")
    assert (tmp_path / "py.train").read_text() == expected
    loaded = coalign.Model.load(cli_model)
    loaded.align_many(sents[0], sents[1], **kw).write(tmp_path / "py.align")
    assert (tmp_path / "py.align").read_text() == expected
    for model in (cli_model, py_model):
        cli_align(model, src, tgt, "--write-all", str(tmp_path / "a"), *opts)
        assert (tmp_path / "a.joint.pharaoh").read_text() == expected, model.name
