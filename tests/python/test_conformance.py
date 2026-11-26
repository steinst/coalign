"""API conformance with gizapp: the same script runs against both packages, and only the
differences documented and §7 may occur.

Skipped when gizapp is not installed (``pip install git+https://github.com/steinst/gizapp-revisited``).
The script (``conformance_script.py``) records structure only: types, names, counts, error
types and messages. Alignments themselves differ between the aligners and are not compared.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("conformance_script.py")

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("gizapp") is None, reason="gizapp is not installed"
)

KEYWORD_OPTIONS = [
    "metric",
    "normalize",
    "solver",
    "theta",
    # the greedy solver
    "candidates",
    "src_fertility",
    "tgt_fertility",
    "budget",
    "penalty",
    "alpha",
    "lam",
    "lazy",
    "weights",
    "word_caps",
    # unit level
    "granularity",
    "projection",
    "hybrid",
    "max_units",
    "unit_symmetrize",
    "min_piece_chars",
    "affix_cap",
]

#: Moore's pipeline, positional selection, Max-theta's tie rule and the feedback round (step
#: 8g): every method that aligns, and train.
SOLVER_FAMILY = [
    "token_select",
    "max_states",
    "llr_cutoff",
    "positional",
    "ties",
    "feedback",
    "fb_solver",
    "fb_theta",
    "fb_normalize",
    "fb_from",
    "first_token_select",
    "diag_prior",
]

# Fitness, stems and spans: align and align_many only, as the CLI's `align`.
ALIGN_ONLY = [
    "fitness",
    "loglinear",
    "classes",
    "vote_links",
    "signal_links",
    "stem",
    "stem_k",
    "stem_safe",
    "stem_safe_links",
    "feedback_links",
    "feedback_corpus",
    "spans",
    "span_links",
    "span_from_words",
    "span_theta",
    "span_weight",
    "span_null",
    "span_solver",
    "span_stem",
    "span_exact_max",
]

TRAIN_KEYWORDS = [
    "max_len",
    "callback",
    "metric",
    "theta",
    "solver",
    "normalize",
    "granularity",
    "count_mode",
    "bpe_min_freq",
    "boundary",
    "candidates",
    "src_fertility",
    "tgt_fertility",
    "budget",
    "penalty",
    "alpha",
    "lam",
    "lazy",
    "weights",
    "word_caps",
    *SOLVER_FAMILY,
]

# Model properties that gizapp does not have (unit granularities).
EXTRA_MODEL_NAMES = {"default_granularity", "default_projection", "granularities"}

#: key -> (why it differs, check of coalign's value, check of gizapp's value). Each entry
# is a documented difference; an entry whose values no longer differ is
#: stale and fails too.
DOCUMENTED = {
    "model.repr_prefix": (
        "the package name",
        lambda v: v == "<coalign.Model",
        lambda v: v == "<gizapp.Model",
    ),
    "load.directions": (
        ": a loaded model aligns with the default pipeline (one joint alignment) "
        "unless a call gives link-selection keywords",
        lambda v: v == ["joint"],
        lambda v: v == ["fwd", "inv"],
    ),
    "load.scheme_equal": (
        ": the file stores counts only, and a loaded model's own configuration is "
        "the default pipeline, not the one train() was given",
        lambda v: v is False,
        lambda v: v is True,
    ),
    "model.scheme": (
        "§7: scheme describes the 2D-Linking configuration, not an IBM training scheme",
        lambda v: v == "2d-linking metric=mi theta=0.2",
        lambda v: v == "1^2 H^2",
    ),
    "module.all": (
        (
            "§7: no word classes (train_classes, write_classes); METRICS and SOLVERS, and "
            "spans_learn and spans_apply (§7.1) are added"
        ),
        lambda v: (
            {"METRICS", "SOLVERS", "spans_learn", "spans_apply"} <= set(v)
            and not {"train_classes", "write_classes"} & set(v)
        ),
        lambda v: "train_classes" in v and "write_classes" in v,
    ),
    "sig.train.positional": (
        "§7: no IBM training scheme, so threads is the third positional argument",
        lambda v: v == ["src", "tgt", "threads"],
        lambda v: v == ["src", "tgt", "scheme", "threads"],
    ),
    "sig.train.keyword_only": (
        (
            "§7: gizapp's IBM-model options are replaced by metric, theta, solver, normalize "
            "and the unit-level granularity, count_mode, bpe_min_freq, boundary"
        ),
        lambda v: v == TRAIN_KEYWORDS,
        lambda v: "scheme" not in v and "gather_cache" in v and "max_len" in v and "callback" in v,
    ),
    "model.public_names": (
        "§7.1: unit granularities add default_granularity, default_projection, granularities",
        lambda v: EXTRA_MODEL_NAMES <= set(v),
        lambda v: not EXTRA_MODEL_NAMES & set(v),
    ),
    "train.phases": (
        "§7: progress phases are read and count (alignment is computed on request)",
        lambda v: v == ["count", "read"],
        lambda v: "model1" in v,
    ),
    "write.a3": (
        "no GIZA++ A3 output: there is no EM alignment to write",
        lambda v: v == "ValueError",
        lambda v: v == "no error",
    ),
    **{
        f"sig.{m}.keyword_only": (
            "§7: aligner-specific options accepted by every method that aligns",
            lambda v, extra=extra: v == KEYWORD_OPTIONS + SOLVER_FAMILY + extra,
            lambda v: v == [],
        )
        for m, extra in (
            ("alignments", []),
            ("write_alignments", []),
            ("align", ALIGN_ONLY),
            ("align_many", ALIGN_ONLY),
        )
    },
}


def observe(package: str) -> dict:
    out = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), package],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def observed():
    return observe("gizapp"), observe("coalign")


def test_same_observations(observed):
    giz, ours = observed
    assert giz.keys() == ours.keys()
    differing = {k for k in giz if giz[k] != ours[k]}
    undocumented = sorted(differing - DOCUMENTED.keys())
    assert not undocumented, "\n".join(
        f"{k}:\n  gizapp:         {json.dumps(giz[k])}\n  coalign:  {json.dumps(ours[k])}"
        for k in undocumented
    )
    stale = sorted(DOCUMENTED.keys() - differing)
    assert not stale, f"documented differences that no longer differ: {stale}"


@pytest.mark.parametrize("key", sorted(DOCUMENTED))
def test_documented_difference_is_as_documented(observed, key):
    giz, ours = observed
    reason, check_ours, check_giz = DOCUMENTED[key]
    assert check_ours(ours[key]), (reason, ours[key])
    assert check_giz(giz[key]), (reason, giz[key])


def test_shared_signature_parts_are_identical(observed):
    giz, ours = observed
    # train(src, tgt, ..., threads=0, *, max_len=100, callback=None): same names, kinds, defaults.
    assert giz["sig.train.common"] == ours["sig.train.common"]
    assert sorted(set(ours["model.public_names"]) - EXTRA_MODEL_NAMES) == giz["model.public_names"]
    for m in ("alignments", "write_alignments", "align", "align_many"):
        assert giz[f"sig.{m}.positional"] == ours[f"sig.{m}.positional"]
        assert giz[f"sig.{m}.defaults"] == ours[f"sig.{m}.defaults"]


def test_symmetrisation_is_exactly_gizapps(observed):
    giz, ours = observed
    for key in ("symmetrize.results", "symmetrize_many.results", "parse_pharaoh"):
        assert giz[key] == ours[key]
