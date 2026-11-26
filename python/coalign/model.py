"""Training, the :class:`Model` class and symmetrisation."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from coalign import _core
from coalign._input import sentence_to_line, text_source

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from coalign._input import Sentence, TextSource

__all__ = [
    "METHODS",
    "METRICS",
    "SOLVERS",
    "Alignments",
    "Link",
    "Model",
    "Progress",
    "parse_pharaoh",
    "spans_apply",
    "spans_learn",
    "symmetrize",
    "symmetrize_many",
    "train",
]

logger = logging.getLogger("coalign")

#: An alignment link ``(source_position, target_position)``, both 0-based.
Link = tuple[int, int]

#: Sequence of alignments (one list of links per sentence pair); see :meth:`Model.alignments`.
Alignments = _core.Alignments

#: Symmetrisation heuristics (the same as gizapp's).
METHODS: tuple[str, ...] = (
    "intersection",
    "union",
    "grow-diag",
    "grow-diag-final",
    "grow-diag-final-and",
)

#: Association metrics.
METRICS: tuple[str, ...] = ("mi", "mi-pos", "dice", "ppmi", "llr-pos")

#: Link-selection algorithms. ``"max-theta"`` is the published 2D-Linking method and gives two
#: directions; ``"threshold-all"``, ``"greedy"`` and ``"moore"`` give one joint alignment.
SOLVERS: tuple[str, ...] = ("max-theta", "threshold-all", "greedy", "moore")


@dataclass(frozen=True)
class Progress:
    """One progress event of :func:`train`.

    The fields are those of gizapp's ``Progress``. ``direction`` is always ``None`` (nothing
    here is per direction), ``iteration`` and ``iterations`` are 0 and ``perplexity`` is ``nan``.

    Attributes:
        direction: ``None``.
        phase: ``read`` (corpus read and vocabularies built) or ``count`` (co-occurrence
            counts).
        iteration, iterations: 0, 0.
        perplexity: ``nan``.
        seconds: Wall-clock time of the phase.
        message: ``None``.
    """

    direction: str | None
    phase: str
    iteration: int
    iterations: int
    perplexity: float
    seconds: float
    message: str | None = None

    def __str__(self) -> str:
        where = self.direction or "both"
        if self.message is not None:
            return f"[{where}] {self.message}"
        if self.iteration:
            return (
                f"[{where}] {self.phase} iteration {self.iteration}/{self.iterations}"
                f"  {self.seconds:.2f} s"
            )
        return f"[{where}] {self.phase}  {self.seconds:.2f} s"


def _check_threads(threads: int) -> int:
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 0:
        raise ValueError(f"threads must be a non-negative integer (0 = all cores), got {threads!r}")
    return threads


def _check_theta(theta: float | None) -> float | None:
    if theta is None:
        return None
    if isinstance(theta, bool) or not isinstance(theta, (int, float)):
        raise TypeError(f"theta must be a number, got {type(theta).__name__}")
    return float(theta)


def _check_count(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return value


def _check_number(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _check_greedy(
    candidates: str | None,
    src_fertility: int | None,
    tgt_fertility: int | None,
    budget: float | None,
    penalty: float | None,
    alpha: float | None = None,
    lam: float | None = None,
    lazy: bool | None = None,
    weights: str | None = None,
    word_caps: str | None = None,
) -> tuple[
    str | None,
    int | None,
    int | None,
    float | None,
    float | None,
    float | None,
    float | None,
    bool | None,
    str | None,
    str | None,
]:
    for name, value in (
        ("candidates", candidates),
        ("weights", weights),
        ("word_caps", word_caps),
    ):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if lazy is not None and not isinstance(lazy, bool):
        raise TypeError(f"lazy must be a bool, got {type(lazy).__name__}")
    return (
        candidates,
        _check_count("src_fertility", src_fertility),
        _check_count("tgt_fertility", tgt_fertility),
        _check_number("budget", budget),
        _check_number("penalty", penalty),
        _check_number("alpha", alpha),
        _check_number("lam", lam),
        lazy,
        weights,
        word_caps,
    )


def _check_options(
    metric: str | None,
    normalize: bool | None,
    solver: str | None,
    theta: float | None,
    candidates: str | None = None,
    src_fertility: int | None = None,
    tgt_fertility: int | None = None,
    budget: float | None = None,
    penalty: float | None = None,
    alpha: float | None = None,
    lam: float | None = None,
    lazy: bool | None = None,
    weights: str | None = None,
    word_caps: str | None = None,
) -> tuple[
    str | None,
    bool | None,
    str | None,
    float | None,
    str | None,
    int | None,
    int | None,
    float | None,
    float | None,
    float | None,
    float | None,
    bool | None,
    str | None,
    str | None,
]:
    for name, value in (("metric", metric), ("solver", solver)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if normalize is not None and not isinstance(normalize, bool):
        raise TypeError(f"normalize must be a bool, got {type(normalize).__name__}")
    return (
        metric,
        normalize,
        solver,
        _check_theta(theta),
        *_check_greedy(
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        ),
    )


def _check_units(
    granularity: str | None,
    projection: str | None,
    hybrid: str | None,
    max_units: int | None,
    unit_symmetrize: str | None,
    min_piece_chars: int | None,
    affix_cap: float | None,
) -> tuple[str | None, str | None, str | None, int | None, str | None, int | None, float | None]:
    for name, value in (
        ("granularity", granularity),
        ("projection", projection),
        ("hybrid", hybrid),
        ("unit_symmetrize", unit_symmetrize),
    ):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    for name, value in (("max_units", max_units), ("min_piece_chars", min_piece_chars)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value}")
    if affix_cap is not None:
        if isinstance(affix_cap, bool) or not isinstance(affix_cap, (int, float)):
            raise TypeError(f"affix_cap must be a number, got {type(affix_cap).__name__}")
        affix_cap = float(affix_cap)
    return (
        granularity,
        projection,
        hybrid,
        max_units,
        unit_symmetrize,
        min_piece_chars,
        affix_cap,
    )


# -- keywords (Moore, feedback, positional selection, fitness, stems, spans) ----------

#: Keywords of the solver family: every aligning method and :func:`train` take them.
_SOLVER_KEYS = (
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
)

#: Keywords of the feedback pass's fitness, stems and spans: :meth:`Model.align` and
#: :meth:`Model.align_many` only (the CLI's ``align``-only flags).
_ALIGN_KEYS = (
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
)

_STR_KEYS = frozenset(
    {
        "token_select",
        "ties",
        "feedback",
        "fb_solver",
        "fb_from",
        "first_token_select",
        "loglinear",
        "stem",
        "spans",
        "span_solver",
        "span_stem",
    }
)
_PATH_KEYS = frozenset({"signal_links", "stem_safe_links", "feedback_links", "span_links"})
_PATHS_KEYS = frozenset({"classes", "vote_links", "feedback_corpus"})
_INT_KEYS = frozenset({"max_states", "span_exact_max"})
_FLOAT_KEYS = frozenset(
    {
        "llr_cutoff",
        "fb_theta",
        "diag_prior",
        "stem_k",
        "stem_safe",
        "span_theta",
        "span_weight",
        "span_null",
    }
)
_BOOL_KEYS = frozenset({"positional", "fb_normalize", "span_from_words"})


def _check_ext(args: dict[str, object], keys: tuple[str, ...]) -> dict[str, object]:
    """The keywords among ``args`` (the caller's ``locals()``) that are set, checked."""
    out: dict[str, object] = {}
    for name in keys:
        value = args.get(name)
        if value is None:
            continue
        if name in _STR_KEYS:
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a str, got {type(value).__name__}")
        elif name in _PATH_KEYS:
            value = os.fspath(value)  # type: ignore[call-overload]
        elif name in _PATHS_KEYS:
            if isinstance(value, (str, os.PathLike)) or not hasattr(value, "__iter__"):
                raise TypeError(f"{name} must be a sequence of paths")
            value = [os.fspath(v) for v in value]  # type: ignore[attr-defined]
            if name == "classes" and len(value) != 2:
                raise ValueError("classes takes two paths: the source and the target classes")
            if name == "feedback_corpus" and len(value) != 2:
                raise ValueError("feedback_corpus takes two paths: the source and the target text")
        elif name in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value}")
        elif name in _FLOAT_KEYS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}")
            value = float(value)
        elif name in _BOOL_KEYS:
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
        elif name == "fitness":
            terms = value.split(",") if isinstance(value, str) else value
            if not hasattr(terms, "__iter__") or not all(isinstance(x, str) for x in terms):  # type: ignore[attr-defined]
                raise TypeError("fitness must be a str or a sequence of str (terms)")
            value = list(terms)  # type: ignore[call-overload]
        out[name] = value
    return out


class Model:
    """A trained word alignment model.

       Create one with :func:`train` or :meth:`Model.load`. A model holds word co-occurrence
       counts and both vocabularies, plus the default association metric and link-selection
       settings given to :func:`train`. Scores are computed from the counts when needed.

       A model that has just been trained also holds its training corpus, so :meth:`alignments`
       and :meth:`write_alignments` give the alignments of the training text. A model read back
       with :meth:`load` does not; use :meth:`align` and :meth:`align_many` with it. The file
       stores counts only. A loaded model aligns with :func:`default_pipeline` (at word level)
       when a call gives no link-selection keyword; a call that gives any starts from the file's
       default metric, Max-θ, ``theta`` 0.2 and 2D normalisation instead, as ``coalign
       align`` with options does. The default pipeline's feedback round counts the links of a
       first pass over the text being aligned (see "Feedback round" below).

       Every method that aligns takes the aligner-specific keywords ``metric``, ``normalize``,
       ``solver`` and ``theta`` (all default to the model's own), the greedy solver's keywords and
       the unit-level keywords below. Instances are immutable from the caller's side and may be
       shared between threads.

       **Greedy solver** (``solver="greedy"``). Repeatedly adds the feasible
       candidate link with the largest gain (with the modular objective, its score) while that
       gain is above ``theta``; ties go to the smallest ``(source, target)``. Its keywords, the
       same as the CLI's flags (each defaults to the model's own; 0 means "none" for the caps,
       the budget and the penalty):

       - ``candidates``: ``"none"`` (every cell, the default), ``"threshold:THETA"`` (score at
         least THETA), ``"row:K"``, ``"col:K"``, ``"union:K"`` (top-k per row, column or both) or
         ``"reciprocal"`` (best of its row and of its column).
       - ``src_fertility``, ``tgt_fertility``: at most this many links per source / target word
         (defaults 0 and 1). Both 1 is competitive linking.
       - ``budget``: at most ``ceil(budget * (l + m) / 2)`` links per sentence pair.
       - ``penalty``: per-link penalty (gives the same links as ``theta=penalty``).
       - ``alpha``: concavity of the submodular objective, ``0 < alpha <= 1`` (default 1, the
         modular objective). Without ``lam``, the one-sided objective ``sum_i r_i ** alpha`` of
         Lin and Bilmes (2011), concave over source words.
       - ``lam``: the symmetric objective ``lam * sum_i r_i ** alpha + (1 - lam) * sum_j
         k_j ** alpha``, ``0 <= lam <= 1`` (default: one-sided).
       - ``lazy``: lazy evaluation (default ``True``); ``False`` runs full greedy, which gives the
         same links more slowly.
       - ``weights``: ``"matrix"`` (the 2D-normalised scores, or raw scores with
         ``normalize=False``; the default) or ``"row"`` (raw scores normalised per source word,
    R; 2D normalisation is skipped).
       - ``word_caps``: word-dependent target caps from a first pass (2D-normalised Max-theta
         union at THETA_1, default 0.2): ``"at-least[:THETA_K[:THETA_1]]"`` (the smallest b in
         1..5 with at least THETA_K of the target word's occurrences having at most b links) or
         ``"printed[:THETA_K[:THETA_1]]"`` (the largest b with at most THETA_K, the paper's
         text); THETA_K defaults to 0.8. ``tgt_fertility``
         is then the cap of words without an estimate. Word level, ``"re-solve"`` or hybrid only.

       With another solver these keywords raise ``ValueError``.

       **Unit level**. A model trained with ``granularity=`` (or by
       ``coalign train --granularity``) also holds unit counts and segmenters, and aligns at
       that granularity by default (:attr:`default_granularity`, :attr:`default_projection`). The
       keywords, the same as the CLI's flags:

       - ``granularity``: ``"word"`` or one of :attr:`granularities` (default: the model's).
       - ``projection``: how unit links become word links: ``"any-link"``, ``"max-support"``,
         ``"norm-support:TAU"``, ``"coverage:KAPPA"`` or ``"re-solve[:max]"`` (re-solve aggregates
         the normalised unit matrix and runs the solver at word level). ``"hybrid:SPEC"`` is the
         same as ``hybrid=SPEC``. Default: the model's :attr:`default_projection`.
       - ``hybrid``: hybrid word + subword evidence (experiment C) instead of a projection:
         ``"const:L"`` (word weight L) or ``"freq:K"`` (word weight c/(c+K)), optionally followed
         by ``":rank"`` and/or ``":max"``.
       - ``max_units``: pairs with more units than this on a side are aligned at word level
         (default 4 × the training ``max_len``).
       - ``unit_symmetrize``: symmetrise unit links with one of :data:`METHODS` before projecting;
         the result is one joint alignment (``direction="joint"``).
       - ``min_piece_chars``, ``affix_cap``: unit filters (drop units shorter than this many
         characters; drop units in more than this share of the training pairs). Off by default.

       At word level these keywords other than ``granularity`` raise ``ValueError``.

       **Moore's pipeline** (every method that aligns, and :func:`train`).

       - ``solver="moore"``: type-level competitive linking on scores above ``theta``, then token
         selection, one joint alignment. ``token_select`` is ``"a"`` (random tokens), ``"b"``
         (the least non-monotonic token alignment, the default) or ``"c:HI"`` (type linking down
         to HI, then non-monotonicity-preserving token linking down to ``theta``); the oracle
         selection is not available. ``max_states`` is the number of partial alignments B, C and
         ``positional`` search per sentence pair before they complete greedily (default 20000).
       - ``llr_cutoff``: set every association score below this to 0 after scoring (Moore's LLR
         >= 1 cut-off is ``metric="llr-pos", normalize=False, llr_cutoff=1``).
       - ``positional=True``: relabel the final links so that tokens of the same word type are
         permuted to make the alignment as monotonic as possible (Moore's idea after any solver).
       - ``ties``: how Max-theta breaks equal maxima of a row or column: ``"positional"`` (nearest
         the diagonal, then the lowest index; the default) or ``"first"`` (the
         lowest index: the published method and gizapp's). ``Model.scheme`` mentions it when it is
         not the default.

       **Feedback round** (Moore's Methods 2/3). ``feedback="lp"`` (links / cooccurrences),
       ``"lpd"`` (discount 0.9) or ``"lpd:D"`` counts the links of a first pass (the settings
       above, ``solver``, ``theta``, ... : a Moore first pass uses token selection A) and aligns
       again at word level on the counted scores; ``feedback="none"`` turns off a round the model
       was trained with. ``fb_solver`` is the second pass's solver (default ``solver``, with the
       same options; ``token_select`` then applies to the second pass), ``fb_theta`` its ``theta``
       (default 0), ``fb_normalize`` whether it 2D-normalises (default: as the first pass) and
       ``fb_from`` the first-pass output whose links are counted (``"fwd"``, ``"inv"``,
       ``"joint"`` or a symmetrisation; default: the solver's default output),
       ``first_token_select`` the token selection of a Moore first pass (default ``"a"``; the
       default pipeline uses ``"c:HI"``) and ``diag_prior`` (κ) the diagonal prior
       ``exp(-κ |i/l - j/m|)`` on the scores of every word-level pass, the first (the aggregated
       word matrix of a ``hybrid`` one included, not the unit matrix of a ``projection``) and the
       second (as ``fitness="diag:κ"`` on each, applied before any other fitness term). The round's
       result is the second pass's, so :attr:`directions` is its solver's. ``alignments`` and
       ``write_alignments`` run the first pass over the training corpus (as ``coalign train
       --feedback``). **``align`` and ``align_many`` run the first pass over the text being
       aligned** (as ``coalign align --feedback``), so a round over a few sentences
       counts few links: align the training corpus, or give ``feedback_links`` and
       ``feedback_corpus`` (below) to count the links of a training run. While a round runs on
       new text the model is locked, so other calls on it wait.

       **Fitness, stems and spans** (:meth:`align` and :meth:`align_many` only, as
       the CLI's ``align``-only flags; see ``coalign align --help``). Paths are files as the
       CLI reads them.

       - ``fitness``: link-fitness terms applied in order to the word-level matrix of the final
         pass before the solver and 2D normalisation: a ``"backoff:B,diag:L"`` string or a list of
         terms (``backoff:B``, ``mix:M``, ``recip:B``, ``hub:G``, ``sinkhorn:N[:NU]``, ``diag:L``,
         ``reldist:L``, ``nbr:W``, ``ortho:W``, ``ctx:W``, ``cls:W``, ``mdl:W``, ``agree:W``).
         Terms that learn from links (``reldist``, ``ctx``, ``cls``, ``mdl``) need ``feedback``.
       - ``loglinear``: the combined fitness of the ``feedback`` pass
         (``"lpd:W,assoc:W,nbr:W,cls:W,ctx:W,mdl:W,pos:W[,floor:E]"`` plus ``stem:W``, ``fert:W``,
         ``jump:W``, ``mdlr:W``).
       - ``classes``: the two files ``coalign classes -o PREFIX`` writes (source, target),
         for ``cls`` and ``jump``. ``vote_links``: Pharaoh files over the text being aligned from
         other environments, for ``agree``. ``signal_links``: Pharaoh links over
         ``feedback_corpus`` from which ``reldist``, ``ctx`` and the other learned signals are
         estimated instead of the first-pass links.
       - ``feedback_links`` and ``feedback_corpus`` (source, target text): count the links of a
         Pharaoh file over another corpus (for instance ``train -o`` output) instead of running
         a first pass over the aligned text.
       - ``stem`` (``"first:N"``, ``"last:N"`` or ``"bpe"``), ``stem_k``, ``stem_safe``,
         ``stem_safe_links``: stem evidence for the ``stem`` feature of ``loglinear``, its
         frequency back-off and its safety split.
       - ``spans``, ``span_links``, ``span_from_words``, ``span_theta``, ``span_weight``,
         ``span_null``, ``span_solver`` (``"exact"``, ``"greedy"``, ``"replicator"``),
         ``span_stem``, ``span_exact_max``: span units (multiword candidates). ``spans``
         is the prefix of the merges :func:`spans_learn` wrote. The ``feedback`` pass's links
         compete with span links (pairs of units, at least one with several words) as a
         maximum-weight independent set, and the result is the selected links projected to words.
         They need ``feedback_links``, ``feedback_corpus`` and ``span_links``, the links of a
         unit-level alignment of the corpus merged with :func:`spans_apply`
         (``span_from_words`` says they are word positions). Several span settings and ``span_unit_output`` are CLI-only.
    """

    def __init__(self, _inner: _core.Model) -> None:
        self._inner = _inner

    # -- introspection ------------------------------------------------------------------

    @property
    def scheme(self) -> str:
        """The default configuration, for example ``"2d-linking metric=mi theta=0.2"``."""
        return self._inner.scheme

    @property
    def default_granularity(self) -> str:
        """The granularity used when ``granularity`` is not given: ``"word"`` or one of
        :attr:`granularities`."""
        return self._inner.default_granularity

    @property
    def default_projection(self) -> str:
        """The projection used at unit level when neither ``projection`` nor ``hybrid`` is
        given (``"any-link"``, ..., or ``"hybrid:SPEC"`` for hybrid evidence)."""
        return self._inner.default_projection

    @property
    def granularities(self) -> tuple[str, ...]:
        """``"word"`` and the names of the model's unit granularities (``"bpe:8000"``,
        ``"identity"``, ``"identity/bpe:8000"``, ...)."""
        return tuple(self._inner.granularities)

    @property
    def directions(self) -> tuple[str, ...]:
        """The directions of the default solver: ``("fwd", "inv")`` for ``"max-theta"``,
        ``("joint",)`` for a joint solver such as ``"threshold-all"``."""
        return tuple(self._inner.directions)

    @property
    def src_vocab_size(self) -> int:
        """Number of distinct source words seen in training."""
        return self._inner.src_vocab_size

    @property
    def tgt_vocab_size(self) -> int:
        """Number of distinct target words seen in training."""
        return self._inner.tgt_vocab_size

    @property
    def has_training_alignments(self) -> bool:
        """Whether :meth:`alignments` is available (true right after :func:`train`)."""
        return self._inner.has_training_alignments

    @property
    def corpus_stats(self) -> dict[str, int] | None:
        """Counts for the training corpus (``lines``, ``pairs`` after merging duplicates,
        ``empty``, ``too_long``, ``duplicates``), or ``None`` for a loaded model."""
        s = self._inner.corpus_stats()
        if s is None:
            return None
        return dict(zip(("lines", "pairs", "empty", "too_long", "duplicates"), s))

    def __repr__(self) -> str:
        return (
            f"<coalign.Model scheme={self.scheme!r} directions={self.directions!r} "
            f"vocab={self.src_vocab_size}/{self.tgt_vocab_size}>"
        )

    # -- persistence --------------------------------------------------------------------

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the model to ``path`` (atomically). Releases the GIL while writing.

        Raises:
            OSError: the file cannot be written.
        """
        self._inner.save(os.fspath(path))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Model:
        """Read a model written by :meth:`save`.

        Raises:
            FileNotFoundError: ``path`` does not exist.
            ValueError: the file is not a coalign model, is truncated or corrupt, or has
                an unsupported format version.
        """
        return cls(_core.Model.load(os.fspath(path)))

    # -- alignments ---------------------------------------------------------------------

    def alignments(
        self,
        symmetrize: str | None = None,
        direction: str | None = None,
        *,
        metric: str | None = None,
        normalize: bool | None = None,
        solver: str | None = None,
        theta: float | None = None,
        candidates: str | None = None,
        src_fertility: int | None = None,
        tgt_fertility: int | None = None,
        budget: float | None = None,
        penalty: float | None = None,
        alpha: float | None = None,
        lam: float | None = None,
        lazy: bool | None = None,
        weights: str | None = None,
        word_caps: str | None = None,
        granularity: str | None = None,
        projection: str | None = None,
        hybrid: str | None = None,
        max_units: int | None = None,
        unit_symmetrize: str | None = None,
        min_piece_chars: int | None = None,
        affix_cap: float | None = None,
        token_select: str | None = None,
        max_states: int | None = None,
        llr_cutoff: float | None = None,
        positional: bool | None = None,
        ties: str | None = None,
        feedback: str | None = None,
        fb_solver: str | None = None,
        fb_theta: float | None = None,
        fb_normalize: bool | None = None,
        fb_from: str | None = None,
        first_token_select: str | None = None,
        diag_prior: float | None = None,
    ) -> Alignments:
        """Alignments of the training corpus, one entry per input line.

        The result behaves like a read-only list: ``len()``, indexing, slicing and iteration
        give lists of ``(source, target)`` links (0-based positions). Lines that were skipped
        in training (empty, or longer than ``max_len``) give empty lists.

        Args:
            symmetrize: One of :data:`METHODS`; for two-direction solvers (``"max-theta"``).
                ``"union"`` is the published 2D-Linking result.
            direction: ``"fwd"`` (every target word has at most one link), ``"inv"`` (every
                source word has at most one link) or ``"joint"`` (joint solvers).
            metric, normalize, solver, theta: Override the model's settings for this call.
            candidates, src_fertility, tgt_fertility, budget, penalty, alpha, lam, lazy,
                weights, word_caps: The greedy solver's options; see :class:`Model`.
            granularity, projection, hybrid, max_units, unit_symmetrize, min_piece_chars,
                affix_cap: Unit-level alignment; see :class:`Model`.
            token_select, max_states, llr_cutoff, positional, ties, feedback, fb_solver,
                fb_theta, fb_normalize, fb_from: Moore's pipeline, positional selection, Max-theta's
                tie rule and the feedback round, which here runs its first pass over the
                training corpus; see :class:`Model`.

        With neither ``symmetrize`` nor ``direction``, ``"max-theta"`` is symmetrised with
        ``grow-diag-final-and`` and a joint solver returns its joint alignment.

        Raises:
            ValueError: the model was loaded from a file (no training alignments), both
                arguments were given, the solver cannot give the requested output (for
                example ``symmetrize`` with ``"threshold-all"``), or an option is invalid.
        """
        opts = _check_options(
            metric,
            normalize,
            solver,
            theta,
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        )
        units = _check_units(
            granularity, projection, hybrid, max_units, unit_symmetrize, min_piece_chars, affix_cap
        )
        ext = _check_ext(locals(), _SOLVER_KEYS)
        return self._inner.training_alignments(symmetrize, direction, *opts, *units, ext)

    def write_alignments(
        self,
        path: str | os.PathLike[str],
        format: str = "pharaoh",
        symmetrize: str | None = None,
        direction: str | None = None,
        *,
        metric: str | None = None,
        normalize: bool | None = None,
        solver: str | None = None,
        theta: float | None = None,
        candidates: str | None = None,
        src_fertility: int | None = None,
        tgt_fertility: int | None = None,
        budget: float | None = None,
        penalty: float | None = None,
        alpha: float | None = None,
        lam: float | None = None,
        lazy: bool | None = None,
        weights: str | None = None,
        word_caps: str | None = None,
        granularity: str | None = None,
        projection: str | None = None,
        hybrid: str | None = None,
        max_units: int | None = None,
        unit_symmetrize: str | None = None,
        min_piece_chars: int | None = None,
        affix_cap: float | None = None,
        token_select: str | None = None,
        max_states: int | None = None,
        llr_cutoff: float | None = None,
        positional: bool | None = None,
        ties: str | None = None,
        feedback: str | None = None,
        fb_solver: str | None = None,
        fb_theta: float | None = None,
        fb_normalize: bool | None = None,
        fb_from: str | None = None,
        first_token_select: str | None = None,
        diag_prior: float | None = None,
    ) -> None:
        """Write the training alignments to ``path`` (one line of ``i-j`` links per input
        line, source-target orientation).

        Args:
            path: Output file.
            format: Only ``"pharaoh"``. gizapp's ``"a3"`` (GIZA++ ``A3.final``) has no
                counterpart here and raises ``ValueError``.
            symmetrize, direction, metric, normalize, solver, theta, the greedy and the
                unit-level keywords: As for :meth:`alignments`.
        """
        if format != "pharaoh":
            raise ValueError(
                f"format must be 'pharaoh', not {format!r} (coalign does not write GIZA++ A3 files)"
            )
        opts = _check_options(
            metric,
            normalize,
            solver,
            theta,
            candidates,
            src_fertility,
            tgt_fertility,
            budget,
            penalty,
            alpha,
            lam,
            lazy,
            weights,
            word_caps,
        )
        units = _check_units(
            granularity, projection, hybrid, max_units, unit_symmetrize, min_piece_chars, affix_cap
        )
        ext = _check_ext(locals(), _SOLVER_KEYS)
        self._inner.write_training_alignments(
            os.fspath(path), symmetrize, direction, *opts, *units, ext
        )

    def align(
        self,
        src: Sentence,
        tgt: Sentence,
        symmetrize: str | None = None,
        direction: str | None = None,
        *,
        metric: str | None = None,
        normalize: bool | None = None,
        solver: str | None = None,
        theta: float | None = None,
        candidates: str | None = None,
        src_fertility: int | None = None,
        tgt_fertility: int | None = None,
        budget: float | None = None,
        penalty: float | None = None,
        alpha: float | None = None,
        lam: float | None = None,
        lazy: bool | None = None,
        weights: str | None = None,
        word_caps: str | None = None,
        granularity: str | None = None,
        projection: str | None = None,
        hybrid: str | None = None,
        max_units: int | None = None,
        unit_symmetrize: str | None = None,
        min_piece_chars: int | None = None,
        affix_cap: float | None = None,
        token_select: str | None = None,
        max_states: int | None = None,
        llr_cutoff: float | None = None,
        positional: bool | None = None,
        ties: str | None = None,
        feedback: str | None = None,
        fb_solver: str | None = None,
        fb_theta: float | None = None,
        fb_normalize: bool | None = None,
        fb_from: str | None = None,
        first_token_select: str | None = None,
        diag_prior: float | None = None,
        fitness: str | Sequence[str] | None = None,
        loglinear: str | None = None,
        classes: Sequence[str | os.PathLike[str]] | None = None,
        vote_links: Sequence[str | os.PathLike[str]] | None = None,
        signal_links: str | os.PathLike[str] | None = None,
        stem: str | None = None,
        stem_k: float | None = None,
        stem_safe: float | None = None,
        stem_safe_links: str | os.PathLike[str] | None = None,
        feedback_links: str | os.PathLike[str] | None = None,
        feedback_corpus: Sequence[str | os.PathLike[str]] | None = None,
        spans: str | None = None,
        span_links: str | os.PathLike[str] | None = None,
        span_from_words: bool | None = None,
        span_theta: float | None = None,
        span_weight: float | None = None,
        span_null: float | None = None,
        span_solver: str | None = None,
        span_stem: str | None = None,
        span_exact_max: int | None = None,
    ) -> list[Link]:
        """Align one sentence pair and return its links.

        Args:
            src, tgt: The sentences, as lists of tokens or as strings split on whitespace.
            symmetrize, direction, metric, normalize, solver, theta, the greedy, unit-level
                and solver-family keywords: As for :meth:`alignments`, except that with
                ``feedback`` the first pass is over this sentence pair (see :class:`Model`).
            fitness, loglinear, classes, vote_links, signal_links, stem, stem_k, stem_safe,
                stem_safe_links, feedback_links, feedback_corpus, spans, span_links,
                span_from_words, span_theta, span_weight, span_null, span_solver, span_stem,
                span_exact_max: Fitness, stems and spans; see :class:`Model`.

        Words that were not in the training data have no association with anything and are
        left unlinked at word level; at unit level they are segmented and their units can
        link. Sentences are never skipped, whatever their length (up to 65,535
        tokens).
        """
        units = _check_units(
            granularity, projection, hybrid, max_units, unit_symmetrize, min_piece_chars, affix_cap
        )
        ext = _check_ext(locals(), _SOLVER_KEYS + _ALIGN_KEYS)
        result = self._inner.align_many(
            [sentence_to_line(src, "src")],
            [sentence_to_line(tgt, "tgt")],
            symmetrize,
            direction,
            0,
            *_check_options(
                metric,
                normalize,
                solver,
                theta,
                candidates,
                src_fertility,
                tgt_fertility,
                budget,
                penalty,
                alpha,
                lam,
                lazy,
                weights,
                word_caps,
            ),
            *units,
            ext,
        )
        return result[0]

    def align_many(
        self,
        src: TextSource,
        tgt: TextSource,
        symmetrize: str | None = None,
        direction: str | None = None,
        threads: int = 0,
        *,
        metric: str | None = None,
        normalize: bool | None = None,
        solver: str | None = None,
        theta: float | None = None,
        candidates: str | None = None,
        src_fertility: int | None = None,
        tgt_fertility: int | None = None,
        budget: float | None = None,
        penalty: float | None = None,
        alpha: float | None = None,
        lam: float | None = None,
        lazy: bool | None = None,
        weights: str | None = None,
        word_caps: str | None = None,
        granularity: str | None = None,
        projection: str | None = None,
        hybrid: str | None = None,
        max_units: int | None = None,
        unit_symmetrize: str | None = None,
        min_piece_chars: int | None = None,
        affix_cap: float | None = None,
        token_select: str | None = None,
        max_states: int | None = None,
        llr_cutoff: float | None = None,
        positional: bool | None = None,
        ties: str | None = None,
        feedback: str | None = None,
        fb_solver: str | None = None,
        fb_theta: float | None = None,
        fb_normalize: bool | None = None,
        fb_from: str | None = None,
        first_token_select: str | None = None,
        diag_prior: float | None = None,
        fitness: str | Sequence[str] | None = None,
        loglinear: str | None = None,
        classes: Sequence[str | os.PathLike[str]] | None = None,
        vote_links: Sequence[str | os.PathLike[str]] | None = None,
        signal_links: str | os.PathLike[str] | None = None,
        stem: str | None = None,
        stem_k: float | None = None,
        stem_safe: float | None = None,
        stem_safe_links: str | os.PathLike[str] | None = None,
        feedback_links: str | os.PathLike[str] | None = None,
        feedback_corpus: Sequence[str | os.PathLike[str]] | None = None,
        spans: str | None = None,
        span_links: str | os.PathLike[str] | None = None,
        span_from_words: bool | None = None,
        span_theta: float | None = None,
        span_weight: float | None = None,
        span_null: float | None = None,
        span_solver: str | None = None,
        span_stem: str | None = None,
        span_exact_max: int | None = None,
    ) -> Alignments:
        """Align many sentence pairs in parallel.

        Args:
            src, tgt: Line-aligned text files, or lists of sentences (strings or token
                lists) of equal length. Every line is aligned: none is skipped for length.
            symmetrize, direction, metric, normalize, solver, theta, the greedy, unit-level
                and solver-family keywords: As for :meth:`alignments`, except that with
                ``feedback`` the first pass is over the text being aligned, not the training
                corpus (see :class:`Model`).
            fitness, loglinear, classes, vote_links, signal_links, stem, stem_k, stem_safe,
                stem_safe_links, feedback_links, feedback_corpus, spans, span_links,
                span_from_words, span_theta, span_weight, span_null, span_solver, span_stem,
                span_exact_max: Fitness, stems and spans; see :class:`Model`.
            threads: Worker threads, 0 for all cores.

        The result is the same at any number of threads. The GIL is released while aligning
        and Ctrl-C interrupts the call. An interrupt stops every coalign call running in
        the process, not only this one.
        """
        units = _check_units(
            granularity, projection, hybrid, max_units, unit_symmetrize, min_piece_chars, affix_cap
        )
        ext = _check_ext(locals(), _SOLVER_KEYS + _ALIGN_KEYS)
        return self._inner.align_many(
            text_source(src, "src"),
            text_source(tgt, "tgt"),
            symmetrize,
            direction,
            _check_threads(threads),
            *_check_options(
                metric,
                normalize,
                solver,
                theta,
                candidates,
                src_fertility,
                tgt_fertility,
                budget,
                penalty,
                alpha,
                lam,
                lazy,
                weights,
                word_caps,
            ),
            *units,
            ext,
        )


def train(
    src: TextSource,
    tgt: TextSource,
    threads: int = 0,
    *,
    max_len: int = 100,
    callback: Callable[[Progress], None] | None = None,
    metric: str | None = None,
    theta: float | None = None,
    solver: str | None = None,
    normalize: bool | None = None,
    granularity: str = "word",
    count_mode: str = "binary",
    bpe_min_freq: int = 2,
    boundary: str = "marked",
    candidates: str | None = None,
    src_fertility: int | None = None,
    tgt_fertility: int | None = None,
    budget: float | None = None,
    penalty: float | None = None,
    alpha: float | None = None,
    lam: float | None = None,
    lazy: bool | None = None,
    weights: str | None = None,
    word_caps: str | None = None,
    token_select: str | None = None,
    max_states: int | None = None,
    llr_cutoff: float | None = None,
    positional: bool | None = None,
    ties: str | None = None,
    feedback: str | None = None,
    fb_solver: str | None = None,
    fb_theta: float | None = None,
    fb_normalize: bool | None = None,
    fb_from: str | None = None,
    first_token_select: str | None = None,
    diag_prior: float | None = None,
) -> Model:
    """Count word co-occurrences in a parallel corpus and return a :class:`Model`.

    Training is exact counting of sentence-level co-occurrences; scores and alignments are
    computed from the counts when asked for. Nothing is iterated.

    **The default pipeline** (chosen on en-is, ro-en and en-fr dev
    data). With no link-selection keyword (``metric``, ``theta``, ``solver``, ``normalize``,
    the greedy, Moore and feedback keywords, ``diag_prior``, or a ``granularity`` other than
    ``"word"``), the model's default configuration is :func:`default_pipeline`:
    2D-normalised association with a diagonal prior, Moore's competitive linking with token
    selection C, one feedback round over the training corpus, and Moore C again on the
    feedback scores. Its output is one joint alignment (``directions == ("joint",)``). Give
    any of those keywords and every keyword not given takes the default listed below (Max-θ,
    theta 0.2, MI), as ``coalign train`` does with options.

    Args:
        src, tgt: The two sides of the corpus: paths of line-aligned text files, or lists of
            sentences (each a string split on whitespace, or a list of tokens) of equal
            length. A plain ``str`` is always a file path.
        threads: Worker threads, for counting and for this model's training alignments;
            0 uses all cores. Results are the same at any number of threads.
        max_len: Sentence pairs with a side longer than this many tokens are skipped (at most
            65,535). Only training skips sentences; :meth:`Model.align` never does.
        callback: Called with a :class:`Progress` after each phase (``read``, ``count``, and
            ``units`` with a unit granularity). An
            exception raised by it stops training and propagates. Progress is also logged to
            the ``coalign`` logger at INFO level.
        metric: Association metric, one of :data:`METRICS` (default ``"mi"``).
        theta: Threshold on the 0-1 scale of the 2D-normalised scores (the paper's 20 is 0.2,
            the default). A link needs a score strictly above it.
        solver: ``"max-theta"`` (default; the published method, two directions),
            ``"threshold-all"`` (every cell above theta) or ``"greedy"`` (greedy selection
            under fertility caps; theta is its minimum gain). The last two give one
            joint alignment, so ``directions == ("joint",)`` and symmetrisation is refused.
        normalize: Apply 2D normalisation (the published method, the default). ``False``
            selects on raw association scores, and then ``theta`` is in the metric's units.
        granularity: Also train segmenters and count units: ``"word"`` (default, nothing
            extra), ``"identity"``, ``"bpe:N"`` (N merges per side) or ``"SRC/TGT"`` with a
            different segmenter per side (``"identity/bpe:8000"``). The model then aligns at
            this granularity by default, with ``default_projection == "any-link"`` (as
            ``coalign train --granularity``); see :class:`Model`.
        count_mode: Unit counting mode: ``"binary"`` (default), ``"max-occurrence"`` or
            ``"frequency"`` (only the ``"dice"`` metric is defined on frequency counts, and a
            metric that is not raises ``ValueError`` when aligning). Needs a unit granularity.
        bpe_min_freq: BPE stops when the most frequent pair is rarer than this.
        boundary: ``"marked"`` (a word-initial piece and the same string inside a word are
            different units) or ``"merged"`` (one unit).
        candidates, src_fertility, tgt_fertility, budget, penalty, alpha, lam, lazy, weights,
            word_caps: Options of ``solver="greedy"``; see :class:`Model`. Default: every cell
            is a candidate, target fertility 1, no source cap, no budget, no penalty, the
            modular objective, lazy evaluation, matrix weights, no word-dependent caps.
        token_select, max_states, llr_cutoff, positional, ties, feedback, fb_solver, fb_theta,
            fb_normalize, fb_from, first_token_select, diag_prior: Moore's pipeline
            (``solver="moore"``), the cut-off,
            positional relabelling, Max-theta's tie rule (``"positional"``, the default, or
            ``"first"``) and the feedback round; see :class:`Model`. They become the model's
            defaults for :meth:`Model.alignments` (the training corpus is aligned by the round's
            second pass, with duplicate sentences counted as often as they occur, as ``train
            --feedback`` does).

    Returns:
        The trained :class:`Model`, which also holds the training corpus.

    Raises:
        ValueError: bad arguments (unknown metric or solver, mismatched corpus sizes, a token
            with whitespace, no usable sentence pairs, ...).
        FileNotFoundError, OSError: unreadable input files.
        KeyboardInterrupt: Ctrl-C. This (and an exception raised by ``callback``) stops every
            coalign call running in the process.

    The GIL is released for the whole run, so other Python threads keep running.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"max_len must be a positive integer, got {max_len!r}")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")
    ext = _check_ext(locals(), _SOLVER_KEYS)
    selection = (
        metric,
        theta,
        solver,
        normalize,
        candidates,
        src_fertility,
        tgt_fertility,
        budget,
        penalty,
        alpha,
        lam,
        lazy,
        weights,
        word_caps,
    )
    if all(v is None for v in selection) and not ext and granularity == "word":
        # No link-selection keyword: the default pipeline, as the CLI's train.
        ext = dict(_core.default_pipeline())
        metric, theta = ext.pop("metric"), ext.pop("theta")
        solver, normalize = ext.pop("solver"), ext.pop("normalize")
        ext["_default_pipeline"] = True
    else:
        metric = "mi" if metric is None else metric
        theta = 0.2 if theta is None else theta
        solver = "max-theta" if solver is None else solver
        normalize = True if normalize is None else normalize
    if not isinstance(metric, str) or not isinstance(solver, str):
        raise TypeError("metric and solver must be str")
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize must be a bool, got {type(normalize).__name__}")
    for name, value in (
        ("granularity", granularity),
        ("count_mode", count_mode),
        ("boundary", boundary),
    ):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if isinstance(bpe_min_freq, bool) or not isinstance(bpe_min_freq, int) or bpe_min_freq < 0:
        raise ValueError(f"bpe_min_freq must be a non-negative integer, got {bpe_min_freq!r}")
    theta = _check_theta(theta)
    assert theta is not None
    greedy = _check_greedy(
        candidates,
        src_fertility,
        tgt_fertility,
        budget,
        penalty,
        alpha,
        lam,
        lazy,
        weights,
        word_caps,
    )

    def on_progress(
        direction: str | None,
        phase: str,
        iteration: int,
        of: int,
        perplexity: float,
        seconds: float,
        message: str | None,
    ) -> None:
        event = Progress(direction, phase, iteration, of, perplexity, seconds, message)
        logger.info("%s", event)
        if callback is not None:
            callback(event)

    inner = _core.train(
        text_source(src, "src"),
        text_source(tgt, "tgt"),
        _check_threads(threads),
        max_len,
        metric,
        theta,
        solver,
        normalize,
        on_progress,
        granularity,
        count_mode,
        bpe_min_freq,
        boundary,
        *greedy,
        ext,
    )
    return Model(inner)


def default_pipeline() -> dict[str, object]:
    """The default configuration as keywords of :func:`train`.

    :func:`train` uses it when it is given no link-selection keyword, and a loaded
    :class:`Model` aligns with it when a call gives none. ``train(src, tgt,
    **default_pipeline())`` trains the same model.
    """
    return dict(_core.default_pipeline())


# -- symmetrisation -------------------------------------------------------------------------


def symmetrize(
    fwd: Sequence[Link],
    inv: Sequence[Link],
    src_len: int,
    tgt_len: int,
    method: str = "grow-diag-final-and",
) -> list[Link]:
    """Symmetrise the two directional alignments of one sentence pair.

    Both ``fwd`` and ``inv`` are lists of ``(source, target)`` links; ``src_len`` and
    ``tgt_len`` are the sentence lengths in tokens. The result is sorted. The grow-diag family
    reproduces ``symal`` exactly.
    """
    return symmetrize_many([fwd], [inv], [src_len], [tgt_len], method)[0]


def symmetrize_many(
    fwd: Sequence[Sequence[Link]],
    inv: Sequence[Sequence[Link]],
    src_lengths: Sequence[int],
    tgt_lengths: Sequence[int],
    method: str = "grow-diag-final-and",
) -> list[list[Link]]:
    """Symmetrise many sentence pairs in parallel; see :func:`symmetrize`."""
    if len(src_lengths) != len(tgt_lengths):
        raise ValueError("src_lengths and tgt_lengths must have the same size")
    return _core.symmetrize_many(
        list(zip(src_lengths, tgt_lengths)),
        [list(map(tuple, f)) for f in fwd],
        [list(map(tuple, i)) for i in inv],
        method,
    )


def parse_pharaoh(line: str) -> list[Link]:
    """Parse a Pharaoh alignment line such as ``"0-0 1-2"`` into links."""
    return _core.parse_pharaoh(line)


# -- span units -----------------------------------------------------------------------------


def spans_learn(
    src: str | os.PathLike[str],
    tgt: str | os.PathLike[str],
    output: str,
    *,
    merges: int | tuple[int, int] = 1000,
    batch: int = 0,
    min_count: int = 2,
    max_words: int = 4,
    npmi: float | None = None,
    entropy: float | None = None,
    link_rate: float | None = None,
    links: str | os.PathLike[str] | None = None,
    stem: str | None = None,
    threads: int = 0,
) -> None:
    """Learn word-level merges (multiword units), as ``coalign spans learn``.

    A BPE over adjacent words: the most frequent adjacent unit pairs that pass the cohesion
    filters are merged, in batches. Writes ``OUTPUT.src.merges`` and ``OUTPUT.tgt.merges``.

    Args:
        src, tgt: Line-aligned text files.
        output: Output prefix.
        merges: Merges per side: one number, or ``(source, target)``.
        batch: Merges per batch (counts are recomputed after each; 0: a tenth of the merges).
        min_count: A pair must occur at least this often.
        max_words: A unit has at most this many words.
        npmi, entropy, link_rate: Cohesion filters (internal NPMI of the pair; branching
            entropy in bits before and after it; the share of its occurrences whose parts are
            linked to partners at most one position apart, which needs ``links``).
        links: Word alignment of ``src`` and ``tgt`` (Pharaoh, one line per line).
        stem: ``"first:N"`` or ``"last:N"``: learn over stems (use the same rule in
            :func:`spans_apply` and ``span_stem``).
        threads: Worker threads, 0 for all cores.

    Raises:
        ValueError: bad options or input; OSError: unreadable or unwritable files.
    """
    if isinstance(merges, int) and not isinstance(merges, bool):
        pair = (merges, merges)
    else:
        pair = (merges[0], merges[1])  # type: ignore[index]
    _core.spans_learn(
        os.fspath(src),
        os.fspath(tgt),
        output,
        _check_threads(threads),
        pair,
        batch,
        min_count,
        max_words,
        _check_number("npmi", npmi),
        _check_number("entropy", entropy),
        _check_number("link_rate", link_rate),
        None if links is None else os.fspath(links),
        stem,
    )


def spans_apply(
    merges: str,
    src: str | os.PathLike[str],
    tgt: str | os.PathLike[str],
    output: str,
    *,
    stem: str | None = None,
    threads: int = 0,
) -> None:
    """Write the texts with the merges of :func:`spans_learn` applied (``spans apply``).

    Args:
        merges: The prefix :func:`spans_learn` wrote (``MERGES.src.merges``, ``.tgt.merges``).
        src, tgt: Line-aligned text files.
        output: Output prefix: ``OUTPUT.src`` and ``OUTPUT.tgt`` (a unit of several words is
            written as its words joined by ``‿``).
        stem: As for :func:`spans_learn`.
        threads: Worker threads, 0 for all cores.
    """
    _core.spans_apply(merges, os.fspath(src), os.fspath(tgt), output, _check_threads(threads), stem)
