"""Type stubs for the native module (internal)."""

import os
from collections.abc import Iterator
from typing import Callable, overload

from typing_extensions import TypeAlias

_Link: TypeAlias = tuple[int, int]
_Path: TypeAlias = str | os.PathLike[str]

DEFAULT_THETA: float

def version() -> str: ...

class Alignments:
    """A read-only sequence of alignments: one list of ``(source, target)`` links per line."""

    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, index: int) -> list[_Link]: ...
    @overload
    def __getitem__(self, index: slice) -> list[list[_Link]]: ...
    def __iter__(self) -> Iterator[list[_Link]]: ...
    def pharaoh(self, i: int) -> str:
        """Pharaoh-format line of alignment ``i``."""
    def to_list(self) -> list[list[_Link]]:
        """All alignments as a list of lists."""
    def write(self, path: _Path) -> None:
        """Write the alignments in Pharaoh format."""

class Model:
    @property
    def scheme(self) -> str: ...
    @property
    def default_granularity(self) -> str: ...
    @property
    def default_projection(self) -> str: ...
    @property
    def granularities(self) -> list[str]: ...
    @property
    def directions(self) -> list[str]: ...
    @property
    def src_vocab_size(self) -> int: ...
    @property
    def tgt_vocab_size(self) -> int: ...
    @property
    def has_training_alignments(self) -> bool: ...
    def corpus_stats(self) -> tuple[int, int, int, int, int] | None: ...
    def save(self, path: _Path) -> None: ...
    @staticmethod
    def load(path: _Path) -> Model: ...
    def training_alignments(
        self,
        symmetrize: str | None = None,
        direction: str | None = None,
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
        ext: dict[str, object] | None = None,
    ) -> Alignments: ...
    def write_training_alignments(
        self,
        path: _Path,
        symmetrize: str | None = None,
        direction: str | None = None,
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
        ext: dict[str, object] | None = None,
    ) -> None: ...
    def align_many(
        self,
        src: str | list[str],
        tgt: str | list[str],
        symmetrize: str | None = None,
        direction: str | None = None,
        threads: int = 0,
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
        ext: dict[str, object] | None = None,
    ) -> Alignments: ...

def train(
    src: str | list[str],
    tgt: str | list[str],
    threads: int,
    max_len: int,
    metric: str,
    theta: float,
    solver: str,
    normalize: bool,
    progress: Callable[[str | None, str, int, int, float, float, str | None], None] | None = None,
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
    ext: dict[str, object] | None = None,
) -> Model: ...
def spans_learn(
    src: str,
    tgt: str,
    output: str,
    threads: int = 0,
    merges: tuple[int, int] = (1000, 1000),
    batch: int = 0,
    min_count: int = 2,
    max_words: int = 4,
    npmi: float | None = None,
    entropy: float | None = None,
    link_rate: float | None = None,
    links: str | None = None,
    stem: str | None = None,
) -> None: ...
def spans_apply(
    merges: str,
    src: str,
    tgt: str,
    output: str,
    threads: int = 0,
    stem: str | None = None,
) -> None: ...
def symmetrize_many(
    lengths: list[tuple[int, int]],
    fwd: list[list[_Link]],
    inv: list[list[_Link]],
    method: str,
) -> list[list[_Link]]: ...
def default_pipeline() -> dict[str, object]: ...
def parse_pharaoh(line: str) -> list[_Link]: ...
