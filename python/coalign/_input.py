"""Normalisation of user-supplied text arguments (internal)."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Union

    #: A sentence as a string (split on whitespace) or as a list of tokens.
    Sentence = Union[str, Sequence[str]]
    #: A path to a one-sentence-per-line text file, or sentences held in memory.
    TextSource = Union[str, os.PathLike[str], Iterable[Sentence]]

_WHITESPACE = re.compile(r"[ \t\n\r\x0b\x0c]")


def sentence_to_line(sentence: Sentence, where: str) -> str:
    """One sentence as a whitespace-joined line, validating tokens."""
    if isinstance(sentence, str):
        return sentence
    if isinstance(sentence, (bytes, bytearray)):
        raise TypeError(f"{where}: sentences must be str or a list of str, not bytes")
    try:
        tokens = list(sentence)
    except TypeError:
        raise TypeError(
            f"{where}: a sentence must be a str or a list of str, not {type(sentence).__name__}"
        ) from None
    for tok in tokens:
        if not isinstance(tok, str):
            raise TypeError(f"{where}: tokens must be str, got {type(tok).__name__} ({tok!r})")
        if not tok or _WHITESPACE.search(tok):
            raise ValueError(
                f"{where}: token {tok!r} is empty or contains whitespace, which would be "
                "split into several words"
            )
    return " ".join(tokens)


def text_source(source: TextSource, name: str) -> str | list[str]:
    """A file path (as ``str``) or a list of whitespace-joined sentences."""
    if isinstance(source, (str, os.PathLike)):
        return os.fspath(source)
    if isinstance(source, (bytes, bytearray)):
        raise TypeError(f"{name} must be a file path or a list of sentences, not bytes")
    try:
        items = list(source)
    except TypeError:
        raise TypeError(
            f"{name} must be a file path or a list of sentences, not {type(source).__name__}"
        ) from None
    return [sentence_to_line(s, f"{name}[{i}]") for i, s in enumerate(items)]
