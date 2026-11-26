"""coalign: association-based word alignment (2D-Linking), with gizapp's API.

Quick start::

    import coalign

    model = coalign.train("corpus.en", "corpus.fr")   # the default pipeline (D7)
    model.save("en-fr.coalign")

    for links in model.alignments():                        # one joint alignment per line
        ...                                                 # list of (source, target) links

    coalign.train("corpus.en", "corpus.fr", solver="max-theta")   # 2D-Linking, gdfa

    model = coalign.Model.load("en-fr.coalign")
    model.align(["the", "house"], ["la", "maison"])         # [(0, 0), (1, 1)]

See :func:`train`, :class:`Model` and :func:`symmetrize`. Progress is reported through the
``coalign`` logger and an optional callback.
"""

from __future__ import annotations

import logging as _logging

from coalign._core import version as _version
from coalign.model import (
    METHODS,
    METRICS,
    SOLVERS,
    Alignments,
    Link,
    Model,
    Progress,
    default_pipeline,
    parse_pharaoh,
    spans_apply,
    spans_learn,
    symmetrize,
    symmetrize_many,
    train,
)

__version__: str = _version()

_logging.getLogger("coalign").addHandler(_logging.NullHandler())

__all__ = [
    "METHODS",
    "METRICS",
    "SOLVERS",
    "Alignments",
    "Link",
    "Model",
    "Progress",
    "__version__",
    "default_pipeline",
    "parse_pharaoh",
    "spans_apply",
    "spans_learn",
    "symmetrize",
    "symmetrize_many",
    "train",
]
