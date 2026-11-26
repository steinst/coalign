"""The public Python API is frozen (docs/API.md). ``api_v1.json`` is a snapshot of every public
name, signature and constant. A change that fails this test is an API change: additions are
allowed in a minor release (regenerate the snapshot with ``python tests/python/test_api_frozen.py
--write`` and say so in the changelog); removals, renames and changed parameters need a major
version.

The gizapp side of the contract (the same names and behaviour wherever there is no documented
difference) is ``test_conformance.py``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import sys
import typing
from pathlib import Path

import pytest
import coalign

SNAPSHOT = Path(__file__).with_name("api_v1.json")


def _sig(obj: object) -> str:
    try:
        return str(inspect.signature(obj))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "<builtin>"


def snapshot() -> dict[str, object]:
    out: dict[str, object] = {}
    for name in sorted(coalign.__all__):
        obj = getattr(coalign, name)
        if inspect.isclass(obj):
            members: dict[str, str] = {}
            for m, v in sorted(vars(obj).items()):
                if m.startswith("_") and m not in ("__len__", "__getitem__", "__iter__"):
                    continue
                if isinstance(v, (property, staticmethod, classmethod)) or not callable(v):
                    kind = "property" if isinstance(v, property) else type(v).__name__
                    members[m] = kind
                else:
                    members[m] = _sig(v)
            if dataclasses.is_dataclass(obj):
                members["<fields>"] = ", ".join(
                    f"{f.name}: {f.type}" for f in dataclasses.fields(obj)
                )
            out[name] = {"class": members}
        elif typing.get_origin(obj) is not None:
            out[name] = {"alias": str(obj)}
        elif callable(obj):
            out[name] = {"function": _sig(obj)}
        else:
            out[name] = {"value": list(obj) if isinstance(obj, tuple) else repr(obj)}
    return out


def test_public_api_matches_the_v1_snapshot() -> None:
    expected = json.loads(SNAPSHOT.read_text())
    got = snapshot()
    assert got == expected


def test_version_is_a_semver_triple() -> None:
    parts = coalign.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)


def test_every_gizapp_name_exists_except_the_classes_api() -> None:
    gizapp = pytest.importorskip("gizapp")
    missing = set(gizapp.__all__) - set(coalign.__all__)
    assert missing == {"train_classes", "write_classes"}  # no word classes


if __name__ == "__main__" and "--write" in sys.argv:
    SNAPSHOT.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {SNAPSHOT}")
