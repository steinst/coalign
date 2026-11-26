"""Model format v1 is frozen: the committed v1 files must load and align as recorded (the Rust
test ``crates/coalign/tests/model_v1.rs`` covers the bytes)."""

from __future__ import annotations

from pathlib import Path

import pytest
import coalign

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "model-v1"


def _lines(name: str) -> list[str]:
    return (FIXTURES / name).read_text().splitlines()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("word", "expected-word.pharaoh"),
        ("bpe", "expected-bpe.pharaoh"),
        ("mixed", "expected-mixed.pharaoh"),
    ],
)
def test_v1_model_aligns_as_recorded(model: str, expected: str) -> None:
    m = coalign.Model.load(FIXTURES / f"{model}.coalign")
    out = m.align_many(FIXTURES / "new.en", FIXTURES / "new.fr")
    assert [out.pharaoh(i) for i in range(len(out))] == _lines(expected)


def test_v1_model_properties() -> None:
    word = coalign.Model.load(FIXTURES / "word.coalign")
    assert word.granularities == ("word",)
    assert (word.src_vocab_size, word.tgt_vocab_size) == (11, 15)
    assert not word.has_training_alignments
    bpe = coalign.Model.load(FIXTURES / "bpe.coalign")
    assert bpe.default_granularity == "bpe:20"
    assert "bpe:20" in bpe.granularities


def test_v1_model_saves_back_identically(tmp_path: Path) -> None:
    for name in ("word", "bpe", "mixed"):
        m = coalign.Model.load(FIXTURES / f"{name}.coalign")
        m.save(tmp_path / f"{name}.coalign")
        assert (tmp_path / f"{name}.coalign").read_bytes() == (
            FIXTURES / f"{name}.coalign"
        ).read_bytes()


def test_a_version_2_file_is_refused(tmp_path: Path) -> None:
    data = bytearray((FIXTURES / "word.coalign").read_bytes())
    data[8:12] = (2).to_bytes(4, "little")
    (tmp_path / "v2.coalign").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="unsupported version 2"):
        coalign.Model.load(tmp_path / "v2.coalign")
