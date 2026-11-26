"""Shared fixtures: a tiny synthetic parallel corpus (no real text is committed)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest


def make_corpus(
    n: int = 400, vocab: int = 40, seed: int = 7, min_len: int = 3, max_len: int = 9
) -> tuple[list[list[str]], list[list[str]], list[list[int]]]:
    """Source sentences, target sentences and the gold permutation of each pair.

    Target word ``t{k}`` translates source word ``s{k}``; each target sentence is the source
    sentence with a few adjacent words swapped.
    """
    rng = random.Random(seed)
    src, tgt, perms = [], [], []
    for _ in range(n):
        length = rng.randint(min_len, max_len)
        words = [rng.randrange(vocab) for _ in range(length)]
        order = list(range(length))
        for _ in range(rng.randint(0, 2)):
            i = rng.randrange(length - 1)
            order[i], order[i + 1] = order[i + 1], order[i]
        src.append([f"s{w}" for w in words])
        tgt.append([f"t{words[o]}" for o in order])
        perms.append(order)
    return src, tgt, perms


def noisy_corpus(n: int, vocab: int, max_len: int, seed: int):
    """make_corpus with a quarter of the target words replaced and some inserted, so that the
    options have something to decide (an exact word-for-word corpus is too easy)."""
    import random

    src, tgt, _ = make_corpus(n=n, vocab=vocab, max_len=max_len, seed=seed)
    rng = random.Random(seed + 1000)
    out = []
    for sent in tgt:
        s = [f"t{rng.randrange(vocab)}" if rng.random() < 0.25 else w for w in sent]
        if rng.random() < 0.5:
            s.insert(rng.randrange(len(s) + 1), f"t{rng.randrange(vocab)}")
        out.append(s)
    return src, out


@pytest.fixture(scope="session")
def corpus():
    return make_corpus()


@pytest.fixture()
def corpus_files(tmp_path: Path, corpus):
    src, tgt, _ = corpus
    a, b = tmp_path / "c.src", tmp_path / "c.tgt"
    a.write_text("".join(" ".join(s) + "\n" for s in src), encoding="utf-8")
    b.write_text("".join(" ".join(t) + "\n" for t in tgt), encoding="utf-8")
    return a, b


@pytest.fixture(scope="session")
def model(corpus):
    import coalign

    src, tgt, _ = corpus
    # Max-θ (2D-Linking): most API tests are about its two directions and symmetrisations.
    return coalign.train(src, tgt, threads=2, solver="max-theta")


@pytest.fixture(scope="session")
def default_model(corpus):
    import coalign

    src, tgt, _ = corpus
    return coalign.train(src, tgt, threads=2)
