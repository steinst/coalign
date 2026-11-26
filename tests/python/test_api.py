"""The Python API, mirroring gizapp's tests/test_api.py where the behaviour is shared."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time

import pytest
import coalign
from conftest import make_corpus, noisy_corpus


def test_train_from_lists_and_alignment_quality(model, corpus):
    src, tgt, _perms = corpus
    assert model.scheme == "2d-linking metric=mi theta=0.2"
    assert model.directions == ("fwd", "inv")
    assert model.has_training_alignments
    stats = model.corpus_stats
    assert stats["lines"] == len(src) and stats["empty"] == 0
    al = model.alignments(direction="fwd")
    assert len(al) == len(src)
    good = total = 0
    for links, s, t in zip(al, src, tgt):
        for i, j in links:
            total += 1
            good += s[i][1:] == t[j][1:]
    assert total > 0 and good / total > 0.9


def test_alignments_sequence_protocol(model, corpus):
    src, tgt, _ = corpus
    al = model.alignments()
    assert len(al) == len(src)
    assert al[0] == next(iter(al)) == al.to_list()[0]
    assert al[-1] == al[len(al) - 1]
    assert al[1:3] == [al[1], al[2]]
    with pytest.raises(IndexError):
        al[len(al)]
    with pytest.raises(TypeError):
        al["x"]
    for links, s, t in zip(al, src, tgt):
        assert all(0 <= i < len(s) and 0 <= j < len(t) for i, j in links)
        assert links == sorted(links)
    assert al.pharaoh(0) == " ".join(f"{i}-{j}" for i, j in al[0])


@pytest.mark.parametrize("method", coalign.METHODS)
def test_symmetrize_matches_function(model, corpus, method):
    src, tgt, _ = corpus
    sym = model.alignments(symmetrize=method)
    fwd = model.alignments(direction="fwd")
    inv = model.alignments(direction="inv")
    for k in range(0, len(src), 17):
        assert sym[k] == coalign.symmetrize(fwd[k], inv[k], len(src[k]), len(tgt[k]), method)
    many = coalign.symmetrize_many(
        fwd[:20], inv[:20], [len(s) for s in src[:20]], [len(t) for t in tgt[:20]], method
    )
    assert many == sym[:20]


def test_union_is_fwd_plus_inv(model):
    fwd, inv = model.alignments(direction="fwd"), model.alignments(direction="inv")
    uni = model.alignments(symmetrize="union")
    for f, i, u in zip(fwd, inv, uni):
        assert u == sorted(set(f) | set(i))


def test_default_selection(model, corpus):
    """D3 (revised): grow-diag-final-and for Max-theta, joint for joint solvers."""
    assert model.alignments().to_list() == model.alignments("grow-diag-final-and").to_list()
    assert model.alignments().to_list() != model.alignments("union").to_list()
    src, tgt, _ = corpus
    joint = coalign.train(src[:100], tgt[:100], solver="threshold-all")
    assert joint.directions == ("joint",)
    assert joint.alignments().to_list() == joint.alignments(direction="joint").to_list()


def test_threshold_all_is_joint_and_refuses_symmetrize(corpus):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="threshold-all", theta=0.3)
    assert m.directions == ("joint",)
    assert "threshold-all" in m.scheme
    with pytest.raises(ValueError, match="joint"):
        m.alignments(symmetrize="union")
    with pytest.raises(ValueError, match="joint"):
        m.alignments(direction="fwd")
    # A joint solver keeps every cell above theta, so it is a superset of Max-theta's union.
    maxtheta = coalign.train(src, tgt, theta=0.3)
    uni = maxtheta.alignments(symmetrize="union")
    for j, u in zip(m.alignments(), uni):
        assert set(u) <= set(j)
    # Max-theta cannot give a joint alignment.
    with pytest.raises(ValueError, match="two directions"):
        maxtheta.alignments(direction="joint")


def test_train_from_files_equals_lists(corpus_files, model):
    a, b = corpus_files
    m = coalign.train(str(a), b, threads=2, solver="max-theta")
    assert m.alignments().to_list() == model.alignments().to_list()


def test_train_threads_give_identical_results(corpus):
    src, tgt, _ = corpus
    one = coalign.train(src, tgt, threads=1, solver="max-theta")
    many = coalign.train(src, tgt, threads=5, solver="max-theta")
    for kw in ({}, {"symmetrize": "union"}, {"direction": "fwd"}, {"direction": "inv"}):
        assert one.alignments(**kw).to_list() == many.alignments(**kw).to_list()


def test_strings_are_split_on_whitespace(corpus):
    src, tgt, _ = corpus
    m1 = coalign.train(
        [" ".join(s) for s in src[:80]],
        [" ".join(t) for t in tgt[:80]],
        threads=1,
        solver="max-theta",
    )
    m2 = coalign.train(src[:80], tgt[:80], threads=1, solver="max-theta")
    assert m1.alignments().to_list() == m2.alignments().to_list()


def test_skipped_lines_keep_positions():
    src = [["a", "b"], [], ["c"] * 5, ["a", "b"], ["b", "a"]]
    tgt = [["x", "y"], ["z"], ["w"] * 5, ["x", "y"], ["y", "x"]]
    m = coalign.train(src, tgt, max_len=4, threads=1, solver="max-theta")
    st = m.corpus_stats
    assert (st["lines"], st["empty"], st["too_long"], st["duplicates"]) == (5, 1, 1, 1)
    al = m.alignments(direction="fwd")
    assert len(al) == 5
    assert al[1] == [] and al[2] == []
    assert al[0] == al[3]


def test_align_never_skips_long_lines(corpus):
    """Only training skips long lines (max_len); align and align_many do not."""
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, max_len=5, threads=1, solver="max-theta")
    assert m.corpus_stats["too_long"] > 0
    long_s = [f"s{k % 40}" for k in range(150)]
    long_t = [f"t{k % 40}" for k in range(150)]
    links = m.align(long_s, long_t)
    # 150 tokens over 40 word types: ties go to the first position of each type.
    assert len(links) >= 40
    assert len(m.align_many([long_s], [long_t])[0]) == len(links)
    # While the training alignments of the skipped lines are empty.
    too_long = [k for k, s in enumerate(src) if len(s) > 5]
    assert too_long and all(m.alignments()[k] == [] for k in too_long)
    assert any(m.align_many(src, tgt)[k] for k in too_long)


def test_save_load_align_reproduces_training(model, default_model, corpus, tmp_path):
    src, tgt, _ = corpus
    path = tmp_path / "m.coalign"
    model.save(path)
    loaded = coalign.Model.load(str(path))
    # A loaded model's own configuration is the default pipeline; any link-selection keyword
    # starts from Max-θ instead (as `coalign align` with options).
    assert loaded.directions == ("joint",)
    assert loaded.scheme == default_model.scheme
    assert (loaded.src_vocab_size, loaded.tgt_vocab_size) == (
        model.src_vocab_size,
        model.tgt_vocab_size,
    )
    assert not loaded.has_training_alignments and loaded.corpus_stats is None
    for d in ("fwd", "inv"):
        assert (
            loaded.align_many(src, tgt, direction=d).to_list()
            == model.alignments(direction=d).to_list()
        )
    assert loaded.align_many(src, tgt, solver="max-theta").to_list() == (
        model.alignments().to_list()
    )
    assert loaded.align(src[5], tgt[5], theta=0.2) == model.alignments()[5]
    assert (
        loaded.align(" ".join(src[5]), " ".join(tgt[5]), symmetrize="union")
        == model.alignments(symmetrize="union")[5]
    )
    # Saving twice gives the same bytes.
    again = tmp_path / "again.coalign"
    model.save(again)
    assert path.read_bytes() == again.read_bytes()


def test_saved_model_remembers_the_metric(corpus, tmp_path):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, metric="dice", theta=0.3)
    path = tmp_path / "dice.coalign"
    m.save(path)
    loaded = coalign.Model.load(path)
    assert "solver=moore" in loaded.scheme  # without keywords: the default pipeline
    # with keywords: the file's metric (theta is not stored)
    assert loaded.align_many(src, tgt, theta=0.3).to_list() == m.alignments().to_list()


def test_align_unknown_words_and_empty(model):
    links = model.align(["s1", "never-seen", "s2"], ["t1", "also-unseen", "t2"])
    assert (0, 0) in links and (2, 2) in links
    assert all(i != 1 and j != 1 for i, j in links)
    assert model.align([], ["t1"]) == []
    assert model.align(["s1"], []) == []


def test_align_many_files_and_threads(model, corpus_files):
    a, b = corpus_files
    r1 = model.align_many(a, b, threads=1)
    r3 = model.align_many(str(a), str(b), threads=3)
    assert r1.to_list() == r3.to_list() == model.alignments().to_list()


def test_align_many_hybrid_lexicon_gives_identical_links():
    """Runs of 10,000 pairs or more use the hash-table hybrid; the links must not change."""
    src, tgt, _ = make_corpus(n=12_000, vocab=300, max_len=12, seed=21)
    m = coalign.train(src, tgt, threads=2, solver="max-theta")
    small = [
        m.align_many(src[k : k + 500], tgt[k : k + 500], threads=2) for k in range(0, 12_000, 500)
    ]
    flat = [links for part in small for links in part]
    assert m.align_many(src, tgt, threads=3).to_list() == flat


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="counts threads in /proc")
def test_align_many_reads_files_inside_its_pool(model, corpus_files, tmp_path):
    a, b = corpus_files
    saved = tmp_path / "m.coalign"
    model.save(saved)
    code = (
        "import os, sys, coalign\n"
        "m = coalign.Model.load(sys.argv[1])\n"
        "m.align_many(sys.argv[2], sys.argv[3], threads=1)\n"
        "print(len(os.listdir('/proc/self/task')))\n"
    )
    # A global pool, if anything started it, would have 16 threads.
    out = subprocess.run(
        [sys.executable, "-c", code, str(saved), str(a), str(b)],
        env={**os.environ, "RAYON_NUM_THREADS": "16"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(out.stdout) < 8


def test_write_alignments(model, corpus, tmp_path):
    src, _tgt, _ = corpus
    p = tmp_path / "o.align"
    model.write_alignments(p, symmetrize="intersection")
    lines = p.read_text().split("\n")
    assert lines.pop() == ""
    assert lines == [
        model.alignments(symmetrize="intersection").pharaoh(i) for i in range(len(src))
    ]
    out = tmp_path / "w.align"
    model.alignments().write(out)
    assert out.read_text().count("\n") == len(src)
    default = tmp_path / "d.align"
    model.write_alignments(default)
    assert default.read_text() == out.read_text()


def test_write_alignments_a3_is_refused(model, tmp_path):
    with pytest.raises(ValueError, match="pharaoh"):
        model.write_alignments(tmp_path / "x", format="a3", direction="fwd")


def test_resolve_errors(model, corpus, tmp_path):
    with pytest.raises(ValueError, match="either symmetrize or direction"):
        model.alignments(symmetrize="union", direction="fwd")
    with pytest.raises(ValueError, match="grow-diag"):
        model.alignments(symmetrize="bogus")
    with pytest.raises(ValueError, match="direction"):
        model.alignments(direction="sideways")
    with pytest.raises(ValueError, match="format"):
        model.write_alignments(tmp_path / "x", format="xml")
    assert not (tmp_path / "x").exists()


def test_option_errors(model, corpus):
    src, tgt, _ = corpus
    with pytest.raises(ValueError, match="unknown metric"):
        coalign.train(src[:5], tgt[:5], metric="bogus")
    with pytest.raises(ValueError, match="unknown solver"):
        coalign.train(src[:5], tgt[:5], solver="lazy-greedy")
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="theta"):
            coalign.train(src[:5], tgt[:5], theta=bad)
        with pytest.raises(ValueError, match="theta"):
            model.alignments(theta=bad)
    with pytest.raises(TypeError, match="theta"):
        model.alignments(theta="0.2")
    with pytest.raises(TypeError, match="normalize"):
        model.alignments(normalize=1)
    with pytest.raises(TypeError, match="normalize"):
        coalign.train(src[:5], tgt[:5], normalize="yes")
    with pytest.raises(ValueError, match="unknown metric"):
        model.align_many(src[:2], tgt[:2], metric="mi+")
    with pytest.raises(ValueError, match="max_len must be at most"):
        coalign.train(src[:5], tgt[:5], max_len=70_000, solver="max-theta")


def test_train_input_errors(corpus):
    src, tgt, _ = corpus
    with pytest.raises(ValueError, match="source has 3 sentences but target has 2"):
        coalign.train(src[:3], tgt[:2], solver="max-theta")
    with pytest.raises(ValueError, match=r"src\[1\]: token 'a b' .*whitespace"):
        coalign.train([["a"], ["a b"]], [["x"], ["y"]], solver="max-theta")
    with pytest.raises(TypeError, match=r"tgt\[0\]: tokens must be str"):
        coalign.train([["a"]], [[1]], solver="max-theta")
    with pytest.raises(TypeError, match="file path or a list"):
        coalign.train(5, [["a"]], solver="max-theta")
    with pytest.raises(FileNotFoundError, match="does-not-exist"):
        coalign.train("does-not-exist.en", "does-not-exist.fr", solver="max-theta")
    with pytest.raises(ValueError, match="no usable sentence pairs"):
        coalign.train([[]], [["a"]], solver="max-theta")
    with pytest.raises(ValueError, match="threads"):
        coalign.train(src[:5], tgt[:5], threads=-1, solver="max-theta")
    with pytest.raises(ValueError, match="max_len"):
        coalign.train(src[:5], tgt[:5], max_len=0, solver="max-theta")
    with pytest.raises(TypeError, match="callback"):
        coalign.train(src[:5], tgt[:5], callback=3, solver="max-theta")


def test_model_file_errors(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        coalign.Model.load(tmp_path / "nope.coalign")
    bad = tmp_path / "bad.coalign"
    bad.write_bytes(b"this is not a model file at all")
    with pytest.raises(ValueError, match="bad.coalign"):
        coalign.Model.load(bad)
    good = tmp_path / "good.coalign"
    model.save(good)
    data = good.read_bytes()
    trunc = tmp_path / "trunc.coalign"
    trunc.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="trunc.coalign"):
        coalign.Model.load(trunc)
    flipped = bytearray(data)
    flipped[len(data) // 2] ^= 0xFF
    corrupt = tmp_path / "corrupt.coalign"
    corrupt.write_bytes(bytes(flipped))
    try:
        coalign.Model.load(corrupt)
    except ValueError as e:  # a flipped byte is caught by validation, or is harmless
        assert "corrupt.coalign" in str(e)
    with pytest.raises(OSError):
        model.save(tmp_path / "missing-dir" / "m.coalign")


def test_loaded_model_has_no_training_alignments(model, tmp_path):
    p = tmp_path / "m.coalign"
    model.save(p)
    loaded = coalign.Model.load(p)
    with pytest.raises(ValueError, match="no training alignments"):
        loaded.alignments()
    with pytest.raises(ValueError, match="no training alignments"):
        loaded.write_alignments(tmp_path / "x")


def test_align_many_errors(model, corpus):
    src, tgt, _ = corpus
    with pytest.raises(ValueError, match="source has 2 sentences but target has 1"):
        model.align_many(src[:2], tgt[:1])
    with pytest.raises(ValueError, match="threads"):
        model.align_many(src[:2], tgt[:2], threads=-2)
    with pytest.raises(TypeError, match="src: tokens must be str"):
        model.align([1, 2], ["a"])
    with pytest.raises(ValueError, match="at most 65535"):
        model.align(["s1"] * 70_000, ["t1"])


def test_symmetrize_errors():
    with pytest.raises(ValueError, match="outside"):
        coalign.symmetrize([(5, 0)], [], 2, 2)
    with pytest.raises(ValueError, match="grow"):
        coalign.symmetrize([], [], 2, 2, "bogus")
    with pytest.raises(ValueError, match="bad link"):
        coalign.parse_pharaoh("0-x")
    assert coalign.parse_pharaoh("0-1 2-3") == [(0, 1), (2, 3)]


def test_progress_callback_and_logging(corpus, caplog):
    src, tgt, _ = corpus
    events = []
    with caplog.at_level(logging.INFO, logger="coalign"):
        coalign.train(src, tgt, threads=2, callback=events.append, solver="max-theta")
    assert all(isinstance(e, coalign.Progress) for e in events)
    assert [(e.direction, e.phase, e.iteration, e.iterations) for e in events] == [
        (None, "read", 0, 0),
        (None, "count", 0, 0),
    ]
    assert all(e.perplexity != e.perplexity and e.seconds >= 0 for e in events)
    assert any(r.getMessage().startswith("[both] read") for r in caplog.records)
    assert any(r.getMessage().startswith("[both] count") for r in caplog.records)


def test_callback_exception_stops_training(corpus):
    src, tgt, _ = corpus

    class Boom(Exception):
        pass

    calls = []

    def cb(ev):
        calls.append(ev)
        raise Boom("stop")

    with pytest.raises(Boom, match="stop"):
        coalign.train(src, tgt, threads=2, callback=cb, solver="max-theta")
    assert len(calls) == 1  # training stopped after the first event
    # The library is usable afterwards.
    coalign.train(src[:30], tgt[:30], threads=1, solver="max-theta")


def test_gil_is_released_while_aligning():
    src, tgt, _ = make_corpus(n=200, vocab=40, seed=9)
    m = coalign.train(src, tgt, threads=2, solver="max-theta")
    big_s, big_t, _ = make_corpus(n=60_000, vocab=40, max_len=40, min_len=30, seed=11)
    lines_s, lines_t = [" ".join(s) for s in big_s], [" ".join(t) for t in big_t]
    ticks = 0
    stop = False

    def spin():
        nonlocal ticks
        while not stop:
            ticks += 1
            time.sleep(0.001)

    th = threading.Thread(target=spin)
    th.start()
    t0 = time.perf_counter()
    m.align_many(lines_s, lines_t, threads=1)
    elapsed = time.perf_counter() - t0
    stop = True
    th.join()
    # With the GIL held the spinner would get ~no turns; allow generous scheduling slack.
    assert elapsed > 0.2 and ticks > 0.1 * elapsed / 0.0011, (ticks, elapsed)


# -- aligner-specific options -----------------------------------------------------------------


@pytest.mark.parametrize("metric", coalign.METRICS)
def test_every_metric_trains_and_aligns(corpus, metric):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, metric=metric, theta=0.2 if metric == "mi" else 0.1)
    assert f"metric={metric}" in m.scheme
    assert m.alignments(symmetrize="union")[0]


def test_theta_is_a_strict_threshold(model):
    # A larger theta keeps a subset of the links of a smaller one, per direction.
    for d in ("fwd", "inv"):
        lo = model.alignments(direction=d, theta=0.1)
        hi = model.alignments(direction=d, theta=0.5)
        assert sum(map(len, lo)) > sum(map(len, hi)) > 0
        assert all(set(h) <= set(l) for l, h in zip(lo, hi))
    # D is at most 1, so nothing can be strictly above theta = 1.
    assert sum(map(len, model.alignments(theta=1.0))) == 0


def _caps_hold(alignments, src_cap, tgt_cap):
    for links in alignments:
        src_counts, tgt_counts = {}, {}
        for i, j in links:
            src_counts[i] = src_counts.get(i, 0) + 1
            tgt_counts[j] = tgt_counts.get(j, 0) + 1
        if any(n > src_cap for n in src_counts.values()):
            return False
        if any(n > tgt_cap for n in tgt_counts.values()):
            return False
    return True


def test_greedy_solver(corpus):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="greedy", src_fertility=1, theta=0.0)
    assert "greedy" in coalign.SOLVERS
    assert m.directions == ("joint",)
    assert m.scheme == "2d-linking metric=mi theta=0 solver=greedy src_fertility=1"
    comp = m.alignments().to_list()
    assert comp == m.alignments(direction="joint").to_list()
    assert _caps_hold(comp, 1, 1)
    with pytest.raises(ValueError, match="joint"):
        m.alignments(symmetrize="union")
    # Greedy with target cap 1 alone is Max-theta's fwd direction (per-column argmax): it links
    # the same target words. (Greedy breaks ties by first index, Max-theta by default by the
    # positional rule since , so the source token of a tied column may differ.)
    maxtheta = coalign.train(src, tgt, theta=0.2)
    fwd = maxtheta.alignments(direction="fwd").to_list()
    greedy = maxtheta.alignments(solver="greedy", theta=0.2).to_list()
    assert [sorted(j for _, j in g) for g in greedy] == [sorted(j for _, j in f) for f in fwd]
    # Overrides keep the other greedy options of the model: tgt_fertility=0 lifts the target
    # cap but src_fertility=1 stays.
    lifted = m.alignments(tgt_fertility=0).to_list()
    assert _caps_hold(lifted, 1, 10**6) and lifted != comp
    # penalty pi = theta pi
    assert m.alignments(penalty=0.3).to_list() == m.alignments(theta=0.3).to_list()
    # A budget limits links per pair: ceil(0.5 (l + m) / 2).
    budgeted = m.alignments(tgt_fertility=0, src_fertility=0, budget=0.5)
    for links, s, t in zip(budgeted, src, tgt):
        n = len(s) + len(t)
        assert len(links) <= -(-n // 4)
    # New text gives the training links.
    assert m.align_many(src, tgt).to_list() == comp
    # Option errors.
    for kw, exc, msg in (
        ({"src_fertility": 1}, ValueError, "need solver='greedy'"),
        ({"solver": "threshold-all", "budget": 1.0}, ValueError, "need solver='greedy'"),
        ({"solver": "greedy", "candidates": "top:3"}, ValueError, "candidate strategy"),
        ({"solver": "greedy", "candidates": "row:0"}, ValueError, "k >= 1"),
        ({"solver": "greedy", "budget": -1.0}, ValueError, "budget"),
        ({"solver": "greedy", "penalty": float("nan")}, ValueError, "penalty"),
        ({"solver": "greedy", "src_fertility": -1}, ValueError, "src_fertility"),
        ({"solver": "greedy", "tgt_fertility": 70_000}, ValueError, "fertility cap"),
        ({"solver": "greedy", "src_fertility": 1.5}, TypeError, "src_fertility"),
        ({"solver": "greedy", "candidates": 3}, TypeError, "candidates"),
        ({"solver": "greedy", "budget": "1"}, TypeError, "budget"),
    ):
        with pytest.raises(exc, match=msg):
            maxtheta.alignments(**kw)
    with pytest.raises(ValueError, match="need solver='greedy'"):
        coalign.train(src[:5], tgt[:5], penalty=0.1, solver="max-theta")
    with pytest.raises(TypeError, match="tgt_fertility"):
        coalign.train(src[:5], tgt[:5], solver="greedy", tgt_fertility="1")


def test_submodular_greedy(corpus):
    # alpha, lam, lazy, weights, word_caps .
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="greedy", theta=0.0, alpha=0.5, lam=0.5)
    assert m.scheme == "2d-linking metric=mi theta=0 solver=greedy alpha=0.5 lam=0.5"
    sub = m.alignments().to_list()
    assert m.alignments(lazy=False).to_list() == sub
    assert m.alignments(alpha=1.0).to_list() == m.alignments(alpha=1.0, lam=0.2).to_list()
    modular = coalign.train(src, tgt, solver="greedy", theta=0.0)
    assert m.alignments(alpha=1.0).to_list() == modular.alignments().to_list()
    assert sub != modular.alignments().to_list()
    capped = m.alignments(word_caps="at-least").to_list()
    assert _caps_hold(capped, 10**6, 5)
    assert m.alignments(word_caps="at-least:0").to_list() == sub
    row = m.alignments(weights="row").to_list()
    assert row == m.alignments(weights="row", normalize=False).to_list()
    for kw, exc, msg in (
        ({"alpha": 0.5}, ValueError, "need solver='greedy'"),
        ({"solver": "greedy", "alpha": 0.0}, ValueError, "alpha"),
        ({"solver": "greedy", "lam": 1.5}, ValueError, "lambda"),
        ({"solver": "greedy", "weights": "d"}, ValueError, "weights"),
        ({"solver": "greedy", "word_caps": "most"}, ValueError, "word-cap"),
        ({"solver": "greedy", "lazy": 1}, TypeError, "lazy"),
        ({"solver": "greedy", "alpha": "0.5"}, TypeError, "alpha"),
        ({"solver": "greedy", "word_caps": 0.8}, TypeError, "word_caps"),
    ):
        with pytest.raises(exc, match=msg):
            modular.alignments(**kw) if "solver" in kw else coalign.train(src[:5], tgt[:5], **kw)


def test_overrides_equal_training_with_those_settings(corpus):
    src, tgt, _ = corpus
    base = coalign.train(src, tgt, solver="max-theta")
    for kw in (
        {"theta": 0.4},
        {"metric": "dice"},
        {"normalize": False, "theta": 0.01},
        {"solver": "threshold-all", "theta": 0.3},
        {"solver": "greedy"},
        {"solver": "greedy", "src_fertility": 1, "candidates": "union:2", "theta": 0.05},
        {"solver": "greedy", "tgt_fertility": 0, "budget": 1.0, "penalty": 0.1},
        {"solver": "greedy", "alpha": 0.5, "lam": 0.25, "weights": "row", "theta": 0.0},
        {"solver": "greedy", "alpha": 0.75, "word_caps": "printed:0.9", "theta": 0.01},
    ):
        trained = coalign.train(src, tgt, **kw)
        assert base.alignments(**kw).to_list() == trained.alignments().to_list(), kw
        assert base.align_many(src, tgt, **kw).to_list() == trained.alignments().to_list(), kw
    # Switching back and forth between metrics stays correct.
    a = base.alignments().to_list()
    base.alignments(metric="dice")
    assert base.alignments().to_list() == a


def test_raw_selection_differs_from_normalised(corpus):
    src, tgt, _ = corpus
    raw = coalign.train(src, tgt, normalize=False, theta=0.9)
    assert "raw" in raw.scheme
    norm = coalign.train(src, tgt, theta=0.9)
    # Raw MI is in bits and never reaches 0.9 here; normalised scores reach 1.
    assert sum(map(len, raw.alignments(symmetrize="union"))) == 0
    assert sum(map(len, norm.alignments(symmetrize="union"))) > 0


def test_training_alignments_are_cached_but_correct(model):
    first = model.alignments(theta=0.3).to_list()
    other = model.alignments(theta=0.6).to_list()
    assert first != other
    assert model.alignments(theta=0.3).to_list() == first


def test_concurrent_calls_with_different_metrics(corpus):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="max-theta")
    expected = {k: m.align_many(src, tgt, metric=k).to_list() for k in ("mi", "dice")}
    errors = []

    def work(metric):
        try:
            for _ in range(5):
                assert m.align_many(src, tgt, metric=metric).to_list() == expected[metric]
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ths = [threading.Thread(target=work, args=(k,)) for k in ("mi", "dice", "mi", "dice")]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert not errors


def test_non_ascii_words_round_trip(tmp_path):
    src = [["þróun"], ["hugbúnaðar"], ["þróun", "hugbúnaðar"], ["ég", "sá"], ["sá"]] * 20
    tgt = [["development"], ["software"], ["development", "software"], ["I", "saw"], ["saw"]] * 20
    m = coalign.train(src, tgt, threads=1, solver="max-theta")
    assert m.src_vocab_size == 4
    assert m.align(["þróun", "hugbúnaðar"], ["development", "software"]) == [(0, 0), (1, 1)]
    path = tmp_path / "m.coalign"
    m.save(path)
    loaded = coalign.Model.load(path)
    assert loaded.align("hugbúnaðar þróun", "software development") == [(0, 0), (1, 1)]


# -- unit level ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def unit_model(corpus):
    src, tgt, _ = corpus
    return coalign.train(src, tgt, threads=2, granularity="bpe:30")


def test_unit_model_properties(unit_model, model, tmp_path):
    assert unit_model.granularities == ("word", "bpe:30")
    assert unit_model.default_granularity == "bpe:30"
    assert unit_model.default_projection == "any-link"
    assert unit_model.scheme == (
        "2d-linking metric=mi theta=0.2 granularity=bpe:30 projection=any-link"
    )
    assert unit_model.directions == ("fwd", "inv")
    assert model.granularities == ("word",) and model.default_granularity == "word"
    unit_model.save(tmp_path / "u.model")
    loaded = coalign.Model.load(tmp_path / "u.model")
    assert loaded.granularities == unit_model.granularities
    assert loaded.default_granularity == unit_model.default_granularity
    assert loaded.align_many(["a b"], ["c d"], theta=0.2).to_list() == (
        unit_model.align_many(["a b"], ["c d"]).to_list()
    )


def test_unit_level_is_the_default_and_word_level_stays_available(unit_model, model):
    word = model.alignments().to_list()
    assert unit_model.alignments(granularity="word").to_list() == word
    default = unit_model.alignments().to_list()
    assert default == unit_model.alignments(granularity="bpe:30").to_list()
    assert default == unit_model.alignments(projection="any-link").to_list()
    assert default != word


def test_unit_alignments_are_in_range_and_good(unit_model, corpus):
    src, tgt, _ = corpus
    for kw in ({}, {"projection": "re-solve"}, {"hybrid": "const:0.5"}, {"max_units": 5}):
        al = unit_model.alignments(direction="fwd", **kw)
        good = total = 0
        for links, s, t in zip(al, src, tgt):
            assert links == sorted(links)
            assert all(0 <= i < len(s) and 0 <= j < len(t) for i, j in links)
            good += sum(s[i][1:] == t[j][1:] for i, j in links)
            total += len(links)
        assert total > 0 and good / total > 0.8, kw


def test_projection_hybrid_prefix_equals_hybrid(unit_model):
    a = unit_model.alignments(projection="hybrid:freq:10:rank")
    assert a.to_list() == unit_model.alignments(hybrid="freq:10:rank").to_list()


def test_unit_symmetrize_gives_a_joint_alignment(unit_model):
    al = unit_model.alignments(unit_symmetrize="union")
    joint = unit_model.alignments(unit_symmetrize="union", direction="joint")
    assert al.to_list() == joint.to_list()
    with pytest.raises(ValueError, match="one joint alignment"):
        unit_model.alignments(unit_symmetrize="union", direction="fwd")
    with pytest.raises(ValueError, match="one joint alignment"):
        unit_model.alignments(unit_symmetrize="union", symmetrize="union")


def test_unit_option_errors(unit_model, model):
    cases = [
        (model, {"projection": "any-link"}, ValueError, "need a unit granularity"),
        (model, {"max_units": 10}, ValueError, "need a unit granularity"),
        (unit_model, {"granularity": "word", "hybrid": "const:0.5"}, ValueError, "need a unit"),
        (model, {"granularity": "bpe:30"}, ValueError, "no granularity"),
        (unit_model, {"granularity": "bpe:31"}, ValueError, r"it has: word, bpe:30"),
        (unit_model, {"granularity": "nope"}, ValueError, "granularity"),
        (unit_model, {"projection": "bogus"}, ValueError, "unknown projection"),
        (unit_model, {"hybrid": "half:1"}, ValueError, "hybrid"),
        (unit_model, {"projection": "max-support", "hybrid": "const:1"}, ValueError, "not both"),
        (unit_model, {"hybrid": "const:1", "unit_symmetrize": "union"}, ValueError, "does not"),
        (unit_model, {"projection": "re-solve", "unit_symmetrize": "union"}, ValueError, "re-"),
        (unit_model, {"unit_symmetrize": "union", "solver": "threshold-all"}, ValueError, "two-"),
        (unit_model, {"unit_symmetrize": "sideways"}, ValueError, "sideways"),
        (unit_model, {"max_units": 0}, ValueError, "max_units"),
        (unit_model, {"max_units": 70_000}, ValueError, "max_units"),
        (unit_model, {"max_units": -1}, ValueError, "non-negative"),
        (unit_model, {"affix_cap": 0}, ValueError, "affix_cap"),
        (unit_model, {"projection": 3}, TypeError, "projection must be a str"),
        (unit_model, {"max_units": 2.5}, TypeError, "max_units must be an int"),
        (unit_model, {"min_piece_chars": True}, TypeError, "min_piece_chars"),
        (unit_model, {"affix_cap": "x"}, TypeError, "affix_cap"),
    ]
    for m, kw, exc, msg in cases:
        with pytest.raises(exc, match=msg):
            m.alignments(**kw)
        with pytest.raises(exc, match=msg):
            m.align(["s1"], ["t1"], **kw)
        with pytest.raises(exc, match=msg):
            m.align_many([["s1"]], [["t1"]], **kw)


def test_unit_caps_outside_the_supported_range_are_refused(unit_model, corpus):
    """Review B4: every max_units is checked against 1..=65535, hybrid evidence included
    (it used to accept 0 and 70,000); both boundaries are accepted, and a cap no pair reaches
    gives the default output."""
    src, tgt, _ = corpus
    words = unit_model.align_many(src, tgt, granularity="word").to_list()
    for mode in ({}, {"projection": "max-support"}, {"hybrid": "const:0.5"}):
        for cap in (0, 65_536, 70_000):
            msg = f"max_units must be between 1 and 65535, got {cap}"
            with pytest.raises(ValueError, match=msg):
                unit_model.alignments(max_units=cap, **mode)
            with pytest.raises(ValueError, match=msg):
                unit_model.align(src[0], tgt[0], max_units=cap, **mode)
            with pytest.raises(ValueError, match=msg):
                unit_model.align_many(src[:3], tgt[:3], max_units=cap, **mode)
        default = unit_model.align_many(src, tgt, **mode).to_list()
        assert unit_model.align_many(src, tgt, max_units=65_535, **mode).to_list() == default
        assert unit_model.align(src[0], tgt[0], max_units=65_535, **mode) == (
            unit_model.align(src[0], tgt[0], **mode)
        )
        assert unit_model.alignments(max_units=65_535, **mode).to_list() == (
            unit_model.alignments(**mode).to_list()
        )
        # The lower boundary: every pair falls back to word-level alignment.
        assert unit_model.align_many(src, tgt, max_units=1, **mode).to_list() == words


def test_unit_train_errors(corpus):
    src, tgt, _ = corpus
    for kw, exc, msg in [
        ({"count_mode": "frequency"}, ValueError, "needs a unit granularity"),
        ({"granularity": "bpe"}, ValueError, "bpe"),
        ({"granularity": "bpe:30", "count_mode": "often"}, ValueError, "often"),
        ({"granularity": "bpe:30", "boundary": "fuzzy"}, ValueError, "fuzzy"),
        ({"granularity": 30}, TypeError, "granularity must be a str"),
        ({"granularity": "bpe:30", "bpe_min_freq": -1}, ValueError, "bpe_min_freq"),
    ]:
        with pytest.raises(exc, match=msg):
            coalign.train(src[:50], tgt[:50], **kw)
    # Frequency counts are defined for dice only; another metric fails when aligning.
    m = coalign.train(src, tgt, granularity="identity", count_mode="frequency")
    with pytest.raises(ValueError, match="dice|frequency"):
        m.alignments()
    assert len(m.alignments(metric="dice")) == len(src)


def test_unit_progress_phases(corpus):
    src, tgt, _ = corpus
    events = []
    coalign.train(src, tgt, granularity="bpe:30", callback=events.append)
    assert [e.phase for e in events] == ["read", "count", "units"]


def test_unit_results_do_not_depend_on_threads(corpus):
    src, tgt, _ = corpus
    kws = [{}, {"projection": "re-solve"}, {"hybrid": "freq:10"}, {"max_units": 6}]
    ref = None
    for threads in (1, 3, 8):
        m = coalign.train(src, tgt, threads=threads, granularity="bpe:30")
        got = [m.alignments(**kw).to_list() for kw in kws]
        got += [m.align_many(src, tgt, threads=threads, **kw).to_list() for kw in kws]
        assert ref is None or got == ref
        ref = got


def test_unit_cache_follows_the_options(unit_model):
    a = unit_model.alignments(direction="fwd").to_list()
    b = unit_model.alignments(direction="fwd", projection="max-support").to_list()
    c = unit_model.alignments(direction="fwd", min_piece_chars=3).to_list()
    assert a != b and a != c
    assert unit_model.alignments(direction="fwd").to_list() == a
    assert unit_model.alignments(direction="fwd", projection="max-support").to_list() == b


def test_unit_unknown_words_are_segmented(unit_model):
    # "s1x" is not a training word; its pieces ("s1", ...) are known units, so it can link.
    assert unit_model.align(["s1x"], ["t1"]) != []
    assert unit_model.align(["s1x"], ["t1"], granularity="word") == []


def test_unit_align_many_equals_training_alignments(unit_model, corpus):
    src, tgt, _ = corpus
    for kw in ({}, {"hybrid": "const:0.5"}, {"projection": "re-solve:max"}):
        many = unit_model.align_many(src, tgt, **kw)
        assert many.to_list() == unit_model.alignments(**kw).to_list()


def test_concurrent_unit_calls(unit_model, corpus):
    src, tgt, _ = corpus
    kws = [{"metric": "dice"}, {"metric": "mi"}, {"hybrid": "const:0.5", "metric": "ppmi"}, {}]
    expected = [unit_model.align_many(src, tgt, **kw).to_list() for kw in kws]
    results = [None] * len(kws)

    def run(k):
        for _ in range(3):
            results[k] = unit_model.align_many(src, tgt, **kws[k]).to_list()

    threads = [threading.Thread(target=run, args=(k,)) for k in range(len(kws))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == expected


# -- : Moore, feedback, positional selection, ties, fitness, spans -------------------


@pytest.fixture(scope="module")
def noisy():
    """A corpus with noise, where feedback and the cut-off have something to decide."""
    src, tgt = noisy_corpus(800, 60, 12, 3)
    return src, tgt, None


def test_moore_and_ties_in_the_scheme_and_directions(noisy):
    src, tgt, _ = noisy
    assert "moore" in coalign.SOLVERS
    m = coalign.train(src, tgt, solver="moore", token_select="c:0.5", max_states=100)
    assert (
        m.scheme == "2d-linking metric=mi theta=0.2 solver=moore token_select=c:0.5 max_states=100"
    )
    assert m.directions == ("joint",)
    links = m.alignments().to_list()
    assert links == m.alignments(direction="joint").to_list()
    with pytest.raises(ValueError, match="joint"):
        m.alignments(symmetrize="union")
    # Max-theta's tie rule: the default is not in the scheme, "first" is.
    first = coalign.train(src, tgt, ties="first")
    assert first.scheme == "2d-linking metric=mi theta=0.2 ties=first"
    assert coalign.train(src, tgt, ties="positional").scheme == ("2d-linking metric=mi theta=0.2")
    assert first.alignments(ties="positional").to_list() == (
        coalign.train(src, tgt, solver="max-theta").alignments().to_list()
    )
    assert coalign.train(src, tgt, solver="max-theta").alignments(ties="first").to_list() == (
        first.alignments().to_list()
    )
    # cut-off and positional relabelling are in the scheme too
    c = coalign.train(src, tgt, solver="moore", llr_cutoff=1.0, positional=True)
    assert c.scheme.endswith("llr_cutoff=1 positional")


def test_feedback_configuration(noisy):
    src, tgt, _ = noisy
    m = coalign.train(
        src,
        tgt,
        solver="greedy",
        feedback="lpd:0.5",
        fb_solver="moore",
        fb_theta=0.01,
        token_select="b",
    )
    # The round's result is its second pass's: joint here.
    assert m.directions == ("joint",)
    assert m.scheme == (
        "2d-linking metric=mi theta=0.2 solver=greedy token_select=b feedback=lpd:0.5 "
        "fb_solver=moore fb_theta=0.01"
    )
    plain = coalign.train(src, tgt, solver="max-theta")
    fb = plain.alignments(feedback="lp")
    assert fb.to_list() != plain.alignments().to_list()
    # Max-theta then Max-theta keeps two directions.
    assert coalign.train(src, tgt, feedback="lp").directions == ("fwd", "inv")
    # Switching the round off restores the first pass.
    assert m.alignments(feedback="none", solver="max-theta").to_list() == (
        plain.alignments().to_list()
    )
    # The first pass over the training corpus is cached with the whole configuration: asking
    # for different rounds in turn gives each its own result.
    a = plain.alignments(feedback="lp").to_list()
    b = plain.alignments(feedback="lpd").to_list()
    assert a != b and a == plain.alignments(feedback="lp").to_list()
    assert plain.alignments(feedback="lp", fb_theta=0.3).to_list() != a


def test_step8_option_errors(corpus):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="max-theta")
    for kw, exc, msg in (
        ({"solver": "moore", "token_select": "oracle"}, ValueError, "a, b or c:HI"),
        ({"token_select": "b"}, ValueError, "needs solver='moore'"),
        ({"solver": "moore", "token_select": "d"}, ValueError, "token"),
        ({"solver": "moore", "max_states": 0}, ValueError, "max_states"),
        ({"llr_cutoff": -1.0}, ValueError, "llr_cutoff"),
        ({"ties": "last"}, ValueError, "tie rule"),
        ({"feedback": "mp"}, ValueError, "feedback"),
        ({"fb_theta": 0.1}, ValueError, "need feedback"),
        ({"fb_solver": "moore"}, ValueError, "need feedback"),
        ({"feedback": "lp", "fb_theta": -1.0}, ValueError, "theta"),
        ({"feedback": "lp", "fb_from": "inverse"}, ValueError, "symmetrisation"),
        ({"feedback": "lp", "fb_from": "joint"}, ValueError, "two directions"),
        ({"feedback": "lp", "fb_solver": "simplex"}, ValueError, "unknown solver"),
        ({"solver": 3}, TypeError, "solver"),
        ({"max_states": 1.5}, TypeError, "max_states"),
        ({"positional": 1}, TypeError, "positional"),
        ({"llr_cutoff": "1"}, TypeError, "llr_cutoff"),
        ({"fb_normalize": "yes"}, TypeError, "fb_normalize"),
        ({"feedback": 1}, TypeError, "feedback"),
        ({"src_fertility": 1, "feedback": "lp"}, ValueError, "need solver='greedy'"),
    ):
        with pytest.raises(exc, match=msg):
            m.alignments(**kw)
    # The fitness, stem and span keywords belong to align() and align_many().
    with pytest.raises(TypeError):
        m.alignments(fitness="backoff:0.1")
    with pytest.raises(TypeError):
        coalign.train(src[:20], tgt[:20], stem="first:3", solver="max-theta")
    with pytest.raises(TypeError, match="classes"):
        m.align_many(src, tgt, classes="a.cls")
    with pytest.raises(ValueError, match="two paths"):
        m.align_many(src, tgt, classes=["a.cls"])
    # Option combinations are checked with the keyword names, not the CLI flags.
    for kw, msg in (
        ({"feedback": "lp", "stem": "first:3"}, "stem and the loglinear stem feature go together"),
        ({"loglinear": "lpd:1"}, "loglinear combines the features of a feedback pass"),
        ({"fitness": "reldist:0.5"}, "need first-pass links \\(feedback\\)"),
        ({"fitness": "cls:0.5", "feedback": "lp"}, "needs classes"),
        ({"fitness": "agree:0.5"}, "agree:W and vote_links go together"),
        ({"feedback": "lp", "feedback_links": "x.pharaoh"}, "feedback_links and feedback_corpus"),
        ({"feedback_links": "x", "feedback_corpus": ["a", "b"]}, "feedback_links needs feedback"),
        ({"signal_links": "x"}, "need feedback_links"),
        ({"stem_k": 5.0}, "need stem"),
        ({"span_theta": 0.1}, "need spans"),
        ({"spans": "sp", "feedback": "lp"}, "spans needs span_links and feedback_links"),
        ({"fitness": "nope:1"}, "nope"),
        ({"loglinear": "lpd"}, "loglinear|lpd"),
    ):
        with pytest.raises(ValueError, match=msg):
            m.align_many(src[:5], tgt[:5], **kw)
    for bad in ("--", "--feedback"):
        assert bad not in _errors_of(m, src, tgt)


def _errors_of(m, src, tgt) -> str:
    out = []
    for kw in ({"feedback": "lp", "stem": "first:3"}, {"loglinear": "lpd:1"}):
        try:
            m.align_many(src[:5], tgt[:5], **kw)
        except ValueError as e:
            out.append(str(e))
    return " ".join(out)


def test_cutoff_and_fitness_do_not_change_the_model(noisy):
    src, tgt, _ = noisy
    m = coalign.train(src, tgt, metric="llr-pos", normalize=False, solver="moore", theta=0.0)
    before = m.align_many(src, tgt).to_list()
    cuts = {c: m.align_many(src, tgt, llr_cutoff=c).to_list() for c in (5.0, 20.0, 60.0)}
    assert any(v != before for v in cuts.values())
    c = next(c for c, v in cuts.items() if v != before)
    cut = cuts[c]
    # Both through the training path and the new-text path, and with a feedback round.
    assert m.align_many(src, tgt).to_list() == before
    assert m.alignments().to_list() == before
    assert m.alignments(llr_cutoff=c).to_list() == cut
    assert m.alignments().to_list() == before
    m.align_many(src, tgt, llr_cutoff=c, feedback="lpd", loglinear="lpd:1,assoc:0.5")
    assert m.alignments().to_list() == before
    assert m.align_many(src, tgt).to_list() == before


def test_feedback_on_new_text_counts_that_text(noisy):
    """With feedback, align_many's first pass is over the text being aligned (documented)."""
    src, tgt, _ = noisy
    m = coalign.train(src, tgt, solver="moore")
    whole = m.align_many(src, tgt, feedback="lpd").to_list()
    half = m.align_many(src[:200], tgt[:200], feedback="lpd").to_list()
    # Links counted over all the lines are not those counted over the first 200.
    assert whole[:200] != half
    # The same lines as the training corpus give the training round.
    assert m.alignments(feedback="lpd").to_list() == whole


def test_loaded_model_and_step8(corpus, tmp_path):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="moore", positional=True)
    p = tmp_path / "m.coalign"
    m.save(p)
    loaded = coalign.Model.load(p)
    # The file stores counts only: the solver family is not stored. Without keywords a loaded
    # model aligns with the default pipeline.
    assert loaded.scheme == coalign.train(src, tgt).scheme
    assert loaded.directions == ("joint",)
    assert loaded.align_many(src, tgt, solver="moore", positional=True).to_list() == (
        m.alignments().to_list()
    )
    one = loaded.align(src[0], tgt[0], solver="moore", feedback="lp")
    assert isinstance(one, list)
    assert loaded.align_many(src[:1], tgt[:1], solver="moore", feedback="lp")[0] == one


def test_positional_is_a_permutation_within_types(corpus):
    src, tgt, _ = corpus
    m = coalign.train(src, tgt, solver="greedy", theta=0.0)
    plain = m.alignments().to_list()
    rel = m.alignments(positional=True).to_list()
    assert len(plain) == len(rel)
    for a, b, s, t in zip(plain, rel, src, tgt):
        assert len(a) == len(b)
        # Relabelling only permutes tokens of the same word type on each side.
        assert sorted(s[i] for i, _ in a) == sorted(s[i] for i, _ in b)
        assert sorted(t[j] for _, j in a) == sorted(t[j] for _, j in b)


def test_default_pipeline(default_model, model, corpus, tmp_path):
    """Without link-selection keywords, train() runs the default pipeline."""
    src, tgt, _ = corpus
    m = default_model
    d = coalign.default_pipeline()
    assert d["solver"] == "moore" and "diag_prior" in d and "first_token_select" in d
    assert m.directions == ("joint",)
    for part in (
        "solver=moore",
        f"token_select={d['token_select']}",
        f"first_token_select={d['first_token_select']}",
        f"feedback={d['feedback']}",
        f"diag_prior={d['diag_prior']:g}",
    ):
        assert part in m.scheme, (part, m.scheme)
    al = m.alignments().to_list()
    assert al == m.alignments(direction="joint").to_list()
    assert al == coalign.train(src, tgt, threads=1, **d).alignments().to_list()
    assert al != model.alignments().to_list()
    good = total = 0
    for links, s, t in zip(al, src, tgt):
        good += sum(s[i][1:] == t[j][1:] for i, j in links)
        total += len(links)
    assert total > 0 and good / total > 0.8
    # Saved and loaded: the same pipeline over the same text (first pass over that text)
    m.save(tmp_path / "d.model")
    loaded = coalign.Model.load(tmp_path / "d.model")
    assert loaded.scheme == m.scheme
    assert loaded.align_many(src, tgt).to_list() == al
    # a keyword turns it off
    assert coalign.train(src, tgt, theta=0.2).directions == ("fwd", "inv")
    with pytest.raises(ValueError, match="first_token_select"):
        coalign.train(src, tgt, solver="moore", first_token_select="c:0.3")
    with pytest.raises(ValueError, match="diag_prior"):
        coalign.train(src, tgt, diag_prior=-1.0)


# --- pre-release review regressions ---


@pytest.mark.parametrize(
    "granularity", ["bpe:2/bpe:3", "bpe:2/chargram:2-3", "identity/bpe:4", "bpe:30"]
)
def test_asymmetric_subword_models_reload_and_align_alike(granularity, tmp_path):
    """B1: segmenter parameters are stored per side."""
    src = [["a", "b"], ["c"]]
    tgt = [["x", "y"], ["z"]]
    m = coalign.train(src, tgt, granularity=granularity)
    path = tmp_path / "m.coalign"
    m.save(path)
    loaded = coalign.Model.load(path)
    if "chargram" not in granularity:  # n-grams overlap: they serve hybrid evidence only
        assert loaded.align_many(src, tgt, granularity=granularity).to_list() == (
            m.align_many(src, tgt, granularity=granularity).to_list()
        )
    again = tmp_path / "again.coalign"
    loaded.save(again)
    assert path.read_bytes() == again.read_bytes()


def test_concurrent_saves_to_one_path_all_succeed(corpus, tmp_path):
    """B3: each writer has its own temporary file (the GIL is released while saving)."""
    import threading

    src, tgt, _ = corpus
    m = coalign.train(src, tgt, threads=2)
    path = tmp_path / "m.coalign"
    barrier = threading.Barrier(4)
    errors = []

    def save():
        barrier.wait()
        try:
            m.save(path)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=save) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    assert [p.name for p in tmp_path.iterdir()] == ["m.coalign"]
    loaded = coalign.Model.load(path)
    assert loaded.align_many(src, tgt).to_list() == m.align_many(src, tgt).to_list()


TINY_HYBRID = dict(
    granularity="identity",
    hybrid="const:1",
    metric="dice",
    solver="max-theta",
    theta=0.01,
    ties="first",
    diag_prior=50.0,
)


@pytest.mark.parametrize("feedback", [None, "lpd"])
def test_hybrid_align_equals_training_alignments_with_a_diagonal_prior(feedback, tmp_path):
    """B2: align() and align_many() build the hybrid first pass as training does, the
    diagonal prior included (the first pass alone and before a feedback round)."""
    src, tgt = ["a b", "c"], ["x y", "z"]
    m = coalign.train(src, tgt, granularity="identity", metric="dice")
    kw = dict(TINY_HYBRID, feedback=feedback)
    path = tmp_path / "m.coalign"
    m.save(path)
    loaded = coalign.Model.load(path)
    for out in ("fwd", "inv"):
        trained = m.alignments(direction=out, **kw).to_list()
        assert trained[0] == [(0, 0), (1, 1)]  # align used to give [(0, 0), (0, 1)]
        for model in (m, loaded):
            for threads in (1, 4):
                many = model.align_many(src, tgt, direction=out, threads=threads, **kw)
                assert many.to_list() == trained
            assert model.align(src[0], tgt[0], direction=out, **kw) == trained[0]


@pytest.mark.parametrize("hybrid", ["const:1", "freq:5"])
@pytest.mark.parametrize("feedback", [None, "lpd"])
def test_hybrid_align_with_a_prior_equals_training_on_subwords(hybrid, feedback, tmp_path):
    """B2 on a corpus where the prior matters: BPE units, Moore C, threads 1 and 4."""
    src, tgt = noisy_corpus(600, 60, 14, 5)
    m = coalign.train(src, tgt, granularity="bpe:40", threads=2)
    path = tmp_path / "m.coalign"
    m.save(path)
    loaded = coalign.Model.load(path)
    base = dict(granularity="bpe:40", hybrid=hybrid, solver="moore", token_select="c:0.3")
    base["feedback"] = feedback
    kw = dict(base, diag_prior=3.0)
    trained = m.alignments(**kw).to_list()
    assert trained != m.alignments(**base).to_list(), "the prior changed nothing"
    for model in (m, loaded):
        for threads in (1, 4):
            assert model.align_many(src, tgt, threads=threads, **kw).to_list() == trained


@pytest.mark.parametrize("threads", [1, 4])
def test_positional_max_theta_ties_are_exact(threads):
    """B6: one `a` against twelve `x` (Dice, Max-theta): columns 5 and 6 are equidistant from
    the midpoint, so the lower index wins in both directions; ties="first" takes index 0."""
    m = coalign.train(["a", "b"], ["x", "y"], granularity="word", metric="dice", solver="max-theta")
    kw = dict(metric="dice", solver="max-theta", threads=threads)
    assert m.align_many(["a"], [" ".join(["x"] * 12)], direction="inv", **kw).to_list() == [
        [(0, 5)]
    ]
    assert m.align_many([" ".join(["a"] * 12)], ["x"], direction="fwd", **kw).to_list() == [
        [(5, 0)]
    ]
    first = dict(kw, ties="first")
    assert m.align_many(["a"], [" ".join(["x"] * 12)], direction="inv", **first).to_list() == [
        [(0, 0)]
    ]
    assert m.align(
        "a", " ".join(["x"] * 12), direction="inv", metric="dice", solver="max-theta"
    ) == [(0, 5)]


_M2_SCRIPT = """
import resource, sys
import coalign
src = ["a b", "a", "b"]
tgt = ["x y", "x", "y"]
m = coalign.train(src, tgt, threads=1)
out = m.align_many(src, tgt, threads=1, solver="moore", metric="dice", feedback="lpd",
                   fitness="cls:2", classes=[sys.argv[1], sys.argv[2]])
print(repr(list(out)))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is in KiB on Linux")
def test_sparse_class_labels_do_not_inflate_the_class_tables(tmp_path):
    """Pre-release review : the value of a class label does not size the class tables."""
    results = []
    for label in (0, 1000):
        s, t = tmp_path / f"s{label}.cls", tmp_path / f"t{label}.cls"
        s.write_text(f"a\t{label}\n")
        t.write_text(f"x\t{label}\n")
        r = subprocess.run(
            [sys.executable, "-I", "-c", _M2_SCRIPT, str(s), str(t)],
            capture_output=True,
            text=True,
            check=True,
        )
        out, rss = r.stdout.strip().rsplit("\n", 1)
        results.append((out, int(rss)))
    assert results[0][0] == results[1][0]
    # measured on the unfixed code: about 30 MiB more with label 1000
    assert results[1][1] < results[0][1] + 8 * 1024, results


_M5_SCRIPT = """
import random, sys
import coalign as t

rng = random.Random(5)
letters = "abcdefghijklmnopqrstuvwxyz"
def vocab(n):
    return ["".join(rng.choice(letters) for _ in range(rng.randint(5, 9))) for _ in range(n)]
sv, tv = vocab(12000), vocab(12000)
src = [" ".join(rng.choice(sv) for _ in range(20)) for _ in range(30000)]
tgt = [" ".join(rng.choice(tv) for _ in range(20)) for _ in range(30000)]
m = t.train(src, tgt, threads=4, granularity="bpe:3000", solver="max-theta")

def status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1])

open("/proc/self/clear_refs", "w").write("5")  # reset VmHWM to the current RSS
before = status("VmRSS")
a = m.align_many(src[:200], tgt[:200], threads=4, metric="mi", llr_cutoff=1.0)
print(a.to_list()[0])
print(status("VmHWM") - before)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc/self/clear_refs")
def test_subword_scoring_shares_the_unit_counts():
    """Pre-release review : the unit lexicon and its cut-off copy share the granularity's
    counts; only the scores are copied (4 bytes against 12 per stored pair and copy)."""
    r = subprocess.run(
        [sys.executable, "-I", "-c", _M5_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )
    out, hwm_kib = r.stdout.strip().rsplit("\n", 1)
    assert out
    # measured: 165 MiB on the unfixed code, 54 MiB shared
    assert int(hwm_kib) < 100 * 1024, hwm_kib
