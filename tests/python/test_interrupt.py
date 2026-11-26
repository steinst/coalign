"""Ctrl-C handling: calls stop promptly, cleanly, and the library stays usable."""

from __future__ import annotations

import os
import signal
import threading
import time

import pytest
import coalign
from conftest import make_corpus

pytestmark = pytest.mark.skipif(
    threading.current_thread() is not threading.main_thread(), reason="needs the main thread"
)


def _interrupt_after(delay: float) -> threading.Timer:
    t = threading.Timer(delay, lambda: os.kill(os.getpid(), signal.SIGINT))
    t.start()
    return t


def test_sigint_interrupts_align_many():
    src, tgt, _ = make_corpus(n=200, vocab=40, seed=9)
    m = coalign.train(src, tgt, threads=2)
    big_s, big_t, _ = make_corpus(n=300_000, vocab=40, max_len=40, min_len=30, seed=11)
    timer = _interrupt_after(0.3)
    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            m.align_many(big_s, big_t, threads=1)
    finally:
        timer.cancel()
    assert time.perf_counter() - t0 < 10.0
    # Not poisoned: a following call works and is not cancelled.
    assert len(m.align_many(src[:50], tgt[:50], threads=1)) == 50


def test_sigint_interrupts_train():
    src, tgt, _ = make_corpus(n=400_000, vocab=3000, max_len=40, min_len=30, seed=5)
    timer = _interrupt_after(0.25)
    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            coalign.train(src, tgt, threads=2)
    finally:
        timer.cancel()
    assert time.perf_counter() - t0 < 10.0
    m = coalign.train(src[:50], tgt[:50], threads=1)
    assert len(m.alignments()) == 50


def test_interrupt_is_not_lost_while_other_calls_come_and_go():
    # Short calls in another thread start and finish while the main thread's call is
    # interrupted. An interrupt stops every running call, so the helper may see it too.
    src, tgt, _ = make_corpus(n=200, vocab=40, seed=9)
    m = coalign.train(src, tgt, threads=2)
    big_s, big_t, _ = make_corpus(n=300_000, vocab=40, max_len=40, min_len=30, seed=11)
    small_s, small_t, _ = make_corpus(n=20, vocab=10, seed=3)
    done = threading.Event()

    def helper():
        while not done.is_set():
            try:
                coalign.train(small_s, small_t, threads=1)
            except KeyboardInterrupt:
                pass

    th = threading.Thread(target=helper)
    th.start()
    timer = _interrupt_after(0.4)
    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            m.align_many(big_s, big_t, threads=1)
    finally:
        timer.cancel()
        done.set()
        th.join()
    assert time.perf_counter() - t0 < 10.0
