"""Viewer cache limited by entry count and total array memory."""

import numpy as np

from qmri_neuropipe.lib import viewer_cache
from qmri_neuropipe.lib.viewer_cache import budget_cache

MB = 1024 * 1024


def _array(megabytes):
    return np.zeros(int(megabytes * MB), dtype=np.uint8)


def test_behaves_like_lru_cache_within_budget(monkeypatch):
    monkeypatch.setenv("QNEURO_VIEWER_CACHE_MB", "100")
    calls = []

    @budget_cache(maxsize=2)
    def load(name):
        calls.append(name)
        return _array(1)

    first = load("a")
    assert load("a") is first
    load("b"), load("c")            # "a" falls out by count
    load("a")
    assert calls == ["a", "b", "c", "a"]
    assert load.cache_info()["entries"] == 2
    load.cache_clear()


def test_large_entries_evicted_by_memory_across_caches(monkeypatch):
    monkeypatch.setenv("QNEURO_VIEWER_CACHE_MB", "10")
    calls = []

    @budget_cache(maxsize=8)
    def frames(name):
        calls.append(name)
        return _array(4), np.eye(4)

    @budget_cache(maxsize=4)
    def overlays(name):
        calls.append(name)
        return _array(4)

    frames("a"), frames("b")        # 8 MB
    overlays("c")                   # 12 MB > 10 MB: "a" (oldest) goes
    assert frames.cache_info()["entries"] == 1 and overlays.cache_info()["entries"] == 1
    frames("b")                     # still cached
    frames("a")                     # reloaded; now "c" is oldest... evicted
    assert calls == ["a", "b", "c", "a"]
    assert viewer_cache._BUDGET.total <= 10 * MB + 64 * 2
    frames.cache_clear(), overlays.cache_clear()
    assert viewer_cache._BUDGET.total == 0


def test_single_entry_larger_than_budget_is_kept(monkeypatch):
    monkeypatch.setenv("QNEURO_VIEWER_CACHE_MB", "1")

    @budget_cache(maxsize=4)
    def load(name):
        return _array(3)

    big = load("big")
    assert load("big") is big
    load("other")
    assert load.cache_info()["entries"] == 1
    load.cache_clear()
