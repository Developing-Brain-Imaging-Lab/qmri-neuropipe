"""Least-recently-used cache limited by entry count and by total array memory.

The viewer caches decoded volume frames and resampled overlays. A count
limit alone lets a few large images use many gigabytes, so this cache also
evicts the oldest entries once the arrays it holds exceed a byte budget.
The budget is shared by every cache in the process and can be set with
``QNEURO_VIEWER_CACHE_MB`` (default 2048).
"""

from __future__ import annotations

import functools
import os
from collections import OrderedDict
from threading import RLock

import numpy as np

DEFAULT_BUDGET_MB = 2048


def _budget_bytes() -> int:
    try:
        megabytes = float(os.environ.get("QNEURO_VIEWER_CACHE_MB", DEFAULT_BUDGET_MB))
    except ValueError:
        megabytes = DEFAULT_BUDGET_MB
    return max(int(megabytes * 1024 * 1024), 0)


def _nbytes(value) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (tuple, list)):
        return sum(_nbytes(item) for item in value)
    return 0


class _Budget:
    """Shared byte accounting across caches, oldest entry evicted first."""

    def __init__(self):
        self.lock = RLock()
        self.entries: OrderedDict = OrderedDict()  # (cache id, key) -> nbytes
        self.total = 0
        self.caches = {}

    def add(self, cache, key, size):
        self.entries[(id(cache), key)] = size
        self.total += size
        self.caches[id(cache)] = cache
        self.trim(keep=(id(cache), key))

    def touch(self, cache, key):
        self.entries.move_to_end((id(cache), key))

    def remove(self, cache, key):
        self.total -= self.entries.pop((id(cache), key), 0)

    def trim(self, keep=None):
        """Evict oldest entries until under budget; ``keep`` (the newest) always stays."""
        limit = _budget_bytes()
        for entry in list(self.entries):
            if self.total <= limit:
                break
            if entry != keep:
                cache_id, key = entry
                self.caches[cache_id]._evict(key)


_BUDGET = _Budget()


def budget_cache(maxsize: int):
    """Decorator like ``functools.lru_cache(maxsize)`` that also respects the byte budget."""

    def decorate(function):
        cache = _ByteCache(function, maxsize)

        @functools.wraps(function)
        def wrapper(*args):
            return cache(*args)

        wrapper.cache_clear = cache.clear
        wrapper.cache_info = cache.info
        return wrapper

    return decorate


class _ByteCache:
    def __init__(self, function, maxsize):
        self.function = function
        self.maxsize = maxsize
        self.data: OrderedDict = OrderedDict()
        self.hits = self.misses = 0

    def __call__(self, *args):
        key = args
        with _BUDGET.lock:
            if key in self.data:
                self.hits += 1
                self.data.move_to_end(key)
                _BUDGET.touch(self, key)
                return self.data[key]
        value = self.function(*args)
        with _BUDGET.lock:
            self.misses += 1
            if key not in self.data:
                self.data[key] = value
                _BUDGET.add(self, key, _nbytes(value))
                while len(self.data) > self.maxsize:
                    self._evict(next(iter(self.data)))
        return value

    def _evict(self, key):
        self.data.pop(key, None)
        _BUDGET.remove(self, key)

    def clear(self):
        with _BUDGET.lock:
            for key in list(self.data):
                self._evict(key)
            self.hits = self.misses = 0

    def info(self):
        with _BUDGET.lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self.data),
                    "bytes": sum(_BUDGET.entries.get((id(self), key), 0) for key in self.data),
                    "budget_bytes": _budget_bytes()}
