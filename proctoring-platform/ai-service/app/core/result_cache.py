"""Small in-memory cache of model results, keyed by the exact audio they were computed from.

Every clip reaches the service twice - the upload (Redis worker, full analysis) and the browser's POST /voice/verify -
and both run VAD and diarization on identical, identically normalised samples. Whichever comes second reuses the
first one's result instead of running the models again. Only results are kept (no audio), for a handful of recent
clips; a hit returns a deep copy, so callers can never change a cached result."""
from __future__ import annotations

import copy
import hashlib
import threading
from collections import OrderedDict
from typing import Callable, Hashable, TypeVar

import numpy as np

T = TypeVar("T")


def audio_key(samples: np.ndarray, *extra: Hashable) -> tuple:
    """Identity of the model input: a digest of the exact samples (and dtype/length), plus any extra parameters."""
    data = np.ascontiguousarray(samples)
    digest = hashlib.blake2b(data.tobytes(), digest_size=16).hexdigest()
    return (digest, str(data.dtype), data.shape, *extra)


class ResultCache:
    def __init__(self, size: int = 64):
        self.size = size
        self._items: OrderedDict[tuple, object] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: tuple):
        with self._lock:
            if key not in self._items:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(self._items[key])

    def put(self, key: tuple, value) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = copy.deepcopy(value)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def get_or_compute(self, key: tuple, compute: Callable[[], T]) -> T:
        """Not atomic by itself: callers that must not compute the same key twice at once hold their model's lock
        around this call (the models run one clip at a time anyway)."""
        cached = self.get(key)
        if cached is not None:
            return cached
        value = compute()
        self.put(key, value)
        return value
