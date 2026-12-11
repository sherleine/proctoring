"""LRU cache of model results keyed by the exact audio samples.

Each clip is analysed twice (the Redis worker and POST /voice/verify); the second run reuses the first's result."""
from __future__ import annotations

import copy
import hashlib
import threading
from collections import OrderedDict
from typing import Hashable

import numpy as np


def audio_key(samples: np.ndarray, *extra: Hashable) -> tuple:
    data = np.ascontiguousarray(samples)
    digest = hashlib.blake2b(data.tobytes(), digest_size=16).hexdigest()
    return (digest, str(data.dtype), data.shape, *extra)


class ResultCache:
    def __init__(self, size: int = 64):
        self.size = size
        self._items: OrderedDict[tuple, object] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple):
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(self._items[key])

    def put(self, key: tuple, value) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = copy.deepcopy(value)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)
