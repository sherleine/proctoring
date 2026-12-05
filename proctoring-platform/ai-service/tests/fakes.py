import io

import numpy as np
import soundfile as sf

SR = 16_000


def wav_bytes(samples: np.ndarray, sample_rate: int = SR, subtype: str = "PCM_16") -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


class FakeRedis:

    def __init__(self):
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, nx: bool = False, ex: int | None = None):
        if nx and key in self.data:
            return None  # redis-py returns None when NX blocks the write
        self.data[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def expire(self, key, seconds: int):
        if key not in self.data:
            return False
        self.ttls[key] = seconds
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += self.data.pop(key, None) is not None
            self.ttls.pop(key, None)
        return removed

    def advance(self, seconds: int):
        """Moves the clock: keys whose TTL runs out are dropped, as Redis would."""
        for key in list(self.ttls):
            self.ttls[key] -= seconds
            if self.ttls[key] <= 0:
                self.delete(key)
