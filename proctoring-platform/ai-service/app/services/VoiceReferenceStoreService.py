import json
import time
from urllib.parse import quote

import numpy as np

from app.utils.time_utils import utc_now_iso

KEY_PREFIX = "voice_ref"
RECENT_KEY_PREFIX = "voice_recent"
RECENT_MAX_CLIPS = 5


def normalize_email_id(email_id: str) -> str:
    return email_id.strip().lower()


def _key(email_id: str, prefix: str = KEY_PREFIX) -> str:
    return f"{prefix}:{quote(normalize_email_id(email_id), safe='@')}"


def _floats(embedding: np.ndarray) -> list[float]:
    return [round(float(x), 6) for x in embedding]


class VoiceReferenceStore:
    def __init__(self, client, ttl_seconds: int, recent_window_seconds: int = 300):
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.recent_window_seconds = recent_window_seconds

    def get(self, email_id: str) -> np.ndarray | None:
        key = _key(email_id)
        raw = self.client.get(key)
        if raw is None:
            return None
        self.client.expire(key, self.ttl_seconds)  # sliding TTL: an active candidate keeps their reference
        return np.array(json.loads(raw)["embedding"], dtype=np.float32)

    def register_if_absent(self, email_id: str, embedding: np.ndarray, model_version: str) -> bool:
        payload = json.dumps({"embedding": _floats(embedding), "registeredAt": utc_now_iso(),
                              "modelVersion": model_version})
        return bool(self.client.set(_key(email_id), payload, nx=True, ex=self.ttl_seconds))

    def _recent_records(self, email_id: str) -> list[dict]:
        raw = self.client.get(_key(email_id, RECENT_KEY_PREFIX))
        oldest = time.time() - self.recent_window_seconds
        return [r for r in json.loads(raw) if r["at"] >= oldest] if raw else []

    def recent(self, email_id: str) -> list[tuple[np.ndarray, float]]:
        return [(np.array(r["embedding"], dtype=np.float32), r["seconds"])
                for r in reversed(self._recent_records(email_id))]

    def add_recent(self, email_id: str, embedding: np.ndarray, seconds: float) -> None:
        records = self._recent_records(email_id)
        records.append({"embedding": _floats(embedding), "seconds": seconds, "at": time.time()})
        self.client.set(_key(email_id, RECENT_KEY_PREFIX), json.dumps(records[-RECENT_MAX_CLIPS:]),
                        ex=self.recent_window_seconds)
