"""The one registered reference voice per (examid, emailid), in Redis with a sliding TTL.

Key: voice_ref:{examid}:{emailid} -> JSON {"embedding": [...floats...], "registeredAt": iso, "modelVersion": str}.

- The email is case-insensitive (trimmed + lower-cased) and the exam id is trimmed, so "Alice@X.com" and
  "alice@x.com" share one reference instead of each registering their own.
- Both parts are percent-encoded (":" and "%" included), so no (examid, emailid) pair can collide with another.
- The reference is written once (SET NX) and never overwritten. Every lookup refreshes its TTL, so it only expires
  after VOICE_REFERENCE_TTL_SECONDS with no verification requests - never in the middle of an active exam.
"""
import json
from urllib.parse import quote

import numpy as np

from app.utils.time_utils import utc_now_iso

KEY_PREFIX = "voice_ref"


def normalize_exam_id(exam_id: str) -> str:
    return exam_id.strip()


def normalize_email_id(email_id: str) -> str:
    return email_id.strip().lower()


def _key(exam_id: str, email_id: str) -> str:
    exam, email = normalize_exam_id(exam_id), normalize_email_id(email_id)
    return f"{KEY_PREFIX}:{quote(exam, safe='')}:{quote(email, safe='@')}"


class VoiceReferenceStore:
    def __init__(self, client, ttl_seconds: int):
        self.client = client
        self.ttl_seconds = ttl_seconds

    def get(self, exam_id: str, email_id: str) -> np.ndarray | None:
        key = _key(exam_id, email_id)
        raw = self.client.get(key)
        if raw is None:
            return None
        self.client.expire(key, self.ttl_seconds)  # sliding TTL: an exam in progress keeps its reference
        return np.array(json.loads(raw)["embedding"], dtype=np.float32)

    def register_if_absent(self, exam_id: str, email_id: str, embedding: np.ndarray, model_version: str) -> bool:
        """Atomic SET NX: of two simultaneous "first" requests only one registers. Returns whether this call did."""
        payload = json.dumps({"embedding": [round(float(x), 6) for x in embedding],
                              "registeredAt": utc_now_iso(), "modelVersion": model_version})
        return bool(self.client.set(_key(exam_id, email_id), payload, nx=True, ex=self.ttl_seconds))
