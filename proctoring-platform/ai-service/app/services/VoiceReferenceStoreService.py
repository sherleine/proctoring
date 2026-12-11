import json
import time
import uuid
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import redis

from app.utils.time_utils import utc_now_iso

# One reference voice per exam and candidate: voice_reference:{exam_id}:{email}. Written only by an explicit
# enrollment (which replaces the previous one), never by verification. The TTL is fixed when the reference is
# enrolled and is not extended by verification.
KEY_PREFIX = "voice_reference"
RECENT_KEY_PREFIX = "voice_recent"
RECENT_MAX_CLIPS = 5


def normalize_email_id(email_id: str) -> str:
    return email_id.strip().lower()


def normalize_exam_id(exam_id: str) -> str:
    return exam_id.strip()


def reference_key(exam_id: str, email_id: str, prefix: str = KEY_PREFIX) -> str:
    # quote() keeps ":" out of both parts, so one exam/email can never reach another's key
    return f"{prefix}:{quote(normalize_exam_id(exam_id), safe='')}:{quote(normalize_email_id(email_id), safe='@')}"


def _floats(embedding: np.ndarray) -> list[float]:
    return [round(float(x), 6) for x in embedding]


@dataclass(frozen=True)
class VoiceReference:
    embedding: np.ndarray
    reference_id: str        # new for every enrollment: tells which enrollment a verification was compared with
    enrolled_at: str
    model_version: str
    voice_seconds: float | None


class VoiceReferenceStore:
    def __init__(self, client, ttl_seconds: int, recent_window_seconds: int = 300):
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.recent_window_seconds = recent_window_seconds

    def get(self, exam_id: str, email_id: str) -> VoiceReference | None:
        raw = self.client.get(reference_key(exam_id, email_id))  # plain GET: the TTL is not extended
        if raw is None:
            return None
        record = json.loads(raw)
        return VoiceReference(np.array(record["embedding"], dtype=np.float32), record.get("referenceId", "legacy"),
                              record.get("enrolledAt", ""), record.get("modelVersion", ""), record.get("voiceSeconds"))

    def enroll(self, exam_id: str, email_id: str, embedding: np.ndarray, model_version: str,
               voice_seconds: float) -> VoiceReference:
        """Stores the reference, replacing any previous one for this exam and candidate (a single atomic SET)."""
        reference = VoiceReference(np.asarray(embedding, dtype=np.float32), uuid.uuid4().hex, utc_now_iso(),
                                   model_version, round(float(voice_seconds), 2))
        payload = json.dumps({"embedding": _floats(reference.embedding), "referenceId": reference.reference_id,
                              "enrolledAt": reference.enrolled_at, "modelVersion": model_version,
                              "voiceSeconds": reference.voice_seconds})
        if not self.client.set(reference_key(exam_id, email_id), payload, ex=self.ttl_seconds):
            raise redis.RedisError("Redis did not confirm the reference write")
        # clips judged against an earlier enrollment are not combined with clips judged against this one
        self.client.delete(reference_key(exam_id, email_id, RECENT_KEY_PREFIX))
        return reference

    def _recent_records(self, exam_id: str, email_id: str) -> list[dict]:
        raw = self.client.get(reference_key(exam_id, email_id, RECENT_KEY_PREFIX))
        oldest = time.time() - self.recent_window_seconds
        return [r for r in json.loads(raw) if r["at"] >= oldest] if raw else []

    def recent(self, exam_id: str, email_id: str, model_version: str | None = None) -> list[tuple[np.ndarray, float]]:
        """Recent clip voices, newest first; with model_version, only those embedded by that same model."""
        return [(np.array(r["embedding"], dtype=np.float32), r["seconds"])
                for r in reversed(self._recent_records(exam_id, email_id))
                if model_version is None or r.get("model") == model_version]

    def add_recent(self, exam_id: str, email_id: str, embedding: np.ndarray, seconds: float,
                   model_version: str | None = None) -> None:
        records = self._recent_records(exam_id, email_id)
        records.append({"embedding": _floats(embedding), "seconds": seconds, "at": time.time(), "model": model_version})
        self.client.set(reference_key(exam_id, email_id, RECENT_KEY_PREFIX), json.dumps(records[-RECENT_MAX_CLIPS:]),
                        ex=self.recent_window_seconds)
