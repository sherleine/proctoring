import json

import numpy as np
import pytest
import redis

from app.services.VoiceReferenceStoreService import VoiceReferenceStore
from tests.fakes import FakeRedis

A, B = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
KEY = "voice_reference:EXAM_1:a@example.com"


def test_get_returns_none_when_nothing_enrolled():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    assert store.get("EXAM_1", "a@example.com") is None


def test_enroll_then_get_round_trips_the_embedding_and_metadata():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    enrolled = store.enroll("EXAM_1", "a@example.com", A, "campplus-test", 6.97)
    ref = store.get("EXAM_1", "a@example.com")
    np.testing.assert_allclose(ref.embedding, A, atol=1e-6)
    assert ref.reference_id == enrolled.reference_id and len(ref.reference_id) == 32
    assert ref.enrolled_at == enrolled.enrolled_at and ref.model_version == "campplus-test" and ref.voice_seconds == 6.97


def test_re_enrollment_replaces_the_reference_with_a_new_id():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    first = store.enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    second = store.enroll("EXAM_1", "a@example.com", B, "m", 7.0)
    ref = store.get("EXAM_1", "a@example.com")
    np.testing.assert_allclose(ref.embedding, B, atol=1e-6)
    assert ref.reference_id == second.reference_id != first.reference_id


def test_references_are_independent_per_exam_and_per_email():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    store.enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    store.enroll("EXAM_2", "a@example.com", B, "m", 6.0)
    store.enroll("EXAM_1", "b@example.com", B, "m", 6.0)
    np.testing.assert_allclose(store.get("EXAM_1", "a@example.com").embedding, A, atol=1e-6)
    np.testing.assert_allclose(store.get("EXAM_2", "a@example.com").embedding, B, atol=1e-6)
    np.testing.assert_allclose(store.get("EXAM_1", "b@example.com").embedding, B, atol=1e-6)
    assert store.get("EXAM_2", "b@example.com") is None


def test_key_format_fixed_ttl_and_stored_fields():
    r = FakeRedis()
    VoiceReferenceStore(r, ttl_seconds=3600).enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    assert list(r.data) == [KEY] and r.ttls[KEY] == 3600
    assert set(json.loads(r.data[KEY])) == {"embedding", "referenceId", "enrolledAt", "modelVersion", "voiceSeconds"}


def test_lookup_does_not_extend_the_ttl():
    r = FakeRedis()
    store = VoiceReferenceStore(r, ttl_seconds=3600)
    store.enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    r.ttls[KEY] = 5
    assert store.get("EXAM_1", "a@example.com") is not None
    assert r.ttls[KEY] == 5


def test_the_reference_expires():
    r = FakeRedis()
    store = VoiceReferenceStore(r, ttl_seconds=3600)
    store.enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    r.advance(3599)
    assert store.get("EXAM_1", "a@example.com") is not None
    r.advance(1)
    assert store.get("EXAM_1", "a@example.com") is None


def test_a_re_enrollment_restarts_the_ttl():
    r = FakeRedis()
    store = VoiceReferenceStore(r, ttl_seconds=3600)
    store.enroll("EXAM_1", "a@example.com", A, "m", 6.0)
    r.advance(3000)
    store.enroll("EXAM_1", "a@example.com", B, "m", 6.0)
    assert r.ttls[KEY] == 3600


def test_an_unconfirmed_write_raises_a_redis_error():
    class WriteIgnored(FakeRedis):
        def set(self, key, value, nx=False, ex=None):
            return None

    with pytest.raises(redis.RedisError):
        VoiceReferenceStore(WriteIgnored(), ttl_seconds=60).enroll("EXAM_1", "a@example.com", A, "m", 6.0)


def test_email_is_case_insensitive_and_trimmed_and_exam_is_trimmed():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    store.enroll(" EXAM_1 ", "A@Example.COM", A, "m", 6.0)
    np.testing.assert_allclose(store.get("EXAM_1", " a@EXAMPLE.com ").embedding, A, atol=1e-6)


def test_special_characters_cannot_reach_another_key():
    r = FakeRedis()
    store = VoiceReferenceStore(r, ttl_seconds=60)
    store.enroll("E:1", "x:y@x.com", A, "m", 6.0)
    assert list(r.data) == ["voice_reference:E%3A1:x%3Ay@x.com"]
    assert store.get("E", "1:x:y@x.com") is None


def test_legacy_per_email_keys_are_not_used():
    r = FakeRedis()
    r.set("voice_ref:a@example.com", json.dumps({"embedding": [1.0, 0.0], "registeredAt": "x", "modelVersion": "m"}))
    assert VoiceReferenceStore(r, ttl_seconds=60).get("EXAM_1", "a@example.com") is None


def test_recent_clips_per_exam_newest_first_capped_and_expiring_with_the_window(monkeypatch):
    from types import SimpleNamespace

    import app.services.VoiceReferenceStoreService as store_module
    now = [1000.0]
    monkeypatch.setattr(store_module, "time", SimpleNamespace(time=lambda: now[0]))
    r = FakeRedis()
    store = VoiceReferenceStore(r, ttl_seconds=3600, recent_window_seconds=300)
    assert store.recent("EXAM_1", "a@example.com") == []
    for seconds in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        store.add_recent("EXAM_1", "a@example.com", A, seconds)
        now[0] += 10
    assert [s for _, s in store.recent("EXAM_1", "a@example.com")] == [6.0, 5.0, 4.0, 3.0, 2.0]
    assert r.ttls["voice_recent:EXAM_1:a@example.com"] == 300
    assert store.recent("EXAM_2", "a@example.com") == []  # another exam's clips are never combined
    assert store.get("EXAM_1", "a@example.com") is None  # separate from the reference
    now[0] += 290
    assert [s for _, s in store.recent("EXAM_1", "a@example.com")] == [6.0]


def test_enrollment_clears_the_recent_clips():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=3600)
    store.add_recent("EXAM_1", "a@example.com", A, 2.0)
    store.enroll("EXAM_1", "a@example.com", B, "m", 6.0)
    assert store.recent("EXAM_1", "a@example.com") == []
