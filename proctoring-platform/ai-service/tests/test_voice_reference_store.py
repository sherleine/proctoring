"""VoiceReferenceStore against an in-memory FakeRedis: one reference per email, first write wins."""
import json

import numpy as np

from app.services.VoiceReferenceStoreService import VoiceReferenceStore
from tests.fakes import FakeRedis

A, B = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)


def test_get_returns_none_when_nothing_registered():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    assert store.get("a@example.com") is None


def test_register_then_get_round_trips_the_embedding():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    assert store.register_if_absent("a@example.com", A, "campplus-test") is True
    np.testing.assert_allclose(store.get("a@example.com"), A, atol=1e-6)


def test_second_register_is_a_no_op_and_keeps_the_first_voice():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    store.register_if_absent("a@example.com", A, "m")
    assert store.register_if_absent("a@example.com", B, "m") is False
    np.testing.assert_allclose(store.get("a@example.com"), A, atol=1e-6)


def test_references_are_independent_per_email():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    store.register_if_absent("a@example.com", A, "m")
    assert store.register_if_absent("b@example.com", B, "m") is True
    np.testing.assert_allclose(store.get("b@example.com"), B, atol=1e-6)


def test_key_format_and_ttl():
    redis = FakeRedis()
    VoiceReferenceStore(redis, ttl_seconds=3600).register_if_absent("a@example.com", A, "m")
    key = "voice_ref:a@example.com"
    assert redis.ttls[key] == 3600
    assert set(json.loads(redis.data[key])) == {"embedding", "registeredAt", "modelVersion"}


def test_lookup_refreshes_the_ttl_so_an_active_candidate_keeps_their_reference():
    redis = FakeRedis()
    store = VoiceReferenceStore(redis, ttl_seconds=3600)
    store.register_if_absent("a@example.com", A, "m")
    redis.ttls["voice_ref:a@example.com"] = 5  # nearly expired
    store.get("a@example.com")
    assert redis.ttls["voice_ref:a@example.com"] == 3600


def test_email_is_case_insensitive_and_trimmed():
    store = VoiceReferenceStore(FakeRedis(), ttl_seconds=60)
    store.register_if_absent("A@Example.COM", A, "m")
    assert store.register_if_absent(" a@example.com ", B, "m") is False
    np.testing.assert_allclose(store.get("a@EXAMPLE.com"), A, atol=1e-6)


def test_special_characters_cannot_reach_another_key():
    redis = FakeRedis()
    VoiceReferenceStore(redis, ttl_seconds=60).register_if_absent("x:y@x.com", A, "m")
    assert list(redis.data) == ["voice_ref:x%3Ay@x.com"]


def test_recent_clips_newest_first_capped_and_expiring_with_the_window(monkeypatch):
    from types import SimpleNamespace

    import app.services.VoiceReferenceStoreService as store_module
    now = [1000.0]
    monkeypatch.setattr(store_module, "time", SimpleNamespace(time=lambda: now[0]))
    redis = FakeRedis()
    store = VoiceReferenceStore(redis, ttl_seconds=3600, recent_window_seconds=300)
    assert store.recent("a@example.com") == []
    for seconds in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        store.add_recent("a@example.com", A, seconds)
        now[0] += 10
    assert [s for _, s in store.recent("a@example.com")] == [6.0, 5.0, 4.0, 3.0, 2.0]  # at most 5, newest first
    assert redis.ttls["voice_recent:a@example.com"] == 300
    assert store.recent("b@example.com") == [] and store.get("a@example.com") is None  # separate from the reference
    now[0] += 290  # the newest clip (added 300 s before now) is the only one left in the window
    assert [s for _, s in store.recent("a@example.com")] == [6.0]  # older than the window: ignored
