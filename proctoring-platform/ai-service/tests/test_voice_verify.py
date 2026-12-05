from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.voice_verify import router
from app.services.DetectionRulesService import RulesConfig, ScoreScale
from app.core.diarization import DiarizationResult, SpeakerInfo
from app.core.vad import VadResult
from app.services.VoiceReferenceStoreService import VoiceReferenceStore
from tests.fakes import FakeRedis, wav_bytes

A, B = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
CLIP = wav_bytes(np.zeros(16_000 * 10, dtype=np.float32))  # 10 s; the fakes decide what is "in" it


class FakeVad:
    def __init__(self):
        self.speech_seconds = 6.0

    def detect(self, samples):
        s = self.speech_seconds
        return VadResult(segments=[(0.0, s)] if s else [], speech_seconds=s, speech_ratio=s / 10,
                         max_probability=0.9 if s else 0.0, mean_speech_probability=0.9 if s else None, threshold=0.5)


class FakeDiarizer:
    def __init__(self):
        self.voices, self.overlaps, self.voice_seconds = 1, [], 6.0
        self.speech_segments = None
        self.calls = 0

    def diarize(self, samples):
        self.calls += 1
        speakers = [SpeakerInfo(label=f"SPEAKER_{i}", speech_seconds=self.voice_seconds,
                                exclusive_seconds=self.voice_seconds, rms_dbfs=-20.0,
                                exclusive=[(0.0, self.voice_seconds)]) for i in range(self.voices)]
        turns = [(0.0, self.voice_seconds, s.label) for s in speakers]
        segments = [(0.0, self.voice_seconds)] if speakers else []
        return DiarizationResult(turns=turns, overlaps=self.overlaps, speakers=speakers,
                                 speech_segments=segments if self.speech_segments is None else self.speech_segments)


class FakeSpeaker:
    model_id = "campplus-test"

    def __init__(self):
        self.embedding, self.calls = A, 0

    def embed(self, samples):
        self.calls += 1
        return self.embedding


class NoFullPipeline:
    diarization_min_speech_seconds = 1.0

    def analyse(self, *args, **kwargs):
        raise AssertionError("/voice/verify must not run the full ProcessingPipeline")


class FakeRuntime:
    def __init__(self, redis_client=None):
        self.vad, self.diarizer, self.speaker = FakeVad(), FakeDiarizer(), FakeSpeaker()
        self.pipeline = NoFullPipeline()
        self.rules = RulesConfig(min_voice_seconds=1.5)
        self.scale = ScoreScale(same=0.4028, different=0.3188)
        self.voice_reference_store = VoiceReferenceStore(redis_client or FakeRedis(), ttl_seconds=3600)

    def scene(self, voices=1, embedding=A, speech=6.0, overlaps=(), voice_seconds=None):
        self.vad.speech_seconds = speech
        self.diarizer.voices, self.diarizer.overlaps = voices, list(overlaps)
        self.diarizer.voice_seconds = speech if voice_seconds is None else voice_seconds
        self.speaker.embedding = embedding


@pytest.fixture
def app():
    fastapi_app = FastAPI()
    fastapi_app.include_router(router)
    fastapi_app.state.runtime = FakeRuntime()
    return TestClient(fastapi_app), fastapi_app.state.runtime


def call(client, exam_id="EXAM_001", email_id="candidate@example.com"):
    return client.post("/voice/verify", data={"examid": exam_id, "emailid": email_id},
                       files={"voice": ("clip.wav", CLIP, "audio/wav")})


# ------------------------------------------------------------------ enrollment status lookup


def test_enrollment_status_reports_missing_then_registered_voice(app):
    client, runtime = app
    response = client.get("/voice/enrollment", params={"emailid": "candidate@example.com"})
    assert response.status_code == 200 and response.json() == {"enrolled": False}

    assert call(client).json()["status"] == "registered"
    response = client.get("/voice/enrollment", params={"emailid": " CANDIDATE@example.com "})
    assert response.status_code == 200 and response.json() == {"enrolled": True}


def test_enrollment_status_requires_an_email(app):
    client, _ = app
    assert client.get("/voice/enrollment").status_code == 422
    assert client.get("/voice/enrollment", params={"emailid": "   "}).status_code == 422


# ------------------------------------------------------------------ enrollment (first request for an email)


def test_first_recording_registers_the_reference(app):
    client, runtime = app
    body = call(client).json()
    assert body["enrolled"] is True and body["status"] == "registered"
    assert body["valid"] is False and body["verified"] is False and body["proctoringFlagged"] is False
    assert body["similarity"] is None and body["description"].startswith("The candidate's voice has been registered")
    np.testing.assert_allclose(runtime.voice_reference_store.get("candidate@example.com"), A, atol=1e-6)


@pytest.mark.parametrize("scene,status", [
    (dict(speech=0.0), "insufficient_speech"),
    (dict(speech=0.6), "insufficient_speech"),
    (dict(speech=6.0, voice_seconds=1.0), "insufficient_speech"),
    (dict(voices=2), "multiple_speakers"),
    (dict(voices=1, overlaps=[(1.0, 2.0)]), "multiple_speakers"),
])
def test_unusable_first_recording_stores_nothing_and_is_not_flagged(app, scene, status):
    client, runtime = app
    runtime.scene(**scene)
    body = call(client).json()
    assert body["enrolled"] is False and body["status"] == status and "record again" in body["reason"]
    assert body["proctoringFlagged"] is False
    assert runtime.voice_reference_store.get("candidate@example.com") is None
    runtime.scene()
    assert call(client).json()["status"] == "registered"


def test_the_reference_is_never_replaced(app):
    client, runtime = app
    call(client)
    runtime.scene(embedding=B)
    body = call(client).json()
    assert body["enrolled"] is True and body["status"] == "mismatch"
    np.testing.assert_allclose(runtime.voice_reference_store.get("candidate@example.com"), A, atol=1e-6)


def test_a_simultaneous_first_request_is_verified_against_the_winner(app):
    client, runtime = app
    store = runtime.voice_reference_store
    real_register = store.register_if_absent

    def lose_the_race(email_id, embedding, model_version):
        real_register(email_id, B, model_version)
        return False

    store.register_if_absent = lose_the_race
    body = call(client).json()
    assert body["enrolled"] is True and body["status"] == "mismatch" and body["verified"] is True
    np.testing.assert_allclose(store.get("candidate@example.com"), B, atol=1e-6)


def test_one_voice_per_email_shared_across_exams(app):
    client, runtime = app
    call(client, exam_id="EXAM_001", email_id="a@example.com")
    runtime.scene(embedding=B)
    assert call(client, exam_id="EXAM_002", email_id="a@example.com").json()["status"] == "mismatch"
    assert call(client, email_id="b@example.com").json()["status"] == "registered"
    runtime.scene(embedding=A)
    assert call(client, exam_id="EXAM_002", email_id="a@example.com").json()["status"] == "match"


def test_examid_is_optional(app):
    client, _ = app
    body = client.post("/voice/verify", data={"emailid": "c@example.com"},
                       files={"voice": ("clip.wav", CLIP, "audio/wav")}).json()
    assert body["status"] == "registered"


def test_enroll_and_enrollment_endpoints_are_gone():
    app = FastAPI()
    app.include_router(router)
    app.state.runtime = FakeRuntime()
    client = TestClient(app)
    assert client.post("/voice/enroll", data={"emailid": "a@x.com"}).status_code == 404


# The rest of the existing verification tests are unchanged.
