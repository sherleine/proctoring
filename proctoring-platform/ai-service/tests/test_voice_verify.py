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
from app.services.VoiceVerifyService import EnrollmentConfig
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
        self.speech_segments = None  # None: pyannote-derived speech = the voices' turns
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
        self.pieces = None  # embeddings returned in turn for the 1.5 s consistency pieces (None: the voice's own)
        self._piece = 0

    def embed(self, samples):
        self.calls += 1
        if self.pieces is not None and len(samples) == 24_000:
            self._piece += 1
            return self.pieces[(self._piece - 1) % len(self.pieces)]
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
        self.enrollment = EnrollmentConfig(min_voice_seconds=5.0)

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


def enroll(client, exam_id="EXAM_001", email_id="candidate@example.com"):
    return client.post("/voice/enroll", data={"examid": exam_id, "emailid": email_id},
                       files={"voice": ("enrollment.wav", CLIP, "audio/wav")})


def stored(runtime, exam_id="EXAM_001", email_id="candidate@example.com"):
    return runtime.voice_reference_store.get(exam_id, email_id)


# ------------------------------------------------------------------ enrollment (POST /voice/enroll)

def test_first_time_enrollment_stores_the_reference(app):
    client, runtime = app
    body = enroll(client).json()
    assert body["enrolled"] is True and body["status"] == "registered"
    assert body["valid"] is False and body["verified"] is False and body["proctoringFlagged"] is False
    assert body["similarity"] is None and body["description"].startswith("The candidate's voice has been registered")
    assert "embedding" not in body  # no biometric data in the response
    ref = stored(runtime)
    np.testing.assert_allclose(ref.embedding, A, atol=1e-6)
    assert ref.reference_id and ref.enrolled_at and ref.model_version == "campplus-test" and ref.voice_seconds == 6.0


def test_re_enrollment_replaces_the_reference_and_verification_uses_the_latest(app):
    client, runtime = app
    enroll(client)
    first = stored(runtime).reference_id
    runtime.scene(embedding=B)
    assert enroll(client).json()["status"] == "registered"  # a second enrollment is no longer a comparison
    ref = stored(runtime)
    np.testing.assert_allclose(ref.embedding, B, atol=1e-6)
    assert ref.reference_id != first
    assert call(client).json()["status"] == "match"  # B is the reference now
    runtime.scene(embedding=A)
    assert call(client).json()["status"] == "mismatch"  # the old reference A is gone


def test_each_exam_has_its_own_reference(app):
    client, runtime = app
    enroll(client, exam_id="EXAM_001")
    runtime.scene(embedding=B)
    enroll(client, exam_id="EXAM_002")
    np.testing.assert_allclose(stored(runtime, "EXAM_001").embedding, A, atol=1e-6)
    np.testing.assert_allclose(stored(runtime, "EXAM_002").embedding, B, atol=1e-6)
    assert call(client, exam_id="EXAM_002").json()["status"] == "match"
    assert call(client, exam_id="EXAM_001").json()["status"] == "mismatch"
    assert call(client, exam_id="EXAM_003").json()["status"] == "not_enrolled"  # never shared with another exam


@pytest.mark.parametrize("scene,status", [
    (dict(speech=0.0), "insufficient_speech"),                     # no speech at all
    (dict(speech=0.6), "insufficient_speech"),                     # too little speech to diarize
    (dict(speech=6.0, voice_seconds=1.0), "insufficient_speech"),  # below SPEAKER_MIN_SEGMENT_SECONDS
    (dict(speech=6.0, voice_seconds=4.0), "insufficient_speech"),  # enough to verify, not enough to enroll (5 s)
    (dict(voices=2), "multiple_speakers"),
    (dict(voices=1, overlaps=[(1.0, 2.0)]), "multiple_speakers"),
])
def test_invalid_enrollment_audio_stores_nothing(app, scene, status):
    client, runtime = app
    runtime.scene(**scene)
    body = enroll(client).json()
    assert body["enrolled"] is False and body["status"] == status and "record again" in body["reason"]
    assert body["proctoringFlagged"] is False
    assert stored(runtime) is None
    runtime.scene()
    assert enroll(client).json()["status"] == "registered"  # the next clean recording enrolls


def test_a_rejected_re_enrollment_keeps_the_previous_reference(app):
    client, runtime = app
    enroll(client)
    first = stored(runtime).reference_id
    runtime.scene(voices=2, embedding=B)
    assert enroll(client).json()["enrolled"] is False
    assert stored(runtime).reference_id == first


def test_multiple_speaker_enrollment_is_rejected(app):
    client, runtime = app
    runtime.scene(voices=2)
    body = enroll(client).json()
    assert body["status"] == "multiple_speakers" and body["enrolled"] is False and body["distinctVoices"] == 2
    assert runtime.speaker.calls == 0 and stored(runtime) is None  # never embedded or stored


def test_distorted_enrollment_audio_is_rejected(app):
    client, runtime = app
    clipped = wav_bytes(np.concatenate([np.ones(16_000, dtype=np.float32), np.zeros(16_000 * 9, dtype=np.float32)]))
    body = client.post("/voice/enroll", data={"examid": "EXAM_001", "emailid": "candidate@example.com"},
                       files={"voice": ("enrollment.wav", clipped, "audio/wav")}).json()
    assert body["status"] == "unusable_audio" and body["enrolled"] is False and "clipped" in body["reason"]
    assert stored(runtime) is None


@pytest.mark.parametrize("embedding", [np.array([np.nan, 0.0], dtype=np.float32),
                                       np.array([0.5, 0.0], dtype=np.float32)])  # not L2-normalised
def test_an_invalid_embedding_is_not_stored(app, embedding):
    client, runtime = app
    runtime.scene(embedding=embedding)
    body = enroll(client).json()
    assert body["status"] == "unusable_audio" and body["enrolled"] is False
    assert stored(runtime) is None


def test_failed_embedding_generation_is_rejected(app):
    client, runtime = app

    def refuse(samples):
        raise ValueError("degenerate embedding")

    runtime.speaker.embed = refuse
    body = enroll(client).json()
    assert body["status"] == "unusable_audio" and body["enrolled"] is False and "embedding" in body["reason"]
    assert stored(runtime) is None


def test_a_crashed_speaker_model_is_a_503_and_stores_nothing(app):
    from app.core.errors import TransientEventError
    client, runtime = app

    def crash(samples):
        raise TransientEventError("speaker embedding failed (RuntimeError)")

    runtime.speaker.embed = crash
    assert enroll(client).status_code == 503
    assert stored(runtime) is None


def test_failed_redis_storage_is_a_503_not_a_success():
    import redis

    class WriteFails(FakeRedis):
        def set(self, key, value, nx=False, ex=None):
            raise redis.ConnectionError("down")

    fastapi_app = FastAPI()
    fastapi_app.include_router(router)
    fastapi_app.state.runtime = FakeRuntime(WriteFails())
    response = enroll(TestClient(fastapi_app))
    assert response.status_code == 503 and "Redis" in response.json()["detail"]


def test_an_unconfirmed_redis_write_is_a_503():
    class WriteIgnored(FakeRedis):
        def set(self, key, value, nx=False, ex=None):
            return None

    fastapi_app = FastAPI()
    fastapi_app.include_router(router)
    fastapi_app.state.runtime = FakeRuntime(WriteIgnored())
    assert enroll(TestClient(fastapi_app)).status_code == 503  # never "registered" without a confirmed write


def test_verification_without_a_reference_is_not_enrolled_and_stores_nothing(app):
    client, runtime = app
    body = call(client).json()
    assert body["status"] == "not_enrolled" and body["enrolled"] is False
    assert body["valid"] is False and body["verified"] is False and body["proctoringFlagged"] is False
    assert stored(runtime) is None and runtime.speaker.calls == 0
    assert call(client).json()["status"] == "not_enrolled"  # still nothing: verification never enrolls


def test_verification_never_overwrites_the_reference(app):
    client, runtime = app
    enroll(client)
    first = stored(runtime)
    runtime.scene(embedding=B)
    assert call(client).json()["status"] == "mismatch"
    after = stored(runtime)
    np.testing.assert_allclose(after.embedding, A, atol=1e-6)
    assert after.reference_id == first.reference_id and after.enrolled_at == first.enrolled_at


def test_verification_does_not_extend_the_ttl_and_the_reference_expires(app):
    client, runtime = app
    redis_client = runtime.voice_reference_store.client
    enroll(client)
    key = "voice_reference:EXAM_001:candidate@example.com"
    assert redis_client.ttls[key] == 3600
    redis_client.advance(3000)
    assert call(client).json()["status"] == "match"
    assert redis_client.ttls[key] == 600  # unchanged by the verification
    redis_client.advance(600)
    assert call(client).json()["status"] == "not_enrolled"  # expired: enroll again


def test_examid_is_required(app):
    client, _ = app
    for path in ("/voice/enroll", "/voice/verify"):
        response = client.post(path, data={"emailid": "c@example.com", "examid": "  "},
                               files={"voice": ("clip.wav", CLIP, "audio/wav")})
        assert response.status_code == 422
        assert client.post(path, data={"emailid": "c@example.com"},
                           files={"voice": ("clip.wav", CLIP, "audio/wav")}).status_code == 422


def test_enrollment_input_errors(app):
    client, _ = app
    assert client.post("/voice/enroll", data={"examid": "EXAM_001"}).status_code == 422
    assert enroll(client, email_id="  ").status_code == 422
    assert client.post("/voice/enroll", data={"examid": "E", "emailid": "a@x.com"},
                       files={"voice": ("clip.wav", b"", "audio/wav")}).status_code == 400


def test_enrollment_status_reports_missing_then_registered_voice(app):
    client, runtime = app
    params = {"emailid": "candidate@example.com", "examid": "EXAM_001"}
    response = client.get("/voice/enrollment", params=params)
    assert response.status_code == 200 and response.json() == {"enrolled": False}

    assert enroll(client).json()["status"] == "registered"
    response = client.get("/voice/enrollment", params=params)
    assert response.status_code == 200 and response.json() == {"enrolled": True}

    other_exam = client.get("/voice/enrollment", params={**params, "examid": "EXAM_002"})
    assert other_exam.status_code == 200 and other_exam.json() == {"enrolled": False}


def test_enrollment_status_requires_email_and_exam_id(app):
    client, _ = app
    assert client.get("/voice/enrollment").status_code == 422
    assert client.get("/voice/enrollment", params={"emailid": "a@x.com"}).status_code == 422
    assert client.get("/voice/enrollment", params={"emailid": "   ", "examid": "EXAM_001"}).status_code == 422


def test_enrollment_status_returns_503_when_redis_is_unavailable():
    import redis

    class BrokenRedis(FakeRedis):
        def get(self, key):
            raise redis.ConnectionError("down")

    fastapi_app = FastAPI()
    fastapi_app.include_router(router)
    fastapi_app.state.runtime = FakeRuntime(BrokenRedis())
    response = TestClient(fastapi_app).get(
        "/voice/enrollment", params={"emailid": "a@example.com", "examid": "EXAM_001"}
    )
    assert response.status_code == 503


# ------------------------------------------------------------------ verification

def test_same_voice_matches(app):
    client, _ = app
    enroll(client)
    body = call(client).json()
    assert body["valid"] is True and body["verified"] is True and body["status"] == "match"
    assert body["enrolled"] is True and body["proctoringFlagged"] is False and body["similarity"] >= body["threshold"]
    assert body["description"] == ("The candidate's voice matches the registered voice. "
                                   "Only one speaker was detected.")


def test_different_voice_is_a_mismatch(app):
    client, runtime = app
    enroll(client)
    runtime.scene(embedding=B)
    body = call(client).json()
    assert body["valid"] is False and body["verified"] is True and body["status"] == "mismatch"
    assert body["proctoringFlagged"] is True and body["similarity"] < body["threshold"]


def _voice(similarity_to_a: float) -> np.ndarray:
    return np.array([similarity_to_a, np.sqrt(1 - similarity_to_a ** 2)], dtype=np.float32)


@pytest.mark.parametrize("similarity,voice_seconds,status,flagged", [
    (0.50, 6.0, "match", False),
    (0.35, 6.0, "inconclusive", False),  # between different (0.3188) and same (0.4028)
    (0.30, 6.0, "mismatch", True),       # clearly different, enough voice
    (0.30, 3.0, "mismatch", True),       # exactly the confident length
    (0.318, 1.8, "inconclusive", False),  # reported false flags: short clips of the candidate's own voice
    (0.220, 2.1, "inconclusive", False),
    (0.05, 2.9, "inconclusive", False),   # short voice: never a mismatch, however low
    (0.50, 2.0, "match", False),          # ... but it can still match
])
def test_three_zone_decision_and_short_voices_are_never_a_mismatch(app, similarity, voice_seconds, status, flagged):
    client, runtime = app
    enroll(client)
    runtime.scene(embedding=_voice(similarity), voice_seconds=voice_seconds)
    body = call(client).json()
    assert body["status"] == status and body["proctoringFlagged"] is flagged
    assert body["valid"] is (status == "match") and body["verified"] is True
    assert body["mismatchThreshold"] == (0.3188 if voice_seconds >= 3.0 else None)


# ------------------------------------------------------------------ short clips judged with recent clips of the same voice

def _unit(*xs) -> np.ndarray:
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


# Replay of session ses_01M8RDH14TTZ3DS17JEE09K4GP. Reference R; the candidate's clips U1 (2.0 s, 0.313) and U2
# (6 s, match); another person's clips O3 (4 s, 0.050) and O4 (1.5 s, 0.197), with O3 . O4 = 0.36 and O4 far from U1/U2.
R = _unit(1, 0, 0, 0)
U1, U2 = _unit(0.313, 0, 0, 0.9498), _unit(0.9, 0, 0, 0.4359)
O3, O4 = _unit(0.05, 0.9987, 0, 0), _unit(0.197, 0.3506, 0.9157, 0)


def _clip(client, runtime, embedding, seconds):
    runtime.scene(embedding=embedding, speech=seconds)
    return call(client).json()


def _enroll_clip(client, runtime, embedding, seconds):
    runtime.scene(embedding=embedding, speech=seconds)
    return enroll(client).json()


def test_replayed_session_a_short_clip_is_not_combined_with_a_merely_similar_voice(app):
    client, runtime = app
    assert _enroll_clip(client, runtime, R, 8.0)["status"] == "registered"
    e1 = _clip(client, runtime, U1, 2.0)
    assert e1["status"] == "inconclusive" and e1["combinedClips"] == 0  # nothing earlier to combine with
    assert _clip(client, runtime, U2, 6.0)["status"] == "match"
    assert _clip(client, runtime, O3, 4.0)["status"] == "mismatch"
    e4 = _clip(client, runtime, O4, 1.5)
    # O3 . O4 = 0.36: below the same-voice threshold, so O4 is judged alone: too short to call a mismatch
    assert e4["status"] == "inconclusive" and e4["combinedClips"] == 0 and e4["mismatchThreshold"] is None
    assert e4["valid"] is False and e4["proctoringFlagged"] is False


def test_another_persons_short_clip_never_borrows_the_candidates_match(app):
    # Replay of session ses_01M8ZP9NFCZ9BD3BHK6YYF05TN, event 7: another person's 1.6 s clip (0.16 to the reference)
    # right after the candidate's 5.9 s match. Combined, the candidate's clip outweighed it and it was shown as a match.
    client, runtime = app
    _enroll_clip(client, runtime, R, 8.0)
    candidate = _unit(0.54, 0.8417, 0, 0)
    other = _unit(0.16, 0.3251, 0.9321, 0)  # 0.36 to the candidate's clip: similar, but not the same voice
    assert _clip(client, runtime, candidate, 5.9)["status"] == "match"
    e7 = _clip(client, runtime, other, 1.6)
    assert e7["status"] == "inconclusive" and e7["valid"] is False and e7["combinedClips"] == 0


def test_the_candidates_short_clip_is_matched_with_their_previous_clip(app):
    client, runtime = app
    _enroll_clip(client, runtime, R, 8.0)
    assert _clip(client, runtime, U2, 6.0)["status"] == "match"
    short = _clip(client, runtime, _unit(0.33, 0, 0.3, 0.8949), 2.0)  # 0.33 alone; close to U2 (0.69)
    assert short["status"] == "match" and short["valid"] is True and short["combinedClips"] == 1


def test_a_short_clip_is_never_combined_with_another_voice(app):
    client, runtime = app
    _enroll_clip(client, runtime, R, 8.0)
    assert _clip(client, runtime, U1, 2.0)["status"] == "inconclusive"
    other = _clip(client, runtime, O4, 2.0)  # U1 . O4 = 0.06: a different voice, so 2.0 s alone stays undecided
    assert other["status"] == "inconclusive" and other["combinedClips"] == 0 and other["mismatchThreshold"] is None


def test_a_short_clip_is_not_combined_after_the_recent_window(app, monkeypatch):
    import app.services.VoiceReferenceStoreService as store_module
    client, runtime = app
    now = [1000.0]
    monkeypatch.setattr(store_module, "time", SimpleNamespace(time=lambda: now[0]))
    _enroll_clip(client, runtime, R, 8.0)
    _clip(client, runtime, O3, 4.0)
    now[0] += 301  # past VOICE_RECENT_WINDOW_SECONDS (300)
    assert _clip(client, runtime, O4, 1.5)["status"] == "inconclusive"


@pytest.mark.parametrize("scene", [dict(voices=2), dict(voices=1, overlaps=[(1.0, 2.5)])])
def test_more_than_one_voice_is_invalid_without_any_embedding(app, scene):
    client, runtime = app
    enroll(client)
    calls_before = runtime.speaker.calls
    runtime.scene(**scene)
    body = call(client).json()
    assert body["valid"] is False and body["verified"] is False and body["status"] == "multiple_speakers"
    assert body["proctoringFlagged"] is True and body["similarity"] is None
    assert runtime.speaker.calls == calls_before  # diarization alone decided


@pytest.mark.parametrize("scene", [dict(speech=0.0), dict(speech=0.6), dict(speech=6.0, voice_seconds=1.0)])
def test_no_or_too_little_speech_is_neither_a_match_nor_a_violation(app, scene):
    client, runtime = app
    enroll(client)
    runtime.scene(**scene)
    body = call(client).json()
    assert body["status"] == "insufficient_speech"
    assert body["valid"] is False and body["verified"] is False  # never treated as a successful match
    assert body["proctoringFlagged"] is False  # ... and not a violation by itself
    assert body["similarity"] is None and body["reason"]


def test_the_full_exam_sequence(app):
    client, runtime = app
    assert enroll(client).json()["status"] == "registered"
    assert call(client).json()["status"] == "match"
    runtime.scene(embedding=B)
    assert call(client).json()["status"] == "mismatch"
    runtime.scene(voices=2)
    assert call(client).json()["status"] == "multiple_speakers"
    runtime.scene(speech=0.0)
    assert call(client).json()["status"] == "insufficient_speech"
    runtime.scene()
    assert call(client).json()["status"] == "match"


def test_email_case_and_whitespace_find_the_same_enrollment(app):
    client, runtime = app
    enroll(client, email_id="Candidate@Example.com")
    assert call(client, email_id="  candidate@example.com ").json()["status"] == "match"
    assert call(client, exam_id=" EXAM_001 ", email_id="CANDIDATE@example.com").json()["status"] == "match"


def test_response_shape(app):
    client, _ = app
    fields = {"enrolled", "valid", "verified", "status", "proctoringFlagged", "description", "reason",
              "distinctVoices", "speechSeconds", "overlapSeconds", "voiceSeconds", "voiceConsistency", "similarity", "threshold",
              "mismatchThreshold", "combinedClips", "combinedVoiceSeconds"}
    assert set(call(client).json()) == fields  # not_enrolled
    assert set(enroll(client).json()) == fields  # registered
    assert set(call(client).json()) == fields  # match
    client.app.state.runtime.scene(speech=0.0)
    insufficient = call(client).json()
    assert set(insufficient) == fields  # null values are returned, not dropped
    assert insufficient["similarity"] is None and insufficient["distinctVoices"] is None


# ------------------------------------------------------------------ errors

def test_input_errors(app):
    client, _ = app
    assert client.post("/voice/verify", data={"examid": "EXAM_001"}).status_code == 422
    assert call(client, email_id="  ").status_code == 422
    assert client.post("/voice/verify", data={"examid": "E", "emailid": "a@x.com"},
                       files={"voice": ("clip.wav", b"", "audio/wav")}).status_code == 400


def test_503_when_redis_is_unavailable():
    import redis

    class BrokenRedis(FakeRedis):
        def get(self, key):
            raise redis.ConnectionError("down")

    fastapi_app = FastAPI()
    fastapi_app.include_router(router)
    fastapi_app.state.runtime = FakeRuntime(BrokenRedis())
    assert call(TestClient(fastapi_app)).status_code == 503


def test_503_when_a_required_model_is_disabled(app):
    client, runtime = app
    runtime.speaker = None
    assert call(client).status_code == 503


def test_cors_allows_the_exam_page_origin_only():
    import main
    client = TestClient(main.app)  # no lifespan: only the middleware is exercised
    headers = {"Access-Control-Request-Method": "POST"}
    allowed = client.options("/voice/verify", headers={**headers, "Origin": "http://localhost:5173"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/voice/verify", headers={**headers, "Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


# ------------------------------------------------------------------ VAD shadow mode (Silero vs pyannote-derived)

def _shadow_records(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("VAD shadow comparison")]


def test_vad_shadow_logs_a_disagreement_but_silero_alone_decides(app, caplog):
    client, runtime = app
    enroll(client)
    runtime.diarizer.speech_segments = [(0.0, 0.1)]  # pyannote-derived: 0.1 s < MIN_SPEECH_SECONDS -> "no speech"
    with caplog.at_level("INFO", logger="app.services.VoiceVerifyService"):
        body = call(client).json()
    assert body["status"] == "match" and body["valid"] is True  # Silero said speech: the decision is unchanged
    (record,) = _shadow_records(caplog)
    assert record.sileroVerified is True and record.pyannoteVerified is False and record.agree is False
    assert record.pyannoteSpeechSeconds == 0.1 and record.step == "verify" and record.emailId == "candidate@example.com"


def test_vad_shadow_logs_agreement(app, caplog):
    client, runtime = app
    with caplog.at_level("INFO", logger="app.services.VoiceVerifyService"):
        assert enroll(client).json()["status"] == "registered"
    (record,) = _shadow_records(caplog)
    assert record.agree is True and record.pyannoteSpeechSeconds == 6.0 and record.step == "enroll"


def test_when_silero_hears_no_speech_diarization_is_not_run_and_the_shadow_says_so(app, caplog):
    client, runtime = app
    enroll(client)
    calls_before = runtime.diarizer.calls
    runtime.scene(speech=0.0)
    with caplog.at_level("DEBUG", logger="app.services.VoiceVerifyService"):
        assert call(client).json()["status"] == "insufficient_speech"
    assert runtime.diarizer.calls == calls_before  # no extra inference for the shadow signal
    (record,) = _shadow_records(caplog)
    assert record.pyannoteAvailable is False and record.agree is None


def test_only_clips_that_matched_on_their_own_are_kept_for_later_short_clips(app):
    # Replay of ses_01M8ZP9NFCZ9BD3BHK6YYF05TN, event 14: a short clip was judged together with a two-voice clip
    # (unverified itself) and became a mismatch. Unverified clips are no longer kept.
    client, runtime = app
    _enroll_clip(client, runtime, R, 8.0)
    store = runtime.voice_reference_store
    assert _clip(client, runtime, _voice4(0.35), 6.0)["status"] == "inconclusive"
    assert _clip(client, runtime, O3, 4.0)["status"] == "mismatch"
    assert store.recent("EXAM_001", "candidate@example.com") == []
    assert _clip(client, runtime, U2, 6.0)["status"] == "match"
    assert len(store.recent("EXAM_001", "candidate@example.com")) == 1
    short = _clip(client, runtime, _unit(0.33, 0, 0.3, 0.8949), 2.0)  # matched together with U2
    assert short["status"] == "match" and short["combinedClips"] == 1
    assert len(store.recent("EXAM_001", "candidate@example.com")) == 1  # a combined match is not kept either


def _voice4(similarity_to_r: float) -> np.ndarray:
    return _unit(similarity_to_r, 0, np.sqrt(1 - similarity_to_r ** 2), 0)


# ------------------------------------------------------------------ second voice from the consistency of the pieces

TWO_VOICES = [A, A, A, A, B, B, B]  # one voice, then another: most non-overlapping pieces disagree (median 0.0)
ONE_VOICE = [A, np.array([0.9, 0.4359], dtype=np.float32)]  # pieces agree at 0.9 or 1.0


def test_a_match_with_inconsistent_pieces_needs_review_and_is_never_valid(app):
    # Replay of ses_01M8ZP9NFCZ9BD3BHK6YYF05TN event 5: background talk merged into the candidate's voice by
    # diarization (1 speaker), the mixture still matched (0.54) and was shown as Valid.
    client, runtime = app
    enroll(client)
    runtime.speaker.pieces = TWO_VOICES
    body = call(client).json()
    assert body["status"] == "inconclusive" and body["valid"] is False and body["proctoringFlagged"] is False
    assert body["voiceConsistency"] < 0.23 and "another voice may be mixed in" in body["reason"]
    assert runtime.voice_reference_store.recent("EXAM_001", "candidate@example.com") == []  # not kept as the candidate


def test_a_consistent_single_voice_still_matches(app):
    client, runtime = app
    enroll(client)
    runtime.speaker.pieces = ONE_VOICE
    body = call(client).json()
    assert body["status"] == "match" and body["valid"] is True and body["voiceConsistency"] >= 0.23


def test_a_mismatch_stays_a_mismatch_whatever_the_consistency(app):
    client, runtime = app
    enroll(client)
    runtime.scene(embedding=B)
    runtime.speaker.pieces = TWO_VOICES
    assert call(client).json()["status"] == "mismatch"


def test_an_enrollment_that_is_not_one_voice_throughout_is_rejected(app):
    client, runtime = app
    runtime.speaker.pieces = TWO_VOICES
    body = enroll(client).json()
    assert body["enrolled"] is False and body["status"] == "multiple_speakers" and "record again" in body["reason"]
    assert stored(runtime) is None


def test_the_consistency_check_can_be_disabled(app):
    from app.services.VoiceVerifyService import ConsistencyConfig
    client, runtime = app
    runtime.consistency = ConsistencyConfig(min_median=-1)
    enroll(client)
    runtime.speaker.pieces = TWO_VOICES
    assert call(client).json()["status"] == "match"


def test_too_little_voice_has_no_consistency_score(app):
    client, runtime = app
    enroll(client)
    runtime.scene(speech=2.5)  # fewer than 3 pieces
    runtime.speaker.pieces = TWO_VOICES
    body = call(client).json()
    assert body["voiceConsistency"] is None and body["status"] == "match"
