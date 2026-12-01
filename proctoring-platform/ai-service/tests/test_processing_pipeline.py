"""The AI service is audio-only: Silero VAD -> pyannote -> CAM++, no Whisper, no LLM.

- The full exam pipeline (ProcessingPipeline.analyse) produces a contract-valid result without transcription or
  AI review (fake models stand in for Silero / pyannote / CAM++; the result is validated against the JSON schema).
- Starting the service (Runtime) neither imports nor loads a Whisper model, and holds no LLM client.
- No outbound HTTP request (an LLM call) is made anywhere in the pipeline or the voice endpoints.
"""
import ast
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.clients.audio_store_client import AudioStore
from app.services.DetectionRulesService import RulesConfig, ScoreScale
from app.core.diarization import DiarizationResult, SpeakerInfo
from app.services.ProcessingPipelineService import ProcessingPipeline
from app.core.vad import VadResult
from tests.fakes import wav_bytes

SERVICE_ROOT = Path(__file__).resolve().parents[1]
A, B = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
CLIP = wav_bytes((np.random.default_rng(0).standard_normal(16_000 * 10) * 0.1).astype(np.float32))


class FakeVad:
    model_id = "silero-test"

    def detect(self, samples):
        return VadResult(segments=[(0.5, 8.5)], speech_seconds=8.0, speech_ratio=0.8, max_probability=0.95,
                         mean_speech_probability=0.9, threshold=0.5)


class FakeDiarizer:
    model_id = "pyannote-test"

    def __init__(self, voices):
        self.voices = voices

    def diarize(self, samples):
        spans = [(0.5, 4.5), (5.0, 8.5)][:self.voices] if self.voices > 1 else [(0.5, 8.5)]
        speakers = [SpeakerInfo(label=f"S{i + 1}", speech_seconds=e - s, exclusive_seconds=e - s, rms_dbfs=-20.0,
                                exclusive=[(s, e)]) for i, (s, e) in enumerate(spans)]
        return DiarizationResult(turns=[(s, e, f"S{i + 1}") for i, (s, e) in enumerate(spans)], overlaps=[],
                                 speakers=speakers, speech_segments=list(spans))


class FakeSpeaker:
    """Speaker i gets voice A, B, ... so two diarized speakers have clearly different voices."""
    model_id = "campplus-test"

    def __init__(self):
        self.calls = 0

    def embed(self, samples):
        self.calls += 1
        return [A, B][(self.calls - 1) % 2]


def pipeline(voices: int) -> ProcessingPipeline:
    return ProcessingPipeline(AudioStore(SERVICE_ROOT), FakeVad(), FakeSpeaker(), FakeDiarizer(voices), 1.0,
                              RulesConfig(min_voice_seconds=1.5), ScoreScale())


@pytest.fixture
def no_network(monkeypatch):
    """Any outbound HTTP request (e.g. to an LLM server) fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("an outbound HTTP request was made")
    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)
    monkeypatch.setattr("urllib.request.urlopen", refuse)


def test_the_network_guard_really_blocks_outbound_requests(no_network):
    # Guards the tests below: an LLM client (httpx / urllib) would be stopped here. (FastAPI's TestClient talks to
    # the app in-process, through a separate client class, so it keeps working.)
    with pytest.raises(AssertionError, match="outbound HTTP request"):
        httpx.post("http://127.0.0.1:9/v1/chat/completions", json={})
    import urllib.request
    with pytest.raises(AssertionError, match="outbound HTTP request"):
        urllib.request.urlopen("http://127.0.0.1:9/")


@pytest.mark.parametrize("voices,expected", [(1, set()), (2, {"MULTIPLE_SPEAKERS_DETECTED"})])
def test_full_pipeline_runs_without_transcription_or_ai_review(no_network, voices, expected):
    result = pipeline(voices).analyse(CLIP, "ses_TEST", "11111111-1111-4111-8111-111111111111", "cand-1")
    payload = result.to_payload()  # validates against data/contracts/analysis-result.v1.json
    assert payload["status"] == "completed"
    assert payload["transcription"]["available"] is False and payload["transcription"]["text"] == ""
    assert payload["aiReview"]["attempted"] is False
    assert set(payload["models"]) == {"vad", "diarization"}  # no "asr"
    assert payload["speech"]["verified"] is True and payload["diarization"]["speakerCount"] == voices
    flagged = {o["observationType"] for o in payload["observations"] if o["category"] == "review"}
    assert flagged == expected
    assert "POSSIBLE_EXTERNAL_ASSISTANCE" not in {o["observationType"] for o in payload["observations"]}


def test_service_startup_loads_no_whisper_model_and_holds_no_llm_client():
    import main

    runtime = main.Runtime(main.get_settings())  # builds every model object (without loading weights)
    assert not hasattr(runtime, "transcriber") and not hasattr(runtime, "llm")
    assert not hasattr(runtime.pipeline, "transcriber") and not hasattr(runtime.pipeline, "llm")
    assert {"faster_whisper", "ctranslate2"}.isdisjoint(sys.modules)


def test_no_source_file_uses_whisper_or_an_llm_client():
    banned = {"faster_whisper", "ctranslate2", "whisper", "openai", "httpx"}
    offenders = []
    for path in [*SERVICE_ROOT.joinpath("app").rglob("*.py"), SERVICE_ROOT / "main.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            offenders += [f"{path.name}: {n}" for n in names if n.split(".")[0] in banned]
    assert offenders == []


def test_requirements_no_longer_install_whisper():
    requirements = SERVICE_ROOT.joinpath("requirements.txt").read_text(encoding="utf-8").lower()
    assert "faster-whisper" not in requirements and "ctranslate2" not in requirements


def test_voice_endpoints_make_no_outbound_request(no_network):
    from tests.test_voice_verify import FakeRuntime, call
    from app.api.voice_verify import router

    app = FastAPI()
    app.include_router(router)
    app.state.runtime = FakeRuntime()
    client = TestClient(app)
    assert call(client).json()["status"] == "registered"
    assert call(client).json()["status"] == "match"
