"""The upload and /voice/verify analyse each clip once between them, and model work never blocks the web server."""
import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
from fastapi import FastAPI

from app.api.voice_verify import router
from app.core.diarization import DiarizationConfig, DiarizationModel
from app.core.result_cache import ResultCache, audio_key
from app.core.vad import VadModel, VadResult
from app.services import VoiceVerifyService
from tests.test_voice_verify import CLIP, FakeRuntime

AUDIO = (np.random.default_rng(1).standard_normal(16_000 * 4) * 0.1).astype(np.float32)


def test_cache_hits_return_copies_and_old_clips_are_evicted():
    cache = ResultCache(size=2)
    a, b, c = (audio_key(np.full(100, v, dtype=np.float32)) for v in (1, 2, 3))
    cache.put(a, {"turns": [1]})
    hit = cache.get(a)
    hit["turns"].append(99)  # a caller changing its copy never changes the cached result
    assert cache.get(a) == {"turns": [1]}
    cache.put(b, 2)
    cache.put(c, 3)  # a was used most recently before b, but b and c are newer: a goes
    assert cache.get(a) is None and cache.get(b) == 2 and cache.get(c) == 3
    assert audio_key(AUDIO) == audio_key(AUDIO.copy()) != audio_key(AUDIO[:-1])


class FakeAnnotation:
    def labels(self):
        return ["SPEAKER_00"]

    def label_timeline(self, label):
        return [SimpleNamespace(start=0.5, end=3.5)]


class CountingPipeline:
    def __init__(self, seconds=0.0):
        self.calls, self.seconds = 0, seconds

    def __call__(self, file):
        self.calls += 1
        time.sleep(self.seconds)
        return SimpleNamespace(speaker_diarization=FakeAnnotation())


def test_a_clip_is_diarized_once_for_the_upload_and_the_voice_check():
    model = DiarizationModel(DiarizationConfig())
    model._pipeline, model.device = CountingPipeline(), "cpu"
    first = model.diarize(AUDIO)                              # the Redis worker (exam analysis)
    second = model.diarize(AUDIO.copy())                      # POST /voice/verify: same samples
    enrolling = model.diarize(AUDIO, min_exclusive_seconds=0.35)  # other post-processing, same raw turns
    assert model._pipeline.calls == 1
    assert first.speaker_count == second.speaker_count == enrolling.speaker_count == 1
    model.diarize(AUDIO[:-512])                               # a different clip is diarized
    assert model._pipeline.calls == 2


def test_the_same_clip_arriving_twice_at_once_is_diarized_once():
    model = DiarizationModel(DiarizationConfig())
    model._pipeline, model.device = CountingPipeline(seconds=0.3), "cpu"
    threads = [threading.Thread(target=model.diarize, args=(AUDIO,)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert model._pipeline.calls == 1


def test_vad_runs_once_per_clip(monkeypatch):
    vad = VadModel(0.5)
    vad._model = object()  # "loaded"
    calls = []
    result = VadResult(segments=[(0.5, 3.5)], speech_seconds=3.0, speech_ratio=0.75, max_probability=0.9,
                       mean_speech_probability=0.8, threshold=0.5)
    monkeypatch.setattr(vad, "_detect", lambda samples: calls.append(1) or result)
    assert vad.detect(AUDIO) == vad.detect(AUDIO.copy()) == result
    assert len(calls) == 1
    vad.threshold = 0.6  # another threshold is another result
    vad.detect(AUDIO)
    assert len(calls) == 2


def test_a_slow_voice_check_does_not_block_other_requests(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.state.runtime = FakeRuntime()

    real_verify = VoiceVerifyService.verify

    def slow_verify(*args):
        time.sleep(1.0)  # model work: seconds for a long clip
        return real_verify(*args)

    monkeypatch.setattr(VoiceVerifyService, "verify", slow_verify)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            done = {}

            async def verify():
                await client.post("/voice/verify", data={"examid": "EXAM_001", "emailid": "a@example.com"},
                                  files={"voice": ("clip.wav", CLIP, "audio/wav")})
                done["verify"] = time.perf_counter()

            async def status():
                await asyncio.sleep(0.1)  # asked while the voice check is running
                r = await client.get("/voice/enrollment", params={"emailid": "a@example.com", "examid": "EXAM_001"})
                assert r.status_code == 200
                done["status"] = time.perf_counter()

            await asyncio.gather(verify(), status())
            return done

    done = asyncio.run(scenario())
    assert done["status"] < done["verify"] - 0.5  # answered long before the voice check finished
