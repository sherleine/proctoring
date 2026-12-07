from types import SimpleNamespace

from app.services import HealthService


def _model(loaded=True, model_id="m"):
    return SimpleNamespace(loaded=loaded, model_id=model_id)


def _runtime(redis_ok=True, store_ok=True, vad=None, speaker="default", diarizer="default", model_error=None):
    return SimpleNamespace(
        streams=SimpleNamespace(ping=lambda: redis_ok), store=SimpleNamespace(is_available=lambda: store_ok),
        vad=vad or _model(model_id="vad"), speaker=_model(model_id="spk") if speaker == "default" else speaker,
        diarizer=_model(model_id="dia") if diarizer == "default" else diarizer,
        workers=[SimpleNamespace(state="running")], model_error=model_error)


def test_ready_when_every_dependency_is_up():
    is_ready, body = HealthService.readiness(_runtime())
    assert is_ready and body["status"] == "ready"
    assert body["models"] == {"vad": "vad", "speaker": "spk", "diarization": "dia"}
    assert "reason" not in body


def test_disabled_models_do_not_block_readiness():
    is_ready, body = HealthService.readiness(_runtime(speaker=None, diarizer=None))
    assert is_ready
    assert body["checks"]["speakerModel"] == body["checks"]["diarizationModel"] == "disabled"


def test_not_ready_while_a_model_loads_or_redis_is_down():
    is_ready, body = HealthService.readiness(_runtime(diarizer=_model(loaded=False)))
    assert not is_ready and body["checks"]["diarizationModel"] == "loading"
    is_ready, body = HealthService.readiness(_runtime(redis_ok=False))
    assert not is_ready and body["status"] == "not-ready" and body["checks"]["redis"] == "unreachable"


def test_a_failed_model_load_is_reported_with_its_reason():
    is_ready, body = HealthService.readiness(_runtime(vad=_model(loaded=False), model_error="Model loading failed"))
    assert not is_ready
    assert body["checks"]["vadModel"] == "failed" and body["reason"] == "Model loading failed"
