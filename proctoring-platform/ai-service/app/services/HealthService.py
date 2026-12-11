def _model_state(runtime, model) -> str:
    if model is None:
        return "disabled"
    return "loaded" if model.loaded else ("failed" if runtime.model_error else "loading")


def readiness(runtime) -> tuple[bool, dict]:
    """Whether the service can process events and answer /voice/*, with the state of each dependency."""
    checks = {
        "redis": "ok" if runtime.streams.ping() else "unreachable",
        "audioStore": "ok" if runtime.store.is_available() else "unavailable",
        "vadModel": _model_state(runtime, runtime.vad),
        "speakerModel": _model_state(runtime, runtime.speaker),
        "diarizationModel": _model_state(runtime, runtime.diarizer),
        "workers": sorted({w.state for w in runtime.workers}),
    }
    is_ready = (checks["redis"] == "ok" and checks["audioStore"] == "ok" and checks["vadModel"] == "loaded"
                and all(checks[m] in ("loaded", "disabled") for m in ("speakerModel", "diarizationModel")))
    body = {
        "status": "ready" if is_ready else "not-ready",
        "checks": checks,
        "models": {"vad": runtime.vad.model_id,
                   "speaker": runtime.speaker.model_id if runtime.speaker else None,
                   "diarization": runtime.diarizer.model_id if runtime.diarizer else None},
        # where each model runs (diarization: "cuda" or "cpu" once loaded, per AI_DEVICE)
        "devices": {"vad": "cpu", "speaker": "cpu",
                    "diarization": getattr(runtime.diarizer, "device", None) if runtime.diarizer else None},
    }
    if runtime.model_error:
        body["reason"] = runtime.model_error
    return is_ready, body
