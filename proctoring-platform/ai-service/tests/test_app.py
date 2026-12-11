import ast
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SERVICE_ROOT = Path(__file__).resolve().parents[1]
APP = SERVICE_ROOT / "app"
MODULES = sorted(".".join(p.relative_to(SERVICE_ROOT).with_suffix("").parts).removesuffix(".__init__")
                 for p in APP.rglob("*.py"))
# What each layer may import. schemas are shared models (used by api and services); clients, core and utils are
# the bottom layer and may use each other (e.g. utils raise the shared errors of core.errors).
BOTTOM = {"clients", "core", "utils"}
ALLOWED = {"api": {"api", "schemas", "services", "core", "utils"},
           "services": {"services", "schemas"} | BOTTOM,
           "schemas": {"schemas", "core", "utils"},
           **{layer: BOTTOM for layer in BOTTOM}}


def _app_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app."):
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names |= {a.name for a in node.names if a.name.startswith("app.")}
    return names


@pytest.mark.parametrize("module", MODULES)
def test_every_module_imports_on_its_own(module):
    result = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=SERVICE_ROOT, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]


def test_layers_only_import_downwards():
    offenders = []
    for path in APP.rglob("*.py"):
        layer = path.relative_to(APP).parts[0]
        if layer not in ALLOWED:
            continue
        for name in _app_imports(path):
            target = name.split(".")[1]
            if target in ALLOWED and target not in ALLOWED[layer]:
                offenders.append(f"{path.relative_to(SERVICE_ROOT)} imports {name}")
    assert offenders == []


def test_no_private_names_are_imported_across_modules():
    offenders = []
    for path in [*APP.rglob("*.py"), SERVICE_ROOT / "main.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("app"):
                offenders += [f"{path.name}: {a.name}" for a in node.names if a.name.startswith("_")]
    assert offenders == []


def test_routes_are_registered():
    import main

    paths = main.app.openapi()["paths"]
    assert {path: set(ops) for path, ops in paths.items()} == {
        "/health/live": {"get"}, "/health/ready": {"get"}, "/voice/enroll": {"post"}, "/voice/enrollment": {"get"},
        "/voice/verify": {"post"}}
    assert TestClient(main.app).get("/health/live").json() == {"status": "live"}  # no lifespan: no models loaded


def test_settings_defaults_and_paths_do_not_depend_on_the_working_directory(monkeypatch, tmp_path):
    from app.config import Settings

    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None)
    assert settings.audio_root.is_absolute() and settings.speaker_model_file.is_absolute()
    assert settings.hf_home_dir == (SERVICE_ROOT / "models/hf").resolve()
    assert settings.diarization_model == "data/diarization-3.1.yaml" and settings.swagger_docs_enabled is False


def test_settings_keep_their_environment_variable_names(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("DEBUG_ANALYZE_ENDPOINT_ENABLED", "true")
    monkeypatch.setenv("DIARIZATION_MIN_TURN_SECONDS", "0.3")
    monkeypatch.setenv("SPEAKER_SAME_THRESHOLD", "0.5")
    settings = Settings(_env_file=None)
    assert settings.swagger_docs_enabled is True and settings.diarization_min_turn_seconds == 0.3
    assert settings.speaker_same_threshold == 0.5


def test_contract_schemas_are_found_from_the_module_location():
    from app.schemas.ContractSchema import ANALYSIS_RESULT, CONTRACTS_DIR

    assert CONTRACTS_DIR == SERVICE_ROOT / "data" / "contracts" and (CONTRACTS_DIR / ANALYSIS_RESULT).is_file()


def test_runtime_builds_every_model_and_client_once():
    from app.clients.audio_store_client import AudioStore
    from app.clients.redis_client import get_redis_streams
    from app.config import get_settings
    from app.core.diarization import DiarizationModel
    from app.core.second_voice import SecondVoiceDetector
    from app.core.speaker_embedding import SpeakerEmbeddingModel
    from app.core.vad import VadModel
    from app.runtime import Runtime

    runtime = Runtime(get_settings())  # builds the objects; weights load only in runtime.start()
    assert isinstance(runtime.second_voice, SecondVoiceDetector) and not runtime.second_voice.loaded
    assert isinstance(runtime.vad, VadModel) and not runtime.vad.loaded
    assert isinstance(runtime.speaker, SpeakerEmbeddingModel) and isinstance(runtime.diarizer, DiarizationModel)
    assert isinstance(runtime.store, AudioStore)
    assert runtime.streams is get_redis_streams()  # one Redis client per process
    assert runtime.voice_reference_store.client is runtime.streams.client
    assert runtime.voice_reference_store.ttl_seconds == 86400  # fixed per-exam TTL (24 h default)
    assert runtime.enrollment.min_voice_seconds == 12.0 and runtime.enrollment.max_clipped_ratio == 0.01
    assert runtime.consistency.min_median == 0.19
    assert runtime.pipeline.vad is runtime.vad and runtime.pipeline.diarizer is runtime.diarizer


SHARED_CONTRACTS = SERVICE_ROOT.parent / "docs" / "contracts" / "schemas"


@pytest.mark.skipif(not SHARED_CONTRACTS.is_dir(), reason="shared contracts folder not present (service copied alone)")
def test_contract_copies_match_the_shared_schemas():
    # The service validates messages against its own copy (data/contracts). A stale copy rejected a 33 s clip as
    # "greater than the maximum of 30" after the shared schema had dropped that limit.
    from app.schemas.ContractSchema import CONTRACTS_DIR

    stale = [p.name for p in CONTRACTS_DIR.glob("*.json")
             if (SHARED_CONTRACTS / p.name).read_bytes() != p.read_bytes()]
    assert stale == [], f"copy docs/contracts/schemas/{stale} into ai-service/data/contracts"


def test_clips_have_no_length_limit_in_the_contract():
    from app.schemas.ContractSchema import CONTRACTS_DIR
    import json

    duration = json.loads((CONTRACTS_DIR / "audio-event-metadata.v1.json").read_text(encoding="utf-8"))[
        "properties"]["durationSeconds"]
    assert "maximum" not in duration and duration["exclusiveMinimum"] == 0
