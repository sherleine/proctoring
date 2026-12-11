# AI service

Audio-only analysis for the proctoring platform: Silero VAD → pyannote diarization → CAM++ voice embeddings.

- **Redis worker:** reads audio events from `REDIS_EVENTS_STREAM`, analyses each saved clip, and publishes an
  `analysis-result.v1` message, which includes the Tier 1 observations.
- **`POST /voice/verify`:** the exam page sends each clip here. The first clean single-voice recording for an email
  becomes its reference voice. Every later recording is compared with that reference. `match` is the only Valid
  outcome; `mismatch`, `inconclusive` (not confirmed as the candidate) and `multiple_speakers` are flagged as
  violations; `insufficient_speech` (too short to process) and `no_speech` are neither.
- **`GET /health/live`** and **`GET /health/ready`:** health checks.

## Run

```bash
python -m pip install -r requirements.txt   # Python 3.12
python scripts/fetch_models.py              # CAM++ model file (once)
cp env.example .env                         # then set HF_TOKEN for the first pyannote download
python -m uvicorn main:app --port 8090
python -m pytest                            # tests (no models, Redis or network needed)
```

Models load in a background thread. `/health/live` answers immediately, and `/health/ready` reports 200 once Redis,
the audio store and every model are ready. All settings live in [app/config.py](../app/config.py) and are documented
in [env.example](../env.example). Paths are resolved from the `ai-service` folder, so the service can be started from
any working directory.

### NVIDIA GPU

Diarization (pyannote, the slowest step) runs on the GPU when the CUDA build of PyTorch is installed. Use a separate
environment so the CPU one stays usable; `scripts/run-all.ps1` picks `.venv-gpu` automatically when it exists:

```bash
python -m venv .venv-gpu
.venv-gpu/Scripts/python -m pip install -r requirements-gpu.txt   # CUDA 13.0 build, ~3 GB; driver for CUDA 13+
```

`AI_DEVICE=auto` (default) uses the GPU when available and falls back to the CPU otherwise; `/health/ready` shows
where each model runs under `devices`. VAD and the speaker models stay on the CPU. A clip too long for the GPU's
memory is diarized on the CPU. On an RTX 3050 Laptop (6 GB), a 3-minute clip took 18.6 s in all instead of 59.5 s
on the CPU (diarization 12.6 s instead of 53.6 s), with identical speaker decisions on 40 real clips.

## Layout

```text
main.py                  entry point only: creates the FastAPI app, CORS, mounts app.api_router
pytest.ini               test settings (tests/ only; eval-data/ is never collected)
app/
  __init__.py            api_router (includes every feature router); pyannote telemetry off
  config.py              settings from environment variables / .env
  runtime.py             Runtime: models, Redis client, audio store, worker threads; FastAPI lifespan
  api/                   HTTP routers: health.py, voice_verify.py
  schemas/               request/response models and stream-contract validation (data/contracts)
  services/              feature logic
    ProcessingPipelineService.py   one clip: VAD -> diarization -> voices -> observations (worker path)
    DetectionRulesService.py       Tier 1 rules: speaker roles, distinct voices, observations
    FindingsService.py             clip-level findings (speech present, clipped / very quiet audio)
    EventWorkerService.py          Redis Streams consumer: retries, dead-lettering, result publishing
    VoiceVerifyService.py          POST /voice/enroll, /voice/verify, GET /voice/enrollment: decisions
    VoiceReferenceStoreService.py  reference voice and recent clips per exam and email (Redis)
    HealthService.py               readiness checks for /health/ready
  clients/               redis_client.py (one shared connection), audio_store_client.py (shared audio files)
  core/                  models shared by several services: vad.py, diarization.py, speaker_embedding.py,
                         second_voice.py (second opinion on "more than one voice"); errors.py, logging.py
  utils/                 stateless helpers: audio_utils.py (WAV decoding, levels, ffmpeg conversion), time_utils.py
data/                    diarization-3.1.yaml (pyannote pipeline); contracts/ (JSON Schemas of the stream messages)
docs/                    this README, licences, evaluation/ (model research and results)
scripts/                 run by hand: fetch_models.py, diagnose_voice.py, speaker_eval/ (model evaluation)
tests/                   pytest suite; fakes.py holds the in-memory Redis and the WAV encoder
```

There is no `prompts/` folder: the service uses no LLM.

Dependencies point downwards only. `api` uses `services` and `schemas`. `services` use `schemas`, `clients`, `core`
and `utils`. `clients`, `core` and `utils` never import a higher layer. `tests/test_app.py` enforces this.

## Data protection

Voice embeddings are biometric data:

- **Reference voices:** `voice_ref:{email}` in Redis, with a sliding TTL set by `VOICE_REFERENCE_TTL_SECONDS`.
- **Recent clips:** `voice_recent:{email}`, kept for `VOICE_RECENT_WINDOW_SECONDS`.
- **Logs:** never contain audio or embeddings.
- **`scripts/diagnose_voice.py`:** writes embeddings to the folder given by `--out`. Keep that folder private and
  delete it after use. `.gitignore` excludes `diagnostics/`, `*.npz` and `voice_diagnostic.json`.
