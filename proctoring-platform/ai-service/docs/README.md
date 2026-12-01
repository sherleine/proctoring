# AI service

Audio-only analysis for the proctoring platform: Silero VAD → pyannote diarization → CAM++ voice embeddings.

- **Redis worker:** reads audio events from `REDIS_EVENTS_STREAM`, analyses each saved clip, and publishes an
  `analysis-result.v1` message, which includes the Tier 1 observations.
- **`POST /voice/verify`:** the exam page sends each clip here. The first clean single-voice recording for an email
  becomes its reference voice. Every later recording is compared with that reference.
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

## Layout

```text
main.py                  entry point: FastAPI app, Runtime (models, Redis client, worker threads)
app/
  __init__.py            main router (includes every feature router); pyannote telemetry off
  config.py              settings from environment variables / .env
  api/                   HTTP routers: health.py, voice_verify.py
  schemas/               response models and stream-contract validation (data/contracts)
  services/              feature logic
    ProcessingPipelineService.py   one clip: VAD -> diarization -> voices -> observations (worker path)
    DetectionRulesService.py       Tier 1 rules: speaker roles, distinct voices, observations
    FindingsService.py             clip-level findings (speech present, clipped / very quiet audio)
    EventWorkerService.py          Redis Streams consumer: retries, dead-lettering, result publishing
    VoiceVerifyService.py          POST /voice/verify: enrollment + verification decisions
    VoiceReferenceStoreService.py  reference voice and recent clips per email (Redis)
  clients/               redis_client.py (one shared connection), audio_store_client.py (shared audio files)
  core/                  models shared by several services: vad.py, diarization.py, speaker_embedding.py;
                         errors.py, logging.py
  utils/                 stateless helpers: audio_utils.py (WAV decoding, levels, ffmpeg conversion), time_utils.py
data/contracts/          JSON Schemas of the stream messages (copy of docs/contracts/schemas in the repository)
scripts/                 fetch_models.py, diagnose_voice.py (read-only voice diagnostic)
tests/                   pytest suite; fakes.py holds the in-memory Redis and the WAV encoder
```

Dependencies point downwards only. `api` uses `services` and `schemas`. `services` use `schemas`, `clients`, `core`
and `utils`. `clients`, `core` and `utils` never import a higher layer. `tests/test_app.py` enforces this.

## Data protection

Voice embeddings are biometric data:

- **Reference voices:** `voice_ref:{email}` in Redis, with a sliding TTL set by `VOICE_REFERENCE_TTL_SECONDS`.
- **Recent clips:** `voice_recent:{email}`, kept for `VOICE_RECENT_WINDOW_SECONDS`.
- **Logs:** never contain audio or embeddings.
- **`scripts/diagnose_voice.py`:** writes embeddings to the folder given by `--out`. Keep that folder private and
  delete it after use. `.gitignore` excludes `diagnostics/`, `*.npz` and `voice_diagnostic.json`.
