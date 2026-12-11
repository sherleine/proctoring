"""Everything the service runs: models, Redis client, audio store and worker threads (built once per process),
and the FastAPI lifespan that starts and stops them. main.py only creates the app."""
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.clients.audio_store_client import AudioStore
from app.clients.redis_client import get_redis_streams
from app.config import Settings, get_settings
from app.core.diarization import DiarizationConfig, DiarizationModel
from app.core.logging import configure_logging
from app.core.second_voice import SecondVoiceDetector
from app.core.speaker_embedding import SpeakerEmbeddingModel
from app.core.vad import VadModel
from app.services.DetectionRulesService import RulesConfig, ScoreScale
from app.services.EventWorkerService import EventWorker, default_consumer_name
from app.services.ProcessingPipelineService import ProcessingPipeline
from app.services.VoiceReferenceStoreService import VoiceReferenceStore
from app.services.VoiceVerifyService import ConsistencyConfig, EnrollmentConfig

log = logging.getLogger("app")


class Runtime:

    def __init__(self, settings: Settings):
        self.streams = get_redis_streams()
        self.store = AudioStore(settings.audio_root)
        self.vad = VadModel(settings.vad_threshold)
        self.speaker = SpeakerEmbeddingModel(settings.speaker_model_file, num_threads=settings.speaker_threads) \
            if settings.speaker_enabled else None
        self.diarizer = DiarizationModel(
            DiarizationConfig(model=settings.diarization_model, revision=settings.diarization_revision,
                              cache_dir=settings.hf_home_dir, offline=settings.hf_hub_offline,
                              threads=settings.diarization_threads, device=settings.ai_device,
                              min_speaker_seconds=settings.diarization_min_speaker_seconds,
                              merge_gap_seconds=settings.diarization_merge_gap_seconds,
                              min_overlap_seconds=settings.diarization_min_overlap_seconds,
                              min_turn_seconds=settings.diarization_min_turn_seconds),
            token=settings.hf_token.get_secret_value() if settings.hf_token else None,
        ) if settings.diarization_enabled else None
        # Optional second opinion for /voice/verify; needs the speaker model file (used only for clips over 10 s).
        self.second_voice = SecondVoiceDetector(
            settings.second_voice_model_file, settings.speaker_model_file, self.diarizer.config,
            num_threads=settings.speaker_threads) \
            if settings.second_voice_enabled and self.diarizer is not None and self.speaker is not None else None
        self.rules = RulesConfig(overlap_min_seconds=settings.overlap_min_seconds, multiple_from_overlap=settings.multiple_from_overlap,
                                 background_level_db=settings.background_level_db,
                                 min_voice_seconds=settings.speaker_min_segment_seconds)
        self.scale = ScoreScale(same=settings.speaker_same_threshold, different=settings.speaker_different_threshold,
                                confident_seconds=settings.speaker_confident_voice_seconds)
        self.enrollment = EnrollmentConfig(min_voice_seconds=settings.voice_enroll_min_voice_seconds,
                                           max_clipped_ratio=settings.voice_enroll_max_clipped_ratio,
                                           min_exclusive_seconds=settings.voice_enroll_min_exclusive_seconds)
        self.consistency = ConsistencyConfig(min_median=settings.voice_consistency_min)
        self.voice_reference_store = VoiceReferenceStore(self.streams.client, settings.voice_reference_ttl_seconds,
                                                         settings.voice_recent_window_seconds)
        self.pipeline = ProcessingPipeline(
            self.store, self.vad, self.speaker, self.diarizer, settings.diarization_min_speech_seconds,
            self.rules, self.scale)
        base = settings.consumer_name or default_consumer_name()
        self.workers = [EventWorker(self.streams, self.pipeline,
                                    base if settings.worker_concurrency == 1 else f"{base}-{i + 1}",
                                    settings.max_deliveries)
                        for i in range(settings.worker_concurrency)]
        self.model_error: str | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        threading.Thread(target=self._load_and_run, name="model-loader", daemon=True).start()

    def _load_and_run(self) -> None:
        try:
            self.vad.load()
            if self.speaker:
                self.speaker.load()
            if self.diarizer:
                self.diarizer.load()
        except Exception as exc:  # the API stays up; /health/ready reports the reason
            self.model_error = f"Model loading failed ({type(exc).__name__})"
            log.exception("Model loading failed; the worker will not start")
            return
        if self.second_voice:
            try:
                self.second_voice.load()
            except Exception:  # optional: verification works without it, as before
                log.warning("Second-voice detector not loaded; /voice/verify continues without it", exc_info=True)
                self.second_voice = None
        for worker in self.workers:
            thread = threading.Thread(target=worker.run, args=(self._stop,), name=f"worker-{worker.consumer}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    runtime = Runtime(settings)
    log.info("AI service starting", extra={
        "redis": settings.redis_connection, "redisAuth": settings.redis_password is not None,
        "eventsStream": settings.events_stream, "resultsStream": settings.results_stream,
        "group": settings.consumer_group, "workers": [w.consumer for w in runtime.workers],
        "voiceComparison": settings.speaker_enabled,
        "diarization": settings.diarization_enabled, "aiDevice": settings.ai_device,
        "hfOffline": settings.hf_hub_offline,
        "audioStoreAvailable": runtime.store.is_available(),
        "swaggerDocs": settings.swagger_docs_enabled})
    app.state.runtime = runtime
    runtime.start()
    yield
    runtime.stop()
