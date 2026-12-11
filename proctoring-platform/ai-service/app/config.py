from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_ROOT = Path(__file__).resolve().parents[1]


def _from_root(path: Path) -> Path:
    return (path if path.is_absolute() else SERVICE_ROOT / path).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=SERVICE_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    redis_connection: str = Field("localhost:6379", alias="REDIS_CONNECTION")
    redis_password: SecretStr | None = Field(None, alias="REDIS_PASSWORD")
    events_stream: str = Field("proctoring.audio.events.v1", alias="REDIS_EVENTS_STREAM")
    results_stream: str = Field("proctoring.audio.results.v1", alias="REDIS_RESULTS_STREAM")
    dlq_stream: str = Field("proctoring.audio.events.dlq.v1", alias="REDIS_DLQ_STREAM")
    consumer_group: str = Field("ai-audio-processors", alias="REDIS_AI_GROUP")
    stream_max_length: int = Field(100_000, alias="REDIS_STREAM_MAXLEN", ge=0)

    consumer_name: str | None = Field(None, alias="AI_CONSUMER_NAME")
    worker_concurrency: int = Field(1, alias="AI_WORKER_CONCURRENCY", ge=1, le=8)
    max_deliveries: int = Field(3, alias="AI_MAX_DELIVERIES", ge=1, le=20)
    claim_idle_ms: int = Field(60_000, alias="AI_CLAIM_IDLE_MS", ge=1000)

    audio_store_path: Path = Field(Path("../backend/src/Proctoring.Api/data/audio"), alias="AUDIO_STORE_PATH")

    vad_threshold: float = Field(0.5, alias="VAD_THRESHOLD", gt=0, lt=1)

    # Swagger at /docs (legacy variable name kept for existing .env files).
    swagger_docs_enabled: bool = Field(False, alias="DEBUG_ANALYZE_ENDPOINT_ENABLED")

    cors_origins: str = Field("http://localhost:5173", alias="CORS_ORIGINS")

    voice_reference_ttl_seconds: int = Field(24 * 3600, alias="VOICE_REFERENCE_TTL_SECONDS", gt=0)
    voice_enroll_min_voice_seconds: float = Field(12.0, alias="VOICE_ENROLL_MIN_VOICE_SECONDS", gt=0)
    voice_consistency_min: float = Field(0.19, alias="VOICE_CONSISTENCY_MIN", ge=-1, le=1)
    voice_enroll_max_clipped_ratio: float = Field(0.01, alias="VOICE_ENROLL_MAX_CLIPPED_RATIO", ge=0, le=1)
    voice_enroll_min_exclusive_seconds: float = Field(0.35, alias="VOICE_ENROLL_MIN_EXCLUSIVE_SECONDS", ge=0)
    voice_recent_window_seconds: int = Field(300, alias="VOICE_RECENT_WINDOW_SECONDS", gt=0)

    speaker_enabled: bool = Field(True, alias="SPEAKER_ENABLED")
    speaker_model_path: Path = Field(Path("models/speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"),
                                     alias="SPEAKER_MODEL_PATH")
    speaker_same_threshold: float = Field(0.37, alias="SPEAKER_SAME_THRESHOLD", ge=-1, le=1)
    speaker_different_threshold: float = Field(0.3188, alias="SPEAKER_DIFFERENT_THRESHOLD", ge=-1, le=1)
    speaker_confident_voice_seconds: float = Field(3.0, alias="SPEAKER_CONFIDENT_VOICE_SECONDS", gt=0)
    speaker_min_segment_seconds: float = Field(1.5, alias="SPEAKER_MIN_SEGMENT_SECONDS", gt=0)
    speaker_threads: int = Field(2, alias="SPEAKER_THREADS", ge=1, le=8)

    second_voice_enabled: bool = Field(True, alias="SECOND_VOICE_ENABLED")
    second_voice_model_path: Path = Field(Path("models/diarization/sherpa-onnx-pyannote-segmentation-3-0.onnx"),
                                          alias="SECOND_VOICE_MODEL_PATH")

    # Diarization only; VAD and speaker models stay on the CPU, where their thresholds were calibrated.
    ai_device: str = Field("auto", alias="AI_DEVICE", pattern="^(auto|cuda|cpu)$")

    diarization_enabled: bool = Field(True, alias="DIARIZATION_ENABLED")
    diarization_model: str = Field("data/diarization-3.1.yaml", alias="DIARIZATION_MODEL")
    diarization_revision: str = Field("", alias="DIARIZATION_REVISION")
    diarization_min_speech_seconds: float = Field(1.0, alias="DIARIZATION_MIN_SPEECH_SECONDS", ge=0)
    diarization_min_speaker_seconds: float = Field(0.35, alias="DIARIZATION_MIN_SPEAKER_SECONDS", gt=0)
    diarization_merge_gap_seconds: float = Field(0.25, alias="DIARIZATION_MERGE_GAP_SECONDS", ge=0)
    diarization_min_overlap_seconds: float = Field(0.2, alias="DIARIZATION_MIN_OVERLAP_SECONDS", gt=0)
    diarization_min_turn_seconds: float = Field(0.15, alias="DIARIZATION_MIN_TURN_SECONDS", gt=0)
    diarization_threads: int = Field(4, alias="DIARIZATION_THREADS", ge=1, le=16)
    hf_home: Path = Field(Path("models/hf"), alias="HF_HOME")
    hf_hub_offline: bool = Field(False, alias="HF_HUB_OFFLINE")

    overlap_min_seconds: float = Field(0.25, alias="OVERLAP_MIN_SECONDS", gt=0)
    multiple_from_overlap: bool = Field(True, alias="MULTIPLE_FROM_OVERLAP")
    background_level_db: float = Field(10.0, alias="BACKGROUND_LEVEL_DB", gt=0)

    hf_token: SecretStr | None = Field(None, alias="HF_TOKEN")

    log_level: str = Field("INFO", alias="LOG_LEVEL")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def hf_home_dir(self) -> Path:
        return _from_root(self.hf_home)

    @property
    def speaker_model_file(self) -> Path:
        return _from_root(self.speaker_model_path)

    @property
    def second_voice_model_file(self) -> Path:
        return _from_root(self.second_voice_model_path)

    @property
    def audio_root(self) -> Path:
        return _from_root(self.audio_store_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()
