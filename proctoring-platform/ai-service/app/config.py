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

    # Swagger at /docs. The variable keeps its original name so existing .env files still work.
    swagger_docs_enabled: bool = Field(False, alias="DEBUG_ANALYZE_ENDPOINT_ENABLED")

    # Browser origins allowed to call the AI service directly (the exam page calls /voice/*). Comma-separated.
    cors_origins: str = Field("http://localhost:5173", alias="CORS_ORIGINS")

    # How long an enrolled reference voice is kept in Redis, fixed at enrollment (verification does not extend it).
    # A reference belongs to one exam; the candidate enrolls again before every exam.
    voice_reference_ttl_seconds: int = Field(24 * 3600, alias="VOICE_REFERENCE_TTL_SECONDS", gt=0)
    # POST /voice/enroll: single-voice speech needed for a reference, and the clipped share above which it is rejected
    voice_enroll_min_voice_seconds: float = Field(12.0, alias="VOICE_ENROLL_MIN_VOICE_SECONDS", gt=0)
    # Second-voice check from the consistency of the voice's 1.5 s pieces (-1 disables it)
    # 0.19: no single-voice clip of the labelled real sessions fell below it (0.23 sent 3 of 45 to review)
    voice_consistency_min: float = Field(0.19, alias="VOICE_CONSISTENCY_MIN", ge=-1, le=1)
    voice_enroll_max_clipped_ratio: float = Field(0.01, alias="VOICE_ENROLL_MAX_CLIPPED_RATIO", ge=0, le=1)
    # /voice/enroll ignores a second speaker with less speech of its own than this (a phantom "overlap"); 0: off
    voice_enroll_min_exclusive_seconds: float = Field(0.35, alias="VOICE_ENROLL_MIN_EXCLUSIVE_SECONDS", ge=0)
    # How long the voices of a candidate's recent clips are kept, so a short clip can be judged with them.
    voice_recent_window_seconds: int = Field(300, alias="VOICE_RECENT_WINDOW_SECONDS", gt=0)

    speaker_enabled: bool = Field(True, alias="SPEAKER_ENABLED")
    speaker_model_path: Path = Field(Path("models/speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"),
                                     alias="SPEAKER_MODEL_PATH")
    speaker_same_threshold: float = Field(0.37, alias="SPEAKER_SAME_THRESHOLD", ge=-1, le=1)
    speaker_different_threshold: float = Field(0.3188, alias="SPEAKER_DIFFERENT_THRESHOLD", ge=-1, le=1)
    # /voice/verify: a voice shorter than this is never declared a mismatch (too noisy), only a match or inconclusive
    speaker_confident_voice_seconds: float = Field(3.0, alias="SPEAKER_CONFIDENT_VOICE_SECONDS", gt=0)
    speaker_min_segment_seconds: float = Field(1.5, alias="SPEAKER_MIN_SEGMENT_SECONDS", gt=0)
    speaker_threads: int = Field(2, alias="SPEAKER_THREADS", ge=1, le=8)

    # /voice/verify: second opinion on "more than one voice" (sherpa-onnx + segmentation-3.0 ONNX) before a match;
    # it can only turn a match into "inconclusive" (Invalid). Optional: if the model is missing it is skipped.
    second_voice_enabled: bool = Field(True, alias="SECOND_VOICE_ENABLED")
    second_voice_model_path: Path = Field(Path("models/diarization/sherpa-onnx-pyannote-segmentation-3-0.onnx"),
                                          alias="SECOND_VOICE_MODEL_PATH")

    # Where the diarization model (PyTorch) runs: auto = the GPU when CUDA is available, else the CPU; cuda; cpu.
    # VAD and the speaker models stay on the CPU (small; the speaker model's thresholds were calibrated there).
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
