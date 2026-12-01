"""Small stateless audio helpers: WAV decoding, levels for float32 audio in [-1, 1], and upload conversion to
16 kHz mono WAV."""
import io
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.errors import PermanentEventError

SAMPLE_RATE = 16_000  # every model and the stored WAV files use 16 kHz mono

SILENCE_FLOOR_DBFS = -120.0  # reported instead of -infinity for digital silence (JSON has no infinity)
QUIET_PEAK_DBFS = -30.0  # quieter recordings are amplified (in memory only) before the models see them
MAX_GAIN_DB = 30.0  # never amplify more than this, so background noise is not blown up


@dataclass(frozen=True)
class LoadedAudio:
    samples: np.ndarray
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def decode_wav(data: bytes) -> LoadedAudio:
    """Validates the format (WAV, 16 kHz, mono, 16-bit PCM) and returns float32 samples."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.format != "WAV" or f.subtype != "PCM_16":
                raise PermanentEventError("INVALID_AUDIO", f"Expected 16-bit PCM WAV, got {f.format}/{f.subtype}")
            if f.samplerate != SAMPLE_RATE or f.channels != 1:
                raise PermanentEventError("INVALID_AUDIO", f"Expected 16 kHz mono, got {f.samplerate} Hz / {f.channels} channels")
            samples = f.read(dtype="float32", always_2d=False)
    except PermanentEventError:
        raise
    except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
        raise PermanentEventError("INVALID_AUDIO", "The file is not a readable WAV") from exc
    if samples.size == 0:
        raise PermanentEventError("EMPTY_AUDIO", "The WAV contains no samples")
    if not np.all(np.isfinite(samples)):
        raise PermanentEventError("INVALID_AUDIO", "The WAV contains invalid sample values")
    return LoadedAudio(samples=np.ascontiguousarray(samples, dtype=np.float32), sample_rate=SAMPLE_RATE)


def to_dbfs(amplitude: float) -> float:
    if amplitude <= 0:
        return SILENCE_FLOOR_DBFS
    return max(SILENCE_FLOOR_DBFS, round(20 * math.log10(amplitude), 1))


def peak_dbfs(samples: np.ndarray) -> float:
    return to_dbfs(float(np.max(np.abs(samples)))) if samples.size else SILENCE_FLOOR_DBFS


def rms_dbfs(samples: np.ndarray) -> float:
    return to_dbfs(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))) if samples.size else SILENCE_FLOOR_DBFS


def slice_spans(samples: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """The samples inside the given (start, end) second spans, joined; empty when there are none."""
    pieces = [samples[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)] for a, b in spans]
    return np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)


def clipped_ratio(samples: np.ndarray, limit: float = 0.999) -> float:
    return float(np.mean(np.abs(samples) >= limit)) if samples.size else 0.0


def normalize_quiet(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns (samples for the models, applied gain in dB). Audio at a normal level is returned unchanged;
    only quiet audio is raised to a -3 dBFS peak, by at most MAX_GAIN_DB. Digital silence is left alone."""
    peak = peak_dbfs(samples)
    if peak <= SILENCE_FLOOR_DBFS or peak >= QUIET_PEAK_DBFS:
        return samples, 0.0
    gain_db = min(MAX_GAIN_DB, -3.0 - peak)
    return (samples * (10 ** (gain_db / 20))).astype(np.float32), round(gain_db, 1)


def needs_conversion(data: bytes, filename: str) -> bool:
    """True unless the upload already is a 16 kHz mono PCM16 .wav."""
    if Path(filename or "").suffix.lower() != ".wav":
        return True
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        return True
    return info.samplerate != SAMPLE_RATE or info.channels != 1 or info.subtype != "PCM_16"


def to_16k_mono_wav(data: bytes, filename: str) -> bytes:
    """ffmpeg converts whatever was uploaded (wav of any rate/channels, mp3, m4a, ogg, webm ...) into 16 kHz mono
    PCM16 WAV. Only the audio stream is kept: any video/subtitle/data stream in a container is dropped (-vn -sn -dn)
    and never decoded. Raises FileNotFoundError when ffmpeg is not on PATH, ValueError when there is no audio."""
    suffix = Path(filename or "").suffix or ".bin"
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / f"input{suffix}", Path(tmp) / "output.wav"
        src.write_bytes(data)
        try:
            subprocess.run(["ffmpeg", "-y", "-i", str(src), "-vn", "-sn", "-dn", "-acodec", "pcm_s16le",
                            "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "wav", str(dst)],
                           check=True, capture_output=True, timeout=120)
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode(errors="replace")[-500:] if exc.stderr else str(exc)
            raise ValueError(f"Could not decode audio from the uploaded file: {detail}") from exc
        return dst.read_bytes()
