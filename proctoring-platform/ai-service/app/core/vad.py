import logging
import threading
import warnings
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from app.core.errors import TransientEventError
from app.core.result_cache import ResultCache, audio_key
from app.utils.audio_utils import SAMPLE_RATE

log = logging.getLogger(__name__)
MIN_SPEECH_SECONDS = 0.25


@dataclass(frozen=True)
class VadResult:
    segments: list[tuple[float, float]]
    speech_seconds: float
    speech_ratio: float
    max_probability: float
    mean_speech_probability: float | None
    threshold: float

    @property
    def verified(self) -> bool:
        return self.speech_seconds >= MIN_SPEECH_SECONDS


class VadModel:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self._model = None
        self._lock = threading.RLock()
        self._cache = ResultCache()
        self.model_id = f"silero-vad-{version('silero-vad')}"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self._model = load_silero_vad()
        log.info("VAD model loaded", extra={"model": self.model_id, "device": "cpu", "threshold": self.threshold})

    def detect(self, samples: np.ndarray) -> VadResult:
        if self._model is None:
            raise TransientEventError("VAD model is not loaded")
        key = audio_key(samples, self.threshold)
        with self._lock:  # held across the cache check so concurrent copies of a clip are analysed once
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            result = self._detect(samples)
            self._cache.put(key, result)
            return result

    def _detect(self, samples: np.ndarray) -> VadResult:
        import torch
        from silero_vad.utils_vad import get_speech_timestamps_from_probs

        try:
            with self._lock, torch.inference_mode():
                audio = torch.from_numpy(samples)
                probabilities = self._model.audio_forward(audio, SAMPLE_RATE).squeeze(0).numpy()
                self._model.reset_states()
                # One forward pass; get_speech_timestamps() would run the model a second time per chunk.
                stamps = get_speech_timestamps_from_probs(probabilities.tolist(), threshold=self.threshold,
                                                          sampling_rate=SAMPLE_RATE, min_speech_duration_ms=250,
                                                          min_silence_duration_ms=300, speech_pad_ms=30,
                                                          audio_length_samples=len(samples))
        except Exception as exc:
            raise TransientEventError(f"VAD inference failed ({type(exc).__name__})") from exc

        duration = len(samples) / SAMPLE_RATE
        segments = [(round(s["start"] / SAMPLE_RATE, 3), round(min(s["end"] / SAMPLE_RATE, duration), 3)) for s in stamps]
        speech = round(sum(e - s for s, e in segments), 3)
        window = 512 / SAMPLE_RATE
        inside = [p for i, p in enumerate(probabilities)
                  if any(s <= i * window < e for s, e in segments)]
        return VadResult(
            segments=segments,
            speech_seconds=speech,
            speech_ratio=round(min(1.0, speech / duration), 3) if duration else 0.0,
            max_probability=round(float(probabilities.max()), 3) if probabilities.size else 0.0,
            mean_speech_probability=round(float(np.mean(inside)), 3) if inside else None,
            threshold=self.threshold,
        )
