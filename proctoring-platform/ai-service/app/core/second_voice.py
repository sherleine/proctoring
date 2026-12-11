"""Second opinion on "is more than one person speaking?", used by /voice/verify before a clip is called a match.

Backend: sherpa-onnx with the pyannote segmentation-3.0 model exported to ONNX (MIT). On real labelled exam clips it
heard a second voice in 21 of 38 multi-voice clips where the main pyannote pipeline heard 12 (and it heard every one
of those 12), at about a tenth of the cost (docs/evaluation/speaker-models.md, section 10). It also raises more false
alarms, so its finding only turns a match into "inconclusive" (Invalid, labelled apart from a mismatch).

Clips of 10 s or less fit in one segmentation window, so sherpa-onnx skips clustering and the embedding model (the
service's speaker model file) has no effect on them; it is only needed for longer uploads.

This is optional: if the model is missing, fails to load or fails on a clip, verification carries on without it.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

from app.core.diarization import DiarizationConfig, DiarizationResult, postprocess_turns
from app.utils.audio_utils import SAMPLE_RATE

log = logging.getLogger(__name__)


class SecondVoiceDetector:
    def __init__(self, segmentation_path: Path, embedding_path: Path, config: DiarizationConfig, num_threads: int = 2):
        self.segmentation_path = Path(segmentation_path)
        self.embedding_path = Path(embedding_path)
        self.config = config  # the service's diarization post-processing (minimum speaker time, overlap, ...)
        self.num_threads = num_threads
        self._sd = None
        self._lock = threading.Lock()
        self.model_id = f"sherpa-segmentation-3.0:{self.segmentation_path.name}"

    @property
    def loaded(self) -> bool:
        return self._sd is not None

    def load(self) -> None:
        import sherpa_onnx as so

        for path in (self.segmentation_path, self.embedding_path):
            if not path.is_file():
                raise FileNotFoundError(f"{path.name} is missing (run scripts/fetch_models.py)")
        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(self.segmentation_path)),
                num_threads=self.num_threads),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=str(self.embedding_path), num_threads=self.num_threads),
            clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.5),
            min_duration_on=0.2, min_duration_off=0.25)
        if not config.validate():
            raise RuntimeError("invalid second-voice detector configuration")
        self._sd = so.OfflineSpeakerDiarization(config)
        digest = hashlib.sha256(self.segmentation_path.read_bytes()).hexdigest()
        self.model_id = f"sherpa-segmentation-3.0:sha256-{digest[:12]}"
        log.info("Second-voice detector loaded", extra={"model": self.model_id, "device": "cpu"})

    def diarize(self, samples: np.ndarray) -> DiarizationResult | None:
        """The clip's voices after the service's post-processing; None if the detector is unavailable or failed."""
        if self._sd is None:
            return None
        try:
            with self._lock:
                segments = self._sd.process(np.ascontiguousarray(samples, dtype=np.float32)).sort_by_start_time()
        except Exception:  # a second opinion must never break verification
            log.warning("Second-voice detector failed on a clip; verification continues without it", exc_info=True)
            return None
        raw: dict[str, list[tuple[float, float]]] = {}
        for seg in segments:
            raw.setdefault(f"S{seg.speaker}", []).append((seg.start, seg.end))
        return postprocess_turns(raw, len(samples) / SAMPLE_RATE, samples, self.config)
