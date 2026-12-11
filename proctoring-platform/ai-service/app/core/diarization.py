from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from app.core.device import resolve_device
from app.core.errors import TransientEventError
from app.core.result_cache import ResultCache, audio_key
from app.utils.audio_utils import SAMPLE_RATE, slice_spans

log = logging.getLogger(__name__)
GRID_SECONDS = 0.01  # every speech mask is built on this 10 ms grid


@dataclass(frozen=True)
class DiarizationConfig:
    model: str = "data/diarization-3.1.yaml"
    revision: str = ""
    cache_dir: Path | None = None
    offline: bool = False
    threads: int = 4
    device: str = "auto"  # AI_DEVICE: auto (GPU when available) / cuda / cpu
    min_speaker_seconds: float = 0.35  # retain brief second-speaker activity
    # A speaker needs this much speech while nobody else talks (0: off). segmentation-3.0 often reports one voice as
    # "two people at once": a phantom second speaker whose speech lies entirely inside the real one's. Off by default:
    # a quiet background voice also never speaks alone (synthetic test: caught 70% -> 0% at 0.35 s). Enrollment
    # turns it on per call (diarize(min_exclusive_seconds=...)).
    min_exclusive_seconds: float = 0.0
    min_turn_seconds: float = 0.15
    merge_gap_seconds: float = 0.25  # close only very short pauses within one speaker track
    min_overlap_seconds: float = 0.2


@dataclass
class SpeakerInfo:
    label: str
    speech_seconds: float
    exclusive_seconds: float
    rms_dbfs: float | None  # level of the speaker's exclusive speech (None if there is none)
    exclusive: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"speaker": self.label, "speechSeconds": round(self.speech_seconds, 2),
                "exclusiveSeconds": round(self.exclusive_seconds, 2),
                "rmsDbfs": None if self.rms_dbfs is None else round(self.rms_dbfs, 1)}


@dataclass
class DiarizationResult:
    turns: list[tuple[float, float, str]]
    overlaps: list[tuple[float, float]]
    speakers: list[SpeakerInfo]
    # pyannote-derived VAD (shadow signal, compared with Silero; gates nothing): every moment any speaker is active,
    # before per-speaker filtering, with the same gap closing / short-piece dropping as the speaker turns.
    speech_segments: list[tuple[float, float]] = field(default_factory=list)

    @property
    def speech_seconds(self) -> float:
        return round(sum(e - s for s, e in self.speech_segments), 3)

    @property
    def speaker_count(self) -> int:
        return len(self.speakers)

    @property
    def overlap_seconds(self) -> float:
        return round(sum(e - s for s, e in self.overlaps), 3)


class DiarizationModel:
    def __init__(self, config: DiarizationConfig, token: str | None = None):
        self.config = config
        self._token = token
        self._pipeline = None
        self._lock = threading.RLock()
        self._cache = ResultCache()  # raw speaker turns of recent clips (the upload and /voice/verify share them)
        self.device: str | None = None  # where the pipeline runs once loaded: "cuda" or "cpu"
        model_name = Path(config.model).stem if Path(config.model).suffix else config.model.split("/")[-1]
        revision = config.revision[:8] if config.revision else "config"
        self.model_id = f"{model_name}@{revision}"

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        if self.config.cache_dir is not None:
            os.environ.setdefault("HF_HOME", str(self.config.cache_dir))
        if self.config.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from pyannote.audio import Pipeline

        torch.set_num_threads(max(1, self.config.threads))
        model_path = Path(self.config.model)
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[2] / model_path
        if model_path.is_file():
            pipeline = Pipeline.from_pretrained(str(model_path), token=self._token)
        else:
            pipeline = Pipeline.from_pretrained(self.config.model, token=self._token,
                                                revision=self.config.revision or None)
        if pipeline is None:
            raise RuntimeError("diarization model could not be loaded "
                               "(gated model: accept its conditions and set HF_TOKEN)")
        self.device = resolve_device(self.config.device)
        pipeline.to(torch.device(self.device))
        self._pipeline = pipeline
        self._token = None
        log.info("Diarization model loaded", extra={
            "model": self.config.model, "revision": self.config.revision or "local-config",
            "offline": self.config.offline, "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None})

    def run(self, samples: np.ndarray):
        """The pyannote pipeline's raw output for one clip (speaker_diarization, exclusive_speaker_diarization)."""
        if self._pipeline is None:
            raise TransientEventError("diarization model is not loaded")
        import torch

        file = {"waveform": torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0),
                "sample_rate": SAMPLE_RATE, "uri": "clip"}
        try:
            with self._lock, torch.inference_mode():
                try:
                    return self._pipeline(file)
                except torch.cuda.OutOfMemoryError:
                    if self.device != "cuda":
                        raise
                    return self._run_on_cpu(file, torch)
        except Exception as exc:  # inference failure: retried by the worker, never guessed
            raise TransientEventError(f"diarization failed ({type(exc).__name__})") from exc

    def _run_on_cpu(self, file: dict, torch):
        """A clip too long for the GPU's memory is diarized on the CPU; the pipeline then goes back to the GPU."""
        log.warning("GPU out of memory: diarizing this clip on the CPU",
                    extra={"clipSeconds": round(file["waveform"].shape[-1] / SAMPLE_RATE, 1)})
        torch.cuda.empty_cache()
        self._pipeline.to(torch.device("cpu"))
        try:
            return self._pipeline(file)
        finally:
            self._pipeline.to(torch.device("cuda"))

    def raw_turns(self, samples: np.ndarray) -> dict[str, list[tuple[float, float]]]:
        """pyannote's speaker turns {label: [(start, end)]}, computed once per distinct clip (see ResultCache)."""
        key = audio_key(samples)
        with self._lock:  # held across the cache check, so a clip arriving twice at once is diarized once
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            annotation = self.run(samples).speaker_diarization
            turns = {label: [(seg.start, seg.end) for seg in annotation.label_timeline(label)]
                     for label in annotation.labels()}
            self._cache.put(key, turns)
            return turns

    def diarize(self, samples: np.ndarray, min_exclusive_seconds: float | None = None) -> DiarizationResult:
        turns = self.raw_turns(samples)  # the post-processing below is cheap and depends on the caller's settings
        cfg = self.config if min_exclusive_seconds is None else replace(self.config,
                                                                        min_exclusive_seconds=min_exclusive_seconds)
        return postprocess_turns(turns, len(samples) / SAMPLE_RATE, samples, cfg)

    def _from_turns(self, raw: dict[str, list[tuple[float, float]]], duration: float,
                    samples: np.ndarray) -> DiarizationResult:
        return postprocess_turns(raw, duration, samples, self.config)


def postprocess_turns(raw: dict[str, list[tuple[float, float]]], duration: float, samples: np.ndarray,
                      cfg: DiarizationConfig) -> DiarizationResult:
    """Raw speaker turns {label: [(start, end)]} -> the service's DiarizationResult (minimum speaker time, gap
    merging, minimum overlap). Shared by every diarization backend so their outputs are judged the same way."""
    n_grid = _grid_size(duration)
    any_speech = _mask([span for spans in raw.values() for span in spans], n_grid)
    raw_masks = [_mask(spans, n_grid) for spans in raw.values()]
    raw_overlap_seconds = float((np.sum(raw_masks, axis=0) >= 2).sum() * GRID_SECONDS) if raw_masks else 0.0
    per_speaker = {label: _segments(_mask(spans, n_grid), duration, cfg) for label, spans in raw.items()}
    per_speaker = {k: v for k, v in per_speaker.items()
                   if v and sum(e - s for s, e in v) >= cfg.min_speaker_seconds}
    phantoms = _drop_phantom_speakers(per_speaker, n_grid, cfg)
    order = sorted(per_speaker, key=lambda k: per_speaker[k][0][0])  # anonymous labels by first appearance
    names = {key: f"S{i + 1}" for i, key in enumerate(order)}
    turns = sorted((s, e, names[k]) for k, segs in per_speaker.items() for s, e in segs)

    masks = {key: _mask(per_speaker[key], n_grid) for key in order}
    overlap_mask = np.sum(list(masks.values()), axis=0) >= 2 if masks else np.zeros(n_grid, dtype=bool)
    overlaps = [(s, e) for s, e in _segments(overlap_mask, duration, cfg) if e - s >= cfg.min_overlap_seconds]
    log.debug("Diarization post-processing", extra={
        "rawSpeakerCount": len(raw), "retainedSpeakerCount": len(order), "phantomSpeakersDropped": phantoms,
        "rawOverlapSeconds": round(raw_overlap_seconds, 3),
        "retainedOverlapSeconds": round(sum(e - s for s, e in overlaps), 3),
    })

    speakers = [_speaker_info(names[key], masks[key], _segments(masks[key] & ~overlap_mask, duration, cfg), samples)
                for key in order]
    return DiarizationResult(turns=turns, overlaps=overlaps, speakers=speakers,
                             speech_segments=_segments(any_speech, duration, cfg))


def _drop_phantom_speakers(per_speaker: dict[str, list[tuple[float, float]]], n_grid: int,
                           cfg: DiarizationConfig) -> int:
    """Removes, one at a time, the speaker with the least speech of its own while that is under
    min_exclusive_seconds (its overlap goes with it). The last speaker is always kept. Returns how many were dropped."""
    dropped = 0
    while len(per_speaker) > 1:
        masks = {k: _mask(v, n_grid) for k, v in per_speaker.items()}
        alone = np.sum(list(masks.values()), axis=0) == 1
        exclusive = {k: float((m & alone).sum() * GRID_SECONDS) for k, m in masks.items()}
        weakest = min(exclusive, key=exclusive.get)
        if exclusive[weakest] >= cfg.min_exclusive_seconds:
            break
        del per_speaker[weakest]
        dropped += 1
    return dropped


def _grid_size(duration: float) -> int:
    return max(1, int(np.ceil(duration / GRID_SECONDS)))


def _mask(spans, n_grid: int) -> np.ndarray:
    mask = np.zeros(n_grid, dtype=bool)
    for s, e in spans:
        mask[max(0, int(s / GRID_SECONDS)):min(n_grid, int(np.ceil(e / GRID_SECONDS)))] = True
    return mask


def _segments(mask: np.ndarray, duration: float, cfg: DiarizationConfig) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    for s, e in zip(idx[0::2], idx[1::2]):
        start, end = s * GRID_SECONDS, min(e * GRID_SECONDS, duration)
        if out and start - out[-1][1] < cfg.merge_gap_seconds:
            out[-1][1] = end
        else:
            out.append([start, end])
    return [(round(s, 3), round(e, 3)) for s, e in out if e - s >= cfg.min_turn_seconds]


def _speaker_info(label: str, mask: np.ndarray, exclusive: list[tuple[float, float]],
                  samples: np.ndarray) -> SpeakerInfo:
    audio = slice_spans(samples, exclusive)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if len(audio) else 0.0
    return SpeakerInfo(
        label=label, speech_seconds=float(mask.sum() * GRID_SECONDS),
        exclusive_seconds=float(sum(e - s for s, e in exclusive)),
        rms_dbfs=None if len(audio) == 0 else (-120.0 if rms <= 1e-6 else 20 * float(np.log10(rms))),
        exclusive=exclusive)
