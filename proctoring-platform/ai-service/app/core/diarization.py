"""pyannote speaker diarization -> anonymous speaker turns, overlaps and each speaker's exclusive speech.

Two modes (DIARIZATION_MODE):
- "full" (default): the complete pyannote pipeline - segmentation, then speaker embeddings and clustering - so the
  local speaker labels of different windows are joined by what the voices sound like.
- "segmentation" (legacy, kept for comparison until full mode passes regression): only the segmentation step, with
  local labels joined across windows by when they are active (IoU stitching in _interpret). It can split one voice
  into two "speakers".
Both modes apply the same filters afterwards (min_speaker_seconds, merge_gap_seconds, min_turn_seconds,
min_overlap_seconds), so the only difference is how speech is assigned to speakers."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.errors import TransientEventError
from app.utils.audio_utils import SAMPLE_RATE, slice_spans

log = logging.getLogger(__name__)
GRID_SECONDS = 0.01  # every speech mask is built on this 10 ms grid


@dataclass(frozen=True)
class DiarizationConfig:
    model: str = "pyannote/speaker-diarization-community-1"
    revision: str = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
    mode: str = "full"               # "full" pyannote pipeline, or legacy "segmentation" + IoU stitching
    cache_dir: Path | None = None
    offline: bool = False
    threads: int = 4
    activation: float = 0.5          # frame is "active" for a local speaker above this (binarized output: 0/1)
    min_speaker_seconds: float = 1.0  # a local speaker must be active this long in a window to count
    min_turn_seconds: float = 0.3
    merge_gap_seconds: float = 0.5   # pauses shorter than this inside one speaker's speech are closed
    min_overlap_seconds: float = 0.5
    link_agreement: float = 0.5       # stitch two windows' local speakers when their shared-time activity agrees this much (IoU)
    min_link_seconds: float = 0.3     # ... and both are active for at least this long in the shared time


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
        self._lock = threading.Lock()
        if config.mode not in ("full", "segmentation"):
            raise ValueError("diarization mode must be 'full' or 'segmentation'")
        self.model_id = f"{config.model.split('/')[-1]}@{config.revision[:8]}:{config.mode}"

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
        pipeline = Pipeline.from_pretrained(self.config.model, token=self._token, revision=self.config.revision)
        if pipeline is None:
            raise RuntimeError("diarization model could not be loaded (gated model: accept its conditions and set HF_TOKEN)")
        pipeline.to(torch.device("cpu"))
        self._pipeline = pipeline
        self._token = None
        log.info("Diarization model loaded", extra={"model": self.config.model, "revision": self.config.revision,
                                                    "offline": self.config.offline, "device": "cpu"})

    def diarize(self, samples: np.ndarray) -> DiarizationResult:
        if self._pipeline is None:
            raise TransientEventError("diarization model is not loaded")
        import torch

        file = {"waveform": torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0),
                "sample_rate": SAMPLE_RATE, "uri": "clip"}
        duration = len(samples) / SAMPLE_RATE
        try:
            with self._lock, torch.inference_mode():
                if self.config.mode == "full":
                    annotation = self._pipeline(file).speaker_diarization
                else:
                    seg = self._pipeline.get_segmentations(file)
        except Exception as exc:  # inference failure: retried by the worker, never guessed
            raise TransientEventError(f"diarization failed ({type(exc).__name__})") from exc
        if self.config.mode == "full":
            turns = {label: [(seg.start, seg.end) for seg in annotation.label_timeline(label)]
                     for label in annotation.labels()}
            return self._from_turns(turns, duration, samples)
        return self._interpret(seg.data, seg.sliding_window, duration, samples)

    def _from_turns(self, raw: dict[str, list[tuple[float, float]]], duration: float,
                    samples: np.ndarray) -> DiarizationResult:
        """Full-pipeline speaker turns (pyannote labels -> seconds, overlap moments included in every speaker who
        talks) -> DiarizationResult: short pauses closed, short pieces dropped, speakers below min_speaker_seconds
        dropped, overlap = two kept speakers at once (at least min_overlap_seconds), exclusive speech = a speaker's
        speech outside any overlap."""
        cfg = self.config
        n_grid = _grid_size(duration)
        any_speech = _mask([span for spans in raw.values() for span in spans], n_grid)
        per_speaker = {label: _segments(_mask(spans, n_grid), duration, cfg) for label, spans in raw.items()}
        per_speaker = {k: v for k, v in per_speaker.items() if v and sum(e - s for s, e in v) >= cfg.min_speaker_seconds}
        order = sorted(per_speaker, key=lambda k: per_speaker[k][0][0])  # anonymous labels by first appearance
        names = {key: f"S{i + 1}" for i, key in enumerate(order)}
        turns = sorted((s, e, names[k]) for k, segs in per_speaker.items() for s, e in segs)

        masks = {key: _mask(per_speaker[key], n_grid) for key in order}
        overlap_mask = np.sum(list(masks.values()), axis=0) >= 2 if masks else np.zeros(n_grid, dtype=bool)
        overlaps = [(s, e) for s, e in _segments(overlap_mask, duration, cfg) if e - s >= cfg.min_overlap_seconds]

        speakers = [_speaker_info(names[key], masks[key], _segments(masks[key] & ~overlap_mask, duration, cfg), samples)
                    for key in order]
        return DiarizationResult(turns=turns, overlaps=overlaps, speakers=speakers,
                                 speech_segments=_segments(any_speech, duration, cfg))

    def _interpret(self, data: np.ndarray, windows, duration: float, samples: np.ndarray) -> DiarizationResult:
        """Segmentation-only mode: per-window local speakers, stitched across overlapping windows by IoU."""
        cfg = self.config
        n_chunks, n_frames, n_local = data.shape
        n_grid = _grid_size(duration)

        def to_grid(active: np.ndarray, window) -> np.ndarray:
            frame_step = window.duration / n_frames
            track = np.zeros(n_grid, dtype=bool)
            for f in np.flatnonzero(active):
                t0 = window.start + f * frame_step
                i0, i1 = int(t0 / GRID_SECONDS), int(np.ceil((t0 + frame_step) / GRID_SECONDS))
                track[max(0, i0):min(n_grid, i1)] = True
            return track

        local: dict[tuple[int, int], np.ndarray] = {}   # (window, local speaker) -> grid track
        any_speech = np.zeros(n_grid, dtype=bool)       # any local speaker active, unfiltered (pyannote-derived VAD)
        coverage = np.zeros(n_grid, dtype=np.int16)      # how many windows cover each grid frame
        overlap_votes = np.zeros(n_grid, dtype=np.int16)  # ... and how many of them see >= 2 speakers at once
        spans: list[tuple[int, int]] = []
        for c in range(n_chunks):
            window = windows[c]
            frame_step = window.duration / n_frames
            g0 = max(0, int(window.start / GRID_SECONDS))
            g1 = min(n_grid, int(np.ceil((window.start + window.duration) / GRID_SECONDS)))
            spans.append((g0, g1))
            coverage[g0:g1] += 1
            kept = []
            for k in range(n_local):
                active = data[c, :, k] > cfg.activation
                if not active.any():
                    continue
                track = to_grid(active, window)
                any_speech |= track
                if active.sum() * frame_step < cfg.min_speaker_seconds:
                    continue
                local[(c, k)] = track
                kept.append((c, k))
            if len(kept) >= 2:
                overlap_votes += (np.sum([local[key] for key in kept], axis=0) >= 2).astype(np.int16)

        # Stitch local speakers across overlapping windows (union-find; at most one local speaker per window per group).
        parent = {key: key for key in local}
        members = {key: {key[0]} for key in local}

        def find(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        min_link_frames = cfg.min_link_seconds / GRID_SECONDS
        links = []
        keys = sorted(local)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if b[0] == a[0]:
                    continue
                lo, hi = max(spans[a[0]][0], spans[b[0]][0]), min(spans[a[0]][1], spans[b[0]][1])
                if hi <= lo:
                    continue
                ta, tb = local[a][lo:hi], local[b][lo:hi]
                if ta.sum() < min_link_frames or tb.sum() < min_link_frames:
                    continue
                iou = (ta & tb).sum() / max(1, (ta | tb).sum())
                if iou >= cfg.link_agreement:
                    links.append((iou, a, b))
        for _, a, b in sorted(links, reverse=True):
            ra, rb = find(a), find(b)
            if ra == rb or members[ra] & members[rb]:
                continue  # already one speaker, or merging would join two speakers of the same window
            parent[rb] = ra
            members[ra] |= members.pop(rb)

        activity: dict[tuple[int, int], np.ndarray] = {}
        for key, track in local.items():
            root = find(key)
            activity[root] = activity[root] | track if root in activity else track.copy()

        per_speaker = {key: _segments(track, duration, cfg) for key, track in activity.items()}
        per_speaker = {k: v for k, v in per_speaker.items() if v and sum(e - s for s, e in v) >= cfg.min_speaker_seconds}
        order = sorted(per_speaker, key=lambda k: per_speaker[k][0][0])  # anonymous labels by first appearance
        names = {key: f"S{i + 1}" for i, key in enumerate(order)}
        turns = sorted((s, e, names[k]) for k, segs in per_speaker.items() for s, e in segs)

        # Overlap: most of the windows covering a moment see >= 2 of their own speakers active at once.
        overlap_mask = (overlap_votes > 0) & (2 * overlap_votes >= np.maximum(coverage, 1))
        overlaps = [(s, e) for s, e in _segments(overlap_mask, duration, cfg) if e - s >= cfg.min_overlap_seconds]
        # Exclusive speech (used for each speaker's level) leaves out ANY moment two stitched speakers touch, too.
        count = np.zeros(n_grid, dtype=np.int8)
        for segs in per_speaker.values():
            for s, e in segs:
                count[int(s / GRID_SECONDS):int(np.ceil(e / GRID_SECONDS))] += 1
        overlap_mask |= count >= 2

        speakers = []
        for key in order:
            mask = _mask(per_speaker[key], n_grid)
            speakers.append(_speaker_info(names[key], mask, _segments(mask & ~overlap_mask, duration, cfg), samples))
        return DiarizationResult(turns=turns, overlaps=overlaps, speakers=speakers,
                                 speech_segments=_segments(any_speech, duration, cfg))


def _grid_size(duration: float) -> int:
    return max(1, int(np.ceil(duration / GRID_SECONDS)))


def _mask(spans, n_grid: int) -> np.ndarray:
    """(start, end) second spans -> a boolean mask on the GRID_SECONDS grid."""
    mask = np.zeros(n_grid, dtype=bool)
    for s, e in spans:
        mask[max(0, int(s / GRID_SECONDS)):min(n_grid, int(np.ceil(e / GRID_SECONDS)))] = True
    return mask


def _segments(mask: np.ndarray, duration: float, cfg: DiarizationConfig) -> list[tuple[float, float]]:
    """Mask -> (start, end) seconds, with pauses shorter than merge_gap_seconds closed and pieces shorter than
    min_turn_seconds dropped."""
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
