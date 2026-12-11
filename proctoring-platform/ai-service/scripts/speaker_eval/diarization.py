"""Diarization evaluation on synthetic exam-length clips with exact ground truth, plus behaviour on real exam clips.

    python -m scripts.speaker_eval.diarization --system current|community1|sherpa-<embedding-id> [--clips 40]
    python -m scripts.speaker_eval.diarization --summary

Scenarios (8 s, real exam-room noise at 20 dB SNR, LibriSpeech voices):
  single       one speaker                                    -> 1 speaker, no overlap (false-alarm test)
  background   one speaker + another voice 15 dB quieter       -> 2 voices exist; the quiet one is "background"
  turns        A then B, 0.3 s gap                             -> 2 speakers, no overlap
  short_second A for most of the clip, B for ~1 s              -> 2 speakers (brief whisper / prompt)
  overlap      A, then B starts 1.5 s before A stops (0 dB)    -> 2 speakers, overlap
Every system is run through the service's own post-processing (diarization.postprocess_turns), so the comparison is
about the model, not about different thresholds.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import time
from pathlib import Path

import numpy as np

from app.core.diarization import DiarizationConfig, DiarizationModel, postprocess_turns
from app.utils.audio_utils import SAMPLE_RATE, decode_wav, normalize_quiet
from scripts.speaker_eval import data
from scripts.speaker_eval.run_embeddings import item_rng, load_noise

OUT = data.SERVICE_ROOT / "eval-data" / "diarization"
CLIP_SECONDS = 8.0
SCENARIOS = ("single", "background", "turns", "short_second", "overlap")


def _speech(protocol, speaker: str, seconds: float, rng: random.Random) -> np.ndarray:
    utts = protocol.tests[speaker] + protocol.enrollment[speaker]
    audio = data.read_flac(rng.choice(utts).path)
    return np.resize(audio, int(seconds * SAMPLE_RATE)) if len(audio) < seconds * SAMPLE_RATE else \
        data.crop(audio, seconds, rng)


def _place(clip: np.ndarray, speech: np.ndarray, start: float, gain: float = 1.0) -> tuple[float, float]:
    i = int(start * SAMPLE_RATE)
    clip[i:i + len(speech)] += gain * speech[:len(clip) - i]
    return start, min(CLIP_SECONDS, start + len(speech) / SAMPLE_RATE)


def make_clip(protocol, scenario: str, index: int, noise: np.ndarray, split: str = "test"):
    """-> (samples, reference turns {label: [(start, end)]}, metadata). Voices come from one speaker split only, so a
    threshold tuned on "calibration" clips is reported on unseen "test" voices."""
    rng = item_rng(f"diar|{split}|{scenario}|{index}")
    speakers = sorted(s for s in protocol.speakers if protocol.split[s] == split)
    a, b = rng.sample(speakers, 2)
    clip = np.zeros(int(CLIP_SECONDS * SAMPLE_RATE), dtype=np.float32)
    ref: dict[str, list[tuple[float, float]]] = {}
    if scenario == "single":
        ref["A"] = [_place(clip, _speech(protocol, a, 7.0, rng), 0.5)]
    elif scenario == "background":
        ref["A"] = [_place(clip, _speech(protocol, a, 7.0, rng), 0.5)]
        quiet = _speech(protocol, b, 5.0, rng)
        gain = np.sqrt(np.mean(clip ** 2)) / (np.sqrt(np.mean(quiet ** 2)) + 1e-9) * 10 ** (-15 / 20)
        ref["B"] = [_place(clip, quiet, 2.0, gain)]
    elif scenario == "turns":
        ref["A"] = [_place(clip, _speech(protocol, a, 3.5, rng), 0.3)]
        ref["B"] = [_place(clip, _speech(protocol, b, 3.5, rng), 4.1)]
    elif scenario == "short_second":
        ref["A"] = [_place(clip, _speech(protocol, a, 5.5, rng), 0.3)]
        ref["B"] = [_place(clip, _speech(protocol, b, 1.0, rng), 6.2)]
    elif scenario == "overlap":
        ref["A"] = [_place(clip, _speech(protocol, a, 4.5, rng), 0.3)]
        ref["B"] = [_place(clip, _speech(protocol, b, 4.0, rng), 3.3)]
    else:
        raise ValueError(scenario)
    clip = data.add_noise(clip, noise, 20.0, rng)
    return clip, ref, {"scenario": scenario, "index": index, "speakers": [a, b]}


# ------------------------------------------------------------------ systems

class PyannoteSystem:
    def __init__(self, model: str):
        self.model = DiarizationModel(DiarizationConfig(model=model, cache_dir=data.SERVICE_ROOT / "models" / "hf",
                                                        offline=True))

    def load(self):
        self.model.load()

    def raw_turns(self, samples):
        ann = self.model.run(samples).speaker_diarization
        return {label: [(s.start, s.end) for s in ann.label_timeline(label)] for label in ann.labels()}


class SherpaSystem:
    """sherpa-onnx diarization: pyannote segmentation-3.0 exported to ONNX + an ONNX speaker embedding."""

    def __init__(self, embedding_file: str, threshold: float):
        self.embedding_file, self.threshold, self.sd = embedding_file, threshold, None

    def load(self):
        import sherpa_onnx as so

        seg = data.SERVICE_ROOT / "eval-data" / "sherpa-segmentation" / "sherpa-onnx-pyannote-segmentation-3-0" / \
            "model.onnx"
        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg)), num_threads=2),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=str(data.SERVICE_ROOT / "models" / "speaker" / self.embedding_file), num_threads=2),
            clustering=so.FastClusteringConfig(num_clusters=-1, threshold=self.threshold),
            min_duration_on=0.2, min_duration_off=0.25)
        if not config.validate():
            raise RuntimeError("invalid sherpa-onnx diarization config")
        self.sd = so.OfflineSpeakerDiarization(config)

    def raw_turns(self, samples):
        turns: dict[str, list[tuple[float, float]]] = {}
        for seg in self.sd.process(np.ascontiguousarray(samples, dtype=np.float32)).sort_by_start_time():
            turns.setdefault(f"S{seg.speaker}", []).append((seg.start, seg.end))
        return turns


def make_system(name: str):
    if name == "current":
        return PyannoteSystem("data/diarization-3.1.yaml")
    if name == "community1":
        return PyannoteSystem("pyannote/speaker-diarization-community-1")
    if name.startswith("sherpa-"):
        from scripts.speaker_eval.registry import by_id
        model_id, _, thr = name.removeprefix("sherpa-").partition("@")
        return SherpaSystem(by_id(model_id).file, float(thr or 0.5))
    raise ValueError(name)


# ------------------------------------------------------------------ scoring

def score_clip(ref, hyp_result, scenario: str) -> dict:
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate

    reference, hypothesis = Annotation(), Annotation()
    for label, spans in ref.items():
        for s, e in spans:
            reference[Segment(s, e)] = label
    for s, e, label in hyp_result.turns:
        hypothesis[Segment(s, e)] = label
    der = DiarizationErrorRate(collar=0.25, skip_overlap=False)(reference, hypothesis)
    expected = 1 if scenario == "single" else 2
    return {"der": round(float(der), 4), "speakers": hyp_result.speaker_count, "expected": expected,
            "countCorrect": hyp_result.speaker_count == expected,
            "overlapDetected": bool(hyp_result.overlaps), "overlapSeconds": hyp_result.overlap_seconds}


def run(system_name: str, clips: int, split: str = "test", real: bool = True) -> dict:
    protocol = data.build_protocol()
    noise = load_noise()
    system = make_system(system_name)
    t0 = time.perf_counter()
    system.load()
    load_seconds = time.perf_counter() - t0
    post = DiarizationModel(DiarizationConfig())  # the service's post-processing and thresholds
    rows, times = [], []
    for scenario in SCENARIOS:
        for k in range(clips):
            samples, ref, meta = make_clip(protocol, scenario, k, noise, split)
            samples, _ = normalize_quiet(samples)
            t = time.perf_counter()
            raw = system.raw_turns(samples)
            times.append(time.perf_counter() - t)
            result = postprocess_turns(raw, len(samples) / SAMPLE_RATE, samples, post.config)
            rows.append({**meta, **score_clip(ref, result, scenario)})
    real = real_clips(system, post) if real else None
    from scripts.speaker_eval.embedders import peak_memory_mb
    summary = {"system": system_name, "split": split, "loadSeconds": round(load_seconds, 2), "peakMemoryMB": peak_memory_mb(),
               "secondsPerClipMedian": round(float(np.median(times)), 3), "byScenario": {}}
    for scenario in SCENARIOS:
        sel = [r for r in rows if r["scenario"] == scenario]
        summary["byScenario"][scenario] = {
            "n": len(sel), "der": round(float(np.mean([r["der"] for r in sel])), 4),
            "speakerCountCorrect": round(float(np.mean([r["countCorrect"] for r in sel])), 4),
            "multipleSpeakersFlagged": round(float(np.mean([r["speakers"] > 1 for r in sel])), 4),
            "overlapDetected": round(float(np.mean([r["overlapDetected"] for r in sel])), 4)}
    summary["realClips"] = real
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{system_name}{'' if split == 'test' else '.' + split}.json").write_text(json.dumps({"summary": summary, "clips": rows}, indent=1),
                                             encoding="utf-8")
    return summary


def real_clips(system, post) -> dict:
    """Unlabelled exam recordings: how many voices / overlaps each system reports (no accuracy claim)."""
    db = sqlite3.connect(f"file:{data.EXAM_DB.as_posix()}?mode=ro", uri=True)
    counts, overlaps, times, n = {}, 0, [], 0
    for (key,) in db.execute("select storage_key from audio_events where storage_key is not null order by received_at"):
        path = data.EXAM_AUDIO / key
        if not path.is_file():
            continue
        samples, _ = normalize_quiet(decode_wav(path.read_bytes()).samples)
        t = time.perf_counter()
        result = postprocess_turns(system.raw_turns(samples), len(samples) / SAMPLE_RATE, samples, post.config)
        times.append(time.perf_counter() - t)
        counts[result.speaker_count] = counts.get(result.speaker_count, 0) + 1
        overlaps += bool(result.overlaps)
        n += 1
    return {"clips": n, "speakerCountHistogram": {str(k): v for k, v in sorted(counts.items())},
            "clipsWithOverlap": overlaps, "secondsPerClipMedian": round(float(np.median(times)), 3) if times else None}


def summary_table() -> None:
    for path in sorted(p for p in OUT.glob("*.json") if ".calibration" not in p.name):
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        cells = "  ".join(f"{k}: cnt {100 * v['speakerCountCorrect']:3.0f}% ovl {100 * v['overlapDetected']:3.0f}% "
                          f"DER {100 * v['der']:4.1f}" for k, v in s["byScenario"].items())
        print(f"{s['system']:28} {s['secondsPerClipMedian']}s/clip  {cells}")
        print(f"{'':28} real: {s['realClips']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system")
    ap.add_argument("--clips", type=int, default=40)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--split", default="test", choices=("calibration", "test"))
    args = ap.parse_args()
    if args.summary:
        summary_table()
        return
    print(json.dumps(run(args.system, args.clips, args.split, real=args.split == "test")))


if __name__ == "__main__":
    main()
