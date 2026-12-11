"""Embed every evaluation item with one candidate model and save the vectors (eval-data/runs/<model>.npz).

    python -m scripts.speaker_eval.run_embeddings --model campplus-vox-en [--threads 2]

Each model runs in its own process so its peak memory is measured cleanly. Items and their audio are identical for
every model (seeded per item), so scores are comparable. Production preprocessing is applied: 16 kHz mono float32,
then the service's normalize_quiet() gain, exactly as VoiceVerifyService.analyse_voice() does before embedding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from app.utils.audio_utils import SAMPLE_RATE, normalize_quiet
from scripts.speaker_eval import data, embedders
from scripts.speaker_eval.registry import by_id

RUNS = data.SERVICE_ROOT / "eval-data" / "runs"
NOISE_CACHE = data.SERVICE_ROOT / "eval-data" / "exam_noise.npy"
MIX_SIRS = (0.0, 6.0)


def item_rng(item_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(item_id.encode()).hexdigest()[:16], 16))


def load_noise() -> np.ndarray:
    if not NOISE_CACHE.is_file():
        NOISE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.save(NOISE_CACHE, data.exam_noise())
    return np.load(NOISE_CACHE)


def build_items(protocol: data.Protocol, noise: np.ndarray):
    """Yields (item_id, metadata, audio). Enrollment first, then test crops, then two-voice mixtures."""
    for s, utts in protocol.enrollment.items():
        item_id = f"enroll|{s}"
        audio = np.concatenate([data.read_flac(u.path) for u in utts])
        yield item_id, {"kind": "enroll", "speaker": s}, data.degrade(audio, data.ENROLL_CONDITION, noise,
                                                                       item_rng(item_id))
    speakers = sorted(protocol.tests)
    for s in speakers:
        for u in protocol.tests[s]:
            audio = data.read_flac(u.path)
            for d in data.DURATIONS:
                base_id = f"test|{s}|{u.path.stem}|{d}"
                clip = data.crop(audio, d, item_rng(base_id))
                if clip is None:
                    continue
                for c in data.CONDITIONS:
                    item_id = f"{base_id}|{c}"
                    yield item_id, {"kind": "test", "speaker": s, "duration": d, "condition": c}, \
                        data.degrade(clip, c, noise, item_rng(item_id))
    # Two voices at once: the candidate's speech with another speaker over it (what diarization should catch).
    for s in speakers:
        rng = item_rng(f"mixpartner|{s}")
        for u in protocol.tests[s][:2]:
            target = data.crop(data.read_flac(u.path), 5.0, item_rng(f"mixtarget|{u.path.stem}"))
            if target is None:
                continue
            other = rng.choice([x for x in speakers if x != s])
            other_audio = data.crop(data.read_flac(protocol.tests[other][-1].path), 5.0, rng)
            if other_audio is None:
                continue
            for sir in MIX_SIRS:
                item_id = f"mix|{s}|{u.path.stem}|{other}|{sir}"
                yield item_id, {"kind": "mix", "speaker": s, "other": other, "sir": sir, "duration": 5.0,
                                "condition": "noise_snr20"}, \
                    data.degrade(data.mix(target, other_audio, sir), "noise_snr20", noise, item_rng(item_id))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tests-per-speaker", type=int, default=10)
    args = ap.parse_args()

    candidate = by_id(args.model)
    protocol = data.build_protocol(args.tests_per_speaker)
    noise = load_noise()
    embedder = embedders.make(candidate, args.threads)
    t0 = time.perf_counter()
    embedder.load()
    load_seconds = time.perf_counter() - t0

    ids, metas, vectors, failures = [], [], [], {}
    audio_seconds = compute_seconds = 0.0
    latency = {d: [] for d in data.DURATIONS}
    for item_id, meta, audio in build_items(protocol, noise):
        samples, _gain = normalize_quiet(audio)
        t = time.perf_counter()
        try:
            vec = embedder.embed(samples)
        except ValueError as exc:
            failures[item_id] = str(exc)
            continue
        elapsed = time.perf_counter() - t
        compute_seconds += elapsed
        audio_seconds += len(samples) / SAMPLE_RATE
        if meta["kind"] == "test" and meta["condition"] == "clean":
            latency[meta["duration"]].append(elapsed)
        ids.append(item_id)
        metas.append(meta)
        vectors.append(vec)
        if len(ids) % 500 == 0:
            print(f"{len(ids)} items embedded ({time.perf_counter() - t0:.0f} s)", flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{candidate.id}.npz", ids=np.array(ids), vectors=np.stack(vectors))
    info = {"model": candidate.id, "threads": args.threads, "loadSeconds": round(load_seconds, 2),
            "peakMemoryMB": embedders.peak_memory_mb(), "dim": int(vectors[0].shape[0]), "items": len(ids),
            "failures": failures, "audioSeconds": round(audio_seconds, 1), "computeSeconds": round(compute_seconds, 1),
            "realTimeFactor": round(compute_seconds / max(audio_seconds, 1e-9), 4),
            "latencyMsMedian": {str(d): round(1000 * float(np.median(v)), 1) for d, v in latency.items() if v},
            "weightsSha256": getattr(embedder, "weights_sha256", None),
            "protocol": {"testsPerSpeaker": args.tests_per_speaker, "durations": data.DURATIONS,
                         "conditions": data.CONDITIONS, "enrollSeconds": data.ENROLL_SECONDS,
                         "enrollCondition": data.ENROLL_CONDITION, "mixSIRs": MIX_SIRS}}
    (RUNS / f"{candidate.id}.json").write_text(json.dumps({**info, "metas": dict(zip(ids, metas))}), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "failures"} | {"failures": len(failures)}))


if __name__ == "__main__":
    main()
