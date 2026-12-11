"""Clean speed/memory benchmark: one model per process, production thread count, nothing else running.

    python -m scripts.speaker_eval.bench --model campplus-vox-en [--threads 2]

Prints JSON: load time, peak memory, median latency on 1.5 / 3 / 8 s of real exam speech (normalised as in the
service) and the real-time factor on 8 s.
"""
import argparse
import json
import time

import numpy as np

from app.utils.audio_utils import SAMPLE_RATE, normalize_quiet
from scripts.speaker_eval import data, embedders
from scripts.speaker_eval.registry import by_id

REPEATS = 15


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    embedder = embedders.make(by_id(args.model), args.threads)
    t0 = time.perf_counter()
    embedder.load()
    load_seconds = time.perf_counter() - t0
    speech = data.read_flac(sorted((data.LIBRI / "test-clean").glob("*/*/*.flac"))[0])
    speech = np.resize(speech, 8 * SAMPLE_RATE)
    out = {"model": args.model, "threads": args.threads, "loadSeconds": round(load_seconds, 2)}
    for seconds in (1.5, 3.0, 8.0):
        samples, _ = normalize_quiet(speech[:int(seconds * SAMPLE_RATE)])
        embedder.embed(samples)  # warm-up
        times = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            embedder.embed(samples)
            times.append(time.perf_counter() - t)
        out[f"latencyMs_{seconds}s"] = round(1000 * float(np.median(times)), 1)
    out["rtf_8s"] = round(out["latencyMs_8.0s"] / 8000, 4)
    out["peakMemoryMB"] = embedders.peak_memory_mb()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
