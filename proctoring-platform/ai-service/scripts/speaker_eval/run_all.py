"""Run run_embeddings for every candidate that has no results yet, a few processes at a time.

    python -m scripts.speaker_eval.run_all [--parallel 3] [--threads 4]

Accuracy runs only: their timings share the CPU, so speed is measured separately with scripts.speaker_eval.bench.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from scripts.speaker_eval import data
from scripts.speaker_eval.registry import CANDIDATES
from scripts.speaker_eval.run_embeddings import RUNS


def run(model_id: str, threads: int) -> str:
    log = RUNS / f"{model_id}.log"
    RUNS.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.call([sys.executable, "-m", "scripts.speaker_eval.run_embeddings", "--model", model_id,
                                "--threads", str(threads)], cwd=data.SERVICE_ROOT, stdout=out, stderr=subprocess.STDOUT)
    return f"{'ok  ' if code == 0 else 'FAIL'} {model_id} (log: {log.name})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    todo = [c.id for c in CANDIDATES if not (RUNS / f"{c.id}.npz").is_file()]
    # ReDimNet2 / SpeechBrain first: they download weights on first use, and fail fast if anything is wrong
    todo.sort(key=lambda m: 0 if m.startswith(("redimnet2", "ecapa")) else 1)
    print("running:", ", ".join(todo), flush=True)
    with ThreadPoolExecutor(args.parallel) as pool:
        for line in pool.map(lambda m: run(m, args.threads), todo):
            print(line, flush=True)


if __name__ == "__main__":
    main()
