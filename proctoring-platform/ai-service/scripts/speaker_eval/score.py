"""Score every embedded model: EER, calibrated thresholds, FAR/FRR/inconclusive rates, two-voice robustness.

    python -m scripts.speaker_eval.score [--out docs/evaluation]

Thresholds are calibrated on the calibration speakers and every reported rate comes from the held-out test speakers.
Embeddings of different models are never compared with each other.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.speaker_eval import data
from scripts.speaker_eval.metrics import Thresholds, calibrate, distribution, eer, outcome_rates
from scripts.speaker_eval.registry import CANDIDATES
from scripts.speaker_eval.run_embeddings import RUNS

DEPLOYED_CAMPP = Thresholds(same=0.4028, different=0.3188)  # the service's current ScoreScale


def trials(ids, vecs, metas, protocol, split):
    """(score, duration, condition, same_gender, genuine) for every test item x enrollment within one split."""
    enroll = {m["speaker"]: vecs[i] for i, m in enumerate(metas) if m["kind"] == "enroll"
              and protocol.split[m["speaker"]] == split}
    speakers = sorted(enroll)
    matrix = np.stack([enroll[s] for s in speakers])
    rows = []
    for i, m in enumerate(metas):
        if m["kind"] != "test" or protocol.split[m["speaker"]] != split:
            continue
        scores = matrix @ vecs[i]
        for s, score in zip(speakers, scores):
            rows.append((float(score), m["duration"], m["condition"],
                         protocol.speakers[s] == protocol.speakers[m["speaker"]], s == m["speaker"]))
    return rows


def _split(rows, **where):
    sel = [r for r in rows if all(r[{"duration": 1, "condition": 2}[k]] == v for k, v in where.items())]
    return (np.array([r[0] for r in sel if r[4]]), np.array([r[0] for r in sel if not r[4]]),
            [(r[0], r[1]) for r in sel if r[4]], [(r[0], r[1]) for r in sel if not r[4]])


def score_model(model_id: str, protocol) -> dict:
    run = json.loads((RUNS / f"{model_id}.json").read_text(encoding="utf-8"))
    arrays = np.load(RUNS / f"{model_id}.npz")
    ids, vecs = list(arrays["ids"]), arrays["vectors"]
    metas = [run["metas"][i] for i in ids]

    cal, test = trials(ids, vecs, metas, protocol, "calibration"), trials(ids, vecs, metas, protocol, "test")
    g_cal, i_cal, _, _ = _split(cal)
    g_cal_long = np.array([r[0] for r in cal if r[4] and r[1] >= 3.0])
    thresholds = calibrate(g_cal, i_cal, g_cal_long)

    g, i, g_pairs, i_pairs = _split(test)
    result = {
        "model": model_id, "dim": run["dim"], "loadSeconds": run["loadSeconds"], "peakMemoryMB": run["peakMemoryMB"],
        "realTimeFactor": run["realTimeFactor"], "latencyMsMedian": run["latencyMsMedian"],
        "embeddingFailures": len(run["failures"]),
        "eer": round(eer(g, i)[0], 4),
        "eerSameGender": round(eer(g, np.array([r[0] for r in test if not r[4] and r[3]]))[0], 4),
        "eerByDuration": {str(d): round(eer(*_split(test, duration=d)[:2])[0], 4) for d in data.DURATIONS},
        "eerByCondition": {c: round(eer(*_split(test, condition=c)[:2])[0], 4) for c in data.CONDITIONS},
        "eerShortNoisy": round(eer(*_split([r for r in test if r[1] <= 2.0 and r[2] == "noise_snr5"])[:2])[0], 4),
        "thresholds": {"same": round(thresholds.same, 4), "different": round(thresholds.different, 4),
                       "calibration": "same: FAR 1% (all durations); different: FRR 1% (>= 3 s)"},
        "outcomes": outcome_rates(g_pairs, i_pairs, thresholds),
        "outcomesByDuration": {str(d): outcome_rates(*_split(test, duration=d)[2:], thresholds)
                               for d in data.DURATIONS},
        "genuineScores": distribution(g), "impostorScores": distribution(i),
        "mixtures": mixtures(ids, vecs, metas, thresholds),
    }
    if model_id == "campplus-vox-en":
        result["outcomesDeployedThresholds"] = outcome_rates(g_pairs, i_pairs, DEPLOYED_CAMPP)
        result["outcomesDeployedByDuration"] = {str(d): outcome_rates(*_split(test, duration=d)[2:], DEPLOYED_CAMPP)
                                                for d in data.DURATIONS}
    return result


def mixtures(ids, vecs, metas, t: Thresholds) -> dict:
    """Two voices over each other: does the clip still 'match' the candidate, or 'match' the other voice?"""
    enroll = {m["speaker"]: vecs[k] for k, m in enumerate(metas) if m["kind"] == "enroll"}
    out = {}
    for sir in sorted({m["sir"] for m in metas if m["kind"] == "mix"}):
        rows = [(float(vecs[k] @ enroll[m["speaker"]]), float(vecs[k] @ enroll[m["other"]]))
                for k, m in enumerate(metas) if m["kind"] == "mix" and m["sir"] == sir]
        if not rows:
            continue
        target, other = np.array(rows).T
        out[f"sir{int(sir)}dB"] = {"n": len(rows), "targetScoreMedian": round(float(np.median(target)), 4),
                                   "otherScoreMedian": round(float(np.median(other)), 4),
                                   "matchesCandidate": round(float((target >= t.same).mean()), 4),
                                   "matchesOtherVoice": round(float((other >= t.same).mean()), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=data.SERVICE_ROOT / "docs" / "evaluation")
    args = ap.parse_args()
    protocol = data.build_protocol()
    results = [score_model(c.id, protocol) for c in CANDIDATES if (RUNS / f"{c.id}.npz").is_file()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "speaker-embedding-results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with (args.out / "speaker-embedding-results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "eer", "eer_same_gender", *[f"eer_{d}s" for d in data.DURATIONS],
                    *[f"eer_{c}" for c in data.CONDITIONS], "eer_short_noisy", "same_thr", "different_thr", "FAR",
                    "FRR", "genuine_inconclusive", "genuine_match", "inconclusive_1.5s", "inconclusive_3s", "rtf",
                    "latency_ms_3s", "peak_mem_mb", "dim"])
        for r in results:
            o = r["outcomes"]
            w.writerow([r["model"], r["eer"], r["eerSameGender"], *r["eerByDuration"].values(),
                        *r["eerByCondition"].values(), r["eerShortNoisy"], r["thresholds"]["same"],
                        r["thresholds"]["different"], o["FAR"], o["FRR"], o["genuineInconclusive"],
                        o["genuine"]["match"], r["outcomesByDuration"]["1.5"]["genuineInconclusive"],
                        r["outcomesByDuration"]["3.0"]["genuineInconclusive"], r["realTimeFactor"],
                        r["latencyMsMedian"].get("3.0"), r["peakMemoryMB"], r["dim"]])
    for r in sorted(results, key=lambda r: r["eer"]):
        o = r["outcomes"]
        print(f"{r['model']:24} EER {100 * r['eer']:5.2f}%  short+noisy {100 * r['eerShortNoisy']:5.2f}%  "
              f"FAR {100 * o['FAR']:4.1f}%  FRR {100 * o['FRR']:4.1f}%  inconclusive {100 * o['genuineInconclusive']:4.1f}%"
              f"  match {100 * o['genuine']['match']:4.1f}%  RTF {r['realTimeFactor']}  mem {r['peakMemoryMB']}MB")


if __name__ == "__main__":
    main()
