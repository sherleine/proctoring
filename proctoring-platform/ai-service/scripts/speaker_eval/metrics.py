"""Verification metrics: EER, FAR/FRR at thresholds, threshold calibration, and the service's 3-way decision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where FAR == FRR (linear interpolation between score steps)."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    if not len(genuine) or not len(impostor):
        return float("nan"), float("nan")
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    far = np.array([(impostor >= t).mean() for t in thresholds])
    frr = np.array([(genuine < t).mean() for t in thresholds])
    i = int(np.argmin(np.abs(far - frr)))
    if i > 0 and (far[i] - frr[i]) * (far[i - 1] - frr[i - 1]) < 0:  # crossing between i-1 and i
        a = (far[i - 1] - frr[i - 1]) / ((far[i - 1] - frr[i - 1]) - (far[i] - frr[i]))
        return float(far[i - 1] + a * (far[i] - far[i - 1])), float(thresholds[i - 1] + a * (thresholds[i] -
                                                                                               thresholds[i - 1]))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def threshold_for_far(impostor: np.ndarray, far: float) -> float:
    """Lowest threshold whose false acceptance rate (impostor score >= t) is at most `far`."""
    s = np.sort(np.asarray(impostor, float))
    k = int(np.floor(far * len(s)))          # at most k impostors may reach the threshold
    return float(np.nextafter(s[len(s) - k - 1], np.inf)) if k < len(s) else float(s[0])


def threshold_for_frr(genuine: np.ndarray, frr: float) -> float:
    """Highest threshold whose false rejection rate (genuine score < t) is at most `frr`."""
    s = np.sort(np.asarray(genuine, float))
    k = int(np.floor(frr * len(s)))          # at most k genuine scores may fall below the threshold
    return float(s[k])


@dataclass(frozen=True)
class Thresholds:
    same: float          # score >= same: "match"
    different: float     # score <= different (and voice >= confident_seconds): "mismatch"
    confident_seconds: float = 3.0


def calibrate(genuine: np.ndarray, impostor: np.ndarray, genuine_long: np.ndarray, target_far: float = 0.01,
              target_frr: float = 0.01) -> Thresholds:
    """`same` keeps impostor matches at target_far over every duration; `different` keeps false "mismatch" verdicts
    of the real candidate at target_frr on clips long enough to be judged (genuine_long). If the two cross, there is
    no inconclusive zone and both meet at the EER threshold."""
    same = threshold_for_far(impostor, target_far)
    different = threshold_for_frr(genuine_long, target_frr)
    if different >= same:
        mid = eer(genuine, impostor)[1]
        same, different = max(same, mid), min(different, mid - 1e-6)
    return Thresholds(same, different)


def decide(score: float, voice_seconds: float, t: Thresholds) -> str:
    """The service's rule (VoiceVerifyService._decide): short voices are never called a mismatch."""
    if score >= t.same:
        return "match"
    if voice_seconds >= t.confident_seconds and score <= t.different:
        return "mismatch"
    return "inconclusive"


def outcome_rates(genuine: list[tuple[float, float]], impostor: list[tuple[float, float]], t: Thresholds) -> dict:
    """(score, voice_seconds) pairs -> share of each verdict for the real candidate and for impostors."""
    def shares(pairs):
        verdicts = [decide(s, d, t) for s, d in pairs]
        n = max(1, len(verdicts))
        return {k: round(verdicts.count(k) / n, 4) for k in ("match", "inconclusive", "mismatch")}
    g, i = shares(genuine), shares(impostor)
    return {"genuine": g, "impostor": i,
            "FAR": i["match"],                 # an impostor accepted as the candidate
            "FRR": g["mismatch"],              # the candidate flagged as a different voice
            "genuineInconclusive": g["inconclusive"], "impostorInconclusive": i["inconclusive"],
            "nGenuine": len(genuine), "nImpostor": len(impostor)}


def distribution(scores: np.ndarray) -> dict:
    s = np.asarray(scores, float)
    if not len(s):
        return {}
    q = np.percentile(s, [1, 5, 25, 50, 75, 95, 99])
    return {"n": int(len(s)), "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4),
            **{f"p{p}": round(float(v), 4) for p, v in zip((1, 5, 25, 50, 75, 95, 99), q)}}
