from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np

from app.utils.time_utils import utc_now_iso

NAMESPACE = uuid.UUID("6f1f3f0e-5b8a-4c35-9a59-2d3c0b9e7a11")
INFORMATIONAL = {"SPEECH_DETECTED", "NO_SPEECH_DETECTED"}
IDENTITY_NOTE = "Speakers are anonymous; nobody is identified."


@dataclass(frozen=True)
class ScoreScale:
    same: float = 0.4028
    different: float = 0.3188
    different_median: float = 0.1136  # median similarity of two different speakers (calibration data)
    # Short voices give noisy embeddings: the same person can score anywhere from ~0.2 to 0.4 against the enrolled
    # reference on 2 s of speech, which overlaps the scores of a different person. So a voice shorter than
    # `confident_seconds` can still be a match, but is never declared a mismatch (it is inconclusive instead).
    confident_seconds: float = 3.0

    def __post_init__(self) -> None:    # same voice 
        if not -1.0 <= self.different < self.same <= 1.0:
            raise ValueError("voice thresholds must satisfy -1 <= different < same <= 1")

    def different_for(self, voice_seconds: float) -> float | None:    #diff voice
        return self.different if voice_seconds >= self.confident_seconds else None

    def distinct_confidence(self, similarity: float) -> float:   # unsure
        span = max(self.different - self.different_median, 1e-6)
        return _clip(0.5 + 0.5 * (self.different - similarity) / span)


@dataclass(frozen=True)
class RulesConfig:
    overlap_min_seconds: float = 0.25       # total overlap needed for OVERLAPPING_SPEECH_DETECTED
    multiple_from_overlap: bool = True     # overlap alone supports MULTIPLE_SPEAKERS_DETECTED (two people at once)
    background_level_db: float = 10.0      # a non-main speaker this much quieter than the main speaker = background
    min_voice_seconds: float = 1.5         # non-overlapping speech needed before a speaker's voice is compared


@dataclass
class SpeakerView:                   #foreach person detected in the clip, with their speech segments and estimated loudness is stored in this object
    label: str
    speech_seconds: float
    exclusive_seconds: float
    rms_dbfs: float | None
    turns: list[tuple[float, float]]
    role: str = "uncertain"          # main / other / background / uncertain
    main: bool = False               # the clip's main speaker (most non-overlapping speech)
    level_estimated: bool = False    # rms_dbfs estimated from the energy increase during overlap


def observation_id(event_id: str, kind: str, start: float) -> str:       #if same clip is observed multiple times, the observationId will be same for all of them, so that they can be grouped together
    return str(uuid.uuid5(NAMESPACE, f"{event_id}|{kind}|{start:.3f}"))


def build(kind: str, session_id: str, event_id: str, start: float, end: float, confidence: float,        #it puts everything together in a dictionary, which is then sent to the event stream for further processing
          evidence: dict, model_name: str, model_version: str, confidence_kind: str = "model-score") -> dict:
    return {
        "observationId": observation_id(event_id, kind, start),
        "sessionId": session_id, "eventId": event_id, "observationType": kind,
        "startSeconds": round(start, 3), "endSeconds": round(end, 3),
        "confidence": round(confidence, 3), "confidenceKind": confidence_kind,
        "supportingEvidence": evidence, "modelName": model_name, "modelVersion": model_version,
        "createdAt": utc_now_iso(), "category": "informational" if kind in INFORMATIONAL else "review",
    }


def speech_observation(session_id: str, event_id: str, vad, duration_seconds: float, model_name: str,       #says speech is detected or not, and builds an observation accordingly. It uses the VAD (Voice Activity Detection) results to determine if speech was detected and constructs the appropriate observation dictionary.
                       model_version: str) -> dict:
    if vad.verified:
        start, end = vad.segments[0][0], vad.segments[-1][1]
        confidence = vad.mean_speech_probability if vad.mean_speech_probability is not None else vad.max_probability
        return build("SPEECH_DETECTED", session_id, event_id, start, end, confidence,
                     {"speechSeconds": vad.speech_seconds, "speechRatio": vad.speech_ratio,
                      "segments": len(vad.segments), "threshold": vad.threshold,
                      "note": "Informational: speech is present. Not a concern by itself."},
                     model_name, model_version)
    return build("NO_SPEECH_DETECTED", session_id, event_id, 0.0, round(duration_seconds, 3),
                 1.0 - vad.max_probability,
                 {"maxSpeechProbability": vad.max_probability, "threshold": vad.threshold,
                  "note": "Informational: the server did not confirm speech (e.g. a cough or noise). Not a concern."},
                 model_name, model_version)


def estimate_overlap_level(main_dbfs: float | None, overlap_dbfs: float | None) -> float | None:    #helps estimate how loud the second speaker is during overlapping speech segments. It takes the RMS levels of the main speaker and the overlapping segment, calculates the gain, and estimates the level of the second speaker based on that gain. If either of the RMS levels is None, it returns None.
    if main_dbfs is None or overlap_dbfs is None:
        return None
    gain = 10 ** (max(overlap_dbfs - main_dbfs, 0.0) / 10) - 1
    return main_dbfs + max(10 * np.log10(max(gain, 1e-3)), -30.0)


def assign_roles(views: list[SpeakerView], pair_similarity: dict[tuple[str, str], float], scale: ScoreScale,   #helps determine the role of each speaker in a given audio clip based on their speech characteristics and relationships to other speakers. It identifies the main speaker, estimates levels for quieter speakers, and assigns roles such as "main", "background", "other", or "uncertain" based on loudness, similarity to the main speaker, and other criteria defined in the configuration.
                 cfg: RulesConfig, overlap_dbfs: float | None = None) -> SpeakerView | None:
    if not views:
        return None
    by_time = max(views, key=lambda v: (v.exclusive_seconds, v.speech_seconds))
    measured_loud = [v for v in views if v.rms_dbfs is not None and v.exclusive_seconds >= cfg.min_voice_seconds]
    loudest = max(measured_loud, key=lambda v: v.rms_dbfs) if measured_loud else None
    if (loudest is not None and loudest is not by_time and by_time.rms_dbfs is not None
            and loudest.rms_dbfs - by_time.rms_dbfs >= cfg.background_level_db):
        main = loudest  # `by_time` only out-talked a clearly louder speaker; that speaker is main instead
    else:
        main = by_time
    main.main = True
    main.role = "main"
    for v in views:  # speakers heard only during overlap: estimate their level from the added energy
        if v is not main and v.rms_dbfs is None and v.exclusive_seconds < 0.5:
            v.rms_dbfs = estimate_overlap_level(main.rms_dbfs, overlap_dbfs)
            v.level_estimated = v.rms_dbfs is not None
    for v in views:
        if v is main:
            continue
        sim_to_main = _pair(pair_similarity, v.label, main.label)
        same_as_main = sim_to_main is not None and sim_to_main >= scale.same
        distinct = sim_to_main is not None and sim_to_main <= scale.different
        quieter = (v.rms_dbfs is not None and main.rms_dbfs is not None
                   and main.rms_dbfs - v.rms_dbfs >= cfg.background_level_db)
        if same_as_main:
            v.role = "main"  # the same voice as the main speaker (diarization split one person in two)
        elif quieter:
            v.role = "background"
        elif distinct:
            v.role = "other"
        else:
            v.role = "uncertain"
    return main


def distinct_voices(views: list[SpeakerView], pair_similarity: dict[tuple[str, str], float], scale: ScoreScale,      #counts the number of distinct voices in the clip, excluding the main speaker
                    main: SpeakerView | None) -> int | None:
    if main is None:
        return None
    if len(views) == 1:
        return 1
    compared = [v for v in views if v is not main and _pair(pair_similarity, v.label, main.label) is not None]
    if not compared:
        return None
    return 1 + sum(1 for v in compared if _pair(pair_similarity, v.label, main.label) <= scale.different)


def clip_observations(session_id: str, event_id: str, views: list[SpeakerView], main: SpeakerView | None,        #builds observations for the clip based on the detected speech characteristics and rules
                      overlaps: list[tuple[float, float]], pair_similarity: dict[tuple[str, str], float],
                      scale: ScoreScale, cfg: RulesConfig,
                      model_name: str, model_version: str) -> list[dict]:
    out: list[dict] = []
    thresholds = {"same": scale.same, "different": scale.different, "overlapMinSeconds": cfg.overlap_min_seconds,
                  "backgroundLevelDb": cfg.background_level_db}
    overlap_total = round(sum(e - s for s, e in overlaps), 3)

    # MULTIPLE_SPEAKERS_DETECTED: one observation, all supporting bases listed
    bases, confidences = [], []
    distinct_pairs = [{"speakers": [a, b], "similarity": round(sim, 4)}
                      for (a, b), sim in pair_similarity.items() if sim <= scale.different]
    if distinct_pairs:
        c = scale.distinct_confidence(min(p["similarity"] for p in distinct_pairs))
        bases.append({"basis": "two diarized speakers with clearly different voices", "pairs": distinct_pairs,
                      "confidence": round(c, 3)})
        confidences.append(c)
    if cfg.multiple_from_overlap and overlap_total >= cfg.overlap_min_seconds:
        c = _overlap_confidence(overlap_total)
        bases.append({"basis": "overlapping speech (two people speaking at once)", "overlapSeconds": overlap_total,
                      "confidence": round(c, 3)})
        confidences.append(c)
    if bases:
        spans = [t for v in views for t in v.turns]
        out.append(build("MULTIPLE_SPEAKERS_DETECTED", session_id, event_id, min(s for s, _ in spans),
                         max(e for _, e in spans), max(confidences),
                         {"speakers": [_describe(v) for v in views], "bases": bases, "thresholds": thresholds,
                          "identity": IDENTITY_NOTE,
                          "note": "More than one voice in this clip. A second voice alone is not evidence of misconduct."},
                         model_name, model_version))

    # OVERLAPPING_SPEECH_DETECTED
    if overlap_total >= cfg.overlap_min_seconds:
        out.append(build("OVERLAPPING_SPEECH_DETECTED", session_id, event_id, overlaps[0][0], overlaps[-1][1],
                         _overlap_confidence(overlap_total),
                         {"overlapSeconds": overlap_total, "regions": [[round(s, 2), round(e, 2)] for s, e in overlaps],
                          "thresholds": thresholds, "note": "Two or more people spoke at the same time."},
                         model_name, model_version, confidence_kind="rule"))

    # BACKGROUND_CONVERSATION_DETECTED: per quieter non-main speaker
    for v in views:
        if v.role != "background" or main is None:
            continue
        diff = main.rms_dbfs - v.rms_dbfs
        out.append(build("BACKGROUND_CONVERSATION_DETECTED", session_id, event_id, v.turns[0][0], v.turns[-1][1],
                         _clip(0.5 + 0.5 * (diff - cfg.background_level_db) / 20.0),
                         {"speaker": v.label, "levelBelowMainSpeakerDb": round(diff, 1),
                          "levelEstimatedFromOverlap": v.level_estimated, "mainSpeaker": main.label,
                          "speechSeconds": round(v.speech_seconds, 2), "thresholds": thresholds,
                          "identity": IDENTITY_NOTE,
                          "note": "A quieter second voice, e.g. people talking in the background. Not a determination of misconduct."},
                         model_name, model_version, confidence_kind="rule"))

    return out


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _overlap_confidence(seconds: float) -> float:
    return _clip(0.5 + seconds / 4.0)


def _pair(pairs: dict[tuple[str, str], float], a: str, b: str) -> float | None:
    return pairs.get((a, b), pairs.get((b, a)))


def _describe(v: SpeakerView) -> dict:
    return {"speaker": v.label, "role": v.role, "main": v.main, "speechSeconds": round(v.speech_seconds, 2),
            "rmsDbfs": None if v.rms_dbfs is None else round(v.rms_dbfs, 1)}
