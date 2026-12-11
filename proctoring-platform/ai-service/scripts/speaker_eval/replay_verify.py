"""Replay a labelled real exam session through the service's own /voice/verify code.

    python -m scripts.speaker_eval.replay_verify --labels eval-data/real/<session>.json [...more sessions]

Labels file: as for scripts/speaker_eval/real_session.py. Enrollment audio is never stored, so each session's reference is
the single voice of its "reference" events (the candidate alone; not scored). Every other labelled clip is then
verified in recording order, so the recent-clip logic for short clips behaves as it would live. Two configurations
are compared on the same clips:

    before: consistency 0.23, no second-voice check, mismatch rule on diarized voice length (the previous service)
    after:  the service as configured now (consistency, second-voice check, mismatch rule on real speech)

Outcome per clip: valid (match), review (inconclusive), invalid (mismatch / multiple speakers), not_verified.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.config import get_settings
from app.core.diarization import DiarizationConfig, DiarizationModel
from app.core.second_voice import SecondVoiceDetector
from app.core.speaker_embedding import SpeakerEmbeddingModel
from app.core.vad import VadModel
from app.services import VoiceVerifyService as vvs
from app.services.DetectionRulesService import RulesConfig, ScoreScale
from app.services.VoiceReferenceStoreService import VoiceReferenceStore
from app.utils.audio_utils import SAMPLE_RATE, decode_wav, normalize_quiet, slice_spans
from scripts.speaker_eval.real_session import load_clips, parse_ranges
from tests.fakes import FakeRedis

OUTCOME = {"match": "valid", "inconclusive": "review", "mismatch": "invalid", "multiple_speakers": "invalid",
           "insufficient_speech": "not_verified"}
OUT = Path(__file__).resolve().parents[2] / "eval-data" / "real"


def build_models():
    s = get_settings()
    diarizer = DiarizationModel(DiarizationConfig(
        model=s.diarization_model, revision=s.diarization_revision, cache_dir=s.hf_home_dir, offline=True,
        threads=s.diarization_threads, min_speaker_seconds=s.diarization_min_speaker_seconds,
        merge_gap_seconds=s.diarization_merge_gap_seconds, min_overlap_seconds=s.diarization_min_overlap_seconds,
        min_turn_seconds=s.diarization_min_turn_seconds))
    vad, speaker = VadModel(s.vad_threshold), SpeakerEmbeddingModel(s.speaker_model_file, s.speaker_threads)
    second = SecondVoiceDetector(s.second_voice_model_file, s.speaker_model_file, diarizer.config, s.speaker_threads)
    for m in (vad, speaker, diarizer, second):
        m.load()
    return s, vad, speaker, diarizer, second


def runtime_for(config: str, models) -> SimpleNamespace:
    s, vad, speaker, diarizer, second = models
    return SimpleNamespace(
        vad=vad, speaker=speaker, diarizer=diarizer, second_voice=second if config == "after" else None,
        pipeline=SimpleNamespace(diarization_min_speech_seconds=s.diarization_min_speech_seconds),
        rules=RulesConfig(min_voice_seconds=s.speaker_min_segment_seconds),
        scale=ScoreScale(same=s.speaker_same_threshold, different=s.speaker_different_threshold,
                         confident_seconds=s.speaker_confident_voice_seconds),
        enrollment=vvs.EnrollmentConfig(min_voice_seconds=s.voice_enroll_min_voice_seconds,
                                        max_clipped_ratio=s.voice_enroll_max_clipped_ratio),
        consistency=vvs.ConsistencyConfig(min_median=0.23 if config == "before" else s.voice_consistency_min),
        voice_reference_store=VoiceReferenceStore(FakeRedis(), s.voice_reference_ttl_seconds,
                                                  s.voice_recent_window_seconds))


def replay(spec: dict, config: str, models) -> list[dict]:
    clips = load_clips(spec["session"])
    labels = {n: label for label, r in spec["labels"].items() for n in parse_ranges(r)}
    runtime = runtime_for(config, models)
    diarizer = models[3]
    voice = []
    for n in spec["reference"]:
        samples, _ = normalize_quiet(decode_wav(clips[n]).samples)
        d = diarizer.diarize(samples)
        voice.append(slice_spans(samples, d.speakers[0].exclusive))
    # Joined clips are not one recording (diarization hears the joins), so the reference is stored as
    # /voice/enroll would store it: the embedding of the candidate's single voice.
    voice = np.concatenate(voice)
    runtime.voice_reference_store.enroll("replay", spec["session"], runtime.speaker.embed(voice),
                                         runtime.speaker.model_id, round(len(voice) / SAMPLE_RATE, 2))

    original = vvs._decisive_seconds
    if config == "before":  # the previous rule: diarized voice length alone
        vvs._decisive_seconds = lambda a: a.voice_seconds
    try:
        rows = []
        for n in sorted(labels):
            if n not in clips or n in spec["reference"]:
                continue
            body = vvs.verify(runtime, "replay", spec["session"], clips[n], "clip.wav")
            rows.append({"event": n, "label": labels[n], "status": body["status"],
                         "outcome": OUTCOME[body["status"]], "similarity": body["similarity"],
                         "reason": body["reason"]})
        return rows
    finally:
        vvs._decisive_seconds = original


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    args = ap.parse_args()
    models = build_models()
    results = {}
    for path in args.labels:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        results[spec["session"]] = {c: replay(spec, c, models) for c in ("before", "after")}

    group = lambda label: "multi" if label == "multi" else ("other" if label == "other" else "candidate")
    for config in ("before", "after"):
        print(f"== {config}")
        for g in ("candidate", "other", "multi"):
            cnt = Counter(r["outcome"] for rows in results.values() for r in rows[config] if group(r["label"]) == g)
            print(f"   {g:<10}", dict(sorted(cnt.items())))
    print("== changed clips (before -> after)")
    for session, res in results.items():
        for b, a in zip(res["before"], res["after"]):
            if b["status"] != a["status"]:
                print(f"   {session[-4:]} event {a['event']:>2} ({a['label']}): {b['status']} -> {a['status']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay_verify.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
