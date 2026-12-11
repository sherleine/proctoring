"""Replay the service's /voice/verify decision on a labelled real exam session, for several models.

    python -m scripts.speaker_eval.real_session --labels eval-data/real/<session>.json

Labels file: {"session": "<id>", "reference": [1, 2, 4], "labels": {"me": "1-7", "me_short": "8-16", ...}}
Event numbers are the exam page's (sequence_number + 1). Label "me*" = the enrolled candidate alone, "other" =
another single person, "multi" = more than one voice. Events not listed are skipped.

Enrollment audio is never stored, so the reference voice is built from the "reference" events (the candidate alone,
excluded from the tests): their single voice, concatenated, embedded once per model - as /voice/enroll would.
Every clip then goes through the same steps as VoiceVerifyService.analyse_voice() and _decide(), with each speaker
model's own thresholds. Diarization is shared (it does not depend on the speaker model).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.config import get_settings
from app.core.diarization import DiarizationConfig, DiarizationModel, postprocess_turns
from app.core.speaker_embedding import SpeakerEmbeddingModel
from app.core.vad import VadModel
from app.services.DetectionRulesService import RulesConfig, ScoreScale
from app.services.VoiceVerifyService import (STATUS_INCONCLUSIVE, STATUS_MATCH, ConsistencyConfig, _decide,
                                             _inconsistent, analyse_voice)
from app.utils.audio_utils import SAMPLE_RATE, decode_wav, normalize_quiet, slice_spans
from scripts.speaker_eval import data
from scripts.speaker_eval.diarization import SherpaSystem

# Speaker models compared, with thresholds (same, different). None: no calibrated thresholds - scores only.
MODELS = {
    "campplus-vox-en": ("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", (0.4028, 0.3188)),  # deployed
    "eres2net-vox-en": ("3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx", (0.3766, 0.3411)),  # LibriSpeech-calibrated
    "campplus-zh-en-adv": ("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", None),
    "wespeaker-r34-lm": ("wespeaker_en_voxceleb_resnet34_LM.onnx", None),
    "wespeaker-r221-lm": ("wespeaker_en_voxceleb_resnet221_LM.onnx", None),
    "wespeaker-r293-lm": ("wespeaker_en_voxceleb_resnet293_LM.onnx", None),
    "wespeaker-campplus-lm": ("wespeaker_en_voxceleb_CAM++_LM.onnx", None),
}
OUT = data.SERVICE_ROOT / "eval-data" / "real"


def parse_ranges(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def load_clips(session: str) -> dict[int, bytes]:
    db = sqlite3.connect(f"file:{data.EXAM_DB.as_posix()}?mode=ro", uri=True)
    rows = db.execute("select sequence_number, storage_key from audio_events where session_id = ? "
                      "order by sequence_number", (session,)).fetchall()
    return {seq + 1: (data.EXAM_AUDIO / key).read_bytes() for seq, key in rows if (data.EXAM_AUDIO / key).is_file()}


class CachedDiarizer:
    """The service's diarizer, run once per clip and reused for every speaker model."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def diarize(self, samples):
        key = hash(samples.tobytes())
        if key not in self.cache:
            self.cache[key] = self.model.diarize(samples)
        return self.cache[key]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    labels = {n: label for label, r in spec["labels"].items() for n in parse_ranges(r)}
    reference_events = spec["reference"]
    clips = load_clips(spec["session"])

    s = get_settings()
    diarizer = CachedDiarizer(DiarizationModel(DiarizationConfig(
        model=s.diarization_model, revision=s.diarization_revision, cache_dir=s.hf_home_dir, offline=True,
        threads=s.diarization_threads, min_speaker_seconds=s.diarization_min_speaker_seconds,
        merge_gap_seconds=s.diarization_merge_gap_seconds, min_overlap_seconds=s.diarization_min_overlap_seconds,
        min_turn_seconds=s.diarization_min_turn_seconds)))
    diarizer.model.load()
    vad = VadModel(s.vad_threshold)
    vad.load()

    # Reference voice: the single voice of each reference event, as the service would extract it.
    ref_voice = []
    for n in reference_events:
        samples, _ = normalize_quiet(decode_wav(clips[n]).samples)
        d = diarizer.diarize(samples)
        assert d.speaker_count == 1 and not d.overlaps, f"reference event {n} is not one voice"
        ref_voice.append(slice_spans(samples, d.speakers[0].exclusive))
    ref_voice = np.concatenate(ref_voice)

    # sherpa-onnx diarization (segmentation-3.0 ONNX), through the service's post-processing.
    sherpa = SherpaSystem(MODELS["campplus-vox-en"][0], 0.5)
    sherpa.load()
    post = DiarizationModel(DiarizationConfig())

    results = {"session": spec["session"], "reference": reference_events,
               "referenceVoiceSeconds": round(len(ref_voice) / SAMPLE_RATE, 1), "clips": []}
    for n in sorted(labels):
        if n not in clips or n in reference_events:
            continue
        samples, _ = normalize_quiet(decode_wav(clips[n]).samples)
        sh = postprocess_turns(sherpa.raw_turns(samples), len(samples) / SAMPLE_RATE, samples, post.config)
        results["clips"].append({"event": n, "label": labels[n], "seconds": round(len(samples) / SAMPLE_RATE, 1),
                                 "sherpaSpeakers": sh.speaker_count, "sherpaOverlap": round(sh.overlap_seconds, 2),
                                 "models": {}})

    for model_id, (file, thresholds) in MODELS.items():
        speaker = SpeakerEmbeddingModel(data.SERVICE_ROOT / "models" / "speaker" / file, num_threads=2)
        speaker.load()
        reference = speaker.embed(ref_voice)
        scale = ScoreScale(*(thresholds or (1.0, -1.0)), confident_seconds=s.speaker_confident_voice_seconds)
        runtime = SimpleNamespace(vad=vad, diarizer=diarizer, speaker=speaker,
                                  pipeline=SimpleNamespace(diarization_min_speech_seconds=s.diarization_min_speech_seconds),
                                  rules=RulesConfig(min_voice_seconds=s.speaker_min_segment_seconds),
                                  consistency=ConsistencyConfig(min_median=s.voice_consistency_min))
        for clip in results["clips"]:
            a = analyse_voice(runtime, clips[clip["event"]])
            row = {"status": a.status, "speakers": a.speaker_count, "overlap": round(a.overlap_seconds, 2),
                   "voiceSeconds": a.voice_seconds, "similarity": None, "consistency": a.consistency}
            if a.status is None:
                sim = float(a.embedding @ reference)
                status, _, _ = _decide(sim, a.voice_seconds, scale)
                if thresholds is None:
                    status = None
                elif _inconsistent(a, runtime.consistency) and status == STATUS_MATCH:
                    status = STATUS_INCONCLUSIVE
                row.update(status=status, similarity=round(sim, 4))
            clip["models"][model_id] = row
        print(f"{model_id} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{spec['session']}.results.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
