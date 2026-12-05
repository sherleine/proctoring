from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.services import VoiceVerifyService  # noqa: E402
from app.utils.audio_utils import decode_wav  # noqa: E402
from app.services.DetectionRulesService import RulesConfig, ScoreScale  # noqa: E402
from app.core.diarization import DiarizationConfig, DiarizationModel  # noqa: E402
from app.core.speaker_embedding import SpeakerEmbeddingModel  # noqa: E402
from app.core.vad import VadModel  # noqa: E402
from app.utils.audio_utils import SAMPLE_RATE, normalize_quiet, slice_spans  # noqa: E402

DB = SERVICE_ROOT.parent / "backend/src/Proctoring.Api/data/db/proctoring.db"


def seconds(spans) -> float:
    return round(float(sum(e - s for s, e in spans)), 3)


def r3(x):
    return None if x is None else round(float(x), 3)


def union_seconds(span_lists, duration: float, grid: float = 0.01) -> float:
    mask = np.zeros(max(1, int(np.ceil(duration / grid))), dtype=bool)
    for spans in span_lists:
        for s, e in spans:
            mask[int(s / grid):int(np.ceil(e / grid))] = True
    return round(float(mask.sum() * grid), 3)


def intersect_seconds(a, b) -> float:
    return round(float(sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)), 3)


class Embedder:

    def __init__(self, speaker: SpeakerEmbeddingModel, refs: dict[str, np.ndarray]):
        self.speaker, self.refs, self.store = speaker, refs, {}

    def __call__(self, samples, spans, tag: str) -> dict:
        audio = slice_spans(samples, spans)
        out = {"inputSeconds": round(len(audio) / SAMPLE_RATE, 3)}
        if len(audio) == 0:
            return {**out, "embedded": False, "why": "no audio"}
        try:
            emb = self.speaker.embed(audio)
        except ValueError as exc:
            return {**out, "embedded": False, "why": str(exc)}
        key = f"e{len(self.store)}"
        self.store[key] = emb
        return {**out, "embedded": True, "embeddingId": key, "tag": tag,
                "similarityToReferences": {ref: r3(emb @ vec) for ref, vec in self.refs.items()}}


def pairwise(emb_store, items: list[dict]) -> list[dict]:
    have = [i for i in items if i.get("embedded")]
    return [{"a": a["label"], "b": b["label"],
             "similarity": r3(emb_store[a["embeddingId"]] @ emb_store[b["embeddingId"]])}
            for i, a in enumerate(have) for b in have[i + 1:]]


def within_speaker(speaker: SpeakerEmbeddingModel, samples, spans, piece_seconds: float = 1.5) -> dict:
    audio = slice_spans(samples, spans)
    n = int(len(audio) // (piece_seconds * SAMPLE_RATE))
    out = {"pieceSeconds": piece_seconds, "pieces": n}
    if n < 2:
        return {**out, "why": "fewer than two pieces"}
    step = int(piece_seconds * SAMPLE_RATE)
    try:
        embs = np.stack([speaker.embed(audio[i * step:(i + 1) * step]) for i in range(n)])
    except ValueError as exc:
        return {**out, "why": str(exc)}
    sim = embs @ embs.T
    pairs = [float(sim[i, j]) for i in range(n) for j in range(i + 1, n)]
    out |= {"minPair": r3(min(pairs)), "medianPair": r3(np.median(pairs)),
            "pairs": [[i, j, r3(sim[i, j])] for i in range(n) for j in range(i + 1, n)]}
    best = None
    for mask in range(1, 2 ** (n - 1)):  # every split into two non-empty groups (piece 0 fixed in group A)
        b = [i for i in range(1, n) if mask >> (i - 1) & 1]
        a = [i for i in range(n) if i not in b]
        between = float(np.mean([sim[i, j] for i in a for j in b]))
        within_pairs = [sim[i, j] for g in (a, b) for x, i in enumerate(g) for j in g[x + 1:]]
        within = float(np.mean(within_pairs)) if within_pairs else None
        score = (within if within is not None else 1.0) - between
        if best is None or score > best[0]:
            best = (score, a, b, between, within)
    _, a, b, between, within = best
    return {**out, "split": {"groupA": a, "groupB": b, "betweenMean": r3(between), "withinMean": r3(within),
                             "secondsA": round(len(a) * piece_seconds, 1), "secondsB": round(len(b) * piece_seconds, 1)}}


def raw_segmentation(seg, activation: float, min_speaker_seconds: float) -> dict:
    data, windows = seg.data, seg.sliding_window
    n_chunks, n_frames, n_local = data.shape
    out = []
    for c in range(n_chunks):
        w = windows[c]
        step = w.duration / n_frames
        locals_ = []
        for k in range(n_local):
            active = data[c, :, k] > activation
            if not active.any():
                continue
            idx = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(np.int8), [0]])))
            spans = [(round(w.start + s * step, 2), round(w.start + e * step, 2)) for s, e in zip(idx[0::2], idx[1::2])]
            sec = float(active.sum() * step)
            locals_.append({"local": k, "activeSeconds": round(sec, 3), "keptByWindowFilter": sec >= min_speaker_seconds,
                            "spans": spans})
        both = (data[c] > activation).sum(axis=1) >= 2
        out.append({"window": c, "start": round(w.start, 2), "duration": round(w.duration, 2),
                    "activeLocalLabels": len(locals_), "keptLocalLabels": sum(l["keptByWindowFilter"] for l in locals_),
                    "simultaneousSeconds": round(float(both.sum() * step), 3), "locals": locals_})
    return {"shape": list(data.shape), "windows": out}


def custom_stage(d, samples, embed) -> dict:
    speakers = []
    for sp in d.speakers:
        turns = [(s, e) for s, e, who in d.turns if who == sp.label]
        speakers.append({"label": sp.label, "assignedSeconds": round(sp.speech_seconds, 3),
                         "turnSeconds": seconds(turns), "turns": [[s, e] for s, e in turns],
                         "exclusiveSeconds": round(sp.exclusive_seconds, 3), "rmsDbfs": r3(sp.rms_dbfs),
                         "camInput": embed(samples, sp.exclusive, f"custom:{sp.label}") | {"label": sp.label}})
    return {"speakerCount": d.speaker_count, "overlapSeconds": d.overlap_seconds,
            "overlaps": [[s, e] for s, e in d.overlaps], "pyannoteAnySpeechSeconds": d.speech_seconds,
            "speakers": speakers, "speakerPairs": pairwise(embed.store, [s["camInput"] for s in speakers])}


def full_pyannote(pipeline, samples, duration, embed) -> dict:
    import torch
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = pipeline({"waveform": torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0),
                        "sample_rate": SAMPLE_RATE, "uri": "clip"})
    regular, exclusive = out.speaker_diarization, out.exclusive_speaker_diarization
    overlap = [(round(s.start, 3), round(s.end, 3)) for s in regular.get_overlap()]
    speakers = []
    for label in sorted(regular.labels()):
        turns = [(round(s.start, 3), round(s.end, 3)) for s in regular.label_timeline(label)]
        excl = [(round(s.start, 3), round(s.end, 3)) for s in exclusive.label_timeline(label)]
        no_overlap = [(s, e) for s, e in excl]  # exclusive diarization still contains overlap moments (1 speaker each)
        speakers.append({"label": label, "assignedSeconds": seconds(turns), "turns": [[s, e] for s, e in turns],
                         "exclusiveDiarizationSeconds": seconds(excl),
                         "overlapInsideSeconds": intersect_seconds(turns, overlap),
                         "camInput": embed(samples, no_overlap, f"full:{label}") | {"label": label}})
    return {"seconds": round(time.perf_counter() - t0, 2), "speakerCount": len(speakers),
            "overlapSeconds": seconds(overlap), "overlaps": [[s, e] for s, e in overlap],
            "speechSeconds": union_seconds([s["turns"] for s in speakers], duration),
            "speakers": speakers, "speakerPairs": pairwise(embed.store, [s["camInput"] for s in speakers])}


def ref_label(key: str) -> str:
    """A stable, anonymous name for a Redis key: never the email (the key itself is not printed)."""
    return "ref-" + hashlib.sha256(key.encode()).hexdigest()[:8]


def load_references(settings) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Every stored reference voice: current per-exam keys and leftover per-email keys from before the fix.

    Metadata only (no email, no embedding values): label, kind, enrollment time, reference id, model, voice seconds,
    embedding norm/validity and the remaining TTL."""
    from app.clients.redis_client import get_redis_streams
    from app.services.VoiceReferenceStoreService import KEY_PREFIX
    client = get_redis_streams().client
    refs, meta = {}, []
    for pattern, kind in ((f"{KEY_PREFIX}:*", "per-exam"), ("voice_ref:*", "legacy-per-email")):
        for key in client.scan_iter(pattern):
            key = key.decode() if isinstance(key, bytes) else key
            raw = client.get(key)  # plain GET: no TTL change
            if raw is None:
                continue
            record = json.loads(raw)
            ref_id = ref_label(key)
            vec = np.asarray(record["embedding"], dtype=np.float32)
            refs[ref_id] = vec
            norm = float(np.linalg.norm(vec))
            meta.append({"ref": ref_id, "kind": kind,
                         "registeredAt": record.get("enrolledAt") or record.get("registeredAt"),
                         "referenceId": record.get("referenceId"), "modelVersion": record.get("modelVersion"),
                         "voiceSeconds": record.get("voiceSeconds"), "norm": r3(norm),
                         "embeddingValid": bool(np.all(np.isfinite(vec)) and abs(norm - 1.0) < 1e-3),
                         "ttlSeconds": client.ttl(key)})
    return refs, sorted(meta, key=lambda m: m["registeredAt"] or "")


def selected_reference(exam_id: str | None, email_id: str | None) -> str | None:
    """The label of the reference stored for this exam and email (computed locally; the email is never printed)."""
    if not (exam_id and email_id):
        return None
    from app.services.VoiceReferenceStoreService import _key
    return ref_label(_key(exam_id, email_id))


def describe_recording(runtime, raw: bytes) -> tuple[dict, np.ndarray | None]:
    """Durations, speakers, clipping and embedding validity of one recording, through the production analysis."""
    from app.utils.audio_utils import clipped_ratio, peak_dbfs, rms_dbfs
    audio = decode_wav(raw)
    a = VoiceVerifyService.analyse_voice(runtime, raw)
    e = a.embedding
    norm = None if e is None else float(np.linalg.norm(e))
    return ({"audioSeconds": round(audio.duration_seconds, 2), "speechSeconds": round(a.speech_seconds, 2),
             "speakerCount": a.speaker_count, "overlapSeconds": a.overlap_seconds, "voiceSeconds": a.voice_seconds,
             "rmsDbfs": r3(rms_dbfs(audio.samples)), "peakDbfs": r3(peak_dbfs(audio.samples)),
             "clippedRatio": r3(clipped_ratio(audio.samples)), "status": a.status or "voice", "reason": a.reason,
             "embeddingValid": e is not None and bool(np.all(np.isfinite(e))) and abs(norm - 1.0) < 1e-3}, e)


def compare_enrollment(args, settings, runtime, refs, ref_meta, rows) -> None:
    """--enrollment: an enrollment recording against exam clips (and the stored references)."""
    enrollment, enrollment_emb = describe_recording(runtime, args.enrollment.read_bytes())
    chosen = selected_reference(args.exam, args.email)
    report = {"generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"), "enrollment": enrollment,
              "selectedReference": chosen if chosen in refs else None,
              "references": ref_meta, "clips": []}
    if chosen and chosen not in refs:
        print(f"no reference stored for the given exam and email (label {chosen})")
    if enrollment_emb is not None:
        report["enrollment"]["similarityToReferences"] = {k: r3(enrollment_emb @ v) for k, v in refs.items()}
    print(f"enrollment: {enrollment['audioSeconds']}s audio, {enrollment['speechSeconds']}s speech, "
          f"{enrollment['speakerCount']} speaker(s), {enrollment['voiceSeconds']}s voice, "
          f"clipped {enrollment['clippedRatio']}, embedding valid={enrollment['embeddingValid']}")
    for m in ref_meta:
        mark = " <- selected" if m["ref"] == report["selectedReference"] else ""
        print(f"  {m['ref']} {m['kind']:<16} enrolled {m['registeredAt']} id {str(m['referenceId'])[:8]} "
              f"voice {m['voiceSeconds']}s ttl {m['ttlSeconds']}s valid={m['embeddingValid']}{mark}")
    sims = []
    for session_id, event_id, seq, started_at, _, storage_key, _ in rows:
        path = settings.audio_root / storage_key
        if not path.is_file():
            continue
        if args.limit and len(report["clips"]) >= args.limit:
            break
        clip, emb = describe_recording(runtime, path.read_bytes())
        clip |= {"eventId": event_id, "sequence": seq, "startedAtUtc": started_at}
        if emb is not None:
            clip["similarityToEnrollment"] = None if enrollment_emb is None else r3(emb @ enrollment_emb)
            if report["selectedReference"]:
                clip["similarityToSelectedReference"] = r3(emb @ refs[report["selectedReference"]])
            if clip["similarityToEnrollment"] is not None:
                sims.append(clip["similarityToEnrollment"])
        report["clips"].append(clip)
        print(f"{seq:4} {clip['audioSeconds']:5.1f}s voice {clip['voiceSeconds']:4.1f}s rms {clip['rmsDbfs']} "
              f"{clip['status']:<20} vs enrollment {clip.get('similarityToEnrollment')} "
              f"vs reference {clip.get('similarityToSelectedReference')}", flush=True)
    if sims:
        report["summary"] = {"clipsCompared": len(sims), "medianSimilarityToEnrollment": r3(np.median(sims)),
                             "minSimilarityToEnrollment": r3(min(sims)), "maxSimilarityToEnrollment": r3(max(sims))}
        print("summary:", report["summary"])
    (args.out / "enrollment_diagnostic.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out / 'enrollment_diagnostic.json'} (no emails, no embeddings)")


def likely_reference(ref_meta, session_created: str) -> str | None:
    created = session_created.replace(" ", "T")
    earlier = [m for m in ref_meta if (m["registeredAt"] or "") <= created + "Z"]
    return earlier[-1]["ref"] if earlier else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--session", default=None)
    ap.add_argument("--mode", choices=["full", "segmentation"], default=None,
                    help="diarization mode for the production path (default: DIARIZATION_MODE)")
    ap.add_argument("--enrollment", type=Path, default=None,
                    help="an enrollment WAV: compare it with the exam clips (of --session) instead of the full report")
    ap.add_argument("--exam", default=None, help="with --email: mark the reference stored for this exam")
    ap.add_argument("--email", default=None, help="with --exam: used only to find the key locally, never printed")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    vad = VadModel(settings.vad_threshold)
    speaker = SpeakerEmbeddingModel(settings.speaker_model_file, settings.speaker_threads)
    dcfg = DiarizationConfig(model=settings.diarization_model, revision=settings.diarization_revision,
                             mode=args.mode or settings.diarization_mode,
                             cache_dir=settings.hf_home_dir, offline=True, threads=settings.diarization_threads,
                             min_speaker_seconds=settings.diarization_min_speaker_seconds,
                             merge_gap_seconds=settings.diarization_merge_gap_seconds,
                             min_overlap_seconds=settings.diarization_min_overlap_seconds)
    diarizer = DiarizationModel(dcfg, token=settings.hf_token.get_secret_value() if settings.hf_token else None)
    vad.load(); speaker.load(); diarizer.load()
    # The same loaded pipeline, interpreted without the per-window / per-group duration filters: shows what they drop.
    unfiltered = DiarizationModel(replace(dcfg, mode="segmentation", min_speaker_seconds=0.01, min_turn_seconds=0.0))
    legacy = DiarizationModel(replace(dcfg, mode="segmentation"))  # _interpret only: needs no loaded model
    rules = RulesConfig(overlap_min_seconds=settings.overlap_min_seconds, background_level_db=settings.background_level_db,
                        min_voice_seconds=settings.speaker_min_segment_seconds)
    scale = ScoreScale(same=settings.speaker_same_threshold, different=settings.speaker_different_threshold)
    runtime = SimpleNamespace(vad=vad, diarizer=diarizer, speaker=speaker, rules=rules, scale=scale,
                              pipeline=SimpleNamespace(diarization_min_speech_seconds=settings.diarization_min_speech_seconds))

    from app.services.ProcessingPipelineService import ProcessingPipeline
    tier1 = ProcessingPipeline(None, vad, speaker, diarizer, settings.diarization_min_speech_seconds, rules, scale)

    refs, ref_meta = load_references(settings)
    embed = Embedder(speaker, refs)

    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    rows = db.execute("""select e.session_id, e.event_id, e.sequence_number, e.started_at, e.duration_seconds,
                                e.storage_key, s.created_at
                         from audio_events e join sessions s on s.id = e.session_id
                         where e.storage_key is not null order by e.started_at""").fetchall()
    if args.session:
        rows = [r for r in rows if r[0] == args.session]
    if args.enrollment:
        compare_enrollment(args, settings, runtime, refs, ref_meta, rows)
        return

    clips, clip_embeddings = [], []
    for session_id, event_id, seq, started_at, _, storage_key, session_created in rows:
        path = settings.audio_root / storage_key
        if not path.is_file():
            continue
        if args.limit and len(clips) >= args.limit:
            break
        audio = decode_wav(path.read_bytes())
        samples, gain = normalize_quiet(audio.samples)
        duration = audio.duration_seconds
        t0 = time.perf_counter()

        v = vad.detect(samples)
        clip = {"eventId": event_id, "sessionId": session_id, "sequence": seq, "startedAtUtc": started_at,
                "file": storage_key, "durationSeconds": round(duration, 3), "appliedGainDb": gain,
                "likelyReference": likely_reference(ref_meta, session_created),
                "vad": {"speechSeconds": v.speech_seconds, "verified": v.verified,
                        "segments": [[s, e] for s, e in v.segments], "meanProbability": v.mean_speech_probability}}
        # whole-clip voice: all VAD speech, ignoring diarization (an upper bound on what CAM++ could get)
        clip["allVadSpeechVoice"] = embed(samples, v.segments, "vad:all") | {"label": "vad:all"}
        if clip["allVadSpeechVoice"].get("embedded"):
            clip_embeddings.append((event_id, session_id, clip["allVadSpeechVoice"]["embeddingId"]))

        # current production decision (unchanged code path), scored against every reference
        a = VoiceVerifyService.analyse_voice(runtime, path.read_bytes())
        clip["currentVerify"] = {"status": a.status or "voice", "reason": a.reason, "distinctVoices": a.speaker_count,
                                 "overlapSeconds": a.overlap_seconds, "voiceSecondsToCamPP": a.voice_seconds,
                                 "similarityToReferences": None if a.embedding is None else
                                 {ref: r3(a.embedding @ vec) for ref, vec in refs.items()}}
        # Tier 1 (exam analysis) review observations through the production pipeline
        result = tier1.analyse(path.read_bytes(), session_id, event_id, "diagnostic")
        clip["currentTier1"] = sorted({o["observationType"] for o in result.observations if o["category"] == "review"})

        if v.verified and v.speech_seconds >= settings.diarization_min_speech_seconds:
            import torch
            with torch.inference_mode():
                seg = diarizer._pipeline.get_segmentations(
                    {"waveform": torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0),
                     "sample_rate": SAMPLE_RATE, "uri": "clip"})
            d = legacy._interpret(seg.data, seg.sliding_window, duration, samples)
            u = unfiltered._interpret(seg.data, seg.sliding_window, duration, samples)
            clip["rawSegmentation"] = raw_segmentation(seg, dcfg.activation, dcfg.min_speaker_seconds)
            clip["customStitching"] = custom_stage(d, samples, embed)
            prod = diarizer.diarize(samples)
            clip["productionDiarization"] = custom_stage(prod, samples, embed) | {"mode": dcfg.mode}
            clip["withinSpeaker"] = {sp.label: within_speaker(speaker, samples, sp.exclusive) for sp in prod.speakers}
            clip["customStitchingUnfiltered"] = {
                "speakerCount": u.speaker_count,
                "speakers": [{"label": s.label, "assignedSeconds": round(s.speech_seconds, 3)} for s in u.speakers]}
            all_turns = [[(s, e)] for s, e, _ in d.turns]
            clip["speechFunnel"] = {
                "1_vadSpeech": v.speech_seconds,
                "2_pyannoteAnyLocalSpeaker": d.speech_seconds,
                "3_stitchedGroupsUnfiltered": union_seconds([[(s, e)] for s, e, _ in u.turns], duration),
                "4_keptSpeakersTurns": union_seconds(all_turns, duration),
                "5_exclusiveAllSpeakers": round(sum(s.exclusive_seconds for s in d.speakers), 3),
                "6_toCamPP_verifyPath": a.voice_seconds,
            }
            clip["fullPyannote"] = full_pyannote(diarizer._pipeline, samples, duration, embed)
        clip["processingSeconds"] = round(time.perf_counter() - t0, 2)
        clips.append(clip)
        print(f"{len(clips):3d} {event_id[:8]} {duration:5.1f}s vad={v.speech_seconds:4.1f} "
              f"current={clip['currentVerify']['status']:<20} "
              f"custom={clip.get('customStitching', {}).get('speakerCount', '-')} "
              f"full={clip.get('fullPyannote', {}).get('speakerCount', '-')}", flush=True)

    # clip-to-clip: the whole-VAD-speech voice of each clip against every other clip (same candidate across clips)
    cross = []
    for i, (ea, sa, ka) in enumerate(clip_embeddings):
        for eb, sb, kb in clip_embeddings[i + 1:]:
            cross.append({"a": ea, "b": eb, "sameSession": sa == sb,
                          "similarity": r3(embed.store[ka] @ embed.store[kb])})

    report = {"generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "settings": {"vadThreshold": settings.vad_threshold, "sameThreshold": scale.same,
                           "differentThreshold": scale.different, "minVoiceSeconds": rules.min_voice_seconds,
                           "diarization": {k: getattr(dcfg, k) for k in ("mode", "activation", "min_speaker_seconds",
                                           "min_turn_seconds", "merge_gap_seconds", "min_overlap_seconds",
                                           "link_agreement", "min_link_seconds")},
                           "speakerModel": speaker.model_id, "diarizationModel": diarizer.model_id},
              "references": ref_meta, "clips": clips, "crossClip": cross}
    (args.out / "voice_diagnostic.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    np.savez(args.out / "voice_embeddings.npz", **embed.store, **{f"ref_{k}": v for k, v in refs.items()})
    print(f"wrote {args.out / 'voice_diagnostic.json'} ({len(clips)} clips)")


if __name__ == "__main__":
    main()
