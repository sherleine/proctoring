import logging
from dataclasses import dataclass

import numpy as np
import redis

from app.core.errors import AudioToolMissingError, InvalidAudioError, ServiceUnavailableError
from app.core.vad import MIN_SPEECH_SECONDS
from app.utils import audio_utils
from app.utils.audio_utils import SAMPLE_RATE, slice_spans

log = logging.getLogger(__name__)

STATUS_NO_SPEECH = "no_speech"
STATUS_INSUFFICIENT_SPEECH = "insufficient_speech"
STATUS_MULTIPLE_SPEAKERS = "multiple_speakers"
STATUS_UNUSABLE_AUDIO = "unusable_audio"
STATUS_REGISTERED = "registered"
STATUS_NOT_ENROLLED = "not_enrolled"
STATUS_MATCH = "match"
STATUS_MISMATCH = "mismatch"
# Not positively matched. Flagged like a mismatch so a short or mixed clip never lets another voice pass.
STATUS_INCONCLUSIVE = "inconclusive"

DESCRIPTIONS = {
    STATUS_REGISTERED: "The candidate's voice has been registered as the reference voice. Only one speaker was detected.",
    STATUS_MATCH: "The candidate's voice matches the registered voice. Only one speaker was detected.",
    STATUS_MISMATCH: "The voice does not match the candidate's registered voice. Only one speaker was detected.",
    STATUS_INCONCLUSIVE: "The voice could not be confirmed as the candidate's registered voice. This is treated as "
                         "a proctoring violation.",
    STATUS_MULTIPLE_SPEAKERS: "More than one speaker was detected. This is a proctoring violation, whether or not one "
                              "of the voices matches the registered candidate.",
    STATUS_NO_SPEECH: "No speech was detected, so the voice was not verified. This is not a successful match, and "
                      "not a violation by itself.",
    STATUS_INSUFFICIENT_SPEECH: "The speech was too short to process, so the voice was not verified. This is not a "
                                "successful match, and not a violation by itself.",
    STATUS_UNUSABLE_AUDIO: "The recording could not be used as the reference voice. Please record again.",
    STATUS_NOT_ENROLLED: "No voice is enrolled for this candidate and exam, so the voice was not verified. This is "
                         "not a successful match, and not a violation by itself.",
}
FLAGGED_STATUSES = frozenset({STATUS_MISMATCH, STATUS_MULTIPLE_SPEAKERS, STATUS_INCONCLUSIVE})


@dataclass(frozen=True)
class EnrollmentConfig:
    min_voice_seconds: float = 12.0
    max_clipped_ratio: float = 0.01
    # Extra speakers with less solo speech than this are ignored when enrolling: segmentation-3.0 often reports a
    # single voice as two overlapping ones. Exam clips keep them, since a quiet background voice never speaks alone.
    min_exclusive_seconds: float = 0.35


@dataclass(frozen=True)
class ConsistencyConfig:
    """Second-voice check independent of diarization: pieces of one voice agree with each other, pieces of two
    voices do not. Below min_median a match becomes inconclusive and an enrollment is rejected (-1 disables it)."""
    min_median: float = 0.19
    piece_seconds: float = 1.5
    hop_seconds: float = 0.75
    min_pieces: int = 3
    max_pieces: int = 40


def voice_consistency(speaker, voice: np.ndarray, cfg: ConsistencyConfig) -> float | None:
    size, hop = int(cfg.piece_seconds * SAMPLE_RATE), int(cfg.hop_seconds * SAMPLE_RATE)
    starts = list(range(0, len(voice) - size + 1, hop))
    if len(starts) > cfg.max_pieces:
        starts = [starts[round(k)] for k in np.linspace(0, len(starts) - 1, cfg.max_pieces)]
    pieces = []
    for start in starts:
        try:
            pieces.append((start, speaker.embed(voice[start:start + size])))
        except ValueError:
            continue
    if len(pieces) < cfg.min_pieces:
        return None
    sims = [float(a @ b) for i, (sa, a) in enumerate(pieces) for sb, b in pieces[i + 1:] if sb - sa >= size]
    return round(float(np.median(sims)), 4) if sims else None


def _inconsistent(a: "VoiceAnalysis", cfg: ConsistencyConfig) -> bool:
    return a.consistency is not None and a.consistency < cfg.min_median


@dataclass
class VoiceAnalysis:
    status: str | None  # None: exactly one voice with enough speech, and `embedding` is set
    reason: str | None
    speech_seconds: float
    speaker_count: int | None
    overlap_seconds: float
    voice_seconds: float
    embedding: np.ndarray | None = None
    vad_shadow: dict | None = None
    embedding_failed: bool = False
    consistency: float | None = None


def _voices_detail(d) -> str:
    return f"{d.speaker_count} voices" + (f", {d.overlap_seconds:.1f} s of overlapping speech" if d.overlaps else "")


def vad_shadow(vad, diarization) -> dict:
    shadow = {"sileroVerified": vad.verified, "sileroSpeechSeconds": round(vad.speech_seconds, 3),
              "minSpeechSeconds": MIN_SPEECH_SECONDS}
    if diarization is None:
        return {**shadow, "pyannoteAvailable": False, "pyannoteVerified": None, "pyannoteSpeechSeconds": None,
                "agree": None, "speechSecondsDelta": None,
                "reason": "not diarized (gated by Silero: too little speech)"}
    pyannote_seconds = diarization.speech_seconds
    pyannote_verified = pyannote_seconds >= MIN_SPEECH_SECONDS
    return {**shadow, "pyannoteAvailable": True, "pyannoteVerified": pyannote_verified,
            "pyannoteSpeechSeconds": pyannote_seconds, "agree": pyannote_verified == vad.verified,
            "speechSecondsDelta": round(pyannote_seconds - vad.speech_seconds, 3)}


def _log_vad_shadow(step: str, exam_id: str, email_id: str, a: "VoiceAnalysis") -> None:
    if a.vad_shadow is None:
        return
    level = logging.INFO if a.vad_shadow["pyannoteAvailable"] else logging.DEBUG
    log.log(level, "VAD shadow comparison (Silero vs pyannote-derived)",
            extra={"step": step, "examId": exam_id, "emailId": email_id, "decisionStatus": a.status or "voice",
                   **a.vad_shadow})


def _ensure_models(runtime) -> None:
    if runtime.diarizer is None or runtime.speaker is None:
        raise ServiceUnavailableError("Voice enrollment/verification needs diarization and the speaker model both "
                                      "enabled (DIARIZATION_ENABLED, speaker model) - at least one is off")


def _to_wav(raw: bytes, filename: str) -> bytes:
    if not raw:
        raise InvalidAudioError("voice file is empty")
    try:
        return audio_utils.to_16k_mono_wav(raw, filename) if audio_utils.needs_conversion(raw, filename) else raw
    except FileNotFoundError as exc:
        raise AudioToolMissingError("ffmpeg is not installed / not on PATH - install ffmpeg to accept uploads here, "
                                    "or upload a 16 kHz mono PCM16 .wav directly") from exc
    except ValueError as exc:
        raise InvalidAudioError(str(exc)) from exc


def analyse_voice(runtime, wav_bytes: bytes, min_exclusive_seconds: float | None = None) -> VoiceAnalysis:
    samples, _gain = audio_utils.normalize_quiet(audio_utils.decode_wav(wav_bytes).samples)
    min_diarize = runtime.pipeline.diarization_min_speech_seconds
    min_voice = runtime.rules.min_voice_seconds

    vad = runtime.vad.detect(samples)
    if not vad.verified:
        return VoiceAnalysis(STATUS_NO_SPEECH, "No speech was detected.", vad.speech_seconds, None, 0.0, 0.0,
                             vad_shadow=vad_shadow(vad, None))
    if vad.speech_seconds < min_diarize:
        return VoiceAnalysis(STATUS_INSUFFICIENT_SPEECH,
                             f"Only {vad.speech_seconds:.1f} s of speech; at least {min_diarize:.1f} s is needed to "
                             "check how many voices there are.", vad.speech_seconds, None, 0.0, 0.0,
                             vad_shadow=vad_shadow(vad, None))

    d = runtime.diarizer.diarize(samples, min_exclusive_seconds=min_exclusive_seconds)
    shadow = vad_shadow(vad, d)
    if d.speaker_count > 1 or d.overlaps:
        return VoiceAnalysis(STATUS_MULTIPLE_SPEAKERS, f"More than one voice was detected ({_voices_detail(d)}).",
                             vad.speech_seconds, d.speaker_count, d.overlap_seconds, 0.0, vad_shadow=shadow)
    if d.speaker_count == 0:
        return VoiceAnalysis(STATUS_INSUFFICIENT_SPEECH, "No voice was long enough to analyse.",
                             vad.speech_seconds, 0, 0.0, 0.0, vad_shadow=shadow)

    voice = slice_spans(samples, d.speakers[0].exclusive)
    voice_seconds = round(len(voice) / SAMPLE_RATE, 2)
    if voice_seconds < min_voice:
        return VoiceAnalysis(STATUS_INSUFFICIENT_SPEECH,
                             f"Only {voice_seconds:.1f} s of the voice could be used; at least {min_voice:.1f} s is "
                             "needed to compare voices.", vad.speech_seconds, 1, 0.0, voice_seconds, vad_shadow=shadow)
    try:
        embedding = runtime.speaker.embed(voice)
    except ValueError as exc:
        return VoiceAnalysis(STATUS_INSUFFICIENT_SPEECH, f"No voice embedding could be computed ({exc}).",
                             vad.speech_seconds, 1, 0.0, voice_seconds, vad_shadow=shadow, embedding_failed=True)
    consistency = voice_consistency(runtime.speaker, voice, runtime.consistency)
    return VoiceAnalysis(None, None, vad.speech_seconds, 1, 0.0, voice_seconds, embedding, vad_shadow=shadow,
                         consistency=consistency)


def _store_call(fn, *args):
    try:
        return fn(*args)
    except redis.RedisError as exc:
        raise ServiceUnavailableError(f"Reference-voice storage (Redis) is unavailable: {type(exc).__name__}") from exc


def _common(a: VoiceAnalysis) -> dict:
    return {"distinctVoices": a.speaker_count, "speechSeconds": round(a.speech_seconds, 2),
            "overlapSeconds": a.overlap_seconds, "voiceSeconds": a.voice_seconds, "voiceConsistency": a.consistency}


def _response(runtime, a: VoiceAnalysis | None, *, enrolled: bool, status: str, reason: str) -> dict:
    common = _common(a) if a is not None else {"distinctVoices": None, "speechSeconds": 0.0, "overlapSeconds": 0.0,
                                               "voiceSeconds": 0.0, "voiceConsistency": None}
    return {"enrolled": enrolled, "valid": False, "verified": False, "status": status, "proctoringFlagged": False,
            "description": DESCRIPTIONS[status], "reason": reason, **common, "similarity": None,
            "threshold": runtime.scale.same, "mismatchThreshold": None, "combinedClips": 0,
            "combinedVoiceSeconds": None}


def _enrollment_problem(cfg: EnrollmentConfig, clipped: float, a: VoiceAnalysis,
                        consistency: ConsistencyConfig) -> tuple[str, str] | None:
    if clipped > cfg.max_clipped_ratio:
        return STATUS_UNUSABLE_AUDIO, (f"The recording is distorted ({clipped:.1%} of the audio is clipped). Move a "
                                       "little away from the microphone or speak more softly.")
    if a.embedding_failed:
        return STATUS_UNUSABLE_AUDIO, a.reason
    if a.status is not None:
        return a.status, a.reason
    if a.voice_seconds < cfg.min_voice_seconds:
        return STATUS_INSUFFICIENT_SPEECH, (f"Only {a.voice_seconds:.1f} s of the voice could be used; at least "
                                            f"{cfg.min_voice_seconds:.1f} s is needed to enroll.")
    if _inconsistent(a, consistency):
        return STATUS_MULTIPLE_SPEAKERS, (f"The recording does not sound like one voice throughout (consistency "
                                          f"{a.consistency:.2f}, below {consistency.min_median:.2f}): another voice "
                                          "may be mixed in.")
    e = a.embedding
    if e is None or not np.all(np.isfinite(e)) or abs(float(np.linalg.norm(e)) - 1.0) > 1e-3:
        return STATUS_UNUSABLE_AUDIO, "No valid voice embedding could be computed from this recording."
    return None


def same_model(reference_model: str, current_model: str | None) -> bool:
    """A reference without a recorded model predates model versioning and is accepted until its TTL expires."""
    return not reference_model or current_model is None or reference_model == current_model


def _current_model(runtime) -> str | None:
    return runtime.speaker.model_id if runtime.speaker is not None else None


def enrollment_status(runtime, exam_id: str, email_id: str) -> dict:
    stored = _store_call(runtime.voice_reference_store.get, exam_id, email_id)
    return {"enrolled": stored is not None and same_model(stored.model_version, _current_model(runtime))}


def enroll(runtime, exam_id: str, email_id: str, raw: bytes, filename: str) -> dict:
    _ensure_models(runtime)
    wav = _to_wav(raw, filename)
    cfg = runtime.enrollment
    clipped = audio_utils.clipped_ratio(audio_utils.decode_wav(wav).samples)
    a = analyse_voice(runtime, wav, cfg.min_exclusive_seconds)
    _log_vad_shadow("enroll", exam_id, email_id, a)
    problem = _enrollment_problem(cfg, clipped, a, runtime.consistency)
    if problem is not None:
        status, reason = problem
        log.info("Voice enrollment rejected", extra={"examId": exam_id, "emailId": email_id, "status": status,
                                                      "distinctVoices": a.speaker_count, "voiceSeconds": a.voice_seconds,
                                                      "clippedRatio": round(clipped, 4)})
        return _response(runtime, a, enrolled=False, status=status,
                         reason=f"{reason} Nothing was stored: please record again, alone and clearly.")
    reference = _store_call(runtime.voice_reference_store.enroll, exam_id, email_id, a.embedding,
                            runtime.speaker.model_id, a.voice_seconds)
    log.info("Voice enrollment decided", extra={"examId": exam_id, "emailId": email_id, "status": STATUS_REGISTERED,
                                                 "referenceId": reference.reference_id,
                                                 "distinctVoices": a.speaker_count, "voiceSeconds": a.voice_seconds})
    return _response(runtime, a, enrolled=True, status=STATUS_REGISTERED,
                     reason=f"This voice ({a.voice_seconds:.1f} s) is now the reference voice for this exam; any "
                            "earlier enrollment for this exam was replaced.")


def _decide(similarity: float, voice_seconds: float, scale) -> tuple[str, str, float | None]:
    same, different = scale.same, scale.different_for(voice_seconds)
    if similarity >= same:
        return STATUS_MATCH, "The voice matches the registered reference voice.", different
    if different is not None and similarity <= different:
        return STATUS_MISMATCH, (f"The voice does not match the registered reference voice (similarity "
                                 f"{similarity:.3f}, clearly different at or below {different:.3f})."), different
    if different is None:  # too short to rule the candidate out
        return STATUS_INCONCLUSIVE, (f"Similarity {similarity:.3f} is below the same-voice threshold ({same:.3f}), "
                                     f"but only {voice_seconds:.1f} s of voice was usable; at least "
                                     f"{scale.confident_seconds:.1f} s is needed to call it a different voice."), None
    return STATUS_INCONCLUSIVE, (f"Similarity {similarity:.3f} is between the clearly-different ({different:.3f}) and "
                                 f"same-voice ({same:.3f}) thresholds: neither a match nor a mismatch."), different


def _decisive_seconds(a: VoiceAnalysis) -> float:
    """Diarized turns can include pauses, so never count more voice than Silero heard as speech."""
    return min(a.voice_seconds, a.speech_seconds)


def _second_voice_heard(runtime, wav: bytes) -> str | None:
    if runtime.second_voice is None:
        return None
    samples, _gain = audio_utils.normalize_quiet(audio_utils.decode_wav(wav).samples)
    d = runtime.second_voice.diarize(samples)
    if d is None or (d.speaker_count <= 1 and not d.overlaps):
        return None
    return _voices_detail(d)


def _combine_with_recent(recent: list[tuple[np.ndarray, float]], a: VoiceAnalysis, scale):
    total, seconds, added = a.embedding * a.voice_seconds, a.voice_seconds, 0
    for embedding, clip_seconds in recent:
        if seconds >= scale.confident_seconds:
            break
        if float(embedding @ a.embedding) < scale.same:
            continue
        total, seconds, added = total + embedding * clip_seconds, seconds + clip_seconds, added + 1
    if added == 0 or seconds < scale.confident_seconds:
        return None
    return total / np.linalg.norm(total), round(seconds, 2), added


def verify(runtime, exam_id: str, email_id: str, raw: bytes, filename: str) -> dict:
    _ensure_models(runtime)
    store = runtime.voice_reference_store
    stored = _store_call(store.get, exam_id, email_id)
    wav = _to_wav(raw, filename)
    if stored is None:
        log.info("Voice verification decided", extra={"examId": exam_id, "emailId": email_id,
                                                       "status": STATUS_NOT_ENROLLED, "valid": False,
                                                       "proctoringFlagged": False})
        return _response(runtime, None, enrolled=False, status=STATUS_NOT_ENROLLED,
                         reason="No voice is enrolled for this candidate and exam (never enrolled, or the enrollment "
                                "expired). Enroll before the exam.")
    if not same_model(stored.model_version, _current_model(runtime)):
        log.warning("Voice verification decided: reference from another speaker model",
                    extra={"examId": exam_id, "emailId": email_id, "status": STATUS_NOT_ENROLLED,
                           "referenceId": stored.reference_id, "referenceModel": stored.model_version,
                           "currentModel": _current_model(runtime)})
        return _response(runtime, None, enrolled=False, status=STATUS_NOT_ENROLLED,
                         reason="The enrolled voice was recorded with a different speaker model than the one in use "
                                "now, so it cannot be compared. Enroll again before the exam.")
    reference = stored.embedding
    a = analyse_voice(runtime, wav)
    _log_vad_shadow("verify", exam_id, email_id, a)

    scale = runtime.scale
    similarity, different, combined_clips, combined_seconds, second_voice = None, None, 0, None, None
    if a.status == STATUS_MULTIPLE_SPEAKERS:
        verified, status, reason = False, a.status, a.reason
    elif a.status is not None:
        verified, status, reason = False, a.status, f"{a.reason} Nothing to verify in this recording."
    else:
        verified = True
        similarity = float(a.embedding @ reference)
        status, reason, different = _decide(similarity, _decisive_seconds(a), scale)
        if status == STATUS_INCONCLUSIVE and different is None:
            combined = _combine_with_recent(_store_call(store.recent, exam_id, email_id, _current_model(runtime)), a, scale)
            if combined is not None:
                embedding, combined_seconds, combined_clips = combined
                clip_similarity, similarity = similarity, float(embedding @ reference)
                status, combined_reason, different = _decide(similarity, combined_seconds, scale)
                reason = (f"This clip alone has only {a.voice_seconds:.1f} s of voice (similarity "
                          f"{clip_similarity:.3f}); judged together with {combined_clips} recent clip(s) of the same "
                          f"voice ({combined_seconds:.1f} s in total): {combined_reason}")
        ccfg = runtime.consistency
        if _inconsistent(a, ccfg) and status in (STATUS_MATCH, STATUS_INCONCLUSIVE):
            note = (f"The clip does not sound like one voice throughout (consistency {a.consistency:.2f}, below "
                    f"{ccfg.min_median:.2f}): another voice may be mixed in.")
            if status == STATUS_MATCH:
                status, reason = STATUS_INCONCLUSIVE, f"Similarity {similarity:.3f} matches the registered voice, but: {note}"
            else:
                reason = f"{reason} Also: {note}"
        second_voice = _second_voice_heard(runtime, wav) if status == STATUS_MATCH else None
        if second_voice:
            status, reason = STATUS_INCONCLUSIVE, (f"Similarity {similarity:.3f} matches the registered voice, but a "
                                                   f"second check heard more than one voice ({second_voice}).")
        # Only clips that matched on their own are kept for judging later short clips.
        if status == STATUS_MATCH and combined_clips == 0:
            _store_call(store.add_recent, exam_id, email_id, a.embedding, a.voice_seconds,
                        _current_model(runtime))
    valid = status == STATUS_MATCH
    flagged = status in FLAGGED_STATUSES
    log.info("Voice verification decided", extra={"examId": exam_id, "emailId": email_id, "status": status,
                                                   "referenceId": stored.reference_id, "valid": valid, "proctoringFlagged": flagged,
                                                   "distinctVoices": a.speaker_count, "similarity": similarity,
                                                   "voiceSeconds": a.voice_seconds, "mismatchThreshold": different,
                                                   "combinedClips": combined_clips,
                                                   "voiceConsistency": a.consistency, "secondVoice": second_voice,
                                                   "combinedVoiceSeconds": combined_seconds})
    return {"enrolled": True, "valid": valid, "verified": verified, "status": status, "proctoringFlagged": flagged,
            "description": DESCRIPTIONS[status], "reason": reason, **_common(a),
            "similarity": None if similarity is None else round(similarity, 4), "threshold": scale.same,
            "mismatchThreshold": different, "combinedClips": combined_clips, "combinedVoiceSeconds": combined_seconds}
