"""Voice verify: one uploaded audio clip for one exam/candidate -> {"valid", "status", "reason", ...}
(+ the full AnalysisResult). Audio only: no video is accepted, recorded or analysed.

One pass of the full pipeline (ProcessingPipelineService: VAD -> diarization -> CAM++ -> ASR -> Tier 1
observations -> Tier 2 LLM review when enabled) answers both questions at once:

  1. Is this still the registered candidate's voice? (decide() below)
     - Exactly one voice, nothing registered yet for this examid+emailid -> valid, and it becomes the
       registered reference for the rest of the exam.
     - Exactly one voice matching the reference -> valid. Not matching -> violation (reference never overwritten).
     - Two or more distinct voices -> violation, always, even if one of them is the registered voice.
     - No speech / nothing to embed -> violation (an unreadable request is never "valid").
  2. Did the proctoring checks flag the clip? (ReviewSummaryService.summarize)

"valid" and "status" answer question 1 only. Question 2 is reported separately in "proctoringFlagged" (its
explanation is appended to "reason"); a proctoring flag or LLM review never turns a voice match into invalid.
"""
import logging
import uuid

import numpy as np
import redis

from app.core.errors import AudioToolMissingError, InvalidAudioError, ServiceUnavailableError
from app.services.ReviewSummaryService import summarize
from app.utils import audio_utils

log = logging.getLogger(__name__)

# Machine-readable outcome of the voice check ("status" in the response).
STATUS_REGISTERED = "registered"                    # first valid clip: this voice is now the reference
STATUS_MATCH = "match"                              # same voice as the reference
STATUS_MISMATCH = "mismatch"                        # a different voice than the reference
STATUS_MULTIPLE_SPEAKERS = "multiple_speakers"      # two or more distinct voices in the clip
STATUS_INSUFFICIENT_SPEECH = "insufficient_speech"  # not enough clear speech to verify

VIOLATION_NO_SPEECH = "No speech could be verified in this request."
VIOLATION_MULTIPLE = "Two or more distinct voices were detected in this request."
VIOLATION_MISMATCH = "The detected voice does not match the voice registered for this exam."
VALID_REGISTERED = "First valid request for this exam/candidate: this voice is now the registered reference."
VALID_MATCH = "Voice matches the registered reference voice for this exam."


def decide(distinct_voices: int | None, embedding: np.ndarray | None, reference: np.ndarray | None,
           same_threshold: float) -> dict:
    """Pure decision, never touches storage. reference: the registered embedding, or None if nothing is registered.
    Returns {"valid", "status", "reason", "similarity", "register"}; the caller registers only when "register" is
    true, so a race between two "first" requests is resolved by the store's atomic SET NX, not by this logic."""
    if not distinct_voices or embedding is None:
        return {"valid": False, "status": STATUS_INSUFFICIENT_SPEECH, "reason": VIOLATION_NO_SPEECH,
                "similarity": None, "register": False}
    if distinct_voices > 1:
        return {"valid": False, "status": STATUS_MULTIPLE_SPEAKERS,
                "reason": f"{VIOLATION_MULTIPLE} ({distinct_voices} voices)", "similarity": None, "register": False}
    if reference is None:
        return {"valid": True, "status": STATUS_REGISTERED, "reason": VALID_REGISTERED, "similarity": None,
                "register": True}
    similarity = float(embedding @ reference)  # both are L2-normalised CAM++ embeddings: dot = cosine similarity
    if similarity >= same_threshold:
        return {"valid": True, "status": STATUS_MATCH, "reason": VALID_MATCH, "similarity": similarity,
                "register": False}
    return {"valid": False, "status": STATUS_MISMATCH,
            "reason": f"{VIOLATION_MISMATCH} (similarity {similarity:.3f}, threshold {same_threshold:.3f})",
            "similarity": similarity, "register": False}


def _check_voice(runtime, exam_id: str, email_id: str, distinct_voices, embedding) -> dict:
    store, same = runtime.voice_reference_store, runtime.scale.same
    decision = decide(distinct_voices, embedding, store.get(exam_id, email_id), same)
    if decision["register"] and not store.register_if_absent(exam_id, email_id, embedding, runtime.speaker.model_id):
        # another request for the same examid+emailid registered first, a moment ago - re-decide against
        # whatever it registered rather than claiming "valid" against a reference that lost the race
        decision = decide(distinct_voices, embedding, store.get(exam_id, email_id), same)
    return decision


def _insufficient_reason(result) -> str:
    """Says why there was not enough speech, using the pipeline's own explanation when it has one."""
    detail = getattr(result.diarization, "reason", None)
    return f"{VIOLATION_NO_SPEECH} {detail}" if detail else VIOLATION_NO_SPEECH


def verify(runtime, exam_id: str, email_id: str, raw: bytes, filename: str, verbose: bool = False) -> dict:
    """Raises InvalidAudioError, AudioToolMissingError, ServiceUnavailableError, and lets the pipeline's
    PermanentEventError/TransientEventError through. Nothing is written to disk: the upload is analysed in memory."""
    if runtime.diarizer is None or runtime.speaker is None:
        raise ServiceUnavailableError("Voice verification needs diarization and the speaker model both enabled "
                                      "(DIARIZATION_ENABLED, speaker model) - at least one is off")
    if not raw:
        raise InvalidAudioError("voice file is empty")
    try:
        wav_bytes = audio_utils.to_16k_mono_wav(raw, filename) if audio_utils.needs_conversion(raw, filename) else raw
    except FileNotFoundError as exc:
        raise AudioToolMissingError("ffmpeg is not installed / not on PATH - install ffmpeg to accept uploads here, "
                                    "or upload a 16 kHz mono PCM16 .wav directly") from exc
    except ValueError as exc:
        raise InvalidAudioError(str(exc)) from exc

    result, main_embedding = runtime.pipeline.analyse(wav_bytes, f"ses_{uuid.uuid4().hex}", str(uuid.uuid4()), email_id)
    payload = result.to_payload()
    try:
        voice_check = _check_voice(runtime, exam_id, email_id, result.diarization.distinctVoices, main_embedding)
    except redis.RedisError as exc:
        raise ServiceUnavailableError(f"Reference-voice storage (Redis) is unavailable: {type(exc).__name__}") from exc
    if voice_check["status"] == STATUS_INSUFFICIENT_SPEECH:
        voice_check["reason"] = _insufficient_reason(result)
    proctoring = summarize(payload)

    # valid is the voice verification verdict only. Proctoring concerns (Tier 1 rules / Tier 2 LLM review) are
    # reported separately in proctoringFlagged and appended to the reason, but never turn a voice match invalid.
    valid = voice_check["valid"]
    reason = voice_check["reason"] if proctoring["valid"] else \
        f"{voice_check['reason']} Proctoring checks flagged this clip: {proctoring['reason']}"
    log.info("Voice verification decided", extra={"examId": exam_id, "emailId": email_id,
                                                   "distinctVoices": result.diarization.distinctVoices,
                                                   "voiceStatus": voice_check["status"],
                                                   "similarity": voice_check["similarity"],
                                                   "proctoringValid": proctoring["valid"], "valid": valid})
    response = {"valid": valid, "status": voice_check["status"], "reason": reason,
                "distinctVoices": result.diarization.distinctVoices,
                "similarity": None if voice_check["similarity"] is None else round(voice_check["similarity"], 4),
                "threshold": runtime.scale.same,
                "proctoringFlagged": not proctoring["valid"]}
    return {**response, "result": payload} if verbose else response
