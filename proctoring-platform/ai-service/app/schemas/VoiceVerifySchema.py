from typing import Literal

from pydantic import BaseModel, Field


class EnrollmentStatusResponse(BaseModel):
    enrolled: bool = Field(description="Whether a reference voice is enrolled for this exam and email")


class VoiceVerifyResponse(BaseModel):
    enrolled: bool = Field(description="Whether a reference voice is enrolled for this exam and email after this "
                                       "request (enrollment: true only once it was stored)")
    valid: bool = Field(description="True only when the candidate's voice was positively verified (status match)")
    verified: bool = Field(description="True when the voice was actually compared with the registered reference")
    status: Literal["registered", "match", "mismatch", "inconclusive", "multiple_speakers", "no_speech",
                    "insufficient_speech", "unusable_audio", "not_enrolled"] = Field(
        description="registered (/voice/enroll: this voice is now the exam's reference); match / mismatch / "
                    "inconclusive (compared; not confirmed as the candidate - between the thresholds, too short to "
                    "rule out, or another voice may be mixed in - a violation); no_speech (silence: nothing compared or "
                    "stored, not a violation); "
                    "multiple_speakers (not compared or stored; a violation during verification); insufficient_speech "
                    "(too short to process: nothing compared or stored - not a violation); unusable_audio "
                    "(/voice/enroll: distorted audio or no valid embedding, nothing stored); not_enrolled "
                    "(/voice/verify: no reference for this exam and email, nothing compared or stored)")
    proctoringFlagged: bool = Field(description="True for a proctoring violation: mismatch, inconclusive or "
                                                "multiple_speakers against a registered reference")
    description: str = Field(description="Predefined description of the status (fixed text per status, no model)")
    reason: str = Field(description="Detailed explanation for this recording (durations, voices, similarity)")
    distinctVoices: int | None = Field(None, description="Voices found by diarization (null: too little speech to diarize)")
    speechSeconds: float = Field(0.0, description="Speech found by voice activity detection")
    overlapSeconds: float = Field(0.0, description="Overlapping speech found by diarization")
    voiceSeconds: float = Field(0.0, description="Speech of the single voice used for the voice embedding (0: none used)")
    voiceConsistency: float | None = Field(None, description="Median similarity between 1.5 s pieces of the voice: low "
                                                             "values suggest a second voice mixed in (null: too short)")
    similarity: float | None = Field(None, description="Cosine similarity to the registered reference (null: not compared)")
    threshold: float = Field(description="Similarity at or above which the voice counts as the registered voice")
    mismatchThreshold: float | None = Field(None, description="Similarity at or below which the voice counts as a "
                                                              "different voice (null: not compared, or the voice was "
                                                              "too short to ever be called a mismatch)")
    combinedClips: int = Field(0, description="Recent clips of the same voice this short clip was judged together "
                                              "with (0: judged alone)")
    combinedVoiceSeconds: float | None = Field(None, description="Voice seconds of this clip plus the combined clips "
                                                                 "(null: judged alone)")
