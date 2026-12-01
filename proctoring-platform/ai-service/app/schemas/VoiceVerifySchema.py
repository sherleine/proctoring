"""Response model for POST /voice/verify (enrollment and verification)."""
from typing import Literal

from pydantic import BaseModel, Field


class VoiceVerifyResponse(BaseModel):
    enrolled: bool = Field(description="Whether a reference voice is registered for this email after this request")
    valid: bool = Field(description="True only when the candidate's voice was positively verified (status match)")
    verified: bool = Field(description="True when the voice was actually compared with the registered reference")
    status: Literal["registered", "match", "mismatch", "inconclusive", "multiple_speakers", "insufficient_speech"] = Field(
        description="registered (no reference yet: this voice is now the reference); match / mismatch / inconclusive "
                    "(compared; inconclusive = between the two thresholds, not a violation); multiple_speakers (not "
                    "compared or stored; a violation once a reference exists); insufficient_speech (nothing to compare "
                    "or store - not a match, and not a violation by itself)")
    proctoringFlagged: bool = Field(description="True for a proctoring violation: mismatch or multiple_speakers "
                                                "against a registered reference")
    description: str = Field(description="Predefined description of the status (fixed text per status, no model)")
    reason: str = Field(description="Detailed explanation for this recording (durations, voices, similarity)")
    distinctVoices: int | None = Field(None, description="Voices found by diarization (null: too little speech to diarize)")
    speechSeconds: float = Field(0.0, description="Speech found by voice activity detection")
    overlapSeconds: float = Field(0.0, description="Overlapping speech found by diarization")
    voiceSeconds: float = Field(0.0, description="Speech of the single voice used for the voice embedding (0: none used)")
    similarity: float | None = Field(None, description="Cosine similarity to the registered reference (null: not compared)")
    threshold: float = Field(description="Similarity at or above which the voice counts as the registered voice")
    mismatchThreshold: float | None = Field(None, description="Similarity at or below which the voice counts as a "
                                                              "different voice (null: not compared, or the voice was "
                                                              "too short to ever be called a mismatch)")
    combinedClips: int = Field(0, description="Recent clips of the same voice this short clip was judged together "
                                              "with (0: judged alone)")
    combinedVoiceSeconds: float | None = Field(None, description="Voice seconds of this clip plus the combined clips "
                                                                 "(null: judged alone)")
