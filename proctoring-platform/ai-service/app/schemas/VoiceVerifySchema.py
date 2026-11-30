"""Response model for POST /voice/verify."""
from typing import Literal

from pydantic import BaseModel, Field


class VoiceVerifyResponse(BaseModel):
    valid: bool = Field(description="Voice verification passed (status registered or match). Not affected by proctoringFlagged")
    status: Literal["registered", "match", "mismatch", "multiple_speakers", "insufficient_speech"] = Field(
        description="Outcome of the voice check: registered (first valid clip, now the reference), match, mismatch, "
                    "multiple_speakers, or insufficient_speech")
    reason: str = Field(description="Human-readable explanation of the voice result, plus any proctoring concern")
    distinctVoices: int | None = Field(None, description="Distinct voices found in the clip (None: not enough speech)")
    similarity: float | None = Field(None, description="Cosine similarity to the registered reference, when compared")
    threshold: float = Field(description="Similarity at or above which the voice counts as the registered voice")
    proctoringFlagged: bool = Field(description="True when other proctoring checks (rules / LLM review) raised concerns; independent of valid")
    result: dict | None = Field(None, description="The full AnalysisResult; only present when verbose=true")
