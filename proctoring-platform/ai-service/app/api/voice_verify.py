from fastapi import APIRouter, Form, HTTPException, Query, Request, UploadFile
import redis

from app.core.errors import (AudioToolMissingError, InvalidAudioError, PermanentEventError, ServiceUnavailableError,
                             TransientEventError)
from app.schemas.VoiceVerifySchema import VoiceVerifyResponse
from app.services import VoiceVerifyService

router = APIRouter(prefix="/voice", tags=["voice"])


@router.get("/enrollment")
async def enrollment_status(request: Request, emailid: str = Query(..., min_length=3)) -> dict:
    """Return whether an email has a reference voice without requiring a new recording."""
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    try:
        enrolled = request.app.state.runtime.voice_reference_store.get(emailid) is not None
    except redis.RedisError as exc:
        raise HTTPException(503, "Reference-voice storage (Redis) is unavailable") from exc
    return {"enrolled": enrolled}


@router.post("/verify", response_model=VoiceVerifyResponse)
async def verify(request: Request, emailid: str = Form(...), examid: str = Form(""),
                 voice: UploadFile = None) -> dict:
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    if voice is None:
        raise HTTPException(422, "voice file is required")
    raw = await voice.read()
    if not raw:
        raise HTTPException(400, "voice file is empty")
    try:
        return VoiceVerifyService.verify(request.app.state.runtime, examid.strip(), emailid, raw,
                                         voice.filename or "upload")
    except InvalidAudioError as exc:
        raise HTTPException(400, str(exc))
    except PermanentEventError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}")
    except AudioToolMissingError as exc:
        raise HTTPException(500, str(exc))
    except (ServiceUnavailableError, TransientEventError) as exc:
        raise HTTPException(503, str(exc))
