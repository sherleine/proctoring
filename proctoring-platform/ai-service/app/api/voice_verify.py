from fastapi import APIRouter, Form, HTTPException, Query, Request, UploadFile
import redis

from app.core.errors import (AudioToolMissingError, InvalidAudioError, PermanentEventError, ServiceUnavailableError,
                             TransientEventError)
from app.schemas.VoiceVerifySchema import VoiceVerifyResponse
from app.services import VoiceVerifyService

router = APIRouter(prefix="/voice", tags=["voice"])


@router.get("/enrollment")
async def enrollment_status(
    request: Request,
    emailid: str = Query(..., min_length=3),
    examid: str = Query(..., min_length=1),
) -> dict:
    """Return whether this exam/email pair has a reference voice without uploading audio."""
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    if not examid.strip():
        raise HTTPException(422, "examid must not be blank")
    try:
        reference = request.app.state.runtime.voice_reference_store.get(examid.strip(), emailid.strip())
    except redis.RedisError as exc:
        raise HTTPException(503, "Reference-voice storage (Redis) is unavailable") from exc
    return {"enrolled": reference is not None}


async def _run(operation, request: Request, emailid: str, examid: str, voice: UploadFile | None) -> dict:
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    if not examid.strip():
        raise HTTPException(422, "examid must not be blank: reference voices are kept per exam")
    if voice is None:
        raise HTTPException(422, "voice file is required")
    raw = await voice.read()
    if not raw:  # bad input is reported before model availability (503)
        raise HTTPException(400, "voice file is empty")
    try:
        return operation(request.app.state.runtime, examid.strip(), emailid, raw, voice.filename or "upload")
    except InvalidAudioError as exc:
        raise HTTPException(400, str(exc))
    except PermanentEventError as exc:  # the upload decoded to something that is not usable audio
        raise HTTPException(400, f"{exc.code}: {exc.message}")
    except AudioToolMissingError as exc:
        raise HTTPException(500, str(exc))
    except (ServiceUnavailableError, TransientEventError) as exc:
        raise HTTPException(503, str(exc))


@router.post("/enroll", response_model=VoiceVerifyResponse)
async def enroll(request: Request, emailid: str = Form(...), examid: str = Form(...),
                 voice: UploadFile = None) -> dict:
    """Stores the recording as the reference voice for this exam and email, replacing any earlier enrollment."""
    return await _run(VoiceVerifyService.enroll, request, emailid, examid, voice)


@router.post("/verify", response_model=VoiceVerifyResponse)
async def verify(request: Request, emailid: str = Form(...), examid: str = Form(...),
                 voice: UploadFile = None) -> dict:
    """Compares the recording with the exam's enrolled reference voice. Never creates or changes the reference."""
    return await _run(VoiceVerifyService.verify, request, emailid, examid, voice)
