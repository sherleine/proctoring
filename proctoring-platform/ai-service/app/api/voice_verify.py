from fastapi import APIRouter, Form, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.errors import (AudioToolMissingError, InvalidAudioError, PermanentEventError, ServiceUnavailableError,
                             TransientEventError)
from app.schemas.VoiceVerifySchema import EnrollmentStatusResponse, VoiceVerifyResponse
from app.services import VoiceVerifyService

router = APIRouter(prefix="/voice", tags=["voice"])


@router.get("/enrollment", response_model=EnrollmentStatusResponse)
async def enrollment_status(request: Request, emailid: str = Query(..., min_length=3),
                            examid: str = Query(..., min_length=1)) -> dict:
    """Whether this exam and email have a reference voice, without uploading audio."""
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    if not examid.strip():
        raise HTTPException(422, "examid must not be blank")
    try:
        return await run_in_threadpool(VoiceVerifyService.enrollment_status, request.app.state.runtime,
                                       examid.strip(), emailid.strip())  # Redis call: off the event loop
    except ServiceUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc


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
        # Seconds of model work (VAD, diarization, embeddings) and blocking Redis calls: run in a worker thread, so
        # the server keeps answering other candidates, /health and /voice/enrollment meanwhile.
        return await run_in_threadpool(operation, request.app.state.runtime, examid.strip(), emailid, raw,
                                       voice.filename or "upload")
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
