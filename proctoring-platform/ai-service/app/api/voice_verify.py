from fastapi import APIRouter, Form, HTTPException, Request, UploadFile

from app.core.errors import (AudioToolMissingError, InvalidAudioError, PermanentEventError, ServiceUnavailableError,
                             TransientEventError)
from app.schemas.VoiceVerifySchema import VoiceVerifyResponse
from app.services import VoiceVerifyService

router = APIRouter(prefix="/voice", tags=["voice"])


@router.post("/verify", response_model=VoiceVerifyResponse)
async def verify(request: Request, emailid: str = Form(...), examid: str = Form(""),
                 voice: UploadFile = None) -> dict:
    if not emailid.strip():
        raise HTTPException(422, "emailid must not be blank")
    if voice is None:
        raise HTTPException(422, "voice file is required")
    raw = await voice.read()
    if not raw:  # bad input is reported before model availability (503)
        raise HTTPException(400, "voice file is empty")
    try:
        return VoiceVerifyService.verify(request.app.state.runtime, examid.strip(), emailid, raw,
                                         voice.filename or "upload")
    except InvalidAudioError as exc:
        raise HTTPException(400, str(exc))
    except PermanentEventError as exc:  # the upload decoded to something that is not usable audio
        raise HTTPException(400, f"{exc.code}: {exc.message}")
    except AudioToolMissingError as exc:
        raise HTTPException(500, str(exc))
    except (ServiceUnavailableError, TransientEventError) as exc:
        raise HTTPException(503, str(exc))
