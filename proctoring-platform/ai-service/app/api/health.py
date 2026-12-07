from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.services import HealthService

router = APIRouter(tags=["health"])


@router.get("/health/live")
def live() -> dict:
    return {"status": "live"}


@router.get("/health/ready")
def ready(request: Request) -> JSONResponse:
    is_ready, body = HealthService.readiness(request.app.state.runtime)
    return JSONResponse(body, status_code=200 if is_ready else 503)
