import os

# Avoids "OpenBLAS error: Memory allocation still failed" on many-core machines.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

# pyannote.audio sends usage telemetry unless this is set before it is imported.
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"

from fastapi import APIRouter  # noqa: E402

from app.api.health import router as health_router  # noqa: E402
from app.api.voice_verify import router as voice_verify_router  # noqa: E402

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(voice_verify_router)
