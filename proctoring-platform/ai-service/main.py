from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import api_router
from app.config import get_settings
from app.runtime import lifespan

app = FastAPI(title="Proctoring AI service", version="1.0.0", lifespan=lifespan,
              docs_url="/docs" if get_settings().swagger_docs_enabled else None, redoc_url=None)
# The exam page (another origin) calls GET/POST /voice/* directly from the browser.
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origin_list, allow_methods=["GET", "POST"],
                   allow_headers=["*"])
app.include_router(api_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8090)
