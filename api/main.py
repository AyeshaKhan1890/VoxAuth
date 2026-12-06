"""VoxAuth backend. Models are loaded once at startup (added in a later PR)."""
from contextlib import asynccontextmanager

from fastapi import FastAPI

SUPPORTED_LANGUAGES = {"ur"}  # add "ps" when the Pashto module is ready


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Later: load AASIST and Whisper here, once, and store them on app.state.
    app.state.models_loaded = False
    yield


app = FastAPI(title="VoxAuth API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": app.state.models_loaded,
        "languages": sorted(SUPPORTED_LANGUAGES),
    }