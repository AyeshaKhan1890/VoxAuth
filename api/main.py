"""VoxAuth backend. Models are loaded once at startup."""
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

SUPPORTED_LANGUAGES = {"ur"}  # add "ps" when the Pashto module is ready
MAX_BYTES = 20 * 1024 * 1024
log = logging.getLogger("voxauth")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    app.state.models_loaded = False
    if os.environ.get("VOX_SKIP_MODELS") != "1":
        try:
            from src.deepfake_detection.detector import Detector

            app.state.detector = Detector()
            app.state.models_loaded = True
        except Exception:
            log.exception("Model loading failed")
    yield


app = FastAPI(title="VoxAuth API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("VOX_CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": app.state.models_loaded,
        "languages": sorted(SUPPORTED_LANGUAGES),
    }


@app.post("/api/detect")
def detect(file: UploadFile = File(...), language: str = Form("ur")):
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(422, f"Unsupported language '{language}'. Supported: {sorted(SUPPORTED_LANGUAGES)}")
    detector = app.state.detector
    if detector is None:
        raise HTTPException(503, "Models are not loaded. Check the server log.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 20 MB).")
    suffix = Path(file.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return detector.predict(tmp_path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        os.unlink(tmp_path)