"""VoxAuth backend. Models are loaded once at startup."""
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.deepfake_generation.text_clean import MAX_CHARS

SUPPORTED_LANGUAGES = {"ur"}  # add "ps" when the Pashto module is ready
MAX_BYTES = 20 * 1024 * 1024
log = logging.getLogger("voxauth")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    app.state.synthesizer = None
    app.state.models_loaded = False
    app.state.generator_loaded = False
    if os.environ.get("VOX_SKIP_MODELS") != "1":
        try:
            from src.deepfake_detection.detector import Detector

            app.state.detector = Detector()
            app.state.models_loaded = True
        except Exception:
            log.exception("Detector loading failed")
        try:
            from src.deepfake_generation.synthesizer import Synthesizer

            app.state.synthesizer = Synthesizer()
            app.state.generator_loaded = True
        except Exception:
            log.exception("Speech generator loading failed")
    yield


app = FastAPI(title="VoxAuth API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.environ.get("VOX_CORS_ORIGINS", "").split(",") if o],
    # Any localhost / 127.0.0.1 port, so it works if Next.js moves to :3001
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Model", "X-Sample-Rate", "Content-Disposition"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": app.state.models_loaded,
        "generator_loaded": app.state.generator_loaded,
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


class GenerateRequest(BaseModel):
    text: str = Field(..., max_length=2000)  # hard cap; the 300-character rule is in clean_text
    speaker: str
    language: str = "ur"


@app.get("/api/speakers")
def speakers():
    synth = app.state.synthesizer
    return {
        "speakers": synth.speakers() if synth else [],
        "max_chars": MAX_CHARS,
        "generator_loaded": app.state.generator_loaded,
        "languages": sorted(SUPPORTED_LANGUAGES),
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if req.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(422, f"Unsupported language '{req.language}'. Supported: {sorted(SUPPORTED_LANGUAGES)}")
    synth = app.state.synthesizer
    if synth is None:
        raise HTTPException(503, "Speech generator is not loaded. Check the server log.")
    try:
        wav = synth.synthesize(req.text, req.speaker)
    except ValueError as e:
        raise HTTPException(422, str(e))
    meta = synth.speaker_meta(req.speaker) or {}
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'inline; filename="voxauth_{req.speaker}.wav"',
            "Cache-Control": "no-store",
            "X-Model": str(meta.get("model", "")),
            "X-Sample-Rate": str(meta.get("sample_rate", "")),
        },
    )