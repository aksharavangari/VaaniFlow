"""VaaniFlow FastAPI application (Phase 3: Telugu Spanda focus)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .schemas import HealthResponse, LanguageOption, TTSRequest
from .tts_service import (
    OFFICIAL_MODELS,
    TTSInferenceError,
    TTSService,
    TTSUnavailableError,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="VaaniFlow", version="0.4.0-phase4")
tts_service = TTSService()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ready = tts_service.is_ready()
    return HealthResponse(
        status="ok",
        tts_ready=ready,
        pending="" if ready else tts_service.readiness_detail(),
    )


@app.get("/api/languages", response_model=list[LanguageOption])
def languages() -> list[LanguageOption]:
    labels = {"telugu": "Telugu", "hindi": "Hindi", "english": "English"}
    return [
        LanguageOption(
            code=code,
            label=labels[code],
            model_id=info.model_id,
            enabled=info.enabled,
        )
        for code, info in OFFICIAL_MODELS.items()
    ]


@app.post("/api/tts")
def synthesize(request: TTSRequest):
    try:
        wav_bytes = tts_service.generate(request.text, request.language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except TTSUnavailableError as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    except TTSInferenceError as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_file)
