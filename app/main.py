"""VaaniFlow FastAPI application."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .schemas import MAX_TEXT_CHARS, HealthResponse, LanguageOption, TTSRequest
from .tts_service import (
    OFFICIAL_MODELS,
    TTSBusyError,
    TTSInferenceError,
    TTSService,
    TTSUnavailableError,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MAX_BODY_BYTES = max(1024, int(os.environ.get("VAANIFLOW_MAX_BODY_BYTES", "16384")))
RATE_LIMIT_REQUESTS = max(1, int(os.environ.get("VAANIFLOW_RATE_LIMIT_REQUESTS", "60")))
RATE_LIMIT_WINDOW_SECONDS = max(1, int(os.environ.get("VAANIFLOW_RATE_LIMIT_WINDOW_SECONDS", "60")))
TRUST_PROXY_HEADERS = os.environ.get("VAANIFLOW_TRUST_PROXY", "").lower() in {"1", "true", "yes"}

app = FastAPI(title="VaaniFlow", version="0.5.0")
tts_service = TTSService()

_rate_lock = threading.Lock()
_rate_buckets: dict[str, tuple[int, int]] = {}


def _client_ip(request: Request) -> str:
    # Default: do not trust spoofable forwarded headers.
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            # Left-most is the original client when behind a trusted proxy.
            return forwarded.split(",")[0].strip() or "unknown"
    client = request.client
    return client.host if client and client.host else "unknown"


def _cleanup_rate_buckets(current_window: int) -> None:
    stale_before = current_window - 1
    for key, (bucket_window, _) in list(_rate_buckets.items()):
        if bucket_window < stale_before:
            del _rate_buckets[key]


def _allow_request(ip: str) -> tuple[bool, int]:
    now = int(time.time())
    window = now // RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        if _rate_buckets:
            _cleanup_rate_buckets(window)
        current_window, count = _rate_buckets.get(ip, (window, 0))
        if current_window != window:
            current_window, count = window, 0
        if count >= RATE_LIMIT_REQUESTS:
            retry_after = (current_window + 1) * RATE_LIMIT_WINDOW_SECONDS - now
            return False, max(1, retry_after)
        _rate_buckets[ip] = (current_window, count + 1)
        return True, 0


async def _body_within_limit(request: Request, limit: int) -> bool:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > limit:
                return False
        except ValueError:
            return False

    # Stream-read to enforce limit even when Content-Length is missing.
    received = 0
    chunks = []
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            return False
        chunks.append(chunk)
    body = b"".join(chunks)

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request._receive = receive
    # Ensure downstream request.body()/json() sees the buffered body.
    request._body = body
    request._stream_consumed = True
    return True


@app.middleware("http")
async def request_limits_middleware(request: Request, call_next):
    if request.method.upper() in {"POST", "PUT", "PATCH"}:
        if not await _body_within_limit(request, MAX_BODY_BYTES):
            return JSONResponse(
                status_code=413,
                content={"detail": "Request is too large. Please shorten the input and try again."},
            )

    if request.url.path == "/api/tts" and request.method.upper() == "POST":
        allowed, retry_after = _allow_request(_client_ip(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Too many requests. Please wait a moment and try again."
                },
                headers={"Retry-After": str(retry_after)},
            )

    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    errors = exc.errors()
    for err in errors:
        loc = err.get("loc", ())
        if loc and loc[-1] == "text":
            msg = str(err.get("msg", ""))
            err_type = str(err.get("type", ""))
            if "at most" in msg.lower() or "max_length" in err_type:
                return JSONResponse(
                    status_code=400,
                    content={
                        "detail": f"Text is too long. Maximum {MAX_TEXT_CHARS} characters allowed."
                    },
                )
            if "at least" in msg.lower() or "min_length" in err_type:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Please enter some text to synthesize."},
                )
            # Missing required text field keeps standard 422 semantics.
            if err_type == "missing":
                return JSONResponse(status_code=422, content={"detail": errors})
    # Preserve standard 422 for structural validation errors.
    return JSONResponse(status_code=422, content={"detail": errors})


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
    except TTSBusyError as exc:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc)},
            headers={"Retry-After": "2"},
        )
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
