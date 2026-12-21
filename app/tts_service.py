"""Modular Text-to-Speech service for VaaniFlow.

This module connects the FastAPI application to the direct ONNX runtime in
``app.onnx_engine`` for the official Vachik Spanda Telugu Call Centre 5M
model.  The ONNX sessions are created once and reused for every request; no
audio is prerecorded and no other TTS engine is used.
"""

from __future__ import annotations

import os
import threading
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from .english_g2p import english_text_to_ids as _english_text_to_ids
from .hindi_g2p import text_to_hindi_token_ids as _hindi_text_to_token_ids
import numpy as np

from .chunking import chunk_text
from .onnx_engine import (
    DEFAULT_DECODER_CHUNK_FRAMES,
    OnnxEngineError,
    VachikOnnxEngine,
    wav_bytes,
)
from .schemas import MAX_TEXT_CHARS
from .telugu_g2p import text_to_token_ids as _telugu_text_to_token_ids
from .telugu_g2p import validate_telugu_text

TELUGU_MODEL_ID = "viswamaicoe/vachik-spanda-telugu-callcentre-5M"
MAX_CONCURRENT_SYNTHESIS = max(1, int(os.environ.get("VAANIFLOW_MAX_CONCURRENT", "2")))
CHUNK_PAUSE_MS = 300
MAX_CHUNK_ATTEMPTS = 16

# The official tokenizer phone table documents comma, full stop, question mark
# and exclamation mark. Keep the allowed punctuation limited to that set.
ALLOWED_PUNCTUATION = frozenset(".,?!")

# Unicode block for Telugu script.
TELUGU_START = 0x0C00
TELUGU_END = 0x0C7F


def _english_token_ids(text: str, table: object) -> list[int]:
    """Adapt the English G2P output to the engine token-adapter contract."""

    del table  # English G2P uses its own validated 90-phone inventory.
    ids, _phones = _english_text_to_ids(text)
    return [int(value) for value in ids]


@dataclass(frozen=True)
class ModelInfo:
    language: str
    model_id: str
    sample_rate: int = 16000
    description: str = ""
    enabled: bool = False


# Official Vachik Spanda models (see Hugging Face collection
# viswamaicoe/vachik-tts). These ids are the only models VaaniFlow may use.
# Only Telugu is enabled; its direct ONNX runtime is verified.
OFFICIAL_MODELS: Dict[str, ModelInfo] = {
    "telugu": ModelInfo(
        language="telugu",
        model_id=TELUGU_MODEL_ID,
        description="Vachik Spanda Telugu Call Centre 5M (ONNX, CPU)",
        enabled=True,
    ),
    "hindi": ModelInfo(
        language="hindi",
        model_id="viswamaicoe/vachik-spanda-hindi-5M",
        description="Vachik Spanda Hindi 5M (ONNX, CPU)",
        enabled=True,
    ),
    "english": ModelInfo(
        language="english",
        model_id="viswamaicoe/vachik-spanda-english-5M",
        description="Vachik Spanda English 5M (ONNX, CPU)",
        enabled=True,
    ),
}


class TTSUnavailableError(RuntimeError):
    """Raised when the ONNX model sessions cannot be initialized."""


class TTSInferenceError(RuntimeError):
    """Raised when the model fails to synthesize valid audio."""


class TTSBusyError(RuntimeError):
    """Raised when synthesis concurrency is exhausted."""


# Backwards-compatible name for callers/tests written against Phase 3.
TTSNotIntegratedError = TTSUnavailableError

EngineFactory = Callable[[], VachikOnnxEngine]


def _is_telugu_char(ch: str) -> bool:
    return TELUGU_START <= ord(ch) <= TELUGU_END


def _is_latin_letter(ch: str) -> bool:
    return unicodedata.name(ch, "").startswith("LATIN")


def validate_telugu_text(text: str) -> None:
    """Validate text against the official Telugu Spanda input rules.

    Raises ``ValueError`` with a friendly message when the text cannot be
    handled by the official model. The model card states that the front end
    accepts Telugu native script with ordinary punctuation and refuses digits
    and Latin letters rather than guessing.
    """
    if not text or not text.strip():
        raise ValueError("Please enter some Telugu text to synthesize.")

    if any(ch.isdigit() for ch in text):
        raise ValueError(
            "Numbers are not supported. Please write numbers, dates and "
            "amounts as Telugu words."
        )

    if any(_is_latin_letter(ch) for ch in text):
        raise ValueError(
            "English/Latin letters are not supported. Please use Telugu script."
        )

    has_telugu = False
    for ch in text:
        if _is_telugu_char(ch):
            has_telugu = True
            continue
        if ch.isspace() or ch in ALLOWED_PUNCTUATION:
            continue
        if ch.isalpha():
            raise ValueError(
                "Only Telugu script is supported in this version. "
                "Please use Telugu characters."
            )
        raise ValueError(
            "Some symbols are not supported. Please use Telugu script and "
            "ordinary punctuation (.,?!)."
        )

    if not has_telugu:
        raise ValueError("Please enter at least one Telugu character.")


class TTSService:
    """Integration point between the API and the direct ONNX runtime.

    The ONNX sessions are initialized lazily, exactly once, and shared by all
    requests.  Telugu is the only enabled language; Hindi and English remain
    disabled until their models are integrated and verified.
    """

    def __init__(
        self,
        engine_factory: Optional[EngineFactory] = None,
        *,
        max_concurrent: int = MAX_CONCURRENT_SYNTHESIS,
    ) -> None:
        self._engine: Optional[VachikOnnxEngine] = None
        self._engines: Dict[str, VachikOnnxEngine] = {}
        self._engine_error: str = ""
        self._lock = threading.Lock()
        self._engine_factory: EngineFactory = engine_factory or VachikOnnxEngine
        self._synthesis_slots = threading.BoundedSemaphore(max(1, int(max_concurrent)))

    def _engine_for(self, language: str) -> VachikOnnxEngine:
        """Return the shared ONNX engine for ``language``, initializing it once.

        Engines are created lazily and cached per language.  Only the requested
        language's engine is loaded, so at most one model is resident in memory for
        the default configuration.
        """

        if language == "telugu":
            return self._ensure_engine()

        engine = self._engines.get(language)
        if engine is not None:
            return engine

        with self._lock:
            engine = self._engines.get(language)
            if engine is None:
                spec = OFFICIAL_MODELS[language]
                if language == "english":
                    token_ids = _english_token_ids
                elif language == "hindi":
                    token_ids = _hindi_text_to_token_ids
                else:
                    token_ids = _telugu_text_to_token_ids
                chunk_frames = (
                    1 if language == "english" else DEFAULT_DECODER_CHUNK_FRAMES
                )
                engine = self._engine_factory(
                    repo_id=spec.model_id,
                    text_to_token_ids=token_ids,
                    chunk_frames=chunk_frames,
                )
                self._engines[language] = engine
            return engine

    def available_languages(self) -> list[str]:
        return sorted(
            code for code, info in OFFICIAL_MODELS.items() if info.enabled
        )

    def model_for(self, language: str) -> ModelInfo:
        info = OFFICIAL_MODELS.get(language)
        if info is None:
            raise ValueError(f"Unsupported language: {language}")
        if not info.enabled:
            raise ValueError(
                f"Language '{language}' is not enabled yet. "
                "Only Telugu is available in this version."
            )
        return info

    def _ensure_engine(self) -> VachikOnnxEngine:
        """Return the shared engine, initializing it once (thread-safe)."""

        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                engine = self._engine_factory()
            except Exception as exc:  # model files missing or graph mismatch
                self._engine_error = str(exc)
                raise TTSUnavailableError(
                    "The Telugu ONNX runtime could not be initialized: "
                    f"{exc}"
                ) from exc
            self._engine = engine
            self._engine_error = ""
            return engine

    def is_ready(self) -> bool:
        """Return whether the ONNX runtime can serve synthesis requests."""

        try:
            self._ensure_engine()
        except TTSUnavailableError:
            return False
        return True

    def readiness_detail(self) -> str:
        """Return the last initialization error, or an empty string."""

        return self._engine_error

    def _synthesize_chunked(self, engine: VachikOnnxEngine, text: str) -> bytes:
        """Synthesize long text by chunking, then combine into one WAV.

        Chunks are generated sequentially. If a chunk exceeds frame budget, it is
        subdivided (bounded retries). This preserves content and short-text
        behavior (normal path is attempted first by caller).
        """
        sample_rate = engine.config.sample_rate
        pause = np.zeros(int(sample_rate * CHUNK_PAUSE_MS / 1000), dtype=np.float32)

        chunks = chunk_text(text, max_chars=220, max_chunks=12)
        if not chunks:
            chunks = [text.strip()]

        pending = list(chunks)
        audio_parts: list[np.ndarray] = []
        attempts = 0

        while pending:
            attempts += 1
            if attempts > MAX_CHUNK_ATTEMPTS:
                raise ValueError(
                    "Text is too long or complex for a single speech request. Please shorten it and try again."
                )
            chunk = pending.pop(0).strip()
            if not chunk:
                continue
            try:
                audio = engine.synthesize(chunk)
            except (OnnxEngineError, ValueError) as exc:
                msg = str(exc)
                is_frame_budget = "frame budget" in msg.lower()
                # Validation/input errors (non-frame-budget) should surface.
                if not is_frame_budget and isinstance(exc, ValueError):
                    raise
                if not is_frame_budget and isinstance(exc, OnnxEngineError):
                    # Genuine inference failure.
                    raise TTSInferenceError(f"Speech generation failed: {exc}") from exc

                # Frame-budget overflow: subdivide this chunk.
                smaller = chunk_text(chunk, max_chars=max(40, len(chunk) // 2), max_chunks=12)
                # Ensure progress; fallback to whitespace hard split.
                if len(smaller) == 1 and smaller[0].strip() == chunk.strip():
                    smaller = chunk_text(chunk, max_chars=max(30, len(chunk) // 2), max_chunks=24)
                if len(smaller) == 1 and smaller[0].strip() == chunk.strip():
                    words = chunk.split()
                    if len(words) > 1:
                        mid = max(1, len(words) // 2)
                        smaller = [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]
                smaller = [s for s in smaller if s.strip()]
                if not smaller or (len(smaller) == 1 and smaller[0].strip() == chunk.strip()):
                    raise ValueError(
                        "Text is too long for a single speech request. Please shorten it and try again."
                    ) from exc
                pending = smaller + pending
                continue

            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                raise TTSInferenceError("Speech generation failed: empty audio chunk.")
            audio_parts.append(audio)

        if not audio_parts:
            raise TTSInferenceError("Speech generation failed: no audio was produced.")

        combined: list[np.ndarray] = []
        for i, part in enumerate(audio_parts):
            if i > 0:
                combined.append(pause)
            combined.append(part)
        audio_all = np.concatenate(combined).astype(np.float32)
        return wav_bytes(audio_all, sample_rate)

    def generate(self, text: str, language: str) -> bytes:
        """Generate mono 16 kHz PCM16 WAV bytes for ``text`` in ``language``."""

        self.model_for(language)  # validates language and enabled state
        if len(text or "") > MAX_TEXT_CHARS:
            raise ValueError(
                f"Text is too long. Maximum {MAX_TEXT_CHARS} characters allowed."
            )
        if language == "telugu":
            validate_telugu_text(text)
            engine = self._ensure_engine()
        else:
            engine = self._engine_for(language)

        if not self._synthesis_slots.acquire(blocking=False):
            raise TTSBusyError(
                "The server is busy generating speech. Please try again in a moment."
            )
        try:
            # Preserve existing short-text behavior.
            try:
                return engine.synthesize_to_wav_bytes(text)
            except OnnxEngineError as exc:
                msg = str(exc)
                if "frame budget" not in msg.lower():
                    raise
                # Long input: split into natural chunks and combine.
                return self._synthesize_chunked(engine, text)
            except ValueError as exc:
                # Some engine paths may surface frame-budget as ValueError.
                if "frame budget" in str(exc).lower():
                    return self._synthesize_chunked(engine, text)
                raise
        except OnnxEngineError as exc:
            msg = str(exc)
            if "frame budget" in msg.lower():
                raise ValueError(
                    "Text is too long for a single speech request. Please shorten it and try again."
                ) from exc
            raise TTSInferenceError(f"Speech generation failed: {exc}") from exc
        finally:
            self._synthesis_slots.release()
