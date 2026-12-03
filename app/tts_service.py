"""Modular Text-to-Speech service for VaaniFlow.

This module connects the FastAPI application to the direct ONNX runtime in
``app.onnx_engine`` for the official Vachik Spanda Telugu Call Centre 5M
model.  The ONNX sessions are created once and reused for every request; no
audio is prerecorded and no other TTS engine is used.
"""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from .hindi_g2p import text_to_hindi_token_ids as _hindi_text_to_token_ids
from .onnx_engine import OnnxEngineError, VachikOnnxEngine
from .telugu_g2p import text_to_token_ids as _telugu_text_to_token_ids
from .telugu_g2p import validate_telugu_text

TELUGU_MODEL_ID = "viswamaicoe/vachik-spanda-telugu-callcentre-5M"

# The official tokenizer phone table documents comma, full stop, question mark
# and exclamation mark. Keep the allowed punctuation limited to that set.
ALLOWED_PUNCTUATION = frozenset(".,?!")

# Unicode block for Telugu script.
TELUGU_START = 0x0C00
TELUGU_END = 0x0C7F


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
        enabled=False,
    ),
}


class TTSUnavailableError(RuntimeError):
    """Raised when the ONNX model sessions cannot be initialized."""


class TTSInferenceError(RuntimeError):
    """Raised when the model fails to synthesize valid audio."""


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

    def __init__(self, engine_factory: Optional[EngineFactory] = None) -> None:
        self._engine: Optional[VachikOnnxEngine] = None
        self._engines: Dict[str, VachikOnnxEngine] = {}
        self._engine_error: str = ""
        self._lock = threading.Lock()
        self._engine_factory: EngineFactory = engine_factory or VachikOnnxEngine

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
                token_ids = (
                    _hindi_text_to_token_ids
                    if language == "hindi"
                    else _telugu_text_to_token_ids
                )
                engine = VachikOnnxEngine(
                    repo_id=spec.model_id,
                    text_to_token_ids=token_ids,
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

    def generate(self, text: str, language: str) -> bytes:
        """Generate mono 16 kHz PCM16 WAV bytes for ``text`` in ``language``."""

        self.model_for(language)  # validates language and enabled state
        if language == "telugu":
            validate_telugu_text(text)
            engine = self._ensure_engine()
        else:
            engine = self._engine_for(language)
        try:
            return engine.synthesize_to_wav_bytes(text)
        except OnnxEngineError as exc:
            # Validation failures surface as plain ``ValueError`` before the
            # inference stage; keep them mapped to client errors by the API.
            raise TTSInferenceError(
                f"Speech generation failed: {exc}"
            ) from exc
