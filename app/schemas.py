from __future__ import annotations

from pydantic import BaseModel, Field

MAX_TEXT_CHARS = 500


class TTSRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_CHARS,
        description="Text to synthesize (max 500 characters)",
    )
    language: str = Field(..., description="telugu, hindi or english")


class LanguageOption(BaseModel):
    code: str
    label: str
    model_id: str
    enabled: bool = False


class HealthResponse(BaseModel):
    status: str
    tts_ready: bool
    pending: str
