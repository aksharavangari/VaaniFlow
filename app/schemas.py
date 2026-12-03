from __future__ import annotations

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(..., description="Telugu text to synthesize")
    language: str = Field(..., description="telugu")


class LanguageOption(BaseModel):
    code: str
    label: str
    model_id: str
    enabled: bool = False


class HealthResponse(BaseModel):
    status: str
    tts_ready: bool
    pending: str
