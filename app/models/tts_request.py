from typing import Optional

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000, description="Text to convert to speech")
    voice: Optional[str] = Field(default=None, description="Specific OpenAI neural voice to use")
    language: Optional[str] = Field(default=None, description="BCP-47 language code override, e.g. en-US")
    model: Optional[str] = Field(default=None, description="Override OpenAI TTS model")
    response_format: Optional[str] = Field(
        default=None, description="Audio format such as mp3, wav, flac"
    )
    speed: Optional[float] = Field(default=None, ge=0.25, le=4.0, description="Speech rate multiplier")
    api_key: Optional[str] = Field(default=None, description="Optional API key to override server default")


