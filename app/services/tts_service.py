import aiohttp
import logging
from typing import Optional, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)


class TTSService:
    """Service that proxies OpenAI neural text-to-speech for the frontend."""

    def __init__(self) -> None:
        self.endpoint = settings.OPENAI_TTS_ENDPOINT

    async def synthesize_speech(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        response_format: Optional[str] = None,
        speed: Optional[float] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        if not text:
            raise ValueError("Text is required for speech synthesis.")

        resolved_api_key = api_key or settings.OPENAI_API_KEY
        if not resolved_api_key:
            raise ValueError("OpenAI API key is not configured.")

        payload = {
            "model": model or settings.OPENAI_TTS_MODEL,
            "voice": voice or settings.OPENAI_TTS_VOICE,
            "input": text,
            "format": response_format or settings.OPENAI_TTS_AUDIO_FORMAT,
        }

        if language:
            payload["language"] = language
        if speed:
            payload["speed"] = speed

        headers = {
            "Authorization": f"Bearer {resolved_api_key}",
            "Content-Type": "application/json",
        }

        timeout = aiohttp.ClientTimeout(total=settings.OPENAI_TTS_TIMEOUT)

        logger.info(
            "TTSService: Synthesizing speech with model=%s voice=%s format=%s",
            payload["model"],
            payload["voice"],
            payload["format"],
        )

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                self.endpoint,
                json=payload,
                headers=headers,
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(
                        "TTSService: OpenAI TTS request failed (%s): %s",
                        response.status,
                        error_text,
                    )
                    raise RuntimeError(
                        f"OpenAI TTS request failed ({response.status}): {error_text}"
                    )

                audio_bytes = await response.read()
                content_type = response.headers.get("Content-Type", "audio/mpeg")
                logger.info("TTSService: Speech synthesis successful (%s bytes)", len(audio_bytes))
                return audio_bytes, content_type


