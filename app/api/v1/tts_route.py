import logging
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from dependency_injector.wiring import inject, Provide

from app.core.container import Container
from app.models.tts_request import TTSRequest
from app.services.tts_service import TTSService

logger = logging.getLogger(__name__)

tts_router = APIRouter(prefix="/v1/audio", tags=["audio"])


@tts_router.post("/tts")
@inject
async def synthesize_speech(
    request: TTSRequest,
    tts_service: TTSService = Depends(Provide[Container.tts_service]),
):
    try:
        logger.info("API: TTS request received (text=%s chars)", len(request.text))
        audio_bytes, content_type = await tts_service.synthesize_speech(
            text=request.text,
            voice=request.voice,
            language=request.language,
            response_format=request.response_format,
            speed=request.speed,
            model=request.model,
            api_key=request.api_key,
        )

        return StreamingResponse(
            content=iter([audio_bytes]),
            media_type=content_type or "audio/mpeg",
            headers={"Cache-Control": "no-store"},
        )
    except ValueError as exc:
        logger.warning("API: TTS validation error - %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("API: Unexpected error in TTS endpoint")
        raise HTTPException(status_code=500, detail="Unexpected error during TTS") from exc


