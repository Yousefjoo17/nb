from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from dependency_injector.wiring import inject, Provide
from app.core.container import Container
from app.models.agent_request import AgentRequest
from app.services.agent.agent_service import AgentService
import json
import logging
import asyncio


logger = logging.getLogger(__name__)


agent_router = APIRouter(prefix="/v1/agent", tags=["agent"])


@agent_router.post("/stream")
@inject
async def agent_stream(
    request: AgentRequest,
    agent_service: AgentService = Depends(Provide[Container.agent_service]),
):
    try:
        logger.info(f"API: Received agent streaming request agent_id={request.agent_id}, query={request.query}, messages_count={len(request.messages) if request.messages else 0}, user_token={request.user_token}")

        # Route to appropriate agent service based on agent_id
        # Agent ID 8 = HR Agent (default)
        # Agent ID 9 = Tech Consultant Agent
        if request.agent_id == 9:
            # Use Tech Consultant Agent
            from app.services.agent.tech_consultant_agent_service import TechConsultantAgentService
            from app.core.container import Container
            container = Container()
            tech_agent_service = TechConsultantAgentService(llm_service=container.llm_service())
            logger.info("Routing to Tech Consultant Agent (agent_id=9)")
            
            async def event_generator():
                try:
                    async for chunk in tech_agent_service.get_streaming_agent_response(
                        query=request.query,
                        messages=request.messages,
                        user_token=request.user_token,
                        model_provider=request.model_provider,
                        model_name=request.model_name,
                        api_key=request.api_key,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        context=request.context,
                        bitbucket_email=request.bitbucket_email,
                        bitbucket_api_token=request.bitbucket_api_token,
                    ):
                        event_type = chunk["type"]
                        yield f"event: {event_type}\ndata: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                except asyncio.CancelledError:
                    logger.info("Client disconnected during Tech Consultant streaming")
                except Exception as e:
                    logger.error(f"Error in Tech Consultant event generator: {e}", exc_info=True)
                    error_chunk = {"type": "error", "error": str(e)}
                    yield f"event: error\ndata: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
        else:
            # Use HR Agent (default for agent_id=8 or None)
            logger.info(f"Routing to HR Agent (agent_id={request.agent_id or 8})")
            
            async def event_generator():
                try:
                    async for chunk in agent_service.get_streaming_agent_response(
                        query=request.query,
                        messages=request.messages,
                        user_token=request.user_token,
                        model_provider=request.model_provider,
                        model_name=request.model_name,
                        api_key=request.api_key,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        context=request.context,
                    ):
                        event_type = chunk["type"]
                        yield f"event: {event_type}\ndata: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                except asyncio.CancelledError:
                    logger.info("Client disconnected during HR streaming")
                except Exception as e:
                    logger.error(f"Error in HR event generator: {e}", exc_info=True)
                    error_chunk = {"type": "error", "error": str(e)}
                    yield f"event: error\ndata: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(), 
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"  # Disable buffering for nginx
            }
        )
    except Exception as e:
        logger.error(f"API: Agent streaming error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


