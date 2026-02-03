from typing import List, Optional, Dict, AsyncGenerator
from app.core.config import settings
from app.services.llm.llm_service import LLMService
import logging

logger = logging.getLogger(__name__)

class ChatService:
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    async def get_chat_response(
        self,
        messages: List[Dict[str, str]],
        model_provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: Optional[str] = None,
        file_context: Optional[str] = None
    ) -> Dict[str, str]:
        logger.info(f"ChatService: Processing chat request with {len(messages)} messages")
        logger.info(f"ChatService: Model provider: {model_provider}, model: {model_name}")
        logger.info(f"ChatService: Temperature: {temperature}, max_tokens: {max_tokens}")
        
        if context:
            logger.info(f"ChatService: RAG context provided (length: {len(context)} chars)")
            logger.info(f"ChatService: Context preview: {context[:200]}{'...' if len(context) > 200 else ''}")
        else:
            logger.info("ChatService: No RAG context provided")
        
        if file_context:
            logger.info(f"ChatService: File context provided (length: {len(file_context)} chars)")
        else:
            logger.info("ChatService: No file context provided")
        
        provider_name = model_provider or settings.DEFAULT_MODEL_PROVIDER
        
        response, title = await self.llm_service.generate_response(
            messages=messages,
            model_provider=provider_name,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            file_context=file_context
        )

        logger.info(f"ChatService: Response generated successfully. Title: {title}")
        logger.info(f"ChatService: Response content length: {len(response.generations[0][0].message.content)} chars")

        return {
            "response": response.generations[0][0].message.content,
            "model_used": provider_name,
            "generation_info": response.generations[0][0].generation_info,
            "response_metadata": response.generations[0][0].message.response_metadata,
            "usage_metadata": response.generations[0][0].message.usage_metadata,
            "run_id": str(response.run[0].run_id),
            "title": title
        }

    async def get_streaming_chat_response(
        self,
        messages: List[Dict[str, str]],
        model_provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        context: Optional[str] = None,
        file_context: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, str], None]:
        logger.info(f"ChatService: Starting streaming chat with {len(messages)} messages")
        logger.info(f"ChatService: Model provider: {model_provider}, model: {model_name}")
        logger.info(f"ChatService: Temperature: {temperature}, max_tokens: {max_tokens}")
        
        if context:
            logger.info(f"ChatService: RAG context provided for streaming (length: {len(context)} chars)")
            logger.info(f"ChatService: Context preview: {context[:200]}{'...' if len(context) > 200 else ''}")
        else:
            logger.info("ChatService: No RAG context provided for streaming")
        
        if file_context:
            logger.info(f"ChatService: File context provided for streaming (length: {len(file_context)} chars)")
        else:
            logger.info("ChatService: No file context provided for streaming")
        
        provider_name = model_provider or settings.DEFAULT_MODEL_PROVIDER
        
        chunk_count = 0
        async for chunk in self.llm_service.generate_streaming_response(
            messages=messages,
            model_provider=provider_name,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            file_context=file_context
        ):
            chunk_count += 1
            if chunk["type"] == "content":
                logger.debug(f"ChatService: Streaming content chunk {chunk_count}: {chunk['content'][:50]}{'...' if len(chunk['content']) > 50 else ''}")
                yield {
                    "type": "content",
                    "content": chunk["content"],
                    "model_used": provider_name
                }
            elif chunk["type"] == "tool_call":
                logger.info(f"ChatService: Tool call initiated - {chunk.get('tool_name', 'unknown')}")
                yield {
                    "type": "tool_call",
                    "tool_name": chunk.get("tool_name", "unknown"),
                    "tool_args": chunk.get("tool_args", {}),
                    "tool_call_id": chunk.get("tool_call_id", ""),
                    "model_used": provider_name
                }
            elif chunk["type"] == "tool_result":
                logger.info(f"ChatService: Tool result received - {chunk.get('tool_name', 'unknown')}")
                yield {
                    "type": "tool_result",
                    "tool_name": chunk.get("tool_name", "unknown"),
                    "tool_result": chunk.get("tool_result", ""),
                    "tool_call_id": chunk.get("tool_call_id", ""),
                    "model_used": provider_name
                }
            elif chunk["type"] == "tool_error":
                logger.error(f"ChatService: Tool error - {chunk.get('tool_name', 'unknown')}: {chunk.get('error', 'Unknown error')}")
                yield {
                    "type": "tool_error",
                    "tool_name": chunk.get("tool_name", "unknown"),
                    "error": chunk.get("error", "Unknown error"),
                    "tool_call_id": chunk.get("tool_call_id", ""),
                    "model_used": provider_name
                }
            elif chunk["type"] == "metadata":
                logger.info(f"ChatService: Streaming completed. Total chunks: {chunk_count}")
                logger.info(f"ChatService: Final response length: {len(chunk['content'])} chars")
                logger.info(f"ChatService: Title: {chunk.get('title')}")
                yield {
                    "type": "metadata",
                    "content": chunk["content"],
                    "title": chunk.get("title"),
                    "model_used": provider_name,
                    "model_name": chunk["model_name"],
                    "finish_reason": chunk["finish_reason"],
                    "token_usage": chunk["token_usage"],
                    "run_id": chunk["run_id"],
                    "model_metadata": chunk["model_metadata"]
                } 