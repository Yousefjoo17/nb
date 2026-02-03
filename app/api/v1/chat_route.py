from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from dependency_injector.wiring import inject, Provide
import json
import logging

from app.core.container import Container
from app.models.chat_request import ChatRequest
from app.models.chat_response import ChatResponse
from app.services.chat_service import ChatService
from app.services.rag_service import RagService
from app.services.file_rag_service import (
    FileRagService,
    QueryClassifier,
    MapReduceService,
)

logger = logging.getLogger(__name__)

chat_router = APIRouter(prefix="/v1/chat", tags=["chat"])

# Initialize file RAG services
_file_rag_service = FileRagService()
_map_reduce_service = MapReduceService(_file_rag_service)

@chat_router.post("", response_model=ChatResponse)
@inject
async def chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(Provide[Container.chat_service]),
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    try:
        logger.info(f"API: Received chat request with {len(request.messages)} messages")
        logger.info(f"API: Model provider: {request.model_provider}, model: {request.model_name}")
        logger.info(f"API: Temperature: {request.temperature}, max_tokens: {request.max_tokens}")
        
        if request.file_ids:
            logger.info(f"API: File IDs provided: {request.file_ids}")
        
        # Start with any explicit context provided by the caller
        base_context = request.context or ""
        rag_context = ""
        file_context = ""

        # Get the last user message for context retrieval
        from app.enums import MessageRole as _MessageRole
        last_user = next(
            (m for m in reversed(request.messages) if m.role == _MessageRole.USER), 
            None
        )
        user_query = last_user.content if last_user else ""

        # ============= PROJECT RAG CONTEXT =============
        if request.project_ids and last_user:
            try:
                logger.info(
                    "API: Using project_ids=%s for RAG retrieval",
                    request.project_ids,
                )
                from app.core.config import settings as _settings
                # Use OpenAI API key for embeddings (not chat model key)
                openai_key = getattr(_settings, "OPENAI_API_KEY", None)
                rag_context = rag_service.build_context(
                    project_ids=request.project_ids,
                    query=user_query,
                    top_k=getattr(_settings, "RAG_TOP_K", 8),
                    api_key=openai_key,
                )
            except Exception as e:
                logger.error(f"API: Failed to build RAG context: {e}")

        # ============= FILE RAG CONTEXT =============
        if request.file_ids and last_user:
            try:
                # Check if query refers to singular file (use most recent) or multiple files
                is_singular = QueryClassifier.is_singular_query(user_query)
                file_ids_to_use = request.file_ids
                
                if is_singular and len(request.file_ids) > 1:
                    # Get the most recent file
                    most_recent = _file_rag_service.get_most_recent_file_id(request.file_ids)
                    if most_recent:
                        file_ids_to_use = [most_recent]
                        logger.info(
                            "API: Singular query detected, using most recent file_id=%s (from %d files)",
                            most_recent, len(request.file_ids)
                        )
                    else:
                        # Fallback to last in list
                        file_ids_to_use = [request.file_ids[-1]]
                        logger.info(
                            "API: Singular query detected, using last file_id=%s (fallback)",
                            file_ids_to_use[0]
                        )
                
                # Classify query: is it a global summary request or specific?
                is_global = QueryClassifier.is_global_query(user_query)
                logger.info(
                    "API: File query classification - global=%s, singular=%s, files=%d, query='%s...'",
                    is_global, is_singular, len(file_ids_to_use), user_query[:50]
                )

                # Use OpenAI API key for embeddings/summarization (not chat model key)
                from app.core.config import settings as _file_settings
                openai_key = getattr(_file_settings, "OPENAI_API_KEY", None)

                if is_global:
                    # Use map-reduce summarization for each file
                    summaries = []
                    for file_id in file_ids_to_use:
                        try:
                            # Get file metadata from store for file_name
                            chunks = _file_rag_service.get_all_chunks(file_id, openai_key)
                            if chunks:
                                file_name = chunks[0].metadata.get("file_name", file_id)
                                project_id = chunks[0].metadata.get("project_id") or (request.project_ids[0] if request.project_ids else None)
                                file_url = chunks[0].metadata.get("file_url")
                                
                                summary = await _map_reduce_service.summarize_file(
                                    file_id=file_id,
                                    file_name=file_name,
                                    project_id=project_id,
                                    file_url=file_url,
                                    api_key=openai_key,
                                )
                                
                                # Include URL in summary header if available
                                summary_header = f"[Summary of {file_name}]"
                                if file_url:
                                    summary_header += f" | Source: {file_url}"
                                summaries.append(f"{summary_header}\n{summary}")
                        except Exception as e:
                            logger.error(f"API: Failed to summarize file {file_id}: {e}")
                    
                    if summaries:
                        file_context = "\n\n".join(summaries)
                        logger.info("API: Generated file summaries for %d files", len(summaries))
                else:
                    # Extract metadata filters from query
                    metadata_filters = QueryClassifier.extract_metadata_filters(user_query)
                    if metadata_filters:
                        logger.info("API: Extracted metadata filters: %s", metadata_filters)
                    
                    # Use semantic search with optional metadata filtering
                    docs = _file_rag_service.search_file(
                        query=user_query,
                        file_ids=file_ids_to_use,
                        top_k=8,
                        metadata_filters=metadata_filters,
                        api_key=openai_key,
                    )
                    
                    if docs:
                        file_context = _map_reduce_service.build_file_context(docs)
                        logger.info(
                            "API: Retrieved %d file chunks, context length: %d",
                            len(docs), len(file_context)
                        )
            except Exception as e:
                logger.error(f"API: Failed to build file context: {e}")
        
        # ============= COMBINE PROJECT CONTEXTS (keep file context separate) =============
        project_context_parts = [
            c for c in [base_context.strip(), rag_context.strip()] 
            if c
        ]
        project_context = "\n\n".join(project_context_parts) if project_context_parts else None
        
        # Keep file_context separate for special formatting
        file_context_clean = file_context.strip() if file_context else None
        
        # Combine for logging
        all_context = "\n\n".join([c for c in [project_context, file_context_clean] if c]) if (project_context or file_context_clean) else None
        if all_context:
            logger.info(f"API: Final context - project: {len(project_context) if project_context else 0} chars, file: {len(file_context_clean) if file_context_clean else 0} chars")
            logger.info(f"API: Context preview: {all_context[:200]}{'...' if len(all_context) > 200 else ''}")
        
        response = await chat_service.get_chat_response(
            messages=[msg.dict() for msg in request.messages],
            model_provider=request.model_provider,
            model_name=request.model_name,
            api_key=request.api_key,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            context=project_context,
            file_context=file_context_clean
        )
        
        logger.info(f"API: Chat response generated successfully")
        return response
    except Exception as e:
        logger.error(f"API: Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@chat_router.post("/stream")
@inject
async def chat_stream(
    request: ChatRequest,
    chat_service: ChatService = Depends(Provide[Container.chat_service]),
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    try:
        logger.info(f"API: Received streaming chat request with {len(request.messages)} messages")
        logger.info(f"API: Model provider: {request.model_provider}, model: {request.model_name}")
        logger.info(f"API: Temperature: {request.temperature}, max_tokens: {request.max_tokens}")
        
        if request.file_ids:
            logger.info(f"API: File IDs provided: {request.file_ids}")
        
        base_context = request.context or ""
        rag_context = ""
        file_context = ""

        # Get the last user message for context retrieval
        from app.enums import MessageRole as _MessageRole
        last_user = next(
            (m for m in reversed(request.messages) if m.role == _MessageRole.USER),
            None,
        )
        user_query = last_user.content if last_user else ""

        # ============= PROJECT RAG CONTEXT =============
        if request.project_ids and last_user:
            try:
                logger.info(
                    "API: Using project_ids=%s for RAG retrieval (streaming)",
                    request.project_ids,
                )
                # Use OpenAI API key for embeddings (not chat model key)
                from app.core.config import settings as _stream_settings
                openai_key_stream = getattr(_stream_settings, "OPENAI_API_KEY", None)
                rag_context = rag_service.build_context(
                    project_ids=request.project_ids,
                    query=user_query,
                    top_k=8,
                    api_key=openai_key_stream,
                )
            except Exception as e:
                logger.error(f"API: Failed to build RAG context for streaming: {e}")

        # ============= FILE RAG CONTEXT =============
        if request.file_ids and last_user:
            try:
                # Check if query refers to singular file (use most recent) or multiple files
                is_singular = QueryClassifier.is_singular_query(user_query)
                file_ids_to_use = request.file_ids
                
                if is_singular and len(request.file_ids) > 1:
                    # Get the most recent file
                    most_recent = _file_rag_service.get_most_recent_file_id(request.file_ids)
                    if most_recent:
                        file_ids_to_use = [most_recent]
                        logger.info(
                            "API: Singular query detected, using most recent file_id=%s (from %d files)",
                            most_recent, len(request.file_ids)
                        )
                    else:
                        # Fallback to last in list
                        file_ids_to_use = [request.file_ids[-1]]
                        logger.info(
                            "API: Singular query detected, using last file_id=%s (fallback)",
                            file_ids_to_use[0]
                        )
                
                # Classify query: is it a global summary request or specific?
                is_global = QueryClassifier.is_global_query(user_query)
                logger.info(
                    "API: File query classification - global=%s, singular=%s, files=%d, query='%s...'",
                    is_global, is_singular, len(file_ids_to_use), user_query[:50]
                )

                # Use OpenAI API key for embeddings/summarization (not chat model key)
                from app.core.config import settings as _file_stream_settings
                openai_key_file = getattr(_file_stream_settings, "OPENAI_API_KEY", None)

                if is_global:
                    # Use map-reduce summarization for each file
                    summaries = []
                    for file_id in file_ids_to_use:
                        try:
                            # Get file metadata from store for file_name
                            chunks = _file_rag_service.get_all_chunks(file_id, openai_key_file)
                            if chunks:
                                file_name = chunks[0].metadata.get("file_name", file_id)
                                project_id = chunks[0].metadata.get("project_id") or (request.project_ids[0] if request.project_ids else None)
                                file_url = chunks[0].metadata.get("file_url")
                                
                                summary = await _map_reduce_service.summarize_file(
                                    file_id=file_id,
                                    file_name=file_name,
                                    project_id=project_id,
                                    file_url=file_url,
                                    api_key=openai_key_file,
                                )
                                
                                # Include URL in summary header if available
                                summary_header = f"[Summary of {file_name}]"
                                if file_url:
                                    summary_header += f" | Source: {file_url}"
                                summaries.append(f"{summary_header}\n{summary}")
                        except Exception as e:
                            logger.error(f"API: Failed to summarize file {file_id}: {e}")
                    
                    if summaries:
                        file_context = "\n\n".join(summaries)
                        logger.info("API: Generated file summaries for %d files", len(summaries))
                else:
                    # Extract metadata filters from query
                    metadata_filters = QueryClassifier.extract_metadata_filters(user_query)
                    if metadata_filters:
                        logger.info("API: Extracted metadata filters: %s", metadata_filters)
                    
                    # Use semantic search with optional metadata filtering
                    docs = _file_rag_service.search_file(
                        query=user_query,
                        file_ids=file_ids_to_use,
                        top_k=8,
                        metadata_filters=metadata_filters,
                        api_key=openai_key_file,
                    )
                    
                    if docs:
                        file_context = _map_reduce_service.build_file_context(docs)
                        logger.info(
                            "API: Retrieved %d file chunks, context length: %d",
                            len(docs), len(file_context)
                        )
            except Exception as e:
                logger.error(f"API: Failed to build file context: {e}")

        # ============= COMBINE PROJECT CONTEXTS (keep file context separate) =============
        project_context_parts = [
            c for c in [base_context.strip(), rag_context.strip()] 
            if c
        ]
        project_context = "\n\n".join(project_context_parts) if project_context_parts else None
        
        # Keep file_context separate for special formatting
        file_context_clean = file_context.strip() if file_context else None
        
        # Combine for logging
        all_context = "\n\n".join([c for c in [project_context, file_context_clean] if c]) if (project_context or file_context_clean) else None
        if all_context:
            logger.info(f"API: Final streaming context - project: {len(project_context) if project_context else 0} chars, file: {len(file_context_clean) if file_context_clean else 0} chars")
            logger.info(f"API: Streaming context preview: {all_context[:200]}{'...' if len(all_context) > 200 else ''}")
        
        async def event_generator():
            logger.info(f"API: Starting event generator for streaming response")
            async for chunk in chat_service.get_streaming_chat_response(
                messages=[msg.dict() for msg in request.messages],
                model_provider=request.model_provider,
                model_name=request.model_name,
                api_key=request.api_key,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                context=project_context,
                file_context=file_context_clean
            ):
                # Format as SSE with event type
                event_type = chunk["type"]
                logger.debug(f"API: Streaming event: {event_type}")
                yield f"event: {event_type}\ndata: {json.dumps(chunk)}\n\n"

        logger.info(f"API: Returning streaming response")
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream"
        )
    except Exception as e:
        logger.error(f"API: Error in streaming chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e)) 