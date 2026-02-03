from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from dependency_injector.wiring import inject, Provide
import logging
import asyncio
from functools import partial

from app.core.container import Container
from app.core.config import settings
from app.models.rag_models import (
    RagIngestRequest,
    RagRetrieveRequest,
    RagToggleRequest,
    RagDeleteRequest,
    FileIngestRequest,
    FileIngestResponse,
    FileDeleteRequest,
    FileDeleteResponse,
    FileStatusResponse,
    FileIngestRawRequest,
)
from app.services.rag_service import RagService
from app.services.file_rag_service import FileRagService
from app.services.docling_file_processor import DoclingFileProcessor

logger = logging.getLogger(__name__)
rag_router = APIRouter(prefix="/v1/rag", tags=["rag"])

# Initialize file RAG service singleton
_file_rag_service = FileRagService()
# Initialize Docling processor singleton
_docling_processor = DoclingFileProcessor()


@rag_router.post("/messages")
@inject
async def ingest_rag_messages(
    request: RagIngestRequest,
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    """
    Ingest Q&A messages for a given project so they can be used for RAG later.

    Expected payload from Java:
    {
      "project_id": "project-123",
      "messages": [
        { "question": "...", "answer": "...", "conversation_title": "..." }
      ]
    }
    """
    try:
        logger.info(
            f"RAG ingest: project_id={request.project_id}, messages_count={len(request.messages)}, "
            f"has_api_key={bool(request.api_key)}"
        )
        count = rag_service.add_messages(
            request.project_id, request.messages, api_key=request.api_key
        )
        logger.info(f"RAG ingest: Successfully ingested {count} messages for project_id={request.project_id}")
        return {
            "status": "ok",
            "project_id": request.project_id,
            "messages_ingested": count,
        }
    except ValueError as e:
        # Typically missing OPENAI_API_KEY or similar configuration issues
        logger.error(f"RAG ingest ValueError: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"RAG ingest Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest messages: {str(e)}")


@rag_router.post("/retrieve")
@inject
async def retrieve_rag_context(
    request: RagRetrieveRequest,
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    """
    Optional helper endpoint to fetch RAG context text for one or more projects + query.
    """
    try:
        top_k = request.top_k or settings.RAG_TOP_K
        context = rag_service.build_context(
            project_ids=request.project_ids,
            query=request.query,
            top_k=top_k,
            api_key=request.api_key,
        )
        return {
            "status": "ok",
            "project_ids": request.project_ids,
            "top_k": top_k,
            "context": context,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve context: {e}")


@rag_router.post("/messages/disable")
@inject
async def disable_rag_messages(
    request: RagToggleRequest,
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    """
    Disable messages from being used in RAG retrieval.
    Messages are not deleted, just marked as excluded.

    Expected payload from Java:
    {
      "message_ids": [123, 456, 789],
      "api_key": "..." (optional)
    }
    """
    try:
        logger.info(f"RAG disable: disabling {len(request.message_ids)} messages")
        updated = rag_service.set_messages_excluded(
            message_ids=[str(mid) for mid in request.message_ids],
            excluded=True,
        )
        return {
            "status": "ok",
            "messages_disabled": updated,
        }
    except Exception as e:
        logger.error(f"RAG disable Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to disable messages: {str(e)}")


@rag_router.post("/messages/enable")
@inject
async def enable_rag_messages(
    request: RagToggleRequest,
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    """
    Re-enable messages for RAG retrieval (undo disable).

    Expected payload from Java:
    {
      "message_ids": [123, 456, 789],
      "api_key": "..." (optional)
    }
    """
    try:
        logger.info(f"RAG enable: enabling {len(request.message_ids)} messages")
        updated = rag_service.set_messages_excluded(
            message_ids=[str(mid) for mid in request.message_ids],
            excluded=False,
        )
        return {
            "status": "ok",
            "messages_enabled": updated,
        }
    except Exception as e:
        logger.error(f"RAG enable Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to enable messages: {str(e)}")


@rag_router.post("/messages/delete")
@inject
async def delete_rag_messages(
    request: RagDeleteRequest,
    rag_service: RagService = Depends(Provide[Container.rag_service]),
):
    """
    Permanently delete messages from RAG storage.

    Expected payload from Java:
    {
      "message_ids": [123, 456, 789],
      "api_key": "..." (optional)
    }
    """
    try:
        logger.info(f"RAG delete: deleting {len(request.message_ids)} messages")
        deleted = rag_service.delete_messages(
            message_ids=[str(mid) for mid in request.message_ids],
        )
        return {
            "status": "ok",
            "messages_deleted": deleted,
        }
    except Exception as e:
        logger.error(f"RAG delete Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete messages: {str(e)}")


# ============= FILE ENDPOINTS =============

@rag_router.post("/files/ingest", response_model=FileIngestResponse)
async def ingest_file_chunks(request: FileIngestRequest):
    """
    Ingest file chunks for RAG storage.
    
    Java backend should:
    1. Extract text from file
    2. Chunk the text (with overlap if needed)
    3. Send chunks to this endpoint with metadata
    
    Expected payload from Java:
    {
      "file_id": "uuid-of-file",
      "file_name": "document.pdf",
      "project_id": "project-123",  // Optional
      "file_type": "pdf",  // Optional
      "file_url": "https://example.com/files/document.pdf",  // Optional - URL for source citations
      "chunks": [
        {
          "content": "text content...",
          "chunk_index": 0,
          "page": 1,  // Optional
          "chapter": "Introduction"  // Optional
        },
        ...
      ],
      "api_key": "..."  // Optional
    }
    """
    try:
        logger.info(
            f"File ingest: file_id={request.file_id}, file_name={request.file_name}, "
            f"chunks_count={len(request.chunks)}"
        )
        
        count = _file_rag_service.ingest_file(
            file_id=request.file_id,
            file_name=request.file_name,
            project_id=request.project_id,
            chunks=request.chunks,
            file_type=request.file_type,
            file_url=request.file_url,
            api_key=request.api_key,
        )
        
        logger.info(
            f"File ingest: Successfully ingested {count} chunks for file_id={request.file_id}"
        )
        
        return FileIngestResponse(
            status="ok",
            file_id=request.file_id,
            file_name=request.file_name,
            chunks_ingested=count,
        )
        
    except ValueError as e:
        logger.error(f"File ingest ValueError: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"File ingest Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest file: {str(e)}")


async def _process_file_async(
    file_id: str,
    file_name: str,
    file_url: str,
    project_id: str = None,
    api_key: str = None,
):
    """
    Background task to process file with Docling and ingest chunks.
    This runs asynchronously to avoid blocking the HTTP request.
    """
    import time
    total_start = time.time()
    
    try:
        logger.info(
            "[TIMER] ========== STARTING FILE INGESTION ==========\n"
            "[TIMER] file_id=%s, file_name=%s\n"
            "[TIMER] file_url=%s",
            file_id,
            file_name,
            file_url,
        )

        # ========== STAGE 1 & 2: DOCLING (Download + Parse + Chunk) ==========
        docling_start = time.time()
        
        # Run Docling processing in a thread pool to avoid blocking the event loop
        # (Docling's convert() is CPU-bound and synchronous)
        loop = asyncio.get_event_loop()
        chunks, docling_timing = await loop.run_in_executor(
            None,
            _docling_processor.process_file_from_url,
            file_url,
            file_name,
        )
        
        docling_duration = time.time() - docling_start

        logger.info(
            "[TIMER] file_id=%s, file_name=%s: DOCLING STAGE COMPLETE\n"
            "[TIMER]   - Download & Parse: %.2fs\n"
            "[TIMER]   - Markdown Export: %.2fs\n"
            "[TIMER]   - Total Docling: %.2fs\n"
            "[TIMER]   - Chunks created: %d\n"
            "[TIMER]   - Markdown length: %d chars",
            file_id,
            file_name,
            docling_timing.get("download_parse_seconds", 0),
            docling_timing.get("markdown_export_seconds", 0),
            docling_duration,
            len(chunks),
            docling_timing.get("markdown_length", 0),
        )

        # Update progress tracker with total chunk count (Docling phase complete)
        with _file_rag_service._progress_lock:
            if file_id in _file_rag_service._progress_tracker:
                _file_rag_service._progress_tracker[file_id]["total"] = len(chunks)
                # Progress will now show accurate percentage based on chunk ingestion

        # ========== STAGE 3: EMBEDDINGS (Ingest to Vector Store) ==========
        logger.info(
            "[TIMER] file_id=%s, file_name=%s: Starting EMBEDDINGS stage (%d chunks)...",
            file_id,
            file_name,
            len(chunks),
        )
        embeddings_start = time.time()
        
        # Ingest chunks (this is also synchronous but faster)
        ingest_func = partial(
            _file_rag_service.ingest_file,
            file_id=file_id,
            file_name=file_name,
            project_id=project_id,
            chunks=chunks,
            file_type=None,
            file_url=file_url,
            api_key=api_key,
        )
        count = await loop.run_in_executor(None, ingest_func)
        
        embeddings_duration = time.time() - embeddings_start
        total_duration = time.time() - total_start

        # ========== FINAL SUMMARY ==========
        logger.info(
            "[TIMER] ========== FILE INGESTION COMPLETE ==========\n"
            "[TIMER] file_id=%s, file_name=%s\n"
            "[TIMER] TIMING BREAKDOWN:\n"
            "[TIMER]   1. Docling (download+parse+chunk): %.2fs\n"
            "[TIMER]   2. Embeddings (vector store):     %.2fs\n"
            "[TIMER]   ─────────────────────────────────────\n"
            "[TIMER]   TOTAL TIME:                       %.2fs\n"
            "[TIMER] STATS:\n"
            "[TIMER]   - Chunks ingested: %d\n"
            "[TIMER]   - Avg time per chunk: %.3fs\n"
            "[TIMER] ===========================================",
            file_id,
            file_name,
            docling_duration,
            embeddings_duration,
            total_duration,
            count,
            embeddings_duration / count if count > 0 else 0,
        )

    except Exception as e:
        total_duration = time.time() - total_start
        logger.error(
            "[TIMER] ========== FILE INGESTION FAILED ==========\n"
            "[TIMER] file_id=%s, file_name=%s\n"
            "[TIMER] Time before failure: %.2fs\n"
            "[TIMER] Error: %s\n"
            "[TIMER] ===========================================",
            file_id,
            file_name,
            total_duration,
            str(e),
            exc_info=True,
        )
        # Update status to failed in the progress tracker
        with _file_rag_service._progress_lock:
            if file_id in _file_rag_service._progress_tracker:
                _file_rag_service._progress_tracker[file_id]["status"] = "failed"
                _file_rag_service._progress_tracker[file_id]["error"] = str(e)


@rag_router.post("/files/ingest_raw_url", response_model=FileIngestResponse)
async def ingest_file_from_url(
    request: FileIngestRawRequest, background_tasks: BackgroundTasks
):
    """
    Ingest a raw file for RAG storage using a URL and Docling.
    
    This endpoint returns immediately and processes the file in the background.
    Use the status endpoint to track progress.

    Java/backend workflow:
    1. Store the uploaded file (e.g., S3, object storage, internal file service).
    2. Call this endpoint with:
       - file_id: stable ID for the file
       - file_name: original filename
       - file_url: URL that Python can use to fetch/parse the file
       - project_id (optional)
       - api_key (optional, for embeddings)
    3. Poll GET /api/v1/rag/files/{file_id}/status to track progress.
    """
    try:
        logger.info(
            "File ingest (raw_url): file_id=%s, file_name=%s, file_url=%s (queued for background processing)",
            request.file_id,
            request.file_name,
            request.file_url,
        )

        # Initialize progress tracking with start time
        from datetime import datetime
        with _file_rag_service._progress_lock:
            _file_rag_service._progress_tracker[request.file_id] = {
                "total": 0,  # Will be updated when we know chunk count
                "processed": 0,
                "status": "processing",
                "started_at": datetime.now(),  # Set immediately so we can track Docling phase
                "file_name": request.file_name,
            }

        # Queue the processing task to run in the background
        background_tasks.add_task(
            _process_file_async,
            file_id=request.file_id,
            file_name=request.file_name,
            file_url=request.file_url,
            project_id=request.project_id,
            api_key=request.api_key,
        )

        # Return immediately - processing happens in background
        return FileIngestResponse(
            status="ok",
            file_id=request.file_id,
            file_name=request.file_name,
            chunks_ingested=0,  # Will be updated when processing completes
        )

    except Exception as e:
        logger.error(f"File ingest (raw_url) Exception: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to queue file for processing: {str(e)}",
        )


@rag_router.delete("/files/{file_id}", response_model=FileDeleteResponse)
async def delete_file(file_id: str):
    """
    Delete a file and its cached summary from RAG storage.
    
    This removes:
    - All text chunks for the file
    - Any cached map-reduce summary
    """
    try:
        logger.info(f"File delete: file_id={file_id}")
        
        chunks_deleted, summary_deleted = _file_rag_service.delete_file(file_id)
        
        logger.info(
            f"File delete: Deleted file_id={file_id} (chunks={chunks_deleted}, summary={summary_deleted})"
        )
        
        return FileDeleteResponse(
            status="ok",
            file_id=file_id,
            chunks_deleted=chunks_deleted,
            summary_deleted=summary_deleted,
        )
        
    except Exception as e:
        logger.error(f"File delete Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {str(e)}")


@rag_router.get("/files/{file_id}/status", response_model=FileStatusResponse)
async def get_file_status(file_id: str):
    """
    Check the status of a file ingestion with progress percentage.
    
    Java can poll this endpoint while showing loading state to the user.
    
    Returns:
        - "ready": File has been ingested and is ready for use (100%)
        - "processing": File is currently being ingested (0-99%)
        - "not_found": File has not been ingested yet (0%)
        - "failed": Ingestion failed (with error message)
    
    Usage:
        1. Java calls POST /api/v1/rag/files/ingest (returns immediately)
        2. Java polls GET /api/v1/rag/files/{file_id}/status every 500ms
        3. Show progress bar with progress_percentage
        4. When status is "ready", show success to the user
        
    Example response:
        {
            "status": "processing",
            "file_id": "uuid",
            "chunks_count": 25,
            "file_name": "document.pdf",
            "has_summary": false,
            "progress_percentage": 50.0,
            "processed": 25,
            "total": 50
        }
    """
    try:
        logger.debug(f"File status check: file_id={file_id}")
        
        status_info = _file_rag_service.get_file_status(file_id)
        
        response = FileStatusResponse(
            status=status_info["status"],
            file_id=file_id,
            chunks_count=status_info["chunks_count"],
            file_name=status_info.get("file_name"),
            has_summary=status_info.get("has_summary", False),
            progress_percentage=status_info.get("progress_percentage", 0.0),
            processed=status_info.get("processed", 0),
            total=status_info.get("total", 0),
        )
        
        # Add error if present
        if "error" in status_info:
            response.error = status_info["error"]
        
        return response
        
    except Exception as e:
        logger.error(f"File status check Exception: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to check file status: {str(e)}")

