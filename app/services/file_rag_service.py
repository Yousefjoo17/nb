"""
File RAG Service - Handles file-specific RAG operations.

This service manages:
- Ingesting file chunks into pgvector
- Searching file content with metadata filtering
- Caching and retrieving file summaries
- Deleting files and their cached summaries
"""

from typing import List, Dict, Any, Optional
import logging
import re
import asyncio
from datetime import datetime, timedelta
from threading import Lock

from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from sqlalchemy import create_engine, text

from app.core.config import settings
from app.models.rag_models import FileChunk

logger = logging.getLogger(__name__)


class FileRagService:
    """
    Service for file-based RAG operations.
    
    Handles ingestion, search, summarization, and deletion of file content.
    """

    def __init__(self):
        self._embeddings_cache: Dict[str, OpenAIEmbeddings] = {}
        self._store_cache: Dict[str, PGVector] = {}
        self._engine = None
        
        # Progress tracking: file_id -> {"total": int, "processed": int, "status": str, "started_at": datetime}
        self._progress_tracker: Dict[str, Dict[str, Any]] = {}
        self._progress_lock = Lock()
        
        logger.info(
            "FileRagService initialized with collection '%s'",
            settings.RAG_COLLECTION_NAME,
        )

    def _get_connection_string(self) -> str:
        """Build the Postgres connection string."""
        if not settings.RAG_PG_HOST:
            raise ValueError("RAG_PG_HOST is not configured")
        if not settings.RAG_PG_PASSWORD:
            raise ValueError("RAG_PG_PASSWORD is not configured")

        ssl_mode = "require" if settings.RAG_PG_USE_SSL else "disable"
        return (
            f"postgresql+psycopg://{settings.RAG_PG_USER}:{settings.RAG_PG_PASSWORD}"
            f"@{settings.RAG_PG_HOST}:{settings.RAG_PG_PORT}/{settings.RAG_PG_DB}"
            f"?sslmode={ssl_mode}"
        )

    def _get_engine(self):
        """Get cached SQLAlchemy engine."""
        if self._engine is None:
            logger.info("FileRagService: Creating SQLAlchemy engine")
            self._engine = create_engine(self._get_connection_string(), pool_pre_ping=True)
        return self._engine

    def _get_embeddings(self, api_key: Optional[str] = None) -> OpenAIEmbeddings:
        """
        Get embeddings instance.
        
        Uses passed api_key if provided, falls back to settings.OPENAI_API_KEY.
        Note: This must be an OpenAI API key (not DeepSeek/Gemini).
        """
        key_to_use = api_key or settings.OPENAI_API_KEY
        if not key_to_use:
            raise ValueError(
                "OpenAI API key is required for embeddings. "
                "Pass it via request.api_key or set OPENAI_API_KEY in settings."
            )

        cache_key = key_to_use[:16] if key_to_use else "default"
        if cache_key in self._embeddings_cache:
            return self._embeddings_cache[cache_key]

        embeddings = OpenAIEmbeddings(
            api_key=key_to_use,
            model=settings.RAG_EMBEDDING_MODEL,
        )
        self._embeddings_cache[cache_key] = embeddings
        return embeddings

    def _get_store(self, api_key: Optional[str] = None, force_refresh: bool = False) -> PGVector:
        """
        Get PGVector store instance.
        
        Args:
            api_key: OpenAI API key for embeddings (falls back to settings)
            force_refresh: If True, create a new store instance (useful after connection errors)
        """
        key_to_use = api_key or settings.OPENAI_API_KEY
        cache_key = key_to_use[:16] if key_to_use else "default"

        if not force_refresh and cache_key in self._store_cache:
            return self._store_cache[cache_key]

        embeddings = self._get_embeddings(api_key)
        store = PGVector(
            embeddings=embeddings,
            collection_name=settings.RAG_COLLECTION_NAME,
            connection=self._get_connection_string(),
            use_jsonb=True,
        )
        self._store_cache[cache_key] = store
        return store
    
    def _clear_store_cache(self, api_key: Optional[str] = None):
        """Clear cached store to force recreation on next access."""
        key_to_use = api_key or settings.OPENAI_API_KEY
        cache_key = key_to_use[:16] if key_to_use else "default"
        if cache_key in self._store_cache:
            del self._store_cache[cache_key]
            logger.info("FileRagService: Cleared cached store for key=%s", cache_key[:8])

    # ============= INGEST =============

    def ingest_file(
        self,
        file_id: str,
        file_name: str,
        chunks: List[FileChunk],
        project_id: Optional[str] = None,
        file_type: Optional[str] = None,
        file_url: Optional[str] = None,
        api_key: Optional[str] = None,
        batch_size: int = 50,
    ) -> int:
        """
        Ingest file chunks into the vector store with progress tracking.
        
        Args:
            file_id: Unique file identifier
            file_name: Original file name
            project_id: Optional project this file belongs to
            chunks: List of FileChunk objects
            file_type: File type (pdf, docx, etc.)
            api_key: Optional API key for embeddings
            batch_size: Number of chunks to process per batch (for progress tracking)
            
        Returns:
            Number of chunks ingested
        """
        if not chunks:
            return 0

        total_chunks = len(chunks)
        
        # Initialize progress tracking
        with self._progress_lock:
            self._progress_tracker[file_id] = {
                "total": total_chunks,
                "processed": 0,
                "status": "processing",
                "started_at": datetime.now(),
                "file_name": file_name,
            }

        try:
            store = self._get_store(api_key)
            max_retries = 3
            
            # Process chunks in batches to track progress
            for batch_start in range(0, total_chunks, batch_size):
                batch_end = min(batch_start + batch_size, total_chunks)
                batch_chunks = chunks[batch_start:batch_end]
                
                texts: List[str] = []
                metadatas: List[Dict[str, Any]] = []
                ids: List[str] = []

                for idx, chunk in enumerate(batch_chunks):
                    # Always use global index to ensure unique IDs
                    # This prevents duplicate IDs when chunk_index from Java is missing or duplicated
                    global_idx = batch_start + idx
                    
                    texts.append(chunk.content)
                    ids.append(f"{file_id}-chunk-{global_idx}")

                    metadata: Dict[str, Any] = {
                        "file_id": file_id,
                        "file_name": file_name,
                        "type": "chunk",
                        "chunk_index": global_idx,  # Store global index for consistency
                        "excluded": False,
                    }
                    
                    # Preserve original chunk_index from Java if provided (for reference)
                    if chunk.chunk_index is not None:
                        metadata["original_chunk_index"] = chunk.chunk_index
                    
                    # Add project_id if provided
                    if project_id:
                        metadata["project_id"] = project_id
                    
                    # Add optional metadata
                    if file_type:
                        metadata["file_type"] = file_type
                    if file_url:
                        metadata["file_url"] = file_url
                    if chunk.page is not None:
                        metadata["page"] = chunk.page
                    if chunk.sheet:
                        metadata["sheet"] = chunk.sheet
                    if chunk.slide is not None:
                        metadata["slide"] = chunk.slide
                    if chunk.chapter:
                        metadata["chapter"] = chunk.chapter
                    if chunk.section:
                        metadata["section"] = chunk.section
                    if chunk.row_range:
                        metadata["row_range"] = chunk.row_range

                    metadatas.append(metadata)

                # Ingest this batch with retry logic
                logger.debug(
                    "FileRagService: Ingesting batch %d-%d/%d for file_id=%s",
                    batch_start + 1, batch_end, total_chunks, file_id
                )
                
                # Retry logic for connection errors
                last_error = None
                batch_success = False
                for attempt in range(max_retries):
                    try:
                        logger.debug(
                            "FileRagService: Adding batch to collection '%s' with file_id=%s",
                            settings.RAG_COLLECTION_NAME,
                            file_id,
                        )
                        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
                        batch_success = True
                        logger.debug(
                            "FileRagService: Successfully added batch to collection '%s'",
                            settings.RAG_COLLECTION_NAME,
                        )
                        break  # Success, exit retry loop
                    except Exception as e:
                        last_error = e
                        error_str = str(e).lower()
                        # Check if it's a connection error
                        is_connection_error = any(keyword in error_str for keyword in [
                            "connection", "closed", "timeout", "operationalerror", "server closed"
                        ])
                        
                        if is_connection_error and attempt < max_retries - 1:
                            logger.warning(
                                "FileRagService: Connection error on attempt %d/%d for batch %d-%d, refreshing store: %s",
                                attempt + 1, max_retries, batch_start + 1, batch_end, e
                            )
                            # Clear cache and get fresh store
                            self._clear_store_cache(api_key)
                            store = self._get_store(api_key, force_refresh=True)
                            continue
                        else:
                            # If not a connection error or last attempt, re-raise immediately
                            raise
                
                if not batch_success:
                    # This shouldn't happen due to raise above, but just in case
                    if last_error:
                        raise last_error
                    raise RuntimeError("Failed to ingest batch after retries")
                
                # Update progress
                with self._progress_lock:
                    if file_id in self._progress_tracker:
                        self._progress_tracker[file_id]["processed"] = batch_end
                        logger.debug(
                            "FileRagService: Progress %d/%d (%.1f%%) for file_id=%s",
                            batch_end, total_chunks, (batch_end / total_chunks * 100), file_id
                        )

            logger.info(
                "FileRagService: Successfully ingested %d chunks for file_id=%s",
                total_chunks, file_id
            )
            
            # Mark as completed
            with self._progress_lock:
                if file_id in self._progress_tracker:
                    self._progress_tracker[file_id]["status"] = "completed"
                    self._progress_tracker[file_id]["processed"] = total_chunks
                    # Keep progress for 5 minutes after completion for status checks
                    self._progress_tracker[file_id]["completed_at"] = datetime.now()
            
            return total_chunks
            
        except Exception as e:
            # Mark as failed
            with self._progress_lock:
                if file_id in self._progress_tracker:
                    self._progress_tracker[file_id]["status"] = "failed"
                    self._progress_tracker[file_id]["error"] = str(e)
            logger.error("FileRagService: Failed to ingest file_id=%s: %s", file_id, e)
            raise

    # ============= SEARCH =============

    def search_file(
        self,
        query: str,
        file_ids: List[str],
        top_k: int = 8,
        metadata_filters: Optional[Dict[str, Any]] = None,
        api_key: Optional[str] = None,
    ) -> List[Document]:
        """
        Search for relevant chunks in specified files.
        
        Args:
            query: Search query
            file_ids: List of file IDs to search within
            top_k: Number of results to return
            metadata_filters: Additional metadata filters (page, chapter, etc.)
            api_key: Optional API key for embeddings
            
        Returns:
            List of matching documents
        """
        if not file_ids:
            return []

        # Build filter
        filter_conditions = [
            {"file_id": {"$in": file_ids}},
            {"type": {"$eq": "chunk"}},
            {"excluded": {"$ne": True}},
        ]

        # Add metadata filters if provided
        if metadata_filters:
            for key, value in metadata_filters.items():
                if value is not None:
                    filter_conditions.append({key: {"$eq": value}})

        logger.info(
            "FileRagService: Searching files=%s, query='%s...', filters=%s",
            file_ids, query[:50], metadata_filters
        )

        store = self._get_store(api_key)
        docs = store.similarity_search(
            query=query,
            k=top_k,
            filter={"$and": filter_conditions},
        )

        logger.info("FileRagService: Found %d matching chunks", len(docs))
        return docs

    # ============= SUMMARY CACHE =============

    def get_cached_summary(
        self,
        file_id: str,
        api_key: Optional[str] = None,
    ) -> Optional[str]:
        """
        Get cached summary for a file if it exists.
        
        Returns:
            Summary text or None if not cached
        """
        engine = self._get_engine()
        
        query = text("""
            SELECT document FROM langchain_pg_embedding
            WHERE cmetadata->>'file_id' = :file_id
            AND cmetadata->>'type' = 'summary'
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
            LIMIT 1
        """)

        with engine.connect() as conn:
            result = conn.execute(
                query,
                {"file_id": file_id, "collection_name": settings.RAG_COLLECTION_NAME}
            )
            row = result.fetchone()

        if row:
            logger.info("FileRagService: Found cached summary for file_id=%s", file_id)
            return row[0]

        logger.info("FileRagService: No cached summary for file_id=%s", file_id)
        return None

    def store_summary(
        self,
        file_id: str,
        file_name: str,
        project_id: Optional[str] = None,
        file_url: Optional[str] = None,
        summary: str = "",
        api_key: Optional[str] = None,
    ) -> None:
        """Store a generated summary in the cache with retry logic."""
        metadata = {
            "file_id": file_id,
            "file_name": file_name,
            "type": "summary",
        }
        
        # Add project_id if provided
        if project_id:
            metadata["project_id"] = project_id
        if file_url:
            metadata["file_url"] = file_url

        max_retries = 3
        last_error = None
        
        for attempt in range(max_retries):
            try:
                store = self._get_store(api_key)
                store.add_texts(
                    texts=[summary],
                    metadatas=[metadata],
                    ids=[f"{file_id}-summary"],
                )
                logger.info("FileRagService: Stored summary for file_id=%s", file_id)
                return  # Success
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                # Check if it's a connection error
                if any(keyword in error_str for keyword in [
                    "connection", "closed", "timeout", "operationalerror"
                ]):
                    if attempt < max_retries - 1:
                        logger.warning(
                            "FileRagService: Connection error storing summary (attempt %d/%d), refreshing store: %s",
                            attempt + 1, max_retries, e
                        )
                        # Clear cache and retry
                        self._clear_store_cache(api_key)
                        continue
                # If not a connection error or last attempt, re-raise
                raise
        
        # If all retries failed, raise the last error
        if last_error:
            raise last_error

    # ============= DELETE =============

    def delete_file(self, file_id: str) -> tuple[int, bool]:
        """
        Delete all chunks and cached summary for a file.
        
        Returns:
            Tuple of (chunks_deleted, summary_deleted)
        """
        engine = self._get_engine()

        # Delete all documents for this file (chunks + summary)
        delete_sql = text("""
            DELETE FROM langchain_pg_embedding
            WHERE cmetadata->>'file_id' = :file_id
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
            RETURNING cmetadata->>'type' as doc_type
        """)

        with engine.connect() as conn:
            result = conn.execute(
                delete_sql,
                {"file_id": file_id, "collection_name": settings.RAG_COLLECTION_NAME}
            )
            rows = result.fetchall()
            conn.commit()

        chunks_deleted = sum(1 for row in rows if row[0] == "chunk")
        summary_deleted = any(row[0] == "summary" for row in rows)

        logger.info(
            "FileRagService: Deleted file_id=%s (chunks=%d, summary=%s)",
            file_id, chunks_deleted, summary_deleted
        )

        return chunks_deleted, summary_deleted

    # ============= GET MOST RECENT FILE =============

    def get_most_recent_file_id(self, file_ids: List[str]) -> Optional[str]:
        """
        Get the most recently ingested file_id from a list.
        
        This queries the database to find which file was ingested most recently
        by checking the creation time of the first chunk for each file.
        
        Args:
            file_ids: List of file IDs to check
            
        Returns:
            Most recent file_id, or None if no files found
        """
        if not file_ids:
            return None
        
        if len(file_ids) == 1:
            return file_ids[0]
        
        engine = self._get_engine()
        
        # Query to get the most recent file by checking the earliest chunk creation time
        # (assuming files are ingested sequentially, the most recent file will have the latest first chunk)
        # Build IN clause with placeholders
        placeholders = ",".join([f":file_id_{i}" for i in range(len(file_ids))])
        params = {f"file_id_{i}": fid for i, fid in enumerate(file_ids)}
        params["collection_name"] = settings.RAG_COLLECTION_NAME
        
        query = text(f"""
            SELECT 
                cmetadata->>'file_id' as file_id,
                MIN(created_at) as first_chunk_time
            FROM langchain_pg_embedding
            WHERE cmetadata->>'file_id' IN ({placeholders})
            AND cmetadata->>'type' = 'chunk'
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
            GROUP BY cmetadata->>'file_id'
            ORDER BY first_chunk_time DESC
            LIMIT 1
        """)
        
        try:
            with engine.connect() as conn:
                result = conn.execute(query, params)
                row = result.fetchone()
                
            if row and row[0]:
                logger.info(
                    "FileRagService: Most recent file_id=%s from %d files",
                    row[0], len(file_ids)
                )
                return row[0]
        except Exception as e:
            logger.warning(
                "FileRagService: Failed to query most recent file, using fallback: %s",
                e
            )
        
        # Fallback: if query fails, assume numeric file_ids and use the highest
        try:
            numeric_ids = [(int(fid), fid) for fid in file_ids if fid.isdigit()]
            if numeric_ids:
                most_recent = max(numeric_ids, key=lambda x: x[0])[1]
                logger.info(
                    "FileRagService: Using fallback, most recent file_id=%s (numeric)",
                    most_recent
                )
                return most_recent
        except (ValueError, TypeError):
            pass
        
        # Last fallback: return the last one in the list (assuming Java sends in order)
        logger.info(
            "FileRagService: Using last file_id in list as fallback: %s",
            file_ids[-1]
        )
        return file_ids[-1]

    # ============= GET ALL CHUNKS =============

    def get_all_chunks(
        self,
        file_id: str,
        api_key: Optional[str] = None,
    ) -> List[Document]:
        """
        Get all chunks for a file (for map-reduce summarization).
        
        Returns chunks ordered by chunk_index.
        """
        engine = self._get_engine()

        query = text("""
            SELECT id, document, cmetadata FROM langchain_pg_embedding
            WHERE cmetadata->>'file_id' = :file_id
            AND cmetadata->>'type' = 'chunk'
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
            ORDER BY (cmetadata->>'chunk_index')::int
        """)

        with engine.connect() as conn:
            result = conn.execute(
                query,
                {"file_id": file_id, "collection_name": settings.RAG_COLLECTION_NAME}
            )
            rows = result.fetchall()

        docs = []
        for row in rows:
            doc = Document(
                page_content=row[1],
                metadata=row[2] if row[2] else {},
            )
            docs.append(doc)

        logger.info("FileRagService: Retrieved %d chunks for file_id=%s", len(docs), file_id)
        return docs

    # ============= STATUS CHECK =============

    def get_file_status(self, file_id: str) -> Dict[str, Any]:
        """
        Check the status of a file ingestion with progress percentage.
        
        Returns:
            {
                "status": "ready" | "processing" | "not_found" | "failed",
                "chunks_count": int,
                "file_name": str | None,
                "has_summary": bool,
                "progress_percentage": float,  # 0-100
                "processed": int,
                "total": int
            }
        """
        # Check in-memory progress tracker first
        with self._progress_lock:
            progress_info = self._progress_tracker.get(file_id)
            
            # Clean up old completed entries (older than 5 minutes)
            now = datetime.now()
            to_remove = []
            for fid, info in self._progress_tracker.items():
                if info.get("status") == "completed" and "completed_at" in info:
                    if now - info["completed_at"] > timedelta(minutes=5):
                        to_remove.append(fid)
            for fid in to_remove:
                del self._progress_tracker[fid]
            
            # If we have active progress tracking, return it (ALWAYS prioritize this over database)
            if progress_info:
                status = progress_info["status"]
                total = progress_info.get("total", 0)
                processed = progress_info.get("processed", 0)
                started_at = progress_info.get("started_at")
                
                if status == "processing":
                    # Progress calculation with two phases:
                    # Phase 1 (Docling): 0-50% - time-based estimate
                    # Phase 2 (Ingestion): 50-100% - chunk-based progress
                    if total == 0 and started_at:
                        # Still in Docling phase - estimate 0-50% based on time
                        elapsed = (datetime.now() - started_at).total_seconds()
                        estimated_docling_time = 60  # seconds
                        docling_progress = min(50.0, (elapsed / estimated_docling_time) * 50.0)
                        progress_pct = max(5.0, docling_progress)  # At least 5% to show it's working
                    elif total > 0:
                        # Docling complete, now ingesting chunks - show 50-100% based on chunks
                        # Reserve 50% for Docling phase, remaining 50% for chunk ingestion
                        ingestion_progress = (processed / total) if total > 0 else 0.0
                        progress_pct = 50.0 + (ingestion_progress * 50.0)  # 50% + (0-50% based on chunks)
                    else:
                        progress_pct = 0.0
                    
                    return {
                        "status": "processing",
                        "chunks_count": processed,  # Current count
                        "file_name": progress_info.get("file_name"),
                        "has_summary": False,
                        "progress_percentage": round(progress_pct, 1),
                        "processed": processed,
                        "total": total if total > 0 else 1,  # Show 1 as placeholder during Docling
                    }
                elif status == "failed":
                    return {
                        "status": "failed",
                        "chunks_count": processed,
                        "file_name": progress_info.get("file_name"),
                        "has_summary": False,
                        "progress_percentage": round((processed / total * 100) if total > 0 else 0.0, 1),
                        "processed": processed,
                        "total": total,
                        "error": progress_info.get("error"),
                    }

        # If not in progress tracker, check database
        engine = self._get_engine()

        logger.info(
            "FileRagService: Checking database for file_id=%s (type=%s) in collection='%s'",
            file_id,
            type(file_id).__name__,
            settings.RAG_COLLECTION_NAME,
        )
        
        # First, check if collection exists
        collection_check_query = text("""
            SELECT uuid, name FROM langchain_pg_collection
            WHERE name = :collection_name
            LIMIT 1
        """)
        with engine.connect() as conn:
            collection_result = conn.execute(
                collection_check_query,
                {"collection_name": settings.RAG_COLLECTION_NAME}
            )
            collection_row = collection_result.fetchone()
            if not collection_row:
                logger.error(
                    "FileRagService: Collection '%s' does not exist in database!",
                    settings.RAG_COLLECTION_NAME,
                )
                # List available collections for debugging
                list_collections_query = text("""
                    SELECT name FROM langchain_pg_collection
                    ORDER BY name
                """)
                available = conn.execute(list_collections_query)
                available_names = [row[0] for row in available]
                logger.info(
                    "FileRagService: Available collections: %s",
                    available_names,
                )
            else:
                logger.info(
                    "FileRagService: Collection '%s' found with UUID: %s",
                    settings.RAG_COLLECTION_NAME,
                    collection_row[0],
                )

        query = text("""
            SELECT 
                COUNT(*) FILTER (WHERE cmetadata->>'type' = 'chunk') as chunks_count,
                COUNT(*) FILTER (WHERE cmetadata->>'type' = 'summary') as has_summary,
                MAX(cmetadata->>'file_name') as file_name
            FROM langchain_pg_embedding
            WHERE cmetadata->>'file_id' = :file_id
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
        """)

        with engine.connect() as conn:
            result = conn.execute(
                query,
                {"file_id": str(file_id), "collection_name": settings.RAG_COLLECTION_NAME}
            )
            row = result.fetchone()

        logger.info(
            "FileRagService: Database query result for file_id=%s: chunks_count=%s, has_summary=%s, file_name=%s",
            file_id,
            row[0] if row else None,
            row[1] if row else None,
            row[2] if row else None,
        )

        if not row or row[0] == 0:
            # Double-check if tracker exists (race condition protection)
            with self._progress_lock:
                progress_info = self._progress_tracker.get(file_id)
                if progress_info and progress_info.get("status") == "processing":
                    # Still processing - return processing status instead of not_found
                    total = progress_info.get("total", 0)
                    processed = progress_info.get("processed", 0)
                    started_at = progress_info.get("started_at")
                    
                    # Same two-phase progress calculation as above
                    if total == 0 and started_at:
                        # Still in Docling phase - estimate 0-50% based on time
                        elapsed = (datetime.now() - started_at).total_seconds()
                        estimated_docling_time = 60
                        docling_progress = min(50.0, (elapsed / estimated_docling_time) * 50.0)
                        progress_pct = max(5.0, docling_progress)
                    elif total > 0:
                        # Docling complete, now ingesting chunks - show 50-100% based on chunks
                        ingestion_progress = (processed / total) if total > 0 else 0.0
                        progress_pct = 50.0 + (ingestion_progress * 50.0)  # 50% + (0-50% based on chunks)
                    else:
                        progress_pct = 0.0
                    
                    return {
                        "status": "processing",
                        "chunks_count": processed,
                        "file_name": progress_info.get("file_name"),
                        "has_summary": False,
                        "progress_percentage": round(progress_pct, 1),
                        "processed": processed,
                        "total": total if total > 0 else 1,
                    }
            
            # Try to find if file_id exists in any collection (for debugging)
            debug_query = text("""
                SELECT 
                    COUNT(*) as total_count,
                    COUNT(DISTINCT collection_id) as collection_count,
                    array_agg(DISTINCT cmetadata->>'file_id') as file_ids
                FROM langchain_pg_embedding
                WHERE cmetadata->>'file_id' = :file_id
            """)
            with engine.connect() as conn:
                debug_result = conn.execute(debug_query, {"file_id": str(file_id)})
                debug_row = debug_result.fetchone()
                if debug_row and debug_row[0] > 0:
                    logger.warning(
                        "FileRagService: Found %d chunks for file_id=%s but in different collection(s). "
                        "Expected collection='%s', but chunks exist in %d different collection(s)",
                        debug_row[0],
                        file_id,
                        settings.RAG_COLLECTION_NAME,
                        debug_row[1],
                    )
                else:
                    logger.warning(
                        "FileRagService: No chunks found for file_id=%s in any collection",
                        file_id,
                    )
            return {
                "status": "not_found",
                "chunks_count": 0,
                "file_name": None,
                "has_summary": False,
                "progress_percentage": 0.0,
                "processed": 0,
                "total": 0,
            }

        chunks_count = row[0] or 0
        has_summary = (row[1] or 0) > 0
        file_name = row[2]

        return {
            "status": "ready",
            "chunks_count": chunks_count,
            "file_name": file_name,
            "has_summary": has_summary,
            "progress_percentage": 100.0,
            "processed": chunks_count,
            "total": chunks_count,
        }


# ============= QUERY CLASSIFIER =============

class QueryClassifier:
    """
    Classifies queries and extracts metadata filters.
    """

    # Keywords that indicate global/summary queries
    GLOBAL_KEYWORDS = [
        "summarize", "summary", "summarise", "overview", "what is this",
        "what's this", "explain the whole", "explain entire", "about this file",
        "about this document", "main points", "key points", "tldr", "tl;dr",
    ]
    
    # Keywords that indicate singular file reference (use most recent)
    SINGULAR_KEYWORDS = [
        "this file", "this pdf", "this document", "this doc", "the file",
        "the pdf", "the document", "what is this", "what's this",
        "explain this", "tell me about this", "describe this",
    ]
    
    # Keywords that indicate plural/multiple files
    PLURAL_KEYWORDS = [
        "these files", "these pdfs", "these documents", "all files",
        "all pdfs", "all documents", "both files", "multiple files",
    ]

    @classmethod
    def is_global_query(cls, query: str) -> bool:
        """
        Check if query is asking for a global summary of the file.
        """
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in cls.GLOBAL_KEYWORDS)
    
    @classmethod
    def is_singular_query(cls, query: str) -> bool:
        """
        Check if query refers to a single file (use most recent).
        
        Returns True if query uses singular language like "this file", "the pdf", etc.
        """
        query_lower = query.lower()
        
        # Check for plural keywords first (explicit multiple files)
        if any(keyword in query_lower for keyword in cls.PLURAL_KEYWORDS):
            return False
        
        # Check for singular keywords
        if any(keyword in query_lower for keyword in cls.SINGULAR_KEYWORDS):
            return True
        
        # Default: if no explicit plural, assume singular for ambiguous queries
        # (e.g., "what is this pdf about?" without explicit "these")
        return True

    @classmethod
    def extract_metadata_filters(cls, query: str) -> Dict[str, Any]:
        """
        Extract metadata filters from query using simple regex.
        
        Examples:
            "page 5" -> {"page": 5}
            "chapter 2" -> {"chapter": "2"}
            "the Sales sheet" -> {"sheet": "Sales"}
        """
        filters = {}
        query_lower = query.lower()

        # Page number: "page 5", "on page 12", "p. 5"
        page_match = re.search(r'(?:page|p\.?)\s*(\d+)', query_lower)
        if page_match:
            filters["page"] = int(page_match.group(1))

        # Chapter: "chapter 2", "ch. 3", "chapter III"
        chapter_match = re.search(r'(?:chapter|ch\.?)\s*(\d+|[ivxlc]+)', query_lower)
        if chapter_match:
            filters["chapter"] = chapter_match.group(1)

        # Slide: "slide 5", "on slide 10"
        slide_match = re.search(r'slide\s*(\d+)', query_lower)
        if slide_match:
            filters["slide"] = int(slide_match.group(1))

        # Sheet: "sheet Sales", "the Revenue sheet", "Sales sheet"
        # Match "X sheet" or "sheet X" patterns
        sheet_match = re.search(r'(?:sheet\s+["\']?(\w+)["\']?|(\w+)\s+sheet)', query_lower)
        if sheet_match:
            sheet_name = sheet_match.group(1) or sheet_match.group(2)
            if sheet_name not in ["the", "this", "that", "a", "an"]:
                filters["sheet"] = sheet_name

        return filters


# ============= MAP REDUCE SERVICE =============

class MapReduceService:
    """
    Service for parallel map-reduce summarization of large files.
    
    Note: We use asyncio.gather for parallel processing instead of LangChain's
    MapReduceDocumentsChain because:
    1. Our async approach provides true parallel execution
    2. We have more control over error handling and caching
    3. LangChain's chain is more suited for sequential document processing
    
    If you want to use LangChain's built-in chain, you can use:
        from langchain.chains import MapReduceDocumentsChain, ReduceDocumentsChain
        from langchain.chains.combine_documents.stuff import StuffDocumentsChain
    However, the async approach here is more efficient for parallel processing.
    """

    def __init__(self, file_rag_service: FileRagService):
        self.file_rag_service = file_rag_service

    async def summarize_file(
        self,
        file_id: str,
        file_name: str,
        project_id: Optional[str] = None,
        file_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
    ) -> str:
        """
        Generate a summary using map-reduce approach.
        
        1. Check cache first
        2. If not cached, fetch all chunks
        3. Summarize chunks in parallel (MAP)
        4. Combine summaries (REDUCE)
        5. Cache and return result
        """
        # Check cache first
        cached = self.file_rag_service.get_cached_summary(file_id, api_key)
        if cached:
            logger.info("MapReduceService: Returning cached summary for file_id=%s", file_id)
            return cached

        # Get all chunks
        chunks = self.file_rag_service.get_all_chunks(file_id, api_key)
        if not chunks:
            return "No content found for this file."

        logger.info(
            "MapReduceService: Starting map-reduce for file_id=%s (%d chunks)",
            file_id, len(chunks)
        )

        # Initialize LLM - uses passed api_key or falls back to settings
        llm = ChatOpenAI(
            api_key=api_key or settings.OPENAI_API_KEY,
            model=model,
            temperature=0.3,
        )

        # MAP: Summarize each chunk in parallel
        async def summarize_chunk(chunk: Document, index: int) -> str:
            prompt = f"""Summarize the following text section concisely, preserving key information:

{chunk.page_content}

Summary:"""
            try:
                response = await llm.ainvoke(prompt)
                return response.content
            except Exception as e:
                logger.warning("Failed to summarize chunk %d: %s", index, e)
                return f"[Chunk {index}: summary unavailable]"

        # Run parallel summarization
        chunk_summaries = await asyncio.gather(*[
            summarize_chunk(chunk, i) for i, chunk in enumerate(chunks)
        ])

        logger.info("MapReduceService: Completed MAP phase (%d summaries)", len(chunk_summaries))

        # REDUCE: Combine summaries
        combined_text = "\n\n".join([
            f"Section {i+1}:\n{summary}"
            for i, summary in enumerate(chunk_summaries)
            if summary and not summary.startswith("[Chunk")
        ])

        reduce_prompt = f"""You are summarizing a document called "{file_name}".

Below are summaries of each section of the document. Create a comprehensive but concise overall summary that captures the main points, key findings, and important details.

Section Summaries:
{combined_text}

Overall Summary:"""

        try:
            final_response = await llm.ainvoke(reduce_prompt)
            final_summary = final_response.content
        except Exception as e:
            logger.error("Failed to generate final summary: %s", e)
            final_summary = "Summary generation failed. Individual section summaries:\n\n" + combined_text

        logger.info("MapReduceService: Completed REDUCE phase, caching result")

        # Cache the summary
        self.file_rag_service.store_summary(
            file_id=file_id,
            file_name=file_name,
            project_id=project_id,
            file_url=file_url,
            summary=final_summary,
            api_key=api_key,
        )

        return final_summary

    def build_file_context(
        self,
        docs: List[Document],
        max_chars: int = 8000,
    ) -> str:
        """
        Build context string from retrieved documents.
        """
        if not docs:
            return ""

        context_parts = []
        total_chars = 0

        for i, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            
            # Build header with available metadata
            header_parts = [f"[File Context #{i}"]
            if meta.get("file_name"):
                header_parts.append(f" - {meta['file_name']}")
            if meta.get("file_url"):
                header_parts.append(f" | Source: {meta['file_url']}")
            if meta.get("page"):
                header_parts.append(f", Page {meta['page']}")
            if meta.get("chapter"):
                header_parts.append(f", Chapter {meta['chapter']}")
            if meta.get("section"):
                header_parts.append(f", {meta['section']}")
            if meta.get("sheet"):
                header_parts.append(f", Sheet: {meta['sheet']}")
            if meta.get("slide"):
                header_parts.append(f", Slide {meta['slide']}")
            header_parts.append("]")
            
            header = "".join(header_parts)
            content = f"{header}\n{doc.page_content}"
            
            if total_chars + len(content) > max_chars:
                break
                
            context_parts.append(content)
            total_chars += len(content)

        return "\n\n".join(context_parts)


