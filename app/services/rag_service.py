from typing import List, Dict, Any, Optional
import logging
import time
from uuid import uuid4

from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import create_engine, text

from app.core.config import settings
from app.models.rag_models import ProjectMessage

logger = logging.getLogger(__name__)


class RagService:
    """
    Simple project-scoped RAG service.

    - Stores embeddings for (question, answer) pairs under a project_id.
    - Uses OpenAI embeddings + Postgres (pgvector) as vector store via langchain-postgres.
    - Allows retrieval of relevant context for a given project + query.
    - Supports per-request API keys via method parameters.
    
    Based on: https://docs.langchain.com/oss/python/integrations/vectorstores/pgvector
    """

    def __init__(self):
        # Cache embeddings and stores by API key to avoid recreating connections
        self._embeddings_cache: Dict[str, OpenAIEmbeddings] = {}
        self._store_cache: Dict[str, PGVector] = {}
        self._engine = None  # Cached SQLAlchemy engine for raw SQL operations

        logger.info(
            "RagService initialized with Postgres pgvector collection '%s' on %s/%s",
            settings.RAG_COLLECTION_NAME,
            settings.RAG_PG_HOST or "(not configured)",
            settings.RAG_PG_DB,
        )

    def _get_connection_string(self) -> str:
        """Build the Postgres connection string (psycopg3 style)."""
        if not settings.RAG_PG_HOST:
            raise ValueError(
                "RAG_PG_HOST is not set. Please configure it in the environment for RAG Postgres access."
            )
        password = settings.RAG_PG_PASSWORD
        if not password:
            raise ValueError(
                "RAG_PG_PASSWORD is not set. Please configure it in the environment for RAG Postgres access."
            )

        ssl_mode = "require" if settings.RAG_PG_USE_SSL else "disable"
        # psycopg3-style connection URL (uses psycopg, not psycopg2)
        return (
            f"postgresql+psycopg://{settings.RAG_PG_USER}:{password}"
            f"@{settings.RAG_PG_HOST}:{settings.RAG_PG_PORT}/{settings.RAG_PG_DB}"
            f"?sslmode={ssl_mode}"
        )

    def _get_engine(self):
        """Get cached SQLAlchemy engine for raw SQL operations."""
        if self._engine is None:
            logger.info("RagService: Creating SQLAlchemy engine")
            connection = self._get_connection_string()
            self._engine = create_engine(connection, pool_pre_ping=True)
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

        logger.info("RagService: Creating new OpenAI embeddings instance (cache_key=%s)", cache_key[:8])
        embeddings = OpenAIEmbeddings(
            api_key=key_to_use,
            model=settings.RAG_EMBEDDING_MODEL,
        )

        self._embeddings_cache[cache_key] = embeddings
        return embeddings

    def _get_store(self, api_key: Optional[str] = None) -> PGVector:
        """
        Get a PGVector instance using the configured Postgres connection.
        
        Uses the pattern from official docs:
        https://docs.langchain.com/oss/python/integrations/vectorstores/pgvector
        
        Args:
            api_key: OpenAI API key for embeddings (falls back to settings)
        """
        key_to_use = api_key or settings.OPENAI_API_KEY
        cache_key = key_to_use[:16] if key_to_use else "default"
        
        # Return cached store if available
        if cache_key in self._store_cache:
            return self._store_cache[cache_key]

        logger.info("RagService: Creating new PGVector store (cache_key=%s)", cache_key[:8])
        
        embeddings = self._get_embeddings(api_key)
        connection = self._get_connection_string()

        # Create vector store following official LangChain docs pattern
        # use_jsonb=True is important for metadata filtering to work properly
        store = PGVector(
            embeddings=embeddings,
            collection_name=settings.RAG_COLLECTION_NAME,
            connection=connection,
            use_jsonb=True,
        )

        self._store_cache[cache_key] = store
        return store

    def add_messages(
        self, project_id: str, messages: List[ProjectMessage], api_key: Optional[str] = None
    ) -> int:
        """Embed and store Q&A pairs under a given project_id."""
        if not messages:
            return 0

        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        ids: List[str] = []

        for m in messages:
            content = f"Question: {m.question}\nAnswer: {m.answer}"
            texts.append(content)
            # Convert message_id to string (Java may send Long)
            msg_id = str(m.message_id) if m.message_id is not None else str(uuid4())
            ids.append(msg_id)

            # Build metadata with project_id for filtering
            # excluded=false means this message will be used for retrieval
            metadata: Dict[str, Any] = {
                "project_id": project_id,
                "excluded": False,
            }
            if m.conversation_title:
                metadata["conversation_title"] = m.conversation_title
            metadatas.append(metadata)

        logger.info(
            "RagService: Adding %d messages for project_id=%s", len(texts), project_id
        )
        
        t0 = time.time()
        store = self._get_store(api_key)
        t1 = time.time()
        logger.info("RagService: Got store in %.2fs", t1 - t0)
        
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        t2 = time.time()
        logger.info("RagService: add_texts completed in %.2fs (total: %.2fs)", t2 - t1, t2 - t0)
        
        return len(texts)

    def build_context(
        self, project_ids: List[str], query: str, top_k: int, api_key: Optional[str] = None
    ) -> str:
        """
        Retrieve similar Q&A chunks for one or more projects and build a plain-text context string.

        Args:
            project_ids: List of project identifiers to filter by (searches across all specified projects)
            query: Query text to search for similar content
            top_k: Number of similar chunks to retrieve
            api_key: Optional API key to use for embeddings (falls back to settings if not provided)
        """
        if not query or not project_ids:
            return ""

        logger.info(
            "RagService: Retrieving context for project_ids=%s, top_k=%d",
            project_ids,
            top_k,
        )
        store = self._get_store(api_key)

        # Use filter syntax from official docs:
        # https://docs.langchain.com/oss/python/integrations/vectorstores/pgvector#filtering-support
        # Filter by project_ids (using $in for multiple) AND exclude messages marked as excluded
        docs = store.similarity_search(
            query=query,
            k=top_k,
            filter={
                "$and": [
                    {"project_id": {"$in": project_ids}},
                    {"excluded": {"$ne": True}},
                ]
            },
        )

        if not docs:
            logger.info(
                "RagService: No RAG documents found for project_ids=%s", project_ids
            )
            return ""

        context_chunks = []
        for i, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            title = meta.get("conversation_title") or ""
            header = f"[Context #{i}{f' - {title}' if title else ''}]"
            context_chunks.append(f"{header}\n{doc.page_content}")

        return "\n\n".join(context_chunks)

    def set_messages_excluded(
        self,
        message_ids: List[str],
        excluded: bool,
    ) -> int:
        """
        Enable or disable messages for retrieval by updating their 'excluded' metadata.

        Args:
            message_ids: List of message IDs to update
            excluded: True to exclude from retrieval, False to include

        Returns:
            Number of rows updated
        """
        if not message_ids:
            return 0

        # Convert all IDs to strings
        str_ids = [str(mid) for mid in message_ids]

        logger.info(
            "RagService: Setting excluded=%s for %d messages: %s",
            excluded,
            len(str_ids),
            str_ids[:5],  # Log first 5 IDs
        )

        # Use raw SQL to update the JSONB metadata
        # PGVector stores documents in langchain_pg_embedding table
        engine = self._get_engine()

        # Update the cmetadata JSONB field to set excluded flag
        # Use CAST() instead of :: to avoid conflict with SQLAlchemy parameter binding
        # Note: langchain_pg_embedding uses 'id' column (not 'uuid')
        update_sql = text("""
            UPDATE langchain_pg_embedding
            SET cmetadata = jsonb_set(
                COALESCE(cmetadata, CAST('{}' AS jsonb)),
                CAST(:json_path AS text[]),
                CAST(:excluded_value AS jsonb)
            )
            WHERE id = ANY(CAST(:ids AS text[]))
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
        """)

        with engine.connect() as conn:
            result = conn.execute(
                update_sql,
                {
                    "json_path": "{excluded}",
                    "excluded_value": "true" if excluded else "false",
                    "ids": str_ids,
                    "collection_name": settings.RAG_COLLECTION_NAME,
                },
            )
            conn.commit()
            updated = result.rowcount

        logger.info("RagService: Updated %d messages", updated)
        return updated

    def delete_messages(
        self,
        message_ids: List[str],
    ) -> int:
        """
        Delete messages from the vector store by their IDs.

        Args:
            message_ids: List of message IDs to delete

        Returns:
            Number of rows deleted
        """
        if not message_ids:
            return 0

        # Convert all IDs to strings
        str_ids = [str(mid) for mid in message_ids]

        logger.info("RagService: Deleting %d messages: %s", len(str_ids), str_ids[:5])

        # Use raw SQL to delete (no embeddings/API key needed)
        engine = self._get_engine()

        delete_sql = text("""
            DELETE FROM langchain_pg_embedding
            WHERE id = ANY(CAST(:ids AS text[]))
            AND collection_id = (
                SELECT uuid FROM langchain_pg_collection
                WHERE name = :collection_name
                LIMIT 1
            )
        """)

        with engine.connect() as conn:
            result = conn.execute(
                delete_sql,
                {
                    "ids": str_ids,
                    "collection_name": settings.RAG_COLLECTION_NAME,
                },
            )
            conn.commit()
            deleted = result.rowcount

        logger.info("RagService: Deleted %d messages", deleted)
        return deleted
