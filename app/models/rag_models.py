from typing import List, Optional, Union, Dict, Any

from pydantic import BaseModel, Field


# ============= FILE CHUNK MODELS =============

class FileChunk(BaseModel):
    """A single chunk of text from a file."""
    
    content: str = Field(..., description="The text content of this chunk")
    chunk_index: int = Field(..., description="Index of this chunk in the file (for ordering)")
    
    # Optional metadata - Java extracts what it can from the file
    page: Optional[int] = Field(default=None, description="Page number (PDF, DOCX)")
    sheet: Optional[str] = Field(default=None, description="Sheet name (Excel)")
    slide: Optional[int] = Field(default=None, description="Slide number (PowerPoint)")
    chapter: Optional[str] = Field(default=None, description="Chapter identifier")
    section: Optional[str] = Field(default=None, description="Section name/title")
    row_range: Optional[str] = Field(default=None, description="Row range for spreadsheets (e.g., '1-50')")


class FileIngestRequest(BaseModel):
    """Request to ingest file chunks for RAG storage."""
    
    file_id: str = Field(..., description="Unique identifier for the file")
    file_name: str = Field(..., description="Original file name")
    project_id: Optional[str] = Field(default=None, description="Optional project this file belongs to")
    chunks: List[FileChunk] = Field(..., description="List of text chunks from the file")
    file_type: Optional[str] = Field(default=None, description="File type (pdf, docx, xlsx, pptx, etc.)")
    file_url: Optional[str] = Field(default=None, description="Optional URL to access/view the file (for source citations)")
    api_key: Optional[str] = Field(default=None, description="API key for embeddings")


class FileIngestResponse(BaseModel):
    """Response after ingesting file chunks."""
    
    status: str
    file_id: str
    file_name: str
    chunks_ingested: int


class FileIngestRawRequest(BaseModel):
    """
    Request to ingest a raw file referenced by URL.

    The Python backend will:
    - Fetch and parse the document from `file_url` using Docling.
    - Chunk it into `FileChunk` instances.
    - Store chunks via `FileRagService`.
    """

    file_id: str = Field(..., description="Unique identifier for the file")
    file_name: str = Field(..., description="Original file name")
    file_url: str = Field(..., description="URL where the raw file can be fetched")
    project_id: Optional[str] = Field(
        default=None,
        description="Optional project this file belongs to",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key for embeddings (falls back to settings if omitted)",
    )


class FileDeleteRequest(BaseModel):
    """Request to delete a file and its cached summary from RAG storage."""
    
    file_id: str = Field(..., description="File ID to delete")
    project_id: Optional[str] = Field(default=None, description="Optional project scope")


class FileDeleteResponse(BaseModel):
    """Response after deleting a file."""
    
    status: str
    file_id: str
    chunks_deleted: int
    summary_deleted: bool


class FileStatusResponse(BaseModel):
    """Response for file status check."""
    
    status: str  # "ready" | "processing" | "not_found" | "failed"
    file_id: str
    chunks_count: int
    file_name: Optional[str] = None
    has_summary: bool = False
    progress_percentage: float = Field(..., ge=0.0, le=100.0, description="Progress percentage (0-100)")
    processed: int = Field(..., description="Number of chunks processed so far")
    total: int = Field(..., description="Total number of chunks to process")
    error: Optional[str] = Field(default=None, description="Error message if status is 'failed'")


# ============= PROJECT MESSAGE MODELS (EXISTING) =============

class ProjectMessage(BaseModel):
    """Single Q&A pair coming from the Java backend."""

    question: str = Field(..., description="User question text")
    answer: str = Field(..., description="Assistant answer text")
    conversation_title: Optional[str] = Field(
        default=None, description="Optional conversation title from Java side"
    )
    # message_id can be sent as string or number from Java
    message_id: Optional[Union[str, int]] = Field(
        default=None, description="Message identifier from Java side (used as vector store ID)"
    )


class RagIngestRequest(BaseModel):
    """Payload used by Java backend to push messages for RAG storage."""

    project_id: str = Field(..., description="Logical project/group identifier")
    messages: List[ProjectMessage] = Field(
        ..., description="Messages whose Q&A content will be embedded"
    )
    api_key: Optional[str] = Field(
        default=None, description="Optional API key for OpenAI embeddings (falls back to settings if not provided)"
    )


class RagRetrieveRequest(BaseModel):
    """Optional endpoint to fetch RAG context directly if desired."""

    project_ids: List[str] = Field(..., description="List of project IDs to retrieve from (searches across all specified projects)")
    query: str = Field(..., description="Query text to search similar past Q&A")
    top_k: int = Field(
        default=8, ge=1, le=50, description="Number of similar chunks to return"
    )
    api_key: Optional[str] = Field(
        default=None, description="Optional API key for OpenAI embeddings (falls back to settings if not provided)"
    )


class RagToggleRequest(BaseModel):
    """Request to enable or disable messages for retrieval by their IDs."""

    message_ids: List[Union[str, int]] = Field(
        ..., description="List of message IDs to enable/disable"
    )


class RagDeleteRequest(BaseModel):
    """Request to delete messages from RAG storage by their IDs."""

    message_ids: List[Union[str, int]] = Field(
        ..., description="List of message IDs to delete"
    )
    api_key: Optional[str] = Field(
        default=None, description="Optional API key for OpenAI embeddings"
    )


