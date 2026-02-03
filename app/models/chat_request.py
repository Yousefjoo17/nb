from typing import List, Optional
from pydantic import BaseModel, Field
from app.models.message import Message
from app.enums import Vendor


class ChatRequest(BaseModel):
    messages: List[Message]
    model_provider: Optional[Vendor] = Field(default=None, description="The LLM provider to use")
    model_name: Optional[str] = Field(default=None, description="The specific model to use")
    api_key: Optional[str] = Field(default=None, description="API key for the LLM provider")
    temperature: float = Field(default=0.7, ge=0.0, le=1.0, description="Sampling temperature")
    max_tokens: int = Field(default=3000, gt=0, description="Maximum number of tokens to generate")
    context: Optional[str] = Field(default=None, description="RAG context to include in the prompt")
    project_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of project identifiers used for automatic RAG retrieval (searches across all specified projects)",
    )
    file_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of file IDs for file-based RAG retrieval",
    )