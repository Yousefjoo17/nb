from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, Any, List
from app.enums import Vendor
from app.models.message import Message


class AgentRequest(BaseModel):
    query: Optional[str] = Field(default=None, description="User instruction for the agent (used when messages not provided)")
    messages: Optional[List[Message]] = Field(default=None, description="Full chat history in normal chat format")
    user_token: Optional[str] = Field(default=None, description="User auth token for MCP server")
    agent_id: Optional[int] = Field(default=None, description="Agent ID to determine which agent to use (8=HR, 9=Tech Consultant)")
    model_provider: Optional[Vendor] = Field(default=None)
    model_name: Optional[str] = Field(default=None)
    api_key: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    max_tokens: int = Field(default=3000, gt=0)
    context: Optional[str] = Field(default=None)
    bitbucket_email: Optional[str] = Field(default=None, description="Bitbucket email for Tech Consultant agent")
    bitbucket_api_token: Optional[str] = Field(default=None, description="Bitbucket API token for Tech Consultant agent")
    extra: Optional[Dict[str, Any]] = Field(default=None, description="Additional parameters for agent run")


