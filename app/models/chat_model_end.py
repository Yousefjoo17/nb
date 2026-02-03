from typing import Dict, Optional, List, Any
from pydantic import BaseModel

class UsageMetadata(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int

class ResponseMetadata(BaseModel):
    finish_reason: str
    model_name: str

class OutputData(BaseModel):
    content: str
    additional_kwargs: Dict = {}
    response_metadata: ResponseMetadata
    id: str
    usage_metadata: UsageMetadata

class ChatModelEndEvent(BaseModel):
    event: str
    data: Dict[str, Any]  
    run_id: str
    name: str
    tags: List = []
    metadata: Dict
    parent_ids: List = [] 