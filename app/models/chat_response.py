from pydantic import BaseModel
from typing import Optional, Dict, Any
from app.enums import Vendor

class ChatResponse(BaseModel):
    response: str
    model_used: Vendor
    generation_info: Dict[str, Any]
    response_metadata: Dict[str, Any]
    usage_metadata: Dict[str, Any]
    run_id: str 
    title: Optional[str] = None