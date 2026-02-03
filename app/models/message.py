from pydantic import BaseModel
from app.enums import MessageRole

class Message(BaseModel):
    role: MessageRole
    content: str 