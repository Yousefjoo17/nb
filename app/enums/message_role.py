from enum import Enum

class MessageRole(str, Enum):
    """Enum for chat message roles"""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant" 