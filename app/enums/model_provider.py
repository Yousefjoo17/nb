from enum import Enum

class Vendor(str, Enum):
    """Enum for supported LLM model providers"""
    OPENAI = "openai"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    DEEPSEEK = "deepseek"