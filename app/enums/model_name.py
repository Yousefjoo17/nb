from enum import Enum

class ModelName(str, Enum):
    """Enum for specific model names"""
    # OpenAI models
    GPT_3_5_TURBO = "gpt-3.5-turbo"
    GPT_4 = "gpt-4"
    
    # Gemini models
    GEMMA_3_27B_IT = "gemma-3-27b-it"
    GEMINI_1_5_FLASH = "gemini-1.5-flash"
    
    # Anthropic models (for future use)
    CLAUDE_3_OPUS = "claude-3-opus"
    CLAUDE_3_SONNET = "claude-3-sonnet" 