from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional
from app.enums import Vendor, ModelName

class Settings(BaseSettings):
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG: bool = True

    # LLM Configuration
    DEFAULT_MODEL_PROVIDER: Vendor = Vendor.GEMINI
    
    # OpenAI Configuration
    OPENAI_API_KEY: Optional[str] = None  
    OPENAI_TTS_MODEL: Optional[str] = "gpt-4o-mini-tts"
    OPENAI_TTS_VOICE: Optional[str] = "fable"
    OPENAI_TTS_AUDIO_FORMAT: str = "mp3"
    OPENAI_TTS_ENDPOINT: str = "https://api.openai.com/v1/audio/speech"
    OPENAI_TTS_TIMEOUT: int = 60
    
    # Gemini Configuration
    GEMINI_API_KEY: Optional[str] = None
    # GEMINI_MODEL_NAME: ModelName 
    # ANTHROPIC_API_KEY: Optional[str] = None
    # COHERE_API_KEY: Optional[str] = None
    
    # DeepSeek Configuration
    DEEPSEEK_API_KEY: Optional[str] = None
    DEEPSEEK_BASE_URL: Optional[str] = None  # Custom base URL for self-hosted deployments

    
    # Firecrawl API for search and scraping
    FIRECRAWL_API_KEY: Optional[str] = "fc-3ae275229bf04f56b193e5b36fa83fb5"

    # MCP (HR) server configuration
    MCP_BASE_URL: Optional[str] = "https://hr.mdlabs-testing.net/api/sse"
    MCP_AUTH_HEADER: str = "Authorization"  # header to carry the token
    MCP_AUTH_SCHEME: str = "Bearer"  # e.g., Bearer <token>
    
    # LangSmith Configuration
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_API_KEY: Optional[str] = "APIKEY"  # Set this in environment or .env
    LANGCHAIN_PROJECT: str = "ai-chat-assistant-agent"  # Your project name

    # RAG / Vector store configuration
    RAG_EMBEDDING_MODEL: str = "text-embedding-3-small"
    RAG_COLLECTION_NAME: str = "project_messages"
    RAG_TOP_K: int = 8
    RAG_VECTOR_DIM: int = 1536  # text-embedding-3-small dimension

    # Postgres (pgvector) configuration for RAG - set via environment variables
    RAG_PG_HOST: Optional[str] = "localhost"  # e.g., database-3.xxx.us-west-1.rds.amazonaws.com
    RAG_PG_PORT: int = 5432
    RAG_PG_DB: str = "postgres"
    RAG_PG_USER: str = "postgres"
    RAG_PG_PASSWORD: Optional[str] = "172003"
    RAG_PG_USE_SSL: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = True
        env_prefix = ""  # No prefix for environment variables
        extra = "ignore"

@lru_cache()
def get_settings() -> Settings:
    return Settings()

settings = get_settings() 