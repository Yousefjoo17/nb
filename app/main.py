from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.core.container import Container
from app.api.v1.chat_route import chat_router
from app.api.v1.agent_route import agent_router
from app.api.v1.tts_route import tts_router
from app.api.v1.rag_route import rag_router
from app.core.config import settings
from app.core.logging import setup_logging
import os
import logging

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Setup LangSmith tracing BEFORE any LangChain imports
if settings.LANGCHAIN_TRACING_V2:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
if settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
if settings.LANGCHAIN_PROJECT:
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT

app = FastAPI(
    title="AI Chat Assistant API",
    description="A FastAPI backend for AI chat assistance using various LLM providers",
    version="1.0.0",
    debug=settings.DEBUG,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Wire the container
container = Container()
container.wire(
    modules=[
        "app.api.v1.chat_route",
        "app.api.v1.agent_route",
        "app.api.v1.tts_route",
        "app.api.v1.rag_route",
    ]
)

# Add exception handler for validation errors to log details
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Log validation errors with full details for debugging."""
    body = await request.body()
    logger.error(
        f"Validation error on {request.method} {request.url.path}: {exc.errors()}"
    )
    logger.error(f"Request body: {body.decode('utf-8') if body else 'empty'}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "body": body.decode('utf-8') if body else 'empty'},
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/debug/tools")
async def debug_tools():
    """Debug endpoint to check if MCP tools are detected."""
    llm_service = container.llm_service()
    
    # Force adapter initialization by getting a model
    from app.enums import Vendor
    try:
        # Try to get MCP tools - this will trigger adapter initialization
        from app.core.config import settings
        test_api_key = "test-key"
        adapter = llm_service._ensure_adapter_initialized(
            Vendor.OPENAI, 
            "gpt-4o-mini", 
            test_api_key
        )
        
        common_tools = getattr(adapter, "common_tools", [])
        mcp_tools = getattr(adapter, "mcp_tools", [])
        
        # Try to discover MCP tools from Spring AI server
        from app.services.tool_service import ToolService
        tool_service = ToolService()
        discovered_tools = []
        try:
            discovered_tools = await tool_service.get_mcp_tools_via_langchain()
        except Exception as e:
            discovered_tools = {"error": str(e)}
        
        registry_info = {
            "mcp_base_url": settings.MCP_BASE_URL,
            "discovered_tools": discovered_tools if discovered_tools else "No tools found or discovery failed"
        }

        
        return {
            "status": "success",
            "mcp_base_url": settings.MCP_BASE_URL,
            "common_tools": [tool.name for tool in common_tools],
            "mcp_tools": [tool.name if hasattr(tool, 'name') else str(tool) for tool in mcp_tools],
            "mcp_tools_count": len(mcp_tools),
            "registry_info": registry_info,
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "mcp_base_url": getattr(settings, 'MCP_BASE_URL', None)
        }

# Include routers
app.include_router(chat_router, prefix="/api")
app.include_router(agent_router, prefix="/api")
app.include_router(tts_router, prefix="/api")
app.include_router(rag_router, prefix="/api")

