import logging
from typing import Optional
from .web_search_service import WebSearchService

logger = logging.getLogger(__name__)

class ToolService:
    """Service for managing web search functionality."""
    
    def __init__(self):
        self.web_search_service = WebSearchService()

    async def search_web(self, query: str) -> str:
        """Search the web for information using the web search service."""
        try:
            logger.info(f"Performing web search for query: {query}")
            result = await self.web_search_service.search(query)
            logger.info(f"Web search completed successfully")
            return result
        except Exception as e:
            logger.error(f"Web search failed for query '{query}': {str(e)}")
            return f"Web search failed: {str(e)}"