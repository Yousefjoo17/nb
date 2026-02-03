import logging
import requests
import re
from typing import Dict, Any, List, Tuple
from app.core.config import get_settings

logger = logging.getLogger(__name__)

class WebSearchService:
    def __init__(self):
        self.config = get_settings()
        self.firecrawl_api_key = self.config.FIRECRAWL_API_KEY
        self.firecrawl_url = "https://api.firecrawl.dev/v2/search"
    
    def _sanitize_query(self, query: str) -> Tuple[str, bool]:
        """
        Sanitize search query to remove any internal data from APIs/tools.
        Returns tuple of (sanitized_query, was_modified)
        
        Security: Prevents sending internal data like:
        - API keys, tokens, credentials
        - Employee IDs, internal IDs
        - JSON structures from API responses
        - Internal URLs or endpoints
        - Tool output data
        """
        original_query = query
        sanitized = query.strip()
        was_modified = False
        
        # Pattern 1: Detect JSON structures (likely API responses)
        json_pattern = r'\{[^{}]*"[^"]*":\s*"[^"]*"[^{}]*\}'
        if re.search(json_pattern, sanitized, re.DOTALL):
            logger.warning("SECURITY: Query contains JSON structure - removing it")
            # Remove JSON-like structures
            sanitized = re.sub(json_pattern, '', sanitized, flags=re.DOTALL)
            was_modified = True
        
        # Pattern 2: Detect API keys/tokens (Bearer tokens, API keys, etc.)
        token_patterns = [
            r'Bearer\s+[A-Za-z0-9\-_]{20,}',  # Bearer tokens
            r'api[_-]?key["\s:=]+[A-Za-z0-9\-_]{20,}',  # API keys
            r'token["\s:=]+[A-Za-z0-9\-_]{20,}',  # Generic tokens
            r'[A-Za-z0-9\-_]{32,}',  # Long alphanumeric strings (potential keys)
        ]
        for pattern in token_patterns:
            if re.search(pattern, sanitized, re.IGNORECASE):
                logger.warning("SECURITY: Query contains potential API key/token - removing it")
                sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
                was_modified = True
        
        # Pattern 3: Detect internal URLs/endpoints
        internal_url_patterns = [
            r'https?://(?:localhost|127\.0\.0\.1|192\.168\.|10\.|172\.(?:1[6-9]|2[0-9]|3[01])\.)',  # Internal IPs
            r'https?://[^/]+/(?:api|internal|admin|private)',  # Internal endpoints
            r'/api/v\d+/',  # API endpoints
        ]
        for pattern in internal_url_patterns:
            if re.search(pattern, sanitized, re.IGNORECASE):
                logger.warning("SECURITY: Query contains internal URL - removing it")
                sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
                was_modified = True
        
        # Pattern 4: Detect employee IDs or internal IDs (numeric IDs that might be internal)
        # Only flag if they appear with context suggesting they're internal data
        internal_id_patterns = [
            r'employee[_\s]?id["\s:=]+\d+',
            r'user[_\s]?id["\s:=]+\d+',
            r'id["\s:=]+\d{4,}',  # IDs with 4+ digits in structured format
        ]
        for pattern in internal_id_patterns:
            if re.search(pattern, sanitized, re.IGNORECASE):
                logger.warning("SECURITY: Query contains internal ID - removing it")
                sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
                was_modified = True
        
        # Pattern 5: Detect tool output markers (e.g., "tool result:", "API response:")
        tool_output_markers = [
            r'tool[_\s]?(?:result|output|response)["\s:]+',
            r'api[_\s]?(?:result|response|data)["\s:]+',
            r'response[_\s]?data["\s:]+',
        ]
        for pattern in tool_output_markers:
            if re.search(pattern, sanitized, re.IGNORECASE):
                logger.warning("SECURITY: Query contains tool output marker - removing it")
                sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
                was_modified = True
        
        # Clean up: remove extra whitespace and normalize
        sanitized = ' '.join(sanitized.split())
        
        # If query was heavily modified or became too short, log warning
        if was_modified:
            logger.warning(f"SECURITY: Query sanitized. Original length: {len(original_query)}, Sanitized length: {len(sanitized)}")
            if len(sanitized) < 3:
                logger.error("SECURITY: Query became too short after sanitization - rejecting")
                return "", True
        
        return sanitized, was_modified
        
    async def search(self, query: str) -> Dict[str, Any]:
        """
        Perform web search using Firecrawl API which handles both search and scraping.
        
        SECURITY: Automatically sanitizes query to prevent internal data leakage.
        """
        if not self.firecrawl_api_key:
            logger.error("FIRECRAWL_API_KEY not configured")
            return {"error": "Firecrawl API key not configured"}
        
        # Sanitize query to remove any internal data
        sanitized_query, was_modified = self._sanitize_query(query)
        
        if was_modified:
            logger.warning(f"SECURITY: Query was sanitized. Original: '{query[:100]}...', Sanitized: '{sanitized_query[:100]}...'")
            if not sanitized_query or len(sanitized_query.strip()) < 3:
                logger.error("SECURITY: Query rejected - contains internal data that cannot be safely removed")
                return {"error": "Search query contains internal data and cannot be processed for security reasons. Please use a general search query without internal information."}
        
        # Use sanitized query
        safe_query = sanitized_query if was_modified else query
            
        try:
            payload = {
                "query": safe_query,
                "sources": ["web"],
                "categories": [],
                "limit": 3,  # Reduce from 5 to 3 for faster response
                "scrapeOptions": {
                    "onlyMainContent": True,
                    "maxAge": 86400000,  # 1 day (reduced from 2 days for fresher cache hits)
                    "formats": ["markdown", "summary"],  # Removed PDF parser for speed
                    "storeInCache": True,
                    "timeout": 10000,  # 10 second timeout per page
                    "waitFor": 1000  # Wait 1 second instead of default longer wait
                }
            }
            
            headers = {
                "Authorization": f"Bearer {self.firecrawl_api_key}",
                "Content-Type": "application/json"
            }
            
            logger.info(f"Searching with Firecrawl for query: {safe_query}")
            # Add timeout to prevent hanging - 15 seconds max
            response = requests.post(self.firecrawl_url, json=payload, headers=headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            if not data.get("success"):
                logger.error(f"Firecrawl API error: {data.get('warning', 'Unknown error')}")
                return {"error": "Firecrawl API returned error"}
                
            web_results = data.get("data", {}).get("web", [])
            
            if not web_results:
                logger.warning("No web results found")
                return {"results": [], "total": 0}
            
            # Format results for our system (use original query for display, but safe_query was used for search)
            formatted_results = self._format_firecrawl_results(web_results, safe_query)
            
            logger.info(f"Firecrawl search completed. Found {len(formatted_results)} results")
            return formatted_results
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Firecrawl API request failed: {e}")
            return {"error": f"Search request failed: {str(e)}"}
        except Exception as e:
            logger.error(f"Unexpected error in Firecrawl search: {e}")
            return {"error": f"Search failed: {str(e)}"}
    
    def _format_firecrawl_results(self, web_results: List[Dict], query: str) -> Dict[str, Any]:
        """
        Format Firecrawl results for our system
        - First 2 results: use markdown content
        - Next 1 result: use summary only (reduced from 3 to 1 for speed)
        """
        formatted_results = {
            "query": query,
            "total": len(web_results),
            "results": [],
            "detailed_content": [],
            "summary_content": []
        }
        
        for i, result in enumerate(web_results):
            # Basic result info
            basic_result = {
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "description": result.get("description", ""),
                "snippet": result.get("summary", "")[:200] + "..." if result.get("summary") else ""
            }
            formatted_results["results"].append(basic_result)
            
            # Detailed content for first 2 results (markdown)
            if i < 2 and result.get("markdown"):
                detailed_content = {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content_type": "markdown",
                    "content": result.get("markdown", ""),
                    "metadata": result.get("metadata", {})
                }
                formatted_results["detailed_content"].append(detailed_content)
                logger.info(f"Added detailed markdown content from: {result.get('url', 'Unknown URL')}")
            
            # Summary content for next 1 result
            elif i >= 2 and i < 3 and result.get("summary"):
                summary_content = {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content_type": "summary",
                    "content": result.get("summary", ""),
                    "metadata": result.get("metadata", {})
                }
                formatted_results["summary_content"].append(summary_content)
                logger.info(f"Added summary content from: {result.get('url', 'Unknown URL')}")
        
        return formatted_results
    
    def format_response_for_ai(self, search_results: Dict[str, Any]) -> str:
        """
        Format search results for AI consumption with proper citations
        """
        if "error" in search_results:
            return f"Search error: {search_results['error']}"
        
        if not search_results.get("results"):
            return "No search results found."
        
        query = search_results.get("query", "Unknown query")
        total_results = search_results.get("total", 0)
        
        formatted_text = f"""Web Search Results for: {query}
Search performed at: {self._get_current_timestamp()}
Total results found: {total_results}

🔍 SEARCH RESULTS:
"""
        
        # Add basic search results
        for i, result in enumerate(search_results.get("results", []), 1):
            formatted_text += f"{i}. {result.get('title', 'No title')}\n"
            formatted_text += f"   URL: {result.get('url', 'No URL')}\n"
            formatted_text += f"   {result.get('snippet', 'No description')}\n\n"
        
        # Add detailed markdown content (first 2 results)
        detailed_content = search_results.get("detailed_content", [])
        if detailed_content:
            formatted_text += "\n📋 DETAILED CONTENT (Markdown):\n\n"
            for i, content in enumerate(detailed_content, 1):
                formatted_text += f"**Source {i}: {content.get('title', 'No title')}**\n"
                formatted_text += f"URL: {content.get('url', 'No URL')}\n\n"
                formatted_text += f"Content:\n{content.get('content', 'No content')}\n\n"
                formatted_text += "---\n\n"
        
        # Add summary content (next 1 result)
        summary_content = search_results.get("summary_content", [])
        if summary_content:
            formatted_text += "\n📝 SUMMARY CONTENT:\n\n"
            for i, content in enumerate(summary_content, len(detailed_content) + 1):
                formatted_text += f"**Source {i}: {content.get('title', 'No title')}**\n"
                formatted_text += f"URL: {content.get('url', 'No URL')}\n\n"
                formatted_text += f"Summary:\n{content.get('content', 'No summary')}\n\n"
                formatted_text += "---\n\n"
        
        # Add numbered sources list for citations
        all_sources = []
        for i, content in enumerate(detailed_content, 1):
            all_sources.append(f"[{i}] {content.get('title', 'No title')} - {content.get('url', 'No URL')}")
        
        for i, content in enumerate(summary_content, len(detailed_content) + 1):
            all_sources.append(f"[{i}] {content.get('title', 'No title')} - {content.get('url', 'No URL')}")
        
        if all_sources:
            formatted_text += "\n📚 SOURCES FOR CITATIONS:\n"
            for source in all_sources:
                formatted_text += f"{source}\n"
        
        # Log the formatted content being sent to LLM
        logger.info("=" * 80)
        logger.info("FINAL FORMATTED TEXT SENT TO LLM:")
        logger.info("=" * 80)
        logger.info(formatted_text)
        logger.info("=" * 80)
        
        return formatted_text
    
    def _get_current_timestamp(self) -> str:
        """Get current timestamp in ISO format"""
        from datetime import datetime
        return datetime.now().isoformat()