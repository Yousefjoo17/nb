"""
Jira Tools - Integration with Atlassian Jira via Rovo MCP Server
Simplified version that focuses on reliability over complexity.
"""
import logging
import asyncio
import shutil
from typing import Optional, List, Any
import json

logger = logging.getLogger(__name__)

ROVO_MCP_SERVER_URL = "https://mcp.atlassian.com/v1/mcp"

_cached_cloud_id: Optional[str] = None
_cached_atlassian_url: Optional[str] = None


def _inject_cloud_context_into_tool(
    tool: Any,
    cloud_id: Optional[str],
    atlassian_url: Optional[str],
) -> Any:
    """
    Wrap tools to auto-inject cloudId/url parameters.
    This prevents LLM from forgetting to pass these required params.
    """
    if not cloud_id and not atlassian_url:
        return tool

    args_schema = getattr(tool, "args_schema", None)
    model_fields = getattr(args_schema, "model_fields", {}) if args_schema else {}

    expects_cloud_id = "cloudId" in model_fields
    expects_url = "url" in model_fields

    if not expects_cloud_id and not expects_url:
        return tool

    async def _wrapped_ainvoke(input_args, *a, _tool=tool, **kw):
        """Inject cloudId/url automatically"""
        try:
            if isinstance(input_args, dict):
                updated = dict(input_args)
                if expects_cloud_id and "cloudId" not in updated and cloud_id:
                    updated["cloudId"] = cloud_id
                if expects_url and "url" not in updated and atlassian_url:
                    updated["url"] = atlassian_url
                input_args = updated
        except Exception:
            logger.debug("[JIRA] Failed to inject context", exc_info=True)

        if hasattr(_tool, "ainvoke"):
            return await _tool.ainvoke(input_args, *a, **kw)
        if hasattr(_tool, "invoke"):
            return _tool.invoke(input_args, *a, **kw)
        return _tool(input_args, *a, **kw)

    def _wrapped_invoke(input_args, *a, _tool=tool, **kw):
        """Sync wrapper"""
        try:
            if isinstance(input_args, dict):
                updated = dict(input_args)
                if expects_cloud_id and "cloudId" not in updated and cloud_id:
                    updated["cloudId"] = cloud_id
                if expects_url and "url" not in updated and atlassian_url:
                    updated["url"] = atlassian_url
                input_args = updated
        except Exception:
            logger.debug("[JIRA] Failed to inject context (sync)", exc_info=True)

        if hasattr(_tool, "invoke"):
            return _tool.invoke(input_args, *a, **kw)
        if hasattr(_tool, "ainvoke"):
            return asyncio.get_event_loop().run_until_complete(_tool.ainvoke(input_args, *a, **kw))
        return _tool(input_args, *a, **kw)

    if hasattr(tool, "ainvoke"):
        setattr(tool, "ainvoke", _wrapped_ainvoke)
    if hasattr(tool, "invoke"):
        setattr(tool, "invoke", _wrapped_invoke)

    logger.debug(f"[JIRA] Wrapped tool {getattr(tool, 'name', repr(tool))} with auto cloud injection")
    return tool


async def get_jira_tools_via_mcp_remote() -> List[Any]:
    """
    Get Jira tools via mcp-remote subprocess.
    Simplified error handling and logging.
    """
    logger.info(f"[JIRA] Connecting to {ROVO_MCP_SERVER_URL}")
    
    npx_path = shutil.which("npx")
    if not npx_path:
        logger.error("[JIRA] NPX not found - install Node.js v18+")
        return []
    
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        
        mcp_config = {
            "atlassian-rovo": {
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "mcp-remote", ROVO_MCP_SERVER_URL],
            }
        }
        
        logger.info("[JIRA] Starting mcp-remote subprocess...")
        client = MultiServerMCPClient(mcp_config)
        tools = await asyncio.wait_for(client.get_tools(), timeout=120.0)
        
        if not tools:
            logger.warning("[JIRA] No tools returned from MCP server")
            return []
        
        # Filter to Jira tools only
        jira_tools = [t for t in tools if _is_jira_tool(t)]
        logger.info(f"[JIRA] Loaded {len(jira_tools)} Jira tools out of {len(tools)} total")
        
        # Fetch cloud ID and URL
        cloud_id, atlassian_url = await _fetch_cloud_id_and_url(tools)
        
        global _cached_cloud_id, _cached_atlassian_url
        
        if cloud_id:
            _cached_cloud_id = cloud_id
            logger.info(f"[JIRA] Cloud ID: {cloud_id}")
        else:
            logger.warning("[JIRA] Cloud ID not available")
        
        if atlassian_url:
            _cached_atlassian_url = atlassian_url
            logger.info(f"[JIRA] URL: {atlassian_url}")
        else:
            logger.warning("[JIRA] URL not available")
        
        # Auto-inject cloud context into all tools
        if cloud_id or atlassian_url:
            tools = [
                _inject_cloud_context_into_tool(t, cloud_id=cloud_id, atlassian_url=atlassian_url)
                for t in tools
            ]
            logger.info("[JIRA] All tools wrapped with auto-inject")
        
        return tools
                    
    except asyncio.TimeoutError:
        logger.error("[JIRA] Timeout after 120s - check OAuth completion")
        return []
    except ImportError:
        logger.error("[JIRA] Install: pip install langchain-mcp-adapters")
        return []
    except Exception as e:
        logger.error(f"[JIRA] Connection failed: {e}", exc_info=True)
        return []


def _is_jira_tool(tool: Any) -> bool:
    """Check if tool is Jira-related"""
    jira_keywords = ['jira', 'issue', 'sprint', 'board', 'project', 'jql', 'epic', 'story']
    tool_name = getattr(tool, 'name', '').lower()
    return any(keyword in tool_name for keyword in jira_keywords)


async def _fetch_cloud_id_and_url(tools: List[Any]) -> tuple[Optional[str], Optional[str]]:
    """
    Fetch cloud ID and URL from getAccessibleAtlassianResources.
    Simplified parsing logic.
    """
    resources_tool = None
    for tool in tools:
        if hasattr(tool, 'name') and tool.name == 'getAccessibleAtlassianResources':
            resources_tool = tool
            break
    
    if not resources_tool:
        logger.warning("[JIRA] getAccessibleAtlassianResources not found")
        return None, None
    
    try:
        result = await asyncio.wait_for(resources_tool.ainvoke({}), timeout=30.0)

        # Parse JSON if string
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                logger.error(f"[JIRA] Failed to parse result: {result}")
                return None, None

        # Handle nested JSON format: [{"text": "[{\"id\":\"...\", \"url\":\"...\"}]"}]
        if isinstance(result, list) and len(result) > 0:
            first_resource = result[0]
            if isinstance(first_resource, dict):
                text_payload = first_resource.get("text")
                if isinstance(text_payload, str):
                    try:
                        inner = json.loads(text_payload)
                        if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                            cloud_id = inner[0].get("id")
                            url = inner[0].get("url")
                            if cloud_id and url:
                                return cloud_id, url
                    except json.JSONDecodeError:
                        pass
                
                # Fallback: direct format
                cloud_id = first_resource.get("id")
                url = first_resource.get("url")
                
                # Skip logical IDs like "lc_xxx"
                if cloud_id and cloud_id.startswith("lc_"):
                    cloud_id = None
                
                if cloud_id and url:
                    return cloud_id, url

        logger.warning(f"[JIRA] Could not extract cloud ID/URL from: {result}")
        return None, None
            
    except Exception as e:
        logger.error(f"[JIRA] Failed to fetch cloud ID/URL: {e}")
        return None, None


def get_cached_cloud_id() -> Optional[str]:
    """Get cached cloud ID"""
    return _cached_cloud_id


def get_cached_atlassian_url() -> Optional[str]:
    """Get cached Atlassian URL"""
    return _cached_atlassian_url


async def get_jira_tools() -> List[Any]:
    """
    Main entry point for getting Jira tools.
    Simplified version that just calls the MCP loader.
    """
    logger.info("[JIRA] get_jira_tools called")
    return await get_jira_tools_via_mcp_remote()


class JiraRovoMCPToolsManager:
    """Manager class for Jira MCP tools"""
    
    def __init__(self):
        self._tools = None
    
    @property
    def is_configured(self) -> bool:
        return True
    
    async def initialize(self):
        self._tools = await get_jira_tools()
        logger.info(f"[JIRA] Initialized with {len(self._tools) if self._tools else 0} tools")
    
    def get_tools(self) -> List[Any]:
        return list(self._tools) if self._tools else []


# Backward compatibility
JiraMCPToolsManager = JiraRovoMCPToolsManager