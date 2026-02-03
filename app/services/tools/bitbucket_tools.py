"""
Bitbucket Tools - Direct API calls to Bitbucket Cloud for PR analysis
"""
import aiohttp
import base64
import json
import logging
import re
import asyncio
from datetime import datetime
from statistics import mean, median
from typing import Optional, List, Dict, Any, Tuple
from langchain_core.tools import tool
from app.core.config import settings

logger = logging.getLogger(__name__)

# Bitbucket Cloud API Base URL
BITBUCKET_API_BASE_URL = "https://api.bitbucket.org/2.0"

# Default workspace for Tech Consultant Agent
DEFAULT_WORKSPACE = "mobidevlabscom"


def _normalize_workspace_repo(workspace: str, repo_slug: str) -> Tuple[str, str]:
    """Normalize workspace/repo inputs.

    Supports callers passing repo_slug as 'workspace/repo' and trims whitespace.
    """
    ws = (workspace or "").strip() or DEFAULT_WORKSPACE
    slug = (repo_slug or "").strip()
    if "/" in slug:
        parts = slug.split("/", 1)
        if parts[0].strip():
            ws = parts[0].strip()
        slug = parts[1].strip()
    return ws, slug


def _get_auth_headers(email: Optional[str] = None, api_token: Optional[str] = None) -> Dict[str, str]:
    """Get HTTP headers with Basic authentication for Bitbucket."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }
    
    # Use provided credentials or fall back to settings
    bitbucket_email = email or settings.BITBUCKET_EMAIL
    bitbucket_api_token = api_token or settings.BITBUCKET_API_TOKEN
    
    if bitbucket_email and bitbucket_api_token:
        credentials = base64.b64encode(f"{bitbucket_email}:{bitbucket_api_token}".encode()).decode()
        headers["Authorization"] = f"Basic {credentials}"
    
    return headers


async def _make_bitbucket_request(
    method: str,
    endpoint: str,
    params: Optional[Dict] = None,
    json_data: Optional[Dict] = None,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
    session: Optional[aiohttp.ClientSession] = None,
) -> Dict[str, Any]:
    """Make HTTP request to Bitbucket API.

    Notes:
    - Supports both relative endpoints (e.g. 'repositories/ws/repo/pullrequests')
      and fully-qualified URLs (used by Bitbucket pagination via the 'next' field).
    - If `session` is provided, it will be reused (recommended for analytics tools
      that do many calls).
    """
    if endpoint.startswith("http://") or endpoint.startswith("https://"):
        url = endpoint
    else:
        url = f"{BITBUCKET_API_BASE_URL}/{endpoint.lstrip('/')}"
    headers = _get_auth_headers(email=email, api_token=api_token)

    if not headers.get("Authorization"):
        return {"error": "Bitbucket credentials not configured. Please provide Bitbucket email and API token."}

    logger.info(f"Making {method} request to Bitbucket: {url}")

    async def _do_request(sess: aiohttp.ClientSession) -> Dict[str, Any]:
        try:
            async with sess.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                json=json_data,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                # Try JSON first (Bitbucket is usually JSON), fallback to text
                content_type = (response.headers.get("Content-Type") or "").lower()
                if response.status in (200, 201):
                    if "application/json" in content_type:
                        return await response.json()
                    # Some endpoints might return plain text
                    text = await response.text()
                    try:
                        return json.loads(text)
                    except Exception:
                        return {"raw": text}
                elif response.status == 204:
                    return {"status": "success", "message": "No content"}
                else:
                    error_text = await response.text()
                    logger.error(f"Bitbucket API error {response.status}: {error_text}")
                    return {
                        "error": f"HTTP {response.status}",
                        "message": error_text,
                        "status_code": response.status,
                        "url": url,
                        "params": params,
                    }
        except Exception as e:
            logger.error(f"Bitbucket API request failed: {e}")
            return {"error": str(e), "url": url, "params": params}

    if session is not None:
        return await _do_request(session)

    async with aiohttp.ClientSession() as s:
        return await _do_request(s)


# ============================================================================
# Helper Utilities (pagination, parsing, lightweight categorization)
# ============================================================================

ALL_STATES_QUERY = '(state="OPEN" OR state="MERGED" OR state="DECLINED" OR state="SUPERSEDED")'


def _parse_iso(dt_str: Optional[str]) -> Optional[datetime]:
    """Parse Bitbucket ISO timestamps safely."""
    if not dt_str:
        return None
    s = dt_str.strip()
    # Bitbucket may return 'Z'
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _user_to_username(user_obj: Dict[str, Any]) -> Optional[str]:
    """Best-effort extraction of a stable user identifier."""
    if not user_obj:
        return None
    # Bitbucket user fields vary by endpoint; try common ones
    return (
        user_obj.get("username")
        or user_obj.get("nickname")
        or user_obj.get("account_id")
        or user_obj.get("uuid")
        or None
    )


def _user_display_name(user_obj: Dict[str, Any]) -> Optional[str]:
    if not user_obj:
        return None
    return user_obj.get("display_name") or user_obj.get("nickname") or user_obj.get("username")


async def _paginate_values(
    endpoint: str,
    params: Optional[Dict],
    email: Optional[str],
    api_token: Optional[str],
    session: aiohttp.ClientSession,
    max_pages: int = 10,
    max_items: int = 500,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch all pages for endpoints that return {values: [...], next: ...}."""
    all_values: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    current_endpoint = endpoint
    current_params = dict(params or {})
    page_count = 0

    while current_endpoint and page_count < max_pages and len(all_values) < max_items:
        page_count += 1
        result = await _make_bitbucket_request(
            "GET",
            current_endpoint,
            params=current_params,
            email=email,
            api_token=api_token,
            session=session,
        )
        if result.get("error"):
            return all_values, {"error": result}

        values = result.get("values") or []
        all_values.extend(values)
        meta = {
            "page": result.get("page"),
            "pagelen": result.get("pagelen"),
            "size": result.get("size"),
            "next": result.get("next"),
            "fetched_pages": page_count,
            "fetched_items": len(all_values),
        }

        # Next page is a fully-qualified URL. When we follow it, we MUST NOT send the old page params.
        next_url = result.get("next")
        if next_url:
            current_endpoint = next_url
            current_params = {}
        else:
            current_endpoint = ""

    return all_values[:max_items], meta


# Lightweight, heuristic categorization for review feedback
_FEEDBACK_KEYWORDS = {
    "tests": ["test", "tests", "coverage", "unit test", "integration", "e2e", "assert"],
    "naming_readability": ["name", "naming", "readability", "clear", "confusing", "rename"],
    "architecture_design": ["architecture", "design", "responsibility", "solid", "coupling", "layer", "service", "controller"],
    "performance": ["performance", "optimize", "slow", "latency", "memory", "leak", "cpu"],
    "error_handling": ["error", "exception", "null", "nullable", "try", "catch", "edge case", "validation"],
    "security": ["security", "token", "auth", "authorization", "permission", "encrypt", "vulnerability"],
    "style_formatting": ["lint", "format", "spacing", "indent", "style", "typo", "spell"],
    "documentation": ["doc", "docs", "comment", "readme", "document"],
    "refactor_duplication": ["refactor", "duplicate", "duplication", "reuse", "cleanup", "extract"],
    "requirements_logic": ["requirement", "logic", "bug", "incorrect", "should", "expected", "edge"],
}


def _categorize_text(text: str) -> List[str]:
    t = (text or "").lower()
    if not t:
        return []
    cats: List[str] = []
    for cat, keywords in _FEEDBACK_KEYWORDS.items():
        if any(k in t for k in keywords):
            cats.append(cat)
    return cats


def _trim_text(text: str, limit: int = 200) -> str:
    t = (text or "").strip().replace("\n", " ").replace("\r", " ")
    if len(t) <= limit:
        return t
    return t[:limit].rstrip() + "…"

# ============================================================================
# Internal Implementation Functions
# ============================================================================

async def _list_repositories_impl(
    workspace: str,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for listing repositories in a workspace."""
    logger.info(f"========== LIST REPOSITORIES ==========")
    logger.info(f"Workspace: {workspace}")
    logger.info(f"Page: {page}, PageLen: {pagelen}")
    
    params = {"page": page, "pagelen": pagelen}
    result = await _make_bitbucket_request("GET", f"repositories/{workspace}", params=params, email=email, api_token=api_token)
    
    # Enhanced logging
    if isinstance(result, dict):
        if "values" in result:
            repo_count = len(result.get('values', []))
            logger.info(f"✅ Found {repo_count} repositories")
            # Log all repository slugs for easy reference
            for repo in result.get('values', []):
                logger.info(f"  - Repo: {repo.get('slug', 'N/A')} | Name: {repo.get('name', 'N/A')}")
        elif "error" in result:
            logger.error(f"❌ ERROR listing repositories: {result.get('error')}")
    
    logger.info(f"========== END LIST REPOSITORIES ==========")
    return json.dumps(result, ensure_ascii=False)


async def _get_pull_requests_impl(
    workspace: str,
    repo_slug: str,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting pull requests."""
    logger.info(f"========== GET PULL REQUESTS ==========")
    logger.info(f"Workspace: {workspace}")
    logger.info(f"Repository: {repo_slug}")
    logger.info(f"State: {state}")
    logger.info(f"Page: {page}, PageLen: {pagelen}")
    logger.info(f"Email provided: {bool(email)}")
    logger.info(f"API token provided: {bool(api_token)}")
    
    params = {
        "page": page,
        "pagelen": pagelen,
        "sort": "-created_on",  # newest first
    }

    # Bitbucket default behavior can be surprising (some workspaces return only OPEN by default).
    # To make analytics reliable, we explicitly include ALL states when `state` is not provided.
    normalized_state = (state or "").strip().upper()
    if normalized_state in {"", "ALL", "ANY", "*"}:
        params["q"] = ALL_STATES_QUERY
    else:
        # Allow multi-state filters like "OPEN,MERGED"
        if "," in normalized_state:
            states = [s.strip() for s in normalized_state.split(",") if s.strip()]
            ors = " OR ".join([f'state="{s}"' for s in states])
            params["q"] = f"({ors})"
        else:
            params["state"] = normalized_state
    
    logger.info(f"Request params: {params}")
    endpoint = f"repositories/{workspace}/{repo_slug}/pullrequests"
    logger.info(f"Full endpoint: {BITBUCKET_API_BASE_URL}/{endpoint}")
    
    result = await _make_bitbucket_request(
        "GET", 
        endpoint,
        params=params,
        email=email,
        api_token=api_token
    )
    
    # Detailed logging for debugging
    logger.info(f"Result type: {type(result)}")
    if isinstance(result, dict):
        if "values" in result:
            pr_count = len(result.get('values', []))
            logger.info(f"✅ SUCCESS: Found {pr_count} PRs")
            logger.info(f"Total size: {result.get('size', 0)}")
            logger.info(f"Page: {result.get('page', 'N/A')}")
            logger.info(f"Next page: {result.get('next', 'None')}")
            
            # Log first PR if available
            if pr_count > 0:
                first_pr = result['values'][0]
                logger.info(f"First PR sample: #{first_pr.get('id')} - {first_pr.get('title', 'N/A')[:50]}")
        elif "error" in result:
            logger.error(f"❌ ERROR: {result.get('error')}")
            logger.error(f"Message: {result.get('message', 'No message')}")
            logger.error(f"Status code: {result.get('status_code', 'N/A')}")
        else:
            logger.warning(f"⚠️ UNEXPECTED RESPONSE FORMAT: {list(result.keys())}")
            logger.warning(f"Response preview: {str(result)[:200]}")
    else:
        logger.error(f"❌ UNEXPECTED RESULT TYPE: {type(result)}")
    
    logger.info(f"========== END GET PULL REQUESTS ==========")
    return json.dumps(result, ensure_ascii=False)


async def _get_pull_request_by_id_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting a single pull request."""
    logger.info(f"Getting PR #{pull_request_id} from {workspace}/{repo_slug}")
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}",
        email=email,
        api_token=api_token,
    )
    return json.dumps(result, ensure_ascii=False)


async def _get_pr_comments_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    page: int = 1,
    pagelen: int = 50,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting PR comments."""
    logger.info(f"Getting comments for PR #{pull_request_id} from {workspace}/{repo_slug}")
    
    params = {"page": page, "pagelen": pagelen}
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}/comments",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _get_pr_activity_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting PR activity timeline."""
    logger.info(f"Getting activity for PR #{pull_request_id} from {workspace}/{repo_slug}")
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}/activity",
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _get_user_prs_impl(
    user: str,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting PRs authored by a user."""
    logger.info(f"Getting PRs authored by user: {user}")
    
    params = {"page": page, "pagelen": pagelen}
    if state:
        params["state"] = state.upper()
    
    result = await _make_bitbucket_request(
        "GET",
        f"pullrequests/{user}",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _search_prs_by_author_impl(
    workspace: str,
    repo_slug: str,
    author_name: str,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for searching PRs by author name."""
    logger.info(f"Searching PRs by author '{author_name}' in {workspace}/{repo_slug}")
    
    # Bitbucket uses query parameter for filtering
    # q=author.display_name~"Name"
    query = f'author.display_name~"{author_name}"'
    if state:
        query += f' AND state="{state.upper()}"'
    
    params = {"page": page, "pagelen": pagelen, "q": query}
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _search_prs_advanced_impl(
    workspace: str,
    repo_slug: str,
    author_username: Optional[str] = None,
    destination_branch: Optional[str] = None,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for advanced PR search with exact username and branch filters."""
    logger.info(f"Advanced PR search in {workspace}/{repo_slug} - author: {author_username}, branch: {destination_branch}")
    
    # Build Bitbucket query
    query_parts = []
    
    if author_username:
        # Exact username match
        query_parts.append(f'author.username="{author_username}"')
    
    if destination_branch:
        # Exact destination branch match
        query_parts.append(f'destination.branch.name="{destination_branch}"')
    
    if state:
        query_parts.append(f'state="{state.upper()}"')
    
    query = " AND ".join(query_parts) if query_parts else None
    
    params = {"page": page, "pagelen": pagelen}
    if query:
        params["q"] = query
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _get_pr_reviewers_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting PR reviewers and their status."""
    logger.info(f"Getting reviewers for PR #{pull_request_id} from {workspace}/{repo_slug}")
    
    # Get the PR details which include participants/reviewers
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}",
        email=email,
        api_token=api_token
    )
    
    if "error" in result:
        return json.dumps(result, ensure_ascii=False)
    
    # Extract reviewer information
    reviewers_info = {
        "pull_request_id": pull_request_id,
        "reviewers": result.get("reviewers", []),
        "participants": result.get("participants", []),
        "author": result.get("author", {})
    }
    
    return json.dumps(reviewers_info, ensure_ascii=False)


async def _get_workspace_members_impl(
    workspace: str,
    page: int = 1,
    pagelen: int = 50,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for getting workspace members."""
    logger.info(f"Getting members of workspace: {workspace}")
    
    params = {"page": page, "pagelen": pagelen}
    result = await _make_bitbucket_request(
        "GET",
        f"workspaces/{workspace}/members",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _search_prs_by_reviewer_impl(
    workspace: str,
    repo_slug: str,
    reviewer_username: str,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 25,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for searching PRs by reviewer username."""
    logger.info(f"Searching PRs by reviewer '{reviewer_username}' in {workspace}/{repo_slug}")
    
    # Build Bitbucket query to search by reviewer
    # reviewers.username="username"
    query = f'reviewers.username="{reviewer_username}"'
    if state:
        query += f' AND state="{state.upper()}"'
    
    params = {"page": page, "pagelen": pagelen, "q": query}
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests",
        params=params,
        email=email,
        api_token=api_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _list_pr_authors_impl(
    workspace: str,
    repo_slug: str,
    destination_branch: Optional[str] = None,
    pagelen: int = 50,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for listing unique PR authors in a repository."""
    logger.info(f"Listing PR authors in {workspace}/{repo_slug} - branch: {destination_branch}")
    
    query_parts = []
    if destination_branch:
        query_parts.append(f'destination.branch.name="{destination_branch}"')
    
    params = {"pagelen": pagelen}
    if query_parts:
        params["q"] = " AND ".join(query_parts)
    
    result = await _make_bitbucket_request(
        "GET",
        f"repositories/{workspace}/{repo_slug}/pullrequests",
        params=params,
        email=email,
        api_token=api_token,
    )
    
    if result.get("error"):
        return json.dumps(result, ensure_ascii=False)
    
    # Extract unique authors with their username and display name
    authors_map = {}
    for pr in result.get("values", []):
        author = pr.get("author", {})
        username = author.get("username") or author.get("nickname")
        display_name = author.get("display_name")
        
        if username and username not in authors_map:
            authors_map[username] = {
                "username": username,
                "display_name": display_name,
                "sample_pr_title": pr.get("title"),
                "sample_pr_id": pr.get("id")
            }
    
    response = {
        "repository": f"{workspace}/{repo_slug}",
        "branch_filter": destination_branch,
        "unique_authors": list(authors_map.values()),
        "total_authors_found": len(authors_map),
        "sample_size": len(result.get("values", []))
    }
    
    return json.dumps(response, ensure_ascii=False)


async def _search_prs_flexible_impl(
    workspace: str,
    repo_slug: str,
    author_display_name: Optional[str] = None,
    author_username: Optional[str] = None,
    destination_branch: Optional[str] = None,
    state: Optional[str] = None,
    page: int = 1,
    pagelen: int = 50,
    email: Optional[str] = None,
    api_token: Optional[str] = None
) -> str:
    """Internal implementation for flexible PR search with multiple author matching strategies."""
    logger.info(f"Flexible PR search in {workspace}/{repo_slug} - display_name: {author_display_name}, username: {author_username}, branch: {destination_branch}")
    
    # Empty result structure
    empty_result = {"values": [], "size": 0, "page": page, "pagelen": pagelen}
    
    # Strategy 1: Try exact username match first if provided
    if author_username:
        query_parts = [f'author.username="{author_username}"']
        
        if destination_branch:
            query_parts.append(f'destination.branch.name="{destination_branch}"')
        
        if state:
            query_parts.append(f'state="{state.upper()}"')
        
        query = " AND ".join(query_parts)
        params = {
            "page": page, 
            "pagelen": pagelen, 
            "q": query,
            "sort": "-created_on"  # Sort by creation date descending (newest first)
        }
        
        logger.info(f"Bitbucket query (username): {query}")
        
        result = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params=params,
            email=email,
            api_token=api_token
        )
        
        # Return result even if empty - don't fallback if username was explicitly provided
        if not result.get("error"):
            logger.info(f"Found {len(result.get('values', []))} PRs for username {author_username}")
            return json.dumps(result, ensure_ascii=False)
    
    # Strategy 2: If username search failed or no username, try display name
    if author_display_name:
        query_parts = [f'author.display_name~"{author_display_name}"']
        
        if destination_branch:
            query_parts.append(f'destination.branch.name="{destination_branch}"')
        
        if state:
            query_parts.append(f'state="{state.upper()}"')
        
        query = " AND ".join(query_parts)
        params = {
            "page": page, 
            "pagelen": pagelen, 
            "q": query,
            "sort": "-created_on"  # Sort by creation date descending (newest first)
        }
        
        logger.info(f"Bitbucket query (display_name): {query}")
        
        result = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params=params,
            email=email,
            api_token=api_token
        )
        
        # Return result even if empty - don't fallback if display name was provided
        if not result.get("error"):
            logger.info(f"Found {len(result.get('values', []))} PRs for display_name {author_display_name}")
            return json.dumps(result, ensure_ascii=False)
    
    # Strategy 3: ONLY if NO author info was provided, search by branch/state only
    if not author_username and not author_display_name:
        if destination_branch or state:
            query_parts = []
            
            if destination_branch:
                query_parts.append(f'destination.branch.name="{destination_branch}"')
            
            if state:
                query_parts.append(f'state="{state.upper()}"')
            
            if query_parts:
                query = " AND ".join(query_parts)
                params = {
                    "page": page, 
                    "pagelen": pagelen, 
                    "q": query,
                    "sort": "-created_on"  # Sort by creation date descending (newest first)
                }
                
                logger.info(f"Bitbucket query (branch/state only - no author specified): {query}")
                
                result = await _make_bitbucket_request(
                    "GET",
                    f"repositories/{workspace}/{repo_slug}/pullrequests",
                    params=params,
                    email=email,
                    api_token=api_token
                )
                
                if not result.get("error"):
                    logger.info(f"Found {len(result.get('values', []))} PRs for branch/state query")
                    return json.dumps(result, ensure_ascii=False)
        else:
            # No filters at all - get all PRs
            params = {
                "page": page, 
                "pagelen": pagelen,
                "sort": "-created_on"  # Sort by creation date descending (newest first)
            }
            if not state:
                params["q"] = ALL_STATES_QUERY
            
            logger.info(f"Getting all PRs (no filters) - page: {page}, pagelen: {pagelen}")
            
            result = await _make_bitbucket_request(
                "GET",
                f"repositories/{workspace}/{repo_slug}/pullrequests",
                params=params,
                email=email,
                api_token=api_token
            )
            
            if not result.get("error"):
                logger.info(f"Found {len(result.get('values', []))} PRs (no filters)")
                return json.dumps(result, ensure_ascii=False)
    
    # If author was specified but not found, return empty result
    logger.info(f"No PRs found matching criteria")
    return json.dumps(empty_result, ensure_ascii=False)

# ============================================================================
# Analytics Implementations (author/reviewer performance)
# ============================================================================

async def _get_pr_state_counts_impl(
    workspace: str,
    repo_slug: str,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Return quick counts of PRs per state for debugging & dashboards."""
    states = ["OPEN", "MERGED", "DECLINED", "SUPERSEDED"]
    counts: Dict[str, int] = {}
    async with aiohttp.ClientSession() as session:
        for st in states:
            result = await _make_bitbucket_request(
                "GET",
                f"repositories/{workspace}/{repo_slug}/pullrequests",
                params={"pagelen": 1, "state": st},
                email=email,
                api_token=api_token,
                session=session,
            )
            if result.get("error"):
                return json.dumps({"error": result, "workspace": workspace, "repo_slug": repo_slug}, ensure_ascii=False)
            counts[st] = int(result.get("size") or 0)

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "counts_by_state": counts,
            "total": sum(counts.values()),
        },
        ensure_ascii=False,
    )


def _extract_comment_text(comment_obj: Dict[str, Any]) -> str:
    content = comment_obj.get("content") or {}
    if isinstance(content, dict):
        return (content.get("raw") or content.get("html") or content.get("markup") or "") or ""
    return str(content)


def _extract_comment_user(comment_obj: Dict[str, Any]) -> Optional[str]:
    return _user_to_username(comment_obj.get("user") or comment_obj.get("author") or {})


def _compute_time_diff_hours(start_iso: Optional[str], end_iso: Optional[str]) -> Optional[float]:
    start_dt = _parse_iso(start_iso)
    end_dt = _parse_iso(end_iso)
    if not start_dt or not end_dt:
        return None
    return round((end_dt - start_dt).total_seconds() / 3600.0, 3)


async def _fetch_pr_comments_all(
    workspace: str,
    repo_slug: str,
    pr_id: int,
    email: Optional[str],
    api_token: Optional[str],
    session: aiohttp.ClientSession,
    max_pages: int = 10,
    max_items: int = 500,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    endpoint = f"repositories/{workspace}/{repo_slug}/pullrequests/{pr_id}/comments"
    # Max pagelen is 100 per Bitbucket; keep it high to reduce round-trips
    params = {"pagelen": 100}
    return await _paginate_values(endpoint, params, email, api_token, session, max_pages=max_pages, max_items=max_items)


async def _fetch_pr_activity_all(
    workspace: str,
    repo_slug: str,
    pr_id: int,
    email: Optional[str],
    api_token: Optional[str],
    session: aiohttp.ClientSession,
    max_pages: int = 10,
    max_items: int = 500,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    endpoint = f"repositories/{workspace}/{repo_slug}/pullrequests/{pr_id}/activity"
    params = {"pagelen": 100}
    return await _paginate_values(endpoint, params, email, api_token, session, max_pages=max_pages, max_items=max_items)


def _first_interaction_time_from_activity(activity_items: List[Dict[str, Any]], username: str) -> Optional[str]:
    """Earliest time the user interacted on the PR based on activity feed (comment/approval/changes_requested)."""
    earliest: Optional[datetime] = None
    earliest_iso: Optional[str] = None

    def consider(iso_str: Optional[str]):
        nonlocal earliest, earliest_iso
        dt = _parse_iso(iso_str)
        if not dt:
            return
        if earliest is None or dt < earliest:
            earliest = dt
            earliest_iso = iso_str

    for item in activity_items:
        if not isinstance(item, dict):
            continue
        if "comment" in item:
            c = item.get("comment") or {}
            u = _user_to_username(c.get("user") or c.get("author") or {})
            if u == username:
                consider(c.get("created_on") or c.get("created_on"))
        if "approval" in item:
            a = item.get("approval") or {}
            u = _user_to_username(a.get("user") or {})
            if u == username:
                consider(a.get("date") or a.get("created_on"))
        if "changes_requested" in item:
            cr = item.get("changes_requested") or {}
            u = _user_to_username(cr.get("user") or {})
            if u == username:
                consider(cr.get("date") or cr.get("created_on"))

    return earliest_iso


async def _analyze_author_feedback_impl(
    workspace: str,
    repo_slug: str,
    author_username: Optional[str] = None,
    author_display_name: Optional[str] = None,
    last_n: int = 10,
    include_comment_samples: bool = True,
    sample_chars_per_category: int = 160,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Analyze feedback patterns for an author's recent PRs (comment counts, categories, time-to-first-review)."""
    last_n = max(1, min(int(last_n or 10), 50))

    # Build query to fetch recent PRs for this author across ALL states.
    queries_to_try: List[Tuple[str, str]] = []
    if author_username:
        queries_to_try.append(("username", f'author.username="{author_username}" AND {ALL_STATES_QUERY}'))
    if author_display_name:
        queries_to_try.append(("display_name", f'author.display_name~"{author_display_name}" AND {ALL_STATES_QUERY}'))
    if not queries_to_try:
        return json.dumps({"error": "author_username or author_display_name is required"}, ensure_ascii=False)

    async with aiohttp.ClientSession() as session:
        pr_result: Optional[Dict[str, Any]] = None
        used_query: Optional[str] = None

        for label, q in queries_to_try:
            params = {"pagelen": last_n, "page": 1, "sort": "-created_on", "q": q}
            r = await _make_bitbucket_request(
                "GET",
                f"repositories/{workspace}/{repo_slug}/pullrequests",
                params=params,
                email=email,
                api_token=api_token,
                session=session,
            )
            if r.get("error"):
                return json.dumps({"error": r, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)
            if (r.get("values") or []):
                pr_result = r
                used_query = f"{label}: {q}"
                break

        if pr_result is None:
            return json.dumps(
                {
                    "repository": f"{workspace}/{repo_slug}",
                    "author_username": author_username,
                    "author_display_name": author_display_name,
                    "last_n": last_n,
                    "query_tried": [q for _, q in queries_to_try],
                    "prs": [],
                    "summary": {"note": "No PRs found for this author using the provided identifiers."},
                },
                ensure_ascii=False,
            )

        prs = pr_result.get("values") or []

        # Fetch comments for each PR (limited concurrency)
        sem = asyncio.Semaphore(5)

        async def analyze_one(pr: Dict[str, Any]) -> Dict[str, Any]:
            pr_id = pr.get("id")
            pr_author = pr.get("author") or {}
            pr_author_username = _user_to_username(pr_author) or author_username
            pr_created_on = pr.get("created_on")

            async with sem:
                comments, cmeta = await _fetch_pr_comments_all(
                    workspace, repo_slug, pr_id, email, api_token, session, max_pages=10, max_items=500
                )

            comments_by_user: Dict[str, int] = {}
            category_counts: Dict[str, int] = {}
            samples: Dict[str, List[str]] = {}

            first_reviewer_comment_iso: Optional[str] = None
            first_reviewer_comment_dt: Optional[datetime] = None

            for c in comments:
                u = _extract_comment_user(c) or "unknown"
                comments_by_user[u] = comments_by_user.get(u, 0) + 1

                # Only consider "feedback" from others (exclude author's own comments)
                if pr_author_username and u == pr_author_username:
                    continue

                text = _extract_comment_text(c)
                cats = _categorize_text(text)
                created_on = c.get("created_on")
                dt = _parse_iso(created_on)
                if dt and (first_reviewer_comment_dt is None or dt < first_reviewer_comment_dt):
                    first_reviewer_comment_dt = dt
                    first_reviewer_comment_iso = created_on

                for cat in cats:
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                    if include_comment_samples:
                        samples.setdefault(cat, [])
                        if len(samples[cat]) < 3:
                            samples[cat].append(_trim_text(text, sample_chars_per_category))

            total_comments = len(comments)
            reviewer_comments = total_comments - comments_by_user.get(pr_author_username or "", 0)

            time_to_first_review = _compute_time_diff_hours(pr_created_on, first_reviewer_comment_iso)

            pr_link = (pr.get("links") or {}).get("html", {}).get("href")

            return {
                "id": pr_id,
                "title": pr.get("title"),
                "state": pr.get("state"),
                "created_on": pr_created_on,
                "author_username": pr_author_username,
                "author_display_name": _user_display_name(pr_author) or author_display_name,
                "link": pr_link,
                "comment_total": total_comments,
                "reviewer_comment_total": reviewer_comments,
                "comments_by_user": comments_by_user,
                "feedback_category_counts": category_counts,
                "feedback_category_samples": samples if include_comment_samples else {},
                "first_reviewer_comment_on": first_reviewer_comment_iso,
                "time_to_first_reviewer_comment_hours": time_to_first_review,
                "comments_meta": cmeta,
            }

        per_pr = await asyncio.gather(*(analyze_one(pr) for pr in prs))

        # Build overall summary
        comment_totals = [p["comment_total"] for p in per_pr]
        review_times = [p["time_to_first_reviewer_comment_hours"] for p in per_pr if p["time_to_first_reviewer_comment_hours"] is not None]

        overall_categories: Dict[str, int] = {}
        overall_reviewers: Dict[str, int] = {}

        for p in per_pr:
            for cat, cnt in (p.get("feedback_category_counts") or {}).items():
                overall_categories[cat] = overall_categories.get(cat, 0) + int(cnt)
            # reviewers = all commenters except author
            author_u = p.get("author_username")
            for u, cnt in (p.get("comments_by_user") or {}).items():
                if author_u and u == author_u:
                    continue
                overall_reviewers[u] = overall_reviewers.get(u, 0) + int(cnt)

        top_categories = sorted(overall_categories.items(), key=lambda x: x[1], reverse=True)[:8]
        top_reviewers = sorted(overall_reviewers.items(), key=lambda x: x[1], reverse=True)[:10]

        summary = {
            "prs_analyzed": len(per_pr),
            "avg_comments_per_pr": round(mean(comment_totals), 2) if comment_totals else 0,
            "median_comments_per_pr": round(median(comment_totals), 2) if comment_totals else 0,
            "avg_time_to_first_review_comment_hours": round(mean(review_times), 2) if review_times else None,
            "median_time_to_first_review_comment_hours": round(median(review_times), 2) if review_times else None,
            "top_feedback_categories": [{"category": k, "count": v} for k, v in top_categories],
            "top_reviewers_by_comment_volume": [{"reviewer": k, "count": v} for k, v in top_reviewers],
        }

        return json.dumps(
            {
                "repository": f"{workspace}/{repo_slug}",
                "author_username": author_username,
                "author_display_name": author_display_name,
                "last_n": last_n,
                "query_used": used_query,
                "prs": per_pr,
                "summary": summary,
            },
            ensure_ascii=False,
        )


async def _analyze_reviewer_performance_impl(
    workspace: str,
    repo_slug: str,
    reviewer_username: str,
    last_n: int = 10,
    use_activity_for_first_interaction: bool = True,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Analyze a reviewer's response time and comment volume on their recent reviewed PRs."""
    if not reviewer_username:
        return json.dumps({"error": "reviewer_username is required"}, ensure_ascii=False)

    last_n = max(1, min(int(last_n or 10), 50))
    query = f'reviewers.username="{reviewer_username}" AND {ALL_STATES_QUERY}'

    async with aiohttp.ClientSession() as session:
        pr_result = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params={"pagelen": last_n, "page": 1, "sort": "-created_on", "q": query},
            email=email,
            api_token=api_token,
            session=session,
        )
        if pr_result.get("error"):
            return json.dumps({"error": pr_result, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)

        prs = pr_result.get("values") or []
        if not prs:
            return json.dumps(
                {
                    "repository": f"{workspace}/{repo_slug}",
                    "reviewer_username": reviewer_username,
                    "last_n": last_n,
                    "prs": [],
                    "summary": {"note": "No PRs found where this user is a reviewer (check username or permissions)."},
                },
                ensure_ascii=False,
            )

        sem = asyncio.Semaphore(5)

        async def analyze_one(pr: Dict[str, Any]) -> Dict[str, Any]:
            pr_id = pr.get("id")
            pr_created_on = pr.get("created_on")
            pr_link = (pr.get("links") or {}).get("html", {}).get("href")

            async with sem:
                comments, _ = await _fetch_pr_comments_all(workspace, repo_slug, pr_id, email, api_token, session)
            reviewer_comment_times: List[Tuple[datetime, str]] = []
            reviewer_comment_count = 0
            total_comments = len(comments)

            for c in comments:
                u = _extract_comment_user(c)
                if u == reviewer_username:
                    reviewer_comment_count += 1
                    iso = c.get("created_on")
                    dt = _parse_iso(iso)
                    if dt:
                        reviewer_comment_times.append((dt, iso))

            reviewer_first_comment_iso = None
            if reviewer_comment_times:
                reviewer_comment_times.sort(key=lambda x: x[0])
                reviewer_first_comment_iso = reviewer_comment_times[0][1]

            reviewer_first_interaction_iso = reviewer_first_comment_iso
            if use_activity_for_first_interaction:
                async with sem:
                    activity_items, _ = await _fetch_pr_activity_all(workspace, repo_slug, pr_id, email, api_token, session)
                act_first = _first_interaction_time_from_activity(activity_items, reviewer_username)
                if act_first:
                    reviewer_first_interaction_iso = act_first

            response_time_hours = _compute_time_diff_hours(pr_created_on, reviewer_first_comment_iso)
            first_interaction_hours = _compute_time_diff_hours(pr_created_on, reviewer_first_interaction_iso)

            author = pr.get("author") or {}

            return {
                "id": pr_id,
                "title": pr.get("title"),
                "state": pr.get("state"),
                "created_on": pr_created_on,
                "author_username": _user_to_username(author),
                "author_display_name": _user_display_name(author),
                "link": pr_link,
                "reviewer_comment_count": reviewer_comment_count,
                "total_comments": total_comments,
                "reviewer_first_comment_on": reviewer_first_comment_iso,
                "time_to_first_comment_hours": response_time_hours,
                "reviewer_first_interaction_on": reviewer_first_interaction_iso,
                "time_to_first_interaction_hours": first_interaction_hours,
            }

        per_pr = await asyncio.gather(*(analyze_one(pr) for pr in prs))

        response_times = [p["time_to_first_comment_hours"] for p in per_pr if p["time_to_first_comment_hours"] is not None]
        interaction_times = [p["time_to_first_interaction_hours"] for p in per_pr if p["time_to_first_interaction_hours"] is not None]
        comment_counts = [p["reviewer_comment_count"] for p in per_pr]

        summary = {
            "prs_analyzed": len(per_pr),
            "avg_time_to_first_comment_hours": round(mean(response_times), 2) if response_times else None,
            "median_time_to_first_comment_hours": round(median(response_times), 2) if response_times else None,
            "avg_time_to_first_interaction_hours": round(mean(interaction_times), 2) if interaction_times else None,
            "median_time_to_first_interaction_hours": round(median(interaction_times), 2) if interaction_times else None,
            "avg_reviewer_comment_count_per_pr": round(mean(comment_counts), 2) if comment_counts else 0,
            "median_reviewer_comment_count_per_pr": round(median(comment_counts), 2) if comment_counts else 0,
        }

        return json.dumps(
            {
                "repository": f"{workspace}/{repo_slug}",
                "reviewer_username": reviewer_username,
                "last_n": last_n,
                "prs": per_pr,
                "summary": summary,
            },
            ensure_ascii=False,
        )




# ============================================================================
# Additional Analytics: Diffstat, Cycle Time, Hotspots, Correlations, Load
# ============================================================================

async def _get_pr_diffstat_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Internal implementation for getting PR diffstat (files/lines changed)."""
    async with aiohttp.ClientSession() as session:
        values, meta = await _paginate_values(
            endpoint=f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}/diffstat",
            params={"pagelen": 100},
            email=email,
            api_token=api_token,
            session=session,
            max_pages=20,
            max_items=2000,
        )
    totals = _summarize_diffstat(values)
    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "pull_request_id": pull_request_id,
            "totals": totals,
            "files": values,
            "pagination": meta,
        },
        ensure_ascii=False,
    )


def _summarize_diffstat(diffstat_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize Bitbucket diffstat items into totals."""
    files_changed = 0
    lines_added = 0
    lines_removed = 0
    binary_files = 0
    file_paths: List[str] = []

    for it in diffstat_items or []:
        if not isinstance(it, dict):
            continue
        files_changed += 1
        status = (it.get("status") or "").upper()
        if status == "BINARY":
            binary_files += 1
        lines_added += int((it.get("lines_added") or 0))
        lines_removed += int((it.get("lines_removed") or 0))
        fp = (
            ((it.get("new") or {}).get("path"))
            or ((it.get("old") or {}).get("path"))
        )
        if fp:
            file_paths.append(fp)

    return {
        "files_changed": files_changed,
        "lines_added": lines_added,
        "lines_removed": lines_removed,
        "lines_changed_total": lines_added + lines_removed,
        "binary_files": binary_files,
        "file_paths_sample": file_paths[:25],
    }


async def _get_pr_commits_summary_impl(
    workspace: str,
    repo_slug: str,
    pull_request_id: int,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Get commit count + a small commit summary for a PR."""
    async with aiohttp.ClientSession() as session:
        result = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests/{pull_request_id}/commits",
            params={"pagelen": 50, "sort": "-date"},
            email=email,
            api_token=api_token,
            session=session,
        )
    if result.get("error"):
        return json.dumps(result, ensure_ascii=False)

    commits = result.get("values") or []
    # Bitbucket sometimes includes 'size' for total; fall back to len(values)
    total = int(result.get("size") or len(commits) or 0)

    summary = []
    for c in commits[:25]:
        if not isinstance(c, dict):
            continue
        summary.append(
            {
                "hash": c.get("hash"),
                "date": c.get("date"),
                "author": _user_display_name((c.get("author") or {}).get("user") or {}) if isinstance(c.get("author"), dict) else None,
                "message": (c.get("message") or "")[:160],
            }
        )

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "pull_request_id": pull_request_id,
            "total_commits": total,
            "commits_sample": summary,
        },
        ensure_ascii=False,
    )


def _safe_pr_author_username(pr_obj: Dict[str, Any]) -> Optional[str]:
    return _user_to_username((pr_obj.get("author") or {}) if isinstance(pr_obj.get("author"), dict) else {})


def _pr_close_time_best_effort(pr_obj: Dict[str, Any], activity_items: List[Dict[str, Any]]) -> Optional[str]:
    """Best-effort PR close time (merged/declined/superseded). Prefer activity events when available."""
    state = (pr_obj.get("state") or "").upper()

    def consider(candidate: Optional[str], current_best: Optional[str]) -> Optional[str]:
        if not candidate:
            return current_best
        cdt = _parse_iso(candidate)
        if not cdt:
            return current_best
        if current_best is None:
            return candidate
        bdt = _parse_iso(current_best)
        if not bdt:
            return candidate
        # choose the earliest *close* event for correctness? Actually close is a single time,
        # but activity feed may have multiple relevant items. We'll pick the earliest merge/decline event.
        return candidate if cdt < bdt else current_best

    best: Optional[str] = None
    # Try activity feed close events
    for it in activity_items or []:
        if not isinstance(it, dict):
            continue
        if state == "MERGED" and "merge" in it:
            m = it.get("merge") or {}
            best = consider(m.get("date") or m.get("created_on") or m.get("updated_on"), best)
        if state in {"DECLINED", "SUPERSEDED"} and ("decline" in it or "declined" in it):
            d = it.get("decline") or it.get("declined") or {}
            if isinstance(d, dict):
                best = consider(d.get("date") or d.get("created_on") or d.get("updated_on"), best)

    # Fall back to PR updated_on (common proxy for merge/decline time)
    if not best and state in {"MERGED", "DECLINED", "SUPERSEDED"}:
        best = pr_obj.get("updated_on") or pr_obj.get("closed_on") or pr_obj.get("closed_at")

    return best


def _first_non_author_comment_time(comments: List[Dict[str, Any]], author_username: Optional[str]) -> Optional[str]:
    earliest_dt: Optional[datetime] = None
    earliest_iso: Optional[str] = None
    for c in comments or []:
        if not isinstance(c, dict):
            continue
        user = _extract_comment_user(c)
        if author_username and user == author_username:
            continue
        t = c.get("created_on")
        dt = _parse_iso(t)
        if not dt:
            continue
        if earliest_dt is None or dt < earliest_dt:
            earliest_dt = dt
            earliest_iso = t
    return earliest_iso


def _pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    """Compute Pearson correlation coefficient (no external deps)."""
    if not xs or not ys or len(xs) != len(ys) or len(xs) < 3:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = sum((x - mx) ** 2 for x in xs)
    deny = sum((y - my) ** 2 for y in ys)
    den = (denx * deny) ** 0.5
    if den == 0:
        return None
    return round(num / den, 4)


async def _analyze_pr_cycle_times_impl(
    workspace: str,
    repo_slug: str,
    last_n: int = 50,
    destination_branch: Optional[str] = None,
    author_username: Optional[str] = None,
    reviewer_username: Optional[str] = None,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Analyze PR flow/cycle time metrics for recent PRs (created→first review→close)."""
    last_n = max(1, min(int(last_n or 50), 100))

    # Build query
    q_parts: List[str] = [ALL_STATES_QUERY]
    if destination_branch:
        q_parts.append(f'destination.branch.name="{destination_branch}"')
    if author_username:
        q_parts.append(f'author.username="{author_username}"')
    if reviewer_username:
        q_parts.append(f'reviewers.username="{reviewer_username}"')
    q = " AND ".join(q_parts)

    async with aiohttp.ClientSession() as session:
        pr_page = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params={"pagelen": min(50, last_n), "sort": "-created_on", "q": q},
            email=email,
            api_token=api_token,
            session=session,
        )
        if pr_page.get("error"):
            return json.dumps({"error": pr_page, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)

        prs = (pr_page.get("values") or [])[:last_n]

        async def one(pr: Dict[str, Any]) -> Dict[str, Any]:
            pr_id = pr.get("id")
            created_on = pr.get("created_on")
            state = pr.get("state")
            author_u = _safe_pr_author_username(pr)

            # Fetch comments + activity (limited but paginated)
            comments, _ = await _fetch_pr_comments_all(
                workspace=workspace,
                repo_slug=repo_slug,
                pr_id=int(pr_id),
                email=email,
                api_token=api_token,
                session=session,
                max_pages=10,
                max_items=800,
            )
            activity, _ = await _fetch_pr_activity_all(
                workspace=workspace,
                repo_slug=repo_slug,
                pr_id=int(pr_id),
                email=email,
                api_token=api_token,
                session=session,
                max_pages=10,
                max_items=800,
            )

            first_comment_on = None
            if comments:
                # comments are newest first sometimes; compute earliest
                earliest_dt = None
                earliest_iso = None
                for c in comments:
                    t = c.get("created_on")
                    dt = _parse_iso(t)
                    if not dt:
                        continue
                    if earliest_dt is None or dt < earliest_dt:
                        earliest_dt = dt
                        earliest_iso = t
                first_comment_on = earliest_iso

            first_reviewer_comment_on = _first_non_author_comment_time(comments, author_u)
            close_on = _pr_close_time_best_effort(pr, activity)

            created_dt = _parse_iso(created_on)
            close_dt = _parse_iso(close_on)
            first_review_dt = _parse_iso(first_reviewer_comment_on)
            first_comment_dt = _parse_iso(first_comment_on)

            def hours(a: Optional[datetime], b: Optional[datetime]) -> Optional[float]:
                if not a or not b:
                    return None
                return round((b - a).total_seconds() / 3600.0, 3)

            return {
                "id": pr_id,
                "title": pr.get("title"),
                "state": state,
                "created_on": created_on,
                "first_comment_on": first_comment_on,
                "first_reviewer_comment_on": first_reviewer_comment_on,
                "closed_on": close_on,
                "hours_to_first_comment": hours(created_dt, first_comment_dt),
                "hours_to_first_reviewer_comment": hours(created_dt, first_review_dt),
                "hours_to_close": hours(created_dt, close_dt),
                "total_comments": len(comments),
            }

        rows = await asyncio.gather(*[one(pr) for pr in prs])

    # Aggregate
    h_first_review = [r["hours_to_first_reviewer_comment"] for r in rows if r.get("hours_to_first_reviewer_comment") is not None]
    h_close = [r["hours_to_close"] for r in rows if r.get("hours_to_close") is not None]

    summary = {
        "sample_size": len(rows),
        "avg_hours_to_first_reviewer_comment": round(mean(h_first_review), 3) if h_first_review else None,
        "median_hours_to_first_reviewer_comment": round(median(h_first_review), 3) if h_first_review else None,
        "avg_hours_to_close": round(mean(h_close), 3) if h_close else None,
        "median_hours_to_close": round(median(h_close), 3) if h_close else None,
    }

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "filters": {
                "destination_branch": destination_branch,
                "author_username": author_username,
                "reviewer_username": reviewer_username,
                "last_n": last_n,
            },
            "summary": summary,
            "per_pr": rows,
        },
        ensure_ascii=False,
    )


async def _analyze_review_load_impl(
    workspace: str,
    repo_slug: str,
    last_n: int = 80,
    destination_branch: Optional[str] = None,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Analyze review load distribution across reviewers for recent PRs."""
    last_n = max(5, min(int(last_n or 80), 200))

    q_parts = [ALL_STATES_QUERY]
    if destination_branch:
        q_parts.append(f'destination.branch.name="{destination_branch}"')
    q = " AND ".join(q_parts)

    async with aiohttp.ClientSession() as session:
        pr_page = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params={"pagelen": min(50, last_n), "sort": "-created_on", "q": q},
            email=email,
            api_token=api_token,
            session=session,
        )
        if pr_page.get("error"):
            return json.dumps({"error": pr_page, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)
        prs = (pr_page.get("values") or [])[:last_n]

        async def one(pr: Dict[str, Any]) -> Dict[str, Any]:
            pr_id = int(pr.get("id"))
            # Fetch PR details for reviewers list
            pr_details = await _make_bitbucket_request(
                "GET",
                f"repositories/{workspace}/{repo_slug}/pullrequests/{pr_id}",
                email=email,
                api_token=api_token,
                session=session,
            )
            if pr_details.get("error"):
                return {"id": pr_id, "error": pr_details}

            reviewers = pr_details.get("reviewers") or []
            reviewer_usernames = [u for u in (_user_to_username(r) for r in reviewers) if u]

            comments, _ = await _fetch_pr_comments_all(
                workspace=workspace,
                repo_slug=repo_slug,
                pr_id=pr_id,
                email=email,
                api_token=api_token,
                session=session,
                max_pages=10,
                max_items=800,
            )

            # comment counts by reviewer
            counts: Dict[str, int] = {}
            first_comment_time: Dict[str, str] = {}

            for c in comments:
                u = _extract_comment_user(c)
                if not u:
                    continue
                counts[u] = counts.get(u, 0) + 1
                t = c.get("created_on")
                if u not in first_comment_time:
                    first_comment_time[u] = t
                else:
                    # keep earliest
                    if _parse_iso(t) and _parse_iso(first_comment_time[u]) and _parse_iso(t) < _parse_iso(first_comment_time[u]):
                        first_comment_time[u] = t

            return {
                "id": pr_id,
                "created_on": pr_details.get("created_on"),
                "reviewers": reviewer_usernames,
                "comment_counts": counts,
                "first_comment_time": first_comment_time,
            }

        pr_infos = await asyncio.gather(*[one(pr) for pr in prs])

    # Aggregate per reviewer
    reviewers_map: Dict[str, Dict[str, Any]] = {}
    for pr in pr_infos:
        if pr.get("error"):
            continue
        created_on = pr.get("created_on")
        created_dt = _parse_iso(created_on)
        for r in pr.get("reviewers") or []:
            if r not in reviewers_map:
                reviewers_map[r] = {
                    "review_prs": 0,
                    "total_comments": 0,
                    "response_times_hours": [],
                }
            reviewers_map[r]["review_prs"] += 1
            reviewers_map[r]["total_comments"] += int((pr.get("comment_counts") or {}).get(r, 0))
            first_ct = (pr.get("first_comment_time") or {}).get(r)
            if created_dt and first_ct:
                fd = _parse_iso(first_ct)
                if fd:
                    reviewers_map[r]["response_times_hours"].append(round((fd - created_dt).total_seconds() / 3600.0, 3))

    leaderboard = []
    for reviewer, data in reviewers_map.items():
        rt = data["response_times_hours"]
        leaderboard.append(
            {
                "reviewer": reviewer,
                "prs_assigned": data["review_prs"],
                "total_comments": data["total_comments"],
                "avg_response_hours": round(mean(rt), 3) if rt else None,
                "median_response_hours": round(median(rt), 3) if rt else None,
            }
        )

    # sort by prs_assigned desc
    leaderboard.sort(key=lambda x: (x.get("prs_assigned") or 0, x.get("total_comments") or 0), reverse=True)

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "filters": {"destination_branch": destination_branch, "last_n": last_n},
            "reviewer_leaderboard": leaderboard,
            "note": "prs_assigned counts PRs where the user was listed in reviewers; response time uses first comment time when available.",
        },
        ensure_ascii=False,
    )


async def _analyze_file_hotspots_impl(
    workspace: str,
    repo_slug: str,
    last_n: int = 50,
    destination_branch: Optional[str] = None,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Identify files that attract the most inline comments in recent PRs."""
    last_n = max(5, min(int(last_n or 50), 150))

    q_parts = [ALL_STATES_QUERY]
    if destination_branch:
        q_parts.append(f'destination.branch.name="{destination_branch}"')
    q = " AND ".join(q_parts)

    async with aiohttp.ClientSession() as session:
        pr_page = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params={"pagelen": min(50, last_n), "sort": "-created_on", "q": q},
            email=email,
            api_token=api_token,
            session=session,
        )
        if pr_page.get("error"):
            return json.dumps({"error": pr_page, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)

        prs = (pr_page.get("values") or [])[:last_n]

        async def one(pr: Dict[str, Any]) -> List[Dict[str, Any]]:
            pr_id = int(pr.get("id"))
            comments, _ = await _fetch_pr_comments_all(
                workspace=workspace,
                repo_slug=repo_slug,
                pr_id=pr_id,
                email=email,
                api_token=api_token,
                session=session,
                max_pages=10,
                max_items=800,
            )
            return comments

        all_comments_nested = await asyncio.gather(*[one(pr) for pr in prs])

    file_counts: Dict[str, int] = {}
    file_commenters: Dict[str, Dict[str, int]] = {}
    for comments in all_comments_nested:
        for c in comments or []:
            inline = c.get("inline") if isinstance(c, dict) else None
            if not isinstance(inline, dict):
                continue
            path = inline.get("path")
            if not path:
                continue
            file_counts[path] = file_counts.get(path, 0) + 1
            u = _extract_comment_user(c)
            if u:
                if path not in file_commenters:
                    file_commenters[path] = {}
                file_commenters[path][u] = file_commenters[path].get(u, 0) + 1

    top = sorted(file_counts.items(), key=lambda kv: kv[1], reverse=True)[:25]
    top_rows = []
    for path, cnt in top:
        commenters = file_commenters.get(path, {})
        top_commenters = sorted(commenters.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top_rows.append(
            {
                "file": path,
                "inline_comment_count": cnt,
                "top_commenters": [{"user": u, "count": c} for u, c in top_commenters],
            }
        )

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "filters": {"destination_branch": destination_branch, "last_n": last_n},
            "top_files_by_inline_comments": top_rows,
        },
        ensure_ascii=False,
    )


async def _analyze_pr_size_vs_feedback_impl(
    workspace: str,
    repo_slug: str,
    last_n: int = 30,
    destination_branch: Optional[str] = None,
    author_username: Optional[str] = None,
    email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> str:
    """Analyze relationship between PR size (diffstat) and feedback volume (comments)."""
    last_n = max(5, min(int(last_n or 30), 80))

    q_parts = [ALL_STATES_QUERY]
    if destination_branch:
        q_parts.append(f'destination.branch.name="{destination_branch}"')
    if author_username:
        q_parts.append(f'author.username="{author_username}"')
    q = " AND ".join(q_parts)

    async with aiohttp.ClientSession() as session:
        pr_page = await _make_bitbucket_request(
            "GET",
            f"repositories/{workspace}/{repo_slug}/pullrequests",
            params={"pagelen": min(50, last_n), "sort": "-created_on", "q": q},
            email=email,
            api_token=api_token,
            session=session,
        )
        if pr_page.get("error"):
            return json.dumps({"error": pr_page, "repository": f"{workspace}/{repo_slug}"}, ensure_ascii=False)

        prs = (pr_page.get("values") or [])[:last_n]

        async def one(pr: Dict[str, Any]) -> Dict[str, Any]:
            pr_id = int(pr.get("id"))
            # diffstat
            diff_items, _ = await _paginate_values(
                endpoint=f"repositories/{workspace}/{repo_slug}/pullrequests/{pr_id}/diffstat",
                params={"pagelen": 100},
                email=email,
                api_token=api_token,
                session=session,
                max_pages=20,
                max_items=2000,
            )
            totals = _summarize_diffstat(diff_items)

            # comments
            comments, _ = await _fetch_pr_comments_all(
                workspace=workspace,
                repo_slug=repo_slug,
                pr_id=pr_id,
                email=email,
                api_token=api_token,
                session=session,
                max_pages=10,
                max_items=800,
            )

            return {
                "id": pr_id,
                "title": pr.get("title"),
                "state": pr.get("state"),
                "created_on": pr.get("created_on"),
                "files_changed": totals.get("files_changed"),
                "lines_changed_total": totals.get("lines_changed_total"),
                "total_comments": len(comments),
                "comments_per_100_lines": round((len(comments) / max(1.0, (totals.get("lines_changed_total") or 0) / 100.0)), 3) if totals.get("lines_changed_total") else None,
            }

        rows = await asyncio.gather(*[one(pr) for pr in prs])

    xs = [float(r.get("lines_changed_total") or 0) for r in rows]
    ys = [float(r.get("total_comments") or 0) for r in rows]
    corr = _pearson_corr(xs, ys)

    return json.dumps(
        {
            "repository": f"{workspace}/{repo_slug}",
            "filters": {"destination_branch": destination_branch, "author_username": author_username, "last_n": last_n},
            "pearson_corr_lines_vs_comments": corr,
            "interpretation": (
                "Correlation close to 1 means larger PRs tend to get more comments; close to 0 means weak relationship; negative means larger PRs get fewer comments."
            ),
            "per_pr": rows,
        },
        ensure_ascii=False,
    )


# ============================================================================
# Tool Factory Function
# ============================================================================

def get_bitbucket_tools(email: Optional[str] = None, api_token: Optional[str] = None) -> List:
    """Get all Bitbucket tools for the agent.
    
    Args:
        email: Bitbucket email (optional, falls back to settings)
        api_token: Bitbucket API token (optional, falls back to settings)
    
    Returns:
        List of Bitbucket tools
    """
    
    @tool
    async def list_repositories(
        workspace: str = DEFAULT_WORKSPACE,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """List repositories in a Bitbucket workspace.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 100)
        
        Returns:
            JSON string with list of repositories
        """
        return await _list_repositories_impl(workspace, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def get_pull_requests(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        repo: Optional[str] = None,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """Get pull requests from a Bitbucket repository.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (preferred)
            repo: Alias for repo_slug (optional)
            state: Filter by PR state - OPEN, MERGED, DECLINED, SUPERSEDED (optional)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 50)
        
        Returns:
            JSON string with list of pull requests including author, title, state, created date
        """
        if repo_slug is None and repo is not None:
            repo_slug = repo
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _get_pull_requests_impl(workspace, repo_slug, state, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def get_pull_request_by_id(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None
    ) -> str:
        """Get details of a specific pull request by ID.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            pull_request_id: The pull request ID number (required)
        
        Returns:
            JSON string with full PR details including author, reviewers, description, dates
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pull_request_by_id_impl(workspace, repo_slug, pull_request_id, email=email, api_token=api_token)
    
    @tool
    async def get_pr_comments(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None,
        page: int = 1,
        pagelen: int = 50
    ) -> str:
        """Get all comments on a pull request.
        
        Use this to analyze comment count, comment authors, and discussion on PRs.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            pull_request_id: The pull request ID number (required)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 50, max: 100)
        
        Returns:
            JSON string with list of comments including author, content, created date
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pr_comments_impl(workspace, repo_slug, pull_request_id, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def get_pr_activity(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None
    ) -> str:
        """Get the activity timeline of a pull request.
        
        Use this to analyze review timing - when reviewers started reviewing,
        when approvals/changes requested were made, update history, etc.
        Activity includes: updates, approvals, comments, changes_requested events.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            pull_request_id: The pull request ID number (required)
        
        Returns:
            JSON string with activity timeline including timestamps and actors
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pr_activity_impl(workspace, repo_slug, pull_request_id, email=email, api_token=api_token)
    
    @tool
    async def get_user_prs(
        user: str,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """Get pull requests authored by a specific user across all repositories.
        
        Args:
            user: The Bitbucket username or account ID (required)
            state: Filter by PR state - OPEN, MERGED, DECLINED, SUPERSEDED (optional)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 50)
        
        Returns:
            JSON string with list of PRs authored by the user
        """
        return await _get_user_prs_impl(user, state, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def search_prs_by_author(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        author_name: str = None,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """Search pull requests by author's display name in a specific repository.
        
        Use this when you know the author's display name (e.g., "Karim Atef") 
        but not their username.
        
        IMPORTANT: When searching for "last X PRs" or "recent PRs", do NOT specify state 
        parameter - leave it as None to search across ALL states (OPEN, MERGED, DECLINED).
        Results are sorted by creation date (newest first).
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            author_name: The author's display name to search for (required, partial match supported)
            state: Filter by PR state - OPEN, MERGED, DECLINED, SUPERSEDED (optional, leave None for all states)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 50)
        
        Returns:
            JSON string with list of PRs by the author sorted by creation date
        """
        if repo_slug is None or author_name is None:
            return json.dumps({"error": "repo_slug and author_name are required"})
        return await _search_prs_by_author_impl(workspace, repo_slug, author_name, state, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def search_prs_advanced(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        author_username: Optional[str] = None,
        destination_branch: Optional[str] = None,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """Advanced search for pull requests with exact username and branch filtering.
        
        Use this when you need to filter by exact Bitbucket username (not display name)
        or by destination branch. This is more precise than search_prs_by_author.
        
        IMPORTANT: When searching for "last X PRs" or "recent PRs", do NOT specify state 
        parameter - leave it as None to search across ALL states (OPEN, MERGED, DECLINED).
        Results are sorted by creation date (newest first).
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            author_username: Filter by exact author username (e.g., "mariam.ibrahim", "KarimAtef")
            destination_branch: Filter by destination branch name (e.g., "dev", "main", "master")
            state: Filter by PR state - OPEN, MERGED, DECLINED, SUPERSEDED (optional, leave None for all states)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 50)
        
        Returns:
            JSON string with filtered pull requests sorted by creation date
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _search_prs_advanced_impl(
            workspace, repo_slug, author_username, destination_branch, 
            state, page, pagelen, email=email, api_token=api_token
        )
    
    @tool
    async def get_pr_reviewers(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None
    ) -> str:
        """Get reviewers and participants of a pull request.
        
        Returns information about who reviewed the PR, their approval status,
        and participation details.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            pull_request_id: The pull request ID number (required)
        
        Returns:
            JSON string with reviewers, participants, and their roles/status
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pr_reviewers_impl(workspace, repo_slug, pull_request_id, email=email, api_token=api_token)
    
    @tool
    async def get_workspace_members(
        workspace: str = DEFAULT_WORKSPACE,
        page: int = 1,
        pagelen: int = 50
    ) -> str:
        """Get members of a Bitbucket workspace.
        
        Use this to discover team members and their usernames.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 50, max: 100)
        
        Returns:
            JSON string with list of workspace members
        """
        return await _get_workspace_members_impl(workspace, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def search_prs_by_reviewer(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        reviewer_username: str = None,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 25
    ) -> str:
        """Search pull requests where a specific user is/was a reviewer.
        
        Use this to find PRs that a specific person reviewed or is assigned to review.
        
        IMPORTANT: When searching for "last X PRs reviewed by" or "recent PRs", do NOT 
        specify state parameter - leave it as None to search across ALL states.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            reviewer_username: The exact reviewer username (e.g., "mariam.ibrahim", "KarimAtef")
            state: Filter by PR state - OPEN, MERGED, DECLINED, SUPERSEDED (optional, leave None for all states)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 25, max: 50)
        
        Returns:
            JSON string with list of PRs where the user is a reviewer
        """
        if repo_slug is None or reviewer_username is None:
            return json.dumps({"error": "repo_slug and reviewer_username are required"})
        return await _search_prs_by_reviewer_impl(workspace, repo_slug, reviewer_username, state, page, pagelen, email=email, api_token=api_token)
    
    @tool
    async def list_pr_authors(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        destination_branch: Optional[str] = None,
        pagelen: int = 50
    ) -> str:
        """List unique PR authors in a repository to help discover correct author names.
        
        Use this tool when:
        - Author search returns no results and you need to find the correct author format
        - You want to see what authors have created PRs in the repository
        - You need to discover the exact username or display name format
        
        This tool returns a list of unique authors with both their username and display name,
        so you can use the correct format in subsequent searches.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            destination_branch: Filter by destination branch (e.g., "dev", "main") to see authors for that branch only
            pagelen: Number of PRs to sample (default: 50)
        
        Returns:
            JSON string with unique authors, their usernames, display names, and sample PR info
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _list_pr_authors_impl(workspace, repo_slug, destination_branch, pagelen, email=email, api_token=api_token)
    
    @tool
    async def search_prs_flexible(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        author_display_name: Optional[str] = None,
        author_username: Optional[str] = None,
        destination_branch: Optional[str] = None,
        state: Optional[str] = None,
        page: int = 1,
        pagelen: int = 50
    ) -> str:
        """Flexible PR search that tries multiple author matching strategies sequentially.
        
        This is the RECOMMENDED DEFAULT tool for searching PRs by author. It tries:
        1. Exact username match (if author_username provided) - returns results for this user only
        2. Partial display name match (if author_display_name provided) - returns results for matching users
        3. No author filter (ONLY if neither username nor display_name was provided)
        
        CRITICAL: If author info is provided but no PRs found, returns EMPTY result (not all PRs).
        This ensures you only get PRs from the specified author.
        
        Use this when:
        - Searching for PRs by a specific author
        - You're not 100% sure of the exact username format
        - You want to maximize chances of finding the author's PRs
        
        IMPORTANT: When searching for "last X PRs", do NOT specify state - leave it None.
        
        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            author_display_name: Author's display name for partial matching (e.g., "Mariam Ibrahim")
            author_username: Author's username for exact matching (e.g., "mariam.ibrahim")
            destination_branch: Filter by destination branch (e.g., "dev", "main")
            state: Filter by PR state (optional, leave None for all states)
            page: Page number (default: 1)
            pagelen: Number of results per page (default: 50)
        
        Returns:
            JSON string with PRs matching the author (or empty if author specified but not found)
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _search_prs_flexible_impl(
            workspace, repo_slug, author_display_name, author_username,
            destination_branch, state, page, pagelen, email=email, api_token=api_token
        )
    


    @tool
    async def get_pr_state_counts(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None
    ) -> str:
        """Get quick counts of pull requests per state (OPEN/MERGED/DECLINED/SUPERSEDED).

        This is useful for troubleshooting when PR listings look empty (e.g., no OPEN PRs
        but many MERGED PRs), and for dashboards.

        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)

        Returns:
            JSON string with counts per state and total PRs
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _get_pr_state_counts_impl(workspace, repo_slug, email=email, api_token=api_token)

    @tool
    async def analyze_author_feedback(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        author_username: Optional[str] = None,
        author_display_name: Optional[str] = None,
        last_n: int = 10,
        include_comment_samples: bool = True
    ) -> str:
        """Analyze an author's recent PRs: comment volume, feedback categories, and time-to-first-review.

        Use this to answer questions like:
        - "In the last 10 PRs by Author X, how many comments did each PR get?"
        - "What feedback themes does Author X frequently get?"
        - "How long does it take for reviewers to start commenting on Author X PRs?"

        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            author_username: Exact author username (preferred when known)
            author_display_name: Author display name (partial match)
            last_n: Number of most recent PRs to analyze (default 10, max 50)
            include_comment_samples: Include short comment excerpts per category (default True)

        Returns:
            JSON string with per-PR metrics + overall summary
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _analyze_author_feedback_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            author_username=author_username,
            author_display_name=author_display_name,
            last_n=last_n,
            include_comment_samples=include_comment_samples,
            email=email,
            api_token=api_token,
        )

    @tool
    async def analyze_reviewer_performance(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        reviewer_username: str = None,
        last_n: int = 10,
        use_activity_for_first_interaction: bool = True
    ) -> str:
        """Analyze a reviewer's performance on recent PRs they reviewed.

        Computes for each PR:
        - time from PR creation to reviewer's first comment
        - (optionally) time to first interaction using activity feed (comment/approval/changes requested)
        - number of comments the reviewer wrote

        Args:
            workspace: The workspace slug/ID (default: mobidevlabscom)
            repo_slug: The repository slug (required)
            reviewer_username: Exact reviewer username (required)
            last_n: Number of most recent PRs to analyze (default 10, max 50)
            use_activity_for_first_interaction: If True, also compute first interaction time using activity feed

        Returns:
            JSON string with per-PR metrics + overall summary
        """
        if repo_slug is None or reviewer_username is None:
            return json.dumps({"error": "repo_slug and reviewer_username are required"})
        return await _analyze_reviewer_performance_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            reviewer_username=reviewer_username,
            last_n=last_n,
            use_activity_for_first_interaction=use_activity_for_first_interaction,
            email=email,
            api_token=api_token,
        )


    @tool
    async def get_pr_diffstat(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None,
    ) -> str:
        """Get PR diffstat (files and line changes).

        Useful for:
        - PR size metrics (files changed, lines added/removed)
        - Correlating PR size with comment volume or review time

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            pull_request_id: PR id (required)

        Returns:
            JSON with diffstat list and totals
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pr_diffstat_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            pull_request_id=int(pull_request_id),
            email=email,
            api_token=api_token,
        )

    @tool
    async def get_pr_commits_summary(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        pull_request_id: int = None,
    ) -> str:
        """Get commit count and a short commit sample for a PR.

        Useful for:
        - Review complexity proxy (many commits vs few)
        - Detecting noisy PRs (many small fixups)

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            pull_request_id: PR id (required)

        Returns:
            JSON with total_commits and a sample list
        """
        if repo_slug is None or pull_request_id is None:
            return json.dumps({"error": "repo_slug and pull_request_id are required"})
        return await _get_pr_commits_summary_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            pull_request_id=int(pull_request_id),
            email=email,
            api_token=api_token,
        )

    @tool
    async def analyze_pr_cycle_times(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        last_n: int = 50,
        destination_branch: Optional[str] = None,
        author_username: Optional[str] = None,
        reviewer_username: Optional[str] = None,
    ) -> str:
        """Analyze PR cycle-time metrics for recent PRs (created→first review→close).

        Covers:
        - Time to first reviewer comment (proxy for review start)
        - Time to close (merged/declined/superseded)
        - Per-PR breakdown with totals

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            last_n: Sample size (default: 50, max: 100)
            destination_branch: Filter by destination branch (optional)
            author_username: Filter by author username (optional)
            reviewer_username: Filter by reviewer username (optional)

        Returns:
            JSON report with summary stats + per-PR rows
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _analyze_pr_cycle_times_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            last_n=last_n,
            destination_branch=destination_branch,
            author_username=author_username,
            reviewer_username=reviewer_username,
            email=email,
            api_token=api_token,
        )

    @tool
    async def analyze_review_load(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        last_n: int = 80,
        destination_branch: Optional[str] = None,
    ) -> str:
        """Analyze how review work is distributed across reviewers for recent PRs.

        Metrics per reviewer:
        - PRs assigned as reviewer
        - Total comments written
        - Avg/median response time to first comment (best-effort)

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            last_n: Sample size (default: 80, max: 200)
            destination_branch: Filter by destination branch (optional)

        Returns:
            JSON leaderboard
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _analyze_review_load_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            last_n=last_n,
            destination_branch=destination_branch,
            email=email,
            api_token=api_token,
        )

    @tool
    async def analyze_file_hotspots(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        last_n: int = 50,
        destination_branch: Optional[str] = None,
    ) -> str:
        """Identify files that attract the most inline comments in recent PRs.

        Useful for:
        - Hotspot detection (problematic/complex modules)
        - Targeted refactoring candidates
        - Review guideline focus areas

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            last_n: Sample size (default: 50, max: 150)
            destination_branch: Filter by destination branch (optional)

        Returns:
            JSON with top files by inline comment count
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _analyze_file_hotspots_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            last_n=last_n,
            destination_branch=destination_branch,
            email=email,
            api_token=api_token,
        )

    @tool
    async def analyze_pr_size_vs_feedback(
        workspace: str = DEFAULT_WORKSPACE,
        repo_slug: str = None,
        last_n: int = 30,
        destination_branch: Optional[str] = None,
        author_username: Optional[str] = None,
    ) -> str:
        """Analyze relationship between PR size (lines changed) and feedback volume (comments).

        Produces:
        - Pearson correlation (lines_changed_total vs total_comments)
        - Per-PR table including comments density

        Args:
            workspace: Bitbucket workspace (default: mobidevlabscom)
            repo_slug: Repository slug (required)
            last_n: Sample size (default: 30, max: 80)
            destination_branch: Filter by destination branch (optional)
            author_username: Filter by author username (optional)

        Returns:
            JSON report
        """
        if repo_slug is None:
            return json.dumps({"error": "repo_slug is required"})
        return await _analyze_pr_size_vs_feedback_impl(
            workspace=workspace,
            repo_slug=repo_slug,
            last_n=last_n,
            destination_branch=destination_branch,
            author_username=author_username,
            email=email,
            api_token=api_token,
        )

    return [
        list_repositories,
        get_pull_requests,
        get_pull_request_by_id,
        get_pr_comments,
        get_pr_activity,
        get_user_prs,
        search_prs_by_author,
        search_prs_advanced,
        search_prs_flexible,
        list_pr_authors,
        search_prs_by_reviewer,
        get_pr_reviewers,
        get_workspace_members,
        get_pr_state_counts,
        analyze_author_feedback,
        analyze_reviewer_performance,
        get_pr_diffstat,
        get_pr_commits_summary,
        analyze_pr_cycle_times,
        analyze_review_load,
        analyze_file_hotspots,
        analyze_pr_size_vs_feedback,
    ]

