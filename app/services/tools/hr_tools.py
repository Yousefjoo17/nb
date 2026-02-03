"""
HR Tools - Direct API calls to HR system (bypassing MCP for now)
"""
import aiohttp
import json
import logging
from typing import Optional, List, Dict, Any
from langchain_core.tools import tool
from app.core.config import settings

logger = logging.getLogger(__name__)

# HR API Base URL (extract from MCP_BASE_URL)
def _get_hr_api_base_url() -> Optional[str]:
    """Get HR API base URL from settings."""
    if not settings.MCP_BASE_URL:
        return None
    
    # Remove /sse if present, ensure /api is included
    base_url = settings.MCP_BASE_URL.rstrip("/")
    if base_url.endswith("/sse"):
        base_url = base_url[:-4]  # Remove "/sse"
    
    # Ensure /api is in the URL
    # If URL doesn't have /api, add it
    from urllib.parse import urlparse
    parsed = urlparse(base_url)
    if not parsed.path or parsed.path == '/':
        # No path, add /api
        base_url = f"{parsed.scheme}://{parsed.netloc}/api"
    elif not parsed.path.startswith('/api'):
        # Has path but doesn't start with /api, add it
        base_url = f"{parsed.scheme}://{parsed.netloc}/api{parsed.path}"
    
    logger.info(f"HR API Base URL configured as: {base_url}")
    return base_url

HR_API_BASE_URL = _get_hr_api_base_url()


def _get_headers(user_token: Optional[str] = None) -> Dict[str, str]:
    """Get HTTP headers with authentication."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }
    if user_token:
        headers["Authorization"] = f"{settings.MCP_AUTH_SCHEME} {user_token}"
    return headers


async def _make_api_request(
    method: str,
    endpoint: str,
    user_token: Optional[str] = None,
    params: Optional[Dict] = None,
    json_data: Optional[Dict] = None
) -> Dict[str, Any]:
    """Make HTTP request to HR API."""
    if not HR_API_BASE_URL:
        return {"error": "HR API base URL not configured"}
    
    url = f"{HR_API_BASE_URL}/{endpoint.lstrip('/')}"
    headers = _get_headers(user_token)
    
    # Log request details
    logger.info(f"Making {method} request to: {url}")
    logger.info(f"Has user token: {bool(user_token)}")
    logger.info(f"Has authorization header: {bool(headers.get('Authorization'))}")
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                json=json_data,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status == 200:
                    # Try to parse as JSON first, fall back to plain text
                    try:
                        return await response.json()
                    except (json.JSONDecodeError, aiohttp.ContentTypeError):
                        # If JSON parsing fails, it's plain text
                        text = await response.text()
                        logger.info(f"Received plain text response: {text}")
                        return {"status": "success", "message": text}
                elif response.status == 204:
                    return {"status": "success", "message": "No content"}
                else:
                    error_text = await response.text()
                    logger.error(f"HR API error {response.status}: {error_text}")
                    return {
                        "error": f"HTTP {response.status}",
                        "message": error_text,
                        "status_code": response.status
                    }
    except Exception as e:
        logger.error(f"HR API request failed: {e}")
        return {"error": str(e)}


async def _get_general_request_history_impl(user_token: str) -> str:
    """Internal implementation for getting general request history."""
    logger.info("Getting general request history")
    
    result = await _make_api_request("GET", "v1/general-requests/history", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _get_vacation_request_history_impl(user_token: str) -> str:
    """Internal implementation for getting vacation request history."""
    logger.info("Getting vacation request history")
    
    result = await _make_api_request("GET", "v1/vacation-requests/history", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _get_general_request_categories_impl(user_token: str) -> str:
    """Internal implementation for getting active general request categories."""
    logger.info("Getting active general request categories")
    
    result = await _make_api_request("GET", "v1/general-request-categories/active", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _request_cancel_vacation_request_impl(vacation_request_id: int, user_token: str) -> str:
    """Internal implementation for requesting cancellation of a vacation request."""
    logger.info(f"Requesting cancellation of vacation request ID: {vacation_request_id}")
    
    result = await _make_api_request(
        "POST", 
        f"v1/vacation-requests/request-cancel/{vacation_request_id}", 
        user_token=user_token
    )
    return json.dumps(result, ensure_ascii=False)


async def _create_vacation_request_impl(
    start_date: str,
    end_date: str,
    vacation_type: str,
    vacation_period: str,
    note: Optional[str],
    user_token: str
) -> str:
    """Internal implementation for creating a vacation request."""
    logger.info(f"Creating vacation request: {vacation_type} from {start_date} to {end_date}")
    
    # Validate enum values
    valid_types = ["ANNUAL", "SICK", "MATERNITY", "FORCED_VACATION", "HOLIDAY", "REMOTELY"]
    valid_periods = ["FULL_DAY", "HALF_DAY", "PERIOD"]
    
    if vacation_type.upper() not in valid_types:
        return json.dumps({
            "error": f"Invalid vacation_type. Must be one of: {', '.join(valid_types)}"
        })
    
    if vacation_period.upper() not in valid_periods:
        return json.dumps({
            "error": f"Invalid vacation_period. Must be one of: {', '.join(valid_periods)}"
        })
    
    payload = {
        "startDate": start_date,
        "endDate": end_date,
        "type": vacation_type.upper(),
        "period": vacation_period.upper(),
        "note": note or ""
    }
    
    result = await _make_api_request(
        "POST",
        "v1/vacation-requests/create",
        user_token=user_token,
        json_data=payload
    )
    return json.dumps(result, ensure_ascii=False)


async def _create_general_request_impl(
    note: str,
    general_request_category_id: int,
    general_request_sub_category_ids: List[int],
    user_token: str
) -> str:
    """Internal implementation for creating a general request."""
    logger.info(f"Creating general request: category_id={general_request_category_id}, sub_category_ids={general_request_sub_category_ids}")
    
    payload = {
        "note": note,
        "generalRequestCategoryId": general_request_category_id,
        "generalRequestSubCategoryIds": general_request_sub_category_ids
    }
    
    result = await _make_api_request(
        "POST",
        "v1/general-requests/new",
        user_token=user_token,
        json_data=payload
    )
    return json.dumps(result, ensure_ascii=False)


async def _get_company_policies_impl(
    active: Optional[bool] = None,
    user_token: Optional[str] = None,
) -> str:
    """Internal implementation for getting company policies."""
    logger.info(f"Getting company policies - active={active}")

    params: Dict[str, Any] = {}
    if active is not None:
        params["active"] = str(active).lower()

    result = await _make_api_request(
        "GET",
        "v1/company-policies/by-status",
        user_token=user_token,
        params=params or None,
    )
    return json.dumps(result, ensure_ascii=False)

async def _get_pay_slips_by_employee_impl(user_token: str) -> str:
    """Internal implementation for getting pay slips for current user employee."""
    logger.info("Getting pay slips by employee")
    
    result = await _make_api_request("GET", "v1/pay-slips/employee", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _get_current_employee_account_impl(user_token: str) -> str:
    """Internal implementation for getting current authenticated employee account data."""
    logger.info("Getting current employee account data")
    
    result = await _make_api_request("GET", "v1/employees/get-account", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


# Pay Slip Tools
async def _get_pay_slip_by_id_impl(pay_slip_id: int, user_token: str) -> str:
    """Internal implementation for getting a pay slip by ID."""
    logger.info(f"Getting pay slip by ID: {pay_slip_id}")
    
    result = await _make_api_request("GET", f"v1/pay-slips/{pay_slip_id}", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _get_all_pay_slips_impl(
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for getting all pay slips."""
    logger.info(f"Getting all pay slips - page: {page}, size: {size}")
    
    params = {"page": page, "size": size}
    
    result = await _make_api_request("GET", "v1/pay-slips", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


async def _search_pay_slips_impl(
    year_month: Optional[str] = None,
    employee_name: Optional[str] = None,
    employee_email: Optional[str] = None,
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for searching pay slips."""
    logger.info(f"Searching pay slips - year_month: {year_month}, employee_name: {employee_name}")
    
    params = {"page": page, "size": size}
    if year_month:
        params["yearMonth"] = year_month
    if employee_name:
        params["employeeName"] = employee_name
    if employee_email:
        params["employeeEmail"] = employee_email
    
    result = await _make_api_request("GET", "v1/pay-slips/search", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


async def _get_pay_slips_by_year_month_impl(
    year_month: str,
    employee_name: Optional[str] = None,
    employee_email: Optional[str] = None,
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for getting pay slips by year-month."""
    logger.info(f"Getting pay slips for year-month: {year_month}")
    
    params = {"page": page, "size": size}
    if employee_name:
        params["employeeName"] = employee_name
    if employee_email:
        params["employeeEmail"] = employee_email
    
    result = await _make_api_request("GET", f"v1/pay-slips/year-month/{year_month}", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


async def _get_total_payments_by_month_impl(
    year_month: Optional[str] = None,
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for getting total payments by month (KPI)."""
    logger.info(f"Getting total payments by month - year_month: {year_month}")
    
    params = {"page": page, "size": size}
    if year_month:
        params["yearMonth"] = year_month
    
    result = await _make_api_request("GET", "v1/pay-slips/totals-by-month", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


# Vacation Request Tools
async def _get_vacation_request_by_id_impl(vacation_request_id: int, user_token: str) -> str:
    """Internal implementation for getting a vacation request by ID."""
    logger.info(f"Getting vacation request by ID: {vacation_request_id}")
    
    result = await _make_api_request("GET", f"v1/vacation-requests/{vacation_request_id}", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _search_vacation_requests_impl(
    vacation_type: Optional[str] = None,
    period: Optional[str] = None,
    status: Optional[str] = None,
    employee_name: Optional[str] = None,
    employee_email: Optional[str] = None,
    employee_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for searching vacation requests (all employees)."""
    logger.info(f"Searching vacation requests - type: {vacation_type}, employee_id: {employee_id}")
    
    params = {"page": page, "size": size}
    if vacation_type:
        params["type"] = vacation_type
    if period:
        params["period"] = period
    if status:
        params["status"] = status
    if employee_name:
        params["employeeName"] = employee_name
    if employee_email:
        params["employeeEmail"] = employee_email
    if employee_id:
        params["employeeId"] = employee_id
    if start_date:
        params["startDate"] = start_date
    if end_date:
        params["endDate"] = end_date
    
    result = await _make_api_request("GET", "v1/vacation-requests/search", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


async def _get_vacation_request_history_by_employee_id_impl(
    employee_id: int,
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for getting vacation request history by employee ID."""
    logger.info(f"Getting vacation request history for employee ID: {employee_id}")
    
    params = {"page": page, "size": size}
    
    result = await _make_api_request("GET", f"v1/vacation-requests/history/{employee_id}", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


# Employee Tools
async def _get_employee_by_id_impl(employee_id: int, user_token: str) -> str:
    """Internal implementation for getting an employee by ID."""
    logger.info(f"Getting employee by ID: {employee_id}")
    
    result = await _make_api_request("GET", f"v1/employees/{employee_id}", user_token=user_token)
    return json.dumps(result, ensure_ascii=False)


async def _get_all_employees_impl(
    page: int = 0,
    size: int = 20,
    user_token: Optional[str] = None
) -> str:
    """Internal implementation for getting all employees."""
    logger.info(f"Getting all employees - page: {page}, size: {size}")
    
    params = {"page": page, "size": size}
    
    result = await _make_api_request("GET", "v1/employees", user_token=user_token, params=params)
    return json.dumps(result, ensure_ascii=False)


def get_hr_tools(user_token: Optional[str] = None) -> List:
    """Get all HR tools for the agent.
    
    Args:
        user_token: Optional user token to inject into tools.
                    If provided, tools won't require user_token as a parameter.
                    If not provided, tools will require user_token as a parameter.
    
    Returns:
        List of HR tools
    """
    if user_token:
        # Create tools with token pre-injected
        from functools import partial
        
        @tool
        async def get_general_request_history() -> str:
            """Get general request history for current employee.
            
            Returns:
                JSON string with general request history for current employee
            """
            return await _get_general_request_history_impl(user_token)
        
        @tool
        async def get_vacation_request_history() -> str:
            """Get vacation request history for current employee.
            
            Returns:
                JSON string with vacation request history for current employee
            """
            return await _get_vacation_request_history_impl(user_token)
        
        @tool
        async def get_general_request_categories() -> str:
            """Get active general request categories with their subcategories (helps in general request creation by providing category and subcategory ids).
            
            Returns:
                JSON string with active categories and subcategories
            """
            return await _get_general_request_categories_impl(user_token)
        
        @tool
        async def request_cancel_vacation_request(vacation_request_id: int) -> str:
            """Request cancellation of a vacation request.
            
            Args:
                vacation_request_id: ID of the vacation request to cancel (required)
            
            Returns:
                JSON string with cancellation result
            """
            return await _request_cancel_vacation_request_impl(vacation_request_id, user_token)
        
        @tool
        async def create_vacation_request(
            start_date: str,
            end_date: str,
            vacation_type: str,
            vacation_period: str,
            note: Optional[str] = None
        ) -> str:
            """Create a new vacation request.
            
            Args:
                start_date: Start date in YYYY-MM-DD format (required)
                end_date: End date in YYYY-MM-DD format (required)
                vacation_type: Type of vacation - ANNUAL, SICK, MATERNITY, or REMOTELY (required)
                vacation_period: Period type - FULL_DAY, HALF_DAY, or PERIOD (required)
                note: Optional note/description
            
            Returns:
                JSON string with created vacation request
            """
            return await _create_vacation_request_impl(
                start_date, end_date, vacation_type, vacation_period, note, user_token
            )
        
        @tool
        async def create_general_request(
            note: str,
            general_request_category_id: int,
            general_request_sub_category_ids: List[int]
        ) -> str:
            """Create a new general request.
            
            Args:
                note: Request note/description (required)
                general_request_category_id: ID of the general request category (required)
                general_request_sub_category_ids: List of subcategory IDs (required)
            
            Returns:
                JSON string with created general request(s)
            """
            return await _create_general_request_impl(
                note, general_request_category_id, general_request_sub_category_ids, user_token
            )
        
        @tool
        async def get_company_policies(active: bool = True) -> str:
            """Get company policies (default: only active policies).
            
            Args:
                active: If true, return only active policies; if false, return inactive/all depending on backend behavior.
            
            Returns:
                JSON string with company policies
            """
            return await _get_company_policies_impl(active=active, user_token=user_token)
        
        @tool
        async def get_pay_slips_by_employee() -> str:
            """Get pay slips for the authenticated employee.
            
            Returns:
                JSON string with list of pay slips for the employee
            """
            return await _get_pay_slips_by_employee_impl(user_token)
        
        @tool
        async def get_current_employee_account() -> str:
            """Get current authenticated employee's account data including personal information, salary, vacation balance, role, manager, etc.
            Use this when user asks about their own information like 'my name', 'my salary', 'my vacation balance', 'who is my manager', etc.
            Note: Returns null if called by admin user.
            
            Returns:
                JSON string with complete employee account details
            """
            return await _get_current_employee_account_impl(user_token)
        
        @tool
        async def get_pay_slip_by_id(pay_slip_id: int) -> str:
            """Get a pay slip by its ID.
            
            Args:
                pay_slip_id: ID of the pay slip (required)
            
            Returns:
                JSON string with pay slip details
            """
            return await _get_pay_slip_by_id_impl(pay_slip_id, user_token)
        
        @tool
        async def get_all_pay_slips(
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get all pay slips with pagination (helps in analyzing pay slips across all employees).
            
            Args:
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with paginated list of all pay slips
            """
            return await _get_all_pay_slips_impl(page, size, user_token)
        
        @tool
        async def search_pay_slips(
            year_month: Optional[str] = None,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get pay slips with filters.
            
            Args:
                year_month: Year and month filter (e.g., "Mar 2025")
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with filtered pay slips
            """
            return await _search_pay_slips_impl(year_month, employee_name, employee_email, page, size, user_token)
        
        @tool
        async def get_pay_slips_by_year_month(
            year_month: str,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get pay slips for a specific year and month.
            
            Args:
                year_month: Year and month (e.g., "Mar 2025") (required)
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with pay slips for the specified month
            """
            return await _get_pay_slips_by_year_month_impl(year_month, employee_name, employee_email, page, size, user_token)
        
        @tool
        async def get_total_payments_by_month(
            year_month: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get total payments aggregated by month (KPI/metrics).
            
            Args:
                year_month: Filter by specific year and month (e.g., "Mar 2025")
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with total payment metrics by month
            """
            return await _get_total_payments_by_month_impl(year_month, page, size, user_token)
        
        # Vacation Request Tools
        @tool
        async def get_vacation_request_by_id(vacation_request_id: int) -> str:
            """Get a vacation request by its ID.
            
            Args:
                vacation_request_id: ID of the vacation request (required)
            
            Returns:
                JSON string with vacation request details
            """
            return await _get_vacation_request_by_id_impl(vacation_request_id, user_token)
        
        @tool
        async def search_vacation_requests(
            vacation_type: Optional[str] = None,
            period: Optional[str] = None,
            status: Optional[str] = None,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            employee_id: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get vacation requests across all company employees .
            
            Args:
                vacation_type: Filter by type (ANNUAL, SICK, MATERNITY, etc.)
                period: Filter by period (FULL_DAY, HALF_DAY, PERIOD)
                status: Filter by status (PENDING, APPROVED, REJECTED, etc.)
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                employee_id: Filter by employee ID
                start_date: Filter by start date (YYYY-MM-DD)
                end_date: Filter by end date (YYYY-MM-DD)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with filtered vacation requests from all employees
            """
            return await _search_vacation_requests_impl(
                vacation_type, period, status, employee_name, employee_email,
                employee_id, start_date, end_date, page, size, user_token
            )
        
        @tool
        async def get_vacation_request_history_by_employee_id(
            employee_id: int,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get vacation request history for a specific employee.
            
            Args:
                employee_id: ID of the employee (required)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with vacation request history for the employee
            """
            return await _get_vacation_request_history_by_employee_id_impl(employee_id, page, size, user_token)
        
        # Employee Tools
        @tool
        async def get_employee_by_id(employee_id: int) -> str:
            """Get an employee by their ID.
            
            Args:
                employee_id: ID of the employee (required)
            
            Returns:
                JSON string with employee details including salary, vacation balance, etc.
            """
            return await _get_employee_by_id_impl(employee_id, user_token)
        
        @tool
        async def get_all_employees(
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get all employees with pagination.
            
            Args:
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with paginated list of all employees including their salaries and vacation balances
            """
            return await _get_all_employees_impl(page, size, user_token)
        
        return [
            get_general_request_history,
            get_vacation_request_history,
            get_general_request_categories,
            request_cancel_vacation_request,
            create_vacation_request,
            create_general_request,
            get_company_policies,
            get_pay_slips_by_employee,
            get_current_employee_account,
            # Pay Slip Tools
            get_pay_slip_by_id,
            get_all_pay_slips,
            search_pay_slips,
            get_pay_slips_by_year_month,
            get_total_payments_by_month,
            # Vacation Request Tools
            get_vacation_request_by_id,
            search_vacation_requests,
            get_vacation_request_history_by_employee_id,
            # Employee Tools
            get_employee_by_id,
            get_all_employees,
        ]
    else:
        # Return tools that require user_token as a parameter
        @tool
        async def get_general_request_history(user_token: str) -> str:
            """Get general request history.
            
            Args:
                user_token: User authentication token (required)
            
            Returns:
                JSON string with general request history
            """
            return await _get_general_request_history_impl(user_token)
        
        @tool
        async def get_vacation_request_history(user_token: str) -> str:
            """Get vacation request history for the authenticated current employee.
            
            Args:
                user_token: User authentication token (required)
            
            Returns:
                JSON string with vacation request history
            """
            return await _get_vacation_request_history_impl(user_token)
        
        @tool
        async def get_general_request_categories(user_token: str) -> str:
            """Get active general request categories with their subcategories.
            
            Args:
                user_token: User authentication token (required)
            
            Returns:
                JSON string with active categories and subcategories
            """
            return await _get_general_request_categories_impl(user_token)
        
        @tool
        async def request_cancel_vacation_request(vacation_request_id: int, user_token: str) -> str:
            """Request cancellation of a vacation request.
            
            Args:
                vacation_request_id: ID of the vacation request to cancel (required)
                user_token: User authentication token (required)
            
            Returns:
                JSON string with cancellation result
            """
            return await _request_cancel_vacation_request_impl(vacation_request_id, user_token)
        
        @tool
        async def create_vacation_request(
            start_date: str,
            end_date: str,
            vacation_type: str,
            vacation_period: str,
            user_token: str,
            note: Optional[str] = None
        ) -> str:
            """Create a new vacation request.
            
            Args:
                start_date: Start date in YYYY-MM-DD format (required)
                end_date: End date in YYYY-MM-DD format (required)
                vacation_type: Type of vacation - ANNUAL, SICK, MATERNITY, FORCED_VACATION, HOLIDAY, or REMOTELY (required)
                vacation_period: Period type - FULL_DAY, HALF_DAY, or PERIOD (required)
                user_token: User authentication token (required)
                note: Optional note/description
            
            Returns:
                JSON string with created vacation request
            """
            return await _create_vacation_request_impl(
                start_date, end_date, vacation_type, vacation_period, note, user_token
            )
        
        @tool
        async def create_general_request(
            note: str,
            general_request_category_id: int,
            general_request_sub_category_ids: List[int],
            user_token: str
        ) -> str:
            """Create a new general request.
            
            Args:
                note: Request note/description (required)
                general_request_category_id: ID of the general request category (required)
                general_request_sub_category_ids: List of subcategory IDs (required)
                user_token: User authentication token (required)
            
            Returns:
                JSON string with created general request(s)
            """
            return await _create_general_request_impl(
                note, general_request_category_id, general_request_sub_category_ids, user_token
            )
        
        @tool
        async def get_company_policies(
            user_token: str,
            active: bool = True,
        ) -> str:
            """Get company policies (default: only active policies).
            
            Args:
                user_token: User authentication token (required)
                active: If true, return only active policies; if false, return inactive/all depending on backend behavior.
            
            Returns:
                JSON string with company policies
            """
            return await _get_company_policies_impl(active=active, user_token=user_token)
        
        @tool
        async def get_pay_slips_by_employee(user_token: str) -> str:
            """Get pay slips for the authenticated current employee.
            
            Args:
                user_token: User authentication token (required)
            
            Returns:
                JSON string with list of pay slips for the employee
            """
            return await _get_pay_slips_by_employee_impl(user_token)
        
        @tool
        async def get_current_employee_account(user_token: str) -> str:
            """Get current authenticated employee's account data including personal information, salary, vacation balance, role, manager, etc.
            Use this when user asks about their own information like 'my name', 'my salary', 'my vacation balance', 'who is my manager', etc.
            Note: Returns null if called by admin user.
            
            Args:
                user_token: User authentication token (required)
            
            Returns:
                JSON string with complete employee account details
            """
            return await _get_current_employee_account_impl(user_token)
        
        # Pay Slip Tools
        @tool
        async def get_pay_slip_by_id(pay_slip_id: int, user_token: str) -> str:
            """Get a pay slip by its ID.
            
            Args:
                pay_slip_id: ID of the pay slip (required)
                user_token: User authentication token (required)
            
            Returns:
                JSON string with pay slip details
            """
            return await _get_pay_slip_by_id_impl(pay_slip_id, user_token)
        
        @tool
        async def get_all_pay_slips(
            user_token: str,
            page: int = 0,
            size: int = 20,
            sort: Optional[str] = None
        ) -> str:
            """Get all pay slips with pagination.
            
            Args:
                user_token: User authentication token (required)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
                sort: Sorting criteria in format: property,(asc|desc)
            
            Returns:
                JSON string with paginated list of all pay slips
            """
            return await _get_all_pay_slips_impl(page, size, sort, user_token)
        
        @tool
        async def search_pay_slips(
            user_token: str,
            year_month: Optional[str] = None,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Search pay slips with filters.
            
            Args:
                user_token: User authentication token (required)
                year_month: Year and month filter (e.g., "Mar 2025")
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with filtered pay slips
            """
            return await _search_pay_slips_impl(year_month, employee_name, employee_email, page, size, user_token)
        
        @tool
        async def get_pay_slips_by_year_month(
            year_month: str,
            user_token: str,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get pay slips for a specific year and month.
            
            Args:
                year_month: Year and month (e.g., "Mar 2025") (required)
                user_token: User authentication token (required)
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with pay slips for the specified month
            """
            return await _get_pay_slips_by_year_month_impl(year_month, employee_name, employee_email, page, size, user_token)
        
        @tool
        async def get_total_payments_by_month(
            user_token: str,
            year_month: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get total payments aggregated by month (KPI/metrics).
            
            Args:
                user_token: User authentication token (required)
                year_month: Filter by specific year and month (e.g., "Mar 2025")
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with total payment metrics by month
            """
            return await _get_total_payments_by_month_impl(year_month, page, size, user_token)
        
        # Vacation Request Tools
        @tool
        async def get_vacation_request_by_id(vacation_request_id: int, user_token: str) -> str:
            """Get a vacation request by its ID.
            
            Args:
                vacation_request_id: ID of the vacation request (required)
                user_token: User authentication token (required)
            
            Returns:
                JSON string with vacation request details
            """
            return await _get_vacation_request_by_id_impl(vacation_request_id, user_token)
        
        @tool
        async def search_vacation_requests(
            user_token: str,
            vacation_type: Optional[str] = None,
            period: Optional[str] = None,
            status: Optional[str] = None,
            employee_name: Optional[str] = None,
            employee_email: Optional[str] = None,
            employee_id: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Search vacation requests across all employees with filters use with no filters to get all company vacation requests.
            
            Args:
                user_token: User authentication token (required)
                vacation_type: Filter by type (ANNUAL, SICK, MATERNITY, etc.)
                period: Filter by period (FULL_DAY, HALF_DAY, PERIOD)
                status: Filter by status (PENDING, APPROVED, REJECTED, etc.)
                employee_name: Filter by employee name
                employee_email: Filter by employee email
                employee_id: Filter by employee ID
                start_date: Filter by start date (YYYY-MM-DD)
                end_date: Filter by end date (YYYY-MM-DD)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with filtered vacation requests from all employees
            """
            return await _search_vacation_requests_impl(
                vacation_type, period, status, employee_name, employee_email,
                employee_id, start_date, end_date, page, size, user_token
            )
        
        @tool
        async def get_vacation_request_history_by_employee_id(
            employee_id: int,
            user_token: str,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get vacation request history for a specific employee.
            
            Args:
                employee_id: ID of the employee (required)
                user_token: User authentication token (required)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with vacation request history for the employee
            """
            return await _get_vacation_request_history_by_employee_id_impl(employee_id, page, size, user_token)
        
        # Employee Tools
        @tool
        async def get_employee_by_id(employee_id: int, user_token: str) -> str:
            """Get an employee by their ID.
            
            Args:
                employee_id: ID of the employee (required)
                user_token: User authentication token (required)
            
            Returns:
                JSON string with employee details including salary, vacation balance, etc.
            """
            return await _get_employee_by_id_impl(employee_id, user_token)
        
        @tool
        async def get_all_employees(
            user_token: str,
            page: int = 0,
            size: int = 20,
        ) -> str:
            """Get all employees with pagination.
            
            Args:
                user_token: User authentication token (required)
                page: Page number (0-based, default: 0)
                size: Page size (default: 20)
            
            Returns:
                JSON string with paginated list of all employees including their salaries and vacation balances
            """
            return await _get_all_employees_impl(page, size, user_token)
        
        return [
            get_general_request_history,
            get_vacation_request_history,
            get_general_request_categories,
            request_cancel_vacation_request,
            create_vacation_request,
            create_general_request,
            get_company_policies,
            get_pay_slips_by_employee,
            get_current_employee_account,
            # Pay Slip Tools
            get_pay_slip_by_id,
            get_all_pay_slips,
            search_pay_slips,
            get_pay_slips_by_year_month,
            get_total_payments_by_month,
            # Vacation Request Tools
            get_vacation_request_by_id,
            search_vacation_requests,
            get_vacation_request_history_by_employee_id,
            # Employee Tools
            get_employee_by_id,
            get_all_employees,
        ]

