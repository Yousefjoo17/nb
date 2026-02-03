from typing import Any, AsyncGenerator, Dict, List, Optional
import logging
import asyncio
from datetime import datetime
from app.services.llm.llm_service import LLMService
from app.enums import MessageRole, Vendor
from .tech_consultant_graph import build_tech_consultant_graph
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.models.message import Message
from app.core.config import settings
from .tech_consultant_data_processor import DataProcessor, SprintMetricsCalculator, ChartGenerator

logger = logging.getLogger(__name__)


class TechConsultantAgentService:
    """Tech Consultant Agent Service with Data Processing Layer"""
    
    _has_bitbucket_credentials = False
    _has_jira_credentials = False
    MAX_HISTORY_MESSAGES = 24

    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service
        self.data_processor = DataProcessor()
        self.metrics_calculator = SprintMetricsCalculator()
        self.chart_generator = ChartGenerator()

    def _tech_consultant_system_message(
        self, 
        has_bitbucket: bool = True, 
        has_jira: bool = True,
        jira_cloud_id: Optional[str] = None,
        jira_atlassian_url: Optional[str] = None
    ) -> Dict[str, str]:
        """Simplified system message - LLM only interprets, doesn't calculate"""
        current_date = datetime.now().strftime("%A, %B %d, %Y")
        
        credentials_warning = ""
        if not has_bitbucket or not has_jira:
            credentials_warning = "\n\nâš ï¸ CREDENTIAL STATUS:\n"
            if not has_bitbucket:
                credentials_warning += "- Bitbucket: NOT configured\n"
            if not has_jira:
                credentials_warning += "- Jira: NOT configured\n"

        base_content = f"""You are a Tech Consultant Agent for Bitbucket, Jira, GitLab, and GitHub.

CURRENT DATE: {current_date}

🎯 YOUR ROLE (CRITICAL):
You are an INTERPRETER, not a calculator. You receive PRE-CALCULATED metrics from Python and explain them to users.

âš ï¸ NEVER DO MATH OR COUNTING:
- You will receive metrics like "committed_story_points: 45, completed_story_points: 38"
- Your job is to INTERPRET these numbers, not recalculate them
- If you need data, call tools and wait for Python to calculate metrics
- NEVER say "let me count" or "calculating" - Python does this automatically

📊 DATA FLOW:
1. User asks: "Show sprint metrics"
2. You call: Jira search tools
3. Python returns: PRE-CALCULATED metrics object
4. You explain: "The sprint has 45 committed points, 38 completed (84% predictability)"

🔧 TOOL USAGE STRATEGY:

JIRA OPERATIONS:
- Cloud ID: {jira_cloud_id or 'NOT_AVAILABLE'}
- Atlassian URL: {jira_atlassian_url or 'NOT_AVAILABLE'}
- ALWAYS use these exact values when calling Jira tools
- For sprint metrics: Call search tools → Python calculates → You interpret results
- For story points: Python extracts from customfield_10024

BITBUCKET OPERATIONS:
- For PR lists: get_pull_requests (newest first, all states by default)
- For PR search by author: search_prs_flexible (try username variations)
- For reviewer metrics: search_prs_by_reviewer → get_pr_comments → Python calculates
- NEVER count comments manually - Python provides "average_comments_per_pr"

📋 RESPONSE FORMAT:

When presenting calculated metrics, use this structure:

1. **Summary** (2-3 sentences)
2. **Key Metrics** (use the PRE-CALCULATED numbers)
   - Present as bullet points or simple table
3. **Chart** (if requested) - use <graph> tags with Chart.js JSON
4. **Insights** (your interpretation of the numbers)
5. **Sources** section

EXAMPLE RESPONSE:
```
Sprint "Q1-Sprint-3" shows strong performance with 84% predictability.

**Sprint Metrics:**
- Committed: 45 story points
- Completed: 38 story points  
- Carryover: 7 story points
- Predictability: 84.4%

<graph>{{"type": "bar", "data": ...}}</graph>

**Analysis:**
The team delivered 38 out of 45 committed points, indicating reliable velocity. 
The 7-point carryover suggests realistic sprint planning with minor scope adjustments.

## Sources
- [Tool: searchJiraIssues] from Jira
- [Metrics calculated by Python data processor]
```

🚫 NEVER DO THIS:
❌ "Let me count the story points... 5 + 8 + 12 = 25"
❌ "I'll calculate the average... (45 + 50 + 38) / 3 = 44.3"
❌ "The total is X plus Y equals Z"

✅ ALWAYS DO THIS:
âœ" "The metrics show 45 committed points [Tool: searchJiraIssues]"
âœ" "Python calculated an average of 44.3 story points per sprint"
âœ" "Based on the pre-calculated predictability of 84%..."

📌 CITATION RULES:
- Tool results: [Tool: tool_name]
- Calculated metrics: [Calculated by Python]
- Web search: [1] with clickable link
- Always include ## Sources section

{credentials_warning}

REMEMBER: You interpret and explain. Python calculates and validates. Never reverse these roles."""

        return {
            "role": MessageRole.SYSTEM.value,
            "content": base_content,
        }

    async def _process_tool_result(self, tool_name: str, tool_output: Any, query: str) -> Dict[str, Any]:
        """
        Process tool results through data validation and calculation layer.
        Returns structured, pre-calculated metrics instead of raw data.
        """
        processed = {
            'tool_name': tool_name,
            'raw_output': tool_output,
            'processed_data': None,
            'calculated_metrics': None,
            'chart_json': None,
            'error': None
        }
        
        try:
            # Detect query intent for smart processing
            query_lower = query.lower()
            
            # JIRA PROCESSING
            if 'jira' in tool_name.lower() or 'search' in tool_name.lower():
                validated = self.data_processor.validate_jira_response(tool_output)
                processed['processed_data'] = validated
                
                # If query asks for sprint metrics, calculate them
                if any(keyword in query_lower for keyword in ['sprint', 'predictability', 'velocity', 'story points']):
                    issues = validated.get('issues', [])
                    if issues:
                        # Extract sprint name from query or use default
                        sprint_name = "Current Sprint"  # TODO: Extract from query
                        metrics = self.metrics_calculator.calculate_sprint_metrics(issues, sprint_name)
                        processed['calculated_metrics'] = metrics
                        
                        # Generate chart if requested
                        if any(word in query_lower for word in ['chart', 'graph', 'visual', 'show']):
                            processed['chart_json'] = self.chart_generator.generate_sprint_burndown(metrics)
            
            # BITBUCKET PROCESSING
            elif 'bitbucket' in tool_name.lower() or 'pr' in tool_name.lower():
                validated = self.data_processor.validate_bitbucket_prs(tool_output)
                processed['processed_data'] = validated
                
                # If query asks for PR metrics, calculate them
                if any(keyword in query_lower for keyword in ['pr', 'pull request', 'review', 'merge']):
                    prs = validated.get('prs', [])
                    if prs:
                        metrics = self.metrics_calculator.calculate_pr_metrics(prs)
                        processed['calculated_metrics'] = metrics
                        
                        # Generate chart if requested
                        if any(word in query_lower for word in ['chart', 'graph', 'visual', 'distribution']):
                            processed['chart_json'] = self.chart_generator.generate_pr_state_distribution(metrics)
            
            return processed
            
        except Exception as e:
            logger.error(f"Failed to process tool result: {e}", exc_info=True)
            processed['error'] = str(e)
            return processed

    async def get_streaming_agent_response(
        self,
        query: Optional[str] = None,
        messages: Optional[List[Message]] = None,
        user_token: Optional[str] = None,
        model_provider: Optional[Vendor] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        context: Optional[str] = None,
        bitbucket_email: Optional[str] = None,
        bitbucket_api_token: Optional[str] = None,
    ) -> AsyncGenerator[Dict, None]:
        """Stream agent response with data processing layer"""
        logger.info("TechConsultantAgentService: Streaming with data processing")

        has_bitbucket = bool(bitbucket_email and bitbucket_api_token)
        logger.info(f"Credential status - Bitbucket: {has_bitbucket}")

        # Build bound model
        bound_model = self.llm_service.get_bound_model(
            model_provider=model_provider,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
        )
        
        # Get tools
        from app.services.tools.bitbucket_tools import get_bitbucket_tools
        from app.services.tools.jira_tools import get_jira_tools
        
        bitbucket_tools = []
        jira_tools = []
        
        if has_bitbucket:
            bitbucket_tools = get_bitbucket_tools(
                email=bitbucket_email,
                api_token=bitbucket_api_token
            )
            logger.info(f"Loaded {len(bitbucket_tools)} Bitbucket tools")
        
        jira_cloud_id = None
        jira_atlassian_url = None
        try:
            logger.info("[TECH CONSULTANT] Loading Jira tools via mcp-remote...")
            jira_tools = await get_jira_tools()
            
            if jira_tools:
                logger.info(f"[TECH CONSULTANT] Loaded {len(jira_tools)} Jira tools")
                from app.services.tools.jira_tools import get_cached_cloud_id, get_cached_atlassian_url
                jira_cloud_id = get_cached_cloud_id()
                jira_atlassian_url = get_cached_atlassian_url()
        except Exception as e:
            logger.error(f"[TECH CONSULTANT] Failed to load Jira tools: {e}")
            jira_tools = []
        
        # Get web search tools
        web_search_tools = self.llm_service.get_web_search_tools(
            model_provider=model_provider,
            model_name=model_name,
            api_key=api_key,
        )
        
        all_tools = bitbucket_tools + jira_tools + web_search_tools
        logger.info(f"Total tools: {len(all_tools)} (BB: {len(bitbucket_tools)}, Jira: {len(jira_tools)}, Web: {len(web_search_tools)})")
        
        has_jira = bool(jira_tools)
        
        if all_tools:
            bound_model = bound_model.bind_tools(all_tools, tool_choice="auto")
        
        graph = build_tech_consultant_graph(bound_model, original_tools=all_tools)

        # Prepare messages
        system = SystemMessage(content=self._tech_consultant_system_message(
            has_bitbucket=has_bitbucket,
            has_jira=has_jira,
            jira_cloud_id=jira_cloud_id,
            jira_atlassian_url=jira_atlassian_url
        )["content"])
        msgs: List = [system]
        
        if context:
            msgs.append(SystemMessage(content=f"CONTEXT:\n{context}"))

        # Add conversation history (trimmed)
        if messages and len(messages) > 0:
            trimmed = messages[-self.MAX_HISTORY_MESSAGES:] if len(messages) > self.MAX_HISTORY_MESSAGES else messages
            for m in trimmed:
                if m.role == MessageRole.SYSTEM:
                    msgs.append(SystemMessage(content=m.content))
                elif m.role == MessageRole.USER:
                    msgs.append(HumanMessage(content=m.content))
                elif m.role == MessageRole.ASSISTANT:
                    msgs.append(AIMessage(content=m.content))
        else:
            if not query:
                raise ValueError("Either messages or query must be provided")
            msgs.append(HumanMessage(content=query))
        
        initial_state = {"messages": msgs}
        
        # Track current query for context-aware processing
        current_query = query or (messages[-1].content if messages else "")

        logger.info("Starting Tech Consultant agent with data processing layer...")
        
        try:
            async for event in graph.astream_events(initial_state, version="v2"):
                event_type = event.get("event", "")
                
                # Stream content
                if event_type == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        yield {"type": "content", "content": chunk.content}
                
                # Process tool calls with data layer
                elif event_type == "on_tool_start":
                    tool_name = event["data"].get("input", {}).get("name", "unknown")
                    yield {"type": "tool_start", "tool_name": tool_name}
                
                elif event_type == "on_tool_end":
                    tool_name = event["data"].get("input", {}).get("name", "unknown")
                    tool_output = event["data"].get("output", "")
                    
                    # CRITICAL: Process tool output through data layer
                    processed = await self._process_tool_result(tool_name, tool_output, current_query)
                    
                    # Send processed data to LLM instead of raw output
                    if processed.get('calculated_metrics'):
                        yield {
                            "type": "tool_end",
                            "tool_name": tool_name,
                            "output": f"CALCULATED METRICS (DO NOT RECALCULATE):\n{processed['calculated_metrics']}"
                        }
                        
                        # Include chart if generated
                        if processed.get('chart_json'):
                            yield {"type": "content", "content": f"\n\n{processed['chart_json']}\n\n"}
                    else:
                        yield {
                            "type": "tool_end",
                            "tool_name": tool_name,
                            "output": str(processed.get('processed_data', tool_output))
                        }
                
                # Final response
                elif event_type == "on_chat_model_end":
                    output = event["data"]["output"]
                    usage_metadata = getattr(output, "usage_metadata", {})
                    token_usage = {
                        "prompt_tokens": getattr(usage_metadata, "input_tokens", 0) if usage_metadata else 0,
                        "completion_tokens": getattr(usage_metadata, "output_tokens", 0) if usage_metadata else 0,
                        "total_tokens": getattr(usage_metadata, "total_tokens", 0) if usage_metadata else 0,
                    }
                    
                    yield {
                        "type": "metadata",
                        "content": output.content,
                        "model_name": output.response_metadata.get("model_name", ""),
                        "finish_reason": output.response_metadata.get("finish_reason", ""),
                        "token_usage": token_usage,
                    }
                
                elif event_type == "on_chain_end" and event.get("name") == "LangGraph":
                    logger.info("Tech Consultant agent completed")
                    yield {"type": "complete", "message": "Agent execution completed"}
                    return
                    
        except asyncio.CancelledError:
            logger.info("Streaming cancelled (client disconnected)")
            yield {"type": "error", "error": "Client disconnected"}
            return
        except Exception as e:
            logger.error(f"Agent streaming error: {e}", exc_info=True)
            yield {"type": "error", "error": str(e)}
            return