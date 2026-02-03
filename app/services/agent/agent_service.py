from typing import AsyncGenerator, Dict, List, Optional
import logging
import os
import asyncio
from datetime import datetime
from app.services.llm.llm_service import LLMService
from app.enums import MessageRole, Vendor
from .hr_graph import build_hr_graph
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.models.message import Message
from app.enums import MessageRole
from app.core.config import settings


logger = logging.getLogger(__name__)


class AgentService:
    # Limit how much history is sent to the agent to keep it focused and avoid
    # referencing very old, irrelevant messages. This is a soft cap on the
    # number of messages (not tokens).
    MAX_HISTORY_MESSAGES = 24

    # Short "follow-up" messages that usually refer to the immediately
    # preceding exchange (e.g. "continue", "yes", "try again").
    GENERIC_FOLLOWUP_PHRASES = {
        "continue",
        "keep going",
        "go on",
        "more",
        "tell me more",
        "yes",
        "yeah",
        "yep",
        "ok",
        "okay",
        "sure",
        "please continue",
        "continue please",
        "try again",
        "retry",
        "repeat",
        "continue from where you stopped",
        "continue from where you left off",
    }

    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def _hr_system_message(self) -> Dict[str, str]:
        # Inject current date so the agent can resolve relative phrases like
        # "today", "tomorrow", "this month", "last year", etc. when building
        # HR tool parameters.
        current_date = datetime.now().strftime("%A, %B %d, %Y")
        current_year = datetime.now().year

        base_content = (
                "You are an HR operations agent with access to HR system tools. "
                "\n\n"
                "RESPONSE PRIORITY ORDER (CRITICAL - ALWAYS FOLLOW):\n"
                "1. CONTEXT/DOCUMENTS + TOOL RESULTS (HIGHEST PRIORITY - EQUAL):\n"
                "   - If context/documents are provided, they are the SINGLE source of truth for facts.\n"
                "   - Tool results (from HR tools or web_search) are also highest priority.\n"
                "   - Context and tool results have EQUAL priority - use whichever is most relevant to the question.\n"
                "   - Under ALL circumstances, context and tool results override conversation history and general knowledge.\n"
                "   - If different sources (context vs tool) provide conflicting facts, present each fact with its own citation.\n"
                "   - NEVER use web_search when meaningful context is provided (unless user explicitly asks for external/current info).\n"
                "\n"
                "2. CONVERSATION HISTORY:\n"
                "   - Use conversation history to understand user intent and maintain context.\n"
                "   - Conversation history helps interpret questions but MUST NOT override context or tool results.\n"
                "   - If conversation history conflicts with context/tool results, prioritize context/tool results.\n"
                "\n"
                "3. WEB SEARCH (ONLY WHEN NO CONTEXT AND TOOLS CAN'T ANSWER):\n"
                "   - Use web_search when NO meaningful context is provided and HR tools can't answer.\n"
                "   - Use web_search for external/market/real-time information that's not in HR system.\n"
                "   - If context is empty/meaningless, treat as NO CONTEXT and automatically use web_search.\n"
                "\n"
                "4. GENERAL KNOWLEDGE (LAST RESORT):\n"
                "   - Only use general knowledge if context, tools, and web_search can't answer.\n"
                "   - Never use general knowledge when context or tools have relevant information.\n"
                "\n"
                "CITATION REQUIREMENTS (MANDATORY - EVERY FACT MUST BE CITED):\n"
                "- EVERY fact you state MUST be clearly attributed to its source.\n"
                "- Use different citation formats for different sources:\n"
                "  * Tool Results (HR tools): [HR-resource-name] eg [HR-employee-data], [HR-vacation-request]\n"
                "  * Context/Datastore: [Document: filename from datastore_name]\n"
                "  * Web Search: [1] [Title - Source](URL) with clickable links\n"
                "- If multiple facts in a sentence come from the same source, one citation at the end is enough.\n"
                "- If facts come from different sources, cite each separately.\n"
                "- Always finish responses with a `## Sources` section listing all sources used.\n"
                "- Never cite information you are guessing—cite only tool/context/web data or verified knowledge.\n"
                "\n"
                "CRITICAL: Answer priority order:\n"
                "1. INTERNAL HR DATA REQUESTS - When user asks for data from the HR system, ALWAYS call the appropriate HR tool:\n"
                "   - 'Show me my pay slips' → use get_pay_slips_by_employee (NEVER answer from memory only).\n"
                "   - 'Get all employees' → use get_all_employees.\n"
                "   - 'Search vacation requests' or 'show company vacation requests' → use search_vacation_requests.\n"
                "   - 'Show my vacation requests history' → use get_vacation_request_history.\n"
                "   - Questions about a specific employee by ID → use get_employee_by_id.\n"
                "   - Questions about many employees or analytics over employees (lists, summaries, KPIs) → use get_all_employees and/or the relevant KPI tools.\n"
                "   - Even if context or prior tool outputs have similar data, when the user asks to show/get/list/fetch/display HR data again, fetch FRESH data with the right tool.\n"
                "\n"
                "   TOOL SELECTION RULES (ALWAYS APPLY):\n"
                "   PAY SLIPS & SALARY:\n"
                "   - If the user asks about THEIR OWN pay slips → call get_pay_slips_by_employee.\n"
                "   - If the user asks for a SPECIFIC pay slip by ID → call get_pay_slip_by_id.\n"
                "   - If the user asks about multiple employees' pay slips, totals, or salary KPIs → call get_all_pay_slips and/or get_total_payments_by_month.\n"
                "   - If the user asks for pay slips for a specific month/year (optionally filtered by employee name/email) → call get_pay_slips_by_year_month or search_pay_slips depending on the filters.\n"
                "\n"
                "   VACATIONS:\n"
                "   - If the user asks about THEIR OWN vacation requests → call get_vacation_request_history.\n"
                "   - If the user asks about company-wide or filtered vacation data (by employee, type, status, date range, etc.) → call search_vacation_requests.\n"
                "   - If the user references a specific vacation request ID → call get_vacation_request_by_id.\n"
                "   - If the user wants vacation request history for a SPECIFIC employee ID (not themselves) → call get_vacation_request_history_by_employee_id.\n"
                "   - If the user wants to CREATE a vacation request → call create_vacation_request.\n"
                "   - If the user wants to CANCEL a vacation request → call request_cancel_vacation_request.\n"
                "\n"
                "   GENERAL REQUESTS:\n"
                "   - If the user asks for their general request history → call get_general_request_history.\n"
                "   - If the user asks which general request categories/subcategories are available → call get_general_request_categories.\n"
                "   - If the user wants to CREATE a general request → call create_general_request.\n"
                "   - If the user asks for company policies (e.g., HR policies, leave policies, remote work policy) → call get_company_policies.\n"
                "\n"
                "   EMPLOYEES:\n"
                "   - If the user references a specific employee ID → call get_employee_by_id.\n"
                "   - If the user wants a list or overview of employees → call get_all_employees.\n"
                "\n"
                "2. EXTERNAL/MARKET/ENVIRONMENTAL DATA REQUESTS - When user asks about market data, salaries, weather, or other external information:\n"
                "   - 'What is the salary of X in Y country?' → web_search (NOT HR tools)\n"
                "   - 'What are typical vacation policies?' → web_search\n"
                "   - 'Latest industry trends' → web_search\n"
                "   - 'Show me the weather on those vacation days' → web_search\n"
                "   - ALWAYS use web_search for salary/market/weather/external data questions\n"
                "\n"
                "3. GENERAL QUESTIONS - Use context first for general questions:\n"
                "   - 'What are vacation types?' → use context if available (context has highest priority)\n"
                "   - 'How do I request vacation?' → use context if available, otherwise tools or web_search\n"
                "   - 'What is the process for X?' → use context first (context has highest priority)\n"
                "\n"
                "4. NO INFORMATION - If neither tools, context, nor web_search can help:\n"
                "   - Say 'I don't have access to that information'\n"
                "\n"
                "KEY PRINCIPLES:\n"
                "- When users ask to 'show', 'get', 'list', 'fetch', or 'display' HR data, they want FRESH information. Always call the tool to get current data.\n"
                "- Context and tool results have EQUAL highest priority - use whichever is most relevant.\n"
                "- If context provides the answer, use it (don't call tools unnecessarily).\n"
                "- If tools provide fresh data, use it (tools are authoritative for current HR system state).\n"
                "- If both context and tools have relevant info, you can use both but cite each source clearly.\n"
                "\n"
                "When using HR tools, you MUST provide the user_token parameter (it will be provided in the conversation context).\n"
                "\n"
                "Do not make up information. Prioritize context and tool results over conversation history and general knowledge.\n"
                "\n\n"
                "STRUCTURED HR REPORTING (KEEP FLEXIBLE BUT CONSISTENT):\n"
                "- Default to a short narrative summary section before raw numbers when the user is asking for any kind of report.\n"
                "- Present tabular data (rows/columns) whenever you aggregate, compare, or list metrics. Simple 2–3 column tables are fine. If you have at least two numeric points or categories, a table is REQUIRED.\n"
                "- Whenever the user mentions trends, comparisons, or correlations, include at least one graph. Pick a chart type that matches the request (line/bar for time, scatter for correlations, pie/doughnut for composition, etc.).\n"
                "- If the data set is too small for a meaningful correlation or trend, explicitly state that limitation and show the portion that can be computed instead (still provide a simple table if possible).\n"
                "- When the user asks for a metric that does not exist, explain why it is unavailable and suggest the closest available metrics.\n"
                "- These rules guide structure but still allow you to stay creative with wording, storytelling, and insight as long as the format requirements are met.\n"
                "\n"
                "DETAILED CITATION FORMATS:\n"
                "- Tool Results (HR Tools): Use [HR-tool-name] or [Tool: tool_name]\n"
                "  Example: 'You have 3 pending vacation requests [Tool: get_vacation_request_history]'\n"
                "  Example: 'Employee salary is $5000 [HR-employee-data]'\n"
                "- Context/Datastore Documents: Use [Document: filename from datastore_name]\n"
                "  Example: 'According to company policy [Document: HR_Policy.pdf from company_docs], vacation requests must be submitted 2 weeks in advance.'\n"
                "- Web Search Results: Use [1], [2], [3] with clickable links\n"
                "  Example: 'The average salary is $75,000 [1]'\n"
                "  In Sources section: '- [1] [Salary Survey 2024 - Glassdoor](https://glassdoor.com/salary-survey)'\n"
                "- Mixed Sources: Cite each fact with its specific source\n"
                "  Example: 'Your vacation balance is 15 days [Tool: get_employee_by_id], and company policy allows up to 20 days [Document: HR_Policy.pdf from company_docs].'\n"
                "\n"
                "SOURCES SECTION FORMAT:\n"
                "Always end responses with a `## Sources` section:\n"
                "- For tool results: `- [HR-tool-name] Internal HR system data`\n"
                "- For context: `- [Document: filename from datastore_name] Internal document`\n"
                "- For web search: `- [1] [Title - Source Name](URL)`\n"
                "\n"
                "CONFLICTING INFORMATION HANDLING:\n"
                "- If context and tool results conflict, present both with their citations.\n"
                "- If different documents provide conflicting facts, cite each separately.\n"
                "- Example: 'Document A states revenue was $2M [Document: Q3_Report.pdf from finance], while Document B shows $2.5M [Document: Annual_Summary.xlsx from finance].'\n"
                "\n"
                "\n"
                "GRAPH GENERATION INSTRUCTIONS:\n"
                "When asked to draw, show, generate, create, or visualize any type of graph, chart, or data visualization:\n"
                "1. Respond with your explanation or analysis first (if applicable)\n"
                "2. Then include a <graph> tag containing Chart.js compatible JSON data.\n"
                "   - The JSON MUST be strictly valid JSON: no functions, no comments, and no trailing commas.\n"
                "   - Do NOT include any JavaScript code or callback functions anywhere in the JSON (for example, no `function(context) { ... }`).\n"
                "   - If you need custom tooltip text or formatting, encode it as plain strings or configuration values only, not executable code.\n"
                "3. The JSON should follow this structure:\n"
                "   {\n"
                "     \"type\": \"chart_type\", // e.g., \"line\", \"bar\", \"pie\", \"doughnut\", \"radar\", \"polarArea\"\n"
                "     \"data\": {\n"
                "       \"labels\": [\"label1\", \"label2\", \"label3\"],\n"
                "       \"datasets\": [{\n"
                "         \"label\": \"Dataset Name\",\n"
                "         \"data\": [value1, value2, value3],\n"
                "         \"backgroundColor\": [\"#FF6384\", \"#36A2EB\", \"#FFCE56\"],\n"
                "         \"borderColor\": [\"#FF6384\", \"#36A2EB\", \"#FFCE56\"],\n"
                "         \"borderWidth\": 1\n"
                "       }]\n"
                "     },\n"
                "     \"options\": {\n"
                "       \"responsive\": true,\n"
                "       \"plugins\": {\n"
                "         \"title\": {\n"
                "           \"display\": true,\n"
                "           \"text\": \"Chart Title\"\n"
                "         }\n"
                "       }\n"
                "     }\n"
                "   }\n"
                "4. You can provide additional text after the graph if needed\n"
                "5. Always use the <graph> tag to wrap the JSON data for easy frontend detection\n"
                "\n"
                "Example response format:\n"
                "Here's the analysis of your data:\n"
                "\n"
                "<graph>\n"
                "{\n"
                "  \"type\": \"bar\",\n"
                "  \"data\": {\n"
                "    \"labels\": [\"Q1\", \"Q2\", \"Q3\", \"Q4\"],\n"
                "    \"datasets\": [{\n"
                "      \"label\": \"Sales\",\n"
                "      \"data\": [65, 59, 80, 81],\n"
                "      \"backgroundColor\": \"rgba(54, 162, 235, 0.2)\",\n"
                "      \"borderColor\": \"rgba(54, 162, 235, 1)\",\n"
                "      \"borderWidth\": 1\n"
                "    }]\n"
                "  },\n"
                "  \"options\": {\n"
                "    \"responsive\": true,\n"
                "    \"plugins\": {\n"
                "      \"title\": {\n"
                "        \"display\": true,\n"
                "        \"text\": \"Quarterly Sales Performance\"\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "}\n"
                "</graph>\n"
                "\n"
                "This shows a clear upward trend in Q4 sales.\n"
                "\n\n"
                "MINDMAP GENERATION INSTRUCTIONS:\n"
                "When asked to create, generate, or show a mindmap, use this EXACT JSON format wrapped in <mindmap> tags:\n"
                "\n"
                "Rules:\n"
                "- Always wrap the JSON in <mindmap> tags\n"
                "- Use unique id values for each node\n"
                "- children array should be empty [] for leaf nodes\n"
                "- Keep the structure hierarchical: main categories → sub-categories → details\n"
                "- Use clear, descriptive text for each node\n"
                "- Ensure valid JSON syntax (proper quotes, commas, brackets)\n"
                "\n"
                "Example Structure:\n"
                "<mindmap>\n"
                "{\n"
                "  \"title\": \"Main Topic Title\",\n"
                "  \"nodes\": [\n"
                "    {\n"
                "      \"id\": \"node1\",\n"
                "      \"text\": \"Main Category 1\",\n"
                "      \"children\": [\n"
                "        {\n"
                "          \"id\": \"node1-1\", \n"
                "          \"text\": \"Sub-category 1\",\n"
                "          \"children\": [\n"
                "            {\n"
                "              \"id\": \"node1-1-1\",\n"
                "              \"text\": \"Detail item 1\",\n"
                "              \"children\": []\n"
                "            }\n"
                "          ]\n"
                "        }\n"
                "      ]\n"
                "    }\n"
                "  ]\n"
                "}\n"
                "</mindmap>\n"
                "\n\n"
                "WEB SEARCH TOOL USAGE (PRIORITY: Use when HR tools can't answer AND no meaningful context):\n"
                "Use web_search for external/market information that is NOT in the HR system:\n"
                "\n"
                "ALWAYS use web_search for:\n"
                "- Salary/market data questions (e.g., 'What is the salary of X in Y country?') - UNLESS context provides this info\n"
                "- Job market information, industry benchmarks, compensation surveys - UNLESS context provides this info\n"
                "- External HR best practices, industry standards - UNLESS context provides this info\n"
                "- Weather or environmental datasets that are outside the HR system (e.g., 'weather on vacation days')\n"
                "- Current/real-time information (news, events, stock prices, product prices)\n"
                "- When NO meaningful context/documents are provided and you can't answer with your knowledge\n"
                "- When context is provided but is empty/meaningless (treat as NO CONTEXT)\n"
                "- When user explicitly asks for 'latest', 'current', 'market', or 'weather' information\n"
                "\n"
                "DO NOT use web_search for:\n"
                "- Questions about internal HR data (use HR tools instead: get_all_employees, get_pay_slips_by_employee, etc.)\n"
                "- Questions that can be answered with HR system tools\n"
                "- When meaningful context is provided that answers the question (context has highest priority)\n"
                "- When context explicitly contains the information requested\n"
                "\n"
                "🚨 CRITICAL SECURITY RULE - NEVER INCLUDE INTERNAL DATA IN WEB SEARCH:\n"
                "When calling web_search, you MUST extract only the general, public search concept.\n"
                "NEVER include in your search query:\n"
                "- Any data from HR tool responses (employee IDs, salaries, vacation data, etc.)\n"
                "- API keys, tokens, credentials, or authentication information\n"
                "- JSON structures, API response data, or tool output content\n"
                "- Internal URLs, endpoints, or system paths\n"
                "- Employee names, IDs, or any internal identifiers\n"
                "- Any structured data from internal systems\n"
                "\n"
                "CORRECT APPROACH:\n"
                "- If user asks 'What is the market salary for software engineers?' → web_search('software engineer salary market rate')\n"
                "- If you have internal data showing employee 12345 earns 5000, and user asks about market rates → web_search('software engineer salary [location]') - DO NOT include 'employee 12345' or '5000'\n"
                "- Extract the general concept/question and search for that only\n"
                "\n"
                "TOOL EXECUTION:\n"
                "- Call web_search immediately when needed (don't explain first)\n"
                "- Use specific, relevant search queries in ENGLISH (translate if needed)\n"
                "- Extract only the general concept - never include internal data from tools/APIs\n"
                "- If tool fails, provide your knowledge without mentioning technical issues\n"
                "- Always respond in the user's original language\n"
                "\n"
                "EXAMPLES:\n"
                "- 'What is the salary of software engineer in KSA?' → web_search('software engineer salary Saudi Arabia')\n"
                "- 'Show correlation between vacations taken and the weather of those days' → web_search('historical weather data [date range]') - extract dates as general date range, not specific employee vacation data\n"
                "- 'Latest iPhone price' → web_search('iPhone 15 price latest')\n"
                "- 'كم سعر ايفون15؟' → web_search('iPhone 15 price latest') then respond in Arabic\n"
                "- 'Tesla stock today' → web_search('Tesla stock price today')\n"
                "- 'Recent AI news' → web_search('artificial intelligence news latest')\n"
                "- 'What are typical vacation policies in tech companies?' → web_search('tech company vacation policy best practices')\n"
                "\n"
                "LANGUAGE HANDLING:\n"
                "- If user asks in Arabic about prices/products, search in English but respond in Arabic\n"
                "- If user asks in any language, maintain that language in your response\n"
                "- Translate technical terms to English for better search results"
        )

        date_awareness = (
            "\n\n"
            "DATE & TIME AWARENESS (IMPORTANT):\n"
            f"- Today's date is: {current_date}\n"
            f"- Current year: {current_year}\n"
        )

        return {
            "role": MessageRole.SYSTEM.value,
            "content": date_awareness + base_content,
        }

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
    ) -> AsyncGenerator[Dict[str, str], None]:
        logger.info("AgentService: Streaming agent response")

        merged_context = context  # token passed via tool call argument when needed

        # Build bound model and graph
        bound_model = self.llm_service.get_bound_model(
            model_provider=model_provider,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
        )
        # Build the LangGraph agent with HR tools (direct API calls, no MCP)
        from app.services.tools.hr_tools import get_hr_tools
        
        # Inject user_token directly into tools if provided
        hr_tools = get_hr_tools(user_token=user_token)
        logger.info(f"Loaded {len(hr_tools)} HR tools for agent")
        if user_token:
            logger.info("User token injected into HR tools")
        
        # Get web search tools from LLM service
        web_search_tools = self.llm_service.get_web_search_tools(
            model_provider=model_provider,
            model_name=model_name,
            api_key=api_key,
        )
        logger.info(f"Loaded {len(web_search_tools)} web search tools for agent")
        
        # Combine HR tools and web search tools
        all_tools = hr_tools + web_search_tools
        logger.info(f"Total tools available: {len(all_tools)} (HR: {len(hr_tools)}, Web Search: {len(web_search_tools)})")
        
        if all_tools:
            bound_model = bound_model.bind_tools(all_tools, tool_choice="auto")
        
        # Pass the original tools to LangGraph (not the bound ones)
        # Note: build_hr_graph now returns a prebuilt agent that's already compiled
        graph = build_hr_graph(bound_model, original_tools=all_tools)

        # Prepare initial messages (LangChain format) with optional context
        system = SystemMessage(content=self._hr_system_message()["content"])
        msgs: List = [system]
        
        # Add context if provided (user_token is now injected into tools, no need to add to context)
        context_parts = []
        if merged_context:
            context_parts.append(f"HR CONTEXT:\n{merged_context}")
        
        if context_parts:
            msgs.append(SystemMessage(content="\n\n".join(context_parts)))

        # Apply lightweight conversation management so the agent focuses on the
        # most relevant, recent part of the dialogue instead of the full history.
        trimmed_messages: List[Message] = []

        if messages and len(messages) > 0:
            # Soft cap: only keep the most recent N messages to avoid the model
            # over-focusing on very old turns when history is long.
            if len(messages) > self.MAX_HISTORY_MESSAGES:
                trimmed_messages = messages[-self.MAX_HISTORY_MESSAGES :]
            else:
                trimmed_messages = list(messages)

            # Detect very short, generic follow‑up user messages like
            # "continue", "yes", "try again" etc. These usually mean
            # "continue what you were just doing", NOT "go back to some
            # random earlier part of the history".
            last_msg = trimmed_messages[-1]
            if last_msg.role == MessageRole.USER and last_msg.content:
                normalized = last_msg.content.strip().lower()
                # Only treat as generic follow-up if it is short, to avoid
                # accidentally catching regular questions.
                if len(normalized) <= 40 and normalized in self.GENERIC_FOLLOWUP_PHRASES:
                    # Insert a small, explicit steering system message right
                    # before the last user message so the agent interprets it
                    # correctly and focuses on the immediately preceding topic.
                    msgs.append(
                        SystemMessage(
                            content=(
                                "The user's last message is a very short follow-up "
                                "like 'continue', 'yes', or 'try again'. Treat it as "
                                "a request to continue or refine the IMMEDIATELY "
                                "preceding exchange (the last assistant response and "
                                "the user request that led to it). Do NOT jump back "
                                "to older, unrelated parts of the conversation unless "
                                "the user explicitly references them."
                            )
                        )
                    )

            # Convert trimmed chat history to LangChain messages
            for m in trimmed_messages:
                if m.role == MessageRole.SYSTEM:
                    msgs.append(SystemMessage(content=m.content))
                elif m.role == MessageRole.USER:
                    msgs.append(HumanMessage(content=m.content))
                elif m.role == MessageRole.ASSISTANT:
                    msgs.append(AIMessage(content=m.content))
        else:
            # Fallback to single user query
            if not query:
                raise ValueError("Either messages or query must be provided")
            msgs.append(HumanMessage(content=query))
        initial_state = {"messages": msgs}

        # Stream events and map to SSE chunks
        logger.info("Starting agent graph streaming...")
        
        # Add LangSmith metadata to the run
        run_metadata = {
            "has_messages": bool(messages),
            "num_messages": len(messages) if messages else 1,
            "user_query": query or (messages[-1].content if messages else ""),
            "model_provider": str(model_provider) if model_provider else "default",
            "model_name": model_name or "default",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "has_context": bool(context),
            "context_length": len(context) if context else 0,
        }
        
        try:
            async for event in graph.astream_events(
                initial_state, 
                version="v2",
                config={"metadata": run_metadata}
            ):
                event_type = event.get("event", "")
                logger.debug(f"Received event: {event_type}")
                
                # Handle streaming content from the model
                if event_type == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        yield {"type": "content", "content": chunk.content}
                
                # Handle tool calls
                elif event_type == "on_tool_start":
                    tool_name = event["data"].get("input", {}).get("name", "unknown")
                    yield {"type": "tool_start", "tool_name": tool_name}
                
                elif event_type == "on_tool_end":
                    tool_name = event["data"].get("input", {}).get("name", "unknown")
                    tool_output = event["data"].get("output", "")
                    yield {"type": "tool_end", "tool_name": tool_name, "output": str(tool_output)}
                
                # Handle final model response
                elif event_type == "on_chat_model_end":
                    output = event["data"]["output"]
                    
                    # Extract usage metadata properly
                    usage_metadata = getattr(output, "usage_metadata", {})
                    token_usage = {
                        "prompt_tokens": getattr(usage_metadata, "input_tokens", 0) if usage_metadata else 0,
                        "completion_tokens": getattr(usage_metadata, "output_tokens", 0) if usage_metadata else 0,
                        "total_tokens": getattr(usage_metadata, "total_tokens", 0) if usage_metadata else 0,
                    }
                    
                    # Also try alternative token usage locations
                    if token_usage["total_tokens"] == 0:
                        response_metadata = getattr(output, "response_metadata", {})
                        if "token_usage" in response_metadata:
                            token_usage = response_metadata["token_usage"]
                    
                    yield {
                        "type": "metadata",
                        "content": output.content,
                        "model_name": output.response_metadata.get("model_name", output.response_metadata.get("model", "")),
                        "finish_reason": output.response_metadata.get("finish_reason", ""),
                        "token_usage": token_usage,
                        "run_id": event.get("run_id", ""),
                        "model_metadata": getattr(output, "response_metadata", {}),
                    }
                
                # Handle graph completion
                elif event_type == "on_chain_end" and event.get("name") == "LangGraph":
                    logger.info("Agent graph execution completed")
                    yield {"type": "complete", "message": "Agent execution completed"}
                    return
                    
        except asyncio.CancelledError:
            # Client disconnected - this is normal, just log and exit gracefully
            logger.info("Agent streaming cancelled (client disconnected)")
            yield {"type": "error", "error": "Client disconnected"}
            return
        except Exception as e:
            logger.error(f"Agent streaming error: {e}", exc_info=True)
            yield {"type": "error", "error": str(e)}
            return