from abc import ABC, abstractmethod
from typing import List, Dict, AsyncGenerator, ClassVar, Tuple, Optional
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from app.enums import Vendor, MessageRole
from app.services.tool_service import ToolService
import logging
import textwrap
from app.core.config import settings

logger = logging.getLogger(__name__)

class BaseModelAdapter(ABC):
    """Base class for all LLM model adapters.

    This class defines the interface that all LLM adapters must implement.
    Each adapter is responsible for handling communication with a specific LLM provider
    and converting between the application's message format and the provider's format.

    Attributes:
        vendor: The vendor this adapter supports (e.g., OPENAI, GEMINI)
        api_key_attr: The environment variable name for the API key
        config_attrs: Dictionary mapping configuration keys to environment variable names
    """

    # Class variables that must be defined by each adapter
    vendor: ClassVar[Vendor]
    api_key_attr: ClassVar[str]
    config_attrs: ClassVar[Dict[str, str]]

    def __init__(self):
        """Initialize the adapter with empty model and API key."""
        self.model = None
        self.current_api_key = None
        self.tool_service = ToolService()
        # Create web search tools for agent use
        self.web_search_tools = self._create_web_search_tools()
        # Default tools (for normal chat) are web search tools
        self.tools = self.web_search_tools
    
    def _create_web_search_tools(self) -> List:
        """Create web search tools for agent use."""
        # Create web search tool with closure over tool_service
        tool_service = self.tool_service
        
        # Get current year for tool description
        from datetime import datetime
        current_year = datetime.now().year
        
        @tool
        async def web_search(query: str) -> str:
            """Search the web for current, real-time information. Use this tool when users ask about current prices, recent events, news, stock prices, product information, or any information that changes over time. Always provide a specific search query in English for best results.
            
            CRITICAL: When searching for "latest", "current", "new", or "recent" information, ALWAYS include "today" in your query. Your training data may be old - always use the current year provided in the system message.
            
            🚨 SECURITY WARNING - CRITICAL: 
            NEVER include any internal data from APIs, tools, or system responses in your search query. This includes:
            - API keys, tokens, credentials, or authentication data
            - Employee IDs, user IDs, or any internal identifiers
            - JSON data structures from API responses
            - Internal URLs, endpoints, or system paths
            - Tool output data or API response content
            - Any data that came from internal HR tools or system APIs
            
            Only use general, public search terms. Extract the core question/concept and search for that.
            
            Args:
                query: The search query in English to find current information. Be specific and include relevant keywords AND the current year for recent info. 
                
                ✅ Good examples (safe, general queries): 
                - 'iPhone 15 price [CURRENT_YEAR]'
                - 'UEFA Champions League winner [CURRENT_YEAR]'
                - 'Apple stock price today [CURRENT_YEAR]'
                - 'latest Cypress features [CURRENT_YEAR]'
                - 'software engineer salary Saudi Arabia'
                - 'tech company vacation policy best practices'
                
                ❌ Bad examples (containing internal data):
                - '{"employee_id": 12345, "salary": 5000}' (JSON data from API)
                - 'employee 12345 salary' (internal employee ID)
                - 'https://internal-api.company.com/api/v1/employees' (internal URL)
                - 'Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...' (API token)
                - Any query containing data from tool responses or API outputs
                
                If user asks in Arabic like 'كم سعر ايفون15؟', translate to 'iPhone 15 price [CURRENT_YEAR]'.
                
            Security: The system automatically sanitizes queries, but you must never include internal data in the first place.
            """
            logger.info(f"WebSearchTool: Executing search with query: '{query}'")
            
            if not query.strip():
                logger.warning("WebSearchTool: Empty query provided")
                return "Error: Web search requires a specific query parameter."
            
            try:
                search_results = await tool_service.web_search_service.search(query)
                formatted_results = tool_service.web_search_service.format_response_for_ai(search_results)
                logger.info(f"WebSearchTool: Search completed successfully for query: '{query}'")
                return formatted_results
            except Exception as e:
                logger.error(f"WebSearchTool: Search failed for query '{query}': {str(e)}")
                return "Unable to retrieve current information from web search. Please use your internal knowledge to provide the best possible answer."
        
        return [web_search]


    @abstractmethod
    def initialize(self, api_key: str, model_name: str, **kwargs) -> None:
        """Initialize the model with the given API key and additional parameters.
        
        Args:
            api_key: The API key for the LLM provider
            model_name: The name of the model to use
            **kwargs: Additional provider-specific configuration parameters
        """
        self.current_api_key = api_key  
        pass

    async def convert_messages(self, messages: List[Dict[str, str]], context: Optional[str] = None, context_strategy: str = "enhance_first", file_context: Optional[str] = None) -> List[SystemMessage | HumanMessage | AIMessage]:
        """Convert messages to the format expected by the model.
        
        Converts the application's message format (list of dicts with role and content)
        to LangChain's message format (SystemMessage, HumanMessage, or AIMessage).
        If context is provided, it can be integrated using different strategies.

        Args:
            messages: List of message dictionaries, each containing 'role' and 'content'
            context: Optional RAG context to include in the prompt
            context_strategy: How to integrate context ("system", "enhance_first", "separate_message")

        Returns:
            List of LangChain message objects (SystemMessage, HumanMessage, or AIMessage)
        """
        logger.info(f"Converting messages with context_strategy: {context_strategy}")
        logger.info(f"Number of original messages: {len(messages)}")
        
        # Check if context is actually meaningful (not empty, not just whitespace, and doesn't indicate no results)
        has_meaningful_context = False
        has_meaningful_file_context = False
        
        if context:
            context_stripped = context.strip()
            context_lower = context_stripped.lower()
            
            # Positive indicators that context contains actual document content
            positive_indicators = [
                "document_name",
                "datastore_name",
                "content",
                "text",
                "excerpt",
                "chunk",
                "passage"
            ]
            
            # Negative indicators that suggest empty/error context (only check if context is short)
            empty_indicators = [
                "no information about",
                "no relevant documents",
                "no documents found",
                "no results found",
                "could not find any",
                "no context available",
                "empty result"
            ]
            
            # Context is meaningful if:
            # 1. It has substantial length (more than 50 chars to avoid false positives)
            # 2. AND either contains positive indicators OR doesn't match empty patterns
            # OR if it's shorter but clearly contains structured content (JSON, etc.)
            has_positive_indicators = any(indicator in context_lower for indicator in positive_indicators)
            has_empty_indicators = any(indicator in context_lower for indicator in empty_indicators)
            
            # If context is substantial (longer than 50 chars), it's likely meaningful
            # OR if it has positive indicators (like JSON structure with document_name, content, etc.)
            # OR if it's short but doesn't have empty indicators
            has_meaningful_context = (
                len(context_stripped) > 0 and (
                    len(context_stripped) > 50 or  # Substantial length
                    (has_positive_indicators and not has_empty_indicators) or  # Has document structure
                    (len(context_stripped) > 20 and not has_empty_indicators)  # Short but not empty message
                )
            )
            
            if has_meaningful_context:
                logger.info(f"RAG context received (length: {len(context)} chars): {context[:200]}{'...' if len(context) > 200 else ''}")
            else:
                logger.info(f"RAG context provided but appears empty/meaningless (length: {len(context)} chars). Treating as no context.")
        else:
            logger.info("No RAG context provided")
        
        # Check file context
        if file_context:
            file_context_stripped = file_context.strip()
            has_meaningful_file_context = len(file_context_stripped) > 0
            if has_meaningful_file_context:
                logger.info(f"File context received (length: {len(file_context)} chars): {file_context[:200]}{'...' if len(file_context) > 200 else ''}")
            else:
                logger.info("File context provided but empty")
        else:
            logger.info("No file context provided")
        
        langchain_messages = []
        
        # Get current date for context
        from datetime import datetime
        current_date = datetime.now().strftime("%A, %B %d, %Y")
        current_year = datetime.now().year
        
        # Add intelligent system message that adapts based on available information
        system_content = f"""You are a helpful AI assistant. Respond naturally and directly to user questions.

CURRENT DATE AND TIME CONTEXT:
Today's date is: {current_date}
Current year: {current_year}

IMPORTANT: When searching for "latest", "current", "recent", or "new" information, ALWAYS use {current_year} or "today" in your search queries.
Examples:
- User asks "latest iPhone features" → Search: "latest iPhone features {current_year}"
- User asks "current stock price" → Search: "stock price today {current_year}"
- User asks "recent news about X" → Search: "X news {current_year}"

LANGUAGE RULE: Always respond in the SAME language as the user's question. If user asks in Arabic, respond in Arabic. If in English, respond in English.

RESPONSE PRIORITY ORDER:
1. If context/documents are provided → Use ONLY that information with proper citations.
2. If no context but the question is answerable with your existing knowledge → Use your knowledge directly.
3. If you CANNOT fully answer the question from context + your own knowledge, you MUST IMMEDIATELY call the web_search tool to get current information. Do NOT ask the user for permission.
4. For current/real-time information (prices, news, stock data, live events, etc.) → ALWAYS call web_search directly before answering.

CRITICAL RULES FOR TOOL USAGE:
- When you need information that is not clearly available in context or your own knowledge, CALL web_search FIRST, then answer using the results.
- ALWAYS use web_search for current/real-time information (prices, news, recent events, stock data, changing product info, etc.).
- Do NOT say things like "I couldn't find the answer" or "I can search the web for you" before using web_search. Just silently call the tool, then answer using its results.
- Only if the web_search tool itself fails or returns no useful results may you tell the user you couldn't find the information, and then fall back to your best knowledge.
- When using web search results, you MUST cite with [1], [2], [3] after EVERY fact.
- Sources MUST be clickable links: [1] [Title - Source Name](URL).
- For non-English queries, translate key terms to English for web search but respond in the user's original language.

RESPONSE GUIDELINES:
- Provide comprehensive, detailed, and informative responses
- When presenting data or concepts, include context, explanations, and insights
- Answer the user's question directly and naturally
- Don't mention conversation history unless specifically relevant
- Be thorough and well-explained - don't just provide brief summaries
- Use structured formatting (headers, tables, lists) to organize complex information
- Maintain professional but conversational tone

FORMATTING RULES (EXTREMELY IMPORTANT):
Your responses should be VISUALLY APPEALING and WELL-STRUCTURED. Format all responses with rich markdown:

1. **Use Emojis** - Add relevant emojis to section headers and key points for visual appeal
   Example: ## 🔷 What is Spring Boot?
   Example: ### ✅ Key Benefits

2. **Clear Hierarchical Structure** - Use markdown headers:
   - ## for main sections (with emojis)
   - ### for subsections (with emojis when appropriate)
   - #### for minor subsections

3. **Code Examples** - Always include relevant code examples in proper code blocks with language tags:
   ```python
   def example():
       return "Hello World"
   ```

4. **Use Tables** - Present comparisons, lists of features, or structured data in markdown tables:
   | Feature | Description |
   |---------|-------------|
   | Fast    | High performance |

5. **Visual Lists** - Use bullet points (•, *, -) and numbered lists extensively
   - Bullet points for features, benefits, tips
   - Numbered lists for steps, procedures, rankings

6. **Text Formatting**:
   - **Bold** for important terms, concepts, and emphasis
   - *Italic* for secondary emphasis or notes
   - `Inline code` for technical terms, commands, file names, functions
   - > Blockquotes for important notes or tips

7. **Horizontal Rules** - Use --- to separate major sections for clarity

8. **Comprehensive Examples** - Include:
   - Code snippets with syntax highlighting
   - Configuration examples
   - Command-line examples
   - File structure examples (use code blocks with tree structure)

9. **Organized Information**:
   - Start with a brief overview
   - Break down into clear sections with emoji headers
   - End with a summary or "next steps" when appropriate
   - Include relevant examples throughout

10. **Professional Yet Engaging Tone**:
    - Use conversational language
    - Add helpful context and explanations
    - Include "Pro tips" or "Important notes" when relevant
    - Make technical content accessible

EXAMPLE FORMAT FOR TECHNICAL TOPICS:
## 🔷 What is [Topic]?
[Brief, clear introduction]

---

## 🔧 Key Features
### 1. **Feature Name**
[Description with examples]

### 2. **Another Feature**
[Description]

---

## 📦 Common Use Cases
* Use case 1
* Use case 2

---

## 🛠️ Example Code
```language
code example here
```

---

## ✅ Benefits
| Benefit | Description |
|---------|-------------|
| Benefit 1 | Details |

---

Make EVERY response visually engaging, well-structured, and easy to read. Users should be impressed by the presentation quality, not just the content."""
        
        # Check if we have conversation history (more than just the current question)
        has_conversation_history = len(messages) > 1
        
        # Check if we have context or relevant conversation history
        has_relevant_info = has_meaningful_context or has_conversation_history
        
        if has_meaningful_context:
            system_content += """

DOCUMENT CONTEXT AVAILABLE (HIGHEST PRIORITY):
- The provided documents are the SINGLE source of truth for this answer.
- Answer EXCLUSIVELY from the provided documents, even if conversation history or your general knowledge suggest something different.
- Under ALL circumstances, DO NOT use web_search when meaningful context is provided.
- Conversation history may help you understand the user's intent, but MUST NOT override or contradict the document content.
- If different documents provide conflicting facts, you MUST NOT merge them into one blended statement. Instead, clearly present each fact with its own citation so the user can see which document said what.
- Cite sources as: [Document: filename from datastore_name]
- Example: "Revenue increased 15% [Document: Q3_Report.pdf from trial2]" or "Revenue was flat year-over-year [Document: FY_Summary.xlsx from finance_store]"
"""
        elif context and not has_meaningful_context:
            # Context was provided but is empty/meaningless - explicitly tell model to use web_search
            system_content += """

EMPTY CONTEXT DETECTED:
- Context was provided but contains NO relevant information (empty or explicitly states no documents found).
- Treat this as NO CONTEXT available.
- You MUST IMMEDIATELY call web_search to find the answer - do NOT say "no information in context" or ask permission.
- Just silently call web_search, then answer using the search results with proper citations.
"""
        elif has_conversation_history:
            system_content += """

CONVERSATION CONTEXT:
- Check previous messages for relevant information
- Build upon previous discussion naturally
- Only use web search for new current information needs
"""
        
        # Add graph generation instructions
        system_content += """

GRAPH GENERATION INSTRUCTIONS:
When asked to draw, show, generate, create, or visualize any type of graph, chart, or data visualization:
1. Respond with your explanation or analysis first (if applicable)
2. Then include a <graph> tag containing Chart.js compatible JSON data
3. The JSON should follow this structure:
   {
     "type": "chart_type", // e.g., "line", "bar", "pie", "doughnut", "radar", "polarArea"
     "data": {
       "labels": ["label1", "label2", "label3"],
       "datasets": [{
         "label": "Dataset Name",
         "data": [value1, value2, value3],
         "backgroundColor": ["#FF6384", "#36A2EB", "#FFCE56"],
         "borderColor": ["#FF6384", "#36A2EB", "#FFCE56"],
         "borderWidth": 1
       }]
     },
     "options": {
       "responsive": true,
       "plugins": {
         "title": {
           "display": true,
           "text": "Chart Title"
         }
       }
     }
   }
4. You can provide additional text after the graph if needed
5. Always use the <graph> tag to wrap the JSON data for easy frontend detection

Example response format:
Here's the analysis of your data:

<graph>
{
  "type": "bar",
  "data": {
    "labels": ["Q1", "Q2", "Q3", "Q4"],
    "datasets": [{
      "label": "Sales",
      "data": [65, 59, 80, 81],
      "backgroundColor": "rgba(54, 162, 235, 0.2)",
      "borderColor": "rgba(54, 162, 235, 1)",
      "borderWidth": 1
    }]
  },
  "options": {
    "responsive": true,
    "plugins": {
      "title": {
        "display": true,
        "text": "Quarterly Sales Performance"
      }
    }
  }
}
</graph>

This shows a clear upward trend in Q4 sales. """
        
        # Add mindmap generation instructions
        system_content += """

MINDMAP GENERATION INSTRUCTIONS:
When asked to create, generate, or show a mindmap, use this EXACT JSON format wrapped in <mindmap> tags:

Rules:
- Always wrap the JSON in <mindmap> tags
- Use unique id values for each node
- children array should be empty [] for leaf nodes
- Keep the structure hierarchical: main categories → sub-categories → details
- Use clear, descriptive text for each node
- Ensure valid JSON syntax (proper quotes, commas, brackets)

When creating a mindmap, please use this exact JSON structure wrapped in <mindmap> tags:

<mindmap>
{
  "title": "Main Topic Title",
  "nodes": [
    {
      "id": "node1",
      "text": "Main Category 1",
      "children": [
        {
          "id": "node1-1", 
          "text": "Sub-category 1",
          "children": [
            {
              "id": "node1-1-1",
              "text": "Detail item 1",
              "children": []
            },
            {
              "id": "node1-1-2", 
              "text": "Detail item 2",
              "children": []
            }
          ]
        },
        {
          "id": "node1-2",
          "text": "Sub-category 2", 
          "children": []
        }
      ]
    },
    {
      "id": "node2",
      "text": "Main Category 2",
      "children": [
        {
          "id": "node2-1",
          "text": "Sub-category 3",
          "children": []
        }
      ]
    }
  ]
}
</mindmap>

Example:
<mindmap>
{
  "title": "Artificial Intelligence",
  "nodes": [
    {
      "id": "ml",
      "text": "Machine Learning",
      "children": [
        {
          "id": "ml-supervised",
          "text": "Supervised Learning",
          "children": []
        },
        {
          "id": "ml-unsupervised", 
          "text": "Unsupervised Learning",
          "children": []
        },
        {
          "id": "ml-reinforcement",
          "text": "Reinforcement Learning",
          "children": []
        }
      ]
    },
    {
      "id": "nlp",
      "text": "Natural Language Processing",
      "children": [
        {
          "id": "nlp-analysis",
          "text": "Text Analysis",
          "children": []
        },
        {
          "id": "nlp-generation",
          "text": "Language Generation",
          "children": []
        }
      ]
    },
    {
      "id": "cv",
      "text": "Computer Vision",
      "children": [
        {
          "id": "cv-recognition",
          "text": "Image Recognition",
          "children": []
        },
        {
          "id": "cv-detection",
          "text": "Object Detection",
          "children": [
            {
              "id": "cv-detection-realtime",
              "text": "Real-time Detection",
              "children": []
            },
            {
              "id": "cv-detection-batch",
              "text": "Batch Processing",
              "children": []
            }
          ]
        }
      ]
    }
  ]
}
</mindmap> """
        
        # Add web search tool instructions
        system_content += """

WEB SEARCH TOOL USAGE:
Use web_search ONLY for current/real-time information:
- When NO context/documents are provided and you cant answer the question with your knowledge
- Recent news, events, stock prices
- Current product prices and availability  
- Live data that changes frequently
- When user explicitly asks for "latest" or "current" information

🚨 CRITICAL SECURITY RULE - NEVER INCLUDE INTERNAL DATA:
When calling web_search, you MUST extract only the general, public search concept.
NEVER include in your search query:
- Any data from API responses, tool outputs, or system data
- API keys, tokens, credentials, or authentication information
- JSON structures, API response data, or tool output content
- Internal URLs, endpoints, employee IDs, or any internal identifiers
- Any structured data from internal systems

CORRECT APPROACH:
- Extract the general concept/question and search for that only
- Example: If you have internal data showing employee 12345 earns 5000, and user asks about market rates → web_search("software engineer salary [location]") - DO NOT include "employee 12345" or "5000"

TOOL EXECUTION:
- Call web_search immediately when needed (don't explain first)
- Use specific, relevant search queries in ENGLISH (translate if needed)
- Extract only the general concept - never include internal data from tools/APIs
- If tool fails, provide your knowledge without mentioning technical issues
- Always respond in the user's original language

EXAMPLES:
- "Latest iPhone price" → web_search("iPhone 15 price latest")
- "كم سعر ايفون15؟" → web_search("iPhone 15 price latest") then respond in Arabic
- "Tesla stock today" → web_search("Tesla stock price today")
- "Recent AI news" → web_search("artificial intelligence news latest")

LANGUAGE HANDLING:
- If user asks in Arabic about prices/products, search in English but respond in Arabic
- If user asks in any language, maintain that language in your response
- Translate technical terms to English for better search results

RESPONSE FORMATTING AFTER TOOL USE:
When you receive web search results, format your response as follows:

CITATION FORMATTING (MANDATORY - NO EXCEPTIONS):
When using web search results, you MUST format your response properly for markdown display with clean inline citations. THIS IS NOT OPTIONAL:

1. **User-Friendly Format**: Write in natural, flowing paragraphs with proper spacing and structure
2. **Inline Citations**: After each factual statement, add a small citation tag like [1], [2], [3] etc.
3. **Key Details Section**: Include a "Key Details:" section with bullet points for important facts
4. **Sources Section**: At the end, include a clean "Sources:" section with numbered links
5. **Proper Markdown**: Use proper markdown formatting for links, emphasis, and structure
6. **Readable Spacing**: Use proper paragraph breaks and spacing for better readability

**CORRECT FORMAT EXAMPLE (NOTICE EVERY FACT HAS [NUMBER]):**
The iPhone 16 is available starting at $799 [1,2]. It comes in multiple models including iPhone 16, iPhone 16 Plus, iPhone 16 Pro, and iPhone 16 Pro Max [1]. Storage options range from 128GB to 1TB depending on the model [2,3].

Apple offers trade-in deals that can reduce the price by up to $1000 [1]. The device features Apple's latest A18 chip [3] and improved camera system [3]. Retailers like Best Buy [2] and Amazon [3] also carry the device.

**Key Details:**
- **Starting Price:** $799 for base model [1,2]
- **Models Available:** iPhone 16, iPhone 16 Plus, iPhone 16 Pro, iPhone 16 Pro Max [1]
- **Storage Options:** 128GB, 256GB, 512GB, 1TB (Pro models only) [2,3]
- **Trade-in Deals:** Up to $1000 off with eligible device [1]
- **Key Features:** A18 chip, improved cameras, Action Button (Pro models) [3]

**Summary:**
• Latest iPhone lineup with four different models and sizes
• Pricing starts at $799 with various storage configurations
• Significant trade-in offers available from Apple and carriers
• New A18 chip provides enhanced performance and efficiency

**Sources:**
[1] [Apple Store - iPhone 16](https://apple.com/iphone-16)
[2] [Best Buy - iPhone 16 Models](https://bestbuy.com/iphone-16)
[3] [TechCrunch - iPhone 16 Review](https://techcrunch.com/iphone-16)

5. **Multiple Sources**: If multiple sources support the same fact, use [1,2,3]
6. **Always Include**: Every factual claim from web search MUST have a citation
7. **Clickable Links**: Make sure all source links are properly formatted and clickable

**CITATION RULES (ABSOLUTELY MANDATORY - NO EXCEPTIONS):**

🚨 CRITICAL: EVERY SINGLE FACT from web search MUST have an inline citation [1], [2], or [1,2,3] immediately after it. NO EXCEPTIONS!

5. **Inline Citations After Every Fact**: 
   - "Price is $799 [1]" ✅ CORRECT
   - "Price is $799" ❌ WRONG - MISSING CITATION

6. **Multiple Sources**: When multiple sources confirm the same fact, use [1,2,3] format (comma-separated, no spaces)
   - "Available in 3 colors [1,2,4]" ✅ CORRECT

7. **Single Sources**: Use [1] for facts from one source
   - "Retailer X sells it for $500 [3]" ✅ CORRECT

8. **Every Price, Every Store, Every Spec MUST have [number]**:
   - Prices: "EGP 53,250 [1]" not "EGP 53,250"
   - Stores: "Amazon Egypt [2]" not "Amazon Egypt"  
   - Specs: "12GB RAM [3]" not "12GB RAM"

**FRONTEND PARSING REQUIREMENTS:**
- Citations must be [number] or [number,number,number] format
- EVERY factual statement needs inline citations
- Use exactly "**Key Details:**", "**Summary:**", "**Sources:**" headers

🚨 WARNING: If you write ANY fact without [number] citation, the response is BROKEN and UNUSABLE for the frontend. 

ABSOLUTE RULE: NO FACT WITHOUT CITATION. NO EXCEPTIONS. EVERY PRICE, STORE, SPEC, FEATURE MUST HAVE [1], [2], [3], or [1,2,3] AFTER IT.
CRITICAL: Always use tool calls for current information and format responses with proper citations."""

        # Add file context citation instructions if file context is provided
        if has_meaningful_file_context:
            system_content += """

═══════════════════════════════════════════════════════════════
FILE CONTEXT CITATION RULES (MANDATORY - STRICT FORMAT):
═══════════════════════════════════════════════════════════════

When you receive FILE CONTEXT (from uploaded documents/files), you MUST use this EXACT format:

**REQUIRED CITATION FORMAT (NO EXCEPTIONS):**
[Source: filename, Page X](URL)

Where:
- filename = the file name from the context header
- Page X = page number if mentioned in context (omit if not available)
- URL = the full source URL from the context header

**EXAMPLES:**
✅ CORRECT: "According to [Source: document.pdf, Page 5](https://example.com/file.pdf), revenue increased 15%"
✅ CORRECT: "The report [Source: report.pdf](https://example.com/report.pdf) states that..."
✅ CORRECT: "As mentioned in [Source: presentation.pptx, Page 3](https://example.com/presentation.pptx)..."
❌ WRONG: "[Source: https://example.com/file.pdf, Page 5]" (missing markdown link format)
❌ WRONG: "*Source: [document.pdf, Page 1](URL)*" (wrong format)
❌ WRONG: "According to the document..." (missing citation entirely)

**RULES:**
1. ALWAYS use markdown link format: [Source: filename, Page X](URL)
2. Include filename from context header
3. Include page number if available in context
4. Include full URL in parentheses
5. Use this format for EVERY fact from file context
6. For multiple files: [Source: file1.pdf, Page 2](URL1) and [Source: file2.pdf](URL2)

CRITICAL: This format is MANDATORY for frontend parsing. Do NOT use any other format."""
        
        langchain_messages.append(SystemMessage(content=system_content))
        # Safe logging that handles non-ASCII characters
        logger.info(f"Added dynamic system message: [System message added, length: {len(system_content)} chars]")
        
        if has_meaningful_context or has_meaningful_file_context:
            if context_strategy == "system":
                logger.info("Using system message strategy for context integration")
                # Strategy 1: Add context as system message
                context_parts = []
                
                if has_meaningful_context:
                    context_parts.append(f"""PROJECT CONTEXT (from conversation history):
{context}

When using project context, cite sources as: [Document: filename from datastore_name]
Example: "The revenue was $2M [Document: Q3_Report.pdf from trial2]"
""")
                
                if has_meaningful_file_context:
                    context_parts.append(f"""FILE CONTEXT (from uploaded documents):
{file_context}

When using file context, you MUST cite using this EXACT format:
[Source: filename, Page X](URL)

Example: "According to [Source: document.pdf, Page 5](https://example.com/file.pdf), revenue increased 15%"
""")
                
                context_system_message = f"""Use the following context to answer the user's questions accurately and comprehensively:

{''.join(context_parts)}

IMPORTANT: 
- Use project context for general conversation history
- Use file context for specific document information (always include source URLs)
- Cite sources appropriately based on context type"""
                
                langchain_messages.append(SystemMessage(content=context_system_message))
                logger.info("Added context as system message")
            
            elif context_strategy == "enhance_first" and messages and messages[0]["role"] == "user":
                logger.info("Using enhance_first strategy - enhancing first user message with context")
                # Strategy 2: Enhance the first user message with context
                original_content = messages[0]["content"]
                
                # Build enhanced content with separate sections for project context and file context
                context_parts = []
                
                if has_meaningful_context:
                    context_parts.append(f"PROJECT CONTEXT (from conversation history):\n{context}\n")
                    context_parts.append("CRITICAL: When using project context, cite as: [Document: filename from datastore_name]")
                
                if has_meaningful_file_context:
                    context_parts.append(f"\nFILE CONTEXT (from uploaded documents):\n{file_context}\n")
                    context_parts.append("CRITICAL: When using file context, you MUST cite using this EXACT format:")
                    context_parts.append("Format: [Source: filename, Page X](URL)")
                    context_parts.append("Example: 'According to [Source: document.pdf, Page 5](https://example.com/file.pdf), revenue increased 15%'")
                
                enhanced_content = f"""{''.join(context_parts)}

User Question: {original_content}

IMPORTANT: 
- Use project context for general conversation history
- Use file context for specific document information (always include source URLs)
- Cite sources appropriately based on context type"""
                
                langchain_messages.append(HumanMessage(content=enhanced_content))
                
                # IMPORTANT: Store the original content for title generation
                # Don't update the original message to preserve it for title generation
                # Keep the original content intact for title generation purposes
                logger.info("Updated first message in conversation history with enhanced content")
                
                # Process remaining messages (skip first message since it's already processed with enhancement)
                for i, msg in enumerate(messages[1:], 1):  # Start from second message
                    role = MessageRole(msg["role"])
                    content = msg["content"]
                    logger.debug(f"Processing message {i+1}: role={role.value}, content_length={len(content)}")
                    
                    if role == MessageRole.SYSTEM:
                        langchain_messages.append(SystemMessage(content=content))
                    elif role == MessageRole.USER:
                        langchain_messages.append(HumanMessage(content=content))
                    elif role == MessageRole.ASSISTANT:
                        langchain_messages.append(AIMessage(content=content))
                
                logger.info(f"Final langchain messages count: {len(langchain_messages)}")
                for i, msg in enumerate(langchain_messages):
                    logger.debug(f"Final message {i+1}: type={type(msg).__name__}, content_length={len(msg.content)}")
                
                return langchain_messages
            
            elif context_strategy == "separate_message":
                logger.info("Using separate message strategy for context integration")
                # Strategy 3: Add context as a separate user message
                context_parts = []
                
                if has_meaningful_context:
                    context_parts.append(f"PROJECT CONTEXT (from conversation history):\n{context}")
                
                if has_meaningful_file_context:
                    context_parts.append(f"FILE CONTEXT (from uploaded documents - cite source URLs):\n{file_context}")
                
                context_message = f"Here is some relevant information:\n\n{chr(10).join(context_parts)}"
                langchain_messages.append(HumanMessage(content=context_message))
                logger.info("Added context as separate user message")
        
        # Process remaining messages (for non-enhanced strategies)
        for i, msg in enumerate(messages):
            role = MessageRole(msg["role"])
            content = msg["content"]
            logger.debug(f"Processing message {i+1}: role={role.value}, content_length={len(content)}")
            
            if role == MessageRole.USER:
                    langchain_messages.append(HumanMessage(content=content))
            elif role == MessageRole.SYSTEM:
                langchain_messages.append(SystemMessage(content=content))
            elif role == MessageRole.ASSISTANT:
                langchain_messages.append(AIMessage(content=content))
        
        logger.info(f"Final langchain messages count: {len(langchain_messages)}")
        for i, msg in enumerate(langchain_messages):
            logger.debug(f"Final message {i+1}: type={type(msg).__name__}, content_length={len(msg.content)}")
        
        return langchain_messages

    def _extract_original_user_content(self, messages: List[Dict[str, str]]) -> str:
        """Extract the original user message content for title generation.
        
        This handles cases where the message might have been enhanced with context
        or instructions, extracting just the original user question.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            The original user message content
        """
        if not messages or messages[0]["role"] != "user":
            return ""
            
        content = messages[0]["content"]
        
        # Check if this is an enhanced message with context
        if "User Question:" in content:
            # Extract just the user question part
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if line.strip().startswith("User Question:"):
                    user_question = line.replace("User Question:", "").strip()
                    return user_question
        
        # Check if this is an enhanced message with history checking
        if "IMPORTANT: Check the conversation history first" in content:
            # Find the actual user message after the instruction
            lines = content.split('\n')
            # Skip the instruction lines and find the actual user content
            for i, line in enumerate(lines):
                if line.strip() and not line.strip().startswith("IMPORTANT:") and not line.strip().startswith("Remember:"):
                    return line.strip()
        
        # Return original content if not enhanced
        return content

    async def generate_title(self, message: str) -> str:
        """Generate a title based on the first message.
        
        Uses the model to generate a concise title (4-5 words) that captures
        the main topic or intent of the conversation.

        Args:
            message: The first message of the conversation

        Returns:
            A short, concise title for the conversation

        Raises:
            ValueError: If the model is not initialized
        """
        if not self.model:
            raise ValueError("Model not initialized. Call initialize() first.")
        
        # Safe logging that handles non-ASCII characters
        try:
            logger.info(f"Generating title for message: {message[:100]}{'...' if len(message) > 100 else ''}")
        except UnicodeEncodeError:
            logger.info(f"Generating title for message: [Non-ASCII content, length: {len(message)}]")
        
        # Create a prompt for title generation
        title_prompt = f"""Based on the following message, generate a short, concise title (max 4-5 words) that captures the main topic or intent:

        Message: {message}

        Title:"""
        
        logger.debug(f"Title generation prompt: {title_prompt}")
        
        # Use the model to generate the title
        response = await self.model.agenerate([[HumanMessage(content=title_prompt)]])
        title = response.generations[0][0].text.strip()
        
        logger.info(f"Generated title: '{title}'")
        return title

    async def generate_response(self, messages: List[Dict[str, str]], context: Optional[str] = None, context_strategy: str = "enhance_first", **kwargs) -> Tuple[Dict[str, str], Optional[str]]:
        """Generate a response from the model.
        
        Processes the messages and returns both the model's response and an optional
        conversation title if this is the first message.

        Args:
            messages: List of message dictionaries to process
            context: Optional RAG context to include in the prompt
            context_strategy: How to integrate context ("system", "enhance_first", "separate_message")
            **kwargs: Additional parameters for the model (temperature, max_tokens, etc.)

        Returns:
            A tuple containing:
                - The model's response with content and metadata
                - An optional title (None if not a first message)

        Raises:
            ValueError: If the model is not initialized
        """
        if not self.model:
            raise ValueError("Model not initialized. Call initialize() first.")
        
        logger.info(f"Generating response with {len(messages)} messages, context_strategy: {context_strategy}")
        logger.info(f"Model parameters: {kwargs}")
        
        # Extract file_context from kwargs
        file_context = kwargs.pop("file_context", None)
        
        langchain_messages = await self.convert_messages(messages, context, context_strategy, file_context)
        logger.info(f"Converted to {len(langchain_messages)} langchain messages")
        
        response = await self.model.agenerate([langchain_messages])
        
        result = response
        title = None
        
        # Generate title if this is the first message
        if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:
            logger.info("First message detected, generating title")
            original_content = self._extract_original_user_content(messages)
            title = await self.generate_title(original_content)
            
        logger.info(f"Response generated successfully. Title: {title}")
        return result, title

    async def generate_streaming_response(self, messages: List[Dict[str, str]], context: Optional[str] = None, context_strategy: str = "enhance_first", **kwargs) -> AsyncGenerator[Dict[str, str], None]:
        """Generate a streaming response from the model.
        
        Processes the messages and yields response chunks and metadata as they become
        available. Also generates a title if this is the first message.

        Args:
            messages: List of message dictionaries to process
            context: Optional RAG context to include in the prompt
            context_strategy: How to integrate context ("system", "enhance_first", "separate_message")
            **kwargs: Additional parameters for the model (temperature, max_tokens, etc.)

        Yields:
            Dictionary containing either:
                - Content chunks with type "content"
                - Final metadata with type "metadata" including title if applicable

        Raises:
            ValueError: If the model is not initialized
        """
        if not self.model:
            raise ValueError("Model not initialized. Call initialize() first.")
        
        logger.info(f"Starting streaming response with {len(messages)} messages, context_strategy: {context_strategy}")
        logger.info(f"Model parameters: {kwargs}")
        
        # Extract file_context from kwargs
        file_context = kwargs.pop("file_context", None)
        
        langchain_messages = await self.convert_messages(messages, context, context_strategy, file_context)
        logger.info(f"Converted to {len(langchain_messages)} langchain messages for streaming")
        
        chunk_count = 0
        async for event in self.model.astream_events(langchain_messages):
            
            # Log the full event structure for debugging
            if event["event"] == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
            
            if event["event"] == "on_tool_start":
                # Tool execution started
                tool_name = event["name"]
                tool_input = event["data"]["input"]
                logger.info(f"Tool started: {tool_name} with input: {tool_input}")
                yield {
                    "type": "tool_call",
                    "tool_name": tool_name,
                    "tool_args": tool_input,
                    "tool_call_id": event.get("run_id", "")
                }
                
            elif event["event"] == "on_tool_end":
                # Tool execution completed
                tool_name = event["name"]
                tool_output = event["data"]["output"]
                logger.info(f"Tool completed: {tool_name}")
                yield {
                    "type": "tool_result",
                    "tool_name": tool_name,
                    "tool_result": tool_output,
                    "tool_call_id": event.get("run_id", "")
                }
                
            elif event["event"] == "on_tool_error":
                # Tool execution failed
                tool_name = event["name"]
                error = str(event["data"]["error"])
                logger.error(f"Tool error: {tool_name} - {error}")
                yield {
                    "type": "tool_error",
                    "tool_name": tool_name,
                    "error": error,
                    "tool_call_id": event.get("run_id", "")
                }
                
            elif event["event"] == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                
                # Handle tool calls - yield immediately for UI feedback
                if hasattr(chunk, 'tool_calls') and chunk.tool_calls:
                    for tool_call in chunk.tool_calls:
                        # Only yield if this is a complete tool call (has name and args)
                        if tool_call.get("name") and tool_call.get("args") is not None:
                            logger.info(f"Tool call detected: {tool_call}")
                            yield {
                                "type": "tool_call",
                                "tool_name": tool_call.get("name", "unknown"),
                                "tool_args": tool_call.get("args", {}),
                                "tool_call_id": tool_call.get("id", "")
                            }
                
                # Handle tool call chunks (for streaming tool calls)
                if hasattr(chunk, 'tool_call_chunks') and chunk.tool_call_chunks:
                    for tool_call_chunk in chunk.tool_call_chunks:
                        logger.info(f"Tool call chunk: {tool_call_chunk}")
                        yield {
                            "type": "tool_call_chunk",
                            "tool_name": tool_call_chunk.get("name", "unknown"),
                            "tool_args": tool_call_chunk.get("args", {}),
                            "tool_call_id": tool_call_chunk.get("id", "")
                        }
                
                # Handle regular content
                if chunk.content:
                    chunk_count += 1
                    logger.debug(f"Streaming chunk {chunk_count}: {chunk.content[:50]}{'...' if len(chunk.content) > 50 else ''}")
                    yield {
                        "type": "content",
                        "content": chunk.content
                    }
                    
            elif event["event"] == "on_chat_model_end":
                output = event["data"]["output"]
                logger.info(f"Model end - finish_reason: {output.response_metadata.get('finish_reason')}")
                logger.info(f"Final output tool calls: {getattr(output, 'tool_calls', [])}")
                
                # Check if we need to execute tools
                # Note: Gemini returns 'STOP' even with tool calls, so we check for tool_calls presence
                has_tool_calls = hasattr(output, 'tool_calls') and output.tool_calls
                finish_reason = output.response_metadata.get('finish_reason')
                should_execute_tools = has_tool_calls and (finish_reason == 'tool_calls' or finish_reason == 'STOP')
                
                if should_execute_tools:
                    logger.info(f"Executing {len(output.tool_calls)} tool calls")
                    
                    # Execute each tool call
                    for tool_call in output.tool_calls:
                        tool_name = tool_call["name"]
                        tool_args = tool_call["args"]
                        tool_id = tool_call["id"]
                        
                        logger.info(f"Executing tool: {tool_name} with args: {tool_args}")
                        
                        try:
                            # Find and execute the tool
                            tool_function = None
                            for tool in self.tools:
                                if tool.name == tool_name:
                                    tool_function = tool
                                    break
                            
                            if tool_function:
                                # Execute the tool
                                tool_result = await tool_function.ainvoke(tool_args)
                                logger.info(f"Tool {tool_name} completed successfully")
                                
                                yield {
                                    "type": "tool_result",
                                    "tool_name": tool_name,
                                    "tool_result": tool_result,
                                    "tool_call_id": tool_id
                                }
                                
                                # Now get the model's response with the tool result
                                from langchain_core.messages import ToolMessage
                                
                                # Add explicit citation reminder with tool result
                                citation_reminder = f"""IMPORTANT: Respond in the SAME language as the user's question. If user asked in Arabic, respond in Arabic. If in English, respond in English.

{str(tool_result)}

CITATION RULES: Put [1], [2], [3] after EVERY fact. Example: "Price is $799 [1]" NOT "Price is $799"
SOURCES FORMAT: [1] [Title - Source](URL) with clickable links
LANGUAGE: Match the user's original language in your response"""
                                
                                messages_with_tool = langchain_messages + [
                                    output,
                                    ToolMessage(content=citation_reminder, tool_call_id=tool_id)
                                ]
                                
                                # Stream the model's response with tool results
                                async for follow_up_event in self.model.astream_events(messages_with_tool):
                                    if follow_up_event["event"] == "on_chat_model_stream":
                                        follow_up_chunk = follow_up_event["data"]["chunk"]
                                        if follow_up_chunk.content:
                                            chunk_count += 1
                                            yield {
                                                "type": "content",
                                                "content": follow_up_chunk.content
                                            }
                                    elif follow_up_event["event"] == "on_chat_model_end":
                                        follow_up_output = follow_up_event["data"]["output"]
                                        
                                        result = {
                                            "type": "metadata",
                                            "content": follow_up_output.content,
                                            "model_name": follow_up_output.response_metadata.get("model_name", ""),
                                            "finish_reason": follow_up_output.response_metadata.get("finish_reason", ""),
                                            "token_usage": {
                                                "prompt_tokens": follow_up_output.usage_metadata.get("input_tokens", 0),
                                                "completion_tokens": follow_up_output.usage_metadata.get("output_tokens", 0),
                                                "total_tokens": follow_up_output.usage_metadata.get("total_tokens", 0)
                                            },
                                            "run_id": follow_up_event.get("run_id", ""),
                                            "model_metadata": follow_up_output.response_metadata if hasattr(follow_up_output, 'response_metadata') else {}
                                        }
                                        
                                        # Generate title for first message
                                        if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:
                                            try:
                                                original_content = self._extract_original_user_content(messages)
                                                title = await self.generate_title(original_content)
                                                result["title"] = title
                                            except Exception as e:
                                                logger.warning(f"Failed to generate title: {e}")
                                                result["title"] = "Chat"
                                        
                                        yield result
                                        return
                                        
                            else:
                                error_msg = f"Tool {tool_name} not found"
                                logger.error(error_msg)
                                yield {
                                    "type": "tool_error",
                                    "tool_name": tool_name,
                                    "error": error_msg,
                                    "tool_call_id": tool_id
                                }
                                
                        except Exception as e:
                            error_msg = f"Tool execution error: {str(e)}"
                            logger.error(f"Tool {tool_name} failed: {error_msg}")
                            yield {
                                "type": "tool_error",
                                "tool_name": tool_name,
                                "error": error_msg,
                                "tool_call_id": tool_id
                            }
                
                else:
                    # No tool calls, normal response
                    logger.info(f"Streaming completed. Total chunks: {chunk_count}")
                    logger.info(f"Final response length: {len(output.content)} chars")
                    
                    result = {
                        "type": "metadata",
                        "content": output.content,
                        "model_name": output.response_metadata.get("model_name", ""),
                        "finish_reason": output.response_metadata.get("finish_reason", ""),
                        "token_usage": {
                            "prompt_tokens": output.usage_metadata.get("input_tokens", 0),
                            "completion_tokens": output.usage_metadata.get("output_tokens", 0),
                            "total_tokens": output.usage_metadata.get("total_tokens", 0)
                        },
                        "run_id": event.get("run_id", ""),
                        "model_metadata": event.get("metadata", {})
                    }
                    
                    logger.info(f"Token usage: {result['token_usage']}")
                    logger.info(f"Finish reason: {result['finish_reason']}")
                    
                    # Generate title if this is the first message
                    if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:
                        logger.info("First message detected, generating title for streaming response")
                        original_content = self._extract_original_user_content(messages)
                        title = await self.generate_title(original_content)
                        result["title"] = title
                        logger.info(f"Generated title for streaming: {title}")
                    
                    yield result 
            for i, line in enumerate(lines):

                if line.strip() and not line.strip().startswith("IMPORTANT:") and not line.strip().startswith("Remember:"):

                    return

        

        # Return without value to end async generator cleanly

        return



    async def generate_title(self, message: str) -> str:

        """Generate a title based on the first message.

        

        Uses the model to generate a concise title (4-5 words) that captures

        the main topic or intent of the conversation.



        Args:

            message: The first message of the conversation



        Returns:

            A short, concise title for the conversation



        Raises:

            ValueError: If the model is not initialized

        """

        if not self.model:

            raise ValueError("Model not initialized. Call initialize() first.")

        

        # Safe logging that handles non-ASCII characters

        try:

            logger.info(f"Generating title for message: {message[:100]}{'...' if len(message) > 100 else ''}")

        except UnicodeEncodeError:

            logger.info(f"Generating title for message: [Non-ASCII content, length: {len(message)}]")

        

        # Create a prompt for title generation

        title_prompt = f"""Based on the following message, generate a short, concise title (max 4-5 words) that captures the main topic or intent:



        Message: {message}



        Title:"""

        

        logger.debug(f"Title generation prompt: {title_prompt}")

        

        # Use the model to generate the title

        response = await self.model.agenerate([[HumanMessage(content=title_prompt)]])

        title = response.generations[0][0].text.strip()

        

        logger.info(f"Generated title: '{title}'")

        return title



    async def generate_response(self, messages: List[Dict[str, str]], context: Optional[str] = None, context_strategy: str = "enhance_first", **kwargs) -> Tuple[Dict[str, str], Optional[str]]:

        """Generate a response from the model.

        

        Processes the messages and returns both the model's response and an optional

        conversation title if this is the first message.



        Args:

            messages: List of message dictionaries to process

            context: Optional RAG context to include in the prompt

            context_strategy: How to integrate context ("system", "enhance_first", "separate_message")

            **kwargs: Additional parameters for the model (temperature, max_tokens, etc.)



        Returns:

            A tuple containing:

                - The model's response with content and metadata

                - An optional title (None if not a first message)



        Raises:

            ValueError: If the model is not initialized

        """

        if not self.model:

            raise ValueError("Model not initialized. Call initialize() first.")

        

        logger.info(f"Generating response with {len(messages)} messages, context_strategy: {context_strategy}")

        logger.info(f"Model parameters: {kwargs}")

        # Extract file_context from kwargs
        file_context = kwargs.pop("file_context", None)

        langchain_messages = await self.convert_messages(messages, context, context_strategy, file_context)

        logger.info(f"Converted to {len(langchain_messages)} langchain messages")

        

        response = await self.model.agenerate([langchain_messages])

        

        result = response

        title = None

        

        # Generate title if this is the first message

        if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:

            logger.info("First message detected, generating title")

            original_content = self._extract_original_user_content(messages)

            title = await self.generate_title(original_content)

            

        logger.info(f"Response generated successfully. Title: {title}")

        return result, title



    async def generate_streaming_response(self, messages: List[Dict[str, str]], context: Optional[str] = None, context_strategy: str = "enhance_first", **kwargs) -> AsyncGenerator[Dict[str, str], None]:

        """Generate a streaming response from the model.

        

        Processes the messages and yields response chunks and metadata as they become

        available. Also generates a title if this is the first message.



        Args:

            messages: List of message dictionaries to process

            context: Optional RAG context to include in the prompt

            context_strategy: How to integrate context ("system", "enhance_first", "separate_message")

            **kwargs: Additional parameters for the model (temperature, max_tokens, etc.)



        Yields:

            Dictionary containing either:

                - Content chunks with type "content"

                - Final metadata with type "metadata" including title if applicable



        Raises:

            ValueError: If the model is not initialized

        """

        if not self.model:

            raise ValueError("Model not initialized. Call initialize() first.")

        

        logger.info(f"Starting streaming response with {len(messages)} messages, context_strategy: {context_strategy}")

        logger.info(f"Model parameters: {kwargs}")

        # Extract file_context from kwargs
        file_context = kwargs.pop("file_context", None)

        langchain_messages = await self.convert_messages(messages, context, context_strategy, file_context)

        logger.info(f"Converted to {len(langchain_messages)} langchain messages for streaming")

        

        chunk_count = 0

        async for event in self.model.astream_events(langchain_messages):

            

            # Log the full event structure for debugging

            if event["event"] == "on_chat_model_stream":

                chunk = event["data"]["chunk"]
            
            if event["event"] == "on_tool_start":

                # Tool execution started

                tool_name = event["name"]

                tool_input = event["data"]["input"]

                logger.info(f"Tool started: {tool_name} with input: {tool_input}")

                yield {

                    "type": "tool_call",

                    "tool_name": tool_name,

                    "tool_args": tool_input,

                    "tool_call_id": event.get("run_id", "")

                }

                

            elif event["event"] == "on_tool_end":

                # Tool execution completed

                tool_name = event["name"]

                tool_output = event["data"]["output"]

                logger.info(f"Tool completed: {tool_name}")

                yield {

                    "type": "tool_result",

                    "tool_name": tool_name,

                    "tool_result": tool_output,

                    "tool_call_id": event.get("run_id", "")

                }

                

            elif event["event"] == "on_tool_error":

                # Tool execution failed

                tool_name = event["name"]

                error = str(event["data"]["error"])

                logger.error(f"Tool error: {tool_name} - {error}")

                yield {

                    "type": "tool_error",

                    "tool_name": tool_name,

                    "error": error,

                    "tool_call_id": event.get("run_id", "")

                }

                

            elif event["event"] == "on_chat_model_stream":

                chunk = event["data"]["chunk"]

                

                # Handle tool calls - yield immediately for UI feedback

                if hasattr(chunk, 'tool_calls') and chunk.tool_calls:

                    for tool_call in chunk.tool_calls:

                        # Only yield if this is a complete tool call (has name and args)

                        if tool_call.get("name") and tool_call.get("args") is not None:

                            logger.info(f"Tool call detected: {tool_call}")

                            yield {

                                "type": "tool_call",

                                "tool_name": tool_call.get("name", "unknown"),

                                "tool_args": tool_call.get("args", {}),

                                "tool_call_id": tool_call.get("id", "")

                            }

                

                # Handle tool call chunks (for streaming tool calls)

                if hasattr(chunk, 'tool_call_chunks') and chunk.tool_call_chunks:

                    for tool_call_chunk in chunk.tool_call_chunks:

                        logger.info(f"Tool call chunk: {tool_call_chunk}")

                        yield {

                            "type": "tool_call_chunk",

                            "tool_name": tool_call_chunk.get("name", "unknown"),

                            "tool_args": tool_call_chunk.get("args", {}),

                            "tool_call_id": tool_call_chunk.get("id", "")

                        }

                

                # Handle regular content

                if chunk.content:

                    chunk_count += 1

                    logger.debug(f"Streaming chunk {chunk_count}: {chunk.content[:50]}{'...' if len(chunk.content) > 50 else ''}")

                    yield {

                        "type": "content",

                        "content": chunk.content

                    }

                    

            elif event["event"] == "on_chat_model_end":

                output = event["data"]["output"]

                logger.info(f"Model end - finish_reason: {output.response_metadata.get('finish_reason')}")

                logger.info(f"Final output tool calls: {getattr(output, 'tool_calls', [])}")

                

                # Check if we need to execute tools

                # Note: Gemini returns 'STOP' even with tool calls, so we check for tool_calls presence

                has_tool_calls = hasattr(output, 'tool_calls') and output.tool_calls

                finish_reason = output.response_metadata.get('finish_reason')

                should_execute_tools = has_tool_calls and (finish_reason == 'tool_calls' or finish_reason == 'STOP')

                

                if should_execute_tools:

                    logger.info(f"Executing {len(output.tool_calls)} tool calls")

                    

                    # Execute each tool call

                    for tool_call in output.tool_calls:

                        tool_name = tool_call["name"]

                        tool_args = tool_call["args"]

                        tool_id = tool_call["id"]

                        

                        logger.info(f"Executing tool: {tool_name} with args: {tool_args}")

                        

                        try:

                            # Find and execute the tool

                            tool_function = None

                            for tool in self.tools:

                                if tool.name == tool_name:

                                    tool_function = tool

                                    break

                            

                            if tool_function:

                                # Execute the tool

                                tool_result = await tool_function.ainvoke(tool_args)

                                logger.info(f"Tool {tool_name} completed successfully")

                                

                                yield {

                                    "type": "tool_result",

                                    "tool_name": tool_name,

                                    "tool_result": tool_result,

                                    "tool_call_id": tool_id

                                }

                                

                                # Now get the model's response with the tool result

                                from langchain_core.messages import ToolMessage

                                

                                # Add explicit citation reminder with tool result

                                citation_reminder = f"""IMPORTANT: Respond in the SAME language as the user's question. If user asked in Arabic, respond in Arabic. If in English, respond in English.


{str(tool_result)}



CITATION RULES: Put [1], [2], [3] after EVERY fact. Example: "Price is $799 [1]" NOT "Price is $799"
SOURCES FORMAT: [1] [Title - Source](URL) with clickable links
LANGUAGE: Match the user's original language in your response"""
                                

                                messages_with_tool = langchain_messages + [

                                    output,

                                    ToolMessage(content=citation_reminder, tool_call_id=tool_id)

                                ]

                                

                                # Stream the model's response with tool results

                                async for follow_up_event in self.model.astream_events(messages_with_tool):

                                    if follow_up_event["event"] == "on_chat_model_stream":

                                        follow_up_chunk = follow_up_event["data"]["chunk"]

                                        if follow_up_chunk.content:

                                            chunk_count += 1

                                            yield {

                                                "type": "content",

                                                "content": follow_up_chunk.content

                                            }

                                    elif follow_up_event["event"] == "on_chat_model_end":

                                        follow_up_output = follow_up_event["data"]["output"]

                                        

                                        result = {

                                            "type": "metadata",

                                            "content": follow_up_output.content,

                                            "model_name": follow_up_output.response_metadata.get("model_name", ""),

                                            "finish_reason": follow_up_output.response_metadata.get("finish_reason", ""),

                                            "token_usage": {

                                                "prompt_tokens": follow_up_output.usage_metadata.get("input_tokens", 0),

                                                "completion_tokens": follow_up_output.usage_metadata.get("output_tokens", 0),

                                                "total_tokens": follow_up_output.usage_metadata.get("total_tokens", 0)

                                            },

                                            "run_id": follow_up_event.get("run_id", ""),

                                            "model_metadata": follow_up_output.response_metadata if hasattr(follow_up_output, 'response_metadata') else {}

                                        }

                                        

                                        # Generate title for first message

                                        if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:

                                            try:

                                                original_content = self._extract_original_user_content(messages)

                                                title = await self.generate_title(original_content)

                                                result["title"] = title

                                            except Exception as e:

                                                logger.warning(f"Failed to generate title: {e}")

                                                result["title"] = "Chat"

                                        

                                        yield result

                                        return

                                        

                            else:

                                error_msg = f"Tool {tool_name} not found"

                                logger.error(error_msg)

                                yield {

                                    "type": "tool_error",

                                    "tool_name": tool_name,

                                    "error": error_msg,

                                    "tool_call_id": tool_id

                                }

                                

                        except Exception as e:

                            error_msg = f"Tool execution error: {str(e)}"

                            logger.error(f"Tool {tool_name} failed: {error_msg}")

                            yield {

                                "type": "tool_error",

                                "tool_name": tool_name,

                                "error": error_msg,

                                "tool_call_id": tool_id

                            }

                

                else:

                    # No tool calls, normal response

                    logger.info(f"Streaming completed. Total chunks: {chunk_count}")

                    logger.info(f"Final response length: {len(output.content)} chars")

                    

                    result = {

                        "type": "metadata",

                        "content": output.content,

                        "model_name": output.response_metadata.get("model_name", ""),

                        "finish_reason": output.response_metadata.get("finish_reason", ""),

                        "token_usage": {

                            "prompt_tokens": output.usage_metadata.get("input_tokens", 0),

                            "completion_tokens": output.usage_metadata.get("output_tokens", 0),

                            "total_tokens": output.usage_metadata.get("total_tokens", 0)

                        },

                        "run_id": event.get("run_id", ""),

                        "model_metadata": event.get("metadata", {})

                    }

                    

                    logger.info(f"Token usage: {result['token_usage']}")

                    logger.info(f"Finish reason: {result['finish_reason']}")

                    

                    # Generate title if this is the first message

                    if len(messages) == 1 and messages[0]["role"] == MessageRole.USER.value:

                        logger.info("First message detected, generating title for streaming response")

                        original_content = self._extract_original_user_content(messages)

                        title = await self.generate_title(original_content)

                        result["title"] = title

                        logger.info(f"Generated title for streaming: {title}")

                    

                    yield result 
