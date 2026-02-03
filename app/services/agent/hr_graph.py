from typing import Dict, Any
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import logging

logger = logging.getLogger(__name__)


def build_hr_graph(bound_model, original_tools=None):
    """Build a clean LangGraph agent using prebuilt ReAct agent."""
    
    if original_tools:
        logger.info(f"Creating ReAct agent with {len(original_tools)} tools")
        # Use the prebuilt ReAct agent - it handles all the message flow correctly
        agent = create_react_agent(bound_model, original_tools)
        logger.info("Successfully created ReAct agent with tools")
        return agent
    else:
        logger.info("Creating ReAct agent without tools")
        # Create agent without tools
        agent = create_react_agent(bound_model, [])
        logger.info("Successfully created ReAct agent without tools")
        return agent



