from typing import Dict, Any
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import logging

logger = logging.getLogger(__name__)


def build_tech_consultant_graph(bound_model, original_tools=None):
    """Build a LangGraph agent for Tech Consultant using prebuilt ReAct agent."""
    
    if original_tools:
        logger.info(f"Creating Tech Consultant ReAct agent with {len(original_tools)} tools")
        # Use the prebuilt ReAct agent - it handles all the message flow correctly
        agent = create_react_agent(bound_model, original_tools)
        logger.info("Successfully created Tech Consultant ReAct agent with tools")
        return agent
    else:
        logger.info("Creating Tech Consultant ReAct agent without tools")
        # Create agent without tools
        agent = create_react_agent(bound_model, [])
        logger.info("Successfully created Tech Consultant ReAct agent without tools")
        return agent

