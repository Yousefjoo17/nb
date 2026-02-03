from typing import List, Dict
from langchain_openai import ChatOpenAI
from app.enums import ModelName, Vendor
from .base import BaseModelAdapter

class OpenAIAdapter(BaseModelAdapter):
    vendor = Vendor.OPENAI
    api_key_attr = 'OPENAI_API_KEY'
    config_attrs = {
        'temperature': 'OPENAI_TEMPERATURE'
    }

    def initialize(self, api_key: str, model_name: str, **kwargs) -> None:
        base_model = ChatOpenAI(
            openai_api_key=api_key,
            model=model_name or kwargs.get('model_name', ModelName.GPT_4O_MINI),
            temperature=kwargs.get('temperature', 0.7),
            streaming=True,
            stream_usage=True
        )
        # Bind web search tools for normal chat by default
        self.model = base_model.bind_tools(self.web_search_tools, tool_choice="auto")
        self.current_api_key = api_key 