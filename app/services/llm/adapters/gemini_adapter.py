from typing import List, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from app.enums import ModelName, Vendor
from .base import BaseModelAdapter

class GeminiAdapter(BaseModelAdapter):
    vendor = Vendor.GEMINI
    config_attrs = {
        'temperature': 'GEMINI_TEMPERATURE'
    }

    def initialize(self, api_key: str, model_name: str, **kwargs) -> None:
        base_model = ChatGoogleGenerativeAI(
            model=model_name or kwargs.get('model_name', ModelName.GEMINI_1_5_FLASH),
            google_api_key=api_key,
            temperature=kwargs.get('temperature', 0.7),
            convert_system_message_to_human=True,
            model_kwargs={
                "streaming": True, 
                "streamUsage": True,
                # Enable function calling for Gemini
                "tools": None  # This will be set by bind_tools
            }
        )
        # Bind tools to the model with strict mode for better tool calling
        self.model = base_model.bind_tools(self.tools, tool_choice="auto")
        self.current_api_key = api_key 