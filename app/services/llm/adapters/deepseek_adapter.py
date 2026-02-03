from typing import List, Dict
from langchain_deepseek import ChatDeepSeek
from app.enums import ModelName, Vendor
from app.core.config import settings
from .base import BaseModelAdapter
import logging

logger = logging.getLogger(__name__)

class DeepSeekAdapter(BaseModelAdapter):
    vendor = Vendor.DEEPSEEK
    api_key_attr = 'DEEPSEEK_API_KEY'
    config_attrs = {
        'temperature': 'DEEPSEEK_TEMPERATURE'
    }

    def initialize(self, api_key: str, model_name: str, **kwargs) -> None:
        # Build initialization parameters
        init_params = {
            'model': model_name,
            'api_key': api_key,
            'temperature': kwargs.get('temperature', 0.7),
            'streaming': True,
            'stream_usage': True,
        }
        
        # Add base_url if provided (for custom deployments like Modal)
        # Priority: kwargs > settings > default (None)
        base_url = kwargs.get('base_url')
        if not base_url:
            # Try to get from settings
            try:
                base_url = settings.DEEPSEEK_BASE_URL
            except AttributeError:
                base_url = None
        
        if base_url:
            # Ensure URL doesn't end with trailing slash (ChatDeepSeek may append /v1)
            base_url = base_url.rstrip('/')
            # ChatDeepSeek uses 'api_base' parameter (not 'openai_api_base') for custom endpoints
            init_params['api_base'] = base_url
            logger.info(f"Using custom DeepSeek base_url: {base_url}")
        else:
            logger.info("Using default DeepSeek API endpoint (no custom base_url configured)")
        
        base_model = ChatDeepSeek(**init_params)
        # Note: Modal DeepSeek deployment doesn't support tool_choice="auto"
        # For now, don't bind tools to avoid the "auto" tool choice error
        # TODO: Re-enable tools once Modal deployment supports auto tool choice
        # or configure the deployment with --enable-auto-tool-choice flag
        self.model = base_model
        # self.model = base_model.bind_tools(self.tools, tool_choice=None)  # Disabled due to Modal limitation
        self.current_api_key = api_key