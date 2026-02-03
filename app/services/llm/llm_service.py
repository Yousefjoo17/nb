from typing import List, Dict, AsyncGenerator, Optional, Tuple
import logging
from app.core.config import settings
from app.enums import Vendor
from app.services.llm.adapters import BaseModelAdapter
from app.services.llm.registry import ModelAdapterRegistry

# Configure logger
logger = logging.getLogger(__name__)

class LLMService:
    def __init__(
        self,
        registry: Optional[ModelAdapterRegistry] = None,
        settings_provider: Optional[object] = None
    ):
        self.registry = registry or ModelAdapterRegistry()
        self.settings = settings_provider or settings
        self.adapters: Dict[Vendor, BaseModelAdapter] = {}
        self.model_instances: Dict[Tuple[Vendor, str], BaseModelAdapter] = {}  # (vendor, model_name) -> adapter
        # Auto-discover adapters but don't initialize them yet
        self.registry.auto_discover_adapters()

    def _get_adapter_instance(self, vendor: Vendor) -> BaseModelAdapter:
        """Get or create a base adapter instance for the given vendor."""
        if vendor not in self.adapters:
            adapter_class = self.registry.get_adapter_class(vendor)
            if not adapter_class:
                raise ValueError(f"No adapter registered for vendor {vendor}")
            
            adapter = adapter_class()
            self.adapters[vendor] = adapter
        return self.adapters[vendor]

    def _ensure_adapter_initialized(self, vendor: Vendor, model_name: str = None, api_key: str = None) -> BaseModelAdapter:
        """Ensure the adapter for the given vendor and model is initialized."""
        # If no API key provided, try to get it from environment variables
        if not api_key:
            # Get the adapter class to find the API key attribute
            adapter_class = self.registry.get_adapter_class(vendor)
            if not adapter_class:
                raise ValueError(f"No adapter registered for vendor {vendor}")
            
            # Get API key from environment using the adapter's api_key_attr
            api_key_attr = getattr(adapter_class, 'api_key_attr', None)
            if api_key_attr:
                api_key = getattr(self.settings, api_key_attr, None)
                logger.info(f"Using API key from settings.{api_key_attr}")
            
            if not api_key:
                raise ValueError(f"API key is required for {vendor}. Either provide it explicitly or set the {api_key_attr} environment variable.")
            
        # Check if we have a cached instance and if its API key matches
        cache_key = (vendor, model_name)
        cached_adapter = self.model_instances.get(cache_key)
        
        # If we have a cached instance, check if API key matches
        if cached_adapter and hasattr(cached_adapter, 'current_api_key'):
            if cached_adapter.current_api_key != api_key:
                # API key changed, remove from cache
                del self.model_instances[cache_key]
                cached_adapter = None
                logger.info(f"API key changed for {vendor}, invalidating cache")
        
        if cached_adapter:
            logger.info(f"Using cached instance for {vendor} with model {model_name}")
            return cached_adapter
        
        # If we don't have a cached instance or API key changed, create and initialize it
        adapter_class = self.registry.get_adapter_class(vendor)
        if not adapter_class:
            raise ValueError(f"No adapter registered for vendor {vendor}")
        
        # Create a new adapter instance for this model
        new_adapter = adapter_class()
        new_adapter.initialize(api_key=api_key, model_name=model_name)
        new_adapter.current_api_key = api_key  # Store current API key for comparison
        
        # Cache the new instance
        self.model_instances[cache_key] = new_adapter
        logger.info(f"Initialized new {vendor} adapter instance for model: {model_name}")
        return new_adapter

    def clear_model_cache(self):
        """Clear all cached model instances."""
        self.model_instances.clear()
        logger.info("Cleared model instance cache")

    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        model_provider: Vendor = None,
        model_name: str = None,
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 3000,
        context: Optional[str] = None,
        file_context: Optional[str] = None
    ) -> str:
        # Use default provider if none specified
        provider = model_provider or Vendor(self.settings.DEFAULT_MODEL_PROVIDER)
        
        # Get or create model-specific adapter
        adapter = self._ensure_adapter_initialized(provider, model_name, api_key)
        
        # Get response from the selected model adapter
        response = await adapter.generate_response(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            file_context=file_context
        )
        return response

    async def generate_streaming_response(
        self,
        messages: List[Dict[str, str]],
        model_provider: Vendor = None,
        model_name: str = None,
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 3000,
        context: Optional[str] = None,
        file_context: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, str], None]:
        # Use default provider if none specified
        provider = model_provider or Vendor(self.settings.DEFAULT_MODEL_PROVIDER)
        
        # Get or create model-specific adapter
        adapter = self._ensure_adapter_initialized(provider, model_name, api_key)
        
        # Get streaming response from the selected model adapter
        async for chunk in adapter.generate_streaming_response(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            file_context=file_context
        ):
            yield chunk 

    def get_bound_model(
        self,
        model_provider: Vendor = None,
        model_name: str = None,
        api_key: str = None,
        temperature: float = 0.7,
    ):
        """Return the underlying bound LangChain chat model for use in LangGraph."""
        provider = model_provider or Vendor(self.settings.DEFAULT_MODEL_PROVIDER)
        adapter = self._ensure_adapter_initialized(provider, model_name, api_key)
        # Optionally you could rebind temperature per-call if provider supports it
        return adapter.model

    def get_web_search_tools(
        self,
        model_provider: Vendor = None,
        model_name: str = None,
        api_key: str = None,
    ):
        """Get web search tools from the appropriate adapter."""
        provider = model_provider or Vendor(self.settings.DEFAULT_MODEL_PROVIDER)
        adapter = self._ensure_adapter_initialized(provider, model_name, api_key)
        return getattr(adapter, "web_search_tools", [])