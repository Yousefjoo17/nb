from typing import List, Dict, Type, Optional
import logging
from app.enums import Vendor
from app.services.llm.adapters import BaseModelAdapter
import importlib
import inspect
from pathlib import Path

# Configure logger
logger = logging.getLogger(__name__)

class ModelAdapterRegistry:
    def __init__(self, adapters_dir: Optional[Path] = None):
        self._adapters: Dict[Vendor, Type[BaseModelAdapter]] = {}
        self._adapters_dir = adapters_dir or Path(__file__).parent / "adapters"

    def register(self, adapter_class: Type[BaseModelAdapter]) -> None:
        """Register a new model adapter."""
        self._adapters[adapter_class.vendor] = adapter_class
        logger.debug(f"Registered adapter for vendor: {adapter_class.vendor}")

    def get_adapter_class(self, vendor: Vendor) -> Type[BaseModelAdapter]:
        """Get the adapter class for a vendor."""
        return self._adapters.get(vendor)

    def get_available_adapters(self) -> List[Vendor]:
        """Get list of available adapter vendors."""
        return list(self._adapters.keys())

    def auto_discover_adapters(self) -> None:
        """Auto-discover and register adapters from the adapters directory."""
        for file in self._adapters_dir.glob("*.py"):
            if file.name.startswith("_") or file.name == "base.py":
                continue
            
            module_name = f"app.services.llm.adapters.{file.stem}"
            try:
                module = importlib.import_module(module_name)
                for name, obj in inspect.getmembers(module):
                    if (inspect.isclass(obj) 
                        and issubclass(obj, BaseModelAdapter) 
                        and obj != BaseModelAdapter):
                        self.register(obj)
                        logger.info(f"Discovered and registered adapter: {name} from {module_name}")
            except Exception as e:
                logger.error(f"Error loading adapter from {module_name}: {e}", exc_info=True)

    def clear(self) -> None:
        """Clear all registered adapters. Useful for testing."""
        self._adapters.clear()
        logger.info("Cleared all registered adapters") 