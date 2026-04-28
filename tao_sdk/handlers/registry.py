"""Handler registry for TAO SDK.

Discovers execution handlers via Python entry points (group: tao_sdk.handlers).
Platform packages (e.g., tao-sdk-lepton) register their handler class as an
entry point, and the SDK discovers them at runtime without hard imports.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_HANDLER_CACHE: dict[str, type] = {}


def get_handler_class(backend_type: str) -> type:
    """Load a handler class by backend type name.

    Searches Python entry points in the ``tao_sdk.handlers`` group.
    Results are cached after first lookup.

    Args:
        backend_type: Backend name (e.g., 'lepton', 'brev').

    Returns:
        The handler class (not an instance).

    Raises:
        NotImplementedError: If no handler is found for the backend type.
    """
    if backend_type in _HANDLER_CACHE:
        return _HANDLER_CACHE[backend_type]

    # Try entry points
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group="tao_sdk.handlers")
        for ep in eps:
            if ep.name == backend_type:
                cls = ep.load()
                _HANDLER_CACHE[backend_type] = cls
                logger.debug("Loaded handler '%s' from entry point: %s", backend_type, ep.value)
                return cls
    except Exception as e:
        logger.debug("Entry point discovery failed for '%s': %s", backend_type, e)

    # Fallback: try direct import for in-repo development
    # (before the package is installed as a separate wheel)
    _FALLBACK_IMPORTS = {
        "lepton": ("tao_sdk.handlers.lepton", "LeptonHandler"),
        "brev": ("tao_sdk_brev.handler", "BrevHandler"),
        "slurm": ("tao_sdk.handlers.slurm", "SlurmHandler"),
        "docker": ("tao_sdk.handlers.docker", "DockerHandler"),
        "local-docker": ("tao_sdk.handlers.docker", "DockerHandler"),
    }
    if backend_type in _FALLBACK_IMPORTS:
        module_path, class_name = _FALLBACK_IMPORTS[backend_type]
        try:
            import importlib
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            _HANDLER_CACHE[backend_type] = cls
            logger.debug("Loaded handler '%s' via fallback import: %s.%s",
                         backend_type, module_path, class_name)
            return cls
        except ImportError:
            pass

    available = list(_HANDLER_CACHE.keys())
    raise NotImplementedError(
        f"Backend '{backend_type}' not found. "
        f"Install a handler package (e.g., pip install tao-sdk-{backend_type}) "
        f"or check that the package registers a tao_sdk.handlers entry point. "
        f"Currently available: {available or 'none'}"
    )


def clear_cache():
    """Clear the handler class cache. Useful for testing."""
    _HANDLER_CACHE.clear()
