"""Internal module-loading and DLPack protocol helpers for ArrayBridge."""

import importlib
from types import ModuleType


def _ensure_module(module_name: str) -> ModuleType:
    """Import a required module or raise an informative ImportError."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Module {module_name} is required for this operation but is not installed"
        ) from exc


def _supports_dlpack(obj: object) -> bool:
    """Return whether an object exposes a standard DLPack export protocol."""
    return any(
        callable(getattr(obj, attribute, None))
        for attribute in ("__dlpack__", "toDlpack", "to_dlpack")
    )
