"""RFS2: experimental chunked storage container for neural-network tensors.

Fractal discovery is exposed lazily so ordinary Archive users do not load the
NumPy/Safetensors analysis path unless they request it.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .reader import RFS2Reader
from .writer import RFS2Writer
from .compactor import compact_family_lineage


_DISCOVERY_EXPORTS = {
    "DiscoveryConfig",
    "FractalBlock",
    "FractalPatternDiscoverer",
    "discover_fractal_patterns",
    "iter_tensor_blocks",
    "iter_safetensors_blocks",
}


def __getattr__(name: str) -> Any:
    if name not in _DISCOVERY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".fractal_discovery", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DISCOVERY_EXPORTS)


__all__ = [
    "RFS2Reader",
    "RFS2Writer",
    "compact_family_lineage",
    "DiscoveryConfig",
    "FractalBlock",
    "FractalPatternDiscoverer",
    "discover_fractal_patterns",
    "iter_tensor_blocks",
    "iter_safetensors_blocks",
]

__version__ = "2.0.6-w15.6-transformers-parity"
