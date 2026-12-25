"""RFS2: recursive fractal storage for neural-network tensors.

Core archive imports remain lightweight. Recursive Family and fractal discovery
symbols are resolved lazily so existing RFS2 archive users do not import the
NumPy/Safetensors recursive stack unless they request it.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .reader import RFS2Reader
from .writer import RFS2Writer

_RECURSIVE_EXPORTS = {
    "RFSRecursiveFamilyReader",
    "RFSRecursiveFamilyRuntime",
    "RFSRecursiveFamilyV2Writer",
    "build_rfsrf2_from_safetensors",
}

_DISCOVERY_EXPORTS = {
    "DiscoveryConfig",
    "FractalBlock",
    "FractalPatternDiscoverer",
    "discover_fractal_patterns",
    "iter_tensor_blocks",
}

_APPROX_EXPORTS = {
    "apply_approximate_linear",
    "apply_approximate_linear_group",
    "apply_approximate_linear_group",
    "fit_affine_only_approximation",
    "fit_low_rank_approximation",
    "fit_quantized_dense_approximation",
    "fit_sparse_approximation",
    "select_approximate_candidate",
    "decode_approximate_block",
    "validate_approximate_descriptor",
}


def __getattr__(name: str) -> Any:
    if name in _RECURSIVE_EXPORTS:
        module = import_module(".recursive_family", __name__)
        value = getattr(module, name)
    elif name in _DISCOVERY_EXPORTS:
        module = import_module(".fractal_discovery", __name__)
        value = getattr(module, name)
    elif name in _APPROX_EXPORTS:
        module = import_module(".fractal_approx", __name__)
        value = getattr(module, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _RECURSIVE_EXPORTS | _DISCOVERY_EXPORTS | _APPROX_EXPORTS)


__all__ = [
    "RFS2Reader",
    "RFS2Writer",
    "RFSRecursiveFamilyReader",
    "RFSRecursiveFamilyRuntime",
    "RFSRecursiveFamilyV2Writer",
    "build_rfsrf2_from_safetensors",
    "DiscoveryConfig",
    "FractalBlock",
    "FractalPatternDiscoverer",
    "discover_fractal_patterns",
    "iter_tensor_blocks",
    "apply_approximate_linear",
    "fit_affine_only_approximation",
    "fit_low_rank_approximation",
    "fit_quantized_dense_approximation",
    "fit_sparse_approximation",
    "select_approximate_candidate",
    "decode_approximate_block",
    "validate_approximate_descriptor",
]

__version__ = "2.0.6-w15.6-transformers-parity"
