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


_RFSRF2_EXPORTS = {
    "RFSRF2Writer", "RFSRF2Reader", "RFSRF2Runtime",
    "RFSRecursiveFamilyV2Writer", "build_rfsrf2_from_safetensors",
}
_APPROX_EXPORTS = {
    "validate_approximate_descriptor", "decode_approximate_block",
    "apply_approximate_linear", "fit_low_rank_approximation",
    "fit_affine_only_approximation", "fit_sparse_approximation",
    "fit_quantized_dense_approximation", "select_approximate_candidate",
}


_EXTERNAL_EXPORTS = {
    "discover_fractal_patterns_external",
    "verify_native_fractal_index",
}
_PLANNER_EXPORTS = {"FractalPlannerConfig", "plan_fractal_graph"}
_RFSRF3_EXPORTS = {"RFSRF3Writer", "RFSRF3Reader"}


def __getattr__(name: str) -> Any:
    if name in _DISCOVERY_EXPORTS:
        module = import_module(".fractal_discovery", __name__)
    elif name in _RFSRF2_EXPORTS:
        module = import_module(".rfsrf2", __name__)
    elif name in _APPROX_EXPORTS:
        module = import_module(".fractal_approx", __name__)
    elif name in _EXTERNAL_EXPORTS:
        module = import_module(".fractal_external", __name__)
    elif name in _PLANNER_EXPORTS:
        module = import_module(".fractal_planner", __name__)
    elif name in _RFSRF3_EXPORTS:
        module = import_module(".rfsrf3", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DISCOVERY_EXPORTS | _RFSRF2_EXPORTS | _APPROX_EXPORTS | _EXTERNAL_EXPORTS | _PLANNER_EXPORTS | _RFSRF3_EXPORTS)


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
    "RFSRF2Writer",
    "RFSRF2Reader",
    "RFSRF2Runtime",
    "RFSRecursiveFamilyV2Writer",
    "build_rfsrf2_from_safetensors",
    "validate_approximate_descriptor",
    "decode_approximate_block",
    "apply_approximate_linear",
    "fit_low_rank_approximation",
    "fit_affine_only_approximation",
    "fit_sparse_approximation",
    "fit_quantized_dense_approximation",
    "select_approximate_candidate",
    "discover_fractal_patterns_external",
    "verify_native_fractal_index",
    "FractalPlannerConfig",
    "plan_fractal_graph",
    "RFSRF3Writer",
    "RFSRF3Reader",
]

__version__ = "2.0.6-w15.6-transformers-parity"
