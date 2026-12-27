"""RFS2: chunked tensor storage and typed Family Graph infrastructure.

Heavy and optional subsystems are exposed lazily. Importing the base archive
API does not import NumPy/Safetensors analysis, model frameworks or executors.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .reader import RFS2Reader
from .writer import RFS2Writer


_LAZY_EXPORTS = {
    # Fractal pattern discovery
    "DiscoveryConfig": ".fractal_discovery",
    "FractalBlock": ".fractal_discovery",
    "FractalPatternDiscoverer": ".fractal_discovery",
    "discover_fractal_patterns": ".fractal_discovery",
    "iter_tensor_blocks": ".fractal_discovery",
    "iter_safetensors_blocks": ".fractal_discovery",
    # Typed data + compute family graph
    "FamilyGraph": ".family_graph",
    "FamilyGraphError": ".family_graph",
    "FamilyGraphCatalog": ".family_catalog",
    "FamilyGraphCatalogError": ".family_catalog",
    "FamilyGraphRevision": ".family_catalog",
    "GraphDomain": ".family_graph",
    "GraphEdge": ".family_graph",
    "GraphNode": ".family_graph",
    # Agent version lifecycle and graph binding
    "AgentCatalog": ".agent_registry",
    "AgentLifecycleError": ".agent_registry",
    "AgentVersion": ".agent_registry",
    "AgentGraphBindingError": ".agent_graph",
    "add_published_agent_to_graph": ".agent_graph",
    # Controlled skill/agent learning
    "LearningPipeline": ".learning_pipeline",
    "LearningPipelineError": ".learning_pipeline",
    "SkillTrainingSpec": ".learning_pipeline",
    "EvaluationSource": ".learning_pipeline",
    "TrainingArtifact": ".learning_pipeline",
    "TrainingSource": ".learning_pipeline",
    # Deterministic MoE router
    "ExpertProfile": ".moe",
    "MoERouter": ".moe",
    "RouteCandidate": ".moe",
    "RouteWeights": ".moe",
    "RoutingDecision": ".moe",
    "RoutingError": ".moe",
    "RoutingRequest": ".moe",
    # Explicit executor runtime
    "ComputeExecutionResult": ".compute_runtime",
    "ComputeGraphRuntime": ".compute_runtime",
    "ComputeRequest": ".compute_runtime",
    "ComputeRuntimeError": ".compute_runtime",
    "ExecutionTraceEvent": ".compute_runtime",
    "DataProviderRegistry": ".compute_runtime",
    "ExecutionBudget": ".compute_runtime",
    "ExecutionBudgetExceeded": ".compute_runtime",
    "ExecutionBudgetState": ".compute_runtime",
    "ExecutionContext": ".compute_runtime",
    "ExecutionProduct": ".compute_runtime",
    "ExecutorRegistry": ".compute_runtime",
    # Lazy archive/data providers
    "DataProviderError": ".family_providers",
    "RFS2ArchiveDataProvider": ".family_providers",
    "RFS2FamilyXORDataProvider": ".family_providers",
    "RFS2FamilyXORView": ".family_providers",
    "RFS2TensorView": ".family_providers",
    "RFSRFDataProvider": ".family_providers",
    "RFSRFDataView": ".family_providers",
    "BuiltInFamilyProviders": ".builtin_providers",
    "AllowlistedBlobProvider": ".blob_provider",
    "BlobProviderError": ".blob_provider",
    "BlobView": ".blob_provider",
    # HEL memory index
    "HELMemoryCatalog": ".hel_memory",
    "MemoryCatalogError": ".hel_memory",
    "MemoryRecord": ".hel_memory",
    # Bounded streaming tensor operations
    "RowBlock": ".streaming_ops",
    "StreamingOperationError": ".streaming_ops",
    "iter_row_blocks": ".streaming_ops",
    "make_streaming_linear_executor": ".streaming_ops",
    "stream_linear": ".streaming_ops",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "RFS2Reader",
    "RFS2Writer",
    *_LAZY_EXPORTS.keys(),
]

__version__ = "2.0.6-w15.6-transformers-parity"
__family_graph_schema_version__ = 1
