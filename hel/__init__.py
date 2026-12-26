"""HEL: cognitive controller and explicit modality/model adapters."""
from .context import ContextCatalog, ContextError, ContextPack, ContextSegment
from .controller import (
    HELController,
    HELControllerError,
    HELReflectionStep,
    HELResponse,
    HELTask,
)
from .model_adapter import (
    ModelAdapterError,
    ModelContract,
    ModelExecutorAdapter,
    TensorBinding,
)
from .modalities import (
    ModalityAdapterRegistry,
    ModalityEnvelope,
    ModalityError,
    ModalityPipeline,
    SUPPORTED_MODALITIES,
    TextUtf8Adapter,
    register_text_utf8,
)
from .improvement import (
    FailureSignal,
    ImprovementPlanner,
    ImprovementPlannerError,
    SkillProposal,
)
from .kv_cache import (
    KVCacheCatalog,
    KVCacheCompatibility,
    KVCacheError,
    KVCacheLease,
    KVCacheSnapshot,
)
from .serving import (
    HELServingRegistry,
    ServingError,
    ServingGeneration,
    ServingLease,
)
from .service import HELService, HELServiceError, HELServiceResponse
from .runtime import HELRuntime
from .tokenizers import (
    TokenSequence,
    TokenizerBackend,
    TokenizerDescriptor,
    TokenizerError,
    TokenizerRegistry,
)

__all__ = [
    "ContextCatalog",
    "ContextError",
    "ContextPack",
    "ContextSegment",
    "HELController",
    "HELControllerError",
    "HELReflectionStep",
    "HELResponse",
    "HELTask",
    "ModelAdapterError",
    "ModelContract",
    "ModelExecutorAdapter",
    "TensorBinding",
    "ModalityAdapterRegistry",
    "ModalityEnvelope",
    "ModalityError",
    "ModalityPipeline",
    "SUPPORTED_MODALITIES",
    "TextUtf8Adapter",
    "register_text_utf8",
    "KVCacheCatalog",
    "KVCacheCompatibility",
    "KVCacheError",
    "KVCacheLease",
    "KVCacheSnapshot",
    "FailureSignal",
    "ImprovementPlanner",
    "ImprovementPlannerError",
    "SkillProposal",
    "HELServingRegistry",
    "ServingError",
    "ServingGeneration",
    "ServingLease",
    "HELService",
    "HELServiceError",
    "HELServiceResponse",
    "HELRuntime",
    "TokenSequence",
    "TokenizerBackend",
    "TokenizerDescriptor",
    "TokenizerError",
    "TokenizerRegistry",
]
