"""HEL: cognitive controller and explicit modality/model adapters."""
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

__all__ = [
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
    "HELServingRegistry",
    "ServingError",
    "ServingGeneration",
    "ServingLease",
    "HELService",
    "HELServiceError",
    "HELServiceResponse",
    "HELRuntime",
]
