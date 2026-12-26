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
]
