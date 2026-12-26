"""Explicit modality adapter registry for HEL input/output pipelines."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping


SUPPORTED_MODALITIES = frozenset({
    "text", "image", "audio", "video", "document", "structured",
})


class ModalityError(ValueError):
    """Raised when a modality is unsupported or lacks an adapter."""


@dataclass(frozen=True)
class ModalityEnvelope:
    modality: str
    payload: Any
    data_refs: tuple[Mapping[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_model_input(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "payload": self.payload,
            "data_refs": [dict(item) for item in self.data_refs],
            "metadata": dict(self.metadata),
        }


InputAdapter = Callable[[Any, Mapping[str, Any]], ModalityEnvelope]
OutputAdapter = Callable[[Any, Mapping[str, Any]], Any]


class TextUtf8Adapter:
    """Minimal text boundary adapter; tokenizer remains owned by the model."""

    def encode(self, payload: Any, metadata: Mapping[str, Any] | None = None) -> ModalityEnvelope:
        if not isinstance(payload, str):
            raise ModalityError("Text input payload must be a string")
        raw = payload.encode("utf-8")
        return ModalityEnvelope(
            modality="text",
            payload=payload,
            metadata={
                "encoding": "utf-8",
                "payload_sha256": hashlib.sha256(raw).hexdigest(),
                **dict(metadata or {}),
            },
        )

    def decode(self, payload: Any, metadata: Mapping[str, Any] | None = None) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, bytes):
            return payload.decode("utf-8")
        if isinstance(payload, Mapping) and isinstance(payload.get("text"), str):
            return str(payload["text"])
        raise ModalityError("Text output must be str, UTF-8 bytes or an object with a text field")


class ModalityAdapterRegistry:
    """Allowlist of application-owned modality preprocessors and renderers."""

    def __init__(self) -> None:
        self._inputs: dict[str, tuple[str, InputAdapter]] = {}
        self._outputs: dict[str, tuple[str, OutputAdapter]] = {}
        self._frozen = False

    def freeze(self) -> None:
        self._frozen = True

    @property
    def frozen(self) -> bool:
        return self._frozen

    def register_input(
        self,
        modality: str,
        adapter_id: str,
        adapter: InputAdapter,
        *,
        replace: bool = False,
    ) -> None:
        if self._frozen:
            raise ModalityError("Modality adapter registry is frozen after model binding")
        if modality not in SUPPORTED_MODALITIES:
            raise ModalityError(f"Unsupported input modality: {modality}")
        if not isinstance(adapter_id, str) or not adapter_id.strip() or not callable(adapter):
            raise ModalityError("Input adapter id and callable are required")
        if modality in self._inputs and not replace:
            raise ModalityError(f"Input adapter already registered for {modality}")
        self._inputs[modality] = (adapter_id, adapter)

    def register_output(
        self,
        modality: str,
        adapter_id: str,
        adapter: OutputAdapter,
        *,
        replace: bool = False,
    ) -> None:
        if self._frozen:
            raise ModalityError("Modality adapter registry is frozen after model binding")
        if modality not in SUPPORTED_MODALITIES:
            raise ModalityError(f"Unsupported output modality: {modality}")
        if not isinstance(adapter_id, str) or not adapter_id.strip() or not callable(adapter):
            raise ModalityError("Output adapter id and callable are required")
        if modality in self._outputs and not replace:
            raise ModalityError(f"Output adapter already registered for {modality}")
        self._outputs[modality] = (adapter_id, adapter)

    def encode(self, modality: str, payload: Any, metadata: Mapping[str, Any] | None = None) -> ModalityEnvelope:
        try:
            adapter_id, adapter = self._inputs[modality]
        except KeyError as exc:
            raise ModalityError(f"No input adapter registered for modality {modality!r}") from exc
        result = adapter(payload, dict(metadata or {}))
        if not isinstance(result, ModalityEnvelope):
            raise ModalityError(f"Input adapter {adapter_id} did not return ModalityEnvelope")
        if result.modality != modality:
            raise ModalityError(f"Input adapter {adapter_id} returned modality {result.modality!r}, expected {modality!r}")
        return ModalityEnvelope(
            modality=result.modality,
            payload=result.payload,
            data_refs=tuple(dict(item) for item in result.data_refs),
            metadata={**dict(result.metadata), "adapter_id": adapter_id},
        )

    def decode(self, modality: str, payload: Any, metadata: Mapping[str, Any] | None = None) -> Any:
        try:
            adapter_id, adapter = self._outputs[modality]
        except KeyError as exc:
            raise ModalityError(f"No output adapter registered for modality {modality!r}") from exc
        return adapter(payload, {**dict(metadata or {}), "adapter_id": adapter_id})

    def has_input(self, modality: str) -> bool:
        return modality in self._inputs

    def has_output(self, modality: str) -> bool:
        return modality in self._outputs

    def describe(self) -> dict[str, Any]:
        return {
            "input_adapters": {key: value[0] for key, value in sorted(self._inputs.items())},
            "output_adapters": {key: value[0] for key, value in sorted(self._outputs.items())},
        }


class ModalityPipeline:
    """Validate model modality compatibility around registered preprocessors."""

    def __init__(self, registry: ModalityAdapterRegistry) -> None:
        self.registry = registry

    def prepare_input(
        self,
        modality: str,
        payload: Any,
        *,
        supported_modalities: Iterable[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> ModalityEnvelope:
        allowed = set(supported_modalities)
        if modality not in allowed:
            raise ModalityError(f"Model does not accept input modality {modality!r}")
        if modality not in SUPPORTED_MODALITIES:
            raise ModalityError(f"Unknown input modality {modality!r}")
        return self.registry.encode(modality, payload, metadata)

    def render_output(
        self,
        modality: str,
        payload: Any,
        *,
        supported_modalities: Iterable[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        allowed = set(supported_modalities)
        if modality not in allowed:
            raise ModalityError(f"Model does not produce output modality {modality!r}")
        if modality not in SUPPORTED_MODALITIES:
            raise ModalityError(f"Unknown output modality {modality!r}")
        return self.registry.decode(modality, payload, metadata)


def register_text_utf8(registry: ModalityAdapterRegistry, *, replace: bool = False) -> TextUtf8Adapter:
    adapter = TextUtf8Adapter()
    registry.register_input(
        "text", "text-utf8-input-v1",
        lambda payload, metadata: adapter.encode(payload, metadata),
        replace=replace,
    )
    registry.register_output(
        "text", "text-utf8-output-v1",
        lambda payload, metadata: adapter.decode(payload, metadata),
        replace=replace,
    )
    return adapter


__all__ = [
    "ModalityAdapterRegistry", "ModalityEnvelope", "ModalityError",
    "ModalityPipeline", "SUPPORTED_MODALITIES", "TextUtf8Adapter",
    "register_text_utf8",
]
