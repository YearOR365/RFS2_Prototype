"""Model-executor adapter that binds RFS2 data refs to a trusted model backend."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol

from rfs2.compute_runtime import ComputeRequest, ExecutorRegistry
from rfs2.family_graph import FamilyGraph, GraphDomain

from .tokenizers import TokenizerRegistry
from .kv_cache import KVCacheCompatibility


class ModelAdapterError(RuntimeError):
    """Raised when a model contract cannot be bound to the Family Graph."""


@dataclass(frozen=True)
class TensorBinding:
    parameter_name: str
    data_node_id: str
    dtype: str
    shape: tuple[int, ...]
    required: bool = True
    tied_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_name": self.parameter_name,
            "data_node_id": self.data_node_id,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "required": self.required,
            "tied_group": self.tied_group,
        }


@dataclass(frozen=True)
class ModelContract:
    model_id: str
    model_version: str
    architecture: str
    tokenizer_id: str
    tokenizer_version: str
    tokenizer_artifact_sha256: str
    tokenizer_vocab_size: int
    input_modalities: frozenset[str]
    output_modalities: frozenset[str]
    tensor_bindings: tuple[TensorBinding, ...]
    max_context_tokens: int = 0
    compute_dtype: str = "F32"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    kv_cache_compatibility: KVCacheCompatibility | None = None

    def validate(self) -> None:
        for name in ("model_id", "model_version", "architecture", "tokenizer_id", "tokenizer_version", "compute_dtype"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ModelAdapterError(f"{name} must be a non-empty string")
        if not isinstance(self.tokenizer_artifact_sha256, str):
            raise ModelAdapterError("tokenizer_artifact_sha256 must be a string")
        tokenizer_digest = self.tokenizer_artifact_sha256.lower()
        if len(tokenizer_digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in tokenizer_digest
        ):
            raise ModelAdapterError(
                "tokenizer_artifact_sha256 must be a 64-character hexadecimal SHA-256"
            )
        if (
            isinstance(self.tokenizer_vocab_size, bool)
            or not isinstance(self.tokenizer_vocab_size, int)
            or self.tokenizer_vocab_size <= 0
        ):
            raise ModelAdapterError("tokenizer_vocab_size must be a positive integer")
        allowed_modalities = {"text", "image", "audio", "video", "document", "structured"}
        if not isinstance(self.input_modalities, (set, frozenset)) or not self.input_modalities:
            raise ModelAdapterError("Model contract input_modalities must be a non-empty set")
        if not self.input_modalities.issubset(allowed_modalities):
            raise ModelAdapterError("Model contract contains an unsupported input modality")
        if not isinstance(self.output_modalities, (set, frozenset)) or not self.output_modalities:
            raise ModelAdapterError("Model contract output_modalities must be a non-empty set")
        if not self.output_modalities.issubset(allowed_modalities):
            raise ModelAdapterError("Model contract contains an unsupported output modality")
        if not isinstance(self.metadata, Mapping):
            raise ModelAdapterError("Model contract metadata must be a mapping")
        try:
            json.dumps(dict(self.metadata), ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ModelAdapterError("Model contract metadata must be JSON serializable") from exc
        cache_contract = self.kv_cache_compatibility
        if cache_contract is not None:
            required_cache_identity = {
                "model_id": self.model_id,
                "model_version": self.model_version,
                "architecture": self.architecture,
                "tokenizer_id": self.tokenizer_id,
                "tokenizer_version": self.tokenizer_version,
                "tokenizer_artifact_sha256": self.tokenizer_artifact_sha256.lower(),
                "tokenizer_vocab_size": self.tokenizer_vocab_size,
            }
            for field_name, expected_value in required_cache_identity.items():
                if getattr(cache_contract, field_name, None) != expected_value:
                    raise ModelAdapterError(
                        f"KV-cache compatibility {field_name} does not match ModelContract"
                    )
        if (
            isinstance(self.max_context_tokens, bool)
            or not isinstance(self.max_context_tokens, int)
            or self.max_context_tokens < 0
        ):
            raise ModelAdapterError("max_context_tokens must be a non-negative integer")
        if self.kv_cache_compatibility is not None:
            cache = self.kv_cache_compatibility
            expected = (
                self.model_id, self.model_version, self.architecture,
                self.tokenizer_id, self.tokenizer_version,
            )
            observed = (
                cache.model_id, cache.model_version, cache.architecture,
                cache.tokenizer_id, cache.tokenizer_version,
            )
            if observed != expected:
                raise ModelAdapterError(
                    "KV-cache compatibility contract does not match model/tokenizer identity"
                )
        artifact_manifest_sha256 = self.metadata.get("artifact_manifest_sha256")
        if artifact_manifest_sha256 is not None:
            if (
                not isinstance(artifact_manifest_sha256, str)
                or len(artifact_manifest_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in artifact_manifest_sha256.lower())
            ):
                raise ModelAdapterError(
                    "metadata.artifact_manifest_sha256 must be a valid SHA-256"
                )
        if not self.tensor_bindings and artifact_manifest_sha256 is None:
            raise ModelAdapterError(
                "Model contract must bind at least one tensor or pin an external artifact manifest"
            )
        names: set[str] = set()
        for binding in self.tensor_bindings:
            if not binding.parameter_name or binding.parameter_name in names:
                raise ModelAdapterError(f"Duplicate or empty parameter binding: {binding.parameter_name!r}")
            names.add(binding.parameter_name)
            if not binding.data_node_id:
                raise ModelAdapterError(f"Missing data node for {binding.parameter_name}")
            if not binding.dtype or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
                for dim in binding.shape
            ):
                raise ModelAdapterError(f"Invalid dtype/shape for {binding.parameter_name}")
        if len(set(self.tensor_bindings)) != len(self.tensor_bindings):
            raise ModelAdapterError("Duplicate tensor binding entry")


class ModelBackend(Protocol):
    def execute(
        self,
        contract: ModelContract,
        inputs: Any,
        tensors: Mapping[str, Any],
        dependencies: Mapping[str, Any],
        context: Any,
    ) -> Any:
        """Execute model inference using bound lazy data views."""


class ModelExecutorAdapter:
    """Create one graph model_executor node and register its trusted backend."""

    def __init__(
        self,
        contract: ModelContract,
        backend: ModelBackend | Callable[..., Any],
        *,
        executor_id: str,
        tokenizer_registry: TokenizerRegistry | None = None,
    ) -> None:
        contract.validate()
        if not callable(getattr(backend, "execute", None)) and not callable(backend):
            raise TypeError("backend must implement execute() or be callable")
        if not isinstance(executor_id, str) or not executor_id.strip():
            raise ValueError("executor_id must be a non-empty string")
        self.contract = contract
        self.backend = backend
        self.executor_id = executor_id
        self.tokenizer_registry = tokenizer_registry
        backend_contract_validator = getattr(backend, "validate_contract", None)
        if callable(backend_contract_validator):
            try:
                backend_contract_validator(contract)
            except Exception as exc:
                raise ModelAdapterError(
                    "Model backend artifact manifest does not match ModelContract"
                ) from exc
        if tokenizer_registry is not None:
            try:
                tokenizer_descriptor = tokenizer_registry.get(
                    contract.tokenizer_id,
                    contract.tokenizer_version,
                )
            except Exception as exc:
                raise ModelAdapterError(
                    "Model tokenizer must be registered before binding the model"
                ) from exc
            if (
                tokenizer_descriptor.artifact_sha256 != contract.tokenizer_artifact_sha256.lower()
                or tokenizer_descriptor.vocab_size != contract.tokenizer_vocab_size
            ):
                raise ModelAdapterError(
                    "Registered tokenizer artifact SHA-256/vocabulary size differs from ModelContract"
                )

    @staticmethod
    def _canonical_hash(value: Any) -> str:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def contract_sha256_for(
        cls,
        contract: ModelContract,
        binding_manifest: Iterable[Mapping[str, Any]] | None = None,
    ) -> str:
        contract.validate()
        bindings = (
            [dict(item) for item in binding_manifest]
            if binding_manifest is not None
            else [item.to_dict() for item in contract.tensor_bindings]
        )
        return cls._canonical_hash({
            "model_id": contract.model_id,
            "model_version": contract.model_version,
            "architecture": contract.architecture,
            "tokenizer_id": contract.tokenizer_id,
            "tokenizer_version": contract.tokenizer_version,
            "tokenizer_artifact_sha256": contract.tokenizer_artifact_sha256.lower(),
            "tokenizer_vocab_size": contract.tokenizer_vocab_size,
            "input_modalities": sorted(contract.input_modalities),
            "output_modalities": sorted(contract.output_modalities),
            "bindings": bindings,
            "max_context_tokens": contract.max_context_tokens,
            "compute_dtype": contract.compute_dtype,
            "metadata": dict(contract.metadata),
            "kv_cache_compatibility": (
                contract.kv_cache_compatibility.compatibility_key()
                if contract.kv_cache_compatibility is not None else None
            ),
        })

    def _build_handler(
        self,
        bindings: Mapping[str, TensorBinding],
    ) -> Callable[[ComputeRequest], Any]:
        def handler(request: ComputeRequest) -> Any:
            task = request.inputs.get("task", {}) if isinstance(request.inputs, Mapping) else {}
            if not isinstance(task, Mapping):
                raise ModelAdapterError("Model executor request task must be a mapping")
            modality = str(task.get("modality", "text"))
            if modality not in self.contract.input_modalities:
                raise ModelAdapterError(
                    f"Model {self.contract.model_id} does not accept modality {modality!r}"
                )
            requested_output_modality = (
                task.get("output_modality") if isinstance(task, Mapping) else None
            )
            if (
                requested_output_modality is not None
                and requested_output_modality not in self.contract.output_modalities
            ):
                raise ModelAdapterError(
                    f"Model {self.contract.model_id} does not produce modality "
                    f"{requested_output_modality!r}"
                )
            task_metadata = task.get("metadata", {}) if isinstance(task, Mapping) else {}
            explicit_token_count = None
            if isinstance(task_metadata, Mapping):
                explicit_token_count = task_metadata.get("token_count")
            if explicit_token_count is None and isinstance(task, Mapping):
                explicit_token_count = task.get("token_count")
            context_pack = request.inputs.get("context_pack", {}) if isinstance(request.inputs, Mapping) else {}
            if isinstance(context_pack, Mapping) and context_pack:
                if (
                    context_pack.get("tokenizer_id") != self.contract.tokenizer_id
                    or context_pack.get("tokenizer_version") != self.contract.tokenizer_version
                ):
                    raise ModelAdapterError(
                        "Context pack tokenizer identity/version does not match ModelContract"
                    )
            context_token_count = (
                context_pack.get("token_count", 0) if isinstance(context_pack, Mapping) else 0
            )
            if (
                isinstance(context_token_count, bool)
                or not isinstance(context_token_count, int)
                or context_token_count < 0
            ):
                raise ModelAdapterError("Context pack token_count must be a non-negative integer")
            if explicit_token_count is not None:
                if isinstance(explicit_token_count, bool) or not isinstance(explicit_token_count, int) or explicit_token_count < 0:
                    raise ModelAdapterError("Explicit token_count must be a non-negative integer")
                total_tokens = explicit_token_count + context_token_count
                if (
                    self.contract.max_context_tokens > 0
                    and total_tokens > self.contract.max_context_tokens
                ):
                    raise ModelAdapterError(
                        f"Input plus context token count {total_tokens} exceeds model context "
                        f"{self.contract.max_context_tokens}"
                    )
            backend_inputs = request.inputs
            if (
                modality == "text"
                and self.tokenizer_registry is not None
                and self.tokenizer_registry.contains(
                    self.contract.tokenizer_id, self.contract.tokenizer_version
                )
                and isinstance(task.get("payload"), str)
            ):
                token_sequence = self.tokenizer_registry.encode(
                    self.contract.tokenizer_id,
                    self.contract.tokenizer_version,
                    task["payload"],
                )
                total_tokens = token_sequence.token_count + context_token_count
                if (
                    self.contract.max_context_tokens > 0
                    and total_tokens > self.contract.max_context_tokens
                ):
                    raise ModelAdapterError(
                        f"Tokenized input plus context length {total_tokens} exceeds "
                        f"model context {self.contract.max_context_tokens}"
                    )
                backend_inputs = dict(request.inputs)
                backend_task = dict(task)
                backend_task["token_sequence"] = token_sequence
                backend_task["token_count"] = token_sequence.token_count
                backend_inputs["task"] = backend_task
            tensors: dict[str, Any] = {}
            for parameter_name, binding in bindings.items():
                try:
                    tensors[parameter_name] = request.data[binding.data_node_id]
                except KeyError as exc:
                    raise ModelAdapterError(
                        f"Runtime did not provide model tensor {binding.data_node_id}"
                    ) from exc
            backend_execute = getattr(self.backend, "execute", None)
            if callable(backend_execute):
                return backend_execute(
                    self.contract, backend_inputs, tensors,
                    request.dependencies, request.context,
                )
            return self.backend(
                self.contract, backend_inputs, tensors,
                request.dependencies, request.context,
            )

        return handler

    def register_existing(
        self,
        graph: FamilyGraph,
        registry: ExecutorRegistry,
        *,
        node_id: str = "hel.model_executor",
    ) -> str:
        """Register this model backend against an immutable persisted graph node.

        External-artifact models have no tensor READS edges. Their checkpoint,
        tokenizer and execution profile are pinned by ModelContract metadata.
        """
        self.contract.validate()
        graph.validate()
        if self.contract.tensor_bindings:
            raise ModelAdapterError(
                "register_existing currently requires an external artifact model with no tensor_bindings"
            )
        node = graph.nodes.get(node_id)
        if node is None or node.domain is not GraphDomain.COMPUTE or node.node_type != "model_executor":
            raise ModelAdapterError(f"Persisted graph has no model_executor node: {node_id}")
        if node.version != self.contract.model_version:
            raise ModelAdapterError("Model version differs from the persisted model_executor node")
        if node.spec.get("executor_id") != self.executor_id:
            raise ModelAdapterError("Executor id differs from the persisted model_executor node")
        if registry.contains(self.executor_id):
            raise ModelAdapterError(f"Executor id is already registered: {self.executor_id}")
        if graph.edges_from(node_id, {"READS"}):
            raise ModelAdapterError(
                "External artifact model node unexpectedly contains tensor READS edges"
            )

        expected_contract_sha = self.contract_sha256_for(
            self.contract,
            binding_manifest=(),
        )
        stored_config = dict(node.spec.get("config", {}))
        exact_fields = {
            "model_id": self.contract.model_id,
            "model_version": self.contract.model_version,
            "architecture": self.contract.architecture,
            "contract_sha256": expected_contract_sha,
            "tokenizer_id": self.contract.tokenizer_id,
            "tokenizer_version": self.contract.tokenizer_version,
            "tokenizer_artifact_sha256": self.contract.tokenizer_artifact_sha256.lower(),
            "tokenizer_vocab_size": self.contract.tokenizer_vocab_size,
            "input_modalities": sorted(self.contract.input_modalities),
            "output_modalities": sorted(self.contract.output_modalities),
            "max_context_tokens": self.contract.max_context_tokens,
            "compute_dtype": self.contract.compute_dtype,
            "tensor_bindings": [],
            "metadata": dict(self.contract.metadata),
            "kv_cache_compatibility": (
                {
                    **self.contract.kv_cache_compatibility.__dict__,
                    "compatibility_key": self.contract.kv_cache_compatibility.compatibility_key(),
                }
                if self.contract.kv_cache_compatibility is not None else None
            ),
        }
        if any(stored_config.get(key) != value for key, value in exact_fields.items()):
            raise ModelAdapterError(
                "Model/tokenizer contract differs from the immutable persisted model_executor node"
            )

        registry.register(self.executor_id, self._build_handler({}))
        return node_id

    def attach(
        self,
        graph: FamilyGraph,
        registry: ExecutorRegistry,
        *,
        node_id: str = "hel.model_executor",
        provenance: Mapping[str, Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> str:
        if node_id in graph.nodes:
            raise ModelAdapterError(f"Model executor node already exists: {node_id}")
        if registry.contains(self.executor_id):
            raise ModelAdapterError(f"Executor id is already registered: {self.executor_id}")
        bindings: dict[str, TensorBinding] = {}
        for binding in self.contract.tensor_bindings:
            data_node = graph.nodes.get(binding.data_node_id)
            if data_node is None or data_node.domain is not GraphDomain.DATA:
                if binding.required:
                    raise ModelAdapterError(f"Required model data node is missing: {binding.data_node_id}")
                continue
            spec = data_node.spec
            if spec.get("data_kind") != "tensor":
                raise ModelAdapterError(f"Model parameter reference is not a tensor: {binding.data_node_id}")
            if str(spec.get("dtype")) != binding.dtype or tuple(spec.get("shape", [])) != binding.shape:
                raise ModelAdapterError(
                    f"Model tensor schema mismatch for {binding.parameter_name}: "
                    f"graph={spec.get('dtype')}{spec.get('shape')}, "
                    f"contract={binding.dtype}{list(binding.shape)}"
                )
            bindings[binding.parameter_name] = binding

        missing_required = [
            binding.parameter_name for binding in self.contract.tensor_bindings
            if binding.required and binding.parameter_name not in bindings
        ]
        if missing_required:
            raise ModelAdapterError("Missing required model parameters: " + ", ".join(missing_required))

        binding_manifest = [
            bindings[name].to_dict() for name in sorted(bindings)
        ]
        contract_hash = self.contract_sha256_for(
            self.contract,
            binding_manifest,
        )
        edge_count_before = len(graph.edges)
        node_added = False
        try:
            graph.add_compute_node(
                node_id,
                node_type="model_executor",
                executor_id=self.executor_id,
                version=self.contract.model_version,
                capabilities=sorted(
                    {f"input:{item}" for item in self.contract.input_modalities}
                    | {f"output:{item}" for item in self.contract.output_modalities}
                    | {"model_execution"}
                ),
                config={
                    "model_id": self.contract.model_id,
                    "model_version": self.contract.model_version,
                    "architecture": self.contract.architecture,
                    "tokenizer_id": self.contract.tokenizer_id,
                    "tokenizer_version": self.contract.tokenizer_version,
                    "tokenizer_artifact_sha256": self.contract.tokenizer_artifact_sha256.lower(),
                    "tokenizer_vocab_size": self.contract.tokenizer_vocab_size,
                    "input_modalities": sorted(self.contract.input_modalities),
                    "output_modalities": sorted(self.contract.output_modalities),
                    "max_context_tokens": self.contract.max_context_tokens,
                    "compute_dtype": self.contract.compute_dtype,
                    "contract_sha256": contract_hash,
                    "tensor_bindings": binding_manifest,
                    "metadata": dict(self.contract.metadata),
                    "kv_cache_compatibility": (
                        {
                            **self.contract.kv_cache_compatibility.__dict__,
                            "compatibility_key": self.contract.kv_cache_compatibility.compatibility_key(),
                        }
                        if self.contract.kv_cache_compatibility is not None else None
                    ),
                },
                resources=resources,
                provenance={
                    "model_contract_sha256": contract_hash,
                    "adapter": "HELModelExecutorAdapter-v1",
                    **dict(provenance or {}),
                },
            )
            node_added = True
            for parameter_name, binding in bindings.items():
                graph.add_edge(
                    "READS",
                    node_id,
                    binding.data_node_id,
                    spec={
                        "parameter_name": parameter_name,
                        "required": binding.required,
                        "tied_group": binding.tied_group,
                    },
                )
        except Exception:
            if node_id in graph.nodes and not node_added:
                graph.nodes.pop(node_id, None)
            elif node_added:
                graph.nodes.pop(node_id, None)
            graph.edges = graph.edges[:edge_count_before]
            graph._rebuild_edge_indexes()
            raise

        handler = self._build_handler(bindings)
        try:
            registry.register(self.executor_id, handler)
        except Exception:
            graph.nodes.pop(node_id, None)
            graph.edges = graph.edges[:edge_count_before]
            graph._rebuild_edge_indexes()
            raise
        return node_id


__all__ = [
    "ModelAdapterError", "ModelBackend", "ModelContract",
    "ModelExecutorAdapter", "TensorBinding",
]
