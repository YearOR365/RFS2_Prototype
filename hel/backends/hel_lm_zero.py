"""Native local inference backend for HEL-LM-Zero checkpoints.

Checkpoint loading is local-only, allowlisted and weights_only=True. The
backend is independent of Hugging Face Transformers and uses the project's
own Byte-Level BPE tokenizer and decoder-only Transformer implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from ..model_adapter import ModelAdapterError, ModelContract, ModelExecutorAdapter
from ..tokenizers import TokenizerRegistry


_CHECKPOINT_FORMAT = "HEL-LM-Zero-checkpoint-v1"
_ARCHITECTURE = "HEL-LM-Zero-DecoderOnly-RMSNorm-RoPE-SwiGLU-v0.1"
_MODEL_ID = "hel-lm-zero"
_TOKENIZER_ID = "hel-lm-zero-byte-bpe"
_TOKENIZER_VERSION_PREFIX = "0.1.0"
_MODEL_VERSION_PREFIX = "0.1.0"
_HASH_BLOCK_BYTES = 4 * 1024 * 1024
_LANGUAGES = ("ru", "en", "zh")


class HELLMZeroBackendError(RuntimeError):
    """Raised when a local HEL-LM-Zero artifact or inference call is invalid."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HELLMZeroBackendError("HEL-LM-Zero manifest is not canonical JSON data") from exc


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(_HASH_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            total += len(block)
    return digest.hexdigest(), total



def _safe_torch_load(torch: Any, path: Path, *, map_location: str) -> Any:
    """Load project checkpoints with weights_only and one narrow legacy allowlist."""
    version_module = getattr(torch, "torch_version", None)
    version_type = getattr(version_module, "TorchVersion", None)
    safe_types = (
        [version_type]
        if isinstance(version_type, type)
        and version_type.__module__ == "torch.torch_version"
        and version_type.__name__ == "TorchVersion"
        else []
    )
    try:
        with torch.serialization.safe_globals(safe_types):
            return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise HELLMZeroBackendError(
            "Checkpoint could not be loaded with safe weights_only deserialization"
        ) from exc

def _safe_artifact_path(root: Path, relative_name: str) -> Path:
    raw = str(relative_name).replace("\\", "/")
    relative = PurePosixPath(raw)
    if (
        not raw
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or (relative.parts and relative.parts[0].endswith(":"))
    ):
        raise HELLMZeroBackendError(f"Unsafe relative artifact path: {relative_name!r}")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise HELLMZeroBackendError(f"Symlinked model artifact is not accepted: {relative_name}")
    target = current.resolve(strict=True)
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HELLMZeroBackendError(f"Model artifact escapes allowlisted root: {relative_name}") from exc
    if not target.is_file():
        raise HELLMZeroBackendError(f"Model artifact is not a regular file: {relative_name}")
    return target


def _validate_model_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise HELLMZeroBackendError("Checkpoint model_config must be an object")
    allowed = {
        "vocab_size", "n_layers", "n_heads", "d_model", "d_ff",
        "max_seq_len", "dropout", "rope_base",
    }
    if set(raw) - allowed:
        raise HELLMZeroBackendError("Checkpoint model_config has unsupported fields")
    clean = dict(raw)
    for name in ("vocab_size", "n_layers", "n_heads", "d_model", "d_ff", "max_seq_len"):
        value = clean.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise HELLMZeroBackendError(f"Checkpoint model_config.{name} must be a positive integer")
    if clean["d_model"] % clean["n_heads"] != 0:
        raise HELLMZeroBackendError("Checkpoint model d_model must be divisible by n_heads")
    if (clean["d_model"] // clean["n_heads"]) % 2:
        raise HELLMZeroBackendError("Checkpoint attention head dimension must be even for RoPE")
    dropout = clean.get("dropout", 0.0)
    rope_base = clean.get("rope_base", 10000.0)
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(float(dropout))
        or not 0 <= float(dropout) < 1
    ):
        raise HELLMZeroBackendError("Checkpoint model dropout is invalid")
    if (
        isinstance(rope_base, bool)
        or not isinstance(rope_base, (int, float))
        or not math.isfinite(float(rope_base))
        or float(rope_base) <= 0
    ):
        raise HELLMZeroBackendError("Checkpoint model rope_base is invalid")
    clean["dropout"] = float(dropout)
    clean["rope_base"] = float(rope_base)
    return clean


@dataclass(frozen=True)
class LocalHELLMZeroManifest:
    """Immutable hash-pinned description of one local checkpoint/tokenizer pair."""

    root: Path
    checkpoint_relative: str
    tokenizer_relative: str
    checkpoint_path: Path
    tokenizer_path: Path
    checkpoint_sha256: str
    tokenizer_artifact_sha256: str
    checkpoint_bytes: int
    tokenizer_bytes: int
    total_bytes: int
    model_id: str
    model_version: str
    architecture: str
    model_config: Mapping[str, Any]
    checkpoint_step: int
    tokens_seen: int
    tokenizer_id: str
    tokenizer_version: str
    tokenizer_vocab_size: int
    max_context_tokens: int
    manifest_sha256: str

    @classmethod
    def load(
        cls,
        artifact_root: str | Path,
        *,
        allowed_roots: Iterable[str | Path],
        checkpoint_relative: str = "checkpoints/latest.pt",
        tokenizer_relative: str = "data/processed/tokenizer.json",
        model_id: str = _MODEL_ID,
        model_version: str | None = None,
        tokenizer_id: str = _TOKENIZER_ID,
        tokenizer_version: str | None = None,
        max_artifact_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> "LocalHELLMZeroManifest":
        root_input = Path(artifact_root).expanduser()
        if root_input.is_symlink():
            raise HELLMZeroBackendError("Artifact root must not be a symlink")
        root = root_input.resolve(strict=True)
        if not root.is_dir():
            raise HELLMZeroBackendError("Artifact root must be a directory")
        roots_input = tuple(Path(item).expanduser() for item in allowed_roots)
        if not roots_input:
            raise HELLMZeroBackendError("At least one allowlisted artifact root is required")
        allowed = tuple(item.resolve(strict=True) for item in roots_input)
        if not any(root == item or item in root.parents for item in allowed):
            raise HELLMZeroBackendError("HEL-LM-Zero artifact root is outside configured allowlisted roots")
        if (
            isinstance(max_artifact_bytes, bool)
            or not isinstance(max_artifact_bytes, int)
            or max_artifact_bytes <= 0
        ):
            raise ValueError("max_artifact_bytes must be a positive integer")

        checkpoint_path = _safe_artifact_path(root, checkpoint_relative)
        tokenizer_path = _safe_artifact_path(root, tokenizer_relative)
        if checkpoint_path == tokenizer_path:
            raise HELLMZeroBackendError("Checkpoint and tokenizer must be separate files")
        checkpoint_sha, checkpoint_bytes = _hash_file(checkpoint_path)
        tokenizer_sha, tokenizer_bytes = _hash_file(tokenizer_path)
        total_bytes = checkpoint_bytes + tokenizer_bytes
        if total_bytes > max_artifact_bytes:
            raise HELLMZeroBackendError(
                f"HEL-LM-Zero artifacts exceed max_artifact_bytes={max_artifact_bytes}"
            )

        try:
            import torch
        except ImportError as exc:
            raise HELLMZeroBackendError("PyTorch is required to inspect a HEL-LM-Zero checkpoint") from exc
        try:
            # Meta tensors allow checkpoint metadata to be inspected without
            # allocating the model and optimizer storages in host memory.
            checkpoint = _safe_torch_load(torch, checkpoint_path, map_location="meta")
        except Exception as exc:
            raise HELLMZeroBackendError(
                "Checkpoint could not be inspected with safe weights_only loading"
            ) from exc
        if not isinstance(checkpoint, Mapping) or checkpoint.get("format") != _CHECKPOINT_FORMAT:
            raise HELLMZeroBackendError("Unsupported HEL-LM-Zero checkpoint format")
        model_config = _validate_model_config(checkpoint.get("model_config"))
        checkpoint_step = checkpoint.get("step")
        tokens_seen = checkpoint.get("tokens_seen", 0)
        if isinstance(checkpoint_step, bool) or not isinstance(checkpoint_step, int) or checkpoint_step < 0:
            raise HELLMZeroBackendError("Checkpoint step must be a non-negative integer")
        if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
            raise HELLMZeroBackendError("Checkpoint tokens_seen must be a non-negative integer")
        if not isinstance(checkpoint.get("model_state"), Mapping):
            raise HELLMZeroBackendError("Checkpoint is missing model_state")

        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except ImportError as exc:
            raise HELLMZeroBackendError("The tokenizers package is required for HEL-LM-Zero") from exc
        except Exception as exc:
            raise HELLMZeroBackendError("Could not load the local Byte-Level BPE tokenizer") from exc
        vocab_size = int(tokenizer.get_vocab_size())
        if vocab_size != model_config["vocab_size"]:
            raise HELLMZeroBackendError(
                "Tokenizer vocabulary size differs from the model checkpoint vocabulary"
            )
        checkpoint_tokenizer_sha = checkpoint.get("tokenizer_sha256")
        if (
            checkpoint_tokenizer_sha is not None
            and checkpoint_tokenizer_sha != tokenizer_sha
        ):
            raise HELLMZeroBackendError(
                "Checkpoint embeds a tokenizer SHA-256 that differs from the supplied tokenizer"
            )
        required_tokens = ("[EOS]", "<|ru|>", "<|en|>", "<|zh|>")
        missing_tokens = [token for token in required_tokens if tokenizer.token_to_id(token) is None]
        if missing_tokens:
            raise HELLMZeroBackendError(
                "Tokenizer is missing required HEL-LM-Zero special tokens: "
                + ", ".join(missing_tokens)
            )

        model_id = _required_text(model_id, "model_id", 256)
        tokenizer_id = _required_text(tokenizer_id, "tokenizer_id", 256)
        architecture = _ARCHITECTURE
        model_version = (
            _required_text(model_version, "model_version", 128)
            if model_version is not None
            else f"{_MODEL_VERSION_PREFIX}-step-{checkpoint_step}-{checkpoint_sha[:12]}"
        )
        tokenizer_version = (
            _required_text(tokenizer_version, "tokenizer_version", 128)
            if tokenizer_version is not None
            else f"{_TOKENIZER_VERSION_PREFIX}-{tokenizer_sha[:12]}"
        )
        try:
            root_relative_checkpoint = checkpoint_path.relative_to(root).as_posix()
            root_relative_tokenizer = tokenizer_path.relative_to(root).as_posix()
        except ValueError as exc:
            raise HELLMZeroBackendError("Resolved artifacts escaped the root directory") from exc

        body = {
            "format": "HEL-LM-ZERO-LOCAL-ARTIFACTS",
            "schema_version": 1,
            "model_id": model_id,
            "model_version": model_version,
            "architecture": architecture,
            "checkpoint_step": checkpoint_step,
            "tokens_seen": tokens_seen,
            "model_config": model_config,
            "checkpoint": {
                "path": root_relative_checkpoint,
                "sha256": checkpoint_sha,
                "bytes": checkpoint_bytes,
            },
            "tokenizer": {
                "id": tokenizer_id,
                "version": tokenizer_version,
                "path": root_relative_tokenizer,
                "sha256": tokenizer_sha,
                "bytes": tokenizer_bytes,
                "vocab_size": vocab_size,
            },
        }
        manifest_sha = hashlib.sha256(_canonical(body)).hexdigest()

        # Re-hash after metadata parsing to reject an artifact changed during
        # inspection before returning a pinned manifest.
        if _hash_file(checkpoint_path)[0] != checkpoint_sha:
            raise HELLMZeroBackendError("Checkpoint changed while its manifest was being created")
        if _hash_file(tokenizer_path)[0] != tokenizer_sha:
            raise HELLMZeroBackendError("Tokenizer changed while its manifest was being created")

        return cls(
            root=root,
            checkpoint_relative=root_relative_checkpoint,
            tokenizer_relative=root_relative_tokenizer,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            checkpoint_sha256=checkpoint_sha,
            tokenizer_artifact_sha256=tokenizer_sha,
            checkpoint_bytes=checkpoint_bytes,
            tokenizer_bytes=tokenizer_bytes,
            total_bytes=total_bytes,
            model_id=model_id,
            model_version=model_version,
            architecture=architecture,
            model_config=model_config,
            checkpoint_step=checkpoint_step,
            tokens_seen=tokens_seen,
            tokenizer_id=tokenizer_id,
            tokenizer_version=tokenizer_version,
            tokenizer_vocab_size=vocab_size,
            max_context_tokens=model_config["max_seq_len"],
            manifest_sha256=manifest_sha,
        )

    def verify_current_files(self) -> None:
        checkpoint = _safe_artifact_path(self.root, self.checkpoint_relative)
        tokenizer = _safe_artifact_path(self.root, self.tokenizer_relative)
        if checkpoint != self.checkpoint_path or tokenizer != self.tokenizer_path:
            raise HELLMZeroBackendError("HEL-LM-Zero artifact path changed after manifest validation")
        checkpoint_sha, checkpoint_size = _hash_file(checkpoint)
        tokenizer_sha, tokenizer_size = _hash_file(tokenizer)
        if (
            checkpoint_sha != self.checkpoint_sha256
            or checkpoint_size != self.checkpoint_bytes
            or tokenizer_sha != self.tokenizer_artifact_sha256
            or tokenizer_size != self.tokenizer_bytes
        ):
            raise HELLMZeroBackendError("HEL-LM-Zero artifact hash/size changed after manifest validation")

    def validate_contract(self, contract: ModelContract) -> None:
        contract.validate()
        observed = (
            contract.model_id,
            contract.model_version,
            contract.architecture,
            contract.max_context_tokens,
            contract.tokenizer_id,
            contract.tokenizer_version,
            contract.tokenizer_artifact_sha256.lower(),
            contract.tokenizer_vocab_size,
        )
        expected = (
            self.model_id,
            self.model_version,
            self.architecture,
            self.max_context_tokens,
            self.tokenizer_id,
            self.tokenizer_version,
            self.tokenizer_artifact_sha256,
            self.tokenizer_vocab_size,
        )
        if observed != expected:
            raise HELLMZeroBackendError("Local HEL-LM-Zero manifest does not match ModelContract")
        if contract.metadata.get("artifact_manifest_sha256") != self.manifest_sha256:
            raise HELLMZeroBackendError(
                "ModelContract metadata.artifact_manifest_sha256 does not match local HEL-LM-Zero manifest"
            )

    def model_contract(self, *, compute_dtype: str = "F32") -> ModelContract:
        return ModelContract(
            model_id=self.model_id,
            model_version=self.model_version,
            architecture=self.architecture,
            tokenizer_id=self.tokenizer_id,
            tokenizer_version=self.tokenizer_version,
            tokenizer_artifact_sha256=self.tokenizer_artifact_sha256,
            tokenizer_vocab_size=self.tokenizer_vocab_size,
            input_modalities=frozenset({"text"}),
            output_modalities=frozenset({"text"}),
            tensor_bindings=(),
            max_context_tokens=self.max_context_tokens,
            compute_dtype=compute_dtype,
            metadata={
                "artifact_manifest_sha256": self.manifest_sha256,
                "checkpoint_step": self.checkpoint_step,
                "tokens_seen": self.tokens_seen,
                "checkpoint_sha256": self.checkpoint_sha256,
                "tokenizer_artifact_sha256": self.tokenizer_artifact_sha256,
                "model_config": dict(self.model_config),
            },
        )

    @property
    def parameter_count(self) -> int:
        config = self.model_config
        dim = int(config["d_model"])
        return (
            int(config["vocab_size"]) * dim
            + int(config["n_layers"]) * (
                4 * dim * dim
                + 3 * dim * int(config["d_ff"])
                + 2 * dim
            )
            + dim
        )

    @property
    def estimated_parameter_bytes(self) -> int:
        # The checkpoint model is initialized in float32; keep a conservative
        # parameter-only resident estimate. Activation/workspace cost is added
        # separately by the graph execution budget.
        return self.parameter_count * 4


def _required_text(value: Any, name: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise HELLMZeroBackendError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


class HELLMZeroTokenizerBackend:
    """Tokenizer adapter for the project's native Byte-Level BPE JSON file."""

    def __init__(self, manifest: LocalHELLMZeroManifest) -> None:
        manifest.verify_current_files()
        try:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(manifest.tokenizer_path))
        except ImportError as exc:
            raise HELLMZeroBackendError("The tokenizers package is required for HEL-LM-Zero") from exc
        except Exception as exc:
            raise HELLMZeroBackendError("Could not load the pinned HEL-LM-Zero tokenizer") from exc
        manifest.verify_current_files()
        self.vocab_size = int(self.tokenizer.get_vocab_size())
        if self.vocab_size != manifest.tokenizer_vocab_size:
            raise HELLMZeroBackendError("Loaded tokenizer vocabulary differs from the pinned manifest")
        self.eos_token_id = self.tokenizer.token_to_id("[EOS]")
        self.language_token_ids = {
            language: self.tokenizer.token_to_id(f"<|{language}|>")
            for language in _LANGUAGES
        }
        if self.eos_token_id is None or any(value is None for value in self.language_token_ids.values()):
            raise HELLMZeroBackendError("Pinned HEL-LM-Zero tokenizer is missing special tokens")

    def encode(self, text: str) -> Iterable[int]:
        if not isinstance(text, str):
            raise HELLMZeroBackendError("Tokenizer input must be text")
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)

    def language_token_id(self, language: str) -> int:
        try:
            return int(self.language_token_ids[language])
        except KeyError as exc:
            raise HELLMZeroBackendError(
                f"Unsupported HEL-LM-Zero language: {language!r}; expected ru, en or zh"
            ) from exc


class HELLMZeroCausalLMBackend:
    """Lazy native PyTorch inference backend for a pinned HEL-LM-Zero checkpoint."""

    def __init__(
        self,
        manifest: LocalHELLMZeroManifest,
        *,
        device: str = "cpu",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 256,
        tokenizer_backend: HELLMZeroTokenizerBackend | None = None,
    ) -> None:
        if not (
            device == "cpu"
            or device == "cuda"
            or (device.startswith("cuda:") and device[5:].isdigit())
        ):
            raise ValueError("device must be 'cpu', 'cuda' or a CUDA device such as 'cuda:0'")
        if isinstance(max_prompt_chars, bool) or not isinstance(max_prompt_chars, int) or max_prompt_chars <= 0:
            raise ValueError("max_prompt_chars must be a positive integer")
        if isinstance(max_new_tokens_limit, bool) or not isinstance(max_new_tokens_limit, int) or max_new_tokens_limit <= 0:
            raise ValueError("max_new_tokens_limit must be a positive integer")

        defaults = {
            "max_new_tokens": 128,
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 50,
        }
        defaults.update(dict(generation_defaults or {}))
        self._validate_generation_config(defaults, max_new_tokens_limit)

        self.manifest = manifest
        self.device = device
        self.max_prompt_chars = max_prompt_chars
        self.max_new_tokens_limit = max_new_tokens_limit
        self.generation_defaults = defaults
        self.tokenizer_backend = tokenizer_backend or HELLMZeroTokenizerBackend(manifest)
        self._lock = threading.RLock()
        self._torch: Any = None
        self._model: Any = None

    @staticmethod
    def _validate_generation_config(config: Mapping[str, Any], max_new_tokens_limit: int) -> None:
        allowed = {"max_new_tokens", "do_sample", "temperature", "top_k"}
        if set(config) - allowed:
            raise HELLMZeroBackendError("Unsupported HEL-LM-Zero generation setting")
        max_new = config.get("max_new_tokens")
        if isinstance(max_new, bool) or not isinstance(max_new, int) or not 1 <= max_new <= max_new_tokens_limit:
            raise HELLMZeroBackendError("max_new_tokens exceeds the configured generation limit")
        if not isinstance(config.get("do_sample"), bool):
            raise HELLMZeroBackendError("do_sample must be boolean")
        temperature = config.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0
        ):
            raise HELLMZeroBackendError("temperature must be finite and greater than zero")
        top_k = config.get("top_k")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0 or top_k > 200:
            raise HELLMZeroBackendError("top_k must be an integer between 0 and 200")

    def execution_profile(self) -> dict[str, Any]:
        return {
            "backend": "hel-lm-zero-native-v1",
            "device": self.device,
            "max_prompt_chars": self.max_prompt_chars,
            "max_new_tokens_limit": self.max_new_tokens_limit,
            "generation_defaults": dict(self.generation_defaults),
        }

    def execution_profile_sha256(self) -> str:
        return hashlib.sha256(_canonical(self.execution_profile())).hexdigest()

    def validate_contract(self, contract: ModelContract) -> None:
        self.manifest.validate_contract(contract)
        if contract.compute_dtype.upper() not in {"F16", "F32"}:
            raise HELLMZeroBackendError("HEL-LM-Zero supports compute_dtype F16 or F32")
        if contract.compute_dtype.upper() == "F16" and self.device == "cpu":
            raise HELLMZeroBackendError("HEL-LM-Zero F16 compute requires a CUDA device; use F32 on CPU")
        if contract.metadata.get("local_execution_profile") != self.execution_profile():
            raise HELLMZeroBackendError("ModelContract execution profile differs from HEL-LM-Zero backend")
        if contract.metadata.get("local_execution_profile_sha256") != self.execution_profile_sha256():
            raise HELLMZeroBackendError("ModelContract execution profile SHA-256 mismatch")

    def _load(self, contract: ModelContract) -> tuple[Any, Any]:
        self.validate_contract(contract)
        with self._lock:
            if self._model is not None:
                return self._torch, self._model
            self.manifest.verify_current_files()
            try:
                import torch
                from experiments.HEL_LM_ZERO_01_MODEL import HELLanguageModel, ModelConfig
            except ImportError as exc:
                raise HELLMZeroBackendError(
                    "PyTorch and experiments.HEL_LM_ZERO_01_MODEL are required for HEL-LM-Zero inference"
                ) from exc

            if self.device.startswith("cuda") and not torch.cuda.is_available():
                raise HELLMZeroBackendError("CUDA was requested for HEL-LM-Zero but is not available")

            try:
                checkpoint = _safe_torch_load(
                    torch,
                    self.manifest.checkpoint_path,
                    map_location="cpu",
                )
                if (
                    not isinstance(checkpoint, Mapping)
                    or checkpoint.get("format") != _CHECKPOINT_FORMAT
                    or int(checkpoint.get("step", -1)) != self.manifest.checkpoint_step
                    or dict(checkpoint.get("model_config", {})) != dict(self.manifest.model_config)
                ):
                    raise HELLMZeroBackendError("Loaded checkpoint metadata differs from the pinned manifest")
                model_state = checkpoint.get("model_state")
                if not isinstance(model_state, Mapping):
                    raise HELLMZeroBackendError("Checkpoint is missing model_state")
                model = HELLanguageModel(ModelConfig(**dict(self.manifest.model_config)))
                model.load_state_dict(model_state, strict=True)
                model.to(torch.device(self.device))
                model.eval()
                del model_state
                del checkpoint
            except HELLMZeroBackendError:
                raise
            except Exception as exc:
                raise HELLMZeroBackendError(
                    "Could not load the pinned HEL-LM-Zero checkpoint with safe weights_only loading"
                ) from exc

            self.manifest.verify_current_files()
            self._torch = torch
            self._model = model
            return torch, model

    def execute(
        self,
        contract: ModelContract,
        inputs: Any,
        tensors: Mapping[str, Any],
        dependencies: Mapping[str, Any],
        context: Any,
    ) -> Mapping[str, Any]:
        if not isinstance(inputs, Mapping):
            raise HELLMZeroBackendError("HEL model inputs must be a mapping")
        task = inputs.get("task", {})
        if not isinstance(task, Mapping):
            raise HELLMZeroBackendError("HEL task envelope must be a mapping")
        if task.get("modality", "text") != "text":
            raise HELLMZeroBackendError("HEL-LM-Zero currently accepts text input only")
        if task.get("output_modality") not in {None, "text"}:
            raise HELLMZeroBackendError("HEL-LM-Zero currently produces text output only")

        payload = task.get("payload")
        objective = task.get("objective")
        if payload is not None and not isinstance(payload, str):
            raise HELLMZeroBackendError("HEL-LM-Zero text payload must be a string")
        if objective is not None and not isinstance(objective, str):
            raise HELLMZeroBackendError("HEL task objective must be text")
        labels = {
            "ru": {
                "objective": "Цель",
                "payload": "Входные данные",
                "memory": "Релевантная память",
                "context": "Контекст",
                "previous": "Предыдущая попытка",
                "feedback": "Замечания критика",
            },
            "en": {
                "objective": "Objective",
                "payload": "Input",
                "memory": "Relevant memory",
                "context": "Context",
                "previous": "Previous attempt",
                "feedback": "Critic feedback",
            },
            "zh": {
                "objective": "目标",
                "payload": "输入",
                "memory": "相关记忆",
                "context": "上下文",
                "previous": "上一次尝试",
                "feedback": "批评反馈",
            },
        }
        task_metadata = task.get("metadata", {})
        if not isinstance(task_metadata, Mapping):
            task_metadata = {}
        language = task_metadata.get("language", "ru")
        if not isinstance(language, str) or language not in _LANGUAGES:
            raise HELLMZeroBackendError("task.metadata.language must be one of ru, en or zh")
        field_labels = labels[language]
        prompt_parts: list[str] = []
        if isinstance(objective, str) and objective.strip():
            prompt_parts.append(field_labels["objective"] + ":\n" + objective.strip())
        if isinstance(payload, str) and payload.strip():
            prompt_parts.append(field_labels["payload"] + ":\n" + payload.strip())

        memory = inputs.get("memory_context", [])
        if isinstance(memory, list):
            summaries = [
                str(item.get("summary", ""))
                for item in memory
                if isinstance(item, Mapping) and item.get("summary")
            ]
            if summaries:
                prompt_parts.append(field_labels["memory"] + ":\n" + "\n".join(summaries))

        context_pack = inputs.get("context_pack", {})
        if isinstance(context_pack, Mapping):
            segments = context_pack.get("segments", [])
            if isinstance(segments, list):
                summaries = [
                    str(item.get("summary", ""))
                    for item in segments
                    if isinstance(item, Mapping) and item.get("summary")
                ]
                if summaries:
                    prompt_parts.append(field_labels["context"] + ":\n" + "\n".join(summaries))

        previous = inputs.get("previous_attempt")
        if isinstance(previous, str) and previous.strip():
            prompt_parts.append(field_labels["previous"] + ":\n" + previous.strip())
        feedback = inputs.get("critic_feedback")
        if isinstance(feedback, str) and feedback.strip():
            prompt_parts.append(field_labels["feedback"] + ":\n" + feedback.strip())

        prompt = "\n\n".join(prompt_parts) or field_labels["payload"] + ":\n"
        if len(prompt) > self.max_prompt_chars:
            raise HELLMZeroBackendError("HEL-LM-Zero prompt exceeds max_prompt_chars")

        payload_tokens = list(self.tokenizer_backend.encode(prompt))
        prompt_ids = [self.tokenizer_backend.language_token_id(language), *payload_tokens]
        prompt_tokens = len(prompt_ids)
        max_context = contract.max_context_tokens
        if prompt_tokens >= max_context:
            raise HELLMZeroBackendError(
                f"Prompt contains {prompt_tokens} tokens and exhausts model context {max_context}"
            )

        generation = dict(self.generation_defaults)
        for key in ("max_new_tokens", "do_sample", "temperature", "top_k"):
            if key in task_metadata:
                generation[key] = task_metadata[key]
        self._validate_generation_config(generation, self.max_new_tokens_limit)
        max_new_tokens = min(
            int(generation["max_new_tokens"]),
            max_context - prompt_tokens,
        )

        torch, model = self._load(contract)
        device = torch.device(self.device)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated_ids: list[int] = []
        use_autocast = contract.compute_dtype.upper() == "F16" and device.type == "cuda"
        try:
            with torch.inference_mode():
                for _ in range(max_new_tokens):
                    if context is not None:
                        context.check_deadline()
                    model_input = input_ids[:, -contract.max_context_tokens :]
                    if use_autocast:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            logits, _ = model(model_input)
                    else:
                        logits, _ = model(model_input)
                    next_logits = logits[:, -1, :] / float(generation["temperature"])
                    top_k = int(generation["top_k"])
                    if top_k > 0 and top_k < next_logits.shape[-1]:
                        threshold = torch.topk(next_logits, top_k, dim=-1).values[:, -1].unsqueeze(-1)
                        next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
                    if generation["do_sample"]:
                        probabilities = torch.softmax(next_logits.float(), dim=-1)
                        next_token = torch.multinomial(probabilities, num_samples=1)
                    else:
                        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                    token_id = int(next_token.item())
                    generated_ids.append(token_id)
                    input_ids = torch.cat((input_ids, next_token), dim=1)
                    if token_id == self.tokenizer_backend.eos_token_id:
                        break
        except Exception:
            if context is not None:
                context.check_deadline()
            raise
        if context is not None:
            context.check_deadline()

        output_text = self.tokenizer_backend.decode(generated_ids)
        return {
            "text": output_text,
            "model_id": contract.model_id,
            "model_version": contract.model_version,
            "artifact_manifest_sha256": self.manifest.manifest_sha256,
            "checkpoint_step": self.manifest.checkpoint_step,
            "language": language,
            "prompt_token_count": prompt_tokens,
            "generated_token_count": len(generated_ids),
        }

    def close(self) -> None:
        with self._lock:
            model = self._model
            torch = self._torch
            self._model = None
            self._torch = None
        if model is not None:
            del model
        if torch is not None and self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _runtime_model_resources(
    manifest: LocalHELLMZeroManifest,
    resources: Mapping[str, Any] | None,
) -> dict[str, Any]:
    result = {
        "estimated_memory_bytes": manifest.estimated_parameter_bytes,
        "resident_memory_bytes": manifest.estimated_parameter_bytes,
    }
    if resources is not None:
        result.update(dict(resources))
    return result


def bind_local_hel_lm_zero_model(
    runtime: Any,
    graph: Any,
    manifest: LocalHELLMZeroManifest,
    *,
    executor_id: str,
    node_id: str = "hel.model_executor",
    device: str = "cpu",
    compute_dtype: str = "F32",
    max_prompt_chars: int = 262_144,
    generation_defaults: Mapping[str, Any] | None = None,
    max_new_tokens_limit: int = 256,
    provenance: Mapping[str, Any] | None = None,
    resources: Mapping[str, Any] | None = None,
) -> str:
    """Bind HEL-LM-Zero to a new FamilyGraph model_executor node."""
    if not isinstance(manifest, LocalHELLMZeroManifest):
        raise TypeError("manifest must be a LocalHELLMZeroManifest")
    manifest.verify_current_files()
    contract = manifest.model_contract(compute_dtype=compute_dtype)
    tokenizer_backend: HELLMZeroTokenizerBackend | None = None
    tokenizer_needs_registration = False
    if runtime.tokenizers.contains(contract.tokenizer_id, contract.tokenizer_version):
        descriptor = runtime.tokenizers.get(contract.tokenizer_id, contract.tokenizer_version)
        if (
            descriptor.artifact_sha256 != manifest.tokenizer_artifact_sha256
            or descriptor.vocab_size != manifest.tokenizer_vocab_size
            or not isinstance(descriptor.backend, HELLMZeroTokenizerBackend)
        ):
            raise HELLMZeroBackendError(
                "Registered tokenizer does not match the pinned HEL-LM-Zero tokenizer artifact"
            )
        tokenizer_backend = descriptor.backend
    else:
        tokenizer_backend = HELLMZeroTokenizerBackend(manifest)
        tokenizer_needs_registration = True

    backend = HELLMZeroCausalLMBackend(
        manifest,
        device=device,
        max_prompt_chars=max_prompt_chars,
        generation_defaults=generation_defaults,
        max_new_tokens_limit=max_new_tokens_limit,
        tokenizer_backend=tokenizer_backend,
    )
    contract = replace(
        contract,
        metadata={
            **dict(contract.metadata),
            "local_execution_profile": backend.execution_profile(),
            "local_execution_profile_sha256": backend.execution_profile_sha256(),
        },
    )
    backend.validate_contract(contract)
    try:
        if tokenizer_needs_registration:
            runtime.register_tokenizer(
                contract.tokenizer_id,
                contract.tokenizer_version,
                tokenizer_backend,
                vocab_size=manifest.tokenizer_vocab_size,
                artifact_sha256=manifest.tokenizer_artifact_sha256,
            )
        return runtime.bind_model(
            graph,
            contract,
            backend,
            executor_id=executor_id,
            node_id=node_id,
            provenance={
                **dict(provenance or {}),
                "local_artifact_manifest_sha256": manifest.manifest_sha256,
                "checkpoint_step": manifest.checkpoint_step,
                "checkpoint_sha256": manifest.checkpoint_sha256,
            },
            resources=_runtime_model_resources(manifest, resources),
        )
    except Exception:
        backend.close()
        if tokenizer_needs_registration:
            runtime.tokenizers._rollback_registration(
                contract.tokenizer_id,
                contract.tokenizer_version,
                tokenizer_backend,
            )
        raise


def register_local_hel_lm_zero_model(
    runtime: Any,
    graph: Any,
    manifest: LocalHELLMZeroManifest,
    *,
    executor_id: str,
    node_id: str = "hel.model_executor",
    device: str = "cpu",
    compute_dtype: str = "F32",
    max_prompt_chars: int = 262_144,
    generation_defaults: Mapping[str, Any] | None = None,
    max_new_tokens_limit: int = 256,
) -> str:
    """Rebind a persisted HEL-LM-Zero model_executor after HELRuntime restart."""
    if not isinstance(manifest, LocalHELLMZeroManifest):
        raise TypeError("manifest must be a LocalHELLMZeroManifest")
    manifest.verify_current_files()
    contract = manifest.model_contract(compute_dtype=compute_dtype)
    graph.validate()
    node = graph.nodes.get(node_id)
    if node is None or node.node_type != "model_executor":
        raise RuntimeError(f"Persisted FamilyGraph has no model_executor node: {node_id}")
    if node.version != contract.model_version:
        raise RuntimeError("Requested HEL-LM-Zero version differs from the persisted graph node")
    if node.spec.get("executor_id") != executor_id:
        raise RuntimeError("Requested executor_id differs from the persisted HEL-LM-Zero graph node")
    if runtime.executors.contains(executor_id):
        raise RuntimeError(f"Executor id is already registered: {executor_id}")
    if contract.tensor_bindings:
        raise RuntimeError("Local HEL-LM-Zero artifact mode requires tensor_bindings=()")

    missing_inputs = [
        modality for modality in contract.input_modalities
        if not runtime.modality_adapters.has_input(modality)
    ]
    missing_outputs = [
        modality for modality in contract.output_modalities
        if not runtime.modality_adapters.has_output(modality)
    ]
    if missing_inputs or missing_outputs:
        raise RuntimeError(
            "HEL-LM-Zero modality adapters must be re-registered before model rebind: "
            + ", ".join(sorted(set(missing_inputs + missing_outputs)))
        )

    adapter_manifest = runtime.modality_adapter_manifest(
        contract.input_modalities,
        contract.output_modalities,
    )
    adapter_manifest_sha256 = hashlib.sha256(_canonical(adapter_manifest)).hexdigest()
    contract = replace(
        contract,
        metadata={
            **dict(contract.metadata),
            "modality_adapter_manifest": adapter_manifest,
            "modality_adapter_set_sha256": adapter_manifest_sha256,
        },
    )

    tokenizer_backend: HELLMZeroTokenizerBackend
    tokenizer_needs_registration = False
    if runtime.tokenizers.contains(contract.tokenizer_id, contract.tokenizer_version):
        descriptor = runtime.tokenizers.get(contract.tokenizer_id, contract.tokenizer_version)
        if (
            descriptor.artifact_sha256 != manifest.tokenizer_artifact_sha256
            or descriptor.vocab_size != manifest.tokenizer_vocab_size
            or not isinstance(descriptor.backend, HELLMZeroTokenizerBackend)
        ):
            raise HELLMZeroBackendError(
                "Registered HEL-LM-Zero tokenizer differs from the persisted model contract"
            )
        tokenizer_backend = descriptor.backend
    else:
        tokenizer_backend = HELLMZeroTokenizerBackend(manifest)
        tokenizer_needs_registration = True

    backend = HELLMZeroCausalLMBackend(
        manifest,
        device=device,
        max_prompt_chars=max_prompt_chars,
        generation_defaults=generation_defaults,
        max_new_tokens_limit=max_new_tokens_limit,
        tokenizer_backend=tokenizer_backend,
    )
    contract = replace(
        contract,
        metadata={
            **dict(contract.metadata),
            "local_execution_profile": backend.execution_profile(),
            "local_execution_profile_sha256": backend.execution_profile_sha256(),
        },
    )
    try:
        backend.validate_contract(contract)
        expected_contract_sha = ModelExecutorAdapter.contract_sha256_for(
            contract,
            binding_manifest=(),
        )
        stored_config = dict(node.spec.get("config", {}))
        exact_fields = {
            "model_id": contract.model_id,
            "model_version": contract.model_version,
            "architecture": contract.architecture,
            "contract_sha256": expected_contract_sha,
            "tokenizer_id": contract.tokenizer_id,
            "tokenizer_version": contract.tokenizer_version,
            "tokenizer_artifact_sha256": contract.tokenizer_artifact_sha256.lower(),
            "tokenizer_vocab_size": contract.tokenizer_vocab_size,
            "input_modalities": sorted(contract.input_modalities),
            "output_modalities": sorted(contract.output_modalities),
            "max_context_tokens": contract.max_context_tokens,
            "compute_dtype": contract.compute_dtype,
            "tensor_bindings": [],
            "metadata": dict(contract.metadata),
            "kv_cache_compatibility": (
                {
                    **contract.kv_cache_compatibility.__dict__,
                    "compatibility_key": contract.kv_cache_compatibility.compatibility_key(),
                }
                if contract.kv_cache_compatibility is not None else None
            ),
        }
        if any(stored_config.get(key) != value for key, value in exact_fields.items()):
            raise RuntimeError(
                "Local HEL-LM-Zero artifacts or execution profile differ from the immutable graph contract"
            )

        if tokenizer_needs_registration:
            runtime.register_tokenizer(
                contract.tokenizer_id,
                contract.tokenizer_version,
                tokenizer_backend,
                vocab_size=manifest.tokenizer_vocab_size,
                artifact_sha256=manifest.tokenizer_artifact_sha256,
            )

        adapter = ModelExecutorAdapter(
            contract,
            backend,
            executor_id=executor_id,
            tokenizer_registry=runtime.tokenizers,
        )
        adapter.register_existing(graph, runtime.executors, node_id=node_id)
        runtime._managed_backends[executor_id] = backend
        runtime.modality_adapters.freeze(
            contract.input_modalities,
            contract.output_modalities,
        )
    except Exception:
        backend.close()
        if tokenizer_needs_registration:
            runtime.tokenizers._rollback_registration(
                contract.tokenizer_id,
                contract.tokenizer_version,
                tokenizer_backend,
            )
        raise
    return executor_id


__all__ = [
    "HELLMZeroBackendError",
    "HELLMZeroCausalLMBackend",
    "HELLMZeroTokenizerBackend",
    "LocalHELLMZeroManifest",
    "bind_local_hel_lm_zero_model",
    "register_local_hel_lm_zero_model",
]
