"""Local-only Hugging Face Transformers integration for HEL.

No model is downloaded by this module. A caller supplies an allowlisted local
directory and a hash manifest. Remote custom code and pickle weight files are
never enabled.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping

from ..model_adapter import ModelAdapterError, ModelContract


_MANIFEST_FORMAT = "HEL-LOCAL-TRANSFORMERS-ARTIFACTS"
_MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_NAME = "hel-artifacts.json"
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_MANIFEST_FILES = 16_384
_HASH_BLOCK_BYTES = 4 * 1024 * 1024
_SHA256_HEX = frozenset("0123456789abcdef")
_TOKENIZER_OPTIONAL_FILES = frozenset({
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "qwen.tiktoken",
    "tekken.json",
    "chat_template.jinja",
    "chat_template.json",
})


class TransformersBackendError(RuntimeError):
    """Raised when a local Transformers artifact or inference call is invalid."""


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
        raise TransformersBackendError("Artifact manifest contains non-canonical JSON data") from exc


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in _SHA256_HEX for char in value.lower())
    )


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


def tokenizer_files_fingerprint(files: Mapping[str, str]) -> str:
    """Canonical digest over sorted relative tokenizer paths and their hashes."""
    items = [
        {"path": name, "sha256": digest.lower()}
        for name, digest in sorted(files.items())
    ]
    return hashlib.sha256(_canonical({"files": items})).hexdigest()


@dataclass(frozen=True)
class LocalTransformersManifest:
    directory: Path
    manifest_sha256: str
    model_id: str
    model_version: str
    architecture: str
    max_context_tokens: int
    tokenizer_id: str
    tokenizer_version: str
    tokenizer_vocab_size: int
    tokenizer_artifact_sha256: str
    model_files: Mapping[str, str]
    tokenizer_files: Mapping[str, str]
    total_bytes: int

    @classmethod
    def load(
        cls,
        model_directory: str | Path,
        *,
        allowed_roots: Iterable[str | Path],
        manifest_name: str = _MANIFEST_NAME,
        max_model_bytes: int = 1024**4,
    ) -> "LocalTransformersManifest":
        directory = Path(model_directory).expanduser().resolve(strict=True)
        roots = tuple(Path(root).expanduser().resolve(strict=True) for root in allowed_roots)
        if not roots:
            raise TransformersBackendError("At least one model artifact allowlist root is required")
        if not directory.is_dir():
            raise TransformersBackendError("Model artifact path must be a directory")
        if isinstance(max_model_bytes, bool) or not isinstance(max_model_bytes, int) or max_model_bytes <= 0:
            raise ValueError("max_model_bytes must be a positive integer")
        if not any(_is_relative_to(directory, root) for root in roots):
            raise TransformersBackendError("Model artifact directory is outside configured allowlisted roots")

        manifest_relative = PurePosixPath(manifest_name)
        if (
            manifest_relative.is_absolute()
            or len(manifest_relative.parts) != 1
            or manifest_relative.parts[0] in {"", ".", ".."}
            or (manifest_relative.parts and manifest_relative.parts[0].endswith(":"))
        ):
            raise TransformersBackendError("manifest_name must be a plain file name")
        manifest_candidate = directory / manifest_relative.name
        if manifest_candidate.is_symlink():
            raise TransformersBackendError("Model artifact manifest must not be a symlink")
        manifest_path = manifest_candidate.resolve(strict=True)
        if not _is_relative_to(manifest_path, directory) or not manifest_path.is_file():
            raise TransformersBackendError("Model manifest path escapes or is not inside the model directory")
        if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise TransformersBackendError("Model artifact manifest exceeds 4 MiB")
        try:
            envelope = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TransformersBackendError("Model artifact manifest is not valid UTF-8 JSON") from exc
        if not isinstance(envelope, Mapping):
            raise TransformersBackendError("Model artifact manifest envelope must be an object")
        body = envelope.get("manifest")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not _valid_sha256(digest):
            raise TransformersBackendError("Model artifact manifest envelope is incomplete")
        actual_manifest_sha = hashlib.sha256(_canonical(dict(body))).hexdigest()
        if actual_manifest_sha != digest.lower():
            raise TransformersBackendError("Model artifact manifest SHA-256 mismatch")

        schema = body.get("schema_version")
        if (
            body.get("format") != _MANIFEST_FORMAT
            or isinstance(schema, bool)
            or not isinstance(schema, int)
            or schema != _MANIFEST_SCHEMA_VERSION
        ):
            raise TransformersBackendError("Unsupported local Transformers manifest schema")

        model_id = _required_text(body.get("model_id"), "model_id", 256)
        model_version = _required_text(body.get("model_version"), "model_version", 128)
        architecture = _required_text(body.get("architecture"), "architecture", 256)
        max_context_tokens = body.get("max_context_tokens")
        if (
            isinstance(max_context_tokens, bool)
            or not isinstance(max_context_tokens, int)
            or max_context_tokens <= 0
        ):
            raise TransformersBackendError("max_context_tokens must be a positive integer")
        tokenizer_id = _required_text(body.get("tokenizer_id"), "tokenizer_id", 256)
        tokenizer_version = _required_text(body.get("tokenizer_version"), "tokenizer_version", 128)
        vocab_size = body.get("tokenizer_vocab_size")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
            raise TransformersBackendError("tokenizer_vocab_size must be a positive integer")
        tokenizer_sha = body.get("tokenizer_artifact_sha256")
        if not _valid_sha256(tokenizer_sha):
            raise TransformersBackendError("tokenizer_artifact_sha256 must be a valid SHA-256")

        raw_model_files = body.get("model_files")
        raw_tokenizer_files = body.get("tokenizer_files")
        if not isinstance(raw_model_files, Mapping) or not isinstance(raw_tokenizer_files, Mapping):
            raise TransformersBackendError("Manifest model_files/tokenizer_files must be objects")
        if not raw_model_files or not raw_tokenizer_files:
            raise TransformersBackendError("Manifest must pin model and tokenizer files")
        if len(raw_model_files) + len(raw_tokenizer_files) > _MAX_MANIFEST_FILES:
            raise TransformersBackendError("Model artifact manifest contains too many files")

        clean_model_files = _validate_file_map(raw_model_files, "model_files")
        clean_tokenizer_files = _validate_file_map(raw_tokenizer_files, "tokenizer_files")
        if tokenizer_files_fingerprint(clean_tokenizer_files) != tokenizer_sha.lower():
            raise TransformersBackendError("Tokenizer file manifest does not match tokenizer_artifact_sha256")
        if "config.json" not in clean_model_files:
            raise TransformersBackendError("Model manifest must include config.json")
        _validate_transformers_file_selection(
            directory,
            clean_model_files,
            clean_tokenizer_files,
        )
        config_path = _resolve_manifest_file(directory, "config.json")
        try:
            model_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TransformersBackendError("Model config.json is invalid JSON") from exc
        architectures = model_config.get("architectures") if isinstance(model_config, Mapping) else None
        if not isinstance(architectures, list) or not architectures or architecture not in architectures:
            raise TransformersBackendError(
                "Manifest architecture must exactly match an entry in config.json architectures"
            )
        _validate_context_window(model_config, max_context_tokens)

        weight_files = [
            name for name in clean_model_files
            if name.endswith(".safetensors") or name.endswith(".safetensors.index.json")
        ]
        if not weight_files:
            raise TransformersBackendError(
                "Only safetensors model weights are accepted; no .safetensors files were pinned"
            )
        if any(
            name.endswith((".bin", ".pt", ".pth", ".py", ".pyc"))
            for name in clean_model_files
        ):
            raise TransformersBackendError(
                "Pickle-based weights and Python model code are not accepted"
            )
        safetensors_files = [
            name for name in clean_model_files if name.endswith(".safetensors")
        ]
        shard_indexes = [
            name for name in clean_model_files if name.endswith(".safetensors.index.json")
        ]
        if len(shard_indexes) > 1 or (
            shard_indexes and shard_indexes[0] != "model.safetensors.index.json"
        ):
            raise TransformersBackendError(
                "Transformers sharded checkpoints must use one canonical model.safetensors.index.json"
            )
        for index_name in shard_indexes:
            index_path = _resolve_manifest_file(directory, index_name)
            try:
                index_body = json.loads(index_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TransformersBackendError("Safetensors shard index is invalid JSON") from exc
            weight_map = index_body.get("weight_map") if isinstance(index_body, Mapping) else None
            if not isinstance(weight_map, Mapping) or not weight_map:
                raise TransformersBackendError("Safetensors shard index has no weight_map")
            referenced_shards = {
                _required_text(item, "safetensors shard", 4096)
                for item in weight_map.values()
            }
            unpinned_shards = sorted(referenced_shards - set(clean_model_files))
            if unpinned_shards:
                raise TransformersBackendError(
                    "Model manifest omits safetensors shards: " + ", ".join(unpinned_shards[:20])
                )
            if referenced_shards != set(safetensors_files):
                raise TransformersBackendError(
                    "Safetensors index must reference exactly the pinned safetensors shard files"
                )
        if not safetensors_files:
            raise TransformersBackendError("Safetensors index has no pinned safetensors shard files")
        if len(safetensors_files) > 1 and not shard_indexes:
            raise TransformersBackendError(
                "Multiple safetensors shards require a pinned .safetensors.index.json file"
            )

        total_bytes = 0
        all_files: dict[str, str] = {}
        for file_map in (clean_model_files, clean_tokenizer_files):
            for name, expected_sha in file_map.items():
                previous = all_files.get(name)
                if previous is not None and previous != expected_sha:
                    raise TransformersBackendError(f"Conflicting SHA-256 declarations for {name}")
                all_files[name] = expected_sha
        for name, expected_sha in sorted(all_files.items()):
            path = _resolve_manifest_file(directory, name)
            if path.is_symlink():
                raise TransformersBackendError(f"Symlinked model artifact is not accepted: {name}")
            actual_sha, size = _hash_file(path)
            if actual_sha != expected_sha:
                raise TransformersBackendError(f"Model artifact SHA-256 mismatch: {name}")
            total_bytes += size
            if total_bytes > max_model_bytes:
                raise TransformersBackendError(
                    f"Model artifact total size exceeds configured limit: {total_bytes} bytes"
                )

        return cls(
            directory=directory,
            manifest_sha256=digest.lower(),
            model_id=model_id,
            model_version=model_version,
            architecture=architecture,
            max_context_tokens=max_context_tokens,
            tokenizer_id=tokenizer_id,
            tokenizer_version=tokenizer_version,
            tokenizer_vocab_size=vocab_size,
            tokenizer_artifact_sha256=tokenizer_sha.lower(),
            model_files=clean_model_files,
            tokenizer_files=clean_tokenizer_files,
            total_bytes=total_bytes,
        )

    def verify_file_map(self, files: Mapping[str, str]) -> None:
        for name, expected_sha in sorted(files.items()):
            path = _resolve_manifest_file(self.directory, name)
            actual_sha, _size = _hash_file(path)
            if actual_sha != expected_sha:
                raise TransformersBackendError(f"Local model artifact changed after manifest validation: {name}")

    def verify_tokenizer_files(self) -> None:
        self.verify_file_map(self.tokenizer_files)

    def verify_model_files(self) -> None:
        self.verify_file_map(self.model_files)

    def verify_current_files(self) -> None:
        current = LocalTransformersManifest.load(
            self.directory,
            allowed_roots=(self.directory,),
        )
        if current.manifest_sha256 != self.manifest_sha256:
            raise TransformersBackendError(
                "Local Transformers artifact manifest changed after initial verification"
            )

    def validate_contract(self, contract: ModelContract) -> None:
        contract.validate()
        identity = (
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
        if identity != expected:
            raise TransformersBackendError("Local model/tokenizer manifest does not match ModelContract")
        pinned_manifest_sha = contract.metadata.get("artifact_manifest_sha256")
        if pinned_manifest_sha != self.manifest_sha256:
            raise TransformersBackendError(
                "ModelContract metadata.artifact_manifest_sha256 does not match local manifest"
            )


def write_local_transformers_manifest(
    model_directory: str | Path,
    *,
    model_id: str,
    model_version: str,
    architecture: str,
    max_context_tokens: int,
    tokenizer_id: str,
    tokenizer_version: str,
    tokenizer_vocab_size: int,
    model_files: Iterable[str],
    tokenizer_files: Iterable[str],
    manifest_name: str = _MANIFEST_NAME,
    max_model_bytes: int = 1024**4,
) -> str:
    """Create a hash manifest from explicit local file lists.

    File selection is explicit; this helper does not recursively trust or add
    every file in the directory. The caller should include config.json, all
    safetensors shards/index files, and the complete tokenizer vocabulary and
    configuration files needed by AutoTokenizer.
    """
    directory = Path(model_directory).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise TransformersBackendError("Model artifact path must be a directory")
    if isinstance(tokenizer_vocab_size, bool) or not isinstance(tokenizer_vocab_size, int) or tokenizer_vocab_size <= 0:
        raise ValueError("tokenizer_vocab_size must be a positive integer")
    if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int) or max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be a positive integer")
    if isinstance(max_model_bytes, bool) or not isinstance(max_model_bytes, int) or max_model_bytes <= 0:
        raise ValueError("max_model_bytes must be a positive integer")
    clean_model_names = sorted(set(
        _validate_file_map({item: "0" * 64 for item in model_files}, "model_files")
    ))
    clean_tokenizer_names = sorted(set(
        _validate_file_map({item: "0" * 64 for item in tokenizer_files}, "tokenizer_files")
    ))
    if not clean_model_names or not clean_tokenizer_names:
        raise TransformersBackendError("Model and tokenizer file selections must be non-empty")

    def build_hashes(names: list[str], label: str) -> tuple[dict[str, str], dict[str, int]]:
        result: dict[str, str] = {}
        sizes: dict[str, int] = {}
        for name in names:
            path = _resolve_manifest_file(directory, name)
            digest, size = _hash_file(path)
            result[name] = digest
            sizes[name] = size
        return result, sizes

    model_hashes, model_sizes = build_hashes(clean_model_names, "model_files")
    tokenizer_hashes, tokenizer_sizes = build_hashes(clean_tokenizer_names, "tokenizer_files")

    if "config.json" not in model_hashes:
        raise TransformersBackendError("Model manifest must include config.json")
    _validate_transformers_file_selection(
        directory,
        model_hashes,
        tokenizer_hashes,
    )
    config_path = _resolve_manifest_file(directory, "config.json")
    try:
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransformersBackendError("Model config.json is invalid JSON") from exc
    architectures = model_config.get("architectures") if isinstance(model_config, Mapping) else None
    if not isinstance(architectures, list) or not architectures or architecture not in architectures:
        raise TransformersBackendError(
            "Manifest architecture must exactly match an entry in config.json architectures"
        )
    _validate_context_window(model_config, max_context_tokens)
    safetensors_files = [
        name for name in model_hashes if name.endswith(".safetensors")
    ]
    shard_indexes = [
        name for name in model_hashes if name.endswith(".safetensors.index.json")
    ]
    if len(shard_indexes) > 1 or (
        shard_indexes and shard_indexes[0] != "model.safetensors.index.json"
    ):
        raise TransformersBackendError(
            "Transformers sharded checkpoints must use one canonical model.safetensors.index.json"
        )
    if not safetensors_files:
        raise TransformersBackendError("Model manifest must include at least one .safetensors weight file")
    if any(name.endswith((".bin", ".pt", ".pth", ".py", ".pyc")) for name in model_hashes):
        raise TransformersBackendError(
            "Pickle-based model weights and Python model code are not accepted"
        )
    if len(safetensors_files) > 1 and not shard_indexes:
        raise TransformersBackendError(
            "Multiple safetensors shards require a pinned .safetensors.index.json file"
        )
    for index_name in shard_indexes:
        try:
            index_body = json.loads(_resolve_manifest_file(directory, index_name).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TransformersBackendError("Safetensors shard index is invalid JSON") from exc
        weight_map = index_body.get("weight_map") if isinstance(index_body, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise TransformersBackendError("Safetensors shard index has no weight_map")
        referenced_shards = {
            _required_text(item, "safetensors shard", 4096)
            for item in weight_map.values()
        }
        missing_shards = sorted(referenced_shards - set(model_hashes))
        if missing_shards:
            raise TransformersBackendError(
                "Model manifest omits safetensors shards: " + ", ".join(missing_shards[:20])
            )
        if referenced_shards != set(safetensors_files):
            raise TransformersBackendError(
                "Safetensors index must reference exactly the selected safetensors shard files"
            )
    merged_sizes = {**model_sizes, **tokenizer_sizes}
    if sum(merged_sizes.values()) > max_model_bytes:
        raise TransformersBackendError(
            f"Selected model/tokenizer files exceed max_model_bytes={max_model_bytes}"
        )
    if len(model_hashes) + len(tokenizer_hashes) > _MAX_MANIFEST_FILES:
        raise TransformersBackendError("Model artifact manifest contains too many files")

    body = {
        "format": _MANIFEST_FORMAT,
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "model_id": _required_text(model_id, "model_id", 256),
        "model_version": _required_text(model_version, "model_version", 128),
        "architecture": _required_text(architecture, "architecture", 256),
        "max_context_tokens": max_context_tokens,
        "tokenizer_id": _required_text(tokenizer_id, "tokenizer_id", 256),
        "tokenizer_version": _required_text(tokenizer_version, "tokenizer_version", 128),
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "tokenizer_artifact_sha256": tokenizer_files_fingerprint(tokenizer_hashes),
        "model_files": model_hashes,
        "tokenizer_files": tokenizer_hashes,
    }
    manifest_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    envelope = {"manifest": body, "sha256": manifest_sha256}
    manifest_relative = PurePosixPath(manifest_name)
    if (
        manifest_relative.is_absolute()
        or len(manifest_relative.parts) != 1
        or manifest_relative.parts[0] in {"", ".", ".."}
        or (manifest_relative.parts and manifest_relative.parts[0].endswith(":"))
    ):
        raise TransformersBackendError("manifest_name must be a plain file name")
    target_candidate = directory / manifest_relative.name
    if target_candidate.is_symlink():
        raise TransformersBackendError("Cannot replace a symlinked local model manifest")
    target = target_candidate.resolve(strict=False)
    if not _is_relative_to(target, directory):
        raise TransformersBackendError("Model manifest output path escapes model directory")
    payload = _canonical(envelope)
    if len(payload) > _MAX_MANIFEST_BYTES:
        raise TransformersBackendError("Generated model artifact manifest exceeds 4 MiB")
    descriptor, temporary = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(directory)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        if os.name != "nt" and hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(str(directory), os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return manifest_sha256


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _required_text(value: Any, name: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise TransformersBackendError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _validate_file_map(raw: Mapping[str, Any], name: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_name, raw_sha in raw.items():
        relative_name = _required_text(raw_name, f"{name} path", 4096)
        if "\\" in relative_name:
            raise TransformersBackendError(f"Backslash path is not accepted in {name}: {relative_name}")
        relative = PurePosixPath(relative_name)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise TransformersBackendError(f"Unsafe relative path in {name}: {relative_name}")
        if not _valid_sha256(raw_sha):
            raise TransformersBackendError(f"Invalid SHA-256 in {name}: {relative_name}")
        if relative_name in result:
            raise TransformersBackendError(f"Duplicate path in {name}: {relative_name}")
        result[relative_name] = raw_sha.lower()
    return result


def _validate_context_window(config: Mapping[str, Any], max_context_tokens: int) -> None:
    configured_limits = []
    for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"):
        value = config.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise TransformersBackendError(
                f"config.json {key} must be a positive integer when provided"
            )
        configured_limits.append((key, value))
    if configured_limits:
        declared_limit = min(value for _key, value in configured_limits)
        if max_context_tokens > declared_limit:
            detail = ", ".join(f"{key}={value}" for key, value in configured_limits)
            raise TransformersBackendError(
                f"Manifest max_context_tokens={max_context_tokens} exceeds config.json limits ({detail})"
            )


def _validate_transformers_file_selection(
    directory: Path,
    model_files: Mapping[str, str],
    tokenizer_files: Mapping[str, str],
) -> None:
    """Reject implicit Transformers sidecar loading from unpinned files."""
    safetensors_files = {
        name for name in model_files if name.endswith(".safetensors")
    }
    index_name = "model.safetensors.index.json"
    for name in ("model.safetensors", index_name):
        if (directory / name).exists() and name not in model_files:
            raise TransformersBackendError(
                f"Transformers weight file {name} exists but is not pinned in model_files"
            )
    if index_name in model_files:
        if not safetensors_files:
            raise TransformersBackendError("Safetensors index requires at least one pinned weight shard")
    elif safetensors_files != {"model.safetensors"}:
        raise TransformersBackendError(
            "A single-file checkpoint must pin model.safetensors; sharded checkpoints must pin "
            "model.safetensors.index.json and every referenced shard"
        )

    for name in ("generation_config.json",):
        if (directory / name).exists() and name not in model_files:
            raise TransformersBackendError(
                f"Transformers sidecar {name} exists but is not pinned in model_files"
            )

    for name in (
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    ):
        if (directory / name).exists():
            raise TransformersBackendError(
                f"Unsupported auxiliary model file is present: {name}; use a merged safetensors checkpoint"
            )

    for name in _TOKENIZER_OPTIONAL_FILES:
        if (directory / name).exists() and name not in tokenizer_files:
            raise TransformersBackendError(
                f"Tokenizer sidecar {name} exists but is not pinned in tokenizer_files"
            )


def _resolve_manifest_file(directory: Path, relative_name: str) -> Path:
    relative = PurePosixPath(relative_name)
    if (
        relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or (relative.parts and relative.parts[0].endswith(":"))
    ):
        raise TransformersBackendError(f"Unsafe model artifact path: {relative_name}")
    candidate = directory / Path(*relative.parts)
    current = directory
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise TransformersBackendError(f"Symlinked model artifact is not accepted: {relative_name}")
    target = candidate.resolve(strict=True)
    if not _is_relative_to(target, directory):
        raise TransformersBackendError(f"Model artifact escapes model directory: {relative_name}")
    if not target.is_file():
        raise TransformersBackendError(f"Model artifact is not a file: {relative_name}")
    return target


class TransformersTokenizerBackend:
    """Tokenizer implementation loaded only from a verified local artifact directory."""

    def __init__(self, manifest: LocalTransformersManifest) -> None:
        self.manifest = manifest
        self.manifest.verify_tokenizer_files()
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TransformersBackendError(
                "Transformers is required for the local tokenizer integration"
            ) from exc
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(manifest.directory),
                local_files_only=True,
                trust_remote_code=False,
                use_fast=True,
            )
        except Exception as exc:
            raise TransformersBackendError("Could not load the pinned local tokenizer") from exc
        self.vocab_size = len(self.tokenizer)
        if self.vocab_size != manifest.tokenizer_vocab_size:
            raise TransformersBackendError(
                f"Loaded tokenizer vocabulary size {self.vocab_size} does not match manifest "
                f"{manifest.tokenizer_vocab_size}"
            )

    def encode(self, text: str) -> Iterable[int]:
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)


class TransformersCausalLMBackend:
    """Lazy local-only AutoModelForCausalLM backend with request deadline checks."""

    @classmethod
    def build_execution_profile(
        cls,
        *,
        device: str,
        max_prompt_chars: int,
        generation_defaults: Mapping[str, Any] | None,
        max_new_tokens_limit: int,
        prompt_builder: Callable[[ModelContract, Mapping[str, Any]], str] | None,
        prompt_builder_sha256: str | None,
    ) -> dict[str, Any]:
        if not isinstance(device, str) or not (
            device == "cpu"
            or device == "cuda"
            or (
                device.startswith("cuda:")
                and device[5:].isdigit()
            )
        ):
            raise ValueError("device must be 'cpu', 'cuda' or a CUDA device such as 'cuda:0'")
        if (
            isinstance(max_prompt_chars, bool)
            or not isinstance(max_prompt_chars, int)
            or max_prompt_chars <= 0
        ):
            raise ValueError("max_prompt_chars must be a positive integer")
        if (
            isinstance(max_new_tokens_limit, bool)
            or not isinstance(max_new_tokens_limit, int)
            or max_new_tokens_limit <= 0
        ):
            raise ValueError("max_new_tokens_limit must be a positive integer")
        if prompt_builder is not None and not callable(prompt_builder):
            raise TypeError("prompt_builder must be callable")
        if prompt_builder is not None and not _valid_sha256(prompt_builder_sha256):
            raise ValueError(
                "A custom prompt_builder requires prompt_builder_sha256 to pin its application code"
            )
        if prompt_builder is None and prompt_builder_sha256 is not None:
            raise ValueError("prompt_builder_sha256 requires a custom prompt_builder")
        defaults = dict(generation_defaults or {})
        try:
            canonical_defaults = json.loads(_canonical(defaults).decode("utf-8"))
            cls._generation_config(canonical_defaults, {}, max_new_tokens_limit)
        except (TypeError, ValueError, TransformersBackendError) as exc:
            raise ValueError("generation_defaults must be valid canonical generation settings") from exc
        return {
            "backend": "transformers-local-causal-lm-v1",
            "device": device,
            "max_prompt_chars": max_prompt_chars,
            "max_new_tokens_limit": max_new_tokens_limit,
            "generation_defaults": canonical_defaults,
            "prompt_builder_sha256": (
                prompt_builder_sha256.lower() if prompt_builder_sha256 is not None else None
            ),
        }

    @staticmethod
    def execution_profile_digest(profile: Mapping[str, Any]) -> str:
        return hashlib.sha256(_canonical(dict(profile))).hexdigest()

    def __init__(
        self,
        manifest: LocalTransformersManifest,
        *,
        device: str = "cpu",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 2_048,
        tokenizer_backend: TransformersTokenizerBackend | None = None,
        prompt_builder: Callable[[ModelContract, Mapping[str, Any]], str] | None = None,
        prompt_builder_sha256: str | None = None,
    ) -> None:
        if device != "cpu" and not device.startswith("cuda"):
            raise ValueError("device must be 'cpu' or a CUDA device such as 'cuda:0'")
        if isinstance(max_prompt_chars, bool) or not isinstance(max_prompt_chars, int) or max_prompt_chars <= 0:
            raise ValueError("max_prompt_chars must be a positive integer")
        if isinstance(max_new_tokens_limit, bool) or not isinstance(max_new_tokens_limit, int) or max_new_tokens_limit <= 0:
            raise ValueError("max_new_tokens_limit must be a positive integer")
        if prompt_builder is not None and not callable(prompt_builder):
            raise TypeError("prompt_builder must be callable")
        if prompt_builder is not None and not _valid_sha256(prompt_builder_sha256):
            raise ValueError(
                "A custom prompt_builder requires prompt_builder_sha256 to pin its application code"
            )
        if prompt_builder is None and prompt_builder_sha256 is not None:
            raise ValueError("prompt_builder_sha256 requires a custom prompt_builder")
        defaults = dict(generation_defaults or {})
        try:
            _canonical(defaults)
            self._generation_config(defaults, {}, max_new_tokens_limit)
        except (TypeError, ValueError, TransformersBackendError) as exc:
            raise ValueError("generation_defaults must be valid canonical generation settings") from exc
        self._execution_profile = self.build_execution_profile(
            device=device,
            max_prompt_chars=max_prompt_chars,
            generation_defaults=generation_defaults,
            max_new_tokens_limit=max_new_tokens_limit,
            prompt_builder=prompt_builder,
            prompt_builder_sha256=prompt_builder_sha256,
        )
        self.manifest = manifest
        self.device = device
        self.max_prompt_chars = max_prompt_chars
        self.max_new_tokens_limit = max_new_tokens_limit
        self.tokenizer_backend = tokenizer_backend
        self.generation_defaults = dict(self._execution_profile["generation_defaults"])
        self.prompt_builder = prompt_builder
        self.prompt_builder_sha256 = self._execution_profile["prompt_builder_sha256"]
        self._lock = threading.RLock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._stopping_criteria_type: Any = None

    def execution_profile(self) -> dict[str, Any]:
        return json.loads(_canonical(self._execution_profile).decode("utf-8"))

    def execution_profile_sha256(self) -> str:
        return self.execution_profile_digest(self._execution_profile)

    def validate_contract(self, contract: ModelContract) -> None:
        contract.validate()
        self.manifest.validate_contract(contract)
        if contract.compute_dtype.upper() not in {"F16", "BF16", "F32"}:
            raise TransformersBackendError(
                f"Unsupported Transformers compute dtype: {contract.compute_dtype}"
            )
        if self.device.startswith("cuda:") and not self.device[5:].isdigit():
            raise TransformersBackendError("CUDA device index must be a non-negative integer")

    def _load(self, contract: ModelContract) -> tuple[Any, Any, Any]:
        self.manifest.validate_contract(contract)
        with self._lock:
            if self._model is not None:
                return self._torch, self._model, self._tokenizer
            self.manifest.verify_model_files()
            try:
                import torch
                from transformers import (
                    AutoModelForCausalLM,
                    AutoTokenizer,
                    StoppingCriteria,
                    StoppingCriteriaList,
                )
            except ImportError as exc:
                raise TransformersBackendError(
                    "PyTorch and Transformers are required for real causal-LM inference"
                ) from exc

            if self.device.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise TransformersBackendError("CUDA was requested but is not available")
                try:
                    torch.device(self.device)
                except Exception as exc:
                    raise TransformersBackendError(f"Invalid CUDA device: {self.device}") from exc

            dtype_name = contract.compute_dtype.upper()
            dtype_map = {
                "F16": torch.float16,
                "BF16": torch.bfloat16,
                "F32": torch.float32,
            }
            torch_dtype = dtype_map.get(dtype_name)
            if torch_dtype is None:
                raise TransformersBackendError(
                    f"Unsupported Transformers compute dtype: {contract.compute_dtype}"
                )

            try:
                self.manifest.verify_tokenizer_files()
                if self.tokenizer_backend is not None:
                    tokenizer = self.tokenizer_backend.tokenizer
                else:
                    tokenizer = AutoTokenizer.from_pretrained(
                        str(self.manifest.directory),
                        local_files_only=True,
                        trust_remote_code=False,
                        use_fast=True,
                    )
                if len(tokenizer) != contract.tokenizer_vocab_size:
                    raise TransformersBackendError("Transformers tokenizer vocabulary changed after manifest validation")
                model = AutoModelForCausalLM.from_pretrained(
                    str(self.manifest.directory),
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                )
                model.to(torch.device(self.device))
                model.eval()
            except TransformersBackendError:
                raise
            except Exception as exc:
                raise TransformersBackendError(
                    "Could not load local safetensors causal-LM artifacts"
                ) from exc

            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._stopping_criteria_type = (StoppingCriteria, StoppingCriteriaList)
            return torch, model, tokenizer

    @staticmethod
    def _default_prompt(inputs: Mapping[str, Any]) -> str:
        task = inputs.get("task", {})
        if not isinstance(task, Mapping):
            task = {}
        parts: list[str] = []
        objective = task.get("objective")
        if isinstance(objective, str) and objective:
            parts.append("Objective:\n" + objective)
        payload = task.get("payload")
        if isinstance(payload, str) and payload:
            parts.append("Input:\n" + payload)
        memory = inputs.get("memory_context", [])
        if isinstance(memory, list):
            summaries = [
                str(item.get("summary", ""))
                for item in memory
                if isinstance(item, Mapping) and item.get("summary")
            ]
            if summaries:
                parts.append("Relevant memory:\n" + "\n".join(summaries))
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
                    parts.append("Context:\n" + "\n".join(summaries))
        previous = inputs.get("previous_attempt")
        if isinstance(previous, str) and previous:
            parts.append("Previous attempt:\n" + previous)
        feedback = inputs.get("critic_feedback")
        if isinstance(feedback, str) and feedback:
            parts.append("Critic feedback:\n" + feedback)
        return "\n\n".join(parts) or "Continue the task."

    @staticmethod
    def _generation_config(
        defaults: Mapping[str, Any],
        task_metadata: Mapping[str, Any],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        allowed = {
            "max_new_tokens",
            "do_sample",
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "num_beams",
        }
        merged = {**dict(defaults), **{
            key: value for key, value in task_metadata.items() if key in allowed
        }}
        result = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 50,
            "repetition_penalty": 1.0,
            "num_beams": 1,
        }
        result.update(merged)
        result["max_new_tokens"] = _positive_int(result["max_new_tokens"], "max_new_tokens")
        if not isinstance(result["do_sample"], bool):
            raise TransformersBackendError("do_sample must be boolean")
        for key in ("temperature", "top_p", "repetition_penalty"):
            value = result[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise TransformersBackendError(f"{key} must be finite numeric")
            result[key] = float(value)
        if result["temperature"] <= 0 or not 0 < result["top_p"] <= 1 or result["repetition_penalty"] <= 0:
            raise TransformersBackendError("Invalid temperature, top_p or repetition_penalty")
        for key in ("top_k", "num_beams"):
            result[key] = _positive_int(result[key], key)
        if result["top_k"] > 200 or result["num_beams"] > 4:
            raise TransformersBackendError(
                "top_k is capped at 200 and num_beams is capped at 4"
            )
        unknown = set(merged) - allowed
        if unknown:
            raise TransformersBackendError(
                "Unsupported generation settings: " + ", ".join(sorted(unknown))
            )
        return result

    def execute(
        self,
        contract: ModelContract,
        inputs: Any,
        tensors: Mapping[str, Any],
        dependencies: Mapping[str, Any],
        context: Any,
    ) -> Mapping[str, Any]:
        if not isinstance(inputs, Mapping):
            raise TransformersBackendError("HEL model inputs must be a mapping")
        task = inputs.get("task", {})
        if not isinstance(task, Mapping):
            raise TransformersBackendError("HEL task envelope must be a mapping")
        if task.get("modality", "text") != "text":
            raise TransformersBackendError("Local causal-LM backend accepts text input only")
        requested_output = task.get("output_modality")
        if requested_output not in {None, "text"}:
            raise TransformersBackendError("Local causal-LM backend produces text only")

        prompt = (
            self.prompt_builder(contract, inputs)
            if self.prompt_builder is not None
            else self._default_prompt(inputs)
        )
        if not isinstance(prompt, str):
            raise TransformersBackendError("prompt_builder must return text")
        if len(prompt) > self.max_prompt_chars:
            raise TransformersBackendError("Model prompt exceeds max_prompt_chars")

        torch, model, tokenizer = self._load(contract)
        if context is not None:
            context.check_deadline()
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = encoded["input_ids"].to(torch.device(self.device))
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(torch.device(self.device))
        prompt_tokens = int(input_ids.shape[-1])
        if contract.max_context_tokens > 0 and prompt_tokens >= contract.max_context_tokens:
            raise TransformersBackendError(
                f"Prompt length {prompt_tokens} exhausts model context {contract.max_context_tokens}"
            )

        task_metadata = task.get("metadata", {})
        if not isinstance(task_metadata, Mapping):
            task_metadata = {}
        generation = self._generation_config(
            self.generation_defaults,
            task_metadata,
            min(256, max(1, contract.max_context_tokens - prompt_tokens))
            if contract.max_context_tokens > 0 else 256,
        )
        generation["max_new_tokens"] = min(
            generation["max_new_tokens"],
            self.max_new_tokens_limit,
        )
        if contract.max_context_tokens > 0:
            generation["max_new_tokens"] = min(
                generation["max_new_tokens"],
                contract.max_context_tokens - prompt_tokens,
            )

        stopping_criteria_type = self._stopping_criteria_type
        stopping_criteria = None
        if context is not None and stopping_criteria_type is not None:
            BaseStoppingCriteria, CriteriaList = stopping_criteria_type

            class _RequestDeadlineStopper(BaseStoppingCriteria):
                def __call__(self, generated_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    context.check_deadline()
                    return False

            stopping_criteria = CriteriaList([_RequestDeadlineStopper()])

        generate_kwargs = dict(generation)
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask
        if tokenizer.pad_token_id is not None:
            generate_kwargs["pad_token_id"] = tokenizer.pad_token_id
        elif tokenizer.eos_token_id is not None:
            generate_kwargs["pad_token_id"] = tokenizer.eos_token_id
        if stopping_criteria is not None:
            generate_kwargs["stopping_criteria"] = stopping_criteria

        try:
            with torch.inference_mode():
                generated = model.generate(input_ids=input_ids, **generate_kwargs)
        except Exception as exc:
            if context is not None:
                # Preserve request deadline/cancellation errors raised from
                # the stopping-criteria callback inside model.generate().
                context.check_deadline()
            if isinstance(exc, TransformersBackendError):
                raise
            raise TransformersBackendError("Local causal-LM generation failed") from exc
        if context is not None:
            context.check_deadline()
        generated_ids = generated[0, prompt_tokens:]
        output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if not isinstance(output_text, str):
            raise TransformersBackendError("Tokenizer decode returned a non-text result")
        return {
            "text": output_text,
            "model_id": contract.model_id,
            "model_version": contract.model_version,
            "artifact_manifest_sha256": self.manifest.manifest_sha256,
            "prompt_token_count": prompt_tokens,
            "generated_token_count": int(generated_ids.shape[-1]),
        }

    def close(self) -> None:
        with self._lock:
            model = self._model
            torch = self._torch
            self._model = None
            self._tokenizer = None
            self._torch = None
            self._stopping_criteria_type = None
        if model is not None:
            del model
        if torch is not None and self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TransformersBackendError(f"{name} must be a positive integer")
    return value


__all__ = [
    "LocalTransformersManifest",
    "TransformersBackendError",
    "TransformersCausalLMBackend",
    "TransformersTokenizerBackend",
    "tokenizer_files_fingerprint",
    "write_local_transformers_manifest",
]
