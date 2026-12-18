"""W16.10-E1: bridge a real RFS Recursive Family archive into private Target publication.

The first correctness backend deliberately uses the production W16.5 exact,
host-staged delta applier. It mutates only a newly-created private nn.Module.
The published Base generation is never passed to W16.5 and remains immutable.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rfs2.recursive_family import RFSRecursiveFamilyReader
from rfs2.w16_5_adaptive_delta_runtime import (
    _apply_recursive_version_to_model as _w16_5_apply_recursive_version_to_model,
)

from w16_10_torch_executor_integration import (
    assert_private_torch_module,
    build_target_generation,
)
from w16_10_serving_generation_isolation import ServingArtifact, ServingGenerationRuntime


class RFS2ProductionBridgeError(RuntimeError):
    """Base class for fail-closed RFS2 bridge errors."""


class RFS2SourcePinError(RFS2ProductionBridgeError):
    pass


class RFS2ModelArchiveSchemaError(RFS2ProductionBridgeError):
    pass


class RFS2BaseMutationError(RFS2ProductionBridgeError):
    pass


@dataclass(frozen=True)
class RFS2TargetBuildResult:
    generation_id: int
    base_version: str
    target_version: str
    archive_sha256: str
    parameter_count: int
    apply_report: dict[str, Any]
    archive_report: Optional[dict[str, Any]]
    target_parameter_sha256: dict[str, str]
    source_pin_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "base_version": self.base_version,
            "target_version": self.target_version,
            "archive_sha256": self.archive_sha256,
            "parameter_count": self.parameter_count,
            "apply_report": self.apply_report,
            "archive_report": self.archive_report,
            "target_parameter_sha256": self.target_parameter_sha256,
            "source_pin_report": self.source_pin_report,
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_rfs2_sources(
    repo_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    pins_file = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else Path(__file__).resolve().with_name("w16_10_e1_source_pins.json")
    )
    if not pins_file.is_file():
        raise RFS2SourcePinError(f"Source pin manifest not found: {pins_file}")
    manifest = json.loads(pins_file.read_text(encoding="utf-8"))
    expected = manifest.get("sha256")
    if not isinstance(expected, dict) or not expected:
        raise RFS2SourcePinError("Source pin manifest has no sha256 mapping")
    actual: dict[str, str] = {}
    mismatches: list[str] = []
    missing: list[str] = []
    for relative, expected_sha in sorted(expected.items()):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        digest = _sha256_file(path)
        actual[relative] = digest
        if digest != expected_sha:
            mismatches.append(relative)
    if missing or mismatches:
        raise RFS2SourcePinError(
            "RFS2 production source pin validation failed; "
            f"missing={missing}, sha256_mismatch={mismatches}"
        )
    return {
        "ok": True,
        "snapshot": manifest.get("snapshot"),
        "source_count": len(expected),
        "sha256": actual,
    }


def _torch_dtype_to_rfs_name(dtype: Any) -> str | None:
    return {
        "torch.bool": "BOOL",
        "torch.uint8": "U8",
        "torch.int8": "I8",
        "torch.uint16": "U16",
        "torch.int16": "I16",
        "torch.float16": "F16",
        "torch.bfloat16": "BF16",
        "torch.uint32": "U32",
        "torch.int32": "I32",
        "torch.float32": "F32",
        "torch.uint64": "U64",
        "torch.int64": "I64",
        "torch.float64": "F64",
    }.get(str(dtype))


def _named_parameters(model: Any) -> dict[str, Any]:
    try:
        return dict(model.named_parameters(recurse=True, remove_duplicate=False))
    except TypeError:
        return dict(model.named_parameters(recurse=True))


def _validate_model_archive_schema(model: Any, reader: Any) -> dict[str, Any]:
    parameters = _named_parameters(model)
    graph_names = set(reader.tensors)
    model_names = set(parameters)
    missing = sorted(model_names - graph_names)
    extra = sorted(graph_names - model_names)
    if missing or extra:
        raise RFS2ModelArchiveSchemaError(
            f"model/graph parameter names differ; missing_graph={missing[:12]}, "
            f"unused_graph={extra[:12]}"
        )
    if not parameters:
        raise RFS2ModelArchiveSchemaError("model has no named parameters")
    total_bytes = 0
    for name, parameter in parameters.items():
        descriptor = reader.tensors[name]
        shape = tuple(int(x) for x in descriptor.get("shape", ()))
        if tuple(parameter.shape) != shape:
            raise RFS2ModelArchiveSchemaError(
                f"shape mismatch for {name}: model={tuple(parameter.shape)}, graph={shape}"
            )
        expected_dtype = _torch_dtype_to_rfs_name(parameter.dtype)
        if expected_dtype is None or descriptor.get("dtype") != expected_dtype:
            raise RFS2ModelArchiveSchemaError(
                f"dtype mismatch/unsupported dtype for {name}: "
                f"model={parameter.dtype}, graph={descriptor.get('dtype')}"
            )
        if not parameter.is_contiguous():
            raise RFS2ModelArchiveSchemaError(f"non-contiguous model parameter: {name}")
        expected_bytes = int(parameter.numel()) * int(parameter.element_size())
        if expected_bytes != int(descriptor.get("nbytes", -1)):
            raise RFS2ModelArchiveSchemaError(f"nbytes mismatch for {name}")
        total_bytes += expected_bytes
    return {
        "parameter_count": len(parameters),
        "parameter_bytes": total_bytes,
        "parameter_names": sorted(parameters),
    }


def _tensor_sha256(tensor: Any) -> str:
    import torch

    value = tensor.detach()
    if not value.is_contiguous():
        raise RFS2ModelArchiveSchemaError("cannot hash non-contiguous model parameter")
    raw = value.view(torch.uint8).reshape(-1)
    if raw.device.type != "cpu":
        raw = raw.to(device="cpu", copy=True)
    array = raw.numpy()
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _verify_target_parameters(model: Any, reader: Any, target_version: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, parameter in _named_parameters(model).items():
        expected = reader.tensors[name]["sha256"][target_version]
        actual = _tensor_sha256(parameter)
        if actual != expected:
            raise RFS2ProductionBridgeError(
                f"final Target parameter SHA-256 mismatch for {name}: {actual} != {expected}"
            )
        observed[name] = actual
    return observed


def _capture_model_guard(model: Any) -> dict[str, tuple[Any, ...]]:
    guard: dict[str, tuple[Any, ...]] = {}
    for collection_name, method_name in (
        ("parameter", "named_parameters"),
        ("buffer", "named_buffers"),
    ):
        method = getattr(model, method_name)
        try:
            items = method(recurse=True, remove_duplicate=False)
        except TypeError:
            items = method(recurse=True)
        for name, tensor in items:
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            guard[f"{collection_name}:{name}"] = (
                id(tensor),
                int(tensor.data_ptr()),
                int(getattr(tensor, "_version", -1)),
                int(getattr(storage, "_cdata", 0) or 0),
                str(tensor.device),
                tuple(tensor.shape),
                str(tensor.dtype),
            )
    return guard


def _assert_model_guard_unchanged(model: Any, before: dict[str, tuple[Any, ...]]) -> None:
    after = _capture_model_guard(model)
    if before != after:
        changed = sorted(
            key for key in set(before) | set(after)
            if before.get(key) != after.get(key)
        )
        raise RFS2BaseMutationError(
            "published Base module changed during private Target build: " + ", ".join(changed[:12])
        )


def build_rfs2_target_generation(
    runtime: ServingGenerationRuntime,
    archive_path: str | Path,
    *,
    base_version: str,
    target_version: str,
    executor_factory: Callable[[Any, str], Any],
    private_model_factory: Optional[Callable[[Any], Any]] = None,
    kv_cache_factory: Optional[Callable[[], Any]] = None,
    decode_workers: int = 4,
    reader_cache_bytes: int = 64 * 1024 * 1024,
    verify_all_archive_versions: bool = True,
    verifier: Optional[Callable[[ServingArtifact, ServingArtifact, dict[str, Any]], bool]] = None,
    dispose_model: Optional[Callable[[Any], None]] = None,
    dispose_staging: Optional[Callable[[Any], None]] = None,
    torch_module: Any = None,
) -> RFS2TargetBuildResult:
    """Decode a real .rfsrf Target into a private Module and publish it by Generation CAS.

    executor_factory(target_model, target_version) must return a new callable Executor.
    private_model_factory(base_model), when supplied, must return a same-class,
    same-device Module with Base weights but fully independent Tensor storage.
    The default factory is copy.deepcopy(base_model).
    """
    import torch as torch_default

    torch = torch_module or torch_default
    if not callable(executor_factory):
        raise TypeError("executor_factory must be callable")
    if not isinstance(base_version, str) or not base_version:
        raise ValueError("base_version is required")
    if not isinstance(target_version, str) or not target_version or target_version == base_version:
        raise ValueError("target_version must be distinct from base_version")
    if not 1 <= int(decode_workers) <= 8:
        raise ValueError("decode_workers must be between 1 and 8")

    source_pin_report = verify_pinned_rfs2_sources()
    archive = Path(archive_path).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    archive_sha_before = _sha256_file(archive)
    build_state: dict[str, Any] = {}

    def builder(base_artifact: ServingArtifact, requested_target: str) -> ServingArtifact:
        if base_artifact.version != base_version:
            raise RFS2ProductionBridgeError(
                f"active Base version mismatch: active={base_artifact.version}, expected={base_version}"
            )
        base_guard = _capture_model_guard(base_artifact.model)
        factory = private_model_factory or copy.deepcopy
        target_model = factory(base_artifact.model)
        if not isinstance(target_model, torch.nn.Module):
            raise TypeError("private_model_factory must return torch.nn.Module")
        isolation = assert_private_torch_module(
            base_artifact.model, target_model, torch_module=torch
        )
        target_model.train(bool(base_artifact.model.training))

        with RFSRecursiveFamilyReader(
            archive, verify_footer=True, cache_bytes=max(0, int(reader_cache_bytes))
        ) as reader:
            if base_version not in reader.versions or requested_target not in reader.versions:
                raise RFS2ProductionBridgeError(
                    f"archive versions missing: have={sorted(reader.versions)}, "
                    f"need={base_version}->{requested_target}"
                )
            schema_report = _validate_model_archive_schema(target_model, reader)
            apply_report = _w16_5_apply_recursive_version_to_model(
                torch, target_model, reader, base_version, requested_target,
                progress_every=0, decode_workers=int(decode_workers),
            )
            target_hashes = _verify_target_parameters(target_model, reader, requested_target)
            archive_report = (
                reader.verify_all() if verify_all_archive_versions else None
            )
            if archive_report is not None and archive_report.get("ok") is not True:
                raise RFS2ProductionBridgeError("RFS Recursive Family verify_all did not return ok=True")

        _assert_model_guard_unchanged(base_artifact.model, base_guard)
        archive_sha_after = _sha256_file(archive)
        if archive_sha_after != archive_sha_before:
            raise RFS2ProductionBridgeError("RFS archive changed while Target was being built")

        target_executor = executor_factory(target_model, requested_target)
        if not callable(target_executor):
            raise TypeError("executor_factory must return a callable Executor")
        target_cache_factory = kv_cache_factory or base_artifact.kv_cache_factory
        if not callable(target_cache_factory):
            raise TypeError("Target KV-cache factory must be callable")

        build_state.update({
            "base_guard": base_guard,
            "schema_report": schema_report,
            "apply_report": apply_report,
            "archive_report": archive_report,
            "target_hashes": target_hashes,
            "archive_sha256": archive_sha_after,
            "initial_isolation": isolation,
            "parameter_count": len(target_hashes),
        })
        return ServingArtifact(
            version=requested_target,
            model=target_model,
            executor=target_executor,
            kv_cache_factory=target_cache_factory,
            fingerprint="sha256:" + archive_sha_after,
            dispose_model=dispose_model,
            dispose_staging=dispose_staging,
        )

    def strict_archive_verifier(
        base_artifact: ServingArtifact,
        candidate: ServingArtifact,
        isolation_report: dict[str, Any],
    ) -> bool:
        if base_artifact.version != base_version or candidate.version != target_version:
            return False
        if isolation_report.get("ok") is not True:
            return False
        _assert_model_guard_unchanged(base_artifact.model, build_state["base_guard"])
        if _sha256_file(archive) != build_state["archive_sha256"]:
            return False
        observed = {
            name: _tensor_sha256(parameter)
            for name, parameter in _named_parameters(candidate.model).items()
        }
        if observed != build_state["target_hashes"]:
            return False
        if candidate.fingerprint != "sha256:" + build_state["archive_sha256"]:
            return False
        if verifier is not None:
            return verifier(base_artifact, candidate, isolation_report) is True
        return True

    generation_id = build_target_generation(
        runtime,
        target_version,
        builder,
        strict_archive_verifier,
        torch_module=torch,
    )
    return RFS2TargetBuildResult(
        generation_id=generation_id,
        base_version=base_version,
        target_version=target_version,
        archive_sha256=build_state["archive_sha256"],
        parameter_count=build_state["parameter_count"],
        apply_report=build_state["apply_report"],
        archive_report=build_state["archive_report"],
        target_parameter_sha256=build_state["target_hashes"],
        source_pin_report=source_pin_report,
    )
