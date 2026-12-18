"""W16.10-E2: private RFS2 generation build using pinned W16.6-W16.9 backends.

W16.5 remains the independent CPU correctness oracle. W16.6 is the pinned-host
pipeline; W16.7 is adaptive GPU XOR with direct target SHA readback; W16.8 is
GPU-resident provenance mode without target D2H readback; W16.9 is optional
GPU chunk-SHA verification and fails closed or falls back explicitly.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import torch as torch_default

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rfs2.recursive_family import RFSRecursiveFamilyReader
from rfs2 import w16_6_pinned_transfer_runtime as w166
from rfs2 import w16_7_gpu_delta_runtime as w167
from rfs2 import w16_8_gpu_resident_runtime as w168
from rfs2 import w16_9_gpu_integrity_runtime as w169
from rfs2.w16_5_adaptive_delta_runtime import (
    _apply_recursive_version_to_model as _w16_5_apply_recursive_version_to_model,
)

from w16_10_e1_rfs2_production_bridge import (
    RFS2ProductionBridgeError,
    _assert_model_guard_unchanged,
    _capture_model_guard,
    _sha256_file,
    _tensor_sha256,
    _validate_model_archive_schema,
    _verify_target_parameters,
    verify_pinned_rfs2_sources,
)
from w16_10_torch_executor_integration import (
    assert_private_torch_module,
    build_target_generation,
)
from w16_10_serving_generation_isolation import (
    ServingArtifact,
    ServingGenerationRuntime,
)


class RFS2E2Error(RFS2ProductionBridgeError):
    """Base class for W16.10-E2 accelerated bridge errors."""


class RFS2E2SourcePinError(RFS2E2Error):
    pass


class RFS2E2ReferenceMismatch(RFS2E2Error):
    pass


class RFS2E2BackendUnavailable(RFS2E2Error):
    pass


_PATCH_LOCK = threading.RLock()
_ALLOWED_BACKENDS = {
    "w16_6_pinned",
    "w16_7_gpu_strict",
    "w16_8_gpu_provenance",
    "w16_9_gpu_sha256",
    "w16_9_auto",
}


@dataclass(frozen=True)
class RFS2E2BuildResult:
    generation_id: int
    base_version: str
    target_version: str
    backend_requested: str
    backend_selected: str
    archive_sha256: str
    parameter_count: int
    apply_report: dict[str, Any]
    oracle_parameter_sha256: dict[str, str]
    oracle_compare_report: dict[str, Any]
    source_pin_report: dict[str, Any]
    backend_fallback_reason: Optional[str] = None
    w16_9_sidecar_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "base_version": self.base_version,
            "target_version": self.target_version,
            "backend_requested": self.backend_requested,
            "backend_selected": self.backend_selected,
            "archive_sha256": self.archive_sha256,
            "parameter_count": self.parameter_count,
            "apply_report": self.apply_report,
            "oracle_parameter_sha256": self.oracle_parameter_sha256,
            "oracle_compare_report": self.oracle_compare_report,
            "source_pin_report": self.source_pin_report,
            "backend_fallback_reason": self.backend_fallback_reason,
            "w16_9_sidecar_path": self.w16_9_sidecar_path,
        }


def verify_pinned_e2_sources(
    repo_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    e1_report = verify_pinned_rfs2_sources(root)
    pins_file = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else Path(__file__).resolve().with_name("w16_10_e2_source_pins.json")
    )
    if not pins_file.is_file():
        raise RFS2E2SourcePinError(f"E2 source pin manifest not found: {pins_file}")
    manifest = json.loads(pins_file.read_text(encoding="utf-8"))
    expected = manifest.get("sha256")
    if not isinstance(expected, dict) or len(expected) != 4:
        raise RFS2E2SourcePinError("E2 source pin manifest must contain exactly four W16.6-W16.9 pins")

    # E3 hardens the W16.9 implementation without rewriting the historical E2
    # manifest or branch. Accept that one replacement only when it exactly
    # matches the independently pinned E3 source bundle. All other E2 files
    # must continue to match their original E2 SHA-256 values.
    overlay_relative = "rfs2/w16_9_gpu_integrity_runtime.py"
    e3_pins_file = pins_file.with_name("w16_10_e3_source_pins.json")
    e3_hashes: dict[str, str] = {}
    if e3_pins_file.is_file():
        try:
            e3_manifest = json.loads(e3_pins_file.read_text(encoding="utf-8"))
            candidate = e3_manifest.get("sha256")
            if isinstance(candidate, dict):
                e3_hashes = candidate
        except Exception as exc:
            raise RFS2E2SourcePinError(
                f"Could not read E3 source pins for W16.9 compatibility overlay: {exc}"
            ) from exc
    overlay_expected = e3_hashes.get(overlay_relative)
    overlay_accepted: dict[str, dict[str, str]] = {}

    actual: dict[str, str] = {}
    missing: list[str] = []
    mismatches: list[str] = []
    for relative, wanted in sorted(expected.items()):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        digest = _sha256_file(path)
        actual[relative] = digest
        if digest == wanted:
            continue
        if relative == overlay_relative and isinstance(overlay_expected, str) and digest == overlay_expected:
            # Confirm E3 did not silently repin the other E2 runtime backends.
            shared_pin_mismatches = [
                name for name, e2_digest in expected.items()
                if name != overlay_relative and e3_hashes.get(name) != e2_digest
            ]
            if shared_pin_mismatches:
                mismatches.extend(shared_pin_mismatches)
                continue
            overlay_accepted[relative] = {
                "e2_baseline_sha256": str(wanted),
                "e3_hardened_sha256": digest,
            }
            continue
        mismatches.append(relative)

    if missing or mismatches:
        raise RFS2E2SourcePinError(
            f"W16.6-W16.9 source pins failed; missing={missing}, sha256_mismatch={sorted(set(mismatches))}"
        )
    return {
        "ok": True,
        "e1": e1_report,
        "snapshot": manifest.get("snapshot"),
        "source_count": len(expected),
        "sha256": actual,
        "e2_historical_sha256": expected,
        "e3_compatible_overlays": overlay_accepted,
    }


def _seed_resident_base_tokens(model: Any, reader: Any, base_version: str) -> dict[str, str]:
    parameters = dict(model.named_parameters())
    if set(parameters) != set(reader.tensors):
        missing = sorted(set(parameters) - set(reader.tensors))
        extra = sorted(set(reader.tensors) - set(parameters))
        raise RFS2E2Error(f"Base/token schema mismatch; missing={missing[:8]}, extra={extra[:8]}")
    seeded: dict[str, str] = {}
    for name, parameter in parameters.items():
        expected = str(reader.tensors[name]["sha256"][base_version])
        actual = _tensor_sha256(parameter)
        if actual != expected:
            raise RFS2E2Error(
                f"Cannot issue W16.7 trust token for {name}: resident Base SHA-256 mismatch "
                f"{actual} != {expected}"
            )
        w167._TRUSTED_RESIDENT[name] = {
            "sha256": expected,
            "data_ptr": int(parameter.data_ptr()),
            "version": int(parameter._version),
            "device": str(parameter.device),
        }
        seeded[name] = expected
    return seeded


def _apply_w16_7(
    torch_mod: Any, model: Any, reader: Any, base_version: str, target_version: str,
    *, decode_workers: int,
) -> dict[str, Any]:
    return w167._adaptive_apply_version_to_model(
        torch_mod, model, reader, base_version, target_version,
        progress_every=0, decode_workers=decode_workers,
    )


def _apply_w16_8(
    torch_mod: Any, model: Any, reader: Any, base_version: str, target_version: str,
    *, decode_workers: int,
) -> dict[str, Any]:
    previous = w167._apply_gpu_delta_to_parameter
    try:
        w167._apply_gpu_delta_to_parameter = w168._apply_gpu_delta_provenance
        return w167._adaptive_apply_version_to_model(
            torch_mod, model, reader, base_version, target_version,
            progress_every=0, decode_workers=decode_workers,
        )
    finally:
        w167._apply_gpu_delta_to_parameter = previous


def _apply_w16_9(
    torch_mod: Any, model: Any, reader: Any, archive: Path, base_version: str,
    target_version: str, *, decode_workers: int, target_safetensors_path: str | Path,
    sidecar_path: str | Path | None, allow_fallback: bool,
) -> tuple[dict[str, Any], str, str | None, str | None]:
    target_source = Path(target_safetensors_path).resolve()
    cuda_dir = Path(w169.__file__).with_name("cuda")
    cpp_source = cuda_dir / "sha256_chunks.cpp"
    cu_source = cuda_dir / "sha256_chunks.cu"
    unavailable: str | None = None
    if not target_source.is_file():
        unavailable = f"Target Safetensors source does not exist: {target_source}"
    elif not cpp_source.is_file() or not cu_source.is_file():
        unavailable = "W16.9 CUDA extension source files are not present (rfs2/cuda/sha256_chunks.cpp/.cu)"
    else:
        extension = w169._load_cuda_sha256_backend()
        if extension is None:
            unavailable = str(w169._EXTENSION_ERROR or "W16.9 CUDA SHA-256 extension could not be loaded")
    if unavailable is not None:
        if not allow_fallback:
            raise RFS2E2BackendUnavailable(unavailable)
        report = _apply_w16_7(
            torch_mod, model, reader, base_version, target_version,
            decode_workers=decode_workers,
        )
        return report, "w16_7_gpu_strict", unavailable, None

    sidecar = (
        Path(sidecar_path).resolve()
        if sidecar_path is not None
        else archive.with_name(f"{archive.stem}.{target_version}.w16_9.rfsih")
    )
    chunk_bytes = int(w169.DEFAULT_CHUNK_BYTES)
    manifest, digest_blob, cache_hit, sidecar_seconds = w169._build_or_load_sidecar(
        archive, target_source, sidecar,
        target_version=target_version, chunk_bytes=chunk_bytes, reader=reader,
    )
    old_w168_apply = w168._apply_gpu_delta_provenance
    old_w168_tiled = w168._apply_tiled_xor_ring
    old_w167_apply = w167._apply_gpu_delta_to_parameter
    old_sidecar = w169._SIDECAR
    old_hash_metrics = w169._HASH_METRICS
    old_active_name = w169._ACTIVE_TENSOR_NAME
    with _PATCH_LOCK:
        w169._SIDECAR = {"manifest": manifest, "digest_blob": digest_blob}
        w169._HASH_METRICS = {}
        try:
            w169._patch_hashing_apply()
            w167._apply_gpu_delta_to_parameter = w168._apply_gpu_delta_provenance
            report = _apply_w16_7(
                torch_mod, model, reader, base_version, target_version,
                decode_workers=decode_workers,
            )
        finally:
            w167._apply_gpu_delta_to_parameter = old_w167_apply
            w168._apply_gpu_delta_provenance = old_w168_apply
            w168._apply_tiled_xor_ring = old_w168_tiled
            w169._SIDECAR = old_sidecar
            w169._HASH_METRICS = old_hash_metrics
            w169._ACTIVE_TENSOR_NAME = old_active_name

    tensor_reports = report.get("tensor_reports", [])
    chunk_verified = [
        item for item in tensor_reports
        if item.get("target_chunk_sha256_verified_after_gpu_xor") is True
    ]
    cpu_verified = [
        item for item in tensor_reports
        if item.get("target_sha256_verified_before_commit") is True
    ]
    all_integrity = len(chunk_verified) + len(cpu_verified) == len(dict(model.named_parameters()))
    if not all_integrity:
        raise RFS2E2Error("W16.9 did not verify every Target parameter by GPU chunk SHA-256 or CPU full SHA-256")
    report["w16_9_verification"] = {
        "backend": "custom_cuda_sha256_chunks",
        "sidecar_path": str(sidecar),
        "sidecar_cache_hit": bool(cache_hit),
        "sidecar_prepare_seconds": float(sidecar_seconds),
        "sidecar_tensor_count": int(manifest["tensor_count"]),
        "sidecar_graph_reader_reused": True,
        "sidecar_graph_footer_verified": bool(getattr(reader, "_footer_verified", False)),
        "chunk_bytes": chunk_bytes,
        "gpu_chunk_verified_parameter_count": len(chunk_verified),
        "cpu_full_sha_verified_parameter_count": len(cpu_verified),
        "all_parameters_integrity_verified": all_integrity,
        "canonical_whole_tensor_sha256_recomputed_on_gpu": False,
        "target_tensor_data_d2h_bytes": 0,
    }
    return report, "w16_9_gpu_sha256", None, str(sidecar)


def _apply_backend(
    backend: str, torch_mod: Any, model: Any, reader: Any, archive: Path,
    base_version: str, target_version: str, *, decode_workers: int,
    target_safetensors_path: str | Path | None,
    w16_9_sidecar_path: str | Path | None,
) -> tuple[dict[str, Any], str, str | None, str | None]:
    if backend == "w16_6_pinned":
        return (
            w166._apply_recursive_version_to_model(
                torch_mod, model, reader, base_version, target_version,
                progress_every=0, decode_workers=decode_workers,
            ),
            "w16_6_pinned",
            None,
            None,
        )
    if backend == "w16_7_gpu_strict":
        return _apply_w16_7(
            torch_mod, model, reader, base_version, target_version,
            decode_workers=decode_workers,
        ), "w16_7_gpu_strict", None, None
    if backend == "w16_8_gpu_provenance":
        return _apply_w16_8(
            torch_mod, model, reader, base_version, target_version,
            decode_workers=decode_workers,
        ), "w16_8_gpu_provenance", None, None
    if backend == "w16_9_gpu_sha256":
        if target_safetensors_path is None:
            raise RFS2E2BackendUnavailable("w16_9_gpu_sha256 requires target_safetensors_path")
        return _apply_w16_9(
            torch_mod, model, reader, archive, base_version, target_version,
            decode_workers=decode_workers, target_safetensors_path=target_safetensors_path,
            sidecar_path=w16_9_sidecar_path, allow_fallback=False,
        )
    if backend == "w16_9_auto":
        if target_safetensors_path is None:
            # No target source means there can be no authenticated chunk-hash sidecar.
            report = _apply_w16_7(
                torch_mod, model, reader, base_version, target_version,
                decode_workers=decode_workers,
            )
            return report, "w16_7_gpu_strict", "target_safetensors_path was not supplied", None
        return _apply_w16_9(
            torch_mod, model, reader, archive, base_version, target_version,
            decode_workers=decode_workers, target_safetensors_path=target_safetensors_path,
            sidecar_path=w16_9_sidecar_path, allow_fallback=True,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _compare_candidate_to_oracle(
    torch_mod: Any, candidate: Any, oracle: Any, *, chunk_bytes: int,
) -> dict[str, Any]:
    candidate_parameters = dict(candidate.named_parameters())
    oracle_parameters = dict(oracle.named_parameters())
    if set(candidate_parameters) != set(oracle_parameters):
        raise RFS2E2ReferenceMismatch("Candidate/Oracle parameter names differ")
    compared_bytes = 0
    reference_h2d_bytes = 0
    parameter_count = 0
    for name, candidate_parameter in candidate_parameters.items():
        oracle_parameter = oracle_parameters[name]
        if tuple(candidate_parameter.shape) != tuple(oracle_parameter.shape):
            raise RFS2E2ReferenceMismatch(f"Candidate/Oracle shape mismatch for {name}")
        if candidate_parameter.dtype != oracle_parameter.dtype:
            raise RFS2E2ReferenceMismatch(f"Candidate/Oracle dtype mismatch for {name}")
        candidate_bytes = candidate_parameter.detach().contiguous().view(torch_mod.uint8).reshape(-1)
        oracle_bytes = oracle_parameter.detach().contiguous().view(torch_mod.uint8).reshape(-1)
        if candidate_bytes.numel() != oracle_bytes.numel():
            raise RFS2E2ReferenceMismatch(f"Candidate/Oracle byte count mismatch for {name}")
        for offset in range(0, int(candidate_bytes.numel()), int(chunk_bytes)):
            end = min(int(candidate_bytes.numel()), offset + int(chunk_bytes))
            expected_chunk = oracle_bytes[offset:end]
            if expected_chunk.device != candidate_bytes.device:
                reference_h2d_bytes += int(expected_chunk.numel())
                expected_chunk = expected_chunk.to(device=candidate_bytes.device, non_blocking=False)
            if not bool(torch_mod.equal(candidate_bytes[offset:end], expected_chunk)):
                raise RFS2E2ReferenceMismatch(
                    f"W16.6-W16.9 Target differs byte-for-byte from W16.5 oracle for {name} "
                    f"at byte range [{offset}, {end})"
                )
            compared_bytes += end - offset
        parameter_count += 1
    return {
        "ok": True,
        "comparison": "byte_exact_candidate_vs_w16_5_oracle",
        "parameter_count": parameter_count,
        "compared_bytes": compared_bytes,
        "reference_bytes_uploaded_to_candidate_device": reference_h2d_bytes,
        "candidate_target_bytes_read_back_to_host": 0,
        "chunk_bytes": int(chunk_bytes),
    }


def build_rfs2_e2_target_generation(
    runtime: ServingGenerationRuntime,
    archive_path: str | Path,
    *,
    base_version: str,
    target_version: str,
    executor_factory: Callable[[Any, str], Any],
    backend: str = "w16_7_gpu_strict",
    private_model_factory: Optional[Callable[[Any], Any]] = None,
    reference_model_factory: Optional[Callable[[Any], Any]] = None,
    kv_cache_factory: Optional[Callable[[], Any]] = None,
    decode_workers: int = 4,
    reader_cache_bytes: int = 64 * 1024 * 1024,
    verify_all_archive_versions: bool = True,
    target_safetensors_path: str | Path | None = None,
    w16_9_sidecar_path: str | Path | None = None,
    compare_chunk_bytes: int = 8 * 1024 * 1024,
    verifier: Optional[Callable[[ServingArtifact, ServingArtifact, dict[str, Any]], bool]] = None,
    dispose_model: Optional[Callable[[Any], None]] = None,
    dispose_staging: Optional[Callable[[Any], None]] = None,
    torch_module: Any = None,
) -> RFS2E2BuildResult:
    """Apply a pinned accelerated backend to a private model and compare with W16.5.

    The W16.5 oracle is built on CPU. Oracle bytes are copied to the candidate
    device in bounded chunks for equality checks; candidate Target bytes are
    never copied back to the host by this comparison.
    """
    torch_mod = torch_module or torch_default
    if backend not in _ALLOWED_BACKENDS:
        raise ValueError(f"backend must be one of {sorted(_ALLOWED_BACKENDS)}")
    if not callable(executor_factory):
        raise TypeError("executor_factory must be callable")
    if not isinstance(base_version, str) or not base_version:
        raise ValueError("base_version is required")
    if not isinstance(target_version, str) or not target_version or target_version == base_version:
        raise ValueError("target_version must differ from base_version")
    if not 1 <= int(decode_workers) <= 8:
        raise ValueError("decode_workers must be between 1 and 8")
    if int(compare_chunk_bytes) <= 0:
        raise ValueError("compare_chunk_bytes must be positive")

    source_pin_report = verify_pinned_e2_sources()
    archive = Path(archive_path).resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    archive_sha_before = _sha256_file(archive)
    build_state: dict[str, Any] = {}

    def builder(base_artifact: ServingArtifact, requested_target: str) -> ServingArtifact:
        if base_artifact.version != base_version:
            raise RFS2E2Error(
                f"active Base mismatch: active={base_artifact.version}, expected={base_version}"
            )
        base_guard = _capture_model_guard(base_artifact.model)
        candidate_factory = private_model_factory or copy.deepcopy
        target_model = candidate_factory(base_artifact.model)
        if not isinstance(target_model, torch_mod.nn.Module):
            raise TypeError("private_model_factory must return torch.nn.Module")
        isolation = assert_private_torch_module(base_artifact.model, target_model, torch_module=torch_mod)
        target_model.train(bool(base_artifact.model.training))

        oracle_factory = reference_model_factory or copy.deepcopy
        oracle_model = oracle_factory(base_artifact.model)
        if not isinstance(oracle_model, torch_mod.nn.Module):
            raise TypeError("reference_model_factory must return torch.nn.Module")
        oracle_model = oracle_model.to(device="cpu")
        oracle_model.train(bool(base_artifact.model.training))

        with RFSRecursiveFamilyReader(
            archive, verify_footer=True, cache_bytes=max(0, int(reader_cache_bytes))
        ) as oracle_reader:
            _validate_model_archive_schema(oracle_model, oracle_reader)
            _w16_5_apply_recursive_version_to_model(
                torch_mod, oracle_model, oracle_reader, base_version, requested_target,
                progress_every=0, decode_workers=decode_workers,
            )
            oracle_hashes = _verify_target_parameters(oracle_model, oracle_reader, requested_target)
            if verify_all_archive_versions:
                oracle_archive_report = oracle_reader.verify_all()
                if oracle_archive_report.get("ok") is not True:
                    raise RFS2E2Error("W16.5 oracle Reader.verify_all did not return ok=True")
            else:
                oracle_archive_report = None

        if _sha256_file(archive) != archive_sha_before:
            raise RFS2E2Error("RFS archive changed while W16.5 oracle was built")

        with RFSRecursiveFamilyReader(
            archive, verify_footer=True, cache_bytes=max(0, int(reader_cache_bytes))
        ) as reader:
            if base_version not in reader.versions or requested_target not in reader.versions:
                raise RFS2E2Error(
                    f"archive versions missing: have={sorted(reader.versions)}, need={base_version}->{requested_target}"
                )
            schema_report = _validate_model_archive_schema(target_model, reader)
            backend_fallback_reason = None
            sidecar_used = None
            with _PATCH_LOCK:
                previous_tokens = dict(w167._TRUSTED_RESIDENT)
                try:
                    _seed_resident_base_tokens(target_model, reader, base_version)
                    apply_report, backend_selected, backend_fallback_reason, sidecar_used = _apply_backend(
                        backend, torch_mod, target_model, reader, archive, base_version, requested_target,
                        decode_workers=decode_workers,
                        target_safetensors_path=target_safetensors_path,
                        w16_9_sidecar_path=w16_9_sidecar_path,
                    )
                finally:
                    w167._TRUSTED_RESIDENT.clear()
                    w167._TRUSTED_RESIDENT.update(previous_tokens)
            if verify_all_archive_versions and oracle_archive_report is None:
                archive_report = reader.verify_all()
                if archive_report.get("ok") is not True:
                    raise RFS2E2Error("Accelerated Reader.verify_all did not return ok=True")
            else:
                archive_report = None

        oracle_compare_report = _compare_candidate_to_oracle(
            torch_mod, target_model, oracle_model, chunk_bytes=int(compare_chunk_bytes)
        )
        if oracle_compare_report.get("ok") is not True:
            raise RFS2E2ReferenceMismatch("Target did not match the W16.5 correctness oracle")
        if backend_selected == "w16_8_gpu_provenance":
            gpu_reports = [
                item for item in apply_report.get("tensor_reports", [])
                if str(item.get("parameter_device", "")).startswith("cuda")
            ]
            bad_items = [item for item in gpu_reports if int(item.get("device_to_host_bytes", -1)) != 0]
            if bad_items:
                diagnostic_keys = (
                    "tensor", "device_to_host_bytes", "host_to_device_bytes",
                    "transfer_mode", "update_mode", "cuda_xor_kernel_count",
                    "gpu_xor_kernel_count", "gpu_xor_applied",
                    "target_integrity_chain_verified",
                    "target_sha256_verified_before_commit",
                    "resident_base_sha256_verified",
                )
                details = [
                    {key: item.get(key) for key in diagnostic_keys if key in item}
                    for item in bad_items[:8]
                ]
                raise RFS2E2Error(
                    "W16.8 provenance path reported non-zero device_to_host_bytes; "
                    "per-tensor diagnostics=" + json.dumps(details, sort_keys=True)
                )

        _assert_model_guard_unchanged(base_artifact.model, base_guard)
        archive_sha_after = _sha256_file(archive)
        if archive_sha_after != archive_sha_before:
            raise RFS2E2Error("RFS archive changed while accelerated Target was being built")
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
            "oracle_hashes": oracle_hashes,
            "oracle_compare_report": oracle_compare_report,
            "archive_sha256": archive_sha_after,
            "backend_selected": backend_selected,
            "backend_fallback_reason": backend_fallback_reason,
            "sidecar_used": sidecar_used,
            "parameter_count": len(oracle_hashes),
            "isolation": isolation,
            "oracle_model": oracle_model,
        })
        return ServingArtifact(
            version=requested_target,
            model=target_model,
            executor=target_executor,
            kv_cache_factory=target_cache_factory,
            fingerprint=f"sha256:{archive_sha_after}:{backend_selected}",
            dispose_model=dispose_model,
            dispose_staging=dispose_staging,
        )

    def strict_verifier(
        base_artifact: ServingArtifact,
        candidate: ServingArtifact,
        isolation_report: dict[str, Any],
    ) -> bool:
        if base_artifact.version != base_version or candidate.version != target_version:
            return False
        if isolation_report.get("ok") is not True:
            return False
        if build_state["backend_selected"] not in {
            "w16_6_pinned", "w16_7_gpu_strict", "w16_8_gpu_provenance", "w16_9_gpu_sha256"
        }:
            return False
        _assert_model_guard_unchanged(base_artifact.model, build_state["base_guard"])
        if _sha256_file(archive) != build_state["archive_sha256"]:
            return False
        current = _compare_candidate_to_oracle(
            torch_mod, candidate.model, build_state["oracle_model"],
            chunk_bytes=int(compare_chunk_bytes),
        )
        if current.get("ok") is not True:
            return False
        if verifier is not None:
            return verifier(base_artifact, candidate, isolation_report) is True
        return True

    # The oracle is retained until CAS verification completes, then released.
    generation_id = build_target_generation(
        runtime, target_version, builder, strict_verifier, torch_module=torch_mod
    )
    return RFS2E2BuildResult(
        generation_id=generation_id,
        base_version=base_version,
        target_version=target_version,
        backend_requested=backend,
        backend_selected=build_state["backend_selected"],
        archive_sha256=build_state["archive_sha256"],
        parameter_count=build_state["parameter_count"],
        apply_report=build_state["apply_report"],
        oracle_parameter_sha256=build_state["oracle_hashes"],
        oracle_compare_report=build_state["oracle_compare_report"],
        source_pin_report=source_pin_report,
        backend_fallback_reason=build_state["backend_fallback_reason"],
        w16_9_sidecar_path=build_state["sidecar_used"],
    )
