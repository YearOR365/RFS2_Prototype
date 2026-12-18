"""W16.9: GPU-side chunk SHA-256 verification for resident target parameters.

The target source is used once to create an authenticated-by-graph chunk-hash
sidecar: every full source tensor SHA-256 must equal the target SHA-256 in the
verified RFS Recursive Family manifest. During a GPU XOR transition, a CUDA
extension computes standard SHA-256 for independent 4-KiB chunks of the
resulting resident target tensor. Only the small expected digest table moves to
GPU; only a scalar match status returns to CPU. This is chunk-hash verification,
not a claim that the canonical whole-tensor SHA-256 state is recomputed on GPU.

If a CUDA compiler toolchain is unavailable, `auto` falls back to W16.7's
strict full-target readback SHA-256 path. The fallback is explicit in the report.
No RFS archive or source checkpoint is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from . import recursive_family
from . import w16_7_gpu_delta_runtime as w167
from . import w16_8_gpu_resident_runtime as w168

SIDECAR_MAGIC = b"RFSIH001"
SIDECAR_FOOTER_BYTES = 32
DEFAULT_CHUNK_BYTES = 4 * 1024
_EXTENSION = None
_EXTENSION_ERROR: str | None = None
_ACTIVE_TENSOR_NAME: str | None = None
_SIDECAR: dict[str, Any] | None = None
_HASH_METRICS: dict[str, dict[str, Any]] = {}


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _graph_footer_hex(path: Path, *, reader: Any | None = None) -> str:
    if reader is None:
        with path.open("rb") as f:
            f.seek(-SIDECAR_FOOTER_BYTES, os.SEEK_END)
            raw = f.read(SIDECAR_FOOTER_BYTES)
    else:
        reader_path = Path(reader.path).resolve()
        if reader_path != path.resolve():
            raise ValueError("Shared W16.9 Reader points to a different RFS graph")
        file_obj = reader._file
        previous_position = file_obj.tell()
        try:
            file_obj.seek(-SIDECAR_FOOTER_BYTES, os.SEEK_END)
            raw = file_obj.read(SIDECAR_FOOTER_BYTES)
        finally:
            file_obj.seek(previous_position, os.SEEK_SET)
    if len(raw) != SIDECAR_FOOTER_BYTES:
        raise ValueError("RFS graph footer is truncated")
    return raw.hex()


def _sidecar_file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_sidecar(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < len(SIDECAR_MAGIC) + 4 + SIDECAR_FOOTER_BYTES or raw[:8] != SIDECAR_MAGIC:
        raise ValueError("Invalid W16.9 chunk-hash sidecar header")
    header_len = struct.unpack(">I", raw[8:12])[0]
    header_end = 12 + header_len
    if header_end + SIDECAR_FOOTER_BYTES > len(raw):
        raise ValueError("Truncated W16.9 sidecar manifest")
    manifest = json.loads(raw[12:header_end].decode("utf-8"))
    digest_blob = raw[header_end:-SIDECAR_FOOTER_BYTES]
    footer = raw[-SIDECAR_FOOTER_BYTES:]
    if hashlib.sha256(raw[:-SIDECAR_FOOTER_BYTES]).digest() != footer:
        raise ValueError("W16.9 sidecar footer SHA-256 mismatch")
    return manifest, digest_blob


def _write_sidecar(path: Path, manifest: dict[str, Any], digest_blob: bytes) -> None:
    header = _canonical_json(manifest)
    body = SIDECAR_MAGIC + struct.pack(">I", len(header)) + header + digest_blob
    footer = hashlib.sha256(body).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(body)
        f.write(footer)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


MAX_SHA256_CHUNK_BYTES = ((1 << 64) - 1) // 8


def _validate_chunk_bytes(chunk_bytes: int) -> int:
    """Validate a byte-aligned chunk size representable by SHA-256's length field."""
    if isinstance(chunk_bytes, bool):
        raise ValueError("chunk_bytes must be an integer byte count")
    try:
        value = int(chunk_bytes)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("chunk_bytes must be an integer byte count") from exc
    if value < 64 or value % 64:
        raise ValueError("chunk_bytes must be >=64 and a multiple of 64")
    if value > MAX_SHA256_CHUNK_BYTES:
        raise ValueError("chunk_bytes exceeds the SHA-256 64-bit message-length limit")
    return value


def _expected_chunk_count(tensor_bytes: int, chunk_bytes: int) -> int:
    """Compute ceil(tensor_bytes/chunk_bytes) without overflow-prone addition."""
    size = int(tensor_bytes)
    chunk = _validate_chunk_bytes(chunk_bytes)
    if size <= 0:
        raise ValueError("W16.9 chunk hashing does not accept empty tensors")
    return 1 + ((size - 1) // chunk)


def _chunk_sha256_list(raw: memoryview, chunk_bytes: int) -> list[bytes]:
    """Return standard SHA-256 digests for consecutive independent byte chunks."""
    chunk = _validate_chunk_bytes(chunk_bytes)
    if len(raw) <= 0:
        raise ValueError("W16.9 chunk hashing does not accept empty tensors")
    return [hashlib.sha256(raw[start:start + chunk]).digest()
            for start in range(0, len(raw), chunk)]


def _graph_expected_tensor_hashes(
    graph_path: Path, target_version: str, *, reader: Any | None = None,
) -> tuple[dict[str, str], dict[str, Any], str]:
    owns_reader = reader is None
    active_reader = reader or recursive_family.RFSRecursiveFamilyReader(
        graph_path, verify_footer=False, cache_bytes=0
    )
    try:
        if Path(active_reader.path).resolve() != graph_path.resolve():
            raise ValueError("W16.9 sidecar Reader path differs from the requested RFS graph")
        if reader is not None and not bool(getattr(active_reader, "_footer_verified", False)):
            raise ValueError("A shared W16.9 graph Reader must have verified the archive footer")
        if target_version not in active_reader.versions:
            raise ValueError(f"Target version {target_version!r} is not present in the RFS graph")
        expected: dict[str, str] = {}
        schemas: dict[str, Any] = {}
        for name, tensor in active_reader.tensors.items():
            try:
                expected[name] = str(tensor["sha256"][target_version])
            except Exception as exc:
                raise ValueError(f"Missing target SHA-256 for graph tensor {name}") from exc
            schemas[name] = {
                "shape": [int(x) for x in tensor["shape"]],
                "dtype": str(tensor["dtype"]).upper(),
            }
        return expected, schemas, _graph_footer_hex(graph_path, reader=active_reader)
    finally:
        if owns_reader:
            active_reader.close()


def _validate_cached_sidecar(
    path: Path, *, graph_footer: str, target_version: str, chunk_bytes: int,
    expected_hashes: dict[str, str],
) -> tuple[dict[str, Any], bytes] | None:
    if not path.is_file():
        return None
    try:
        manifest, digest_blob = _read_sidecar(path)
        chunk = _validate_chunk_bytes(chunk_bytes)
        if not isinstance(manifest, dict):
            return None
        if manifest.get("format") != "RFS-TARGET-CHUNK-SHA256" or manifest.get("version") != 1:
            return None
        if manifest.get("graph_footer_sha256") != graph_footer:
            return None
        if manifest.get("target_version") != target_version:
            return None
        if int(manifest.get("chunk_bytes", 0)) != chunk:
            return None
        tensors = manifest.get("tensors", {})
        if not isinstance(tensors, dict) or set(tensors) != set(expected_hashes):
            return None
        if int(manifest.get("tensor_count", -1)) != len(expected_hashes):
            return None
        if int(manifest.get("digest_blob_bytes", -1)) != len(digest_blob):
            return None

        # Require a packed, non-overlapping digest table with exact coverage.
        cursor = 0
        total_chunks = 0
        for name in sorted(expected_hashes):
            expected = expected_hashes[name]
            record = tensors[name]
            if not isinstance(record, dict) or record.get("tensor_sha256") != expected:
                return None
            tensor_bytes = int(record.get("tensor_bytes", -1))
            count = int(record.get("chunk_count", -1))
            offset = int(record.get("digest_offset", -1))
            if tensor_bytes <= 0:
                return None
            if count != _expected_chunk_count(tensor_bytes, chunk):
                return None
            if offset != cursor:
                return None
            cursor += count * 32
            total_chunks += count
            if cursor > len(digest_blob):
                return None
        if cursor != len(digest_blob):
            return None
        if int(manifest.get("total_chunk_count", -1)) != total_chunks:
            return None
        return manifest, digest_blob
    except Exception:
        return None


def _build_or_load_sidecar(
    graph_path: Path, target_source: Path, sidecar_path: Path, *,
    target_version: str, chunk_bytes: int, reader: Any | None = None,
) -> tuple[dict[str, Any], bytes, bool, float]:
    started = time.perf_counter()
    chunk_bytes = _validate_chunk_bytes(chunk_bytes)
    expected_hashes, schemas, graph_footer = _graph_expected_tensor_hashes(
        graph_path, target_version, reader=reader
    )
    cached = _validate_cached_sidecar(
        sidecar_path, graph_footer=graph_footer, target_version=target_version,
        chunk_bytes=chunk_bytes, expected_hashes=expected_hashes,
    )
    if cached is not None:
        if _graph_footer_hex(graph_path) != graph_footer:
            raise RuntimeError("RFS graph path changed while validating the cached W16.9 sidecar")
        manifest, digest_blob = cached
        return manifest, digest_blob, True, time.perf_counter() - started

    if not target_source.is_file():
        raise FileNotFoundError(f"Target Safetensors source not found: {target_source}")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors is required to prepare the W16.9 target chunk-hash index") from exc

    source_stat = target_source.stat()
    digest_blob = bytearray()
    records: dict[str, Any] = {}
    with safe_open(str(target_source), framework="pt", device="cpu") as sf:
        source_names = set(sf.keys())
        if source_names != set(expected_hashes):
            raise ValueError(
                "Target source tensor schema differs from RFS graph: "
                f"missing={sorted(set(expected_hashes) - source_names)[:8]}, "
                f"extra={sorted(source_names - set(expected_hashes))[:8]}"
            )
        for index, name in enumerate(sorted(expected_hashes), 1):
            tensor = sf.get_tensor(name).contiguous()
            if [int(x) for x in tensor.shape] != schemas[name]["shape"]:
                raise ValueError(f"Target tensor shape mismatch for {name}")
            raw_array = tensor.reshape(-1).view(torch.uint8).numpy().reshape(-1)
            raw = memoryview(raw_array).cast("B")
            if len(raw) <= 0:
                raise ValueError(f"W16.9 GPU chunk hashing does not accept empty tensor {name}")
            full_sha = hashlib.sha256(raw).hexdigest()
            expected_sha = expected_hashes[name]
            if full_sha != expected_sha:
                raise ValueError(
                    f"Target source SHA-256 does not match RFS graph for {name}: "
                    f"{full_sha} != {expected_sha}"
                )
            offset = len(digest_blob)
            chunk_count = 0
            chunk_digests = _chunk_sha256_list(raw, chunk_bytes)
            for chunk_digest in chunk_digests:
                digest_blob.extend(chunk_digest)
            chunk_count = len(chunk_digests)
            records[name] = {
                "tensor_sha256": full_sha,
                "tensor_bytes": len(raw),
                "shape": schemas[name]["shape"],
                "dtype": schemas[name]["dtype"],
                "digest_offset": offset,
                "chunk_count": chunk_count,
            }
            del tensor, raw_array, raw
            if index % 64 == 0 or index == len(expected_hashes):
                print(f"[W16.9] prepared target chunk hashes {index}/{len(expected_hashes)} tensors", flush=True)

    # Refuse to persist an index if its source file or the bound graph changed
    # while tensors were being read and hashed.
    source_stat_after = target_source.stat()
    source_identity_before = (
        source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns,
        getattr(source_stat, "st_ino", 0),
    )
    source_identity_after = (
        source_stat_after.st_size, source_stat_after.st_mtime_ns,
        source_stat_after.st_ctime_ns, getattr(source_stat_after, "st_ino", 0),
    )
    if source_identity_after != source_identity_before:
        raise RuntimeError("Target Safetensors source changed while building the W16.9 sidecar")
    if _graph_footer_hex(graph_path) != graph_footer:
        raise RuntimeError("RFS graph footer changed while building the W16.9 sidecar")

    manifest = {
        "format": "RFS-TARGET-CHUNK-SHA256",
        "version": 1,
        "graph_footer_sha256": graph_footer,
        "target_version": target_version,
        "chunk_bytes": chunk_bytes,
        "source_name": target_source.name,
        "source_bytes": int(source_stat.st_size),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "tensor_count": len(records),
        "total_chunk_count": sum(int(x["chunk_count"]) for x in records.values()),
        "digest_blob_bytes": len(digest_blob),
        "tensors": records,
    }
    _write_sidecar(sidecar_path, manifest, bytes(digest_blob))
    return manifest, bytes(digest_blob), False, time.perf_counter() - started


def _cuda_toolchain_status() -> dict[str, Any]:
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception as exc:
        return {"available": False, "reason": f"torch_cpp_extension_unavailable: {exc}"}
    nvcc = None
    if CUDA_HOME:
        candidate = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        if candidate.is_file():
            nvcc = str(candidate)
    host_compiler = shutil.which("cl.exe") or shutil.which("cl") if os.name == "nt" else (shutil.which("c++") or shutil.which("g++"))
    if not nvcc:
        return {"available": False, "reason": "CUDA Toolkit nvcc was not found", "cuda_home": str(CUDA_HOME) if CUDA_HOME else None}
    if not host_compiler:
        return {"available": False, "reason": "C++ host compiler was not found in PATH", "nvcc": nvcc}
    return {"available": True, "nvcc": nvcc, "host_compiler": host_compiler, "cuda_home": str(CUDA_HOME)}


def _load_cuda_sha256_backend(force: bool = False) -> Any | None:
    global _EXTENSION, _EXTENSION_ERROR
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        _EXTENSION_ERROR = "CUDA is not available"
        return None
    status = _cuda_toolchain_status()
    if not status.get("available"):
        _EXTENSION_ERROR = str(status.get("reason"))
        return None
    try:
        from torch.utils.cpp_extension import load
        source_dir = Path(__file__).with_name("cuda")
        build_dir = Path(tempfile.gettempdir()) / "rfs_w16_9_cuda_sha256_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(
            name="rfs_w16_9_sha256_chunks",
            sources=[str(source_dir / "sha256_chunks.cpp"), str(source_dir / "sha256_chunks.cu")],
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=["-O3", "--allow-unsupported-compiler", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"],
            with_cuda=True,
            build_directory=str(build_dir),
            verbose=False,
        )
        # Known-answer self-test on the GPU before this backend is allowed to
        # verify any model tensor. SHA-256("abc") is a fixed standard vector.
        sample = torch.tensor(list(b"abc"), dtype=torch.uint8, device="cuda")
        actual = _EXTENSION.sha256_chunks(sample, 64)
        expected = hashlib.sha256(b"abc").digest()
        got = bytes(actual[0].detach().cpu().tolist())
        if got != expected:
            raise RuntimeError("CUDA SHA-256 backend failed the SHA-256('abc') known-answer test")
        torch.cuda.synchronize()
        return _EXTENSION
    except Exception as exc:
        _EXTENSION_ERROR = f"{type(exc).__name__}: {exc}"
        _EXTENSION = None
        return None


def _verify_gpu_chunk_hashes(
    torch_mod: Any, resident_bytes: Any, tensor_name: str, *, chunk_bytes: int,
) -> dict[str, Any]:
    if _EXTENSION is None or _SIDECAR is None:
        raise RuntimeError("GPU SHA-256 backend or target chunk-hash sidecar is unavailable")
    record = _SIDECAR["manifest"]["tensors"].get(tensor_name)
    if record is None:
        raise KeyError(f"No target chunk-hash record for tensor {tensor_name}")
    chunk = _validate_chunk_bytes(chunk_bytes)
    tensor_bytes = int(record["tensor_bytes"])
    if tensor_bytes != int(resident_bytes.numel()):
        raise ValueError(f"GPU hash input size differs from target source for {tensor_name}")
    count = int(record["chunk_count"])
    expected_count = _expected_chunk_count(tensor_bytes, chunk)
    if count != expected_count:
        raise ValueError(
            f"Sidecar chunk count mismatch for {tensor_name}: {count} != {expected_count}"
        )
    if int(_SIDECAR["manifest"].get("chunk_bytes", -1)) != chunk:
        raise ValueError("GPU hash chunk size differs from the validated sidecar")
    start = int(record["digest_offset"])
    if start < 0:
        raise ValueError(f"Negative sidecar digest offset for {tensor_name}")
    end = start + count * 32
    if end > len(_SIDECAR["digest_blob"]):
        raise ValueError(f"Truncated sidecar digest table for {tensor_name}")
    raw_hashes = _SIDECAR["digest_blob"][start:end]
    if len(raw_hashes) != count * 32:
        raise ValueError(f"Incomplete sidecar digest table for {tensor_name}")
    expected_np = np.frombuffer(raw_hashes, dtype=np.uint8).copy().reshape(count, 32)
    expected_gpu = torch_mod.from_numpy(expected_np).to(device=resident_bytes.device, non_blocking=False)
    started = time.perf_counter()
    actual_gpu = _EXTENSION.sha256_chunks(resident_bytes, int(chunk_bytes))
    if tuple(actual_gpu.shape) != (count, 32):
        raise RuntimeError(
            f"GPU SHA-256 chunk count mismatch for {tensor_name}: "
            f"{tuple(actual_gpu.shape)} != {(count, 32)}"
        )
    # torch.equal performs the reduction on the device and returns only a scalar
    # status to Python. No target bytes or digest matrix are copied back to host.
    matched = bool(torch_mod.equal(actual_gpu, expected_gpu))
    torch_mod.cuda.synchronize(resident_bytes.device)
    elapsed = time.perf_counter() - started
    return {
        "matched": matched,
        "chunk_count": count,
        "hash_algorithm": "SHA-256",
        "hash_chunk_bytes": int(chunk_bytes),
        "expected_digest_h2d_bytes": int(expected_gpu.numel()),
        "digest_matrix_d2h_bytes": 0,
        "match_status_d2h_bytes_estimate": 4,
        "gpu_hash_seconds": elapsed,
    }


# _W16_10_D13_OUTER_ROLLBACK_V1
def _patch_hashing_apply() -> tuple[Any, Any]:
    old_apply = w168._apply_gpu_delta_provenance
    old_tiled = w168._apply_tiled_xor_ring
    # The wrapper is synchronous today. Keep the rollback context local to this
    # patch instance and keyed by tensor name; do not introduce another global.
    rollback_contexts: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}

    def apply_with_tensor_context(*args: Any, **kwargs: Any) -> dict[str, Any]:
        global _ACTIVE_TENSOR_NAME
        name = str(args[3] if len(args) > 3 else kwargs["tensor_name"])
        parameter = args[1] if len(args) > 1 else kwargs["parameter"]
        reader = args[2] if len(args) > 2 else kwargs["reader"]
        base_version = str(args[4] if len(args) > 4 else kwargs["base_version"])

        token_before = w167._TRUSTED_RESIDENT.get(name)
        base_token = dict(token_before) if isinstance(token_before, dict) else None
        try:
            expected_base = str(reader.tensors[name]["sha256"][base_version])
        except Exception:
            expected_base = str(base_token.get("sha256")) if base_token else None

        rollback_contexts.pop(name, None)
        _ACTIVE_TENSOR_NAME = name
        try:
            result = old_apply(*args, **kwargs)
            metrics = _HASH_METRICS.get(name)
            if not metrics or not metrics.get("matched"):
                raise RuntimeError(f"GPU chunk SHA-256 verification did not complete for {name}")
            result["target_chunk_sha256_verified_after_gpu_xor"] = True
            result["target_chunk_sha256_count"] = int(metrics["chunk_count"])
            result["target_chunk_sha256_algorithm"] = "SHA-256"
            result["target_sha256_directly_recomputed_after_gpu_xor"] = False
            result["gpu_chunk_hash_seconds"] = float(metrics["gpu_hash_seconds"])
            result["gpu_chunk_hash_expected_h2d_bytes"] = int(metrics["expected_digest_h2d_bytes"])
            result["gpu_chunk_hash_status_d2h_bytes_estimate"] = int(metrics["match_status_d2h_bytes_estimate"])
            return result
        except Exception as primary_exc:
            context = rollback_contexts.pop(name, None)
            if context is None:
                # The lower layer did not complete its XOR+hash boundary. Its
                # existing failure path owns rollback/token invalidation.
                raise

            rollback_args, rollback_kwargs = context
            try:
                # XOR is an involution. Reuse the exact arguments and known-good
                # W16.8 tiled path captured only after Target chunk SHA matched.
                old_tiled(*rollback_args, **rollback_kwargs)

                torch_mod = rollback_args[0]
                resident_bytes = rollback_args[1]
                host_stages = rollback_kwargs.get("host_stages")
                if not host_stages:
                    raise RuntimeError("D13 rollback context has no host staging buffer")
                restored_base = w167._hash_resident_in_tiles(
                    torch_mod,
                    resident_bytes,
                    tile_bytes=int(rollback_kwargs["tile_bytes"]),
                    host_stage=host_stages[0],
                    stream=rollback_kwargs.get("stream"),
                    use_cuda=bool(rollback_kwargs.get("use_cuda", False)),
                )
                if not expected_base or restored_base != expected_base:
                    raise RuntimeError(
                        f"Base rollback SHA-256 mismatch for {name}: "
                        f"{restored_base} != {expected_base}"
                    )
                if base_token is None or base_token.get("sha256") != expected_base:
                    raise RuntimeError(f"Original trusted Base token is unavailable for {name}")

                # In-place XOR+rollback advances PyTorch's version counter.
                # Refresh it only after byte-exact Base SHA verification.
                restored_token = dict(base_token)
                restored_token.update({
                    "sha256": expected_base,
                    "data_ptr": int(parameter.data_ptr()),
                    "version": int(parameter._version),
                    "device": str(parameter.device),
                })
                w167._TRUSTED_RESIDENT[name] = restored_token
            except Exception as rollback_exc:
                # Never leave Target trusted when rollback did not verify.
                w167._TRUSTED_RESIDENT.pop(name, None)
                raise RuntimeError(
                    f"D13 post-apply failure for {name}: "
                    f"{type(primary_exc).__name__}: {primary_exc}; "
                    f"rollback failed: {type(rollback_exc).__name__}: {rollback_exc}"
                ) from rollback_exc
            raise
        finally:
            rollback_contexts.pop(name, None)
            _HASH_METRICS.pop(name, None)
            _ACTIVE_TENSOR_NAME = None

    def tiled_with_hash(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = old_tiled(*args, **kwargs)
        if not bool(kwargs.get("use_cuda", False)):
            return result
        name = _ACTIVE_TENSOR_NAME
        if not name:
            # This should never happen in the W16.8 runner; fail closed.
            raise RuntimeError("GPU chunk hash was called without an active tensor context")
        resident_bytes = args[1]
        try:
            metrics = _verify_gpu_chunk_hashes(
                args[0], resident_bytes, name,
                chunk_bytes=int(_SIDECAR["manifest"]["chunk_bytes"]),
            )
            if not metrics["matched"]:
                raise ValueError(f"GPU target chunk SHA-256 mismatch for {name}")
            _HASH_METRICS[name] = metrics
            result["gpu_chunk_hash_verified"] = True
            result["gpu_chunk_hash_count"] = int(metrics["chunk_count"])
            result["gpu_chunk_hash_seconds"] = float(metrics["gpu_hash_seconds"])
            result["gpu_chunk_hash_expected_h2d_bytes"] = int(metrics["expected_digest_h2d_bytes"])
            result["gpu_chunk_hash_status_d2h_bytes_estimate"] = int(metrics["match_status_d2h_bytes_estimate"])
            # This context is retained until apply_with_tensor_context returns.
            # If any post-apply bookkeeping fails, the outer wrapper can restore
            # Base and re-establish trust only after a full Base SHA readback.
            rollback_contexts[name] = (tuple(args), dict(kwargs))
            return result
        except Exception:
            # Hash failure occurs before the lower layer publishes its Target
            # trust token. Restore the touched tensor here, as before.
            try:
                old_tiled(*args, **kwargs)
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"GPU target verification failed for {name}; XOR rollback also failed: {rollback_exc}"
                )
            raise

    w168._apply_gpu_delta_provenance = apply_with_tensor_context
    w168._apply_tiled_xor_ring = tiled_with_hash
    return old_apply, old_tiled

def run(args: argparse.Namespace) -> dict[str, Any]:
    global _SIDECAR, _HASH_METRICS
    _HASH_METRICS = {}
    graph_path = Path(args.graph).resolve()
    target_source = Path(args.target_source).resolve()
    report_path = Path(args.report).resolve()
    sidecar_path = report_path.with_name("rfs_w16_9_target_chunk_hashes.rfsih")
    hash_chunk_kib = int(args.hash_chunk_kib)
    if hash_chunk_kib < 1:
        raise ValueError("--hash-chunk-kib must be >=1")
    chunk_bytes = _validate_chunk_bytes(hash_chunk_kib * 1024)

    toolchain = _cuda_toolchain_status()
    backend = _load_cuda_sha256_backend() if args.integrity_backend in {"auto", "gpu_sha256"} else None
    backend_available = backend is not None
    if args.integrity_backend == "gpu_sha256" and not backend_available:
        raise RuntimeError(
            "GPU SHA-256 backend could not be built. Install CUDA Toolkit nvcc and the MSVC C++ Build Tools, "
            f"then retry. Details: {_EXTENSION_ERROR or toolchain.get('reason')}"
        )

    fallback_reason = None
    if backend_available:
        manifest, digest_blob, cache_hit, sidecar_seconds = _build_or_load_sidecar(
            graph_path, target_source, sidecar_path,
            target_version=str(args.target_version), chunk_bytes=chunk_bytes,
        )
        _SIDECAR = {"manifest": manifest, "digest_blob": digest_blob}
        old_integrity_mode = args.integrity_mode
        args.integrity_mode = "provenance"
        old_apply, old_tiled = _patch_hashing_apply()
        try:
            report = w168.run(args)
        finally:
            w168._apply_gpu_delta_provenance = old_apply
            w168._apply_tiled_xor_ring = old_tiled
            args.integrity_mode = old_integrity_mode
        report["stage"] = "W16.9_GPU_CHUNK_SHA256_VERIFIED_RESIDENT_DELTA"
        report["integrity_mode"] = "gpu_chunk_sha256"
        target = next((v for v in report.get("versions", []) if v.get("version") == str(args.target_version)), {})
        apply = target.get("resident_delta_apply", {})
        tensor_reports = apply.get("tensor_reports", [])
        gpu_names = [r.get("tensor") for r in tensor_reports if r.get("target_chunk_sha256_verified_after_gpu_xor")]
        gpu_chunks = sum(int(r.get("target_chunk_sha256_count", 0)) for r in tensor_reports)
        expected_gpu_bytes = sum(int(r.get("gpu_chunk_hash_expected_h2d_bytes", 0)) for r in tensor_reports)
        status_bytes = sum(int(r.get("gpu_chunk_hash_status_d2h_bytes_estimate", 0)) for r in tensor_reports)
        cpu_direct = sum(bool(r.get("target_sha256_verified_before_commit")) for r in tensor_reports)
        all_param_integrity = len(gpu_names) + cpu_direct == int(apply.get("parameter_tensor_count", 0))
        report["gpu_integrity_verification"] = {
            "backend": "custom_cuda_sha256_chunks",
            "backend_known_answer_test": "SHA-256('abc') passed",
            "sidecar_path": str(sidecar_path),
            "sidecar_cache_hit": cache_hit,
            "sidecar_bytes": sidecar_path.stat().st_size,
            "sidecar_prepare_seconds": sidecar_seconds,
            "sidecar_graph_footer_sha256_bound": manifest["graph_footer_sha256"],
            "sidecar_source_full_tensor_sha256_matched_graph": True,
            "sidecar_tensor_count": int(manifest["tensor_count"]),
            "hash_chunk_bytes": chunk_bytes,
            "gpu_chunk_sha256_verified_parameter_tensors": len(gpu_names),
            "gpu_chunk_sha256_verified_chunks": gpu_chunks,
            "cpu_fallback_full_sha256_verified_parameter_tensors": cpu_direct,
            "all_model_parameter_integrity_verified": bool(all_param_integrity),
            "expected_digest_bytes_transferred_h2d": expected_gpu_bytes,
            "digest_matrix_bytes_transferred_d2h": 0,
            "scalar_status_bytes_transferred_d2h_estimate": status_bytes,
            "target_data_d2h_bytes": 0,
            "canonical_whole_tensor_sha256_recomputed_on_gpu": False,
            "verification_semantics": (
                "Every GPU-resident target parameter is divided into fixed chunks; a CUDA kernel computes standard SHA-256 for each output chunk, "
                "and all digests are compared on GPU against chunk digests generated from target Safetensors. The source full-tensor SHA-256 "
                "was first matched to the authenticated RFS graph target SHA-256. CPU fallback parameters use direct full-tensor SHA-256. "
                "This verifies target bytes by chunk SHA-256; it does not claim a canonical whole-tensor SHA-256 state was recomputed on GPU."
            ),
        }
        apply["gpu_chunk_sha256_verified_tensor_count"] = len(gpu_names)
        apply["gpu_chunk_sha256_verified_chunk_count"] = gpu_chunks
        apply["gpu_chunk_sha256_verified"] = len(gpu_names) == int(apply.get("gpu_xor_tensor_count", 0))
        apply["target_integrity_verified_parameter_count"] = len(gpu_names) + cpu_direct
        apply["target_integrity_verified_all_parameters"] = bool(all_param_integrity)
        apply["target_data_d2h_bytes"] = 0
        report["ok"] = bool(report.get("ok")) and bool(all_param_integrity) and apply["gpu_chunk_sha256_verified"]
    else:
        if args.integrity_backend == "strict_readback":
            fallback_reason = "strict_readback explicitly selected"
        else:
            fallback_reason = _EXTENSION_ERROR or str(toolchain.get("reason", "GPU SHA-256 backend not selected"))
        args.integrity_mode = "strict_readback"
        report = w168.run(args)
        report["stage"] = "W16.9_STRICT_READBACK_FALLBACK"
        report["integrity_mode"] = "strict_readback_fallback"
        report["gpu_integrity_verification"] = {
            "backend": "w16_7_strict_readback_sha256",
            "gpu_sha256_backend_available": False,
            "fallback_reason": fallback_reason,
            "target_data_d2h_bytes": report.get("version_switch_metrics", {}).get("device_to_host_bytes"),
            "verification_semantics": "Full target tensor SHA-256 is directly recomputed on CPU from bounded GPU-to-host readback, using the established W16.7 control path.",
        }
        report["ok"] = bool(report.get("ok"))

    report["w16_9_backend_selection"] = {
        "requested": args.integrity_backend,
        "selected": report["gpu_integrity_verification"].get("backend"),
        "cuda_toolchain": toolchain,
        "extension_error": _EXTENSION_ERROR,
    }
    report["stage"] = report.get("stage", "W16.9_GPU_CHUNK_SHA256_VERIFIED_RESIDENT_DELTA")
    w167.w165._write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
    return report


def compact_summary(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    versions = report.get("versions", [])
    target = next((v for v in versions if v.get("version") == "step143000"), {})
    apply = target.get("resident_delta_apply", {})
    comparison = target.get("comparison", {})
    prefill = comparison.get("prefill_logits", {})
    decode = comparison.get("kv_decode_logits", {})
    integrity = report.get("gpu_integrity_verification", {})
    scheduler = report.get("adaptive_decode_scheduler", {})
    return {
        "ok": bool(report.get("ok", False)),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "integrity_backend": integrity.get("backend"),
        "integrity_mode": report.get("integrity_mode"),
        "gpu_sha256_tensors_verified": integrity.get("gpu_chunk_sha256_verified_parameter_tensors"),
        "gpu_sha256_chunks_verified": integrity.get("gpu_chunk_sha256_verified_chunks"),
        "cpu_fallback_sha256_tensors_verified": integrity.get("cpu_fallback_full_sha256_verified_parameter_tensors"),
        "all_model_parameters_integrity_verified": integrity.get("all_model_parameter_integrity_verified"),
        "target_load_seconds": apply.get("load_seconds"),
        "gpu_xor_tensor_count": apply.get("gpu_xor_tensor_count"),
        "gpu_xor_kernel_count": apply.get("gpu_xor_kernel_count"),
        "target_delta_raw_bytes_decoded": apply.get("target_delta_raw_bytes_decoded"),
        "target_encoded_payload_bytes_read": apply.get("target_encoded_payload_bytes_read"),
        "target_data_d2h_bytes": integrity.get("target_data_d2h_bytes"),
        "hash_status_d2h_bytes_estimate": integrity.get("scalar_status_bytes_transferred_d2h_estimate"),
        "expected_hashes_h2d_bytes": integrity.get("expected_digest_bytes_transferred_h2d"),
        "decode_worker_mode": scheduler.get("mode"),
        "decode_workers_histogram": apply.get("decode_worker_histogram"),
        "prefill_max_absolute_error": prefill.get("max_absolute_error"),
        "decode_max_absolute_error": decode.get("max_absolute_error"),
        "generated_token_ids_match": comparison.get("generated_token_ids_match"),
        "generated_token_ids": comparison.get("rfs2_generated_token_ids"),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "fallback_reason": integrity.get("fallback_reason"),
        "full_report": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = w168.build_parser()
    parser.description = "W16.9: GPU chunk SHA-256 verification for resident RFS target tensors"
    parser.add_argument(
        "--integrity-backend", choices=("auto", "gpu_sha256", "strict_readback"), default="auto",
        help="auto tries CUDA SHA-256 and falls back to strict CPU readback; gpu_sha256 requires CUDA Toolkit+MSVC; strict_readback uses W16.7 control",
    )
    parser.add_argument("--hash-chunk-kib", type=int, default=4, help="Independent SHA-256 chunk size in KiB (>=1)")
    parser.add_argument("--target-version", default="step143000", help="Target version label in the RFS graph")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = Path(args.report).resolve()
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.9 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    summary = compact_summary(report, report_path)
    summary_path = report_path.with_name(report_path.stem + "_summary_for_chat.json")
    w167.w165._atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Compact report: {report_path}", flush=True)
    print(f"Chat summary: {summary_path}", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
