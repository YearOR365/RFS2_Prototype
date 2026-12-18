"""W16.7: tiled GPU XOR application with adaptive CPU leaf-decoder scheduling.

This is an experimental overlay on the validated W16.5/W16.6 runner.
- Base tensors are SHA-256 hashed from Safetensors while they are loaded into the
  single resident model. The resulting trust token is bound to the parameter's
  data_ptr and PyTorch version counter.
- Pure-XOR target tensors are decoded on CPU, then XORed into the resident CUDA
  parameter in bounded tiles. The resulting bytes are streamed back through a
  small pinned buffer for incremental SHA-256 verification.
- A mismatch or runtime exception triggers XOR rollback of the applied prefix.
- CPU parameters and graph tensors requiring FULL/non-base REF replacement use
  W16.6's conservative host-staged path.
- Decode worker count defaults to auto and adapts per tensor to available CPUs,
  available RAM, task size and sampled system CPU load.

No archive-format changes. Source checkpoints and .rfsrf are read-only.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from . import w16_5_adaptive_delta_runtime as w165
from . import w16_6_pinned_transfer_runtime as w166

_TRUSTED_RESIDENT: dict[str, dict[str, Any]] = {}
_SCHEDULER: "AdaptiveDecodeScheduler | None" = None
_RUNTIME_CONFIG: dict[str, Any] = {}


def _available_ram_bytes() -> int:
    """Best-effort cross-platform available physical RAM query."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except Exception:
            pass
    try:
        import psutil  # optional; never required for RFS
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (ValueError, OSError):
            pass
    return 2 * 1024**3


class SystemCpuSampler:
    """Sample total system CPU busy ratio without requiring psutil."""
    def __init__(self) -> None:
        self._previous = self._read_counters()
        self._previous_time = time.monotonic()

    @staticmethod
    def _filetime_value(value: Any) -> int:
        return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)

    def _read_counters(self) -> tuple[int, int] | None:
        if os.name == "nt":
            try:
                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]
                idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
                ok = ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
                )
                if not ok:
                    return None
                idle_value = self._filetime_value(idle)
                total_value = self._filetime_value(kernel) + self._filetime_value(user)
                return total_value, idle_value
            except Exception:
                return None
        if platform.system() == "Linux":
            try:
                with open("/proc/stat", "r", encoding="ascii") as handle:
                    fields = handle.readline().split()[1:]
                values = [int(x) for x in fields]
                idle = values[3] + (values[4] if len(values) > 4 else 0)
                return sum(values), idle
            except Exception:
                return None
        return None

    def sample(self, *, minimum_interval: float = 0.35) -> float | None:
        now = time.monotonic()
        if now - self._previous_time < minimum_interval:
            return None
        current = self._read_counters()
        previous = self._previous
        self._previous = current
        self._previous_time = now
        if current is None or previous is None:
            return None
        total_delta = current[0] - previous[0]
        idle_delta = current[1] - previous[1]
        if total_delta <= 0:
            return None
        return max(0.0, min(1.0, 1.0 - (idle_delta / total_delta)))


class AdaptiveDecodeScheduler:
    """Choose decode workers per tensor and adjust the budget from live load."""
    def __init__(
        self,
        requested: str | int = "auto",
        *,
        logical_cpus: int | None = None,
        available_ram: int | None = None,
        cpu_sampler: SystemCpuSampler | None = None,
    ) -> None:
        self.logical_cpus = int(logical_cpus or os.cpu_count() or 4)
        self.available_ram_start = int(available_ram if available_ram is not None else _available_ram_bytes())
        self.cpu_sampler = cpu_sampler or SystemCpuSampler()
        self.requested = str(requested).strip().lower()
        self.mode = "auto" if self.requested == "auto" else "manual"
        if self.mode == "auto":
            cpu_cap = max(1, self.logical_cpus - (2 if self.logical_cpus >= 6 else 1))
            ram_headroom = max(0, self.available_ram_start - 1024 * 1024 * 1024)
            ram_cap = max(1, int(ram_headroom // (96 * 1024 * 1024)))
            self.max_workers = max(1, min(8, cpu_cap, ram_cap))
            self.current_workers = min(4, self.max_workers)
        else:
            try:
                value = int(self.requested)
            except ValueError as exc:
                raise ValueError("--decode-workers must be 'auto' or an integer from 1 to 8") from exc
            if not 1 <= value <= 8:
                raise ValueError("--decode-workers must be 'auto' or an integer from 1 to 8")
            self.max_workers = value
            self.current_workers = value
        self.workers_used: Counter[int] = Counter()
        self.cpu_load_samples: list[float] = []
        self.decisions: list[dict[str, Any]] = []
        self.available_ram_min = self.available_ram_start

    def choose(self, task_count: int, tensor_bytes: int) -> int:
        available_now = _available_ram_bytes()
        self.available_ram_min = min(self.available_ram_min, available_now)
        if self.mode == "auto":
            load = self.cpu_sampler.sample()
            if load is not None:
                self.cpu_load_samples.append(round(load, 4))
                if load >= 0.88:
                    self.current_workers = max(1, self.current_workers - 1)
                elif load >= 0.76:
                    self.current_workers = max(1, self.current_workers - 1)
                elif load <= 0.52 and task_count >= max(4, self.current_workers * 3):
                    self.current_workers = min(self.max_workers, self.current_workers + 1)
            # Recompute the RAM ceiling while the run is active. Each worker may
            # hold a bounded pair of compressed/decoded leaf buffers.
            headroom = max(0, available_now - 1024 * 1024 * 1024)
            ram_cap_now = max(1, int(headroom // (96 * 1024 * 1024)))
            current_cap = min(self.max_workers, ram_cap_now)
            desired = min(self.current_workers, current_cap)
        else:
            desired = self.max_workers
        task_cap = max(1, int(task_count) if task_count else 1)
        size_cap = max(1, int(math.ceil(max(1, int(tensor_bytes)) / (8 * 1024 * 1024))))
        workers = max(1, min(desired, task_cap, size_cap))
        self.workers_used[workers] += 1
        if len(self.decisions) < 400:
            self.decisions.append({
                "task_count": int(task_count), "tensor_bytes": int(tensor_bytes),
                "workers": workers, "system_cpu_busy": self.cpu_load_samples[-1] if self.cpu_load_samples else None,
                "available_ram_bytes": available_now,
            })
        return workers

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "requested": self.requested,
            "logical_cpu_count": self.logical_cpus,
            "available_ram_start_bytes": self.available_ram_start,
            "available_ram_min_bytes": self.available_ram_min,
            "max_workers_allowed": self.max_workers,
            "workers_used_histogram": {str(k): int(v) for k, v in sorted(self.workers_used.items())},
            "workers_used_min": min(self.workers_used) if self.workers_used else 0,
            "workers_used_max": max(self.workers_used) if self.workers_used else 0,
            "cpu_load_sample_count": len(self.cpu_load_samples),
            "cpu_load_samples": self.cpu_load_samples[:32],
            "tensor_decision_count": len(self.decisions),
            "decisions_sample": self.decisions[:16],
            "policy": "auto scales 1..max per tensor using leaf count, tensor bytes, available RAM and system CPU busy samples",
        }


def _tracked_load_safetensors_into_mixed_model(
    torch_mod: Any, model: Any, source_path: Path, *, progress_every: int = 48
) -> dict[str, Any]:
    """Load a reference checkpoint and fingerprint exact source bytes as trust tokens."""
    parameters = dict(model.named_parameters())
    loaded = 0
    payload_bytes = 0
    cuda_payload_bytes = 0
    started = time.perf_counter()
    hashes: dict[str, str] = {}
    with safe_open(str(source_path), framework="pt", device="cpu") as sf:
        source_names = set(sf.keys())
        missing = sorted(set(parameters) - source_names)
        if missing:
            raise KeyError("Source checkpoint is missing parameters: " + ", ".join(missing[:20]))
        for name, parameter in parameters.items():
            source = sf.get_tensor(name).contiguous()
            if tuple(source.shape) != tuple(parameter.shape):
                raise ValueError(f"Source/model shape mismatch for {name}")
            if source.dtype != torch_mod.float16:
                raise ValueError(f"Expected FP16 source tensor for {name}; got {source.dtype}")
            raw = source.view(torch_mod.uint8).numpy().reshape(-1)
            digest = hashlib.sha256(memoryview(raw).cast("B")).hexdigest()
            raw_bytes = int(source.numel()) * int(source.element_size())
            payload_bytes += raw_bytes
            if parameter.device.type == "cuda":
                cuda_payload_bytes += raw_bytes
            with torch_mod.no_grad():
                parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype, non_blocking=False))
            hashes[name] = digest
            _TRUSTED_RESIDENT[name] = {
                "sha256": digest,
                "data_ptr": int(parameter.data_ptr()),
                "version": int(parameter._version),
                "device": str(parameter.device),
            }
            loaded += 1
            del source, raw
            if progress_every and loaded % progress_every == 0:
                print(f"    source-loaded+hashed {loaded}/{len(parameters)} tensors", flush=True)
    return {
        "loaded_parameter_tensors": loaded,
        "parameter_tensor_count": len(parameters),
        "source_payload_bytes": payload_bytes,
        "bytes_copied_to_cuda_parameters": cuda_payload_bytes,
        "model_instance_count": 1,
        "load_seconds": time.perf_counter() - started,
        "parameter_devices": sorted({str(parameter.device) for parameter in parameters.values()}),
        "source_tensor_sha256_count": len(hashes),
        "source_tensor_sha256_verified_for_resident_transition": True,
    }


def _trusted_base_matches(parameter: Any, tensor_name: str, expected_base_hash: str) -> tuple[bool, str]:
    token = _TRUSTED_RESIDENT.get(tensor_name)
    if token is None:
        return False, "no_trusted_source_hash"
    if token.get("sha256") != expected_base_hash:
        return False, "source_hash_does_not_match_graph_base"
    try:
        if int(parameter.data_ptr()) != int(token.get("data_ptr", -1)):
            return False, "parameter_storage_changed"
        if int(parameter._version) != int(token.get("version", -1)):
            return False, "parameter_version_counter_changed"
    except Exception:
        return False, "parameter_trust_token_unavailable"
    return True, "source_sha256_and_parameter_version_token"


def _tile_bytes_from_free_vram(torch_mod: Any, device: Any, requested_mib: int, reserve_mib: int) -> int:
    requested = max(1, int(requested_mib)) * 1024 * 1024
    free_bytes, _total_bytes = torch_mod.cuda.mem_get_info(device)
    safe = max(128, int(reserve_mib)) * 1024 * 1024
    usable = max(1 * 1024 * 1024, int(free_bytes) - safe)
    # Keep tile scratch below one eighth of current free headroom; also cap it
    # to the operator's requested bound.
    dynamic_cap = max(1 * 1024 * 1024, usable // 8)
    return int(min(requested, dynamic_cap))


def _copy_chunk_to_stage(stage: Any, raw: np.ndarray, nbytes: int) -> np.ndarray:
    view = stage[:nbytes]
    destination = view.numpy().reshape(-1)
    destination[:] = raw[:nbytes]
    return destination


def _xor_tiles_and_hash(
    torch_mod: Any,
    resident_bytes: Any,
    delta_host: np.ndarray,
    *,
    tile_bytes: int,
    device_tile: Any,
    host_stage: Any,
    stream: Any | None = None,
    use_cuda: bool,
) -> tuple[str, float, float, int, int]:
    """Apply bytewise XOR in tiles and incrementally hash resulting target bytes.

    Returns digest, wall time, CUDA XOR event time, H2D bytes, D2H bytes.
    The resident parameter is modified in place; caller must rollback on mismatch.
    """
    digest = hashlib.sha256()
    started = time.perf_counter()
    xor_event_seconds = 0.0
    h2d_bytes = 0
    d2h_bytes = 0
    byte_count = int(delta_host.size)
    queued_end = 0
    try:
        for offset in range(0, byte_count, int(tile_bytes)):
            n = min(int(tile_bytes), byte_count - offset)
            source = delta_host[offset:offset + n]
            host_np = _copy_chunk_to_stage(host_stage, source, n)
            target_slice = resident_bytes[offset:offset + n]
            if use_cuda:
                xor_start = torch_mod.cuda.Event(enable_timing=True)
                xor_end = torch_mod.cuda.Event(enable_timing=True)
                done = torch_mod.cuda.Event()
                with torch_mod.cuda.stream(stream):
                    device_tile[:n].copy_(host_stage[:n], non_blocking=True)
                    xor_start.record(stream)
                    torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
                    # Once the XOR op is successfully enqueued, an exception later
                    # in this tile must include this tile in rollback.
                    queued_end = offset + n
                    xor_end.record(stream)
                    host_stage[:n].copy_(target_slice, non_blocking=True)
                    done.record(stream)
                done.synchronize()
                xor_event_seconds += float(xor_start.elapsed_time(xor_end)) / 1000.0
            else:
                device_tile[:n].copy_(host_stage[:n])
                torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
                queued_end = offset + n
                host_stage[:n].copy_(target_slice)
            digest.update(memoryview(host_np).cast("B")[:n])
            h2d_bytes += n if use_cuda else 0
            d2h_bytes += n if use_cuda else 0
    except Exception:
        # Restore only bytes whose XOR operation was enqueued. This matters if a
        # failure occurs mid-tensor: applying the entire delta would corrupt the
        # not-yet-touched suffix.
        if queued_end:
            if use_cuda:
                torch_mod.cuda.synchronize(resident_bytes.device)
            _xor_tiles_without_hash(
                torch_mod, resident_bytes, delta_host, tile_bytes=tile_bytes,
                device_tile=device_tile, host_stage=host_stage, stream=stream,
                use_cuda=use_cuda, byte_limit=queued_end,
            )
            restored = _hash_resident_in_tiles(
                torch_mod, resident_bytes, tile_bytes=tile_bytes, host_stage=host_stage,
                stream=stream, use_cuda=use_cuda,
            )
            # Caller checks the expected Base hash; this defensive check only
            # ensures all rollback bytes were processed.
            if not restored:
                raise RuntimeError("Delta rollback hash could not be calculated")
        raise
    return digest.hexdigest(), time.perf_counter() - started, xor_event_seconds, h2d_bytes, d2h_bytes


def _xor_tiles_without_hash(
    torch_mod: Any,
    resident_bytes: Any,
    delta_host: np.ndarray,
    *, tile_bytes: int, device_tile: Any, host_stage: Any, stream: Any | None, use_cuda: bool,
    byte_limit: int | None = None,
) -> None:
    byte_count = min(int(delta_host.size), int(byte_limit)) if byte_limit is not None else int(delta_host.size)
    for offset in range(0, byte_count, int(tile_bytes)):
        n = min(int(tile_bytes), byte_count - offset)
        _copy_chunk_to_stage(host_stage, delta_host[offset:offset + n], n)
        target_slice = resident_bytes[offset:offset + n]
        if use_cuda:
            with torch_mod.cuda.stream(stream):
                device_tile[:n].copy_(host_stage[:n], non_blocking=True)
                torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)
            stream.synchronize()
        else:
            device_tile[:n].copy_(host_stage[:n])
            torch_mod.bitwise_xor(target_slice, device_tile[:n], out=target_slice)


def _hash_resident_in_tiles(
    torch_mod: Any, resident_bytes: Any, *, tile_bytes: int, host_stage: Any,
    stream: Any | None, use_cuda: bool,
) -> str:
    digest = hashlib.sha256()
    byte_count = int(resident_bytes.numel())
    for offset in range(0, byte_count, int(tile_bytes)):
        n = min(int(tile_bytes), byte_count - offset)
        source = resident_bytes[offset:offset + n]
        if use_cuda:
            with torch_mod.cuda.stream(stream):
                host_stage[:n].copy_(source, non_blocking=True)
            stream.synchronize()
        else:
            host_stage[:n].copy_(source)
        digest.update(memoryview(host_stage[:n].numpy().reshape(-1)).cast("B")[:n])
    return digest.hexdigest()


def _decode_delta_to_host(
    reader: Any, tensor_name: str, groups: dict[str, Any], itemsize: int,
    shape: tuple[int, ...], executor: ThreadPoolExecutor, workers: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    byte_count = int(math.prod(shape) if shape else 1) * int(itemsize)
    delta_host = np.zeros(byte_count, dtype=np.uint8)
    delta_view = delta_host.reshape(shape + (itemsize,))

    def consume(group: Any, raw: bytes) -> None:
        uses = [use for use in group.uses if use.kind == "xor"]
        if not uses:
            return
        raw_shape = uses[0].region_shape + (itemsize,) if uses[0].region_shape else (itemsize,)
        raw_array = np.frombuffer(raw, dtype=np.uint8).reshape(raw_shape)
        for use in uses:
            expected = (math.prod(use.region_shape) if use.region_shape else 1) * itemsize
            if len(raw) != expected:
                raise ValueError(f"Leaf length mismatch for {tensor_name}/{group.node_id}")
            destination = delta_view[use.dst_slices + (slice(None),)] if use.region_shape else delta_view
            destination[...] = raw_array

    metrics = w165._decode_group_kind(
        reader, groups, "xor", executor=executor,
        max_pending=max(1, int(workers)), consume=consume,
    )
    return delta_host, metrics


def _apply_gpu_delta_to_parameter(
    torch_mod: Any, parameter: Any, reader: Any, tensor_name: str,
    base_version: str, target_version: str, *, groups: dict[str, Any], counts: dict[str, Any],
    executor: ThreadPoolExecutor, workers: int, device_tile: Any, host_stage: Any,
    tile_bytes: int, transfer_stream: Any,
) -> dict[str, Any]:
    tensor = reader.tensors[tensor_name]
    shape = tuple(int(x) for x in tensor["shape"])
    itemsize = int(parameter.element_size())
    expected_base = str(tensor["sha256"][base_version])
    expected_target = str(tensor["sha256"][target_version])
    trusted, trust_reason = _trusted_base_matches(parameter, tensor_name, expected_base)
    if not trusted:
        raise RuntimeError(f"GPU XOR trust token is not valid for {tensor_name}: {trust_reason}")
    if counts.get("full_leaf_apply_count", 0) or counts.get("ref_payload_read_count", 0):
        raise RuntimeError("GPU XOR path only accepts pure XOR plus no-op REF leaves")

    started = time.perf_counter()
    stats_before = dict(reader.stats)
    byte_count = int(parameter.numel() * itemsize)
    delta_host, decode_metrics = _decode_delta_to_host(
        reader, tensor_name, groups, itemsize, shape, executor, workers
    )
    resident_bytes = parameter.detach().view(torch_mod.uint8).reshape(-1)
    transfer_stream.wait_stream(torch_mod.cuda.current_stream(parameter.device))
    try:
        target_digest, pipeline_wall, xor_seconds, h2d_bytes, d2h_bytes = _xor_tiles_and_hash(
            torch_mod, resident_bytes, delta_host, tile_bytes=tile_bytes,
            device_tile=device_tile, host_stage=host_stage, stream=transfer_stream, use_cuda=True,
        )
        if target_digest != expected_target:
            # XOR is its own inverse. Restore the exact resident Base before
            # raising, so the model never remains at an unverified version.
            _xor_tiles_without_hash(
                torch_mod, resident_bytes, delta_host, tile_bytes=tile_bytes,
                device_tile=device_tile, host_stage=host_stage, stream=transfer_stream,
                use_cuda=True,
            )
            restored = _hash_resident_in_tiles(
                torch_mod, resident_bytes, tile_bytes=tile_bytes,
                host_stage=host_stage, stream=transfer_stream, use_cuda=True,
            )
            if restored != expected_base:
                raise RuntimeError(
                    f"Target SHA mismatch and Base rollback verification failed for {tensor_name}: {restored}"
                )
            raise ValueError(f"Target SHA-256 mismatch after tiled GPU XOR for {tensor_name}")
    except Exception:
        # _xor_tiles_and_hash restores the touched prefix on asynchronous/runtime
        # failures. Hash-mismatch handling above restores the full delta. Verify
        # Base once more here; never continue with an unknown resident tensor.
        try:
            torch_mod.cuda.synchronize(parameter.device)
            restored = _hash_resident_in_tiles(
                torch_mod, resident_bytes, tile_bytes=tile_bytes,
                host_stage=host_stage, stream=transfer_stream, use_cuda=True,
            )
            if restored != expected_base:
                raise RuntimeError(
                    f"Resident Base rollback hash mismatch for {tensor_name}: {restored} != {expected_base}"
                )
        except Exception as rollback_exc:
            raise RuntimeError(f"GPU XOR failed and rollback could not be verified for {tensor_name}: {rollback_exc}")
        raise

    _TRUSTED_RESIDENT[tensor_name] = {
        "sha256": expected_target, "data_ptr": int(parameter.data_ptr()),
        "version": int(parameter._version), "device": str(parameter.device),
    }
    stats_after = dict(reader.stats)
    return {
        "tensor": tensor_name, "shape": list(shape), "dtype": str(tensor["dtype"]).upper(),
        "resident_base_sha256_verified": True,
        "resident_base_bytes_hashed": 0,
        "resident_base_verification_mode": trust_reason,
        "target_bytes_verified": byte_count,
        "target_sha256_verified_after_gpu_xor": True,
        "target_sha256_verified_before_next_model_operation": True,
        "identical_tensor_noop": False, "committed": True,
        **counts,
        "parameter_device": str(parameter.device),
        "elapsed_seconds": time.perf_counter() - started,
        "delta_payload_read_seconds": float(decode_metrics["payload_read_seconds"]),
        "delta_decode_wall_seconds": float(decode_metrics["decode_wall_seconds"]),
        "delta_encoded_payload_bytes_read": int(decode_metrics["encoded_payload_bytes_read"]),
        "delta_unique_leaf_decodes": int(decode_metrics["unique_leaf_count"]),
        "decode_cache_hits": int(decode_metrics["cache_hits"]),
        "decode_workers_configured": int(workers),
        "decode_max_pending_tasks": int(decode_metrics["max_pending_decode_tasks"]),
        "gpu_xor_seconds": xor_seconds,
        "gpu_xor_pipeline_wall_seconds": pipeline_wall,
        "gpu_xor_tile_bytes": int(tile_bytes),
        "gpu_xor_kernel_count": int(math.ceil(byte_count / tile_bytes)),
        "gpu_xor_bytes": byte_count,
        "cpu_xor_bytes": 0,
        "base_hash_d2h_bytes": 0,
        "host_to_device_bytes": int(h2d_bytes),
        "device_to_host_bytes": int(d2h_bytes),
        "cuda_commit_copy_count": 0,
        "commit_seconds": 0.0,
        "target_hash_seconds": max(0.0, pipeline_wall - xor_seconds),
        "host_stage_peak_bytes": int(delta_host.nbytes + host_stage.numel()),
        "host_stage_bytes_for_tensor": int(delta_host.nbytes + host_stage.numel()),
        "pinned_memory_used": bool(host_stage.is_pinned()) if hasattr(host_stage, "is_pinned") else False,
        "pinned_transfer_buffer_bytes": int(host_stage.numel()),
        "target_parameter_bytes_committed": byte_count,
        "target_parameter_bytes_retained_noop": 0,
        "target_base_dependency_nodes_read": 0,
        "reader_stats_delta": w165._stats_delta(stats_before, stats_after),
        "gpu_xor_mode": "inplace_tiled_gpu_xor_with_transactional_rollback",
        "base_graph_dependency_nodes_read": 0,
    }


def _adaptive_apply_version_to_model_nontransactional(
    torch_mod: Any, model: Any, reader: Any, base_version: str, target_version: str,
    *, progress_every: int = 24, decode_workers: int = 4,
) -> dict[str, Any]:
    if not 1 <= int(decode_workers) <= 8:
        raise ValueError("decode worker ceiling must be between 1 and 8")
    params = dict(model.named_parameters())
    missing = sorted(set(params) - set(reader.tensors))
    if missing:
        raise KeyError("Recursive Family graph is missing model parameters: " + ", ".join(missing[:20]))
    started = time.perf_counter()
    stats_before = dict(reader.stats)
    cuda_params = [p for p in params.values() if p.device.type == "cuda"]
    max_cuda_tensor = max((int(p.numel() * p.element_size()) for p in cuda_params), default=0)
    pinned_full = None
    pinned_tile = None
    gpu_tile = None
    transfer_stream = None
    tile_bytes = 0
    allocation_error = None
    if cuda_params and max_cuda_tensor:
        try:
            # One reusable largest-tensor host buffer preserves the W16.6 safe
            # fallback; GPU mode uses only its first bounded tile.
            pinned_full = torch_mod.empty(
                max_cuda_tensor, dtype=torch_mod.uint8, device="cpu", pin_memory=True
            )
            if not pinned_full.is_pinned():
                raise RuntimeError("Pinned host allocation was not page-locked")
        except Exception as exc:
            allocation_error = f"pinned host allocation: {type(exc).__name__}: {exc}"
            pinned_full = None
        if pinned_full is not None:
            try:
                transfer_stream = torch_mod.cuda.Stream(device=cuda_params[0].device)
                tile_bytes = _tile_bytes_from_free_vram(
                    torch_mod, cuda_params[0].device,
                    int(_RUNTIME_CONFIG.get("gpu_tile_mib", 16)),
                    int(_RUNTIME_CONFIG.get("gpu_reserve_mib", 384)),
                )
                pinned_tile = pinned_full[:tile_bytes]
                gpu_tile = torch_mod.empty(tile_bytes, dtype=torch_mod.uint8, device=cuda_params[0].device)
            except Exception as exc:
                allocation_error = f"GPU tile allocation: {type(exc).__name__}: {exc}"
                # Preserve the large pinned host buffer and stream for W16.6's
                # verified host-staged fallback if the CUDA tile cannot fit.
                pinned_tile = None
                gpu_tile = None
                tile_bytes = 0

    reports: list[dict[str, Any]] = []
    totals: dict[str, float] = defaultdict(float)
    for key in (
        "xor_leaf_apply_count", "full_leaf_apply_count", "ref_noop_count", "ref_payload_read_count",
        "split_visit_count", "delta_raw_bytes", "full_raw_bytes", "ref_raw_bytes",
        "base_dependency_nodes_read", "resident_base_bytes_hashed", "target_bytes_verified",
        "host_to_device_bytes", "device_to_host_bytes", "cuda_commit_copy_count", "cuda_xor_kernel_count",
        "cpu_xor_bytes", "gpu_xor_bytes", "gpu_xor_kernel_count", "delta_encoded_payload_bytes_read", "replacement_encoded_payload_bytes_read",
        "delta_unique_leaf_decodes", "replacement_unique_leaf_decodes", "decode_cache_hits",
        "base_copy_seconds", "base_hash_seconds", "delta_payload_read_seconds", "delta_decode_wall_seconds",
        "replacement_payload_read_seconds", "replacement_decode_wall_seconds", "cpu_xor_seconds",
        "gpu_xor_seconds", "gpu_xor_pipeline_wall_seconds", "target_hash_seconds", "commit_seconds",
        "target_parameter_bytes_committed", "target_parameter_bytes_retained_noop",
    ):
        totals[key] = 0.0
    totals["identical_tensor_noop_count"] = 0
    totals["gpu_xor_tensor_count"] = 0
    totals["cpu_fallback_tensor_count"] = 0
    totals["trusted_base_tensor_count"] = 0
    max_pending = 0
    max_stage = 0
    worker_counts: Counter[int] = Counter()
    mode_counts: Counter[str] = Counter()

    with ThreadPoolExecutor(max_workers=int(decode_workers), thread_name_prefix="rfs-adaptive-decode") as shared_gpu_executor:
      for index, (name, parameter) in enumerate(params.items(), start=1):
        tensor = reader.tensors[name]
        shape = tuple(int(x) for x in tensor["shape"])
        itemsize = int(parameter.element_size())
        expected_base = str(tensor["sha256"][base_version])
        stats_before_collect = dict(reader.stats)
        groups, counts = w165._collect_target_leaf_groups(reader, name, base_version, target_version)
        task_count = sum(1 for g in groups.values() if any(u.kind == "xor" for u in g.uses))
        tensor_bytes = int(parameter.numel() * itemsize)
        scheduler = _SCHEDULER
        workers = scheduler.choose(task_count, tensor_bytes) if scheduler is not None else min(int(decode_workers), max(1, task_count))
        worker_counts[workers] += 1
        # The pre-collection only informs dispatch. CPU fallback recollects groups,
        # so restore counters before its own authoritative traversal.
        gpu_eligible = (
            parameter.device.type == "cuda" and pinned_full is not None and pinned_tile is not None
            and gpu_tile is not None and transfer_stream is not None
            and counts.get("xor_leaf_apply_count", 0) > 0
            and counts.get("full_leaf_apply_count", 0) == 0
            and counts.get("ref_payload_read_count", 0) == 0
        )
        trust_ok, trust_reason = _trusted_base_matches(parameter, name, expected_base)
        if scheduler is not None and len(scheduler.decisions) < 400:
            scheduler.decisions[-1]["dispatch"] = "gpu_xor" if gpu_eligible and trust_ok else "host_fallback"
        if gpu_eligible and trust_ok:
            item = _apply_gpu_delta_to_parameter(
                torch_mod, parameter, reader, name, base_version, target_version,
                groups=groups, counts=counts, executor=shared_gpu_executor, workers=workers,
                device_tile=gpu_tile, host_stage=pinned_tile, tile_bytes=tile_bytes,
                transfer_stream=transfer_stream,
            )
            totals["gpu_xor_tensor_count"] += 1
            totals["trusted_base_tensor_count"] += 1
            mode_counts["gpu_tiled_xor"] += 1
        else:
            # Revert the metadata visit counters before letting W16.6 perform its
            # normal authoritative traversal and safe host-stage verification.
            reader.stats.clear()
            reader.stats.update({k: int(v) for k, v in stats_before_collect.items()})
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rfs-leaf-decode") as executor:
                item = w166._apply_recursive_delta_to_parameter(
                    torch_mod, parameter, reader, name, base_version, target_version,
                    executor=executor, decode_workers=workers,
                    pinned_buffer=pinned_full, transfer_stream=transfer_stream,
                )
            totals["cpu_fallback_tensor_count"] += 1
            mode_counts["w16_6_host_fallback"] += 1
            if trust_ok:
                totals["trusted_base_tensor_count"] += 1
        reports.append(item)
        max_pending = max(max_pending, int(item.get("decode_max_pending_tasks", 0)))
        max_stage = max(max_stage, int(item.get("host_stage_peak_bytes", 0)))
        tensor_bytes_for_report = int(parameter.numel() * parameter.element_size())
        if item.get("identical_tensor_noop"):
            totals["identical_tensor_noop_count"] += 1
            totals["target_parameter_bytes_retained_noop"] += tensor_bytes_for_report
        else:
            totals["target_parameter_bytes_committed"] += tensor_bytes_for_report
        for key in totals:
            if key in item and key not in {"target_parameter_bytes_committed", "target_parameter_bytes_retained_noop"}:
                totals[key] += float(item.get(key, 0))
        if progress_every and (index % progress_every == 0 or index == len(params)):
            print(
                f"    adaptive-GPU-delta applied {index}/{len(params)} tensors; active decoder workers={workers}",
                flush=True,
            )

    stats_after = dict(reader.stats)
    return {
        "base_version": base_version,
        "target_version": target_version,
        "loaded_parameter_tensors": len(reports),
        "parameter_tensor_count": len(params),
        "load_seconds": time.perf_counter() - started,
        "update_mode": "adaptive_tiled_gpu_xor_with_host_fallback",
        "one_model_instance_reused": True,
        "reader_instance_reused": True,
        "transactional_per_tensor_commit": True,
        "per_tensor_target_sha256_verified": True,
        "decode_workers_configured": int(decode_workers),
        "decode_worker_mode": scheduler.mode if scheduler is not None else "fixed",
        "decode_worker_histogram": {str(k): int(v) for k, v in sorted(worker_counts.items())},
        "decode_max_pending_tasks": max_pending,
        "gpu_xor_tensor_count": int(totals["gpu_xor_tensor_count"]),
        "cpu_fallback_tensor_count": int(totals["cpu_fallback_tensor_count"]),
        "trusted_base_tensor_count": int(totals["trusted_base_tensor_count"]),
        "gpu_xor_bytes": int(totals["gpu_xor_bytes"]),
        "gpu_xor_kernel_count": int(totals["gpu_xor_kernel_count"]),
        "gpu_xor_seconds": float(totals["gpu_xor_seconds"]),
        "gpu_xor_pipeline_wall_seconds": float(totals["gpu_xor_pipeline_wall_seconds"]),
        "cpu_xor_bytes": int(totals["cpu_xor_bytes"]),
        "cpu_xor_seconds": float(totals["cpu_xor_seconds"]),
        "target_delta_raw_bytes_decoded": int(totals["delta_raw_bytes"]),
        "target_encoded_payload_bytes_read": int(totals["delta_encoded_payload_bytes_read"]),
        "target_base_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "target_parameter_bytes_committed": int(totals["target_parameter_bytes_committed"]),
        "target_parameter_bytes_retained_noop": int(totals["target_parameter_bytes_retained_noop"]),
        "identical_tensor_noop_count": int(totals["identical_tensor_noop_count"]),
        "host_to_device_bytes": int(totals["host_to_device_bytes"]),
        "device_to_host_bytes": int(totals["device_to_host_bytes"]),
        "cuda_commit_copy_count": int(totals["cuda_commit_copy_count"]),
        "target_hash_seconds": float(totals["target_hash_seconds"]),
        "commit_seconds": float(totals["commit_seconds"]),
        "delta_decode_wall_seconds": float(totals["delta_decode_wall_seconds"]),
        "delta_payload_read_seconds": float(totals["delta_payload_read_seconds"]),
        "host_stage_peak_bytes": max_stage,
        "gpu_xor_tile_bytes": int(tile_bytes),
        "gpu_xor_allocation_error": allocation_error,
        "gpu_xor_enabled": bool(gpu_tile is not None),
        "gpu_xor_mode_counts": dict(mode_counts),
        "one_model_instance_reused": True,
        "reader_stats_delta": w165._stats_delta(stats_before, stats_after),
        "base_graph_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "base_dependency_nodes_read": int(totals["base_dependency_nodes_read"]),
        "resident_base_bytes_hashed": int(totals["resident_base_bytes_hashed"]),
        "target_bytes_verified": int(totals["target_bytes_verified"]),
        "delta_raw_bytes": int(totals["delta_raw_bytes"]),
        "full_raw_bytes": int(totals["full_raw_bytes"]),
        "ref_raw_bytes": int(totals["ref_raw_bytes"]),
        "xor_leaf_apply_count": int(totals["xor_leaf_apply_count"]),
        "full_leaf_apply_count": int(totals["full_leaf_apply_count"]),
        "ref_noop_count": int(totals["ref_noop_count"]),
        "ref_payload_read_count": int(totals["ref_payload_read_count"]),
        "delta_encoded_payload_bytes_read": int(totals["delta_encoded_payload_bytes_read"]),
        "decode_workers_configured": int(decode_workers),
        "parameter_devices": sorted({str(p.device) for p in params.values()}),
        **{k: int(v) if float(v).is_integer() else float(v) for k, v in totals.items()},
        "tensor_reports": reports,
    }


# _W16_10_DB01_MODEL_ROLLBACK_V1
def _rfs2_transaction_parameter_sha256(torch_mod: Any, parameter: Any, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Hash resident parameter bytes in bounded chunks; used only on failure."""
    if int(chunk_bytes) <= 0:
        raise ValueError("transaction hash chunk size must be positive")
    if parameter.device.type == "cuda":
        torch_mod.cuda.synchronize(parameter.device)
    resident = parameter.detach().view(torch_mod.uint8).reshape(-1)
    digest = hashlib.sha256()
    byte_count = int(resident.numel())
    for offset in range(0, byte_count, int(chunk_bytes)):
        part = resident[offset:offset + int(chunk_bytes)]
        if parameter.device.type == "cuda":
            host_part = part.to(device="cpu", non_blocking=False, copy=True).contiguous()
        else:
            host_part = part.detach().contiguous()
        digest.update(memoryview(host_part.numpy().reshape(-1)).cast("B"))
    return digest.hexdigest()


def _adaptive_apply_version_to_model(
    torch_mod: Any, model: Any, reader: Any, base_version: str, target_version: str,
    *, progress_every: int = 24, decode_workers: int = 4,
) -> dict[str, Any]:
    """W16.7 model-level failure rollback using preflighted reverse graph applies.

    This is failure atomicity at function return for one synchronous updater.
    It does not provide atomic visibility to concurrent inference readers.
    """
    global _apply_gpu_delta_to_parameter
    if getattr(model, "_rfs2_transaction_state", None) == "POISONED":
        raise RuntimeError("Model is POISONED after an earlier failed rollback; discard/reinitialize it")

    params = dict(model.named_parameters())
    missing = sorted(set(params) - set(reader.tensors))
    if missing:
        raise KeyError("Recursive Family graph is missing model parameters: " + ", ".join(missing[:20]))

    base_version = str(base_version)
    target_version = str(target_version)
    expected_hashes: dict[str, tuple[str, str]] = {}
    preflight_stats = dict(reader.stats)
    try:
        # Validate every reverse route before the first parameter can be changed.
        for name in params:
            tensor = reader.tensors[name]
            base_hash = str(tensor["sha256"][base_version])
            target_hash = str(tensor["sha256"][target_version])
            expected_hashes[name] = (base_hash, target_hash)
            groups, _counts = w165._collect_target_leaf_groups(
                reader, name, target_version, base_version
            )
            if base_hash != target_hash and not groups:
                raise RuntimeError(
                    f"Reverse transaction preflight produced no Base payload leaves for {name}"
                )
    finally:
        reader.stats.clear()
        reader.stats.update(preflight_stats)

    tokens_before = {
        name: dict(token)
        for name, token in _TRUSTED_RESIDENT.items()
        if isinstance(token, dict)
    }
    attempted: list[str] = []
    original_gpu_apply = _apply_gpu_delta_to_parameter
    original_cpu_apply = w166._apply_recursive_delta_to_parameter
    dispatch_wrapped = False

    def _parameter_name(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        return str(args[3] if len(args) > 3 else kwargs["tensor_name"])

    def _tracked_gpu_apply(*args: Any, **kwargs: Any) -> dict[str, Any]:
        attempted.append(_parameter_name(args, kwargs))
        return original_gpu_apply(*args, **kwargs)

    def _tracked_cpu_apply(*args: Any, **kwargs: Any) -> dict[str, Any]:
        attempted.append(_parameter_name(args, kwargs))
        return original_cpu_apply(*args, **kwargs)

    def _restore_dispatch() -> None:
        nonlocal dispatch_wrapped
        global _apply_gpu_delta_to_parameter
        if dispatch_wrapped:
            _apply_gpu_delta_to_parameter = original_gpu_apply
            w166._apply_recursive_delta_to_parameter = original_cpu_apply
            dispatch_wrapped = False

    try:
        _apply_gpu_delta_to_parameter = _tracked_gpu_apply
        w166._apply_recursive_delta_to_parameter = _tracked_cpu_apply
        dispatch_wrapped = True
        result = _adaptive_apply_version_to_model_nontransactional(
            torch_mod, model, reader, base_version, target_version,
            progress_every=progress_every, decode_workers=decode_workers,
        )
        setattr(model, "_rfs2_transaction_state", "ACTIVE_TARGET")
        setattr(model, "_rfs2_last_transaction", {
            "status": "COMMITTED",
            "base_version": base_version,
            "target_version": target_version,
            "parameter_attempts": len(attempted),
            "reverse_preflight_parameters": len(params),
            "rollback_strategy": "reverse_graph_w16_6_on_failure",
            "atomic_visibility": False,
            "concurrency_safe": False,
        })
        result["model_transaction"] = {
            "status": "COMMITTED",
            "reverse_preflight_parameters": len(params),
            "parameter_attempts": len(attempted),
            "rollback_strategy": "reverse_graph_w16_6_on_failure",
            "failure_rollback": "enabled",
            "atomic_visibility": False,
            "concurrency_safe": False,
        }
        return result
    except BaseException as primary_exc:
        primary_tb = primary_exc.__traceback__
        _restore_dispatch()
        rollback_order = list(dict.fromkeys(reversed(attempted)))
        restored: list[str] = []
        states: dict[str, str] = {}
        rollback_warnings: list[str] = []
        try:
            for name in rollback_order:
                parameter = params[name]
                base_hash, target_hash = expected_hashes[name]
                current_hash = _rfs2_transaction_parameter_sha256(torch_mod, parameter)

                if current_hash == base_hash:
                    states[name] = "ALREADY_BASE"
                    continue
                if current_hash != target_hash:
                    raise RuntimeError(
                        f"Unknown resident state for {name}: {current_hash}; "
                        f"expected Base {base_hash} or Target {target_hash}"
                    )

                reverse_error: BaseException | None = None
                try:
                    # Failure-only recovery uses W16.6's verified host-staged path,
                    # even if forward apply used W16.8/W16.9 CUDA XOR.
                    original_cpu_apply(
                        torch_mod, parameter, reader, name,
                        target_version, base_version,
                        executor=None, decode_workers=1,
                        pinned_buffer=None, transfer_stream=None,
                    )
                except BaseException as exc:
                    reverse_error = exc

                # A helper may raise after its validated commit. Resident bytes,
                # not its diagnostics return, decide whether Base was restored.
                after_hash = _rfs2_transaction_parameter_sha256(torch_mod, parameter)
                if after_hash != base_hash:
                    if reverse_error is not None:
                        raise RuntimeError(
                            f"Reverse apply failed for {name}: "
                            f"{type(reverse_error).__name__}: {reverse_error}; "
                            f"resident Base hash is {after_hash}, expected {base_hash}"
                        ) from reverse_error
                    raise RuntimeError(
                        f"Reverse apply did not restore Base for {name}: "
                        f"{after_hash} != {base_hash}"
                    )
                restored.append(name)
                states[name] = "RESTORED_BASE"
                if reverse_error is not None:
                    rollback_warnings.append(
                        f"{name}: helper raised after Base bytes were verified: "
                        f"{type(reverse_error).__name__}: {reverse_error}"
                    )

            for name in rollback_order:
                final_hash = _rfs2_transaction_parameter_sha256(torch_mod, params[name])
                base_hash = expected_hashes[name][0]
                if final_hash != base_hash:
                    raise RuntimeError(
                        f"Final Base verification failed for {name}: {final_hash} != {base_hash}"
                    )

            _TRUSTED_RESIDENT.clear()
            _TRUSTED_RESIDENT.update({k: dict(v) for k, v in tokens_before.items()})
            for name in rollback_order:
                old_token = tokens_before.get(name)
                base_hash = expected_hashes[name][0]
                if old_token is None or old_token.get("sha256") != base_hash:
                    _TRUSTED_RESIDENT.pop(name, None)
                    continue
                parameter = params[name]
                refreshed = dict(old_token)
                refreshed.update({
                    "sha256": base_hash,
                    "data_ptr": int(parameter.data_ptr()),
                    "version": int(parameter._version),
                    "device": str(parameter.device),
                })
                _TRUSTED_RESIDENT[name] = refreshed

            setattr(model, "_rfs2_transaction_state", "RESTORED_BASE")
            setattr(model, "_rfs2_last_transaction", {
                "status": "ABORTED_RESTORED_BASE",
                "base_version": base_version,
                "target_version": target_version,
                "attempted_parameters": attempted,
                "rollback_order": rollback_order,
                "restored_parameters": restored,
                "parameter_states": states,
                "rollback_warnings": rollback_warnings,
                "trust_tokens_restored": len(_TRUSTED_RESIDENT),
            })
        except BaseException as rollback_exc:
            _TRUSTED_RESIDENT.clear()
            setattr(model, "_rfs2_transaction_state", "POISONED")
            setattr(model, "_rfs2_last_transaction", {
                "status": "POISONED",
                "base_version": base_version,
                "target_version": target_version,
                "primary_exception": f"{type(primary_exc).__name__}: {primary_exc}",
                "attempted_parameters": attempted,
                "rollback_order": rollback_order,
                "restored_parameters": restored,
                "parameter_states": states,
                "rollback_exception": f"{type(rollback_exc).__name__}: {rollback_exc}",
                "trust_tokens_restored": 0,
            })
            raise RuntimeError(
                "W16.10-D-B01 model rollback failed; model is POISONED and must be discarded. "
                f"Primary error: {type(primary_exc).__name__}: {primary_exc}. "
                f"Rollback error: {type(rollback_exc).__name__}: {rollback_exc}"
            ) from rollback_exc

        try:
            primary_exc.rfs2_transaction_status = "RESTORED_BASE"
            primary_exc.add_note(
                "W16.10-D-B01: update aborted; all attempted parameters were verified at Base "
                "and pre-transaction Base trust tokens were restored."
            )
        except Exception:
            pass
        raise primary_exc.with_traceback(primary_tb)
    finally:
        _restore_dispatch()


def run(args: argparse.Namespace) -> dict[str, Any]:
    global _SCHEDULER, _RUNTIME_CONFIG, _TRUSTED_RESIDENT
    requested = str(getattr(args, "decode_workers", "auto"))
    _SCHEDULER = AdaptiveDecodeScheduler(requested)
    worker_ceiling = int(_SCHEDULER.max_workers)
    # W16.5's RAM preflight expects an integer ceiling. Actual concurrency is
    # selected per tensor by the adaptive controller below.
    args.decode_workers = worker_ceiling
    _RUNTIME_CONFIG = {
        "gpu_tile_mib": int(getattr(args, "gpu_tile_mib", 16)),
        "gpu_reserve_mib": int(getattr(args, "gpu_reserve_mib", 384)),
    }
    _TRUSTED_RESIDENT = {}

    old_version_apply = w165._apply_recursive_version_to_model
    old_loader = w165._load_safetensors_into_mixed_model
    w165._apply_recursive_version_to_model = _adaptive_apply_version_to_model
    w165._load_safetensors_into_mixed_model = _tracked_load_safetensors_into_mixed_model
    try:
        report = w165.run(args)
    finally:
        w165._apply_recursive_version_to_model = old_version_apply
        w165._load_safetensors_into_mixed_model = old_loader

    report["stage"] = "W16.7_ADAPTIVE_WORKERS_TILED_GPU_DELTA"
    report["delta_apply_mode"] = "adaptive_decode_workers_tiled_gpu_xor_with_safe_cpu_fallback"
    report["adaptive_decode_scheduler"] = _SCHEDULER.summary()
    target_apply = {}
    for version in report.get("versions", []):
        if version.get("version") == "step143000":
            target_apply = version.get("resident_delta_apply", {})
            break
    switch = report.setdefault("version_switch_metrics", {})
    for key in (
        "target_load_seconds", "target_delta_raw_bytes_decoded", "target_encoded_payload_bytes_read",
        "target_base_dependency_nodes_read", "target_parameter_bytes_committed", "target_parameter_bytes_retained_noop",
        "gpu_xor_tensor_count", "cpu_fallback_tensor_count", "trusted_base_tensor_count",
        "gpu_xor_bytes", "gpu_xor_kernel_count", "gpu_xor_seconds", "gpu_xor_pipeline_wall_seconds",
        "cpu_xor_bytes", "cpu_xor_seconds", "target_hash_seconds", "commit_seconds",
        "host_to_device_bytes", "device_to_host_bytes", "cuda_commit_copy_count", "gpu_xor_tile_bytes",
    ):
        if key in target_apply:
            switch[key] = target_apply[key]
    switch["switch_mode"] = report["delta_apply_mode"]
    switch["decode_worker_mode"] = _SCHEDULER.mode
    switch["decode_workers_max_allowed"] = _SCHEDULER.max_workers
    switch["decode_workers_histogram"] = target_apply.get("decode_worker_histogram", {})
    report["gpu_delta_pipeline"] = {
        "enabled_if_cuda_and_trusted_base": True,
        "tile_bytes": target_apply.get("gpu_xor_tile_bytes", 0),
        "gpu_xor_tensor_count": target_apply.get("gpu_xor_tensor_count", 0),
        "cpu_fallback_tensor_count": target_apply.get("cpu_fallback_tensor_count", 0),
        "trusted_base_tensor_count": target_apply.get("trusted_base_tensor_count", 0),
        "target_sha256_streamed_from_device": True,
        "rollback_on_target_hash_mismatch": True,
        "delta_applied_in_place_only_after_source_base_hash_and_parameter_version_token": True,
        "allocation_error": target_apply.get("gpu_xor_allocation_error"),
    }
    report["limitations"] = list(report.get("limitations", [])) + [
        "W16.7 uses tiled in-place CUDA bytewise XOR for pure-XOR CUDA-resident parameter tensors. Target bytes are streamed back in bounded pinned tiles for SHA-256; no full Delta is allocated in VRAM.",
        "The resident Base is trusted only when its source SHA-256 matches the graph and its PyTorch parameter storage pointer/version counter are unchanged since the tracked source load.",
        "Tensors requiring FULL or non-base REF replacement, CPU-resident parameters, and tensors without a valid trust token use the W16.6 transactional host fallback.",
        "Decoder workers are selected per tensor and adjusted using CPU load samples, logical CPU count, available RAM, tensor size and leaf count.",
    ]
    report_path = Path(args.report).resolve()
    w165._write_report(report_path, report, verbose=bool(getattr(args, "verbose_report", False)))
    return report


def _compact_summary(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    versions = report.get("versions", [])
    target = next((v for v in versions if v.get("version") == "step143000"), {})
    apply = target.get("resident_delta_apply", {})
    comparison = target.get("comparison", {})
    prefill = comparison.get("prefill_logits", {})
    decode = comparison.get("kv_decode_logits", {})
    return {
        "ok": bool(report.get("ok", False)),
        "stage": report.get("stage"),
        "versions_passed": report.get("versions_passed", 0),
        "switch_mode": report.get("delta_apply_mode"),
        "target_load_seconds": apply.get("load_seconds"),
        "gpu_xor_enabled": apply.get("gpu_xor_enabled"),
        "gpu_xor_tensor_count": apply.get("gpu_xor_tensor_count"),
        "cpu_fallback_tensor_count": apply.get("cpu_fallback_tensor_count"),
        "gpu_xor_bytes": apply.get("gpu_xor_bytes"),
        "gpu_xor_kernel_count": apply.get("gpu_xor_kernel_count"),
        "gpu_xor_seconds": apply.get("gpu_xor_seconds"),
        "gpu_xor_pipeline_wall_seconds": apply.get("gpu_xor_pipeline_wall_seconds"),
        "gpu_xor_tile_bytes": apply.get("gpu_xor_tile_bytes"),
        "cpu_xor_bytes": apply.get("cpu_xor_bytes"),
        "cpu_xor_seconds": apply.get("cpu_xor_seconds"),
        "target_delta_raw_bytes_decoded": apply.get("target_delta_raw_bytes_decoded"),
        "target_encoded_payload_bytes_read": apply.get("target_encoded_payload_bytes_read"),
        "target_base_dependency_nodes_read": apply.get("target_base_dependency_nodes_read"),
        "host_to_device_bytes": apply.get("host_to_device_bytes"),
        "device_to_host_bytes": apply.get("device_to_host_bytes"),
        "target_hash_seconds": apply.get("target_hash_seconds"),
        "commit_seconds": apply.get("commit_seconds"),
        "decode_worker_mode": report.get("adaptive_decode_scheduler", {}).get("mode"),
        "decode_workers_max_allowed": report.get("adaptive_decode_scheduler", {}).get("max_workers_allowed"),
        "decode_workers_histogram": apply.get("decode_worker_histogram"),
        "cpu_load_sample_count": report.get("adaptive_decode_scheduler", {}).get("cpu_load_sample_count"),
        "cpu_load_samples": report.get("adaptive_decode_scheduler", {}).get("cpu_load_samples"),
        "prefill_max_absolute_error": prefill.get("max_absolute_error"),
        "decode_max_absolute_error": decode.get("max_absolute_error"),
        "generated_token_ids_match": comparison.get("generated_token_ids_match"),
        "generated_token_ids": comparison.get("rfs2_generated_token_ids"),
        "max_cuda_peak_allocated_bytes": report.get("max_cuda_peak_allocated_bytes"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "full_report": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = w165.build_parser()
    parser.description = "W16.7: adaptive CPU decode scheduling and bounded tiled CUDA XOR"
    for action in parser._actions:
        if action.dest == "decode_workers":
            action.type = str
            action.default = "auto"
            action.help = "Decoder worker policy: auto or a fixed integer from 1 to 8 (default: auto)"
    parser.add_argument("--gpu-tile-mib", type=int, default=16, help="Maximum temporary CUDA XOR tile in MiB")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report_path = Path(args.report).resolve()
    try:
        report = run(args)
    except Exception as exc:
        print(f"W16.7 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    summary = _compact_summary(report, report_path)
    summary_path = report_path.with_name(report_path.stem + "_summary_for_chat.json")
    w165._atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Compact report: {report_path}", flush=True)
    print(f"Chat summary: {summary_path}", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
