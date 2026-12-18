#!/usr/bin/env python3
"""W16.10-D: D04 CUDA SHA failure, D05 CUDA allocation OOM, D06 host MemoryError.

Uses a production Writer/Reader and a temporary .rfsrf with synthetic uint8
tensors. No user archive/checkpoint or production source is modified.

D04 injects a deterministic exception at the loaded CUDA SHA extension boundary
after the real extension has passed its known-answer self-test. D05 injects a
one-shot CUDA tile allocation OOM and expects W16.6 fallback. D06 injects a
one-shot host Delta-buffer MemoryError on the second parameter after the first
parameter has committed on CUDA; the W16.10 whole-model rollback must restore
both parameters to Base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED = {
    "rfs2/w16_5_adaptive_delta_runtime.py": "ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540",
    "rfs2/w16_6_pinned_transfer_runtime.py": "e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44",
    "rfs2/w16_7_gpu_delta_runtime.py": "1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061",
    "rfs2/w16_8_gpu_resident_runtime.py": "1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea",
    "rfs2/w16_9_gpu_integrity_runtime.py": "fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b",
    "tests/test_rfs2_w16_7_gpu_delta.py": "9c4e0b7acafd3ad12a475e4ed81b24aa02c60d4a27492dadff3a4949fb510022",
    "tests/test_rfs2_w16_10_model_transaction.py": "b9b9015b1d65f2fbb0328f849826809ffa5233a7b12f15c4df80d48232a02379",
}
PATCH_MARKER = "_W16_10_DB01_MODEL_ROLLBACK_V1"
TENSOR_BYTES = 2 * 1024 * 1024
LEAF_BYTES = 1024 * 1024
TILE_BYTES = 1024 * 1024
HASH_CHUNK_BYTES = 16 * 1024


class ProbeFailure(RuntimeError):
    pass


class InjectedCudaShaKernelFault(RuntimeError):
    pass


class InjectedHostDeltaMemoryError(MemoryError):
    pass


def sha(raw: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_sources(root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in EXPECTED.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        got = sha(path.read_bytes())
        observed[relative] = got
        if got != expected:
            raise ProbeFailure(
                f"Source identity mismatch for {relative}: {got}; expected {expected}. "
                "No fault probes were executed."
            )
    family_source = root / "rfs2/recursive_family.py"
    if not family_source.is_file():
        raise FileNotFoundError(family_source)
    observed["rfs2/recursive_family.py"] = sha(family_source.read_bytes())
    runtime = (root / "rfs2/w16_7_gpu_delta_runtime.py").read_text(encoding="utf-8")
    if PATCH_MARKER not in runtime:
        raise ProbeFailure("W16.7 model-transaction patch marker is missing")
    return observed


def build_pairs(np: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(20261218)
    base: dict[str, Any] = {}
    target: dict[str, Any] = {}
    for index, name in enumerate(("first", "second"), start=1):
        a = rng.integers(0, 256, size=(TENSOR_BYTES,), dtype=np.uint8)
        pattern = (np.arange(257, dtype=np.uint16) + 37 * index).astype(np.uint8)
        delta = np.resize(pattern, TENSOR_BYTES)
        base[name] = np.ascontiguousarray(a)
        target[name] = np.ascontiguousarray(np.bitwise_xor(a, delta))
    return base, target


def create_archive(path: Path, np: Any, writer_cls: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    base, target = build_pairs(np)
    writer = writer_cls(
        path, base_version="base", target_version="target",
        model_metadata={"architecture": "w16_10_d_cuda_host_fault_probe", "test_only": True},
        leaf_bytes=LEAF_BYTES, deflate_level=1, overwrite=False,
        codec_search="sampled", sample_bytes=64 * 1024,
    )
    try:
        for name in ("first", "second"):
            writer.add_tensor_pair(name, base[name], target[name])
        report = writer.finalize()
    finally:
        if not writer._finalized:
            writer.close()
    if int(report.get("target_xor_leaf_count", 0)) < 4 or int(report.get("target_full_leaf_count", 0)) != 0:
        raise ProbeFailure(f"Fixture must contain at least four XOR leaves and zero FULL leaves: {report}")
    return base, target, report


def make_model(torch_mod: Any, base: dict[str, Any], devices: dict[str, Any]) -> Any:
    class ProbeModel(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name in ("first", "second"):
                value = torch_mod.from_numpy(base[name].copy()).to(device=devices[name])
                self.register_parameter(name, torch_mod.nn.Parameter(value, requires_grad=False))
    return ProbeModel()


def install_base_tokens(w167: Any, model: Any, base: dict[str, Any]) -> None:
    w167._TRUSTED_RESIDENT = {
        name: {
            "sha256": sha(memoryview(base[name]).cast("B")),
            "data_ptr": int(parameter.data_ptr()),
            "version": int(parameter._version),
            "device": str(parameter.device),
        }
        for name, parameter in model.named_parameters()
    }


def save_runtime_globals(w167: Any) -> dict[str, Any]:
    return {
        "scheduler": w167._SCHEDULER,
        "config": w167._RUNTIME_CONFIG,
        "tokens": w167._TRUSTED_RESIDENT,
        "gpu_apply": w167._apply_gpu_delta_to_parameter,
    }


def restore_runtime_globals(w167: Any, saved: dict[str, Any]) -> None:
    w167._SCHEDULER = saved["scheduler"]
    w167._RUNTIME_CONFIG = saved["config"]
    w167._TRUSTED_RESIDENT = saved["tokens"]
    w167._apply_gpu_delta_to_parameter = saved["gpu_apply"]


def tensor_bytes(parameter: Any) -> bytes:
    return parameter.detach().contiguous().view(parameter.new_empty((), dtype=parameter.dtype).element_size() and parameter.dtype).to("cpu").numpy().tobytes()


def model_hashes(model: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, parameter in model.named_parameters():
        result[name] = sha(parameter.detach().contiguous().to(device="cpu").view(-1).numpy().tobytes())
    return result


def make_sidecar(np: Any, target: dict[str, Any]) -> dict[str, Any]:
    records: dict[str, Any] = {}
    blob = bytearray()
    for name in ("first", "second"):
        raw = memoryview(target[name]).cast("B").tobytes()
        offset = len(blob)
        count = 0
        for start in range(0, len(raw), HASH_CHUNK_BYTES):
            blob.extend(hashlib.sha256(raw[start:start + HASH_CHUNK_BYTES]).digest())
            count += 1
        records[name] = {
            "tensor_sha256": sha(raw),
            "tensor_bytes": len(raw),
            "shape": [len(raw)],
            "dtype": "UINT8",
            "digest_offset": offset,
            "chunk_count": count,
        }
    return {
        "manifest": {"chunk_bytes": HASH_CHUNK_BYTES, "tensors": records},
        "digest_blob": bytes(blob),
    }


def run_d04(torch_mod: Any, np: Any, w165: Any, w167: Any, w168: Any, w169: Any,
            reader_cls: Any, archive: Path, base: dict[str, Any],
            target: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_runtime_globals(w167)
    reader = reader_cls(archive, verify_footer=True, cache_bytes=0)
    old_apply = w168._apply_gpu_delta_provenance
    old_tiled_original = w168._apply_tiled_xor_ring
    old_extension = w169._EXTENSION
    old_sidecar = w169._SIDECAR
    old_metrics = w169._HASH_METRICS
    old_active_name = w169._ACTIVE_TENSOR_NAME
    phase_hashes: list[str] = []
    injected_calls = 0
    try:
        # The real compiled backend must load and pass its built-in SHA-256("abc") KAT first.
        real_extension = w169._load_cuda_sha256_backend(force=True)
        if real_extension is None:
            return {
                "status": "BLOCKED_D04_CUDA_SHA_BACKEND_UNAVAILABLE",
                "reason": str(w169._EXTENSION_ERROR or "CUDA SHA extension could not be loaded"),
                "native_extension_self_test_required": True,
            }
        w169._SIDECAR = make_sidecar(np, target)
        w169._HASH_METRICS = {}

        class FaultingShaExtension:
            def sha256_chunks(self, resident_bytes: Any, chunk_bytes: int) -> Any:
                nonlocal injected_calls
                injected_calls += 1
                if str(resident_bytes.device).split(":")[0] != "cuda":
                    raise ProbeFailure("D04 SHA fault hook did not receive a CUDA resident tensor")
                raise InjectedCudaShaKernelFault("W16_10_D04_INJECTED_CUDA_SHA256_BACKEND_FAILURE")

        w169._EXTENSION = FaultingShaExtension()
        model = make_model(torch_mod, base, {"first": device, "second": device})
        install_base_tokens(w167, model, base)
        parameter = dict(model.named_parameters())["first"]
        groups, counts = w165._collect_target_leaf_groups(reader, "first", "base", "target")
        transfer_stream = torch_mod.cuda.Stream(device=device)
        device_tile = torch_mod.empty(TILE_BYTES, dtype=torch_mod.uint8, device=device)
        host_stage = torch_mod.empty(TILE_BYTES, dtype=torch_mod.uint8, device="cpu", pin_memory=True)

        def record_tiled_phase(*args: Any, **kwargs: Any) -> dict[str, Any]:
            result = old_tiled_original(*args, **kwargs)
            resident = args[1]
            phase_hashes.append(sha(resident.detach().to(device="cpu").numpy().tobytes()))
            return result

        w168._apply_tiled_xor_ring = record_tiled_phase
        patched_old_apply, _patched_old_tiled = w169._patch_hashing_apply()
        w168._apply_gpu_delta_provenance = patched_old_apply
        w168._apply_tiled_xor_ring = record_tiled_phase

        caught: BaseException | None = None
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="w16-d04-decode") as executor:
            try:
                w168._apply_gpu_delta_provenance(
                    torch_mod, parameter, reader, "first", "base", "target",
                    groups=groups, counts=counts, executor=executor, workers=2,
                    device_tile=device_tile, host_stage=host_stage,
                    tile_bytes=TILE_BYTES, transfer_stream=transfer_stream,
                )
            except InjectedCudaShaKernelFault as exc:
                caught = exc
        torch_mod.cuda.synchronize(device)
        if caught is None or injected_calls != 1:
            raise ProbeFailure(f"D04 expected exactly one injected CUDA SHA backend failure; caught={caught}, calls={injected_calls}")
        expected_base = sha(memoryview(base["first"]).cast("B"))
        expected_target = sha(memoryview(target["first"]).cast("B"))
        observed_base = model_hashes(model)["first"]
        if observed_base != expected_base:
            raise ProbeFailure(f"D04 XOR rollback failed: Base={observed_base}, expected={expected_base}")
        if phase_hashes != [expected_target, expected_base]:
            raise ProbeFailure(
                "D04 did not demonstrate Target-then-Base rollback through the real tiled CUDA XOR path: "
                f"{phase_hashes}"
            )
        trusted, trust_reason = w167._trusted_base_matches(parameter, "first", expected_base)
        if trusted:
            raise ProbeFailure("D04 fail-closed behavior expected the current trust token to be invalidated")
        verify_report = reader.verify_all()
        if not verify_report.get("ok"):
            raise ProbeFailure(f"D04 Reader.verify_all failed: {verify_report}")
        return {
            "status": "PASS_D04_CUDA_SHA_BACKEND_FAULT_ROLLBACK",
            "real_cuda_sha_extension_loaded_and_kat_passed": True,
            "fault_injection_boundary": "after real extension self-test, at sha256_chunks dispatch boundary",
            "injected_exception": str(caught),
            "extension_fault_calls": injected_calls,
            "resident_hashes_after_each_tiled_xor": phase_hashes,
            "expected_target_sha256": expected_target,
            "expected_base_sha256": expected_base,
            "final_base_exact": True,
            "trust_token_valid_after_abort": False,
            "trust_token_invalid_reason": trust_reason,
            "reader_verify_all": verify_report,
            "scope_note": "The compiled CUDA backend self-test is real; the runtime failure is injected at the extension-call boundary, not by an illegal native kernel access.",
        }
    finally:
        w168._apply_gpu_delta_provenance = old_apply
        w168._apply_tiled_xor_ring = old_tiled_original
        w169._EXTENSION = old_extension
        w169._SIDECAR = old_sidecar
        w169._HASH_METRICS = old_metrics
        w169._ACTIVE_TENSOR_NAME = old_active_name
        restore_runtime_globals(w167, saved)
        reader.close()


def run_d05(torch_mod: Any, w167: Any, reader_cls: Any, archive: Path,
            base: dict[str, Any], target: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_runtime_globals(w167)
    reader = reader_cls(archive, verify_footer=True, cache_bytes=0)
    original_empty = torch_mod.empty
    injected: list[str] = []
    try:
        model = make_model(torch_mod, base, {"first": device, "second": device})
        install_base_tokens(w167, model, base)
        w167._SCHEDULER = None
        w167._RUNTIME_CONFIG = {"gpu_tile_mib": 1, "gpu_reserve_mib": 384}

        def fail_cuda_tile_once(*args: Any, **kwargs: Any) -> Any:
            target_device = kwargs.get("device", "cpu")
            try:
                is_cuda = torch_mod.device(target_device).type == "cuda"
            except Exception:
                is_cuda = str(target_device).startswith("cuda")
            if is_cuda and not injected:
                injected.append(str(target_device))
                raise torch_mod.cuda.OutOfMemoryError("W16_10_D05_INJECTED_GPU_TILE_ALLOCATION_OOM")
            return original_empty(*args, **kwargs)

        torch_mod.empty = fail_cuda_tile_once
        result = w167._adaptive_apply_version_to_model(
            torch_mod, model, reader, "base", "target", progress_every=0, decode_workers=1
        )
        torch_mod.cuda.synchronize(device)
        if len(injected) != 1:
            raise ProbeFailure(f"D05 expected exactly one CUDA tile OOM injection, observed={injected}")
        allocation_error = str(result.get("gpu_xor_allocation_error") or "")
        if "GPU tile allocation" not in allocation_error or "INJECTED_GPU_TILE_ALLOCATION_OOM" not in allocation_error:
            raise ProbeFailure(f"D05 allocation error was not surfaced in runtime metrics: {allocation_error!r}")
        if bool(result.get("gpu_xor_enabled")):
            raise ProbeFailure("D05 expected CUDA XOR to be disabled after the tile allocation OOM")
        if int(result.get("gpu_xor_tensor_count", -1)) != 0 or int(result.get("cpu_fallback_tensor_count", -1)) != 2:
            raise ProbeFailure(f"D05 expected W16.6 fallback for both tensors: {result}")
        observed = model_hashes(model)
        expected = {name: sha(memoryview(target[name]).cast("B")) for name in ("first", "second")}
        if observed != expected:
            raise ProbeFailure(f"D05 W16.6 fallback did not produce exact Target bytes: {observed} != {expected}")
        verify_report = reader.verify_all()
        if not verify_report.get("ok"):
            raise ProbeFailure(f"D05 Reader.verify_all failed: {verify_report}")
        return {
            "status": "PASS_D05_CUDA_TILE_ALLOCATION_OOM_FALLBACK",
            "injected_cuda_allocations": injected,
            "allocation_error_metric": allocation_error,
            "gpu_xor_enabled": bool(result.get("gpu_xor_enabled")),
            "gpu_xor_tensor_count": int(result.get("gpu_xor_tensor_count", 0)),
            "cpu_fallback_tensor_count": int(result.get("cpu_fallback_tensor_count", 0)),
            "observed_target_sha256": observed,
            "all_target_parameters_exact": True,
            "reader_verify_all": verify_report,
            "scope_note": "Deterministic torch.empty CUDA allocation failure; validates the documented W16.6 fallback, not physical VRAM exhaustion.",
        }
    finally:
        torch_mod.empty = original_empty
        restore_runtime_globals(w167, saved)
        reader.close()


def run_d06(torch_mod: Any, np: Any, w166: Any, w167: Any, reader_cls: Any,
            archive: Path, base: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_runtime_globals(w167)
    reader = reader_cls(archive, verify_footer=True, cache_bytes=0)
    original_np_module = w166.np
    original_gpu_apply = w167._apply_gpu_delta_to_parameter
    gpu_commits: list[str] = []
    injection: list[str] = []
    try:
        # first is GPU-resident; second is CPU-resident and takes the W16.6 host path.
        model = make_model(torch_mod, base, {"first": device, "second": torch_mod.device("cpu")})
        install_base_tokens(w167, model, base)
        w167._SCHEDULER = None
        w167._RUNTIME_CONFIG = {"gpu_tile_mib": 1, "gpu_reserve_mib": 384}

        def track_gpu_commit(*args: Any, **kwargs: Any) -> dict[str, Any]:
            item = original_gpu_apply(*args, **kwargs)
            gpu_commits.append(str(item.get("tensor")))
            return item

        class HostNumpyAllocationFault:
            def __getattr__(self, name: str) -> Any:
                return getattr(np, name)

            def zeros(self, shape: Any, *args: Any, **kwargs: Any) -> Any:
                if not injection and isinstance(shape, int) and shape == TENSOR_BYTES:
                    injection.append(f"np.zeros({shape})")
                    raise InjectedHostDeltaMemoryError(
                        "W16_10_D06_INJECTED_HOST_DELTA_BUFFER_MEMORYERROR"
                    )
                return np.zeros(shape, *args, **kwargs)

        w167._apply_gpu_delta_to_parameter = track_gpu_commit
        w166.np = HostNumpyAllocationFault()
        caught: BaseException | None = None
        try:
            w167._adaptive_apply_version_to_model(
                torch_mod, model, reader, "base", "target", progress_every=0, decode_workers=1
            )
        except InjectedHostDeltaMemoryError as exc:
            caught = exc
        torch_mod.cuda.synchronize(device)
        if caught is None or len(injection) != 1:
            raise ProbeFailure(f"D06 expected one host MemoryError after first CUDA commit: caught={caught}, injection={injection}")
        if getattr(caught, "rfs2_transaction_status", None) != "RESTORED_BASE":
            raise ProbeFailure(
                "D06 model-level rollback did not annotate RESTORED_BASE: "
                f"{getattr(caught, 'rfs2_transaction_status', None)!r}; {caught}"
            )
        if gpu_commits != ["first"]:
            raise ProbeFailure(f"D06 expected first-only GPU commit before host MemoryError: {gpu_commits}")
        observed = model_hashes(model)
        expected = {name: sha(memoryview(base[name]).cast("B")) for name in ("first", "second")}
        if observed != expected:
            raise ProbeFailure(f"D06 Base rollback failed: {observed} != {expected}")
        transaction = getattr(model, "_rfs2_last_transaction", {})
        if transaction.get("rollback_order") != ["second", "first"]:
            raise ProbeFailure(f"D06 unexpected rollback order: {transaction.get('rollback_order')}")
        if model._rfs2_transaction_state != "RESTORED_BASE":
            raise ProbeFailure(f"D06 unexpected model state: {model._rfs2_transaction_state}")
        if int(transaction.get("trust_tokens_restored", 0)) != 2:
            raise ProbeFailure(f"D06 did not restore both Base trust tokens: {transaction}")
        for name, parameter in model.named_parameters():
            valid, reason = w167._trusted_base_matches(
                parameter, name, sha(memoryview(base[name]).cast("B"))
            )
            if not valid:
                raise ProbeFailure(f"D06 restored trust token invalid for {name}: {reason}")
        verify_report = reader.verify_all()
        if not verify_report.get("ok"):
            raise ProbeFailure(f"D06 Reader.verify_all failed: {verify_report}")
        return {
            "status": "PASS_D06_HOST_MEMORYERROR_MODEL_ROLLBACK",
            "injected_host_allocation": injection,
            "successful_gpu_commits_before_fault": gpu_commits,
            "caught_exception": str(caught),
            "rollback_order": transaction.get("rollback_order"),
            "parameter_states": transaction.get("parameter_states"),
            "observed_base_sha256": observed,
            "all_base_parameters_exact": True,
            "restored_trust_token_count": int(transaction.get("trust_tokens_restored", 0)),
            "model_state": model._rfs2_transaction_state,
            "reader_verify_all": verify_report,
            "scope_note": "MemoryError is injected at W16.6's host Delta np.zeros allocation; the first parameter is a real CUDA Target commit before the fault.",
        }
    finally:
        w166.np = original_np_module
        w167._apply_gpu_delta_to_parameter = original_gpu_apply
        restore_runtime_globals(w167, saved)
        reader.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()
    root = Path(args.source_root).resolve()
    report_dir = Path(args.report_dir).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"w16_10_d_d04_d05_d06_faults_{stamp}.json"
    report: dict[str, Any] = {
        "stage": "W16.10-D_D04_D05_D06_CUDA_HOST_ALLOCATION_FAULT_PROBES",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "source_identity": {},
        "scope": {
            "production_writer_used": True,
            "production_reader_used": True,
            "real_temporary_rfsrf_created": False,
            "real_cuda_device_required": True,
            "production_source_modified": False,
            "user_archive_or_checkpoint_modified": False,
        },
        "tests": {},
    }
    exit_code = 1
    try:
        report["source_identity"] = verify_sources(root)
        sys.path.insert(0, str(root))
        import numpy as np
        import torch
        from rfs2 import recursive_family as rf
        from rfs2 import w16_5_adaptive_delta_runtime as w165
        from rfs2 import w16_6_pinned_transfer_runtime as w166
        from rfs2 import w16_7_gpu_delta_runtime as w167
        from rfs2 import w16_8_gpu_resident_runtime as w168
        from rfs2 import w16_9_gpu_integrity_runtime as w169

        if not torch.cuda.is_available():
            for case in ("D04_cuda_sha_failure", "D05_cuda_allocation_oom", "D06_host_memoryerror"):
                report["tests"][case] = {
                    "status": "BLOCKED_CUDA_UNAVAILABLE",
                    "reason": "A real CUDA device is required for this probe.",
                }
            report["overall_status"] = "BLOCKED_CUDA_UNAVAILABLE"
            exit_code = 2
        else:
            device = torch.device("cuda:0")
            torch.cuda.init()
            props = torch.cuda.get_device_properties(device)
            report["environment"] = {
                "python": sys.version.split()[0],
                "numpy": str(np.__version__),
                "torch": str(torch.__version__),
                "torch_cuda_build": str(torch.version.cuda),
                "cuda_device": str(props.name),
                "compute_capability": list(torch.cuda.get_device_capability(device)),
                "total_vram_bytes": int(props.total_memory),
            }
            if list(torch.cuda.get_device_capability(device)) < [7, 5]:
                raise ProbeFailure(f"SM75+ required, found {report['environment']['compute_capability']}")

            with tempfile.TemporaryDirectory(prefix="rfs2_w16_10_d_cuda_host_faults_") as temporary:
                temp = Path(temporary)
                archive = temp / "cuda_host_fault_matrix.rfsrf"
                base, target, build = create_archive(archive, np, rf.RFSRecursiveFamilyWriter)
                pristine_sha = file_sha(archive)
                report["archive"] = {
                    "sha256": pristine_sha,
                    "file_bytes": int(archive.stat().st_size),
                    "target_xor_leaf_count": int(build.get("target_xor_leaf_count", 0)),
                    "target_full_leaf_count": int(build.get("target_full_leaf_count", 0)),
                    "temporary_only": True,
                }
                report["scope"]["real_temporary_rfsrf_created"] = True

                cases = [
                    ("D04_cuda_sha_failure", lambda: run_d04(
                        torch, np, w165, w167, w168, w169, rf.RFSRecursiveFamilyReader,
                        archive, base, target, device
                    )),
                    ("D05_cuda_allocation_oom", lambda: run_d05(
                        torch, w167, rf.RFSRecursiveFamilyReader, archive, base, target, device
                    )),
                    ("D06_host_memoryerror", lambda: run_d06(
                        torch, np, w166, w167, rf.RFSRecursiveFamilyReader, archive, base, device
                    )),
                ]
                for name, callback in cases:
                    try:
                        report["tests"][name] = callback()
                    except Exception as exc:
                        report["tests"][name] = {
                            "status": "FAIL",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                if file_sha(archive) != pristine_sha:
                    raise ProbeFailure("Temporary source archive changed during fault probes")

                statuses = [value["status"] for value in report["tests"].values()]
                expected = {
                    "PASS_D04_CUDA_SHA_BACKEND_FAULT_ROLLBACK",
                    "PASS_D05_CUDA_TILE_ALLOCATION_OOM_FALLBACK",
                    "PASS_D06_HOST_MEMORYERROR_MODEL_ROLLBACK",
                }
                if set(statuses) == expected:
                    report["overall_status"] = "PASS_D04_D05_D06"
                    exit_code = 0
                elif all(status.startswith("PASS_") or status.startswith("BLOCKED_") for status in statuses):
                    report["overall_status"] = "PARTIAL_D04_D05_D06"
                    exit_code = 2
                else:
                    report["overall_status"] = "FAIL_D04_D05_D06"
                    exit_code = 1
    except Exception as exc:
        report["overall_status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        exit_code = 1
    finally:
        report["exit_code"] = exit_code
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"\nReport: {report_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
