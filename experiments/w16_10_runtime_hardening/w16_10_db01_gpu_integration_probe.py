#!/usr/bin/env python3
"""W16.10-D-B01 real-CUDA transaction integration probe.

Exercises the patched W16.7 model transaction wrapper with:
- real CUDA-resident torch.uint8 parameters;
- the real W16.7 tiled CUDA XOR apply path;
- a synthetic in-memory Recursive Family graph/reader;
- an injected failure after the second GPU parameter has committed Target;
- the real W16.6 reverse host-staged recovery path.

No production source, checkpoint, or .rfsrf archive is modified or opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

EXPECTED_SOURCES = {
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
GPU_TILE_MIB = 1


class ProbeFailure(RuntimeError):
    pass


class InjectedGpuFault(RuntimeError):
    pass


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes())


def verify_sources(root: Path) -> dict[str, str]:
    actual: dict[str, str] = {}
    for relative, expected in EXPECTED_SOURCES.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required source is missing: {path}")
        got = file_sha256(path)
        actual[relative] = got
        if got != expected:
            raise ProbeFailure(
                f"Source identity mismatch for {relative}: {got}; expected {expected}. "
                "No GPU test was executed."
            )
    runtime_text = (root / "rfs2/w16_7_gpu_delta_runtime.py").read_text(encoding="utf-8")
    if PATCH_MARKER not in runtime_text:
        raise ProbeFailure("W16.7 transaction patch marker is missing")
    return actual


def _leaf(
    nodes: dict[str, dict[str, Any]],
    cache: OrderedDict[str, bytes],
    node_id: str,
    raw: bytes,
    offset: int,
) -> None:
    nodes[node_id] = {
        "op": "leaf",
        "shape": [len(raw)],
        "dtype": "U8",
        "itemsize": 1,
        "offset": offset,
        "stored_size": len(raw),
    }
    cache[node_id] = raw


def build_gpu_fixture(torch_mod: Any, device: Any) -> tuple[Any, Any, dict[str, bytes], dict[str, bytes]]:
    """Build two 2-MiB GPU parameters and a fully cached synthetic XOR graph."""
    nodes: dict[str, dict[str, Any]] = {}
    cache: OrderedDict[str, bytes] = OrderedDict()
    tensors: dict[str, Any] = {}
    base_values: dict[str, bytes] = {}
    target_values: dict[str, bytes] = {}
    offset = 0
    half = TENSOR_BYTES // 2

    patterns = {
        "first": (0x13, 0x27, 0xA5, 0x3C),
        "second": (0x51, 0x72, 0x19, 0xE2),
    }

    class GpuModel(torch_mod.nn.Module):
        def __init__(self) -> None:
            nonlocal offset
            super().__init__()
            for tensor_name, (base_l, base_r, delta_l, delta_r) in patterns.items():
                base_raw = bytes([base_l]) * half + bytes([base_r]) * half
                delta_raw = bytes([delta_l]) * half + bytes([delta_r]) * half
                host = torch_mod.frombuffer(bytearray(base_raw), dtype=torch_mod.uint8).clone()
                parameter = torch_mod.nn.Parameter(host.to(device), requires_grad=False)
                self.register_parameter(tensor_name, parameter)
                base_values[tensor_name] = base_raw
                target_values[tensor_name] = bytes(
                    a ^ b for a, b in zip(base_raw, delta_raw)
                )

                base_root = f"{tensor_name}.base_root"
                target_root = f"{tensor_name}.target_root"
                base_left = f"{tensor_name}.base_left"
                base_right = f"{tensor_name}.base_right"
                delta_left = f"{tensor_name}.delta_left"
                delta_right = f"{tensor_name}.delta_right"
                xor_left = f"{tensor_name}.xor_left"
                xor_right = f"{tensor_name}.xor_right"

                nodes[base_root] = {
                    "op": "split", "shape": [TENSOR_BYTES], "dtype": "U8",
                    "itemsize": 1, "axis": 0, "midpoint": half,
                    "left": base_left, "right": base_right,
                }
                nodes[target_root] = {
                    "op": "split", "shape": [TENSOR_BYTES], "dtype": "U8",
                    "itemsize": 1, "axis": 0, "midpoint": half,
                    "left": xor_left, "right": xor_right,
                }

                _leaf(nodes, cache, base_left, base_raw[:half], offset)
                offset += half
                _leaf(nodes, cache, base_right, base_raw[half:], offset)
                offset += half
                _leaf(nodes, cache, delta_left, delta_raw[:half], offset)
                offset += half
                _leaf(nodes, cache, delta_right, delta_raw[half:], offset)
                offset += half

                nodes[xor_left] = {
                    "op": "xor", "shape": [half], "dtype": "U8", "itemsize": 1,
                    "base": base_left, "delta": delta_left,
                }
                nodes[xor_right] = {
                    "op": "xor", "shape": [half], "dtype": "U8", "itemsize": 1,
                    "base": base_right, "delta": delta_right,
                }
                tensors[tensor_name] = {
                    "shape": [TENSOR_BYTES],
                    "dtype": "U8",
                    "roots": {"base": base_root, "target": target_root},
                    "sha256": {
                        "base": sha256(base_raw),
                        "target": sha256(target_values[tensor_name]),
                    },
                }

    model = GpuModel()
    reader = SimpleNamespace(
        tensors=tensors,
        nodes=nodes,
        stats=defaultdict(int, {
            "node_visit_count": 0,
            "leaf_cache_hits": 0,
            "leaf_decode_count": 0,
            "decoded_raw_bytes": 0,
        }),
        _cache=cache,
        _footer_verified=True,
        data_offset=0,
    )
    return model, reader, base_values, target_values


def parameter_bytes(parameter: Any) -> bytes:
    return parameter.detach().contiguous().to(device="cpu").numpy().tobytes()


def install_base_tokens(w167: Any, model: Any, base_values: dict[str, bytes]) -> int:
    tokens: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        tokens[name] = {
            "sha256": sha256(base_values[name]),
            "data_ptr": int(parameter.data_ptr()),
            "version": int(parameter._version),
            "device": str(parameter.device),
        }
    w167._TRUSTED_RESIDENT = tokens
    return len(tokens)


def _restore_runtime_globals(w167: Any, saved: dict[str, Any]) -> None:
    w167._SCHEDULER = saved["scheduler"]
    w167._RUNTIME_CONFIG = saved["config"]
    w167._TRUSTED_RESIDENT = saved["tokens"]
    w167._apply_gpu_delta_to_parameter = saved["gpu_apply"]


def _save_runtime_globals(w167: Any) -> dict[str, Any]:
    return {
        "scheduler": w167._SCHEDULER,
        "config": w167._RUNTIME_CONFIG,
        "tokens": w167._TRUSTED_RESIDENT,
        "gpu_apply": w167._apply_gpu_delta_to_parameter,
    }


def _set_test_runtime(w167: Any) -> None:
    w167._SCHEDULER = None
    w167._RUNTIME_CONFIG = {
        "gpu_tile_mib": GPU_TILE_MIB,
        "gpu_reserve_mib": 384,
    }
    w167._TRUSTED_RESIDENT = {}


def run_gpu_commit_case(torch_mod: Any, w165: Any, w167: Any, device: Any) -> dict[str, Any]:
    saved = _save_runtime_globals(w167)
    try:
        _set_test_runtime(w167)
        model, reader, base_values, target_values = build_gpu_fixture(torch_mod, device)
        install_base_tokens(w167, model, base_values)
        torch_mod.cuda.synchronize(device)

        result = w167._adaptive_apply_version_to_model(
            torch_mod, model, reader, "base", "target",
            progress_every=0, decode_workers=1,
        )
        torch_mod.cuda.synchronize(device)

        gpu_tensors = int(result.get("gpu_xor_tensor_count", 0))
        kernel_count = int(result.get("gpu_xor_kernel_count", 0))
        tile_bytes = int(result.get("gpu_xor_tile_bytes", 0))
        if gpu_tensors != 2:
            raise ProbeFailure(f"Expected 2 real GPU XOR tensors, got {gpu_tensors}")
        if kernel_count < 4:
            raise ProbeFailure(f"Expected at least 4 tiled CUDA XOR kernels, got {kernel_count}")
        if not result.get("gpu_xor_enabled"):
            raise ProbeFailure("W16.7 reports that its CUDA tiled XOR path was not enabled")
        if model._rfs2_transaction_state != "ACTIVE_TARGET":
            raise ProbeFailure(f"Unexpected successful model state: {model._rfs2_transaction_state}")
        if result.get("model_transaction", {}).get("status") != "COMMITTED":
            raise ProbeFailure("W16.10-D-B01 did not report a committed model transaction")

        observed: dict[str, str] = {}
        for name, parameter in model.named_parameters():
            digest = sha256(parameter_bytes(parameter))
            observed[name] = digest
            if digest != sha256(target_values[name]):
                raise ProbeFailure(f"GPU Target bytes/hash mismatch for {name}")
            trusted, reason = w167._trusted_base_matches(
                parameter, name, sha256(target_values[name])
            )
            if not trusted:
                raise ProbeFailure(f"Target trust token is invalid for {name}: {reason}")

        return {
            "status": "PASS_GPU_TARGET_COMMIT",
            "gpu_xor_tensor_count": gpu_tensors,
            "gpu_xor_kernel_count": kernel_count,
            "gpu_xor_tile_bytes": tile_bytes,
            "gpu_xor_bytes": int(result.get("gpu_xor_bytes", 0)),
            "cpu_fallback_tensor_count": int(result.get("cpu_fallback_tensor_count", 0)),
            "model_state": model._rfs2_transaction_state,
            "target_sha256": {name: sha256(raw) for name, raw in target_values.items()},
            "observed_target_sha256": observed,
            "target_tokens_valid": True,
        }
    finally:
        _restore_runtime_globals(w167, saved)


def run_gpu_fault_rollback_case(
    torch_mod: Any, w165: Any, w167: Any, device: Any
) -> dict[str, Any]:
    saved = _save_runtime_globals(w167)
    true_gpu_apply = saved["gpu_apply"]
    completed: list[dict[str, Any]] = []
    caught: BaseException | None = None
    try:
        _set_test_runtime(w167)
        model, reader, base_values, target_values = build_gpu_fixture(torch_mod, device)
        install_base_tokens(w167, model, base_values)

        def inject_after_second_gpu_commit(*args: Any, **kwargs: Any) -> dict[str, Any]:
            item = true_gpu_apply(*args, **kwargs)
            completed.append({
                "tensor": str(item.get("tensor")),
                "gpu_xor_kernel_count": int(item.get("gpu_xor_kernel_count", 0)),
                "gpu_xor_bytes": int(item.get("gpu_xor_bytes", 0)),
                "target_sha256_verified": bool(item.get("target_sha256_verified_before_next_model_operation")),
            })
            if len(completed) == 2:
                raise InjectedGpuFault("W16_10_D_B01_INJECTED_AFTER_SECOND_GPU_TARGET_COMMIT")
            return item

        w167._apply_gpu_delta_to_parameter = inject_after_second_gpu_commit
        torch_mod.cuda.synchronize(device)
        try:
            w167._adaptive_apply_version_to_model(
                torch_mod, model, reader, "base", "target",
                progress_every=0, decode_workers=1,
            )
        except InjectedGpuFault as exc:
            caught = exc
        finally:
            # The transaction wrapper temporarily replaces this dispatch itself.
            # Restore the exact original after its own finally block has completed.
            w167._apply_gpu_delta_to_parameter = true_gpu_apply

        if caught is None:
            raise ProbeFailure("The post-second-GPU-commit injected fault did not fire")
        if getattr(caught, "rfs2_transaction_status", None) != "RESTORED_BASE":
            raise ProbeFailure(
                "The injected fault did not return with RESTORED_BASE status: "
                f"{getattr(caught, 'rfs2_transaction_status', None)!r}; error={caught}"
            )
        if len(completed) != 2 or [x["tensor"] for x in completed] != ["first", "second"]:
            raise ProbeFailure(f"Unexpected GPU commit order: {completed}")

        torch_mod.cuda.synchronize(device)
        observed_base: dict[str, str] = {}
        for name, parameter in model.named_parameters():
            digest = sha256(parameter_bytes(parameter))
            observed_base[name] = digest
            expected = sha256(base_values[name])
            if digest != expected:
                raise ProbeFailure(f"Base bytes/hash were not restored for {name}: {digest} != {expected}")
            trusted, reason = w167._trusted_base_matches(parameter, name, expected)
            if not trusted:
                raise ProbeFailure(f"Restored Base trust token is invalid for {name}: {reason}")

        transaction = getattr(model, "_rfs2_last_transaction", {})
        rollback_order = transaction.get("rollback_order", [])
        if rollback_order != ["second", "first"]:
            raise ProbeFailure(f"Unexpected reverse rollback order: {rollback_order}")
        if model._rfs2_transaction_state != "RESTORED_BASE":
            raise ProbeFailure(f"Model did not return to RESTORED_BASE: {model._rfs2_transaction_state}")
        if int(transaction.get("trust_tokens_restored", -1)) != 2:
            raise ProbeFailure(f"Expected 2 restored Base trust tokens: {transaction}")

        return {
            "status": "PASS_GPU_FAULT_ROLLBACK",
            "injected_fault": str(caught),
            "forward_gpu_commits": completed,
            "rollback_order": rollback_order,
            "model_state": model._rfs2_transaction_state,
            "restored_base_sha256": {name: sha256(raw) for name, raw in base_values.items()},
            "observed_base_sha256": observed_base,
            "all_base_parameters_exact": True,
            "restored_trust_token_count": int(transaction["trust_tokens_restored"]),
            "exception_transaction_status": getattr(caught, "rfs2_transaction_status", None),
        }
    finally:
        _restore_runtime_globals(w167, saved)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()

    root = Path(args.source_root).resolve()
    report_dir = Path(args.report_dir).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"w16_10_db01_gpu_integration_{stamp}.json"
    report: dict[str, Any] = {
        "stage": "W16.10-D-B01_GPU_MODEL_TRANSACTION_INTEGRATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "source_identity": {},
        "scope": {
            "real_cuda_parameter_storage": True,
            "real_w16_7_tiled_cuda_xor_apply": True,
            "real_w16_6_reverse_host_staged_recovery": True,
            "synthetic_in_memory_recursive_family_graph": True,
            "real_rfsrf_opened": False,
            "checkpoint_or_archive_modified": False,
            "production_source_modified": False,
            "w16_9_chunk_hash_overlay_exercised": False,
            "concurrent_inference_visibility_tested": False,
        },
        "tests": {},
    }
    exit_code = 1

    try:
        report["source_identity"] = verify_sources(root)
        sys.path.insert(0, str(root))
        import torch
        from rfs2 import w16_5_adaptive_delta_runtime as w165
        from rfs2 import w16_6_pinned_transfer_runtime as w166
        from rfs2 import w16_7_gpu_delta_runtime as w167

        if not torch.cuda.is_available():
            report["overall_status"] = "BLOCKED_CUDA_UNAVAILABLE"
            report["error"] = "torch.cuda.is_available() is false; GPU integration was not attempted."
            exit_code = 2
        else:
            device = torch.device("cuda:0")
            torch.cuda.init()
            properties = torch.cuda.get_device_properties(device)
            report["environment"] = {
                "python": sys.version.split()[0],
                "torch": str(torch.__version__),
                "torch_cuda_build": str(torch.version.cuda),
                "cuda_device": str(properties.name),
                "compute_capability": list(torch.cuda.get_device_capability(device)),
                "total_vram_bytes": int(properties.total_memory),
                "device": str(device),
            }
            if list(torch.cuda.get_device_capability(device)) < [7, 5]:
                raise ProbeFailure(
                    "This probe is pinned to the tested SM75+ W16.7 CUDA environment; "
                    f"device capability is {torch.cuda.get_device_capability(device)}"
                )

            report["tests"]["gpu_target_commit"] = run_gpu_commit_case(
                torch, w165, w167, device
            )
            report["tests"]["fault_after_second_gpu_commit"] = run_gpu_fault_rollback_case(
                torch, w165, w167, device
            )
            report["overall_status"] = "PASS_GPU_D_B01_TRANSACTION_INTEGRATION"
            exit_code = 0
    except Exception as exc:
        report["overall_status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        exit_code = 1
    finally:
        report["exit_code"] = exit_code
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"\nReport: {report_path}", flush=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
