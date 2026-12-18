#!/usr/bin/env python3
"""W16.10-D-B01 on-disk .rfsrf -> Reader -> GPU apply -> rollback integration.

Creates a temporary real Recursive Family archive with the production Writer,
opens it with the production Reader (footer + manifest validation), decodes
Delta leaves from disk through W16.7, and injects a fault after the second
GPU Target commit. The patched model-transaction wrapper must restore Base
through the real W16.6 reverse host-staged path.

No user archive/checkpoint or production source is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import traceback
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
GPU_TILE_MIB = 1
CACHE_BYTES = 0


class InjectedDiskGpuFault(RuntimeError):
    pass


class ProbeFailure(RuntimeError):
    pass


def sha(raw: bytes | memoryview) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sources(root: Path) -> dict[str, str]:
    actual: dict[str, str] = {}
    for relative, expected in EXPECTED.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required source is missing: {path}")
        got = sha(path.read_bytes())
        actual[relative] = got
        if got != expected:
            raise ProbeFailure(
                f"Source identity mismatch for {relative}: {got}; expected {expected}. "
                "No archive was created and no GPU test was run."
            )
    runtime_text = (root / "rfs2/w16_7_gpu_delta_runtime.py").read_text(encoding="utf-8")
    if PATCH_MARKER not in runtime_text:
        raise ProbeFailure("W16.7 model transaction patch marker is missing")
    return actual


def build_source_pairs(np: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Random Base + highly compressible periodic Delta forces XOR leaf selection."""
    rng = np.random.default_rng(20261218)
    base: dict[str, Any] = {}
    target: dict[str, Any] = {}
    for index, name in enumerate(("first", "second"), start=1):
        base_array = rng.integers(0, 256, size=(TENSOR_BYTES,), dtype=np.uint8)
        pattern = (np.arange(257, dtype=np.uint16) + 37 * index).astype(np.uint8)
        delta = np.resize(pattern, TENSOR_BYTES)
        target_array = np.bitwise_xor(base_array, delta)
        base[name] = np.ascontiguousarray(base_array)
        target[name] = np.ascontiguousarray(target_array)
    return base, target


def create_archive(archive_path: Path, np: Any, writer_cls: Any) -> dict[str, Any]:
    base, target = build_source_pairs(np)
    writer = writer_cls(
        archive_path,
        base_version="base",
        target_version="target",
        model_metadata={
            "architecture": "w16_10_d_b01_on_disk_probe",
            "test_only": True,
            "tensor_count": len(base),
        },
        leaf_bytes=LEAF_BYTES,
        deflate_level=1,
        overwrite=False,
        codec_search="sampled",
        sample_bytes=64 * 1024,
    )
    try:
        for name in ("first", "second"):
            writer.add_tensor_pair(name, base[name], target[name])
        build_report = writer.finalize()
    finally:
        if not writer._finalized:
            writer.close()

    if not archive_path.is_file():
        raise ProbeFailure("RFSRecursiveFamilyWriter did not create its archive")
    if int(build_report.get("target_xor_leaf_count", 0)) < 4:
        raise ProbeFailure(
            "Writer did not encode both test tensors as recursive XOR leaves; "
            f"target_xor_leaf_count={build_report.get('target_xor_leaf_count')}, "
            f"target_full_leaf_count={build_report.get('target_full_leaf_count')}"
        )
    if int(build_report.get("target_full_leaf_count", 0)) != 0:
        raise ProbeFailure(
            "Unexpected FULL leaves in this XOR-only fixture: "
            f"{build_report.get('target_full_leaf_count')}"
        )
    return {
        "base": base,
        "target": target,
        "writer": {
            "ok": bool(build_report.get("ok")),
            "archive_sha256": str(build_report.get("archive_sha256")),
            "file_bytes": int(build_report.get("file_bytes", 0)),
            "payload_bytes": int(build_report.get("payload_bytes", 0)),
            "tensor_count": int(build_report.get("tensor_count", 0)),
            "xor_node_count": int(build_report.get("xor_node_count", 0)),
            "split_node_count": int(build_report.get("split_node_count", 0)),
            "base_region_count": int(build_report.get("base_region_count", 0)),
            "target_xor_leaf_count": int(build_report.get("target_xor_leaf_count", 0)),
            "target_full_leaf_count": int(build_report.get("target_full_leaf_count", 0)),
            "family_payload_bytes": int(build_report.get("family_payload_bytes", 0)),
        },
    }


def make_model(torch_mod: Any, base: dict[str, Any], device: Any) -> Any:
    class ProbeModel(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name in ("first", "second"):
                tensor = torch_mod.from_numpy(base[name].copy()).to(device=device)
                self.register_parameter(
                    name,
                    torch_mod.nn.Parameter(tensor, requires_grad=False),
                )
    return ProbeModel()


def tensor_bytes(parameter: Any) -> bytes:
    return parameter.detach().contiguous().to(device="cpu").numpy().tobytes()


def install_base_tokens(w167: Any, model: Any, base: dict[str, Any]) -> None:
    tokens: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        tokens[name] = {
            "sha256": sha(memoryview(base[name]).cast("B")),
            "data_ptr": int(parameter.data_ptr()),
            "version": int(parameter._version),
            "device": str(parameter.device),
        }
    w167._TRUSTED_RESIDENT = tokens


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


def configure_runtime(w167: Any) -> None:
    w167._SCHEDULER = None
    w167._RUNTIME_CONFIG = {
        "gpu_tile_mib": GPU_TILE_MIB,
        "gpu_reserve_mib": 384,
    }
    w167._TRUSTED_RESIDENT = {}


def reader_open(reader_cls: Any, archive_path: Path) -> Any:
    reader = reader_cls(
        archive_path,
        verify_footer=True,
        cache_bytes=CACHE_BYTES,
    )
    if not bool(reader._footer_verified):
        reader.close()
        raise ProbeFailure("Reader did not record successful footer verification")
    if set(reader.versions) != {"base", "target"}:
        reader.close()
        raise ProbeFailure(f"Unexpected on-disk versions: {sorted(reader.versions)}")
    if set(reader.tensors) != {"first", "second"}:
        reader.close()
        raise ProbeFailure(f"Unexpected on-disk tensor names: {sorted(reader.tensors)}")
    return reader


def verify_reader_archive(reader: Any) -> dict[str, Any]:
    result = reader.verify_all()
    if not result.get("ok") or not result.get("footer_sha256_verified_on_open"):
        raise ProbeFailure(f"Reader.verify_all/footer verification did not pass: {result}")
    return {
        "ok": bool(result["ok"]),
        "footer_sha256_verified_on_open": bool(result["footer_sha256_verified_on_open"]),
        "versions": result["versions"],
        "node_count": int(result["node_count"]),
        "payload_bytes": int(result["payload_bytes"]),
        "reader_stats": dict(result["reader_stats"]),
    }


def run_disk_gpu_commit(torch_mod: Any, w167: Any, reader_cls: Any,
                        archive_path: Path, base: dict[str, Any],
                        target: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_runtime_globals(w167)
    try:
        configure_runtime(w167)
        reader = reader_open(reader_cls, archive_path)
        try:
            model = make_model(torch_mod, base, device)
            install_base_tokens(w167, model, base)
            torch_mod.cuda.synchronize(device)
            result = w167._adaptive_apply_version_to_model(
                torch_mod, model, reader, "base", "target",
                progress_every=0, decode_workers=1,
            )
            torch_mod.cuda.synchronize(device)

            if int(result.get("gpu_xor_tensor_count", 0)) != 2:
                raise ProbeFailure(
                    f"Expected both on-disk tensors to use GPU XOR: {result.get('gpu_xor_tensor_count')}"
                )
            if int(result.get("cpu_fallback_tensor_count", -1)) != 0:
                raise ProbeFailure("CPU fallback occurred in the on-disk Target commit test")
            if int(result.get("gpu_xor_kernel_count", 0)) < 4:
                raise ProbeFailure("Expected at least four CUDA XOR tile kernels")
            if int(result.get("delta_encoded_payload_bytes_read", 0)) <= 0:
                raise ProbeFailure("W16.7 reported no encoded Delta bytes read from the archive")
            if int(reader.stats.get("leaf_decode_count", 0)) <= 0:
                raise ProbeFailure("Actual Reader did not decode any leaves from disk")
            if model._rfs2_transaction_state != "ACTIVE_TARGET":
                raise ProbeFailure(f"Unexpected model state: {model._rfs2_transaction_state}")

            observed_target: dict[str, str] = {}
            for name, parameter in model.named_parameters():
                digest = sha(tensor_bytes(parameter))
                expected = sha(memoryview(target[name]).cast("B"))
                observed_target[name] = digest
                if digest != expected:
                    raise ProbeFailure(f"On-disk Target SHA mismatch for {name}: {digest} != {expected}")
                trusted, reason = w167._trusted_base_matches(parameter, name, expected)
                if not trusted:
                    raise ProbeFailure(f"Target resident token invalid for {name}: {reason}")

            disk_leaf_decode_count_before_verify_all = int(reader.stats.get("leaf_decode_count", 0))
            reader_verification = verify_reader_archive(reader)
            return {
                "status": "PASS_ON_DISK_GPU_TARGET_COMMIT",
                "archive_footer_verified": True,
                "reader_manifest_validated": True,
                "writer_target_xor_leaf_count": int(reader.manifest.get("build_stats", {}).get("target_xor_leaf_count", 0)),
                "gpu_xor_tensor_count": int(result.get("gpu_xor_tensor_count", 0)),
                "gpu_xor_kernel_count": int(result.get("gpu_xor_kernel_count", 0)),
                "gpu_xor_tile_bytes": int(result.get("gpu_xor_tile_bytes", 0)),
                "gpu_xor_bytes": int(result.get("gpu_xor_bytes", 0)),
                "cpu_fallback_tensor_count": int(result.get("cpu_fallback_tensor_count", 0)),
                "delta_encoded_payload_bytes_read": int(result.get("delta_encoded_payload_bytes_read", 0)),
                "disk_leaf_decode_count_before_verify_all": disk_leaf_decode_count_before_verify_all,
                "observed_target_sha256": observed_target,
                "expected_target_sha256": {name: sha(memoryview(target[name]).cast("B")) for name in target},
                "target_tokens_valid": True,
                "reader_verify_all": reader_verification,
                "model_state": model._rfs2_transaction_state,
            }
        finally:
            reader.close()
    finally:
        restore_runtime_globals(w167, saved)


def run_disk_gpu_fault_rollback(torch_mod: Any, w167: Any, reader_cls: Any,
                                archive_path: Path, base: dict[str, Any],
                                target: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_runtime_globals(w167)
    true_gpu_apply = saved["gpu_apply"]
    completed: list[dict[str, Any]] = []
    caught: BaseException | None = None
    try:
        configure_runtime(w167)
        reader = reader_open(reader_cls, archive_path)
        try:
            model = make_model(torch_mod, base, device)
            install_base_tokens(w167, model, base)

            def inject_after_second_disk_gpu_commit(*args: Any, **kwargs: Any) -> dict[str, Any]:
                item = true_gpu_apply(*args, **kwargs)
                completed.append({
                    "tensor": str(item.get("tensor")),
                    "gpu_xor_kernel_count": int(item.get("gpu_xor_kernel_count", 0)),
                    "gpu_xor_bytes": int(item.get("gpu_xor_bytes", 0)),
                    "target_sha256_verified": bool(item.get("target_sha256_verified_before_next_model_operation")),
                })
                if len(completed) == 2:
                    raise InjectedDiskGpuFault("W16_10_D_B01_ON_DISK_FAULT_AFTER_SECOND_GPU_TARGET_COMMIT")
                return item

            w167._apply_gpu_delta_to_parameter = inject_after_second_disk_gpu_commit
            torch_mod.cuda.synchronize(device)
            try:
                w167._adaptive_apply_version_to_model(
                    torch_mod, model, reader, "base", "target",
                    progress_every=0, decode_workers=1,
                )
            except InjectedDiskGpuFault as exc:
                caught = exc
            finally:
                w167._apply_gpu_delta_to_parameter = true_gpu_apply

            if caught is None:
                raise ProbeFailure("On-disk GPU fault injection did not fire")
            if getattr(caught, "rfs2_transaction_status", None) != "RESTORED_BASE":
                raise ProbeFailure(
                    "On-disk rollback did not mark the original exception RESTORED_BASE: "
                    f"{getattr(caught, 'rfs2_transaction_status', None)!r}; {caught}"
                )
            if [x["tensor"] for x in completed] != ["first", "second"]:
                raise ProbeFailure(f"Unexpected forward GPU apply order: {completed}")
            if any(not x["target_sha256_verified"] for x in completed):
                raise ProbeFailure("An injected GPU Target commit was not integrity-verified")

            torch_mod.cuda.synchronize(device)
            observed_base: dict[str, str] = {}
            for name, parameter in model.named_parameters():
                digest = sha(tensor_bytes(parameter))
                expected = sha(memoryview(base[name]).cast("B"))
                observed_base[name] = digest
                if digest != expected:
                    raise ProbeFailure(f"On-disk recovery Base SHA mismatch for {name}: {digest} != {expected}")
                trusted, reason = w167._trusted_base_matches(parameter, name, expected)
                if not trusted:
                    raise ProbeFailure(f"Restored Base trust token invalid for {name}: {reason}")

            transaction = getattr(model, "_rfs2_last_transaction", {})
            rollback_order = transaction.get("rollback_order", [])
            if rollback_order != ["second", "first"]:
                raise ProbeFailure(f"Unexpected on-disk reverse rollback order: {rollback_order}")
            if model._rfs2_transaction_state != "RESTORED_BASE":
                raise ProbeFailure(f"Unexpected on-disk model state: {model._rfs2_transaction_state}")
            if int(transaction.get("trust_tokens_restored", -1)) != 2:
                raise ProbeFailure(f"Expected two restored Base trust tokens: {transaction}")
            if int(reader.stats.get("leaf_decode_count", 0)) <= 0:
                raise ProbeFailure("Actual Reader did not decode disk leaves during apply/rollback")

            disk_leaf_decode_count_before_verify_all = int(reader.stats.get("leaf_decode_count", 0))
            reader_verification = verify_reader_archive(reader)
            return {
                "status": "PASS_ON_DISK_GPU_FAULT_ROLLBACK",
                "injected_fault": str(caught),
                "forward_gpu_commits": completed,
                "rollback_order": rollback_order,
                "restored_base_sha256": {name: sha(memoryview(base[name]).cast("B")) for name in base},
                "observed_base_sha256": observed_base,
                "all_base_parameters_exact": True,
                "restored_trust_token_count": int(transaction["trust_tokens_restored"]),
                "exception_transaction_status": getattr(caught, "rfs2_transaction_status", None),
                "model_state": model._rfs2_transaction_state,
                "reader_disk_leaf_decode_count_before_verify_all": disk_leaf_decode_count_before_verify_all,
                "reader_verify_all": reader_verification,
            }
        finally:
            reader.close()
    finally:
        w167._apply_gpu_delta_to_parameter = true_gpu_apply
        restore_runtime_globals(w167, saved)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()
    root = Path(args.source_root).resolve()
    report_dir = Path(args.report_dir).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"w16_10_db01_on_disk_rfsrf_{stamp}.json"

    report: dict[str, Any] = {
        "stage": "W16.10-D-B01_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "source_identity": {},
        "scope": {
            "production_writer_used": True,
            "production_reader_used": True,
            "real_rfsrf_file_created": False,
            "reader_footer_and_manifest_validated": False,
            "disk_leaf_decode_exercised": False,
            "real_cuda_parameter_storage": True,
            "real_w16_7_tiled_cuda_xor_apply": True,
            "real_w16_6_reverse_host_staged_recovery": True,
            "synthetic_tensor_payloads": True,
            "archive_is_temporary_and_deleted_after_run": True,
            "user_checkpoint_or_archive_modified": False,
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
        import numpy as np
        import torch
        from rfs2.recursive_family import RFSRecursiveFamilyReader, RFSRecursiveFamilyWriter
        from rfs2 import w16_7_gpu_delta_runtime as w167

        if not torch.cuda.is_available():
            report["overall_status"] = "BLOCKED_CUDA_UNAVAILABLE"
            report["error"] = "torch.cuda.is_available() is false; on-disk GPU test was not attempted."
            exit_code = 2
        else:
            device = torch.device("cuda:0")
            torch.cuda.init()
            properties = torch.cuda.get_device_properties(device)
            capability = list(torch.cuda.get_device_capability(device))
            report["environment"] = {
                "python": sys.version.split()[0],
                "numpy": str(np.__version__),
                "torch": str(torch.__version__),
                "torch_cuda_build": str(torch.version.cuda),
                "cuda_device": str(properties.name),
                "compute_capability": capability,
                "total_vram_bytes": int(properties.total_memory),
                "device": str(device),
            }
            if capability < [7, 5]:
                raise ProbeFailure(f"SM75+ required, actual capability is {capability}")

            with tempfile.TemporaryDirectory(prefix="rfs2_w16_10_db01_") as temporary:
                archive_path = Path(temporary) / "transaction_probe.rfsrf"
                built = create_archive(archive_path, np, RFSRecursiveFamilyWriter)
                report["archive"] = {
                    **built["writer"],
                    "file_sha256": file_sha(archive_path),
                    "file_bytes_on_disk": int(archive_path.stat().st_size),
                    "archive_path_scope": "temporary directory; deleted when probe exits",
                }
                report["scope"]["real_rfsrf_file_created"] = True

                # Open once before any parameter mutation to prove the production
                # Reader checks the on-disk footer and validates the real manifest.
                with reader_open(RFSRecursiveFamilyReader, archive_path) as reader:
                    report["reader_open"] = {
                        "footer_verified": bool(reader._footer_verified),
                        "tensor_names": sorted(reader.tensors),
                        "versions": sorted(reader.versions),
                        "node_count": len(reader.nodes),
                        "payload_bytes": int(reader.manifest["payload_bytes"]),
                        "cache_limit_bytes": int(reader.cache_limit),
                    }
                report["scope"]["reader_footer_and_manifest_validated"] = True

                report["tests"]["disk_gpu_target_commit"] = run_disk_gpu_commit(
                    torch, w167, RFSRecursiveFamilyReader,
                    archive_path, built["base"], built["target"], device,
                )
                report["scope"]["disk_leaf_decode_exercised"] = (
                    int(report["tests"]["disk_gpu_target_commit"]["delta_encoded_payload_bytes_read"]) > 0
                    and int(report["tests"]["disk_gpu_target_commit"]["disk_leaf_decode_count_before_verify_all"]) > 0
                )
                report["tests"]["disk_gpu_fault_rollback"] = run_disk_gpu_fault_rollback(
                    torch, w167, RFSRecursiveFamilyReader,
                    archive_path, built["base"], built["target"], device,
                )
                report["scope"]["disk_leaf_decode_exercised"] = bool(
                    report["scope"]["disk_leaf_decode_exercised"]
                    and report["tests"]["disk_gpu_fault_rollback"]["reader_disk_leaf_decode_count_before_verify_all"] > 0
                )
                if not report["scope"]["disk_leaf_decode_exercised"]:
                    raise ProbeFailure("The on-disk Reader leaf decode path was not exercised")

                if report["tests"]["disk_gpu_target_commit"]["status"] != "PASS_ON_DISK_GPU_TARGET_COMMIT":
                    raise ProbeFailure("On-disk GPU Target commit subtest failed")
                if report["tests"]["disk_gpu_fault_rollback"]["status"] != "PASS_ON_DISK_GPU_FAULT_ROLLBACK":
                    raise ProbeFailure("On-disk GPU rollback subtest failed")

            report["overall_status"] = "PASS_ON_DISK_RFSRF_GPU_TRANSACTION_INTEGRATION"
            exit_code = 0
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
