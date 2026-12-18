#!/usr/bin/env python3
"""W16.10-D-C: on-disk Reader corruption/I/O + GPU worker-fault probes.

D01/D02/D03/D07 exercise isolated copies of a temporary archive created by the
production RFSRecursiveFamilyWriter. D08 injects a real decoder-worker exception
during an on-disk W16.7 CUDA switch; the patched model transaction must restore
the already committed first parameter through W16.6.

No user checkpoint/archive or production source is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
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


class ProbeFailure(RuntimeError):
    pass


class InjectedWorkerFault(RuntimeError):
    pass


def sha(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_sources(root: Path) -> dict[str, str]:
    actual: dict[str, str] = {}
    for relative, expected in EXPECTED.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        got = sha(path.read_bytes())
        actual[relative] = got
        if got != expected:
            raise ProbeFailure(
                f"Source identity mismatch for {relative}: {got}; expected {expected}. No tests were executed."
            )
    # recursive_family.py is not a tracked standalone source in the archived
    # repository snapshot. Record its exact local identity and validate its API,
    # but do not fabricate an expected hash.
    reader_source = root / "rfs2/recursive_family.py"
    if not reader_source.is_file():
        raise FileNotFoundError(reader_source)
    actual["rfs2/recursive_family.py"] = sha(reader_source.read_bytes())
    runtime = (root / "rfs2/w16_7_gpu_delta_runtime.py").read_text(encoding="utf-8")
    if PATCH_MARKER not in runtime:
        raise ProbeFailure("W16.7 transaction patch marker is missing")
    return actual


def build_pairs(np: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(20261218)
    base: dict[str, Any] = {}
    target: dict[str, Any] = {}
    for index, name in enumerate(("first", "second"), start=1):
        base_array = rng.integers(0, 256, size=(TENSOR_BYTES,), dtype=np.uint8)
        pattern = (np.arange(257, dtype=np.uint16) + 37 * index).astype(np.uint8)
        delta = np.resize(pattern, TENSOR_BYTES)
        base[name] = np.ascontiguousarray(base_array)
        target[name] = np.ascontiguousarray(np.bitwise_xor(base_array, delta))
    return base, target


def create_archive(path: Path, np: Any, writer_cls: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    base, target = build_pairs(np)
    writer = writer_cls(
        path,
        base_version="base",
        target_version="target",
        model_metadata={"architecture": "w16_10_d_reader_fault_probe", "test_only": True},
        leaf_bytes=LEAF_BYTES,
        deflate_level=1,
        overwrite=False,
        codec_search="sampled",
        sample_bytes=64 * 1024,
    )
    try:
        for name in ("first", "second"):
            writer.add_tensor_pair(name, base[name], target[name])
        report = writer.finalize()
    finally:
        if not writer._finalized:
            writer.close()
    if int(report.get("target_xor_leaf_count", 0)) < 4 or int(report.get("target_full_leaf_count", 0)) != 0:
        raise ProbeFailure(
            "Writer fixture must contain at least 4 XOR leaves and zero FULL leaves; "
            f"stats={report}"
        )
    return base, target, report


def target_delta_leaf_ids(nodes: dict[str, dict[str, Any]], root: str) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in seen:
            return
        seen.add(node_id)
        node = nodes[node_id]
        op = node["op"]
        if op == "split":
            visit(node["left"])
            visit(node["right"])
        elif op == "xor":
            result.append(node["delta"])
        elif op == "ref":
            visit(node["target"])
        elif op != "leaf":
            raise ProbeFailure(f"Unexpected node op in target traversal: {op}")

    visit(root)
    return result


def parse_archive(data: bytes | bytearray, reader_module: Any) -> tuple[int, int, dict[str, Any], int]:
    magic, manifest_size = reader_module.HEADER.unpack_from(data, 0)
    if magic != reader_module.MAGIC:
        raise ProbeFailure("Unexpected archive magic in fixture")
    manifest_start = reader_module.HEADER.size
    manifest_end = manifest_start + int(manifest_size)
    manifest = json.loads(bytes(data[manifest_start:manifest_end]).decode("utf-8"))
    footer_start = len(data) - reader_module.FOOTER_SIZE
    if manifest_end > footer_start:
        raise ProbeFailure("Manifest exceeds archive payload area")
    return manifest_start, manifest_end, manifest, footer_start


def reseal_footer(data: bytearray, reader_module: Any) -> None:
    footer_start = len(data) - reader_module.FOOTER_SIZE
    digest = hashlib.sha256(memoryview(data)[:footer_start]).digest()
    data[footer_start:] = digest


def write_bytes(path: Path, data: bytes | bytearray) -> None:
    path.write_bytes(bytes(data))


def find_delta_leaf(manifest: dict[str, Any], tensor_name: str) -> tuple[str, dict[str, Any]]:
    tensor = next(item for item in manifest["tensors"] if item["name"] == tensor_name)
    ids = target_delta_leaf_ids(manifest["nodes"], tensor["roots"]["target"])
    if not ids:
        raise ProbeFailure(f"No target Delta leaves found for {tensor_name}")
    node_id = ids[0]
    node = manifest["nodes"][node_id]
    if node.get("op") != "leaf":
        raise ProbeFailure(f"Target delta edge did not resolve to leaf: {node_id}")
    return node_id, node


def run_d01_footer_corruption(archive: Path, temp: Path, reader_cls: Any, reader_module: Any) -> dict[str, Any]:
    copy_path = temp / "d01_footer_corrupt.rfsrf"
    data = bytearray(archive.read_bytes())
    footer_start = len(data) - reader_module.FOOTER_SIZE
    data[footer_start] ^= 0x01
    write_bytes(copy_path, data)
    try:
        reader_cls(copy_path, verify_footer=True, cache_bytes=0)
    except Exception as exc:
        return {
            "status": "PASS_D01_FOOTER_CORRUPTION_REJECTED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "source_archive_unchanged": True,
        }
    raise ProbeFailure("D01 corrupted footer was unexpectedly accepted")


def run_d02_payload_corruption(archive: Path, temp: Path, reader_cls: Any,
                               reader_module: Any, tensor_name: str) -> dict[str, Any]:
    copy_path = temp / "d02_payload_corrupt_resealed.rfsrf"
    data = bytearray(archive.read_bytes())
    _manifest_start, manifest_end, manifest, footer_start = parse_archive(data, reader_module)
    node_id, node = find_delta_leaf(manifest, tensor_name)
    payload_start = manifest_end
    payload_offset = payload_start + int(node["offset"])
    if payload_offset >= footer_start:
        raise ProbeFailure("D02 selected leaf payload lies outside payload bounds")
    data[payload_offset] ^= 0x01
    reseal_footer(data, reader_module)
    write_bytes(copy_path, data)

    reader = reader_cls(copy_path, verify_footer=True, cache_bytes=0)
    try:
        if not reader._footer_verified:
            raise ProbeFailure("D02 resealed archive footer did not verify")
        try:
            reader._decode_leaf(node_id, reader.nodes[node_id])
        except Exception as exc:
            return {
                "status": "PASS_D02_LEAF_PAYLOAD_CORRUPTION_REJECTED",
                "node_id": node_id,
                "tensor": tensor_name,
                "footer_resealed": True,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        raise ProbeFailure(f"D02 corrupted payload leaf {node_id} was unexpectedly decoded")
    finally:
        reader.close()


def run_d03_descriptor_corruption(archive: Path, temp: Path, reader_cls: Any,
                                  reader_module: Any, tensor_name: str) -> dict[str, Any]:
    copy_path = temp / "d03_descriptor_corrupt_resealed.rfsrf"
    data = bytearray(archive.read_bytes())
    manifest_start, manifest_end, manifest, footer_start = parse_archive(data, reader_module)
    node_id, node = find_delta_leaf(manifest, tensor_name)
    original_hash = str(node["raw_sha256"])
    replacement = ("0" if original_hash[0] != "0" else "1") + original_hash[1:]
    node["raw_sha256"] = replacement
    manifest_bytes = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    original_manifest_size = manifest_end - manifest_start
    if len(manifest_bytes) != original_manifest_size:
        raise ProbeFailure("D03 same-length manifest mutation changed manifest size")
    data[manifest_start:manifest_end] = manifest_bytes
    reseal_footer(data, reader_module)
    write_bytes(copy_path, data)

    reader = reader_cls(copy_path, verify_footer=True, cache_bytes=0)
    try:
        try:
            reader._decode_leaf(node_id, reader.nodes[node_id])
        except Exception as exc:
            return {
                "status": "PASS_D03_LEAF_SHA_DESCRIPTOR_REJECTED",
                "node_id": node_id,
                "tensor": tensor_name,
                "footer_resealed": True,
                "manifest_opened": True,
                "original_raw_sha256": original_hash,
                "tampered_raw_sha256": replacement,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        raise ProbeFailure(f"D03 wrong raw SHA descriptor for {node_id} was unexpectedly accepted")
    finally:
        reader.close()


class ShortReadProxy:
    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.injected = False

    @property
    def closed(self) -> bool:
        return bool(self.raw.closed)

    def seek(self, *args: Any, **kwargs: Any) -> Any:
        return self.raw.seek(*args, **kwargs)

    def read(self, size: int = -1) -> bytes:
        if not self.injected and size > 1:
            self.injected = True
            return self.raw.read(size - 1)
        return self.raw.read(size)

    def close(self) -> None:
        self.raw.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)


def run_d07_short_read(archive: Path, temp: Path, reader_cls: Any,
                       reader_module: Any) -> dict[str, Any]:
    reader = reader_cls(archive, verify_footer=True, cache_bytes=0)
    proxy = ShortReadProxy(reader._file)
    reader._file = proxy
    node_id, node = next(
        (node_id, node) for node_id, node in reader.nodes.items()
        if node.get("op") == "leaf" and int(node.get("stored_size", 0)) > 1
    )
    try:
        try:
            reader._decode_leaf(node_id, node)
        except Exception as exc:
            reader.close()
            return {
                "status": "PASS_D07_SHORT_READ_ABORT",
                "node_id": node_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "short_read_injected": proxy.injected,
                "reader_closed_after_abort": proxy.closed,
            }
        raise ProbeFailure("D07 short read was unexpectedly accepted")
    finally:
        reader.close()


def model_from_base(torch_mod: Any, base: dict[str, Any], device: Any) -> Any:
    class ProbeModel(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name in ("first", "second"):
                value = torch_mod.from_numpy(base[name].copy()).to(device=device)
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


def save_globals(w167: Any) -> dict[str, Any]:
    return {
        "scheduler": w167._SCHEDULER,
        "config": w167._RUNTIME_CONFIG,
        "tokens": w167._TRUSTED_RESIDENT,
        "gpu_apply": w167._apply_gpu_delta_to_parameter,
    }


def restore_globals(w167: Any, saved: dict[str, Any]) -> None:
    w167._SCHEDULER = saved["scheduler"]
    w167._RUNTIME_CONFIG = saved["config"]
    w167._TRUSTED_RESIDENT = saved["tokens"]
    w167._apply_gpu_delta_to_parameter = saved["gpu_apply"]


def run_d08_worker_fault(torch_mod: Any, np: Any, w165: Any, w167: Any,
                         reader_cls: Any, archive: Path,
                         base: dict[str, Any], device: Any) -> dict[str, Any]:
    saved = save_globals(w167)
    reader = reader_cls(archive, verify_footer=True, cache_bytes=0)
    original_decoder = w165._decode_encoded_leaf
    original_gpu_apply = w167._apply_gpu_delta_to_parameter
    lock = threading.Lock()
    counters = {"active": 0, "started": 0, "finished": 0}
    completed_gpu_commits: list[str] = []

    second_descriptor = reader.tensors["second"]
    second_root = second_descriptor["roots"]["target"]
    second_delta_ids = set(target_delta_leaf_ids(reader.nodes, second_root))
    failing_node_object_ids = {id(reader.nodes[node_id]) for node_id in second_delta_ids}

    def tracked_decoder(encoded: bytes, node: dict[str, Any],
                        shape: tuple[int, ...], itemsize: int) -> bytes:
        with lock:
            counters["active"] += 1
            counters["started"] += 1
        try:
            if id(node) in failing_node_object_ids:
                raise InjectedWorkerFault("W16_10_D08_INJECTED_DELTA_DECODE_WORKER_FAILURE")
            return original_decoder(encoded, node, shape, itemsize)
        finally:
            with lock:
                counters["active"] -= 1
                counters["finished"] += 1

    def track_successful_gpu_apply(*args: Any, **kwargs: Any) -> dict[str, Any]:
        item = original_gpu_apply(*args, **kwargs)
        completed_gpu_commits.append(str(item.get("tensor")))
        return item

    try:
        w167._SCHEDULER = None
        w167._RUNTIME_CONFIG = {
            "gpu_tile_mib": GPU_TILE_MIB,
            "gpu_reserve_mib": 384,
        }
        model = model_from_base(torch_mod, base, device)
        install_base_tokens(w167, model, base)
        w165._decode_encoded_leaf = tracked_decoder
        w167._apply_gpu_delta_to_parameter = track_successful_gpu_apply

        caught: BaseException | None = None
        try:
            w167._adaptive_apply_version_to_model(
                torch_mod, model, reader, "base", "target",
                progress_every=0, decode_workers=1,
            )
        except InjectedWorkerFault as exc:
            caught = exc

        torch_mod.cuda.synchronize(device)
        if caught is None:
            raise ProbeFailure("D08 injected worker exception did not propagate")
        if getattr(caught, "rfs2_transaction_status", None) != "RESTORED_BASE":
            raise ProbeFailure(
                "D08 transaction did not restore Base: "
                f"status={getattr(caught, 'rfs2_transaction_status', None)!r}; error={caught}"
            )
        if completed_gpu_commits != ["first"]:
            raise ProbeFailure(f"D08 expected only first GPU parameter to commit before worker fault: {completed_gpu_commits}")
        if counters["active"] != 0 or counters["started"] != counters["finished"]:
            raise ProbeFailure(f"D08 decode workers were not fully drained after abort: {counters}")

        observed_base: dict[str, str] = {}
        for name, parameter in model.named_parameters():
            actual = parameter.detach().contiguous().to(device="cpu").numpy().tobytes()
            actual_hash = sha(actual)
            expected_hash = sha(memoryview(base[name]).cast("B"))
            observed_base[name] = actual_hash
            if actual_hash != expected_hash:
                raise ProbeFailure(f"D08 Base restoration failed for {name}: {actual_hash} != {expected_hash}")
            trusted, reason = w167._trusted_base_matches(parameter, name, expected_hash)
            if not trusted:
                raise ProbeFailure(f"D08 restored Base token invalid for {name}: {reason}")

        transaction = getattr(model, "_rfs2_last_transaction", {})
        if transaction.get("rollback_order") != ["second", "first"]:
            raise ProbeFailure(f"D08 unexpected rollback order: {transaction.get('rollback_order')}")
        if model._rfs2_transaction_state != "RESTORED_BASE":
            raise ProbeFailure(f"D08 unexpected model state: {model._rfs2_transaction_state}")

        verify_report = reader.verify_all()
        if not verify_report.get("ok"):
            raise ProbeFailure(f"D08 original archive failed verify_all after fault: {verify_report}")
        return {
            "status": "PASS_D08_WORKER_EXCEPTION_ROLLBACK",
            "injected_exception": str(caught),
            "successful_gpu_commits_before_fault": completed_gpu_commits,
            "worker_counters_after_abort": dict(counters),
            "rollback_order": transaction.get("rollback_order"),
            "parameter_states": transaction.get("parameter_states"),
            "observed_base_sha256": observed_base,
            "all_base_parameters_exact": True,
            "restored_trust_token_count": int(transaction.get("trust_tokens_restored", 0)),
            "model_state": model._rfs2_transaction_state,
            "reader_verify_all": verify_report,
        }
    finally:
        w165._decode_encoded_leaf = original_decoder
        restore_globals(w167, saved)
        reader.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()
    root = Path(args.source_root).resolve()
    report_dir = Path(args.report_dir).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"w16_10_d_reader_worker_faults_{stamp}.json"
    report: dict[str, Any] = {
        "stage": "W16.10-D_D01_D02_D03_D07_D08_FAULT_PROBES",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "source_identity": {},
        "scope": {
            "production_writer_used": True,
            "production_reader_used": True,
            "real_temporary_rfsrf_created": False,
            "corruption_tests_use_isolated_copies": True,
            "real_cuda_worker_fault_path": False,
            "real_w16_7_gpu_apply": True,
            "real_w16_6_reverse_recovery": True,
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
        from rfs2 import w16_7_gpu_delta_runtime as w167

        with tempfile.TemporaryDirectory(prefix="rfs2_w16_10_d_faults_") as temporary:
            temp = Path(temporary)
            archive = temp / "fault_matrix_source.rfsrf"
            base, target, build = create_archive(archive, np, rf.RFSRecursiveFamilyWriter)
            report["archive"] = {
                "sha256": file_sha(archive),
                "file_bytes": int(archive.stat().st_size),
                "target_xor_leaf_count": int(build.get("target_xor_leaf_count", 0)),
                "target_full_leaf_count": int(build.get("target_full_leaf_count", 0)),
                "temporary_only": True,
            }
            report["scope"]["real_temporary_rfsrf_created"] = True
            source_archive_sha = file_sha(archive)

            report["tests"]["D01_footer_corruption"] = run_d01_footer_corruption(
                archive, temp, rf.RFSRecursiveFamilyReader, rf
            )
            report["tests"]["D02_leaf_payload_corruption"] = run_d02_payload_corruption(
                archive, temp, rf.RFSRecursiveFamilyReader, rf, "first"
            )
            report["tests"]["D03_leaf_sha_descriptor_corruption"] = run_d03_descriptor_corruption(
                archive, temp, rf.RFSRecursiveFamilyReader, rf, "second"
            )
            report["tests"]["D07_short_read"] = run_d07_short_read(
                archive, temp, rf.RFSRecursiveFamilyReader, rf
            )
            if file_sha(archive) != source_archive_sha:
                raise ProbeFailure("The pristine source archive changed during corruption probes")

            if not torch.cuda.is_available():
                report["tests"]["D08_worker_exception"] = {
                    "status": "BLOCKED_CUDA_UNAVAILABLE",
                    "reason": "CUDA unavailable; GPU worker-fault rollback not attempted",
                }
                report["overall_status"] = "PARTIAL_CPU_READER_FAULTS_GPU_BLOCKED"
                exit_code = 2
            else:
                device = torch.device("cuda:0")
                torch.cuda.init()
                capability = list(torch.cuda.get_device_capability(device))
                properties = torch.cuda.get_device_properties(device)
                report["environment"] = {
                    "python": sys.version.split()[0],
                    "numpy": str(np.__version__),
                    "torch": str(torch.__version__),
                    "torch_cuda_build": str(torch.version.cuda),
                    "cuda_device": str(properties.name),
                    "compute_capability": capability,
                    "total_vram_bytes": int(properties.total_memory),
                }
                if capability < [7, 5]:
                    raise ProbeFailure(f"SM75+ required, found {capability}")
                report["scope"]["real_cuda_worker_fault_path"] = True
                report["tests"]["D08_worker_exception"] = run_d08_worker_fault(
                    torch, np, w165, w167, rf.RFSRecursiveFamilyReader,
                    archive, base, device,
                )
                statuses = [value["status"] for value in report["tests"].values()]
                expected = {
                    "PASS_D01_FOOTER_CORRUPTION_REJECTED",
                    "PASS_D02_LEAF_PAYLOAD_CORRUPTION_REJECTED",
                    "PASS_D03_LEAF_SHA_DESCRIPTOR_REJECTED",
                    "PASS_D07_SHORT_READ_ABORT",
                    "PASS_D08_WORKER_EXCEPTION_ROLLBACK",
                }
                if set(statuses) != expected:
                    raise ProbeFailure(f"Unexpected fault-matrix statuses: {statuses}")
                report["overall_status"] = "PASS_D01_D02_D03_D07_D08"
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
