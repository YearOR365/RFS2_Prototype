#!/usr/bin/env python3
"""W16.10-D13 GPU integration seam test for the local RFS2 checkout.

Uses the real W16.7/W16.8/W16.9 modules and CUDA SHA-256 extension.
Only the archive reader and delta decoder boundary are synthetic; no .rfsrf
file is opened or modified. The test intentionally injects one failure after
W16.8 has installed the Target trust token, then verifies D13 GPU rollback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

EXPECTED = {
    "w16_7_gpu_delta_runtime.py": "c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea",
    "w16_8_gpu_resident_runtime.py": "1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea",
    "w16_9_gpu_integrity_runtime.py": "fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_source_identity(root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for filename, expected in EXPECTED.items():
        path = root / "rfs2" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required local source not found: {path}")
        actual = sha256_bytes(path.read_bytes())
        observed[filename] = actual
        if actual != expected:
            raise RuntimeError(
                f"Source identity mismatch for {filename}: {actual} != {expected}. "
                "Do not run against a different module snapshot."
            )
    return observed


def make_payload(byte_count: int) -> tuple[Any, Any, Any]:
    import numpy as np

    indices = np.arange(byte_count, dtype=np.uint32)
    base = ((indices * 37 + 19) % 256).astype(np.uint8)
    delta = ((indices * 13 + 101) % 256).astype(np.uint8)
    target = np.bitwise_xor(base, delta)
    return base, delta, target


class InjectedMetricsGetFault(dict):
    """Throw once on the outer wrapper's post-apply metrics lookup."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = True

    def get(self, key: Any, default: Any = None) -> Any:
        if self.armed:
            self.armed = False
            raise RuntimeError("D13_GPU_INJECTED_POST_APPLY_METRICS_GET")
        return super().get(key, default)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, help="RFS2_Prototype directory")
    parser.add_argument("--report", required=True, help="JSON report output path")
    args = parser.parse_args()

    root = Path(args.source_root).resolve()
    report_path = Path(args.report).resolve()
    report: dict[str, Any] = {
        "stage": "W16.10-D13_GPU_INTEGRATION_SEAM",
        "source_root": str(root),
        "source_identity": {},
        "cuda": {},
        "tests": {},
        "scope": {
            "real_modules": ["W16.7", "W16.8", "W16.9"],
            "real_cuda_operations": [
                "W16.8 tiled XOR ring",
                "W16.9 CUDA SHA-256 chunk verification",
                "W16.7 tiled GPU-to-pinned-host Base SHA-256 readback",
            ],
            "synthetic_boundary": [
                "RFS Reader metadata/footer flag",
                "delta decoder result (deterministic NumPy byte array)",
            ],
            "archive_opened_or_modified": False,
            "production_source_modified_by_test": False,
            "full_rfsrf_end_to_end": False,
        },
    }

    try:
        report["source_identity"] = check_source_identity(root)
        sys.path.insert(0, str(root))

        import numpy as np
        import torch
        from rfs2 import w16_7_gpu_delta_runtime as w167
        from rfs2 import w16_8_gpu_resident_runtime as w168
        from rfs2 import w16_9_gpu_integrity_runtime as w169

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False; GPU integration cannot run")
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        capability = tuple(torch.cuda.get_device_capability(device))
        report["cuda"] = {
            "available": True,
            "device": props.name,
            "capability": list(capability),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        }

        if capability != (7, 5):
            raise RuntimeError(
                f"Expected GTX 1650 SM75 (7.5), found capability {capability}"
            )

        toolchain = w169._cuda_toolchain_status()
        report["cuda"]["toolchain"] = toolchain
        extension = w169._load_cuda_sha256_backend()
        if extension is None:
            raise RuntimeError(
                "W16.9 CUDA SHA-256 backend could not be loaded: "
                + str(getattr(w169, "_EXTENSION_ERROR", None) or toolchain)
            )
        report["cuda"]["sha256_backend"] = "loaded_and_known_answer_test_passed"

        tile_bytes = 32 * 1024
        chunk_bytes = 16 * 1024
        byte_count = 12 * chunk_bytes + 123
        base, delta, target = make_payload(byte_count)
        base_raw = base.tobytes()
        delta_raw = delta.tobytes()
        target_raw = target.tobytes()
        base_sha = sha256_bytes(base_raw)
        target_sha = sha256_bytes(target_raw)

        # Test 1: actual W16.8 CUDA tiled XOR, Target check, reverse XOR, Base check.
        ring_resident = torch.from_numpy(base.copy()).to(device=device)
        ring_stream = torch.cuda.Stream(device=device)
        ring_device_tile = torch.empty(tile_bytes, dtype=torch.uint8, device=device)
        ring_stages = [
            torch.empty(tile_bytes, dtype=torch.uint8, device="cpu", pin_memory=True),
            torch.empty(tile_bytes, dtype=torch.uint8, device="cpu", pin_memory=True),
        ]
        ring_first = w168._apply_tiled_xor_ring(
            torch,
            ring_resident,
            delta.copy(),
            tile_bytes=tile_bytes,
            device_tile=ring_device_tile,
            host_stages=ring_stages,
            stream=ring_stream,
            use_cuda=True,
        )
        actual_target = ring_resident.detach().cpu().numpy().tobytes()
        if actual_target != target_raw:
            raise AssertionError("W16.8 CUDA tiled XOR did not produce exact Target bytes")
        ring_second = w168._apply_tiled_xor_ring(
            torch,
            ring_resident,
            delta.copy(),
            tile_bytes=tile_bytes,
            device_tile=ring_device_tile,
            host_stages=ring_stages,
            stream=ring_stream,
            use_cuda=True,
        )
        actual_base = ring_resident.detach().cpu().numpy().tobytes()
        if actual_base != base_raw:
            raise AssertionError("Second W16.8 CUDA XOR did not restore exact Base bytes")
        report["tests"]["cuda_tiled_xor_roundtrip"] = {
            "status": "PASS",
            "bytes": byte_count,
            "tile_bytes": tile_bytes,
            "forward_tiles": ring_first["tile_count"],
            "reverse_tiles": ring_second["tile_count"],
            "host_to_device_bytes_total": (
                ring_first["host_to_device_bytes"] + ring_second["host_to_device_bytes"]
            ),
            "device_to_host_bytes_reported_by_ring": 0,
            "verified_target_sha256_cpu_oracle": target_sha,
            "verified_base_sha256_cpu_oracle": base_sha,
        }

        # Build an in-memory target sidecar matching W16.9's real verifier schema.
        digest_blob = b"".join(
            hashlib.sha256(target_raw[start:start + chunk_bytes]).digest()
            for start in range(0, byte_count, chunk_bytes)
        )
        chunk_count = (byte_count + chunk_bytes - 1) // chunk_bytes
        tensor_name = "D13_GPU_SYNTHETIC_UINT8"
        old_extension = w169._EXTENSION
        old_extension_error = w169._EXTENSION_ERROR
        old_sidecar = w169._SIDECAR
        old_metrics = w169._HASH_METRICS
        old_active = w169._ACTIVE_TENSOR_NAME

        w169._SIDECAR = {
            "manifest": {
                "chunk_bytes": chunk_bytes,
                "tensors": {
                    tensor_name: {
                        "tensor_bytes": byte_count,
                        "chunk_count": chunk_count,
                        "digest_offset": 0,
                    }
                },
            },
            "digest_blob": digest_blob,
        }
        w169._EXTENSION = extension

        # Use the actual W16.8 lower implementation. Only the archive decoder
        # boundary is replaced by deterministic bytes; all following work is real.
        old_decode = w167._decode_delta_to_host

        def decode_stub(
            reader: Any, name: str, groups: dict[str, Any], itemsize: int,
            shape: tuple[int, ...], executor: Any, workers: int,
        ) -> tuple[Any, dict[str, Any]]:
            return delta.copy(), {
                "payload_read_seconds": 0.0,
                "decode_wall_seconds": 0.0,
                "encoded_payload_bytes_read": int(delta.nbytes),
                "unique_leaf_count": 1,
                "cache_hits": 0,
                "max_pending_decode_tasks": 1,
            }

        w167._decode_delta_to_host = decode_stub
        original_apply, original_tiled = w169._patch_hashing_apply()
        patched_apply = w168._apply_gpu_delta_provenance

        old_token = w167._TRUSTED_RESIDENT.get(tensor_name)

        def make_case() -> tuple[Any, Any]:
            parameter = torch.nn.Parameter(
                torch.from_numpy(base.copy()).to(device=device),
                requires_grad=False,
            )
            w167._TRUSTED_RESIDENT[tensor_name] = {
                "sha256": base_sha,
                "data_ptr": int(parameter.data_ptr()),
                "version": int(parameter._version),
                "device": str(parameter.device),
            }
            reader = SimpleNamespace(
                tensors={
                    tensor_name: {
                        "shape": [byte_count],
                        "dtype": "uint8",
                        "sha256": {"base": base_sha, "target": target_sha},
                    }
                },
                stats={},
                _footer_verified=True,
            )
            return parameter, reader

        counts = {
            "full_leaf_apply_count": 0,
            "ref_payload_read_count": 0,
            "unique_delta_leaf_count": 1,
            "xor_leaf_apply_count": 1,
        }

        def invoke(parameter: Any, reader: Any) -> dict[str, Any]:
            return patched_apply(
                torch,
                parameter,
                reader,
                tensor_name,
                "base",
                "target",
                groups={},
                counts=counts,
                executor=None,
                workers=1,
                device_tile=torch.empty(tile_bytes, dtype=torch.uint8, device=device),
                host_stage=torch.empty(
                    tile_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
                ),
                tile_bytes=tile_bytes,
                transfer_stream=torch.cuda.Stream(device=device),
            )

        try:
            # Test 2: successful GPU Target path through patched W16.9/D13 wrapper.
            w169._HASH_METRICS = {}
            parameter_ok, reader_ok = make_case()
            success_result = invoke(parameter_ok, reader_ok)
            success_bytes = parameter_ok.detach().cpu().numpy().tobytes()
            success_token = w167._TRUSTED_RESIDENT.get(tensor_name, {})
            if success_bytes != target_raw:
                raise AssertionError("Successful W16.9 GPU path did not retain Target bytes")
            if success_token.get("sha256") != target_sha:
                raise AssertionError("Successful W16.9 GPU path did not retain Target trust token")
            if not success_result.get("target_chunk_sha256_verified_after_gpu_xor"):
                raise AssertionError("W16.9 result did not report target chunk SHA-256 verification")
            report["tests"]["d13_gpu_successful_target_path"] = {
                "status": "PASS",
                "target_bytes_exact": True,
                "target_sha256": target_sha,
                "chunk_count": chunk_count,
                "target_trust_token_retained": True,
                "transient_metrics_cleared": tensor_name not in w169._HASH_METRICS,
            }

            # Test 3: inject a post-apply metrics lookup failure. D13 must run
            # actual GPU XOR again, hash restored Base via W16.7 tiled readback,
            # and restore the Base token only after that hash matches.
            w169._HASH_METRICS = InjectedMetricsGetFault()
            parameter_fault, reader_fault = make_case()
            injected_seen = False
            try:
                invoke(parameter_fault, reader_fault)
            except RuntimeError as exc:
                if "D13_GPU_INJECTED_POST_APPLY_METRICS_GET" not in str(exc):
                    raise
                injected_seen = True
            if not injected_seen:
                raise AssertionError("Expected post-apply metrics fault was not injected")

            rollback_bytes = parameter_fault.detach().cpu().numpy().tobytes()
            rollback_sha = sha256_bytes(rollback_bytes)
            restored_token = w167._TRUSTED_RESIDENT.get(tensor_name, {})
            trusted, trust_reason = w167._trusted_base_matches(
                parameter_fault, tensor_name, base_sha
            )
            metrics_cleared = tensor_name not in w169._HASH_METRICS
            active_cleared = w169._ACTIVE_TENSOR_NAME is None
            if rollback_bytes != base_raw or rollback_sha != base_sha:
                raise AssertionError("D13 GPU rollback did not restore exact Base bytes")
            if restored_token.get("sha256") != base_sha or not trusted:
                raise AssertionError(
                    f"D13 did not restore a valid Base trust token: {trust_reason}"
                )
            if not metrics_cleared or not active_cleared:
                raise AssertionError("D13 left transient metrics or active tensor context behind")
            report["tests"]["d13_gpu_post_apply_fault_rollback"] = {
                "status": "PASS",
                "injected_fault_seen": True,
                "target_was_verified_before_injected_fault": True,
                "rollback_bytes_exact": True,
                "base_sha256_after_gpu_rollback": rollback_sha,
                "base_trust_token_restored": True,
                "trusted_base_check": trust_reason,
                "transient_metrics_cleared": metrics_cleared,
                "active_tensor_context_cleared": active_cleared,
                "rollback_gpu_xor_and_base_readback": "executed_by_real_W16.8_and_W16.7",
            }
        finally:
            w167._decode_delta_to_host = old_decode
            w168._apply_gpu_delta_provenance = original_apply
            w168._apply_tiled_xor_ring = original_tiled
            if old_token is None:
                w167._TRUSTED_RESIDENT.pop(tensor_name, None)
            else:
                w167._TRUSTED_RESIDENT[tensor_name] = old_token
            w169._EXTENSION = old_extension
            w169._EXTENSION_ERROR = old_extension_error
            w169._SIDECAR = old_sidecar
            w169._HASH_METRICS = old_metrics
            w169._ACTIVE_TENSOR_NAME = old_active

        torch.cuda.synchronize(device)
        report["overall_status"] = "PASS_GPU_D13_INTEGRATION_SEAM"
        report["exit_code"] = 0
        return 0

    except Exception as exc:
        report["overall_status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["exit_code"] = 1
        return 1
    finally:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"\nReport: {report_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
