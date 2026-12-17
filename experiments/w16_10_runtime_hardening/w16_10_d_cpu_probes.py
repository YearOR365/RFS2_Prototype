from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class InjectedFault(RuntimeError):
    pass


class FakeReader:
    def __init__(self, model: Any) -> None:
        self.tensors = {
            name: {
                "shape": list(parameter.shape),
                "sha256": {"base": "b" * 64, "target": "t" * 64},
            }
            for name, parameter in model.named_parameters()
        }
        self.stats: dict[str, int] = {}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_manifest(modules: list[Any]) -> list[dict[str, str]]:
    result = []
    for module in modules:
        path = Path(module.__file__).resolve()
        result.append({
            "module": module.__name__,
            "path": str(path),
            "sha256": _sha256_file(path),
        })
    return result


def run_partial_model_probe(torch: Any, w165: Any, w167: Any) -> dict[str, Any]:
    class TwoParameterModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            self.second = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32))

    model = TwoParameterModel()
    reader = FakeReader(model)
    original_scheduler = w167._SCHEDULER
    original_trusted = w167._TRUSTED_RESIDENT
    original_config = w167._RUNTIME_CONFIG
    w167._SCHEDULER = None
    w167._TRUSTED_RESIDENT = {}
    w167._RUNTIME_CONFIG = {}

    counts = {
        "xor_leaf_apply_count": 0,
        "full_leaf_apply_count": 1,
        "ref_payload_read_count": 0,
        "unique_delta_leaf_count": 0,
    }
    calls: list[str] = []

    def fake_collect(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        return {}, dict(counts)

    def fake_host_apply(
        torch_mod: Any,
        parameter: Any,
        reader_arg: Any,
        tensor_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        calls.append(tensor_name)
        if tensor_name == "first":
            with torch_mod.no_grad():
                parameter.add_(10.0)
            return {
                "tensor": tensor_name,
                "identical_tensor_noop": False,
                "host_stage_peak_bytes": int(parameter.numel() * parameter.element_size()),
                "decode_max_pending_tasks": 0,
            }
        raise InjectedFault("D-B partial-update probe: injected failure on second parameter")

    caught: str | None = None
    try:
        from unittest.mock import patch

        with patch.object(w165, "_collect_target_leaf_groups", side_effect=fake_collect), \
             patch.object(w167.w166, "_apply_recursive_delta_to_parameter", side_effect=fake_host_apply):
            try:
                w167._adaptive_apply_version_to_model(
                    torch,
                    model,
                    reader,
                    "base",
                    "target",
                    progress_every=0,
                    decode_workers=1,
                )
            except InjectedFault as exc:
                caught = str(exc)
    finally:
        w167._SCHEDULER = original_scheduler
        w167._TRUSTED_RESIDENT = original_trusted
        w167._RUNTIME_CONFIG = original_config

    first = model.first.detach().cpu().tolist()
    second = model.second.detach().cpu().tolist()
    reproduced = (
        caught is not None
        and calls == ["first", "second"]
        and first == [11.0, 12.0]
        and second == [3.0, 4.0]
    )
    return {
        "probe": "D-B-01-multi-parameter-partial-update",
        "status": "REPRODUCED_KNOWN_GAP" if reproduced else "NOT_REPRODUCED",
        "expected": "first parameter remains updated after second parameter fails; second remains Base",
        "calls": calls,
        "exception": caught,
        "first_parameter_after_failure": first,
        "second_parameter_after_failure": second,
        "whole_model_rollback_present": False if reproduced else None,
        "interpretation": (
            "The W16.7 orchestration loop commits parameters one at a time. An exception on a later "
            "parameter does not roll back an earlier successful per-parameter update. This probe uses "
            "synthetic CPU parameters and a mocked W16.6 per-parameter apply boundary."
        ),
    }


def run_d13_post_apply_probe(torch: Any, w167: Any, w168: Any, w169: Any) -> dict[str, Any]:
    # uint8 is intentional: this probe models resident packed bytes, not a trainable parameter.
    # torch.nn.Parameter defaults to requires_grad=True, which is invalid for integer tensors.
    parameter = torch.nn.Parameter(
        torch.zeros(8, dtype=torch.uint8),
        requires_grad=False,
    )
    original_apply = w168._apply_gpu_delta_provenance
    original_trusted = w167._TRUSTED_RESIDENT
    original_metrics = w169._HASH_METRICS
    original_active_name = w169._ACTIVE_TENSOR_NAME

    class FailOnMetricsRead(dict):
        def get(self, key: Any, default: Any = None) -> Any:
            raise InjectedFault(
                "D13 injected fault: post-apply integrity metrics lookup failed"
            )

    w167._TRUSTED_RESIDENT = {}
    w169._HASH_METRICS = FailOnMetricsRead()
    w169._ACTIVE_TENSOR_NAME = None

    def fake_w168_apply(
        torch_mod: Any,
        parameter_arg: Any,
        reader_arg: Any,
        tensor_name: str,
        base_version: str,
        target_version: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        with torch_mod.no_grad():
            parameter_arg.fill_(0x2A)
        w167._TRUSTED_RESIDENT[tensor_name] = {
            "sha256": "t" * 64,
            "data_ptr": int(parameter_arg.data_ptr()),
            "version": int(parameter_arg._version),
            "device": str(parameter_arg.device),
        }
        # The lower layer completed its hash step and recorded successful metrics.
        w169._HASH_METRICS[tensor_name] = {"matched": True, "chunk_count": 1}
        return {"tensor": tensor_name, "committed": True}

    old_tiled: Any = None
    caught: str | None = None
    token_is_target = False
    try:
        w168._apply_gpu_delta_provenance = fake_w168_apply
        _old_apply, old_tiled = w169._patch_hashing_apply()
        try:
            w168._apply_gpu_delta_provenance(
                torch,
                parameter,
                object(),
                "synthetic.weight",
                "base",
                "target",
            )
        except InjectedFault as exc:
            caught = str(exc)
            token = w167._TRUSTED_RESIDENT.get("synthetic.weight")
            token_is_target = bool(token and token.get("sha256") == "t" * 64)
    finally:
        w168._apply_gpu_delta_provenance = original_apply
        if old_tiled is not None:
            w168._apply_tiled_xor_ring = old_tiled
        w167._TRUSTED_RESIDENT = original_trusted
        w169._HASH_METRICS = original_metrics
        w169._ACTIVE_TENSOR_NAME = original_active_name

    parameter_after = parameter.detach().cpu().tolist()
    bytes_are_target = all(value == 0x2A for value in parameter_after)
    reproduced = caught is not None and token_is_target and bytes_are_target
    return {
        "probe": "D-B-02-D13-post-apply-before-wrapper-return",
        "status": "REPRODUCED_KNOWN_GAP" if reproduced else "NOT_REPRODUCED",
        "expected": "post-apply wrapper exception leaves Target bytes and Target trust token in place",
        "exception": caught,
        "parameter_bytes_after_failure": parameter_after,
        "target_trust_token_retained_after_failure": token_is_target,
        "interpretation": (
            "The W16.9 wrapper calls the lower apply function, then performs a separate metrics lookup. "
            "This deterministic seam models a fault at that boundary after W16.8 has completed its "
            "per-tensor update and installed the Target trust token. The wrapper's finally block clears "
            "the active tensor context but does not roll back that completed lower-layer update."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="W16.10-D CPU-only characterization probes; no model/archive/CUDA execution"
    )
    parser.add_argument(
        "--source-root",
        default=os.environ.get("RFS2_SOURCE_ROOT", str(Path(__file__).resolve().parents[2])),
        help="Directory containing the local rfs2 package (default: RFS2_SOURCE_ROOT or project root)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON report path (default: beside this script in results/)",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root).expanduser().resolve()
    if not (source_root / "rfs2" / "__init__.py").is_file():
        parser.error(
            f"Cannot find {source_root / 'rfs2' / '__init__.py'}. "
            "Set --source-root or RFS2_SOURCE_ROOT to the local source package root."
        )
    sys.path.insert(0, str(source_root))

    try:
        import torch
        from rfs2 import w16_5_adaptive_delta_runtime as w165
        from rfs2 import w16_7_gpu_delta_runtime as w167
        from rfs2 import w16_8_gpu_resident_runtime as w168
        from rfs2 import w16_9_gpu_integrity_runtime as w169
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "IMPORT_ERROR",
                    "source_root": str(source_root),
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    modules = [w165, w167, w168, w169]
    report = {
        "schema": "RFS2-W16.10-D-CPU-PROBES",
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "CHARACTERIZATION_ONLY_NOT_FAULT_MATRIX_PASS",
        "source_root": str(source_root),
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "source_files": _source_manifest(modules),
        "probes": [],
    }

    try:
        report["probes"].append(run_partial_model_probe(torch, w165, w167))
        report["probes"].append(run_d13_post_apply_probe(torch, w167, w168, w169))
    except Exception as exc:
        report["status"] = "HARNESS_ERROR"
        report["harness_exception"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 3

    reproduced = all(item["status"] == "REPRODUCED_KNOWN_GAP" for item in report["probes"])
    report["status"] = "REPRODUCED_KNOWN_GAPS_NOT_PASS" if reproduced else "INCOMPLETE"
    report["fault_matrix_pass"] = False
    report["production_runtime_changed"] = False
    report["archive_modified"] = False

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path(__file__).resolve().parent / "results" / "w16_10_d_cpu_probes.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output_path)
    report["report_path"] = str(output_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
