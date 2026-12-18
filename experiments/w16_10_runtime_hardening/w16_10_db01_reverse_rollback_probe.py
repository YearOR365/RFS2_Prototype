#!/usr/bin/env python3
"""D-B-01 reverse-graph rollback feasibility probe.

This is a CPU-only characterization probe. It imports the user's exact local
W16.5/W16.6/W16.7 modules, applies a synthetic two-parameter graph through the
real W16.7 orchestration and W16.6 per-parameter implementation, injects
faults, and exercises reverse application (Target -> Base).

It does NOT patch production sources or open/modify a real .rfsrf archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

EXPECTED = {
    "w16_5_adaptive_delta_runtime.py": "ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540",
    "w16_6_pinned_transfer_runtime.py": "e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44",
    "w16_7_gpu_delta_runtime.py": "c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea",
    "w16_8_gpu_resident_runtime.py": "1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea",
    "w16_9_gpu_integrity_runtime.py": "fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b",
}


class InjectedFault(RuntimeError):
    pass


class TinyModel:
    """Minimal nn.Module assembled after torch is imported."""

    def __new__(cls, torch_mod: Any, initial: dict[str, bytes]) -> Any:
        class _Model(torch_mod.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                for name, raw in initial.items():
                    tensor = torch_mod.tensor(list(raw), dtype=torch_mod.uint8)
                    self.register_parameter(
                        name,
                        torch_mod.nn.Parameter(tensor, requires_grad=False),
                    )
        return _Model()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify_sources(root: Path) -> dict[str, str]:
    actual: dict[str, str] = {}
    for filename, expected in EXPECTED.items():
        path = root / "rfs2" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing source file: {path}")
        got = sha(path.read_bytes())
        actual[filename] = got
        if got != expected:
            raise RuntimeError(
                f"Source SHA mismatch for {filename}: {got} != {expected}. "
                "No probe was run."
            )
    return actual


def leaf(node_id: str, raw: bytes, offset: int) -> tuple[str, dict[str, Any], bytes]:
    node = {
        "op": "leaf",
        "shape": [len(raw)],
        "dtype": "U8",
        "itemsize": 1,
        "offset": offset,
        "stored_size": len(raw),
    }
    return node_id, node, raw


def add_split_tensor(
    name: str,
    base_raw: bytes,
    delta_raw: bytes,
    nodes: dict[str, dict[str, Any]],
    cache: OrderedDict[str, bytes],
    offset_start: int,
) -> tuple[dict[str, Any], dict[str, str], int]:
    if len(base_raw) != 4 or len(delta_raw) != 4:
        raise ValueError("split fixture expects exactly four bytes")
    base_left, base_right = base_raw[:2], base_raw[2:]
    delta_left, delta_right = delta_raw[:2], delta_raw[2:]
    br, tr = f"{name}.base_root", f"{name}.target_root"
    bl, brr = f"{name}.base_left", f"{name}.base_right"
    dl, dr = f"{name}.delta_left", f"{name}.delta_right"
    xl, xr = f"{name}.xor_left", f"{name}.xor_right"

    nodes[br] = {
        "op": "split", "shape": [4], "dtype": "U8", "itemsize": 1,
        "axis": 0, "midpoint": 2, "left": bl, "right": brr,
    }
    nodes[tr] = {
        "op": "split", "shape": [4], "dtype": "U8", "itemsize": 1,
        "axis": 0, "midpoint": 2, "left": xl, "right": xr,
    }
    entries = [
        leaf(bl, base_left, offset_start),
        leaf(brr, base_right, offset_start + 2),
        leaf(dl, delta_left, offset_start + 4),
        leaf(dr, delta_right, offset_start + 6),
    ]
    for node_id, node, raw in entries:
        nodes[node_id] = node
        cache[node_id] = raw
    nodes[xl] = {
        "op": "xor", "shape": [2], "dtype": "U8", "itemsize": 1,
        "base": bl, "delta": dl,
    }
    nodes[xr] = {
        "op": "xor", "shape": [2], "dtype": "U8", "itemsize": 1,
        "base": brr, "delta": dr,
    }
    target_raw = bytes(a ^ b for a, b in zip(base_raw, delta_raw))
    tensor = {
        "shape": [4], "dtype": "U8",
        "roots": {"base": br, "target": tr},
        "sha256": {"base": sha(base_raw), "target": sha(target_raw)},
    }
    leaf_ids = {"base_left": bl, "base_right": brr}
    return tensor, leaf_ids, offset_start + 8


def add_root_leaf_tensor(
    name: str,
    base_raw: bytes,
    delta_raw: bytes,
    nodes: dict[str, dict[str, Any]],
    cache: OrderedDict[str, bytes],
    offset_start: int,
) -> tuple[dict[str, Any], dict[str, str], int]:
    if len(base_raw) != 2 or len(delta_raw) != 2:
        raise ValueError("root-leaf fixture expects exactly two bytes")
    br, tr = f"{name}.base_root", f"{name}.target_root"
    dl = f"{name}.delta"
    _, base_node, _ = leaf(br, base_raw, offset_start)
    _, delta_node, delta_bytes = leaf(dl, delta_raw, offset_start + 2)
    nodes[br] = base_node
    nodes[dl] = delta_node
    cache[br] = base_raw
    cache[dl] = delta_bytes
    nodes[tr] = {
        "op": "xor", "shape": [2], "dtype": "U8", "itemsize": 1,
        "base": br, "delta": dl,
    }
    target_raw = bytes(a ^ b for a, b in zip(base_raw, delta_raw))
    tensor = {
        "shape": [2], "dtype": "U8",
        "roots": {"base": br, "target": tr},
        "sha256": {"base": sha(base_raw), "target": sha(target_raw)},
    }
    return tensor, {"base_root": br}, offset_start + 4


def build_fixture(torch_mod: Any) -> tuple[Any, Any, dict[str, bytes], dict[str, dict[str, str]]]:
    nodes: dict[str, dict[str, Any]] = {}
    cache: OrderedDict[str, bytes] = OrderedDict()
    tensors: dict[str, Any] = {}
    base_values = {
        "first": bytes([1, 2, 3, 4]),
        "second": bytes([21, 22, 23, 24]),
        "small": bytes([41, 42]),
    }
    deltas = {
        "first": bytes([9, 8, 7, 6]),
        "second": bytes([5, 4, 3, 2]),
        "small": bytes([11, 12]),
    }
    leaf_ids: dict[str, dict[str, str]] = {}
    offset = 0
    for name in ("first", "second"):
        tensor, ids, offset = add_split_tensor(
            name, base_values[name], deltas[name], nodes, cache, offset
        )
        tensors[name] = tensor
        leaf_ids[name] = ids
    tensor, ids, offset = add_root_leaf_tensor(
        "small", base_values["small"], deltas["small"], nodes, cache, offset
    )
    tensors["small"] = tensor
    leaf_ids["small"] = ids

    model = TinyModel(torch_mod, base_values)
    reader = SimpleNamespace(
        tensors=tensors,
        nodes=nodes,
        stats={
            "node_visit_count": 0,
            "leaf_cache_hits": 0,
            "leaf_decode_count": 0,
            "decoded_raw_bytes": 0,
        },
        _cache=cache,
        _footer_verified=True,
    )
    return model, reader, base_values, leaf_ids


def set_base_tokens(w167: Any, model: Any, base_values: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    tokens: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        token = {
            "sha256": sha(base_values[name]),
            "data_ptr": int(parameter.data_ptr()),
            "version": int(parameter._version),
            "device": str(parameter.device),
        }
        tokens[name] = dict(token)
    w167._TRUSTED_RESIDENT = {name: dict(token) for name, token in tokens.items()}
    return tokens


def preflight_reverse(w165: Any, reader: Any, names: list[str]) -> dict[str, int]:
    before = dict(reader.stats)
    counts: dict[str, int] = {}
    try:
        for name in names:
            groups, metrics = w165._collect_target_leaf_groups(
                reader, name, "target", "base"
            )
            counts[name] = len(groups)
            if not groups and reader.tensors[name]["sha256"]["base"] != reader.tensors[name]["sha256"]["target"]:
                raise RuntimeError(f"Reverse plan for {name} produced no leaves")
    finally:
        reader.stats.clear()
        reader.stats.update(before)
    return counts


def refresh_base_tokens(w167: Any, model: Any, base_values: dict[str, bytes],
                        original_tokens: dict[str, dict[str, Any]]) -> None:
    refreshed: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        actual = parameter.detach().cpu().numpy().tobytes()
        if actual != base_values[name]:
            raise AssertionError(f"{name} did not return to exact Base bytes")
        if name in original_tokens:
            token = dict(original_tokens[name])
            token.update({
                "sha256": sha(base_values[name]),
                "data_ptr": int(parameter.data_ptr()),
                "version": int(parameter._version),
                "device": str(parameter.device),
            })
            refreshed[name] = token
    w167._TRUSTED_RESIDENT = refreshed


def run_fault_case(torch_mod: Any, w167: Any, w166: Any, w165: Any,
                   mode: str, sabotage_rollback: bool = False) -> dict[str, Any]:
    model, reader, base_values, leaf_ids = build_fixture(torch_mod)
    names = list(dict(model.named_parameters()).keys())
    original_tokens = set_base_tokens(w167, model, base_values)
    reverse_counts = preflight_reverse(w165, reader, names)

    original_apply = w166._apply_recursive_delta_to_parameter
    committed: list[str] = []
    injected_name = "second"

    def faulting_apply(*args: Any, **kwargs: Any) -> dict[str, Any]:
        name = str(args[3] if len(args) > 3 else kwargs["tensor_name"])
        if name == injected_name and mode == "fault_before_second_commit":
            raise InjectedFault("D_B01_FAULT_BEFORE_SECOND_COMMIT")
        result = original_apply(*args, **kwargs)
        if not result.get("identical_tensor_noop"):
            committed.append(name)
        if name == injected_name and mode == "fault_after_second_commit":
            raise InjectedFault("D_B01_FAULT_AFTER_SECOND_COMMIT")
        return result

    saved_scheduler = w167._SCHEDULER
    saved_config = w167._RUNTIME_CONFIG
    saved_trust = w167._TRUSTED_RESIDENT
    w167._SCHEDULER = None
    w167._RUNTIME_CONFIG = {"gpu_tile_mib": 16, "gpu_reserve_mib": 384}
    try:
        w166._apply_recursive_delta_to_parameter = faulting_apply
        try:
            w167._adaptive_apply_version_to_model(
                torch_mod, model, reader, "base", "target",
                progress_every=0, decode_workers=1,
            )
        except InjectedFault as exc:
            fault_text = str(exc)
        else:
            raise AssertionError(f"Fault injection did not fire for {mode}")
        finally:
            w166._apply_recursive_delta_to_parameter = original_apply

        if sabotage_rollback:
            for name in committed:
                for key in leaf_ids[name].values():
                    reader._cache.pop(key, None)

        rollback_order: list[str] = []
        rollback_error = None
        try:
            for name in reversed(committed):
                rollback_order.append(name)
                parameter = dict(model.named_parameters())[name]
                original_apply(
                    torch_mod, parameter, reader, name,
                    "target", "base",
                    executor=None, decode_workers=1,
                    pinned_buffer=None, transfer_stream=None,
                )
            refresh_base_tokens(w167, model, base_values, original_tokens)
            model._rfs2_transaction_state = "RESTORED_BASE"
            final_status = "PASS_RESTORED_BASE"
        except Exception as exc:
            rollback_error = f"{type(exc).__name__}: {exc}"
            w167._TRUSTED_RESIDENT = {}
            model._rfs2_transaction_state = "POISONED"
            final_status = "PASS_FAIL_CLOSED_POISONED" if not w167._TRUSTED_RESIDENT else "FAIL"

        final_bytes = {
            name: parameter.detach().cpu().numpy().tobytes().hex()
            for name, parameter in model.named_parameters()
        }
        base_exact = all(
            bytes.fromhex(final_bytes[name]) == base_values[name]
            for name in names
        )
        if sabotage_rollback:
            if final_status != "PASS_FAIL_CLOSED_POISONED":
                raise AssertionError("Rollback failure did not fail closed")
            if w167._TRUSTED_RESIDENT:
                raise AssertionError("Trust tokens remain after rollback failure")
        else:
            if final_status != "PASS_RESTORED_BASE" or not base_exact:
                raise AssertionError("Reverse graph rollback did not restore the full model")
            for name, parameter in model.named_parameters():
                expected = reader.tensors[name]["sha256"]["base"]
                trusted, reason = w167._trusted_base_matches(parameter, name, expected)
                if not trusted:
                    raise AssertionError(f"Base trust token not restored for {name}: {reason}")

        return {
            "status": final_status,
            "fault_mode": mode,
            "fault": fault_text,
            "forward_committed_tensors": committed,
            "rollback_order": rollback_order,
            "reverse_leaf_group_counts": reverse_counts,
            "all_parameters_exact_base": base_exact,
            "model_state": model._rfs2_transaction_state,
            "trusted_token_count_after": len(w167._TRUSTED_RESIDENT),
            "rollback_error": rollback_error,
        }
    finally:
        w166._apply_recursive_delta_to_parameter = original_apply
        w167._SCHEDULER = saved_scheduler
        w167._RUNTIME_CONFIG = saved_config
        w167._TRUSTED_RESIDENT = saved_trust


def run_incompatible_topology_probe(torch_mod: Any, w165: Any) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    cache: OrderedDict[str, bytes] = OrderedDict()
    base = bytes([1, 2, 3, 4])
    delta = bytes([8, 7, 6, 5])
    br = "bad.base_root"
    tr = "bad.target_root"
    bl, brr = "bad.base_left", "bad.base_right"
    dl = "bad.delta_full"
    nodes[br] = {
        "op": "split", "shape": [4], "dtype": "U8", "itemsize": 1,
        "axis": 0, "midpoint": 2, "left": bl, "right": brr,
    }
    for node_id, raw, offset in ((bl, base[:2], 0), (brr, base[2:], 2), (dl, delta, 4)):
        _, node, _ = leaf(node_id, raw, offset)
        nodes[node_id] = node
        cache[node_id] = raw
    nodes[tr] = {
        "op": "xor", "shape": [4], "dtype": "U8", "itemsize": 1,
        "base": br, "delta": dl,
    }
    reader = SimpleNamespace(
        tensors={
            "bad": {
                "shape": [4], "dtype": "U8",
                "roots": {"base": br, "target": tr},
                "sha256": {
                    "base": sha(base),
                    "target": sha(bytes(x ^ y for x, y in zip(base, delta))),
                },
            }
        },
        nodes=nodes,
        stats={"node_visit_count": 0, "leaf_cache_hits": 0},
        _cache=cache,
    )
    # Forward transition is structurally valid.
    w165._collect_target_leaf_groups(reader, "bad", "base", "target")
    try:
        w165._collect_target_leaf_groups(reader, "bad", "target", "base")
    except Exception as exc:
        return {
            "status": "PASS_REVERSE_PREFLIGHT_REJECTED",
            "forward_graph_valid": True,
            "reverse_rejected_before_mutation": True,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    raise AssertionError("Expected incompatible reverse topology to be rejected")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    root = Path(args.source_root).resolve()
    report_path = Path(args.report).resolve()
    report: dict[str, Any] = {
        "stage": "W16.10-D_B01_REVERSE_GRAPH_ROLLBACK_PROOF",
        "source_root": str(root),
        "source_identity": {},
        "scope": {
            "real_modules": ["W16.5", "W16.6", "W16.7"],
            "synthetic_reader_and_graph": True,
            "synthetic_parameter_payloads": True,
            "real_rfsrf_opened_or_modified": False,
            "production_source_modified": False,
            "cuda_used": False,
            "production_transaction_patch_applied": False,
        },
        "tests": {},
    }
    try:
        report["source_identity"] = verify_sources(root)
        sys.path.insert(0, str(root))
        import torch
        from rfs2 import w16_5_adaptive_delta_runtime as w165
        from rfs2 import w16_6_pinned_transfer_runtime as w166
        from rfs2 import w16_7_gpu_delta_runtime as w167

        if torch.cuda.is_initialized():
            report["scope"]["cuda_was_initialized"] = True
        else:
            report["scope"]["cuda_was_initialized"] = False
        report["environment"] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "CPU",
        }

        report["tests"]["reverse_topology_preflight"] = run_incompatible_topology_probe(
            torch, w165
        )
        report["tests"]["fault_before_second_commit"] = run_fault_case(
            torch, w167, w166, w165, "fault_before_second_commit"
        )
        report["tests"]["fault_after_second_commit"] = run_fault_case(
            torch, w167, w166, w165, "fault_after_second_commit"
        )
        report["tests"]["rollback_failure_invalidates_all_trust"] = run_fault_case(
            torch, w167, w166, w165, "fault_before_second_commit",
            sabotage_rollback=True,
        )

        statuses = [item["status"] for item in report["tests"].values()]
        if all(status.startswith("PASS") for status in statuses):
            report["overall_status"] = "PASS_REVERSE_ROLLBACK_FEASIBILITY"
            report["exit_code"] = 0
            return 0
        raise RuntimeError("One or more D-B-01 reverse rollback probes failed")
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
