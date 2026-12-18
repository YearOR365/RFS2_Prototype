from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PINNED_IDENTITIES = {
    "rfs2/w16_5_adaptive_delta_runtime.py": "ed8faed53611b33247999ed9616dafdaf502443ae90955cad723194c93cc8540",
    "rfs2/w16_6_pinned_transfer_runtime.py": "e1e3c735ce57159d0aded8066a70d8e45300a577539c7c542c97dad6d91e9d44",
    "rfs2/w16_7_gpu_delta_runtime.py": "1b84a82aa6a4f745c53d1c24f66597e8f866179130f7d3e7c64ec99f4537c061",
    "rfs2/w16_8_gpu_resident_runtime.py": "1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea",
    "rfs2/w16_9_gpu_integrity_runtime.py": "fbbfeaa30b11ce7f01f9deebb1259754c6567021ebf726f94c4b674fdc57db6b",
}

TRACE_TARGETS = {
    "rfs2/w15_12_all_gpu.py": [
        "main", "run", "_build_hf_model", "_load_model_from_family",
        "_move_transformer_stack", "_transition_to_target_on_mixed_device",
        "_gpu_prefill_and_greedy_decode", "_run_gpu_block_stack_step",
        "_get_or_create_shared_kv_cache",
    ],
    "rfs2/w16_2_recursive_runtime.py": [
        "main", "run", "_load_model_from_recursive_graph",
    ],
    "rfs2/w16_5_adaptive_delta_runtime.py": [
        "run", "_apply_recursive_version_to_model",
        "_apply_recursive_delta_to_parameter", "_decode_group_kind",
    ],
    "rfs2/w16_6_pinned_transfer_runtime.py": [
        "run", "_apply_recursive_version_to_model",
        "_apply_recursive_delta_to_parameter",
    ],
    "rfs2/w16_7_gpu_delta_runtime.py": [
        "run", "_adaptive_apply_version_to_model",
        "_adaptive_apply_version_to_model_nontransactional",
        "_apply_gpu_delta_to_parameter", "_rfs2_transaction_parameter_sha256",
    ],
    "rfs2/w16_8_gpu_resident_runtime.py": [
        "_apply_tiled_xor_ring", "_rollback_prefix",
    ],
    "rfs2/w16_9_gpu_integrity_runtime.py": [
        "run", "_patch_hashing_apply",
    ],
    "rfs2/recursive_family.py": [
        "RFSRecursiveFamilyReader.__init__", "RFSRecursiveFamilyReader.verify_footer",
        "RFSRecursiveFamilyReader._decode_leaf", "RFSRecursiveFamilyReader.read_tensor",
        "RFSRecursiveFamilyRuntime.stream_linear",
    ],
    "rfs2/reader.py": [
        "RFS2Reader.__init__", "RFS2Reader._load_metadata",
        "RFS2Reader.read_chunk", "RFS2Reader.verify_integrity",
    ],
    "rfs2/w15_7_layer_cache.py": [
        "RFS2GPTNeoXLayerCache.__init__", "RFS2GPTNeoXLayerCache.forward",
    ],
}

MUTATING_CALLS = {
    "copy_", "load_state_dict", "set_", "set_data", "index_put_",
    "scatter_", "fill_", "zero_", "resize_",
}
READER_METHODS = {
    "seek", "read", "readinto", "read_tensor", "read_chunk",
    "iter_tensor_blocks", "iter_tensor_chunks", "_decode_leaf",
}
CONCURRENCY_METHODS = {
    "submit", "map", "as_completed", "wait", "shutdown",
    "Lock", "RLock", "acquire", "release",
}
SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "site-packages",
    "models", "model", "data", "datasets", "checkpoints",
    "artifacts", "reports", "experiments", "tests", "build", "dist",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    elif isinstance(current, ast.Call):
        parts.append(dotted_name(current.func))
    return ".".join(reversed([part for part in parts if part]))


def collect_definitions(tree: ast.AST) -> dict[str, list[tuple[ast.AST, str]]]:
    found: dict[str, list[tuple[ast.AST, str]]] = {}

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            qualname = ".".join(self.scope + [node.name])
            found.setdefault(qualname, []).append((node, qualname))
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._function(node)

    Visitor().visit(tree)
    return found


def line_text(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def analyze_function(node: ast.AST, lines: list[str]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    mutations: list[dict[str, Any]] = []
    reader_calls: list[dict[str, Any]] = []
    concurrency_calls: list[dict[str, Any]] = []

    for item in ast.walk(node):
        if not isinstance(item, ast.Call):
            continue
        name = dotted_name(item.func)
        leaf = name.rsplit(".", 1)[-1]
        entry = {
            "line": int(getattr(item, "lineno", 0)),
            "call": name,
            "source": line_text(lines, int(getattr(item, "lineno", 0))),
        }
        calls.append(entry)
        if leaf in MUTATING_CALLS:
            mutations.append(entry)
        if leaf in READER_METHODS or (
            leaf in {"seek", "read", "readinto"} and any(
                token in name.lower() for token in ("reader", "_file", "payload_file")
            )
        ):
            reader_calls.append(entry)
        if leaf in CONCURRENCY_METHODS or "ThreadPoolExecutor" in name:
            concurrency_calls.append(entry)

    calls.sort(key=lambda x: (x["line"], x["call"]))
    mutations.sort(key=lambda x: x["line"])
    reader_calls.sort(key=lambda x: x["line"])
    concurrency_calls.sort(key=lambda x: x["line"])
    return {
        "start_line": int(getattr(node, "lineno", 0)),
        "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 0))),
        "calls": calls,
        "parameter_mutation_calls": mutations,
        "reader_io_calls": reader_calls,
        "concurrency_calls": concurrency_calls,
    }


def analyze_source(path: Path, root: Path) -> dict[str, Any]:
    rel = path.relative_to(root).as_posix()
    raw = path.read_bytes()
    source = raw.decode("utf-8-sig")
    tree = ast.parse(source, filename=rel)
    lines = source.splitlines()
    definitions = collect_definitions(tree)

    requested = TRACE_TARGETS.get(rel, [])
    function_records: dict[str, Any] = {}
    missing: list[str] = []
    for requested_name in requested:
        candidates = [
            (node, qualname)
            for qualname, items in definitions.items()
            for node, _ in items
            if qualname == requested_name or qualname.endswith("." + requested_name)
        ]
        if not candidates:
            missing.append(requested_name)
            continue
        function_records[requested_name] = [
            {"qualified_name": qualname, **analyze_function(node, lines)}
            for node, qualname in candidates
        ]

    imports: list[dict[str, Any]] = []
    for item in ast.walk(tree):
        if isinstance(item, ast.ImportFrom):
            imports.append({
                "line": item.lineno,
                "module": item.module,
                "level": item.level,
                "names": [alias.name for alias in item.names],
            })
        elif isinstance(item, ast.Import):
            imports.append({
                "line": item.lineno,
                "module": None,
                "level": 0,
                "names": [alias.name for alias in item.names],
            })
    imports.sort(key=lambda x: x["line"])

    class_lock_evidence: list[dict[str, Any]] = []
    for item in ast.walk(tree):
        if isinstance(item, ast.Call):
            name = dotted_name(item.func)
            leaf = name.rsplit(".", 1)[-1]
            if leaf in {"Lock", "RLock", "acquire", "release"} or "lock" in name.lower():
                class_lock_evidence.append({
                    "line": item.lineno,
                    "call": name,
                    "source": line_text(lines, item.lineno),
                })

    return {
        "path": rel,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "ast_parse": "PASS",
        "imports": imports,
        "trace_functions": function_records,
        "requested_functions_not_found": missing,
        "lock_evidence": class_lock_evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only static trace of RFS2 model execution, version mutation, Reader and KV-cache seams."
    )
    parser.add_argument("--root", required=True, help="Local RFS2 project root")
    parser.add_argument("--output-dir", required=True, help="Directory for JSON trace report")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {root}")

    analyzed: dict[str, Any] = {}
    missing_files: list[str] = []
    parse_failures: list[dict[str, str]] = []

    required_files = sorted(set(TRACE_TARGETS) | set(PINNED_IDENTITIES))
    for relative in required_files:
        path = root.joinpath(*relative.split("/"))
        if not path.is_file():
            missing_files.append(relative)
            continue
        try:
            analyzed[relative] = analyze_source(path, root)
        except (SyntaxError, UnicodeDecodeError) as exc:
            parse_failures.append({
                "file": relative,
                "error": f"{type(exc).__name__}: {exc}",
            })

    identities: dict[str, Any] = {}
    for relative, expected in PINNED_IDENTITIES.items():
        item = analyzed.get(relative)
        observed = item.get("sha256") if item else None
        identities[relative] = {
            "expected_sha256": expected,
            "observed_sha256": observed,
            "present": item is not None,
            "match": observed == expected if observed else False,
        }

    all_pins_match = bool(identities) and all(item["match"] for item in identities.values())

    w165 = analyzed.get("rfs2/w16_5_adaptive_delta_runtime.py", {})
    decode_group = w165.get("trace_functions", {}).get("_decode_group_kind", [])
    serial_parent_reads = []
    worker_submits = []
    for record in decode_group:
        for call in record.get("calls", []):
            leaf = call["call"].rsplit(".", 1)[-1]
            if leaf in {"seek", "read"}:
                serial_parent_reads.append(call)
            if leaf == "submit":
                worker_submits.append(call)

    recursive_reader = analyzed.get("rfs2/recursive_family.py", {})
    rfs2_reader = analyzed.get("rfs2/reader.py", {})
    reader_lock_evidence = (
        recursive_reader.get("lock_evidence", [])
        + rfs2_reader.get("lock_evidence", [])
    )

    report = {
        "ok": not parse_failures and bool(analyzed),
        "stage": "W16_10_D_EXECUTOR_SOURCE_TRACE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "read_only": True,
            "imports_project_modules": False,
            "executes_model_or_cuda": False,
            "modifies_source_or_checkpoints": False,
            "scope_note": (
                "Static AST trace of selected local RFS2 source modules. It does not execute inference, "
                "prove runtime reachability, inspect external serving code or establish thread safety."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "summary": {
            "required_source_file_count": len(required_files),
            "analyzed_source_file_count": len(analyzed),
            "missing_source_file_count": len(missing_files),
            "ast_parse_failure_count": len(parse_failures),
            "all_w16_5_to_w16_9_pinned_sources_match": all_pins_match,
            "function_trace_target_count": sum(len(x) for x in TRACE_TARGETS.values()),
            "reader_lock_evidence_count": len(reader_lock_evidence),
            "w16_5_decode_group_parent_seek_read_count": len(serial_parent_reads),
            "w16_5_decode_group_worker_submit_count": len(worker_submits),
        },
        "source_identity": identities,
        "missing_source_files": missing_files,
        "parse_failures": parse_failures,
        "source_modules": analyzed,
        "reader_concurrency_probe": {
            "reader_lock_evidence": reader_lock_evidence,
            "w16_5_decode_group_parent_seek_read": serial_parent_reads,
            "w16_5_decode_group_worker_submit": worker_submits,
            "interpretation": (
                "The trace records source locations only. In the reviewed W16.5 implementation, encoded "
                "bytes are read by the calling thread before decompression jobs are submitted. This does "
                "not make concurrent independent operations on one shared Reader safe; Reader seek/read, "
                "cache and stats still require a separate concurrency contract or locking."
            ),
        },
        "known_architecture_trace": [
            {
                "path": "W15.12",
                "entry": "CLI main -> run",
                "model_lifecycle": (
                    "One HF model instance is built, Base is loaded, inference runs, then Target XOR "
                    "is applied parameter-by-parameter to that same instance before Target inference."
                ),
                "inference": (
                    "_gpu_prefill_and_greedy_decode -> _run_gpu_block_stack_step -> "
                    "model.gpt_neox(..., past_key_values=DynamicCache, use_cache=True)."
                ),
                "kv_cache": (
                    "A DynamicCache is created when past_key_values is None and reused across layers/steps "
                    "inside that one prefill/decode call. No request-scoped serving lifecycle is shown."
                ),
            },
            {
                "path": "W16.2",
                "entry": "CLI main -> run",
                "model_lifecycle": (
                    "One HF model instance is built. _load_model_from_recursive_graph loops named "
                    "parameters and calls parameter.copy_ for each tensor. The same model is then used "
                    "for Base and Target inference."
                ),
            },
            {
                "path": "W16.5-W16.7",
                "entry": "W16.7 run -> patched W16.5 run/apply path",
                "model_lifecycle": (
                    "Version application mutates the supplied model parameters in place. W16.7 selects "
                    "tiled GPU XOR for eligible CUDA parameters and W16.6 host fallback otherwise. "
                    "D-B-01 whole-model rollback is present only when the local patched W16.7 source "
                    "contains and wires the transaction wrapper; inspect its emitted function trace."
                ),
            },
            {
                "path": "Reader",
                "entry": "RFSRecursiveFamilyReader / RFS2Reader",
                "model_lifecycle": (
                    "Reader instances own a file object and mutable cache/stats. The trace reports "
                    "file seek/read and lock primitives; lack of a local lock call is not a concurrency proof."
                ),
            },
        ],
        "limitations": [
            "Static AST evidence is not runtime call-graph proof.",
            "A CLI benchmark/diagnostic runner is not a production serving API.",
            "The trace does not test PyTorch forward, CUDA, KV-cache isolation or simultaneous inference.",
            "The GenerationLease adapter prototype does not freeze PyTorch tensors or enforce immutable payloads.",
            "A separate Target model instance and atomic Generation-handle publication remain the safe production design.",
            "The source snapshot on main predates the local D-B-01 W16.7 patch; this runner inspects the current local source.",
        ],
        "overall_status": (
            "SOURCE_TRACE_COMPLETE" if not missing_files and not parse_failures
            else "SOURCE_TRACE_PARTIAL"
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"w16_10_executor_source_trace_{stamp}.json"
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(json.dumps({
        "ok": report["ok"],
        "stage": report["stage"],
        "overall_status": report["overall_status"],
        "analyzed_source_file_count": len(analyzed),
        "missing_source_file_count": len(missing_files),
        "ast_parse_failure_count": len(parse_failures),
        "all_w16_5_to_w16_9_pinned_sources_match": all_pins_match,
        "reader_lock_evidence_count": len(reader_lock_evidence),
        "report_path": str(output_path),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["ok"] and report["overall_status"] == "SOURCE_TRACE_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
