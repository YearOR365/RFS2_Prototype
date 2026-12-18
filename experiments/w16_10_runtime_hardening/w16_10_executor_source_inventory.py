from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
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

OBSERVED_BASELINES = {
    "rfs2/recursive_family.py": "6d60488d75ad2e535a98f5f26cf54c66a1390c49a2eb039a610a925069e3a500",
}

SKIP_PARTS = {
    ".git", ".venv", "venv", "__pycache__", "site-packages", "node_modules",
    "models", "model", "data", "datasets", "checkpoints", "artifacts",
    "reports", "experiments", "tests", "build", "dist",
}
SCAN_DIR_NAMES = {
    "rfs2", "src", "app", "backend", "server", "runtime", "inference",
    "serving", "executor", "executors",
}
ENTRY_TERMS = (
    "executor", "execute", "generate", "predict", "infer", "serve",
    "handle_request", "request", "forward", "stream", "chat", "complete",
)
PIPELINE_TERMS = (
    "model", "load", "build", "create", "switch", "transition", "publish",
    "commit", "retire", "lease", "generation",
)
CLASS_TERMS = (
    "model", "executor", "runtime", "engine", "server", "worker",
    "coordinator", "reader", "generation",
)
MUTATING_CALLS = {
    "copy_", "load_state_dict", "set_", "set_data", "index_put_",
    "scatter_", "fill_", "zero_", "resize_",
}
READER_IO_CALLS = {"open", "seek", "read", "readinto", "write", "flush"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_skip(path: Path) -> bool:
    return any(part.lower() in SKIP_PARTS for part in path.parts)


def collect_python_files(root: Path) -> tuple[list[Path], list[str]]:
    candidates: set[Path] = set()
    scan_roots: list[str] = []

    for child in sorted(root.iterdir()):
        if child.is_file() and child.suffix.lower() == ".py":
            candidates.add(child)
        elif child.is_dir() and child.name.lower() in SCAN_DIR_NAMES:
            scan_roots.append(str(child.relative_to(root)))
            for path in child.rglob("*.py"):
                if not should_skip(path.relative_to(root)):
                    candidates.add(path)

    if (root / "rfs2").is_dir() and "rfs2" not in scan_roots:
        scan_roots.append("rfs2")

    files = sorted(
        (path for path in candidates if path.is_file() and not should_skip(path.relative_to(root))),
        key=lambda item: str(item.relative_to(root)).lower(),
    )
    return files, scan_roots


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


def has_data_attribute(node: ast.AST) -> bool:
    return any(isinstance(item, ast.Attribute) and item.attr == "data" for item in ast.walk(node))


class SourceVisitor(ast.NodeVisitor):
    def __init__(self, relative_path: str) -> None:
        self.relative_path = relative_path
        self.scope: list[str] = []
        self.class_candidates: list[dict[str, Any]] = []
        self.function_candidates: list[dict[str, Any]] = []
        self.entrypoint_candidates: list[dict[str, Any]] = []
        self.model_pipeline_candidates: list[dict[str, Any]] = []
        self.mutation_sites: list[dict[str, Any]] = []
        self.reader_io_sites: list[dict[str, Any]] = []

    def _scope(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        lowered = node.name.lower()
        if any(term in lowered for term in CLASS_TERMS):
            self.class_candidates.append({
                "name": node.name,
                "line": node.lineno,
                "scope": self._scope(),
            })
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        lowered = node.name.lower()
        item = {"name": node.name, "line": node.lineno, "scope": self._scope()}
        if any(term in lowered for term in ENTRY_TERMS):
            self.entrypoint_candidates.append(item)
        if any(term in lowered for term in PIPELINE_TERMS):
            self.model_pipeline_candidates.append(item)
        if any(term in lowered for term in ENTRY_TERMS + PIPELINE_TERMS):
            self.function_candidates.append(item)
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = dotted_name(node.func)
        leaf = name.rsplit(".", 1)[-1]
        item = {
            "line": node.lineno,
            "scope": self._scope(),
            "call": name,
        }
        if leaf in MUTATING_CALLS:
            self.mutation_sites.append(item)
        if leaf in READER_IO_CALLS:
            self.reader_io_sites.append(item)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if any(has_data_attribute(target) for target in node.targets):
            self.mutation_sites.append({
                "line": node.lineno,
                "scope": self._scope(),
                "call": "assignment through .data",
            })
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if has_data_attribute(node.target):
            self.mutation_sites.append({
                "line": node.lineno,
                "scope": self._scope(),
                "call": "augmented assignment through .data",
            })
        self.generic_visit(node)


def analyze_file(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    raw = path.read_bytes()
    item: dict[str, Any] = {
        "path": relative,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    try:
        source = raw.decode("utf-8-sig")
        tree = ast.parse(source, filename=relative)
        visitor = SourceVisitor(relative)
        visitor.visit(tree)
        item.update({
            "ast_parse": "PASS",
            "classes": visitor.class_candidates,
            "functions": visitor.function_candidates,
            "entrypoints": visitor.entrypoint_candidates,
            "model_pipeline_functions": visitor.model_pipeline_candidates,
            "mutation_sites": visitor.mutation_sites[:500],
            "reader_io_sites": visitor.reader_io_sites[:500],
            "mutation_site_count": len(visitor.mutation_sites),
            "reader_io_site_count": len(visitor.reader_io_sites),
        })
    except (SyntaxError, UnicodeDecodeError) as exc:
        item.update({
            "ast_parse": "FAIL",
            "parse_error": f"{type(exc).__name__}: {exc}",
        })
    return item


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only inventory of RFS2 Python source and Executor/model mutation seams."
    )
    parser.add_argument("--root", required=True, help="RFS2 project root")
    parser.add_argument("--output-dir", required=True, help="Directory for JSON report")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {root}")

    files, scan_roots = collect_python_files(root)
    if not files:
        raise RuntimeError(f"No Python source files found in audited roots under: {root}")

    analyzed = [analyze_file(path, root) for path in files]
    parse_failures = [item for item in analyzed if item.get("ast_parse") != "PASS"]
    entrypoints = [
        {"file": item["path"], **candidate}
        for item in analyzed
        for candidate in item.get("entrypoints", [])
    ]
    classes = [
        {"file": item["path"], **candidate}
        for item in analyzed
        for candidate in item.get("classes", [])
    ]
    pipelines = [
        {"file": item["path"], **candidate}
        for item in analyzed
        for candidate in item.get("model_pipeline_functions", [])
    ]
    mutations = [
        {"file": item["path"], **site}
        for item in analyzed
        for site in item.get("mutation_sites", [])
    ]
    reader_io = [
        {"file": item["path"], **site}
        for item in analyzed
        for site in item.get("reader_io_sites", [])
    ]

    identity_results: dict[str, Any] = {}
    for relative, expected in PINNED_IDENTITIES.items():
        found = next((item for item in analyzed if item["path"] == relative), None)
        observed = found["sha256"] if found else None
        identity_results[relative] = {
            "expected_sha256": expected,
            "observed_sha256": observed,
            "present": found is not None,
            "match": observed == expected if observed else False,
        }
    for relative, baseline in OBSERVED_BASELINES.items():
        found = next((item for item in analyzed if item["path"] == relative), None)
        identity_results[relative] = {
            "observed_baseline_sha256": baseline,
            "observed_sha256": found["sha256"] if found else None,
            "present": found is not None,
            "matches_observed_baseline": bool(found and found["sha256"] == baseline),
            "note": "Recorded as an observed source identity in the prior user report, not a production pin.",
        }

    all_pins_match = all(
        item["present"] and item["match"]
        for key, item in identity_results.items()
        if key in PINNED_IDENTITIES
    )
    report = {
        "ok": not parse_failures,
        "stage": "W16_10_D_EXECUTOR_SOURCE_INVENTORY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "read_only": True,
            "imports_project_modules": False,
            "executes_model_or_cuda": False,
            "modifies_source_or_checkpoints": False,
            "scanned_roots": scan_roots,
            "excluded_directory_names": sorted(SKIP_PARTS),
            "scope_note": (
                "Scans Python files in selected project source roots and root-level scripts. "
                "It does not inspect installed packages, model weights, archives, tests or experiments."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "summary": {
            "python_file_count": len(analyzed),
            "ast_parse_failure_count": len(parse_failures),
            "class_candidate_count": len(classes),
            "entrypoint_candidate_count": len(entrypoints),
            "model_pipeline_function_count": len(pipelines),
            "potential_mutation_site_count": len(mutations),
            "reader_io_call_count": len(reader_io),
            "all_pinned_w16_5_to_w16_9_sources_match": all_pins_match,
            "serving_entrypoint_candidates_found": bool(entrypoints),
        },
        "source_identity": identity_results,
        "class_candidates": classes,
        "entrypoint_candidates": entrypoints,
        "model_pipeline_functions": pipelines,
        "potential_model_mutation_sites": mutations,
        "reader_io_sites": reader_io,
        "file_inventory": analyzed,
        "parse_failures": parse_failures,
        "limitations": [
            "Static AST inventory only; it does not prove runtime call reachability or thread safety.",
            "A candidate name is not proof that a function is a serving Executor entrypoint.",
            "Absence of a candidate in scanned roots does not prove there is no external Executor.",
            "No real PyTorch forward, CUDA, KV-cache, archive switch or concurrent inference is executed.",
            "A matching source hash confirms identity only; it does not establish correctness or safety.",
        ],
    }
    report["overall_status"] = (
        "SOURCE_INVENTORY_COMPLETE" if not parse_failures else "SOURCE_INVENTORY_PARTIAL_PARSE_ERRORS"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"w16_10_executor_source_inventory_{stamp}.json"
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(json.dumps({
        "ok": report["ok"],
        "stage": report["stage"],
        "overall_status": report["overall_status"],
        "python_file_count": report["summary"]["python_file_count"],
        "entrypoint_candidate_count": report["summary"]["entrypoint_candidate_count"],
        "mutation_site_count": report["summary"]["potential_mutation_site_count"],
        "reader_io_call_count": report["summary"]["reader_io_call_count"],
        "all_pinned_sources_match": report["summary"]["all_pinned_w16_5_to_w16_9_sources_match"],
        "report_path": str(output_path),
    }, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
