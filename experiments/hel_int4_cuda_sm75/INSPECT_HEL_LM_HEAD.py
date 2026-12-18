from __future__ import annotations

import inspect
import sys
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = next(
    (parent for parent in SCRIPT.parents if (parent / "chat.py").is_file()),
    SCRIPT.parents[2] if len(SCRIPT.parents) > 2 else SCRIPT.parent,
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.mistral.mistral_model import RFS2MistralModel
from core.mistral.text_generator import RFS2TextGenerator


def safe_signature(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except Exception as exc:
        return f"<signature unavailable: {type(exc).__name__}: {exc}>"


def get_source(obj) -> str:
    try:
        return inspect.getsource(obj)
    except Exception as exc:
        return f"<source unavailable: {type(exc).__name__}: {exc}>"


def append_method(lines: list[str], owner, method_name: str) -> None:
    obj = getattr(owner, method_name, None)
    if obj is None:
        lines.extend([
            "",
            f"### {owner.__name__}.{method_name}",
            "<method not found>",
        ])
        return
    lines.extend([
        "",
        "=" * 100,
        f"{owner.__name__}.{method_name}{safe_signature(obj)}",
        "=" * 100,
        get_source(obj),
    ])


def find_lm_head_references(root: Path) -> list[str]:
    results: list[str] = []
    search_roots = [root / "core" / "mistral", root]
    seen: set[Path] = set()
    for search_root in search_roots:
        if not search_root.exists():
            continue
        files = [search_root / "chat.py"] if search_root.name == root.name else []
        files += list(search_root.rglob("*.py"))
        for file_path in files:
            try:
                resolved = file_path.resolve()
                if resolved in seen or "vendor" in resolved.parts or ".venv" in resolved.parts:
                    continue
                seen.add(resolved)
                source_lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue

            hits = [
                index for index, line in enumerate(source_lines)
                if "lm_head" in line.lower()
                or "language_head" in line.lower()
                or "output_head" in line.lower()
            ]
            if not hits:
                continue

            results.extend([
                "",
                "#" * 100,
                f"FILE: {file_path.relative_to(root)}",
                "#" * 100,
            ])
            emitted: set[int] = set()
            for hit in hits:
                start = max(0, hit - 14)
                end = min(len(source_lines), hit + 22)
                for index in range(start, end):
                    if index not in emitted:
                        results.append(f"{index + 1:5d}: {source_lines[index]}")
                        emitted.add(index)
                results.append("-----")
    return results


def main() -> int:
    output: list[str] = [
        "HEL LM_HEAD / LAST-TOKEN PATH INSPECTION",
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Project root: {ROOT}",
        "",
        "This is static source inspection only. No model weights are loaded.",
        "No source files are changed and no CUDA kernels are executed.",
    ]

    append_method(output, RFS2MistralModel, "forward")
    append_method(output, RFS2TextGenerator, "_forward")
    append_method(output, RFS2TextGenerator, "_sample")
    append_method(output, RFS2TextGenerator, "_apply_repetition_penalty")

    output.extend([
        "",
        "=" * 100,
        "GENERATOR METHODS",
        "=" * 100,
    ])
    for name in dir(RFS2TextGenerator):
        if any(token in name.lower() for token in ("forward", "generate", "sample", "prefill", "logit")):
            obj = getattr(RFS2TextGenerator, name, None)
            if callable(obj):
                output.append(f"{name}{safe_signature(obj)}")

    output.extend(find_lm_head_references(ROOT))

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"hel_lm_head_source_inspection_{stamp}.txt"
    report_path.write_text("\n".join(output) + "\n", encoding="utf-8")

    print("\n".join(output))
    print()
    print("INSPECTION REPORT:", report_path)
    print("INSPECTION COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
