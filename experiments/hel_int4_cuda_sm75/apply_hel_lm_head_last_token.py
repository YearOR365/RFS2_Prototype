from __future__ import annotations

import ast
import shutil
import textwrap
from datetime import datetime
from pathlib import Path


ROOT = Path.cwd()
MODEL_PATH = ROOT / "core" / "mistral" / "mistral_model.py"
GENERATOR_PATH = ROOT / "core" / "mistral" / "text_generator.py"


def function_span(
    source: str,
    class_name: str,
    method_name: str,
) -> tuple[int, int, list[str]]:
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    if len(classes) != 1:
        raise RuntimeError(
            f"Expected exactly one class {class_name}; found {len(classes)}."
        )

    candidates = [
        node for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == method_name
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one method {class_name}.{method_name}; "
            f"found {len(candidates)}."
        )

    node = candidates[0]
    start = node.lineno - 1
    end = node.end_lineno
    return start, end, lines[start:end]


def transform_method(
    source: str,
    class_name: str,
    method_name: str,
    transform,
) -> str:
    lines = source.splitlines(keepends=True)
    start, end, method_lines = function_span(source, class_name, method_name)
    old_method = "".join(method_lines)
    new_method = transform(old_method)
    if new_method == old_method:
        return source
    ast.parse("".join(lines[:start]) + new_method + "".join(lines[end:]))
    return "".join(lines[:start]) + new_method + "".join(lines[end:])


def add_kwarg_to_signature(method: str, method_name: str) -> str:
    if "last_token_only" in method.split("->", 1)[0]:
        return method
    needle = "        use_cache: bool = True,\n"
    if method.count(needle) != 1:
        raise RuntimeError(
            f"{method_name}: expected one use_cache argument to extend."
        )
    return method.replace(
        needle,
        needle + "        last_token_only: bool = False,\n",
        1,
    )


def patch_inference_method(method: str, method_name: str) -> str:
    method = add_kwarg_to_signature(method, method_name)
    marker = "        hidden_states = self.final_norm(hidden_states)\n"
    block = (
        "        if last_token_only:\n"
        "            hidden_states = hidden_states[:, -1:, :]\n"
        "\n"
        + marker
    )
    if "if last_token_only:" in method:
        if block not in method:
            raise RuntimeError(
                f"{method_name}: last_token_only exists but is not in the expected location."
            )
        return method
    if method.count(marker) != 1:
        raise RuntimeError(
            f"{method_name}: expected one final_norm call to patch."
        )
    return method.replace(marker, block, 1)


def patch_public_forward(method: str) -> str:
    method = add_kwarg_to_signature(method, "forward")

    # The adapter branch is nested one level deeper than the base inference
    # branch. Locate each call structurally instead of assuming fixed spacing.
    for target in ("_adapter_inference_forward", "_inference_forward"):
        tree = ast.parse(textwrap.dedent(method))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == target
        ]
        if len(calls) != 1:
            raise RuntimeError(
                f"forward: expected exactly one AST call to {target}; found {len(calls)}."
            )

        call = calls[0]
        already_patched = (
            any(isinstance(arg, ast.Name) and arg.id == "last_token_only"
                for arg in call.args)
            or any(keyword.arg == "last_token_only" for keyword in call.keywords)
        )
        if already_patched:
            continue

        use_cache_args = [
            arg for arg in call.args
            if isinstance(arg, ast.Name) and arg.id == "use_cache"
        ]
        if len(use_cache_args) != 1 or call.args[-1] is not use_cache_args[0]:
            raise RuntimeError(
                f"forward: {target} must pass use_cache as its final positional argument."
            )

        lines = method.splitlines(keepends=True)
        arg_line_index = use_cache_args[0].end_lineno - 1
        arg_line = lines[arg_line_index]
        stripped = arg_line.strip()
        if stripped not in ("use_cache,", "use_cache"):
            raise RuntimeError(
                f"forward: unexpected source line for {target} use_cache argument: "
                f"{stripped!r}"
            )
        indent = arg_line[:len(arg_line) - len(arg_line.lstrip())]
        newline = "\n" if arg_line.endswith("\n") else ""
        lines.insert(arg_line_index + 1, indent + "last_token_only," + newline)
        method = "".join(lines)
        ast.parse(textwrap.dedent(method))

    return method

def patch_generator_forward(method: str) -> str:
    if "last_token_only=True" in method:
        return method
    old = (
        "        outputs = self.model(\n"
        "            input_ids,\n"
        "            use_cache=True,\n"
        "        )"
    )
    new = (
        "        outputs = self.model(\n"
        "            input_ids,\n"
        "            use_cache=True,\n"
        "            last_token_only=True,\n"
        "        )"
    )
    if method.count(old) != 1:
        raise RuntimeError(
            "RFS2TextGenerator._forward: expected the standard self.model call."
        )
    return method.replace(old, new, 1)


def validate(model_source: str, generator_source: str) -> None:
    ast.parse(model_source)
    ast.parse(generator_source)

    for name in ("forward", "_adapter_inference_forward", "_inference_forward"):
        _start, _end, lines = function_span(model_source, "RFS2MistralModel", name)
        method = "".join(lines)
        if "last_token_only" not in method:
            raise RuntimeError(f"Validation failed: {name} lacks last_token_only.")

    for name in ("_adapter_inference_forward", "_inference_forward"):
        _start, _end, lines = function_span(model_source, "RFS2MistralModel", name)
        method = "".join(lines)
        if "hidden_states = hidden_states[:, -1:, :]" not in method:
            raise RuntimeError(f"Validation failed: {name} does not slice hidden states.")

    _start, _end, lines = function_span(generator_source, "RFS2TextGenerator", "_forward")
    if "last_token_only=True" not in "".join(lines):
        raise RuntimeError("Validation failed: generator does not request last-token logits.")


def main() -> int:
    if not (ROOT / "chat.py").is_file():
        raise RuntimeError(
            f"Run this patcher from the RFS2_AI project root. Current directory: {ROOT}"
        )
    for path in (MODEL_PATH, GENERATOR_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    model_source = MODEL_PATH.read_text(encoding="utf-8")
    generator_source = GENERATOR_PATH.read_text(encoding="utf-8")

    model_source = transform_method(
        model_source, "RFS2MistralModel", "_adapter_inference_forward",
        lambda method: patch_inference_method(method, "_adapter_inference_forward"),
    )
    model_source = transform_method(
        model_source, "RFS2MistralModel", "_inference_forward",
        lambda method: patch_inference_method(method, "_inference_forward"),
    )
    model_source = transform_method(
        model_source, "RFS2MistralModel", "forward", patch_public_forward
    )
    generator_source = transform_method(
        generator_source, "RFS2TextGenerator", "_forward", patch_generator_forward
    )

    validate(model_source, generator_source)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = ROOT / "backups" / f"before_lm_head_last_token_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(MODEL_PATH, backup_dir / MODEL_PATH.name)
    shutil.copy2(GENERATOR_PATH, backup_dir / GENERATOR_PATH.name)

    MODEL_PATH.write_text(model_source, encoding="utf-8", newline="\n")
    GENERATOR_PATH.write_text(generator_source, encoding="utf-8", newline="\n")

    # Re-read and validate the actual on-disk result.
    validate(
        MODEL_PATH.read_text(encoding="utf-8"),
        GENERATOR_PATH.read_text(encoding="utf-8"),
    )

    print("=" * 80)
    print("LM_HEAD LAST-TOKEN INFERENCE PATCH APPLIED")
    print("=" * 80)
    print("Model:", MODEL_PATH)
    print("Generator:", GENERATOR_PATH)
    print("Backup:", backup_dir)
    print()
    print("Default model API still returns full-sequence logits.")
    print("Training path is unchanged.")
    print("TextGenerator._forward now requests only the final token logits.")
    print("Tile8 / INT4 CUDA files were not modified.")
    print("PATCH SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
