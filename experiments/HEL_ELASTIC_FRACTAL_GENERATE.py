from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from hel.elastic_fractal import (
    FractalExpertStreamState,
    available_host_memory_bytes,
    load_elastic_rfs2,
)


def select_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                if free_bytes >= 512 * 1024 * 1024:
                    return torch.device("cuda")
            except Exception:
                return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def utf8_allowed_mask(
    remaining: int,
    minimum: int,
    maximum: int,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(256, dtype=torch.bool, device=device)
    if remaining > 0:
        mask[minimum:maximum + 1] = True
    else:
        mask[0:0x80] = True
        mask[0xC2:0xE0] = True
        mask[0xE0:0xF0] = True
        mask[0xF0:0xF5] = True
    return mask


def advance_utf8_state(
    byte_value: int,
    remaining: int,
    minimum: int,
    maximum: int,
) -> tuple[int, int, int]:
    if remaining > 0:
        return remaining - 1, 0x80, 0xBF

    if 0xC2 <= byte_value <= 0xDF:
        return 1, 0x80, 0xBF
    if byte_value == 0xE0:
        return 2, 0xA0, 0xBF
    if 0xE1 <= byte_value <= 0xEC or 0xEE <= byte_value <= 0xEF:
        return 2, 0x80, 0xBF
    if byte_value == 0xED:
        return 2, 0x80, 0x9F
    if byte_value == 0xF0:
        return 3, 0x90, 0xBF
    if 0xF1 <= byte_value <= 0xF3:
        return 3, 0x80, 0xBF
    if byte_value == 0xF4:
        return 3, 0x80, 0x8F
    return 0, 0x80, 0xBF


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate UTF-8 byte continuations with HEL Elastic Fractal."
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="RFS2 best.rfs2 or latest.rfs2 pointer")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", type=str)
    prompt.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-bytes", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--context-budget-bytes", type=int, default=4096,
                        help="Per-generation compute budget; 0 uses the full available prefix")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=0,
                        help="0 uses all available logical CPU cores")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--graph-dir", type=Path,
                        help="Optional RFS2 DG05 semantic-memory store")
    parser.add_argument("--graph-family-id", type=str, default="hel.dynamic-growth")
    parser.add_argument("--graph-revision", type=str)
    parser.add_argument("--language", type=str, default="ru")
    parser.add_argument("--evidence-limit", type=int, default=8)
    parser.add_argument("--expansion-depth", type=int, default=1)
    parser.add_argument("--graph-cache-mib", type=int, default=32)
    parser.add_argument("--save-text", type=Path)
    parser.add_argument("--save-bytes", type=Path)
    args = parser.parse_args()

    if args.max_new_bytes < 0:
        raise ValueError("--max-new-bytes must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be finite and positive")
    if args.top_k < 0 or args.context_budget_bytes < 0:
        raise ValueError("--top-k and context budget must be non-negative")
    if args.evidence_limit < 0 or args.expansion_depth < 0:
        raise ValueError("Evidence limit and expansion depth must be non-negative")
    if args.graph_cache_mib <= 0:
        raise ValueError("--graph-cache-mib must be positive")

    prompt_text = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file is not None
        else args.prompt
    )
    raw_prompt = prompt_text.encode("utf-8")
    if not raw_prompt:
        raw_prompt = b"\n"

    cpu_count = max(1, os.cpu_count() or 1)
    threads = cpu_count if args.cpu_threads <= 0 else min(cpu_count, args.cpu_threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model, metadata, _ = load_elastic_rfs2(
        args.checkpoint, device=device, include_candidate=False
    )
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    memory_report: dict[str, Any] | None = None
    if args.graph_dir is not None:
        from hel.rfs2_graph import RFS2GraphRepository

        repository = RFS2GraphRepository(
            str(args.graph_dir.expanduser().resolve(strict=True)),
            args.graph_family_id,
        )
        graph_revision = (
            repository.store.latest_revision()
            if args.graph_revision is None
            else args.graph_revision
        )
        graph = repository.load_state(
            graph_revision,
            legacy_cache_bytes=args.graph_cache_mib * 1024 * 1024,
        )
        try:
            memory = graph.query(
                prompt_text,
                args.language,
                evidence_limit=args.evidence_limit,
                expansion_depth=args.expansion_depth,
            )
        finally:
            graph.close()

        evidence = list(memory.get("evidence", []))
        evidence_lines = []
        for item in evidence:
            sentence = str(item.get("sentence", "")).strip()
            neighbors = [
                str(value).strip()
                for value in item.get("neighboring_sentences", [])
                if str(value).strip()
            ]
            if neighbors:
                evidence_lines.extend(f"- {value}" for value in neighbors)
            if sentence:
                evidence_lines.append(f"- {sentence}")
        if evidence_lines:
            augmented = (
                "Контекст памяти HEL (проверяемые фрагменты):\n"
                + "\n".join(evidence_lines)
                + "\n\nЗапрос:\n"
                + prompt_text
                + "\nОтвет:"
            )
            raw_prompt = augmented.encode("utf-8")
        memory_report = {
            "graph_revision": graph_revision,
            "evidence_count": len(evidence),
            "evidence": [
                {
                    "source_id": item.get("source_id"),
                    "source_sha256": item.get("source_sha256"),
                    "byte_start": item.get("byte_start"),
                    "byte_end": item.get("byte_end"),
                    "matched_domains": item.get("matched_domains"),
                }
                for item in evidence
            ],
            "interpretation": memory.get("interpretation"),
        }

    output = bytearray(raw_prompt)
    generated = bytearray()
    utf8_remaining = 0
    utf8_minimum = 0x80
    utf8_maximum = 0xBF
    utf8_pending_start: int | None = None
    with torch.inference_mode():
        initial_context = (
            bytes(output[-args.context_budget_bytes:])
            if args.context_budget_bytes
            else bytes(output)
        )
        if not initial_context:
            initial_context = b"\n"

        # Bound the temporary encoder working set before materializing the
        # prompt tree. Long prompts may be opted into with budget=0, but that
        # never bypasses the actual per-run memory budget.
        gpu_experts = [
            expert for expert in model.experts
            if next(expert.parameters()).device.type == "cuda"
        ]
        if gpu_experts:
            estimated_gpu_bytes = (
                max(expert.width for expert in gpu_experts)
                * len(initial_context) * 4 * 4
            )
            try:
                free_gpu, _ = torch.cuda.mem_get_info(device)
            except Exception:
                free_gpu = 0
            if estimated_gpu_bytes > max(0, int(free_gpu) - 512 * 1024 * 1024):
                for expert in gpu_experts:
                    expert.to(device=torch.device("cpu"))

        cpu_experts = [
            expert for expert in model.experts
            if next(expert.parameters()).device.type == "cpu"
        ]
        if cpu_experts:
            estimated_cpu_bytes = (
                max(expert.width for expert in cpu_experts)
                * len(initial_context) * 4 * 4
            )
            available_cpu = available_host_memory_bytes()
            if (
                available_cpu is not None
                and estimated_cpu_bytes > int(available_cpu * 0.50)
            ):
                raise MemoryError(
                    "The initial prompt/context tree is estimated to need "
                    f"{estimated_cpu_bytes:,} temporary RAM bytes, but only "
                    f"{available_cpu:,} bytes are currently available. "
                    "Reduce --context-budget-bytes or free system RAM."
                )

        stream_states = [
            FractalExpertStreamState(expert, initial_context)
            for expert in model.experts
        ]

        for _ in range(args.max_new_bytes):
            logits = None
            for state in stream_states:
                contribution = state.logits()
                if contribution.device != device:
                    contribution = contribution.to(device=device, non_blocking=True)
                logits = contribution if logits is None else logits + contribution
            if logits is None:
                raise RuntimeError("No active fractal expert is available for generation")
            logits = logits.float()
            allowed_bytes = utf8_allowed_mask(
                utf8_remaining, utf8_minimum, utf8_maximum, device
            )
            logits = logits.masked_fill(~allowed_bytes, float("-inf"))

            if args.greedy:
                next_byte = int(torch.argmax(logits).item())
            else:
                logits = logits / args.temperature
                if 0 < args.top_k < logits.numel():
                    values, _ = torch.topk(logits, args.top_k)
                    logits = logits.masked_fill(logits < values[-1], float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise RuntimeError("HEL Elastic Fractal produced invalid byte probabilities")
                next_byte = int(torch.multinomial(
                    probabilities, 1, generator=generator
                ).item())
            output.append(next_byte)
            generated.append(next_byte)
            previous_remaining = utf8_remaining
            (
                utf8_remaining,
                utf8_minimum,
                utf8_maximum,
            ) = advance_utf8_state(
                next_byte, utf8_remaining, utf8_minimum, utf8_maximum
            )
            if previous_remaining == 0 and utf8_remaining > 0:
                utf8_pending_start = len(generated) - 1
            elif utf8_remaining == 0:
                utf8_pending_start = None

            # The budget truncates only the initial prompt. Generated bytes
            # extend the context indefinitely using O(log N) binary-carry updates.
            for state in stream_states:
                state.append(next_byte)

    if utf8_pending_start is not None:
        del generated[utf8_pending_start:]
        del output[len(raw_prompt) + utf8_pending_start:]
    text = bytes(generated).decode("utf-8", errors="strict")
    if args.save_text is not None:
        args.save_text.parent.mkdir(parents=True, exist_ok=True)
        args.save_text.write_text(text, encoding="utf-8")
    if args.save_bytes is not None:
        args.save_bytes.parent.mkdir(parents=True, exist_ok=True)
        args.save_bytes.write_bytes(bytes(generated))

    training = metadata.get("training_state", {})
    architecture = metadata.get("architecture", {})
    active = len(architecture.get("active_branch_ids", []))
    print(text)
    print(json.dumps({
        "model": "HEL Elastic Fractal",
        "revision": metadata.get("revision_id"),
        "global_step": training.get("global_step"),
        "active_branches": active,
        "active_parameters": metadata.get("parameter_count_active"),
        "device": str(device),
        "cpu_threads": threads,
        "context_budget_bytes": args.context_budget_bytes,
        "generated_bytes": len(generated),
        "memory": memory_report,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
