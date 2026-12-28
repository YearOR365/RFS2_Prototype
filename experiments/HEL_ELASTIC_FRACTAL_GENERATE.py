from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from hel.elastic_fractal import load_elastic_rfs2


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
    parser.add_argument("--save-text", type=Path)
    parser.add_argument("--save-bytes", type=Path)
    args = parser.parse_args()

    if args.max_new_bytes < 0:
        raise ValueError("--max-new-bytes must be non-negative")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    if args.top_k < 0 or args.context_budget_bytes < 0:
        raise ValueError("--top-k and context budget must be non-negative")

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

    output = bytearray(raw_prompt)
    generated = bytearray()
    with torch.inference_mode():
        for _ in range(args.max_new_bytes):
            if args.context_budget_bytes:
                context_bytes = bytes(output[-args.context_budget_bytes:])
            else:
                context_bytes = bytes(output)
            if not context_bytes:
                context_bytes = b"\n"
            context = torch.tensor(
                list(context_bytes), dtype=torch.long, device=device
            ).unsqueeze(0)
            logits = model.next_byte_logits(context)[0].float()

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

    text = bytes(generated).decode("utf-8", errors="replace")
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
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
