from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate UTF-8 bytes with a trained HEL fractal RFS2 model."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-bytes", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    if args.max_new_bytes < 0:
        raise ValueError("--max-new-bytes must be non-negative")
    if args.temperature <= 0:
        raise ValueError("--temperature must be greater than zero")
    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model, metadata, _ = load_fractal_rfs2(args.checkpoint, device=device)
    model.eval()
    context_bytes = model.config.context_bytes
    output = bytearray(args.prompt.encode("utf-8"))

    with torch.inference_mode():
        for _ in range(args.max_new_bytes):
            context = bytes(output[-context_bytes:])
            if len(context) < context_bytes:
                context = (b" " * (context_bytes - len(context))) + context
            input_tensor = torch.tensor(
                list(context), dtype=torch.uint8, device=device
            ).unsqueeze(0)
            logits = model.next_byte_logits(input_tensor)[0].float()

            if args.greedy:
                next_byte = int(torch.argmax(logits).item())
            else:
                logits = logits / args.temperature
                if 0 < args.top_k < logits.numel():
                    top_values, _ = torch.topk(logits, args.top_k)
                    cutoff = top_values[-1]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                next_byte = int(torch.multinomial(probabilities, 1).item())

            output.append(next_byte)

    print(output.decode("utf-8", errors="replace"))
    training_state = metadata.get("training_state", {})
    print(
        f"\n[HEL Fractal | checkpoint step={training_state.get('step', 'unknown')} "
        f"| device={device} | generated_bytes={args.max_new_bytes}]"
    )


if __name__ == "__main__":
    main()
