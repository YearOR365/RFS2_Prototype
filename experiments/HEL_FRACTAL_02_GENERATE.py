from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

from experiments.HEL_FRACTAL_01_GENERATE import (
    UTF8DecoderState,
    constrain_next_byte_logits,
)
from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2


def generate(
    model,
    prompt_bytes: bytes,
    *,
    max_new_bytes: int,
    temperature: float,
    top_k: int,
    greedy: bool,
    strict_utf8: bool,
    seed: int,
) -> bytes:
    context_size = model.config.context_bytes
    if len(prompt_bytes) < context_size:
        raise ValueError(
            f"Prompt is {len(prompt_bytes)} bytes, but this checkpoint was trained "
            f"with a fixed {context_size}-byte context. Supply at least {context_size} "
            "valid UTF-8 prompt bytes; short-context zero padding is intentionally disabled."
        )
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 256:
        raise ValueError("top_k must be an integer in [0, 256]")

    # Keep exactly the context length used by the training objective. Never let
    # HELFractalModel._ensure_context_capacity silently grow the inference topology.
    rolling_context = prompt_bytes[-context_size:]
    context_tensor = torch.tensor(
        list(rolling_context), dtype=torch.uint8, device=model.bit_atoms.device
    ).unsqueeze(0)
    decoder = UTF8DecoderState() if strict_utf8 else None
    generator = torch.Generator(device=model.bit_atoms.device).manual_seed(seed)
    output = bytearray()

    model.eval()
    with torch.inference_mode():
        for index in range(max_new_bytes):
            logits = model.next_byte_logits(context_tensor)[0].float()
            if decoder is not None:
                logits = constrain_next_byte_logits(
                    logits, decoder, max_new_bytes - index
                )
            if greedy:
                next_byte = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k and top_k < logits.numel():
                    top_values = torch.topk(logits, top_k).values
                    logits = logits.masked_fill(
                        logits < top_values[-1], float("-inf")
                    )
                probabilities = torch.softmax(logits, dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise FloatingPointError("Non-finite probability during generation")
                next_byte = int(
                    torch.multinomial(
                        probabilities, num_samples=1, generator=generator
                    ).item()
                )

            if decoder is not None:
                decoder.consume(next_byte)
            output.append(next_byte)

            # A bounded, fixed-size window. This exactly matches the trained
            # context topology at every autoregressive step.
            context_tensor = torch.cat(
                (
                    context_tensor[:, 1:],
                    torch.tensor(
                        [[next_byte]],
                        dtype=torch.uint8,
                        device=model.bit_atoms.device,
                    ),
                ),
                dim=1,
            )
            if context_tensor.shape[1] != context_size:
                raise RuntimeError("Rolling context length changed unexpectedly")

    if decoder is not None and not decoder.is_complete:
        raise RuntimeError("UTF-8 generation ended inside a code point")
    return bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate with a fixed-width rolling context for HEL Fractal 0.2."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", type=str)
    prompt_group.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-bytes", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--raw-bytes", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    if args.prompt_file:
        if args.prompt_file.is_symlink() or not args.prompt_file.is_file():
            raise FileNotFoundError(f"Unsafe or missing prompt file: {args.prompt_file}")
        prompt = args.prompt_file.read_bytes()
    else:
        prompt = args.prompt.encode("utf-8")
    # Require the entire prompt to be well-formed before using its last context bytes.
    prompt.decode("utf-8", errors="strict")

    model, metadata, _ = load_fractal_rfs2(args.checkpoint, device=device)
    generated = generate(
        model,
        prompt,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        greedy=args.greedy,
        strict_utf8=not args.raw_bytes,
        seed=args.seed,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(generated)
    else:
        text = generated.decode("utf-8", errors="replace")
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")

    print(
        f"[HEL Fractal | step={metadata.get('training_state', {}).get('step', 'unknown')} "
        f"| context_bytes={model.config.context_bytes} | device={device} "
        f"| generated_bytes={len(generated)} "
        f"| decoding={'raw' if args.raw_bytes else 'strict-utf8'}]",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
