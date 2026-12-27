from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.HEL_FRACTAL_02_200M_MODEL import load_fractal_200m_rfs2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate UTF-8 bytes with HEL Fractal 200M v0.2."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", type=str)
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        help="Read UTF-8 prompt from a file.",
    )
    parser.add_argument("--max-new-bytes", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--save-bytes", type=Path)
    parser.add_argument("--save-text", type=Path)
    args = parser.parse_args()

    if args.max_new_bytes < 0:
        raise ValueError("--max-new-bytes must be non-negative")
    if args.temperature <= 0:
        raise ValueError("--temperature must be greater than zero")
    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative")

    if args.prompt_file is not None:
        if args.prompt_file.is_symlink() or not args.prompt_file.is_file():
            raise FileNotFoundError(f"Prompt file is missing or unsafe: {args.prompt_file}")
        prompt_text = args.prompt_file.read_text(encoding="utf-8-sig")
    else:
        prompt_text = args.prompt
    prompt_bytes = prompt_text.encode("utf-8")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model, metadata, _ = load_fractal_200m_rfs2(args.checkpoint, device=device)
    model.eval()
    context_bytes = model.config.context_bytes
    output = bytearray(prompt_bytes)

    with torch.inference_mode():
        for _ in range(args.max_new_bytes):
            context = bytes(output[-context_bytes:])
            if len(context) < context_bytes:
                context = (b" " * (context_bytes - len(context))) + context
            input_tensor = torch.tensor(
                list(context),
                dtype=torch.uint8,
                device=device,
            ).unsqueeze(0)
            logits = model.next_byte_logits(input_tensor)[0].float()

            if args.greedy:
                next_byte = int(torch.argmax(logits).item())
            else:
                logits = logits / args.temperature
                if 0 < args.top_k < logits.numel():
                    top_values, _ = torch.topk(logits, args.top_k)
                    cutoff = top_values[-1]
                    logits = logits.masked_fill(
                        logits < cutoff,
                        float("-inf"),
                    )
                probabilities = torch.softmax(logits, dim=-1)
                next_byte = int(torch.multinomial(probabilities, 1).item())
            output.append(next_byte)

    generated_bytes = bytes(output[len(prompt_bytes):])
    if args.save_bytes is not None:
        args.save_bytes.parent.mkdir(parents=True, exist_ok=True)
        args.save_bytes.write_bytes(generated_bytes)
        print(f"[Saved raw continuation bytes: {args.save_bytes.resolve()}]")

    try:
        generated_text = generated_bytes.decode("utf-8", errors="strict")
        utf8_status = "valid"
    except UnicodeDecodeError as exc:
        generated_text = generated_bytes.decode("utf-8", errors="replace")
        if exc.reason == "unexpected end of data" and exc.end == len(generated_bytes):
            utf8_status = f"incomplete final sequence at byte {exc.start}"
        else:
            utf8_status = f"invalid UTF-8 at byte {exc.start}: {exc.reason}"

    if args.save_text is not None:
        args.save_text.parent.mkdir(parents=True, exist_ok=True)
        args.save_text.write_text(generated_text, encoding="utf-8")
        print(f"[Saved UTF-8 continuation: {args.save_text.resolve()}]")

    training_state = metadata.get("training_state", {})
    print(f"[Continuation JSON-escaped]: {json.dumps(generated_text, ensure_ascii=True)}")
    print(
        f"[HEL Fractal 0.2 | parameters={model.parameter_count():,} "
        f"| checkpoint_step={training_state.get('step', 'unknown')} "
        f"| device={device} | generated_bytes={len(generated_bytes)} "
        f"| generated_utf8={utf8_status}]"
    )


if __name__ == "__main__":
    main()
