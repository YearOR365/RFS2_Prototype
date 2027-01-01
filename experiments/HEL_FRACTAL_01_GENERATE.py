from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from experiments.HEL_FRACTAL_01_MODEL import load_fractal_rfs2


@dataclass
class UTF8DecoderState:
    """Small UTF-8 DFA state for validating and constraining emitted bytes."""

    continuation_bytes_remaining: int = 0
    next_byte_min: int = 0x80
    next_byte_max: int = 0xBF

    @property
    def is_complete(self) -> bool:
        return self.continuation_bytes_remaining == 0

    def allowed_next_bytes(self, remaining_budget: int) -> tuple[int, ...]:
        """Return legal next bytes without allowing a sequence to exceed the budget.

        remaining_budget includes the byte selected by this call. A leading byte is
        therefore offered only when all of its continuation bytes still fit.
        """
        if remaining_budget < 1:
            return ()

        if self.continuation_bytes_remaining:
            if remaining_budget < self.continuation_bytes_remaining:
                return ()
            return tuple(range(self.next_byte_min, self.next_byte_max + 1))

        allowed = list(range(0x00, 0x80))
        if remaining_budget >= 2:
            allowed.extend(range(0xC2, 0xE0))
        if remaining_budget >= 3:
            allowed.extend(range(0xE0, 0xF0))
        if remaining_budget >= 4:
            allowed.extend(range(0xF0, 0xF5))
        return tuple(allowed)

    def consume(self, value: int) -> None:
        """Advance the DFA or reject a byte that would make the stream invalid."""
        if type(value) is not int or not 0 <= value <= 0xFF:
            raise ValueError("UTF-8 byte must be an integer in the range 0..255")

        if self.continuation_bytes_remaining:
            if not self.next_byte_min <= value <= self.next_byte_max:
                raise ValueError(f"Invalid UTF-8 continuation byte: 0x{value:02X}")
            self.continuation_bytes_remaining -= 1
            self.next_byte_min = 0x80
            self.next_byte_max = 0xBF
            return

        if value <= 0x7F:
            return
        if 0xC2 <= value <= 0xDF:
            self.continuation_bytes_remaining = 1
            return
        if value == 0xE0:
            self.continuation_bytes_remaining = 2
            self.next_byte_min, self.next_byte_max = 0xA0, 0xBF
            return
        if 0xE1 <= value <= 0xEC or 0xEE <= value <= 0xEF:
            self.continuation_bytes_remaining = 2
            return
        if value == 0xED:
            self.continuation_bytes_remaining = 2
            self.next_byte_min, self.next_byte_max = 0x80, 0x9F
            return
        if value == 0xF0:
            self.continuation_bytes_remaining = 3
            self.next_byte_min, self.next_byte_max = 0x90, 0xBF
            return
        if 0xF1 <= value <= 0xF3:
            self.continuation_bytes_remaining = 3
            return
        if value == 0xF4:
            self.continuation_bytes_remaining = 3
            self.next_byte_min, self.next_byte_max = 0x80, 0x8F
            return

        raise ValueError(f"Invalid UTF-8 leading byte: 0x{value:02X}")


def constrain_next_byte_logits(
    logits: torch.Tensor,
    decoder_state: UTF8DecoderState,
    remaining_budget: int,
) -> torch.Tensor:
    """Set invalid byte logits to negative infinity before greedy/top-k sampling."""
    if logits.ndim != 1 or logits.numel() != 256:
        raise ValueError("Expected one-dimensional logits for exactly 256 byte values")
    allowed = decoder_state.allowed_next_bytes(remaining_budget)
    if not allowed:
        raise RuntimeError(
            "No UTF-8 continuation can complete within the remaining byte budget"
        )

    indices = torch.tensor(allowed, dtype=torch.long, device=logits.device)
    constrained = torch.full_like(logits, float("-inf"))
    constrained[indices] = logits[indices]
    return constrained


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate text with a trained HEL fractal RFS2 model. "
            "Strict UTF-8 byte constraints are enabled by default."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-bytes", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument(
        "--raw-bytes",
        action="store_true",
        help="Disable UTF-8 constraints for raw-byte diagnostics; output uses replacement decoding.",
    )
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
    prompt_bytes = args.prompt.encode("utf-8")
    if not prompt_bytes:
        raise ValueError("--prompt must contain at least one UTF-8 byte")
    output = bytearray(prompt_bytes)
    stream_state = model.new_stream_state()
    stream_state.extend(prompt_bytes)
    decoder_state = None if args.raw_bytes else UTF8DecoderState()

    with torch.inference_mode():
        for index in range(args.max_new_bytes):
            logits = model.next_byte_logits_from_state(stream_state)[0].float()
            if decoder_state is not None:
                logits = constrain_next_byte_logits(
                    logits,
                    decoder_state,
                    args.max_new_bytes - index,
                )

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

            if decoder_state is not None:
                decoder_state.consume(next_byte)
            output.append(next_byte)
            stream_state.append(next_byte)

    if decoder_state is not None:
        if not decoder_state.is_complete:
            raise RuntimeError("Generation ended inside a UTF-8 code point")
        decoded_output = output.decode("utf-8")
        decoding_mode = "utf8-strict"
    else:
        decoded_output = output.decode("utf-8", errors="replace")
        decoding_mode = "raw-bytes"

    print(decoded_output)
    training_state = metadata.get("training_state", {})
    print(
        f"\n[HEL Fractal | checkpoint step={training_state.get('step', 'unknown')} "
        f"| device={device} | generated_bytes={args.max_new_bytes} "
        f"| decoding={decoding_mode}]"
    )


if __name__ == "__main__":
    main()
