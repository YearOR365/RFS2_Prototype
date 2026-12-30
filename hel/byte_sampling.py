from __future__ import annotations

import torch

from hel.fractal_instruct import EOS_ID


class UTF8Constraint:
    """Stateful byte constraint that permits only valid UTF-8 prefixes."""

    def __init__(self) -> None:
        self.pending = 0
        self.first_continuation = False
        self.minimum = 0x80
        self.maximum = 0xBF
        self.pending_start = 0

    def allowed_ids(self, device: torch.device) -> torch.Tensor:
        allowed = torch.zeros(259, dtype=torch.bool, device=device)
        if self.pending:
            low = self.minimum if self.first_continuation else 0x80
            high = self.maximum if self.first_continuation else 0xBF
            allowed[low : high + 1] = True
        else:
            allowed[0x20 : 0x7F] = True
            allowed[0x09] = True
            allowed[0x0A] = True
            allowed[0x0D] = True
            allowed[0xC2 : 0xE0] = True
            allowed[0xE0 : 0xF0] = True
            allowed[0xF0 : 0xF5] = True
            allowed[EOS_ID] = True
        return allowed

    def accept(self, byte_value: int, output_length_before: int) -> None:
        value = int(byte_value)
        if self.pending:
            low = self.minimum if self.first_continuation else 0x80
            high = self.maximum if self.first_continuation else 0xBF
            if not low <= value <= high:
                raise ValueError(
                    "UTF-8 constrained sampler accepted an illegal continuation byte"
                )
            self.first_continuation = False
            self.pending -= 1
            if self.pending == 0:
                self.minimum, self.maximum = 0x80, 0xBF
            return

        if value <= 0x7F:
            return

        self.pending_start = int(output_length_before)
        if 0xC2 <= value <= 0xDF:
            self.pending = 1
            self.first_continuation = False
            self.minimum, self.maximum = 0x80, 0xBF
        elif value == 0xE0:
            self.pending = 2
            self.first_continuation = True
            self.minimum, self.maximum = 0xA0, 0xBF
        elif value == 0xED:
            self.pending = 2
            self.first_continuation = True
            self.minimum, self.maximum = 0x80, 0x9F
        elif 0xE1 <= value <= 0xEC or 0xEE <= value <= 0xEF:
            self.pending = 2
            self.first_continuation = True
            self.minimum, self.maximum = 0x80, 0xBF
        elif value == 0xF0:
            self.pending = 3
            self.first_continuation = True
            self.minimum, self.maximum = 0x90, 0xBF
        elif value == 0xF4:
            self.pending = 3
            self.first_continuation = True
            self.minimum, self.maximum = 0x80, 0x8F
        elif 0xF1 <= value <= 0xF3:
            self.pending = 3
            self.first_continuation = True
            self.minimum, self.maximum = 0x80, 0xBF
        else:
            raise ValueError(f"Illegal UTF-8 lead byte: {value:#x}")


def sample_token(
    logits: torch.Tensor,
    constraint: UTF8Constraint,
    *,
    greedy: bool,
    temperature: float,
    top_k: int,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one legal byte while preserving the generator's historical policy."""
    temperature = float(temperature)
    top_k = int(top_k)
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if top_k < 0:
        raise ValueError("top_k cannot be negative")

    scores = logits.reshape(-1).float().clone()
    allowed = constraint.allowed_ids(scores.device)
    if scores.numel() != allowed.numel():
        raise ValueError(
            f"Expected {allowed.numel()} HEL logits, received {scores.numel()}"
        )
    scores[~allowed] = -torch.inf
    if not torch.isfinite(scores).any():
        raise RuntimeError("No legal next UTF-8 token is available")

    if greedy or temperature <= 0:
        return int(torch.argmax(scores).item())

    scores.div_(max(temperature, 1e-5))
    if top_k > 0 and top_k < scores.numel():
        values, indices = torch.topk(scores, top_k)
        restricted = torch.full_like(scores, -torch.inf)
        restricted[indices] = values
        scores = restricted
    probabilities = torch.softmax(scores, dim=-1)
    return int(
        torch.multinomial(
            probabilities,
            num_samples=1,
            generator=generator,
        ).item()
    )
