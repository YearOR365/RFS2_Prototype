from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

BYTE_VOCAB_SIZE = 259
EOS_ID = 256
BOS_ID = 257
PAD_ID = 258


def _sinusoidal(values: torch.Tensor, width: int, *, device: torch.device) -> torch.Tensor:
    """Unbounded deterministic position/level encoding; no learned length table."""
    positions = values.to(device=device, dtype=torch.float32).reshape(-1, 1)
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / width)
    )
    angles = positions * frequencies.reshape(1, -1)
    result = torch.zeros((positions.shape[0], width), device=device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(angles)
    result[:, 1::2] = torch.cos(angles[:, : result[:, 1::2].shape[1]])
    return result


class FractalMerge(nn.Module):
    """One learned merge law reused at every node and scale of a binary context tree."""

    def __init__(self, width: int, rank: int) -> None:
        super().__init__()
        if width < 64 or width % 2:
            raise ValueError("model width must be even and at least 64")
        if rank < 8 or rank > width:
            raise ValueError("fractal rank must be in [8, width]")
        self.width = int(width)
        self.rank = int(rank)
        self.left_factor = nn.Parameter(torch.empty(rank, width))
        self.right_factor = nn.Parameter(torch.empty(width, rank))
        self.relations = nn.Parameter(torch.ones(4, width))
        self.bias = nn.Parameter(torch.zeros(width))
        nn.init.xavier_uniform_(self.left_factor)
        nn.init.xavier_uniform_(self.right_factor)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.shape != right.shape or left.shape[-1] != self.width:
            raise ValueError("fractal children must have identical [..., width] shapes")
        joined = (
            left * self.relations[0]
            + right * self.relations[1]
            + (left * right) * self.relations[2]
            + (left + right) * self.relations[3]
        )
        low_rank = F.linear(joined, self.left_factor)
        return torch.tanh(F.linear(low_rank, self.right_factor, self.bias)) * (2.0 ** -0.5)


class FractalStreamStack:
    """Binary-counter state: O(log N) complete subtrees for incremental generation."""

    def __init__(self) -> None:
        self.nodes: dict[int, torch.Tensor] = {}

    def append(self, value: torch.Tensor, merge: FractalMerge) -> tuple[torch.Tensor, list[int]]:
        node = value
        level = 0
        events = [node]
        levels = [0]
        while level in self.nodes:
            left = self.nodes.pop(level)
            node = merge(left, node)
            level += 1
            events.append(node)
            levels.append(level)
        self.nodes[level] = node
        return torch.stack(events, dim=1), levels


def _build_fractal_events(
    tokens: torch.Tensor,
    merge: FractalMerge,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Build every complete aligned subtree; each is visible only at its right edge."""
    batch, length, width = tokens.shape
    if length < 1:
        raise ValueError("at least one token is required")
    times = torch.arange(length, device=tokens.device, dtype=torch.long)
    levels = torch.zeros(length, device=tokens.device, dtype=torch.long)
    values_by_level = [tokens]
    event_values = [tokens]
    event_times = [times]
    event_levels = [levels]

    current = tokens
    current_times = times
    level = 0
    while current.shape[1] >= 2:
        pairs = current.shape[1] // 2
        merged = merge(current[:, 0 : 2 * pairs : 2], current[:, 1 : 2 * pairs : 2])
        merged_times = current_times[1 : 2 * pairs : 2]
        merged_levels = torch.full_like(merged_times, level + 1)
        values_by_level.append(merged)
        event_values.append(merged)
        event_times.append(merged_times)
        event_levels.append(merged_levels)
        current = merged
        current_times = merged_times
        level += 1

    values = torch.cat(event_values, dim=1)
    all_times = torch.cat(event_times)
    all_levels = torch.cat(event_levels)
    order = torch.argsort(all_times, stable=True)
    values = values.index_select(1, order)
    sorted_times = all_times.index_select(0, order)
    sorted_levels = all_levels.index_select(0, order)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    token_positions = inverse[:length]
    return values, sorted_times, sorted_levels, values_by_level, token_positions


def _stack_from_pyramid(values_by_level: list[torch.Tensor], token_count: int) -> FractalStreamStack:
    stack = FractalStreamStack()
    offset = 0
    for level in range(token_count.bit_length() - 1, -1, -1):
        block_size = 1 << level
        if token_count & block_size:
            index = offset // block_size
            if level >= len(values_by_level) or index >= values_by_level[level].shape[1]:
                raise RuntimeError("fractal prefix stack could not be reconstructed")
            stack.nodes[level] = values_by_level[level][:, index, :]
            offset += block_size
    if offset != token_count:
        raise RuntimeError("fractal prefix stack did not consume the input sequence")
    return stack


class FractalKVCache:
    """Geometrically growing per-layer KV storage, bounded by a per-run byte budget."""

    def __init__(self, key: torch.Tensor, value: torch.Tensor, max_bytes: int | None = None) -> None:
        self.batch, self.heads, self.length, self.head_width = key.shape
        self.max_bytes = max_bytes
        self.element_size = key.element_size()
        initial_capacity = max(16, self.length)
        self._check_budget(initial_capacity)
        self.capacity = initial_capacity
        self.key = torch.empty(
            (self.batch, self.heads, self.capacity, self.head_width),
            dtype=key.dtype,
            device=key.device,
        )
        self.value = torch.empty_like(self.key)
        self.key[:, :, : self.length].copy_(key)
        self.value[:, :, : self.length].copy_(value)

    def _check_budget(self, capacity: int, *, include_current: bool = False) -> None:
        if self.max_bytes is None:
            return
        required = (
            2
            * self.batch
            * self.heads
            * capacity
            * self.head_width
            * self.element_size
        )
        if include_current:
            required += (
                2
                * self.batch
                * self.heads
                * self.capacity
                * self.head_width
                * self.element_size
            )
        if required > self.max_bytes:
            raise MemoryError(
                f"KV cache needs {required:,} bytes in this layer; "
                f"its execution budget is {self.max_bytes:,} bytes"
            )

    def append(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = int(key.shape[2])
        needed = self.length + count
        if needed > self.capacity:
            capacity = max(needed, self.capacity * 2)
            self._check_budget(capacity, include_current=True)
            new_key = torch.empty(
                (self.batch, self.heads, capacity, self.head_width),
                dtype=self.key.dtype,
                device=self.key.device,
            )
            new_value = torch.empty_like(new_key)
            new_key[:, :, : self.length].copy_(self.key[:, :, : self.length])
            new_value[:, :, : self.length].copy_(self.value[:, :, : self.length])
            self.key = new_key
            self.value = new_value
            self.capacity = capacity
        self.key[:, :, self.length : needed].copy_(key)
        self.value[:, :, self.length : needed].copy_(value)
        self.length = needed
        return self.key[:, :, : self.length], self.value[:, :, : self.length]


@dataclass
class FractalGenerationState:
    caches: list[FractalKVCache]
    stacks: list[FractalStreamStack]
    position: int


class FractalCausalBlock(nn.Module):
    """Causal attention over bytes and recursively composed, time-stamped subtrees."""

    def __init__(
        self,
        input_width: int,
        width: int,
        heads: int,
        ff_mult: int,
        fractal_rank: int,
        dropout: float,
        initial_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("each fractal block width must be divisible by attention heads")
        self.input_width = int(input_width)
        self.width = int(width)
        self.heads = heads
        self.head_width = width // heads
        if input_width == width:
            self.input_projection = nn.Identity()
        else:
            self.input_projection = nn.Linear(input_width, width)
            nn.init.zeros_(self.input_projection.weight)
            nn.init.zeros_(self.input_projection.bias)
            with torch.no_grad():
                common = min(input_width, width)
                self.input_projection.weight[:common, :common].copy_(
                    torch.eye(common, dtype=self.input_projection.weight.dtype)
                )
        self.fractal = FractalMerge(width, fractal_rank)
        self.norm_attention = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.norm_ff = nn.LayerNorm(width)
        hidden = width * ff_mult
        self.ff_in = nn.Linear(width, hidden)
        self.ff_out = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(float(initial_scale)))

    def _add_position(self, events: torch.Tensor, times: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        encoding = _sinusoidal(times, self.width, device=events.device)
        encoding = encoding + 0.25 * _sinusoidal(levels, self.width, device=events.device)
        return events + encoding.to(dtype=events.dtype).unsqueeze(0)

    def _project_qkv(self, events: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = events.shape
        values = self.qkv(self.norm_attention(events))
        values = values.view(batch, length, 3, self.heads, self.head_width)
        values = values.permute(2, 0, 3, 1, 4)
        return values.unbind(0)

    def _finish(self, events: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        attended = attended.transpose(1, 2).contiguous().view(events.shape)
        hidden = events + self.residual_scale * self.dropout(self.attention_out(attended))
        feed_forward = self.ff_out(F.gelu(self.ff_in(self.norm_ff(hidden))))
        return hidden + self.residual_scale * self.dropout(feed_forward)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        return_state: bool = False,
        cache_budget_bytes: int | None = None,
    ) -> Any:
        tokens = self.input_projection(tokens)
        events, times, levels, values_by_level, token_positions = _build_fractal_events(
            tokens, self.fractal
        )
        events = self._add_position(events, times, levels)
        query, key, value = self._project_qkv(events)
        event_count = events.shape[1]
        token_count = int(token_positions.numel())
        # Summary events are context keys/values. Their query-side transformer
        # outputs are never consumed: only raw-byte positions are returned to
        # the next block and to the language-model head. Avoid calculating those
        # unused summary outputs while preserving the exact event-causal mask.
        query = query.index_select(2, token_positions)
        token_events = events.index_select(1, token_positions)
        key_positions = torch.arange(event_count, device=events.device)
        dropout_p = self.dropout.p if self.training else 0.0
        # The short-window fast path uses one dense mask. For large contexts,
        # construct only the current 128-query mask so peak memory stays bounded.
        score_workspace = (
            int(query.shape[0]) * int(query.shape[1])
            * int(token_count) * int(event_count) * 4
        )
        if score_workspace <= 32 * 1024 * 1024:
            allowed = key_positions.unsqueeze(0) <= token_positions.unsqueeze(1)
            attended = F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=dropout_p,
            )
            token_output = self._finish(token_events, attended)
        else:
            chunk_size = 128
            output_chunks: list[torch.Tensor] = []
            for query_start in range(0, token_count, chunk_size):
                query_end = min(token_count, query_start + chunk_size)
                query_positions = token_positions[query_start:query_end]
                allowed_chunk = (
                    key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
                )
                attended_chunk = F.scaled_dot_product_attention(
                    query[:, :, query_start:query_end, :],
                    key,
                    value,
                    attn_mask=allowed_chunk.unsqueeze(0).unsqueeze(0),
                    dropout_p=dropout_p,
                )
                output_chunks.append(
                    self._finish(
                        token_events[:, query_start:query_end, :],
                        attended_chunk,
                    )
                )
            token_output = torch.cat(output_chunks, dim=1)
        if not return_state:
            return token_output
        cache = FractalKVCache(key.detach(), value.detach(), cache_budget_bytes)
        stack = _stack_from_pyramid(values_by_level, tokens.shape[1])
        return token_output, cache, stack

    def forward_step(
        self,
        token_state: torch.Tensor,
        position: int,
        stack: FractalStreamStack,
        cache: FractalKVCache,
    ) -> tuple[torch.Tensor, FractalKVCache]:
        token_state = self.input_projection(token_state).squeeze(1)
        new_events, event_levels = stack.append(token_state, self.fractal)
        count = new_events.shape[1]
        position_tensor = torch.tensor([int(position)], dtype=torch.long, device=token_state.device)
        token_output: torch.Tensor | None = None
        # Append every event to KV in causal order. Only the first event is a
        # raw byte token whose query output is consumed; same-position recursive
        # summaries are context keys/values for later tokens, so their query
        # attention and feed-forward outputs can be skipped exactly.
        for event_index in range(count):
            level = int(event_levels[event_index])
            level_tensor = torch.tensor([level], dtype=torch.long, device=token_state.device)
            event = new_events[:, event_index : event_index + 1, :]
            event = self._add_position(event, position_tensor, level_tensor)
            query, key, value = self._project_qkv(event)
            all_key, all_value = cache.append(key, value)
            if event_index == 0:
                attended = F.scaled_dot_product_attention(
                    query, all_key, all_value, dropout_p=0.0
                )
                token_output = self._finish(event, attended)
        if token_output is None:
            raise RuntimeError("fractal stream produced no raw-token event")
        return token_output[:, 0, :], cache


class HELFractalInstructModel(nn.Module):
    """Growing byte-level instruction LM with a causal fractal context pyramid.

    Each added block may increase width and fractal rank. There is no global
    architecture depth/width cap; operation size is limited by per-run budgets.
    """

    def __init__(
        self,
        *,
        width: int = 320,
        heads: int = 5,
        ff_mult: int = 3,
        block_ranks: list[int] | tuple[int, ...] = (80, 80, 80, 80),
        block_widths: list[int] | tuple[int, ...] | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if width < 64 or width % 2 or width % heads:
            raise ValueError("base width must be even, >=64, and divisible by heads")
        if not block_ranks:
            raise ValueError("at least one fractal block is required")
        widths = list(block_widths) if block_widths is not None else [int(width)] * len(block_ranks)
        ranks = [int(value) for value in block_ranks]
        if len(widths) != len(ranks):
            raise ValueError("block_widths and block_ranks must have equal lengths")
        if widths[0] != int(width):
            raise ValueError("the first block width must equal the base embedding width")
        for value, rank in zip(widths, ranks):
            if value < 64 or value % 2 or value % heads or rank < 8 or rank > value:
                raise ValueError("invalid width/head/rank in block catalogue")

        self.width = int(width)
        self.heads = int(heads)
        self.ff_mult = int(ff_mult)
        self.dropout_rate = float(dropout)
        self.embedding = nn.Embedding(BYTE_VOCAB_SIZE, self.width)
        self.blocks = nn.ModuleList()
        input_width = self.width
        for output_width, rank in zip(widths, ranks):
            self.blocks.append(
                FractalCausalBlock(
                    input_width,
                    output_width,
                    self.heads,
                    self.ff_mult,
                    rank,
                    self.dropout_rate,
                )
            )
            input_width = output_width
        self.final_norm = nn.LayerNorm(input_width)
        self.lm_head = nn.Linear(input_width, BYTE_VOCAB_SIZE, bias=False)
        self._growth_previous: tuple[nn.Module, nn.Module] | None = None
        self.reset_output_parameters()

    def reset_output_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    @property
    def current_width(self) -> int:
        return int(self.blocks[-1].width)

    @property
    def block_ranks(self) -> list[int]:
        return [int(block.fractal.rank) for block in self.blocks]

    @property
    def block_widths(self) -> list[int]:
        return [int(block.width) for block in self.blocks]

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def add_growth_block(self, rank: int, width_increment: int = 40) -> None:
        if self._growth_previous is not None:
            raise RuntimeError("a growth candidate is already open")
        previous_width = self.current_width
        new_width = previous_width + int(width_increment)
        if width_increment <= 0 or new_width % 2 or new_width % self.heads:
            raise ValueError("growth width increment must keep width even and divisible by heads")
        if rank < 8 or rank > new_width:
            raise ValueError("growth rank must be in [8, new_width]")

        candidate = FractalCausalBlock(
            previous_width,
            new_width,
            self.heads,
            self.ff_mult,
            int(rank),
            self.dropout_rate,
            initial_scale=0.02,
        ).to(device=self.embedding.weight.device, dtype=self.embedding.weight.dtype)
        new_norm = nn.LayerNorm(new_width).to(
            device=self.embedding.weight.device,
            dtype=self.embedding.weight.dtype,
        )
        new_head = nn.Linear(new_width, BYTE_VOCAB_SIZE, bias=False).to(
            device=self.embedding.weight.device,
            dtype=self.embedding.weight.dtype,
        )
        with torch.no_grad():
            new_norm.weight[:previous_width].copy_(self.final_norm.weight)
            new_norm.bias[:previous_width].copy_(self.final_norm.bias)
            if new_width > previous_width:
                new_norm.weight[previous_width:].fill_(1.0)
                new_norm.bias[previous_width:].zero_()
            new_head.weight.zero_()
            new_head.weight[:, :previous_width].copy_(self.lm_head.weight)

        self._growth_previous = (self.final_norm, self.lm_head)
        self.blocks.append(candidate)
        self.final_norm = new_norm
        self.lm_head = new_head

    def accept_growth_block(self) -> None:
        if self._growth_previous is None:
            raise RuntimeError("no growth candidate is awaiting publication")
        self._growth_previous = None

    def remove_growth_block(self) -> None:
        if len(self.blocks) <= 1 or self._growth_previous is None:
            raise RuntimeError("no removable growth candidate is open")
        del self.blocks[-1]
        self.final_norm, self.lm_head = self._growth_previous
        self._growth_previous = None

    def forward(self, input_ids: torch.Tensor, *, candidate_only: bool = False) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [batch, positive sequence length]")
        if candidate_only:
            if len(self.blocks) < 2:
                raise RuntimeError("candidate-only forward requires a growth block")
            with torch.no_grad():
                hidden = self.embedding(input_ids)
                for block in list(self.blocks)[:-1]:
                    block.eval()
                    hidden = block(hidden)
            self.blocks[-1].train(self.training)
            hidden = self.blocks[-1](hidden)
        else:
            hidden = self.embedding(input_ids)
            for block in self.blocks:
                hidden = block(hidden)
        return self.lm_head(self.final_norm(hidden))

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        cache_budget_bytes: int | None = None,
    ) -> tuple[torch.Tensor, FractalGenerationState]:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("generation prefill expects [1, positive sequence length]")
        hidden = self.embedding(input_ids)
        caches: list[FractalKVCache] = []
        stacks: list[FractalStreamStack] = []
        per_layer_budget = (
            None if cache_budget_bytes is None
            else max(1, int(cache_budget_bytes) // max(1, len(self.blocks)))
        )
        for block in self.blocks:
            hidden, cache, stack = block(
                hidden,
                return_state=True,
                cache_budget_bytes=per_layer_budget,
            )
            caches.append(cache)
            stacks.append(stack)
        logits = self.lm_head(self.final_norm(hidden[:, -1, :]))
        return logits, FractalGenerationState(caches, stacks, int(input_ids.shape[1]))

    @torch.no_grad()
    def advance(
        self,
        token_id: int,
        state: FractalGenerationState,
    ) -> tuple[torch.Tensor, FractalGenerationState]:
        device = self.embedding.weight.device
        token = torch.tensor([[int(token_id)]], dtype=torch.long, device=device)
        hidden = self.embedding(token)
        caches: list[FractalKVCache] = []
        for index, block in enumerate(self.blocks):
            hidden, cache = block.forward_step(
                hidden,
                state.position,
                state.stacks[index],
                state.caches[index],
            )
            caches.append(cache)
        logits = self.lm_head(self.final_norm(hidden))
        return logits, FractalGenerationState(caches, state.stacks, state.position + 1)

def model_config(model: HELFractalInstructModel) -> dict[str, Any]:
    return {
        "architecture": "HEL-FRACTAL-INSTRUCT-CAUSAL-v1",
        "tokenizer": "UTF8-BYTE-ALPHABET-v1",
        "vocab_size": BYTE_VOCAB_SIZE,
        "width": model.width,
        "current_width": model.current_width,
        "heads": model.heads,
        "ff_mult": model.ff_mult,
        "block_ranks": model.block_ranks,
        "block_widths": model.block_widths,
        "dropout": model.dropout_rate,
        "context_policy": "unbounded-by-architecture; per-run resource budget",
        "growth_policy": "append-only fractal causal blocks; width and rank can grow",
        "fractal_policy": "binary-aligned-subtrees; shared-merge-law-per-block",
    }
