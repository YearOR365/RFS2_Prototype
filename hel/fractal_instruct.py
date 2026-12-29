from __future__ import annotations

import math
from collections import OrderedDict, deque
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
    *,
    summary_length: int | None = None,
    geometry: FractalEventGeometry | None = None,
    selected_only: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    torch.Tensor,
    list[torch.Tensor],
]:
    """Build learned recursive values using reusable, value-independent geometry."""
    batch, length, width = tokens.shape
    if batch < 1 or length < 1 or width < 1:
        raise ValueError("fractal event construction requires non-empty [batch, length, width]")
    summary_count = length if summary_length is None else int(summary_length)
    if summary_count < 0 or summary_count > length:
        raise ValueError("summary_length must be within the token sequence")
    if geometry is None:
        geometry = _get_fractal_event_geometry(
            length,
            summary_count,
            device=tokens.device,
            local_window=0,
            query_tile=0,
            prefix_mode=False,
        )

    values_by_level = [tokens]
    event_values = [tokens]
    current = tokens[:, :summary_count, :]
    while current.shape[1] >= 2:
        pairs = current.shape[1] // 2
        merged = merge(current[:, 0 : 2 * pairs : 2], current[:, 1 : 2 * pairs : 2])
        values_by_level.append(merged)
        event_values.append(merged)
        current = merged

    if len(values_by_level) != len(geometry.event_positions_by_level):
        raise RuntimeError("Fractal value pyramid and cached event geometry have different depths")

    # FPM consumes only raw token events and the unique recursive summaries
    # referenced by its tile layouts. Keep the complete learned pyramid above,
    # but do not materialize/reorder every unused summary activation.
    if selected_only and geometry.selected_events is not None:
        if (
            geometry.selected_summary_nodes is None
            or geometry.selected_summary_times is None
            or geometry.selected_summary_levels is None
        ):
            raise RuntimeError("FPM selected-event geometry is incomplete")
        selected_values = [tokens]
        for node_level, node_index in geometry.selected_summary_nodes:
            if node_level >= len(values_by_level):
                raise RuntimeError("FPM selected summary references a missing pyramid level")
            level_values = values_by_level[node_level]
            if node_index < 0 or node_index >= int(level_values.shape[1]):
                raise RuntimeError("FPM selected summary references a missing node")
            selected_values.append(level_values[:, node_index : node_index + 1, :])
        values = (
            torch.cat(selected_values, dim=1)
            if len(selected_values) > 1
            else tokens
        )
        selected_times = torch.cat(
            (geometry.raw_times, geometry.selected_summary_times), dim=0
        )
        selected_levels = torch.cat(
            (geometry.raw_levels, geometry.selected_summary_levels), dim=0
        )
        if values.shape[1] != selected_times.numel() or values.shape[1] != selected_levels.numel():
            raise RuntimeError("FPM selected event values and position metadata disagree")
        return (
            values,
            selected_times,
            selected_levels,
            values_by_level,
            geometry.token_positions,
            list(geometry.event_positions_by_level),
        )

    # Dense mode and the explicit reference path retain the complete time-sorted
    # event sequence. This remains the compatibility/reference implementation.
    values = torch.cat(event_values, dim=1).index_select(1, geometry.order)
    return (
        values,
        geometry.times,
        geometry.levels,
        values_by_level,
        geometry.token_positions,
        list(geometry.event_positions_by_level),
    )

def _canonical_prefix_cover(prefix_length: int) -> list[tuple[int, int, int]]:
    """Return the unique left-to-right dyadic cover of [0, prefix_length).

    Each tuple is (segment_start, level, node_index). The selected nodes are
    non-overlapping, aligned, and cover every byte in the prefix exactly once.
    """
    length = int(prefix_length)
    if length < 0:
        raise ValueError("prefix_length cannot be negative")
    cover: list[tuple[int, int, int]] = []
    start = 0
    while start < length:
        remaining_level = (length - start).bit_length() - 1
        if start == 0:
            level = remaining_level
        else:
            alignment_level = (start & -start).bit_length() - 1
            level = min(remaining_level, alignment_level)
        size = 1 << level
        cover.append((start, level, start // size))
        start += size
    if start != length:
        raise RuntimeError("canonical fractal prefix cover did not consume its prefix")
    return cover


_FRACTAL_GEOMETRY_CACHE: OrderedDict[tuple[Any, ...], FractalEventGeometry] = OrderedDict()
_FRACTAL_GEOMETRY_CACHE_MAX_ENTRIES = 8


def _get_fractal_event_geometry(
    length: int,
    summary_count: int,
    *,
    device: torch.device,
    local_window: int,
    query_tile: int,
    prefix_mode: bool,
) -> FractalEventGeometry:
    """Cache only deterministic index/mask geometry; learned values are always recomputed."""
    length = int(length)
    summary_count = int(summary_count)
    local_window = int(local_window) if prefix_mode else 0
    query_tile = int(query_tile) if prefix_mode else 0
    if length < 1 or summary_count < 0 or summary_count > length:
        raise ValueError("Invalid fractal event geometry dimensions")
    if prefix_mode and (local_window < 1 or query_tile < 1):
        raise ValueError("FPM geometry requires positive local_window and query_tile")

    device_key = str(device)
    if device.type == "cuda" and device.index is None:
        device_key = f"cuda:{torch.cuda.current_device()}"
    cache_key = (
        device_key,
        length,
        summary_count,
        bool(prefix_mode),
        local_window,
        query_tile,
    )
    cached = _FRACTAL_GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        _FRACTAL_GEOMETRY_CACHE.move_to_end(cache_key)
        return cached

    times = torch.arange(length, device=device, dtype=torch.long)
    levels = torch.zeros(length, device=device, dtype=torch.long)
    event_times = [times]
    event_levels = [levels]
    level_counts = [length]

    current_times = torch.arange(summary_count, device=device, dtype=torch.long)
    level = 0
    while current_times.numel() >= 2:
        pairs = int(current_times.numel()) // 2
        merged_times = current_times[1 : 2 * pairs : 2]
        event_times.append(merged_times)
        event_levels.append(torch.full_like(merged_times, level + 1))
        level_counts.append(pairs)
        current_times = merged_times
        level += 1

    all_times = torch.cat(event_times)
    all_levels = torch.cat(event_levels)
    order = torch.argsort(all_times, stable=True)
    sorted_times = all_times.index_select(0, order)
    sorted_levels = all_levels.index_select(0, order)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=device)
    token_positions = inverse[:length]

    event_positions_by_level: list[torch.Tensor] = []
    offset = 0
    for count in level_counts:
        event_positions_by_level.append(inverse[offset : offset + count])
        offset += count
    if offset != int(order.numel()):
        raise RuntimeError("Cached fractal event-level offsets do not cover the event sequence")

    selected_events: torch.Tensor | None = None
    event_to_kv: torch.Tensor | None = None
    selected_summary_nodes: tuple[tuple[int, int], ...] | None = None
    selected_summary_times: torch.Tensor | None = None
    selected_summary_levels: torch.Tensor | None = None
    tile_layouts: list[FractalTileLayout] = []
    if prefix_mode:
        # KV order is deliberate: all raw bytes first, then each unique summary
        # node used by one or more tile prefix covers. This makes raw query and
        # residual positions direct slices rather than gather/scatter operations.
        summary_node_set: set[tuple[int, int]] = set()
        for query_start in range(0, length, query_tile):
            cutoff = max(0, query_start - local_window)
            for _start, node_level, node_index in _canonical_prefix_cover(cutoff):
                if (
                    node_level >= len(event_positions_by_level)
                    or node_index >= int(event_positions_by_level[node_level].numel())
                ):
                    raise RuntimeError("FPM prefix layout references a missing fractal node")
                # Level zero is already represented by the raw token prefix.
                if node_level > 0:
                    summary_node_set.add((node_level, node_index))

        selected_summary_nodes = tuple(
            sorted(
                summary_node_set,
                key=lambda item: (
                    ((item[1] + 1) * (1 << item[0])) - 1,
                    item[0],
                ),
            )
        )
        if selected_summary_nodes:
            summary_event_positions = torch.stack(
                [
                    event_positions_by_level[node_level][node_index]
                    for node_level, node_index in selected_summary_nodes
                ]
            )
            selected_summary_times = torch.tensor(
                [
                    ((node_index + 1) * (1 << node_level)) - 1
                    for node_level, node_index in selected_summary_nodes
                ],
                dtype=torch.long,
                device=device,
            )
            selected_summary_levels = torch.tensor(
                [node_level for node_level, _node_index in selected_summary_nodes],
                dtype=torch.long,
                device=device,
            )
        else:
            summary_event_positions = torch.empty((0,), dtype=torch.long, device=device)
            selected_summary_times = torch.empty((0,), dtype=torch.long, device=device)
            selected_summary_levels = torch.empty((0,), dtype=torch.long, device=device)

        selected_events = torch.cat((token_positions, summary_event_positions), dim=0)
        event_to_kv = torch.full(
            (int(order.numel()),),
            -1,
            dtype=torch.long,
            device=device,
        )
        event_to_kv[token_positions] = torch.arange(length, dtype=torch.long, device=device)
        if summary_event_positions.numel():
            event_to_kv[summary_event_positions] = torch.arange(
                length,
                length + int(summary_event_positions.numel()),
                dtype=torch.long,
                device=device,
            )

        for query_start in range(0, length, query_tile):
            query_end = min(length, query_start + query_tile)
            cutoff = max(0, query_start - local_window)
            cover = _canonical_prefix_cover(cutoff)
            if cover:
                prefix_event_indices = torch.stack(
                    [
                        event_positions_by_level[node_level][node_index]
                        for _start, node_level, node_index in cover
                    ]
                )
                prefix_indices = event_to_kv.index_select(0, prefix_event_indices)
            else:
                prefix_indices = torch.empty((0,), dtype=torch.long, device=device)

            # Selected KV tensors place byte position p at KV position p.
            raw_indices = torch.arange(cutoff, query_end, dtype=torch.long, device=device)
            selected_indices = torch.cat((prefix_indices, raw_indices), dim=0)

            query_length = query_end - query_start
            prefix_count = len(cover)
            if prefix_count:
                prefix_allowed = torch.ones(
                    (query_length, prefix_count),
                    dtype=torch.bool,
                    device=device,
                )
            else:
                prefix_allowed = torch.empty(
                    (query_length, 0),
                    dtype=torch.bool,
                    device=device,
                )
            raw_positions = torch.arange(cutoff, query_end, dtype=torch.long, device=device)
            query_times = torch.arange(query_start, query_end, dtype=torch.long, device=device)
            raw_allowed = raw_positions.unsqueeze(0) <= query_times.unsqueeze(1)
            allowed = torch.cat((prefix_allowed, raw_allowed), dim=1)
            tile_layouts.append(
                FractalTileLayout(
                    query_start=query_start,
                    query_end=query_end,
                    key_indices=selected_indices,
                    allowed=allowed,
                )
            )

    geometry = FractalEventGeometry(
        order=order,
        times=sorted_times,
        levels=sorted_levels,
        raw_times=times,
        raw_levels=levels,
        token_positions=token_positions,
        event_positions_by_level=tuple(event_positions_by_level),
        selected_events=selected_events,
        event_to_kv=event_to_kv,
        selected_summary_nodes=selected_summary_nodes,
        selected_summary_times=selected_summary_times,
        selected_summary_levels=selected_summary_levels,
        tiles=tuple(tile_layouts),
    )
    _FRACTAL_GEOMETRY_CACHE[cache_key] = geometry
    _FRACTAL_GEOMETRY_CACHE.move_to_end(cache_key)
    while len(_FRACTAL_GEOMETRY_CACHE) > _FRACTAL_GEOMETRY_CACHE_MAX_ENTRIES:
        _FRACTAL_GEOMETRY_CACHE.popitem(last=False)
    return geometry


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


@dataclass(frozen=True)
class FractalTileLayout:
    query_start: int
    query_end: int
    key_indices: torch.Tensor
    allowed: torch.Tensor


@dataclass(frozen=True)
class FractalEventGeometry:
    order: torch.Tensor
    times: torch.Tensor
    levels: torch.Tensor
    raw_times: torch.Tensor
    raw_levels: torch.Tensor
    token_positions: torch.Tensor
    event_positions_by_level: tuple[torch.Tensor, ...]
    selected_events: torch.Tensor | None
    event_to_kv: torch.Tensor | None
    selected_summary_nodes: tuple[tuple[int, int], ...] | None
    selected_summary_times: torch.Tensor | None
    selected_summary_levels: torch.Tensor | None
    tiles: tuple[FractalTileLayout, ...]


@dataclass
class FractalGenerationState:
    caches: list[FractalKVCache | FractalPrefixMemoryState]
    stacks: list[FractalStreamStack | None]
    position: int


@dataclass
class FractalMemoryEntry:
    """One raw byte or one recursively composed prefix-memory node."""

    hidden: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    position: int
    level: int


class FractalPrefixMemoryState:
    """Bounded generation memory: a dyadic prefix frontier plus a raw local tail.

    The prefix frontier is a binary-counter decomposition of [0, prefix_length).
    The local deque retains the uncompressed suffix needed by the current query
    tile. When the tile advances, old raw states are folded into the frontier
    with the block's existing learned FractalMerge operator.
    """

    def __init__(
        self,
        *,
        local_window: int,
        query_tile: int,
        max_bytes: int | None = None,
    ) -> None:
        if local_window < 1 or query_tile < 1:
            raise ValueError("fractal local window and query tile must be positive")
        self.local_window = int(local_window)
        self.query_tile = int(query_tile)
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.prefix_nodes: dict[int, FractalMemoryEntry] = {}
        self.local: deque[FractalMemoryEntry] = deque()
        self.prefix_length = 0
        self.position = 0
        self._resident_bytes = 0

    @staticmethod
    def cutoff_for_position(position: int, local_window: int, query_tile: int) -> int:
        tile_start = (int(position) // int(query_tile)) * int(query_tile)
        return max(0, tile_start - int(local_window))

    @staticmethod
    def _entry_bytes(entry: FractalMemoryEntry) -> int:
        return int(
            entry.hidden.numel() * entry.hidden.element_size()
            + entry.key.numel() * entry.key.element_size()
            + entry.value.numel() * entry.value.element_size()
        )

    def resident_bytes(self) -> int:
        return int(self._resident_bytes)

    @property
    def length(self) -> int:
        """Number of resident KV entries, not the number of source bytes covered."""
        return len(self.prefix_nodes) + len(self.local)

    def check_budget(self) -> None:
        used = self.resident_bytes()
        if self.max_bytes is not None and used > self.max_bytes:
            raise MemoryError(
                f"Fractal prefix memory needs {used:,} bytes; "
                f"the layer budget is {self.max_bytes:,} bytes"
            )

    @classmethod
    def from_prefill(
        cls,
        block: "FractalCausalBlock",
        values_by_level: list[torch.Tensor],
        event_positions_by_level: list[torch.Tensor],
        token_positions: torch.Tensor,
        event_to_kv: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        token_count: int,
        max_bytes: int | None,
    ) -> "FractalPrefixMemoryState":
        state = cls(
            local_window=block.fractal_local_window,
            query_tile=block.fractal_query_tile,
            max_bytes=max_bytes,
        )
        prefix_length = cls.cutoff_for_position(
            token_count - 1, state.local_window, state.query_tile
        )
        cover = _canonical_prefix_cover(prefix_length)
        covered = 0
        for start, level, node_index in cover:
            if level >= len(values_by_level):
                raise RuntimeError("Fractal prefix cover references a missing pyramid level")
            level_values = values_by_level[level]
            if node_index >= int(level_values.shape[1]):
                raise RuntimeError("Fractal prefix cover references a missing subtree")
            event_index = int(
                event_to_kv[int(event_positions_by_level[level][node_index].item())].item()
            )
            entry = FractalMemoryEntry(
                hidden=level_values[:, node_index, :].detach().clone(),
                key=key[:, :, event_index : event_index + 1, :].detach().clone(),
                value=value[:, :, event_index : event_index + 1, :].detach().clone(),
                position=start + (1 << level) - 1,
                level=level,
            )
            if level in state.prefix_nodes:
                raise RuntimeError("Canonical prefix cover contains duplicate levels")
            state.prefix_nodes[level] = entry
            covered += 1 << level
        if covered != prefix_length:
            raise RuntimeError("Fractal prefix frontier does not cover its declared prefix")

        for position in range(prefix_length, int(token_count)):
            event_index = int(event_to_kv[int(token_positions[position].item())].item())
            state.local.append(
                FractalMemoryEntry(
                    hidden=values_by_level[0][:, position, :].detach().clone(),
                    key=key[:, :, event_index : event_index + 1, :].detach().clone(),
                    value=value[:, :, event_index : event_index + 1, :].detach().clone(),
                    position=position,
                    level=0,
                )
            )
        state.prefix_length = prefix_length
        state.position = int(token_count)
        state._resident_bytes = sum(
            state._entry_bytes(entry)
            for entry in list(state.prefix_nodes.values()) + list(state.local)
        )
        state.check_budget()
        return state

    def _append_evicted(self, entry: FractalMemoryEntry, block: "FractalCausalBlock") -> None:
        if entry.position != self.prefix_length:
            raise RuntimeError(
                f"Fractal memory expected byte {self.prefix_length}, got {entry.position}"
            )
        hidden = entry.hidden
        level = 0
        merged_any = False
        while level in self.prefix_nodes:
            left = self.prefix_nodes.pop(level)
            self._resident_bytes -= self._entry_bytes(left)
            hidden = block.fractal(left.hidden, hidden)
            level += 1
            merged_any = True
        if merged_any:
            event_time = torch.tensor(
                [entry.position], dtype=torch.long, device=hidden.device
            )
            event_level = torch.tensor([level], dtype=torch.long, device=hidden.device)
            event = block._add_position(hidden.unsqueeze(1), event_time, event_level)
            key, value = block._project_kv(event)
            stored = FractalMemoryEntry(
                hidden=hidden,
                key=key.detach().clone(),
                value=value.detach().clone(),
                position=entry.position,
                level=level,
            )
        else:
            stored = entry
        if level in self.prefix_nodes:
            raise RuntimeError("Fractal prefix binary-counter merge left a duplicate level")
        self.prefix_nodes[level] = stored
        self._resident_bytes += self._entry_bytes(stored)
        self.prefix_length += 1

    def advance_cutoff(self, cutoff: int, block: "FractalCausalBlock") -> None:
        target = int(cutoff)
        if target < self.prefix_length:
            raise RuntimeError("Fractal memory cutoff cannot move backwards")
        if target > self.position:
            raise RuntimeError("Fractal memory cannot compact beyond the current position")
        while self.prefix_length < target:
            if not self.local:
                raise RuntimeError("Fractal memory ran out of local states before its cutoff")
            evicted = self.local.popleft()
            self._resident_bytes -= self._entry_bytes(evicted)
            self._append_evicted(evicted, block)
        self.check_budget()

    def ordered_prefix_entries(self) -> list[FractalMemoryEntry]:
        # A binary representation of a prefix is ordered by descending block size.
        return [self.prefix_nodes[level] for level in sorted(self.prefix_nodes, reverse=True)]

    def append_local(
        self,
        hidden: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position: int,
    ) -> None:
        entry = FractalMemoryEntry(
            hidden=hidden.detach().clone(),
            key=key.detach().clone(),
            value=value.detach().clone(),
            position=int(position),
            level=0,
        )
        self.local.append(entry)
        self._resident_bytes += self._entry_bytes(entry)
        self.position = int(position) + 1
        self.check_budget()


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
        attention_mode: str = "dense",
        fractal_local_window: int = 64,
        fractal_query_tile: int = 128,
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
        self.attention_mode = "dense"
        self.fractal_local_window = 64
        self.fractal_query_tile = 128
        self.set_attention_policy(attention_mode, fractal_local_window, fractal_query_tile)

    def _add_position(self, events: torch.Tensor, times: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        encoding = _sinusoidal(times, self.width, device=events.device)
        encoding = encoding + 0.25 * _sinusoidal(levels, self.width, device=events.device)
        return events + encoding.to(dtype=events.dtype).unsqueeze(0)

    def set_attention_policy(
        self,
        attention_mode: str,
        fractal_local_window: int = 64,
        fractal_query_tile: int = 128,
    ) -> None:
        mode = str(attention_mode)
        if mode not in {"dense", "fractal-prefix"}:
            raise ValueError(f"Unsupported HEL attention mode: {mode!r}")
        if int(fractal_local_window) < 1 or int(fractal_query_tile) < 1:
            raise ValueError("Fractal prefix window and query tile must be positive")
        self.attention_mode = mode
        self.fractal_local_window = int(fractal_local_window)
        self.fractal_query_tile = int(fractal_query_tile)

    def _project_kv_from_normalized(
        self, normalized: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = normalized.shape
        values = F.linear(
            normalized,
            self.qkv.weight[self.width :],
            self.qkv.bias[self.width :] if self.qkv.bias is not None else None,
        )
        values = values.view(batch, length, 2, self.heads, self.head_width)
        values = values.permute(2, 0, 3, 1, 4)
        return values.unbind(0)

    def _project_kv(self, events: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._project_kv_from_normalized(self.norm_attention(events))

    def _project_qkv(
        self,
        events: torch.Tensor,
        query_positions: torch.Tensor | None = None,
        key_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = events.shape
        normalized = self.norm_attention(events)
        if query_positions is None:
            values = self.qkv(normalized)
            values = values.view(batch, length, 3, self.heads, self.head_width)
            values = values.permute(2, 0, 3, 1, 4)
            return values.unbind(0)

        # Only raw-byte positions consume queries. Fractal summary events still
        # provide keys and values, so their unused Q projection is never launched.
        query_input = normalized.index_select(1, query_positions)
        query_values = F.linear(
            query_input,
            self.qkv.weight[: self.width],
            self.qkv.bias[: self.width] if self.qkv.bias is not None else None,
        )
        query = query_values.view(
            batch, int(query_positions.numel()), self.heads, self.head_width
        ).permute(0, 2, 1, 3)
        key_input = (
            normalized if key_positions is None
            else normalized.index_select(1, key_positions)
        )
        key, value = self._project_kv_from_normalized(key_input)
        return query, key, value


    def _project_qkv_token_first(
        self,
        events: torch.Tensor,
        token_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q from the raw-token prefix and K/V from selected FPM events."""
        batch, event_count, _ = events.shape
        count = int(token_count)
        if count < 1 or count > event_count:
            raise ValueError("token_count must identify a non-empty event prefix")
        normalized = self.norm_attention(events)
        query_input = normalized[:, :count, :]
        query_values = F.linear(
            query_input,
            self.qkv.weight[: self.width],
            self.qkv.bias[: self.width] if self.qkv.bias is not None else None,
        )
        query = query_values.view(
            batch, count, self.heads, self.head_width
        ).permute(0, 2, 1, 3)
        key, value = self._project_kv_from_normalized(normalized)
        return query, key, value

    def _fractal_prefix_attention_selected_events(
        self,
        events: torch.Tensor,
        token_count: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        tile_layouts: tuple[FractalTileLayout, ...],
    ) -> torch.Tensor:
        """Attend per tile, then complete the block from the direct raw-token slice."""
        if not tile_layouts:
            raise RuntimeError("FPM attention received an empty query-tile layout")
        attended_chunks: list[torch.Tensor] = []
        for tile in tile_layouts:
            selected_key = key.index_select(2, tile.key_indices)
            selected_value = value.index_select(2, tile.key_indices)
            attended = F.scaled_dot_product_attention(
                query[:, :, tile.query_start : tile.query_end, :],
                selected_key,
                selected_value,
                attn_mask=tile.allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            attended_chunks.append(attended)
        joined_attended = torch.cat(attended_chunks, dim=2)
        return self._finish(events[:, : int(token_count), :], joined_attended)

    def _fractal_prefix_attention(
        self,
        events: torch.Tensor,
        token_positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        tile_layouts: tuple[FractalTileLayout, ...],
    ) -> torch.Tensor:
        if not tile_layouts:
            raise RuntimeError("FPM attention received an empty query-tile layout")

        attended_chunks: list[torch.Tensor] = []
        for tile in tile_layouts:
            selected_key = key.index_select(2, tile.key_indices)
            selected_value = value.index_select(2, tile.key_indices)
            attended = F.scaled_dot_product_attention(
                query[:, :, tile.query_start : tile.query_end, :],
                selected_key,
                selected_value,
                attn_mask=tile.allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            attended_chunks.append(attended)

        # The query tiles have different fractal memory views, so their attention
        # operations remain separate. Their outputs are position-aligned, however:
        # attention_out, residual, LayerNorm and FFN do not mix sequence positions.
        # Join the attention results and execute that shared tail once for the block.
        joined_attended = torch.cat(attended_chunks, dim=2)
        token_events = events.index_select(1, token_positions)
        return self._finish(token_events, joined_attended)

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
        summary_count = (
            max(
                0,
                ((int(tokens.shape[1]) - 1) // self.fractal_query_tile)
                * self.fractal_query_tile - self.fractal_local_window,
            )
            if self.attention_mode == "fractal-prefix"
            else int(tokens.shape[1])
        )
        geometry = _get_fractal_event_geometry(
            int(tokens.shape[1]),
            summary_count,
            device=tokens.device,
            local_window=self.fractal_local_window,
            query_tile=self.fractal_query_tile,
            prefix_mode=self.attention_mode == "fractal-prefix",
        )
        (
            events,
            times,
            levels,
            values_by_level,
            token_positions,
            event_positions_by_level,
        ) = _build_fractal_events(
            tokens,
            self.fractal,
            summary_length=summary_count,
            geometry=geometry,
            selected_only=self.attention_mode == "fractal-prefix",
        )
        events = self._add_position(events, times, levels)
        event_count = events.shape[1]
        token_count = int(token_positions.numel())
        event_to_kv: torch.Tensor | None = None
        if self.attention_mode == "fractal-prefix":
            if geometry.selected_events is None or geometry.event_to_kv is None:
                raise RuntimeError("FPM event geometry is missing its selected key map")
            event_to_kv = geometry.event_to_kv
            # FPM event tensors are already ordered as [all raw bytes, unique
            # selected summaries]. Queries and residual inputs are direct slices.
            query, key, value = self._project_qkv_token_first(events, token_count)
            token_output = self._fractal_prefix_attention_selected_events(
                events,
                token_count,
                query,
                key,
                value,
                geometry.tiles,
            )
        else:
            # Keep the original dense QKV projection and its numerical reference path.
            query, key, value = self._project_qkv(events)
            query = query.index_select(2, token_positions)
            # Summary events are keys/values only; their query-side block outputs
            # are unused. The dense path retains its original sorted-event gather.
            token_events = events.index_select(1, token_positions)
            key_positions = torch.arange(event_count, device=events.device)
            dropout_p = self.dropout.p if self.training else 0.0
            # Keep the exact dense causal reference path as the compatibility baseline.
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
        if self.attention_mode == "fractal-prefix":
            state = FractalPrefixMemoryState.from_prefill(
                self,
                values_by_level,
                event_positions_by_level,
                token_positions,
                event_to_kv,
                key,
                value,
                token_count=int(tokens.shape[1]),
                max_bytes=cache_budget_bytes,
            )
            return token_output, state, None
        cache = FractalKVCache(key.detach(), value.detach(), cache_budget_bytes)
        stack = _stack_from_pyramid(values_by_level, tokens.shape[1])
        return token_output, cache, stack


    def forward_step_prefix(
        self,
        token_state: torch.Tensor,
        position: int,
        state: FractalPrefixMemoryState,
    ) -> tuple[torch.Tensor, FractalPrefixMemoryState]:
        if state.position != int(position):
            raise RuntimeError(
                f"Fractal prefix state expects position {state.position}, got {position}"
            )
        cutoff = FractalPrefixMemoryState.cutoff_for_position(
            position, state.local_window, state.query_tile
        )
        state.advance_cutoff(cutoff, self)

        # Earlier blocks return [batch, width] during incremental generation,
        # while the first block receives the embedding shape [batch, 1, width].
        # Normalize both forms to a one-token sequence before projection.
        if token_state.ndim == 2:
            token_state = token_state.unsqueeze(1)
        elif token_state.ndim != 3 or token_state.shape[1] != 1:
            raise ValueError(
                "fractal-prefix step expects [batch, width] or [batch, 1, width]"
            )
        token_state = self.input_projection(token_state)
        position_tensor = torch.tensor(
            [int(position)], dtype=torch.long, device=token_state.device
        )
        level_tensor = torch.zeros((1,), dtype=torch.long, device=token_state.device)
        event = self._add_position(token_state, position_tensor, level_tensor)
        query, current_key, current_value = self._project_qkv(event)

        prefix_entries = state.ordered_prefix_entries()
        local_entries = list(state.local)
        key_parts = [entry.key for entry in prefix_entries]
        value_parts = [entry.value for entry in prefix_entries]
        key_parts.extend(entry.key for entry in local_entries)
        value_parts.extend(entry.value for entry in local_entries)
        key_parts.append(current_key)
        value_parts.append(current_value)
        all_key = torch.cat(key_parts, dim=2)
        all_value = torch.cat(value_parts, dim=2)
        attended = F.scaled_dot_product_attention(
            query, all_key, all_value, dropout_p=0.0
        )
        output = self._finish(event, attended)
        state.append_local(
            token_state[:, 0, :],
            current_key,
            current_value,
            int(position),
        )
        return output[:, 0, :], state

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
        attention_mode: str = "dense",
        fractal_local_window: int = 64,
        fractal_query_tile: int = 128,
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
        self.attention_mode = "dense"
        self.fractal_local_window = 64
        self.fractal_query_tile = 128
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
                    attention_mode=attention_mode,
                    fractal_local_window=fractal_local_window,
                    fractal_query_tile=fractal_query_tile,
                )
            )
            input_width = output_width
        self.final_norm = nn.LayerNorm(input_width)
        self.lm_head = nn.Linear(input_width, BYTE_VOCAB_SIZE, bias=False)
        self._growth_previous: tuple[nn.Module, nn.Module] | None = None
        self.set_attention_policy(attention_mode, fractal_local_window, fractal_query_tile)
        self.reset_output_parameters()

    def set_attention_policy(
        self,
        attention_mode: str,
        fractal_local_window: int | None = None,
        fractal_query_tile: int | None = None,
    ) -> None:
        mode = str(attention_mode)
        if mode not in {"dense", "fractal-prefix"}:
            raise ValueError(f"Unsupported HEL attention mode: {mode!r}")
        local_window = self.fractal_local_window if fractal_local_window is None else int(fractal_local_window)
        query_tile = self.fractal_query_tile if fractal_query_tile is None else int(fractal_query_tile)
        if local_window < 1 or query_tile < 1:
            raise ValueError("Fractal prefix window and query tile must be positive")
        self.attention_mode = mode
        self.fractal_local_window = local_window
        self.fractal_query_tile = query_tile
        for block in self.blocks:
            block.set_attention_policy(mode, local_window, query_tile)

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
            attention_mode=self.attention_mode,
            fractal_local_window=self.fractal_local_window,
            fractal_query_tile=self.fractal_query_tile,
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
        caches: list[FractalKVCache | FractalPrefixMemoryState] = []
        stacks: list[FractalStreamStack | None] = []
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
        stacks: list[FractalStreamStack | None] = []
        for index, block in enumerate(self.blocks):
            cache = state.caches[index]
            if isinstance(cache, FractalPrefixMemoryState):
                hidden, cache = block.forward_step_prefix(
                    hidden, state.position, cache
                )
                stacks.append(None)
            else:
                stack = state.stacks[index]
                if stack is None:
                    raise RuntimeError("Dense fractal generation is missing its stream stack")
                hidden, cache = block.forward_step(
                    hidden, state.position, stack, cache
                )
                stacks.append(stack)
            caches.append(cache)
        logits = self.lm_head(self.final_norm(hidden))
        return logits, FractalGenerationState(caches, stacks, state.position + 1)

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
        "attention_mode": model.attention_mode,
        "fractal_local_window": model.fractal_local_window,
        "fractal_query_tile": model.fractal_query_tile,
        "context_policy": "unbounded-by-architecture; per-run resource budget",
        "growth_policy": "append-only fractal causal blocks; width and rank can grow",
        "fractal_policy": "binary-aligned-subtrees; shared-merge-law-per-block",
    }
