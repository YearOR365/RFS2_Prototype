from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hel.fractal_instruct import (
    HELFractalInstructModel,
    PAD_ID,
    model_config,
)
from hel.fractal_capacity import plan_growth_capacity
from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    DATA_FAMILY_ID,
    MODEL_FAMILY_ID,
    commit_model_revision,
    load_instruction_dataset,
    load_model_from_rfs2,
    restore_optimizer_state,
    restore_rng_state,
)

DEFAULT_CONFIG = Path("experiments/HEL_FRACTAL_INSTRUCT_GTX1650.json")
UNIFORM_BYTE_LOSS = math.log(256.0)


def available_ram_bytes() -> int:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        return int(page_size * available_pages)
    except (AttributeError, OSError, ValueError):
        return 0


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Training config must be a JSON object")
    if not isinstance(value.get("model"), dict) or not isinstance(value.get("training"), dict):
        raise ValueError("Training config must contain model and training objects")
    return value


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        return torch.device("cuda")
    if torch.cuda.is_available():
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        if free_bytes >= 1024 * 1024 * 1024:
            return torch.device("cuda")
    return torch.device("cpu")


def choose_batch_size(
    requested: int,
    device: torch.device,
    sequence_bytes: int,
    *,
    heads: int,
    estimated_layers: int,
) -> int:
    if requested > 0:
        return requested
    # Provisional value only. CUDA auto-selection is calibrated with the
    # restored model and optimizer below, using a real no-update forward/backward.
    if device.type == "cuda":
        return 2
    ram = available_ram_bytes()
    if ram <= 0:
        return 1
    return max(1, min(4, int(ram // (2 * 1024**3))))


def make_adamw(
    parameters: Any,
    *,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Use foreach AdamW to reduce per-parameter CUDA/CPU launch overhead."""
    kwargs = {"lr": float(learning_rate), "weight_decay": float(weight_decay)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(parameters, foreach=True, **kwargs)
        except (TypeError, RuntimeError):
            # Keep compatibility with CUDA builds lacking foreach support.
            return torch.optim.AdamW(parameters, **kwargs)
    return torch.optim.AdamW(parameters, **kwargs)


def growth_candidate_parameter_count(
    *,
    input_width: int,
    output_width: int,
    rank: int,
    ff_mult: int,
    vocab_size: int = 259,
) -> int:
    if output_width <= 0 or rank <= 0 or ff_mult <= 0:
        raise ValueError("Growth candidate dimensions must be positive")
    # New causal block (including its width-expansion projection), plus its
    # replacement output LayerNorm and byte-vocabulary head.
    block_parameters = (
        (4 + 2 * ff_mult) * output_width * output_width
        + input_width * output_width
        + 2 * rank * output_width
        + 18 * output_width
        + 1
    )
    output_parameters = 2 * output_width + vocab_size * output_width
    return int(block_parameters + output_parameters)


def candidate_resource_budget(
    candidate_parameter_count: int,
    *,
    sequence_bytes: int,
    batch_size: int,
    candidate_width: int,
    device: torch.device,
    extra_trainable_parameters: int = 0,
    extra_activation_width: int = 0,
    growth_vram_free_fraction: float = 0.90,
) -> dict[str, Any]:
    parameter_count = int(candidate_parameter_count)
    if parameter_count <= 0:
        raise ValueError("candidate_parameter_count must be positive")
    extra_trainable_parameters = int(extra_trainable_parameters)
    extra_activation_width = int(extra_activation_width)
    if extra_trainable_parameters < 0 or extra_activation_width < 0:
        raise ValueError("extra trainable parameter and activation estimates cannot be negative")
    growth_vram_free_fraction = float(growth_vram_free_fraction)
    if not math.isfinite(growth_vram_free_fraction) or not 0.0 < growth_vram_free_fraction < 1.0:
        raise ValueError("growth_vram_free_fraction must be finite and strictly between 0 and 1")
    # New parameters need FP32 weights, gradients and two Adam moments.
    # Existing unfrozen parameters already own their Adam moments; budget only
    # their newly materialized gradients plus the additional backward activations.
    persistent_bytes = parameter_count * 16 + extra_trainable_parameters * 4
    candidate_width = int(candidate_width)
    event_count = 2 * sequence_bytes
    activation_factor = 96 if device.type == "cuda" else 256
    activation_bytes = (
        batch_size * event_count
        * (candidate_width + extra_activation_width)
        * activation_factor
    )
    required_bytes = persistent_bytes + activation_bytes
    if device.type == "cuda":
        # Return inactive PyTorch allocator blocks before measuring device-wide free VRAM.
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        available_bytes, total_bytes = torch.cuda.mem_get_info(device)
        safe_budget = int(available_bytes * growth_vram_free_fraction)
        fits = required_bytes <= safe_budget
        return {
            "fits": fits,
            "required_bytes": required_bytes,
            "available_bytes": available_bytes,
            "safe_budget_bytes": safe_budget,
            "free_vram_fraction": growth_vram_free_fraction,
            "device": "cuda",
            "parameter_count": parameter_count,
            "persistent_bytes_estimate": persistent_bytes,
            "activation_bytes_estimate": activation_bytes,
            "gpu_total_bytes": total_bytes,
        }
    available_bytes = available_ram_bytes()
    safe_budget = int(available_bytes * 0.50)
    fits = available_bytes > 0 and required_bytes <= safe_budget
    return {
        "fits": fits,
        "required_bytes": required_bytes,
        "available_bytes": available_bytes,
        "safe_budget_bytes": safe_budget,
        "device": "cpu",
        "parameter_count": parameter_count,
        "persistent_bytes_estimate": persistent_bytes,
        "activation_bytes_estimate": activation_bytes,
    }



def _anchored_target_positions(
    dataset: Any,
    record_id: int,
    target_start: int,
    target_end: int,
    sequence_bytes: int,
) -> list[int]:
    """Build an instruction-anchored context followed by one exact target window.

    Returned values are absolute positions in dataset.tokens. -1 denotes a
    structural context gap (the existing PAD control ID), not a training target.
    The original instruction is kept whole when it fits. Otherwise its beginning
    and ending are retained, together with the most recent answer history.
    """
    base = int(dataset.offsets[record_id])
    record_end = int(dataset.offsets[record_id + 1])
    record_length = record_end - base
    answer_start = int(dataset.answer_ranges[record_id, 0])
    answer_end = int(dataset.answer_ranges[record_id, 1])
    target_start = int(target_start)
    target_end = int(target_end)
    target_length = target_end - target_start

    if (
        answer_start < 1
        or answer_end <= answer_start
        or answer_end > record_length
        or target_start < answer_start
        or target_end > answer_end
        or target_length <= 0
        or target_length > sequence_bytes
    ):
        raise ValueError(
            f"Invalid target window for record {record_id}: "
            f"[{target_start}, {target_end}) answer=[{answer_start}, {answer_end})"
        )

    context_budget = sequence_bytes - target_length + 1
    prompt_length = answer_start  # Includes the record BOS marker.
    history_length = target_start - answer_start

    if prompt_length + history_length <= context_budget:
        context_positions = list(range(base, base + target_start))
    elif prompt_length <= context_budget:
        history_budget = max(0, context_budget - prompt_length - 1)
        context_positions = list(range(base, base + answer_start))
        if history_budget:
            context_positions.append(-1)
            context_positions.extend(
                range(base + target_start - history_budget, base + target_start)
            )
    else:
        history_budget = min(history_length, max(0, context_budget // 3))
        history_truncated = history_budget < history_length and history_budget > 0
        history_gap = 1 if history_truncated else 0
        prompt_budget = context_budget - history_budget - history_gap
        if prompt_budget < 1:
            history_budget = 0
            history_gap = 0
            prompt_budget = context_budget

        if prompt_budget >= prompt_length:
            context_positions = list(range(base, base + answer_start))
        elif prompt_budget >= 3:
            prompt_payload = prompt_budget - 1
            head_count = max(1, (prompt_payload * 2) // 3)
            tail_count = prompt_payload - head_count
            if tail_count <= 0:
                tail_count = 1
                head_count = prompt_payload - tail_count
            context_positions = list(range(base, base + head_count))
            context_positions.append(-1)
            context_positions.extend(
                range(base + answer_start - tail_count, base + answer_start)
            )
        else:
            context_positions = list(range(base, base + prompt_budget))

        if history_budget:
            if history_gap:
                context_positions.append(-1)
            context_positions.extend(
                range(base + target_start - history_budget, base + target_start)
            )

    if len(context_positions) > context_budget:
        raise RuntimeError("Instruction-anchored context exceeded its byte budget")
    full_positions = context_positions + list(
        range(base + target_start, base + target_end)
    )
    if len(full_positions) > sequence_bytes + 1:
        raise RuntimeError("Instruction-anchored target window exceeds sequence_bytes")
    return full_positions


def sample_stratified_target_windows(
    windows: list[tuple[int, int, int]],
    dataset: Any,
    limit: int,
    *,
    sequence_bytes: int,
    seed: int,
    exclude: set[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    """Deterministic source/length-stratified sampling for growth diagnostics."""
    limit = int(limit)
    if limit <= 0 or not windows:
        return []
    excluded = exclude or set()
    source_indices = getattr(dataset, "source_indices", None)
    buckets: dict[tuple[int, str], list[tuple[int, int, int]]] = {}

    for raw_window in windows:
        window = tuple(int(value) for value in raw_window)
        if window in excluded:
            continue
        if len(window) != 3:
            raise ValueError("A target window must be (record_id, start, end)")
        record_id = window[0]
        record_length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
        if record_length <= sequence_bytes:
            length_bucket = "short"
        elif record_length <= 4 * sequence_bytes:
            length_bucket = "medium"
        else:
            length_bucket = "long"
        source_id = (
            int(source_indices[record_id].item())
            if source_indices is not None else -1
        )
        buckets.setdefault((source_id, length_bucket), []).append(window)

    if not buckets:
        return []
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shuffled: dict[tuple[int, str], list[tuple[int, int, int]]] = {}
    for key in sorted(buckets):
        values = buckets[key]
        order = torch.randperm(len(values), generator=generator).tolist()
        shuffled[key] = [values[index] for index in order]

    cursors = {key: 0 for key in shuffled}
    selected: list[tuple[int, int, int]] = []
    keys = list(sorted(shuffled))
    while len(selected) < limit:
        progressed = False
        for key in keys:
            cursor = cursors[key]
            if cursor >= len(shuffled[key]):
                continue
            selected.append(shuffled[key][cursor])
            cursors[key] = cursor + 1
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected



def select_stratified_hard_windows(
    scored_windows: list[tuple[Any, float]],
    dataset: Any,
    *,
    sequence_bytes: int,
    fraction: float,
) -> list[tuple[int, int, int]]:
    """Select high-loss windows within each source/length stratum.

    The hard set preserves coverage across every observed stratum instead of
    allowing a global top-k to collapse onto one source or answer-length family.
    """
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("hard-example fraction must be finite and in (0, 1]")
    source_indices = getattr(dataset, "source_indices", None)
    buckets: dict[tuple[int, str], list[tuple[tuple[int, int, int], float]]] = {}

    for raw_window, raw_loss in scored_windows:
        if not isinstance(raw_window, tuple) or len(raw_window) != 3:
            raise ValueError("Hard-example scoring must contain target-window references")
        window = tuple(int(value) for value in raw_window)
        loss = float(raw_loss)
        if not math.isfinite(loss):
            raise ValueError("Hard-example score must be finite")
        record_id = window[0]
        record_length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
        if record_length <= sequence_bytes:
            length_bucket = "short"
        elif record_length <= 4 * sequence_bytes:
            length_bucket = "medium"
        else:
            length_bucket = "long"
        source_id = (
            int(source_indices[record_id].item())
            if source_indices is not None else -1
        )
        buckets.setdefault((source_id, length_bucket), []).append((window, loss))

    selected: list[tuple[int, int, int]] = []
    for key in sorted(buckets):
        ranked = sorted(
            buckets[key],
            key=lambda item: (-item[1], item[0]),
        )
        count = max(1, int(math.ceil(len(ranked) * fraction)))
        selected.extend(window for window, _loss in ranked[:count])
    return selected



def select_stratified_hard_records(
    scored_windows: list[tuple[Any, float]],
    dataset: Any,
    *,
    sequence_bytes: int,
    fraction: float,
) -> set[int]:
    """Rank records by target-byte-weighted loss inside each source/length stratum.

    A long answer contributes more windows than a short one. Aggregating by record
    before ranking prevents long documents from occupying the hard-example quota
    merely because they contain more windows.
    """
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("hard-record fraction must be finite and in (0, 1]")
    source_indices = getattr(dataset, "source_indices", None)
    buckets: dict[tuple[int, str], dict[int, list[tuple[float, int]]]] = {}
    for raw_window, raw_loss in scored_windows:
        if not isinstance(raw_window, tuple) or len(raw_window) != 3:
            raise ValueError("Hard-record scoring requires target-window references")
        record_id, target_start, target_end = map(int, raw_window)
        loss = float(raw_loss)
        target_bytes = target_end - target_start
        if not math.isfinite(loss) or target_bytes <= 0:
            raise ValueError("Hard-record score and target byte count must be finite/positive")
        record_length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
        length_bucket = (
            "short" if record_length <= sequence_bytes
            else "medium" if record_length <= 4 * sequence_bytes
            else "long"
        )
        source_id = (
            int(source_indices[record_id].item())
            if source_indices is not None else -1
        )
        group = buckets.setdefault((source_id, length_bucket), {})
        group.setdefault(record_id, []).append((loss, target_bytes))

    selected: set[int] = set()
    for _stratum, records in sorted(buckets.items()):
        ranked: list[tuple[int, float]] = []
        for record_id, values in records.items():
            total_bytes = sum(count for _loss, count in values)
            weighted_loss = sum(loss * count for loss, count in values) / max(1, total_bytes)
            ranked.append((record_id, weighted_loss))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        count = max(1, int(math.ceil(len(ranked) * fraction)))
        selected.update(record_id for record_id, _score in ranked[:count])
    return selected


def build_transition_training_windows(
    all_windows: list[tuple[int, int, int]],
    dataset: Any,
    *,
    sequence_bytes: int,
    prior_replay_ratio: float,
    seed: int,
) -> tuple[list[tuple[int, int, int]], dict[str, Any]]:
    """Use every target window from the newest source plus a bounded prior-data replay.

    The composite dataset remains complete and immutable in RFS2. This training
    view keeps the new language corpus fully covered while retaining a measured,
    deterministic slice of the earlier instruction corpus.
    """
    ratio = float(prior_replay_ratio)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError("prior replay ratio must be finite and in [0, 1]")
    source_indices = getattr(dataset, "source_indices", None)
    source_manifest = dataset.metadata.get("source_manifest")
    if source_indices is None or not isinstance(source_manifest, list) or len(source_manifest) < 2:
        raise ValueError(
            "A dataset transition curriculum requires source provenance for the old and new sources"
        )
    primary_source = len(source_manifest) - 1
    primary: list[tuple[int, int, int]] = []
    prior: list[tuple[int, int, int]] = []
    for window in all_windows:
        record_id = int(window[0])
        source_id = int(source_indices[record_id].item())
        (primary if source_id == primary_source else prior).append(window)
    if not primary or not prior:
        raise ValueError(
            "The newest dataset source and prior replay sources must both contain training windows"
        )
    replay_count = min(len(prior), int(round(len(primary) * ratio)))
    replay = sample_stratified_target_windows(
        prior,
        dataset,
        replay_count,
        sequence_bytes=sequence_bytes,
        seed=seed,
    ) if replay_count else []
    selected = list(primary) + list(replay)
    report = {
        "policy": "newest-source-full-coverage-plus-prior-stratified-replay-v1",
        "primary_source_index": primary_source,
        "primary_source_id": str(source_manifest[primary_source].get("source_id", primary_source)),
        "primary_windows": len(primary),
        "prior_available_windows": len(prior),
        "prior_replay_windows": len(replay),
        "prior_replay_ratio_to_primary": ratio,
        "all_dataset_windows": len(all_windows),
        "selected_training_windows": len(selected),
    }
    return selected, report


def restore_saved_training_curriculum(
    all_windows: list[tuple[int, int, int]],
    dataset: Any,
    saved_mix_policy: Any,
    *,
    sequence_bytes: int,
    seed: int,
) -> tuple[list[tuple[int, int, int]], dict[str, Any] | None]:
    """Restore the exact deterministic training view saved in an RFS2 checkpoint."""
    if not isinstance(saved_mix_policy, dict):
        return all_windows, None
    expected_policy = "newest-source-full-coverage-plus-prior-stratified-replay-v1"
    if saved_mix_policy.get("policy") != expected_policy:
        raise RuntimeError(
            "The saved RFS2 dataset curriculum uses an unsupported policy: "
            f"{saved_mix_policy.get('policy')!r}"
        )
    saved_ratio = float(saved_mix_policy.get("prior_replay_ratio_to_primary", 0.25))
    selected, restored = build_transition_training_windows(
        all_windows,
        dataset,
        sequence_bytes=sequence_bytes,
        prior_replay_ratio=saved_ratio,
        seed=seed,
    )
    for field in (
        "primary_source_index",
        "primary_windows",
        "prior_available_windows",
        "prior_replay_windows",
        "selected_training_windows",
    ):
        if field in saved_mix_policy and int(restored[field]) != int(saved_mix_policy[field]):
            raise RuntimeError(
                "Could not reconstruct the exact saved dataset curriculum: "
                f"{field} changed from {saved_mix_policy[field]} to {restored[field]}."
            )
    return selected, restored


def make_batch(
    dataset: Any,
    record_ids: list[Any],
    sequence_bytes: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not record_ids:
        raise ValueError("Cannot build a batch from an empty record/window set")

    # Target-window batches preserve the original instruction anchor and recent
    # answer history. Token gathers remain vectorized after a small CPU-side
    # index-layout pass, then transfer to CUDA in one pinned batch.
    if all(isinstance(item, tuple) for item in record_ids):
        position_matrix = torch.full(
            (len(record_ids), sequence_bytes + 1), -1, dtype=torch.long
        )
        target_starts: list[int] = []
        target_ends: list[int] = []
        expected_targets: list[int] = []
        for row, raw_window in enumerate(record_ids):
            if len(raw_window) != 3:
                raise ValueError("A target-window reference must be (record_id, start, end)")
            record_id, target_start, target_end = map(int, raw_window)
            positions = _anchored_target_positions(
                dataset, record_id, target_start, target_end, sequence_bytes
            )
            position_matrix[row, :len(positions)] = torch.tensor(
                positions, dtype=torch.long
            )
            base = int(dataset.offsets[record_id])
            target_starts.append(base + target_start)
            target_ends.append(base + target_end)
            expected_targets.append(target_end - target_start)

        safe_positions = position_matrix.clamp_min(0)
        token_values = dataset.tokens.index_select(
            0, safe_positions.reshape(-1)
        ).reshape(len(record_ids), sequence_bytes + 1).long()
        token_values = token_values.masked_fill(position_matrix < 0, PAD_ID)
        inputs = token_values[:, :sequence_bytes].contiguous()
        next_positions = position_matrix[:, 1:]
        start_tensor = torch.tensor(target_starts, dtype=torch.long).unsqueeze(1)
        end_tensor = torch.tensor(target_ends, dtype=torch.long).unsqueeze(1)
        target_mask = (
            (next_positions >= start_tensor) & (next_positions < end_tensor)
        )
        # masked_fill is functional: its output must not alias token_values,
        # because inputs is a view into the same gathered tensor.
        targets = token_values[:, 1:].masked_fill(~target_mask, -100).contiguous()

        observed_targets = (targets != -100).sum(dim=1).tolist()
        if observed_targets != expected_targets:
            raise RuntimeError(
                "Instruction-anchored batch did not cover each requested target byte exactly once"
            )
        if device.type == "cuda":
            inputs = inputs.pin_memory()
            targets = targets.pin_memory()
        return (
            inputs.to(device=device, non_blocking=device.type == "cuda"),
            targets.to(device=device, non_blocking=device.type == "cuda"),
        )

    batch = len(record_ids)
    inputs = torch.full((batch, sequence_bytes), PAD_ID, dtype=torch.long)
    targets = torch.full((batch, sequence_bytes), -100, dtype=torch.long)

    for row, record_ref in enumerate(record_ids):
        if isinstance(record_ref, tuple):
            if len(record_ref) != 3:
                raise ValueError("A target-window reference must be (record_id, start, end)")
            record_id, target_start, target_end = map(int, record_ref)
        else:
            record_id = int(record_ref)
            target_start = target_end = -1

        base = int(dataset.offsets[record_id])
        end = int(dataset.offsets[record_id + 1])
        record_length = end - base
        answer_start = int(dataset.answer_ranges[record_id, 0])
        answer_end = int(dataset.answer_ranges[record_id, 1])

        if target_start >= 0:
            if (
                target_start < answer_start
                or target_end > answer_end
                or target_end <= target_start
                or target_start < 1
            ):
                raise ValueError(
                    f"Invalid assistant target window for record {record_id}: "
                    f"[{target_start}, {target_end}) vs [{answer_start}, {answer_end})"
                )
            context_bytes = max(1, sequence_bytes // 2)
            start = max(0, target_start - context_bytes)
            usable = min(sequence_bytes, record_length - start - 1)
            if target_end > start + usable + 1:
                raise ValueError(
                    f"Target window for record {record_id} exceeds its model context"
                )
        else:
            low = max(0, answer_start - sequence_bytes + 1)
            high = min(answer_end - 2, record_length - 2)
            if high < low:
                raise ValueError(
                    f"Record {record_id} has no valid input window intersecting its answer"
                )
            # Record-level random crops are retained for hard-example mining.
            if int(torch.randint(0, 2, (1,), generator=generator)) == 0:
                prompt_high = min(high, answer_start - 1)
                if prompt_high >= low:
                    high = prompt_high
            start = int(torch.randint(low, high + 1, (1,), generator=generator))
            usable = min(sequence_bytes, record_length - start - 1)

        if usable <= 0:
            raise RuntimeError("Sampler selected an empty language-model window")
        inputs[row, :usable] = dataset.tokens[
            base + start : base + start + usable
        ].long()
        next_tokens = dataset.tokens[
            base + start + 1 : base + start + usable + 1
        ].long().clone()
        absolute_targets = torch.arange(start + 1, start + usable + 1)
        if target_start >= 0:
            answer_mask = (
                (absolute_targets >= target_start)
                & (absolute_targets < target_end)
            )
        else:
            answer_mask = (
                (absolute_targets >= answer_start)
                & (absolute_targets < answer_end)
            )
        next_tokens[~answer_mask] = -100
        if not bool((next_tokens != -100).any()):
            raise RuntimeError("Sampler produced a window without assistant target bytes")
        targets[row, :usable] = next_tokens

    if device.type == "cuda":
        inputs = inputs.pin_memory()
        targets = targets.pin_memory()
    return (
        inputs.to(device=device, non_blocking=device.type == "cuda"),
        targets.to(device=device, non_blocking=device.type == "cuda"),
    )


def build_target_windows(
    dataset: Any,
    record_ids: list[int],
    sequence_bytes: int,
) -> list[tuple[int, int, int]]:
    """Partition every assistant answer byte (including EOS) into disjoint targets.

    Each target window is paired later with an instruction-anchored context:
    the full prompt when possible, otherwise its beginning/end and recent history.
    """
    if sequence_bytes < 4:
        raise ValueError("sequence_bytes must be at least 4 for target-window coverage")
    context_bytes = max(1, sequence_bytes // 2)
    target_stride = sequence_bytes - context_bytes
    windows: list[tuple[int, int, int]] = []
    for record_id in record_ids:
        record_length = int(dataset.offsets[record_id + 1]) - int(dataset.offsets[record_id])
        answer_start = int(dataset.answer_ranges[record_id, 0])
        answer_end = int(dataset.answer_ranges[record_id, 1])
        if answer_start < 1 or answer_end <= answer_start or answer_end > record_length:
            raise ValueError(
                f"Record {record_id} has an invalid assistant target range "
                f"[{answer_start}, {answer_end}) for length {record_length}"
            )
        for target_start in range(answer_start, answer_end, target_stride):
            target_end = min(answer_end, target_start + target_stride)
            if target_end - target_start > sequence_bytes:
                raise RuntimeError(
                    f"Target partition for record {record_id} exceeds sequence_bytes"
                )
            windows.append((int(record_id), target_start, target_end))
    if not windows:
        raise ValueError("The selected dataset split produced no assistant target windows")
    return windows

def _autocast(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return nullcontext()


def batch_probe_candidates(max_batch_size: int, available_windows: int) -> list[int]:
    """Return ordered batch sizes for safe runtime probing."""
    max_batch_size = int(max_batch_size)
    available_windows = int(available_windows)
    if max_batch_size < 1:
        raise ValueError("auto_batch_max_size must be positive")
    if available_windows < 0:
        raise ValueError("available_windows cannot be negative")
    probe_sizes = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)
    candidates = [
        size for size in probe_sizes
        if size <= max_batch_size and size <= available_windows
    ]
    if not candidates and available_windows > 0:
        candidates = [1]
    return candidates


def calibrate_batch_size(
    model: HELFractalInstructModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    dataset: Any,
    train_windows: list[tuple[int, int, int]],
    *,
    sequence_bytes: int,
    device: torch.device,
    amp: bool,
    max_batch_size: int = 32,
    safety_free_fraction: float = 0.75,
    throughput_tolerance: float = 0.01,
    timed_repeats: int = 3,
) -> int:
    """Choose near-peak-throughput batch while reserving VRAM and preserving RNG.

    Each candidate is warmed up and measured through the actual input preparation,
    CUDA transfer, forward and backward path. No optimizer step is made, so model
    weights and AdamW moments remain unchanged. The smallest candidate within
    throughput_tolerance of the fastest safe candidate is selected: this keeps
    more optimizer updates than blindly taking the largest batch.
    """
    if device.type != "cuda":
        ram = available_ram_bytes()
        if ram <= 0:
            return 1
        return max(1, min(int(max_batch_size), int(ram // (2 * 1024**3))))
    if not 0.20 <= float(safety_free_fraction) <= 0.80:
        raise ValueError("batch_safety_free_fraction must be between 0.20 and 0.80")
    if max_batch_size < 1:
        raise ValueError("auto_batch_max_size must be positive")
    if not 0.0 <= float(throughput_tolerance) < 0.25:
        raise ValueError("batch_throughput_tolerance must be in [0, 0.25)")
    if timed_repeats < 1:
        raise ValueError("batch_probe_repeats must be positive")

    candidates = batch_probe_candidates(max_batch_size, len(train_windows))

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    was_training = model.training
    measurements: list[tuple[int, float]] = []
    selected = 1

    def forward_backward(batch: int) -> None:
        inputs, targets = make_batch(
            dataset,
            train_windows[:batch],
            sequence_bytes,
            torch.Generator(device="cpu"),
            device,
        )
        with _autocast(device, amp):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
        scaler.scale(loss).backward()
        del inputs, targets, logits, loss

    try:
        model.train()
        for candidate in candidates:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            free_now, _total_now = torch.cuda.mem_get_info(device)
            allowed_now = int(free_now * float(safety_free_fraction))
            torch.cuda.reset_peak_memory_stats(device)
            fits = False
            throughput = 0.0
            try:
                # One untimed warmup captures lazy kernel/library allocations.
                forward_backward(candidate)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)

                started = time.perf_counter()
                for _ in range(timed_repeats):
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward(candidate)
                torch.cuda.synchronize(device)
                elapsed = max(1e-6, time.perf_counter() - started)

                peak_allocated = torch.cuda.max_memory_allocated(device)
                peak_reserved = torch.cuda.max_memory_reserved(device)
                extra = max(
                    0,
                    peak_allocated - baseline_allocated,
                    peak_reserved - baseline_reserved,
                )
                fits = extra <= allowed_now
                throughput = (
                    candidate * sequence_bytes * timed_repeats / elapsed
                )
                print(
                    f"[BATCH PROBE] batch={candidate} "
                    f"throughput={throughput:,.0f} input_B/s "
                    f"extra_peak={extra / 1024**2:.0f}MiB "
                    f"budget={allowed_now / 1024**2:.0f}MiB "
                    f"fits={str(fits).lower()}",
                    flush=True,
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                fits = False
                print(
                    f"[BATCH PROBE] batch={candidate} CUDA OOM; trying a smaller batch",
                    flush=True,
                )
            finally:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, device)
            if not fits:
                break
            measurements.append((candidate, throughput))

        if not measurements:
            raise RuntimeError(
                "Even batch=1 did not fit the calibrated CUDA memory budget. "
                "Free GPU memory or lower sequence_bytes before training."
            )
        best_throughput = max(value for _batch, value in measurements)
        threshold = best_throughput * (1.0 - float(throughput_tolerance))
        selected = min(
            batch for batch, value in measurements if value >= threshold
        )
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[BATCH SELECTED] batch={selected} "
        f"max_auto_batch={max_batch_size} "
        f"throughput_tolerance={throughput_tolerance:.1%} "
        f"reserved_vram_headroom={100 - int(safety_free_fraction * 100)}%",
        flush=True,
    )
    return selected

def remaining_batch_steps(
    window_count: int,
    batch_size: int,
    epoch: int,
    cursor: int,
    target_epochs: int,
) -> int:
    """Optimizer updates needed to finish target_epochs from a window cursor."""
    if window_count <= 0 or batch_size <= 0 or target_epochs < 0:
        raise ValueError("Invalid full-data schedule dimensions")
    if epoch >= target_epochs:
        return 0
    if epoch < 0 or cursor < 0 or cursor >= window_count:
        raise ValueError("Saved data epoch/cursor is outside the training split")
    current_epoch_steps = math.ceil((window_count - cursor) / batch_size)
    later_epoch_steps = max(0, target_epochs - epoch - 1) * math.ceil(
        window_count / batch_size
    )
    return current_epoch_steps + later_epoch_steps


@torch.no_grad()
def evaluate(
    model: HELFractalInstructModel,
    dataset: Any,
    record_ids: list[Any],
    *,
    batch_size: int,
    sequence_bytes: int,
    device: torch.device,
    sample_limit: int,
    seed: int,
    amp: bool,
) -> tuple[dict[str, Any], list[tuple[int, float]]]:
    if not record_ids:
        raise ValueError("Validation split is empty")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if sample_limit > 0 and len(record_ids) > sample_limit:
        order = torch.randperm(len(record_ids), generator=generator)[:sample_limit].tolist()
        selected = [record_ids[index] for index in order]
    else:
        selected = list(record_ids)

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_target_tokens = 0
    strata: dict[str, list[float]] = {}
    scored: list[tuple[Any, float]] = []
    source_indices = getattr(dataset, "source_indices", None)

    for offset in range(0, len(selected), batch_size):
        ids = selected[offset : offset + batch_size]
        inputs, targets = make_batch(
            dataset, ids, sequence_bytes, generator, device
        )
        with _autocast(device, amp):
            logits = model(inputs)
        losses = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        mask = targets != -100
        row_tokens = mask.sum(dim=1)
        row_sums = (losses * mask).sum(dim=1)
        row_means = row_sums / row_tokens.clamp_min(1)
        token_counts = row_tokens.detach().cpu().tolist()
        row_loss_sums = row_sums.detach().cpu().tolist()
        row_loss_means = row_means.detach().cpu().tolist()

        for row, record_ref in enumerate(ids):
            record_id = int(record_ref[0]) if isinstance(record_ref, tuple) else int(record_ref)
            token_count = int(token_counts[row])
            if token_count <= 0:
                continue
            row_loss = float(row_loss_means[row])
            row_sum = float(row_loss_sums[row])
            total_loss += row_sum
            total_target_tokens += token_count
            length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
            if length <= sequence_bytes:
                bucket = "short"
            elif length <= 4 * sequence_bytes:
                bucket = "medium"
            else:
                bucket = "long"
            source_id = (
                int(source_indices[record_id].item())
                if source_indices is not None else -1
            )
            stratum = f"source_{source_id}/{bucket}"
            slot = strata.setdefault(stratum, [0.0, 0.0])
            slot[0] += row_sum
            slot[1] += token_count
            scored.append((record_ref, row_loss))

    if was_training:
        model.train()
    if total_target_tokens == 0:
        raise RuntimeError("Validation did not contain any assistant target bytes")

    mean_loss = total_loss / total_target_tokens
    if not math.isfinite(mean_loss):
        raise RuntimeError("Validation loss is not finite; refusing to publish this model revision")
    if any(not math.isfinite(values[0] / max(1.0, values[1])) for values in strata.values()):
        raise RuntimeError("Validation stratum loss is not finite; refusing to publish this model revision")
    report = {
        "mean_loss": mean_loss,
        "target_tokens": total_target_tokens,
        "examples": len({
            int(record_ref[0]) if isinstance(record_ref, tuple) else int(record_ref)
            for record_ref, _ in scored
        }),
        "windows": len(scored),
        "total_windows": len(record_ids),
        "full_split": len(scored) == len(record_ids),
        "strata": {
            name: values[0] / max(1.0, values[1])
            for name, values in sorted(strata.items())
        },
    }
    return report, scored


def train_steps(
    model: HELFractalInstructModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    dataset: Any,
    record_pool: list[Any],
    *,
    steps: int,
    global_step: int,
    batch_size: int,
    sequence_bytes: int,
    learning_rate: float,
    warmup_steps: int,
    max_grad_norm: float,
    device: torch.device,
    sampler: torch.Generator,
    amp: bool,
    log_every: int,
    stage_name: str,
    candidate_only: bool,
    checkpoint_interval: int = 0,
    on_checkpoint: Any = None,
    start_local_step: int = 0,
    data_progress: dict[str, int] | None = None,
    data_order_seed: int = 20261228,
    schedule_total_windows: int | None = None,
    warmup_total_windows: int | None = None,
    frozen_block_count: int = 0,
) -> int:
    start_local_step = max(0, int(start_local_step))
    if steps <= start_local_step:
        return global_step
    if not record_pool:
        raise ValueError(f"{stage_name}: training record pool is empty")
    model.train()
    frozen_count = max(0, min(int(frozen_block_count), max(0, len(model.blocks) - 1)))
    for block in model.blocks[:frozen_count]:
        block.eval()
    started = time.perf_counter()
    target_bytes_seen = 0
    active_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not active_parameters:
        raise RuntimeError("No trainable parameters are enabled")

    # Each epoch is a deterministic permutation of the entire supplied record
    # pool. The cursor is checkpointed alongside the sampler RNG, so resume
    # never silently skips records or restarts an already completed epoch.
    progress = data_progress if data_progress is not None else {}
    epoch = max(0, int(progress.get("epoch", 0)))
    cursor = int(progress.get("cursor", 0))
    if cursor < 0 or cursor >= len(record_pool):
        if cursor == len(record_pool):
            epoch += 1
            cursor = 0
        else:
            raise ValueError("Saved full-dataset sampler cursor is out of range")
    order: torch.Tensor | None = None

    def epoch_order(epoch_index: int) -> torch.Tensor:
        order_rng = torch.Generator(device="cpu")
        epoch_seed = (int(data_order_seed) + int(epoch_index) * 1_000_003) % (2**63 - 1)
        order_rng.manual_seed(epoch_seed)
        return torch.randperm(len(record_pool), generator=order_rng)

    for local_step in range(start_local_step + 1, steps + 1):
        if order is None:
            order = epoch_order(epoch)
        take_end = min(len(record_pool), cursor + batch_size)
        record_ids = [
            record_pool[index]
            for index in order[cursor:take_end].tolist()
        ]
        if not record_ids:
            raise RuntimeError("Full-dataset sampler produced an empty batch")
        cursor = take_end
        if cursor == len(record_pool):
            epoch += 1
            cursor = 0
            order = None
        progress["epoch"] = epoch
        progress["cursor"] = cursor

        inputs, targets = make_batch(
            dataset, record_ids, sequence_bytes, sampler, device
        )

        if data_progress is not None and schedule_total_windows is not None:
            completed_windows = epoch * len(record_pool) + cursor
            progress_fraction = min(
                1.0, completed_windows / max(1, schedule_total_windows)
            )
            warmup = min(
                1.0,
                completed_windows / max(1, warmup_total_windows or warmup_steps),
            )
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress_fraction))
        else:
            warmup = min(1.0, local_step / max(1, warmup_steps))
            cosine = 0.5 * (
                1.0 + math.cos(math.pi * (local_step - 1) / max(1, steps))
            )
        current_lr = learning_rate * warmup * max(0.05, cosine)
        for group in optimizer.param_groups:
            group["lr"] = current_lr * float(group.get("lr_multiplier", 1.0))

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(inputs, candidate_only=candidate_only)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(active_parameters, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        global_step += 1
        target_bytes_seen += len(record_ids) * sequence_bytes

        epoch_boundary = data_progress is not None and cursor == 0
        if (
            checkpoint_interval > 0
            and on_checkpoint is not None
            and (
                global_step % checkpoint_interval == 0
                or epoch_boundary
            )
        ):
            checkpoint_started = time.perf_counter()
            on_checkpoint(global_step, local_step)
            checkpoint_elapsed_ms = (time.perf_counter() - checkpoint_started) * 1000.0
            print(
                f"[TRAIN CHECKPOINT TIMING] global={global_step} "
                f"validation_and_rfs2_commit_ms={checkpoint_elapsed_ms:.1f}",
                flush=True,
            )

        if local_step == start_local_step + 1 or local_step % log_every == 0 or local_step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = max(0.001, time.perf_counter() - started)
            rate = target_bytes_seen / elapsed
            gpu_memory = ""
            if device.type == "cuda":
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                peak_allocated = torch.cuda.max_memory_allocated(device)
                gpu_memory = (
                    f" gpu_alloc={allocated / 1024**3:.2f}GiB"
                    f" gpu_reserved={reserved / 1024**3:.2f}GiB"
                    f" gpu_peak={peak_allocated / 1024**3:.2f}GiB"
                )
            print(
                f"{stage_name} step={local_step}/{steps} global={global_step} "
                f"epoch={epoch} window_cursor={cursor}/{len(record_pool)} "
                f"loss={float(loss.detach()):.4f} lr={current_lr:.6g} "
                f"input_rate={rate:,.0f} B/s elapsed={elapsed:.1f}s{gpu_memory}",
                flush=True,
            )
    return global_step


def restore_trainable(model: HELFractalInstructModel) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and grow HEL Fractal Instruct; all persistent state is stored in RFS2."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument("--dataset-revision", default="latest")
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dataset-transition", action="store_true", help="Explicitly move a resumed model to a new immutable RFS2 dataset only at a saved epoch boundary; preserves weights and AdamW, resets the data cursor and requires a fresh full validation baseline")
    parser.add_argument("--dataset-transition-epochs", type=int, help="Number of complete passes over the new-source-plus-prior-replay curriculum")
    parser.add_argument("--dataset-transition-replay-ratio", type=float, help="Prior-source replay windows per new-source window (0..1)")
    parser.add_argument("--growth-data-policy", choices=("probe-only", "full-corpus"), help="Train a growth candidate on a small hard pool or on the complete active curriculum plus stratified hard replay")
    parser.add_argument("--growth-backbone-unfreeze-blocks", type=int, help="Number of previously published HEL fractal blocks to unfreeze during full-corpus candidate training; 0 isolates the new block")
    parser.add_argument("--steps", type=int, help="Total target steps for the initial base-training stage")
    parser.add_argument("--additional-base-steps", type=int, default=0, help="Extra base-model fine-tuning steps when resuming a completed run")
    parser.add_argument("--growth-rounds", type=int, help="Fixed number of growth proposals; overrides the selected policy")
    parser.add_argument("--retry-growth", action="store_true", help="Retry a previous resource-budget-rejected growth proposal from the same completed checkpoint, without repeating base training")
    parser.add_argument("--growth-vram-free-fraction", type=float, help="Fraction of currently free CUDA VRAM available to a growth candidate (default from config: 0.90)")
    parser.add_argument("--growth-policy", choices=("fixed", "adaptive"), help="fixed preserves configured growth; adaptive derives a bounded candidate budget from the RFS2 dataset profile and full held-out demand")
    parser.add_argument("--max-growth-rounds", type=int, help="Maximum adaptive growth proposals (0..32)")
    parser.add_argument("--growth-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=0, help="0 probes safe batches and selects the smallest within the configured throughput tolerance")
    parser.add_argument("--sequence-bytes", type=int)
    parser.add_argument("--attention-mode", choices=("dense", "fractal-prefix"), help="Optional attention policy; omitted on resume keeps the checkpoint policy")
    parser.add_argument("--fractal-local-window", type=int, help="Raw-byte suffix retained beside the recursive prefix memory")
    parser.add_argument("--fractal-query-tile", type=int, help="Query tile after which old byte states are folded into the prefix frontier")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    model_cfg = dict(config["model"])
    train_cfg = dict(config["training"])
    growth_policy = str(args.growth_policy or train_cfg.get("growth_policy", "fixed"))
    if growth_policy not in {"fixed", "adaptive"}:
        raise ValueError("training.growth_policy must be fixed or adaptive")
    growth_data_policy = str(
        args.growth_data_policy or train_cfg.get("growth_data_policy", "probe-only")
    )
    if growth_data_policy not in {"probe-only", "full-corpus"}:
        raise ValueError("training.growth_data_policy must be probe-only or full-corpus")
    effective_growth_backbone_unfreeze_blocks = int(
        args.growth_backbone_unfreeze_blocks
        if args.growth_backbone_unfreeze_blocks is not None
        else train_cfg.get("growth_backbone_unfreeze_blocks", 0)
    )
    if effective_growth_backbone_unfreeze_blocks < 0:
        raise ValueError("--growth-backbone-unfreeze-blocks cannot be negative")
    if args.dataset_transition_epochs is not None and args.dataset_transition_epochs < 1:
        raise ValueError("--dataset-transition-epochs must be positive")
    transition_replay_ratio = float(
        args.dataset_transition_replay_ratio
        if args.dataset_transition_replay_ratio is not None
        else train_cfg.get("dataset_transition_replay_ratio", 0.25)
    )
    if not math.isfinite(transition_replay_ratio) or not 0.0 <= transition_replay_ratio <= 1.0:
        raise ValueError("dataset transition replay ratio must be finite and in [0, 1]")
    growth_vram_free_fraction = float(
        args.growth_vram_free_fraction
        if args.growth_vram_free_fraction is not None
        else train_cfg.get("growth_vram_free_fraction", 0.90)
    )
    if not math.isfinite(growth_vram_free_fraction) or not 0.0 < growth_vram_free_fraction < 1.0:
        raise ValueError("--growth-vram-free-fraction / training.growth_vram_free_fraction must be in (0, 1)")
    max_growth_rounds = int(
        args.max_growth_rounds
        if args.max_growth_rounds is not None
        else train_cfg.get("max_growth_rounds", 8)
    )
    if not 0 <= max_growth_rounds <= 32:
        raise ValueError("--max-growth-rounds / training.max_growth_rounds must be between 0 and 32")
    if args.growth_rounds is not None and growth_policy == "adaptive":
        raise ValueError("Do not combine --growth-rounds with --growth-policy adaptive; use --max-growth-rounds")
    if args.growth_rounds is not None:
        growth_rounds = int(args.growth_rounds)
    elif growth_policy == "adaptive":
        growth_rounds = max_growth_rounds
    else:
        growth_rounds = int(train_cfg.get("growth_rounds", 2))
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.additional_base_steps < 0:
        raise ValueError("--additional-base-steps cannot be negative")
    if args.additional_base_steps and not args.resume:
        raise ValueError("--additional-base-steps requires --resume")
    if args.growth_rounds is not None and args.growth_rounds < 0:
        raise ValueError("--growth-rounds cannot be negative")
    if args.growth_steps is not None and args.growth_steps <= 0:
        raise ValueError("--growth-steps must be positive")
    if args.batch_size < 0:
        raise ValueError("--batch-size cannot be negative")
    if args.sequence_bytes is not None and args.sequence_bytes < 32:
        raise ValueError("--sequence-bytes must be at least 32")
    if args.fractal_local_window is not None and args.fractal_local_window < 1:
        raise ValueError("--fractal-local-window must be positive")
    if args.fractal_query_tile is not None and args.fractal_query_tile < 1:
        raise ValueError("--fractal-query-tile must be positive")

    logical_cores = os.cpu_count() or 1
    cpu_threads = args.cpu_threads if args.cpu_threads > 0 else int(train_cfg.get("cpu_threads", 0) or logical_cores)
    torch.set_num_threads(max(1, cpu_threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, cpu_threads)))
    except RuntimeError:
        pass

    device = choose_device(args.device)
    amp = device.type == "cuda" and bool(train_cfg.get("amp", True)) and not args.no_amp
    sequence_bytes = int(args.sequence_bytes or train_cfg.get("sequence_bytes", 256))
    estimated_layers = int(model_cfg.get("base_layers", 4)) + growth_rounds
    batch_size = choose_batch_size(
        args.batch_size or int(train_cfg.get("batch_size", 0)),
        device,
        sequence_bytes,
        heads=int(model_cfg.get("heads", 6)),
        estimated_layers=estimated_layers,
    )
    if sequence_bytes < 32:
        raise ValueError("sequence length must be at least 32 bytes")

    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        free_bytes = 0
        total_bytes = 0
        gpu_name = None

    ram_available = available_ram_bytes()
    sampler = torch.Generator(device="cpu")
    seed = int(train_cfg.get("seed", 20261228))
    torch.manual_seed(seed)
    sampler.manual_seed(seed + 17)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    data_revision = args.dataset_revision
    if data_revision == "latest":
        from rfs2.hel_native_store import RFS2HelStore
        data_revision = RFS2HelStore(args.data_store_dir, DATA_FAMILY_ID).latest_revision()
    dataset = load_instruction_dataset(args.data_store_dir, data_revision)
    train_ids = dataset.train_ids
    validation_ids = dataset.validation_ids
    if not train_ids or not validation_ids:
        raise ValueError("RFS2 dataset must have non-empty train and validation splits")
    all_train_windows = build_target_windows(dataset, train_ids, sequence_bytes)
    train_windows = all_train_windows
    dataset_mix_policy: dict[str, Any] | None = None
    validation_windows = build_target_windows(dataset, validation_ids, sequence_bytes)

    model_store = args.model_store_dir
    parent_revision: str | None = None
    best_revision: str | None = None
    best_validation_loss = float("inf")
    growth_history: list[dict[str, Any]] = []
    restored_optimizer_tensors = 0
    resume_status: str | None = None
    resume_progress: dict[str, Any] = {}
    resume_training_config: dict[str, Any] = {}
    resume_validation_report: dict[str, Any] = {}
    resume_attention_changed = False
    resume_sequence_changed = False
    resume_amp_changed = False
    capacity_plan: dict[str, Any] | None = None
    dataset_transition_history: list[dict[str, Any]] = []
    dataset_changed = False
    growth_retry_parent_revision: str | None = None
    growth_retry_previous_history: list[dict[str, Any]] = []

    if args.resume:
        from rfs2.hel_native_store import RFS2HelStore
        model_store_api = RFS2HelStore(model_store, MODEL_FAMILY_ID)
        parent_revision = model_store_api.latest_revision()
        model, previous = load_model_from_rfs2(model_store, parent_revision, device)
        dataset_changed = (
            previous.get("dataset_sha256") != dataset.metadata.get("source_sha256")
            or previous.get("dataset_revision") != data_revision
        )
        if dataset_changed and not args.allow_dataset_transition:
            raise ValueError(
                "The RFS2 dataset revision or source SHA-256 differs from the model checkpoint. "
                "Keep the exact immutable dataset, or use --allow-dataset-transition at a saved "
                "epoch boundary to start a new data campaign without resetting model weights or AdamW."
            )
        global_step = int(previous.get("global_step", 0))
        resume_training_config = dict(previous.get("training_config", {}))
        dataset_transition_history = list(
            resume_training_config.get("dataset_transition_history", [])
        )
        saved_capacity_plan = resume_training_config.get("capacity_plan")
        if (
            growth_policy == "adaptive"
            and isinstance(saved_capacity_plan, dict)
            and saved_capacity_plan.get("policy") == "HEL-FRACTAL-INFORMATION-PRESSURE-v1"
        ):
            capacity_plan = saved_capacity_plan
        resume_validation_report = dict(previous.get("validation_report", {}))
        best_revision = previous.get("best_revision")
        saved_best_validation_loss = previous.get("best_validation_loss")
        best_validation_loss = (
            float(saved_best_validation_loss)
            if saved_best_validation_loss is not None
            else float("inf")
        )
        # Legacy scores were based on random crops/small samples and are not
        # comparable with the new complete assistant-byte validation metric.
        if "data_order_policy" not in resume_training_config:
            best_revision = None
            best_validation_loss = float("inf")
        growth_history = list(previous.get("growth_history", []))
        resume_status = str(previous.get("training_status", ""))
        resume_progress = dict(previous.get("training_progress", {}))
        if dataset_changed:
            saved_cursor = int(resume_progress.get("data_cursor", -1))
            safe_statuses = {
                "base-training", "base-trained", "growth-accepted",
                "growth-rejected", "training-complete",
            }
            if resume_status not in safe_statuses or saved_cursor != 0:
                raise ValueError(
                    "Dataset transition is allowed only from a published RFS2 checkpoint "
                    "at an epoch boundary (data_cursor=0), outside candidate training."
                )
            previous_growth_history = list(growth_history)
            dataset_transition_history.append(
                {
                    "from_revision": previous.get("dataset_revision"),
                    "from_sha256": previous.get("dataset_sha256"),
                    "to_revision": data_revision,
                    "to_sha256": dataset.metadata.get("source_sha256"),
                    "global_step": global_step,
                    "from_training_status": resume_status,
                    "prior_growth_history_count": len(previous_growth_history),
                    "prior_growth_history_statuses": [
                        str(item.get("status", "unknown"))
                        for item in previous_growth_history
                    ],
                    "prior_growth_history_parent_revision": parent_revision,
                    "policy": "explicit-epoch-boundary-curriculum-transition-v1",
                }
            )
            # Growth rounds belong to a dataset campaign. Preserve the previous
            # campaign in its immutable parent RFS2 revision, but begin a fresh
            # candidate budget for this new corpus.
            growth_history = []
            resume_status = "base-training"
            resume_progress = {
                "stage": "base",
                "stage_step": 0,
                "stage_target_steps": 0,
                "base_mode": "dataset-transition",
                "growth_rounds_completed": len(growth_history),
                "growth_rounds_target": growth_rounds,
                "data_epoch": 0,
                "data_cursor": 0,
            }
            resume_validation_report = {}
            best_revision = None
            best_validation_loss = float("inf")
            capacity_plan = None
            print(
                "[DATASET TRANSITION] preserving model/AdamW/RNG lineage; "
                f"new_dataset={data_revision}; resetting only dataset cursor and full-validation baseline",
                flush=True,
            )
        if args.retry_growth:
            if not args.resume:
                raise ValueError("--retry-growth requires --resume")
            if dataset_changed:
                raise ValueError("--retry-growth cannot be combined with a dataset transition; the transition already starts a fresh growth campaign")
            if resume_status not in {"base-trained", "growth-rejected", "training-complete"}:
                raise ValueError("--retry-growth requires a completed base/growth checkpoint")
            if int(resume_progress.get("data_cursor", -1)) != 0:
                raise ValueError("--retry-growth is allowed only at a saved epoch boundary")
            last_growth_status = (
                str(growth_history[-1].get("status", "")) if growth_history else ""
            )
            if last_growth_status != "rejected-resource-budget":
                raise ValueError("--retry-growth is allowed only when the latest growth proposal was rejected by the resource budget")
            growth_retry_parent_revision = parent_revision
            growth_retry_previous_history = list(growth_history)
            growth_history = []
            print(
                "[GROWTH RETRY] reusing the completed model and optimizer state; "
                f"previous_resource_rejection={growth_retry_parent_revision}; "
                f"new_free_vram_fraction={growth_vram_free_fraction:.0%}; base training will be skipped",
                flush=True,
            )
        saved_mode = model.attention_mode
        saved_local_window = model.fractal_local_window
        saved_query_tile = model.fractal_query_tile
        target_mode = args.attention_mode or saved_mode
        target_local_window = (
            args.fractal_local_window
            if args.fractal_local_window is not None else saved_local_window
        )
        target_query_tile = (
            args.fractal_query_tile
            if args.fractal_query_tile is not None else saved_query_tile
        )
        resume_attention_changed = (
            target_mode != saved_mode
            or int(target_local_window) != saved_local_window
            or int(target_query_tile) != saved_query_tile
        )
        resume_amp_changed = (
            "amp" in resume_training_config
            and bool(resume_training_config.get("amp")) != bool(amp)
        )
        model.set_attention_policy(
            target_mode, int(target_local_window), int(target_query_tile)
        )

        if "data_epoch" in resume_progress and "data_cursor" in resume_progress:
            saved_sequence_bytes = int(
                resume_training_config.get("sequence_bytes", sequence_bytes)
            )
            if saved_sequence_bytes != sequence_bytes:
                saved_cursor = int(resume_progress.get("data_cursor", -1))
                if saved_cursor != 0:
                    raise ValueError(
                        "Changing --sequence-bytes changes target-window geometry. "
                        "Resume with the saved sequence length until the current epoch "
                        "boundary (data_cursor=0), then repartition the next complete epoch."
                    )
                resume_sequence_changed = True

        if resume_attention_changed or resume_sequence_changed or resume_amp_changed:
            # The prior full-split score was measured under a different attention
            # graph, target-window geometry, and/or numeric precision. Keep every old revision, but
            # establish a new full validation baseline before publishing a new best.
            resume_validation_report = {}
            best_revision = None
            best_validation_loss = float("inf")
            print(
                "[RESUME POLICY] "
                f"attention_changed={str(resume_attention_changed).lower()} "
                f"sequence_changed={str(resume_sequence_changed).lower()} "
                f"amp_changed={str(resume_amp_changed).lower()}; "
                "old RFS2 revisions remain immutable, a fresh full validation is required",
                flush=True,
            )
        optimizer = make_adamw(
            model.parameters(),
            learning_rate=float(train_cfg.get("learning_rate", 0.0003)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            device=device,
        )
        restored_optimizer_tensors = restore_optimizer_state(
            model_store, parent_revision, model, optimizer, global_step
        )
        restore_rng_state(model_store, parent_revision, device, sampler)
    else:
        from rfs2.hel_native_store import RFS2HelStore
        try:
            existing_revision = RFS2HelStore(model_store, MODEL_FAMILY_ID).latest_revision()
        except FileNotFoundError:
            existing_revision = None
        if existing_revision is not None:
            raise FileExistsError(
                f"Model RFS2 store already contains {existing_revision}. Use --resume "
                "or choose a new --model-store-dir; existing revisions are immutable."
            )
        block_ranks = [int(model_cfg.get("base_rank", 80))] * int(model_cfg.get("base_layers", 4))
        model = HELFractalInstructModel(
            width=int(model_cfg.get("width", 320)),
            heads=int(model_cfg.get("heads", 5)),
            ff_mult=int(model_cfg.get("ff_mult", 3)),
            block_ranks=block_ranks,
            dropout=float(model_cfg.get("dropout", 0.05)),
            attention_mode=args.attention_mode or str(model_cfg.get("attention_mode", "dense")),
            fractal_local_window=int(
                args.fractal_local_window
                if args.fractal_local_window is not None
                else model_cfg.get("fractal_local_window", 64)
            ),
            fractal_query_tile=int(
                args.fractal_query_tile
                if args.fractal_query_tile is not None
                else model_cfg.get("fractal_query_tile", 128)
            ),
        ).to(device)
        global_step = 0
        optimizer = make_adamw(
            model.parameters(),
            learning_rate=float(train_cfg.get("learning_rate", 0.0003)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            device=device,
        )

    if args.resume and dataset_changed:
        train_windows, dataset_mix_policy = build_transition_training_windows(
            all_train_windows,
            dataset,
            sequence_bytes=sequence_bytes,
            prior_replay_ratio=transition_replay_ratio,
            seed=seed + 2_000_003,
        )
        del all_train_windows
        print(
            "[DATASET CURRICULUM] "
            + json.dumps(dataset_mix_policy, ensure_ascii=False, sort_keys=True),
            flush=True,
        )
    elif args.resume:
        # Restore the exact selected transition curriculum for every continued
        # campaign, not only resource-budget growth retries. Otherwise a normal
        # adaptive resume would silently expand to every raw source window.
        train_windows, dataset_mix_policy = restore_saved_training_curriculum(
            all_train_windows,
            dataset,
            resume_training_config.get("dataset_mix_policy"),
            sequence_bytes=sequence_bytes,
            seed=seed + 2_000_003,
        )
        if dataset_mix_policy is not None:
            del all_train_windows
            print(
                "[DATASET CURRICULUM RESTORED] "
                + json.dumps(dataset_mix_policy, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
        else:
            print(
                "[DATASET CURRICULUM RESTORED] no prior transition mix was recorded; "
                "using every training window from the immutable RFS2 dataset",
                flush=True,
            )

    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    if args.resume:
        saved_scaler_state = resume_training_config.get("grad_scaler_state")
        if isinstance(saved_scaler_state, dict) and saved_scaler_state:
            scaler.load_state_dict(saved_scaler_state)
    auto_batch_requested = args.batch_size == 0 and int(train_cfg.get("batch_size", 0)) == 0
    if auto_batch_requested:
        batch_size = calibrate_batch_size(
            model,
            optimizer,
            scaler,
            dataset,
            train_windows,
            sequence_bytes=sequence_bytes,
            device=device,
            amp=amp,
            max_batch_size=int(train_cfg.get("auto_batch_max_size", 8)),
            safety_free_fraction=float(train_cfg.get("batch_safety_free_fraction", 0.45)),
            throughput_tolerance=float(train_cfg.get("batch_throughput_tolerance", 0.05)),
            timed_repeats=int(train_cfg.get("batch_probe_repeats", 3)),
        )
    else:
        print(f"[BATCH SELECTED] explicit batch={batch_size}", flush=True)

    base_epochs = int(
        (
            args.dataset_transition_epochs
            if args.dataset_transition_epochs is not None
            else train_cfg.get("dataset_transition_epochs", 1)
        )
        if args.resume and dataset_changed
        else (
            resume_training_config.get("base_epochs", train_cfg.get("base_epochs", 0))
            if args.resume else train_cfg.get("base_epochs", 0)
        )
    )
    if base_epochs < 0:
        raise ValueError("base_epochs cannot be negative")
    steps_per_epoch = math.ceil(len(train_windows) / batch_size)
    if args.steps is not None:
        steps = int(args.steps)
        if base_epochs > 0 and steps < steps_per_epoch:
            raise ValueError(
                f"--steps={steps} is shorter than one full training epoch "
                f"({steps_per_epoch} steps); increase it to cover all assistant target windows."
            )
    elif base_epochs > 0:
        steps = steps_per_epoch * base_epochs
    else:
        steps = int(train_cfg.get("base_steps", 8000))
    growth_steps = int(args.growth_steps or train_cfg.get("growth_steps", 1200))
    source_manifest = dataset.metadata.get("source_manifest")
    latest_source = (
        source_manifest[-1]
        if isinstance(source_manifest, list) and source_manifest
        and isinstance(source_manifest[-1], dict)
        else {}
    )
    run_plan = {
        "model_parent_revision": parent_revision,
        "resume_status": resume_status,
        "resume_data_cursor": resume_progress.get("data_cursor"),
        "dataset_revision": data_revision,
        "dataset_changed": dataset_changed,
        "dataset_sha256": dataset.metadata.get("source_sha256"),
        "dataset_source_count": len(source_manifest) if isinstance(source_manifest, list) else None,
        "newest_source_id": latest_source.get("source_id"),
        "dataset_mix_policy": dataset_mix_policy,
        "base_epochs": base_epochs,
        "base_steps": steps,
        "steps_per_epoch": steps_per_epoch,
        "growth_policy": growth_policy,
        "growth_rounds": growth_rounds,
        "growth_data_policy": growth_data_policy,
        "growth_backbone_unfreeze_blocks": effective_growth_backbone_unfreeze_blocks,
        "growth_candidate_full_corpus_epochs": int(train_cfg.get("growth_full_corpus_epochs", 1)),
        "attention_mode": model.attention_mode,
        "active_blocks_before_growth": len(model.blocks),
        "parameters_before_growth": model.parameter_count(),
        "amp": amp,
        "device": device.type,
    }
    print("[HEL RUN PLAN] " + json.dumps(run_plan, ensure_ascii=False, sort_keys=True), flush=True)
    checkpoint_interval = int(train_cfg.get("checkpoint_interval", 4000))
    eval_examples = int(train_cfg.get("eval_examples", 0))
    min_quality_steps = int(train_cfg.get("min_quality_steps", 4000))
    checkpoint_eval_windows = int(train_cfg.get("checkpoint_eval_windows", 1024))
    if min_quality_steps < 1:
        raise ValueError("min_quality_steps must be positive")
    if checkpoint_eval_windows < 1:
        raise ValueError("checkpoint_eval_windows must be positive")
    log_every = int(train_cfg.get("log_every", 100))
    base_lr = float(
        resume_training_config.get("learning_rate", train_cfg.get("learning_rate", 0.0003))
        if args.resume else train_cfg.get("learning_rate", 0.0003)
    )
    if args.resume and "data_order_policy" not in resume_training_config:
        # Legacy checkpoints sampled with replacement; continue conservatively
        # while switching to exact full-data coverage.
        base_lr *= 0.5
    reference_batch_size = max(
        1,
        int(
            resume_training_config.get(
                "batch_size",
                train_cfg.get("batch_reference_size", 2),
            )
            if args.resume else train_cfg.get("batch_reference_size", 2)
        ),
    )
    batch_lr_scale_cap = float(train_cfg.get("batch_lr_scale_cap", 1.25))
    if batch_lr_scale_cap < 1.0:
        raise ValueError("batch_lr_scale_cap must be at least 1.0")
    batch_lr_scale = min(
        batch_lr_scale_cap,
        max(0.80, (batch_size / reference_batch_size) ** 0.25),
    )
    base_lr *= batch_lr_scale
    growth_lr = float(
        train_cfg.get("growth_learning_rate", base_lr / max(batch_lr_scale, 1e-8) * 0.5)
    ) * batch_lr_scale
    warmup_steps = int(train_cfg.get("warmup_steps", 250))
    warmup_total_windows = warmup_steps * reference_batch_size
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    min_growth_improvement = float(train_cfg.get("min_growth_improvement", 0.003))
    max_stratum_regression = float(train_cfg.get("max_stratum_regression", 0.04))
    eval_seed = int(train_cfg.get("eval_seed", 43117))
    amp_enabled = amp

    if args.resume and reference_batch_size != batch_size:
        print(
            f"[BATCH RESUME] previous={reference_batch_size} new={batch_size}; "
            "RFS2 target-window cursor and AdamW moments are retained",
            flush=True,
        )
    print(
        f"HEL Fractal Instruct | device={device.type} | GPU={gpu_name} | "
        f"CPU threads={torch.get_num_threads()} | batch={batch_size} | "
        f"sequence_bytes={sequence_bytes} | AMP={amp_enabled} | "
        f"attention={model.attention_mode} | "
        f"fractal_local_window={model.fractal_local_window} | "
        f"fractal_query_tile={model.fractal_query_tile}",
        flush=True,
    )
    print(
        json.dumps(
            {
                "logical_cpu_cores": logical_cores,
                "available_ram_bytes": ram_available,
                "gpu_free_bytes": free_bytes,
                "gpu_total_bytes": total_bytes,
                "train_records": len(train_ids),
                "validation_records": len(validation_ids),
                "train_target_windows": len(train_windows),
                "validation_target_windows": len(validation_windows),
                "steps_per_epoch": steps_per_epoch,
                "base_epochs": base_epochs,
                "dataset_tokens": int(dataset.tokens.numel()),
                "dataset_revision": data_revision,
                "dataset_sha256": dataset.metadata.get("source_sha256"),
                "active_blocks": len(model.blocks),
                "parameters": model.parameter_count(),
                "attention_mode": model.attention_mode,
                "fractal_local_window": model.fractal_local_window,
                "fractal_query_tile": model.fractal_query_tile,
                "model_raw_fp32_bytes": model.parameter_count() * 4,
                "restored_optimizer_tensors": restored_optimizer_tensors,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    data_order_seed = int(
        resume_training_config.get("data_order_seed", seed + 1_000_003)
    )
    base_data_progress = {
        "epoch": int(resume_progress.get("data_epoch", 0)),
        "cursor": int(resume_progress.get("data_cursor", 0)),
    }
    last_saved_step = (
        global_step
        if args.resume and bool(resume_validation_report.get("full_split", False))
        else -1
    )
    last_saved_report: dict[str, Any] | None = (
        resume_validation_report
        if args.resume and bool(resume_validation_report.get("full_split", False))
        else None
    )
    last_saved_status = resume_status

    def save_revision(
        report: dict[str, Any],
        status: str,
        active_optimizer: torch.optim.Optimizer | None,
        checkpoint_step: int,
        progress: dict[str, Any],
        changed_parameter_names: set[str] | None = None,
    ) -> None:
        nonlocal parent_revision, best_revision, best_validation_loss, last_saved_step, last_saved_status, last_saved_report
        current_loss = float(report["mean_loss"])
        improved = (
            bool(report.get("full_split", False))
            and int(checkpoint_step) >= min_quality_steps
            and current_loss < best_validation_loss
        )
        proposed_best = "__CURRENT__" if improved else best_revision
        revision, result = commit_model_revision(
            model_store,
            model,
            active_optimizer,
            global_step=checkpoint_step,
            parent_revision=parent_revision,
            best_revision=proposed_best,
            best_validation_loss=current_loss if improved else best_validation_loss,
            validation_report=report,
            dataset_revision=data_revision,
            dataset_sha256=str(dataset.metadata["source_sha256"]),
            training_config={
                "config_file": args.config.name,
                "device": device.type,
                "cpu_threads": torch.get_num_threads(),
                "batch_size": batch_size,
                "batch_reference_size": batch_size,
                "batch_lr_scale": batch_lr_scale,
                "batch_selection": "runtime-forward-backward-vram-probe" if auto_batch_requested else "explicit",
                "sequence_bytes": sequence_bytes,
                "attention_mode": model.attention_mode,
                "fractal_local_window": model.fractal_local_window,
                "fractal_query_tile": model.fractal_query_tile,
                "amp": amp_enabled,
                "optimizer": "AdamW",
                "learning_rate": base_lr,
                "checkpoint_interval": checkpoint_interval,
                "growth_policy": growth_policy,
                "growth_rounds": growth_rounds,
                "max_growth_rounds": max_growth_rounds,
                "growth_vram_free_fraction": growth_vram_free_fraction,
                "growth_retry": {
                    "parent_revision": growth_retry_parent_revision,
                    "previous_growth_history": growth_retry_previous_history,
                },
                "capacity_plan": capacity_plan,
                "dataset_transition_history": dataset_transition_history,
                "base_epochs": base_epochs,
                "steps_per_epoch": steps_per_epoch,
                "data_order_policy": (
                    "seeded-permutation-selected-curriculum-windows-once-per-epoch-v1"
                    if dataset_mix_policy is not None
                    else "seeded-permutation-all-assistant-target-windows-once-per-epoch-v1"
                ),
                "dataset_mix_policy": dataset_mix_policy,
                "growth_data_policy": growth_data_policy,
                "growth_full_corpus_epochs": int(train_cfg.get("growth_full_corpus_epochs", 1)),
                "growth_hard_record_fraction": float(train_cfg.get("growth_hard_record_fraction", 0.20)),
                "growth_hard_replay_ratio": float(train_cfg.get("growth_hard_replay_ratio", 0.25)),
                "growth_backbone_unfreeze_blocks": effective_growth_backbone_unfreeze_blocks,
                "growth_backbone_lr_multiplier": float(train_cfg.get("growth_backbone_lr_multiplier", 0.10)),
                "min_quality_steps": min_quality_steps,
                "checkpoint_eval_windows": checkpoint_eval_windows,
                "data_order_seed": data_order_seed,
                "grad_scaler_state": scaler.state_dict(),
            },
            growth_history=growth_history,
            training_progress={
                **progress,
                "data_epoch": int(base_data_progress["epoch"]),
                "data_cursor": int(base_data_progress["cursor"]),
                "data_order_policy": (
                    "seeded-permutation-selected-curriculum-windows-once-per-epoch-v1"
                    if dataset_mix_policy is not None
                    else "seeded-permutation-all-assistant-target-windows-once-per-epoch-v1"
                ),
            },
            status=status,
            changed_parameter_names=changed_parameter_names,
            sampler=sampler,
            device=device,
        )
        parent_revision = revision
        if improved:
            best_revision = revision
            best_validation_loss = current_loss
        last_saved_step = checkpoint_step
        last_saved_status = status
        last_saved_report = dict(report)
        from rfs2.hel_native_store import RFS2HelStore
        archive_path = RFS2HelStore(model_store, MODEL_FAMILY_ID).archive_path(revision)
        print(
            f"[RFS2 COMMIT] revision={revision} step={checkpoint_step} "
            f"parameters={model.parameter_count():,} "
            f"validation={current_loss:.5f} best={best_validation_loss:.5f} "
            f"archive_bytes={archive_path.stat().st_size if archive_path.is_file() else 'see store'}",
            flush=True,
        )

    # Before changing the effective batch on resume, establish a full held-out
    # quality baseline for the exact restored weights. This revision inherits
    # all model/optimizer tensors from its parent (empty changed-name set) and
    # stores only new RFS2 metadata/RNG tensors. The previous checkpoint remains
    # immutable and --revision best can always select the strongest full report.
    resume_report_is_full = bool(resume_validation_report.get("full_split", False))
    best_pointer_missing = not isinstance(best_revision, str) or not best_revision
    best_score_missing = not math.isfinite(best_validation_loss)
    if args.resume and (
        not resume_report_is_full or best_pointer_missing or best_score_missing
    ):
        if resume_report_is_full and math.isfinite(
            float(resume_validation_report.get("mean_loss", float("nan")))
        ):
            # Reuse a complete report already verified and embedded in RFS2.
            resume_baseline_report = resume_validation_report
            print(
                "[RESUME BASELINE] reusing the complete held-out report to restore the best pointer",
                flush=True,
            )
        else:
            print(
                "[RESUME BASELINE] evaluating the restored checkpoint on the complete held-out split",
                flush=True,
            )
            resume_baseline_report, _ = evaluate(
                model,
                dataset,
                validation_windows,
                batch_size=batch_size,
                sequence_bytes=sequence_bytes,
                device=device,
                sample_limit=0,
                seed=eval_seed,
                amp=amp_enabled,
            )
        print(
            f"[RESUME BASELINE VALIDATION] mean={resume_baseline_report['mean_loss']:.5f} "
            f"strata={json.dumps(resume_baseline_report['strata'], ensure_ascii=False)}",
            flush=True,
        )
        baseline_status = resume_status or "base-training"
        baseline_progress = dict(resume_progress)
        has_saved_cursor = (
            "data_epoch" in baseline_progress
            and "data_cursor" in baseline_progress
        )
        if not has_saved_cursor and resume_status == "base-training":
            legacy_start = int(baseline_progress.get("stage_step", 0))
            baseline_progress["base_mode"] = "full-data-coverage"
            baseline_progress["stage_target_steps"] = legacy_start + steps
        elif not has_saved_cursor and resume_status in {
            "base-trained", "growth-accepted", "growth-rejected", "training-complete"
        }:
            # Convert a legacy completed checkpoint into an explicit base-stage
            # cursor. If interrupted before its first training checkpoint, the
            # next resume must still perform full-data coverage, not skip to growth.
            baseline_status = "base-training"
            baseline_progress.update(
                {
                    "stage": "base",
                    "stage_step": 0,
                    "stage_target_steps": steps,
                    "base_mode": "full-data-coverage",
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": growth_rounds,
                }
            )
        save_revision(
            resume_baseline_report,
            baseline_status,
            optimizer,
            global_step,
            baseline_progress,
            changed_parameter_names=set(),
        )

    base_target_steps = steps
    base_start_step = 0
    base_completed = False
    base_mode = "initial"

    if not args.resume:
        initial_report, _ = evaluate(
            model,
            dataset,
            validation_windows,
            batch_size=batch_size,
            sequence_bytes=sequence_bytes,
            device=device,
            sample_limit=checkpoint_eval_windows,
            seed=eval_seed,
            amp=amp_enabled,
        )
        save_revision(
            initial_report,
            "base-training",
            optimizer,
            global_step,
            {
                "stage": "base",
                "stage_step": 0,
                "stage_target_steps": steps,
                "base_mode": "initial",
                "growth_rounds_completed": 0,
                "growth_rounds_target": growth_rounds,
                "data_epoch": 0,
                "data_cursor": 0,
                "data_order_policy": "seeded-permutation-all-assistant-target-windows-once-per-epoch-v1",
                "data_unit": "assistant-target-window",
                "window_context_bytes": max(1, sequence_bytes // 2),
                "window_target_stride_bytes": sequence_bytes - max(1, sequence_bytes // 2),
            },
        )

    if args.resume:
        if resume_status == "base-training":
            if resume_progress.get("stage") != "base":
                raise ValueError("RFS2 checkpoint has an invalid base-training cursor")
            base_start_step = int(resume_progress.get("stage_step", 0))
            base_mode = str(resume_progress.get("base_mode", "initial"))
            saved_target = int(resume_progress.get("stage_target_steps", steps))
            has_data_cursor = (
                "data_epoch" in resume_progress and "data_cursor" in resume_progress
            )
            if args.steps is not None:
                base_target_steps = int(args.steps)
            elif has_data_cursor:
                target_epochs = (
                    base_epochs if dataset_changed
                    else int(resume_training_config.get("base_epochs", base_epochs))
                )
                remaining_updates = remaining_batch_steps(
                    len(train_windows),
                    batch_size,
                    int(base_data_progress["epoch"]),
                    int(base_data_progress["cursor"]),
                    target_epochs,
                )
                base_target_steps = base_start_step + remaining_updates
                if reference_batch_size != batch_size:
                    print(
                        f"[BATCH SCHEDULE] recomputed remaining updates={remaining_updates} "
                        f"from epoch={base_data_progress['epoch']} "
                        f"cursor={base_data_progress['cursor']}/{len(train_windows)} "
                        f"target_epochs={target_epochs}",
                        flush=True,
                    )
            else:
                # Legacy checkpoints used sampling with replacement and did not
                # persist a record cursor. Start two configured full passes from
                # the checkpoint instead of pretending the old random draws were
                # a complete epoch.
                base_mode = "full-data-coverage"
                base_target_steps = base_start_step + steps
            if base_start_step > base_target_steps:
                raise ValueError(
                    "The requested base step target is behind the saved RFS2 cursor; "
                    "increase --steps to the saved total or start a new model family."
                )
        elif resume_status in {
            "base-trained", "growth-accepted", "growth-rejected", "training-complete"
        }:
            base_completed = True
            if args.additional_base_steps > 0:
                base_completed = False
                base_mode = "additional"
                base_target_steps = int(args.additional_base_steps)
            elif not (
                "data_epoch" in resume_progress and "data_cursor" in resume_progress
            ):
                # A legacy completed checkpoint predates complete-record
                # traversal. Run the configured full-data passes before any
                # further growth decision, preserving its weights and moments.
                base_completed = False
                base_mode = "full-data-coverage"
                base_start_step = 0
                base_target_steps = steps
        else:
            raise ValueError(
                f"Cannot resume unknown RFS2 training stage: {resume_status!r}"
            )

    if not base_completed:
        def save_base_checkpoint(checkpoint_step: int, local_step: int) -> None:
            epoch_complete = int(base_data_progress["cursor"]) == 0
            report, _ = evaluate(
                model,
                dataset,
                validation_windows,
                batch_size=batch_size,
                sequence_bytes=sequence_bytes,
                device=device,
                sample_limit=0 if epoch_complete else checkpoint_eval_windows,
                seed=eval_seed,
                amp=amp_enabled,
            )
            save_revision(
                report,
                "base-training",
                optimizer,
                checkpoint_step,
                {
                    "stage": "base",
                    "stage_step": local_step,
                    "stage_target_steps": base_target_steps,
                    "base_mode": base_mode,
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": growth_rounds,
                    "data_unit": "assistant-target-window",
                    "window_context_bytes": max(1, sequence_bytes // 2),
                    "window_target_stride_bytes": sequence_bytes - max(1, sequence_bytes // 2),
                },
            )

        global_step = train_steps(
            model,
            optimizer,
            scaler,
            dataset,
            train_windows,
            steps=base_target_steps,
            global_step=global_step,
            batch_size=batch_size,
            sequence_bytes=sequence_bytes,
            learning_rate=base_lr,
            warmup_steps=warmup_steps,
            max_grad_norm=max_grad_norm,
            device=device,
            sampler=sampler,
            amp=amp_enabled,
            log_every=log_every,
            stage_name="base",
            candidate_only=False,
            checkpoint_interval=checkpoint_interval,
            on_checkpoint=save_base_checkpoint,
            start_local_step=base_start_step,
            data_progress=base_data_progress,
            data_order_seed=data_order_seed,
            schedule_total_windows=(
                base_epochs * len(train_windows)
                if base_epochs > 0 and base_mode != "additional"
                else None
            ),
            warmup_total_windows=warmup_total_windows,
        )

    if (
        last_saved_step == global_step
        and last_saved_report is not None
        and bool(last_saved_report.get("full_split", False))
    ):
        base_report = last_saved_report
        _base_scores = []
    else:
        base_report, _base_scores = evaluate(
            model,
            dataset,
            validation_windows,
            batch_size=batch_size,
            sequence_bytes=sequence_bytes,
            device=device,
            sample_limit=eval_examples,
            seed=eval_seed,
            amp=amp_enabled,
        )
    print(
        f"[BASE VALIDATION] mean={base_report['mean_loss']:.5f} "
        f"strata={json.dumps(base_report['strata'], ensure_ascii=False)} "
        f"uniform_byte_baseline={UNIFORM_BYTE_LOSS:.5f}",
        flush=True,
    )
    if not base_completed:
        save_revision(
            base_report,
            "base-trained",
            optimizer,
            global_step,
            {
                "stage": "growth",
                "stage_step": len(growth_history),
                "stage_target_steps": growth_rounds,
                "base_mode": base_mode,
                "growth_rounds_completed": len(growth_history),
                "growth_rounds_target": growth_rounds,
            },
            changed_parameter_names=(
                set() if last_saved_step == global_step else None
            ),
        )

    if (
        not bool(base_report.get("full_split", False))
        or global_step < min_quality_steps
        or float(base_report["mean_loss"]) >= UNIFORM_BYTE_LOSS - 0.02
    ):
        print(
            "[BASE GATE NOT PASSED] The RFS2 checkpoint is retained, but growth is stopped. "
            "A trained-step minimum, complete held-out evaluation, and improvement over "
            "the uniform-byte baseline are all required.",
            flush=True,
        )
        return

    if growth_policy == "adaptive":
        if capacity_plan is None:
            capacity_plan = plan_growth_capacity(
                dataset.metadata,
                base_report,
                max_growth_rounds=max_growth_rounds,
                heads=int(model.heads),
                base_width_increment=int(model_cfg.get("growth_width_increment", 48)),
                base_rank_increment=int(model_cfg.get("growth_rank_increment", 16)),
                minimum_pressure=float(train_cfg.get("adaptive_growth_minimum_pressure", 0.08)),
            )
            capacity_plan["growth_history_start"] = len(growth_history)
            capacity_plan["dataset_revision"] = data_revision
            print(
                "[FRACTAL CAPACITY PLAN] "
                + json.dumps(capacity_plan, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            # Save the deterministic budget before candidate work so an interrupted
            # run resumes the same plan from the immutable RFS2 lineage.
            plan_progress = dict(resume_progress)
            plan_progress.update(
                {
                    "stage": "growth",
                    "stage_step": len(growth_history),
                    "stage_target_steps": int(capacity_plan["proposal_budget"]),
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": int(capacity_plan["proposal_budget"]),
                }
            )
            plan_status = last_saved_status or "base-trained"
            save_revision(
                base_report,
                plan_status,
                optimizer,
                global_step,
                plan_progress,
                changed_parameter_names=set(),
            )
        growth_rounds = int(capacity_plan.get("growth_history_start", 0)) + int(
            capacity_plan["proposal_budget"]
        )
        print(
            f"[FRACTAL CAPACITY] adaptive proposals={int(capacity_plan['proposal_budget'])}/{max_growth_rounds} "
            f"pressure={float(capacity_plan['pressure_score']):.4f} "
            f"width_increment={int(capacity_plan['width_increment'])} "
            f"rank_increment={int(capacity_plan['rank_increment'])}",
            flush=True,
        )

    current_full_report = base_report
    growth_round_start = len(growth_history) + 1
    for growth_round in range(growth_round_start, growth_rounds + 1):
        baseline_report = current_full_report
        legacy_probe_size = int(train_cfg.get("hard_example_sample", 256))
        hard_probe_limit = min(
            len(train_windows),
            int(train_cfg.get(
                "hard_example_sample_windows",
                max(2048, legacy_probe_size * 8),
            )),
        )
        hard_probe_windows = sample_stratified_target_windows(
            train_windows, dataset, hard_probe_limit,
            sequence_bytes=sequence_bytes, seed=eval_seed + growth_round,
        )
        _hard_report, scores = evaluate(
            model, dataset, hard_probe_windows,
            batch_size=batch_size, sequence_bytes=sequence_bytes,
            device=device, sample_limit=0,
            seed=eval_seed + growth_round, amp=amp_enabled,
        )
        growth_full_epochs = int(train_cfg.get("growth_full_corpus_epochs", 1))
        if growth_full_epochs < 1:
            raise ValueError("training.growth_full_corpus_epochs must be positive")
        if growth_data_policy == "full-corpus":
            hard_fraction = float(train_cfg.get("growth_hard_record_fraction", 0.20))
            hard_record_ids = select_stratified_hard_records(
                scores,
                dataset,
                sequence_bytes=sequence_bytes,
                fraction=hard_fraction,
            )
            hard_windows = [
                window for window in train_windows if int(window[0]) in hard_record_ids
            ]
            hard_replay_ratio = float(train_cfg.get("growth_hard_replay_ratio", 0.25))
            if not math.isfinite(hard_replay_ratio) or not 0.0 <= hard_replay_ratio <= 1.0:
                raise ValueError("training.growth_hard_replay_ratio must be finite and in [0, 1]")
            replay_count = min(
                len(hard_windows),
                int(round(len(hard_windows) * hard_replay_ratio)),
            )
            replay_windows = sample_stratified_target_windows(
                hard_windows,
                dataset,
                replay_count,
                sequence_bytes=sequence_bytes,
                seed=eval_seed + 1_000_003 * growth_round,
            ) if replay_count else []
            # Every active curriculum window is seen once; hard windows are
            # additional exposure, not a replacement for full-corpus coverage.
            candidate_windows = list(train_windows) + replay_windows
            candidate_steps = math.ceil(len(candidate_windows) / batch_size) * growth_full_epochs
            backbone_unfreeze_blocks = min(
                effective_growth_backbone_unfreeze_blocks, len(model.blocks)
            )
            backbone_lr_multiplier = float(
                train_cfg.get("growth_backbone_lr_multiplier", 0.10)
            )
            if not math.isfinite(backbone_lr_multiplier) or not 0.0 < backbone_lr_multiplier <= 1.0:
                raise ValueError("training.growth_backbone_lr_multiplier must be finite and in (0, 1]")
        else:
            hard_fraction = float(train_cfg.get("hard_example_fraction", 0.35))
            hard_windows = select_stratified_hard_windows(
                scores,
                dataset,
                sequence_bytes=sequence_bytes,
                fraction=hard_fraction,
            )
            replay_ratio = float(train_cfg.get("growth_replay_ratio", 0.50))
            if not math.isfinite(replay_ratio) or replay_ratio < 0.0 or replay_ratio > 4.0:
                raise ValueError("training.growth_replay_ratio must be finite and in [0, 4]")
            replay_count = min(
                max(0, len(train_windows) - len(hard_windows)),
                int(round(len(hard_windows) * replay_ratio)),
            )
            replay_windows = sample_stratified_target_windows(
                train_windows, dataset, replay_count,
                sequence_bytes=sequence_bytes,
                seed=eval_seed + 1_000_003 * growth_round,
                exclude=set(hard_windows),
            )
            candidate_windows = hard_windows + replay_windows
            candidate_steps = growth_steps
            backbone_unfreeze_blocks = 0
            backbone_lr_multiplier = 1.0

        if not candidate_windows:
            raise RuntimeError("Growth candidate pool is empty after hard/replay sampling")
        print(
            f"[GROWTH SAMPLING] policy={growth_data_policy} "
            f"probe_windows={len(hard_probe_windows)} "
            f"hard_records={len(hard_record_ids) if growth_data_policy == 'full-corpus' else len({w[0] for w in hard_windows})} "
            f"hard_windows={len(hard_windows)} replay_windows={len(replay_windows)} "
            f"full_curriculum_windows={len(train_windows)} "
            f"candidate_windows={len(candidate_windows)} candidate_steps={candidate_steps}",
            flush=True,
        )

        rank_increment = int(
            capacity_plan.get("rank_increment", model_cfg.get("growth_rank_increment", 16))
            if capacity_plan is not None else model_cfg.get("growth_rank_increment", 16)
        )
        rank = int(model_cfg.get("base_rank", 80)) + (
            len(model.blocks) - int(model_cfg.get("base_layers", 4)) + 1
        ) * rank_increment
        print(
            f"[GROWTH PROPOSAL] round={growth_round} "
            f"new_fractal_block={len(model.blocks)} rank={rank} "
            f"hard_windows={len(hard_windows)} replay_windows={len(replay_windows)} "
            f"baseline={baseline_report['mean_loss']:.5f}",
            flush=True,
        )

        width_increment = int(
            capacity_plan.get("width_increment", model_cfg.get("growth_width_increment", 40))
            if capacity_plan is not None else model_cfg.get("growth_width_increment", 40)
        )
        candidate_width = model.current_width + width_increment
        candidate_parameter_count = growth_candidate_parameter_count(
            input_width=model.current_width,
            output_width=candidate_width,
            rank=rank,
            ff_mult=int(model_cfg.get("ff_mult", 3)),
        )
        backbone_parameter_count = 0
        backbone_activation_width = 0
        if growth_data_policy == "full-corpus" and backbone_unfreeze_blocks:
            selected_backbone_widths = model.block_widths[-backbone_unfreeze_blocks:]
            backbone_activation_width = sum(selected_backbone_widths)
            backbone_parameter_count = sum(
                parameter.numel()
                for block in model.blocks[-backbone_unfreeze_blocks:]
                for parameter in block.parameters()
            )
        resource_report = candidate_resource_budget(
            candidate_parameter_count,
            sequence_bytes=sequence_bytes,
            batch_size=batch_size,
            candidate_width=candidate_width,
            device=device,
            extra_trainable_parameters=backbone_parameter_count,
            extra_activation_width=backbone_activation_width,
            growth_vram_free_fraction=growth_vram_free_fraction,
        )
        if not resource_report["fits"]:
            growth_record = {
                "round": growth_round,
                "block_index": len(model.blocks),
                "rank": rank,
                "width": candidate_width,
                "width_increment": width_increment,
                "status": "rejected-resource-budget",
                "resource_report": resource_report,
                "gates": {
                    "provenance": True,
                    "schema": True,
                    "held_out_quality": False,
                    "regression": False,
                    "resource_budget": False,
                    "safety": True,
                },
            }
            growth_history.append(growth_record)
            print(
                f"[GROWTH REJECTED: RESOURCE BUDGET] "
                f"required={resource_report['required_bytes']:,} "
                f"safe_budget={resource_report['safe_budget_bytes']:,} "
                f"free_fraction={resource_report.get('free_vram_fraction', 0.50):.0%} "
                f"available={resource_report['available_bytes']:,} "
                f"candidate_width={candidate_width}",
                flush=True,
            )
            save_revision(
                baseline_report,
                "growth-rejected",
                optimizer,
                global_step,
                {
                    "stage": "growth",
                    "stage_step": len(growth_history),
                    "stage_target_steps": growth_rounds,
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": growth_rounds,
                },
                changed_parameter_names=set(),
            )
            continue

        # Allocate the new block only after the hardware budget has approved it.
        model.add_growth_block(rank, width_increment=width_increment)
        candidate_parameters = (
            list(model.blocks[-1].parameters())
            + list(model.final_norm.parameters())
            + list(model.lm_head.parameters())
        )
        retired_output_parameters = (
            list(model._growth_previous[0].parameters())
            + list(model._growth_previous[1].parameters())
        )
        backbone_parameters: list[torch.nn.Parameter] = []
        if growth_data_policy == "full-corpus" and backbone_unfreeze_blocks:
            backbone_blocks = list(
                model.blocks[-(backbone_unfreeze_blocks + 1):-1]
            )
            backbone_parameters = [
                parameter
                for block in backbone_blocks
                for parameter in block.parameters()
            ]
        backbone_weight_snapshots = {
            parameter: parameter.detach().clone()
            for parameter in backbone_parameters
        }
        backbone_optimizer_snapshots: dict[torch.nn.Parameter, dict[str, Any]] = {}
        for parameter in backbone_parameters:
            if parameter in optimizer.state:
                backbone_optimizer_snapshots[parameter] = {
                    key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                    for key, value in optimizer.state[parameter].items()
                }

        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in backbone_parameters + candidate_parameters:
            parameter.requires_grad_(True)

        # Existing backbone moments are retained. The candidate's newly added
        # parameters get their own AdamW group and full learning-rate multiplier.
        for group in optimizer.param_groups:
            group["lr_multiplier"] = (
                backbone_lr_multiplier if backbone_parameters else 1.0
            )
        optimizer.add_param_group(
            {
                "params": candidate_parameters,
                "lr": growth_lr,
                "lr_multiplier": 1.0,
                "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
            }
        )
        frozen_block_count = max(
            0,
            len(model.blocks) - 1
            - (
                backbone_unfreeze_blocks
                if growth_data_policy == "full-corpus"
                else 0
            ),
        )
        global_step = train_steps(
            model,
            optimizer,
            scaler,
            dataset,
            candidate_windows,
            steps=candidate_steps,
            global_step=global_step,
            batch_size=batch_size,
            sequence_bytes=sequence_bytes,
            learning_rate=growth_lr,
            warmup_steps=max(50, warmup_steps // 2),
            max_grad_norm=max_grad_norm,
            device=device,
            sampler=sampler,
            amp=amp_enabled,
            log_every=log_every,
            stage_name=f"growth-{growth_round}",
            candidate_only=(growth_data_policy != "full-corpus"),
            frozen_block_count=frozen_block_count,
            data_order_seed=seed + growth_round * 1_000_003,
        )

        candidate_report, _ = evaluate(
            model,
            dataset,
            validation_windows,
            batch_size=batch_size,
            sequence_bytes=sequence_bytes,
            device=device,
            # Publication requires the entire held-out target set.
            sample_limit=0,
            seed=eval_seed,
            amp=amp_enabled,
        )
        improvement = float(baseline_report["mean_loss"]) - float(candidate_report["mean_loss"])
        regressions = {
            bucket: float(candidate_report["strata"][bucket]) - float(value)
            for bucket, value in baseline_report["strata"].items()
            if bucket in candidate_report["strata"]
            and float(candidate_report["strata"][bucket]) - float(value) > max_stratum_regression
        }
        full_validation_ok = bool(
            baseline_report.get("full_split", False)
            and candidate_report.get("full_split", False)
        )
        strata_coverage_ok = (
            set(candidate_report.get("strata", {}))
            == set(baseline_report.get("strata", {}))
        )
        accepted = (
            full_validation_ok
            and strata_coverage_ok
            and improvement >= min_growth_improvement
            and not regressions
        )

        growth_record = {
            "round": growth_round,
            "block_index": len(model.blocks) - 1,
            "rank": rank,
            "width": model.block_widths[-1],
            "width_increment": width_increment,
            "rank_increment": rank_increment,
            "growth_policy": growth_policy,
            "capacity_pressure_score": (
                float(capacity_plan["pressure_score"]) if capacity_plan is not None else None
            ),
            "capacity_proposal_budget": (
                int(capacity_plan["proposal_budget"]) if capacity_plan is not None else growth_rounds
            ),
            "trained_examples": len({window[0] for window in candidate_windows}),
            "hard_probe_windows": len(hard_probe_windows),
            "hard_candidate_windows": len(hard_windows),
            "replay_windows": len(replay_windows),
            "full_curriculum_windows": len(train_windows),
            "trained_windows": len(candidate_windows),
            "candidate_steps": candidate_steps,
            "candidate_coverage_epochs": (
                growth_full_epochs if growth_data_policy == "full-corpus" else 0
            ),
            "growth_data_policy": growth_data_policy,
            "backbone_unfreeze_blocks": backbone_unfreeze_blocks,
            "backbone_unfrozen_parameters": len(backbone_parameters),
            "backbone_lr_multiplier": backbone_lr_multiplier,
            "context_policy": "instruction-anchor-plus-recent-answer-v1",
            "full_validation": full_validation_ok,
            "strata_coverage": strata_coverage_ok,
            "baseline_validation_loss": float(baseline_report["mean_loss"]),
            "candidate_validation_loss": float(candidate_report["mean_loss"]),
            "improvement_nats_per_byte": improvement,
            "minimum_improvement": min_growth_improvement,
            "resource_report": resource_report,
            "stratum_regressions": regressions,
            "status": "accepted" if accepted else "rejected",
            "gates": {
                "provenance": True,
                "schema": True,
                "full_validation": full_validation_ok,
                "strata_coverage": strata_coverage_ok,
                "held_out_quality": improvement >= min_growth_improvement,
                "regression": not regressions,
                "resource_budget": bool(resource_report["fits"]),
                "safety": True,
            },
        }

        if accepted:
            growth_history.append(growth_record)
            current_full_report = candidate_report
            model.accept_growth_block()
            retired_ids = {id(parameter) for parameter in retired_output_parameters}
            for parameter in retired_output_parameters:
                optimizer.state.pop(parameter, None)
            for group in optimizer.param_groups:
                group["params"] = [
                    parameter
                    for parameter in group["params"]
                    if id(parameter) not in retired_ids
                ]
            for group in optimizer.param_groups:
                group["lr_multiplier"] = 1.0
            restore_trainable(model)
            print(
                f"[GROWTH ACCEPTED] block={growth_record['block_index']} "
                f"width={growth_record['width']} rank={rank} "
                f"improvement={improvement:.5f} "
                f"active_blocks={len(model.blocks)} parameters={model.parameter_count():,}",
                flush=True,
            )
            changed_ids = {
                id(parameter) for parameter in candidate_parameters + backbone_parameters
            }
            changed_names = {
                name for name, parameter in model.named_parameters()
                if id(parameter) in changed_ids
            }
            save_revision(
                candidate_report,
                "growth-accepted",
                optimizer,
                global_step,
                {
                    "stage": "growth",
                    "stage_step": len(growth_history),
                    "stage_target_steps": growth_rounds,
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": growth_rounds,
                },
                changed_parameter_names=changed_names,
            )
        else:
            growth_history.append(growth_record)
            current_full_report = baseline_report
            for parameter in candidate_parameters:
                optimizer.state.pop(parameter, None)
            if not optimizer.param_groups:
                raise RuntimeError("Candidate optimizer group unexpectedly disappeared")
            optimizer.param_groups.pop()
            model.remove_growth_block()
            with torch.no_grad():
                for parameter, snapshot in backbone_weight_snapshots.items():
                    parameter.copy_(snapshot)
            for parameter in backbone_parameters:
                if parameter in backbone_optimizer_snapshots:
                    optimizer.state[parameter] = backbone_optimizer_snapshots[parameter]
                else:
                    optimizer.state.pop(parameter, None)
            for group in optimizer.param_groups:
                group["lr_multiplier"] = 1.0
            restore_trainable(model)
            print(
                f"[GROWTH REJECTED] width={growth_record['width']} rank={rank} "
                f"improvement={improvement:.5f} "
                f"regressions={json.dumps(regressions, ensure_ascii=False)} "
                f"active_blocks={len(model.blocks)}",
                flush=True,
            )
            save_revision(
                baseline_report,
                "growth-rejected",
                optimizer,
                global_step,
                {
                    "stage": "growth",
                    "stage_step": len(growth_history),
                    "stage_target_steps": growth_rounds,
                    "growth_rounds_completed": len(growth_history),
                    "growth_rounds_target": growth_rounds,
                },
                changed_parameter_names=set(),
            )

    final_report = current_full_report
    if (
        len(growth_history) >= growth_rounds
        and last_saved_status != "training-complete"
    ):
        save_revision(
            final_report,
            "training-complete",
            optimizer,
            global_step,
            {
                "stage": "complete",
                "stage_step": len(growth_history),
                "stage_target_steps": growth_rounds,
                "growth_rounds_completed": len(growth_history),
                "growth_rounds_target": growth_rounds,
            },
            changed_parameter_names=set(),
        )

    print(
        json.dumps(
            {
                "status": "complete",
                "latest_revision": parent_revision,
                "best_revision": best_revision,
                "global_step": global_step,
                "active_blocks": len(model.blocks),
                "parameters": model.parameter_count(),
                "raw_fp32_model_bytes": model.parameter_count() * 4,
                "best_validation_loss": best_validation_loss,
                "final_validation": final_report,
                "rfs2_store": str(model_store),
                "history_compaction": "not performed; immutable RFS2 revisions retained",
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
