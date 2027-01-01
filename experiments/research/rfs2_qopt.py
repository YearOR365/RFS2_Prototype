#!/usr/bin/env python3
"""RFS2_QOPT: research-only Standard / exact Heuristic / QUBO-SA comparison.

The experiment writes real RFS2 v2.1 paged-index archives through the production
Writer and Reader. No production modules or archive format are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rfs2 import RFS2Reader, RFS2Writer
from rfs2 import reader as reader_module
from rfs2 import writer as writer_module
from rfs2.codecs import Codec, get_codec

MIB = 1024 * 1024
CHUNK_BYTES = 1024 * 1024
SOURCE_BLOCK_BYTES = 4 * MIB
DEFAULT_BUDGET_FACTOR = 0.65
DEFAULT_QUANTUM_MS = 2.0
DTYPE_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "U16": 2, "I16": 2, "BF16": 2, "F16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
STRATEGIES = ("standard", "heuristic", "quantum_inspired")


@dataclass
class Candidate:
    key: str
    raw_size: int
    deflate_size: int
    occurrences: int = 0
    raw_encode_cpu: float = 0.0
    deflate_encode_cpu: float = 0.0
    raw_decode_cpu: float = 0.0
    deflate_decode_cpu: float = 0.0
    cost_units: int = 0
    benefit_bytes: int = 0


class StageStats:
    """Thread-safe codec-only timing; CPU time is summed across worker threads."""
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.values: dict[str, dict[str, float | int]] = {}

    def add(self, operation: str, codec: str, raw_bytes: int,
            cpu_seconds: float, wall_seconds: float) -> None:
        key = operation + ":" + codec
        with self.lock:
            row = self.values.setdefault(key, {
                "calls": 0, "raw_bytes": 0, "cpu_seconds": 0.0,
                "worker_wall_seconds_sum": 0.0,
            })
            row["calls"] = int(row["calls"]) + 1
            row["raw_bytes"] = int(row["raw_bytes"]) + raw_bytes
            row["cpu_seconds"] = float(row["cpu_seconds"]) + cpu_seconds
            row["worker_wall_seconds_sum"] = (
                float(row["worker_wall_seconds_sum"]) + wall_seconds
            )

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            copied = {k: dict(v) for k, v in self.values.items()}
        totals = {"encode_cpu_seconds": 0.0, "decode_cpu_seconds": 0.0,
                  "encode_raw_bytes": 0, "decode_raw_bytes": 0}
        for key, row in copied.items():
            operation = key.split(":", 1)[0]
            if operation == "encode":
                totals["encode_cpu_seconds"] += float(row["cpu_seconds"])
                totals["encode_raw_bytes"] += int(row["raw_bytes"])
            else:
                totals["decode_cpu_seconds"] += float(row["cpu_seconds"])
                totals["decode_raw_bytes"] += int(row["raw_bytes"])
        return {"codecs": copied, **totals}


def _thread_cpu() -> float:
    return time.thread_time() if hasattr(time, "thread_time") else time.process_time()


def _process_cpu() -> float:
    return time.process_time()


def _instrument_codec_factory(original_factory, stats: StageStats, operation: str):
    def factory(name: str) -> Codec:
        codec = original_factory(name)
        if operation == "encode":
            def measured(data: bytes, level: int = 6) -> bytes:
                cpu_start, wall_start = _thread_cpu(), time.perf_counter()
                result = codec.encode(data, level)
                stats.add("encode", codec.name, len(data),
                          _thread_cpu() - cpu_start, time.perf_counter() - wall_start)
                return result
            return Codec(codec.name, measured, codec.decode)

        def measured_decode(data: bytes, raw_size: int, max_output: int) -> bytes:
            cpu_start, wall_start = _thread_cpu(), time.perf_counter()
            result = codec.decode(data, raw_size, max_output)
            stats.add("decode", codec.name, raw_size,
                      _thread_cpu() - cpu_start, time.perf_counter() - wall_start)
            return result
        return Codec(codec.name, codec.encode, measured_decode)
    return factory


class PlannedRFS2Writer(RFS2Writer):
    """Research-only per-chunk codec-plan adapter over the unchanged RFS2Writer."""
    def __init__(self, *args, codec_plan: dict[str, str], **kwargs):
        self._qopt_codec_plan = codec_plan
        self._qopt_seen: dict[str, int] = {}
        self._qopt_seen_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _prepare_piece(self, piece: bytes, codec: str, codec_impl: Any | None):
        del codec, codec_impl
        key = hashlib.sha256(piece).hexdigest()
        try:
            selected = self._qopt_codec_plan[key]
        except KeyError as exc:
            raise RuntimeError("QOPT codec plan has no entry for chunk " + key) from exc
        impl = writer_module.get_codec(selected)
        encoded = impl.encode(piece, self.deflate_level)
        raw_hash = hashlib.sha256(piece).hexdigest()
        raw_crc32 = zlib.crc32(piece) & 0xFFFFFFFF
        with self._qopt_seen_lock:
            self._qopt_seen[key] = self._qopt_seen.get(key, 0) + 1
        return encoded, selected, raw_hash, raw_crc32, len(piece)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_safetensors(path: Path, label: str, expected_hash: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    file_hash = hash_file(path)
    if file_hash != expected_hash.lower():
        raise ValueError(f"{label}: checkpoint SHA-256 mismatch: {file_hash}")
    size = path.stat().st_size
    with path.open("rb") as source:
        raw_length = source.read(8)
        if len(raw_length) != 8:
            raise ValueError("Truncated Safetensors header length")
        header_size = struct.unpack("<Q", raw_length)[0]
        if header_size <= 0 or header_size > min(size - 8, 100 * MIB):
            raise ValueError("Invalid Safetensors header length")
        header_raw = source.read(header_size)
        if len(header_raw) != header_size:
            raise ValueError("Truncated Safetensors header")
    header = json.loads(header_raw.decode("utf-8"))
    data_offset = 8 + header_size
    tensors = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        dtype = str(descriptor["dtype"]).upper()
        shape = [int(value) for value in descriptor["shape"]]
        offsets = descriptor["data_offsets"]
        if dtype not in DTYPE_ITEMSIZE or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Unsupported Safetensors descriptor: {label}/{name} ({dtype})")
        start, stop = int(offsets[0]), int(offsets[1])
        numel = math.prod(shape)
        expected_bytes = numel * DTYPE_ITEMSIZE[dtype]
        if start < 0 or stop < start or stop - start != expected_bytes:
            raise ValueError(f"Invalid tensor shape/offsets: {label}/{name}")
        if data_offset + stop > size:
            raise ValueError(f"Tensor extends past source file: {label}/{name}")
        tensors.append({
            "name": name, "dtype": dtype, "shape": shape,
            "raw_bytes": expected_bytes, "absolute_offset": data_offset + start,
            "length": stop - start,
        })
    ranges = sorted((t["absolute_offset"], t["absolute_offset"] + t["length"], t["name"])
                    for t in tensors)
    cursor = data_offset
    for start, stop, name in ranges:
        if start != cursor:
            raise ValueError(f"Safetensors payload gap/overlap at {label}/{name}")
        cursor = stop
    if cursor != size:
        raise ValueError("Safetensors has trailing or unreferenced payload bytes")
    return {"label": label, "path": str(path), "file_bytes": size,
            "sha256": file_hash, "data_offset": data_offset,
            "tensors": sorted(tensors, key=lambda item: item["name"])}


def iter_tensor_chunks(model: dict[str, Any], tensor: dict[str, Any],
                       chunk_bytes: int = CHUNK_BYTES) -> Iterator[bytes]:
    remaining = int(tensor["length"])
    itemsize = DTYPE_ITEMSIZE[tensor["dtype"]]
    aligned = max(itemsize, (chunk_bytes // itemsize) * itemsize)
    with Path(model["path"]).open("rb") as source:
        source.seek(tensor["absolute_offset"])
        while remaining:
            block = source.read(min(aligned, remaining))
            if not block:
                raise ValueError("Unexpected EOF in " + tensor["name"])
            if len(block) % itemsize and len(block) != remaining:
                raise ValueError("Chunk is not dtype aligned: " + tensor["name"])
            remaining -= len(block)
            yield block


def source_tensor_hashes(model: dict[str, Any]) -> dict[str, str]:
    result = {}
    for tensor in model["tensors"]:
        digest = hashlib.sha256()
        size = 0
        for block in iter_tensor_chunks(model, tensor, SOURCE_BLOCK_BYTES):
            digest.update(block)
            size += len(block)
        if size != tensor["raw_bytes"]:
            raise ValueError("Source tensor byte count mismatch: " + tensor["name"])
        result[tensor["name"]] = digest.hexdigest()
    return result


def _cpu_time_around(function, *args):
    start = _thread_cpu()
    result = function(*args)
    return result, _thread_cpu() - start


def prepare_candidates(model: dict[str, Any], source_hashes: dict[str, str],
                       quantum_seconds: float) -> tuple[list[Candidate], dict[str, Any]]:
    """Measure exact RAW/DEFLATE candidates; keep only compact per-content records."""
    raw_codec, deflate_codec = get_codec("raw"), get_codec("deflate")
    groups: dict[str, Candidate] = {}
    candidate_cpu_start = _process_cpu()
    candidate_wall_start = time.perf_counter()
    tensor_chunk_counts: dict[str, int] = {}

    for tensor in model["tensors"]:
        tensor_digest = hashlib.sha256()
        chunk_count = 0
        for piece in iter_tensor_chunks(model, tensor, CHUNK_BYTES):
            tensor_digest.update(piece)
            chunk_count += 1
            raw_encoded, raw_encode_cpu = _cpu_time_around(raw_codec.encode, piece, 0)
            deflated, deflate_encode_cpu = _cpu_time_around(deflate_codec.encode, piece, 6)
            raw_decoded, raw_decode_cpu = _cpu_time_around(
                raw_codec.decode, raw_encoded, len(piece), len(piece)
            )
            deflate_decoded, deflate_decode_cpu = _cpu_time_around(
                deflate_codec.decode, deflated, len(piece), len(piece)
            )
            if raw_decoded != piece or deflate_decoded != piece:
                raise RuntimeError("Candidate codec failed exact chunk reconstruction")
            key = hashlib.sha256(piece).hexdigest()
            current = groups.get(key)
            if current is None:
                current = Candidate(key, len(piece), len(deflated))
                groups[key] = current
            elif current.raw_size != len(piece) or current.deflate_size != len(deflated):
                raise RuntimeError("SHA-256 collision/inconsistent candidate metadata")
            current.occurrences += 1
            current.raw_encode_cpu += raw_encode_cpu
            current.deflate_encode_cpu += deflate_encode_cpu
            current.raw_decode_cpu += raw_decode_cpu
            current.deflate_decode_cpu += deflate_decode_cpu
        tensor_chunk_counts[tensor["name"]] = chunk_count
        observed = tensor_digest.hexdigest()
        if observed != source_hashes[tensor["name"]]:
            raise RuntimeError("Candidate scan differs from source tensor SHA-256: " + tensor["name"])

    for item in groups.values():
        # Include the four-byte difference between the JSON codec labels.
        item.benefit_bytes = item.raw_size - item.deflate_size - (
            len("deflate") - len("raw")
        )
        extra_cpu = max(0.0, item.deflate_encode_cpu - item.raw_encode_cpu)
        item.cost_units = max(1, math.ceil(extra_cpu / quantum_seconds)) if item.benefit_bytes > 0 else 0

    summary = {
        "candidate_unique_contents": len(groups),
        "candidate_chunk_occurrences": sum(x.occurrences for x in groups.values()),
        "candidate_prep_seconds": time.perf_counter() - candidate_wall_start,
        "candidate_prep_cpu_seconds": _process_cpu() - candidate_cpu_start,
        "candidate_raw_encode_cpu_seconds": sum(x.raw_encode_cpu for x in groups.values()),
        "candidate_deflate_encode_cpu_seconds": sum(x.deflate_encode_cpu for x in groups.values()),
        "candidate_raw_decode_cpu_seconds": sum(x.raw_decode_cpu for x in groups.values()),
        "candidate_deflate_decode_cpu_seconds": sum(x.deflate_decode_cpu for x in groups.values()),
        "tensor_chunk_counts": tensor_chunk_counts,
    }
    return list(groups.values()), summary


def exact_knapsack(items: list[Candidate], budget_units: int) -> dict[str, Any]:
    """Exact 0/1 dynamic program: maximize saved bytes under integer CPU budget."""
    eligible = [item for item in items if item.benefit_bytes > 0 and item.cost_units > 0]
    budget = max(0, int(budget_units))
    best: list[int | None] = [None] * (budget + 1)
    masks = [0] * (budget + 1)
    best[0] = 0
    states_updated = 0
    for index, item in enumerate(eligible):
        cost = item.cost_units
        if cost > budget:
            continue
        for used in range(budget, cost - 1, -1):
            previous = best[used - cost]
            if previous is None:
                continue
            proposed = previous + item.benefit_bytes
            current = best[used]
            if current is None or proposed > current:
                best[used] = proposed
                masks[used] = masks[used - cost] | (1 << index)
                states_updated += 1
    best_used = max(
        (used for used, saving in enumerate(best) if saving is not None),
        key=lambda used: (int(best[used]), -used),
    )
    mask = masks[best_used]
    selected = [eligible[i].key for i in range(len(eligible)) if (mask >> i) & 1]
    return {
        "selected_keys": selected,
        "estimated_savings_bytes": int(best[best_used] or 0),
        "estimated_encode_cost_units": best_used,
        "states_updated": states_updated,
        "eligible_variables": len(eligible),
        "exact": True,
    }


def _qubo_energy(selected: set[int], slack_value: int, items: list[Candidate],
                 budget_units: int, penalty: float) -> float:
    saving = sum(items[i].benefit_bytes for i in selected) / MIB
    used = sum(items[i].cost_units for i in selected)
    residual = used + slack_value - budget_units
    return -saving + penalty * float(residual * residual)


def _qubo_definition(items: list[Candidate], budget_units: int) -> dict[str, Any]:
    eligible = [item for item in items if item.benefit_bytes > 0 and item.cost_units > 0]
    bits = max(1, int(math.ceil(math.log2(max(1, budget_units + 1)))))
    weights = [x.cost_units for x in eligible] + [1 << i for i in range(bits)]
    benefit_bound = sum(x.benefit_bytes for x in eligible) / MIB
    penalty = benefit_bound + 1.0
    linear = [
        (-item.benefit_bytes / MIB) + penalty * (weight * weight - 2 * budget_units * weight)
        for item, weight in zip(eligible, weights[:len(eligible)])
    ]
    linear.extend(
        penalty * (weight * weight - 2 * budget_units * weight)
        for weight in weights[len(eligible):]
    )
    coefficient_description = {
        "form": "QUBO=-sum(benefit_i/MiB*x_i)+lambda*(sum(cost_i*x_i)+sum(2^j*s_j)-budget)^2",
        "budget_units": budget_units,
        "weights": weights,
        "linear": [round(x, 12) for x in linear],
        "penalty_lambda": round(penalty, 12),
    }
    coefficient_hash = hashlib.sha256(
        json.dumps(coefficient_description, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "eligible": eligible, "slack_bit_count": bits, "weights": weights,
        "penalty_lambda": penalty, "linear": linear,
        "coefficient_sha256": coefficient_hash,
        "variable_count": len(weights),
    }


def simulated_annealing_qubo(items: list[Candidate], budget_units: int,
                             iterations: int, seed: int) -> dict[str, Any]:
    """Own CPU Simulated Annealing over a resource-constrained QUBO."""
    definition = _qubo_definition(items, budget_units)
    eligible: list[Candidate] = definition["eligible"]
    budget = max(0, int(budget_units))
    if not eligible or budget == 0 or iterations <= 0:
        return {
            "selected_keys": [], "estimated_savings_bytes": 0,
            "estimated_encode_cost_units": 0, "qubo_energy": 0.0,
            "iterations": 0, "accepted_moves": 0, "feasible": True,
            "slack_bit_count": definition["slack_bit_count"],
            "penalty_lambda": definition["penalty_lambda"],
            "variable_count": definition["variable_count"],
            "qubo_coefficient_sha256": definition["coefficient_sha256"],
            "exact": False,
        }

    rng = random.Random(seed)
    penalty = float(definition["penalty_lambda"])
    restarts = 4
    per_restart = max(1, iterations // restarts)
    best_selected: set[int] = set()
    best_saving = 0
    best_cost = 0
    accepted_total = 0

    for _restart in range(restarts):
        order = list(range(len(eligible)))
        rng.shuffle(order)
        selected: set[int] = set()
        used = 0
        for index in order:
            item = eligible[index]
            if used + item.cost_units <= budget and rng.random() < 0.45:
                selected.add(index)
                used += item.cost_units
        slack = budget - used
        energy = _qubo_energy(selected, slack, eligible, budget, penalty)

        for step in range(per_restart):
            fraction = step / max(1, per_restart - 1)
            temperature = 0.8 * ((0.001 / 0.8) ** fraction)
            proposed = set(selected)
            if rng.random() < 0.62 or not selected:
                index = rng.randrange(len(eligible))
                if index in proposed:
                    proposed.remove(index)
                else:
                    proposed.add(index)
            else:
                unselected = [i for i in range(len(eligible)) if i not in proposed]
                if not unselected:
                    proposed.remove(rng.choice(tuple(proposed)))
                else:
                    proposed.remove(rng.choice(tuple(proposed)))
                    proposed.add(rng.choice(unselected))

            proposed_used = sum(eligible[i].cost_units for i in proposed)
            proposed_slack = budget - proposed_used if proposed_used <= budget else 0
            proposed_energy = _qubo_energy(
                proposed, proposed_slack, eligible, budget, penalty
            )
            delta = proposed_energy - energy
            accept = delta <= 0 or rng.random() < math.exp(-min(700.0, delta / temperature))
            if accept:
                selected = proposed
                used = proposed_used
                slack = proposed_slack
                energy = proposed_energy
                accepted_total += 1

            if used <= budget:
                saving = sum(eligible[i].benefit_bytes for i in selected)
                if saving > best_saving or (saving == best_saving and used < best_cost):
                    best_selected = set(selected)
                    best_saving = saving
                    best_cost = used

    chosen_keys = [eligible[i].key for i in sorted(best_selected)]
    final_slack = budget - best_cost
    final_energy = _qubo_energy(best_selected, final_slack, eligible, budget, penalty)
    return {
        "selected_keys": chosen_keys,
        "estimated_savings_bytes": int(best_saving),
        "estimated_encode_cost_units": int(best_cost),
        "qubo_energy": final_energy,
        "iterations": per_restart * restarts,
        "accepted_moves": accepted_total,
        "slack_bit_count": definition["slack_bit_count"],
        "penalty_lambda": penalty,
        "variable_count": definition["variable_count"],
        "qubo_coefficient_sha256": definition["coefficient_sha256"],
        "feasible": best_cost <= budget,
        "exact": False,
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[rank]


def _rss_peak_bytes() -> int:
    # GitHub Actions uses Linux, where ru_maxrss is KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    worker_started_wall, worker_started_cpu = time.perf_counter(), _process_cpu()
    model = parse_safetensors(Path(args.model_path), args.model_label, args.expected_sha256)
    source_validation_start = time.perf_counter()
    hashes = source_tensor_hashes(model)
    source_validation_seconds = time.perf_counter() - source_validation_start
    logical_bytes = sum(t["raw_bytes"] for t in model["tensors"])
    quantum_seconds = args.quantum_ms / 1000.0

    optimizer_started_wall, optimizer_started_cpu = time.perf_counter(), _process_cpu()
    candidates: list[Candidate] = []
    candidate_summary: dict[str, Any] = {}
    optimizer_result: dict[str, Any] = {}
    if args.strategy in ("heuristic", "quantum_inspired"):
        candidates, candidate_summary = prepare_candidates(model, hashes, quantum_seconds)
        total_extra_cpu = sum(
            max(0.0, x.deflate_encode_cpu - x.raw_encode_cpu) for x in candidates
        )
        budget_seconds = total_extra_cpu * args.budget_factor
        budget_units = int(math.floor(budget_seconds / quantum_seconds))
        if args.strategy == "heuristic":
            optimizer_result = exact_knapsack(candidates, budget_units)
        else:
            seed_material = (args.model_label + ":" + model["sha256"]).encode()
            seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
            optimizer_result = simulated_annealing_qubo(
                candidates, budget_units, args.sa_iterations, seed
            )
        selected_set = set(optimizer_result["selected_keys"])
        codec_plan = {
            item.key: ("deflate" if item.key in selected_set else "raw")
            for item in candidates
        }
        optimizer_result.update({
            "budget_factor_of_measured_deflate_cpu": args.budget_factor,
            "budget_seconds_estimated": budget_seconds,
            "budget_units": budget_units,
            "quantum_ms": args.quantum_ms,
            "selected_unique_chunk_contents": len(selected_set),
            "candidate_groups": len(candidates),
        })
        optimizer_wall_seconds = time.perf_counter() - optimizer_started_wall
        optimizer_cpu_seconds = _process_cpu() - optimizer_started_cpu
    else:
        codec_plan = {}
        optimizer_wall_seconds = 0.0
        optimizer_cpu_seconds = 0.0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / (args.model_label + "." + args.strategy + ".rfs2")
    metadata = {
        "benchmark": "RFS2_QOPT",
        "source_model": args.model_label,
        "source_sha256": model["sha256"],
        "strategy": args.strategy,
    }

    write_stats = StageStats()
    writer_module.get_codec = _instrument_codec_factory(get_codec, write_stats, "encode")
    write_started = time.perf_counter()
    writer_workers = None
    planned_writer: PlannedRFS2Writer | None = None
    try:
        if args.strategy == "standard":
            writer = RFS2Writer(
                archive_path, max_chunk_bytes=CHUNK_BYTES, deflate_level=6,
                paged_index=True, model_metadata=metadata,
            )
        else:
            planned_writer = PlannedRFS2Writer(
                archive_path, max_chunk_bytes=CHUNK_BYTES, deflate_level=6,
                paged_index=True, model_metadata=metadata, codec_plan=codec_plan,
            )
            writer = planned_writer
        writer_workers = writer.parallel_workers
        with writer:
            for tensor in model["tensors"]:
                writer.add_tensor_stream(
                    tensor["name"], iter_tensor_chunks(model, tensor, SOURCE_BLOCK_BYTES),
                    dtype=tensor["dtype"], shape=tensor["shape"], codec="auto",
                )
            writer.finalize()
    finally:
        writer_module.get_codec = get_codec
    write_seconds = time.perf_counter() - write_started
    write_codec_stats = write_stats.snapshot()
    if planned_writer is not None:
        if set(planned_writer._qopt_seen) != set(codec_plan):
            raise RuntimeError("Not every selected chunk-plan entry was exercised by RFS2Writer")
        plan_chunk_occurrences = sum(planned_writer._qopt_seen.values())
    else:
        plan_chunk_occurrences = 0

    archive_bytes = archive_path.stat().st_size
    archive_sha256 = hash_file(archive_path)

    read_stats = StageStats()
    reader_module.get_codec = _instrument_codec_factory(get_codec, read_stats, "decode")
    tensor_results = []
    random_access: dict[str, Any] = {}
    read_started = time.perf_counter()
    reader_workers = None
    try:
        with RFS2Reader(archive_path) as reader:
            reader_workers = reader.parallel_workers
            if set(reader.tensors) != set(hashes):
                raise RuntimeError("RFS2 tensor inventory differs from source checkpoint")
            reader.verify_integrity()
            for tensor in model["tensors"]:
                name = tensor["name"]
                digest = hashlib.sha256()
                count = 0
                for block in reader.iter_tensor_chunks(name):
                    digest.update(block)
                    count += len(block)
                observed_hash = digest.hexdigest()
                exact = (
                    count == tensor["raw_bytes"]
                    and observed_hash == hashes[name]
                    and observed_hash == reader.tensors[name].get("raw_sha256")
                )
                if not exact:
                    raise RuntimeError("Tensor reconstruction mismatch: " + name)
                tensor_results.append({
                    "name": name, "dtype": tensor["dtype"], "shape": tensor["shape"],
                    "nbytes": tensor["raw_bytes"], "source_sha256": hashes[name],
                    "restored_sha256": observed_hash, "exact": True,
                })
        read_seconds = time.perf_counter() - read_started
        read_codec_stats = read_stats.snapshot()

        # Measure random access after full sequential read: explicitly warm-cache p50/p95.
        with RFS2Reader(archive_path) as random_reader:
            chunk_ids = sorted({
                chunk_id
                for tensor in random_reader.tensors.values()
                for chunk_id in tensor["chunks"]
            })
            sample_count = min(128, len(chunk_ids))
            rng = random.Random(int(hashlib.sha256(
                (args.model_label + ":random-access").encode()
            ).hexdigest()[:16], 16))
            sample_ids = rng.sample(chunk_ids, sample_count) if sample_count else []
            latencies_ms = []
            for chunk_id in sample_ids:
                start = time.perf_counter()
                random_reader.read_chunk(chunk_id)
                latencies_ms.append((time.perf_counter() - start) * 1000.0)
            random_access = {
                "sampled_unique_chunks": sample_count,
                "cache_state": "warm_after_full_sequential_read",
                "p50_ms": percentile(latencies_ms, 0.50),
                "p95_ms": percentile(latencies_ms, 0.95),
                "min_ms": min(latencies_ms) if latencies_ms else 0.0,
                "max_ms": max(latencies_ms) if latencies_ms else 0.0,
            }
    finally:
        reader_module.get_codec = get_codec

    if len(tensor_results) != len(model["tensors"]):
        raise RuntimeError("Not every source tensor was verified")
    archive_sha_after_read = hash_file(archive_path)
    if archive_sha_after_read != archive_sha256:
        raise RuntimeError("RFS2 archive changed while being read")

    encode_cpu = float(write_codec_stats["encode_cpu_seconds"])
    decode_cpu = float(read_codec_stats["decode_cpu_seconds"])
    result = {
        "schema": "RFS2-QOPT-WORKER-1",
        "model": args.model_label,
        "source_file_sha256": model["sha256"],
        "source_file_bytes": model["file_bytes"],
        "logical_tensor_bytes": logical_bytes,
        "tensor_count": len(model["tensors"]),
        "strategy": args.strategy,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha256,
        "write_seconds": write_seconds,
        "read_seconds": read_seconds,
        "write_mib_s": logical_bytes / MIB / write_seconds if write_seconds else 0.0,
        "read_mib_s": logical_bytes / MIB / read_seconds if read_seconds else 0.0,
        "encode_cpu_seconds": encode_cpu,
        "decode_cpu_seconds": decode_cpu,
        "encode_mib_s_cpu_normalized": logical_bytes / MIB / encode_cpu if encode_cpu else 0.0,
        "decode_mib_s_cpu_normalized": logical_bytes / MIB / decode_cpu if decode_cpu else 0.0,
        "write_codec_stats": write_codec_stats,
        "read_codec_stats": read_codec_stats,
        "random_access": random_access,
        "optimizer_seconds_including_candidate_preparation": optimizer_wall_seconds,
        "optimizer_cpu_seconds_including_candidate_preparation": optimizer_cpu_seconds,
        "candidate_preparation": candidate_summary,
        "optimizer": optimizer_result,
        "source_validation_seconds_excluded_from_write_read": source_validation_seconds,
        "peak_rss_bytes": _rss_peak_bytes(),
        "process_cpu_seconds_total": _process_cpu() - worker_started_cpu,
        "process_wall_seconds_total": time.perf_counter() - worker_started_wall,
        "writer_parallel_workers": writer_workers,
        "reader_parallel_workers": reader_workers,
        "planned_chunk_occurrences": plan_chunk_occurrences,
        "tensor_hashes": tensor_results,
        "all_tensors_exact": all(x["exact"] for x in tensor_results),
        "archive_integrity_verified": True,
        "round_trip_verified": True,
        "archive_format": "RFS2 v2.1 paged index",
    }
    archive_path.unlink(missing_ok=True)
    worker_json = Path(args.worker_json)
    worker_json.parent.mkdir(parents=True, exist_ok=True)
    worker_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"QOPT {args.model_label} {args.strategy}: "
        f"{archive_bytes / MIB:.2f} MiB, write {write_seconds:.2f}s, "
        f"read {read_seconds:.2f}s, optimizer {optimizer_wall_seconds:.2f}s, "
        f"exact={result['all_tensors_exact']}",
        flush=True,
    )
    return result


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[rank]


def _rss_peak_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# RFS2_QOPT — real-checkpoint research comparison",
        "",
        f"- Timestamp UTC: {report['timestamp_utc']}",
        f"- CPU: {report['environment']['cpu']}",
        f"- Python: {report['environment']['python']}; OS: {report['environment']['platform']}",
        f"- Chunk size: {CHUNK_BYTES // 1024} KiB; RFS2 archive: v2.1 paged index; parallel workers: automatic RFS2 cap.",
        f"- Optimizer budget: {report['methodology']['budget_factor']:.0%} of measured aggregate DEFLATE-vs-RAW encoder CPU; time quantization: {report['methodology']['quantum_ms']} ms.",
        "",
        "## Results",
        "",
        "| Checkpoint | Strategy | Archive MiB | Write s | Read s | Encode MiB/s* | Decode MiB/s* | Peak RAM MiB | CPU s | Random p50/p95 ms | Optimizer s | Exact tensors |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in report["models"]:
        for strategy in STRATEGIES:
            row = model["strategies"][strategy]
            ra = row["random_access"]
            lines.append(
                f"| {model['label']} | {strategy} | {row['archive_bytes'] / MIB:.2f} | "
                f"{row['write_seconds']:.2f} | {row['read_seconds']:.2f} | "
                f"{row['encode_mib_s_cpu_normalized']:.1f} | "
                f"{row['decode_mib_s_cpu_normalized']:.1f} | "
                f"{row['peak_rss_bytes'] / MIB:.1f} | {row['process_cpu_seconds_total']:.2f} | "
                f"{ra['p50_ms']:.3f}/{ra['p95_ms']:.3f} | "
                f"{row['optimizer_seconds_including_candidate_preparation']:.2f} | "
                f"{'PASS' if row['all_tensors_exact'] else 'FAIL'} "
                f"({row['tensor_count']}/{model['tensor_count']}) |"
            )
        lines.append("")
    lines += [
        "*Encode/decode throughput is normalized by logical tensor bytes and the sum of codec worker CPU time, not end-to-end archive wall time.",
        "",
        "## Aggregate across four checkpoints",
        "",
        "| Strategy | Total archive MiB | Weighted write MiB/s | Weighted read MiB/s | Optimizer wall s | Max peak RAM MiB | Total CPU s | Exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in STRATEGIES:
        row = report["aggregate"][strategy]
        lines.append(
            f"| {strategy} | {row['archive_bytes'] / MIB:.2f} | "
            f"{row['write_mib_s_weighted']:.1f} | {row['read_mib_s_weighted']:.1f} | "
            f"{row['optimizer_seconds_sum']:.2f} | "
            f"{row['peak_rss_bytes_max'] / MIB:.1f} | "
            f"{row['process_cpu_seconds_sum']:.2f} | "
            f"{'PASS' if row['all_tensors_exact'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Exactness and digests",
        "",
        "| Checkpoint | Source SHA-256 | Strategy | Archive SHA-256 | Tensor hashes |",
        "|---|---|---|---|---:|",
    ]
    for model in report["models"]:
        for strategy in STRATEGIES:
            row = model["strategies"][strategy]
            lines.append(
                f"| {model['label']} | {model['source_sha256']} | {strategy} | "
                f"{row['archive_sha256']} | "
                f"{sum(1 for x in row['tensor_hashes'] if x['exact'])}/{row['tensor_count']} |"
            )
    lines += [
        "",
        "## Method and interpretation",
        "",
        "- A — Standard uses the existing production RFS2 AUTO path unchanged.",
        "- B — Heuristic evaluates actual RAW and DEFLATE encodings/decodings for each 1 MiB chunk, then solves a global 0/1 CPU-budget knapsack exactly with dynamic programming.",
        "- C — Quantum-Inspired uses the same measured candidates and an in-repository Simulated Annealing implementation over a resource-constrained QUBO. It is compared against B's exact solution; it is not assumed to be globally optimal.",
        "- Chunk decisions are shared for identical raw SHA-256 contents, preserving deterministic deduplication semantics. The production Writer still performs ordering, deduplication, journaling, paged index, manifest and footer generation.",
        "- The QUBO coupling is the aggregate codec-encode CPU budget across unique chunk contents and their occurrences. Without this shared constraint, independent per-chunk choices would be an exact local argmin and annealing would add no value.",
        "- Optimizer time for B/C includes the full candidate-preparation scan, testing both encoders and decoders, plus the DP/SA solve. A's AUTO decision is inline in write time and its separate optimizer time is zero.",
        "- Peak RAM is process high-water RSS for the isolated strategy worker. CPU time is total process user+system CPU.",
        "- Random-access latency is sampled on up to 128 unique chunks after sequential full read, so it is explicitly a warm-cache measurement.",
        "- Read time includes full archive-body SHA-256 verification and every tensor reconstruction/hash. Every tensor must match the source byte-for-byte.",
        "- No new codec, database, external optimizer, quantum hardware, or production-format change is introduced.",
        "",
        "## Per-checkpoint optimization diagnostics",
        "",
    ]
    for model in report["models"]:
        lines += [f"### {model['label']}", ""]
        for strategy in ("heuristic", "quantum_inspired"):
            row = model["strategies"][strategy]
            opt = row["optimizer"]
            lines.append(
                f"- {strategy}: {opt.get('selected_unique_chunk_contents', 0)} "
                f"unique chunk contents selected for DEFLATE; estimated saved "
                f"{opt.get('estimated_savings_bytes', 0) / MIB:.2f} MiB; "
                f"budget {opt.get('budget_units', 0)} time units; "
                f"optimizer {row['optimizer_seconds_including_candidate_preparation']:.2f}s."
            )
        lines.append("")
    return "\n".join(lines)


def run_orchestrator(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_dir = output_dir / "workers"
    worker_dir.mkdir(exist_ok=True)
    models_out = []
    log_path = output_dir / "rfs2_qopt_workers.log"
    log_path.write_text("", encoding="utf-8")

    for label, source_path, expected_sha in args.model:
        strategies = {}
        for strategy in STRATEGIES:
            worker_json = worker_dir / f"{label}.{strategy}.json"
            command = [
                sys.executable, str(Path(__file__).resolve()), "--worker",
                "--strategy", strategy, "--model-label", label,
                "--model-path", str(Path(source_path).resolve()),
                "--expected-sha256", expected_sha,
                "--output-dir", str(output_dir / "archives"),
                "--worker-json", str(worker_json),
                "--budget-factor", str(args.budget_factor),
                "--quantum-ms", str(args.quantum_ms),
                "--sa-iterations", str(args.sa_iterations),
            ]
            with log_path.open("a", encoding="utf-8") as log:
                log.write("COMMAND " + " ".join(command) + "\n")
                log.flush()
                completed = subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    check=False,
                )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"QOPT worker failed: {label}/{strategy}; see {log_path}"
                )
            strategies[strategy] = json.loads(worker_json.read_text(encoding="utf-8"))
        first = strategies["standard"]
        models_out.append({
            "label": label,
            "source_sha256": first["source_file_sha256"],
            "source_file_bytes": first["source_file_bytes"],
            "logical_tensor_bytes": first["logical_tensor_bytes"],
            "tensor_count": first["tensor_count"],
            "strategies": strategies,
        })

    total_raw = sum(x["logical_tensor_bytes"] for x in models_out)
    aggregates = {}
    for strategy in STRATEGIES:
        rows = [x["strategies"][strategy] for x in models_out]
        write_time = sum(x["write_seconds"] for x in rows)
        read_time = sum(x["read_seconds"] for x in rows)
        aggregates[strategy] = {
            "archive_bytes": sum(x["archive_bytes"] for x in rows),
            "write_seconds_sum": write_time,
            "read_seconds_sum": read_time,
            "write_mib_s_weighted": total_raw / MIB / write_time if write_time else 0.0,
            "read_mib_s_weighted": total_raw / MIB / read_time if read_time else 0.0,
            "optimizer_seconds_sum": sum(x["optimizer_seconds_including_candidate_preparation"] for x in rows),
            "peak_rss_bytes_max": max(x["peak_rss_bytes"] for x in rows),
            "process_cpu_seconds_sum": sum(x["process_cpu_seconds_total"] for x in rows),
            "all_tensors_exact": all(x["all_tensors_exact"] for x in rows),
        }
    cpu_name = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    report = {
        "schema": "RFS2-QOPT-REAL-CHECKPOINTS-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu_name, "logical_cpu_count": os.cpu_count(),
        },
        "methodology": {
            "chunk_bytes": CHUNK_BYTES,
            "budget_factor": args.budget_factor,
            "quantum_ms": args.quantum_ms,
            "sa_iterations": args.sa_iterations,
            "budget_description": "shared aggregate DEFLATE-vs-RAW encode CPU budget",
        },
        "models": models_out,
        "aggregate": aggregates,
        "all_tensors_exact": all(x["all_tensors_exact"] for m in models_out
                                 for x in m["strategies"].values()),
    }
    json_path = output_dir / "rfs2_qopt_results.json"
    md_path = output_dir / "rfs2_qopt_results.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(_markdown_report(report) + "\n", encoding="utf-8")
    print(_markdown_report(report))
    return 0 if report["all_tensors_exact"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=3, action="append",
                        metavar=("LABEL", "SAFETENSORS_PATH", "SHA256"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-factor", type=float, default=DEFAULT_BUDGET_FACTOR)
    parser.add_argument("--quantum-ms", type=float, default=DEFAULT_QUANTUM_MS)
    parser.add_argument("--sa-iterations", type=int, default=40000)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--model-label")
    parser.add_argument("--model-path")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--worker-json", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.worker:
        required = (args.strategy, args.model_label, args.model_path,
                    args.expected_sha256, args.worker_json)
        if any(value is None for value in required):
            raise SystemExit("Worker mode requires strategy, model, expected SHA and worker JSON")
        if not (0.0 < args.budget_factor <= 1.0):
            raise SystemExit("--budget-factor must be in (0, 1]")
        if args.quantum_ms <= 0 or args.sa_iterations < 1:
            raise SystemExit("quantum-ms and sa-iterations must be positive")
        run_worker(args)
        return 0
    if not args.model or len(args.model) != 4:
        raise SystemExit("Exactly four --model LABEL PATH SHA256 entries are required")
    labels = [x[0] for x in args.model]
    if len(set(labels)) != 4:
        raise SystemExit("Checkpoint labels must be unique")
    if not (0.0 < args.budget_factor <= 1.0):
        raise SystemExit("--budget-factor must be in (0, 1]")
    if args.quantum_ms <= 0 or args.sa_iterations < 1:
        raise SystemExit("quantum-ms and sa-iterations must be positive")
    return run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
