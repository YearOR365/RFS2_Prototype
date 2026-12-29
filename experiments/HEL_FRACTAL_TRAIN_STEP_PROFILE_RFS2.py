from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    DEFAULT_CONFIG,
    _autocast,
    build_target_windows,
    load_config,
    make_batch,
)
from hel.fractal_instruct_storage import (
    DEFAULT_DATA_STORE,
    DEFAULT_MODEL_STORE,
    MODEL_FAMILY_ID,
    load_instruction_dataset,
    load_model_from_rfs2,
    restore_optimizer_state,
)
from rfs2.hel_native_store import RFS2HelStore


def make_profile_optimizer(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    implementation: str,
) -> torch.optim.AdamW:
    kwargs: dict[str, Any] = {
        "lr": float(learning_rate),
        "weight_decay": float(weight_decay),
    }
    if implementation == "foreach":
        kwargs["foreach"] = device.type == "cuda"
    elif implementation == "loop":
        kwargs["foreach"] = False
        kwargs["fused"] = False
    elif implementation == "fused":
        if device.type != "cuda":
            raise ValueError("--optimizer-implementation fused requires --device cuda")
        kwargs["fused"] = True
    else:
        raise ValueError(f"Unknown optimizer implementation: {implementation}")
    try:
        return torch.optim.AdamW(model.parameters(), **kwargs)
    except (TypeError, RuntimeError) as exc:
        raise RuntimeError(
            f"PyTorch could not construct AdamW implementation {implementation!r}: {exc}"
        ) from exc


class StepProfiler:
    """Read-only RFS2 loader plus in-memory full train-step timing.

    The model and optimizer are intentionally mutated only in RAM. This module
    never calls an RFS2 commit/write API and never changes the saved cursor.
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.cuda.amp.GradScaler,
        dataset: Any,
        record_ids: list[Any],
        sequence_bytes: int,
        device: torch.device,
        amp: bool,
        max_grad_norm: float,
        sampler_seed: int,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.dataset = dataset
        self.record_ids = record_ids
        self.sequence_bytes = int(sequence_bytes)
        self.device = device
        self.amp = bool(amp)
        self.max_grad_norm = float(max_grad_norm)
        self.sampler = torch.Generator(device="cpu").manual_seed(int(sampler_seed))
        self.active_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not self.active_parameters:
            raise RuntimeError("The restored model has no trainable parameters")

        self.host_ms: dict[str, float] = defaultdict(float)
        self.gpu_events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self.total_examples = 0

    def _phase(self, name: str, operation: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        if self.device.type == "cuda":
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
            result = operation()
            event_end.record()
            self.gpu_events[name].append((event_start, event_end))
        else:
            result = operation()
        self.host_ms[name] += (time.perf_counter() - started) * 1000.0
        return result

    def step(self) -> None:
        # Split the existing make_batch operation into CPU materialization,
        # pinning and H2D transfer so the three costs are independently visible.
        started = time.perf_counter()
        inputs_cpu, targets_cpu = make_batch(
            self.dataset,
            self.record_ids,
            self.sequence_bytes,
            self.sampler,
            torch.device("cpu"),
        )
        self.host_ms["batch_assembly_cpu"] += (
            time.perf_counter() - started
        ) * 1000.0

        if self.device.type == "cuda":
            started = time.perf_counter()
            inputs_pinned = inputs_cpu.pin_memory()
            targets_pinned = targets_cpu.pin_memory()
            self.host_ms["pin_memory_cpu"] += (
                time.perf_counter() - started
            ) * 1000.0

            def transfer() -> tuple[torch.Tensor, torch.Tensor]:
                return (
                    inputs_pinned.to(device=self.device, non_blocking=True),
                    targets_pinned.to(device=self.device, non_blocking=True),
                )

            inputs, targets = self._phase("h2d_transfer", transfer)
        else:
            inputs, targets = inputs_cpu, targets_cpu

        started = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        self.host_ms["zero_grad_and_step_setup"] += (
            time.perf_counter() - started
        ) * 1000.0

        def forward() -> torch.Tensor:
            with _autocast(self.device, self.amp):
                return self.model(inputs)

        logits = self._phase("forward", forward)

        def calculate_loss() -> torch.Tensor:
            return F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )

        loss = self._phase("loss", calculate_loss)
        self._phase("backward", lambda: self.scaler.scale(loss).backward())

        def prepare_gradients() -> None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.active_parameters,
                self.max_grad_norm,
            )

        self._phase("unscale_and_gradient_clip", prepare_gradients)

        def optimizer_update() -> None:
            self.scaler.step(self.optimizer)
            self.scaler.update()

        self._phase("adamw_update", optimizer_update)
        self.total_examples += len(self.record_ids)

        # The tensors are no longer needed after this in-memory step.
        del inputs, targets, inputs_cpu, targets_cpu, logits, loss

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset_measurements(self) -> None:
        """Exclude warm-up activity from the reported measurements."""
        self.host_ms.clear()
        self.gpu_events.clear()
        self.total_examples = 0

    def report(self, *, measured_steps: int, elapsed_seconds: float) -> dict[str, Any]:
        steps = max(1, int(measured_steps))
        gpu_ms: dict[str, float] = {}
        for name, pairs in self.gpu_events.items():
            gpu_ms[name] = sum(
                float(start.elapsed_time(end)) for start, end in pairs
            ) / steps

        gpu_total = sum(gpu_ms.values())
        gpu_parts = {
            name: {
                "mean_ms_per_step": round(value, 4),
                "share_of_measured_gpu_stream_time_pct": round(
                    100.0 * value / gpu_total, 2
                ) if gpu_total > 0 else 0.0,
            }
            for name, value in sorted(gpu_ms.items())
        }
        host_parts = {
            name: round(value / steps, 4)
            for name, value in sorted(self.host_ms.items())
        }
        actual_bytes = self.total_examples * self.sequence_bytes
        return {
            "measured_steps": steps,
            "mean_wall_ms_per_step": round(
                elapsed_seconds * 1000.0 / steps, 4
            ),
            "observed_input_bytes_per_second": round(
                actual_bytes / max(elapsed_seconds, 1e-9), 2
            ),
            "host_stage_ms_per_step": host_parts,
            "gpu_stream_stage_ms_per_step": gpu_parts,
            "sum_gpu_stream_ms_per_step": round(gpu_total, 4),
            "note": (
                "GPU stream stage durations are CUDA-event measurements. "
                "Host batch/pinning/enqueue times may overlap queued GPU work; "
                "do not add host and GPU columns as if they were disjoint."
            ),
        }


def run_operator_trace(
    profiler: StepProfiler,
    *,
    steps: int,
    trace_path: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as trace:
        for _ in range(max(1, steps)):
            profiler.step()
    profiler.synchronize()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace.export_chrome_trace(str(trace_path))

    events = trace.key_averages()
    if device.type == "cuda":
        sort_key = "self_cuda_time_total"
    else:
        sort_key = "self_cpu_time_total"
    ordered = sorted(
        events,
        key=lambda item: float(getattr(item, sort_key, 0.0)),
        reverse=True,
    )[:30]
    top_ops: list[dict[str, Any]] = []
    for item in ordered:
        top_ops.append(
            {
                "operator": str(item.key),
                "calls": int(item.count),
                "self_cpu_ms": round(float(item.self_cpu_time_total) / 1000.0, 4),
                "self_cuda_ms": round(
                    float(getattr(item, "self_cuda_time_total", 0.0)) / 1000.0,
                    4,
                ),
                "cpu_memory_bytes": int(getattr(item, "self_cpu_memory_usage", 0)),
                "cuda_memory_bytes": int(getattr(item, "self_cuda_memory_usage", 0)),
            }
        )
    return top_ops


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only RFS2 HEL train-step profiler. It restores an immutable "
            "revision, runs real optimizer steps in RAM, and never commits state."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-store-dir", type=Path, default=DEFAULT_MODEL_STORE)
    parser.add_argument("--data-store-dir", type=Path, default=DEFAULT_DATA_STORE)
    parser.add_argument(
        "--revision",
        default="latest",
        help="Immutable RFS2 model revision, or latest (default); best is not required.",
    )
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0, help="0 uses the saved batch size.")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--optimizer-implementation", choices=("foreach", "loop", "fused"), default="foreach")
    parser.add_argument("--amp", action="store_true", help="Force AMP on for this read-only experiment.")
    parser.add_argument("--no-amp", action="store_true", help="Force FP32 for this read-only experiment.")
    parser.add_argument("--trace", type=Path, help="Optional Chrome trace JSON path; records extra in-memory steps.")
    parser.add_argument("--trace-steps", type=int, default=2)
    args = parser.parse_args()

    if args.steps < 1 or args.warmup_steps < 0:
        raise ValueError("--steps must be positive and --warmup-steps cannot be negative")
    if args.batch_size < 0 or args.cpu_threads < 0:
        raise ValueError("--batch-size and --cpu-threads cannot be negative")
    if args.amp and args.no_amp:
        raise ValueError("--amp and --no-amp are mutually exclusive")

    config = load_config(args.config)
    training_defaults = dict(config["training"])
    threads = args.cpu_threads or int(training_defaults.get("cpu_threads", 0) or (os.cpu_count() or 1))
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    load_started = time.perf_counter()
    model_store = RFS2HelStore(args.model_store_dir, MODEL_FAMILY_ID)
    revision = (
        model_store.latest_revision()
        if args.revision == "latest"
        else str(args.revision)
    )
    graph = model_store.load_family_graph(revision)
    checkpoint_metadata = graph.metadata

    dataset_revision = args.dataset_revision or checkpoint_metadata.get("dataset_revision")
    if not isinstance(dataset_revision, str) or not dataset_revision:
        raise ValueError("The selected model revision does not name its immutable RFS2 dataset revision")
    if (
        args.dataset_revision is not None
        and args.dataset_revision != checkpoint_metadata.get("dataset_revision")
    ):
        raise ValueError("The requested dataset revision differs from the model's saved dataset lineage")

    dataset = load_instruction_dataset(args.data_store_dir, dataset_revision)
    expected_dataset_sha = checkpoint_metadata.get("dataset_sha256")
    actual_dataset_sha = dataset.metadata.get("source_sha256")
    if expected_dataset_sha and expected_dataset_sha != actual_dataset_sha:
        raise ValueError("RFS2 dataset SHA-256 does not match the selected model revision")

    model, loaded_metadata = load_model_from_rfs2(args.model_store_dir, revision, device)
    saved_training = dict(loaded_metadata.get("training_config", {}))
    sequence_bytes = int(
        saved_training.get(
            "sequence_bytes",
            training_defaults.get("sequence_bytes", 384),
        )
    )
    batch_size = int(
        args.batch_size
        or saved_training.get("batch_size")
        or training_defaults.get("batch_size", 16)
        or 16
    )
    train_windows = build_target_windows(
        dataset,
        dataset.train_ids,
        sequence_bytes,
    )
    if batch_size > len(train_windows):
        batch_size = len(train_windows)
    if batch_size < 1:
        raise ValueError("The selected RFS2 dataset has no train windows")

    amp = device.type == "cuda" and bool(saved_training.get("amp", training_defaults.get("amp", False)))
    if args.amp:
        amp = device.type == "cuda"
    if args.no_amp:
        amp = False

    learning_rate = float(
        saved_training.get(
            "learning_rate",
            training_defaults.get("learning_rate", 0.0003),
        )
    )
    weight_decay = float(training_defaults.get("weight_decay", 0.01))
    optimizer = make_profile_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
        implementation=args.optimizer_implementation,
    )
    restored_optimizer_parameters = restore_optimizer_state(
        args.model_store_dir,
        revision,
        model,
        optimizer,
        int(loaded_metadata.get("global_step", 0)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    model.train()

    # Fixed real target windows from the selected RFS2 train split are repeated
    # only as a timing workload. No dataset cursor or saved RNG is consumed.
    record_ids = list(train_windows[:batch_size])
    profile = StepProfiler(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        dataset=dataset,
        record_ids=record_ids,
        sequence_bytes=sequence_bytes,
        device=device,
        amp=amp,
        max_grad_norm=float(training_defaults.get("max_grad_norm", 1.0)),
        sampler_seed=int(training_defaults.get("seed", 20261228)) + 991,
    )
    load_seconds = time.perf_counter() - load_started

    for _ in range(args.warmup_steps):
        profile.step()
    profile.synchronize()
    profile.reset_measurements()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        baseline_allocated = baseline_reserved = 0
        gpu_name = None

    started = time.perf_counter()
    for _ in range(args.steps):
        profile.step()
    profile.synchronize()
    elapsed_seconds = time.perf_counter() - started

    timing_report = profile.report(
        measured_steps=args.steps,
        elapsed_seconds=elapsed_seconds,
    )
    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        memory_report = {
            "baseline_allocated_mib": round(baseline_allocated / 1024**2, 2),
            "baseline_reserved_mib": round(baseline_reserved / 1024**2, 2),
            "peak_allocated_mib": round(peak_allocated / 1024**2, 2),
            "peak_reserved_mib": round(peak_reserved / 1024**2, 2),
            "extra_peak_allocated_mib": round(
                max(0, peak_allocated - baseline_allocated) / 1024**2, 2
            ),
            "extra_peak_reserved_mib": round(
                max(0, peak_reserved - baseline_reserved) / 1024**2, 2
            ),
        }
    else:
        memory_report = {"device_memory": "not_applicable"}

    report: dict[str, Any] = {
        "benchmark": "HEL_RFS2_READ_ONLY_FULL_TRAIN_STEP_PROFILE_v1",
        "model_revision": revision,
        "global_step_in_checkpoint": int(loaded_metadata.get("global_step", 0)),
        "dataset_revision": dataset_revision,
        "dataset_sha256_matches_model_lineage": (
            expected_dataset_sha == actual_dataset_sha
        ),
        "device": str(device),
        "gpu": gpu_name,
        "cpu_threads": torch.get_num_threads(),
        "attention_mode": model.attention_mode,
        "fractal_local_window": model.fractal_local_window,
        "fractal_query_tile": model.fractal_query_tile,
        "sequence_bytes": sequence_bytes,
        "batch_size": batch_size,
        "amp": amp,
        "optimizer_implementation": args.optimizer_implementation,
        "optimizer_parameters_with_restored_state": restored_optimizer_parameters,
        "warmup_steps": args.warmup_steps,
        "timing": timing_report,
        "memory": memory_report,
        "load_model_dataset_optimizer_seconds": round(load_seconds, 4),
        "rfs2_persistence": {
            "read_only": True,
            "revision_written": False,
            "dataset_modified": False,
            "optimizer_state_persisted": False,
            "training_cursor_consumed": False,
            "quality_gate_modified": False,
        },
        "workload_note": (
            "Uses actual train-window tensors from the immutable RFS2 dataset and "
            "the selected RFS2 model/optimizer state. The same representative batch "
            "is repeated to stabilize timing. Weights and AdamW moments change only "
            "inside this short-lived process; no training progress is saved."
        ),
        "checkpoint_and_validation_time": (
            "Not included in this per-step microbenchmark. Measure their real wall "
            "time from a full training log or a separate disposable-RFS2 commit test; "
            "this profiler never writes an archive."
        ),
    }

    if args.trace is not None:
        top_ops = run_operator_trace(
            profile,
            steps=args.trace_steps,
            trace_path=args.trace,
            device=device,
        )
        report["operator_trace"] = {
            "path": str(args.trace),
            "extra_steps_in_ram": max(1, args.trace_steps),
            "top_operators": top_ops,
        }

    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
