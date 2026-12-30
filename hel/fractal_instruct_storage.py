from __future__ import annotations

import hashlib
import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rfs2.hel_native_store import RFS2HelStore
from rfs2.reader import RFS2Reader
from hel.fractal_instruct import HELFractalInstructModel, model_config

DATA_FAMILY_ID = "hel.fractal-instruct.dataset"
MODEL_FAMILY_ID = "hel.fractal-instruct.model"
DATA_FORMAT = "HEL-FRACTAL-INSTRUCT-RFS2-DATA-v1"
DEFAULT_DATA_STORE = Path("experiments/hel_fractal_instruct_rfs2/data_store")
DEFAULT_MODEL_STORE = Path("experiments/hel_fractal_instruct_rfs2/model_store")


@dataclass
class InstructionDataset:
    tokens: torch.Tensor
    offsets: torch.Tensor
    answer_ranges: torch.Tensor
    split_ids: torch.Tensor
    metadata: dict[str, Any]
    revision: str
    source_indices: torch.Tensor | None = None
    source_lines: torch.Tensor | None = None

    @property
    def train_ids(self) -> list[int]:
        return torch.nonzero(self.split_ids == 0, as_tuple=False).reshape(-1).tolist()

    @property
    def validation_ids(self) -> list[int]:
        return torch.nonzero(self.split_ids == 1, as_tuple=False).reshape(-1).tolist()

    @property
    def record_count(self) -> int:
        return int(self.offsets.numel() - 1)


def load_instruction_dataset(
    store_root: str | Path,
    revision: str,
) -> InstructionDataset:
    store = RFS2HelStore(store_root, DATA_FAMILY_ID)
    graph = store.load_family_graph(revision)
    metadata = graph.metadata.get("dataset")
    if not isinstance(metadata, dict) or metadata.get("format") != DATA_FORMAT:
        raise ValueError(f"{revision!r} is not a supported HEL instruction dataset revision")

    # A single immutable RFS2 archive is opened once; all payloads are read
    # through the existing Reader so chunk SHA/CRC and tensor SHA are checked.
    archive_path = store.archive_path(revision)
    with RFS2Reader(archive_path) as reader:
        raw_tokens = reader.read_tensor("dataset.tokens_u16")
        raw_offsets = reader.read_tensor("dataset.record_offsets")
        raw_ranges = reader.read_tensor("dataset.answer_ranges")
        raw_splits = reader.read_tensor("dataset.split")
        raw_source_indices = (
            reader.read_tensor("dataset.record_source_index")
            if "dataset.record_source_index" in reader.tensors else None
        )
        raw_source_lines = (
            reader.read_tensor("dataset.record_source_line")
            if "dataset.record_source_line" in reader.tensors else None
        )

    # Keep the corpus compact in RAM; batches cast only selected windows to int64.
    # RFS2 stores the byte-token IDs compactly as U16. All HEL IDs are
    # currently in [0, 258], so a signed 16-bit in-memory view is lossless and
    # has the same 2-byte footprint. PyTorch eager CPU kernels support int16
    # indexing much more consistently than uint16 (which remains limited).
    tokens = torch.frombuffer(bytearray(raw_tokens), dtype=torch.int16)
    offsets = torch.frombuffer(bytearray(raw_offsets), dtype=torch.uint64).long()
    answer_ranges = torch.frombuffer(bytearray(raw_ranges), dtype=torch.uint64).long().reshape(-1, 2)
    split_ids = torch.frombuffer(bytearray(raw_splits), dtype=torch.uint8)
    source_indices = (
        torch.frombuffer(bytearray(raw_source_indices), dtype=torch.uint16).to(torch.int32)
        if raw_source_indices is not None else None
    )
    source_lines = (
        torch.frombuffer(bytearray(raw_source_lines), dtype=torch.uint64).long()
        if raw_source_lines is not None else None
    )
    if offsets.numel() != int(metadata.get("records", -1)) + 1:
        raise ValueError("RFS2 dataset record-offset count disagrees with metadata")
    if answer_ranges.shape[0] != offsets.numel() - 1 or split_ids.numel() != offsets.numel() - 1:
        raise ValueError("RFS2 dataset record descriptors have inconsistent lengths")
    if int(offsets[0]) != 0 or int(offsets[-1]) != tokens.numel():
        raise ValueError("RFS2 dataset offsets do not cover the token tensor")
    if torch.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("RFS2 dataset contains an empty or reversed record")
    if torch.any(answer_ranges[:, 1] <= answer_ranges[:, 0]):
        raise ValueError("RFS2 dataset contains an empty assistant target")
    if not torch.all((split_ids == 0) | (split_ids == 1)):
        raise ValueError("RFS2 dataset contains an unknown split ID")
    if source_indices is not None and source_indices.numel() != offsets.numel() - 1:
        raise ValueError("RFS2 source-index count disagrees with dataset records")
    if source_lines is not None and source_lines.numel() != offsets.numel() - 1:
        raise ValueError("RFS2 source-line count disagrees with dataset records")
    if source_indices is not None:
        source_count = int(metadata.get("source_count", 0))
        if source_count > 0 and torch.any(source_indices >= source_count):
            raise ValueError("RFS2 dataset contains an out-of-range source index")

    return InstructionDataset(
        tokens, offsets, answer_ranges, split_ids, metadata, revision,
        source_indices=source_indices, source_lines=source_lines,
    )


def _tensor_bytes(tensor: torch.Tensor) -> tuple[memoryview, tuple[int, ...], str]:
    value = tensor.detach().to(device="cpu").contiguous()
    shape = tuple(int(dimension) for dimension in value.shape)
    if value.dtype == torch.float32:
        dtype = "F32"
    elif value.dtype == torch.float16:
        dtype = "F16"
    elif value.dtype == torch.uint8:
        dtype = "U8"
    elif value.dtype == torch.int64:
        dtype = "I64"
    elif value.dtype == torch.uint64:
        dtype = "U64"
    else:
        raise TypeError(f"Unsupported persistent HEL tensor dtype: {value.dtype}")
    array_view = value.numpy().reshape(-1)
    return memoryview(array_view).cast("B"), shape, dtype


def _blocks(view: memoryview, chunk_bytes: int = 4 * 1024 * 1024):
    for start in range(0, len(view), chunk_bytes):
        yield view[start : start + chunk_bytes]



def _read_visible_rfs2_tensors(
    store: RFS2HelStore,
    revision: str,
    logical_names: list[str],
) -> dict[str, bytes]:
    """Read sparse FamilyGraph tensor heads, opening each owning archive once."""
    descriptors = {
        str(item["name"]): item
        for item in store.list_tensors(revision)
    }
    missing = [name for name in logical_names if name not in descriptors]
    if missing:
        raise KeyError(
            f"RFS2 revision {revision!r} is missing logical tensors: {missing[:8]}"
        )

    result: dict[str, bytes] = {}
    readers: dict[str, RFS2Reader] = {}
    with ExitStack() as stack:
        for logical_name in logical_names:
            descriptor = descriptors[logical_name]
            owner = str(descriptor["owner_revision"])
            expected_uri = store.archive_path(owner).name
            if str(descriptor["uri"]) != expected_uri:
                raise ValueError(
                    f"RFS2 FamilyGraph URI mismatch for {logical_name!r}"
                )
            reader = readers.get(owner)
            if reader is None:
                reader = stack.enter_context(RFS2Reader(store.archive_path(owner)))
                readers[owner] = reader

            key = str(descriptor["key"])
            stored = reader.tensors.get(key)
            if stored is None:
                raise ValueError(
                    f"FamilyGraph tensor {logical_name!r} points to a missing RFS2 key"
                )
            if (
                str(stored.get("dtype", "")).upper()
                != str(descriptor["dtype"]).upper()
                or list(stored.get("shape", [])) != list(descriptor["shape"])
            ):
                raise ValueError(
                    f"RFS2 tensor descriptor mismatch for {logical_name!r}"
                )
            raw = reader.read_tensor(key)
            expected_sha = descriptor.get("sha256")
            if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ValueError(
                    f"RFS2 FamilyGraph SHA-256 mismatch for {logical_name!r}"
                )
            result[logical_name] = raw
    return result

def load_model_from_rfs2(
    store_root: str | Path,
    revision: str,
    device: torch.device,
) -> tuple[HELFractalInstructModel, dict[str, Any]]:
    store = RFS2HelStore(store_root, MODEL_FAMILY_ID)
    if revision == "latest":
        revision = store.latest_revision()
    graph = store.load_family_graph(revision)
    metadata = graph.metadata
    if metadata.get("model_format") != "HEL-FRACTAL-INSTRUCT-CAUSAL-v1":
        raise ValueError("Unsupported HEL model checkpoint format")
    config = metadata.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("RFS2 checkpoint is missing model_config")

    model = HELFractalInstructModel(
        width=int(config["width"]),
        heads=int(config["heads"]),
        ff_mult=int(config["ff_mult"]),
        block_ranks=[int(value) for value in config["block_ranks"]],
        block_widths=[int(value) for value in config["block_widths"]],
        dropout=float(config["dropout"]),
        attention_mode=str(config.get("attention_mode", "dense")),
        fractal_local_window=int(config.get("fractal_local_window", 64)),
        fractal_query_tile=int(config.get("fractal_query_tile", 128)),
    )
    state_names = ["model." + name for name in model.state_dict()]
    raw_tensors = _read_visible_rfs2_tensors(store, revision, state_names)
    state_dict: dict[str, torch.Tensor] = {}
    for name, template in model.state_dict().items():
        raw = raw_tensors["model." + name]
        if template.dtype == torch.float32:
            value = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(template.shape)
        elif template.dtype == torch.float16:
            value = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(template.shape)
        elif template.dtype == torch.uint8:
            value = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(template.shape)
        else:
            raise TypeError(f"Unsupported model state dtype {template.dtype} for {name}")
        state_dict[name] = value.clone()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, metadata



def make_checkpoint_payloads(
    model: HELFractalInstructModel,
    optimizer: torch.optim.Optimizer | None,
    *,
    cpu_rng: torch.Tensor,
    sampler_rng: torch.Tensor,
    cuda_rng: torch.Tensor | None,
    changed_parameter_names: set[str] | None = None,
) -> list[Any]:
    from rfs2.hel_native_store import TensorPayload

    payloads: list[TensorPayload] = []
    for name, tensor in model.state_dict().items():
        if changed_parameter_names is not None and name not in changed_parameter_names:
            continue
        view, shape, dtype = _tensor_bytes(tensor)
        payloads.append(
            TensorPayload(
                "model." + name,
                dtype,
                shape,
                _blocks(view),
                metadata={"state_role": "model_weight_or_parameter"},
            )
        )

    if optimizer is not None:
        for name, parameter in model.named_parameters():
            if changed_parameter_names is not None and name not in changed_parameter_names:
                continue
            state = optimizer.state.get(parameter, {})
            for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(key)
                if value is None:
                    if key == "step":
                        value = torch.tensor(0.0, dtype=torch.float32)
                    elif key in ("exp_avg", "exp_avg_sq"):
                        value = torch.zeros(
                            tuple(parameter.shape),
                            dtype=torch.float32,
                            device="cpu",
                        )
                    else:
                        continue
                if not isinstance(value, torch.Tensor):
                    value = torch.tensor(float(value), dtype=torch.float32)
                view, shape, dtype = _tensor_bytes(value.to(dtype=torch.float32))
                payloads.append(
                    TensorPayload(
                        f"optimizer.{key}.{name}",
                        dtype,
                        shape,
                        _blocks(view),
                        metadata={"state_role": "optimizer_state"},
                    )
                )

    for name, value in (
        ("state.rng.cpu", cpu_rng),
        ("state.rng.sampler", sampler_rng),
    ):
        view, shape, dtype = _tensor_bytes(value)
        payloads.append(TensorPayload(name, dtype, shape, _blocks(view), metadata={"state_role": "rng"}))

    if cuda_rng is not None:
        view, shape, dtype = _tensor_bytes(cuda_rng)
        payloads.append(
            TensorPayload(
                "state.rng.cuda.0",
                dtype,
                shape,
                _blocks(view),
                metadata={"state_role": "rng"},
            )
        )
    return payloads



def restore_optimizer_state(
    store_root: str | Path,
    revision: str,
    model: HELFractalInstructModel,
    optimizer: torch.optim.Optimizer,
    global_step: int,
) -> int:
    store = RFS2HelStore(store_root, MODEL_FAMILY_ID)
    descriptors = {
        str(item["name"])
        for item in store.list_tensors(revision)
    }
    names_to_read: list[str] = []
    parameter_names = list(model.named_parameters())
    for name, _parameter in parameter_names:
        avg_name = "optimizer.exp_avg." + name
        square_name = "optimizer.exp_avg_sq." + name
        if avg_name in descriptors and square_name in descriptors:
            names_to_read.extend((avg_name, square_name))
            step_name = "optimizer.step." + name
            if step_name in descriptors:
                names_to_read.append(step_name)

    if not names_to_read:
        return 0
    raw_tensors = _read_visible_rfs2_tensors(store, revision, names_to_read)
    restored = 0
    for name, parameter in parameter_names:
        avg_name = "optimizer.exp_avg." + name
        square_name = "optimizer.exp_avg_sq." + name
        if avg_name not in raw_tensors or square_name not in raw_tensors:
            continue
        avg = torch.frombuffer(
            bytearray(raw_tensors[avg_name]), dtype=torch.float32
        ).reshape(parameter.shape).to(parameter.device)
        square = torch.frombuffer(
            bytearray(raw_tensors[square_name]), dtype=torch.float32
        ).reshape(parameter.shape).to(parameter.device)
        step_name = "optimizer.step." + name
        if step_name in raw_tensors:
            step_value = float(
                torch.frombuffer(
                    bytearray(raw_tensors[step_name]), dtype=torch.float32
                )[0]
            )
        else:
            step_value = float(global_step)
        optimizer.state[parameter] = {
            "step": torch.tensor(step_value, dtype=torch.float32),
            "exp_avg": avg.clone(),
            "exp_avg_sq": square.clone(),
        }
        restored += 1
    return restored



def restore_rng_state(
    store_root: str | Path,
    revision: str,
    device: torch.device,
    sampler: torch.Generator,
) -> None:
    store = RFS2HelStore(store_root, MODEL_FAMILY_ID)
    available = {str(item["name"]) for item in store.list_tensors(revision)}
    names = [
        name for name in (
            "state.rng.cpu",
            "state.rng.sampler",
            "state.rng.cuda.0",
        )
        if name in available
    ]
    raw_tensors = _read_visible_rfs2_tensors(store, revision, names) if names else {}
    if "state.rng.cpu" in raw_tensors:
        torch.set_rng_state(
            torch.frombuffer(
                bytearray(raw_tensors["state.rng.cpu"]), dtype=torch.uint8
            ).clone()
        )
    if "state.rng.sampler" in raw_tensors:
        sampler.set_state(
            torch.frombuffer(
                bytearray(raw_tensors["state.rng.sampler"]), dtype=torch.uint8
            ).clone()
        )
    if device.type == "cuda" and "state.rng.cuda.0" in raw_tensors:
        torch.cuda.set_rng_state(
            torch.frombuffer(
                bytearray(raw_tensors["state.rng.cuda.0"]), dtype=torch.uint8
            ).clone(),
            device=device,
        )



def commit_model_revision(
    store_root: str | Path,
    model: HELFractalInstructModel,
    optimizer: torch.optim.Optimizer | None,
    *,
    global_step: int,
    parent_revision: str | None,
    best_revision: str | None,
    best_validation_loss: float,
    validation_report: dict[str, Any],
    dataset_revision: str,
    dataset_sha256: str,
    training_config: dict[str, Any],
    growth_history: list[dict[str, Any]],
    training_progress: dict[str, Any],
    status: str,
    changed_parameter_names: set[str] | None = None,
    sampler: torch.Generator,
    device: torch.device,
) -> tuple[str, dict[str, Any]]:
    store = RFS2HelStore(store_root, MODEL_FAMILY_ID)
    if parent_revision is None:
        revision_counter = 1
    else:
        parent_meta = store.load_family_graph(parent_revision).metadata
        revision_counter = int(parent_meta.get("revision_counter", 0)) + 1
    revision = f"model-v{revision_counter:06d}-step-{global_step:09d}"
    config = model_config(model)
    cpu_rng = torch.get_rng_state()
    sampler_rng = sampler.get_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    payloads = make_checkpoint_payloads(
        model,
        optimizer,
        cpu_rng=cpu_rng,
        sampler_rng=sampler_rng,
        cuda_rng=cuda_rng,
        changed_parameter_names=changed_parameter_names,
    )
    if best_revision == "__CURRENT__":
        best_revision = revision
    metadata = {
        "model_format": "HEL-FRACTAL-INSTRUCT-CAUSAL-v1",
        "model_config": config,
        "parameter_count": model.parameter_count(),
        "active_blocks": len(model.blocks),
        "global_step": int(global_step),
        "best_revision": best_revision,
        "best_validation_loss": (
            float(best_validation_loss) if math.isfinite(float(best_validation_loss)) else None
        ),
        "base_quality_gate_passed": (
            int(global_step) >= int(training_config.get("min_quality_steps", 4000))
            and bool(validation_report.get("full_split", False))
            and float(validation_report.get("mean_loss", float("inf")))
            < math.log(256.0) - 0.02
        ),
        "validation_report": validation_report,
        "dataset_revision": dataset_revision,
        "dataset_sha256": dataset_sha256,
        "training_config": training_config,
        "growth_history": growth_history,
        "training_status": status,
        "training_progress": training_progress,
        "revision_counter": revision_counter,
        "checkpoint_contract": "all durable model and optimizer tensors are inside this immutable RFS2 archive",
    }
    result = store.commit(
        revision,
        payloads,
        parent_revision=parent_revision,
        metadata=metadata,
        executor_id="hel.fractal-instruct.causal-executor",
        inherit_existing=True,
    )
    return revision, result


def resolve_model_revision(store_root: str | Path, requested: str) -> str:
    store = RFS2HelStore(store_root, MODEL_FAMILY_ID)
    latest = store.latest_revision()
    if requested == "latest":
        selected = latest
    elif requested == "best":
        metadata = store.load_family_graph(latest).metadata
        selected = metadata.get("best_revision")
        if not isinstance(selected, str) or not selected:
            raise ValueError("The latest checkpoint does not contain a published best_revision")
    else:
        selected = requested

    selected_metadata = store.load_family_graph(selected).metadata
    quality_config = selected_metadata.get("training_config", {})
    minimum_steps = int(
        quality_config.get("min_quality_steps", 4000)
        if isinstance(quality_config, dict) else 4000
    )
    validation_report = selected_metadata.get("validation_report", {})
    full_validation = (
        isinstance(validation_report, dict)
        and bool(validation_report.get("full_split", False))
    )
    if (
        int(selected_metadata.get("global_step", 0)) < minimum_steps
        or not full_validation
        or not bool(selected_metadata.get("base_quality_gate_passed", False))
    ):
        raise RuntimeError(
            "This RFS2 revision has not passed the base held-out quality gate "
            "(it must beat the uniform-byte baseline). The checkpoint is retained "
            "for training/resume, but generation is not enabled."
        )
    return selected
