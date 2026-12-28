from __future__ import annotations

"""RFS2-native dynamically extensible HEL Fractal generator."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from rfs2.family_graph import FamilyGraph
from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer

MODEL_FORMAT = "HEL-ELASTIC-FRACTAL"
MODEL_VERSION = "1.0.0"
ARCH_FORMAT = "HEL-ELASTIC-FRACTAL-ARCH"
EXPERT_FORMAT = "HEL-ELASTIC-FRACTAL-EXPERT"
POINTER_FORMAT = "HEL-ELASTIC-FRACTAL-POINTER"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_host_memory_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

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
        except Exception:
            pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def expert_parameter_count(width: int, rank: int) -> int:
    if width < 32 or rank < 8 or rank > width:
        raise ValueError("Invalid fractal expert width/rank")
    return 256 * width + 2 * width * rank + 5 * width + 256 * width + 257


class FractalExpert(nn.Module):
    """Variable-width recursive binary byte expert with shared operators."""

    def __init__(self, width: int, rank: int, gain: float = 1.0) -> None:
        super().__init__()
        expert_parameter_count(width, rank)
        self.width = int(width)
        self.rank = int(rank)
        self.embedding = nn.Embedding(256, width)
        self.left_factor = nn.Parameter(torch.empty(rank, width))
        self.right_factor = nn.Parameter(torch.empty(width, rank))
        self.relation_coefficients = nn.Parameter(torch.ones(4, width))
        self.relation_bias = nn.Parameter(torch.zeros(width))
        self.readout = nn.Linear(width, 256)
        self.mix_gain = nn.Parameter(torch.tensor(float(gain)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, std=0.035)
        nn.init.xavier_uniform_(self.left_factor)
        nn.init.xavier_uniform_(self.right_factor)
        nn.init.ones_(self.relation_coefficients)
        nn.init.zeros_(self.relation_bias)
        nn.init.normal_(self.readout.weight, std=0.025)
        nn.init.zeros_(self.readout.bias)

    def compose(self, left: torch.Tensor, right: torch.Tensor, level: int) -> torch.Tensor:
        if left.shape != right.shape or left.shape[-1] != self.width:
            raise ValueError("Fractal child states have incompatible shapes")
        # Four ordered fractal relations are mixed before one shared low-rank
        # transform. This keeps the recursive rule expressive but avoids four
        # independent matrix multiplications at every node.
        combined = (
            left * self.relation_coefficients[0]
            + right * self.relation_coefficients[1]
            + (left * right) * self.relation_coefficients[2]
            + (left + right) * self.relation_coefficients[3]
        )
        projected = F.linear(combined, self.left_factor)
        merged = F.linear(projected, self.right_factor, self.relation_bias)
        return torch.tanh(merged) / math.sqrt(1.0 + 0.05 * float(level))

    def encode(self, byte_ids: torch.Tensor) -> torch.Tensor:
        if byte_ids.ndim != 2 or byte_ids.shape[1] < 1:
            raise ValueError("byte_ids must have shape [batch, positive sequence length]")
        if byte_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("byte_ids must be an integer tensor")
        states = self.embedding(byte_ids.to(dtype=torch.long))
        level = 0
        while states.shape[1] > 1:
            even_length = (states.shape[1] // 2) * 2
            left = states[:, 0:even_length:2, :]
            right = states[:, 1:even_length:2, :]
            merged = self.compose(left, right, level)
            if states.shape[1] & 1:
                merged = torch.cat((merged, states[:, -1:, :]), dim=1)
            states = merged
            level += 1
        return states[:, 0, :]

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encode(byte_ids)) * self.mix_gain


class FractalExpertStreamState:
    """Incremental fractal context tree for autoregressive generation.

    The stack stores complete power-of-two subtrees. Appending one byte performs
    only the carries of a binary counter (O(log N) merges). The final root is
    folded from the smallest suffix subtree toward the largest prefix subtree,
    matching the recursive odd-leaf carry rule used by FractalExpert.encode.
    """

    def __init__(self, expert: FractalExpert, context: bytes | bytearray) -> None:
        if not context:
            raise ValueError("A fractal stream state requires at least one context byte")
        self.expert = expert
        self.stack: dict[int, torch.Tensor] = {}
        self.length = 0
        device = next(expert.parameters()).device
        offset = 0
        count = len(context)
        for level in range(count.bit_length() - 1, -1, -1):
            block_size = 1 << level
            if count & block_size:
                block = context[offset:offset + block_size]
                byte_ids = torch.frombuffer(
                    bytearray(block), dtype=torch.uint8
                ).unsqueeze(0).to(device=device, non_blocking=True)
                self.stack[level] = expert.encode(byte_ids)[0]
                offset += block_size
        if offset != count:
            raise RuntimeError("Fractal stream initialization did not consume its context")
        self.length = count

    def append(self, byte_value: int) -> None:
        if isinstance(byte_value, bool) or not isinstance(byte_value, int) or not 0 <= byte_value <= 255:
            raise ValueError("A stream update must be one byte in [0, 255]")
        device = next(self.expert.parameters()).device
        byte_ids = torch.tensor([byte_value], dtype=torch.long, device=device)
        node = self.expert.embedding(byte_ids)[0]
        level = 0
        while level in self.stack:
            left = self.stack.pop(level)
            node = self.expert.compose(left, node, level)
            level += 1
        self.stack[level] = node
        self.length += 1

    def logits(self) -> torch.Tensor:
        if not self.stack:
            raise RuntimeError("Fractal stream state is empty")
        levels = sorted(self.stack)
        root = self.stack[levels[0]]
        for level in levels[1:]:
            root = self.expert.compose(self.stack[level], root, level)
        return self.expert.readout(root) * self.expert.mix_gain


class FractalExpertBatchStreamState:
    """Batched incremental fractal tree used for multi-byte teacher forcing."""

    def __init__(self, expert: FractalExpert, contexts: torch.Tensor) -> None:
        if contexts.ndim != 2 or contexts.shape[0] < 1 or contexts.shape[1] < 1:
            raise ValueError("contexts must have shape [batch, positive sequence_length]")
        self.expert = expert
        self.device = next(expert.parameters()).device
        byte_ids = contexts.to(device=self.device, dtype=torch.long)
        self.batch_size = int(byte_ids.shape[0])
        self.length = int(byte_ids.shape[1])
        self.stack: dict[int, torch.Tensor] = {}
        offset = 0

        for level in range(self.length.bit_length() - 1, -1, -1):
            block_size = 1 << level
            if self.length & block_size:
                block = byte_ids[:, offset:offset + block_size]
                self.stack[level] = expert.encode(block)
                offset += block_size
        if offset != self.length:
            raise RuntimeError("Batched fractal stream initialization lost context bytes")

    def append(self, byte_values: torch.Tensor) -> None:
        if byte_values.ndim == 2 and byte_values.shape[1] == 1:
            byte_values = byte_values[:, 0]
        if byte_values.ndim != 1 or byte_values.shape[0] != self.batch_size:
            raise ValueError("byte_values must have shape [batch]")
        node = self.expert.embedding(
            byte_values.to(device=self.device, dtype=torch.long)
        )
        level = 0
        while level in self.stack:
            left = self.stack.pop(level)
            node = self.expert.compose(left, node, level)
            level += 1
        self.stack[level] = node
        self.length += 1

    def logits(self) -> torch.Tensor:
        if not self.stack:
            raise RuntimeError("Batched fractal stream state is empty")
        levels = sorted(self.stack)
        root = self.stack[levels[0]]
        for level in levels[1:]:
            root = self.expert.compose(self.stack[level], root, level)
        return self.expert.readout(root) * self.expert.mix_gain


class HELDynamicFractalModel(nn.Module):
    """Additive ensemble of active fractal experts plus at most one candidate."""

    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.ModuleList()
        self.expert_language_scopes: list[str | None] = []
        self.active_count = 0

    @property
    def candidate(self) -> FractalExpert | None:
        return self.experts[-1] if len(self.experts) > self.active_count else None

    def add_expert(
        self,
        expert: FractalExpert,
        active: bool,
        language_scope: str | None = None,
    ) -> None:
        if language_scope is not None:
            if not isinstance(language_scope, str) or not language_scope.strip():
                raise ValueError("language_scope must be a non-empty language ID or None")
        self.experts.append(expert)
        self.expert_language_scopes.append(language_scope)
        if active:
            self.active_count += 1

    def discard_candidate(self) -> None:
        if self.candidate is None:
            raise RuntimeError("There is no isolated candidate branch to discard")
        del self.experts[-1]
        del self.expert_language_scopes[-1]

    def expert_indices_for_language(
        self,
        language: str | None,
        *,
        candidate_only: bool = False,
    ) -> list[int]:
        indices = range(len(self.experts))
        if candidate_only:
            indices = range(self.active_count, len(self.experts))
        if language is None:
            return [
                index for index in indices
                if self.expert_language_scopes[index] is None
            ]
        return [
            index for index in indices
            if (
                self.expert_language_scopes[index] is None
                or self.expert_language_scopes[index] == language
            )
        ]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_parameter_count(self) -> int:
        return sum(p.numel() for expert in list(self.experts)[:self.active_count]
                   for p in expert.parameters())

    def next_byte_logits(
        self,
        context: torch.Tensor,
        candidate_only: bool = False,
        language: str | None = None,
    ) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, positive sequence length]")
        indices = self.expert_indices_for_language(language)
        if not indices:
            raise RuntimeError(
                f"No active fractal expert is routed for language {language!r}"
            )
        target_device = context.device
        result = None
        for index in indices:
            expert = self.experts[index]
            expert_device = next(expert.parameters()).device
            local_context = (
                context if expert_device == target_device
                else context.to(device=expert_device, non_blocking=False)
            )
            if candidate_only and index < self.active_count:
                with torch.no_grad():
                    value = expert(local_context)
            else:
                value = expert(local_context)
            if value.device != target_device:
                value = value.to(device=target_device, non_blocking=True)
            result = value if result is None else result + value
        return result

    def forward(
        self,
        context: torch.Tensor,
        candidate_only: bool = False,
        language: str | None = None,
    ) -> torch.Tensor:
        return self.next_byte_logits(
            context, candidate_only=candidate_only, language=language
        )


class FractalMomentum:
    """Small SGD-momentum optimizer whose state is saved as RFS2 tensors."""

    def __init__(self, momentum: float = 0.85, weight_decay: float = 0.0001) -> None:
        if (
            not math.isfinite(float(momentum))
            or not math.isfinite(float(weight_decay))
            or not 0.0 <= momentum < 1.0
            or weight_decay < 0
        ):
            raise ValueError("Invalid momentum optimizer configuration")
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.velocity: dict[str, torch.Tensor] = {}

    def step(self, expert: FractalExpert, learning_rate: float,
             max_grad_norm: float) -> float:
        parameters = [p for p in expert.parameters() if p.grad is not None]
        if not parameters:
            raise RuntimeError("Candidate expert has no gradients")
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        if not bool(torch.isfinite(grad_norm.detach())):
            raise FloatingPointError("Candidate expert produced non-finite gradients")
        with torch.no_grad():
            for name, parameter in expert.named_parameters():
                gradient = parameter.grad
                if gradient is None:
                    continue
                if parameter.ndim > 1 and self.weight_decay:
                    gradient = gradient.add(parameter, alpha=self.weight_decay)
                velocity = self.velocity.get(name)
                if velocity is None:
                    velocity = torch.zeros_like(parameter)
                    self.velocity[name] = velocity
                velocity.mul_(self.momentum).add_(gradient)
                parameter.add_(velocity, alpha=-float(learning_rate))

            finite_checks = [
                torch.isfinite(parameter).all()
                for parameter in expert.parameters()
            ]
            finite_checks.extend(
                torch.isfinite(value).all()
                for value in self.velocity.values()
            )
            if not bool(torch.stack(finite_checks).all()):
                raise FloatingPointError(
                    "Fractal optimizer produced non-finite parameters or momentum"
                )
        return float(grad_norm.detach().cpu())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: tensor.detach() for name, tensor in self.velocity.items()}


def _safe_name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty filename")
    path = Path(value)
    if path.name != value or value in {".", ".."} or path.suffix.lower() != ".rfs2":
        raise ValueError(f"{label} must be a local .rfs2 filename")
    return value


def _write_json_tensor(writer: RFS2Writer, name: str, value: Mapping[str, Any]) -> None:
    raw = canonical_json_bytes(dict(value))
    writer.add_tensor(name, raw, dtype="U8", shape=[len(raw)], codec="deflate",
                      metadata={"purpose": "versioned_hel_architecture_metadata",
                                "encoding": "utf-8-json"})


def _read_json_tensor(reader: RFS2Reader, name: str) -> dict[str, Any]:
    descriptor = reader.tensors.get(name)
    if descriptor is None or descriptor.get("dtype") != "U8":
        raise ValueError(f"Missing typed JSON tensor {name}")
    value = json.loads(reader.read_tensor(name).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Tensor {name} must contain a JSON object")
    return value


def _add_f16_tensor(writer: RFS2Writer, name: str, tensor: torch.Tensor,
                    purpose: str) -> None:
    source = tensor.detach().reshape(-1)
    elements_per_block = max(1, (1024 * 1024) // 2)

    def raw_blocks():
        for start in range(0, source.numel(), elements_per_block):
            cpu_block = source[start:start + elements_per_block].to(
                device="cpu", dtype=torch.float16
            ).contiguous()
            if not bool(torch.isfinite(cpu_block).all()):
                raise FloatingPointError(
                    f"F16 conversion produced non-finite values in tensor {name}"
                )
            yield memoryview(cpu_block.numpy()).cast("B")

    writer.add_tensor_stream(
        name,
        raw_blocks(),
        dtype="F16",
        shape=list(tensor.shape),
        codec="deflate",
        metadata={"purpose": purpose},
    )


def _add_f32_tensor(writer: RFS2Writer, name: str, tensor: torch.Tensor,
                    purpose: str) -> None:
    source = tensor.detach().reshape(-1)
    elements_per_block = max(1, (1024 * 1024) // 4)

    def raw_blocks():
        for start in range(0, source.numel(), elements_per_block):
            cpu_block = source[start:start + elements_per_block].to(
                device="cpu", dtype=torch.float32
            ).contiguous()
            if not bool(torch.isfinite(cpu_block).all()):
                raise FloatingPointError(
                    f"F32 storage contains non-finite values in tensor {name}"
                )
            yield memoryview(cpu_block.numpy()).cast("B")

    writer.add_tensor_stream(
        name,
        raw_blocks(),
        dtype="F32",
        shape=list(tensor.shape),
        codec="deflate",
        metadata={"purpose": purpose},
    )


def save_expert_archive(path: Path, expert: FractalExpert, branch_id: str,
                        status: str, global_step: int,
                        momentum_state: Mapping[str, torch.Tensor] | None = None,
                        momentum_config: Mapping[str, float] | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite immutable RFS2 expert archive: {path}")
    if status not in {"candidate", "active"}:
        raise ValueError(f"Unsupported expert archive status: {status!r}")

    # Keep an in-progress candidate and its optimizer state lossless so a
    # checkpoint/resume boundary cannot quantize away small gradient updates.
    # Once independently accepted, the immutable published expert is compact F16.
    storage_dtype = "F32" if status == "candidate" else "F16"
    metadata = {
        "model_format": EXPERT_FORMAT,
        "model_version": MODEL_VERSION,
        "branch_id": branch_id,
        "status_at_save": status,
        "width": expert.width,
        "rank": expert.rank,
        "parameter_count": sum(p.numel() for p in expert.parameters()),
        "storage_dtype": storage_dtype,
        "compute_dtype": "F32",
        "optimizer_state_dtype": "F32" if momentum_state is not None else None,
        "global_step": int(global_step),
        "optimizer": "HEL-FractalMomentum",
        "optimizer_config": dict(momentum_config or {}),
        "optimizer_state_included": momentum_state is not None,
    }
    with RFS2Writer(path, model_metadata=metadata,
                    max_chunk_bytes=1024 * 1024, deflate_level=6) as writer:
        for name, tensor in expert.state_dict().items():
            if storage_dtype == "F32":
                _add_f32_tensor(writer, f"param.{name}", tensor, "fractal_expert_weight")
            else:
                _add_f16_tensor(writer, f"param.{name}", tensor, "fractal_expert_weight")
        if momentum_state:
            for name, tensor in momentum_state.items():
                _add_f32_tensor(writer, f"optimizer.momentum.{name}", tensor,
                                "lossless_resume_optimizer_momentum")
        writer.finalize()
    with RFS2Reader(path) as reader:
        report = reader.verify_all()
        saved = reader.manifest.get("model", {})
        if not report.get("ok") or saved.get("model_format") != EXPERT_FORMAT:
            raise ValueError("Expert archive failed RFS2 integrity verification")
        if int(saved.get("parameter_count", -1)) != sum(p.numel() for p in expert.parameters()):
            raise ValueError("Expert archive parameter count mismatch")
        if saved.get("storage_dtype") != storage_dtype:
            raise ValueError("Expert archive storage dtype differs from the requested precision")
    return sha256_file(path)


def _copy_rfs2_float_tensor(reader: RFS2Reader, name: str, target: torch.Tensor) -> None:
    descriptor = reader.tensors.get(name)
    if descriptor is None:
        raise ValueError(f"Missing RFS2 tensor {name}")
    dtype_name = descriptor.get("dtype")
    if dtype_name == "F16":
        source_dtype = torch.float16
        item_size = 2
    elif dtype_name == "F32":
        source_dtype = torch.float32
        item_size = 4
    else:
        raise ValueError(f"Unsupported floating-point tensor dtype for {name}: {dtype_name!r}")
    if tuple(descriptor.get("shape", [])) != tuple(target.shape):
        raise ValueError(f"Tensor shape mismatch for {name}")
    digest = hashlib.sha256()
    flat_target = target.view(-1)
    elements_written = 0

    for raw in reader.iter_tensor_chunks(name):
        digest.update(raw)
        if len(raw) % item_size:
            raise ValueError(f"Floating-point tensor chunk is not element-aligned: {name}")
        block = torch.frombuffer(bytearray(raw), dtype=source_dtype)
        block = block.to(device=target.device, dtype=torch.float32, non_blocking=True)
        end = elements_written + block.numel()
        if end > flat_target.numel():
            raise ValueError(f"Tensor contains too many elements: {name}")
        flat_target[elements_written:end].copy_(block)
        elements_written = end

    if elements_written != flat_target.numel():
        raise ValueError(f"Tensor contains too few elements: {name}")
    expected_hash = descriptor.get("raw_sha256")
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise ValueError(f"Tensor SHA-256 mismatch: {name}")


def load_expert_archive(path: Path, branch_id: str, device: torch.device,
                        restore_momentum: bool) -> tuple[FractalExpert, dict[str, torch.Tensor]]:
    with RFS2Reader(path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if metadata.get("model_format") != EXPERT_FORMAT or metadata.get("branch_id") != branch_id:
            raise ValueError(f"Invalid RFS2 expert identity: {path}")
        storage_dtype = metadata.get("storage_dtype", "F16")
        if storage_dtype not in {"F16", "F32"}:
            raise ValueError(f"Unsupported expert storage dtype: {storage_dtype!r}")
        width, rank = int(metadata.get("width", 0)), int(metadata.get("rank", 0))
        expert = FractalExpert(width, rank).to(device)
        with torch.no_grad():
            for name, current in expert.state_dict().items():
                descriptor = reader.tensors.get(f"param.{name}")
                if descriptor is None or descriptor.get("dtype") != storage_dtype:
                    raise ValueError(f"Expert parameter dtype mismatch: param.{name}")
                _copy_rfs2_float_tensor(reader, f"param.{name}", current)
        momentum: dict[str, torch.Tensor] = {}
        if restore_momentum and metadata.get("optimizer_state_included"):
            momentum_dtype = metadata.get("optimizer_state_dtype", storage_dtype)
            for name, parameter in expert.named_parameters():
                key = f"optimizer.momentum.{name}"
                if key in reader.tensors:
                    if reader.tensors[key].get("dtype") != momentum_dtype:
                        raise ValueError(f"Optimizer momentum dtype mismatch: {key}")
                    velocity = torch.empty_like(parameter, memory_format=torch.contiguous_format)
                    _copy_rfs2_float_tensor(reader, key, velocity)
                    momentum[name] = velocity
        if int(metadata.get("parameter_count", -1)) != expert_parameter_count(width, rank):
            raise ValueError("Expert RFS2 parameter count mismatch")
        return expert, momentum




DEFAULT_HISTORY_KEEP_REVISIONS = 8


def _write_pointer(path: Path, manifest_name: str, manifest_sha: str,
                   revision_id: str) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.",
                                     suffix=".pending.rfs2", dir=str(path.parent))
    os.close(fd)
    temporary = Path(temp_name)
    temporary.unlink(missing_ok=True)
    data = {"target_manifest": manifest_name, "target_sha256": manifest_sha,
            "revision_id": revision_id}
    try:
        with RFS2Writer(temporary, model_metadata={
            "model_format": POINTER_FORMAT, "model_version": MODEL_VERSION,
            **data,
        }, max_chunk_bytes=4096) as writer:
            _write_json_tensor(writer, "pointer", data)
            writer.finalize()
        with RFS2Reader(temporary) as reader:
            reader.verify_all()
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def compact_rfs2_history(
    output_dir: Path,
    *,
    keep_last_revisions: int = DEFAULT_HISTORY_KEEP_REVISIONS,
) -> dict[str, int]:
    """Retain latest/best plus a bounded recent history inside this model directory.

    Only model-revision-*.rfs2 and branch-*.rfs2 files created by the elastic
    trainer are eligible for pruning. The latest/best pointers and every
    current/previous artifact referenced by retained manifests are preserved.
    Dataset inputs, DG05 stores and files outside output_dir are never touched.
    """
    if isinstance(keep_last_revisions, bool) or keep_last_revisions < 1:
        raise ValueError("keep_last_revisions must be a positive integer")
    output_dir = output_dir.expanduser().resolve(strict=True)

    def is_owned_archive(path: Path, expected_format: str) -> bool:
        # Filenames alone are not authorization to delete. Only archives whose
        # own RFS2 model metadata identifies them as HEL Elastic Fractal objects
        # are eligible for pruning.
        try:
            with RFS2Reader(path) as reader:
                metadata = reader.manifest.get("model", {})
                return metadata.get("model_format") == expected_format
        except Exception:
            # Unknown or damaged archives are never treated as owned and are
            # therefore retained rather than deleted by the compactor.
            return False

    def read_pointer(pointer_path: Path) -> tuple[str | None, set[str]]:
        if not pointer_path.is_file():
            return None, set()
        if pointer_path.is_symlink():
            raise ValueError(f"Refusing to compact through a symlinked pointer: {pointer_path}")
        with RFS2Reader(pointer_path) as reader:
            reader.verify_integrity()
            pointer_model = reader.manifest.get("model", {})
            if pointer_model.get("model_format") != POINTER_FORMAT:
                raise ValueError(f"Unexpected RFS2 pointer format: {pointer_path}")
            pointer_data = _read_json_tensor(reader, "pointer")
        manifest_name = _safe_name(pointer_data.get("target_manifest"), "target_manifest")
        expected_sha = str(pointer_data.get("target_sha256", ""))
        manifest_path = output_dir / manifest_name
        if (
            len(expected_sha) != 64
            or manifest_path.is_symlink()
            or not manifest_path.is_file()
            or sha256_file(manifest_path) != expected_sha
        ):
            raise ValueError(f"Pointer target is missing or corrupted: {pointer_path}")

        with RFS2Reader(manifest_path) as reader:
            reader.verify_integrity()
            model_metadata = reader.manifest.get("model", {})
            if model_metadata.get("model_format") != MODEL_FORMAT:
                raise ValueError(f"Unexpected model revision format: {manifest_path}")
            architecture = _read_json_tensor(reader, "architecture")
        if (
            architecture.get("format") != ARCH_FORMAT
            or architecture.get("revision_id") != pointer_data.get("revision_id")
        ):
            raise ValueError(f"Pointer and architecture do not match: {pointer_path}")

        artifacts: set[str] = set()
        catalog = architecture.get("branch_catalog", [])
        if not isinstance(catalog, list):
            raise ValueError(f"Invalid branch catalogue: {manifest_path}")
        for item in catalog:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid branch record in {manifest_path}")
            artifact_name = item.get("artifact")
            if artifact_name:
                safe_artifact = _safe_name(artifact_name, "branch artifact")
                artifact_path = output_dir / safe_artifact
                if artifact_path.is_symlink() or not artifact_path.is_file():
                    raise ValueError(
                        f"Retained revision references a missing artifact: {safe_artifact}"
                    )
                artifacts.add(safe_artifact)
            history = item.get("artifact_history", [])
            if not isinstance(history, list):
                raise ValueError(f"Invalid artifact history for branch in {manifest_path}")
            for historical in history:
                if not isinstance(historical, dict) or not historical.get("artifact"):
                    continue
                historical_name = _safe_name(
                    historical["artifact"], "historical branch artifact"
                )
                historical_path = output_dir / historical_name
                if historical_path.is_file() and not historical_path.is_symlink():
                    artifacts.add(historical_name)
        return manifest_name, artifacts

    latest_manifest, latest_artifacts = read_pointer(output_dir / "latest.rfs2")
    if latest_manifest is None:
        raise FileNotFoundError("Cannot compact an RFS2 model store without latest.rfs2")
    best_manifest, best_artifacts = read_pointer(output_dir / "best.rfs2")

    revisions = sorted(
        (
            path for path in output_dir.glob("model-revision-*.rfs2")
            if path.is_file()
            and not path.is_symlink()
            and is_owned_archive(path, MODEL_FORMAT)
        ),
        key=lambda path: path.name,
    )
    keep_manifests = {
        path.name for path in revisions[-keep_last_revisions:]
    }
    keep_manifests.add(latest_manifest)
    if best_manifest is not None:
        keep_manifests.add(best_manifest)

    keep_artifacts = set(latest_artifacts) | set(best_artifacts)
    for manifest_name in keep_manifests:
        manifest_path = output_dir / _safe_name(manifest_name, "retained manifest")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Retained RFS2 revision is missing: {manifest_name}")
        with RFS2Reader(manifest_path) as reader:
            reader.verify_integrity()
            architecture = _read_u8_json(reader, "architecture")
        for item in architecture.get("branch_catalog", []):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid branch record in {manifest_name}")
            artifact_name = item.get("artifact")
            if artifact_name:
                safe_artifact = _safe_name(artifact_name, "branch artifact")
                artifact_path = output_dir / safe_artifact
                if artifact_path.is_symlink() or not artifact_path.is_file():
                    raise ValueError(
                        f"Retained revision references a missing artifact: {safe_artifact}"
                    )
                keep_artifacts.add(safe_artifact)
            for historical in item.get("artifact_history", []):
                if not isinstance(historical, dict) or not historical.get("artifact"):
                    continue
                safe_history = _safe_name(
                    historical["artifact"], "historical branch artifact"
                )
                history_path = output_dir / safe_history
                if history_path.is_file() and not history_path.is_symlink():
                    keep_artifacts.add(safe_history)

    removed_manifests = 0
    for path in revisions:
        if path.name not in keep_manifests and is_owned_archive(path, MODEL_FORMAT):
            path.unlink()
            removed_manifests += 1

    removed_artifacts = 0
    for path in output_dir.glob("branch-*.rfs2"):
        if (
            path.is_file()
            and not path.is_symlink()
            and path.name not in keep_artifacts
            and is_owned_archive(path, EXPERT_FORMAT)
        ):
            path.unlink()
            removed_artifacts += 1

    return {
        "kept_revisions": len(keep_manifests),
        "removed_revisions": removed_manifests,
        "kept_branch_artifacts": len(keep_artifacts),
        "removed_branch_artifacts": removed_artifacts,
    }


def build_model_family_graph(
    revision_id: str,
    parent_revision: str | None,
    branch_catalog: list[dict[str, Any]],
    parameter_count_active: int,
    dataset_metadata_sha256: str | None,
) -> FamilyGraph:
    """Describe model artifacts and executors with the typed RFS2 FamilyGraph."""
    graph = FamilyGraph(
        family_id="hel.elastic-fractal",
        revision=revision_id,
        parent_revision=parent_revision,
        metadata={
            "model_format": MODEL_FORMAT,
            "model_version": MODEL_VERSION,
            "dataset_metadata_sha256": dataset_metadata_sha256,
            "storage_contract": "RFS2-only",
        },
    )
    executor_id = "hel.elastic-fractal.executor"
    graph.add_compute_node(
        executor_id,
        node_type="model_executor",
        executor_id="hel.elastic-fractal.autoregressive-byte",
        version=MODEL_VERSION,
        capabilities=[
            "autoregressive_next_utf8_byte_prediction",
            "recursive_fractal_composition",
            "variable_length_context",
        ],
        config={
            "input_alphabet": "raw_utf8_bytes",
            "active_branch_count": sum(
                1 for item in branch_catalog if item.get("status") == "active"
            ),
        },
        resources={
            "estimated_memory_bytes": int(parameter_count_active) * 4,
        },
        provenance={"revision_id": revision_id},
    )
    router_id = "hel.elastic-fractal.language-router"
    active_specialist_count = sum(
        1 for item in branch_catalog
        if item.get("status") == "active" and item.get("language_scope") is not None
    )
    graph.add_router_node(
        router_id,
        top_k=max(1, 1 + active_specialist_count),
        policy_id="deterministic-language-scope-v1",
        routing={
            "scope_key": "language_scope",
            "include_universal": True,
            "fallback": "universal",
            "selection": "universal plus all active experts matching requested language",
        },
        aggregation_executor_id="hel.elastic-fractal.autoregressive-byte",
        version=MODEL_VERSION,
        resources={
            "estimated_memory_bytes": int(parameter_count_active) * 4,
        },
        provenance={"revision_id": revision_id},
    )
    graph.add_edge("CALLS", executor_id, router_id)

    for item in branch_catalog:
        branch_id = str(item.get("branch_id", ""))
        status = item.get("status")
        artifact = item.get("artifact")
        artifact_sha = item.get("sha256")
        if not branch_id or status not in {"active", "candidate", "rejected"}:
            raise ValueError("Invalid branch entry while creating the RFS2 FamilyGraph")
        if not artifact or not artifact_sha:
            if status in {"active", "candidate"}:
                raise ValueError(f"Published/candidate branch {branch_id} has no RFS2 artifact")
            continue

        data_id = f"artifact.{branch_id}"
        expert_id = f"expert.{branch_id}"
        graph.add_data_ref(
            data_id,
            provider="rfs2",
            uri=str(artifact),
            key="fractal_expert_weights",
            version=revision_id,
            data_kind="artifact",
            sha256=str(artifact_sha),
            metadata={
                "branch_id": branch_id,
                "width": int(item["width"]),
                "rank": int(item["rank"]),
                "parameter_count": int(item["parameter_count"]),
                "language_scope": item.get("language_scope"),
            },
            provenance={"revision_id": revision_id},
        )
        graph.add_compute_node(
            expert_id,
            node_type="expert",
            executor_id="hel.elastic-fractal.fractal-expert",
            version=MODEL_VERSION,
            capabilities=["next_utf8_byte_logits", "recursive_fractal_composition"],
            config={
                "width": int(item["width"]),
                "rank": int(item["rank"]),
                "parameter_count": int(item["parameter_count"]),
                "language_scope": item.get("language_scope"),
            },
            resources={
                "estimated_memory_bytes": int(item["parameter_count"]) * 4,
            },
            status={
                "active": "published",
                "candidate": "candidate",
                "rejected": "rejected",
            }[status],
            provenance={"revision_id": revision_id, "branch_id": branch_id},
            artifact_sha256=str(artifact_sha),
        )
        graph.add_edge("READS", expert_id, data_id)
        if status == "active":
            graph.add_edge("ROUTES_TO", router_id, expert_id)

    graph.validate()
    return graph


def save_model_revision(output_dir: Path, branch_catalog: list[dict[str, Any]],
                        model: HELDynamicFractalModel,
                        training_state: Mapping[str, Any],
                        growth_history: list[dict[str, Any]],
                        current_branch_id: str | None,
                        momentum: FractalMomentum | None,
                        momentum_config: Mapping[str, float] | None,
                        update_best: bool) -> tuple[list[dict[str, Any]], str, str]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = [dict(item) for item in branch_catalog]
    for item in catalog:
        history = item.get("artifact_history", [])
        if not isinstance(history, list):
            raise ValueError("Branch artifact_history must be a list")
        # A current branch and at most one preceding candidate snapshot are
        # referenced by each new manifest. Older immutable RFS2 files remain
        # untouched unless the user explicitly invokes the history compactor.
        item["artifact_history"] = history[-1:]

    revision_number = 1
    for existing in output_dir.glob("model-revision-*.rfs2"):
        try:
            revision_number = max(revision_number, int(existing.stem.rsplit("-", 1)[1]) + 1)
        except (ValueError, IndexError):
            pass

    if current_branch_id is not None:
        index = next((i for i, item in enumerate(catalog)
                      if item.get("branch_id") == current_branch_id), None)
        if index is None:
            raise ValueError("Current candidate branch is not present in the model catalog")
        model_index = sum(
            1 for item in catalog[:index]
            if item.get("status") in {"active", "candidate"}
        )
        if model_index >= len(model.experts):
            raise ValueError("Current candidate branch is not loaded in the executor")
        expert = model.experts[model_index]
        artifact_stem = (
            f"{current_branch_id}-revision-{revision_number:08d}-"
            f"step-{int(training_state.get('global_step', 0)):012d}"
        )
        artifact_name = f"{artifact_stem}.rfs2"
        retry_index = 1
        while (output_dir / artifact_name).exists() or (output_dir / artifact_name).is_symlink():
            artifact_name = f"{artifact_stem}-retry-{retry_index:04d}.rfs2"
            retry_index += 1
        artifact_sha = save_expert_archive(
            output_dir / artifact_name, expert, current_branch_id,
            str(catalog[index].get("status", "candidate")),
            int(training_state.get("global_step", 0)),
            momentum.state_dict() if momentum is not None else None,
            momentum_config,
        )
        history = list(catalog[index].get("artifact_history", []))
        if catalog[index].get("artifact"):
            history.append({"artifact": catalog[index]["artifact"],
                            "sha256": catalog[index].get("sha256")})
        catalog[index].update({
            "artifact": artifact_name, "sha256": artifact_sha,
            "artifact_history": history,
            "width": expert.width, "rank": expert.rank,
            "parameter_count": sum(p.numel() for p in expert.parameters()),
            "last_saved_step": int(training_state.get("global_step", 0)),
        })

    revision_number = 1
    for existing in output_dir.glob("model-revision-*.rfs2"):
        try:
            revision_number = max(revision_number, int(existing.stem.rsplit("-", 1)[1]) + 1)
        except (ValueError, IndexError):
            pass

    revision_id = f"revision-{revision_number:08d}"
    active_ids = [str(x["branch_id"]) for x in catalog if x.get("status") == "active"]
    candidate_ids = [str(x["branch_id"]) for x in catalog if x.get("status") == "candidate"]
    architecture = {
        "format": ARCH_FORMAT,
        "schema_version": 1,
        "revision_id": revision_id,
        "parent_revision": training_state.get("parent_revision"),
        "recursive_operator": {
            "branching": 2,
            "relations": ["ordered_left", "ordered_right", "pair_interaction", "carry_sum"],
            "sharing": "same low-rank operator at every node and recursive depth within each expert",
            "odd_leaf_policy": "carry the unpaired final node to the next level",
            "context_policy": "arbitrary positive byte length; execution budget only",
        },
        "input_alphabet": {"type": "raw_utf8_bytes", "values": 256, "tokenizer": None},
        "routing": {
            "policy_id": "deterministic-language-scope-v1",
            "scope_key": "language_scope",
            "include_universal": True,
            "fallback": "universal",
            "selection": "universal plus all active experts matching requested language",
        },
        "branch_catalog": catalog,
        "active_branch_ids": active_ids,
        "candidate_branch_ids": candidate_ids,
        "growth_history": growth_history,
        "storage": {
            "container": "RFS2",
            "published_weight_dtype": "F16",
            "candidate_weight_dtype": "F32",
            "candidate_optimizer_dtype": "F32",
            "compute_dtype": "F32",
            "optimizer_state": "candidate momentum only; lossless RFS2 tensors",
            "database": None,
            "pickle": False,
        },
    }
    metadata = {
        "model_format": MODEL_FORMAT,
        "model_version": MODEL_VERSION,
        "model_name": "HEL Elastic Fractal",
        "revision_id": revision_id,
        "parent_revision": training_state.get("parent_revision"),
        "branch_count": len(active_ids),
        "candidate_count": len(candidate_ids),
        "parameter_count_including_candidate": model.parameter_count(),
        "parameter_count_active": model.active_parameter_count(),
        "training_state": dict(training_state),
        "execution_contract": {
            "task": "autoregressive_next_utf8_byte_prediction",
            "context_length": "dynamic; no architecture-level fixed window",
            "growth": "append independently sized language-specialist experts after held-out validation",
            "routing": "universal expert plus active experts matching the requested language",
            "candidate_publication": "candidate is isolated until independent validation passes",
            "resource_policy": "per-execution CPU/RAM/GPU budget; no global model-size ceiling",
        },
    }

    family_graph = build_model_family_graph(
        revision_id,
        training_state.get("parent_revision"),
        catalog,
        model.active_parameter_count(),
        training_state.get("dataset_metadata_sha256"),
    )
    revision_path = output_dir / f"model-revision-{revision_number:08d}.rfs2"
    if revision_path.exists() or revision_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite immutable RFS2 model revision: {revision_path}")
    with RFS2Writer(revision_path, model_metadata=metadata,
                    max_chunk_bytes=64 * 1024, deflate_level=6) as writer:
        _write_json_tensor(writer, "architecture", architecture)
        _write_json_tensor(writer, "family_graph", family_graph.to_dict())
        writer.finalize()
    with RFS2Reader(revision_path) as reader:
        reader.verify_all()
        if _read_json_tensor(reader, "architecture").get("revision_id") != revision_id:
            raise ValueError("Architecture manifest verification failed")
        stored_family_graph = FamilyGraph.from_dict(
            _read_json_tensor(reader, "family_graph")
        )
        if (
            stored_family_graph.family_id != "hel.elastic-fractal"
            or stored_family_graph.revision != revision_id
        ):
            raise ValueError("RFS2 FamilyGraph identity verification failed")
    revision_sha = sha256_file(revision_path)
    _write_pointer(output_dir / "latest.rfs2", revision_path.name, revision_sha, revision_id)
    if update_best:
        _write_pointer(output_dir / "best.rfs2", revision_path.name, revision_sha, revision_id)
    # History pruning is deliberately opt-in. The default training path never
    # deletes previous immutable revisions or branch archives.
    return catalog, revision_id, revision_sha


def choose_expert_device(preferred: torch.device, width: int, rank: int,
                        *, training_candidate: bool) -> torch.device:
    """Keep model branches on the accelerator only when current free VRAM allows."""
    if preferred.type != "cuda" or not torch.cuda.is_available():
        return preferred
    try:
        free_bytes, _ = torch.cuda.mem_get_info(preferred)
    except Exception:
        return torch.device("cpu")
    parameter_bytes = expert_parameter_count(width, rank) * 4
    multiplier = 128 if training_candidate else 8
    reserve_bytes = 768 * 1024 * 1024
    estimated_bytes = parameter_bytes * multiplier
    if free_bytes >= reserve_bytes + estimated_bytes:
        return preferred
    return torch.device("cpu")


def load_elastic_rfs2(checkpoint_path: str | os.PathLike[str],
                      device: torch.device | str = "cpu",
                      include_candidate: bool = False,
                      max_host_memory_bytes: int | None = None,
                      language: str | None = None
                      ) -> tuple[HELDynamicFractalModel, dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    with RFS2Reader(checkpoint) as pointer:
        pointer.verify_integrity()
        pointer_metadata = pointer.manifest.get("model", {})
        if pointer_metadata.get("model_format") != POINTER_FORMAT:
            raise ValueError("Expected an RFS2 HEL Elastic Fractal pointer")
        pointer_data = _read_json_tensor(pointer, "pointer")

    manifest_name = _safe_name(pointer_data.get("target_manifest"), "target_manifest")
    expected_sha = str(pointer_data.get("target_sha256", ""))
    if len(expected_sha) != 64:
        raise ValueError("Pointer contains an invalid manifest SHA-256")
    manifest_path = checkpoint.parent / manifest_name
    if (
        manifest_path.is_symlink()
        or not manifest_path.is_file()
        or sha256_file(manifest_path) != expected_sha
    ):
        raise ValueError("Pointer target is missing, unsafe or has a different SHA-256")

    with RFS2Reader(manifest_path) as reader:
        reader.verify_integrity()
        metadata = reader.manifest.get("model", {})
        if metadata.get("model_format") != MODEL_FORMAT or metadata.get("model_version") != MODEL_VERSION:
            raise ValueError("Unsupported HEL Elastic Fractal RFS2 revision")
        architecture = _read_json_tensor(reader, "architecture")
        family_graph = FamilyGraph.from_dict(_read_json_tensor(reader, "family_graph"))
    if architecture.get("format") != ARCH_FORMAT or architecture.get("schema_version") != 1:
        raise ValueError("Unsupported HEL Elastic Fractal architecture schema")
    expected_routing = {
        "policy_id": "deterministic-language-scope-v1",
        "scope_key": "language_scope",
        "include_universal": True,
        "fallback": "universal",
        "selection": "universal plus all active experts matching requested language",
    }
    if architecture.get("routing") != expected_routing:
        raise ValueError("HEL Elastic Fractal architecture routing contract is invalid")
    revision_id = metadata.get("revision_id")
    if (
        pointer_data.get("revision_id") != revision_id
        or architecture.get("revision_id") != revision_id
        or family_graph.family_id != "hel.elastic-fractal"
        or family_graph.revision != revision_id
        or family_graph.parent_revision != metadata.get("parent_revision")
        or family_graph.metadata.get("model_format") != MODEL_FORMAT
    ):
        raise ValueError("RFS2 pointer, revision, architecture and FamilyGraph identities differ")

    catalog = architecture.get("branch_catalog")
    if not isinstance(catalog, list) or any(
        not isinstance(entry, dict) for entry in catalog
    ):
        raise ValueError("Architecture manifest has an invalid branch catalog")
    graph_executor = family_graph.nodes.get("hel.elastic-fractal.executor")
    if graph_executor is None or graph_executor.node_type != "model_executor":
        raise ValueError("RFS2 FamilyGraph has no HEL model executor node")
    graph_router = family_graph.nodes.get("hel.elastic-fractal.language-router")
    if graph_router is None or graph_router.node_type != "router":
        raise ValueError("RFS2 FamilyGraph has no HEL language router node")
    router_spec = graph_router.spec
    router_config = router_spec.get("routing", {})
    if (
        router_spec.get("policy_id") != "deterministic-language-scope-v1"
        or router_config.get("scope_key") != "language_scope"
        or router_config.get("include_universal") is not True
        or router_config.get("fallback") != "universal"
        or router_config.get("selection")
            != "universal plus all active experts matching requested language"
        or router_spec.get("aggregation_executor_id")
            != "hel.elastic-fractal.autoregressive-byte"
        or architecture.get("routing") != {
            "policy_id": router_spec.get("policy_id"),
            **router_config,
        }
    ):
        raise ValueError("RFS2 FamilyGraph language routing contract is invalid")
    expected_active_from_catalog = [
        str(entry["branch_id"]) for entry in catalog if entry.get("status") == "active"
    ]
    expected_router_top_k = max(
        1,
        1 + sum(
            1 for entry in catalog
            if entry.get("status") == "active" and entry.get("language_scope") is not None
        ),
    )
    if int(router_spec.get("top_k", -1)) != expected_router_top_k:
        raise ValueError("RFS2 FamilyGraph router top_k differs from active specialist catalogue")
    executor_config = graph_executor.spec.get("config", {})
    if int(executor_config.get("active_branch_count", -1)) != len(expected_active_from_catalog):
        raise ValueError("RFS2 FamilyGraph executor active branch count mismatch")
    state_metadata = metadata.get("training_state", {})
    if not isinstance(state_metadata, dict):
        raise ValueError("RFS2 revision has invalid training state metadata")
    if family_graph.metadata.get("dataset_metadata_sha256") != state_metadata.get(
        "dataset_metadata_sha256"
    ):
        raise ValueError("RFS2 FamilyGraph dataset provenance differs from training state")
    graph_edges = {
        (edge.edge_type, edge.source, edge.target)
        for edge in family_graph.edges
    }
    if (
        "CALLS", "hel.elastic-fractal.executor",
        "hel.elastic-fractal.language-router"
    ) not in graph_edges:
        raise ValueError("RFS2 model executor is not connected to its language router")
    expected_routes = {
        ("ROUTES_TO", "hel.elastic-fractal.language-router", f"expert.{entry['branch_id']}")
        for entry in catalog
        if entry.get("status") == "active"
    }
    actual_routes = {
        edge for edge in graph_edges
        if edge[0] == "ROUTES_TO"
        and edge[1] == "hel.elastic-fractal.language-router"
    }
    if actual_routes != expected_routes:
        raise ValueError("RFS2 FamilyGraph routes differ from the active branch catalogue")
    for entry in catalog:
        branch_id = str(entry.get("branch_id", ""))
        status = entry.get("status")
        expert_node = family_graph.nodes.get(f"expert.{branch_id}")
        artifact_node = family_graph.nodes.get(f"artifact.{branch_id}")
        if entry.get("artifact") and status in {"active", "candidate", "rejected"}:
            if expert_node is None or artifact_node is None:
                raise ValueError(f"RFS2 FamilyGraph is missing branch nodes for {branch_id}")
            expected_state = {
                "active": "published",
                "candidate": "candidate",
                "rejected": "rejected",
            }[status]
            if (
                expert_node.node_type != "expert"
                or expert_node.spec.get("status") != expected_state
                or expert_node.spec.get("artifact_sha256") != entry.get("sha256")
                or expert_node.spec.get("config", {}).get("width") != int(entry.get("width", -1))
                or expert_node.spec.get("config", {}).get("rank") != int(entry.get("rank", -1))
                or expert_node.spec.get("config", {}).get("parameter_count")
                    != int(entry.get("parameter_count", -1))
                or expert_node.spec.get("config", {}).get("language_scope")
                    != entry.get("language_scope")
                or artifact_node.node_type != "artifact_ref"
                or artifact_node.spec.get("uri") != entry.get("artifact")
                or artifact_node.spec.get("sha256") != entry.get("sha256")
                or artifact_node.spec.get("metadata", {}).get("width") != int(entry.get("width", -1))
                or artifact_node.spec.get("metadata", {}).get("rank") != int(entry.get("rank", -1))
                or artifact_node.spec.get("metadata", {}).get("parameter_count")
                    != int(entry.get("parameter_count", -1))
                or artifact_node.spec.get("metadata", {}).get("language_scope")
                    != entry.get("language_scope")
                or ("READS", f"expert.{branch_id}", f"artifact.{branch_id}")
                    not in graph_edges
            ):
                raise ValueError(f"RFS2 FamilyGraph branch record mismatch for {branch_id}")
        if status == "active" and (
            "ROUTES_TO", "hel.elastic-fractal.language-router", f"expert.{branch_id}"
        ) not in graph_edges:
            raise ValueError(f"RFS2 language router is not linked to {branch_id}")

    target_device = torch.device(device)
    if max_host_memory_bytes is not None and max_host_memory_bytes <= 0:
        raise ValueError("max_host_memory_bytes must be positive when supplied")
    if language is not None and (
        not isinstance(language, str) or not language.strip()
    ):
        raise ValueError("language must be a non-empty language ID or None")
    required_host_bytes = 0
    active_placement_checked = False
    for entry in catalog:
        status = entry.get("status")
        if status == "rejected" or (status == "candidate" and not include_candidate):
            continue
        scope = entry.get("language_scope")
        if language is not None and scope is not None and scope != language:
            continue
        width = int(entry.get("width", 0))
        rank = int(entry.get("rank", 0))
        if status == "candidate":
            placement = choose_expert_device(
                target_device, width, rank, training_candidate=True
            )
            # Reserve ample host RAM for gradients, momentum and recursive
            # teacher-forcing activations when the candidate falls back to CPU.
            multiplier = 128 if placement.type == "cpu" else 0
        elif include_candidate:
            placement = torch.device("cpu")
            multiplier = 1
        elif not active_placement_checked:
            placement = choose_expert_device(
                target_device, width, rank, training_candidate=False
            )
            active_placement_checked = True
            multiplier = 1 if placement.type == "cpu" else 0
        else:
            placement = torch.device("cpu")
            multiplier = 1
        if placement.type == "cpu":
            required_host_bytes += (
                expert_parameter_count(width, rank) * 4 * multiplier
            )
    available_host_bytes = available_host_memory_bytes()
    host_budget = (
        int(max_host_memory_bytes)
        if max_host_memory_bytes is not None
        else (
            int(available_host_bytes * 0.65)
            if available_host_bytes is not None
            else None
        )
    )
    if host_budget is not None and required_host_bytes > host_budget:
        raise MemoryError(
            "HEL Elastic Fractal needs an estimated "
            f"{required_host_bytes:,} bytes for resident F32 expert weights; "
            f"the current host-memory execution budget is {host_budget:,} bytes. "
            "Free RAM or run on a machine with more memory; the model has no "
            "global parameter ceiling and no data will be deleted."
        )
    model = HELDynamicFractalModel()
    restored_momentum: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    loaded_active: list[str] = []
    loaded_candidates: list[str] = []

    for entry in catalog:
        if not isinstance(entry, dict):
            raise ValueError("Invalid branch catalog entry")
        status = entry.get("status")
        if status not in {"active", "candidate", "rejected"}:
            raise ValueError("Invalid branch status")
        branch_id = str(entry.get("branch_id", ""))
        if not branch_id or branch_id in seen:
            raise ValueError("Missing or duplicate branch identity")
        seen.add(branch_id)
        if status == "rejected" or (status == "candidate" and not include_candidate):
            continue
        scope = entry.get("language_scope")
        if language is not None and scope is not None and scope != language:
            continue
        artifact_name = _safe_name(entry.get("artifact"), "branch artifact")
        artifact_sha = str(entry.get("sha256", ""))
        artifact = checkpoint.parent / artifact_name
        if (
            len(artifact_sha) != 64
            or artifact.is_symlink()
            or not artifact.is_file()
            or sha256_file(artifact) != artifact_sha
        ):
            raise ValueError(f"Branch artifact missing, unsafe or corrupted: {branch_id}")
        # Keep published experts in host RAM. During training only the isolated
        # candidate occupies the accelerator; generation may place the first
        # active expert on the accelerator and offload the remaining branches.
        width = int(entry.get("width", 0))
        rank = int(entry.get("rank", 0))
        if status == "candidate":
            expert_device = choose_expert_device(
                target_device, width, rank, training_candidate=True
            )
        elif include_candidate:
            expert_device = torch.device("cpu")
        else:
            expert_device = (
                choose_expert_device(
                    target_device, width, rank, training_candidate=False
                )
                if model.active_count == 0
                else torch.device("cpu")
            )
        expert, momentum = load_expert_archive(
            artifact, branch_id, expert_device,
            restore_momentum=(status == "candidate" and include_candidate),
        )
        if expert.width != int(entry.get("width", -1)) or expert.rank != int(entry.get("rank", -1)):
            raise ValueError(f"Branch architecture mismatch: {branch_id}")
        model.add_expert(
            expert,
            active=(status == "active"),
            language_scope=entry.get("language_scope"),
        )
        if status == "active":
            loaded_active.append(branch_id)
        elif status == "candidate":
            loaded_candidates.append(branch_id)
            restored_momentum = momentum

    expected_active = [
        str(entry["branch_id"])
        for entry in catalog
        if entry.get("status") == "active"
        and (
            language is None
            or entry.get("language_scope") is None
            or entry.get("language_scope") == language
        )
    ]
    expected_candidates = [
        str(entry["branch_id"])
        for entry in catalog
        if entry.get("status") == "candidate"
        and (
            include_candidate
            and (
                language is None
                or entry.get("language_scope") is None
                or entry.get("language_scope") == language
            )
        )
    ]
    if model.active_count != len(expected_active) or loaded_active != expected_active:
        raise ValueError("Loaded active branch identities differ from the selected RFS2 route")
    if loaded_candidates != expected_candidates or len(loaded_candidates) > 1:
        raise ValueError("Loaded candidate identities differ or more than one candidate exists")
    if not model.experts:
        raise ValueError(
            f"No active fractal experts are available for language route {language!r}"
        )
    expected_loaded_active_parameters = sum(
        int(entry.get("parameter_count", 0))
        for entry in catalog
        if entry.get("status") == "active"
        and (
            language is None
            or entry.get("language_scope") is None
            or entry.get("language_scope") == language
        )
    )
    if model.active_parameter_count() != expected_loaded_active_parameters:
        raise ValueError("Loaded active parameter count differs from selected RFS2 experts")
    if include_candidate:
        expected_loaded_parameter_count = expected_loaded_active_parameters + sum(
            int(entry.get("parameter_count", 0))
            for entry in catalog
            if entry.get("status") == "candidate"
            and (
                language is None
                or entry.get("language_scope") is None
                or entry.get("language_scope") == language
            )
        )
        if model.parameter_count() != expected_loaded_parameter_count:
            raise ValueError("Loaded parameter count differs from selected RFS2 experts")
    result_metadata = dict(metadata)
    result_metadata["architecture"] = architecture
    result_metadata["loaded_language"] = language
    result_metadata["loaded_branch_ids"] = loaded_active + loaded_candidates
    result_metadata["parameter_count_loaded_active"] = expected_loaded_active_parameters
    return model, result_metadata, restored_momentum


__all__ = [
    "FractalExpert",
    "FractalExpertBatchStreamState",
    "FractalExpertStreamState",
    "FractalMomentum",
    "HELDynamicFractalModel",
    "expert_parameter_count",
    "load_elastic_rfs2",
    "save_model_revision",
]
