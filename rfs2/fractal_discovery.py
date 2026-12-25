"""Offline candidate discovery for RFS2 fractal weight representations.

This module does not write archives, mutate model tensors, or execute operators.
It emits analysis-only suggestions for a later encoder. Candidate sources must
precede targets in the input sequence, so suggested DOMAIN_REF edges are acyclic.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import math
from contextlib import redirect_stdout
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from pathlib import Path

from .family import _xor_block
from .format import DTYPE_SIZES
from .recursive_family import (
    _NP_DTYPE_BY_NAME,
    _iter_recursive_leaf_regions,
    _raw_from_safetensors_region,
    _validate_version_label as _validate_family_version_label,
)
from .w16_recursive_codec import _best_leaf, lowrank_patch_probe


Region = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class FractalBlock:
    """A bounded tensor region. The values array is referenced, never modified."""

    block_id: str
    values: np.ndarray = field(repr=False, compare=False)
    object_id: str = "model"
    version_id: str = "base"
    tensor_name: str = ""
    region: Region = ()
    group: str = ""
    dtype_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("block_id must be a non-empty string")
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ValueError("object_id must be a non-empty string")
        if not isinstance(self.version_id, str) or not self.version_id:
            raise ValueError("version_id must be a non-empty string")
        _validate_family_version_label(self.version_id)
        if not isinstance(self.tensor_name, str):
            raise TypeError("tensor_name must be a string")
        if not isinstance(self.group, str):
            raise TypeError("group must be a string")
        if any(len(value) > 1024 for value in (self.block_id, self.object_id, self.version_id)):
            raise ValueError("Block/object/version identifiers must not exceed 1024 characters")
        if len(self.tensor_name) > 1024 or len(self.group) > 1024:
            raise ValueError("Tensor/group names must not exceed 1024 characters")
        array = np.asarray(self.values)
        if array.ndim > 16:
            raise ValueError("Fractal blocks support ranks up to 16")
        if array.dtype.kind not in "fiub" or array.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"Unsupported discovery dtype: {array.dtype}")
        # Match the existing Recursive Family Writer: model bytes are canonical
        # little-endian before hashing, indexing or residual generation.
        needs_little_endian_copy = (
            array.dtype.itemsize > 1
            and (
                array.dtype.byteorder == ">"
                or (array.dtype.byteorder == "=" and sys.byteorder == "big")
            )
        )
        if needs_little_endian_copy:
            array = array.astype(array.dtype.newbyteorder("<"), copy=True)
        dtype_name = self.dtype_name or _dtype_name_from_array(array)
        expected_kind = {
            "BOOL": "b",
            "U8": "u", "I8": "i",
            "U16": "u", "I16": "i", "F16": "f", "BF16": "u",
            "U32": "u", "I32": "i", "F32": "f",
            "U64": "u", "I64": "i", "F64": "f",
        }
        if dtype_name not in DTYPE_SIZES:
            raise ValueError(f"Unsupported RFS2 dtype name: {dtype_name!r}")
        if (DTYPE_SIZES[dtype_name] != array.dtype.itemsize
                or expected_kind[dtype_name] != array.dtype.kind):
            raise ValueError(
                f"dtype_name {dtype_name} is incompatible with NumPy dtype {array.dtype}"
            )
        object.__setattr__(self, "dtype_name", dtype_name)
        object.__setattr__(self, "values", array)
        if not self.tensor_name:
            object.__setattr__(self, "tensor_name", self.block_id)
        if not self.group:
            object.__setattr__(self, "group", self.tensor_name)
        clean_region: list[tuple[int, int]] = []
        raw_region = self.region
        if not raw_region and array.ndim:
            raw_region = tuple((0, int(dim)) for dim in array.shape)
        for pair in raw_region:
            if len(pair) != 2:
                raise ValueError("Each region axis must be a (start, stop) pair")
            start, stop = pair
            if (isinstance(start, bool) or isinstance(stop, bool)
                    or not isinstance(start, int) or not isinstance(stop, int)
                    or start < 0 or stop < start):
                raise ValueError("Region bounds must be non-negative integer pairs")
            clean_region.append((start, stop))
        if clean_region and len(clean_region) != array.ndim:
            raise ValueError("Region rank must match block rank")
        if clean_region:
            extents = tuple(stop - start for start, stop in clean_region)
            if extents != tuple(array.shape):
                raise ValueError("Region extents must match block shape")
        object.__setattr__(self, "region", tuple(clean_region))

    def reference(self) -> dict[str, Any]:
        """Return logical identity; physical offsets are deliberately excluded."""
        return {
            "object_id": self.object_id,
            "version_id": self.version_id,
            "tensor_name": self.tensor_name,
            "region": [list(axis) for axis in self.region],
            "shape": [int(value) for value in self.values.shape],
            "block_id": self.block_id,
            "group": self.group,
            "dtype": self.dtype_name,
        }


@dataclass(frozen=True)
class DiscoveryConfig:
    """Deterministic and bounded discovery settings.

    max_relative_l2 is intentionally optional. Without a domain-approved error
    budget, approximate candidates remain unreviewed and encoder-ineligible.
    """

    max_blocks: int = 32768
    max_block_bytes: int = 16 * 1024 * 1024
    max_total_input_bytes: int = 1024 * 1024 * 1024
    max_approximate_block_bytes: int = 8 * 1024 * 1024
    fingerprint_samples: int = 128
    projection_bits: int = 64
    lsh_bands: int = 8
    band_bits: int = 8
    min_fingerprint_similarity: float = 0.65
    max_candidates_per_target: int = 24
    max_total_candidates: int = 100_000
    max_bucket_entries_per_target: int = 4096
    max_index_entries: int = 1_200_000
    max_pair_evaluations: int = 100_000
    max_pair_raw_bytes: int = 4 * 1024 * 1024 * 1024
    max_relative_l2: float | None = None
    compression_level: int = 6
    domain_ref_overhead_bytes: int = 96
    leaf_descriptor_bytes: int = 48
    allow_transpose: bool = True
    allow_approximate: bool = True
    include_non_saving: bool = False
    cross_group_search: bool = False
    seed: int = 20261225

    def __post_init__(self) -> None:
        positive = (
            "max_blocks", "max_block_bytes", "max_total_input_bytes",
            "max_approximate_block_bytes",
            "fingerprint_samples", "projection_bits", "lsh_bands", "band_bits",
            "max_candidates_per_target", "max_total_candidates",
            "max_bucket_entries_per_target", "max_index_entries",
            "max_pair_evaluations", "max_pair_raw_bytes",
            "domain_ref_overhead_bytes", "leaf_descriptor_bytes",
        )
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        hard_limits = {
            "max_blocks": 100_000,
            "max_block_bytes": 64 * 1024 * 1024,
            "max_total_input_bytes": 16 * 1024 * 1024 * 1024,
            "max_approximate_block_bytes": 64 * 1024 * 1024,
            "fingerprint_samples": 4096,
            "projection_bits": 256,
            "lsh_bands": 32,
            "band_bits": 16,
            "max_candidates_per_target": 4096,
            "max_total_candidates": 1_000_000,
            "max_bucket_entries_per_target": 100_000,
            "max_index_entries": 8_000_000,
            "max_pair_evaluations": 10_000_000,
            "max_pair_raw_bytes": 16 * 1024 * 1024 * 1024,
        }
        for name, upper in hard_limits.items():
            if getattr(self, name) > upper:
                raise ValueError(f"{name} exceeds hard limit {upper}")
        if self.projection_bits != self.lsh_bands * self.band_bits:
            raise ValueError("projection_bits must equal lsh_bands * band_bits")
        if (isinstance(self.min_fingerprint_similarity, bool)
                or not isinstance(self.min_fingerprint_similarity, (int, float))
                or not math.isfinite(float(self.min_fingerprint_similarity))
                or not 0.0 <= self.min_fingerprint_similarity <= 1.0):
            raise ValueError("min_fingerprint_similarity must be finite and in [0, 1]")
        if self.max_relative_l2 is not None:
            if (isinstance(self.max_relative_l2, bool)
                    or not isinstance(self.max_relative_l2, (int, float))
                    or not math.isfinite(float(self.max_relative_l2))
                    or self.max_relative_l2 < 0):
                raise ValueError("max_relative_l2 must be finite and non-negative, or None")
        if (isinstance(self.compression_level, bool)
                or not isinstance(self.compression_level, int)
                or not 0 <= self.compression_level <= 9):
            raise ValueError("compression_level must be an integer in [0, 9]")
        if (isinstance(self.seed, bool) or not isinstance(self.seed, int)
                or not 0 <= self.seed <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError("seed must be an unsigned 64-bit integer")
        for flag_name in ("allow_transpose", "allow_approximate", "include_non_saving", "cross_group_search"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be a boolean")
        if self.domain_ref_overhead_bytes > 1024 * 1024:
            raise ValueError("domain_ref_overhead_bytes exceeds 1 MiB hard limit")
        if self.leaf_descriptor_bytes > 1024 * 1024:
            raise ValueError("leaf_descriptor_bytes exceeds 1 MiB hard limit")


@dataclass(frozen=True)
class _Variant:
    source_index: int
    block: FractalBlock
    transform: str
    values: np.ndarray
    shape: tuple[int, ...]
    dtype_key: str
    raw_sha256: str
    signature: int | None


def _dtype_name_from_array(values: np.ndarray) -> str:
    dtype = np.dtype(values.dtype)
    mapping = {
        ("b", 1): "BOOL",
        ("u", 1): "U8", ("i", 1): "I8",
        ("u", 2): "U16", ("i", 2): "I16", ("f", 2): "F16",
        ("u", 4): "U32", ("i", 4): "I32", ("f", 4): "F32",
        ("u", 8): "U64", ("i", 8): "I64", ("f", 8): "F64",
    }
    try:
        return mapping[(dtype.kind, dtype.itemsize)]
    except KeyError as exc:
        raise TypeError(f"Unsupported discovery dtype: {dtype}") from exc


def _raw_bytes(values: np.ndarray) -> bytes:
    contiguous = np.ascontiguousarray(values)
    return memoryview(contiguous).cast("B").tobytes()


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _logical_block_id(
    object_id: str,
    version_id: str,
    tensor_name: str,
    region: Region,
) -> str:
    """Hash a canonical logical identity so arbitrary tensor names cannot collide."""
    identity = json.dumps(
        [
            object_id,
            version_id,
            tensor_name,
            [list(axis) for axis in region],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return "rfs-block-" + hashlib.sha256(identity).hexdigest()


def _compress_size(raw: bytes, level: int) -> int:
    if not raw:
        return 0
    return min(len(raw), len(zlib.compress(raw, level)))


def _leaf_codec_estimate(
    raw: bytes,
    shape: tuple[int, ...],
    itemsize: int,
    config: DiscoveryConfig,
) -> tuple[int, int, int]:
    """Estimate payload and descriptor using the current W16 best-leaf codec."""
    encoded, descriptor = _best_leaf(
        raw, shape, itemsize, config.compression_level
    )
    descriptor_bytes = (
        config.leaf_descriptor_bytes
        + len(json.dumps(
            descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8"))
    )
    return len(encoded) + descriptor_bytes, len(encoded), descriptor_bytes


def _source_variants(block: FractalBlock, allow_transpose: bool) -> Iterator[tuple[str, np.ndarray]]:
    yield "identity", block.values
    if allow_transpose and block.values.ndim == 2:
        # Square matrices also need a transpose candidate; shape equality does
        # not imply that the transposed bytes equal the original bytes.
        yield "transpose", block.values.T


def _make_projection_matrix(config: DiscoveryConfig) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    return rng.choice(
        np.asarray([-1.0, 1.0], dtype=np.float64),
        size=(config.projection_bits, config.fingerprint_samples),
    )


def _fingerprint(
    values: np.ndarray,
    config: DiscoveryConfig,
    projections: np.ndarray,
) -> int | None:
    if values.dtype.kind not in "fiub" or values.size == 0:
        return None
    flat = values.reshape(-1)
    indices = np.linspace(
        0, flat.size - 1, num=config.fingerprint_samples, dtype=np.int64
    )
    sample = flat[indices].astype(np.float64, copy=False)
    if not np.isfinite(sample).all():
        return None
    centered = sample - float(np.mean(sample))
    rms = float(np.sqrt(np.mean(centered * centered)))
    if rms > np.finfo(np.float64).eps:
        centered = centered / rms
    else:
        centered = np.zeros_like(centered)
    scores = projections @ centered
    signature = 0
    for bit, score in enumerate(scores):
        if float(score) >= 0.0:
            signature |= 1 << bit
    return signature


def _hamming_similarity(left: int, right: int, bits: int) -> float:
    return 1.0 - bin(left ^ right).count("1") / float(bits)


def _reference_size(block: FractalBlock, config: DiscoveryConfig) -> int:
    encoded = json.dumps(
        block.reference(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return config.domain_ref_overhead_bytes + len(encoded)


def _metrics(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    rec = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    error = rec - ref
    ref_norm = float(np.linalg.norm(ref))
    error_norm = float(np.linalg.norm(error))
    rec_norm = float(np.linalg.norm(rec))
    denom = max(ref_norm, np.finfo(np.float64).eps)
    cosine_denom = max(ref_norm * rec_norm, np.finfo(np.float64).eps)
    cosine = 1.0 if ref_norm == 0.0 and rec_norm == 0.0 else float(
        np.dot(ref, rec) / cosine_denom
    )
    return {
        "relative_l2": error_norm / denom,
        "max_abs_error": float(np.max(np.abs(error))) if error.size else 0.0,
        "rmse": float(np.sqrt(np.mean(error * error))) if error.size else 0.0,
        "cosine_similarity": cosine if error.size else 1.0,
    }


def _affine_fit(source: np.ndarray, target: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit target ~= alpha * source + bias in float64 analysis precision."""
    x = source.astype(np.float64, copy=False).reshape(-1)
    y = target.astype(np.float64, copy=False).reshape(-1)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    centered_x = x - x_mean
    denominator = float(np.dot(centered_x, centered_x))
    if denominator <= np.finfo(np.float64).eps:
        alpha = 1.0
        bias = float(np.mean(y - x))
    else:
        alpha = float(np.dot(centered_x, y - y_mean) / denominator)
        bias = y_mean - alpha * x_mean
    return alpha, bias, y - (alpha * x + bias)


def _quantized_residual_options(
    residual: np.ndarray,
    target: np.ndarray,
    alpha: float,
    bias: float,
    source: np.ndarray,
    config: DiscoveryConfig,
) -> list[dict[str, Any]]:
    """Estimate FP16 and symmetric INT8 residuals; do not write payloads."""
    options: list[dict[str, Any]] = []
    # The affine fitter returns a flattened residual; use the same one-dimensional
    # shape for the reconstructed base and target when adding quantized residuals.
    base = (alpha * source.astype(np.float64, copy=False) + bias).reshape(-1)
    reference = target.astype(np.float64, copy=False).reshape(-1)

    residual_fp16 = residual.astype(np.float16)
    if np.isfinite(residual_fp16).all():
        fp16_metrics = _metrics(reference, base + residual_fp16.astype(np.float64))
        fp16_raw = memoryview(np.ascontiguousarray(residual_fp16)).cast("B").tobytes()
        fp16_nnz = int(np.count_nonzero(residual_fp16))
        fp16_sparse_bytes = (
            fp16_nnz * (target.ndim * 4 + np.dtype(np.float16).itemsize)
            + target.ndim * 8
        )
        options.append({
            "residual_format": "fp16",
            "payload_bytes": _compress_size(fp16_raw, config.compression_level),
            "metadata_bytes": 8,
            "residual_nonzero_count": fp16_nnz,
            "residual_element_count": int(residual_fp16.size),
            "residual_nonzero_fraction": (
                fp16_nnz / float(residual_fp16.size) if residual_fp16.size else 0.0
            ),
            "estimated_sparse_coo_bytes": fp16_sparse_bytes,
            "relative_l2": fp16_metrics["relative_l2"],
            "max_abs_error": fp16_metrics["max_abs_error"],
            "rmse": fp16_metrics["rmse"],
            "cosine_similarity": fp16_metrics["cosine_similarity"],
            "quantization_scale": None,
            "raw_residual_bytes": int(residual_fp16.nbytes),
        })

    max_abs = float(np.max(np.abs(residual))) if residual.size else 0.0
    scale = max(max_abs / 127.0, float(np.finfo(np.float64).tiny)) if max_abs > 0.0 else 1.0
    quantized = np.clip(np.rint(residual / scale), -127, 127).astype(np.int8)
    int8_metrics = _metrics(
        reference, base + quantized.astype(np.float64) * scale
    )
    int8_raw = memoryview(np.ascontiguousarray(quantized)).cast("B").tobytes()
    int8_nnz = int(np.count_nonzero(quantized))
    int8_sparse_bytes = (
        int8_nnz * (target.ndim * 4 + np.dtype(np.int8).itemsize)
        + target.ndim * 8
    )
    options.append({
        "residual_format": "int8_symmetric",
        "payload_bytes": _compress_size(int8_raw, config.compression_level),
        "metadata_bytes": 4,
        "residual_nonzero_count": int8_nnz,
        "residual_element_count": int(quantized.size),
        "residual_nonzero_fraction": (
            int8_nnz / float(quantized.size) if quantized.size else 0.0
        ),
        "estimated_sparse_coo_bytes": int8_sparse_bytes,
        "relative_l2": int8_metrics["relative_l2"],
        "max_abs_error": int8_metrics["max_abs_error"],
        "rmse": int8_metrics["rmse"],
        "cosine_similarity": int8_metrics["cosine_similarity"],
        "quantization_scale": scale,
        "raw_residual_bytes": int(quantized.nbytes),
    })

    finite_options: list[dict[str, Any]] = []
    metric_fields = (
        "relative_l2", "max_abs_error", "rmse", "cosine_similarity"
    )
    for option in options:
        if not all(math.isfinite(float(option[field])) for field in metric_fields):
            continue
        if option.get("quantization_scale") is not None and not math.isfinite(
            float(option["quantization_scale"])
        ):
            continue
        option["error_budget"] = config.max_relative_l2
        if config.max_relative_l2 is None:
            option["quality_gate"] = "UNREVIEWED_ERROR_BUDGET"
        elif option["relative_l2"] <= config.max_relative_l2:
            option["quality_gate"] = "WITHIN_DISCOVERY_BUDGET"
        else:
            option["quality_gate"] = "EXCEEDS_DISCOVERY_BUDGET"
        option["quality_approved"] = (
            config.max_relative_l2 is not None
            and option["relative_l2"] <= config.max_relative_l2
        )
        finite_options.append(option)
    return finite_options


def _make_candidate(
    *,
    target: FractalBlock,
    source: FractalBlock,
    target_index: int,
    source_index: int,
    transform: str,
    mode: str,
    baseline_bytes: int,
    reference_bytes: int,
    residual_payload_bytes: int,
    residual_metadata_bytes: int,
    baseline_payload_bytes: int,
    baseline_metadata_bytes: int,
    estimated_error: Mapping[str, Any],
    fingerprint_similarity: float | None,
    config: DiscoveryConfig,
    residual_format: str,
    alpha: float | None = None,
    bias: float | None = None,
    quantization_scale: float | None = None,
    quality_gate: str = "EXACT",
    quality_approved: bool = True,
) -> dict[str, Any]:
    transform_bytes = 8 if transform != "identity" else 0
    coefficient_bytes = 16 if alpha is not None else 0
    estimated_total = (
        reference_bytes + transform_bytes + coefficient_bytes
        + residual_metadata_bytes + residual_payload_bytes
    )
    savings = baseline_bytes - estimated_total
    # F2 is analysis-only. Only exact lossless references/residuals may be
    # marked for the future exact encoder; controlled-loss profiles remain
    # diagnostics even when a caller supplies a discovery error budget.
    eligible = mode == "LOSSLESS_DOMAIN_REF" and savings > 0
    if not config.include_non_saving and savings <= 0:
        eligible = False
    return {
        "target": target.reference(),
        "source": source.reference(),
        "source_variant_shape": [
            int(value) for value in (
                source.values.T.shape if transform == "transpose" else source.values.shape
            )
        ],
        "source_dependency_count": 1,
        "source_variant_raw_bytes": int(source.values.nbytes),
        "target_order": target_index,
        "source_order": source_index,
        "mode": mode,
        "transform": transform,
        "residual_format": residual_format,
        "alpha": alpha,
        "bias": bias,
        "quantization_scale": quantization_scale,
        "fingerprint_similarity": fingerprint_similarity,
        "baseline_estimated_bytes": baseline_bytes,
        "baseline_leaf_payload_estimated_bytes": baseline_payload_bytes,
        "baseline_leaf_metadata_estimated_bytes": baseline_metadata_bytes,
        "reference_metadata_bytes": reference_bytes,
        "transform_metadata_bytes": transform_bytes,
        "coefficient_bytes": coefficient_bytes,
        "residual_metadata_bytes": residual_metadata_bytes,
        "residual_payload_estimated_bytes": residual_payload_bytes,
        "candidate_estimated_bytes": estimated_total,
        "estimated_savings_bytes": savings,
        "estimated_savings_ratio": savings / baseline_bytes if baseline_bytes else 0.0,
        "relative_l2_error": float(estimated_error.get("relative_l2", 0.0)),
        "max_abs_error": float(estimated_error.get("max_abs_error", 0.0)),
        "rmse": float(estimated_error.get("rmse", 0.0)),
        "cosine_similarity": float(estimated_error.get("cosine_similarity", 1.0)),
        "quality_gate": quality_gate,
        "quality_approved": bool(quality_approved),
        "eligible_for_encoder": bool(eligible),
        "compute_note": (
            "DOMAIN_REF does not by itself reduce FLOPs. Native compute requires "
            "a structured operator and an independently defined compute contract."
        ),
    }


class FractalPatternDiscoverer:
    """Find bounded, topologically safe source candidates for tensor blocks."""

    def __init__(self, config: DiscoveryConfig | None = None) -> None:
        self.config = config or DiscoveryConfig()

    def discover(self, blocks: Iterable[FractalBlock]) -> dict[str, Any]:
        config = self.config
        block_list: list[FractalBlock] = []
        total_raw_bytes = 0
        input_truncated_reason: str | None = None
        block_iterator = iter(blocks)
        try:
            for block in block_iterator:
                if len(block_list) >= config.max_blocks:
                    input_truncated_reason = "max_blocks"
                    break
                if not isinstance(block, FractalBlock):
                    raise TypeError("Discovery input items must be FractalBlock instances")
                raw_size = int(block.values.nbytes)
                if raw_size <= 0:
                    raise ValueError(f"Empty block is not supported: {block.block_id}")
                if raw_size > config.max_block_bytes:
                    raise ValueError(
                        f"Block {block.block_id} exceeds max_block_bytes="
                        f"{config.max_block_bytes}"
                    )
                if total_raw_bytes + raw_size > config.max_total_input_bytes:
                    input_truncated_reason = "max_total_input_bytes"
                    break
                block_list.append(block)
                total_raw_bytes += raw_size
        finally:
            close_iterator = getattr(block_iterator, "close", None)
            if callable(close_iterator):
                close_iterator()

        block_ids = [block.block_id for block in block_list]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("block_id values must be unique within one discovery pass")

        projections = _make_projection_matrix(config)
        exact_index: dict[
            tuple[str, str, str, tuple[int, ...], str], list[_Variant]
        ] = defaultdict(list)
        lsh_index: dict[
            tuple[str, str, str, tuple[int, ...], int, int], list[_Variant]
        ] = defaultdict(list)
        candidates: list[dict[str, Any]] = []
        pair_evaluations = 0
        pair_raw_bytes = 0
        index_entries = 0
        exact_index_entries_scanned = 0
        exact_byte_matches = 0
        shortlist_entries_unique = 0
        lossless_count = 0
        controlled_loss_count = 0
        search_truncated = input_truncated_reason is not None
        mask = (1 << config.projection_bits) - 1
        band_mask = (1 << config.band_bits) - 1

        for target_index, target in enumerate(block_list):
            target_raw = _raw_bytes(target.values)
            target_shape = tuple(int(dim) for dim in target.values.shape)
            baseline_bytes, baseline_payload_bytes, baseline_descriptor_bytes = (
                _leaf_codec_estimate(
                    target_raw,
                    target_shape,
                    int(target.values.dtype.itemsize),
                    config,
                )
            )
            dtype_key = str(target.dtype_name)
            pool_key = "*" if config.cross_group_search else target.group
            target_digest = _sha256(target_raw)
            reference_cache: dict[str, int] = {}
            target_candidates_emitted = 0

            # Direct byte-exact matches, including a reversible transpose.
            exact_bucket = exact_index.get(
                (target.object_id, pool_key, dtype_key, target_shape, target_digest), []
            )
            remaining_exact_bytes = max(0, config.max_pair_raw_bytes - pair_raw_bytes)
            exact_checks_by_bytes = remaining_exact_bytes // max(1, 2 * len(target_raw))
            exact_checks_by_count = max(0, config.max_pair_evaluations - pair_evaluations)
            exact_scan_count = min(
                len(exact_bucket),
                config.max_bucket_entries_per_target,
                exact_checks_by_bytes,
                exact_checks_by_count,
            )
            if len(exact_bucket) > exact_scan_count:
                search_truncated = True
            pair_evaluations += exact_scan_count
            exact_index_entries_scanned += exact_scan_count
            pair_raw_bytes += exact_scan_count * 2 * len(target_raw)
            exact_matches = [
                entry for entry in exact_bucket[:exact_scan_count]
                if _raw_bytes(entry.values) == target_raw
            ]
            exact_byte_matches += len(exact_matches)
            exact_matches.sort(key=lambda entry: (entry.source_index, entry.transform))
            exact_match_keys = {
                (entry.source_index, entry.transform) for entry in exact_matches
            }
            remaining_exact_slots = config.max_candidates_per_target - target_candidates_emitted
            if len(exact_matches) > remaining_exact_slots:
                search_truncated = True
            for entry in exact_matches[:remaining_exact_slots]:
                if len(candidates) >= config.max_total_candidates:
                    search_truncated = True
                    break
                reference_bytes = reference_cache.get(entry.block.block_id)
                if reference_bytes is None:
                    reference_bytes = _reference_size(entry.block, config)
                    reference_cache[entry.block.block_id] = reference_bytes
                candidate = _make_candidate(
                    target=target,
                    source=entry.block,
                    target_index=target_index,
                    source_index=entry.source_index,
                    transform=entry.transform,
                    mode="LOSSLESS_DOMAIN_REF",
                    baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=reference_bytes,
                    residual_payload_bytes=0,
                    residual_metadata_bytes=0,
                    estimated_error={
                        "relative_l2": 0.0,
                        "max_abs_error": 0.0,
                        "rmse": 0.0,
                        "cosine_similarity": 1.0,
                    },
                    fingerprint_similarity=1.0,
                    config=config,
                    residual_format="none",
                )
                candidate["exact_byte_match"] = True
                candidate["raw_residual_bytes"] = 0
                candidate["residual_raw_sha256"] = None
                candidate["target_raw_sha256"] = target_digest
                candidate["source_variant_sha256"] = entry.raw_sha256
                candidate["quality_gate"] = "BYTE_EXACT"
                candidate["quality_approved"] = True
                candidate["eligible_for_encoder"] = candidate["estimated_savings_bytes"] > 0
                if candidate["eligible_for_encoder"] or config.include_non_saving:
                    candidates.append(candidate)
                    lossless_count += 1
                    target_candidates_emitted += 1

            if len(candidates) >= config.max_total_candidates:
                search_truncated = True
                break

            # LSH query is made for both positive and negative affine correlation.
            target_signature = _fingerprint(target.values, config, projections)
            shortlisted: dict[tuple[int, str], tuple[_Variant, float]] = {}
            if target_signature is not None:
                # The LSH shortlist is also used for LOSSLESS XOR-residual
                # candidates; allow_approximate controls only numeric probes.
                # Each source variant is indexed under both its own signature
                # and its bitwise complement. Querying the target signature once
                # therefore covers positive and negative correlations without
                # charging the same bucket entries twice against the scan budget.
                bucket_entries_seen = 0
                stop_shortlist = False
                query_signature = target_signature
                for band in range(config.lsh_bands):
                    if stop_shortlist:
                        break
                    shift = band * config.band_bits
                    band_value = (query_signature >> shift) & band_mask
                    bucket = (
                        target.object_id, pool_key, dtype_key, target_shape, band, band_value
                    )
                    for entry in lsh_index.get(bucket, ()):
                        if bucket_entries_seen >= config.max_bucket_entries_per_target:
                            search_truncated = True
                            stop_shortlist = True
                            break
                        bucket_entries_seen += 1
                        key = (entry.source_index, entry.transform)
                        similarity = max(
                            _hamming_similarity(
                                target_signature, int(entry.signature), config.projection_bits
                            ),
                            _hamming_similarity(
                                (~target_signature) & mask,
                                int(entry.signature), config.projection_bits
                            ),
                        )
                        previous = shortlisted.get(key)
                        if previous is None or similarity > previous[1]:
                            shortlisted[key] = (entry, similarity)

            shortlist_entries_unique += len(shortlisted)
            ranked = sorted(
                (
                    item for key, item in shortlisted.items()
                    if key not in exact_match_keys
                ),
                key=lambda item: (-item[1], item[0].source_index, item[0].transform),
            )
            ranked = [
                item for item in ranked
                if item[1] >= config.min_fingerprint_similarity
            ]
            remaining_ranked_slots = config.max_candidates_per_target - target_candidates_emitted
            if len(ranked) > remaining_ranked_slots:
                search_truncated = True
                ranked = ranked[:remaining_ranked_slots]

            for entry, similarity in ranked:
                if len(candidates) >= config.max_total_candidates:
                    search_truncated = True
                    break
                if target_candidates_emitted >= config.max_candidates_per_target:
                    search_truncated = True
                    break
                if pair_evaluations >= config.max_pair_evaluations:
                    search_truncated = True
                    break
                pair_cost_bytes = 2 * len(target_raw)
                if pair_raw_bytes + pair_cost_bytes > config.max_pair_raw_bytes:
                    search_truncated = True
                    break
                pair_evaluations += 1
                pair_raw_bytes += pair_cost_bytes
                source_values = entry.values
                if (tuple(source_values.shape) != target_shape
                        or entry.dtype_key != dtype_key):
                    continue
                source_raw = _raw_bytes(source_values)
                if source_raw == target_raw:
                    continue

                reference_bytes = reference_cache.get(entry.block.block_id)
                if reference_bytes is None:
                    reference_bytes = _reference_size(entry.block, config)
                    reference_cache[entry.block.block_id] = reference_bytes
                xor_delta = _xor_block(np, source_raw, target_raw)
                _, xor_payload, xor_descriptor = _leaf_codec_estimate(
                    xor_delta,
                    target_shape,
                    int(target.values.dtype.itemsize),
                    config,
                )
                exact_candidate = _make_candidate(
                    target=target,
                    source=entry.block,
                    target_index=target_index,
                    source_index=entry.source_index,
                    transform=entry.transform,
                    mode="LOSSLESS_DOMAIN_REF",
                    baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=reference_bytes,
                    residual_payload_bytes=xor_payload,
                    residual_metadata_bytes=xor_descriptor,
                    estimated_error={
                        "relative_l2": 0.0,
                        "max_abs_error": 0.0,
                        "rmse": 0.0,
                        "cosine_similarity": 1.0,
                    },
                    fingerprint_similarity=similarity,
                    config=config,
                    residual_format="exact_xor",
                )
                exact_candidate["exact_byte_match"] = False
                exact_candidate["raw_residual_bytes"] = len(xor_delta)
                exact_candidate["residual_raw_sha256"] = _sha256(xor_delta)
                exact_candidate["target_raw_sha256"] = target_digest
                exact_candidate["source_variant_sha256"] = entry.raw_sha256
                exact_candidate["quality_gate"] = "BYTE_EXACT"
                exact_candidate["quality_approved"] = True
                exact_candidate["eligible_for_encoder"] = (
                    exact_candidate["estimated_savings_bytes"] > 0
                )
                if exact_candidate["eligible_for_encoder"] or config.include_non_saving:
                    candidates.append(exact_candidate)
                    lossless_count += 1
                    target_candidates_emitted += 1

                # Controlled-loss probes use floating blocks only and have a
                # separate working-set bound from exact byte comparison.
                if (not config.allow_approximate
                        or target.values.dtype.kind != "f"
                        or target.values.nbytes > config.max_approximate_block_bytes
                        or source_values.nbytes > config.max_approximate_block_bytes):
                    continue
                source_float = source_values.astype(np.float64, copy=False)
                target_float = target.values.astype(np.float64, copy=False)
                if not (np.isfinite(source_float).all() and np.isfinite(target_float).all()):
                    continue
                alpha, bias, residual = _affine_fit(source_values, target.values)
                if (not math.isfinite(alpha) or not math.isfinite(bias)
                        or not np.isfinite(residual).all()):
                    continue
                options = _quantized_residual_options(
                    residual, target.values, alpha, bias, source_values, config
                )
                for option in options:
                    if len(candidates) >= config.max_total_candidates:
                        search_truncated = True
                        break
                    if target_candidates_emitted >= config.max_candidates_per_target:
                        search_truncated = True
                        break
                    candidate = _make_candidate(
                        target=target,
                        source=entry.block,
                        target_index=target_index,
                        source_index=entry.source_index,
                        transform=entry.transform,
                        mode="CONTROLLED_LOSS_AFFINE",
                        baseline_bytes=baseline_bytes,
                        baseline_payload_bytes=baseline_payload_bytes,
                        baseline_metadata_bytes=baseline_descriptor_bytes,
                        reference_bytes=reference_bytes,
                        residual_payload_bytes=int(option["payload_bytes"]),
                        residual_metadata_bytes=int(option["metadata_bytes"]),
                        estimated_error=option,
                        fingerprint_similarity=similarity,
                        config=config,
                        residual_format=str(option["residual_format"]),
                        alpha=alpha,
                        bias=bias,
                        quantization_scale=option["quantization_scale"],
                        quality_gate=str(option["quality_gate"]),
                        quality_approved=bool(option["quality_approved"]),
                    )
                    candidate["exact_byte_match"] = False
                    candidate["target_raw_sha256"] = target_digest
                    candidate["source_variant_sha256"] = entry.raw_sha256
                    candidate["raw_residual_bytes"] = int(option["raw_residual_bytes"])
                    candidate["residual_nonzero_count"] = int(
                        option["residual_nonzero_count"]
                    )
                    candidate["residual_element_count"] = int(
                        option["residual_element_count"]
                    )
                    candidate["residual_nonzero_fraction"] = float(
                        option["residual_nonzero_fraction"]
                    )
                    candidate["estimated_sparse_coo_bytes"] = int(
                        option["estimated_sparse_coo_bytes"]
                    )
                    candidate["error_budget"] = option["error_budget"]
                    # Keep positive-storage-saving probes visible even when
                    # the quality budget is not yet set or the probe exceeds it.
                    if (candidate["estimated_savings_bytes"] > 0
                            or config.include_non_saving):
                        candidates.append(candidate)
                        controlled_loss_count += 1
                        target_candidates_emitted += 1

            if len(candidates) >= config.max_total_candidates:
                search_truncated = True
                break

            # Only now is the current block indexed as a future source. This
            # enforces source_order < target_order for every discovered edge.
            seen_variant_keys: set[tuple[tuple[int, ...], str]] = set()
            prepared_entries: list[_Variant] = []
            for transform, values in _source_variants(target, config.allow_transpose):
                shape = tuple(int(dim) for dim in values.shape)
                raw = _raw_bytes(values)
                digest = _sha256(raw)
                variant_key = (shape, digest)
                if variant_key in seen_variant_keys:
                    continue
                seen_variant_keys.add(variant_key)
                signature = _fingerprint(values, config, projections)
                prepared_entries.append(
                    _Variant(
                        source_index=target_index,
                        block=target,
                        transform=transform,
                        values=values,
                        shape=shape,
                        dtype_key=str(target.dtype_name),
                        raw_sha256=digest,
                        signature=signature,
                    )
                )

            required_index_entries = sum(
                1 + (2 * config.lsh_bands if entry.signature is not None else 0)
                for entry in prepared_entries
            )
            if index_entries + required_index_entries > config.max_index_entries:
                search_truncated = True
                break

            entry_pool_key = "*" if config.cross_group_search else target.group
            for entry in prepared_entries:
                exact_index[
                    (
                        target.object_id, entry_pool_key, entry.dtype_key,
                        entry.shape, entry.raw_sha256,
                    )
                ].append(entry)
                index_entries += 1
                if entry.signature is not None:
                    for signature_value in (entry.signature, (~entry.signature) & mask):
                        for band in range(config.lsh_bands):
                            shift = band * config.band_bits
                            band_value = (signature_value >> shift) & band_mask
                            lsh_index[
                                (
                                    target.object_id, entry_pool_key, entry.dtype_key,
                                    entry.shape, band, band_value,
                                )
                            ].append(entry)
                            index_entries += 1

        candidates.sort(
            key=lambda item: (
                item["target"]["block_id"],
                not item["eligible_for_encoder"],
                item["candidate_estimated_bytes"],
                item["relative_l2_error"],
                -item["estimated_savings_bytes"],
                item["source_order"],
            )
        )
        counts_by_mode: dict[str, int] = defaultdict(int)
        eligible_count = 0
        for item in candidates:
            counts_by_mode[item["mode"]] += 1
            if item["eligible_for_encoder"]:
                eligible_count += 1

        return {
            "format": "RFS2-FRACTAL-DISCOVERY",
            "version": 1,
            "status": "ANALYSIS_ONLY",
            "candidate_generation": "deterministic_simhash_lsh_plus_exact_digest",
            "source_order_policy": (
                "Only earlier input blocks may be sources; suggested DOMAIN_REF edges "
                "are topologically ordered."
            ),
            "config": {
                "max_blocks": config.max_blocks,
                "max_block_bytes": config.max_block_bytes,
                "max_total_input_bytes": config.max_total_input_bytes,
                "max_approximate_block_bytes": config.max_approximate_block_bytes,
                "fingerprint_samples": config.fingerprint_samples,
                "projection_bits": config.projection_bits,
                "lsh_bands": config.lsh_bands,
                "band_bits": config.band_bits,
                "min_fingerprint_similarity": config.min_fingerprint_similarity,
                "max_candidates_per_target": config.max_candidates_per_target,
                "max_total_candidates": config.max_total_candidates,
                "max_bucket_entries_per_target": config.max_bucket_entries_per_target,
                "max_index_entries": config.max_index_entries,
                "max_pair_evaluations": config.max_pair_evaluations,
                "max_pair_raw_bytes": config.max_pair_raw_bytes,
                "max_relative_l2": config.max_relative_l2,
                "compression_level": config.compression_level,
                "baseline_leaf_codec": "rfs2.w16_recursive_codec._best_leaf",
                "domain_ref_overhead_bytes": config.domain_ref_overhead_bytes,
                "leaf_descriptor_bytes": config.leaf_descriptor_bytes,
                "allow_transpose": config.allow_transpose,
                "allow_approximate": config.allow_approximate,
                "include_non_saving": config.include_non_saving,
                "cross_group_search": config.cross_group_search,
                "cross_object_search": False,
                "group_scope": (
                    "all groups within the same object_id"
                    if config.cross_group_search
                    else "same object_id and exact group label"
                ),
                "seed": config.seed,
            },
            "summary": {
                "block_count": len(block_list),
                "object_count": len({block.object_id for block in block_list}),
                "version_count": len({
                    (block.object_id, block.version_id) for block in block_list
                }),
                "tensor_count": len({
                    (block.object_id, block.version_id, block.tensor_name)
                    for block in block_list
                }),
                "group_count": len({
                    (block.object_id, block.group) for block in block_list
                }),
                "total_input_raw_bytes": total_raw_bytes,
                "retained_input_bytes_upper_bound": total_raw_bytes,
                "input_truncated": input_truncated_reason is not None,
                "input_truncated_reason": input_truncated_reason,
                "candidate_count": len(candidates),
                "eligible_candidate_count": eligible_count,
                "lossless_candidate_count": lossless_count,
                "controlled_loss_candidate_count": controlled_loss_count,
                "index_entries": index_entries,
                "max_index_entries": config.max_index_entries,
                "exact_index_entries_scanned": exact_index_entries_scanned,
                "exact_byte_matches": exact_byte_matches,
                "shortlist_entries_unique": shortlist_entries_unique,
                "pair_evaluations": pair_evaluations,
                "pair_raw_bytes_processed_estimate": pair_raw_bytes,
                "search_truncated": search_truncated,
                "candidate_counts_by_mode": dict(counts_by_mode),
            },
            "candidates": candidates,
            "limitations": [
                "Discovery suggestions are not an encoded graph and must be revalidated by the encoder.",
                "Input block ordering is a topological source policy; sources must precede targets.",
                "Controlled-loss candidates always remain encoder-ineligible in F2; max_relative_l2 controls only their diagnostic quality gate.",
                "Exact leaf and XOR residual sizes use the current W16 best-leaf helper; approximate FP16/INT8 residuals use zlib estimates, and full archive/index overhead remains estimated.",
                "Sparse residual density and estimated COO bytes are diagnostics only; no sparse payload is encoded.",
                "The Discovery API does not invoke W16.0 lowrank_patch_probe; the CLI optionally invokes the existing probe when --lowrank-tensor is supplied.",
                "A DOMAIN_REF relation does not by itself reduce matrix FLOPs or inference latency.",
                "Fingerprint search is approximate and may miss candidates; configured limits are reported.",
                "All discovery source blocks remain addressable until the pass completes; max_total_input_bytes bounds this retained input, not process RSS.",
            ],
        }


def discover_fractal_patterns(
    blocks: Iterable[FractalBlock],
    config: DiscoveryConfig | None = None,
) -> dict[str, Any]:
    """Convenience wrapper returning a JSON-serializable discovery report."""
    return FractalPatternDiscoverer(config).discover(blocks)


def _fixed_region_bounds(
    shape: Sequence[int],
    tile_shape: Sequence[int],
) -> Iterator[Region]:
    clean_shape = tuple(int(value) for value in shape)
    clean_tile = tuple(tile_shape)
    if len(clean_shape) != len(clean_tile):
        raise ValueError("block_shape rank must match tensor rank")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in clean_tile):
        raise ValueError("block_shape dimensions must be positive integers")
    if any(value <= 0 for value in clean_shape):
        return
    grid_shape = tuple(
        (dim + tile - 1) // tile
        for dim, tile in zip(clean_shape, clean_tile)
    )
    for grid_index in np.ndindex(*grid_shape):
        bounds: list[tuple[int, int]] = []
        for index, tile, dim in zip(grid_index, clean_tile, clean_shape):
            start = int(index) * tile
            bounds.append((start, min(start + tile, dim)))
        yield tuple(bounds)


def iter_tensor_blocks(
    tensors: Mapping[str, np.ndarray],
    *,
    object_id: str,
    version_id: str,
    block_shape: int | Sequence[int] | None = None,
    leaf_bytes: int = 1024 * 1024,
    max_block_bytes: int = 16 * 1024 * 1024,
    group: str = "",
    groups: Mapping[str, str] | None = None,
    dtype_names: Mapping[str, str] | None = None,
) -> Iterator[FractalBlock]:
    """Yield tensor regions using the existing RFSRF1 recursive leaf partition.

    An explicit block_shape is available for controlled experiments. The
    default follows RFSRecursiveFamilyWriter's longest-axis, leaf_bytes split.
    Array slices are views; discovery retains source blocks until the pass ends.
    """
    if not isinstance(object_id, str) or not object_id or len(object_id) > 1024:
        raise ValueError("object_id must be a non-empty string up to 1024 characters")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("version_id must be a non-empty string")
    _validate_family_version_label(version_id)
    if (isinstance(leaf_bytes, bool) or not isinstance(leaf_bytes, int)
            or leaf_bytes <= 0):
        raise ValueError("leaf_bytes must be a positive integer")
    if (isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int)
            or max_block_bytes <= 0 or leaf_bytes > max_block_bytes):
        raise ValueError("max_block_bytes must be positive and >= leaf_bytes")
    if isinstance(block_shape, bool):
        raise ValueError("block_shape must be a positive integer, sequence or None")
    if isinstance(block_shape, int) and block_shape <= 0:
        raise ValueError("block_shape must be positive")

    for tensor_name, tensor_value in tensors.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError("Tensor names must be non-empty strings")
        array = np.asarray(tensor_value)
        dtype_name = (dtype_names or {}).get(tensor_name) or _dtype_name_from_array(array)
        if array.dtype.kind not in "fiub" or array.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"Unsupported tensor dtype for {tensor_name}: {array.dtype}")
        if dtype_name not in DTYPE_SIZES or DTYPE_SIZES[dtype_name] != array.dtype.itemsize:
            raise ValueError(f"Invalid RFS2 dtype mapping for tensor {tensor_name!r}")
        if array.ndim > 16:
            raise ValueError(f"Tensor {tensor_name!r} rank exceeds 16")
        if array.ndim and any(int(dim) <= 0 for dim in array.shape):
            continue

        if block_shape is None:
            regions = _iter_recursive_leaf_regions(
                array.shape, array.dtype.itemsize, leaf_bytes
            )
        else:
            tile_shape = (
                (block_shape,) * array.ndim
                if isinstance(block_shape, int)
                else tuple(block_shape)
            )
            if array.ndim == 0:
                if tile_shape:
                    raise ValueError("Scalar tensors require block_shape=()")
                regions = iter(((),))
            else:
                regions = _fixed_region_bounds(array.shape, tile_shape)

        for bounds in regions:
            region_shape = tuple(stop - start for start, stop in bounds)
            region_bytes = math.prod(region_shape) * array.dtype.itemsize
            if region_bytes > max_block_bytes:
                raise ValueError(
                    f"Discovery region for {tensor_name!r} has {region_bytes} bytes; "
                    f"max_block_bytes={max_block_bytes}"
                )
            if array.ndim == 0:
                values = array
            else:
                slices = tuple(slice(start, stop) for start, stop in bounds)
                values = array[slices]
            block_id = _logical_block_id(
                object_id, version_id, tensor_name, bounds
            )
            yield FractalBlock(
                block_id=block_id,
                values=values,
                object_id=object_id,
                version_id=version_id,
                tensor_name=tensor_name,
                region=bounds,
                group=(groups or {}).get(tensor_name, group or tensor_name),
                dtype_name=dtype_name,
            )


def iter_safetensors_blocks(
    source_path: str | Path,
    *,
    object_id: str,
    version_id: str,
    block_shape: int | Sequence[int] | None = None,
    leaf_bytes: int = 1024 * 1024,
    max_block_bytes: int = 16 * 1024 * 1024,
    groups: Mapping[str, str] | None = None,
) -> Iterator[FractalBlock]:
    """Yield bounded Safetensors regions through RFS2's existing region reader.

    The default partition is exactly the longest-axis leaf geometry used by
    RFSRecursiveFamilyWriter. A custom block_shape is only for explicit probes.
    BF16 keeps its logical dtype_name while its bytes are viewed as uint16.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "Fractal discovery from Safetensors requires the 'safetensors' package"
        ) from exc

    if not isinstance(object_id, str) or not object_id or len(object_id) > 1024:
        raise ValueError("object_id must be a non-empty string up to 1024 characters")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("version_id must be a non-empty string")
    _validate_family_version_label(version_id)
    if (isinstance(leaf_bytes, bool) or not isinstance(leaf_bytes, int)
            or leaf_bytes <= 0):
        raise ValueError("leaf_bytes must be a positive integer")
    if (isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int)
            or max_block_bytes <= 0 or leaf_bytes > max_block_bytes):
        raise ValueError("max_block_bytes must be positive and >= leaf_bytes")
    if isinstance(block_shape, bool):
        raise ValueError("block_shape must be a positive integer, sequence or None")
    if isinstance(block_shape, int) and block_shape <= 0:
        raise ValueError("block_shape must be positive")

    with safe_open(str(source_path), framework="pt", device="cpu") as safe_file:
        for tensor_name in sorted(safe_file.keys()):
            tensor_slice = safe_file.get_slice(tensor_name)
            dtype_name = str(tensor_slice.get_dtype()).upper()
            if dtype_name not in _NP_DTYPE_BY_NAME:
                raise TypeError(
                    f"Unsupported Safetensors dtype {dtype_name!r} in {tensor_name!r}"
                )
            shape = tuple(int(value) for value in tensor_slice.get_shape())
            if len(shape) > 16 or any(value < 0 for value in shape):
                raise ValueError(f"Invalid tensor shape for {tensor_name!r}: {shape}")
            pool = (groups or {}).get(tensor_name, tensor_name)
            if not shape:
                regions: Iterable[Region] = ((),)
            elif any(value == 0 for value in shape):
                continue
            elif block_shape is None:
                regions = _iter_recursive_leaf_regions(
                    shape, DTYPE_SIZES[dtype_name], leaf_bytes
                )
            else:
                tile_shape = (
                    (block_shape,) * len(shape)
                    if isinstance(block_shape, int)
                    else tuple(block_shape)
                )
                regions = _fixed_region_bounds(shape, tile_shape)

            for bounds in regions:
                local_shape = tuple(stop - start for start, stop in bounds)
                region_bytes = math.prod(local_shape) * DTYPE_SIZES[dtype_name]
                if region_bytes > max_block_bytes:
                    raise ValueError(
                        f"Discovery region for {tensor_name!r} has {region_bytes} bytes; "
                        f"max_block_bytes={max_block_bytes}"
                    )
                raw = _raw_from_safetensors_region(
                    safe_file, tensor_name, tensor_slice, bounds, shape
                )
                values = np.frombuffer(
                    raw, dtype=_NP_DTYPE_BY_NAME[dtype_name]
                ).reshape(local_shape)
                block_id = _logical_block_id(
                    object_id, version_id, tensor_name, bounds
                )
                yield FractalBlock(
                    block_id=block_id,
                    values=values,
                    object_id=object_id,
                    version_id=version_id,
                    tensor_name=tensor_name,
                    region=bounds,
                    group=pool,
                    dtype_name=dtype_name,
                )


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_group_mapping(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("groups-json must contain an object mapping tensor names to group labels")
    mapping: dict[str, str] = {}
    for key, group in value.items():
        if not isinstance(key, str) or not key or not isinstance(group, str) or not group:
            raise ValueError("groups-json keys and values must be non-empty strings")
        mapping[key] = group
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    """Run read-only multi-checkpoint Safetensors discovery and save its JSON report."""
    parser = argparse.ArgumentParser(
        description="Read-only RFS2 Fractal Core Pattern Discovery"
    )
    parser.add_argument(
        "--source", required=True, action="append",
        help="Input Safetensors checkpoint; repeat in source-before-target order",
    )
    parser.add_argument(
        "--report", required=True, help="JSON report output path"
    )
    parser.add_argument(
        "--object-id", required=True,
        help="Stable logical model/object identifier shared by all sources",
    )
    parser.add_argument(
        "--version-id", required=True, action="append",
        help="Logical version label corresponding to each --source, in the same order",
    )
    parser.add_argument("--leaf-mib", type=int, default=1)
    parser.add_argument("--max-block-mib", type=int, default=16)
    parser.add_argument("--max-input-mib", type=int, default=1024)
    parser.add_argument("--max-pair-raw-mib", type=int, default=4096)
    parser.add_argument("--max-pairs", type=int, default=100_000)
    parser.add_argument("--max-index-entries", type=int, default=1_200_000)
    parser.add_argument("--max-blocks", type=int, default=32_768)
    parser.add_argument("--max-candidates", type=int, default=100_000)
    parser.add_argument("--max-candidates-per-target", type=int, default=24)
    parser.add_argument(
        "--lowrank-tensor", action="append", default=None,
        help="Optional tensor name for the existing W16.0 patch-level low-rank probe; repeat as needed",
    )
    parser.add_argument("--lowrank-patch-size", type=int, default=256)
    parser.add_argument("--max-relative-l2", type=float, default=None)
    parser.add_argument("--compression-level", type=int, default=6)
    parser.add_argument("--groups-json", default=None, help="Optional JSON tensor-to-group mapping")
    parser.add_argument("--cross-group-search", action="store_true")
    parser.add_argument("--disable-approximate", action="store_true")
    parser.add_argument("--no-transpose", action="store_true")
    parser.add_argument("--include-non-saving", action="store_true")
    parser.add_argument("--force", action="store_true", help="Replace an existing report")
    args = parser.parse_args(argv)

    sources = [Path(value) for value in args.source]
    versions = list(args.version_id)
    if len(sources) != len(versions):
        raise ValueError("Supply exactly one --version-id for every --source")
    if len(set(versions)) != len(versions):
        raise ValueError("version-id labels must be unique within one discovery run")
    for version_id in versions:
        _validate_family_version_label(version_id)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"Safetensors checkpoint not found: {source}")

    report_path = Path(args.report)
    if any(source.resolve() == report_path.resolve() for source in sources):
        raise ValueError("Report path must be different from every source checkpoint")
    if report_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite discovery report: {report_path}")
    groups_path = Path(args.groups_json) if args.groups_json else None
    if groups_path is not None:
        if report_path.resolve() == groups_path.resolve():
            raise ValueError("Report path must be different from the groups mapping")
        if any(source.resolve() == groups_path.resolve() for source in sources):
            raise ValueError("Groups mapping path must be different from source checkpoints")
    if any(value <= 0 for value in (
        args.leaf_mib, args.max_block_mib, args.max_input_mib, args.max_pair_raw_mib,
        args.lowrank_patch_size,
    )):
        raise ValueError("MiB limits and lowrank patch size must be positive integers")

    mib = 1024 * 1024
    config = DiscoveryConfig(
        max_blocks=args.max_blocks,
        max_block_bytes=args.max_block_mib * mib,
        max_total_input_bytes=args.max_input_mib * mib,
        max_pair_raw_bytes=args.max_pair_raw_mib * mib,
        max_pair_evaluations=args.max_pairs,
        max_index_entries=args.max_index_entries,
        max_total_candidates=args.max_candidates,
        max_candidates_per_target=args.max_candidates_per_target,
        max_relative_l2=args.max_relative_l2,
        compression_level=args.compression_level,
        allow_transpose=not args.no_transpose,
        allow_approximate=not args.disable_approximate,
        include_non_saving=args.include_non_saving,
        cross_group_search=args.cross_group_search,
    )
    groups_metadata_start = (
        {
            "file_name": groups_path.name,
            "file_bytes": groups_path.stat().st_size,
            "sha256": _checkpoint_sha256(groups_path),
        }
        if groups_path is not None
        else None
    )
    groups = _load_group_mapping(groups_path)
    source_checkpoint_start = [
        {
            "version_id": version_id,
            "file_name": source.name,
            "file_bytes": source.stat().st_size,
            "sha256": _checkpoint_sha256(source),
        }
        for source, version_id in zip(sources, versions)
    )

    def ordered_source_blocks() -> Iterator[FractalBlock]:
        for source, version_id in zip(sources, versions):
            yield from iter_safetensors_blocks(
                source,
                object_id=args.object_id,
                version_id=version_id,
                leaf_bytes=args.leaf_mib * mib,
                max_block_bytes=config.max_block_bytes,
                groups=groups,
            )

    report = discover_fractal_patterns(ordered_source_blocks(), config)
    if args.lowrank_tensor:
        report["w16_lowrank_patch_probes"] = []
        for source, version_id in zip(sources, versions):
            probe_log = io.StringIO()
            with redirect_stdout(probe_log):
                lowrank_result = lowrank_patch_probe(
                    str(source),
                    tensor_names=list(args.lowrank_tensor),
                    patch_size=args.lowrank_patch_size,
                )
            # Existing W16 probe emits the input path; retain provenance without
            # embedding a possibly sensitive absolute local path in the report.
            lowrank_result["source"] = source.name
            lowrank_result["progress_log"] = probe_log.getvalue().splitlines()
            report["w16_lowrank_patch_probes"].append(
                {"version_id": version_id, "result": lowrank_result}
            )

    source_checkpoint_end = [
        {
            "version_id": version_id,
            "file_bytes": source.stat().st_size,
            "sha256": _checkpoint_sha256(source),
        }
        for source, version_id in zip(sources, versions)
    ]
    for before, after in zip(source_checkpoint_start, source_checkpoint_end):
        if (before["file_bytes"] != after["file_bytes"]
                or before["sha256"] != after["sha256"]):
            raise RuntimeError(
                f"Source checkpoint changed during discovery: {before['file_name']}"
            )
    if groups_path is not None:
        groups_metadata_end = {
            "file_name": groups_path.name,
            "file_bytes": groups_path.stat().st_size,
            "sha256": _checkpoint_sha256(groups_path),
        }
        if groups_metadata_start != groups_metadata_end:
            raise RuntimeError("Groups mapping changed during discovery")
    report["source_checkpoints"] = source_checkpoint_start
    report["run"] = {
        "object_id": args.object_id,
        "version_order": versions,
        "leaf_bytes": args.leaf_mib * mib,
        "groups_file": groups_metadata_start,
        "lowrank_probe_tensor_names": list(args.lowrank_tensor or []),
        "lowrank_probe_patch_size": args.lowrank_patch_size if args.lowrank_tensor else None,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    summary = report["summary"]
    sys.stdout.write(
        json.dumps(
            {
                "ok": True,
                "status": report["status"],
                "report": str(report_path),
                "block_count": summary["block_count"],
                "candidate_count": summary["candidate_count"],
                "eligible_candidate_count": summary["eligible_candidate_count"],
                "search_truncated": summary["search_truncated"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
