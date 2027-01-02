"""Tree-Predictive Residual Quantization (TPRQ) for HEL parameter trees.

TPRQ is an experimental, model-structure-aware lossy codec. It does not quantize
the original child tensors independently: it predicts sibling-pair common and
contrast components from the already reconstructed parent, then quantizes only
the two prediction errors. Each level falls back to direct coding when the
predictive representation is not smaller or misses its error budget.

The module is NumPy-only so it can be tested independently of a model runtime.
It intentionally does not alter RFS2 v2.0 or claim production checkpoint support.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import re

import numpy as np


_SUPPORTED_BITS = (2, 4, 8)
_TREE_PARAMETER = re.compile(r"^(context_node_residuals|bit_node_residuals)\.(\d+)$")


def _as_matrix(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] < 1:
        raise ValueError("TPRQ levels must be non-empty 1D or 2D arrays")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError("TPRQ accepts floating-point parameters only")
    result = np.asarray(array, dtype=np.float32, order="C")
    if not np.isfinite(result).all():
        raise ValueError("TPRQ does not accept NaN or infinity")
    return result


def _rms(array: np.ndarray) -> float:
    values = np.asarray(array, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.0


def _relative_rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    denominator = _rms(original)
    error = _rms(np.asarray(original, dtype=np.float64) - reconstructed)
    if denominator <= 1e-30:
        return 0.0 if error <= 1e-30 else float("inf")
    return error / denominator


def _pack_codes(codes: np.ndarray, bits: int) -> bytes:
    values = np.asarray(codes, dtype=np.int16).reshape(-1)
    if bits == 2:
        # Three-level signed alphabet {-1, 0, +1}; packed four values per byte.
        unsigned = (values + 1).astype(np.uint8)
        padded = np.zeros(((unsigned.size + 3) // 4) * 4, dtype=np.uint8)
        padded[: unsigned.size] = unsigned
        groups = padded.reshape(-1, 4)
        packed = (
            groups[:, 0]
            | (groups[:, 1] << 2)
            | (groups[:, 2] << 4)
            | (groups[:, 3] << 6)
        )
        return packed.tobytes()
    if bits == 4:
        unsigned = np.bitwise_and(values, 0x0F).astype(np.uint8)
        if unsigned.size % 2:
            unsigned = np.concatenate((unsigned, np.zeros(1, dtype=np.uint8)))
        packed = unsigned[0::2] | (unsigned[1::2] << 4)
        return packed.tobytes()
    if bits == 8:
        return values.astype(np.int8).view(np.uint8).tobytes()
    raise ValueError(f"Unsupported TPRQ bit width: {bits}")


def _unpack_codes(payload: bytes, count: int, bits: int) -> np.ndarray:
    raw = np.frombuffer(payload, dtype=np.uint8)
    if bits == 2:
        expanded = np.empty(raw.size * 4, dtype=np.int16)
        expanded[0::4] = raw & 0x03
        expanded[1::4] = (raw >> 2) & 0x03
        expanded[2::4] = (raw >> 4) & 0x03
        expanded[3::4] = (raw >> 6) & 0x03
        return (expanded[:count] - 1).astype(np.int16)
    if bits == 4:
        expanded = np.empty(raw.size * 2, dtype=np.int16)
        expanded[0::2] = raw & 0x0F
        expanded[1::2] = (raw >> 4) & 0x0F
        expanded = expanded[:count]
        return np.where(expanded >= 8, expanded - 16, expanded).astype(np.int16)
    if bits == 8:
        expanded = raw[:count].astype(np.int16)
        return np.where(expanded >= 128, expanded - 256, expanded).astype(np.int16)
    raise ValueError(f"Unsupported TPRQ bit width: {bits}")


@dataclass(frozen=True)
class QuantizedPlane:
    """One matrix encoded with per-channel scales and optional exact escapes."""

    shape: tuple[int, int]
    bits: int
    scales: np.ndarray
    codes: bytes
    escape_indices: np.ndarray
    escape_values: np.ndarray
    raw_f32: bytes
    rmse: float
    outlier_count: int

    @property
    def storage_bytes(self) -> int:
        # Includes compact descriptor allowance, but excludes the outer RFS2
        # chunk/index/header overhead.
        return (
            len(self.raw_f32)
            + len(self.codes)
            + int(self.scales.nbytes)
            + int(self.escape_indices.nbytes)
            + int(self.escape_values.nbytes)
            + 32
        )

    def decode(self) -> np.ndarray:
        rows, columns = self.shape
        count = rows * columns
        if self.bits == 32:
            if len(self.raw_f32) != count * 4:
                raise ValueError("TPRQ raw plane length mismatch")
            return np.frombuffer(self.raw_f32, dtype="<f4").copy().reshape(self.shape)

        if self.bits not in _SUPPORTED_BITS:
            raise ValueError("Invalid TPRQ plane bit width")
        if self.scales.shape != (columns,):
            raise ValueError("TPRQ scale shape mismatch")
        if self.escape_indices.ndim != 1 or self.escape_values.ndim != 1:
            raise ValueError("TPRQ escape arrays must be one-dimensional")
        if self.escape_indices.size != self.escape_values.size:
            raise ValueError("TPRQ escape index/value count mismatch")

        quantized = _unpack_codes(self.codes, count, self.bits).reshape(self.shape)
        result = quantized.astype(np.float32) * self.scales.reshape(1, -1)
        if self.escape_indices.size:
            if int(self.escape_indices.min()) < 0 or int(self.escape_indices.max()) >= count:
                raise ValueError("TPRQ escape index outside plane")
            result.reshape(-1)[self.escape_indices] = self.escape_values
        return result


def _quantize_plane(
    values: np.ndarray,
    *,
    max_absolute_rmse: float,
    outlier_percentile: float = 99.5,
    allowed_bits: tuple[int, ...] = _SUPPORTED_BITS,
) -> QuantizedPlane:
    matrix = _as_matrix(values)
    if max_absolute_rmse < 0 or not np.isfinite(max_absolute_rmse):
        raise ValueError("max_absolute_rmse must be finite and non-negative")
    if not 0.0 < outlier_percentile <= 100.0:
        raise ValueError("outlier_percentile must be in (0, 100]")
    if not allowed_bits or any(bit not in _SUPPORTED_BITS for bit in allowed_bits):
        raise ValueError("allowed_bits must contain only 2, 4 and/or 8")

    rows, columns = matrix.shape
    best: QuantizedPlane | None = None
    best_size: int | None = None
    absolute = np.abs(matrix)

    for bits in allowed_bits:
        if bits == 2:
            qmax = 1
            # 2-bit mode has no escape symbol; use the full channel range.
            limit = np.max(absolute, axis=0)
            sentinel = None
        elif bits == 4:
            qmax = 7
            limit = np.quantile(absolute, outlier_percentile / 100.0, axis=0)
            sentinel = -8
        else:
            qmax = 127
            limit = np.quantile(absolute, outlier_percentile / 100.0, axis=0)
            sentinel = -128

        scales = np.where(limit > 0.0, limit / qmax, 1.0).astype(np.float32)
        codes = np.rint(matrix / scales.reshape(1, -1))
        codes = np.clip(codes, -qmax, qmax).astype(np.int16)
        escape_mask = np.zeros(matrix.shape, dtype=bool)
        if sentinel is not None:
            escape_mask = absolute > limit.reshape(1, -1)
            codes[escape_mask] = sentinel

        reconstructed = codes.astype(np.float32) * scales.reshape(1, -1)
        flat_escape_indices = np.flatnonzero(escape_mask.reshape(-1)).astype("<u4")
        flat_escape_values = matrix.reshape(-1)[flat_escape_indices].astype("<f4")
        if flat_escape_indices.size:
            reconstructed.reshape(-1)[flat_escape_indices] = flat_escape_values

        error = matrix.astype(np.float64) - reconstructed.astype(np.float64)
        rmse = float(np.sqrt(np.mean(error * error)))
        if rmse > max_absolute_rmse + 1e-12:
            continue

        packed = _pack_codes(codes, bits)
        plane = QuantizedPlane(
            shape=(rows, columns),
            bits=bits,
            scales=scales,
            codes=packed,
            escape_indices=flat_escape_indices,
            escape_values=flat_escape_values,
            raw_f32=b"",
            rmse=rmse,
            outlier_count=int(flat_escape_indices.size),
        )
        size = plane.storage_bytes
        if best is None or size < int(best_size):
            best = plane
            best_size = size

    if best is not None:
        return best

    raw = matrix.astype("<f4", copy=False).tobytes(order="C")
    return QuantizedPlane(
        shape=(rows, columns),
        bits=32,
        scales=np.empty(0, dtype=np.float32),
        codes=b"",
        escape_indices=np.empty(0, dtype="<u4"),
        escape_values=np.empty(0, dtype="<f4"),
        raw_f32=raw,
        rmse=0.0,
        outlier_count=0,
    )


def _fit_channel_affine(parent: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit one independent y=a*x+b predictor per channel."""
    x = np.asarray(parent, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("Predictor input and target shapes must match")
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    centered_x = x - mean_x
    centered_y = y - mean_y
    variance = np.mean(centered_x * centered_x, axis=0)
    covariance = np.mean(centered_x * centered_y, axis=0)
    slope = np.divide(
        covariance,
        variance,
        out=np.zeros_like(covariance),
        where=variance > 1e-18,
    )
    intercept = mean_y - slope * mean_x
    return slope.astype(np.float32), intercept.astype(np.float32)


@dataclass(frozen=True)
class TPRQLevel:
    mode: str
    shape: tuple[int, int]
    direct: QuantizedPlane | None = None
    mean_slope: np.ndarray | None = None
    mean_bias: np.ndarray | None = None
    diff_slope: np.ndarray | None = None
    diff_bias: np.ndarray | None = None
    mean_error: QuantizedPlane | None = None
    diff_error: QuantizedPlane | None = None
    tail: QuantizedPlane | None = None
    pair_count: int = 0
    relative_rmse: float = 0.0

    @property
    def storage_bytes(self) -> int:
        if self.mode == "direct":
            if self.direct is None:
                raise ValueError("Direct TPRQ level has no plane")
            return self.direct.storage_bytes
        if self.mode != "predictive":
            raise ValueError(f"Unknown TPRQ level mode: {self.mode}")
        required = (
            self.mean_slope,
            self.mean_bias,
            self.diff_slope,
            self.diff_bias,
            self.mean_error,
            self.diff_error,
        )
        if any(value is None for value in required):
            raise ValueError("Predictive TPRQ level is incomplete")
        predictor_bytes = sum(
            int(value.nbytes)
            for value in (self.mean_slope, self.mean_bias, self.diff_slope, self.diff_bias)
        )
        tail_bytes = self.tail.storage_bytes if self.tail is not None else 0
        return (
            predictor_bytes
            + self.mean_error.storage_bytes
            + self.diff_error.storage_bytes
            + tail_bytes
            + 48
        )


@dataclass(frozen=True)
class TPRQTree:
    """Compressed representation of a low-to-high HEL residual parameter tree."""

    levels: tuple[TPRQLevel, ...]
    root: QuantizedPlane
    original_shapes: tuple[tuple[int, int], ...]
    max_relative_rmse: float
    direct_storage_bytes: int
    total_squared_error: float
    total_squared_signal: float

    @property
    def storage_bytes(self) -> int:
        # The root is stored once; levels contains the remaining child levels.
        return self.root.storage_bytes + sum(level.storage_bytes for level in self.levels)

    @property
    def relative_rmse(self) -> float:
        """Return the true aggregate relative L2 error across every decoded level."""
        if self.total_squared_signal <= 0.0:
            return 0.0 if self.total_squared_error <= 0.0 else float("inf")
        return float(
            np.sqrt(
                max(self.total_squared_error, 0.0)
                / self.total_squared_signal
            )
        )

    def decode(self) -> tuple[np.ndarray, ...]:
        """Decode levels in the same low-to-high order used by the encoder."""
        count = len(self.original_shapes)
        if count == 0:
            return ()
        decoded: list[np.ndarray | None] = [None] * count
        decoded[-1] = self.root.decode()

        for level_index in range(count - 2, -1, -1):
            descriptor = self.levels[level_index]
            if descriptor.mode == "direct":
                if descriptor.direct is None:
                    raise ValueError("Direct TPRQ descriptor has no payload")
                child = descriptor.direct.decode()
            elif descriptor.mode == "predictive":
                parent = decoded[level_index + 1]
                if parent is None:
                    raise ValueError("TPRQ parent was not reconstructed")
                mean_prediction = (
                    parent[: descriptor.pair_count] * descriptor.mean_slope.reshape(1, -1)
                    + descriptor.mean_bias.reshape(1, -1)
                )
                diff_prediction = (
                    parent[: descriptor.pair_count] * descriptor.diff_slope.reshape(1, -1)
                    + descriptor.diff_bias.reshape(1, -1)
                )
                mean = mean_prediction + descriptor.mean_error.decode()
                diff = diff_prediction + descriptor.diff_error.decode()
                paired = np.empty((descriptor.pair_count * 2, mean.shape[1]), dtype=np.float32)
                paired[0::2] = mean + diff
                paired[1::2] = mean - diff
                if descriptor.tail is not None:
                    child = np.concatenate((paired, descriptor.tail.decode()), axis=0)
                else:
                    child = paired
            else:
                raise ValueError(f"Unknown TPRQ level mode: {descriptor.mode}")
            if child.shape != descriptor.shape:
                raise ValueError("TPRQ reconstructed child shape mismatch")
            decoded[level_index] = child

        return tuple(np.asarray(value, dtype=np.float32) for value in decoded)


def encode_tree_predictive(
    levels: list[Any] | tuple[Any, ...],
    *,
    max_relative_rmse: float = 0.02,
    outlier_percentile: float = 99.5,
    min_predictor_samples: int = 4,
) -> TPRQTree:
    """Encode low-to-high residual arrays with parent-conditioned pair coding.

    For each sibling pair (L, R), the encoder forms common=(L+R)/2 and
    contrast=(L-R)/2. Each is predicted channel-wise from the reconstructed
    parent. Only the two prediction errors are quantized. The encoder compares
    the complete predictive payload with direct coding and chooses the smaller
    representation, subject to the same level-relative error budget.
    """
    if not levels:
        raise ValueError("At least one TPRQ tree level is required")
    if not 0.0 <= max_relative_rmse < 1.0:
        raise ValueError("max_relative_rmse must be in [0, 1)")
    if min_predictor_samples < 2:
        raise ValueError("min_predictor_samples must be at least 2")

    matrices = tuple(_as_matrix(value) for value in levels)
    columns = matrices[0].shape[1]
    if any(matrix.shape[1] != columns for matrix in matrices):
        raise ValueError("All TPRQ levels must have the same channel width")
    for child, parent in zip(matrices[:-1], matrices[1:]):
        if parent.shape[0] != (child.shape[0] + 1) // 2:
            raise ValueError("TPRQ tree must have ceil(child_rows / 2) parent rows")

    root_matrix = matrices[-1]
    root = _quantize_plane(
        root_matrix,
        max_absolute_rmse=max_relative_rmse * _rms(root_matrix),
        outlier_percentile=outlier_percentile,
    )
    reconstructed: list[np.ndarray | None] = [None] * len(matrices)
    reconstructed[-1] = root.decode()

    direct_planes = [
        _quantize_plane(
            matrix,
            max_absolute_rmse=max_relative_rmse * _rms(matrix),
            outlier_percentile=outlier_percentile,
        )
        for matrix in matrices
    ]
    direct_storage = sum(plane.storage_bytes for plane in direct_planes)
    encoded_levels: list[TPRQLevel | None] = [None] * len(matrices)
    encoded_levels[-1] = None

    for level_index in range(len(matrices) - 2, -1, -1):
        child = matrices[level_index]
        parent = reconstructed[level_index + 1]
        if parent is None:
            raise ValueError("Missing reconstructed TPRQ parent")
        direct = direct_planes[level_index]
        direct_decoded = direct.decode()
        direct_error = _relative_rmse(child, direct_decoded)
        best = TPRQLevel(
            mode="direct",
            shape=child.shape,
            direct=direct,
            relative_rmse=direct_error,
        )
        best_decoded = direct_decoded

        pair_count = min(parent.shape[0], child.shape[0] // 2)
        if pair_count >= min_predictor_samples:
            paired_child = child[: pair_count * 2]
            left = paired_child[0::2]
            right = paired_child[1::2]
            common = 0.5 * (left + right)
            contrast = 0.5 * (left - right)
            parent_for_pairs = parent[:pair_count]

            mean_slope, mean_bias = _fit_channel_affine(parent_for_pairs, common)
            diff_slope, diff_bias = _fit_channel_affine(parent_for_pairs, contrast)
            mean_prediction = parent_for_pairs * mean_slope.reshape(1, -1) + mean_bias.reshape(1, -1)
            diff_prediction = parent_for_pairs * diff_slope.reshape(1, -1) + diff_bias.reshape(1, -1)
            mean_residual = common - mean_prediction
            diff_residual = contrast - diff_prediction

            # Since the two child reconstruction errors are e_common +/- e_diff,
            # their combined mean-square error is the sum of the two component MSEs.
            plane_budget = (
                max_relative_rmse * _rms(paired_child) / np.sqrt(2.0)
            )
            mean_error = _quantize_plane(
                mean_residual,
                max_absolute_rmse=plane_budget,
                outlier_percentile=outlier_percentile,
            )
            diff_error = _quantize_plane(
                diff_residual,
                max_absolute_rmse=plane_budget,
                outlier_percentile=outlier_percentile,
            )
            reconstructed_common = mean_prediction + mean_error.decode()
            reconstructed_contrast = diff_prediction + diff_error.decode()
            predicted_pairs = np.empty_like(paired_child)
            predicted_pairs[0::2] = reconstructed_common + reconstructed_contrast
            predicted_pairs[1::2] = reconstructed_common - reconstructed_contrast

            tail_plane = None
            if child.shape[0] % 2:
                tail = child[-1:]
                tail_plane = _quantize_plane(
                    tail,
                    max_absolute_rmse=max_relative_rmse * _rms(child),
                    outlier_percentile=outlier_percentile,
                )
                predicted_child = np.concatenate((predicted_pairs, tail_plane.decode()), axis=0)
            else:
                predicted_child = predicted_pairs

            predictive_error = _relative_rmse(child, predicted_child)
            candidate = TPRQLevel(
                mode="predictive",
                shape=child.shape,
                mean_slope=mean_slope,
                mean_bias=mean_bias,
                diff_slope=diff_slope,
                diff_bias=diff_bias,
                mean_error=mean_error,
                diff_error=diff_error,
                tail=tail_plane,
                pair_count=pair_count,
                relative_rmse=predictive_error,
            )
            if (
                predictive_error <= max_relative_rmse + 1e-9
                and candidate.storage_bytes < best.storage_bytes
            ):
                best = candidate
                best_decoded = predicted_child

        encoded_levels[level_index] = best
        reconstructed[level_index] = best_decoded

    total_squared_error = 0.0
    total_squared_signal = 0.0
    for original, restored in zip(matrices, reconstructed):
        if restored is None:
            raise ValueError("TPRQ encoder did not reconstruct every tree level")
        original64 = original.astype(np.float64)
        difference = original64 - restored.astype(np.float64)
        total_squared_error += float(np.sum(difference * difference))
        total_squared_signal += float(np.sum(original64 * original64))

    return TPRQTree(
        levels=tuple(value for value in encoded_levels[:-1] if value is not None),
        root=root,
        original_shapes=tuple(matrix.shape for matrix in matrices),
        max_relative_rmse=max_relative_rmse,
        direct_storage_bytes=direct_storage,
        total_squared_error=total_squared_error,
        total_squared_signal=total_squared_signal,
    )


@dataclass(frozen=True)
class EncodedHelState:
    """In-memory TPRQ transform of a HEL state_dict; archive writing is separate."""

    exact_parameters: Mapping[str, np.ndarray]
    trees: Mapping[str, TPRQTree]
    original_bytes: int
    exact_fallback_groups: Mapping[str, str]

    @property
    def estimated_payload_bytes(self) -> int:
        return sum(int(value.nbytes) for value in self.exact_parameters.values()) + sum(
            tree.storage_bytes for tree in self.trees.values()
        )

    @property
    def compression_ratio(self) -> float:
        return (
            self.original_bytes / self.estimated_payload_bytes
            if self.estimated_payload_bytes
            else 1.0
        )

    def decode(self) -> dict[str, np.ndarray]:
        result = {name: np.array(value, copy=True) for name, value in self.exact_parameters.items()}
        for group, tree in self.trees.items():
            for index, matrix in enumerate(tree.decode()):
                result[f"{group}.{index}"] = matrix
        return result

    def report(self) -> dict[str, Any]:
        return {
            "codec": "TPRQ-0.1",
            "method": "parent-conditioned sibling common/contrast residual coding",
            "lossless": not bool(self.trees),
            "exact_fallback_groups": dict(self.exact_fallback_groups),
            "original_parameter_bytes": self.original_bytes,
            "estimated_payload_bytes": self.estimated_payload_bytes,
            "compression_ratio": self.compression_ratio,
            "groups": {
                name: {
                    "original_shapes": [list(shape) for shape in tree.original_shapes],
                    "encoded_bytes": tree.storage_bytes,
                    "direct_quantized_baseline_bytes": tree.direct_storage_bytes,
                    "predictive_levels": sum(level.mode == "predictive" for level in tree.levels),
                    "direct_levels": sum(level.mode == "direct" for level in tree.levels),
                    "max_relative_rmse_budget": tree.max_relative_rmse,
                    "relative_rmse_by_level": [
                        float(level.relative_rmse) for level in tree.levels
                    ],
                    "aggregate_relative_rmse": float(tree.relative_rmse),
                    "modes": [level.mode for level in tree.levels],
                }
                for name, tree in self.trees.items()
            },
            "note": (
                "Payload estimate includes packed codes, scales, exact escape values, "
                "predictor arrays and small per-plane descriptor allowances; it excludes "
                "the enclosing RFS2 archive manifest/index/chunk overhead."
            ),
        }


def encode_hel_state_dict(
    state_dict: Mapping[str, Any],
    *,
    max_relative_rmse: float = 0.02,
    outlier_percentile: float = 99.5,
) -> EncodedHelState:
    """Apply TPRQ only to HEL bit/context node residual trees.

    All other parameters are retained as exact copies. Inputs may be NumPy arrays
    or torch tensors (torch is not imported by this module).
    """
    groups: dict[str, dict[int, np.ndarray]] = {
        "context_node_residuals": {},
        "bit_node_residuals": {},
    }
    exact: dict[str, np.ndarray] = {}
    original_tree_arrays: dict[str, dict[int, np.ndarray]] = {
        "context_node_residuals": {},
        "bit_node_residuals": {},
    }
    exact_fallback_groups: dict[str, str] = {}
    original_bytes = 0

    for name, value in state_dict.items():
        array_value = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        array = np.asarray(array_value)
        original_bytes += int(array.nbytes)
        match = _TREE_PARAMETER.match(name)
        if match:
            group, raw_index = match.groups()
            index = int(raw_index)
            if index in groups[group]:
                raise ValueError(f"Duplicate HEL residual index: {name}")
            groups[group][index] = _as_matrix(array)
            original_tree_arrays[group][index] = np.array(array, copy=True)
        else:
            exact[name] = np.array(array, copy=True)

    trees: dict[str, TPRQTree] = {}
    for group, indexed in groups.items():
        if not indexed:
            continue
        indices = sorted(indexed)
        if indices != list(range(len(indices))):
            raise ValueError(f"HEL residual group {group} has non-contiguous indices")
        candidate = encode_tree_predictive(
            [indexed[index] for index in indices],
            max_relative_rmse=max_relative_rmse,
            outlier_percentile=outlier_percentile,
        )
        raw_group_bytes = sum(
            int(original_tree_arrays[group][index].nbytes) for index in indices
        )
        if candidate.storage_bytes < raw_group_bytes:
            trees[group] = candidate
        else:
            # Small trees may cost more once predictors, per-channel scales and
            # descriptors are counted. Preserve the source F32 tensors exactly.
            for index in indices:
                exact[f"{group}.{index}"] = np.array(
                    original_tree_arrays[group][index], copy=True
                )
            exact_fallback_groups[group] = (
                "tprq_payload_not_smaller_than_source_f32"
            )

    return EncodedHelState(
        exact_parameters=exact,
        trees=trees,
        original_bytes=original_bytes,
        exact_fallback_groups=exact_fallback_groups,
    )
