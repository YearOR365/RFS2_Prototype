from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .tprq import EncodedHelState, QuantizedPlane, TPRQLevel, TPRQTree


_FORMAT = "TPRQ-0.1-RFS2-BUNDLE"
_VERSION = 1
_SUPPORTED_GROUPS = {"context_node_residuals", "bit_node_residuals"}
_DTYPE_MAP = {
    "U8": np.dtype("u1"),
    "U32": np.dtype("<u4"),
    "F32": np.dtype("<f4"),
}
_DTYPE_SIZES = {key: value.itemsize for key, value in _DTYPE_MAP.items()}


def _append_segment(
    payload: bytearray,
    raw: bytes,
    *,
    dtype: str,
    shape: tuple[int, ...] | list[int],
) -> dict[str, Any]:
    if dtype not in _DTYPE_SIZES:
        raise ValueError(f"Unsupported TPRQ archive segment dtype: {dtype}")
    clean_shape = []
    elements = 1
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
            raise ValueError("TPRQ segment shape must contain non-negative integers")
        clean_shape.append(dimension)
        elements *= dimension
    expected = elements * _DTYPE_SIZES[dtype]
    if len(raw) != expected:
        raise ValueError("TPRQ segment byte count does not match dtype and shape")
    offset = len(payload)
    payload.extend(raw)
    return {
        "offset": offset,
        "nbytes": len(raw),
        "dtype": dtype,
        "shape": clean_shape,
    }


def _append_array(
    payload: bytearray,
    array: np.ndarray,
    *,
    dtype: str,
) -> dict[str, Any]:
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported TPRQ array dtype: {dtype}")
    normalized = np.ascontiguousarray(array, dtype=_DTYPE_MAP[dtype])
    return _append_segment(
        payload,
        normalized.tobytes(order="C"),
        dtype=dtype,
        shape=normalized.shape,
    )


def _plane_to_descriptor(
    plane: QuantizedPlane,
    payload: bytearray,
) -> dict[str, Any]:
    if plane.bits not in (2, 4, 8, 32):
        raise ValueError("Unsupported TPRQ plane bit width")
    return {
        "shape": list(plane.shape),
        "bits": int(plane.bits),
        "rmse": float(plane.rmse),
        "outlier_count": int(plane.outlier_count),
        "scales": _append_array(payload, plane.scales, dtype="F32"),
        "codes": _append_segment(
            payload,
            bytes(plane.codes),
            dtype="U8",
            shape=(len(plane.codes),),
        ),
        "escape_indices": _append_array(
            payload, plane.escape_indices, dtype="U32"
        ),
        "escape_values": _append_array(
            payload, plane.escape_values, dtype="F32"
        ),
        "raw_f32": _append_segment(
            payload,
            bytes(plane.raw_f32),
            dtype="U8",
            shape=(len(plane.raw_f32),),
        ),
    }


def _level_to_descriptor(
    level: TPRQLevel,
    payload: bytearray,
) -> dict[str, Any]:
    descriptor: dict[str, Any] = {
        "mode": level.mode,
        "shape": list(level.shape),
        "relative_rmse": float(level.relative_rmse),
    }
    if level.mode == "direct":
        if level.direct is None:
            raise ValueError("Direct TPRQ level has no plane")
        descriptor["direct"] = _plane_to_descriptor(level.direct, payload)
        return descriptor
    if level.mode != "predictive":
        raise ValueError(f"Unsupported TPRQ level mode: {level.mode}")
    required = (
        level.mean_slope,
        level.mean_bias,
        level.diff_slope,
        level.diff_bias,
        level.mean_error,
        level.diff_error,
    )
    if any(value is None for value in required):
        raise ValueError("Predictive TPRQ level is incomplete")
    descriptor.update({
        "pair_count": int(level.pair_count),
        "mean_slope": _append_array(payload, level.mean_slope, dtype="F32"),
        "mean_bias": _append_array(payload, level.mean_bias, dtype="F32"),
        "diff_slope": _append_array(payload, level.diff_slope, dtype="F32"),
        "diff_bias": _append_array(payload, level.diff_bias, dtype="F32"),
        "mean_error": _plane_to_descriptor(level.mean_error, payload),
        "diff_error": _plane_to_descriptor(level.diff_error, payload),
        "tail": (
            _plane_to_descriptor(level.tail, payload)
            if level.tail is not None
            else None
        ),
    })
    return descriptor


def serialize_encoded_hel_state(
    encoded: EncodedHelState,
    *,
    payload_tensor_name: str = "codec.tprq.payload",
) -> tuple[dict[str, Any], bytes]:
    """Serialize a TPRQ transform as a JSON-safe descriptor plus one U8 payload.

    Exact parameter tensors are deliberately not included in the byte bundle;
    the caller writes them as ordinary F32 RFS2 tensor entries.
    """
    if not payload_tensor_name or not isinstance(payload_tensor_name, str):
        raise ValueError("payload_tensor_name must be a non-empty string")
    payload = bytearray()
    trees: dict[str, Any] = {}
    for group in sorted(encoded.trees):
        if group not in _SUPPORTED_GROUPS:
            raise ValueError(f"Unsupported TPRQ HEL residual group: {group}")
        tree = encoded.trees[group]
        trees[group] = {
            "original_shapes": [list(shape) for shape in tree.original_shapes],
            "max_relative_rmse": float(tree.max_relative_rmse),
            "direct_storage_bytes": int(tree.direct_storage_bytes),
            "total_squared_error": float(tree.total_squared_error),
            "total_squared_signal": float(tree.total_squared_signal),
            "root": _plane_to_descriptor(tree.root, payload),
            "levels": [
                _level_to_descriptor(level, payload) for level in tree.levels
            ],
        }

    exact_names = sorted(encoded.exact_parameters)
    if len(exact_names) != len(set(exact_names)):
        raise ValueError("Duplicate exact TPRQ parameter names")
    metadata = {
        "format": _FORMAT,
        "version": _VERSION,
        "payload_tensor": payload_tensor_name,
        "payload_bytes": len(payload),
        "original_parameter_bytes": int(encoded.original_bytes),
        "estimated_parameter_payload_bytes": int(encoded.estimated_payload_bytes),
        "compression_ratio_estimate": float(encoded.compression_ratio),
        "exact_parameter_names": exact_names,
        "quantized_groups": trees,
        "exact_fallback_groups": dict(encoded.exact_fallback_groups),
    }
    return metadata, bytes(payload)


def _read_segment(
    payload: bytes,
    descriptor: Any,
    used_ranges: list[tuple[int, int]],
) -> np.ndarray:
    if not isinstance(descriptor, dict):
        raise ValueError("TPRQ segment descriptor must be an object")
    offset = descriptor.get("offset")
    nbytes = descriptor.get("nbytes")
    dtype = descriptor.get("dtype")
    shape = descriptor.get("shape")
    if (
        isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
        or isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0
        or dtype not in _DTYPE_MAP
        or not isinstance(shape, list)
    ):
        raise ValueError("Invalid TPRQ segment descriptor fields")
    elements = 1
    clean_shape = []
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
            raise ValueError("Invalid TPRQ segment shape")
        clean_shape.append(dimension)
        elements *= dimension
    expected = elements * _DTYPE_SIZES[dtype]
    if nbytes != expected or offset + nbytes > len(payload):
        raise ValueError("TPRQ segment bounds or byte count are invalid")
    if nbytes:
        used_ranges.append((offset, offset + nbytes))
    raw = payload[offset:offset + nbytes]
    return np.frombuffer(raw, dtype=_DTYPE_MAP[dtype]).copy().reshape(clean_shape)


def _plane_from_descriptor(
    descriptor: Any,
    payload: bytes,
    used_ranges: list[tuple[int, int]],
) -> QuantizedPlane:
    if not isinstance(descriptor, dict):
        raise ValueError("TPRQ plane descriptor must be an object")
    shape = descriptor.get("shape")
    bits = descriptor.get("bits")
    rmse = descriptor.get("rmse")
    outlier_count = descriptor.get("outlier_count")
    if (
        not isinstance(shape, list) or len(shape) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in shape)
        or isinstance(bits, bool) or bits not in (2, 4, 8, 32)
        or not isinstance(rmse, (int, float)) or not math.isfinite(float(rmse)) or rmse < 0
        or isinstance(outlier_count, bool) or not isinstance(outlier_count, int) or outlier_count < 0
    ):
        raise ValueError("Invalid TPRQ plane header")
    scales = _read_segment(payload, descriptor.get("scales"), used_ranges)
    codes = _read_segment(payload, descriptor.get("codes"), used_ranges)
    escape_indices = _read_segment(payload, descriptor.get("escape_indices"), used_ranges)
    escape_values = _read_segment(payload, descriptor.get("escape_values"), used_ranges)
    raw_f32 = _read_segment(payload, descriptor.get("raw_f32"), used_ranges)
    if codes.ndim != 1 or raw_f32.ndim != 1:
        raise ValueError("TPRQ code and raw payload segments must be one-dimensional")
    if escape_indices.ndim != 1 or escape_values.ndim != 1:
        raise ValueError("TPRQ escape segments must be one-dimensional")
    if int(escape_indices.size) != int(escape_values.size) or escape_indices.size != outlier_count:
        raise ValueError("TPRQ escape count does not match its descriptor")
    if scales.ndim != 1:
        raise ValueError("TPRQ scales must be one-dimensional")
    return QuantizedPlane(
        shape=(int(shape[0]), int(shape[1])),
        bits=int(bits),
        scales=scales,
        codes=codes.astype(np.uint8, copy=False).tobytes(),
        escape_indices=escape_indices.astype("<u4", copy=False),
        escape_values=escape_values.astype("<f4", copy=False),
        raw_f32=raw_f32.astype(np.uint8, copy=False).tobytes(),
        rmse=float(rmse),
        outlier_count=int(outlier_count),
    )


def _level_from_descriptor(
    descriptor: Any,
    payload: bytes,
    used_ranges: list[tuple[int, int]],
) -> TPRQLevel:
    if not isinstance(descriptor, dict):
        raise ValueError("TPRQ level descriptor must be an object")
    mode = descriptor.get("mode")
    shape = descriptor.get("shape")
    relative_rmse = descriptor.get("relative_rmse")
    if (
        mode not in ("direct", "predictive")
        or not isinstance(shape, list) or len(shape) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in shape)
        or not isinstance(relative_rmse, (int, float))
        or not math.isfinite(float(relative_rmse)) or relative_rmse < 0
    ):
        raise ValueError("Invalid TPRQ level descriptor header")
    normalized_shape = (int(shape[0]), int(shape[1]))
    if mode == "direct":
        plane = _plane_from_descriptor(
            descriptor.get("direct"), payload, used_ranges
        )
        return TPRQLevel(
            mode="direct",
            shape=normalized_shape,
            direct=plane,
            relative_rmse=float(relative_rmse),
        )

    pair_count = descriptor.get("pair_count")
    if isinstance(pair_count, bool) or not isinstance(pair_count, int) or pair_count < 1:
        raise ValueError("Invalid TPRQ predictive pair_count")
    mean_slope = _read_segment(payload, descriptor.get("mean_slope"), used_ranges)
    mean_bias = _read_segment(payload, descriptor.get("mean_bias"), used_ranges)
    diff_slope = _read_segment(payload, descriptor.get("diff_slope"), used_ranges)
    diff_bias = _read_segment(payload, descriptor.get("diff_bias"), used_ranges)
    for array in (mean_slope, mean_bias, diff_slope, diff_bias):
        if array.ndim != 1 or array.shape != (normalized_shape[1],):
            raise ValueError("TPRQ predictor coefficient shape mismatch")
    mean_error = _plane_from_descriptor(
        descriptor.get("mean_error"), payload, used_ranges
    )
    diff_error = _plane_from_descriptor(
        descriptor.get("diff_error"), payload, used_ranges
    )
    tail_desc = descriptor.get("tail")
    tail = (
        _plane_from_descriptor(tail_desc, payload, used_ranges)
        if tail_desc is not None
        else None
    )
    return TPRQLevel(
        mode="predictive",
        shape=normalized_shape,
        mean_slope=mean_slope,
        mean_bias=mean_bias,
        diff_slope=diff_slope,
        diff_bias=diff_bias,
        mean_error=mean_error,
        diff_error=diff_error,
        tail=tail,
        pair_count=int(pair_count),
        relative_rmse=float(relative_rmse),
    )


def deserialize_hel_tprq_payload(
    metadata: Any,
    payload: bytes,
    *,
    expected_tree_shapes: Mapping[str, tuple[tuple[int, ...], ...]],
) -> dict[str, np.ndarray]:
    """Decode TPRQ tree tensors from a validated RFS2 U8 payload.

    expected_tree_shapes must come from the live HEL model, not the untrusted
    archive descriptor. This prevents a forged manifest from requesting
    arbitrary large allocations.
    """
    if not isinstance(metadata, dict):
        raise ValueError("TPRQ parameter_codec metadata must be an object")
    if (
        metadata.get("format") != _FORMAT
        or isinstance(metadata.get("version"), bool)
        or metadata.get("version") != _VERSION
    ):
        raise ValueError("Unsupported TPRQ RFS2 bundle format/version")
    payload_bytes = metadata.get("payload_bytes")
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int):
        raise ValueError("TPRQ payload_bytes must be an integer")
    if payload_bytes != len(payload):
        raise ValueError("TPRQ payload byte count differs from its descriptor")
    trees_meta = metadata.get("quantized_groups")
    if not isinstance(trees_meta, dict) or set(trees_meta) != set(expected_tree_shapes):
        raise ValueError("TPRQ group set differs from the live HEL model")
    used_ranges: list[tuple[int, int]] = []
    result: dict[str, np.ndarray] = {}
    for group, expected_shapes in expected_tree_shapes.items():
        if group not in _SUPPORTED_GROUPS:
            raise ValueError(f"Unsupported TPRQ residual group: {group}")
        tree_meta = trees_meta[group]
        if not isinstance(tree_meta, dict):
            raise ValueError("TPRQ tree descriptor must be an object")
        shapes = tree_meta.get("original_shapes")
        if (
            not isinstance(shapes, list)
            or len(shapes) != len(expected_shapes)
            or any(
                not isinstance(shape, list)
                or len(shape) != 2
                or any(
                    isinstance(dimension, bool)
                    or not isinstance(dimension, int)
                    or dimension < 1
                    for dimension in shape
                )
                for shape in shapes
            )
            or shapes != [list(shape) for shape in expected_shapes]
        ):
            raise ValueError(f"TPRQ tree shape mismatch for {group}")
        max_error = tree_meta.get("max_relative_rmse")
        direct_bytes = tree_meta.get("direct_storage_bytes")
        squared_error = tree_meta.get("total_squared_error")
        squared_signal = tree_meta.get("total_squared_signal")
        if (
            not isinstance(max_error, (int, float)) or not math.isfinite(float(max_error))
            or not 0 <= max_error < 1
            or isinstance(direct_bytes, bool) or not isinstance(direct_bytes, int) or direct_bytes < 0
            or not isinstance(squared_error, (int, float)) or not math.isfinite(float(squared_error)) or squared_error < 0
            or not isinstance(squared_signal, (int, float)) or not math.isfinite(float(squared_signal)) or squared_signal < 0
        ):
            raise ValueError("Invalid TPRQ tree aggregate metadata")
        root = _plane_from_descriptor(tree_meta.get("root"), payload, used_ranges)
        levels_meta = tree_meta.get("levels")
        if not isinstance(levels_meta, list) or len(levels_meta) != len(expected_shapes) - 1:
            raise ValueError(f"TPRQ level count mismatch for {group}")
        levels = tuple(
            _level_from_descriptor(item, payload, used_ranges)
            for item in levels_meta
        )
        tree = TPRQTree(
            levels=levels,
            root=root,
            original_shapes=tuple((int(s[0]), int(s[1])) for s in shapes),
            max_relative_rmse=float(max_error),
            direct_storage_bytes=int(direct_bytes),
            total_squared_error=float(squared_error),
            total_squared_signal=float(squared_signal),
        )
        decoded = tree.decode()
        if len(decoded) != len(expected_shapes):
            raise ValueError(f"TPRQ decoded level count mismatch for {group}")
        if tree.relative_rmse > tree.max_relative_rmse + 1e-6:
            raise ValueError(f"TPRQ aggregate error budget exceeded for {group}")
        for index, value in enumerate(decoded):
            expected_shape = tuple(expected_shapes[index])
            if value.shape != expected_shape:
                raise ValueError(f"TPRQ decoded shape mismatch for {group}.{index}")
            result[f"{group}.{index}"] = value

    ordered = sorted(used_ranges)
    cursor = 0
    for start, end in ordered:
        if start != cursor or end < start:
            raise ValueError("TPRQ payload contains gaps, overlaps or reordered segments")
        cursor = end
    if cursor != len(payload):
        raise ValueError("TPRQ payload contains unreferenced trailing bytes")
    return result
