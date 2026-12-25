"""F4 CPU reference decoder for controlled-loss fractal weight blocks.

This module defines an isolated RFSRF3 approximate-block contract. It does not
change RFSRF1/RFSRF2 parsing and is not yet a physical archive reader/writer.
All numeric payloads are supplied as arrays resolved by the future graph reader.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

APPROX_SCHEMA = "RFSRF3_APPROX_BLOCK"
APPROX_SCHEMA_VERSION = 1
_ERROR_METRIC_ID = "RELATIVE_FROBENIUS_L2_V1"
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OUTPUT_DTYPES = {"F16", "BF16", "F32", "F64"}
_PROFILE_TO_RESIDUAL = {
    "AFFINE_ONLY": "none",
    "LOW_RANK": "low_rank",
    "SPARSE": "sparse_coo",
    "QUANTIZED_DENSE": "quantized_dense",
}
_ARITHMETIC_PROFILE = "CPU_REFERENCE_V1"
_ROUNDING_MODE = "ROUND_TO_NEAREST_EVEN"
_NONFINITE_POLICY = "REJECT"


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _reject_unknown_fields(
    value: Mapping[str, Any], allowed: set[str], label: str
) -> None:
    unknown = set(value) - allowed
    if unknown:
        rendered = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"Unknown {label} fields: {rendered}")


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _is_little_endian(dtype: np.dtype) -> bool:
    byteorder = np.dtype(dtype).byteorder
    return byteorder in ("<", "|") or (byteorder == "=" and np.little_endian)


def _shape(value: Any, label: str) -> tuple[int, int]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                   for dim in value)):
        raise ValueError(f"{label} must contain two positive integer dimensions")
    return int(value[0]), int(value[1])


def _canonical_source(source: np.ndarray, dtype_name: str) -> np.ndarray:
    value = np.asarray(source)
    if dtype_name == "BF16":
        if value.dtype.kind != "u" or value.dtype.itemsize != 2:
            raise TypeError("BF16 source must be supplied as uint16 bit patterns")
        return np.ascontiguousarray(value.astype(np.dtype("<u2"), copy=False))
    dtype_map = {
        "F16": np.dtype("<f2"),
        "F32": np.dtype("<f4"),
        "F64": np.dtype("<f8"),
    }
    expected = dtype_map[dtype_name]
    if value.dtype.kind != "f" or value.dtype.itemsize != expected.itemsize:
        raise TypeError(f"{dtype_name} source must use a {expected.itemsize}-byte floating dtype")
    return np.ascontiguousarray(value.astype(expected, copy=False))


def _to_compute(array: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "BF16":
        bits = np.ascontiguousarray(
            np.asarray(array, dtype=np.dtype("<u2")).astype(np.uint32)
        )
        return (bits << 16).view(np.float32)
    if dtype_name in ("F16", "F32"):
        return np.asarray(array, dtype=np.float32)
    return np.asarray(array, dtype=np.float64)


def _from_compute(array: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "F16":
        result = np.asarray(array, dtype=np.dtype("<f2"))
        if not np.isfinite(result).all():
            raise FloatingPointError("F16 reconstruction overflowed or became non-finite")
        return result
    if dtype_name == "F32":
        result = np.asarray(array, dtype=np.dtype("<f4"))
        if not np.isfinite(result).all():
            raise FloatingPointError("F32 reconstruction overflowed or became non-finite")
        return result
    if dtype_name == "F64":
        result = np.asarray(array, dtype=np.dtype("<f8"))
        if not np.isfinite(result).all():
            raise FloatingPointError("F64 reconstruction became non-finite")
        return result

    # IEEE round-to-nearest, ties-to-even for BF16 conversion.
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    if not np.isfinite(value).all():
        raise FloatingPointError("BF16 reconstruction became non-finite")
    bits = value.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    rounded = bits + rounding_bias
    result = (rounded >> 16).astype(np.dtype("<u2"))
    restored = _to_compute(result, "BF16")
    if not np.isfinite(restored).all():
        raise FloatingPointError("BF16 reconstruction overflowed")
    return result


def _payload(
    payloads: Mapping[str, np.ndarray],
    key: Any,
    label: str,
) -> np.ndarray:
    if not isinstance(key, str) or not key:
        raise ValueError(f"{label} must name a non-empty payload key")
    try:
        value = payloads[key]
    except KeyError as exc:
        raise KeyError(f"Missing approximate payload {key!r} for {label}") from exc
    if not isinstance(value, np.ndarray):
        raise TypeError(f"Approximate payload {key!r} must be a NumPy array")
    return value


def _validate_error_contract(error: Any) -> None:
    fields = _require_mapping(error, "error")
    _reject_unknown_fields(
        fields,
        {
            "metric_id", "relative_l2", "max_abs_error", "rmse",
            "cosine_similarity", "error_budget", "quality_gate",
        },
        "error",
    )
    if fields.get("metric_id") != _ERROR_METRIC_ID:
        raise ValueError(f"Unsupported error metric: {fields.get('metric_id')!r}")
    relative_l2 = _finite_number(fields.get("relative_l2"), "error.relative_l2")
    max_abs = _finite_number(fields.get("max_abs_error"), "error.max_abs_error")
    rmse = _finite_number(fields.get("rmse"), "error.rmse")
    cosine = _finite_number(fields.get("cosine_similarity"), "error.cosine_similarity")
    budget = _finite_number(fields.get("error_budget"), "error.error_budget")
    if min(relative_l2, max_abs, rmse, budget) < 0:
        raise ValueError("Error metrics and error_budget must be non-negative")
    if not -1.000001 <= cosine <= 1.000001:
        raise ValueError("error.cosine_similarity must be in [-1, 1]")
    if relative_l2 > budget:
        raise ValueError("Approximate block exceeds its declared relative-L2 error budget")
    if fields.get("quality_gate") != "APPROVED":
        raise ValueError("Approximate block does not carry an APPROVED quality_gate")


def validate_approximate_descriptor(
    descriptor: Mapping[str, Any],
    payloads: Mapping[str, np.ndarray] | None = None,
    *,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> tuple[tuple[int, int], str]:
    """Validate the version-1 JSON descriptor and referenced array contracts.

    This validates schema consistency and the declared quality gate. It cannot
    independently prove target error metrics because the original target block
    is intentionally not required by the decoder.
    """
    if (isinstance(max_payload_bytes, bool)
            or not isinstance(max_payload_bytes, int) or max_payload_bytes <= 0):
        raise ValueError("max_payload_bytes must be a positive integer")
    payload_mapping: Mapping[str, np.ndarray] | None = None
    if payloads is not None:
        payload_mapping = _require_mapping(payloads, "payloads")
        supplied_payload_bytes = 0
        for key, value in payload_mapping.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Approximate payload keys must be non-empty strings")
            if not isinstance(value, np.ndarray):
                raise TypeError(f"Approximate payload {key!r} must be a NumPy array")
            supplied_payload_bytes += int(value.nbytes)
            if supplied_payload_bytes > max_payload_bytes:
                raise MemoryError(
                    f"Approximate payload arrays exceed max_payload_bytes={max_payload_bytes}"
                )

    item = _require_mapping(descriptor, "descriptor")
    _reject_unknown_fields(
        item,
        {
            "schema", "schema_version", "shape", "dtype",
            "arithmetic_profile", "accumulator_dtype", "rounding_mode",
            "nonfinite_policy", "profile", "source", "target_sha256",
            "affine", "residual", "error", "reconstructed_sha256",
        },
        "descriptor",
    )
    if item.get("schema") != APPROX_SCHEMA:
        raise ValueError(f"Unsupported approximate schema: {item.get('schema')!r}")
    schema_version = item.get("schema_version")
    if (isinstance(schema_version, bool) or not isinstance(schema_version, int)
            or schema_version != APPROX_SCHEMA_VERSION):
        raise ValueError(f"Unsupported approximate schema version: {schema_version!r}")

    shape = _shape(item.get("shape"), "shape")
    dtype_name = item.get("dtype")
    if dtype_name not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported approximate output dtype: {dtype_name!r}")
    expected_accumulator = "F64" if dtype_name == "F64" else "F32"
    if item.get("arithmetic_profile") != _ARITHMETIC_PROFILE:
        raise ValueError("Unsupported approximate arithmetic_profile")
    if item.get("accumulator_dtype") != expected_accumulator:
        raise ValueError(
            f"{dtype_name} requires accumulator_dtype={expected_accumulator}"
        )
    if item.get("rounding_mode") != _ROUNDING_MODE:
        raise ValueError("Unsupported approximate rounding_mode")
    if item.get("nonfinite_policy") != _NONFINITE_POLICY:
        raise ValueError("Unsupported approximate nonfinite_policy")

    profile = item.get("profile")
    if profile not in _PROFILE_TO_RESIDUAL:
        raise ValueError(f"Unsupported approximate profile: {profile!r}")

    source = _require_mapping(item.get("source"), "source")
    _reject_unknown_fields(source, {"shape", "transform", "sha256"}, "source")
    source_shape = _shape(source.get("shape"), "source.shape")
    transform = source.get("transform")
    if transform == "identity":
        if source_shape != shape:
            raise ValueError("identity source shape must match target shape")
    elif transform == "transpose_2d":
        if source_shape != (shape[1], shape[0]):
            raise ValueError("transpose_2d source shape must reverse target shape")
    else:
        raise ValueError(f"Unsupported source transform: {transform!r}")
    source_digest = source.get("sha256")
    if not isinstance(source_digest, str) or not _HEX_SHA256.fullmatch(source_digest):
        raise ValueError("source.sha256 must be a lowercase SHA-256 digest")
    target_digest = item.get("target_sha256")
    if not isinstance(target_digest, str) or not _HEX_SHA256.fullmatch(target_digest):
        raise ValueError("target_sha256 must be a lowercase SHA-256 digest")

    affine = _require_mapping(item.get("affine"), "affine")
    _finite_number(affine.get("scale"), "affine.scale")
    bias_mode = affine.get("bias_mode")
    if bias_mode == "none":
        allowed_affine_fields = {"scale", "bias_mode"}
    elif bias_mode == "scalar":
        allowed_affine_fields = {"scale", "bias_mode", "bias"}
    elif bias_mode == "output_channel":
        allowed_affine_fields = {"scale", "bias_mode", "bias_key", "bias_dtype"}
    else:
        allowed_affine_fields = {"scale", "bias_mode"}
    _reject_unknown_fields(affine, allowed_affine_fields, "affine")
    if bias_mode == "none":
        if "bias" in affine or "bias_key" in affine:
            raise ValueError("bias fields are forbidden when bias_mode='none'")
    elif bias_mode == "scalar":
        if "bias" not in affine:
            raise ValueError("scalar bias_mode requires affine.bias")
        _finite_number(affine["bias"], "affine.bias")
        if "bias_key" in affine:
            raise ValueError("scalar bias must not reference an array payload")
    elif bias_mode == "output_channel":
        if "bias_key" not in affine:
            raise ValueError("output_channel bias_mode requires affine.bias_key")
        if affine.get("bias_dtype") not in ("F32", "F64"):
            raise ValueError("output_channel bias_dtype must be F32 or F64")
        if "bias" in affine:
            raise ValueError("output_channel bias must use a payload reference")
    else:
        raise ValueError(f"Unsupported affine.bias_mode: {bias_mode!r}")

    residual = _require_mapping(item.get("residual"), "residual")
    residual_kind = residual.get("kind")
    allowed_residual_fields = {
        "none": {"kind"},
        "low_rank": {"kind", "rank", "factor_dtype", "u_key", "v_key"},
        "sparse_coo": {
            "kind", "nnz", "rows_key", "cols_key", "values_key",
            "index_dtype", "value_dtype",
        },
        "quantized_dense": {
            "kind", "bits", "signed", "zero_point", "values_key",
            "scales_key", "scale_dtype", "group_axis", "group_size",
        },
    }
    if residual_kind not in allowed_residual_fields:
        raise ValueError(f"Unsupported residual kind: {residual_kind!r}")
    _reject_unknown_fields(
        residual, allowed_residual_fields[residual_kind], "residual"
    )
    if residual_kind != _PROFILE_TO_RESIDUAL[profile]:
        raise ValueError(
            f"Profile {profile!r} requires residual kind "
            f"{_PROFILE_TO_RESIDUAL[profile]!r}"
        )
    if residual_kind == "low_rank":
        rank = _positive_int(residual.get("rank"), "residual.rank")
        if rank > min(shape):
            raise ValueError("Low-rank residual rank exceeds matrix dimensions")
        for field in ("u_key", "v_key"):
            if not isinstance(residual.get(field), str) or not residual[field]:
                raise ValueError(f"residual.{field} must be a non-empty payload key")
        if residual.get("factor_dtype") not in ("F32", "F64"):
            raise ValueError("low-rank factor_dtype must be F32 or F64")
    elif residual_kind == "sparse_coo":
        nnz = residual.get("nnz")
        if isinstance(nnz, bool) or not isinstance(nnz, int) or nnz < 0:
            raise ValueError("residual.nnz must be a non-negative integer")
        for field in ("rows_key", "cols_key", "values_key"):
            if not isinstance(residual.get(field), str) or not residual[field]:
                raise ValueError(f"residual.{field} must be a non-empty payload key")
        if residual.get("index_dtype") not in ("I32", "I64"):
            raise ValueError("sparse index_dtype must be I32 or I64")
        if residual.get("value_dtype") not in ("F32", "F64"):
            raise ValueError("sparse value_dtype must be F32 or F64")
    elif residual_kind == "quantized_dense":
        bits = residual.get("bits")
        if (isinstance(bits, bool) or not isinstance(bits, int) or bits != 8
                or residual.get("signed") is not True):
            raise ValueError("Version-1 quantized residual requires signed INT8")
        zero_point = residual.get("zero_point")
        if (isinstance(zero_point, bool) or not isinstance(zero_point, int)
                or zero_point != 0):
            raise ValueError("Version-1 symmetric INT8 residual requires integer zero_point=0")
        if residual.get("scale_dtype") not in ("F32", "F64"):
            raise ValueError("quantized scale_dtype must be F32 or F64")
        if not isinstance(residual.get("values_key"), str) or not residual["values_key"]:
            raise ValueError("quantized residual requires values_key")
        if not isinstance(residual.get("scales_key"), str) or not residual["scales_key"]:
            raise ValueError("quantized residual requires scales_key")
        group_axis = residual.get("group_axis")
        group_size = residual.get("group_size")
        if group_axis is None:
            if group_size is not None:
                raise ValueError("per-tensor quantization must not specify group_size")
        else:
            if (isinstance(group_axis, bool) or not isinstance(group_axis, int)
                    or group_axis not in (0, 1)):
                raise ValueError("quantized group_axis must be null, 0 or 1")
            _positive_int(group_size, "residual.group_size")

    _validate_error_contract(item.get("error"))
    reconstructed_digest = item.get("reconstructed_sha256")
    if reconstructed_digest is not None and (
        not isinstance(reconstructed_digest, str)
        or not _HEX_SHA256.fullmatch(reconstructed_digest)
    ):
        raise ValueError("reconstructed_sha256 must be a lowercase SHA-256 digest")

    if payload_mapping is not None:
        expected_payload_keys: set[str] = set()
        if bias_mode == "output_channel":
            expected_payload_keys.add(affine["bias_key"])
        if residual_kind == "low_rank":
            expected_payload_keys.update((residual["u_key"], residual["v_key"]))
        elif residual_kind == "sparse_coo":
            expected_payload_keys.update((
                residual["rows_key"], residual["cols_key"], residual["values_key"]
            ))
        elif residual_kind == "quantized_dense":
            expected_payload_keys.update((residual["values_key"], residual["scales_key"]))
        actual_payload_keys = set(payload_mapping)
        if actual_payload_keys != expected_payload_keys:
            missing = sorted(expected_payload_keys - actual_payload_keys)
            extra = sorted(actual_payload_keys - expected_payload_keys)
            raise ValueError(
                f"Approximate payload key mismatch: missing={missing}, extra={extra}"
            )
        if bias_mode == "output_channel":
            bias = _payload(payloads, affine.get("bias_key"), "affine.bias_key")
            expected_bias_itemsize = 4 if affine["bias_dtype"] == "F32" else 8
            if (bias.shape != (shape[0],) or bias.dtype.kind != "f"
                    or bias.dtype.itemsize != expected_bias_itemsize
                    or not _is_little_endian(bias.dtype)):
                raise ValueError("output-channel bias payload dtype/shape mismatch")
            if not np.isfinite(bias).all():
                raise ValueError("Output-channel bias payload contains non-finite values")
        if residual_kind == "low_rank":
            u = _payload(payloads, residual.get("u_key"), "residual.u_key")
            v = _payload(payloads, residual.get("v_key"), "residual.v_key")
            rank = int(residual["rank"])
            expected_factor_itemsize = 4 if residual["factor_dtype"] == "F32" else 8
            if u.shape != (shape[0], rank) or v.shape != (shape[1], rank):
                raise ValueError("Low-rank factors have incompatible shapes")
            if (u.dtype.kind != "f" or v.dtype.kind != "f"
                    or u.dtype.itemsize != expected_factor_itemsize
                    or v.dtype.itemsize != expected_factor_itemsize
                    or not _is_little_endian(u.dtype)
                    or not _is_little_endian(v.dtype)):
                raise TypeError("Low-rank factor payload dtype/shape mismatch")
            if not np.isfinite(u).all() or not np.isfinite(v).all():
                raise ValueError("Low-rank factor payloads must be finite")
        elif residual_kind == "sparse_coo":
            rows = _payload(payloads, residual.get("rows_key"), "residual.rows_key")
            cols = _payload(payloads, residual.get("cols_key"), "residual.cols_key")
            values = _payload(payloads, residual.get("values_key"), "residual.values_key")
            nnz = int(residual["nnz"])
            if rows.shape != (nnz,) or cols.shape != (nnz,) or values.shape != (nnz,):
                raise ValueError("Sparse COO arrays must each have shape [nnz]")
            expected_index_itemsize = 4 if residual["index_dtype"] == "I32" else 8
            expected_value_itemsize = 4 if residual["value_dtype"] == "F32" else 8
            if (rows.dtype.kind != "i" or cols.dtype.kind != "i"
                    or rows.dtype.itemsize != expected_index_itemsize
                    or cols.dtype.itemsize != expected_index_itemsize
                    or not _is_little_endian(rows.dtype)
                    or not _is_little_endian(cols.dtype)):
                raise TypeError("Sparse COO index payload must match declared signed integer dtype")
            if (values.dtype.kind != "f" or values.dtype.itemsize != expected_value_itemsize
                    or not _is_little_endian(values.dtype)):
                raise TypeError("Sparse COO value payload dtype mismatch")
            if not np.isfinite(values).all():
                raise ValueError("Sparse COO values must be finite")
            if nnz:
                if int(rows.min()) < 0 or int(rows.max()) >= shape[0]:
                    raise ValueError("Sparse COO row index is out of bounds")
                if int(cols.min()) < 0 or int(cols.max()) >= shape[1]:
                    raise ValueError("Sparse COO column index is out of bounds")
                row_order_ok = rows[1:] >= rows[:-1]
                same_row = rows[1:] == rows[:-1]
                col_order_ok = (~same_row) | (cols[1:] > cols[:-1])
                if not np.all(row_order_ok & col_order_ok):
                    raise ValueError("Sparse COO indices must be strictly row-major sorted and unique")
        elif residual_kind == "quantized_dense":
            q = _payload(payloads, residual.get("values_key"), "residual.values_key")
            scales = _payload(payloads, residual.get("scales_key"), "residual.scales_key")
            if q.shape != shape or q.dtype != np.dtype("i1"):
                raise TypeError("Quantized residual values must be an INT8 matrix matching target shape")
            if np.any(q < -127):
                raise ValueError("Symmetric INT8 residual values must be in [-127, 127]")
            expected_scale_itemsize = 4 if residual["scale_dtype"] == "F32" else 8
            if (scales.dtype.kind != "f" or scales.dtype.itemsize != expected_scale_itemsize
                    or not _is_little_endian(scales.dtype)):
                raise TypeError("Quantized residual scale payload dtype mismatch")
            group_axis = residual.get("group_axis")
            if group_axis is None:
                if scales.shape not in ((), (1,)):
                    raise ValueError("Per-tensor quantization scale must be scalar or shape [1]")
            else:
                group_size = int(residual["group_size"])
                expected_groups = math.ceil(shape[group_axis] / group_size)
                if scales.shape != (expected_groups,):
                    raise ValueError("Quantized group scale count does not match group geometry")
            if not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError("Quantized residual scales must be finite and positive")

    return shape, str(dtype_name)


def decode_approximate_block(
    source: np.ndarray,
    descriptor: Mapping[str, Any],
    payloads: Mapping[str, np.ndarray],
    *,
    max_output_bytes: int = 64 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> np.ndarray:
    """Decode one approved RFSRF3 approximate matrix block on CPU.

    The output is stored in the dtype declared by the descriptor. F16/BF16/F32
    accumulate in FP32; F64 accumulates in FP64. The original target tensor is
    not needed and is not reconstructed. The error metadata is checked for
    internal consistency but cannot be independently re-measured here.
    """
    for limit_name, limit in (
        ("max_output_bytes", max_output_bytes),
        ("max_payload_bytes", max_payload_bytes),
    ):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"{limit_name} must be a positive integer")
    descriptor_mapping = _require_mapping(descriptor, "descriptor")
    preflight_shape = _shape(descriptor_mapping.get("shape"), "shape")
    preflight_dtype = descriptor_mapping.get("dtype")
    if preflight_dtype not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported approximate output dtype: {preflight_dtype!r}")
    itemsize = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}[preflight_dtype]
    output_bytes = math.prod(preflight_shape) * itemsize
    if output_bytes > max_output_bytes:
        raise MemoryError(
            f"Approximate output block requires {output_bytes} bytes; "
            f"max_output_bytes={max_output_bytes}"
        )
    shape, dtype_name = validate_approximate_descriptor(
        descriptor_mapping, payloads, max_payload_bytes=max_payload_bytes
    )

    source_meta = descriptor["source"]
    source_array = np.asarray(source)
    if tuple(source_array.shape) != tuple(source_meta["shape"]):
        raise ValueError("Source array shape does not match approximate descriptor")
    canonical_source = _canonical_source(source_array, dtype_name)
    source_digest = hashlib.sha256(
        memoryview(canonical_source).cast("B")
    ).hexdigest()
    if source_digest != source_meta["sha256"]:
        raise ValueError("Approximate source SHA-256 mismatch")

    affine = descriptor["affine"]
    residual = descriptor["residual"]

    compute_dtype = np.float64 if dtype_name == "F64" else np.float32
    source_values = _to_compute(canonical_source, dtype_name)
    if not np.isfinite(source_values).all():
        raise ValueError("F4 reference decoder requires finite source values")

    if source_meta["transform"] == "transpose_2d":
        base = source_values.T
    else:
        base = source_values
    base = np.asarray(base, dtype=compute_dtype)
    scale = compute_dtype(_finite_number(affine["scale"], "affine.scale"))
    reconstructed = np.asarray(base * scale, dtype=compute_dtype)

    bias_mode = affine["bias_mode"]
    if bias_mode == "scalar":
        scalar_bias = compute_dtype(_finite_number(affine["bias"], "affine.bias"))
        reconstructed += scalar_bias
    elif bias_mode == "output_channel":
        bias = _payload(payloads, affine["bias_key"], "affine.bias_key")
        bias_values = np.asarray(bias, dtype=compute_dtype)
        if not np.isfinite(bias_values).all():
            raise ValueError("Output-channel bias contains non-finite values")
        reconstructed += bias_values.reshape(shape[0], 1)

    residual_kind = residual["kind"]
    if residual_kind == "low_rank":
        u = np.asarray(_payload(payloads, residual["u_key"], "residual.u_key"), dtype=compute_dtype)
        v = np.asarray(_payload(payloads, residual["v_key"], "residual.v_key"), dtype=compute_dtype)
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Low-rank factors contain non-finite values")
        reconstructed += u @ v.T
    elif residual_kind == "sparse_coo":
        rows = _payload(payloads, residual["rows_key"], "residual.rows_key").astype(np.intp, copy=False)
        cols = _payload(payloads, residual["cols_key"], "residual.cols_key").astype(np.intp, copy=False)
        values = _payload(payloads, residual["values_key"], "residual.values_key")
        if values.size:
            reconstructed[rows, cols] += values
    elif residual_kind == "quantized_dense":
        q = _payload(payloads, residual["values_key"], "residual.values_key")
        scales = np.asarray(
            _payload(payloads, residual["scales_key"], "residual.scales_key"),
            dtype=compute_dtype,
        )
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise FloatingPointError(
                "Quantized scales are not representable in the accumulator dtype"
            )
        group_axis = residual.get("group_axis")
        group_size = residual.get("group_size")
        for row_index in range(shape[0]):
            q_row = q[row_index].astype(compute_dtype)
            if group_axis is None:
                q_row *= scales.reshape(-1)[0]
            elif group_axis == 0:
                q_row *= scales[row_index // int(group_size)]
            else:
                for group_index, group_scale in enumerate(scales):
                    start = group_index * int(group_size)
                    stop = min(shape[1], start + int(group_size))
                    q_row[start:stop] *= group_scale
            reconstructed[row_index] += q_row
            del q_row

    if reconstructed.shape != shape:
        raise ValueError("Decoded approximate matrix shape mismatch")
    if not np.isfinite(reconstructed).all():
        raise FloatingPointError("Approximate reconstruction became non-finite")
    output = _from_compute(reconstructed, dtype_name)

    expected_digest = descriptor.get("reconstructed_sha256")
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or not _HEX_SHA256.fullmatch(expected_digest):
            raise ValueError("reconstructed_sha256 must be a lowercase SHA-256 digest")
        canonical_output = np.ascontiguousarray(output)
        output_digest = hashlib.sha256(
            memoryview(canonical_output).cast("B")
        ).hexdigest()
        if output_digest != expected_digest:
            raise ValueError("Approximate reconstructed SHA-256 mismatch")
    return output


def apply_approximate_linear(
    source: np.ndarray,
    descriptor: Mapping[str, Any],
    payloads: Mapping[str, np.ndarray],
    inputs: np.ndarray,
    *,
    max_result_bytes: int = 256 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
    max_scratch_bytes: int = 64 * 1024 * 1024,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply one approximate matrix block without reconstructing its target.

    Inputs use column-batch layout X=[in_features, batch]. The CPU reference
    supports AFFINE_ONLY, LOW_RANK, SPARSE and QUANTIZED_DENSE. Sparse COO is
    accumulated by nonzero entry; quantized dense residuals are dequantized and
    multiplied one output row at a time. The returned array uses the accumulator
    dtype (F32 for F16/BF16/F32 storage, F64 for F64 storage).

    This evaluates the factorized expression directly in accumulator dtype. It
    does not first round every reconstructed target-weight element to storage
    dtype as decode_approximate_block() does. Therefore this result is not
    guaranteed to equal decode_approximate_block(...) @ inputs; the fitter's
    relative-L2 budget is weight-level, not an operator-error guarantee.
    """
    for limit_name, limit in (
        ("max_result_bytes", max_result_bytes),
        ("max_payload_bytes", max_payload_bytes),
        ("max_scratch_bytes", max_scratch_bytes),
    ):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"{limit_name} must be a positive integer")

    descriptor_mapping = _require_mapping(descriptor, "descriptor")
    shape = _shape(descriptor_mapping.get("shape"), "shape")
    dtype_name = descriptor_mapping.get("dtype")
    if dtype_name not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported approximate output dtype: {dtype_name!r}")
    compute_dtype = np.float64 if dtype_name == "F64" else np.float32
    compute_itemsize = 8 if dtype_name == "F64" else 4
    storage_itemsize = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}[dtype_name]

    input_array = np.asarray(inputs)
    if input_array.ndim != 2 or input_array.shape[0] != shape[1] or input_array.shape[1] <= 0:
        raise ValueError(
            f"inputs must have shape [in_features, batch] with "
            f"in_features={shape[1]} and non-zero batch"
        )
    if input_array.dtype.kind != "f":
        raise TypeError("inputs must use a floating-point dtype")
    batch = int(input_array.shape[1])
    result_bytes = shape[0] * batch * compute_itemsize
    if result_bytes > max_result_bytes:
        raise MemoryError(
            f"Linear result requires {result_bytes} bytes; "
            f"max_result_bytes={max_result_bytes}"
        )

    shape, dtype_name = validate_approximate_descriptor(
        descriptor_mapping, payloads, max_payload_bytes=max_payload_bytes
    )
    profile = descriptor_mapping["profile"]
    if profile not in ("AFFINE_ONLY", "LOW_RANK", "SPARSE", "QUANTIZED_DENSE"):
        raise NotImplementedError(f"L2 CPU reference does not support {profile}")

    source_meta = descriptor_mapping["source"]
    source_array = np.asarray(source)
    if tuple(source_array.shape) != tuple(source_meta["shape"]):
        raise ValueError("Source array shape does not match approximate descriptor")

    affine = descriptor_mapping["affine"]
    if affine["bias_mode"] == "output_channel":
        expected_bias_dtype = "F64" if dtype_name == "F64" else "F32"
        if affine["bias_dtype"] != expected_bias_dtype:
            raise ValueError(
                "L2 reference requires output-channel bias dtype "
                f"{expected_bias_dtype}"
            )
    affine_scratch_preflight = (
        2 * batch * compute_itemsize
        if affine["bias_mode"] in ("scalar", "output_channel") else 0
    )
    residual_scratch_preflight = 0
    if profile == "LOW_RANK":
        rank_preflight = int(descriptor_mapping["residual"]["rank"])
        residual_scratch_preflight = (
            rank_preflight * batch * compute_itemsize
            + batch * compute_itemsize
        )
    elif profile == "SPARSE":
        residual_scratch_preflight = batch * compute_itemsize
    elif profile == "QUANTIZED_DENSE":
        qscale_payload = _payload(
            payloads, descriptor_mapping["residual"]["scales_key"],
            "residual.scales_key",
        )
        expected_scale_numpy_dtype = np.dtype(
            "<f8" if compute_itemsize == 8 else "<f4"
        )
        qscale_copy_bytes = (
            int(qscale_payload.nbytes)
            if qscale_payload.dtype != expected_scale_numpy_dtype else 0
        )
        residual_scratch_preflight = (
            shape[1] * compute_itemsize
            + batch * compute_itemsize
            + qscale_copy_bytes
        )
    source_compute_bytes = (
        shape[0] * shape[1] * compute_itemsize
        if dtype_name in ("F16", "BF16") else 0
    )
    source_staging_bytes = shape[0] * shape[1] * storage_itemsize
    input_compute_bytes = shape[1] * batch * compute_itemsize
    branch_scratch_preflight = max(
        affine_scratch_preflight, residual_scratch_preflight
    )
    scratch_preflight = (
        source_staging_bytes + source_compute_bytes
        + input_compute_bytes + branch_scratch_preflight
    )
    if scratch_preflight > max_scratch_bytes:
        raise MemoryError(
            f"{profile} requires at least {scratch_preflight} local scratch bytes "
            f"(source staging, source accumulator, input and branch); "
            f"max_scratch_bytes={max_scratch_bytes}"
        )

    canonical_source = _canonical_source(source_array, dtype_name)
    source_digest = hashlib.sha256(
        memoryview(canonical_source).cast("B")
    ).hexdigest()
    if source_digest != source_meta["sha256"]:
        raise ValueError("Approximate source SHA-256 mismatch")
    x = np.ascontiguousarray(input_array.astype(compute_dtype, copy=False))
    if not np.isfinite(x).all():
        raise ValueError("Linear inputs must contain only finite values")
    source_values = _to_compute(canonical_source, dtype_name)
    if not np.isfinite(source_values).all():
        raise ValueError("F4 reference operator requires finite source values")

    base = source_values.T if source_meta["transform"] == "transpose_2d" else source_values
    output = np.asarray(base @ x, dtype=compute_dtype)
    affine = descriptor_mapping["affine"]
    scale = compute_dtype(_finite_number(affine["scale"], "affine.scale"))
    output *= scale

    scratch_peak_bytes = (
        source_staging_bytes + source_compute_bytes + input_compute_bytes
    )
    bias_mode = affine["bias_mode"]
    if bias_mode in ("scalar", "output_channel"):
        row_scratch_bytes = batch * compute_itemsize
        required_bias_scratch = 2 * row_scratch_bytes
        if required_bias_scratch > max_scratch_bytes:
            raise MemoryError(
                "Affine weight-offset input sum and one row contribution exceed "
                "max_scratch_bytes"
            )
        input_sum = np.sum(x, axis=0, dtype=compute_dtype)
        row_contribution = np.empty((batch,), dtype=compute_dtype)
        if bias_mode == "scalar":
            scalar_bias = compute_dtype(_finite_number(affine["bias"], "affine.bias"))
            np.multiply(scalar_bias, input_sum, out=row_contribution)
            for row_index in range(shape[0]):
                output[row_index] += row_contribution
        else:
            bias_values = _payload(payloads, affine["bias_key"], "affine.bias_key")
            for row_index in range(shape[0]):
                np.multiply(bias_values[row_index], input_sum, out=row_contribution)
                output[row_index] += row_contribution
        scratch_peak_bytes = (
            source_staging_bytes + source_compute_bytes
            + input_compute_bytes + required_bias_scratch
        )
        del row_contribution
        del input_sum
    rank = 0
    sparse_nnz = 0
    quantized_dequant_ops = 0
    if profile == "LOW_RANK":
        residual = descriptor_mapping["residual"]
        expected_factor_dtype = "F64" if dtype_name == "F64" else "F32"
        if residual["factor_dtype"] != expected_factor_dtype:
            raise ValueError(
                "L2 reference requires low-rank factors in accumulator dtype "
                f"{expected_factor_dtype}"
            )
        u = _payload(payloads, residual["u_key"], "residual.u_key")
        v = _payload(payloads, residual["v_key"], "residual.v_key")
        rank = int(residual["rank"])
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Low-rank factors contain non-finite values")
        intermediate_bytes = rank * batch * compute_itemsize
        minimum_row_bytes = batch * compute_itemsize
        if (source_staging_bytes + source_compute_bytes + input_compute_bytes
                + intermediate_bytes + minimum_row_bytes > max_scratch_bytes):
            raise MemoryError(
                "Low-rank intermediate and one output row exceed max_scratch_bytes"
            )
        low_rank_intermediate = v.T @ x
        scratch_peak_bytes = max(
            scratch_peak_bytes,
            source_staging_bytes + source_compute_bytes + input_compute_bytes
            + intermediate_bytes,
        )
        rows_per_tile = max(
            1,
            (max_scratch_bytes - source_staging_bytes - source_compute_bytes
             - input_compute_bytes - intermediate_bytes) // minimum_row_bytes,
        )
        for row_start in range(0, shape[0], rows_per_tile):
            row_stop = min(shape[0], row_start + rows_per_tile)
            contribution = u[row_start:row_stop] @ low_rank_intermediate
            output[row_start:row_stop] += contribution
            scratch_peak_bytes = max(
                scratch_peak_bytes,
                source_staging_bytes + source_compute_bytes + input_compute_bytes
                + intermediate_bytes + contribution.nbytes,
            )
            del contribution
        del low_rank_intermediate

    elif profile == "SPARSE":
        residual = descriptor_mapping["residual"]
        expected_value_dtype = "F64" if dtype_name == "F64" else "F32"
        if residual["value_dtype"] != expected_value_dtype:
            raise ValueError(
                "L2 reference requires sparse values in accumulator dtype "
                f"{expected_value_dtype}"
            )
        rows = _payload(payloads, residual["rows_key"], "residual.rows_key")
        cols = _payload(payloads, residual["cols_key"], "residual.cols_key")
        values = _payload(payloads, residual["values_key"], "residual.values_key")
        row_scratch_bytes = batch * compute_itemsize
        if (source_staging_bytes + source_compute_bytes + input_compute_bytes
                + row_scratch_bytes > max_scratch_bytes):
            raise MemoryError("One sparse output-row contribution exceeds max_scratch_bytes")
        contribution = np.empty((batch,), dtype=compute_dtype)
        sparse_nnz = int(values.size)
        for index in range(sparse_nnz):
            np.multiply(
                values[index],
                x[int(cols[index])],
                out=contribution,
            )
            output[int(rows[index])] += contribution
        scratch_peak_bytes = max(
            scratch_peak_bytes,
            source_staging_bytes + source_compute_bytes
            + input_compute_bytes + row_scratch_bytes,
        )
        del contribution

    elif profile == "QUANTIZED_DENSE":
        residual = descriptor_mapping["residual"]
        expected_scale_dtype = "F64" if dtype_name == "F64" else "F32"
        if residual["scale_dtype"] != expected_scale_dtype:
            raise ValueError(
                "L2 reference requires quantized scales in accumulator dtype "
                f"{expected_scale_dtype}"
            )
        quantized = _payload(payloads, residual["values_key"], "residual.values_key")
        scales_payload = _payload(payloads, residual["scales_key"], "residual.scales_key")
        scales = np.asarray(scales_payload, dtype=compute_dtype)
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Quantized residual scales are not finite and positive")
        group_axis = residual.get("group_axis")
        group_size = residual.get("group_size")
        scale_copy_bytes = (
            scales.nbytes if not np.shares_memory(scales, scales_payload) else 0
        )
        row_scratch_bytes = (
            shape[1] * compute_itemsize
            + batch * compute_itemsize
            + scale_copy_bytes
        )
        if (source_staging_bytes + source_compute_bytes + input_compute_bytes
                + row_scratch_bytes > max_scratch_bytes):
            raise MemoryError(
                "One dequantized row, scale data and output contribution exceed "
                "max_scratch_bytes"
            )
        quantized_dequant_ops = shape[0] * shape[1]
        for row_index in range(shape[0]):
            residual_row = quantized[row_index].astype(compute_dtype)
            if group_axis is None:
                residual_row *= scales.reshape(-1)[0]
            elif group_axis == 0:
                residual_row *= scales[row_index // int(group_size)]
            else:
                for group_index, group_scale in enumerate(scales):
                    start = group_index * int(group_size)
                    stop = min(shape[1], start + int(group_size))
                    residual_row[start:stop] *= group_scale
            contribution = residual_row @ x
            output[row_index] += contribution
            del residual_row
            del contribution
        scratch_peak_bytes = max(
            scratch_peak_bytes,
            source_staging_bytes + source_compute_bytes
            + input_compute_bytes + row_scratch_bytes,
        )

    if not np.isfinite(output).all():
        raise FloatingPointError("Structured linear output became non-finite")
    if affine["bias_mode"] == "scalar":
        affine_offset_ops = shape[1] * batch + (shape[0] + 1) * batch
    elif affine["bias_mode"] == "output_channel":
        affine_offset_ops = shape[1] * batch + 2 * shape[0] * batch
    else:
        affine_offset_ops = 0
    return output, {
        "profile": profile,
        "execution": "L2_CPU_REFERENCE",
        "full_target_weight_materialized": False,
        "output_shape": [shape[0], batch],
        "compute_dtype": "F64" if dtype_name == "F64" else "F32",
        "source_matmul_flops_estimate": 2 * shape[0] * shape[1] * batch,
        "affine_offset_ops_estimate": affine_offset_ops,
        "low_rank_flops_estimate": (
            2 * rank * (shape[0] + shape[1]) * batch
            if profile == "LOW_RANK" else 0
        ),
        "sparse_residual_flops_estimate": (
            2 * sparse_nnz * batch if profile == "SPARSE" else 0
        ),
        "quantized_residual_matmul_flops_estimate": (
            2 * shape[0] * shape[1] * batch
            if profile == "QUANTIZED_DENSE" else 0
        ),
        "quantized_dequant_multiply_ops_estimate": quantized_dequant_ops,
        "total_arithmetic_ops_estimate": (
            2 * shape[0] * shape[1] * batch
            + affine_offset_ops
            + quantized_dequant_ops
            + (
                2 * rank * (shape[0] + shape[1]) * batch
                if profile == "LOW_RANK" else
                2 * sparse_nnz * batch if profile == "SPARSE" else
                2 * shape[0] * shape[1] * batch if profile == "QUANTIZED_DENSE" else 0
            )
        ),
        "result_bytes": result_bytes,
        "scratch_budget_bytes": max_scratch_bytes,
        "scratch_peak_estimate_bytes": scratch_peak_bytes,
    }


def _stable_mean(
    values: np.ndarray,
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return np.asarray(0.0) if axis is None else np.zeros(
            np.mean(array, axis=axis, keepdims=keepdims).shape,
            dtype=np.float64,
        )
    if axis is None:
        scale = float(np.max(np.abs(array)))
        if scale == 0.0:
            return np.asarray(0.0)
        return np.asarray(float(np.mean(array / scale)) * scale)
    scale = np.max(np.abs(array), axis=axis, keepdims=True)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    result = np.mean(array / safe_scale, axis=axis, keepdims=True) * scale
    return result if keepdims else np.squeeze(result, axis=axis)


def _fit_error_metrics(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    rec = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    if ref.shape != rec.shape or not np.isfinite(ref).all() or not np.isfinite(rec).all():
        raise ValueError("Reference and reconstructed arrays must be finite and shape-matched")
    error = rec - ref
    if not np.isfinite(error).all():
        raise FloatingPointError("Approximation error overflowed")

    error_scale = float(np.max(np.abs(error))) if error.size else 0.0
    ref_scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    rec_scale = float(np.max(np.abs(rec))) if rec.size else 0.0

    if error_scale == 0.0:
        relative_l2 = 0.0
        rmse = 0.0
        max_abs_error = 0.0
    else:
        normalized_error = error / error_scale
        normalized_error_sq = float(np.sum(normalized_error * normalized_error))
        max_abs_error = error_scale
        rmse = error_scale * math.sqrt(normalized_error_sq / max(1, error.size))
        if ref_scale == 0.0:
            relative_l2 = float(np.finfo(np.float64).max)
        else:
            normalized_ref = ref / ref_scale
            ref_norm_sq = float(np.sum(normalized_ref * normalized_ref))
            log_ratio = (
                math.log(error_scale) - math.log(ref_scale)
                + 0.5 * (math.log(normalized_error_sq) - math.log(ref_norm_sq))
            )
            relative_l2 = (
                float(np.finfo(np.float64).max)
                if log_ratio >= math.log(np.finfo(np.float64).max)
                else math.exp(log_ratio)
            )

    if ref_scale == 0.0 or rec_scale == 0.0:
        cosine = 1.0 if ref_scale == 0.0 and rec_scale == 0.0 else 0.0
    else:
        normalized_ref = ref / ref_scale
        normalized_rec = rec / rec_scale
        denominator = math.sqrt(
            float(np.sum(normalized_ref * normalized_ref))
            * float(np.sum(normalized_rec * normalized_rec))
        )
        cosine = (
            float(np.dot(normalized_ref, normalized_rec) / denominator)
            if denominator > 0.0 else 0.0
        )
        cosine = min(1.0, max(-1.0, cosine))

    metrics = {
        "relative_l2": float(relative_l2),
        "max_abs_error": float(max_abs_error),
        "rmse": float(rmse),
        "cosine_similarity": float(cosine),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Approximation metrics are not finite")
    return metrics






def _prepare_fit_inputs(
    source: np.ndarray,
    target: np.ndarray,
    dtype: str,
    transform: str,
    max_input_bytes: int,
    max_output_bytes: int,
) -> tuple[
    str, np.ndarray, np.ndarray, tuple[int, int], np.ndarray,
    np.ndarray, str, np.dtype,
]:
    dtype_name = str(dtype).upper()
    if dtype_name not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported approximate target dtype: {dtype!r}")
    _positive_int(max_input_bytes, "max_input_bytes")
    _positive_int(max_output_bytes, "max_output_bytes")

    source_array = np.asarray(source)
    target_array = np.asarray(target)
    target_shape = _shape(target_array.shape, "target.shape")
    if transform == "identity":
        if tuple(source_array.shape) != target_shape:
            raise ValueError("identity source and target shapes must match")
    elif transform == "transpose_2d":
        if tuple(source_array.shape) != (target_shape[1], target_shape[0]):
            raise ValueError("transpose_2d source shape must reverse target shape")
    else:
        raise ValueError(f"Unsupported source transform: {transform!r}")

    declared_input_bytes = int(source_array.nbytes + target_array.nbytes)
    if declared_input_bytes > max_input_bytes:
        raise MemoryError(
            f"Source and target blocks require {declared_input_bytes} bytes; "
            f"max_input_bytes={max_input_bytes}"
        )
    if int(target_array.nbytes) > max_output_bytes:
        raise MemoryError(
            f"Target block requires {int(target_array.nbytes)} bytes; "
            f"max_output_bytes={max_output_bytes}"
        )
    canonical_source = _canonical_source(source_array, dtype_name)
    canonical_target = _canonical_source(target_array, dtype_name)
    input_bytes = int(canonical_source.nbytes + canonical_target.nbytes)
    if input_bytes > max_input_bytes:
        raise MemoryError(
            f"Source and target blocks require {input_bytes} bytes; "
            f"max_input_bytes={max_input_bytes}"
        )
    if canonical_target.nbytes > max_output_bytes:
        raise MemoryError(
            f"Target block requires {canonical_target.nbytes} bytes; "
            f"max_output_bytes={max_output_bytes}"
        )

    source_compute = _to_compute(canonical_source, dtype_name).astype(np.float64)
    target_compute = _to_compute(canonical_target, dtype_name).astype(np.float64)
    if not np.isfinite(source_compute).all() or not np.isfinite(target_compute).all():
        raise ValueError("Approximate fitting requires finite source and target values")
    base = source_compute.T if transform == "transpose_2d" else source_compute
    if base.shape != target_shape:
        raise ValueError("Transformed source shape does not match target")

    factor_dtype = "F64" if dtype_name == "F64" else "F32"
    factor_numpy_dtype = np.dtype("<f8" if factor_dtype == "F64" else "<f4")
    return (
        dtype_name, canonical_source, canonical_target, target_shape,
        base, target_compute, factor_dtype, factor_numpy_dtype,
    )


def _new_approximate_descriptor(
    dtype_name: str,
    shape: tuple[int, int],
    canonical_source: np.ndarray,
    canonical_target: np.ndarray,
    transform: str,
    affine: dict[str, Any],
    residual: dict[str, Any],
    error_budget: float,
    profile: str,
) -> dict[str, Any]:
    return {
        "schema": APPROX_SCHEMA,
        "schema_version": APPROX_SCHEMA_VERSION,
        "shape": [shape[0], shape[1]],
        "dtype": dtype_name,
        "arithmetic_profile": _ARITHMETIC_PROFILE,
        "accumulator_dtype": "F64" if dtype_name == "F64" else "F32",
        "rounding_mode": _ROUNDING_MODE,
        "nonfinite_policy": _NONFINITE_POLICY,
        "profile": profile,
        "source": {
            "shape": list(canonical_source.shape),
            "transform": transform,
            "sha256": hashlib.sha256(
                memoryview(canonical_source).cast("B")
            ).hexdigest(),
        },
        "target_sha256": hashlib.sha256(
            memoryview(canonical_target).cast("B")
        ).hexdigest(),
        "affine": affine,
        "residual": residual,
        "error": {
            "metric_id": _ERROR_METRIC_ID,
            "relative_l2": 0.0,
            "max_abs_error": 0.0,
            "rmse": 0.0,
            "cosine_similarity": 1.0,
            "error_budget": error_budget,
            "quality_gate": "APPROVED",
        },
    }


def _fit_affine_base(
    base: np.ndarray,
    target: np.ndarray,
    dtype_name: str,
    bias_mode: str,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    """Fit the affine base once for all F4 residual encoders."""
    if bias_mode == "none":
        centered_source = base
        centered_target = target
    elif bias_mode == "scalar":
        centered_source = base - _stable_mean(base)
        centered_target = target - _stable_mean(target)
    elif bias_mode == "output_channel":
        centered_source = base - _stable_mean(base, axis=1, keepdims=True)
        centered_target = target - _stable_mean(target, axis=1, keepdims=True)
    else:
        raise ValueError("bias_mode must be none, scalar or output_channel")

    if not np.isfinite(centered_source).all() or not np.isfinite(centered_target).all():
        raise FloatingPointError("Affine centering overflowed")
    source_scale = float(np.max(np.abs(centered_source)))
    target_scale = float(np.max(np.abs(centered_target)))
    if source_scale == 0.0 or target_scale == 0.0:
        alpha_fit = 0.0 if target_scale == 0.0 else 1.0
    else:
        normalized_source = centered_source / source_scale
        normalized_target = centered_target / target_scale
        denominator = float(np.sum(normalized_source * normalized_source))
        numerator = float(np.sum(normalized_source * normalized_target))
        alpha_fit = (
            (target_scale / source_scale) * (numerator / denominator)
            if denominator > 0.0 else 1.0
        )
    if not math.isfinite(alpha_fit):
        raise FloatingPointError("Affine scale fit is not finite")

    compute_dtype = np.float64 if dtype_name == "F64" else np.float32
    factor_dtype = "F64" if dtype_name == "F64" else "F32"
    factor_numpy_dtype = np.dtype("<f8" if factor_dtype == "F64" else "<f4")
    alpha = float(compute_dtype(alpha_fit))
    if not math.isfinite(alpha):
        raise FloatingPointError("Affine scale is not representable in accumulator dtype")

    pre_bias_residual = target - alpha * base
    if not np.isfinite(pre_bias_residual).all():
        raise FloatingPointError("Affine residual overflowed")
    affine: dict[str, Any] = {"scale": alpha, "bias_mode": bias_mode}
    residual = pre_bias_residual
    payloads: dict[str, np.ndarray] = {}

    if bias_mode == "scalar":
        scalar_bias = float(compute_dtype(_stable_mean(pre_bias_residual)))
        affine["bias"] = scalar_bias
        residual = pre_bias_residual - scalar_bias
    elif bias_mode == "output_channel":
        bias_values = np.asarray(
            _stable_mean(pre_bias_residual, axis=1), dtype=factor_numpy_dtype
        )
        if not np.isfinite(bias_values).all():
            raise FloatingPointError("Output-channel affine offsets are not finite")
        affine.update({"bias_key": "bias", "bias_dtype": factor_dtype})
        payloads["bias"] = np.ascontiguousarray(bias_values)
        residual = pre_bias_residual - bias_values.astype(np.float64).reshape(-1, 1)

    if not np.isfinite(residual).all():
        raise FloatingPointError("Affine residual is not finite")
    return affine, residual, payloads


def _complete_approximate_candidate(
    descriptor: dict[str, Any],
    payloads: dict[str, np.ndarray],
    canonical_source: np.ndarray,
    canonical_target: np.ndarray,
    dtype_name: str,
    error_budget: float,
    *,
    max_output_bytes: int,
    max_payload_bytes: int,
) -> dict[str, Any]:
    """Decode, measure post-rounding error, approve and seal one candidate."""
    decoded = decode_approximate_block(
        canonical_source,
        descriptor,
        payloads,
        max_output_bytes=max_output_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    target_values = _to_compute(canonical_target, dtype_name).astype(np.float64)
    decoded_values = _to_compute(decoded, dtype_name).astype(np.float64)
    metrics = _fit_error_metrics(target_values, decoded_values)
    if metrics["relative_l2"] > error_budget:
        raise ValueError(
            f"Approximate candidate relative-L2 error {metrics['relative_l2']} "
            f"exceeds error_budget={error_budget}"
        )
    descriptor["error"].update(metrics)
    descriptor["error"]["quality_gate"] = "APPROVED"
    descriptor["reconstructed_sha256"] = hashlib.sha256(
        memoryview(np.ascontiguousarray(decoded)).cast("B")
    ).hexdigest()
    validate_approximate_descriptor(
        descriptor, payloads, max_payload_bytes=max_payload_bytes
    )
    return descriptor


def fit_low_rank_approximation(
    source: np.ndarray,
    target: np.ndarray,
    rank: int,
    *,
    dtype: str,
    transform: str = "identity",
    bias_mode: str = "output_channel",
    error_budget: float = 0.01,
    max_input_bytes: int = 128 * 1024 * 1024,
    max_output_bytes: int = 64 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit one affine-plus-low-rank descriptor and approve it via the reference decoder.

    This is an offline CPU fitting primitive for one block. It uses a truncated
    SVD of the affine residual, serializes factors in F32 (or F64 for F64
    weights), then reconstructs through decode_approximate_block() and measures
    the post-output-rounding error. It does not choose ranks globally or compare
    the final descriptor against every alternative storage profile.
    """
    rank = _positive_int(rank, "rank")
    error_budget = _finite_number(error_budget, "error_budget")
    if error_budget < 0:
        raise ValueError("error_budget must be non-negative")
    _positive_int(max_payload_bytes, "max_payload_bytes")
    (
        dtype_name, canonical_source, canonical_target, target_shape, base,
        target_compute, factor_dtype, factor_numpy_dtype,
    ) = _prepare_fit_inputs(
        source, target, dtype, transform, max_input_bytes, max_output_bytes
    )
    if rank > min(target_shape):
        raise ValueError("rank must not exceed the smallest target dimension")

    affine, residual_for_svd, payloads = _fit_affine_base(
        base, target_compute, dtype_name, bias_mode
    )
    factor_itemsize = 8 if dtype_name == "F64" else 4
    projected_low_rank_payload = (
        sum(int(value.nbytes) for value in payloads.values())
        + (target_shape[0] + target_shape[1]) * rank * factor_itemsize
    )
    if projected_low_rank_payload > max_payload_bytes:
        raise MemoryError(
            f"Low-rank payload requires at least {projected_low_rank_payload} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )
    if not np.isfinite(residual_for_svd).all():
        raise FloatingPointError("Low-rank residual is not finite")
    residual_scale = float(np.max(np.abs(residual_for_svd)))
    if residual_scale == 0.0:
        left_factors = np.zeros((target_shape[0], rank), dtype=factor_numpy_dtype)
        right_factors = np.zeros((target_shape[1], rank), dtype=factor_numpy_dtype)
    else:
        normalized_residual = residual_for_svd / residual_scale
        left, singular_values, right_t = np.linalg.svd(
            normalized_residual, full_matrices=False
        )
        root_scale = math.sqrt(residual_scale)
        root_singular = np.sqrt(singular_values[:rank])
        left_factors = (
            left[:, :rank] * root_singular.reshape(1, rank)
        ) * root_scale
        right_factors = (
            right_t[:rank, :].T * root_singular.reshape(1, rank)
        ) * root_scale
        for component in range(rank):
            pivot = int(np.argmax(np.abs(left_factors[:, component])))
            if left_factors[pivot, component] < 0:
                left_factors[:, component] *= -1.0
                right_factors[:, component] *= -1.0
        left_factors = np.ascontiguousarray(left_factors, dtype=factor_numpy_dtype)
        right_factors = np.ascontiguousarray(right_factors, dtype=factor_numpy_dtype)

    if not np.isfinite(left_factors).all() or not np.isfinite(right_factors).all():
        raise FloatingPointError("Low-rank factors are not finite in storage dtype")
    payloads["u"] = np.ascontiguousarray(left_factors)
    payloads["v"] = np.ascontiguousarray(right_factors)
    payload_total_bytes = sum(int(value.nbytes) for value in payloads.values())
    if payload_total_bytes > max_payload_bytes:
        raise MemoryError(
            f"Low-rank payloads require {payload_total_bytes} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )

    descriptor: dict[str, Any] = {
        "schema": APPROX_SCHEMA,
        "schema_version": APPROX_SCHEMA_VERSION,
        "shape": [target_shape[0], target_shape[1]],
        "dtype": dtype_name,
        "arithmetic_profile": _ARITHMETIC_PROFILE,
        "accumulator_dtype": "F64" if dtype_name == "F64" else "F32",
        "rounding_mode": _ROUNDING_MODE,
        "nonfinite_policy": _NONFINITE_POLICY,
        "profile": "LOW_RANK",
        "source": {
            "shape": list(canonical_source.shape),
            "transform": transform,
            "sha256": hashlib.sha256(
                memoryview(canonical_source).cast("B")
            ).hexdigest(),
        },
        "target_sha256": hashlib.sha256(
            memoryview(canonical_target).cast("B")
        ).hexdigest(),
        "affine": affine,
        "residual": {
            "kind": "low_rank",
            "rank": rank,
            "factor_dtype": factor_dtype,
            "u_key": "u",
            "v_key": "v",
        },
        "error": {
            "metric_id": _ERROR_METRIC_ID,
            "relative_l2": 0.0,
            "max_abs_error": 0.0,
            "rmse": 0.0,
            "cosine_similarity": 1.0,
            "error_budget": error_budget,
            "quality_gate": "APPROVED",
        },
    }

    descriptor = _complete_approximate_candidate(
        descriptor,
        payloads,
        canonical_source,
        canonical_target,
        dtype_name,
        error_budget,
        max_output_bytes=max_output_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return descriptor, payloads


def fit_affine_only_approximation(
    source: np.ndarray,
    target: np.ndarray,
    *,
    dtype: str,
    transform: str = "identity",
    bias_mode: str = "output_channel",
    error_budget: float = 0.01,
    max_input_bytes: int = 128 * 1024 * 1024,
    max_output_bytes: int = 64 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit one affine-only candidate; reject it unless post-rounding error passes."""
    error_budget = _finite_number(error_budget, "error_budget")
    if error_budget < 0:
        raise ValueError("error_budget must be non-negative")
    _positive_int(max_payload_bytes, "max_payload_bytes")
    (
        dtype_name, canonical_source, canonical_target, shape, base,
        target_compute, factor_dtype, _factor_numpy_dtype,
    ) = _prepare_fit_inputs(
        source, target, dtype, transform, max_input_bytes, max_output_bytes
    )
    affine, residual, payloads = _fit_affine_base(
        base, target_compute, dtype_name, bias_mode
    )
    descriptor = _new_approximate_descriptor(
        dtype_name,
        shape,
        canonical_source,
        canonical_target,
        transform,
        affine,
        {"kind": "none"},
        error_budget,
        "AFFINE_ONLY",
    )
    if sum(int(value.nbytes) for value in payloads.values()) > max_payload_bytes:
        raise MemoryError("AFFINE_ONLY payloads exceed max_payload_bytes")
    descriptor = _complete_approximate_candidate(
        descriptor,
        payloads,
        canonical_source,
        canonical_target,
        dtype_name,
        error_budget,
        max_output_bytes=max_output_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return descriptor, payloads


def fit_sparse_approximation(
    source: np.ndarray,
    target: np.ndarray,
    max_nnz: int,
    *,
    dtype: str,
    transform: str = "identity",
    bias_mode: str = "output_channel",
    error_budget: float = 0.01,
    max_input_bytes: int = 128 * 1024 * 1024,
    max_output_bytes: int = 64 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit an affine-plus-sparse-COO candidate with a caller-supplied nnz cap."""
    if isinstance(max_nnz, bool) or not isinstance(max_nnz, int) or max_nnz < 0:
        raise ValueError("max_nnz must be a non-negative integer")
    error_budget = _finite_number(error_budget, "error_budget")
    if error_budget < 0:
        raise ValueError("error_budget must be non-negative")
    _positive_int(max_payload_bytes, "max_payload_bytes")
    (
        dtype_name, canonical_source, canonical_target, shape, base,
        target_compute, factor_dtype, factor_numpy_dtype,
    ) = _prepare_fit_inputs(
        source, target, dtype, transform, max_input_bytes, max_output_bytes
    )
    element_count = math.prod(shape)
    if max_nnz > element_count:
        raise ValueError("max_nnz must not exceed the number of target elements")
    affine, residual, payloads = _fit_affine_base(
        base, target_compute, dtype_name, bias_mode
    )

    flat_residual = residual.reshape(-1)
    nonzero_count = int(np.count_nonzero(flat_residual))
    index_itemsize = 4 if max(shape[0] - 1, shape[1] - 1) <= np.iinfo(np.int32).max else 8
    projected_nnz = min(nonzero_count, max_nnz)
    projected_sparse_payload = (
        sum(int(value.nbytes) for value in payloads.values())
        + projected_nnz * (2 * index_itemsize + (8 if dtype_name == "F64" else 4))
    )
    if projected_sparse_payload > max_payload_bytes:
        raise MemoryError(
            f"Sparse payload requires at least {projected_sparse_payload} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )

    if max_nnz == 0 or nonzero_count == 0:
        selected = np.empty((0,), dtype=np.int64)
    elif nonzero_count <= max_nnz:
        selected = np.flatnonzero(flat_residual != 0.0)
    else:
        # Keep only max_nnz entries. Heap root is the weakest retained entry:
        # smaller magnitude first, and for ties the larger flat index first.
        top_entries: list[tuple[float, int]] = []
        for flat_index, raw_value in enumerate(flat_residual):
            value = float(raw_value)
            if value == 0.0:
                continue
            entry = (abs(value), -flat_index)
            if len(top_entries) < max_nnz:
                heapq.heappush(top_entries, entry)
            elif entry > top_entries[0]:
                heapq.heapreplace(top_entries, entry)
        selected = np.fromiter(
            (-entry[1] for entry in top_entries),
            dtype=np.int64,
            count=len(top_entries),
        )
    selected = np.sort(selected)

    values = np.asarray(flat_residual[selected], dtype=factor_numpy_dtype)
    if not np.isfinite(values).all():
        raise FloatingPointError("Sparse residual values are not finite in storage dtype")
    nonzero_after_cast = values != 0
    selected = selected[nonzero_after_cast]
    values = np.ascontiguousarray(values[nonzero_after_cast])

    max_index = max(shape[0] - 1, shape[1] - 1)
    index_dtype = "I32" if max_index <= np.iinfo(np.int32).max else "I64"
    index_numpy_dtype = np.dtype("<i4" if index_dtype == "I32" else "<i8")
    rows = np.ascontiguousarray(selected // shape[1], dtype=index_numpy_dtype)
    cols = np.ascontiguousarray(selected % shape[1], dtype=index_numpy_dtype)
    payloads.update({
        "rows": rows,
        "cols": cols,
        "values": values,
    })
    payload_total_bytes = sum(int(value.nbytes) for value in payloads.values())
    if payload_total_bytes > max_payload_bytes:
        raise MemoryError(
            f"SPARSE payloads require {payload_total_bytes} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )

    descriptor = _new_approximate_descriptor(
        dtype_name,
        shape,
        canonical_source,
        canonical_target,
        transform,
        affine,
        {
            "kind": "sparse_coo",
            "nnz": int(values.size),
            "rows_key": "rows",
            "cols_key": "cols",
            "values_key": "values",
            "index_dtype": index_dtype,
            "value_dtype": factor_dtype,
        },
        error_budget,
        "SPARSE",
    )
    descriptor = _complete_approximate_candidate(
        descriptor,
        payloads,
        canonical_source,
        canonical_target,
        dtype_name,
        error_budget,
        max_output_bytes=max_output_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return descriptor, payloads


def fit_quantized_dense_approximation(
    source: np.ndarray,
    target: np.ndarray,
    *,
    dtype: str,
    transform: str = "identity",
    bias_mode: str = "output_channel",
    group_axis: int | None = None,
    group_size: int | None = None,
    error_budget: float = 0.01,
    max_input_bytes: int = 128 * 1024 * 1024,
    max_output_bytes: int = 64 * 1024 * 1024,
    max_payload_bytes: int = 128 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit an affine-plus-symmetric-INT8 dense residual candidate."""
    error_budget = _finite_number(error_budget, "error_budget")
    if error_budget < 0:
        raise ValueError("error_budget must be non-negative")
    _positive_int(max_payload_bytes, "max_payload_bytes")
    if group_axis is None:
        if group_size is not None:
            raise ValueError("group_size must be None for per-tensor quantization")
    else:
        if (isinstance(group_axis, bool) or not isinstance(group_axis, int)
                or group_axis not in (0, 1)):
            raise ValueError("group_axis must be null, 0 or 1")
        _positive_int(group_size, "group_size")

    (
        dtype_name, canonical_source, canonical_target, shape, base,
        target_compute, factor_dtype, factor_numpy_dtype,
    ) = _prepare_fit_inputs(
        source, target, dtype, transform, max_input_bytes, max_output_bytes
    )
    affine, residual, payloads = _fit_affine_base(
        base, target_compute, dtype_name, bias_mode
    )
    scale_itemsize = 8 if dtype_name == "F64" else 4
    if group_axis is None:
        projected_scale_count = 1
    else:
        projected_scale_count = math.ceil(shape[group_axis] / int(group_size))
    projected_quant_payload = (
        sum(int(value.nbytes) for value in payloads.values())
        + math.prod(shape)
        + projected_scale_count * scale_itemsize
    )
    if projected_quant_payload > max_payload_bytes:
        raise MemoryError(
            f"Quantized residual payload requires at least {projected_quant_payload} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )
    compute_dtype = np.float64 if dtype_name == "F64" else np.float32
    residual_values = np.asarray(residual, dtype=compute_dtype)
    if not np.isfinite(residual_values).all():
        raise FloatingPointError("Quantized residual is not finite in accumulator dtype")

    scale_dtype = factor_dtype
    scale_numpy_dtype = factor_numpy_dtype
    if group_axis is None:
        max_abs = float(np.max(np.abs(residual_values)))
        scale_value = max(
            max_abs / 127.0 if max_abs > 0.0 else 1.0,
            float(np.finfo(scale_numpy_dtype).tiny),
        )
        scales = np.asarray([scale_value], dtype=scale_numpy_dtype)
        scale_map: np.ndarray | float = compute_dtype(scales[0])
    else:
        if group_size is None:
            raise ValueError("group_size is required for group-wise quantization")
        group_count = math.ceil(shape[group_axis] / group_size)
        scales = np.empty((group_count,), dtype=scale_numpy_dtype)
        for group_index in range(group_count):
            start = group_index * group_size
            stop = min(shape[group_axis], start + group_size)
            if group_axis == 0:
                group_values = residual_values[start:stop, :]
            else:
                group_values = residual_values[:, start:stop]
            max_abs = float(np.max(np.abs(group_values)))
            scale_value = max(
                max_abs / 127.0 if max_abs > 0.0 else 1.0,
                float(np.finfo(scale_numpy_dtype).tiny),
            )
            scales[group_index] = scale_value
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise FloatingPointError("Quantization scales are not representable")
        scale_values = scales.astype(compute_dtype)
        if not np.isfinite(scale_values).all() or np.any(scale_values <= 0):
            raise FloatingPointError("Quantization scales are not representable in accumulator dtype")
        scale_map = np.repeat(scale_values, group_size)[:shape[group_axis]]
        if group_axis == 0:
            scale_map = scale_map.reshape(shape[0], 1)
        else:
            scale_map = scale_map.reshape(1, shape[1])

    if group_axis is None:
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise FloatingPointError("Quantization scale is not representable")
        scale_values = scales.astype(compute_dtype)
        if not np.isfinite(scale_values).all() or np.any(scale_values <= 0):
            raise FloatingPointError("Quantization scale is not representable in accumulator dtype")
        quant_scale: np.ndarray | float = compute_dtype(scale_values[0])
    else:
        quant_scale = scale_map

    quantized = np.clip(
        np.rint(residual_values / quant_scale),
        -127,
        127,
    ).astype(np.int8)
    scales = np.ascontiguousarray(scales, dtype=scale_numpy_dtype)
    payloads.update({
        "q": np.ascontiguousarray(quantized),
        "scales": scales,
    })
    payload_total_bytes = sum(int(value.nbytes) for value in payloads.values())
    if payload_total_bytes > max_payload_bytes:
        raise MemoryError(
            f"QUANTIZED_DENSE payloads require {payload_total_bytes} bytes; "
            f"max_payload_bytes={max_payload_bytes}"
        )

    residual_descriptor: dict[str, Any] = {
        "kind": "quantized_dense",
        "bits": 8,
        "signed": True,
        "zero_point": 0,
        "values_key": "q",
        "scales_key": "scales",
        "scale_dtype": scale_dtype,
        "group_axis": group_axis,
        "group_size": group_size,
    }
    descriptor = _new_approximate_descriptor(
        dtype_name,
        shape,
        canonical_source,
        canonical_target,
        transform,
        affine,
        residual_descriptor,
        error_budget,
        "QUANTIZED_DENSE",
    )
    descriptor = _complete_approximate_candidate(
        descriptor,
        payloads,
        canonical_source,
        canonical_target,
        dtype_name,
        error_budget,
        max_output_bytes=max_output_bytes,
        max_payload_bytes=max_payload_bytes,
    )
    return descriptor, payloads


def select_approximate_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    shape: Sequence[int],
    dtype: str,
    exact_leaf_total_bytes: int,
    batch_size: int = 1,
    storage_weight: float = 1.0,
    flops_weight: float = 0.0,
    scratch_weight: float = 0.0,
    baseline_scratch_bytes: int | None = None,
    graph_reference_overhead_bytes: int = 96,
    payload_record_overhead_bytes: int = 16,
    max_payload_bytes: int = 128 * 1024 * 1024,
    max_relative_l2: float | None = None,
) -> dict[str, Any]:
    """Select one approved F4 candidate against an exact-LEAF fallback.

    Each candidate is a mapping:
      {"candidate_id": str, "descriptor": Mapping, "payloads": Mapping,
       "source_anchor_bytes": int = 0}

    The estimate includes descriptor JSON, referenced payload bytes, record
    overhead and any newly materialized source anchor. It is an incremental
    per-block estimate, not a full RFSRF3 archive-size calculation: shared
    graph metadata, index growth and global source lifetimes are not modeled.
    FLOPs are analytical estimates; latency is deliberately not estimated.
    """
    matrix_shape = _shape(shape, "shape")
    dtype_name = str(dtype).upper()
    if dtype_name not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported planner dtype: {dtype!r}")
    _positive_int(exact_leaf_total_bytes, "exact_leaf_total_bytes")
    _positive_int(batch_size, "batch_size")
    _nonnegative_int(graph_reference_overhead_bytes, "graph_reference_overhead_bytes")
    _nonnegative_int(payload_record_overhead_bytes, "payload_record_overhead_bytes")
    _positive_int(max_payload_bytes, "max_payload_bytes")

    weights = {
        "storage": _finite_number(storage_weight, "storage_weight"),
        "flops": _finite_number(flops_weight, "flops_weight"),
        "scratch": _finite_number(scratch_weight, "scratch_weight"),
    }
    if any(value < 0 for value in weights.values()) or not any(weights.values()):
        raise ValueError("Planner objective weights must be non-negative and not all zero")
    if max_relative_l2 is not None:
        max_relative_l2 = _finite_number(max_relative_l2, "max_relative_l2")
        if max_relative_l2 < 0:
            raise ValueError("max_relative_l2 must be non-negative")

    itemsize = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}[dtype_name]
    compute_itemsize = 8 if dtype_name == "F64" else 4
    rows, columns = matrix_shape
    logical_tensor_bytes = rows * columns * itemsize
    output_bytes = rows * batch_size * compute_itemsize
    input_compute_bytes = columns * batch_size * compute_itemsize
    source_compute_bytes = (
        rows * columns * compute_itemsize
        if dtype_name in ("F16", "BF16") else 0
    )
    source_staging_bytes = logical_tensor_bytes
    baseline_flops = 2 * rows * columns * batch_size
    if baseline_scratch_bytes is None:
        baseline_scratch_bytes = (
            logical_tensor_bytes + input_compute_bytes + output_bytes
        )
    else:
        _positive_int(baseline_scratch_bytes, "baseline_scratch_bytes")
    baseline_score = (
        weights["storage"]
        + weights["flops"]
        + weights["scratch"]
    )

    reports: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for candidate in candidates:
        candidate_map = _require_mapping(candidate, "candidate")
        _reject_unknown_fields(
            candidate_map,
            {"candidate_id", "descriptor", "payloads", "source_anchor_bytes"},
            "candidate",
        )
        candidate_id = candidate_map.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("Each candidate requires a non-empty candidate_id")
        if candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {candidate_id!r}")
        seen_ids.add(candidate_id)

        descriptor = _require_mapping(candidate_map.get("descriptor"), "candidate.descriptor")
        payloads = _require_mapping(candidate_map.get("payloads"), "candidate.payloads")
        raw_anchor_bytes = candidate_map.get("source_anchor_bytes", 0)
        if (isinstance(raw_anchor_bytes, bool) or not isinstance(raw_anchor_bytes, int)
                or raw_anchor_bytes < 0):
            raise ValueError("source_anchor_bytes must be a non-negative integer")

        try:
            candidate_shape, candidate_dtype = validate_approximate_descriptor(
                descriptor, payloads, max_payload_bytes=max_payload_bytes
            )
            if candidate_shape != matrix_shape or candidate_dtype != dtype_name:
                raise ValueError("Candidate shape/dtype does not match planner target")
            relative_l2 = float(descriptor["error"]["relative_l2"])
            if max_relative_l2 is not None and relative_l2 > max_relative_l2:
                raise ValueError(
                    f"relative_l2 {relative_l2} exceeds planner max_relative_l2={max_relative_l2}"
                )

            descriptor_bytes = len(json.dumps(
                dict(descriptor),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8"))
            payload_bytes = sum(int(value.nbytes) for value in payloads.values())
            payload_record_bytes = len(payloads) * payload_record_overhead_bytes
            total_storage_bytes = (
                descriptor_bytes
                + payload_bytes
                + payload_record_bytes
                + graph_reference_overhead_bytes
                + raw_anchor_bytes
            )

            profile = str(descriptor["profile"])
            residual = descriptor["residual"]
            residual_flops = 0
            dequant_ops = 0
            residual_scratch_bytes = 0
            bias_mode = descriptor["affine"]["bias_mode"]
            if bias_mode == "scalar":
                affine_offset_ops = columns * batch_size + (rows + 1) * batch_size
            elif bias_mode == "output_channel":
                affine_offset_ops = columns * batch_size + 2 * rows * batch_size
            else:
                affine_offset_ops = 0
            if profile == "LOW_RANK":
                rank = int(residual["rank"])
                residual_flops = 2 * rank * (rows + columns) * batch_size
                residual_scratch_bytes = (
                    rank * batch_size * compute_itemsize
                    + batch_size * compute_itemsize
                )
            elif profile == "SPARSE":
                nnz = int(residual["nnz"])
                residual_flops = 2 * nnz * batch_size
                residual_scratch_bytes = batch_size * compute_itemsize
            elif profile == "QUANTIZED_DENSE":
                residual_flops = 2 * rows * columns * batch_size
                dequant_ops = rows * columns
                residual_scratch_bytes = (
                    columns * compute_itemsize
                    + batch_size * compute_itemsize
                    + int(payloads[residual["scales_key"]].nbytes)
                )
            elif profile != "AFFINE_ONLY":
                raise ValueError(f"Unsupported planner profile: {profile!r}")

            affine_scratch_bytes = (
                2 * batch_size * compute_itemsize
                if descriptor["affine"]["bias_mode"] in ("scalar", "output_channel")
                else 0
            )
            scratch_bytes = (
                source_staging_bytes
                + source_compute_bytes
                + input_compute_bytes
                + output_bytes
                + max(affine_scratch_bytes, residual_scratch_bytes)
            )
            total_flops = (
                baseline_flops + affine_offset_ops + residual_flops + dequant_ops
            )
            score_components = {
                "storage": weights["storage"] * total_storage_bytes / exact_leaf_total_bytes,
                "flops": weights["flops"] * total_flops / baseline_flops,
                "scratch": weights["scratch"] * scratch_bytes / baseline_scratch_bytes,
            }
            score = sum(score_components.values())
            reports.append({
                "candidate_id": candidate_id,
                "profile": profile,
                "accepted": True,
                "descriptor_json_bytes": descriptor_bytes,
                "payload_bytes": payload_bytes,
                "payload_record_bytes": payload_record_bytes,
                "graph_reference_overhead_bytes": graph_reference_overhead_bytes,
                "source_anchor_bytes": raw_anchor_bytes,
                "estimated_total_storage_bytes": total_storage_bytes,
                "storage_savings_vs_exact_bytes": exact_leaf_total_bytes - total_storage_bytes,
                "relative_l2": relative_l2,
                "source_matmul_flops_estimate": baseline_flops,
                "affine_offset_ops_estimate": affine_offset_ops,
                "residual_flops_estimate": residual_flops,
                "dequant_multiply_ops_estimate": dequant_ops,
                "total_flops_estimate": total_flops,
                "scratch_bytes_estimate": scratch_bytes,
                "normalized_score_components": score_components,
                "objective_score": score,
            })
        except (ValueError, TypeError, KeyError, MemoryError, OverflowError) as exc:
            reports.append({
                "candidate_id": candidate_id,
                "accepted": False,
                "rejection_reason": str(exc),
            })

    eligible = [report for report in reports if report["accepted"]]
    eligible.sort(key=lambda report: (
        report["objective_score"],
        report["estimated_total_storage_bytes"],
        report["total_flops_estimate"],
        report["profile"],
        report["candidate_id"],
    ))
    selected = eligible[0] if eligible and eligible[0]["objective_score"] < baseline_score else None
    return {
        "schema": "RFSRF3_BLOCK_PLAN_V1",
        "selection": "APPROXIMATE" if selected is not None else "EXACT_LEAF",
        "selected_candidate_id": selected["candidate_id"] if selected is not None else None,
        "baseline": {
            "profile": "EXACT_LEAF",
            "total_storage_bytes": exact_leaf_total_bytes,
            "logical_tensor_bytes": logical_tensor_bytes,
            "flops_estimate": baseline_flops,
            "scratch_bytes_estimate": baseline_scratch_bytes,
            "objective_score": baseline_score,
        },
        "objective_weights": weights,
        "batch_size": batch_size,
        "latency_model": "NOT_ESTIMATED",
        "global_graph_costs": "NOT_INCLUDED",
        "candidates": reports,
    }


def apply_approximate_linear_group(
    source: np.ndarray,
    descriptors: Sequence[Mapping[str, Any]],
    payloads_group: Sequence[Mapping[str, np.ndarray]],
    inputs: np.ndarray,
    *,
    max_result_bytes: int = 512 * 1024 * 1024,
    max_payload_bytes: int = 256 * 1024 * 1024,
    max_scratch_bytes: int = 128 * 1024 * 1024,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Reuse one source@X product across several compatible approximate blocks.

    All descriptors must point to byte-identical source tensors with the same
    transform, shape and dtype. X uses column-batch layout [in_features,batch].
    Each target result is returned in accumulator dtype. This is a CPU reference
    path demonstrating shared-source arithmetic reuse; it is not a graph
    runtime cache or a GPU kernel. Like the single-target operator, this evaluates
    the factorized expression without per-element target-weight storage rounding;
    its result is not guaranteed to equal decode_approximate_block(...) @ inputs.
    """
    for limit_name, limit in (
        ("max_result_bytes", max_result_bytes),
        ("max_payload_bytes", max_payload_bytes),
        ("max_scratch_bytes", max_scratch_bytes),
    ):
        _positive_int(limit, limit_name)
    if not isinstance(descriptors, Sequence) or not descriptors:
        raise ValueError("descriptors must be a non-empty sequence")
    if len(descriptors) != len(payloads_group):
        raise ValueError("descriptors and payloads_group must have equal lengths")

    first = _require_mapping(descriptors[0], "descriptors[0]")
    shape = _shape(first.get("shape"), "shape")
    dtype_name = first.get("dtype")
    if dtype_name not in _OUTPUT_DTYPES:
        raise ValueError(f"Unsupported approximate output dtype: {dtype_name!r}")
    source_meta = _require_mapping(first.get("source"), "source")
    source_shape = _shape(source_meta.get("shape"), "source.shape")
    transform = source_meta.get("transform")
    source_digest = source_meta.get("sha256")
    if not isinstance(source_digest, str) or not _HEX_SHA256.fullmatch(source_digest):
        raise ValueError("source.sha256 must be a lowercase SHA-256 digest")

    validated_payloads: list[Mapping[str, np.ndarray]] = []
    total_payload_bytes = 0
    profiles: list[str] = []
    for index, (descriptor, payloads) in enumerate(zip(descriptors, payloads_group)):
        item = _require_mapping(descriptor, f"descriptors[{index}]")
        item_shape, item_dtype = validate_approximate_descriptor(
            item, payloads, max_payload_bytes=max_payload_bytes
        )
        if item_shape != shape or item_dtype != dtype_name:
            raise ValueError("All grouped approximate blocks must share shape and dtype")
        item_source = item["source"]
        if (item_source["sha256"] != source_digest
                or tuple(item_source["shape"]) != source_shape
                or item_source["transform"] != transform):
            raise ValueError(
                "All grouped approximate blocks must share source hash, shape and transform"
            )
        total_payload_bytes += sum(int(value.nbytes) for value in payloads.values())
        if total_payload_bytes > max_payload_bytes:
            raise MemoryError(
                f"Grouped residual payloads require {total_payload_bytes} bytes; "
                f"max_payload_bytes={max_payload_bytes}"
            )
        validated_payloads.append(payloads)
        profiles.append(str(item["profile"]))

    source_array = np.asarray(source)
    if tuple(source_array.shape) != source_shape:
        raise ValueError("Source array shape does not match grouped descriptors")

    rows, columns = shape
    input_array = np.asarray(inputs)
    if (input_array.ndim != 2 or input_array.shape[0] != columns
            or input_array.shape[1] <= 0 or input_array.dtype.kind != "f"):
        raise ValueError(
            f"inputs must be a floating matrix [in_features,batch] with "
            f"in_features={columns}"
        )
    compute_dtype = np.float64 if dtype_name == "F64" else np.float32
    compute_itemsize = 8 if dtype_name == "F64" else 4
    storage_itemsize = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}[dtype_name]
    batch = int(input_array.shape[1])
    input_compute_bytes = columns * batch * compute_itemsize
    output_bytes = rows * batch * compute_itemsize * len(descriptors)
    if output_bytes > max_result_bytes:
        raise MemoryError(
            f"Grouped outputs require {output_bytes} bytes; "
            f"max_result_bytes={max_result_bytes}"
        )
    shared_product_bytes = rows * batch * compute_itemsize
    source_compute_bytes = (
        rows * columns * compute_itemsize
        if dtype_name in ("F16", "BF16") else 0
    )
    source_staging_bytes = math.prod(source_shape) * storage_itemsize
    max_branch_scratch = 0
    needs_input_sum = False
    residual_flops_total = 0
    affine_ops_total = 0
    dequant_ops_total = 0
    for descriptor, payloads, profile in zip(descriptors, validated_payloads, profiles):
        affine = descriptor["affine"]
        if affine["bias_mode"] == "scalar":
            needs_input_sum = True
            affine_ops_total += (rows + 1) * batch
        elif affine["bias_mode"] == "output_channel":
            needs_input_sum = True
            affine_ops_total += 2 * rows * batch
        if affine["bias_mode"] == "output_channel":
                expected_bias_dtype = "F64" if dtype_name == "F64" else "F32"
                if affine["bias_dtype"] != expected_bias_dtype:
                    raise ValueError(
                        "Grouped L2 reference requires output-channel bias dtype "
                        f"{expected_bias_dtype}"
                    )
        branch_scratch = (
            batch * compute_itemsize
            if affine["bias_mode"] in ("scalar", "output_channel") else 0
        )
        residual = descriptor["residual"]
        if profile == "LOW_RANK":
            expected_factor_dtype = "F64" if dtype_name == "F64" else "F32"
            if residual["factor_dtype"] != expected_factor_dtype:
                raise ValueError(
                    "Grouped L2 reference requires low-rank factor dtype "
                    f"{expected_factor_dtype}"
                )
            rank = int(residual["rank"])
            branch_scratch = (
                rank * batch * compute_itemsize + batch * compute_itemsize
            )
            residual_flops_total += 2 * rank * (rows + columns) * batch
        elif profile == "SPARSE":
            expected_value_dtype = "F64" if dtype_name == "F64" else "F32"
            if residual["value_dtype"] != expected_value_dtype:
                raise ValueError(
                    "Grouped L2 reference requires sparse value dtype "
                    f"{expected_value_dtype}"
                )
            branch_scratch = max(branch_scratch, batch * compute_itemsize)
            residual_flops_total += 2 * int(residual["nnz"]) * batch
        elif profile == "QUANTIZED_DENSE":
            expected_scale_dtype = "F64" if dtype_name == "F64" else "F32"
            if residual["scale_dtype"] != expected_scale_dtype:
                raise ValueError(
                    "Grouped L2 reference requires quantized scale dtype "
                    f"{expected_scale_dtype}"
                )
            scales = payloads[residual["scales_key"]]
            branch_scratch = (
                columns * compute_itemsize
                + batch * compute_itemsize
                + int(scales.nbytes)
            )
            residual_flops_total += 2 * rows * columns * batch
            dequant_ops_total += rows * columns
        max_branch_scratch = max(max_branch_scratch, branch_scratch)

    if needs_input_sum:
        # The shared input reduction is performed once for the whole group.
        affine_ops_total += columns * batch
    input_sum_bytes = batch * compute_itemsize if needs_input_sum else 0
    scratch_peak_bytes = (
        source_staging_bytes
        + source_compute_bytes
        + input_compute_bytes
        + shared_product_bytes
        + input_sum_bytes
        + max_branch_scratch
    )
    if scratch_peak_bytes > max_scratch_bytes:
        raise MemoryError(
            f"Grouped source staging/conversion, input, shared product and "
            f"residual scratch require "
            f"{scratch_peak_bytes} bytes; max_scratch_bytes={max_scratch_bytes}"
        )

    canonical_source = _canonical_source(source_array, dtype_name)
    if hashlib.sha256(memoryview(canonical_source).cast("B")).hexdigest() != source_digest:
        raise ValueError("Grouped approximate source SHA-256 mismatch")
    x = np.ascontiguousarray(input_array.astype(compute_dtype, copy=False))
    if not np.isfinite(x).all():
        raise ValueError("Linear inputs must contain only finite values")
    source_values = _to_compute(canonical_source, dtype_name)
    if not np.isfinite(source_values).all():
        raise ValueError("Grouped source contains non-finite values")
    base = source_values.T if transform == "transpose_2d" else source_values
    shared_source_product = np.asarray(base @ x, dtype=compute_dtype)
    if not np.isfinite(shared_source_product).all():
        raise FloatingPointError("Shared source matmul produced non-finite values")
    input_sum = (
        np.sum(x, axis=0, dtype=compute_dtype)
        if needs_input_sum else None
    )

    outputs: list[np.ndarray] = []
    for descriptor, payloads, profile in zip(descriptors, validated_payloads, profiles):
        affine = descriptor["affine"]
        scale = compute_dtype(_finite_number(affine["scale"], "affine.scale"))
        output = np.asarray(shared_source_product * scale, dtype=compute_dtype)

        bias_mode = affine["bias_mode"]
        if bias_mode == "scalar":
            scalar_bias = compute_dtype(_finite_number(affine["bias"], "affine.bias"))
            row_contribution = np.empty((batch,), dtype=compute_dtype)
            np.multiply(scalar_bias, input_sum, out=row_contribution)
            for row_index in range(rows):
                output[row_index] += row_contribution
            del row_contribution
        elif bias_mode == "output_channel":
            bias = payloads[affine["bias_key"]]
            row_contribution = np.empty((batch,), dtype=compute_dtype)
            for row_index in range(rows):
                np.multiply(bias[row_index], input_sum, out=row_contribution)
                output[row_index] += row_contribution
            del row_contribution

        residual = descriptor["residual"]
        if profile == "LOW_RANK":
            u = payloads[residual["u_key"]]
            v = payloads[residual["v_key"]]
            low_rank_intermediate = v.T @ x
            rows_per_tile = max(
                1,
                (max_scratch_bytes - source_staging_bytes - source_compute_bytes
                 - input_compute_bytes - shared_product_bytes - input_sum_bytes
                 - low_rank_intermediate.nbytes)
                // max(1, batch * compute_itemsize),
            )
            if rows_per_tile < 1:
                raise MemoryError("Grouped low-rank scratch budget is insufficient")
            for row_start in range(0, rows, rows_per_tile):
                row_stop = min(rows, row_start + rows_per_tile)
                contribution = u[row_start:row_stop] @ low_rank_intermediate
                output[row_start:row_stop] += contribution
                del contribution
            del low_rank_intermediate
        elif profile == "SPARSE":
            sparse_rows = payloads[residual["rows_key"]]
            sparse_cols = payloads[residual["cols_key"]]
            sparse_values = payloads[residual["values_key"]]
            contribution = np.empty((batch,), dtype=compute_dtype)
            for index in range(int(residual["nnz"])):
                np.multiply(
                    sparse_values[index],
                    x[int(sparse_cols[index])],
                    out=contribution,
                )
                output[int(sparse_rows[index])] += contribution
            del contribution
        elif profile == "QUANTIZED_DENSE":
            quantized = payloads[residual["values_key"]]
            scales = np.asarray(
                payloads[residual["scales_key"]], dtype=compute_dtype
            )
            group_axis = residual.get("group_axis")
            group_size = residual.get("group_size")
            for row_index in range(rows):
                residual_row = quantized[row_index].astype(compute_dtype)
                if group_axis is None:
                    residual_row *= scales.reshape(-1)[0]
                elif group_axis == 0:
                    residual_row *= scales[row_index // int(group_size)]
                else:
                    for group_index, group_scale in enumerate(scales):
                        start = group_index * int(group_size)
                        stop = min(columns, start + int(group_size))
                        residual_row[start:stop] *= group_scale
                contribution = residual_row @ x
                output[row_index] += contribution
                del residual_row
                del contribution

        if not np.isfinite(output).all():
            raise FloatingPointError("Grouped structured linear output became non-finite")
        outputs.append(output)

    individual_source_matmul_flops = (
        2 * rows * columns * batch * len(descriptors)
    )
    shared_source_matmul_flops = 2 * rows * columns * batch
    return outputs, {
        "execution": "L2_CPU_SHARED_SOURCE_REFERENCE",
        "target_count": len(descriptors),
        "profiles": profiles,
        "full_target_weight_materialized": False,
        "shared_source_matmul_flops_estimate": shared_source_matmul_flops,
        "independent_source_matmul_flops_estimate": individual_source_matmul_flops,
        "source_matmul_flops_saved_estimate": (
            individual_source_matmul_flops - shared_source_matmul_flops
        ),
        "affine_offset_ops_estimate": affine_ops_total,
        "residual_flops_estimate": residual_flops_total,
        "quantized_dequant_multiply_ops_estimate": dequant_ops_total,
        "total_arithmetic_ops_estimate": (
            shared_source_matmul_flops + affine_ops_total
            + residual_flops_total + dequant_ops_total
        ),
        "result_bytes": output_bytes,
        "scratch_budget_bytes": max_scratch_bytes,
        "scratch_peak_estimate_bytes": scratch_peak_bytes,
    }
