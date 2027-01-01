"""RFS Recursive Family Graph.

RFSRF1 is the existing lossless two-version graph with split/leaf/xor/ref nodes.
RFSRF2 extends the same graph with exact domain_ref source-block dependencies and
byte-preserving transforms. The Reader dispatches both physical versions.

Graph operations:
  split:      recursively partition a logical tensor region;
  leaf:       store a raw/DEFLATE+transform tile;
  xor:        reconstruct a target tile from base bytes XOR delta bytes;
  ref:        reuse an already stored identical block;
  domain_ref: transform another graph block and apply an exact XOR residual.

RFSRF2 preserves the RFSRF1 operations and their semantics. It is an extension
of the Recursive Family subsystem, not an independent Fractal Engine. Region
reads decode only intersecting source/residual regions; full tensor streaming
verifies the logical tensor SHA-256 at end-of-stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import threading
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from .format import DTYPE_SIZES
from .parallel import ordered_parallel_map, resolve_parallel_workers
from .safetensors_adapter import _iter_tensor_blocks, _torch_tensor_to_bytes
from .w16_recursive_codec import (
    _best_leaf, _candidate_transforms, _inflate, _inverse_transform, _transform,
)

MAGIC = b"RFSRF1\r\n"  # 8 bytes
HEADER = struct.Struct("<8sQ")
FOOTER_SIZE = 32
FORMAT_VERSION = 1
MAX_MANIFEST_BYTES = 128 * 1024 * 1024
MAX_GRAPH_DEPTH = 128
MAX_RFSRF2_DEPENDENCY_DEPTH = 64
MAX_GRAPH_NODES = 2_000_000
MAX_RFSRF2_LEAF_BYTES = 64 * 1024 * 1024
MAX_DISCOVERY_BLOCKS = 100_000
MAX_DISCOVERY_INPUT_BYTES = 1024 * 1024 * 1024 * 1024
MAX_RFSRF2_ENCODER_CANDIDATE_PROBES = 100_000
MAX_RFSRF2_ENCODER_CANDIDATE_RAW_BYTES = 4 * 1024 * 1024 * 1024

_UNSIGNED_BY_SIZE = {
    1: np.dtype("u1"),
    2: np.dtype("<u2"),
    4: np.dtype("<u4"),
    8: np.dtype("<u8"),
}

_NP_DTYPE_BY_NAME = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("u1"), "I8": np.dtype("i1"),
    "U16": np.dtype("<u2"), "I16": np.dtype("<i2"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"), "I32": np.dtype("<i4"), "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"), "I64": np.dtype("<i8"), "F64": np.dtype("<f8"),
}


def _sha256(data: bytes | bytearray | memoryview) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def _numpy_dtype_name(dtype: np.dtype) -> str:
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return "BOOL"
    table = {
        ("u", 1): "U8", ("i", 1): "I8",
        ("u", 2): "U16", ("i", 2): "I16", ("f", 2): "F16",
        ("u", 4): "U32", ("i", 4): "I32", ("f", 4): "F32",
        ("u", 8): "U64", ("i", 8): "I64", ("f", 8): "F64",
    }
    try:
        return table[(dt.kind, dt.itemsize)]
    except KeyError as exc:
        raise TypeError(f"Unsupported NumPy dtype for RFS Recursive Family: {dt}") from exc


def _numel(shape: Sequence[int]) -> int:
    return math.prod(int(x) for x in shape)


def _rfsrf2_default_block_shape(
    shape: Sequence[int], itemsize: int, leaf_bytes: int
) -> tuple[int, ...]:
    """Choose the largest near-proportional block shape within the leaf budget."""
    dimensions = tuple(int(dim) for dim in shape)
    if not dimensions:
        return ()
    if (itemsize <= 0 or leaf_bytes < itemsize
            or any(dim <= 0 for dim in dimensions)):
        raise ValueError("Invalid shape/itemsize/leaf_bytes for RFSRF2 block layout")
    target_items = max(1, leaf_bytes // itemsize)
    total_items = math.prod(dimensions)
    if total_items <= target_items:
        return dimensions

    def candidate(scale: float) -> tuple[int, ...]:
        return tuple(
            max(1, min(dim, int(dim * scale)))
            for dim in dimensions
        )

    low = 0.0
    high = 1.0
    for _ in range(64):
        mid = (low + high) / 2.0
        block = candidate(mid)
        if math.prod(block) <= target_items:
            low = mid
        else:
            high = mid
    result = candidate(low)
    while math.prod(result) > target_items:
        axis = max(
            (index for index, value in enumerate(result) if value > 1),
            key=lambda index: result[index],
        )
        mutable = list(result)
        mutable[axis] -= 1
        result = tuple(mutable)
    return result


def _validate_version_label(label: str) -> str:
    if not isinstance(label, str) or not label or len(label) > 80:
        raise ValueError("Version labels must be non-empty strings of at most 80 characters")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if any(ch not in allowed for ch in label):
        raise ValueError("Version labels may contain only letters, digits, dot, underscore and hyphen")
    return label


def _validate_shape(shape: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(x) for x in shape)
    if len(result) > 16 or any(x < 0 for x in result):
        raise ValueError(f"Invalid tensor shape: {result}")
    return result


def _validate_rfsrf2_shape(shape: Any, label: str) -> tuple[int, ...]:
    if not isinstance(shape, list) or len(shape) > 16:
        raise ValueError(f"RFSRF2 {label} must be a shape list of rank <= 16")
    if any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
        for dim in shape
    ):
        raise ValueError(f"RFSRF2 {label} dimensions must be positive integers")
    return tuple(shape)


def _raw_from_numpy_region(array: np.ndarray, bounds: tuple[tuple[int, int], ...]) -> bytes:
    if array.ndim == 0:
        return array.tobytes(order="C")
    index = tuple(slice(start, stop) for start, stop in bounds)
    return np.ascontiguousarray(array[index]).tobytes(order="C")


def _raw_from_safetensors_region(
    safe_file: Any,
    tensor_name: str,
    tensor_slice: Any,
    bounds: tuple[tuple[int, int], ...],
    shape: tuple[int, ...],
) -> bytes:
    if not shape:
        return _torch_tensor_to_bytes(safe_file.get_tensor(tensor_name))
    index = tuple(slice(start, stop) for start, stop in bounds)
    return _torch_tensor_to_bytes(tensor_slice[index])


def _decode_encoded_leaf(encoded: bytes, descriptor: dict[str, Any], shape: tuple[int, ...], itemsize: int) -> bytes:
    if descriptor["storage"] == "raw":
        raw = encoded
    elif descriptor["storage"] == "deflate":
        transformed = _inflate(encoded, int(descriptor["raw_size"]))
        raw = _inverse_transform(transformed, shape, itemsize, str(descriptor["transform"]))
    else:
        raise ValueError(f"Unsupported leaf storage: {descriptor.get('storage')!r}")
    expected_size = _numel(shape) * itemsize
    if len(raw) != expected_size:
        raise ValueError(f"Leaf raw size mismatch: {len(raw)} != {expected_size}")
    if _sha256(raw) != descriptor["raw_sha256"]:
        raise ValueError("Leaf SHA-256 mismatch")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != int(descriptor["raw_crc32"]):
        raise ValueError("Leaf CRC32 mismatch")
    return raw


def _best_leaf_sampled(
    raw: bytes,
    shape: tuple[int, ...],
    itemsize: int,
    level: int,
    *,
    sample_bytes: int = 64 * 1024,
    shortlist: int = 2,
) -> tuple[bytes, dict[str, Any]]:
    """Fast deterministic search: score transforms on a tile sample, then
    compress only a small shortlisted set on the complete tile.

    This is still fully lossless. The search is heuristic rather than globally
    exhaustive, so the manifest records which search mode created the archive.
    """
    if len(raw) <= max(sample_bytes * 2, 128 * 1024) or len(shape) == 0:
        return _best_leaf(raw, shape, itemsize, level)

    # Preserve row geometry for 2-D predictors. For other ranks, flat/byte
    # predictors are shape-independent, so a one-dimensional sample is valid.
    if len(shape) == 2:
        row_bytes = int(shape[1]) * itemsize
        rows = max(1, min(int(shape[0]), sample_bytes // max(1, row_bytes)))
        sample_shape = (rows, int(shape[1]))
        sample_len = rows * row_bytes
    elif len(shape) == 1:
        count = max(1, min(int(shape[0]), sample_bytes // itemsize))
        sample_shape = (count,)
        sample_len = count * itemsize
    else:
        count = max(1, min(_numel(shape), sample_bytes // itemsize))
        sample_shape = (count,)
        sample_len = count * itemsize

    sample = raw[:sample_len]
    candidates = _candidate_transforms(sample_shape, itemsize)
    scored: list[tuple[int, str]] = []
    for name in candidates:
        transformed = _transform(sample, sample_shape, itemsize, name)
        scored.append((len(zlib.compress(transformed, level)), name))
    scored.sort(key=lambda item: (item[0], item[1]))

    selected = [name for _, name in scored[:max(1, shortlist)]]
    # Identity remains a full-tile control even when a short sample is
    # unrepresentative (e.g. unusually compressible leading rows).
    if "identity" not in selected:
        selected.append("identity")

    best_data = raw
    best = {
        "storage": "raw",
        "transform": "identity",
        "raw_size": len(raw),
        "stored_size": len(raw),
        "raw_sha256": _sha256(raw),
        "raw_crc32": zlib.crc32(raw) & 0xFFFFFFFF,
    }
    for name in selected:
        transformed = _transform(raw, shape, itemsize, name)
        compressed = zlib.compress(transformed, level)
        if len(compressed) < len(best_data):
            best_data = compressed
            best = {
                "storage": "deflate",
                "transform": name,
                "raw_size": len(raw),
                "stored_size": len(compressed),
                "raw_sha256": _sha256(raw),
                "raw_crc32": zlib.crc32(raw) & 0xFFFFFFFF,
            }
    return best_data, best


class RFSRecursiveFamilyWriter:
    """Build a two-version recursive family graph from tensor pairs."""

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        base_version: str = "base",
        target_version: str = "target",
        model_metadata: dict[str, Any] | None = None,
        leaf_bytes: int = 1024 * 1024,
        deflate_level: int = 6,
        overwrite: bool = False,
        codec_search: str = "sampled",
        sample_bytes: int = 64 * 1024,
    ) -> None:
        self.output_path = Path(output_path)
        self.base_version = _validate_version_label(base_version)
        self.target_version = _validate_version_label(target_version)
        if self.base_version == self.target_version:
            raise ValueError("Base and target version labels must differ")
        if leaf_bytes <= 0 or deflate_level not in range(10):
            raise ValueError("leaf_bytes must be positive and deflate_level must be in [0, 9]")
        if self.output_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.leaf_bytes = int(leaf_bytes)
        self.deflate_level = int(deflate_level)
        if codec_search not in ("sampled", "exhaustive"):
            raise ValueError("codec_search must be 'sampled' or 'exhaustive'")
        if sample_bytes < 4096:
            raise ValueError("sample_bytes must be at least 4096")
        self.codec_search = codec_search
        self.sample_bytes = int(sample_bytes)
        self.model_metadata = model_metadata or {}
        self._processed_leaf_pairs = 0
        self._processed_tensor_bytes = 0
        self._total_tensor_bytes = 0
        self._current_tensor_name = ""
        self.overwrite = overwrite
        self._payload_tmp = self.output_path.with_suffix(self.output_path.suffix + ".payload.tmp")
        self._payload = open(self._payload_tmp, "w+b")
        self.nodes: dict[str, dict[str, Any]] = {}
        self.tensors: list[dict[str, Any]] = []
        self._next_node = 0
        self._leaf_dedup: dict[tuple[Any, ...], str] = {}
        self.stats: dict[str, Any] = {
            "tensor_count": 0,
            "raw_base_bytes": 0,
            "raw_target_bytes": 0,
            "standalone_recursive_payload_estimate": 0,
            "family_payload_bytes": 0,
            "base_region_count": 0,
            "target_xor_leaf_count": 0,
            "target_full_leaf_count": 0,
            "ref_node_count": 0,
            "split_node_count": 0,
            "xor_node_count": 0,
            "candidate_transform_counts": {"base": {}, "delta": {}, "full": {}},
            "stored_transform_counts": {},
        }
        self._finalized = False

    def _new_id(self) -> str:
        self._next_node += 1
        return f"n{self._next_node:09d}"

    def _store_leaf(
        self,
        raw: bytes,
        shape: tuple[int, ...],
        dtype: str,
        itemsize: int,
        encoded: bytes,
        descriptor: dict[str, Any],
        role: str,
    ) -> str:
        key = (dtype, shape, descriptor["raw_sha256"])
        existing = self._leaf_dedup.get(key)
        if existing is not None:
            node_id = self._new_id()
            self.nodes[node_id] = {"op": "ref", "shape": list(shape), "dtype": dtype, "itemsize": itemsize, "target": existing}
            self.stats["ref_node_count"] += 1
            return node_id

        expected = _decode_encoded_leaf(encoded, descriptor, shape, itemsize)
        if expected != raw:
            raise ValueError("Internal leaf encode/decode exactness check failed")
        offset = self._payload.tell()
        self._payload.write(encoded)
        node_id = self._new_id()
        self.nodes[node_id] = {
            "op": "leaf",
            "shape": list(shape),
            "dtype": dtype,
            "itemsize": itemsize,
            "offset": offset,
            "stored_size": len(encoded),
            "storage": descriptor["storage"],
            "transform": descriptor["transform"],
            "raw_size": len(raw),
            "raw_sha256": descriptor["raw_sha256"],
            "raw_crc32": int(descriptor["raw_crc32"]),
        }
        self._leaf_dedup[key] = node_id
        self.stats["family_payload_bytes"] += len(encoded)
        transform_key = f"{role}:{descriptor['storage']}:{descriptor['transform']}"
        self.stats["stored_transform_counts"][transform_key] = (
            self.stats["stored_transform_counts"].get(transform_key, 0) + 1
        )
        return node_id

    def _encode_leaf(
        self,
        raw: bytes,
        shape: tuple[int, ...],
        dtype: str,
        itemsize: int,
        role: str,
    ) -> tuple[bytes, dict[str, Any]]:
        if self.codec_search == "sampled":
            encoded, descriptor = _best_leaf_sampled(
                raw, shape, itemsize, self.deflate_level, sample_bytes=self.sample_bytes
            )
        else:
            encoded, descriptor = _best_leaf(raw, shape, itemsize, self.deflate_level)
        counts = self.stats["candidate_transform_counts"][role]
        transform = str(descriptor["transform"])
        counts[transform] = counts.get(transform, 0) + 1
        return encoded, descriptor

    def _build_pair_region(
        self,
        base_getter: Callable[[tuple[tuple[int, int], ...]], bytes],
        target_getter: Callable[[tuple[tuple[int, int], ...]], bytes],
        full_shape: tuple[int, ...],
        bounds: tuple[tuple[int, int], ...],
        dtype: str,
        itemsize: int,
        *,
        depth: int = 0,
    ) -> tuple[str, str]:
        if depth > MAX_GRAPH_DEPTH:
            raise ValueError("Recursive partition exceeded maximum graph depth")
        region_shape = tuple(stop - start for start, stop in bounds)
        raw_size = _numel(region_shape) * itemsize

        if raw_size > self.leaf_bytes and region_shape:
            axis = max(range(len(region_shape)), key=lambda index: region_shape[index])
            midpoint = region_shape[axis] // 2
            if midpoint <= 0 or midpoint >= region_shape[axis]:
                raise ValueError("Cannot split recursive tensor region further")
            left_bounds = list(bounds)
            right_bounds = list(bounds)
            axis_start, axis_stop = bounds[axis]
            left_bounds[axis] = (axis_start, axis_start + midpoint)
            right_bounds[axis] = (axis_start + midpoint, axis_stop)
            base_left, target_left = self._build_pair_region(
                base_getter, target_getter, full_shape, tuple(left_bounds), dtype, itemsize, depth=depth + 1
            )
            base_right, target_right = self._build_pair_region(
                base_getter, target_getter, full_shape, tuple(right_bounds), dtype, itemsize, depth=depth + 1
            )
            base_node = self._new_id()
            target_node = self._new_id()
            shape_list = list(region_shape)
            left_shape = list(region_shape); left_shape[axis] = midpoint
            right_shape = list(region_shape); right_shape[axis] -= midpoint
            self.nodes[base_node] = {
                "op": "split", "shape": shape_list, "dtype": dtype, "itemsize": itemsize, "axis": axis,
                "midpoint": midpoint, "left_shape": left_shape, "right_shape": right_shape,
                "left": base_left, "right": base_right,
            }
            self.nodes[target_node] = {
                "op": "split", "shape": shape_list, "dtype": dtype, "itemsize": itemsize, "axis": axis,
                "midpoint": midpoint, "left_shape": left_shape, "right_shape": right_shape,
                "left": target_left, "right": target_right,
            }
            self.stats["split_node_count"] += 2
            return base_node, target_node

        raw_base = base_getter(bounds)
        raw_target = target_getter(bounds)
        expected = raw_size
        if len(raw_base) != expected or len(raw_target) != expected:
            raise ValueError(
                f"Tensor region byte-size mismatch for {region_shape}: "
                f"base={len(raw_base)}, target={len(raw_target)}, expected={expected}"
            )
        raw_delta = np.bitwise_xor(
            np.frombuffer(raw_base, dtype=np.uint8), np.frombuffer(raw_target, dtype=np.uint8)
        ).tobytes()

        base_encoded, base_desc = self._encode_leaf(raw_base, region_shape, dtype, itemsize, "base")
        delta_encoded, delta_desc = self._encode_leaf(raw_delta, region_shape, dtype, itemsize, "delta")
        full_encoded, full_desc = self._encode_leaf(raw_target, region_shape, dtype, itemsize, "full")

        self.stats["standalone_recursive_payload_estimate"] += len(base_encoded) + len(full_encoded)
        base_node = self._store_leaf(raw_base, region_shape, dtype, itemsize, base_encoded, base_desc, "base")
        self.stats["base_region_count"] += 1

        # Account for the extra XOR graph node. A full target leaf is preferred
        # when its representation is no larger than the delta payload plus node overhead.
        xor_node_overhead_estimate = 96
        if len(delta_encoded) + xor_node_overhead_estimate < len(full_encoded):
            delta_node = self._store_leaf(raw_delta, region_shape, dtype, itemsize, delta_encoded, delta_desc, "delta")
            target_node = self._new_id()
            self.nodes[target_node] = {
                "op": "xor", "shape": list(region_shape), "dtype": dtype, "itemsize": itemsize,
                "base": base_node, "delta": delta_node,
            }
            self.stats["target_xor_leaf_count"] += 1
            self.stats["xor_node_count"] += 1
        else:
            target_node = self._store_leaf(raw_target, region_shape, dtype, itemsize, full_encoded, full_desc, "full")
            self.stats["target_full_leaf_count"] += 1

        self._processed_leaf_pairs += 1
        self._processed_tensor_bytes += raw_size
        if self._processed_leaf_pairs % 16 == 0:
            percent = (100.0 * self._processed_tensor_bytes / self._total_tensor_bytes) if self._total_tensor_bytes else 0.0
            print(
                f"[W16.1] tiles={self._processed_leaf_pairs:,} | "
                f"logical={self._processed_tensor_bytes / (1024**3):.2f}/"
                f"{self._total_tensor_bytes / (1024**3):.2f} GiB ({percent:.1f}%) | "
                f"tensor={self._current_tensor_name} | "
                f"payload={self.stats['family_payload_bytes'] / (1024**3):.2f} GiB",
                flush=True,
            )
        return base_node, target_node

    def add_tensor_pair(self, name: str, base_array: np.ndarray, target_array: np.ndarray) -> None:
        if self._finalized:
            raise RuntimeError("Writer already finalized")
        if any(item["name"] == name for item in self.tensors):
            raise ValueError(f"Duplicate logical tensor: {name}")
        base = np.asarray(base_array)
        target = np.asarray(target_array)
        if base.dtype.itemsize > 1 and base.dtype.byteorder == ">":
            base = base.astype(base.dtype.newbyteorder("<"), copy=True)
        if target.dtype.itemsize > 1 and target.dtype.byteorder == ">":
            target = target.astype(target.dtype.newbyteorder("<"), copy=True)
        if not base.flags.c_contiguous:
            base = np.array(base, order="C", copy=True)
        if not target.flags.c_contiguous:
            target = np.array(target, order="C", copy=True)
        if base.shape != target.shape or base.dtype != target.dtype:
            raise ValueError(f"Tensor schema mismatch for {name}: base={base.dtype}{base.shape}, target={target.dtype}{target.shape}")
        dtype = _numpy_dtype_name(base.dtype)
        shape = _validate_shape(base.shape)
        itemsize = int(base.dtype.itemsize)
        if itemsize != DTYPE_SIZES[dtype]:
            raise ValueError(f"Internal dtype size mismatch for {dtype}")
        base_bounds = tuple((0, int(dim)) for dim in shape)

        def base_getter(bounds: tuple[tuple[int, int], ...]) -> bytes:
            return _raw_from_numpy_region(base, bounds)

        def target_getter(bounds: tuple[tuple[int, int], ...]) -> bytes:
            return _raw_from_numpy_region(target, bounds)

        base_root, target_root = self._build_pair_region(
            base_getter, target_getter, shape, base_bounds, dtype, itemsize
        )
        base_raw = memoryview(base).cast("B")
        target_raw = memoryview(target).cast("B")
        self._record_tensor(name, dtype, shape, itemsize, base_root, target_root,
                            _sha256(base_raw), _sha256(target_raw))

    def _record_tensor(
        self, name: str, dtype: str, shape: tuple[int, ...], itemsize: int,
        base_root: str, target_root: str, base_hash: str, target_hash: str,
    ) -> None:
        nbytes = _numel(shape) * itemsize
        self.tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": list(shape),
            "nbytes": nbytes,
            "roots": {self.base_version: base_root, self.target_version: target_root},
            "sha256": {self.base_version: base_hash, self.target_version: target_hash},
        })
        self.stats["tensor_count"] += 1
        self.stats["raw_base_bytes"] += nbytes
        self.stats["raw_target_bytes"] += nbytes

    def add_safetensors_pair(
        self,
        name: str,
        base_file: Any,
        target_file: Any,
        base_schema: tuple[str, tuple[int, ...]],
        target_schema: tuple[str, tuple[int, ...]],
    ) -> None:
        if base_schema != target_schema:
            raise ValueError(f"Tensor schema mismatch for {name}: {base_schema} != {target_schema}")
        dtype, shape = base_schema
        if dtype not in DTYPE_SIZES:
            raise ValueError(f"Unsupported Safetensors dtype: {dtype}")
        shape = _validate_shape(shape)
        itemsize = DTYPE_SIZES[dtype]
        if dtype not in _NP_DTYPE_BY_NAME:
            raise ValueError(f"No reader dtype mapping for Safetensors dtype {dtype}")
        base_slice = base_file.get_slice(name)
        target_slice = target_file.get_slice(name)
        self._current_tensor_name = name
        full_bounds = tuple((0, int(dim)) for dim in shape)

        def base_getter(bounds: tuple[tuple[int, int], ...]) -> bytes:
            return _raw_from_safetensors_region(base_file, name, base_slice, bounds, shape)

        def target_getter(bounds: tuple[tuple[int, int], ...]) -> bytes:
            return _raw_from_safetensors_region(target_file, name, target_slice, bounds, shape)

        base_root, target_root = self._build_pair_region(
            base_getter, target_getter, shape, full_bounds, dtype, itemsize
        )
        print(f"[W16.1] hashing source tensor: {name}", flush=True)
        base_digest = hashlib.sha256()
        target_digest = hashlib.sha256()
        for block in _iter_tensor_blocks(base_file, name, base_slice, list(shape), dtype, 4 * 1024 * 1024):
            base_digest.update(block)
        for block in _iter_tensor_blocks(target_file, name, target_slice, list(shape), dtype, 4 * 1024 * 1024):
            target_digest.update(block)
        self._record_tensor(name, dtype, shape, itemsize, base_root, target_root,
                            base_digest.hexdigest(), target_digest.hexdigest())

    def finalize(self) -> dict[str, Any]:
        if self._finalized:
            raise RuntimeError("Writer already finalized")
        self._payload.flush()
        payload_bytes = self._payload.tell()
        self.stats["family_payload_bytes"] = payload_bytes
        saving_bytes = self.stats["standalone_recursive_payload_estimate"] - payload_bytes
        saving_percent = (
            100.0 * saving_bytes / self.stats["standalone_recursive_payload_estimate"]
            if self.stats["standalone_recursive_payload_estimate"] else 0.0
        )
        manifest = {
            "format": "RFS-RECURSIVE-FAMILY",
            "version": FORMAT_VERSION,
            "model": self.model_metadata,
            "versions": {
                self.base_version: {"parent": None, "role": "base"},
                self.target_version: {"parent": self.base_version, "role": "target"},
            },
            "leaf_bytes": self.leaf_bytes,
            "deflate_level": self.deflate_level,
            "codec_search": self.codec_search,
            "codec_sample_bytes": self.sample_bytes if self.codec_search == "sampled" else None,
            "tensors": self.tensors,
            "nodes": self.nodes,
            "payload_bytes": payload_bytes,
            "build_stats": self.stats,
        }
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            self.close()
            raise ValueError(f"Recursive family manifest exceeds {MAX_MANIFEST_BYTES} bytes")

        try:
            if self.output_path.exists() and not self.overwrite:
                raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
            # Expand the payload spool in-place and shift its bytes backwards.
            # This keeps peak disk usage near one archive rather than holding a
            # second full-size copy during finalization. The user-facing output
            # path is replaced atomically only after the temporary file is valid.
            prefix = HEADER.size + len(manifest_bytes)
            final_size = prefix + payload_bytes + FOOTER_SIZE
            self._payload.truncate(final_size)
            cursor = payload_bytes
            shift = prefix
            block_size = 4 * 1024 * 1024
            while cursor > 0:
                start = max(0, cursor - block_size)
                self._payload.seek(start)
                block = self._payload.read(cursor - start)
                self._payload.seek(start + shift)
                self._payload.write(block)
                cursor = start
            self._payload.seek(0)
            self._payload.write(HEADER.pack(MAGIC, len(manifest_bytes)))
            self._payload.write(manifest_bytes)
            self._payload.flush()

            digest = hashlib.sha256()
            self._payload.seek(0)
            remaining = final_size - FOOTER_SIZE
            while remaining:
                block = self._payload.read(min(block_size, remaining))
                if not block:
                    raise IOError("Unexpected EOF while hashing finalized Recursive Family archive")
                digest.update(block)
                remaining -= len(block)
            self._payload.seek(final_size - FOOTER_SIZE)
            self._payload.write(digest.digest())
            self._payload.flush(); os.fsync(self._payload.fileno())
            self._payload.close()
            if self.output_path.exists() and not self.overwrite:
                raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
            os.replace(self._payload_tmp, self.output_path)
        except Exception:
            self.close()
            raise
        finally:
            if not self._payload.closed:
                self._payload.close()
        self._finalized = True
        file_bytes = self.output_path.stat().st_size
        return {
            "ok": True,
            "output": str(self.output_path),
            "file_bytes": file_bytes,
            "manifest_bytes": len(manifest_bytes),
            "payload_bytes": payload_bytes,
            "standalone_recursive_payload_estimate": self.stats["standalone_recursive_payload_estimate"],
            "family_payload_savings_bytes": saving_bytes,
            "family_payload_savings_percent": saving_percent,
            **self.stats,
            "archive_sha256": _file_sha256(self.output_path),
        }

    def close(self) -> None:
        try:
            if not self._payload.closed:
                self._payload.close()
        finally:
            self._payload_tmp.unlink(missing_ok=True)

    def __enter__(self) -> "RFSRecursiveFamilyWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            self.close()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_recursive_family_from_safetensors(
    base_source_path: str | os.PathLike[str],
    target_source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    base_version: str = "base",
    target_version: str = "target",
    leaf_bytes: int = 1024 * 1024,
    deflate_level: int = 6,
    overwrite: bool = False,
    architecture: str = "unknown",
    codec_search: str = "sampled",
    sample_bytes: int = 64 * 1024,
) -> dict[str, Any]:
    """Build a recursive family graph from two schema-identical Safetensors files.

    Safetensors regions are read tile-by-tile; no whole model is materialized.
    Tensor schema changes are rejected in this first graph revision, matching
    the explicit W15.2 family constraint.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Install safetensors to build a Recursive Family archive") from exc

    base_path = Path(base_source_path)
    target_path = Path(target_source_path)
    output = Path(output_path)
    if not base_path.is_file() or not target_path.is_file():
        raise FileNotFoundError("Both base and target Safetensors files must exist")
    if base_path.resolve() == target_path.resolve():
        raise ValueError("Base and target source files must be different")
    if output.resolve() in (base_path.resolve(), target_path.resolve()):
        raise ValueError("Output path must not point to either source")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists and will not be overwritten: {output}")

    with safe_open(str(base_path), framework="pt", device="cpu") as base_file, safe_open(
        str(target_path), framework="pt", device="cpu"
    ) as target_file:
        base_names = set(base_file.keys())
        target_names = set(target_file.keys())
        if base_names != target_names:
            raise ValueError(
                "Tensor-name schema mismatch: "
                f"missing_in_target={sorted(base_names - target_names)[:10]}, "
                f"extra_in_target={sorted(target_names - base_names)[:10]}"
            )
        schemas: dict[str, tuple[str, tuple[int, ...]]] = {}
        for name in sorted(base_names):
            base_slice = base_file.get_slice(name)
            target_slice = target_file.get_slice(name)
            base_schema = (str(base_slice.get_dtype()).upper(), tuple(int(x) for x in base_slice.get_shape()))
            target_schema = (str(target_slice.get_dtype()).upper(), tuple(int(x) for x in target_slice.get_shape()))
            if base_schema != target_schema:
                raise ValueError(f"Tensor dtype/shape mismatch for {name}: {base_schema} != {target_schema}")
            if base_schema[0] not in DTYPE_SIZES:
                raise ValueError(f"Unsupported Safetensors dtype {base_schema[0]} for {name}")
            schemas[name] = base_schema

        metadata = {
            "architecture": architecture,
            "source_format": "safetensors",
            "source_files": {
                "base": {"name": base_path.name, "bytes": base_path.stat().st_size},
                "target": {"name": target_path.name, "bytes": target_path.stat().st_size},
            },
        }
        writer = RFSRecursiveFamilyWriter(
            output,
            base_version=base_version,
            target_version=target_version,
            model_metadata=metadata,
            leaf_bytes=leaf_bytes,
            deflate_level=deflate_level,
            overwrite=overwrite,
            codec_search=codec_search,
            sample_bytes=sample_bytes,
        )
        writer._total_tensor_bytes = sum(_numel(shape) * DTYPE_SIZES[dtype] for dtype, shape in schemas.values())
        print(
            f"[W16.1] tensors={len(schemas)} | logical tensor bytes="
            f"{writer._total_tensor_bytes / (1024**3):.2f} GiB | "
            f"leaf={leaf_bytes / (1024**2):.2f} MiB | codec-search={codec_search}",
            flush=True,
        )
        try:
            for index, name in enumerate(sorted(base_names), start=1):
                dtype, shape = schemas[name]
                tensor_bytes = _numel(shape) * DTYPE_SIZES[dtype]
                print(
                    f"[W16.1] tensor {index}/{len(base_names)}: {name} "
                    f"({tensor_bytes / (1024**2):.2f} MiB)",
                    flush=True,
                )
                writer.add_safetensors_pair(name, base_file, target_file, schemas[name], schemas[name])
                print(
                    f"[W16.1] completed {index}/{len(base_names)}: {name} | "
                    f"nodes={len(writer.nodes):,} | payload="
                    f"{writer.stats['family_payload_bytes'] / (1024**2):.1f} MiB",
                    flush=True,
                )
            report = writer.finalize()
        except Exception:
            writer.close()
            raise
    report["base_source"] = str(base_path)
    report["target_source"] = str(target_path)
    report["tensor_names"] = sorted(base_names)
    return report




RFSRF2_MAGIC = b"RFSRF2\r\n"
RFSRF2_VERSION = "2.0"


class RFSRecursiveFamilyV2Writer:
    """Build an RFSRF2 snapshot using exact DOMAIN_REF dependencies.

    This first writer is an offline, in-memory model builder. It accepts NumPy
    tensors, creates bounded block views, discovers source candidates, then
    writes one immutable version graph. It does not modify input arrays.
    """

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        version: str = "model",
        object_id: str = "model",
        model_metadata: dict[str, Any] | None = None,
        leaf_bytes: int = 1024 * 1024,
        deflate_level: int = 6,
        overwrite: bool = False,
        discovery_config: Any | None = None,
    ) -> None:
        if (isinstance(leaf_bytes, bool) or not isinstance(leaf_bytes, int)
                or not 0 < leaf_bytes <= MAX_RFSRF2_LEAF_BYTES):
            raise ValueError(
                f"leaf_bytes must be an integer in [1, {MAX_RFSRF2_LEAF_BYTES}]"
            )
        if (isinstance(deflate_level, bool) or not isinstance(deflate_level, int)
                or not 0 <= deflate_level <= 9):
            raise ValueError("deflate_level must be an integer in [0, 9]")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
        self.version = _validate_version_label(version)
        if not isinstance(object_id, str) or not object_id or len(object_id) > 256:
            raise ValueError("object_id must be a non-empty string of at most 256 characters")
        self.object_id = object_id
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")
        metadata_input = {} if model_metadata is None else model_metadata
        try:
            self.model_metadata = json.loads(json.dumps(
                metadata_input, ensure_ascii=False, allow_nan=False
            ))
        except (TypeError, ValueError) as exc:
            raise TypeError("model_metadata must contain JSON-compatible values") from exc
        if not isinstance(self.model_metadata, dict):
            raise TypeError("model_metadata must be a JSON object")
        self.leaf_bytes = int(leaf_bytes)
        self.deflate_level = int(deflate_level)
        self.overwrite = overwrite

        from .fractal_discovery import DiscoveryConfig
        if discovery_config is None:
            discovery_config = DiscoveryConfig(
                max_block_bytes=self.leaf_bytes,
                max_approximate_block_bytes=min(self.leaf_bytes, 8 * 1024 * 1024),
                max_relative_l2=None,
                compression_level=self.deflate_level,
                allow_approximate=False,
            )
        if not isinstance(discovery_config, DiscoveryConfig):
            raise TypeError("discovery_config must be a DiscoveryConfig instance")
        # F3 is strictly LOSSLESS: keep the complete candidate shortlist visible
        # to the encoder, which evaluates it under a separate bounded cost-probe budget.
        if not discovery_config.include_non_saving or discovery_config.allow_approximate:
            config_values = {
                name: getattr(discovery_config, name)
                for name in DiscoveryConfig.__dataclass_fields__
            }
            config_values["include_non_saving"] = True
            config_values["allow_approximate"] = False
            config_values["compression_level"] = self.deflate_level
            discovery_config = DiscoveryConfig(**config_values)
        self.discovery_config = discovery_config

        fd, payload_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfsrf2-payload-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        self._payload_tmp = Path(payload_name)
        self._payload = os.fdopen(fd, "w+b")
        self._tensor_inputs: dict[str, tuple[np.ndarray, tuple[int, ...], str, str]] = {}
        self._expected_blocks = 0
        self._expected_input_bytes = 0
        self.nodes: dict[str, dict[str, Any]] = {}
        self.tensors: list[dict[str, Any]] = []
        self._next_node = 0
        self._leaf_dedup: dict[tuple[str, tuple[int, ...], str], str] = {}
        self._node_depth: dict[str, int] = {}
        self._finalized = False
        self.stats: dict[str, Any] = {
            "tensor_count": 0,
            "block_count": 0,
            "discovery_candidate_count": 0,
            "encoder_candidate_cost_probe_count": 0,
            "encoder_candidate_cost_probe_raw_bytes": 0,
            "encoder_candidate_cost_probe_skipped_count": 0,
            "encoder_candidate_cost_probe_budget_exhausted": False,
            "encoder_candidate_cost_probe_limit": MAX_RFSRF2_ENCODER_CANDIDATE_PROBES,
            "encoder_candidate_cost_probe_raw_bytes_limit": MAX_RFSRF2_ENCODER_CANDIDATE_RAW_BYTES,
            "selected_domain_ref_count": 0,
            "zero_residual_domain_ref_count": 0,
            "exact_residual_domain_ref_count": 0,
            "standalone_block_count": 0,
            "leaf_node_count": 0,
            "split_node_count": 0,
            "ref_node_count": 0,
            "payload_bytes": 0,
        }

    def _ensure_open(self) -> None:
        if self._finalized or self._payload.closed:
            raise RuntimeError("RFSRF2 writer is no longer open")

    def _new_id(self) -> str:
        if self._next_node >= MAX_GRAPH_NODES:
            raise ValueError(f"RFSRF2 node count exceeds {MAX_GRAPH_NODES}")
        self._next_node += 1
        return f"n{self._next_node:09d}"

    @staticmethod
    def _json_node_cost(node_id: str, node: dict[str, Any]) -> int:
        key_bytes = json.dumps(node_id, ensure_ascii=False).encode("utf-8")
        value_bytes = json.dumps(
            node, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        return len(key_bytes) + 1 + len(value_bytes) + 1

    def _preview_leaf(
        self,
        raw: bytes,
        shape: tuple[int, ...],
        dtype: str,
        itemsize: int,
    ) -> tuple[dict[str, Any], bytes, int]:
        raw_hash = _sha256(raw)
        key = (dtype, shape, raw_hash)
        node_id = f"n{self._next_node + 1:09d}"
        existing = self._leaf_dedup.get(key)
        if existing is not None:
            node = {
                "op": "ref",
                "shape": list(shape),
                "dtype": dtype,
                "itemsize": itemsize,
                "target": existing,
            }
            return node, b"", self._json_node_cost(node_id, node)

        encoded, descriptor = _best_leaf(raw, shape, itemsize, self.deflate_level)
        if _decode_encoded_leaf(encoded, descriptor, shape, itemsize) != raw:
            raise ValueError("RFSRF2 internal leaf encode/decode exactness check failed")
        node = {
            "op": "leaf",
            "shape": list(shape),
            "dtype": dtype,
            "itemsize": itemsize,
            "offset": int(self._payload.tell()),
            "stored_size": len(encoded),
            "storage": descriptor["storage"],
            "transform": descriptor["transform"],
            "raw_size": len(raw),
            "raw_sha256": descriptor["raw_sha256"],
            "raw_crc32": int(descriptor["raw_crc32"]),
        }
        return node, encoded, len(encoded) + self._json_node_cost(node_id, node)

    def _store_leaf(
        self,
        raw: bytes,
        shape: tuple[int, ...],
        dtype: str,
        itemsize: int,
    ) -> str:
        self._ensure_open()
        if not raw:
            raise ValueError("RFSRF2 does not store empty leaf payloads")
        raw_hash = _sha256(raw)
        key = (dtype, shape, raw_hash)
        existing = self._leaf_dedup.get(key)
        if existing is not None:
            depth = self._node_depth[existing] + 1
            if depth > MAX_GRAPH_DEPTH:
                raise ValueError("RFSRF2 REF exceeds maximum graph depth")
            node_id = self._new_id()
            self.nodes[node_id] = {
                "op": "ref",
                "shape": list(shape),
                "dtype": dtype,
                "itemsize": itemsize,
                "target": existing,
            }
            self._node_depth[node_id] = depth
            self.stats["ref_node_count"] += 1
            return node_id

        node_id = self._new_id()
        encoded, descriptor = _best_leaf(raw, shape, itemsize, self.deflate_level)
        decoded = _decode_encoded_leaf(encoded, descriptor, shape, itemsize)
        if decoded != raw:
            raise ValueError("RFSRF2 leaf failed its exact encode/decode contract")
        offset = int(self._payload.tell())
        self._payload.write(encoded)
        self.nodes[node_id] = {
            "op": "leaf",
            "shape": list(shape),
            "dtype": dtype,
            "itemsize": itemsize,
            "offset": offset,
            "stored_size": len(encoded),
            "storage": descriptor["storage"],
            "transform": descriptor["transform"],
            "raw_size": len(raw),
            "raw_sha256": descriptor["raw_sha256"],
            "raw_crc32": int(descriptor["raw_crc32"]),
        }
        self._node_depth[node_id] = 1
        self._leaf_dedup[key] = node_id
        self.stats["leaf_node_count"] += 1
        return node_id

    def _preview_domain_cost(
        self,
        target: Any,
        source: Any,
        source_node: str,
        transform: str,
        target_raw: bytes,
        source_raw: bytes,
        residual_raw: bytes,
        dtype: str,
        itemsize: int,
    ) -> tuple[int, dict[str, Any], dict[str, Any] | None, bytes]:
        shape = tuple(int(x) for x in target.values.shape)
        residual_node_preview: dict[str, Any] | None = None
        residual_encoded = b""
        residual_cost = 0
        residual_id = None
        if any(residual_raw):
            residual_node_preview, residual_encoded, residual_cost = self._preview_leaf(
                residual_raw, shape, dtype, itemsize
            )
            residual_id = f"n{self._next_node + 1:09d}"
        node = {
            "op": "domain_ref",
            "shape": list(shape),
            "dtype": dtype,
            "itemsize": itemsize,
            "source_node": source_node,
            "source_locator": source.reference(),
            "transform": transform,
            "residual_node": residual_id,
            "source_sha256": _sha256(source_raw),
            "target_sha256": _sha256(target_raw),
        }
        domain_id = f"n{self._next_node + (2 if residual_node_preview is not None else 1):09d}"
        domain_cost = self._json_node_cost(domain_id, node)
        return domain_cost + residual_cost, node, residual_node_preview, residual_encoded

    def _store_domain_ref(
        self,
        target: Any,
        source: Any,
        source_node: str,
        transform: str,
        target_raw: bytes,
        source_raw: bytes,
        residual_raw: bytes,
        dtype: str,
        itemsize: int,
    ) -> str:
        residual_node = None
        source_depth = self._node_depth[source_node]
        residual_depth = 0
        if any(residual_raw):
            residual_key = (
                dtype,
                tuple(int(x) for x in target.values.shape),
                _sha256(residual_raw),
            )
            existing_residual = self._leaf_dedup.get(residual_key)
            residual_depth = (
                self._node_depth[existing_residual] + 1
                if existing_residual is not None else 1
            )
        prospective_depth = max(source_depth, residual_depth) + 1
        if prospective_depth > MAX_RFSRF2_DEPENDENCY_DEPTH:
            raise ValueError(
                "RFSRF2 DOMAIN_REF dependency chain exceeds reserved depth budget"
            )
        required_nodes = 2 if any(residual_raw) else 1
        if self._next_node + required_nodes > MAX_GRAPH_NODES:
            raise ValueError(f"RFSRF2 node count would exceed {MAX_GRAPH_NODES}")
        if any(residual_raw):
            residual_node = self._store_leaf(
                residual_raw, tuple(int(x) for x in target.values.shape), dtype, itemsize
            )
        node_id = self._new_id()
        node = {
            "op": "domain_ref",
            "shape": [int(x) for x in target.values.shape],
            "dtype": dtype,
            "itemsize": itemsize,
            "source_node": source_node,
            "source_locator": source.reference(),
            "transform": transform,
            "residual_node": residual_node,
            "source_sha256": _sha256(source_raw),
            "target_sha256": _sha256(target_raw),
        }
        depth = max(
            source_depth,
            self._node_depth[residual_node] if residual_node is not None else 0,
        ) + 1
        self.nodes[node_id] = node
        self._node_depth[node_id] = depth
        self.stats["selected_domain_ref_count"] += 1
        if residual_node is None:
            self.stats["zero_residual_domain_ref_count"] += 1
        else:
            self.stats["exact_residual_domain_ref_count"] += 1
        return node_id

    def _encode_block(
        self,
        block: Any,
        block_order: int,
        block_by_id: dict[str, Any],
        block_order_by_id: dict[str, int],
        node_by_block: dict[str, str],
        candidates_by_target: dict[str, list[dict[str, Any]]],
    ) -> str:
        array = np.asarray(block.values)
        if array.ndim:
            array = np.ascontiguousarray(array)
        shape = tuple(int(x) for x in array.shape)
        dtype = self._tensor_inputs[block.tensor_name][2]
        itemsize = int(array.dtype.itemsize)
        target_raw = memoryview(array).cast("B").tobytes()
        baseline_node, baseline_encoded, baseline_cost = self._preview_leaf(
            target_raw, shape, dtype, itemsize
        )
        best_choice: tuple[int, int, int, Any, str, bytes, bytes] | None = None

        lossless_candidates = [
            candidate
            for candidate in candidates_by_target.get(block.block_id, ())
            if candidate.get("mode") == "LOSSLESS_DOMAIN_REF"
        ]
        for candidate_index, candidate in enumerate(lossless_candidates):
            source_ref = candidate.get("source")
            if not isinstance(source_ref, dict):
                continue
            source_id = source_ref.get("block_id")
            if not isinstance(source_id, str) or source_id not in block_by_id:
                continue
            source_order = block_order_by_id[source_id]
            if source_order >= block_order:
                continue
            source_node = node_by_block.get(source_id)
            if source_node is None:
                continue
            source = block_by_id[source_id]
            source_dtype = self._tensor_inputs[source.tensor_name][2]
            if source_dtype != dtype:
                continue
            transform_name = candidate.get("transform")
            if transform_name == "identity":
                transform = "identity"
                source_shape = tuple(int(dim) for dim in source.values.shape)
            elif transform_name == "transpose" and source.values.ndim == 2:
                transform = "transpose_2d"
                source_shape = tuple(reversed(source.values.shape))
            else:
                continue
            if source_shape != shape or source.values.dtype != array.dtype:
                continue

            probe_bytes = len(target_raw)
            probes_used = int(self.stats["encoder_candidate_cost_probe_count"])
            bytes_used = int(self.stats["encoder_candidate_cost_probe_raw_bytes"])
            if (probes_used >= MAX_RFSRF2_ENCODER_CANDIDATE_PROBES
                    or bytes_used + probe_bytes > MAX_RFSRF2_ENCODER_CANDIDATE_RAW_BYTES):
                self.stats["encoder_candidate_cost_probe_skipped_count"] += (
                    len(lossless_candidates) - candidate_index
                )
                self.stats["encoder_candidate_cost_probe_budget_exhausted"] = True
                break

            source_array = np.asarray(source.values)
            if source_array.ndim:
                source_array = np.ascontiguousarray(source_array)
            if transform == "identity":
                transformed_array = source_array
            else:
                transformed_array = np.ascontiguousarray(source_array.T)
            source_raw = memoryview(source_array).cast("B").tobytes()
            transformed_raw = memoryview(transformed_array).cast("B").tobytes()
            residual_raw = bytes(a ^ b for a, b in zip(transformed_raw, target_raw))
            candidate_cost, _, _, _ = self._preview_domain_cost(
                block, source, source_node, transform, target_raw, source_raw,
                residual_raw, dtype, itemsize,
            )
            self.stats["encoder_candidate_cost_probe_count"] += 1
            self.stats["encoder_candidate_cost_probe_raw_bytes"] += len(residual_raw)
            source_depth = self._node_depth[source_node]
            tie_key = (candidate_cost, source_depth, source_order)
            if candidate_cost < baseline_cost and (
                best_choice is None or tie_key < best_choice[:3]
            ):
                best_choice = (
                    candidate_cost, source_depth, source_order, source,
                    transform, source_raw, residual_raw,
                )

        if best_choice is None:
            self.stats["standalone_block_count"] += 1
            return self._store_leaf(target_raw, shape, dtype, itemsize)

        _, _, source_order, source, transform, source_raw, residual_raw = best_choice
        source_node = node_by_block[source.block_id]
        node_id = self._store_domain_ref(
            block, source, source_node, transform, target_raw, source_raw,
            residual_raw, dtype, itemsize,
        )
        return node_id

    def _split_node(
        self,
        bounds: tuple[tuple[int, int], ...],
        axis: int,
        midpoint_global: int,
        left_node: str,
        right_node: str,
        dtype: str,
        itemsize: int,
    ) -> str:
        shape = tuple(stop - start for start, stop in bounds)
        midpoint = midpoint_global - bounds[axis][0]
        if midpoint <= 0 or midpoint >= shape[axis]:
            raise ValueError("Invalid RFSRF2 tensor-root split boundary")
        left_shape = list(shape)
        right_shape = list(shape)
        left_shape[axis] = midpoint
        right_shape[axis] -= midpoint
        node_id = self._new_id()
        depth = max(self._node_depth[left_node], self._node_depth[right_node]) + 1
        if depth > MAX_GRAPH_DEPTH:
            raise ValueError("RFSRF2 tensor root exceeds maximum graph depth")
        self.nodes[node_id] = {
            "op": "split",
            "shape": list(shape),
            "dtype": dtype,
            "itemsize": itemsize,
            "axis": axis,
            "midpoint": midpoint,
            "left_shape": left_shape,
            "right_shape": right_shape,
            "left": left_node,
            "right": right_node,
        }
        self._node_depth[node_id] = depth
        self.stats["split_node_count"] += 1
        return node_id

    def _build_tensor_root(
        self,
        shape: tuple[int, ...],
        dtype: str,
        itemsize: int,
        entries: list[tuple[tuple[tuple[int, int], ...], str]],
    ) -> str:
        full_bounds = tuple((0, int(dim)) for dim in shape)

        def build(
            bounds: tuple[tuple[int, int], ...],
            subset: list[tuple[tuple[tuple[int, int], ...], str]],
        ) -> str:
            if len(subset) == 1 and subset[0][0] == bounds:
                return subset[0][1]
            for axis, (axis_start, axis_stop) in enumerate(bounds):
                boundaries = sorted(
                    {
                        region[axis][1]
                        for region, _ in subset
                        if axis_start < region[axis][1] < axis_stop
                    },
                    key=lambda boundary: (
                        abs((2 * boundary) - axis_start - axis_stop),
                        boundary,
                    ),
                )
                for boundary in boundaries:
                    left_entries = [
                        item for item in subset if item[0][axis][1] <= boundary
                    ]
                    right_entries = [
                        item for item in subset if item[0][axis][0] >= boundary
                    ]
                    if not left_entries or not right_entries:
                        continue
                    if len(left_entries) + len(right_entries) != len(subset):
                        continue
                    left_bounds = list(bounds)
                    right_bounds = list(bounds)
                    left_bounds[axis] = (axis_start, boundary)
                    right_bounds[axis] = (boundary, axis_stop)
                    left_node = build(tuple(left_bounds), left_entries)
                    right_node = build(tuple(right_bounds), right_entries)
                    return self._split_node(
                        bounds, axis, boundary, left_node, right_node, dtype, itemsize
                    )
            raise ValueError(
                "RFSRF2 block regions do not form a complete non-overlapping tensor partition"
            )

        if not entries:
            raise ValueError("RFSRF2 cannot encode an empty tensor block set")
        total_region_elements = sum(
            _numel(tuple(stop - start for start, stop in region))
            for region, _ in entries
        )
        if total_region_elements != _numel(shape):
            raise ValueError("RFSRF2 block regions do not cover the logical tensor exactly")
        return build(full_bounds, entries)

    def add_tensor(
        self,
        name: str,
        array: np.ndarray,
        *,
        block_shape: Sequence[int] | None = None,
        dtype: str | None = None,
    ) -> None:
        self._ensure_open()
        if not isinstance(name, str) or not name:
            raise ValueError("Tensor name must be a non-empty string")
        if name in self._tensor_inputs:
            raise ValueError(f"Duplicate logical tensor: {name}")
        value = np.asarray(array)
        if value.ndim > 16:
            raise ValueError("RFSRF2 supports tensor ranks up to 16")
        if value.dtype.kind not in "fiub" or value.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"Unsupported RFSRF2 dtype: {value.dtype}")
        if any(int(dim) <= 0 for dim in value.shape):
            raise ValueError("RFSRF2 does not yet support zero-length tensor dimensions")
        if value.dtype.itemsize > 1 and (
            value.dtype.byteorder == ">"
            or (value.dtype.byteorder == "=" and sys.byteorder == "big")
        ):
            value = value.astype(value.dtype.newbyteorder("<"), copy=True)
        if value.ndim:
            value = np.ascontiguousarray(value)
        itemsize = int(value.dtype.itemsize)
        if itemsize > self.leaf_bytes:
            raise ValueError("leaf_bytes must be at least one tensor element")
        inferred_dtype = _numpy_dtype_name(value.dtype)
        dtype_name = inferred_dtype if dtype is None else str(dtype).upper()
        if dtype_name not in DTYPE_SIZES or DTYPE_SIZES[dtype_name] != itemsize:
            raise ValueError(f"RFSRF2 dtype override is incompatible with {value.dtype}: {dtype_name}")
        if dtype_name == "BF16":
            if itemsize != 2 or value.dtype.kind not in "ui":
                raise ValueError("BF16 tensors must be supplied as 16-bit integer bit patterns")
        elif dtype_name != inferred_dtype:
            raise ValueError(
                f"RFSRF2 dtype override {dtype_name} does not match inferred dtype {inferred_dtype}"
            )
        shape = _validate_shape(value.shape)
        if block_shape is None:
            block_shape_tuple = _rfsrf2_default_block_shape(
                shape, itemsize, self.leaf_bytes
            )
        else:
            block_shape_tuple = tuple(block_shape)
            if len(block_shape_tuple) != len(shape):
                raise ValueError("block_shape rank must match tensor rank")
            for dim in block_shape_tuple:
                if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                    raise ValueError("block_shape dimensions must be positive integers")
            if block_shape_tuple and math.prod(block_shape_tuple) * itemsize > self.leaf_bytes:
                raise ValueError("block_shape must not exceed leaf_bytes")
        tile_bytes = math.prod(block_shape_tuple) * itemsize if shape else itemsize
        if tile_bytes > self.discovery_config.max_block_bytes:
            raise ValueError(
                f"Tensor {name!r} tile size {tile_bytes} exceeds Discovery "
                f"max_block_bytes={self.discovery_config.max_block_bytes}"
            )
        tensor_block_count = (
            math.prod(
                (dim + block_dim - 1) // block_dim
                for dim, block_dim in zip(shape, block_shape_tuple)
            )
            if shape else 1
        )
        if self._expected_blocks + tensor_block_count > self.discovery_config.max_blocks:
            raise ValueError(
                f"Adding tensor {name!r} would exceed Discovery "
                f"max_blocks={self.discovery_config.max_blocks}"
            )
        if self._expected_input_bytes + int(value.nbytes) > self.discovery_config.max_total_input_bytes:
            raise ValueError(
                "Adding tensor would exceed Discovery max_total_input_bytes="
                f"{self.discovery_config.max_total_input_bytes}"
            )
        snapshot_sha256 = _sha256(memoryview(value).cast("B"))
        self._tensor_inputs[name] = (
            value, block_shape_tuple, dtype_name, snapshot_sha256
        )
        self._expected_blocks += tensor_block_count
        self._expected_input_bytes += int(value.nbytes)

    def finalize(self) -> dict[str, Any]:
        self._ensure_open()
        if not self._tensor_inputs:
            raise ValueError("RFSRF2 requires at least one non-empty tensor")
        from .fractal_discovery import FractalPatternDiscoverer, iter_tensor_blocks

        blocks: list[Any] = []
        for tensor_name, (array, block_shape, _, snapshot_sha256) in self._tensor_inputs.items():
            if _sha256(memoryview(array).cast("B")) != snapshot_sha256:
                raise ValueError(
                    f"Input tensor {tensor_name!r} changed after add_tensor(); "
                    "keep RFSRF2 inputs immutable until finalize completes"
                )
            tensor_blocks = list(iter_tensor_blocks(
                {tensor_name: array},
                block_shape=block_shape,
                object_id=self.object_id,
                version_id=self.version,
                group=tensor_name,
            ))
            blocks.extend(tensor_blocks)

        discovery_report = FractalPatternDiscoverer(self.discovery_config).discover(blocks)
        candidates_by_target: dict[str, list[dict[str, Any]]] = {}
        for candidate in discovery_report["candidates"]:
            target_id = candidate.get("target", {}).get("block_id")
            if isinstance(target_id, str):
                candidates_by_target.setdefault(target_id, []).append(candidate)

        block_by_id = {block.block_id: block for block in blocks}
        block_order_by_id = {block.block_id: index for index, block in enumerate(blocks)}
        node_by_block: dict[str, str] = {}
        regions_by_tensor: dict[str, list[tuple[tuple[tuple[int, int], ...], str]]] = {
            name: [] for name in self._tensor_inputs
        }

        for block_order, block in enumerate(blocks):
            node_id = self._encode_block(
                block, block_order, block_by_id, block_order_by_id,
                node_by_block, candidates_by_target,
            )
            node_by_block[block.block_id] = node_id
            regions_by_tensor[block.tensor_name].append((block.region, node_id))
            self.stats["block_count"] += 1

        for tensor_name, (array, _, dtype, snapshot_sha256) in self._tensor_inputs.items():
            raw = memoryview(array).cast("B")
            if _sha256(raw) != snapshot_sha256:
                raise ValueError(
                    f"Input tensor {tensor_name!r} changed during RFSRF2 graph construction"
                )
            shape = tuple(int(x) for x in array.shape)
            itemsize = int(array.dtype.itemsize)
            root = self._build_tensor_root(
                shape, dtype, itemsize, regions_by_tensor[tensor_name]
            )
            self.tensors.append({
                "name": tensor_name,
                "dtype": dtype,
                "shape": list(shape),
                "nbytes": int(array.nbytes),
                "roots": {self.version: root},
                "sha256": {self.version: snapshot_sha256},
            })
            self.stats["tensor_count"] += 1

        self.stats["payload_bytes"] = int(self._payload.tell())
        self.stats["discovery_candidate_count"] = int(
            discovery_report["summary"]["candidate_count"]
        )
        payload_bytes = int(self._payload.tell())
        manifest = {
            "format": "RFS-RECURSIVE-FAMILY",
            "version": RFSRF2_VERSION,
            "format_capabilities": ["DOMAIN_REF", "TRANSPOSE_2D"],
            "object_id": self.object_id,
            "model": self.model_metadata,
            "versions": {
                self.version: {"parent": None, "role": "model"}
            },
            "leaf_bytes": self.leaf_bytes,
            "deflate_level": self.deflate_level,
            "tensors": self.tensors,
            "nodes": self.nodes,
            "payload_bytes": payload_bytes,
            "build_stats": self.stats,
        }
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            self.close()
            raise ValueError(f"RFSRF2 manifest exceeds {MAX_MANIFEST_BYTES} bytes")

        if self.output_path.exists() and not self.overwrite:
            self.close()
            raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfsrf2-build-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        temp_path = Path(temp_name)
        try:
            digest = hashlib.sha256()
            with os.fdopen(fd, "wb") as output:
                header = HEADER.pack(RFSRF2_MAGIC, len(manifest_bytes))
                output.write(header)
                output.write(manifest_bytes)
                digest.update(header)
                digest.update(manifest_bytes)
                self._payload.flush()
                self._payload.seek(0)
                while True:
                    chunk = self._payload.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)
                output.write(digest.digest())
                output.flush()
                os.fsync(output.fileno())
            self._payload.close()
            if self.output_path.exists() and not self.overwrite:
                raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
            os.replace(temp_path, self.output_path)
        except Exception:
            try:
                temp_path.unlink(missing_ok=True)
            finally:
                self.close()
            raise
        finally:
            if not self._payload.closed:
                self._payload.close()
            self._payload_tmp.unlink(missing_ok=True)

        self._finalized = True
        file_bytes = self.output_path.stat().st_size
        manifest_size = len(manifest_bytes)
        node_descriptor_bytes = sum(
            self._json_node_cost(node_id, node)
            for node_id, node in sorted(self.nodes.items())
        )
        if self.nodes:
            # _json_node_cost is a marginal entry cost and includes a comma;
            # the last JSON object entry has no trailing comma.
            node_descriptor_bytes -= 1
        fixed_manifest_bytes = manifest_size - node_descriptor_bytes
        container_overhead_bytes = HEADER.size + manifest_size + FOOTER_SIZE
        reconciled_file_bytes = container_overhead_bytes + payload_bytes
        if reconciled_file_bytes != file_bytes:
            raise RuntimeError(
                "RFSRF2 file-size reconciliation failed: "
                f"{reconciled_file_bytes} != {file_bytes}"
            )
        logical_tensor_bytes = int(self._expected_input_bytes)
        storage_ratio = (
            file_bytes / logical_tensor_bytes if logical_tensor_bytes else 0.0
        )
        payload_ratio = (
            payload_bytes / logical_tensor_bytes if logical_tensor_bytes else 0.0
        )
        space_savings_bytes = logical_tensor_bytes - file_bytes
        space_savings_ratio = (
            space_savings_bytes / logical_tensor_bytes
            if logical_tensor_bytes else 0.0
        )
        raw_source_bytes = self.model_metadata.get("source_file_bytes")
        source_container_bytes = (
            int(raw_source_bytes)
            if self.model_metadata.get("source_format") == "safetensors"
            and isinstance(raw_source_bytes, int)
            and not isinstance(raw_source_bytes, bool)
            and raw_source_bytes > 0
            else None
        )
        source_container_ratio = (
            file_bytes / source_container_bytes
            if source_container_bytes else None
        )
        source_container_savings_bytes = (
            source_container_bytes - file_bytes
            if source_container_bytes is not None else None
        )
        source_container_savings_ratio = (
            source_container_savings_bytes / source_container_bytes
            if source_container_bytes is not None else None
        )
        return {
            "ok": True,
            "format": "RFSRF2",
            "output": str(self.output_path),
            "file_bytes": file_bytes,
            "logical_tensor_bytes": logical_tensor_bytes,
            "payload_ratio": payload_ratio,
            "storage_ratio": storage_ratio,
            "space_savings_bytes": space_savings_bytes,
            "space_savings_ratio": space_savings_ratio,
            "source_container_bytes": source_container_bytes,
            "source_container_ratio": source_container_ratio,
            "source_container_savings_bytes": source_container_savings_bytes,
            "source_container_savings_ratio": source_container_savings_ratio,
            "header_bytes": HEADER.size,
            "manifest_bytes": manifest_size,
            "node_descriptor_bytes": node_descriptor_bytes,
            "fixed_manifest_bytes": fixed_manifest_bytes,
            "payload_bytes": payload_bytes,
            "footer_bytes": FOOTER_SIZE,
            "container_overhead_bytes": container_overhead_bytes,
            "reconciled_file_bytes": reconciled_file_bytes,
            **self.stats,
            "archive_sha256": _file_sha256(self.output_path),
            "discovery_summary": discovery_report["summary"],
        }

    def close(self) -> None:
        try:
            if not self._payload.closed:
                self._payload.close()
        finally:
            self._payload_tmp.unlink(missing_ok=True)

    def __enter__(self) -> "RFSRecursiveFamilyV2Writer":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            self.close()


def build_rfsrf2_from_safetensors(
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    object_id: str | None = None,
    version: str = "base",
    leaf_bytes: int = 8 * 1024 * 1024,
    max_chunk_bytes: int = 4 * 1024 * 1024,
    deflate_level: int = 6,
    overwrite: bool = False,
    model_metadata: dict[str, Any] | None = None,
    discovery_config: Any | None = None,
) -> dict[str, Any]:
    """Build an RFSRF2 archive from Safetensors through one disk-backed spool.

    Source tensor blocks are copied sequentially into a single temporary mmap.
    Per-tensor NumPy arrays are zero-copy views into that mapping. This avoids
    loading the complete checkpoint into process RAM and avoids opening one
    temporary file per tensor. The uncompressed spool requires disk space
    approximately equal to the source tensor payload size.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "RFSRF2 Safetensors import requires the 'safetensors' package"
        ) from exc

    source = Path(source_path)
    output = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Safetensors source not found: {source}")
    if source.resolve() == output.resolve():
        raise ValueError("Safetensors source and RFSRF2 output paths must differ")
    if (isinstance(leaf_bytes, bool) or not isinstance(leaf_bytes, int)
            or not 0 < leaf_bytes <= MAX_RFSRF2_LEAF_BYTES):
        raise ValueError(
            f"leaf_bytes must be an integer in [1, {MAX_RFSRF2_LEAF_BYTES}]"
        )
    if (isinstance(max_chunk_bytes, bool) or not isinstance(max_chunk_bytes, int)
            or not 0 < max_chunk_bytes <= MAX_RFSRF2_LEAF_BYTES):
        raise ValueError(
            f"max_chunk_bytes must be an integer in [1, {MAX_RFSRF2_LEAF_BYTES}]"
        )
    if (isinstance(deflate_level, bool) or not isinstance(deflate_level, int)
            or not 0 <= deflate_level <= 9):
        raise ValueError("deflate_level must be an integer in [0, 9]")
    _validate_version_label(version)
    if object_id is not None and (
        not isinstance(object_id, str) or not object_id or len(object_id) > 256
    ):
        raise ValueError("object_id must be a non-empty string of at most 256 characters")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing archive: {output}")
    if model_metadata is not None and not isinstance(model_metadata, dict):
        raise TypeError("model_metadata must be a dictionary")
    from .fractal_discovery import DiscoveryConfig
    if discovery_config is not None and not isinstance(discovery_config, DiscoveryConfig):
        raise TypeError("discovery_config must be a DiscoveryConfig instance")
    try:
        metadata = json.loads(json.dumps(
            {} if model_metadata is None else model_metadata,
            ensure_ascii=False,
            allow_nan=False,
        ))
    except (TypeError, ValueError) as exc:
        raise TypeError("model_metadata must contain JSON-compatible values") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    writer: RFSRecursiveFamilyV2Writer | None = None
    mapped: np.memmap | None = None
    temp_path: Path | None = None
    build_report: dict[str, Any] | None = None
    try:
        with safe_open(str(source), framework="pt", device="cpu") as safe_file:
            source_metadata = safe_file.metadata() or {}
            metadata.update({
                "source_format": "safetensors",
                "source_file_name": source.name,
                "source_file_bytes": source.stat().st_size,
                "safetensors_metadata": source_metadata,
            })
            try:
                metadata = json.loads(json.dumps(
                    metadata, ensure_ascii=False, allow_nan=False
                ))
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "model_metadata and Safetensors metadata must be JSON-compatible"
                ) from exc
            if not isinstance(metadata, dict):
                raise TypeError("Combined RFSRF2 metadata must be a JSON object")
            descriptors: list[tuple[str, Any, str, tuple[int, ...], int]] = []
            total_tensor_bytes = 0
            for name in sorted(safe_file.keys()):
                tensor_slice = safe_file.get_slice(name)
                dtype_name = str(tensor_slice.get_dtype()).upper()
                if dtype_name not in _NP_DTYPE_BY_NAME or dtype_name not in DTYPE_SIZES:
                    raise ValueError(
                        f"Safetensors dtype {dtype_name!r} is not supported by RFSRF2"
                    )
                shape = tuple(int(dim) for dim in tensor_slice.get_shape())
                if len(shape) > 16 or any(dim <= 0 for dim in shape):
                    raise ValueError(
                        f"Unsupported Safetensors tensor shape for {name}: {shape}"
                    )
                nbytes = math.prod(shape) * DTYPE_SIZES[dtype_name]
                if nbytes <= 0:
                    raise ValueError(f"Empty Safetensors tensor is not supported: {name}")
                descriptors.append((name, tensor_slice, dtype_name, shape, nbytes))
                total_tensor_bytes += nbytes
            if not descriptors:
                raise ValueError("Safetensors source contains no tensors")

            estimated_blocks = 0
            max_actual_block_bytes = 0
            for _name, _tensor_slice, dtype_name, shape, _nbytes in descriptors:
                itemsize = DTYPE_SIZES[dtype_name]
                if max_chunk_bytes < itemsize:
                    raise ValueError(
                        f"max_chunk_bytes={max_chunk_bytes} is below one "
                        f"{dtype_name} element ({itemsize} bytes)"
                    )
                block_shape = _rfsrf2_default_block_shape(
                    shape, itemsize, leaf_bytes
                )
                if shape:
                    estimated_blocks += math.prod(
                        (dim + block_dim - 1) // block_dim
                        for dim, block_dim in zip(shape, block_shape)
                    )
                    max_actual_block_bytes = max(
                        max_actual_block_bytes, math.prod(block_shape) * itemsize
                    )
                else:
                    estimated_blocks += 1
                    max_actual_block_bytes = max(max_actual_block_bytes, itemsize)
            if estimated_blocks > MAX_DISCOVERY_BLOCKS:
                raise ValueError(
                    f"Checkpoint requires {estimated_blocks} blocks; "
                    f"RFSRF2 Discovery hard limit is {MAX_DISCOVERY_BLOCKS}. "
                    "Increase leaf_bytes or use a coarser tensor block policy."
                )
            if total_tensor_bytes > MAX_DISCOVERY_INPUT_BYTES:
                raise ValueError(
                    f"Checkpoint tensor payload {total_tensor_bytes} bytes exceeds "
                    f"RFSRF2 Discovery hard limit {MAX_DISCOVERY_INPUT_BYTES}."
                )

            if discovery_config is None:
                discovery_config = DiscoveryConfig(
                    max_blocks=max(32768, estimated_blocks),
                    max_block_bytes=min(MAX_RFSRF2_LEAF_BYTES, leaf_bytes),
                    max_total_input_bytes=max(
                        16 * 1024 * 1024 * 1024, total_tensor_bytes
                    ),
                    max_approximate_block_bytes=min(8 * 1024 * 1024, leaf_bytes),
                    allow_approximate=False,
                    max_relative_l2=None,
                )
            else:
                if discovery_config.max_blocks < estimated_blocks:
                    raise ValueError(
                        f"Discovery max_blocks={discovery_config.max_blocks} is below "
                        f"the required block count {estimated_blocks}"
                    )
                if discovery_config.max_total_input_bytes < total_tensor_bytes:
                    raise ValueError(
                        "Discovery max_total_input_bytes is below the checkpoint tensor payload"
                    )
                if discovery_config.max_block_bytes < max_actual_block_bytes:
                    raise ValueError(
                        f"Discovery max_block_bytes={discovery_config.max_block_bytes} is below "
                        f"the required tile size {max_actual_block_bytes}"
                    )

            fd, temp_name = tempfile.mkstemp(
                prefix=f".{output.name}.rfsrf2-input-",
                suffix=".mmap",
                dir=str(output.parent),
            )
            os.close(fd)
            temp_path = Path(temp_name)
            mapped = np.memmap(
                temp_path,
                dtype=np.uint8,
                mode="w+",
                shape=(total_tensor_bytes,),
            )

            with RFSRecursiveFamilyV2Writer(
                output,
                version=version,
                object_id=source.name if object_id is None else object_id,
                model_metadata=metadata,
                leaf_bytes=leaf_bytes,
                deflate_level=deflate_level,
                overwrite=overwrite,
                discovery_config=discovery_config,
            ) as active_writer:
                writer = active_writer
                file_offset = 0
                for name, tensor_slice, dtype_name, shape, nbytes in descriptors:
                    destination = mapped[file_offset : file_offset + nbytes]
                    written = 0
                    try:
                        for chunk in _iter_tensor_blocks(
                            safe_file,
                            name,
                            tensor_slice,
                            list(shape),
                            dtype_name,
                            max_chunk_bytes,
                        ):
                            chunk_view = np.frombuffer(chunk, dtype=np.uint8)
                            end = written + len(chunk_view)
                            if end > nbytes:
                                raise ValueError(
                                    f"Safetensors stream exceeded declared size for {name}"
                                )
                            destination[written:end] = chunk_view
                            written = end
                        if written != nbytes:
                            raise ValueError(
                                f"Safetensors stream size mismatch for {name}: "
                                f"{written} != {nbytes}"
                            )
                    finally:
                        del destination

                    tensor_array = np.ndarray(
                        shape=shape,
                        dtype=_NP_DTYPE_BY_NAME[dtype_name],
                        buffer=mapped,
                        offset=file_offset,
                        order="C",
                    )
                    try:
                        active_writer.add_tensor(name, tensor_array, dtype=dtype_name)
                    finally:
                        del tensor_array
                    file_offset += nbytes

                mapped.flush()
                build_report = active_writer.finalize()
                active_writer._tensor_inputs.clear()

        if build_report is None:
            raise RuntimeError("RFSRF2 Safetensors build did not produce a report")
        return build_report
    finally:
        if writer is not None:
            writer._tensor_inputs.clear()
        if mapped is not None:
            try:
                mapped.flush()
            except Exception:
                pass
            try:
                mmap_handle = getattr(mapped, "_mmap", None)
                if mmap_handle is not None and not mmap_handle.closed:
                    mmap_handle.close()
            except Exception:
                pass
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass



class _WorkingSetBudget:
    """Reader-wide admission budget for concurrent graph decode operations.

    The configured decoded-leaf cache is a persistent baseline reservation.
    Per-region explicit working buffers are reserved before decode and released
    after the operation. This is not a process RSS or native allocator limit.
    """

    def __init__(self, limit_bytes: int | None, baseline_bytes: int) -> None:
        if limit_bytes is not None and (
            isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int)
            or limit_bytes <= 0
        ):
            raise ValueError(
                "max_concurrent_working_bytes must be a positive integer or None"
            )
        if limit_bytes is not None and limit_bytes < baseline_bytes:
            raise ValueError(
                "max_concurrent_working_bytes must be >= cache_bytes"
            )
        self.limit_bytes = limit_bytes
        self.baseline_bytes = baseline_bytes
        self._reserved = baseline_bytes
        self._peak = baseline_bytes
        self._condition = threading.Condition()

    @contextmanager
    def reserve(self, amount: int):
        amount = max(0, int(amount))
        if self.limit_bytes is not None and (
            amount > self.limit_bytes - self.baseline_bytes
        ):
            raise MemoryError(
                f"One region requires {amount + self.baseline_bytes} reserved "
                f"bytes; reader budget is {self.limit_bytes}"
            )
        with self._condition:
            while (
                self.limit_bytes is not None
                and self._reserved + amount > self.limit_bytes
            ):
                self._condition.wait()
            self._reserved += amount
            self._peak = max(self._peak, self._reserved)
        try:
            yield
        finally:
            with self._condition:
                self._reserved -= amount
                self._condition.notify_all()

    def info(self) -> dict[str, int | None]:
        with self._condition:
            return {
                "limit_bytes": self.limit_bytes,
                "baseline_cache_reservation_bytes": self.baseline_bytes,
                "current_reserved_bytes": self._reserved,
                "peak_reserved_bytes": self._peak,
                "available_bytes": (
                    None if self.limit_bytes is None
                    else max(0, self.limit_bytes - self._reserved)
                ),
            }


class RFSRF2Reader:
    """Random-access reader for RFS Recursive Family Graph archives."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        verify_footer: bool = True,
        cache_bytes: int = 64 * 1024 * 1024,
        max_concurrent_working_bytes: int | None = None,
        parallel_workers: int | None = None,
        max_pending_tensors: int | None = None,
    ) -> None:
        self.path = Path(path)
        self._file_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._stats_lock = threading.RLock()
        self._inflight: dict[str, Future[bytes]] = {}
        self._closed = False
        self._executor: ThreadPoolExecutor | None = None
        self.parallel_workers = resolve_parallel_workers(parallel_workers)
        if max_pending_tensors is None:
            self.max_pending_tensors = self.parallel_workers
        elif (isinstance(max_pending_tensors, bool)
              or not isinstance(max_pending_tensors, int)
              or max_pending_tensors < 1):
            raise ValueError("max_pending_tensors must be a positive integer or None")
        else:
            self.max_pending_tensors = max_pending_tensors
        self._submission_gate = threading.BoundedSemaphore(self.max_pending_tensors)
        self._file = open(self.path, "rb")
        self.cache_limit = max(0, int(cache_bytes))
        self._working_set = _WorkingSetBudget(
            max_concurrent_working_bytes, self.cache_limit
        )
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._cache_size = 0
        self.stats = {
            "leaf_decode_count": 0,
            "leaf_cache_hits": 0,
            "node_visit_count": 0,
            "decoded_raw_bytes": 0,
        }
        header = self._file.read(HEADER.size)
        if len(header) != HEADER.size:
            self.close(); raise ValueError("Truncated Recursive Family header")
        magic, manifest_size = HEADER.unpack(header)
        if magic not in (MAGIC, RFSRF2_MAGIC):
            self.close(); raise ValueError("Not an RFS Recursive Family Graph archive")
        self.format_version = 1 if magic == MAGIC else 2
        if manifest_size > MAX_MANIFEST_BYTES:
            self.close(); raise ValueError("Recursive Family manifest exceeds size limit")
        self._footer_verified = False
        if verify_footer:
            try:
                self.verify_footer()
                self._footer_verified = True
            except Exception:
                self.close(); raise
        self._file.seek(HEADER.size)
        manifest_bytes = self._file.read(manifest_size)
        if len(manifest_bytes) != manifest_size:
            self.close(); raise ValueError("Truncated Recursive Family manifest")
        try:
            json_options: dict[str, Any] = {}
            if self.format_version == 2:
                json_options["object_pairs_hook"] = _unique_json_object
                json_options["parse_constant"] = _reject_json_constant
            self.manifest = json.loads(
                manifest_bytes.decode("utf-8"), **json_options
            )
        except Exception as exc:
            self.close(); raise ValueError("Invalid Recursive Family JSON manifest") from exc
        if not isinstance(self.manifest, dict) or self.manifest.get("format") != "RFS-RECURSIVE-FAMILY":
            self.close(); raise ValueError("Invalid Recursive Family manifest format")
        expected_version = FORMAT_VERSION if self.format_version == 1 else RFSRF2_VERSION
        if self.manifest.get("version") != expected_version:
            self.close(); raise ValueError("Unsupported Recursive Family format/version")
        if self.format_version == 2:
            capabilities = self.manifest.get("format_capabilities")
            if (not isinstance(capabilities, list)
                    or any(not isinstance(item, str) for item in capabilities)
                    or len(capabilities) != len(set(capabilities))
                    or "DOMAIN_REF" not in capabilities
                    or any(item not in ("DOMAIN_REF", "TRANSPOSE_2D") for item in capabilities)):
                self.close(); raise ValueError("RFSRF2 required capabilities are missing, unknown or invalid")
            object_id = self.manifest.get("object_id")
            if not isinstance(object_id, str) or not object_id or len(object_id) > 256:
                self.close(); raise ValueError("RFSRF2 object_id is missing or invalid")
            leaf_bytes = self.manifest.get("leaf_bytes")
            if (isinstance(leaf_bytes, bool) or not isinstance(leaf_bytes, int)
                    or not 0 < leaf_bytes <= MAX_RFSRF2_LEAF_BYTES):
                self.close(); raise ValueError("RFSRF2 leaf_bytes is missing or outside allowed limits")
        self.data_offset = HEADER.size + manifest_size
        raw_nodes = self.manifest.get("nodes")
        raw_versions = self.manifest.get("versions")
        raw_tensors = self.manifest.get("tensors")
        if not isinstance(raw_nodes, dict) or not isinstance(raw_versions, dict):
            self.close(); raise ValueError("Recursive Family nodes/versions must be objects")
        if not isinstance(raw_tensors, list):
            self.close(); raise ValueError("Recursive Family tensors must be a list")
        if self.format_version == 2 and len(raw_nodes) > MAX_GRAPH_NODES:
            self.close(); raise ValueError(f"RFSRF2 node count exceeds {MAX_GRAPH_NODES}")
        self.nodes: dict[str, dict[str, Any]] = raw_nodes
        self.versions: dict[str, dict[str, Any]] = raw_versions
        self.tensors: dict[str, dict[str, Any]] = {}
        for item in raw_tensors:
            if not isinstance(item, dict):
                self.close(); raise ValueError("Recursive Family tensor descriptor must be an object")
            name = item.get("name")
            if not isinstance(name, str) or not name or name in self.tensors:
                self.close(); raise ValueError("Logical tensor names must be non-empty and unique")
            self.tensors[name] = item
        try:
            self._validate_manifest()
        except Exception:
            self.close()
            raise
        if self.parallel_workers > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.parallel_workers, thread_name_prefix="rfsrf2-reader"
            )

    def verify_footer(self) -> None:
        size = self.path.stat().st_size
        if size < HEADER.size + FOOTER_SIZE:
            raise ValueError("Archive is too small")
        digest = hashlib.sha256()
        position = 0
        remaining = size - FOOTER_SIZE
        while remaining:
            requested = min(4 * 1024 * 1024, remaining)
            # Other region reads may use the shared file between blocks, so every
            # block is addressed explicitly under the short file-cursor lock.
            with self._file_lock:
                self._ensure_open()
                self._file.seek(position)
                block = self._file.read(requested)
            if not block:
                raise ValueError("Truncated archive while checking footer SHA-256")
            digest.update(block)
            position += len(block)
            remaining -= len(block)
        with self._file_lock:
            self._ensure_open()
            self._file.seek(size - FOOTER_SIZE)
            stored = self._file.read(FOOTER_SIZE)
        if stored != digest.digest():
            raise ValueError("Recursive Family footer SHA-256 mismatch")

    def _validate_manifest(self) -> None:
        raw_payload_bytes = self.manifest.get("payload_bytes", -1)
        if self.format_version == 2 and (
            isinstance(raw_payload_bytes, bool) or not isinstance(raw_payload_bytes, int)
        ):
            raise ValueError("RFSRF2 payload_bytes must be an integer")
        payload_bytes = int(raw_payload_bytes)
        if payload_bytes < 0 or self.data_offset + payload_bytes + FOOTER_SIZE != self.path.stat().st_size:
            raise ValueError("Recursive Family size/manifest mismatch")
        if self.format_version == 2:
            if not self.versions or not self.nodes or not self.tensors:
                raise ValueError("RFSRF2 requires versions, graph nodes and tensor roots")
        elif not self.versions or not self.nodes:
            if self.tensors:
                raise ValueError("Recursive Family manifest is missing versions or graph nodes")
        for version, info in self.versions.items():
            if self.format_version == 2:
                _validate_version_label(version)
            if not isinstance(info, dict):
                raise ValueError(f"Invalid version descriptor: {version}")
            parent = info.get("parent")
            if parent is not None and parent not in self.versions:
                raise ValueError(f"Unknown parent version {parent!r} for {version}")
        self._validate_version_graph()
        domain_ref_descriptors: list[tuple[str, dict[str, Any], tuple[int, ...], str]] = []
        leaf_payload_ranges: list[tuple[int, int, str]] = []

        for node_id, node in self.nodes.items():
            if not isinstance(node_id, str) or not node_id or not isinstance(node, dict):
                raise ValueError("Invalid graph node entry")
            op = node.get("op")
            if self.format_version == 2:
                shape = _validate_rfsrf2_shape(node.get("shape"), f"node {node_id} shape")
            else:
                shape = _validate_shape(node.get("shape", []))
            dtype = node.get("dtype")
            if dtype not in DTYPE_SIZES:
                raise ValueError(f"Unknown dtype in node {node_id}: {dtype!r}")
            raw_itemsize = node.get("itemsize", DTYPE_SIZES[dtype])
            if self.format_version == 2 and (
                isinstance(raw_itemsize, bool) or not isinstance(raw_itemsize, int)
            ):
                raise ValueError(f"RFSRF2 itemsize must be an integer in node {node_id}")
            itemsize = int(raw_itemsize)
            if itemsize != DTYPE_SIZES[dtype]:
                raise ValueError(f"Itemsize mismatch in node {node_id}")
            if op == "leaf":
                raw_size_value = node.get("raw_size", -1)
                offset_value = node.get("offset", -1)
                stored_value = node.get("stored_size", -1)
                crc_value = node.get("raw_crc32", -1)
                if self.format_version == 2:
                    for field_name, field_value in (
                        ("raw_size", raw_size_value),
                        ("offset", offset_value),
                        ("stored_size", stored_value),
                        ("raw_crc32", crc_value),
                    ):
                        if isinstance(field_value, bool) or not isinstance(field_value, int):
                            raise ValueError(
                                f"RFSRF2 {field_name} must be an integer in node {node_id}"
                            )
                raw_size = int(raw_size_value)
                offset = int(offset_value)
                stored = int(stored_value)
                if self.format_version == 2 and raw_size > int(self.manifest.get("leaf_bytes", -1)):
                    raise ValueError(f"RFSRF2 leaf exceeds declared leaf_bytes in node {node_id}")
                if raw_size != _numel(shape) * itemsize:
                    raise ValueError(f"Leaf raw_size mismatch in node {node_id}")
                if (offset < 0 or stored < 0
                        or (self.format_version == 2 and stored == 0)
                        or offset + stored > payload_bytes):
                    raise ValueError(f"Leaf payload bounds invalid in node {node_id}")
                storage = node.get("storage")
                transform = node.get("transform")
                if storage not in ("raw", "deflate"):
                    raise ValueError(f"Invalid leaf storage in node {node_id}")
                if storage == "raw" and transform != "identity":
                    raise ValueError(f"Raw leaf must use identity transform in node {node_id}")
                if self.format_version == 2 and transform not in _candidate_transforms(shape, itemsize):
                    raise ValueError(f"Unsupported RFSRF2 leaf transform in node {node_id}")
                raw_digest = node.get("raw_sha256")
                if (not isinstance(raw_digest, str) or len(raw_digest) != 64
                        or (self.format_version == 2 and any(
                            ch not in "0123456789abcdef" for ch in raw_digest
                        ))):
                    raise ValueError(f"Invalid leaf SHA-256 in node {node_id}")
                if self.format_version == 2 and not 0 <= int(crc_value) <= 0xFFFFFFFF:
                    raise ValueError(f"Invalid leaf CRC32 in node {node_id}")
                if storage == "raw" and stored != raw_size:
                    raise ValueError(f"Raw leaf stored_size mismatch in node {node_id}")
                if (self.format_version == 2 and storage == "deflate"
                        and stored >= raw_size):
                    raise ValueError(
                        f"RFSRF2 deflate leaf must be smaller than raw_size in node {node_id}"
                    )
                if self.format_version == 2:
                    leaf_payload_ranges.append((offset, offset + stored, node_id))
            elif op == "split":
                raw_axis = node.get("axis", -1)
                raw_midpoint = node.get("midpoint", -1)
                if self.format_version == 2 and any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (raw_axis, raw_midpoint)
                ):
                    raise ValueError(f"RFSRF2 split axis/midpoint must be integers in node {node_id}")
                axis = int(raw_axis)
                midpoint = int(raw_midpoint)
                if axis < 0 or axis >= len(shape) or midpoint <= 0 or midpoint >= shape[axis]:
                    raise ValueError(f"Invalid split in node {node_id}")
                left_shape = list(shape); right_shape = list(shape)
                left_shape[axis] = midpoint; right_shape[axis] -= midpoint
                if self.format_version == 2:
                    for shape_field in ("left_shape", "right_shape"):
                        shape_value = node.get(shape_field)
                        if (not isinstance(shape_value, list)
                                or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                                       for v in shape_value)):
                            raise ValueError(
                                f"RFSRF2 {shape_field} must contain positive integers in node {node_id}"
                            )
                if node.get("left_shape") != left_shape or node.get("right_shape") != right_shape:
                    raise ValueError(f"Split child shape metadata mismatch in node {node_id}")
                for key in ("left", "right"):
                    if node.get(key) not in self.nodes:
                        raise ValueError(f"Missing split child in node {node_id}")
                    child = self.nodes[node[key]]
                    if tuple(child.get("shape", [])) != tuple(left_shape if key == "left" else right_shape):
                        raise ValueError(f"Split child shape mismatch in node {node_id}")
                    if child.get("dtype") != dtype:
                        raise ValueError(f"Split child dtype mismatch in node {node_id}")
            elif op == "xor":
                for key in ("base", "delta"):
                    if node.get(key) not in self.nodes:
                        raise ValueError(f"Missing XOR dependency in node {node_id}")
                    child = self.nodes[node[key]]
                    if tuple(child.get("shape", [])) != shape or child.get("dtype") != dtype:
                        raise ValueError(f"XOR dependency shape/dtype mismatch in node {node_id}")
            elif op == "ref":
                target_id = node.get("target")
                if not isinstance(target_id, str) or target_id not in self.nodes:
                    raise ValueError(f"Missing REF target in node {node_id}")
                child = self.nodes[target_id]
                if tuple(child.get("shape", [])) != shape or child.get("dtype") != dtype:
                    raise ValueError(f"REF target shape/dtype mismatch in node {node_id}")
                if self.format_version == 2 and child.get("op") != "leaf":
                    raise ValueError(f"RFSRF2 REF must point directly to a LEAF in node {node_id}")
            elif op == "domain_ref" and self.format_version == 2:
                source_node_id = node.get("source_node")
                if not isinstance(source_node_id, str) or source_node_id not in self.nodes:
                    raise ValueError(f"Missing DOMAIN_REF source in node {node_id}")
                source_node = self.nodes[source_node_id]
                source_shape = _validate_rfsrf2_shape(
                    source_node.get("shape"), f"DOMAIN_REF source {source_node_id} shape"
                )
                if source_node.get("dtype") != dtype:
                    raise ValueError(f"DOMAIN_REF source dtype mismatch in node {node_id}")
                transform = node.get("transform")
                if transform == "identity":
                    if source_shape != shape:
                        raise ValueError(f"DOMAIN_REF identity shape mismatch in node {node_id}")
                elif transform == "transpose_2d":
                    if len(shape) != 2 or source_shape != (shape[1], shape[0]):
                        raise ValueError(f"DOMAIN_REF transpose shape mismatch in node {node_id}")
                    if "TRANSPOSE_2D" not in self.manifest.get("format_capabilities", []):
                        raise ValueError(f"DOMAIN_REF transpose capability is not declared in node {node_id}")
                else:
                    raise ValueError(f"Unsupported DOMAIN_REF transform in node {node_id}")
                locator = node.get("source_locator")
                if not isinstance(locator, dict):
                    raise ValueError(f"DOMAIN_REF source locator is invalid in node {node_id}")
                for key in ("object_id", "version_id", "tensor_name", "block_id"):
                    if not isinstance(locator.get(key), str) or not locator[key]:
                        raise ValueError(f"DOMAIN_REF source locator missing {key} in node {node_id}")
                if locator["object_id"] != self.manifest.get("object_id"):
                    raise ValueError(f"DOMAIN_REF source object_id mismatch in node {node_id}")
                if locator["version_id"] not in self.versions:
                    raise ValueError(f"DOMAIN_REF source version is unknown in node {node_id}")
                locator_region = locator.get("region")
                if not isinstance(locator_region, list) or len(locator_region) != len(source_shape):
                    raise ValueError(f"DOMAIN_REF source region rank mismatch in node {node_id}")
                for axis, pair in enumerate(locator_region):
                    if (not isinstance(pair, list) or len(pair) != 2
                            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
                            or pair[0] < 0 or pair[1] < pair[0]
                            or pair[1] - pair[0] != source_shape[axis]):
                        raise ValueError(f"DOMAIN_REF source region is invalid in node {node_id}")
                # FractalBlock identity is a hash of the complete logical
                # locator (object, version, tensor and region), not a path-like
                # rendering of those fields. Keep Reader validation identical
                # to fractal_discovery._logical_block_id().
                identity = json.dumps(
                    [
                        locator["object_id"],
                        locator["version_id"],
                        locator["tensor_name"],
                        locator_region,
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                expected_block_id = "rfs-block-" + hashlib.sha256(identity).hexdigest()
                if locator["block_id"] != expected_block_id:
                    raise ValueError(f"DOMAIN_REF source block_id is non-canonical in node {node_id}")
                group = locator.get("group")
                if group is not None and (not isinstance(group, str) or not group):
                    raise ValueError(f"DOMAIN_REF source group is invalid in node {node_id}")
                for digest_key in ("source_sha256", "target_sha256"):
                    digest_value = node.get(digest_key)
                    if (not isinstance(digest_value, str) or len(digest_value) != 64
                            or any(ch not in "0123456789abcdef" for ch in digest_value)):
                        raise ValueError(f"DOMAIN_REF {digest_key} is invalid in node {node_id}")
                residual_node_id = node.get("residual_node")
                if residual_node_id is not None:
                    if not isinstance(residual_node_id, str) or residual_node_id not in self.nodes:
                        raise ValueError(f"Missing DOMAIN_REF residual in node {node_id}")
                    residual_node = self.nodes[residual_node_id]
                    if residual_node.get("op") not in ("leaf", "ref"):
                        raise ValueError(f"DOMAIN_REF residual must be LEAF/REF in node {node_id}")
                    if (tuple(residual_node.get("shape", [])) != shape
                            or residual_node.get("dtype") != dtype):
                        raise ValueError(f"DOMAIN_REF residual schema mismatch in node {node_id}")
                domain_ref_descriptors.append((node_id, node, shape, dtype))
            else:
                raise ValueError(f"Unknown graph operation {op!r} in node {node_id}")

        if self.format_version == 2:
            cursor = 0
            for start, stop, node_id in sorted(leaf_payload_ranges):
                if start != cursor:
                    raise ValueError(
                        f"RFSRF2 leaf payload ranges overlap or leave a gap before node {node_id}"
                    )
                cursor = stop
            if cursor != payload_bytes:
                raise ValueError("RFSRF2 leaf ranges do not cover the declared payload exactly")

        for name, tensor in self.tensors.items():
            dtype = tensor.get("dtype")
            if dtype not in DTYPE_SIZES:
                raise ValueError(f"Unknown dtype for tensor {name}")
            if self.format_version == 2:
                shape = _validate_rfsrf2_shape(tensor.get("shape"), f"tensor {name} shape")
            else:
                shape = _validate_shape(tensor.get("shape", []))
            nbytes = _numel(shape) * DTYPE_SIZES[dtype]
            raw_nbytes = tensor.get("nbytes", -1)
            if self.format_version == 2 and (
                isinstance(raw_nbytes, bool) or not isinstance(raw_nbytes, int)
            ):
                raise ValueError(f"RFSRF2 tensor nbytes must be an integer for {name}")
            if int(raw_nbytes) != nbytes:
                raise ValueError(f"Tensor byte-size mismatch in manifest for {name}")
            roots = tensor.get("roots", {})
            hashes = tensor.get("sha256", {})
            if not isinstance(roots, dict) or not isinstance(hashes, dict):
                raise ValueError(f"Tensor roots/SHA descriptors must be objects for {name}")
            if self.format_version == 2:
                expected_versions = set(self.versions)
                if set(roots) != expected_versions or set(hashes) != expected_versions:
                    raise ValueError(
                        f"RFSRF2 tensor roots and hashes must exactly cover versions for {name}"
                    )
            for version in self.versions:
                root = roots.get(version)
                if root not in self.nodes:
                    raise ValueError(f"Tensor {name} has no valid root for version {version}")
                node = self.nodes[root]
                if tuple(node.get("shape", [])) != shape or node.get("dtype") != dtype:
                    raise ValueError(f"Tensor root schema mismatch for {name}/{version}")
                tensor_digest = hashes.get(version, "")
                if (not isinstance(tensor_digest, str) or len(tensor_digest) != 64
                        or (self.format_version == 2 and any(
                            ch not in "0123456789abcdef" for ch in tensor_digest
                        ))):
                    raise ValueError(f"Tensor {name}/{version} has invalid SHA-256")

        self._validate_node_dag()
        if self.format_version == 2:
            # Resolve each logical source locator to the exact node occupying
            # that tensor/version region in the archive's root partition.
            node_region_map: dict[
                tuple[str, str, tuple[tuple[int, int], ...]], str
            ] = {}

            def map_tensor_regions(
                version: str,
                tensor_name: str,
                node_id: str,
                bounds: tuple[tuple[int, int], ...],
            ) -> None:
                node = self.nodes[node_id]
                if node["op"] == "split":
                    axis = int(node["axis"])
                    midpoint_global = bounds[axis][0] + int(node["midpoint"])
                    left_bounds = list(bounds)
                    right_bounds = list(bounds)
                    left_bounds[axis] = (bounds[axis][0], midpoint_global)
                    right_bounds[axis] = (midpoint_global, bounds[axis][1])
                    map_tensor_regions(version, tensor_name, node["left"], tuple(left_bounds))
                    map_tensor_regions(version, tensor_name, node["right"], tuple(right_bounds))
                    return
                key = (version, tensor_name, bounds)
                if key in node_region_map and node_region_map[key] != node_id:
                    raise ValueError("RFSRF2 tensor root maps one region to multiple nodes")
                node_region_map[key] = node_id

            for tensor_name, tensor in self.tensors.items():
                tensor_shape = _validate_shape(tensor.get("shape", []))
                full_bounds = tuple((0, int(dim)) for dim in tensor_shape)
                for version, root in tensor.get("roots", {}).items():
                    map_tensor_regions(version, tensor_name, root, full_bounds)

            for node_id, node, target_shape, target_dtype in domain_ref_descriptors:
                locator = node["source_locator"]
                source_tensor = self.tensors.get(locator["tensor_name"])
                if source_tensor is None:
                    raise ValueError(f"DOMAIN_REF source tensor is unknown in node {node_id}")
                if source_tensor.get("dtype") != target_dtype:
                    raise ValueError(f"DOMAIN_REF source tensor dtype mismatch in node {node_id}")
                source_tensor_shape = _validate_shape(source_tensor.get("shape", []))
                source_region = tuple(tuple(pair) for pair in locator["region"])
                if len(source_region) != len(source_tensor_shape):
                    raise ValueError(f"DOMAIN_REF source tensor rank mismatch in node {node_id}")
                for (start, stop), dimension in zip(source_region, source_tensor_shape):
                    if start < 0 or stop > dimension or stop <= start:
                        raise ValueError(f"DOMAIN_REF source tensor bounds invalid in node {node_id}")
                source_key = (locator["version_id"], locator["tensor_name"], source_region)
                if node_region_map.get(source_key) != node["source_node"]:
                    raise ValueError(
                        f"DOMAIN_REF source locator does not identify source node in {node_id}"
                    )

            node_order = {node_id: index for index, node_id in enumerate(self.nodes)}
            reachable: set[str] = set()

            def mark_reachable(node_id: str) -> None:
                if node_id in reachable:
                    return
                reachable.add(node_id)
                node = self.nodes[node_id]
                op = node["op"]
                if op == "split":
                    mark_reachable(node["left"])
                    mark_reachable(node["right"])
                elif op == "xor":
                    mark_reachable(node["base"])
                    mark_reachable(node["delta"])
                elif op == "ref":
                    mark_reachable(node["target"])
                elif op == "domain_ref":
                    mark_reachable(node["source_node"])
                    if node.get("residual_node") is not None:
                        mark_reachable(node["residual_node"])

            for tensor in self.tensors.values():
                for root in tensor["roots"].values():
                    mark_reachable(root)
            if reachable != set(self.nodes):
                raise ValueError("RFSRF2 graph contains unreachable/orphan nodes")
            for node_id, node in self.nodes.items():
                if node["op"] == "domain_ref":
                    source_id = node["source_node"]
                    if node_order[source_id] >= node_order[node_id]:
                        raise ValueError(
                            f"RFSRF2 DOMAIN_REF source must precede target node {node_id}"
                        )
                    residual_id = node.get("residual_node")
                    if residual_id is not None and node_order[residual_id] >= node_order[node_id]:
                        raise ValueError(
                            f"RFSRF2 DOMAIN_REF residual must precede target node {node_id}"
                        )

    def _validate_version_graph(self) -> None:
        for version in self.versions:
            seen: set[str] = set()
            current: str | None = version
            while current is not None:
                if current in seen:
                    raise ValueError("Cycle detected in version dependency graph")
                seen.add(current)
                parent = self.versions[current].get("parent")
                current = parent

    def _validate_node_dag(self) -> None:
        state: dict[str, int] = {}
        longest_subpath: dict[str, int] = {}
        longest_domain_chain: dict[str, int] = {}

        def visit(node_id: str) -> tuple[int, int]:
            mark = state.get(node_id, 0)
            if mark == 1:
                raise ValueError(f"Cycle detected in graph at node {node_id}")
            if mark == 2:
                return longest_subpath[node_id], longest_domain_chain[node_id]
            state[node_id] = 1
            node = self.nodes[node_id]
            op = node["op"]
            children: list[str] = []
            if op == "split":
                children = [node["left"], node["right"]]
            elif op == "xor":
                children = [node["base"], node["delta"]]
            elif op == "ref":
                children = [node["target"]]
            elif op == "domain_ref":
                children = [node["source_node"]]
                if node.get("residual_node") is not None:
                    children.append(node["residual_node"])

            child_results = [visit(child) for child in children]
            child_depth = max((result[0] for result in child_results), default=0)
            child_domain_depth = max((result[1] for result in child_results), default=0)
            depth = child_depth + 1
            if depth > MAX_GRAPH_DEPTH:
                raise ValueError("Graph exceeds maximum dependency depth")

            # SPLIT nodes define logical tensor geometry and are budgeted by
            # MAX_GRAPH_DEPTH. The secondary metric counts only data-dependency
            # nodes (LEAF/REF/XOR/DOMAIN_REF) along any source/residual path.
            domain_depth = child_domain_depth + (0 if op == "split" else 1)
            if (self.format_version == 2
                    and domain_depth > MAX_RFSRF2_DEPENDENCY_DEPTH):
                raise ValueError(
                    "RFSRF2 source/residual dependency chain exceeds "
                    f"{MAX_RFSRF2_DEPENDENCY_DEPTH} nodes"
                )
            longest_subpath[node_id] = depth
            longest_domain_chain[node_id] = domain_depth
            state[node_id] = 2
            return depth, domain_depth

        for root in self.nodes:
            visit(root)

    def list_tensors(self, version: str | None = None) -> list[dict[str, Any]]:
        if version is not None and version not in self.versions:
            raise KeyError(f"Unknown version: {version}")
        return [
            {"name": item["name"], "dtype": item["dtype"], "shape": item["shape"],
             "nbytes": item["nbytes"], "version": version}
            for item in self.manifest["tensors"]
        ]

    def get_tensor_descriptor(self, name: str) -> dict[str, Any]:
        try:
            item = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown logical tensor: {name}") from exc
        return {key: item[key] for key in ("name", "dtype", "shape", "nbytes")}

    def _increment_stat(self, key: str, amount: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] += amount

    def _decode_leaf(self, node_id: str, node: dict[str, Any]) -> bytes:
        # A Future per node provides single-flight: simultaneous cache misses
        # share one physical read/decode and all receive the same immutable bytes.
        owner = False
        with self._cache_lock:
            cached = self._cache.get(node_id)
            if cached is not None:
                self._cache.move_to_end(node_id)
                future = None
            else:
                future = self._inflight.get(node_id)
                if future is None:
                    future = Future()
                    self._inflight[node_id] = future
                    owner = True

        if cached is not None:
            self._increment_stat("leaf_cache_hits")
            return cached
        assert future is not None
        if not owner:
            raw = future.result()
            self._increment_stat("leaf_cache_hits")
            return raw

        try:
            stored_size = int(node["stored_size"])
            if hasattr(os, "pread"):
                with self._file_lock:
                    self._ensure_open()
                    file_descriptor = self._file.fileno()
                encoded = os.pread(
                    file_descriptor, stored_size,
                    self.data_offset + int(node["offset"]),
                )
            else:
                with self._file_lock:
                    self._ensure_open()
                    self._file.seek(self.data_offset + int(node["offset"]))
                    encoded = self._file.read(stored_size)
            if len(encoded) != stored_size:
                raise ValueError(f"Truncated payload for graph leaf {node_id}")
            raw = _decode_encoded_leaf(
                encoded, node, tuple(int(x) for x in node["shape"]),
                int(node["itemsize"]),
            )
            with self._cache_lock:
                if self.cache_limit and len(raw) <= self.cache_limit:
                    while self._cache and self._cache_size + len(raw) > self.cache_limit:
                        _, evicted = self._cache.popitem(last=False)
                        self._cache_size -= len(evicted)
                    self._cache[node_id] = raw
                    self._cache_size += len(raw)
            with self._stats_lock:
                self.stats["leaf_decode_count"] += 1
                self.stats["decoded_raw_bytes"] += len(raw)
            future.set_result(raw)
            return raw
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._cache_lock:
                if self._inflight.get(node_id) is future:
                    del self._inflight[node_id]

    def clear_cache(self) -> None:
        """Release all decoded LEAF buffers retained by the LRU cache."""
        with self._cache_lock:
            self._cache.clear()
            self._cache_size = 0

    def cache_info(self) -> dict[str, int | str]:
        with self._cache_lock:
            return {
                "policy": "decoded_leaf_raw_bytes",
                "limit_bytes": self.cache_limit,
                "current_bytes": self._cache_size,
                "entries": len(self._cache),
                "inflight_decodes": len(self._inflight),
            }

    def working_set_info(self) -> dict[str, int | None]:
        """Return aggregate reservations for simultaneous operations on this Reader."""
        return self._working_set.info()

    @staticmethod
    def _clip_bounds(
        bounds: tuple[tuple[int, int], ...], shape: tuple[int, ...]
    ) -> tuple[tuple[int, int], ...] | None:
        if len(bounds) != len(shape):
            raise ValueError(f"Region rank {len(bounds)} does not match tensor rank {len(shape)}")
        clipped = tuple((max(0, start), min(dim, stop)) for (start, stop), dim in zip(bounds, shape))
        if any(stop <= start for start, stop in clipped):
            return None
        return clipped

    def _estimate_node_working_bytes(
        self,
        node_id: str,
        bounds: tuple[tuple[int, int], ...],
    ) -> int:
        """Conservatively estimate explicit buffers live during one region decode.

        The estimate models byte buffers and NumPy arrays created by the current
        recursive Reader implementation. It intentionally overestimates sibling
        retention and leaf transform copies. Python/object overhead and native
        zlib/NumPy allocator workspaces are outside this model.
        """
        node = self.nodes[node_id]
        shape = tuple(int(x) for x in node["shape"])
        clipped = self._clip_bounds(bounds, shape)
        if clipped is None:
            return 0
        itemsize = int(node["itemsize"])
        region_shape = tuple(stop - start for start, stop in clipped)
        output_bytes = _numel(region_shape) * itemsize
        op = node["op"]

        if op == "ref":
            return self._estimate_node_working_bytes(node["target"], clipped)

        if op == "leaf":
            raw_size = int(node.get("raw_size", _numel(shape) * itemsize))
            stored_size = int(node.get("stored_size", raw_size))
            # Combined byte-unshuffle + inverse-predictor transforms can retain
            # the original transformed bytes, unshuffled bytes, result array and
            # result bytes at once. Four raw-size buffers plus encoded bytes cover
            # that path; the second term covers full-leaf plus selected-region copies.
            return max(
                stored_size + 4 * raw_size,
                raw_size + 2 * output_bytes,
            )

        if op == "xor":
            base_peak = self._estimate_node_working_bytes(node["base"], clipped)
            delta_peak = self._estimate_node_working_bytes(node["delta"], clipped)
            # The first child result remains live while decoding the second;
            # XOR then creates an ndarray temporary and immutable result bytes.
            return max(
                base_peak,
                output_bytes + delta_peak,
                4 * output_bytes,
            )

        if op == "domain_ref":
            transform = node["transform"]
            if transform == "identity":
                source_bounds = clipped
                source_hold_bytes = output_bytes
                transform_peak = output_bytes
            elif transform == "transpose_2d":
                source_bounds = (clipped[1], clipped[0])
                # source bytes, contiguous transposed ndarray and .tobytes()
                # can coexist. This is intentionally conservative.
                source_hold_bytes = 2 * output_bytes
                transform_peak = 3 * output_bytes
            else:
                raise ValueError(f"Unsupported DOMAIN_REF transform in node {node_id}")
            source_peak = self._estimate_node_working_bytes(
                node["source_node"], source_bounds
            )
            peak = max(source_peak, transform_peak)
            residual_node_id = node.get("residual_node")
            if residual_node_id is not None:
                residual_peak = self._estimate_node_working_bytes(
                    residual_node_id, clipped
                )
                # Keep source/transformed bytes alive while the residual subtree
                # is decoded; then account for XOR ndarray + immutable result.
                peak = max(
                    peak,
                    source_hold_bytes + residual_peak,
                    source_hold_bytes + 3 * output_bytes,
                )
            return peak

        if op == "split":
            axis = int(node["axis"])
            midpoint = int(node["midpoint"])
            peak = 2 * output_bytes  # destination ndarray plus final .tobytes()
            start_axis, stop_axis = clipped[axis]
            left_stop = min(stop_axis, midpoint)
            left_length = max(0, left_stop - start_axis)
            left_bytes = 0
            if left_length:
                left_bounds = list(clipped)
                left_bounds[axis] = (start_axis, left_stop)
                left_bounds_tuple = tuple(left_bounds)
                left_bytes = _numel(
                    tuple(stop - start for start, stop in left_bounds_tuple)
                ) * itemsize
                left_peak = self._estimate_node_working_bytes(
                    node["left"], left_bounds_tuple
                )
                peak = max(peak, output_bytes + left_peak)

            right_start = max(start_axis, midpoint)
            right_length = max(0, stop_axis - right_start)
            if right_length:
                right_bounds = list(clipped)
                right_bounds[axis] = (
                    right_start - midpoint, stop_axis - midpoint
                )
                right_bounds_tuple = tuple(right_bounds)
                right_peak = self._estimate_node_working_bytes(
                    node["right"], right_bounds_tuple
                )
                # Destination and left bytes remain live through right decode.
                peak = max(peak, output_bytes + left_bytes + right_peak)
            # Both child byte results can remain referenced through tobytes().
            return max(peak, 3 * output_bytes)

        raise ValueError(f"Unsupported graph op: {op}")

    def estimate_region_working_bytes(
        self,
        version: str,
        name: str,
        region: Sequence[slice] | None = None,
        *,
        include_output_array: bool = False,
    ) -> int:
        """Estimate cache reservation plus explicit buffers for a region read.

        This is a conservative admission estimate, not a process-RSS guarantee.
        """
        if version not in self.versions:
            raise KeyError(f"Unknown version: {version}")
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown logical tensor: {name}") from exc
        if not isinstance(include_output_array, bool):
            raise TypeError("include_output_array must be a bool")
        shape = tuple(int(x) for x in tensor["shape"])
        bounds = self._normalize_region(shape, region)
        out_shape = tuple(stop - start for start, stop in bounds)
        if any(dim == 0 for dim in out_shape):
            return 0
        output_bytes = _numel(out_shape) * DTYPE_SIZES[tensor["dtype"]]
        graph_peak = self._estimate_node_working_bytes(
            tensor["roots"][version], bounds
        )
        return (
            self.cache_limit
            + graph_peak
            + (output_bytes if include_output_array else 0)
        )

    def _read_node_bytes(
        self,
        node_id: str,
        bounds: tuple[tuple[int, int], ...],
    ) -> tuple[bytes, tuple[int, ...]]:
        self._increment_stat("node_visit_count")
        node = self.nodes[node_id]
        shape = tuple(int(x) for x in node["shape"])
        clipped = self._clip_bounds(bounds, shape)
        if clipped is None:
            return b"", tuple(0 for _ in shape)
        op = node["op"]
        if op == "ref":
            return self._read_node_bytes(node["target"], clipped)
        if op == "leaf":
            raw = self._decode_leaf(node_id, node)
            if not shape:
                return raw, ()
            unsigned = _UNSIGNED_BY_SIZE[int(node["itemsize"])]
            array = np.frombuffer(raw, dtype=unsigned).reshape(shape)
            local = tuple(slice(start, stop) for start, stop in clipped)
            selected = np.ascontiguousarray(array[local])
            return selected.tobytes(order="C"), tuple(stop - start for start, stop in clipped)
        if op == "xor":
            base_raw, base_shape = self._read_node_bytes(node["base"], clipped)
            delta_raw, delta_shape = self._read_node_bytes(node["delta"], clipped)
            if base_shape != delta_shape or len(base_raw) != len(delta_raw):
                raise ValueError(f"XOR dependency region mismatch at node {node_id}")
            result = np.bitwise_xor(np.frombuffer(base_raw, dtype=np.uint8),
                                    np.frombuffer(delta_raw, dtype=np.uint8)).tobytes()
            return result, base_shape
        if op == "domain_ref":
            transform = node["transform"]
            full_request = all(
                start == 0 and stop == dim
                for (start, stop), dim in zip(clipped, shape)
            )
            if transform == "identity":
                source_bounds = clipped
            elif transform == "transpose_2d":
                source_bounds = (clipped[1], clipped[0])
            else:
                raise ValueError(f"Unsupported DOMAIN_REF transform in node {node_id}")
            source_raw, source_region_shape = self._read_node_bytes(
                node["source_node"], source_bounds
            )
            if full_request and _sha256(source_raw) != node["source_sha256"]:
                raise ValueError(f"DOMAIN_REF source SHA-256 mismatch at node {node_id}")
            if transform == "identity":
                transformed_raw = source_raw
                transformed_shape = source_region_shape
            else:
                unsigned = _UNSIGNED_BY_SIZE[int(node["itemsize"])]
                source_array = np.frombuffer(source_raw, dtype=unsigned).reshape(source_region_shape)
                transformed = np.ascontiguousarray(source_array.T)
                transformed_raw = transformed.tobytes(order="C")
                transformed_shape = tuple(int(x) for x in transformed.shape)
                del transformed
            if transformed_shape != tuple(stop - start for start, stop in clipped):
                raise ValueError(f"DOMAIN_REF transformed region shape mismatch at node {node_id}")
            residual_node_id = node.get("residual_node")
            if residual_node_id is not None:
                residual_raw, residual_shape = self._read_node_bytes(residual_node_id, clipped)
                if residual_shape != transformed_shape or len(residual_raw) != len(transformed_raw):
                    raise ValueError(f"DOMAIN_REF residual region mismatch at node {node_id}")
                result = np.bitwise_xor(
                    np.frombuffer(transformed_raw, dtype=np.uint8),
                    np.frombuffer(residual_raw, dtype=np.uint8),
                ).tobytes()
            else:
                result = transformed_raw
            if full_request and _sha256(result) != node["target_sha256"]:
                raise ValueError(f"DOMAIN_REF target SHA-256 mismatch at node {node_id}")
            return result, transformed_shape
        if op == "split":
            axis = int(node["axis"])
            midpoint = int(node["midpoint"])
            out_shape = tuple(stop - start for start, stop in clipped)
            unsigned = _UNSIGNED_BY_SIZE[int(node["itemsize"])]
            out = np.empty(out_shape, dtype=unsigned)

            start_axis, stop_axis = clipped[axis]
            left_stop = min(stop_axis, midpoint)
            left_length = max(0, left_stop - start_axis)
            if left_length:
                left_bounds = list(clipped)
                left_bounds[axis] = (start_axis, left_stop)
                left_raw, left_shape = self._read_node_bytes(node["left"], tuple(left_bounds))
                left_arr = np.frombuffer(left_raw, dtype=unsigned).reshape(left_shape)
                dest = [slice(None)] * len(out_shape)
                dest[axis] = slice(0, left_length)
                out[tuple(dest)] = left_arr

            right_start = max(start_axis, midpoint)
            right_length = max(0, stop_axis - right_start)
            if right_length:
                right_bounds = list(clipped)
                right_bounds[axis] = (right_start - midpoint, stop_axis - midpoint)
                right_raw, right_shape = self._read_node_bytes(node["right"], tuple(right_bounds))
                right_arr = np.frombuffer(right_raw, dtype=unsigned).reshape(right_shape)
                dest = [slice(None)] * len(out_shape)
                dest[axis] = slice(left_length, left_length + right_length)
                out[tuple(dest)] = right_arr
            return out.tobytes(order="C"), out_shape
        raise ValueError(f"Unsupported graph op: {op}")

    def _normalize_region(
        self, shape: tuple[int, ...], region: Sequence[slice] | None
    ) -> tuple[tuple[int, int], ...]:
        if region is None:
            return tuple((0, dim) for dim in shape)
        if len(region) != len(shape):
            raise ValueError(f"Region rank {len(region)} does not match tensor rank {len(shape)}")
        result: list[tuple[int, int]] = []
        for dim, part in zip(shape, region):
            if not isinstance(part, slice):
                raise TypeError("Region selectors must be slices; integer indexing is not supported")
            if part.step not in (None, 1):
                raise ValueError("Region slices must have step=1")
            start, stop, step = part.indices(dim)
            if step != 1:
                raise ValueError("Region slices must have step=1")
            result.append((start, stop))
        return tuple(result)

    def read_region_bytes(
        self,
        version: str,
        name: str,
        region: Sequence[slice] | None = None,
        *,
        max_output_bytes: int | None = None,
        max_working_bytes: int | None = None,
    ) -> tuple[bytes, tuple[int, ...]]:
        if version not in self.versions:
            raise KeyError(f"Unknown version: {version}")
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown logical tensor: {name}") from exc
        if (max_output_bytes is not None
                and (isinstance(max_output_bytes, bool)
                     or not isinstance(max_output_bytes, int)
                     or max_output_bytes < 0)):
            raise ValueError("max_output_bytes must be a non-negative integer or None")
        if (max_working_bytes is not None
                and (isinstance(max_working_bytes, bool)
                     or not isinstance(max_working_bytes, int)
                     or max_working_bytes < 0)):
            raise ValueError("max_working_bytes must be a non-negative integer or None")
        shape = tuple(int(x) for x in tensor["shape"])
        bounds = self._normalize_region(shape, region)
        out_shape = tuple(stop - start for start, stop in bounds)
        required_bytes = _numel(out_shape) * DTYPE_SIZES[tensor["dtype"]]
        if max_output_bytes is not None and required_bytes > max_output_bytes:
            raise MemoryError(
                f"Requested region requires {required_bytes} output bytes; "
                f"max_output_bytes={max_output_bytes}"
            )
        if max_working_bytes is not None:
            estimated_working_bytes = self.estimate_region_working_bytes(
                version, name, region
            )
            if estimated_working_bytes > max_working_bytes:
                raise MemoryError(
                    f"Region decode is estimated to require "
                    f"{estimated_working_bytes} working bytes (including the "
                    f"configured leaf-cache reservation); "
                    f"max_working_bytes={max_working_bytes}"
                )
        if any(dim == 0 for dim in out_shape):
            return b"", out_shape
        root = tensor["roots"][version]
        estimated_working_bytes = self.estimate_region_working_bytes(
            version, name, region
        )
        reserved_bytes = max(0, estimated_working_bytes - self.cache_limit)
        with self._working_set.reserve(reserved_bytes):
            raw, actual_shape = self._read_node_bytes(root, bounds)
            if actual_shape != out_shape or len(raw) != _numel(out_shape) * DTYPE_SIZES[tensor["dtype"]]:
                raise ValueError(f"Decoded region shape/size mismatch for {name}/{version}")
        return raw, out_shape

    def read_region(
        self,
        version: str,
        name: str,
        region: Sequence[slice] | None = None,
        *,
        max_output_bytes: int | None = None,
        max_working_bytes: int | None = None,
    ) -> np.ndarray:
        if (max_output_bytes is not None
                and (isinstance(max_output_bytes, bool)
                     or not isinstance(max_output_bytes, int)
                     or max_output_bytes < 0)):
            raise ValueError("max_output_bytes must be a non-negative integer or None")
        if (max_working_bytes is not None
                and (isinstance(max_working_bytes, bool)
                     or not isinstance(max_working_bytes, int)
                     or max_working_bytes < 0)):
            raise ValueError("max_working_bytes must be a non-negative integer or None")
        if max_working_bytes is not None:
            estimated_working_bytes = self.estimate_region_working_bytes(
                version, name, region, include_output_array=True
            )
            if estimated_working_bytes > max_working_bytes:
                raise MemoryError(
                    f"Region array read is estimated to require "
                    f"{estimated_working_bytes} working bytes; "
                    f"max_working_bytes={max_working_bytes}"
                )
        raw, out_shape = self.read_region_bytes(
            version, name, region,
            max_output_bytes=max_output_bytes,
            max_working_bytes=max_working_bytes,
        )
        dtype_name = self.tensors[name]["dtype"]
        dtype = _NP_DTYPE_BY_NAME[dtype_name]
        # raw bytes remain live while the detached ndarray is allocated.
        # Account for both copies while they coexist; once returned, ownership
        # of the ndarray belongs to the caller and is outside Reader accounting.
        output_reservation = 2 * len(raw)
        with self._working_set.reserve(output_reservation):
            return np.frombuffer(raw, dtype=dtype).reshape(out_shape).copy()

    def read_tensor(
        self,
        version: str,
        name: str,
        *,
        max_output_bytes: int | None = None,
        max_working_bytes: int | None = None,
    ) -> np.ndarray:
        value = self.read_region(
            version, name, None,
            max_output_bytes=max_output_bytes,
            max_working_bytes=max_working_bytes,
        )
        expected_hash = self.tensors[name]["sha256"][version]
        if _sha256(memoryview(value).cast("B")) != expected_hash:
            raise ValueError(f"Tensor SHA-256 mismatch for {name}/{version}")
        return value

    def iter_tensor_blocks(
        self,
        version: str,
        name: str,
        *,
        max_block_bytes: int = 4 * 1024 * 1024,
        verify_tensor_hash: bool = True,
        max_working_bytes: int | None = None,
    ) -> Iterator[bytes]:
        if (isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int)
                or max_block_bytes <= 0):
            raise ValueError("max_block_bytes must be a positive integer")
        if (max_working_bytes is not None
                and (isinstance(max_working_bytes, bool)
                     or not isinstance(max_working_bytes, int)
                     or max_working_bytes < 0)):
            raise ValueError("max_working_bytes must be a non-negative integer or None")
        if version not in self.versions:
            raise KeyError(f"Unknown version: {version}")
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown logical tensor: {name}") from exc
        shape = tuple(int(x) for x in tensor["shape"])
        itemsize = DTYPE_SIZES[tensor["dtype"]]
        if max_block_bytes < itemsize:
            raise ValueError(
                f"max_block_bytes={max_block_bytes} is smaller than one {tensor['dtype']} element"
            )
        digest = hashlib.sha256()

        if not shape:
            blocks: Iterable[bytes] = (
                self.read_region_bytes(
                    version, name, None, max_working_bytes=max_working_bytes
                )[0],
            )
        else:
            # Choose the earliest axis whose complete trailing suffix fits in a
            # block. Split that axis and enumerate preceding coordinates. This
            # emits contiguous C-order byte ranges even when one full row is
            # larger than max_block_bytes.
            axis = len(shape) - 1
            for candidate_axis in range(len(shape)):
                trailing_elements = math.prod(shape[candidate_axis + 1 :])
                if trailing_elements * itemsize <= max_block_bytes:
                    axis = candidate_axis
                    break
            trailing_elements = math.prod(shape[axis + 1 :])
            trailing_bytes = trailing_elements * itemsize
            elements_per_block = max(1, max_block_bytes // max(1, trailing_bytes))
            prefix_shape = shape[:axis]
            prefix_indices = (
                np.ndindex(*prefix_shape) if prefix_shape else [()]
            )
            trailing_slices = tuple(slice(None) for _ in shape[axis + 1 :])

            def tiled_blocks() -> Iterator[bytes]:
                for prefix_index in prefix_indices:
                    prefix_slices = tuple(
                        slice(index, index + 1) for index in prefix_index
                    )
                    for start in range(0, shape[axis], elements_per_block):
                        stop = min(shape[axis], start + elements_per_block)
                        region = prefix_slices + (slice(start, stop),) + trailing_slices
                        yield self.read_region_bytes(
                            version, name, region,
                            max_working_bytes=max_working_bytes,
                        )[0]

            blocks = tiled_blocks()

        total = 0
        for block in blocks:
            digest.update(block)
            total += len(block)
            yield block
        if total != int(tensor["nbytes"]):
            raise ValueError(
                f"Tensor stream size mismatch for {name}/{version}: "
                f"{total} != {tensor['nbytes']}"
            )
        if verify_tensor_hash and digest.hexdigest() != tensor["sha256"][version]:
            raise ValueError(f"Tensor stream SHA-256 mismatch for {name}/{version}")

    def verify_all(
        self,
        *,
        max_working_bytes: int | None = None,
    ) -> dict[str, Any]:
        if (max_working_bytes is not None
                and (isinstance(max_working_bytes, bool)
                     or not isinstance(max_working_bytes, int)
                     or max_working_bytes < 0)):
            raise ValueError("max_working_bytes must be a non-negative integer or None")
        version_reports_by_name: dict[str, dict[str, int]] = {
            version: {"tensor_count": 0, "logical_bytes": 0}
            for version in self.versions
        }

        def verify_one_tensor(task: tuple[str, str]) -> tuple[str, int]:
            version, name = task
            total_bytes = 0
            for block in self.iter_tensor_blocks(
                version, name,
                verify_tensor_hash=True,
                max_working_bytes=max_working_bytes,
            ):
                total_bytes += len(block)
            return version, total_bytes

        tasks = (
            (version, name)
            for version in self.versions
            for name in self.tensors
        )
        if self._executor is None:
            verified = (
                verify_one_tensor(task)
                for task in tasks
            )
        else:
            verified = ordered_parallel_map(
                self._executor,
                verify_one_tensor,
                tasks,
                max_pending=self.max_pending_tensors,
                submission_gate=self._submission_gate,
            )

        for version, total_bytes in verified:
            version_reports_by_name[version]["tensor_count"] += 1
            version_reports_by_name[version]["logical_bytes"] += total_bytes

        version_reports = [
            {"version": version, **version_reports_by_name[version]}
            for version in self.versions
        ]
        return {
            "ok": True,
            "format": self.manifest["format"],
            "version": self.manifest["version"],
            "versions": version_reports,
            "node_count": len(self.nodes),
            "payload_bytes": self.manifest["payload_bytes"],
            "footer_sha256_verified_on_open": self._footer_verified,
            "reader_stats": self._stats_snapshot(),
            "leaf_cache": self.cache_info(),
        }

    def _stats_snapshot(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self.stats)

    def reset_stats(self) -> None:
        with self._stats_lock:
            for key in self.stats:
                self.stats[key] = 0

    def _ensure_open(self) -> None:
        if self._closed or self._file.closed:
            raise RuntimeError("RFSRF2Reader is closed")

    def close(self) -> None:
        # Stop queued graph verification jobs and wait for active leaf reads
        # before closing the shared archive descriptor.
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        with self._file_lock:
            if not self._closed:
                self._closed = True
                self._file.close()
        self.clear_cache()

    def __enter__(self) -> "RFSRF2Reader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class RFSRF2Runtime:
    """Persistent graph reader used by repeated layer/projection requests.

    The archive footer is checked once at open. Decoded leaves share one bounded
    LRU cache across weight and bias reads, avoiding repeated manifest parsing
    and full-file scans for each projection.
    """

    def __init__(
        self,
        archive_path: str | os.PathLike[str],
        *,
        verify_footer: bool = True,
        cache_bytes: int = 64 * 1024 * 1024,
        max_concurrent_working_bytes: int | None = None,
    ) -> None:
        self.archive_path = str(archive_path)
        self.reader = RFSRF2Reader(
            archive_path, verify_footer=verify_footer, cache_bytes=cache_bytes,
            max_concurrent_working_bytes=max_concurrent_working_bytes,
        )

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "RFSRF2Runtime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def stream_linear(
        self,
        version: str,
        weight_name: str,
        inputs: Any,
        *,
        bias_name: str | None = None,
        reader_max_working_bytes: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if (reader_max_working_bytes is not None
                and (isinstance(reader_max_working_bytes, bool)
                     or not isinstance(reader_max_working_bytes, int)
                     or reader_max_working_bytes < 0)):
            raise ValueError(
                "reader_max_working_bytes must be a non-negative integer or None"
            )
        import torch
        from .runtime import _torch_dtype_map, stream_linear_from_chunks

        reader = self.reader
        desc = reader.get_tensor_descriptor(weight_name)
        if len(desc["shape"]) != 2:
            raise ValueError(f"Linear weight must be two-dimensional: {weight_name}")
        bias = None
        if bias_name is not None:
            bias_desc = reader.get_tensor_descriptor(bias_name)
            if bias_desc["shape"] != [desc["shape"][0]]:
                raise ValueError(f"Bias {bias_name} shape is incompatible with {weight_name}")
            raw_bias = bytearray()
            for block in reader.iter_tensor_blocks(
                version, bias_name,
                max_working_bytes=reader_max_working_bytes,
            ):
                raw_bias.extend(block)
            dtype_map = _torch_dtype_map(torch)
            if bias_desc["dtype"] not in dtype_map:
                raise ValueError(f"Unsupported bias dtype: {bias_desc['dtype']}")
            bias = torch.frombuffer(raw_bias, dtype=dtype_map[bias_desc["dtype"]]).clone()

        output, stream_stats = stream_linear_from_chunks(
            reader.iter_tensor_blocks(
                version, weight_name,
                max_working_bytes=reader_max_working_bytes,
            ),
            shape=desc["shape"], dtype=desc["dtype"], inputs=inputs, bias=bias,
        )
        return output, {
            "ok": True,
            "archive": self.archive_path,
            "version": version,
            "weight": desc,
            "bias": bias_name,
            "graph_reader_stats": reader._stats_snapshot(),
            "graph_reader_cache": reader.cache_info(),
            "reader_max_working_bytes_per_tile": reader_max_working_bytes,
            **stream_stats,
        }


def stream_recursive_family_linear(
    archive_path: str | os.PathLike[str],
    version: str,
    weight_name: str,
    inputs: Any,
    *,
    bias_name: str | None = None,
    verify_footer: bool = True,
    cache_bytes: int = 64 * 1024 * 1024,
    reader_max_working_bytes: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """One-shot convenience wrapper; use RFSRF2Runtime for reuse."""
    with RFSRF2Runtime(
        archive_path, verify_footer=verify_footer, cache_bytes=cache_bytes
    ) as runtime:
        return runtime.stream_linear(
            version, weight_name, inputs,
            bias_name=bias_name,
            reader_max_working_bytes=reader_max_working_bytes,
        )


def _build_cli(args: argparse.Namespace) -> int:
    report = build_recursive_family_from_safetensors(
        args.base, args.target, args.output,
        base_version=args.base_version, target_version=args.target_version,
        leaf_bytes=args.leaf_mib * 1024 * 1024, deflate_level=args.level,
        architecture=args.architecture, codec_search=args.codec_search,
        sample_bytes=args.sample_kib * 1024,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _build_rfsrf2_cli(args: argparse.Namespace) -> int:
    report = build_rfsrf2_from_safetensors(
        args.source,
        args.output,
        object_id=args.object_id,
        version=args.version,
        leaf_bytes=args.leaf_mib * 1024 * 1024,
        max_chunk_bytes=args.chunk_mib * 1024 * 1024,
        deflate_level=args.level,
        overwrite=args.force,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _verify_cli(args: argparse.Namespace) -> int:
    with RFSRF2Reader(args.archive, verify_footer=not args.skip_footer) as reader:
        report = reader.verify_all()
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _inspect_cli(args: argparse.Namespace) -> int:
    with RFSRF2Reader(args.archive, verify_footer=not args.skip_footer) as reader:
        report = {
            "ok": True,
            "archive": str(args.archive),
            "file_bytes": Path(args.archive).stat().st_size,
            "versions": reader.versions,
            "tensor_count": len(reader.tensors),
            "node_count": len(reader.nodes),
            "node_ops": {},
            "payload_bytes": reader.manifest["payload_bytes"],
            "build_stats": reader.manifest.get("build_stats", {}),
        }
        for node in reader.nodes.values():
            op = node["op"]
            report["node_ops"][op] = report["node_ops"].get(op, 0) + 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RFS Recursive Family Graph (RFSRF1/RFSRF2)")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Build a recursive family from two Safetensors checkpoints")
    build.add_argument("--base", required=True)
    build.add_argument("--target", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--base-version", default="base")
    build.add_argument("--target-version", default="target")
    build.add_argument("--leaf-mib", type=int, default=1)
    build.add_argument("--level", type=int, default=6)
    build.add_argument("--architecture", default="GPT-NeoX/Pythia")
    build.add_argument("--codec-search", choices=("sampled", "exhaustive"), default="sampled",
                       help="sampled is faster; exhaustive checks all reversible transforms")
    build.add_argument("--sample-kib", type=int, default=64,
                       help="sample size per tile for sampled codec search (default: 64 KiB)")
    build.add_argument("--report", help="Optional JSON report path")
    build.set_defaults(func=_build_cli)
    build_fractal = sub.add_parser(
        "build-rfsrf2",
        help="Build a lossless fractal snapshot from one Safetensors checkpoint",
    )
    build_fractal.add_argument("--source", required=True)
    build_fractal.add_argument("--output", required=True)
    build_fractal.add_argument("--object-id")
    build_fractal.add_argument("--version", default="base")
    build_fractal.add_argument("--leaf-mib", type=int, default=8)
    build_fractal.add_argument("--chunk-mib", type=int, default=4)
    build_fractal.add_argument("--level", type=int, default=6)
    build_fractal.add_argument("--force", action="store_true")
    build_fractal.add_argument("--report", help="Optional JSON report path")
    build_fractal.set_defaults(func=_build_rfsrf2_cli)
    verify = sub.add_parser("verify", help="Verify all tensors and versions in an archive")
    verify.add_argument("--archive", required=True)
    verify.add_argument("--skip-footer", action="store_true", help="Skip the sequential whole-file footer hash")
    verify.add_argument("--report", help="Optional JSON report path")
    verify.set_defaults(func=_verify_cli)
    inspect = sub.add_parser("inspect", help="Inspect graph structure and build statistics")
    inspect.add_argument("--archive", required=True)
    inspect.add_argument("--skip-footer", action="store_true")
    inspect.set_defaults(func=_inspect_cli)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

# Explicit public names keep RFSRF2 distinct from the existing RFSRF1 API.
RFSRF2Writer = RFSRecursiveFamilyV2Writer

__all__ = [
    "RFSRecursiveFamilyV2Writer",
    "RFSRF2Writer",
    "RFSRF2Reader",
    "RFSRF2Runtime",
    "build_rfsrf2_from_safetensors",
]
