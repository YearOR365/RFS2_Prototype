"""W16.0 recursive lossless tensor codec prototype.

The codec recursively partitions 1D/2D tensors into bounded tiles. Each leaf
chooses the smallest reversible representation among raw/DEFLATE, byte-shuffle,
and XOR prediction along flat/row/column neighbours. The archive is independent
of RFS2 v2 and is an experimental codec laboratory, not yet a runtime format.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAGIC = b"RFSRC1\r\n"  # 8 bytes
HEADER = struct.Struct("<8sQ")
FOOTER_SIZE = 32
FORMAT_VERSION = "16.0"

_UNSIGNED_BY_SIZE = {1: np.dtype("u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4"), 8: np.dtype("<u8")}


def _sha256(data: bytes | memoryview) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def _as_unsigned(raw: bytes, shape: tuple[int, ...], itemsize: int) -> np.ndarray:
    dtype = _UNSIGNED_BY_SIZE[itemsize]
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _transform(raw: bytes, shape: tuple[int, ...], itemsize: int, name: str) -> bytes:
    """Apply a reversible bitwise transform to a contiguous tile."""
    if name == "identity":
        return raw
    src = _as_unsigned(raw, shape, itemsize)
    if name == "byte_shuffle":
        if itemsize == 1:
            return raw
        flat = src.reshape(-1).view(np.uint8).reshape(-1, itemsize)
        return np.ascontiguousarray(flat.T).tobytes()
    if name == "xor_flat":
        flat = src.reshape(-1)
        out = flat.copy()
        if out.size > 1:
            out[1:] = np.bitwise_xor(flat[1:], flat[:-1])
        return out.tobytes()
    if name == "xor_rows":
        if len(shape) != 2:
            raise ValueError("xor_rows requires a 2D tile")
        out = src.copy()
        if shape[0] > 1:
            out[1:, :] = np.bitwise_xor(src[1:, :], src[:-1, :])
        return out.tobytes()
    if name == "xor_cols":
        if len(shape) != 2:
            raise ValueError("xor_cols requires a 2D tile")
        out = src.copy()
        if shape[1] > 1:
            out[:, 1:] = np.bitwise_xor(src[:, 1:], src[:, :-1])
        return out.tobytes()
    if name == "xor_rows+byte_shuffle":
        intermediate = _transform(raw, shape, itemsize, "xor_rows")
        return _transform(intermediate, shape, itemsize, "byte_shuffle")
    if name == "xor_cols+byte_shuffle":
        intermediate = _transform(raw, shape, itemsize, "xor_cols")
        return _transform(intermediate, shape, itemsize, "byte_shuffle")
    if name == "xor_flat+byte_shuffle":
        intermediate = _transform(raw, shape, itemsize, "xor_flat")
        return _transform(intermediate, shape, itemsize, "byte_shuffle")
    raise ValueError(f"Unknown transform: {name}")


def _inverse_transform(data: bytes, shape: tuple[int, ...], itemsize: int, name: str) -> bytes:
    if name == "identity":
        return data
    if name.endswith("+byte_shuffle"):
        prefix = name.split("+", 1)[0]
        data = _inverse_transform(data, shape, itemsize, "byte_unshuffle")
        return _inverse_transform(data, shape, itemsize, prefix)
    if name in ("byte_shuffle", "byte_unshuffle"):
        if itemsize == 1:
            return data
        count = int(np.prod(shape, dtype=np.int64))
        shuffled = np.frombuffer(data, dtype=np.uint8)
        expected = count * itemsize
        if shuffled.size != expected:
            raise ValueError("Byte-shuffle payload length mismatch")
        original = shuffled.reshape(itemsize, count).T.copy()
        return original.tobytes()
    src = _as_unsigned(data, shape, itemsize)
    if name == "xor_flat":
        out = np.bitwise_xor.accumulate(src.reshape(-1)).reshape(shape)
        return out.tobytes()
    if name == "xor_rows":
        if len(shape) != 2:
            raise ValueError("xor_rows requires a 2D tile")
        return np.bitwise_xor.accumulate(src, axis=0).tobytes()
    if name == "xor_cols":
        if len(shape) != 2:
            raise ValueError("xor_cols requires a 2D tile")
        return np.bitwise_xor.accumulate(src, axis=1).tobytes()
    raise ValueError(f"Unknown inverse transform: {name}")


def _candidate_transforms(shape: tuple[int, ...], itemsize: int) -> list[str]:
    names = ["identity"]
    if itemsize > 1:
        names.append("byte_shuffle")
    names.append("xor_flat")
    if len(shape) == 2:
        if shape[0] > 1:
            names.extend(["xor_rows", "xor_rows+byte_shuffle"] if itemsize > 1 else ["xor_rows"])
        if shape[1] > 1:
            names.extend(["xor_cols", "xor_cols+byte_shuffle"] if itemsize > 1 else ["xor_cols"])
    if itemsize > 1:
        names.append("xor_flat+byte_shuffle")
    return names


def _deflate(data: bytes, level: int) -> bytes:
    return zlib.compress(data, level)


def _inflate(data: bytes, raw_size: int) -> bytes:
    dec = zlib.decompressobj()
    out = dec.decompress(data, raw_size + 1)
    if len(out) > raw_size or dec.unconsumed_tail:
        raise ValueError("Recursive leaf expands beyond declared size")
    out += dec.flush(raw_size + 1 - len(out))
    if len(out) != raw_size or not dec.eof or dec.unused_data:
        raise ValueError("Recursive leaf compressed stream is invalid")
    return out


def _best_leaf(raw: bytes, shape: tuple[int, ...], itemsize: int, level: int) -> tuple[bytes, dict[str, Any]]:
    best_data = raw
    best = {
        "storage": "raw",
        "transform": "identity",
        "raw_size": len(raw),
        "stored_size": len(raw),
        "raw_sha256": _sha256(raw),
        "raw_crc32": zlib.crc32(raw) & 0xFFFFFFFF,
    }
    # Deterministic order: ties keep the earlier (simpler) representation.
    for transform in _candidate_transforms(shape, itemsize):
        transformed = _transform(raw, shape, itemsize, transform)
        compressed = _deflate(transformed, level)
        if len(compressed) < len(best_data):
            best_data = compressed
            best = {
                "storage": "deflate",
                "transform": transform,
                "raw_size": len(raw),
                "stored_size": len(compressed),
                "raw_sha256": _sha256(raw),
                "raw_crc32": zlib.crc32(raw) & 0xFFFFFFFF,
            }
    return best_data, best


def _baseline_deflate_size(raw: memoryview, chunk_bytes: int, level: int) -> int:
    total = 0
    for offset in range(0, len(raw), chunk_bytes):
        total += len(zlib.compress(raw[offset : offset + chunk_bytes], level))
    return total


@dataclass
class EncodeStats:
    raw_bytes: int = 0
    baseline_deflate_bytes: int = 0
    recursive_payload_bytes: int = 0
    leaf_count: int = 0
    split_count: int = 0
    transform_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.transform_counts is None:
            self.transform_counts = {}


def _encode_tree(
    arr: np.ndarray,
    payload: BinaryIO,
    *,
    leaf_bytes: int,
    level: int,
    stats: EncodeStats,
) -> dict[str, Any]:
    """Recursively bisect the longest axis until each leaf fits leaf_bytes."""
    shape = tuple(int(x) for x in arr.shape)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Only 1D and 2D tensors are supported in W16.0, got {arr.ndim}D")
    arr = np.ascontiguousarray(arr)
    nbytes = int(arr.nbytes)
    if nbytes > leaf_bytes and max(shape, default=0) > 1:
        axis = int(np.argmax(shape))
        midpoint = shape[axis] // 2
        if midpoint <= 0 or midpoint >= shape[axis]:
            raise ValueError("Cannot split tensor region further")
        left_slice = [slice(None)] * arr.ndim
        right_slice = [slice(None)] * arr.ndim
        left_slice[axis] = slice(0, midpoint)
        right_slice[axis] = slice(midpoint, None)
        left = _encode_tree(arr[tuple(left_slice)], payload, leaf_bytes=leaf_bytes, level=level, stats=stats)
        right = _encode_tree(arr[tuple(right_slice)], payload, leaf_bytes=leaf_bytes, level=level, stats=stats)
        stats.split_count += 1
        return {"kind": "split", "axis": axis, "midpoint": midpoint, "left": left, "right": right}

    raw = memoryview(arr).cast("B")
    raw_bytes = raw.tobytes()
    encoded, leaf = _best_leaf(raw_bytes, shape, arr.dtype.itemsize, level)
    offset = payload.tell()
    payload.write(encoded)
    leaf["offset"] = offset
    leaf["shape"] = list(shape)
    stats.leaf_count += 1
    stats.raw_bytes += len(raw_bytes)
    stats.recursive_payload_bytes += len(encoded)
    stats.transform_counts[leaf["transform"]] = stats.transform_counts.get(leaf["transform"], 0) + 1
    return {"kind": "leaf", **leaf}


def encode_array_to_payload(
    array: np.ndarray,
    payload: BinaryIO,
    *,
    leaf_bytes: int = 1024 * 1024,
    level: int = 6,
    baseline_chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[dict[str, Any], EncodeStats]:
    arr = np.asarray(array)
    if arr.dtype.kind not in "fiub":
        raise TypeError(f"Unsupported array dtype: {arr.dtype}")
    if arr.ndim not in (1, 2):
        raise ValueError("Recursive codec accepts only 1D or 2D arrays")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if leaf_bytes < arr.dtype.itemsize:
        raise ValueError("leaf_bytes must be at least one element")
    if not 0 <= level <= 9:
        raise ValueError("DEFLATE level must be in [0, 9]")
    stats = EncodeStats()
    raw_view = memoryview(arr).cast("B")
    tensor_sha = _sha256(raw_view)
    baseline = _baseline_deflate_size(raw_view, baseline_chunk_bytes, level)
    stats.baseline_deflate_bytes = baseline
    tree = _encode_tree(arr, payload, leaf_bytes=leaf_bytes, level=level, stats=stats)
    record = {
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
        "nbytes": int(arr.nbytes),
        "raw_sha256": tensor_sha,
        "tree": tree,
    }
    return record, stats



class RFSRecursiveWriter:
    def __init__(self, output_path: str | os.PathLike[str], *, model_metadata: dict[str, Any] | None = None,
                 leaf_bytes: int = 1024 * 1024, level: int = 6, overwrite: bool = False) -> None:
        self.output_path = Path(output_path)
        if self.output_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.leaf_bytes = leaf_bytes
        self.level = level
        self.model_metadata = model_metadata or {}
        self.overwrite = overwrite
        self._tmp_payload = self.output_path.with_suffix(self.output_path.suffix + ".payload.tmp")
        self._payload = open(self._tmp_payload, "w+b")
        self.tensors: list[dict[str, Any]] = []
        self.tensor_stats: dict[str, dict[str, Any]] = {}
        self._finalized = False

    def add_tensor(self, name: str, array: np.ndarray) -> None:
        if any(t["name"] == name for t in self.tensors):
            raise ValueError(f"Duplicate tensor: {name}")
        checkpoint = self._payload.tell()
        try:
            record, stats = encode_array_to_payload(array, self._payload, leaf_bytes=self.leaf_bytes, level=self.level)
        except Exception:
            self._payload.truncate(checkpoint)
            self._payload.seek(checkpoint)
            raise
        record["name"] = name
        # Leaf offsets are already relative to the beginning of the shared payload spool.
        self.tensors.append(record)
        self.tensor_stats[name] = {
            "raw_bytes": stats.raw_bytes,
            "baseline_deflate_bytes": stats.baseline_deflate_bytes,
            "recursive_payload_bytes": stats.recursive_payload_bytes,
            "leaf_count": stats.leaf_count,
            "split_count": stats.split_count,
            "transform_counts": stats.transform_counts,
        }

    def finalize(self) -> dict[str, Any]:
        if self._finalized:
            raise RuntimeError("Archive already finalized")
        self._payload.flush()
        payload_size = self._payload.tell()
        manifest = {
            "format": "RFS-RECURSIVE",
            "version": FORMAT_VERSION,
            "model": self.model_metadata,
            "leaf_bytes": self.leaf_bytes,
            "deflate_level": self.level,
            "tensors": self.tensors,
            "payload_bytes": payload_size,
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(manifest_bytes) > 128 * 1024 * 1024:
            raise ValueError("Recursive manifest exceeds 128 MiB")
        fd, tmp_name = tempfile.mkstemp(prefix=self.output_path.name + ".", suffix=".tmp", dir=self.output_path.parent)
        os.close(fd)
        temp_output = Path(tmp_name)
        try:
            if self.output_path.exists() and not self.overwrite:
                raise FileExistsError(f"Refusing to overwrite existing archive: {self.output_path}")
            digest = hashlib.sha256()
            with open(temp_output, "wb") as out:
                header = HEADER.pack(MAGIC, len(manifest_bytes))
                out.write(header); digest.update(header)
                out.write(manifest_bytes); digest.update(manifest_bytes)
                self._payload.seek(0)
                while True:
                    block = self._payload.read(4 * 1024 * 1024)
                    if not block: break
                    out.write(block); digest.update(block)
                out.write(digest.digest())
                out.flush(); os.fsync(out.fileno())
            os.replace(temp_output, self.output_path)
        except Exception:
            temp_output.unlink(missing_ok=True)
            raise
        finally:
            self._payload.close()
            self._tmp_payload.unlink(missing_ok=True)
        self._finalized = True
        return {
            "output": str(self.output_path),
            "file_bytes": self.output_path.stat().st_size,
            "manifest_bytes": len(manifest_bytes),
            "payload_bytes": payload_size,
            "tensor_count": len(self.tensors),
            "tensor_stats": self.tensor_stats,
            "archive_sha256": _file_sha256(self.output_path),
        }

    def close(self) -> None:
        if not self._payload.closed:
            self._payload.close()
        self._tmp_payload.unlink(missing_ok=True)


def _shift_tree_offsets(tree: dict[str, Any], base: int) -> None:
    if tree["kind"] == "leaf":
        tree["offset"] = int(tree["offset"]) + base
    else:
        _shift_tree_offsets(tree["left"], base)
        _shift_tree_offsets(tree["right"], base)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class RFSRecursiveReader:
    def __init__(self, path: str | os.PathLike[str], *, verify_footer: bool = True) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        header = self._file.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("Truncated recursive archive header")
        magic, manifest_size = HEADER.unpack(header)
        if magic != MAGIC:
            raise ValueError("Not an RFS recursive archive")
        if manifest_size > 128 * 1024 * 1024:
            raise ValueError("Recursive manifest too large")
        if verify_footer:
            # Validate the whole archive before trusting its JSON manifest.
            try:
                self.verify_footer()
            except Exception:
                self._file.close()
                raise
        self._file.seek(HEADER.size)
        manifest_bytes = self._file.read(manifest_size)
        if len(manifest_bytes) != manifest_size:
            self._file.close()
            raise ValueError("Truncated recursive manifest")
        try:
            self.manifest = json.loads(manifest_bytes.decode("utf-8"))
        except Exception:
            self._file.close()
            raise
        if self.manifest.get("format") != "RFS-RECURSIVE" or self.manifest.get("version") != FORMAT_VERSION:
            self._file.close()
            raise ValueError("Unsupported recursive archive format/version")
        self.data_offset = HEADER.size + manifest_size
        self.tensor_map = {t["name"]: t for t in self.manifest["tensors"]}
        self._validate_bounds()

    def _validate_bounds(self) -> None:
        file_size = self.path.stat().st_size
        payload_bytes = int(self.manifest["payload_bytes"])
        if self.data_offset + payload_bytes + FOOTER_SIZE != file_size:
            raise ValueError("Recursive archive size/manifest mismatch")
        for tensor in self.manifest["tensors"]:
            _validate_tree_bounds(tensor["tree"], payload_bytes)

    def verify_footer(self) -> None:
        self._file.seek(0)
        h = hashlib.sha256()
        remaining = self.path.stat().st_size - FOOTER_SIZE
        while remaining:
            block = self._file.read(min(4 * 1024 * 1024, remaining))
            if not block:
                raise ValueError("Truncated recursive archive while hashing")
            h.update(block); remaining -= len(block)
        stored = self._file.read(FOOTER_SIZE)
        if stored != h.digest():
            raise ValueError("Recursive archive footer SHA-256 mismatch")

    def list_tensors(self) -> list[dict[str, Any]]:
        return [{"name": t["name"], "dtype": t["dtype"], "shape": t["shape"], "nbytes": t["nbytes"]}
                for t in self.manifest["tensors"]]

    def read_tensor(self, name: str) -> np.ndarray:
        try:
            item = self.tensor_map[name]
        except KeyError as exc:
            raise KeyError(f"Tensor not found: {name}") from exc
        arr = _decode_node_array(item["tree"], self._file, self.data_offset, np.dtype(item["dtype"]))
        if list(arr.shape) != item["shape"]:
            raise ValueError(f"Tensor shape mismatch for {name}")
        if arr.nbytes != item["nbytes"]:
            raise ValueError(f"Tensor byte-size mismatch for {name}")
        if _sha256(memoryview(arr).cast("B")) != item["raw_sha256"]:
            raise ValueError(f"Tensor SHA-256 mismatch for {name}")
        return arr

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "RFSRecursiveReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _validate_tree_bounds(tree: dict[str, Any], payload_bytes: int) -> None:
    if tree["kind"] == "split":
        if int(tree["axis"]) not in (0, 1):
            raise ValueError("Invalid recursive split axis")
        _validate_tree_bounds(tree["left"], payload_bytes)
        _validate_tree_bounds(tree["right"], payload_bytes)
    elif tree["kind"] == "leaf":
        off, size = int(tree["offset"]), int(tree["stored_size"])
        if off < 0 or size < 0 or off + size > payload_bytes:
            raise ValueError("Recursive leaf is outside payload bounds")
    else:
        raise ValueError("Unknown recursive node kind")


def _decode_node_array(tree: dict[str, Any], payload_file: BinaryIO, data_offset: int, dtype: np.dtype) -> np.ndarray:
    if tree["kind"] == "split":
        left = _decode_node_array(tree["left"], payload_file, data_offset, dtype)
        right = _decode_node_array(tree["right"], payload_file, data_offset, dtype)
        return np.concatenate((left, right), axis=int(tree["axis"]))
    offset = data_offset + int(tree["offset"])
    stored_size = int(tree["stored_size"])
    raw_size = int(tree["raw_size"])
    payload_file.seek(offset)
    encoded = payload_file.read(stored_size)
    if len(encoded) != stored_size:
        raise ValueError("Truncated recursive leaf payload")
    if tree["storage"] == "raw":
        raw = encoded
    elif tree["storage"] == "deflate":
        transformed = _inflate(encoded, raw_size)
        raw = _inverse_transform(transformed, tuple(tree["shape"]), dtype.itemsize, tree["transform"])
    else:
        raise ValueError("Unknown recursive leaf storage")
    if len(raw) != raw_size:
        raise ValueError("Recursive leaf raw size mismatch")
    if _sha256(raw) != tree["raw_sha256"]:
        raise ValueError("Recursive leaf SHA-256 mismatch")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != int(tree["raw_crc32"]):
        raise ValueError("Recursive leaf CRC32 mismatch")
    return np.frombuffer(raw, dtype=dtype).copy().reshape(tuple(tree["shape"]))


def encode_safetensors_sample(source_path: str | os.PathLike[str], output_path: str | os.PathLike[str],
                              *, tensor_names: list[str], leaf_bytes: int = 1024 * 1024,
                              level: int = 6, overwrite: bool = False) -> dict[str, Any]:
    """Encode a selected representative set from a Safetensors checkpoint."""
    from safetensors import safe_open

    source_path = Path(source_path)
    writer = RFSRecursiveWriter(output_path, model_metadata={"source_format": "safetensors", "source_file": source_path.name,
                                                             "profile": "W16.0 representative matrix sample"},
                                leaf_bytes=leaf_bytes, level=level, overwrite=overwrite)
    summary: dict[str, Any] = {}
    try:
        with safe_open(str(source_path), framework="np", device="cpu") as sf:
            available = set(sf.keys())
            missing = [n for n in tensor_names if n not in available]
            if missing:
                raise KeyError("Source checkpoint missing requested tensors: " + ", ".join(missing))
            for i, name in enumerate(tensor_names, 1):
                arr = sf.get_tensor(name)
                if arr.ndim != 2:
                    raise ValueError(f"Selected tensor {name} is not a matrix")
                writer.add_tensor(name, arr)
                summary[name] = writer.tensor_stats[name]
                print(f"[W16.0] {i}/{len(tensor_names)} {name}: raw={arr.nbytes:,} recursive={summary[name]['recursive_payload_bytes']:,} bytes", flush=True)
        finalized = writer.finalize()
    except Exception:
        writer.close()
        raise
    raw_total = sum(v["raw_bytes"] for v in summary.values())
    baseline_total = sum(v["baseline_deflate_bytes"] for v in summary.values())
    recursive_payload = sum(v["recursive_payload_bytes"] for v in summary.values())
    result = {
        "ok": True,
        "stage": "W16.0_RECURSIVE_LOSSLESS_MATRIX_SAMPLE",
        "source": str(source_path),
        "output": str(output_path),
        "tensor_count": len(summary),
        "raw_bytes": raw_total,
        "baseline_deflate_chunk4m_bytes": baseline_total,
        "recursive_payload_bytes": recursive_payload,
        "recursive_archive_bytes_including_manifest": finalized["file_bytes"],
        "savings_vs_chunked_deflate_percent": (1.0 - finalized["file_bytes"] / baseline_total) * 100.0 if baseline_total else 0.0,
        "leaf_bytes": leaf_bytes,
        "deflate_level": level,
        "baseline_chunk_bytes": 4 * 1024 * 1024,
        "per_tensor": summary,
        "transform_counts": _sum_transform_counts(summary),
        "archive_sha256": finalized["archive_sha256"],
        "roundtrip_verified": False,
        "note": "Roundtrip verification is performed by the separate verify command after archive creation.",
    }
    return result


def _sum_transform_counts(stats: dict[str, dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for record in stats.values():
        for name, count in record["transform_counts"].items():
            out[name] = out.get(name, 0) + int(count)
    return out


def verify_archive_against_safetensors(archive_path: str | os.PathLike[str], source_path: str | os.PathLike[str]) -> dict[str, Any]:
    from safetensors import safe_open
    results = []
    with RFSRecursiveReader(archive_path, verify_footer=True) as reader:
        with safe_open(str(source_path), framework="np", device="cpu") as sf:
            for item in reader.list_tensors():
                arr = reader.read_tensor(item["name"])
                source = sf.get_tensor(item["name"])
                same = (arr.dtype == source.dtype and arr.shape == source.shape
                        and _sha256(memoryview(np.ascontiguousarray(arr)).cast("B"))
                        == _sha256(memoryview(np.ascontiguousarray(source)).cast("B")))
                if not same:
                    raise ValueError(f"Exact roundtrip mismatch: {item['name']}")
                results.append({"name": item["name"], "shape": list(arr.shape), "dtype": arr.dtype.str,
                                "nbytes": arr.nbytes, "exact": True})
    return {"ok": True, "tensor_count": len(results), "all_exact": True, "tensors": results}


def _default_sample_names() -> list[str]:
    # Pythia's Safetensors export stores the LM head as `embed_out.weight`
    # (without the `gpt_neox.` prefix), while the input embedding is nested.
    names = ["gpt_neox.embed_in.weight", "embed_out.weight"]
    for layer in (0, 12, 23):
        names.extend([
            f"gpt_neox.layers.{layer}.attention.query_key_value.weight",
            f"gpt_neox.layers.{layer}.mlp.dense_h_to_4h.weight",
        ])
    for layer in (0, 23):
        names.extend([
            f"gpt_neox.layers.{layer}.attention.dense.weight",
            f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.weight",
        ])
    return names


def _resolve_tensor_names(requested_names: list[str], available_names: set[str]) -> list[str]:
    """Resolve known export aliases before any archive output is created.

    GPT-NeoX/Pythia commonly stores the tied/output head as `embed_out.weight`,
    even though the corresponding module path is `embed_out`. Some exports use
    the fully prefixed spelling. Accept either spelling, preferring exact keys.
    """
    aliases = {
        "gpt_neox.embed_out.weight": ("embed_out.weight",),
        "embed_out.weight": ("gpt_neox.embed_out.weight",),
        "gpt_neox.embed_in.weight": ("embed_in.weight",),
        "embed_in.weight": ("gpt_neox.embed_in.weight",),
    }
    resolved: list[str] = []
    missing: list[str] = []
    for requested in requested_names:
        if requested in available_names:
            actual = requested
        else:
            actual = next((candidate for candidate in aliases.get(requested, ())
                           if candidate in available_names), None)
        if actual is None:
            missing.append(requested)
        else:
            resolved.append(actual)
    if missing:
        preview = ", ".join(sorted(name for name in available_names if "embed" in name)[:12])
        detail = f" Available embedding keys: {preview or '<none>'}."
        raise KeyError("Source checkpoint missing requested tensors: " + ", ".join(missing) + detail)
    if len(set(resolved)) != len(resolved):
        raise ValueError("Tensor-name alias resolution produced duplicate source keys")
    return resolved


def lowrank_patch_probe(source_path: str | os.PathLike[str], *, tensor_names: list[str] | None = None,
                        patch_size: int = 256, ranks: tuple[int, ...] = (4, 8, 16, 32, 64)) -> dict[str, Any]:
    """Measure an explicitly lossy FP16-factor low-rank option on representative patches.

    This is an analysis-only probe. It does not modify or create a model archive.
    Errors are measured against the original FP16 patch after factor quantization.
    """
    from safetensors import safe_open
    if tensor_names is None:
        names = _default_sample_names()
        tensor_names = [names[i] for i in (0, 1, 2, 3, 6, 7)]
    results = []
    with safe_open(str(source_path), framework="np", device="cpu") as sf:
        available = set(sf.keys())
        missing = [n for n in tensor_names if n not in available]
        if missing:
            raise KeyError("Source checkpoint missing low-rank probe tensors: " + ", ".join(missing))
        for name in tensor_names:
            arr = sf.get_tensor(name)
            if arr.ndim != 2 or min(arr.shape) < patch_size:
                raise ValueError(f"Tensor {name} is too small for {patch_size}x{patch_size} patch")
            # Center patch avoids relying only on the first rows/columns.
            r0 = (arr.shape[0] - patch_size) // 2
            c0 = (arr.shape[1] - patch_size) // 2
            patch = np.asarray(arr[r0:r0 + patch_size, c0:c0 + patch_size], dtype=np.float32)
            u, singular, vt = np.linalg.svd(patch, full_matrices=False)
            baseline = int(patch_size * patch_size * arr.dtype.itemsize)
            rank_rows = []
            for rank in ranks:
                rank = min(int(rank), patch_size)
                root_s = np.sqrt(np.maximum(singular[:rank], 0.0))
                left = (u[:, :rank] * root_s[None, :]).astype(np.float16)
                right = (root_s[:, None] * vt[:rank, :]).astype(np.float16)
                reconstructed = left.astype(np.float32) @ right.astype(np.float32)
                residual = patch - reconstructed
                rel_rms = float(np.sqrt(np.mean(residual * residual)) / max(np.sqrt(np.mean(patch * patch)), 1e-30))
                max_abs = float(np.max(np.abs(residual)))
                factor_payload = left.tobytes(order="C") + right.tobytes(order="C")
                factor_deflate = len(zlib.compress(factor_payload, 6))
                rank_rows.append({
                    "rank": rank,
                    "factor_bytes_fp16": len(factor_payload),
                    "factor_deflate_bytes": factor_deflate,
                    "raw_patch_bytes": baseline,
                    "estimated_savings_vs_raw_percent": (1.0 - factor_deflate / baseline) * 100.0,
                    "relative_rms_error": rel_rms,
                    "max_absolute_error": max_abs,
                    "lossless": False,
                })
            results.append({"tensor": name, "source_shape": list(arr.shape), "patch_origin": [r0, c0],
                            "patch_shape": [patch_size, patch_size], "source_dtype": arr.dtype.str,
                            "rank_frontier": rank_rows})
            print(f"[W16.0-LR] {name}: patch={patch_size}x{patch_size}; tested ranks={list(ranks)}", flush=True)
    return {
        "ok": True,
        "stage": "W16.0_LOW_RANK_APPROXIMATION_PROBE",
        "source": str(source_path),
        "patch_size": patch_size,
        "ranks": list(ranks),
        "tensor_count": len(results),
        "results": results,
        "warning": "This is a lossy patch-level storage/error probe only. It does not establish model perplexity or generation quality.",
    }


def _main_with_probe(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="RFS W16.0 recursive lossless codec and low-rank probe")
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--source", required=True)
    enc.add_argument("--output", required=True)
    enc.add_argument("--report", required=True)
    enc.add_argument("--leaf-mib", type=int, default=1)
    enc.add_argument("--level", type=int, default=6)
    enc.add_argument("--overwrite", action="store_true")
    ver = sub.add_parser("verify")
    ver.add_argument("--archive", required=True)
    ver.add_argument("--source", required=True)
    ver.add_argument("--report", required=True)
    lr = sub.add_parser("lowrank")
    lr.add_argument("--source", required=True)
    lr.add_argument("--report", required=True)
    lr.add_argument("--patch-size", type=int, default=256)
    args = parser.parse_args(argv)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    if args.command == "encode":
        result = encode_safetensors_sample(args.source, args.output, tensor_names=_default_sample_names(),
                                           leaf_bytes=args.leaf_mib * 1024 * 1024, level=args.level,
                                           overwrite=args.overwrite)
    elif args.command == "verify":
        result = verify_archive_against_safetensors(args.archive, args.source)
        result.update({"stage": "W16.0_RECURSIVE_ARCHIVE_SOURCE_VERIFICATION", "archive": args.archive, "source": args.source})
    else:
        result = lowrank_patch_probe(args.source, patch_size=args.patch_size)
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


# The extended W16.0 CLI replaces the initial minimal entry point.
if __name__ == "__main__":
    raise SystemExit(_main_with_probe())
