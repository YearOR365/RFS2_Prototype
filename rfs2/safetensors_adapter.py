"""Streaming import from Safetensors into RFS2 and raw tensor extraction."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from itertools import product
from math import prod
from pathlib import Path
from typing import Any, Iterator

from .format import DTYPE_SIZES, canonical_json_bytes
from .reader import RFS2Reader
from .writer import RFS2Writer


SUPPORTED_SAFETENSORS_DTYPES = set(DTYPE_SIZES)


def _torch_tensor_to_bytes(tensor: Any) -> bytes:
    """Return exact contiguous tensor storage bytes, including BF16 support."""
    import torch  # Optional dependency; imported only when this adapter is used.

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Safetensors slice did not return a PyTorch tensor")
    value = tensor.detach().to(device="cpu").contiguous().reshape(-1)
    # Viewing as uint8 avoids NumPy's lack of native bfloat16 support and keeps
    # all bit patterns, including NaN/-Inf payloads, unchanged.
    return value.view(torch.uint8).numpy().tobytes(order="C")


def _iter_tensor_blocks(
    safe_file: Any,
    name: str,
    tensor_slice: Any,
    shape: list[int],
    dtype: str,
    max_chunk_bytes: int,
) -> Iterator[bytes]:
    """Yield row-major contiguous tiles whose size is bounded by the chunk budget."""
    itemsize = DTYPE_SIZES[dtype]
    if max_chunk_bytes < itemsize:
        raise ValueError(
            f"max_chunk_bytes={max_chunk_bytes} is smaller than one {dtype} element"
        )
    if not shape:
        yield _torch_tensor_to_bytes(safe_file.get_tensor(name))
        return
    if any(dim == 0 for dim in shape):
        return

    # Find the earliest axis whose complete trailing suffix fits in one chunk.
    # Split that axis into slices and enumerate all preceding coordinates.
    # This preserves C-order byte layout while also handling a single row that
    # would itself exceed max_chunk_bytes.
    axis = len(shape) - 1
    for candidate_axis in range(len(shape)):
        trailing_elements = prod(shape[candidate_axis + 1 :])
        if trailing_elements * itemsize <= max_chunk_bytes:
            axis = candidate_axis
            break

    trailing_elements = prod(shape[axis + 1 :])
    trailing_bytes = trailing_elements * itemsize
    elements_per_chunk = max(1, max_chunk_bytes // max(1, trailing_bytes))
    prefix_shape = shape[:axis]
    prefix_indices = (
        product(*(range(dim) for dim in prefix_shape))
        if prefix_shape
        else [()]
    )
    trailing_slices = tuple(slice(None) for _ in shape[axis + 1 :])

    for prefix_index in prefix_indices:
        prefix_slices = tuple(
            slice(index, index + 1) for index in prefix_index
        )
        for start in range(0, shape[axis], elements_per_chunk):
            stop = min(shape[axis], start + elements_per_chunk)
            index = prefix_slices + (slice(start, stop),) + trailing_slices
            yield _torch_tensor_to_bytes(tensor_slice[index])


def import_safetensors_to_rfs2(
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    max_chunk_bytes: int = 4 * 1024 * 1024,
    codec: str = "deflate",
    deflate_level: int = 6,
    overwrite: bool = False,
    model_metadata: dict[str, Any] | None = None,
) -> Path:
    """Stream a Safetensors checkpoint into RFS2 without loading it all at once.

    Original source file is opened read-only. Existing output is not replaced
    unless ``overwrite=True``. Source slices are emitted as row-major contiguous
    tiles bounded by max_chunk_bytes (at least one tensor element).
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "Safetensors adapter requires the 'safetensors' package. "
            "Install it in the active Python environment."
        ) from exc

    source = Path(source_path)
    output = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Safetensors source not found: {source}")
    if source.resolve() == output.resolve():
        raise ValueError("Source and output paths must be different")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists and will not be overwritten: {output}. "
            "Use --force only when replacement is intentional."
        )
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")
    if model_metadata is None:
        model_metadata = {}
    if not isinstance(model_metadata, dict):
        raise TypeError("model_metadata must be a dictionary")

    source_size = source.stat().st_size
    with safe_open(str(source), framework="pt", device="cpu") as safe_file:
        source_meta = safe_file.metadata() or {}
        model_info = {
            "source_format": "safetensors",
            "source_file_name": source.name,
            "source_file_bytes": source_size,
            "safetensors_metadata": source_meta,
            **model_metadata,
        }
        names = list(safe_file.keys())
        with RFS2Writer(
            output,
            model_metadata=model_info,
            max_chunk_bytes=max_chunk_bytes,
            deflate_level=deflate_level,
        ) as writer:
            for name in names:
                tensor_slice = safe_file.get_slice(name)
                raw_dtype = str(tensor_slice.get_dtype()).upper()
                if raw_dtype not in SUPPORTED_SAFETENSORS_DTYPES:
                    raise ValueError(
                        f"Tensor {name!r} has unsupported Safetensors dtype "
                        f"{raw_dtype!r}; RFS2 currently supports: "
                        f"{', '.join(sorted(SUPPORTED_SAFETENSORS_DTYPES))}"
                    )
                shape = [int(x) for x in tensor_slice.get_shape()]
                blocks = _iter_tensor_blocks(
                    safe_file,
                    name,
                    tensor_slice,
                    shape,
                    raw_dtype,
                    max_chunk_bytes,
                )
                writer.add_tensor_stream(
                    name,
                    blocks,
                    dtype=raw_dtype,
                    shape=shape,
                    codec=codec,
                )
            writer.finalize()
    return output


def extract_tensor_to_raw(
    archive_path: str | os.PathLike[str],
    tensor_name: str,
    output_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Extract one RFS2 tensor as raw bytes and write a JSON descriptor sidecar."""
    output = Path(output_path)
    sidecar = output.with_name(output.name + ".json")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    if sidecar.exists() and not overwrite:
        raise FileExistsError(f"Metadata sidecar already exists: {sidecar}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar.parent.mkdir(parents=True, exist_ok=True)

    with RFS2Reader(archive_path) as reader:
        try:
            descriptor = reader.tensors[tensor_name]
        except KeyError as exc:
            raise KeyError(f"Tensor not found in RFS2 archive: {tensor_name}") from exc
        fd, temp_raw_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent)
        )
        temp_raw = Path(temp_raw_name)
        fd_meta, temp_meta_name = tempfile.mkstemp(
            prefix=f".{sidecar.name}.", suffix=".tmp", dir=str(sidecar.parent)
        )
        temp_meta = Path(temp_meta_name)
        written = 0
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as raw_out:
                for block in reader.iter_tensor_chunks(tensor_name):
                    raw_out.write(block)
                    digest.update(block)
                    written += len(block)
                if written != descriptor["nbytes"]:
                    raise ValueError("Extracted tensor byte count does not match manifest")
                expected_hash = descriptor.get("raw_sha256")
                if expected_hash is not None and digest.hexdigest() != expected_hash:
                    raise ValueError("Extracted tensor SHA-256 does not match manifest")
                raw_out.flush()
                os.fsync(raw_out.fileno())
            metadata_bytes = canonical_json_bytes(
                {
                    "name": tensor_name,
                    "dtype": descriptor["dtype"],
                    "shape": descriptor["shape"],
                    "nbytes": descriptor["nbytes"],
                    "format": "RFS2 raw tensor payload; little-endian",
                }
            )
            with os.fdopen(fd_meta, "wb") as meta_out:
                meta_out.write(metadata_bytes)
                meta_out.flush()
                os.fsync(meta_out.fileno())
            os.replace(temp_raw, output)
            os.replace(temp_meta, sidecar)
        except Exception:
            for temp in (temp_raw, temp_meta):
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
    return output, sidecar


def compare_safetensors_with_rfs2(
    source_path: str | os.PathLike[str], archive_path: str | os.PathLike[str]
) -> dict[str, Any]:
    """Verify tensor-by-tensor lossless equivalence against a Safetensors source.

    This checks source names/dtypes/shapes and SHA-256 of every source tensor
    against the RFS2 manifest, then fully decodes and verifies all RFS2 chunks
    and reconstructed tensor hashes. No whole-model tensor collection is held.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "Safetensors comparison requires the 'safetensors' package."
        ) from exc

    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"Safetensors source not found: {source}")

    tensor_results: list[dict[str, Any]] = []
    with safe_open(str(source), framework="pt", device="cpu") as safe_file, RFS2Reader(
        archive_path
    ) as reader:
        source_names = set(safe_file.keys())
        archive_names = set(reader.tensors)
        missing = sorted(source_names - archive_names)
        extra = sorted(archive_names - source_names)
        if missing or extra:
            raise ValueError(
                f"Tensor name set mismatch: missing_in_RFS2={missing[:10]}, "
                f"extra_in_RFS2={extra[:10]}"
            )

        # First confirm that every stored chunk decodes and every tensor's
        # reconstructed byte stream matches its manifest hash.
        archive_report = reader.verify_all()

        for name in safe_file.keys():
            tensor_slice = safe_file.get_slice(name)
            dtype = str(tensor_slice.get_dtype()).upper()
            shape = [int(x) for x in tensor_slice.get_shape()]
            descriptor = reader.tensors[name]
            if dtype != descriptor["dtype"] or shape != descriptor["shape"]:
                raise ValueError(
                    f"Tensor metadata mismatch for {name}: source={dtype}{shape}, "
                    f"RFS2={descriptor['dtype']}{descriptor['shape']}"
                )
            expected_hash = descriptor.get("raw_sha256")
            if expected_hash is None:
                raise ValueError(
                    f"Tensor {name} has no raw_sha256 in its manifest; "
                    "re-import with the current W15.1 writer"
                )
            source_digest = hashlib.sha256()
            source_bytes = 0
            for block in _iter_tensor_blocks(
                safe_file, name, tensor_slice, shape, dtype, 4 * 1024 * 1024
            ):
                source_digest.update(block)
                source_bytes += len(block)
            source_hash = source_digest.hexdigest()
            if source_bytes != descriptor["nbytes"] or source_hash != expected_hash:
                raise ValueError(
                    f"Tensor content mismatch for {name}: source_sha256={source_hash}, "
                    f"RFS2_sha256={expected_hash}"
                )
            tensor_results.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "nbytes": source_bytes,
                    "sha256_match": True,
                }
            )

    return {
        "ok": True,
        "mode": "lossless_tensor_by_tensor_sha256",
        "tensor_count": len(tensor_results),
        "all_tensor_hashes_match": True,
        "archive_verify": archive_report,
        "tensors": tensor_results,
    }
