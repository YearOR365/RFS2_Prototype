"""CPU streaming inference primitives for RFS2 Family archives.

This is an experimental MVP: it streams row-aligned (or row-reassembled)
weight blocks from an RFS2 Family archive and performs PyTorch linear
projections without materializing the full weight matrix.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator

from .family import iter_family_tensor_chunks
from .reader import RFS2Reader


def _torch_dtype_map(torch: Any) -> dict[str, Any]:
    return {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }


def get_family_tensor_descriptor(archive_path: str, tensor_name: str) -> dict[str, Any]:
    """Return the logical tensor descriptor from the family manifest."""
    with RFS2Reader(archive_path) as reader:
        model = reader.manifest.get("model", {})
        if model.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Archive is not an RFS2 family archive")
        pairs = model.get("tensor_pairs")
        if not isinstance(pairs, list):
            raise ValueError("Family manifest is missing tensor_pairs")
        matches = [item for item in pairs if item.get("logical_name") == tensor_name]
        if len(matches) != 1:
            if not matches:
                raise KeyError(f"Unknown family tensor: {tensor_name}")
            raise ValueError(f"Duplicate family tensor entry: {tensor_name}")
        item = matches[0]
        return {
            "name": tensor_name,
            "dtype": item["dtype"],
            "shape": list(item["shape"]),
            "nbytes": int(item["nbytes"]),
        }


def stream_linear_from_chunks(
    chunks: Iterable[bytes],
    *,
    shape: list[int] | tuple[int, ...],
    dtype: str,
    inputs: Any,
    bias: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Compute F.linear(inputs, weight, bias) from a streamed 2-D weight.

    Weight rows are decoded and consumed a chunk at a time. If an RFS2 chunk
    boundary splits a row, the incomplete row is held in a small carry buffer.
    The full weight matrix is never assembled in memory.

    The CPU projection is calculated in FP32 for consistent operation on
    common Windows CPUs. The stored source dtype is preserved in the archive;
    this is a runtime compute choice, not a rewrite of stored weights.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("RFS2 CPU runtime requires PyTorch") from exc

    dims = [int(x) for x in shape]
    if len(dims) != 2 or dims[0] <= 0 or dims[1] <= 0:
        raise ValueError(f"Linear weight must have a positive 2-D shape, got {dims}")
    out_features, in_features = dims
    dtype_name = str(dtype).upper()
    dtype_map = _torch_dtype_map(torch)
    if dtype_name not in dtype_map:
        raise ValueError(f"CPU streaming linear does not support dtype {dtype_name}")

    if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
        raise ValueError("inputs must be a 2-D PyTorch tensor [batch, in_features]")
    if int(inputs.shape[1]) != in_features:
        raise ValueError(
            f"Input width {int(inputs.shape[1])} does not match weight width {in_features}"
        )
    x = inputs.detach().to(device="cpu", dtype=torch.float32).contiguous()

    b = None
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or list(bias.shape) != [out_features]:
            raise ValueError(f"bias must have shape [{out_features}]")
        b = bias.detach().to(device="cpu", dtype=torch.float32).contiguous()

    itemsize = {
        "F16": 2,
        "BF16": 2,
        "F32": 4,
        "F64": 8,
    }[dtype_name]
    row_bytes = in_features * itemsize
    carry = bytearray()
    # Allocate the required result once. Accumulating one output tensor per
    # input block and torch.cat'ing them later temporarily doubled result RAM.
    output = torch.empty(
        (int(x.shape[0]), out_features), dtype=torch.float32, device="cpu"
    )
    rows_done = 0
    chunks_seen = 0
    max_input_chunk_bytes = 0
    max_weight_block_bytes = 0

    for block in chunks:
        if not isinstance(block, (bytes, bytearray, memoryview)):
            raise TypeError("Weight stream must yield bytes-like blocks")
        block_len = len(block)
        if block_len == 0:
            continue
        chunks_seen += 1
        max_input_chunk_bytes = max(max_input_chunk_bytes, block_len)
        carry.extend(block)
        complete_bytes = (len(carry) // row_bytes) * row_bytes
        if not complete_bytes:
            continue

        rows = complete_bytes // row_bytes
        if rows_done + rows > out_features:
            raise ValueError("Weight stream contains more rows than declared shape")
        view = memoryview(carry)[:complete_bytes]
        # Clone makes the compute tensor independent before the bytearray is
        # shortened for the next chunk. The temporary remains bounded by one
        # complete row block, plus at most one row in carry.
        raw_weight = torch.frombuffer(view, dtype=dtype_map[dtype_name])
        weight = raw_weight.reshape(rows, in_features).to(dtype=torch.float32).clone()
        del raw_weight
        del view
        del carry[:complete_bytes]

        block_bias = b[rows_done : rows_done + rows] if b is not None else None
        block_output = F.linear(x, weight, block_bias)
        output[:, rows_done : rows_done + rows].copy_(block_output)
        rows_done += rows
        del block_output
        max_weight_block_bytes = max(max_weight_block_bytes, complete_bytes)
        del weight

    # Exhausting the iterator is important: family iterator checks whole tensor
    # SHA-256 only when fully consumed.
    if carry:
        raise ValueError(
            f"Weight stream ended with {len(carry)} trailing bytes; row size is {row_bytes}"
        )
    if rows_done != out_features:
        raise ValueError(
            f"Weight stream supplied {rows_done} rows, expected {out_features}"
        )
    expected_shape = (int(x.shape[0]), out_features)
    if tuple(output.shape) != expected_shape:
        raise RuntimeError(f"Runtime output shape {tuple(output.shape)} != {expected_shape}")
    return output, {
        "chunks_consumed": chunks_seen,
        "rows_processed": rows_done,
        "max_input_chunk_bytes": max_input_chunk_bytes,
        "max_weight_block_bytes": max_weight_block_bytes,
        "full_weight_materialized": False,
        "compute_dtype": "F32",
        "stored_dtype": dtype_name,
    }


def stream_family_linear(
    archive_path: str,
    version: str,
    weight_name: str,
    inputs: Any,
    *,
    bias_name: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Compute a linear projection directly from a selected family version."""
    import torch

    weight_desc = get_family_tensor_descriptor(archive_path, weight_name)
    if len(weight_desc["shape"]) != 2:
        raise ValueError(f"Weight tensor is not a matrix: {weight_name}")

    bias = None
    if bias_name is not None:
        bias_desc = get_family_tensor_descriptor(archive_path, bias_name)
        if bias_desc["shape"] != [weight_desc["shape"][0]]:
            raise ValueError(
                f"Bias {bias_name} shape {bias_desc['shape']} is incompatible with {weight_name}"
            )
        if bias_desc["dtype"] not in _torch_dtype_map(torch):
            raise ValueError(f"Unsupported bias dtype: {bias_desc['dtype']}")
        bias_raw = bytearray()
        for block in iter_family_tensor_chunks(archive_path, bias_name, version):
            bias_raw.extend(block)
        bias = torch.frombuffer(bias_raw, dtype=_torch_dtype_map(torch)[bias_desc["dtype"]]).clone()
        del bias_raw

    output, stream_stats = stream_linear_from_chunks(
        iter_family_tensor_chunks(archive_path, weight_name, version),
        shape=weight_desc["shape"],
        dtype=weight_desc["dtype"],
        inputs=inputs,
        bias=bias,
    )
    return output, {
        "ok": True,
        "archive": str(archive_path),
        "version": version,
        "weight": weight_desc,
        "bias": bias_name,
        **stream_stats,
    }
