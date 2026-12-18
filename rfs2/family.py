"""Lossless RFS2 family archive: one shared base plus bitwise-XOR deltas.

This first family implementation is deliberately lossless and dtype-agnostic.
It does not subtract floating-point values: XOR preserves every original bit,
including NaN/Inf payloads and integer/bool buffers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from .format import DTYPE_SIZES
from .reader import RFS2Reader
from .safetensors_adapter import _iter_tensor_blocks
from .writer import RFS2Writer


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("RFS2 Family XOR operations require numpy.") from exc
    return np


def _require_safetensors():
    np = _require_numpy()
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "RFS2 Family building/comparison requires the 'safetensors' package."
        ) from exc
    return np, safe_open


def _validate_version_label(label: str) -> str:
    if not isinstance(label, str) or not label:
        raise ValueError("Version labels must be non-empty strings")
    if len(label) > 80 or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for ch in label):
        raise ValueError("Version label may contain only letters, digits, dot, underscore and hyphen (max 80 chars)")
    return label


def _xor_block(np: Any, left: bytes, right: bytes) -> bytes:
    if len(left) != len(right):
        raise ValueError(f"Cannot XOR blocks with different sizes: {len(left)} != {len(right)}")
    a = np.frombuffer(left, dtype=np.uint8)
    b = np.frombuffer(right, dtype=np.uint8)
    return np.bitwise_xor(a, b).tobytes()


def _iter_xor_blocks(
    np: Any,
    left_blocks: Iterator[bytes],
    right_blocks: Iterator[bytes],
    *,
    expected_bytes: int,
    base_digest: Any,
    target_digest: Any,
    delta_digest: Any,
) -> Iterator[bytes]:
    """XOR two identically chunked Safetensors streams and hash both inputs."""
    left_total = 0
    right_total = 0
    while True:
        left = next(left_blocks, None)
        right = next(right_blocks, None)
        if left is None and right is None:
            break
        if left is None or right is None:
            raise ValueError("Base and target streams produced a different number of blocks")
        if len(left) != len(right):
            raise ValueError(
                f"Base and target stream block sizes differ: {len(left)} != {len(right)}"
            )
        base_digest.update(left)
        target_digest.update(right)
        delta = _xor_block(np, left, right)
        delta_digest.update(delta)
        left_total += len(left)
        right_total += len(right)
        yield delta
    if left_total != expected_bytes or right_total != expected_bytes:
        raise ValueError(
            f"Family tensor stream size mismatch: base={left_total}, target={right_total}, expected={expected_bytes}"
        )


def _tensor_schema(safe_file: Any) -> dict[str, tuple[str, list[int]]]:
    result: dict[str, tuple[str, list[int]]] = {}
    for name in safe_file.keys():
        tensor_slice = safe_file.get_slice(name)
        dtype = str(tensor_slice.get_dtype()).upper()
        shape = [int(x) for x in tensor_slice.get_shape()]
        if dtype not in DTYPE_SIZES:
            raise ValueError(f"Unsupported Safetensors dtype {dtype!r} in tensor {name!r}")
        result[name] = (dtype, shape)
    return result


def build_family_from_safetensors(
    base_source_path: str | Path,
    target_source_path: str | Path,
    output_path: str | Path,
    *,
    base_version: str = "base",
    target_version: str = "target",
    max_chunk_bytes: int = 4 *  1024 * 1024,
    deflate_level: int = 6,
    overwrite: bool = False,
    architecture: str = "unknown",
) -> dict[str, Any]:
    """Create a self-contained family archive with base tensors + XOR deltas.

    Inputs are opened read-only. Same tensor names, dtypes and shapes are
    required for every tensor. A future format revision can add fallback
    storage for changed schemas; W15.2 intentionally rejects those cases.
    """
    np, safe_open = _require_safetensors()
    base_path = Path(base_source_path)
    target_path = Path(target_source_path)
    output = Path(output_path)
    if not base_path.is_file() or not target_path.is_file():
        raise FileNotFoundError("Both base and target Safetensors source files must exist")
    if base_path.resolve() == target_path.resolve():
        raise ValueError("Base and target sources must be different files")
    if output.resolve() in (base_path.resolve(), target_path.resolve()):
        raise ValueError("Family output path must not point to either source file")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Family output already exists: {output}")
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")
    if not 0 <= deflate_level <= 9:
        raise ValueError("deflate_level must be from 0 to 9")
    base_version = _validate_version_label(base_version)
    target_version = _validate_version_label(target_version)
    if base_version == target_version:
        raise ValueError("Base and target version labels must differ")

    output.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(str(base_path), framework="pt", device="cpu") as base_file, safe_open(
        str(target_path), framework="pt", device="cpu"
    ) as target_file:
        base_schema = _tensor_schema(base_file)
        target_schema = _tensor_schema(target_file)
        base_names = set(base_schema)
        target_names = set(target_schema)
        if base_names != target_names:
            missing = sorted(base_names - target_names)
            extra = sorted(target_names - base_names)
            raise ValueError(
                f"Tensor-name schema mismatch; missing in target={missing[:10]}, extra in target={extra[:10]}"
            )
        schema_mismatch = [
            name for name in sorted(base_names) if base_schema[name] != target_schema[name]
        ]
        if schema_mismatch:
            raise ValueError(
                "Tensor dtype/shape mismatch (first 10): " + ", ".join(schema_mismatch[:10])
            )

        names = sorted(base_names)
        pairs: list[dict[str, Any]] = []
        total_raw_bytes = 0
        total_delta_bytes = 0
        total_elements = 0

        family_metadata = {
            "family_format": "RFS2-FAMILY-XOR",
            "family_version": 1,
            "architecture": architecture,
            "base_version": base_version,
            "target_version": target_version,
            "delta_encoding": "bytewise_xor",
            "reconstruction": "target_tensor_bytes = base_tensor_bytes XOR delta_tensor_bytes",
            "source_files": {
                "base": {"name": base_path.name, "bytes": base_path.stat().st_size},
                "target": {"name": target_path.name, "bytes": target_path.stat().st_size},
            },
            "tensor_count": len(names),
        }

        with RFS2Writer(
            output,
            model_metadata=family_metadata,
            max_chunk_bytes=max_chunk_bytes,
            deflate_level=deflate_level,
        ) as writer:
            for index, name in enumerate(names, start=1):
                dtype, shape = base_schema[name]
                itemsize = DTYPE_SIZES[dtype]
                numel = 1
                for dim in shape:
                    numel *= dim
                expected_bytes = numel * itemsize
                total_elements += numel
                total_raw_bytes += expected_bytes

                base_slice = base_file.get_slice(name)
                base_store_digest = hashlib.sha256()

                def base_hashed_blocks(
                    safe_file=base_file,
                    tensor_name=name,
                    tensor_slice=base_slice,
                    tensor_shape=shape,
                    tensor_dtype=dtype,
                    digest=base_store_digest,
                ) -> Iterator[bytes]:
                    for block in _iter_tensor_blocks(
                        safe_file, tensor_name, tensor_slice, tensor_shape, tensor_dtype, max_chunk_bytes
                    ):
                        digest.update(block)
                        yield block

                base_tensor_name = f"__rfs2_family__/base/{base_version}/{name}"
                delta_tensor_name = f"__rfs2_family__/xor/{base_version}_to_{target_version}/{name}"
                writer.add_tensor_stream(
                    base_tensor_name,
                    base_hashed_blocks(),
                    dtype=dtype,
                    shape=shape,
                    codec="deflate",
                    metadata={"family_role": "base", "logical_name": name, "version": base_version},
                )

                target_slice = target_file.get_slice(name)
                target_digest = hashlib.sha256()
                base_xor_digest = hashlib.sha256()
                delta_digest = hashlib.sha256()
                base_xor_slice = base_file.get_slice(name)
                left_iter = iter(
                    _iter_tensor_blocks(
                        base_file, name, base_xor_slice, shape, dtype, max_chunk_bytes
                    )
                )
                right_iter = iter(
                    _iter_tensor_blocks(
                        target_file, name, target_slice, shape, dtype, max_chunk_bytes
                    )
                )
                delta_blocks = _iter_xor_blocks(
                    np,
                    left_iter,
                    right_iter,
                    expected_bytes=expected_bytes,
                    base_digest=base_xor_digest,
                    target_digest=target_digest,
                    delta_digest=delta_digest,
                )
                writer.add_tensor_stream(
                    delta_tensor_name,
                    delta_blocks,
                    dtype=dtype,
                    shape=shape,
                    codec="deflate",
                    metadata={
                        "family_role": "xor_delta",
                        "logical_name": name,
                        "base_version": base_version,
                        "target_version": target_version,
                    },
                )
                # The first base pass and the base pass used for XOR must match.
                if base_xor_digest.hexdigest() != base_store_digest.hexdigest():
                    raise ValueError(f"Base source changed while importing tensor {name!r}")
                delta_sha = delta_digest.hexdigest()
                pair = {
                    "logical_name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "nbytes": expected_bytes,
                    "base_tensor": base_tensor_name,
                    "delta_tensor": delta_tensor_name,
                    "base_sha256": base_store_digest.hexdigest(),
                    "target_sha256": target_digest.hexdigest(),
                    "delta_sha256": delta_sha,
                }
                pairs.append(pair)
                total_delta_bytes += expected_bytes
                if index % 20 == 0 or index == len(names):
                    print(f"Family import: {index}/{len(names)} tensors", flush=True)

            # These references make the logical family relationship explicit;
            # physical tensor descriptors remain in the standard RFS2 manifest.
            writer.model_metadata["tensor_pairs"] = pairs
            writer.model_metadata["total_base_raw_bytes"] = total_raw_bytes
            writer.model_metadata["total_delta_raw_bytes"] = total_delta_bytes
            writer.finalize()

    return verify_family_archive(output)


def verify_family_archive(archive_path: str | Path) -> dict[str, Any]:
    """Verify container integrity and reconstruct the target hash for each tensor."""
    np = _require_numpy()
    with RFS2Reader(archive_path) as reader:
        model = reader.manifest.get("model", {})
        if model.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Archive is not an RFS2-FAMILY-XOR container")
        if model.get("delta_encoding") != "bytewise_xor":
            raise ValueError("Unsupported family delta encoding")
        if not model.get("base_version") or not model.get("target_version") or model.get("base_version") == model.get("target_version"):
            raise ValueError("Family version labels are missing or invalid")
        pairs = model.get("tensor_pairs")
        if not isinstance(pairs, list):
            raise ValueError("Family manifest is missing tensor_pairs")
        reader.verify_integrity()
        expected_names: set[str] = set()
        seen_physical_names: set[str] = set()
        seen_logical_names: set[str] = set()
        total_decoded = 0
        for pair in pairs:
            logical_name = pair.get("logical_name")
            if not isinstance(logical_name, str) or not logical_name or logical_name in seen_logical_names:
                raise ValueError("Family manifest contains an invalid or duplicate logical tensor name")
            seen_logical_names.add(logical_name)
            base_name = pair["base_tensor"]
            delta_name = pair["delta_tensor"]
            if base_name == delta_name or base_name in seen_physical_names or delta_name in seen_physical_names:
                raise ValueError(f"Family manifest reuses a physical tensor for {logical_name}")
            seen_physical_names.update((base_name, delta_name))
            expected_names.update((base_name, delta_name))
            if base_name not in reader.tensors or delta_name not in reader.tensors:
                raise ValueError(f"Family pair is missing a physical tensor: {pair.get('logical_name')}")
            base_desc = reader.tensors[base_name]
            delta_desc = reader.tensors[delta_name]
            for key in ("dtype", "shape", "nbytes"):
                if base_desc[key] != pair[key] or delta_desc[key] != pair[key]:
                    raise ValueError(f"Family metadata mismatch for {pair['logical_name']} ({key})")
            if base_desc.get("raw_sha256") != pair["base_sha256"]:
                raise ValueError(f"Base descriptor hash mismatch for {pair['logical_name']}")
            if delta_desc.get("raw_sha256") != pair["delta_sha256"]:
                raise ValueError(f"Delta descriptor hash mismatch for {pair['logical_name']}")
            base_chunks = iter(reader.iter_tensor_chunks(base_name))
            delta_chunks = iter(reader.iter_tensor_chunks(delta_name))
            base_digest = hashlib.sha256()
            delta_digest = hashlib.sha256()
            target_digest = hashlib.sha256()
            total = 0
            while True:
                base_block = next(base_chunks, None)
                delta_block = next(delta_chunks, None)
                if base_block is None and delta_block is None:
                    break
                if base_block is None or delta_block is None or len(base_block) != len(delta_block):
                    raise ValueError(f"Base/delta chunk layout mismatch for {pair['logical_name']}")
                reconstructed = _xor_block(np, base_block, delta_block)
                base_digest.update(base_block)
                delta_digest.update(delta_block)
                target_digest.update(reconstructed)
                total += len(reconstructed)
            if total != pair["nbytes"]:
                raise ValueError(f"Reconstructed byte count mismatch for {pair['logical_name']}")
            if base_digest.hexdigest() != pair["base_sha256"]:
                raise ValueError(f"Base SHA-256 mismatch for {pair['logical_name']}")
            if delta_digest.hexdigest() != pair["delta_sha256"]:
                raise ValueError(f"Delta SHA-256 mismatch for {pair['logical_name']}")
            if target_digest.hexdigest() != pair["target_sha256"]:
                raise ValueError(f"Reconstructed target SHA-256 mismatch for {pair['logical_name']}")
            total_decoded += total * 2
        if set(reader.tensors) != expected_names:
            raise ValueError("Family archive contains unreferenced or duplicate physical tensors")
        referenced_chunks = {
            chunk_id
            for tensor in reader.tensors.values()
            for chunk_id in tensor["chunks"]
        }
        if referenced_chunks != set(reader.chunks):
            raise ValueError("Family archive contains unreferenced chunks")
        return {
            "ok": True,
            "mode": "lossless_shared_base_plus_xor_delta",
            "tensor_pair_count": len(pairs),
            "physical_tensor_count": len(reader.tensors),
            "chunk_count": len(reader.chunks),
            "all_base_and_target_hashes_verified": True,
            "decoded_physical_tensor_bytes": total_decoded,
            "container_bytes": Path(archive_path).stat().st_size,
            "family_metadata": {
                "base_version": model.get("base_version"),
                "target_version": model.get("target_version"),
                "delta_encoding": model.get("delta_encoding"),
            },
        }


def verify_family_against_safetensors(
    base_source_path: str | Path,
    target_source_path: str | Path,
    archive_path: str | Path,
) -> dict[str, Any]:
    """Verify both original checkpoints' per-tensor hashes against family metadata."""
    _, safe_open = _require_safetensors()
    base_path = Path(base_source_path)
    target_path = Path(target_source_path)
    with RFS2Reader(archive_path) as reader:
        archive_report = verify_family_archive(archive_path)
        model = reader.manifest["model"]
        pairs = model["tensor_pairs"]
        by_name = {item["logical_name"]: item for item in pairs}
        with safe_open(str(base_path), framework="pt", device="cpu") as base_file, safe_open(
            str(target_path), framework="pt", device="cpu"
        ) as target_file:
            base_schema = _tensor_schema(base_file)
            target_schema = _tensor_schema(target_file)
            if set(base_schema) != set(by_name) or set(target_schema) != set(by_name):
                raise ValueError("Source tensor names do not match RFS2 Family manifest")
            checked = 0
            for name in sorted(by_name):
                pair = by_name[name]
                if base_schema[name] != target_schema[name] or base_schema[name] != (pair["dtype"], pair["shape"]):
                    raise ValueError(f"Source tensor schema mismatch for {name}")
                source_digests = []
                for safe_file in (base_file, target_file):
                    tensor_slice = safe_file.get_slice(name)
                    digest = hashlib.sha256()
                    total = 0
                    for block in _iter_tensor_blocks(
                        safe_file,
                        name,
                        tensor_slice,
                        pair["shape"],
                        pair["dtype"],
                        4 * 1024 * 1024,
                    ):
                        digest.update(block)
                        total += len(block)
                    if total != pair["nbytes"]:
                        raise ValueError(f"Source byte count mismatch for {name}")
                    source_digests.append(digest.hexdigest())
                if source_digests[0] != pair["base_sha256"]:
                    raise ValueError(f"Base source SHA-256 mismatch for {name}")
                if source_digests[1] != pair["target_sha256"]:
                    raise ValueError(f"Target source SHA-256 mismatch for {name}")
                checked += 1
    return {
        "ok": True,
        "mode": "family_archive_and_both_source_checkpoints_verified",
        "tensor_count": checked,
        "all_source_tensor_hashes_match": True,
        "family_archive": archive_report,
    }


def extract_family_tensor_bytes(
    archive_path: str | Path,
    logical_name: str,
    version: str,
) -> tuple[dict[str, Any], bytes]:
    """Return exact raw bytes for one logical tensor at base or target version."""
    with RFS2Reader(archive_path) as reader:
        model = reader.manifest.get("model", {})
        if model.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Archive is not an RFS2 family archive")
        pairs = {item["logical_name"]: item for item in model.get("tensor_pairs", [])}
        if logical_name not in pairs:
            raise KeyError(f"Unknown logical family tensor: {logical_name}")
        pair = pairs[logical_name]
        if version == model.get("base_version"):
            raw = reader.read_tensor(pair["base_tensor"])
        elif version == model.get("target_version"):
            base_raw = reader.read_tensor(pair["base_tensor"])
            delta_raw = reader.read_tensor(pair["delta_tensor"])
            if len(base_raw) != len(delta_raw):
                raise ValueError("Base/delta payload length mismatch")
            np = _require_numpy()
            raw = _xor_block(np, base_raw, delta_raw)
        else:
            raise ValueError(
                f"Unknown family version {version!r}; expected {model.get('base_version')!r} or {model.get('target_version')!r}"
            )
        expected = pair["base_sha256"] if version == model.get("base_version") else pair["target_sha256"]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Extracted tensor hash mismatch for {logical_name}")
        descriptor = {
            "name": logical_name,
            "dtype": pair["dtype"],
            "shape": pair["shape"],
            "nbytes": pair["nbytes"],
            "version": version,
            "sha256": expected,
        }
        return descriptor, raw


def iter_family_tensor_chunks_from_reader(
    reader: RFS2Reader,
    logical_name: str,
    version: str,
) -> Iterator[bytes]:
    """Stream one tensor using an already-open RFS2Reader.

    Reusing one reader avoids reparsing the complete family manifest and chunk
    index for every tensor. The reader must remain open until iteration ends.
    Full tensor SHA-256 checks are still performed when the iterator is exhausted.
    """
    np = _require_numpy()
    model = reader.manifest.get("model", {})
    if model.get("family_format") != "RFS2-FAMILY-XOR":
        raise ValueError("Archive is not an RFS2 family archive")
    if model.get("delta_encoding") != "bytewise_xor":
        raise ValueError("Unsupported family delta encoding")
    pairs = model.get("tensor_pairs")
    if not isinstance(pairs, list):
        raise ValueError("Family manifest is missing tensor_pairs")
    matching = [item for item in pairs if item.get("logical_name") == logical_name]
    if len(matching) != 1:
        if not matching:
            raise KeyError(f"Unknown logical family tensor: {logical_name}")
        raise ValueError(f"Duplicate family tensor entry: {logical_name}")
    pair = matching[0]

    base_version = model.get("base_version")
    target_version = model.get("target_version")
    if version not in (base_version, target_version):
        raise ValueError(
            f"Unknown family version {version!r}; expected {base_version!r} or {target_version!r}"
        )

    base_name = pair.get("base_tensor")
    delta_name = pair.get("delta_tensor")
    if not isinstance(base_name, str) or not isinstance(delta_name, str):
        raise ValueError(f"Family tensor {logical_name}: invalid physical tensor references")
    if base_name not in reader.tensors or delta_name not in reader.tensors:
        raise ValueError(f"Family tensor {logical_name}: physical tensor is missing")

    base_desc = reader.tensors[base_name]
    delta_desc = reader.tensors[delta_name]
    for desc in (base_desc, delta_desc):
        for key in ("dtype", "shape", "nbytes"):
            if desc.get(key) != pair.get(key):
                raise ValueError(f"Family tensor {logical_name}: {key} mismatch")
    if base_desc.get("raw_sha256") != pair.get("base_sha256"):
        raise ValueError(f"Family tensor {logical_name}: base descriptor hash mismatch")
    if delta_desc.get("raw_sha256") != pair.get("delta_sha256"):
        raise ValueError(f"Family tensor {logical_name}: delta descriptor hash mismatch")

    digest = hashlib.sha256()
    base_digest = hashlib.sha256()
    delta_digest = hashlib.sha256()
    total = 0

    if version == base_version:
        for block in reader.iter_tensor_chunks(base_name):
            digest.update(block)
            base_digest.update(block)
            total += len(block)
            yield block
        expected_hash = pair.get("base_sha256")
    else:
        base_iter = iter(reader.iter_tensor_chunks(base_name))
        delta_iter = iter(reader.iter_tensor_chunks(delta_name))
        while True:
            base_block = next(base_iter, None)
            delta_block = next(delta_iter, None)
            if base_block is None and delta_block is None:
                break
            if base_block is None or delta_block is None:
                raise ValueError(f"Family tensor {logical_name}: base/delta chunk count mismatch")
            if len(base_block) != len(delta_block):
                raise ValueError(f"Family tensor {logical_name}: base/delta chunk size mismatch")
            base_digest.update(base_block)
            delta_digest.update(delta_block)
            reconstructed = _xor_block(np, base_block, delta_block)
            digest.update(reconstructed)
            total += len(reconstructed)
            yield reconstructed
        if base_digest.hexdigest() != pair.get("base_sha256"):
            raise ValueError(f"Family tensor {logical_name}: base tensor SHA-256 mismatch")
        if delta_digest.hexdigest() != pair.get("delta_sha256"):
            raise ValueError(f"Family tensor {logical_name}: delta tensor SHA-256 mismatch")
        expected_hash = pair.get("target_sha256")

    if total != pair.get("nbytes"):
        raise ValueError(
            f"Family tensor {logical_name}: streamed {total} bytes, expected {pair.get('nbytes')}"
        )
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Family tensor {logical_name}: reconstructed SHA-256 mismatch")


def iter_family_tensor_chunks(
    archive_path: str | Path,
    logical_name: str,
    version: str,
) -> Iterator[bytes]:
    """Open an archive and stream one tensor (convenience wrapper)."""
    with RFS2Reader(archive_path) as reader:
        yield from iter_family_tensor_chunks_from_reader(reader, logical_name, version)


def check_family_stream(
    archive_path: str | Path,
    version: str,
    logical_name: str | None = None,
) -> dict[str, Any]:
    """Stream and verify one selected (or largest) tensor without materializing it."""
    with RFS2Reader(archive_path) as reader:
        model = reader.manifest.get("model", {})
        if model.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError("Archive is not an RFS2 family archive")
        pairs = model.get("tensor_pairs")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("Family archive has no tensor pairs")
        if version not in (model.get("base_version"), model.get("target_version")):
            raise ValueError(f"Unknown family version: {version}")
        if logical_name is None:
            pair = max(pairs, key=lambda item: int(item.get("nbytes", 0)))
            logical_name = pair["logical_name"]
        else:
            found = [item for item in pairs if item.get("logical_name") == logical_name]
            if len(found) != 1:
                raise KeyError(f"Unknown or duplicate logical family tensor: {logical_name}")
            pair = found[0]

        descriptor = {
            "name": logical_name,
            "version": version,
            "dtype": pair["dtype"],
            "shape": pair["shape"],
            "nbytes": pair["nbytes"],
            "expected_sha256": pair["base_sha256"] if version == model.get("base_version") else pair["target_sha256"],
        }

    total = 0
    max_block = 0
    observed = hashlib.sha256()
    chunks = 0
    for block in iter_family_tensor_chunks(archive_path, logical_name, version):
        total += len(block)
        max_block = max(max_block, len(block))
        observed.update(block)
        chunks += 1
    observed_sha = observed.hexdigest()
    if total != descriptor["nbytes"] or observed_sha != descriptor["expected_sha256"]:
        raise ValueError(f"Streamed family tensor verification failed: {logical_name}")
    return {
        "ok": True,
        "mode": "bounded_memory_family_tensor_stream",
        "tensor": descriptor,
        "decoded_bytes": total,
        "decoded_chunks": chunks,
        "max_decoded_chunk_bytes": max_block,
        "sha256": observed_sha,
        "tensor_hash_verified": True,
        "selected_tensor_chunk_hashes_and_crc32_verified": True,
        "container_body_sha256_verified": False,
        "container_body_sha256_note": "Not checked by this random-access command; full body verification requires scanning the complete archive.",
        "archive_bytes": Path(archive_path).stat().st_size,
    }
