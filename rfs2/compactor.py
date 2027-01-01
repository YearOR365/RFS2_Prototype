"""Streaming compaction for ordered RFS2 Base-to-Target family archives.

The compactor collapses a chain of pairwise RFS2-FAMILY-XOR archives into one
lossless first-Base-to-latest-Target archive. It never materializes a complete
tensor: input chunks are reblocked to a bounded I/O size and the output is
written via RFS2Writer.add_tensor_stream(). Source archives are immutable.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .family import iter_family_tensor_chunks_from_reader, verify_family_archive
from .format import DEFAULT_MAX_CHUNK_RAW_BYTES, DTYPE_SIZES
from .reader import RFS2Reader
from .writer import RFS2Writer


_DEFAULT_IO_BLOCK_BYTES = 1024 * 1024


def _sha256_file(path: Path, block_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _stat_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        int(getattr(stat, "st_dev", 0)),
        int(getattr(stat, "st_ino", 0)),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )


def _source_snapshot(path: Path) -> dict[str, Any]:
    before = _stat_identity(path)
    digest = _sha256_file(path)
    after = _stat_identity(path)
    if before != after:
        raise RuntimeError(f"Source archive changed while hashing: {path}")
    return {
        "name": path.name,
        "bytes": before[2],
        "sha256": digest,
        "_identity": before,
    }


def _assert_source_unchanged(path: Path, snapshot: dict[str, Any]) -> None:
    if _stat_identity(path) != tuple(snapshot["_identity"]):
        raise RuntimeError(f"Source archive metadata changed during compaction: {path}")
    if _sha256_file(path) != snapshot["sha256"]:
        raise RuntimeError(f"Source archive content changed during compaction: {path}")


def _validate_version_label(value: Any, field: str) -> str:
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 80
        or any(char not in allowed for char in value)
    ):
        raise ValueError(f"{field} is not a valid RFS2 family version label")
    return value


def _family_descriptors(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read the logical directory after verify_family_archive checked payloads."""
    with RFS2Reader(path) as reader:
        model = reader.manifest.get("model", {})
        if model.get("family_format") != "RFS2-FAMILY-XOR":
            raise ValueError(f"Not an RFS2-FAMILY-XOR archive: {path}")
        if model.get("family_version") != 1 or model.get("delta_encoding") != "bytewise_xor":
            raise ValueError(f"Unsupported RFS2 family schema in {path}")
        base_version = _validate_version_label(model.get("base_version"), "base_version")
        target_version = _validate_version_label(model.get("target_version"), "target_version")
        if base_version == target_version:
            raise ValueError(f"Family archive has identical version labels: {path}")
        pairs = model.get("tensor_pairs")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"Family archive has no tensor pairs: {path}")
        by_name: dict[str, dict[str, Any]] = {}
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValueError(f"Invalid tensor pair descriptor in {path}")
            name = pair.get("logical_name")
            dtype = pair.get("dtype")
            shape = pair.get("shape")
            nbytes = pair.get("nbytes")
            if not isinstance(name, str) or not name or name in by_name:
                raise ValueError(f"Invalid or duplicate logical tensor name in {path}")
            if dtype not in DTYPE_SIZES:
                raise ValueError(f"Unsupported dtype for {name!r} in {path}")
            if not isinstance(shape, list) or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
                for dim in shape
            ):
                raise ValueError(f"Invalid tensor shape for {name!r} in {path}")
            numel = 1
            for dim in shape:
                numel *= dim
            expected_bytes = numel * DTYPE_SIZES[dtype]
            if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes != expected_bytes:
                raise ValueError(f"Invalid tensor byte count for {name!r} in {path}")
            for hash_key in ("base_sha256", "target_sha256", "delta_sha256"):
                value = pair.get(hash_key)
                if (
                    not isinstance(value, str)
                    or len(value) != 64
                    or any(char not in "0123456789abcdef" for char in value)
                ):
                    raise ValueError(f"Invalid {hash_key} for {name!r} in {path}")
            by_name[name] = dict(pair)
        metadata = {
            "architecture": model.get("architecture", "unknown"),
            "base_version": base_version,
            "target_version": target_version,
            "family_version": 1,
        }
        return metadata, by_name


def _reblock(blocks: Iterable[bytes], block_bytes: int) -> Iterator[memoryview]:
    for block in blocks:
        view = memoryview(block).cast("B")
        for offset in range(0, len(view), block_bytes):
            yield view[offset : offset + block_bytes]


def _iter_aligned_xor_blocks(
    left_blocks: Iterable[bytes],
    right_blocks: Iterable[bytes],
    *,
    expected_bytes: int,
    block_bytes: int,
    left_digest: Any,
    right_digest: Any,
    delta_digest: Any,
) -> Iterator[bytes]:
    """XOR streams with arbitrary source chunk boundaries using bounded blocks."""
    import numpy as np

    left = iter(_reblock(left_blocks, block_bytes))
    right = iter(_reblock(right_blocks, block_bytes))
    left_block: memoryview | None = None
    right_block: memoryview | None = None
    left_offset = 0
    right_offset = 0
    left_done = False
    right_done = False
    total = 0

    while True:
        if left_block is None or left_offset >= len(left_block):
            left_block = next(left, None)
            left_offset = 0
            if left_block is None:
                left_done = True
        if right_block is None or right_offset >= len(right_block):
            right_block = next(right, None)
            right_offset = 0
            if right_block is None:
                right_done = True

        if left_done or right_done:
            if left_done and right_done:
                break
            raise ValueError("Family lineage streams have different tensor lengths")

        count = min(
            len(left_block) - left_offset,
            len(right_block) - right_offset,
            block_bytes,
        )
        left_part = left_block[left_offset : left_offset + count]
        right_part = right_block[right_offset : right_offset + count]
        left_digest.update(left_part)
        right_digest.update(right_part)
        delta = np.bitwise_xor(
            np.frombuffer(left_part, dtype=np.uint8),
            np.frombuffer(right_part, dtype=np.uint8),
        ).tobytes()
        delta_digest.update(delta)
        total += count
        left_offset += count
        right_offset += count
        yield delta

    if total != expected_bytes:
        raise ValueError(
            f"Compacted tensor stream size mismatch: {total} != {expected_bytes}"
        )


def compact_family_lineage(
    source_archives: Sequence[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    *,
    max_chunk_bytes: int = 4 * 1024 * 1024,
    io_block_bytes: int = _DEFAULT_IO_BLOCK_BYTES,
    deflate_level: int = 6,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Collapse a continuous pairwise family chain into first-Base-to-last-Target.

    Every source archive is fully verified before it participates. Version
    labels and per-tensor target/base SHA-256 values must form one continuous
    chain. The new archive is written to a private sibling path, verified, and
    atomically published only after all source files are rechecked unchanged.

    Memory use is proportional to source chunk size plus a small number of
    io_block_bytes buffers; complete model tensors are never assembled.
    Original archives are never modified or deleted.
    """
    started = time.perf_counter()
    if not isinstance(source_archives, Sequence) or isinstance(source_archives, (str, bytes)):
        raise TypeError("source_archives must be an ordered sequence of archive paths")
    if len(source_archives) < 2:
        raise ValueError("Streaming compaction requires at least two family archives")
    if io_block_bytes <= 0:
        raise ValueError("io_block_bytes must be positive")
    if max_chunk_bytes <= 0 or max_chunk_bytes > DEFAULT_MAX_CHUNK_RAW_BYTES:
        raise ValueError(
            "max_chunk_bytes must be between 1 byte and the default Reader limit "
            f"({DEFAULT_MAX_CHUNK_RAW_BYTES} bytes)"
        )
    if not 0 <= deflate_level <= 9:
        raise ValueError("deflate_level must be between 0 and 9")

    source_paths: list[Path] = []
    for value in source_archives:
        raw_path = Path(value).expanduser()
        if raw_path.is_symlink():
            raise ValueError(f"Symlinked source archive is not accepted: {raw_path}")
        path = raw_path.resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        source_paths.append(path)
    if len({str(path) for path in source_paths}) != len(source_paths):
        raise ValueError("A source archive may appear only once in the lineage")

    output_raw = Path(output_path).expanduser()
    if output_raw.is_symlink():
        raise ValueError(f"Refusing to publish through a symlink: {output_raw}")
    output = output_raw.resolve(strict=False)
    if output in source_paths:
        raise ValueError("Compacted output must not overwrite any source archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Compacted output already exists: {output}")

    snapshots: list[dict[str, Any]] = []
    metadata_chain: list[dict[str, Any]] = []
    pair_chain: list[dict[str, dict[str, Any]]] = []
    verification_reports: list[dict[str, Any]] = []
    architecture: Any = None
    tensor_names: set[str] | None = None

    # Capture immutable source identities and verify each complete family,
    # including body footer, every Base/Delta chunk and reconstructed Target.
    for index, path in enumerate(source_paths):
        snapshot = _source_snapshot(path)
        report = verify_family_archive(path)
        metadata, pairs = _family_descriptors(path)
        if architecture is None:
            architecture = metadata["architecture"]
        elif metadata["architecture"] != architecture:
            raise ValueError("Family lineage changes architecture metadata")
        if index:
            previous = metadata_chain[-1]
            if metadata["base_version"] != previous["target_version"]:
                raise ValueError(
                    "Family version chain is discontinuous: "
                    f"{previous['target_version']!r} != {metadata['base_version']!r}"
                )
            if set(pairs) != tensor_names:
                raise ValueError("Family lineage changes the logical tensor-name set")
            previous_pairs = pair_chain[-1]
            for name in sorted(pairs):
                previous_pair = previous_pairs[name]
                current_pair = pairs[name]
                for field in ("dtype", "shape", "nbytes"):
                    if previous_pair[field] != current_pair[field]:
                        raise ValueError(
                            f"Tensor schema changes across family lineage for {name!r} ({field})"
                        )
                if previous_pair["target_sha256"] != current_pair["base_sha256"]:
                    raise ValueError(
                        f"Family Base hash does not continue previous Target for {name!r}"
                    )
        else:
            tensor_names = set(pairs)
        snapshots.append(snapshot)
        metadata_chain.append(metadata)
        pair_chain.append(pairs)
        verification_reports.append(report)

    first_meta = metadata_chain[0]
    last_meta = metadata_chain[-1]
    base_version = first_meta["base_version"]
    target_version = last_meta["target_version"]
    version_path = [first_meta["base_version"]] + [
        item["target_version"] for item in metadata_chain
    ]
    clean_sources = [
        {"name": item["name"], "bytes": item["bytes"], "sha256": item["sha256"]}
        for item in snapshots
    ]
    compact_metadata: dict[str, Any] = {
        "family_format": "RFS2-FAMILY-XOR",
        "family_version": 1,
        "architecture": architecture,
        "base_version": base_version,
        "target_version": target_version,
        "delta_encoding": "bytewise_xor",
        "reconstruction": "target_tensor_bytes = base_tensor_bytes XOR delta_tensor_bytes",
        "tensor_count": len(tensor_names or ()),
        "compaction": {
            "kind": "streaming_family_lineage_compaction",
            "source_count": len(source_paths),
            "version_path": version_path,
            "source_archives": clean_sources,
            "source_integrity_verified": True,
            "source_archives_modified": False,
            "output_contains": "first_base_and_latest_target_only",
        },
    }

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output.name}.rfs2-compacting-",
        suffix=".tmp",
        dir=str(output.parent),
    )
    os.close(fd)
    temporary = Path(temp_name)
    temporary.unlink(missing_ok=True)

    total_logical_bytes = 0
    total_delta_raw_bytes = 0
    pair_records: list[dict[str, Any]] = []
    try:
        with ExitStack() as stack:
            first_reader = stack.enter_context(RFS2Reader(source_paths[0]))
            last_reader = (
                first_reader
                if source_paths[-1] == source_paths[0]
                else stack.enter_context(RFS2Reader(source_paths[-1]))
            )
            first_model = first_reader.manifest.get("model", {})
            last_model = last_reader.manifest.get("model", {})
            if (
                first_model.get("base_version") != base_version
                or last_model.get("target_version") != target_version
            ):
                raise RuntimeError("Source family metadata changed after verification")

            with RFS2Writer(
                temporary,
                model_metadata=compact_metadata,
                max_chunk_bytes=max_chunk_bytes,
                deflate_level=deflate_level,
            ) as writer:
                for logical_name in sorted(tensor_names or ()):
                    first_pair = pair_chain[0][logical_name]
                    last_pair = pair_chain[-1][logical_name]
                    dtype = str(first_pair["dtype"])
                    shape = list(first_pair["shape"])
                    nbytes = int(first_pair["nbytes"])
                    total_logical_bytes += nbytes

                    base_physical_name = (
                        f"__rfs2_family__/base/{base_version}/{logical_name}"
                    )
                    delta_physical_name = (
                        f"__rfs2_family__/xor/{base_version}_to_{target_version}/{logical_name}"
                    )

                    base_digest = hashlib.sha256()

                    def base_blocks(
                        name: str = logical_name,
                        expected: str = str(first_pair["base_sha256"]),
                        digest: Any = base_digest,
                    ) -> Iterator[memoryview]:
                        total = 0
                        for block in _reblock(
                            iter_family_tensor_chunks_from_reader(
                                first_reader, name, base_version
                            ),
                            io_block_bytes,
                        ):
                            digest.update(block)
                            total += len(block)
                            yield block
                        if total != nbytes:
                            raise ValueError(
                                f"Base stream size mismatch for {name}: {total} != {nbytes}"
                            )
                        if digest.hexdigest() != expected:
                            raise ValueError(f"Base hash changed while compacting {name!r}")

                    writer.add_tensor_stream(
                        base_physical_name,
                        base_blocks(),
                        dtype=dtype,
                        shape=shape,
                        codec="deflate",
                        metadata={
                            "family_role": "base",
                            "logical_name": logical_name,
                            "version": base_version,
                        },
                    )

                    base_xor_digest = hashlib.sha256()
                    target_digest = hashlib.sha256()
                    delta_digest = hashlib.sha256()
                    left_stream = iter_family_tensor_chunks_from_reader(
                        first_reader, logical_name, base_version
                    )
                    right_stream = iter_family_tensor_chunks_from_reader(
                        last_reader, logical_name, target_version
                    )
                    delta_blocks = _iter_aligned_xor_blocks(
                        left_stream,
                        right_stream,
                        expected_bytes=nbytes,
                        block_bytes=io_block_bytes,
                        left_digest=base_xor_digest,
                        right_digest=target_digest,
                        delta_digest=delta_digest,
                    )
                    writer.add_tensor_stream(
                        delta_physical_name,
                        delta_blocks,
                        dtype=dtype,
                        shape=shape,
                        codec="deflate",
                        metadata={
                            "family_role": "xor_delta",
                            "logical_name": logical_name,
                            "base_version": base_version,
                            "target_version": target_version,
                        },
                    )

                    expected_base = str(first_pair["base_sha256"])
                    expected_target = str(last_pair["target_sha256"])
                    if base_xor_digest.hexdigest() != expected_base:
                        raise ValueError(f"Base hash mismatch during XOR stream for {logical_name!r}")
                    if target_digest.hexdigest() != expected_target:
                        raise ValueError(f"Target hash mismatch during XOR stream for {logical_name!r}")

                    pair_records.append({
                        "logical_name": logical_name,
                        "dtype": dtype,
                        "shape": shape,
                        "nbytes": nbytes,
                        "base_tensor": base_physical_name,
                        "delta_tensor": delta_physical_name,
                        "base_sha256": expected_base,
                        "target_sha256": expected_target,
                        "delta_sha256": delta_digest.hexdigest(),
                    })
                    total_delta_raw_bytes += nbytes

                writer.model_metadata["tensor_pairs"] = pair_records
                writer.model_metadata["total_base_raw_bytes"] = total_logical_bytes
                writer.model_metadata["total_delta_raw_bytes"] = total_delta_raw_bytes
                writer.finalize()

        output_verification = verify_family_archive(temporary)
        if output_verification["tensor_pair_count"] != len(pair_records):
            raise RuntimeError("Compacted archive verification reported an unexpected tensor count")

        # Re-hash every source after compaction. The archive bytes used for the
        # output must still be exactly those that were initially verified.
        for path, snapshot in zip(source_paths, snapshots):
            _assert_source_unchanged(path, snapshot)

        if overwrite:
            os.replace(temporary, output)
        else:
            # A second exists() check alone has a TOCTOU window. The temporary
            # lives in the same directory, so hard-link creation atomically
            # claims the output name and fails rather than replacing a file
            # concurrently created by another process.
            try:
                os.link(temporary, output)
            except FileExistsError:
                raise FileExistsError(
                    f"Compacted output appeared during the operation: {output}"
                )
            except OSError as exc:
                raise RuntimeError(
                    "Atomic no-overwrite publication requires same-directory hard-link support"
                ) from exc
            temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    output_bytes = output.stat().st_size
    source_bytes = sum(int(item["bytes"]) for item in snapshots)
    return {
        "ok": True,
        "mode": "streaming_rfs2_family_lineage_compaction",
        "output": str(output),
        "output_bytes": output_bytes,
        "source_count": len(source_paths),
        "source_archive_bytes": source_bytes,
        "bytes_saved_vs_source_archive_sum": source_bytes - output_bytes,
        "version_path": version_path,
        "base_version": base_version,
        "target_version": target_version,
        "tensor_count": len(pair_records),
        "logical_tensor_bytes_per_version": total_logical_bytes,
        "delta_raw_bytes": total_delta_raw_bytes,
        "io_block_bytes": io_block_bytes,
        "max_output_chunk_bytes": max_chunk_bytes,
        "source_archives_modified": False,
        "source_integrity_verified": True,
        "output_integrity_verified": True,
        "source_verification_reports": verification_reports,
        "output_verification": output_verification,
        "elapsed_seconds": time.perf_counter() - started,
    }


__all__ = ["compact_family_lineage"]
