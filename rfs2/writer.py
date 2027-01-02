"""RFS2 writer with bounded chunk buffering, deduplication and atomic output."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zlib
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, Iterable

from .codecs import get_codec
from .parallel import resolve_max_pending, resolve_parallel_workers
from .format import (
    DEFAULT_MAX_CHUNK_RAW_BYTES,
    DTYPE_SIZES,
    FOOTER_MAGIC,
    FOOTER_SIZE,
    MAX_CHUNKS,
    MAX_TENSORS,
    canonical_json_bytes,
    make_header,
)


class RFS2Writer:
    """Build an RFS2 file without holding all encoded chunks in RAM.

    ``add_tensor`` is convenient for small in-memory buffers. For large tensors,
    use ``add_tensor_stream`` and provide a sequence/iterator of contiguous raw
    byte blocks. The writer re-chunks the stream to ``max_chunk_bytes`` while
    keeping chunk boundaries aligned to the tensor element size.
    """

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        model_metadata: dict[str, Any] | None = None,
        max_chunk_bytes: int = 4 * 1024 * 1024,
        deflate_level: int = 6,
        parallel_workers: int = 1,
        max_pending_chunks: int | None = None,
    ) -> None:
        if max_chunk_bytes <= 0:
            raise ValueError("max_chunk_bytes must be positive")
        if max_chunk_bytes > DEFAULT_MAX_CHUNK_RAW_BYTES:
            raise ValueError(
                "max_chunk_bytes exceeds the default Reader limit "
                f"({DEFAULT_MAX_CHUNK_RAW_BYTES} bytes)"
            )
        if not 0 <= deflate_level <= 9:
            raise ValueError("deflate_level must be between 0 and 9")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_chunk_bytes = max_chunk_bytes
        self.deflate_level = deflate_level
        self.parallel_workers = resolve_parallel_workers(parallel_workers)
        self.max_pending_chunks = resolve_max_pending(
            max_pending_chunks, self.parallel_workers
        )
        self._executor: ThreadPoolExecutor | None = None
        if self.parallel_workers > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.parallel_workers, thread_name_prefix="rfs2-writer"
            )
        self.model_metadata = {} if model_metadata is None else model_metadata
        if not isinstance(self.model_metadata, dict):
            raise TypeError("model_metadata must be a dictionary")
        canonical_json_bytes(self.model_metadata)

        fd, spool_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfs2-data-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        self._spool_path = Path(spool_name)
        self._spool: BinaryIO = os.fdopen(fd, "w+b")
        self._spool_size = 0
        self._tensors: list[dict[str, Any]] = []
        self._chunk_index: list[dict[str, Any]] = []
        self._dedup: dict[tuple[str, str], str] = {}
        self._closed = False
        self._finalized = False

    def _validate_tensor(
        self,
        name: str,
        dtype: str,
        shape: list[int] | tuple[int, ...],
        metadata: dict[str, Any] | None,
    ) -> tuple[str, list[int], int]:
        self._ensure_open()
        if not isinstance(name, str) or not name:
            raise ValueError("Tensor name must be a non-empty string")
        if any(t["name"] == name for t in self._tensors):
            raise ValueError(f"Duplicate tensor name: {name}")
        dtype = dtype.upper()
        if dtype not in DTYPE_SIZES:
            raise ValueError(
                f"Unsupported dtype {dtype!r}; supported: {', '.join(DTYPE_SIZES)}"
            )
        if not isinstance(shape, (list, tuple)):
            raise TypeError("shape must be a list or tuple of non-negative integers")
        clean_shape: list[int] = []
        numel = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError("shape dimensions must be non-negative integers")
            clean_shape.append(dim)
            numel *= dim
        expected_size = numel * DTYPE_SIZES[dtype]
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise TypeError("tensor metadata must be a dictionary")
            canonical_json_bytes(metadata)
        return dtype, clean_shape, expected_size

    def _prepare_piece(
        self, piece: bytes, codec: str
    ) -> tuple[bytes, str, str, int, int]:
        """Compress and checksum an independent chunk; safe to run on a worker."""
        if not piece:
            raise ValueError("Internal error: empty chunks are not stored")

        if codec == "auto":
            deflated = get_codec("deflate").encode(piece, self.deflate_level)
            min_savings = max(16, (len(piece) + 99) // 100)
            if len(deflated) <= len(piece) - min_savings:
                stored_codec = "deflate"
                encoded = deflated
            else:
                stored_codec = "raw"
                encoded = piece
        else:
            stored_codec = codec
            encoded = get_codec(codec).encode(piece, self.deflate_level)

        raw_hash = hashlib.sha256(piece).hexdigest()
        raw_crc32 = zlib.crc32(piece) & 0xFFFFFFFF
        return encoded, stored_codec, raw_hash, raw_crc32, len(piece)

    def _store_prepared_piece(
        self, prepared: tuple[bytes, str, str, int, int]
    ) -> str:
        """Commit a prepared chunk on the writer thread in deterministic order."""
        encoded, stored_codec, raw_hash, raw_crc32, raw_size = prepared
        dedup_key = (raw_hash, stored_codec)
        existing_id = self._dedup.get(dedup_key)
        if existing_id is not None:
            return existing_id

        if len(self._chunk_index) >= MAX_CHUNKS:
            raise ValueError("Chunk count exceeds format limit")
        chunk_id = f"c{len(self._chunk_index):08d}"
        self._spool.write(encoded)
        self._chunk_index.append(
            {
                "id": chunk_id,
                "relative_offset": self._spool_size,
                "stored_size": len(encoded),
                "raw_size": raw_size,
                "codec": stored_codec,
                "raw_sha256": raw_hash,
                "raw_crc32": raw_crc32,
            }
        )
        self._spool_size += len(encoded)
        self._dedup[dedup_key] = chunk_id
        return chunk_id

    def _store_piece(self, piece: bytes, codec: str) -> str:
        """Synchronous compatibility path used when parallel_workers == 1."""
        return self._store_prepared_piece(self._prepare_piece(piece, codec))

    def add_tensor(
        self,
        name: str,
        raw: bytes | bytearray | memoryview,
        *,
        dtype: str,
        shape: list[int] | tuple[int, ...],
        codec: str = "deflate",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add an already materialized tensor. Prefer add_tensor_stream for large data."""
        self.add_tensor_stream(
            name,
            [raw],
            dtype=dtype,
            shape=shape,
            codec=codec,
            metadata=metadata,
        )

    def add_tensor_stream(
        self,
        name: str,
        raw_blocks: Iterable[bytes | bytearray | memoryview],
        *,
        dtype: str,
        shape: list[int] | tuple[int, ...],
        codec: str = "deflate",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a tensor using bounded, ordered chunk preparation.

        The concatenation of raw_blocks must be exactly the row-major tensor
        payload. With multiple workers, compression and checksums run in
        parallel while completed chunks are committed in source order. The
        in-flight queue is bounded by max_pending_chunks.
        """
        dtype, clean_shape, expected_size = self._validate_tensor(
            name, dtype, shape, metadata
        )
        if codec not in {"raw", "deflate", "auto"}:
            raise ValueError(f"Unsupported codec: {codec}")
        if len(self._tensors) >= MAX_TENSORS:
            raise ValueError("Tensor count exceeds format limit")
        itemsize = DTYPE_SIZES[dtype]
        aligned_chunk_size = max(
            itemsize, (self.max_chunk_bytes // itemsize) * itemsize
        )
        pending = bytearray()
        pending_futures: deque[Future[tuple[bytes, str, str, int, int]]] = deque()
        consumed = 0
        chunk_ids: list[str] = []
        tensor_digest = hashlib.sha256()
        spool_checkpoint = self._spool_size
        index_checkpoint = len(self._chunk_index)

        def commit_ready(wait_for_one: bool = False) -> None:
            while pending_futures and (
                wait_for_one or len(pending_futures) >= self.max_pending_chunks
            ):
                future = pending_futures.popleft()
                chunk_ids.append(self._store_prepared_piece(future.result()))
                wait_for_one = False

        def enqueue_piece(piece: bytes) -> None:
            if self._executor is None:
                chunk_ids.append(self._store_piece(piece, codec))
                return
            pending_futures.append(
                self._executor.submit(self._prepare_piece, piece, codec)
            )
            commit_ready()

        try:
            for block in raw_blocks:
                view = memoryview(block).cast("B")
                if not view:
                    continue
                consumed += len(view)
                tensor_digest.update(view)
                if consumed > expected_size:
                    raise ValueError(
                        f"Tensor {name!r}: streamed byte count exceeds expected {expected_size}"
                    )
                pending.extend(view)
                pos = 0
                while len(pending) - pos >= aligned_chunk_size:
                    piece = bytes(memoryview(pending)[pos : pos + aligned_chunk_size])
                    enqueue_piece(piece)
                    pos += aligned_chunk_size
                if pos:
                    del pending[:pos]

            if consumed != expected_size:
                raise ValueError(
                    f"Tensor {name!r}: streamed byte count {consumed} does not match "
                    f"shape/dtype expectation {expected_size}"
                )
            if pending:
                if len(pending) % itemsize:
                    raise ValueError(f"Tensor {name!r}: final chunk is not dtype-aligned")
                enqueue_piece(bytes(pending))
            while pending_futures:
                commit_ready(wait_for_one=True)
        except Exception:
            for future in pending_futures:
                future.cancel()
            for future in pending_futures:
                try:
                    future.result()
                except BaseException:
                    pass
            self._spool.truncate(spool_checkpoint)
            self._spool.seek(spool_checkpoint)
            self._spool_size = spool_checkpoint
            for entry in self._chunk_index[index_checkpoint:]:
                self._dedup.pop((entry["raw_sha256"], entry["codec"]), None)
            del self._chunk_index[index_checkpoint:]
            raise

        tensor = {
            "name": name,
            "dtype": dtype,
            "shape": clean_shape,
            "nbytes": expected_size,
            "raw_sha256": tensor_digest.hexdigest(),
            "chunks": chunk_ids,
        }
        if metadata:
            tensor["metadata"] = metadata
        self._tensors.append(tensor)

    def finalize(self) -> Path:
        self._ensure_open()
        manifest = {
            "format": "RFS2",
            "format_version": "2.0",
            "model": self.model_metadata,
            "tensors": self._tensors,
        }
        manifest_bytes = canonical_json_bytes(manifest)
        if len(manifest_bytes) > 64 * 1024 * 1024:
            raise ValueError("Manifest exceeds 64 MiB limit")

        manifest_offset = 96
        manifest_size = len(manifest_bytes)
        data_offset = manifest_offset + manifest_size
        data_size = self._spool_size
        index_offset = data_offset + data_size

        absolute_index = []
        for item in self._chunk_index:
            absolute_index.append(
                {
                    "id": item["id"],
                    "offset": data_offset + item["relative_offset"],
                    "stored_size": item["stored_size"],
                    "raw_size": item["raw_size"],
                    "codec": item["codec"],
                    "raw_sha256": item["raw_sha256"],
                    "raw_crc32": item["raw_crc32"],
                }
            )
        index_bytes = canonical_json_bytes({"chunks": absolute_index})
        if len(index_bytes) > 64 * 1024 * 1024:
            raise ValueError("Chunk index exceeds 64 MiB limit")

        index_size = len(index_bytes)
        footer_offset = index_offset + index_size
        file_size = footer_offset + FOOTER_SIZE
        header = make_header(
            manifest_offset=manifest_offset,
            manifest_size=manifest_size,
            data_offset=data_offset,
            data_size=data_size,
            index_offset=index_offset,
            index_size=index_size,
            footer_offset=footer_offset,
            file_size=file_size,
        )

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.output_path.name}.rfs2-build-",
            suffix=".tmp",
            dir=str(self.output_path.parent),
        )
        temp_path = Path(temp_name)
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(header)
                out.write(manifest_bytes)
                digest.update(manifest_bytes)
                self._spool.flush()
                self._spool.seek(0)
                while True:
                    block = self._spool.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
                out.write(index_bytes)
                digest.update(index_bytes)
                out.write(FOOTER_MAGIC)
                out.write(digest.digest())
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp_path, self.output_path)
        except Exception:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            self.close()

        self._finalized = True
        return self.output_path

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if not self._closed:
            try:
                self._spool.close()
            finally:
                self._spool_path.unlink(missing_ok=True)
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed or self._finalized:
            raise RuntimeError("RFS2Writer is already closed or finalized")

    def __enter__(self) -> "RFS2Writer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
