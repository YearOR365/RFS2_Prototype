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
from .native_index import NativeDiskIndex
from .paged_index import PAGE_DESCRIPTOR, PAGED_INDEX_HEADER, PAGED_INDEX_MAGIC
from .parallel import resolve_max_pending, resolve_parallel_workers
from .format import (
    DEFAULT_MAX_CHUNK_RAW_BYTES,
    DTYPE_SIZES,
    FOOTER_MAGIC,
    FOOTER_SIZE,
    MAX_CHUNKS,
    MAX_TENSORS,
    canonical_json_bytes,
    MAX_PAGED_INDEX_SIZE,
    PAGED_INDEX_MINOR_VERSION,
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
        paged_index: bool = False,
        index_page_entries: int = 4096,
        parallel_workers: int | None = None,
        max_pending_chunks: int | None = None,
    ) -> None:
        if max_chunk_bytes <= 0:
            raise ValueError("max_chunk_bytes must be positive")
        if max_chunk_bytes > DEFAULT_MAX_CHUNK_RAW_BYTES:
            raise ValueError(
                "max_chunk_bytes must not exceed the default Reader limit "
                f"of {DEFAULT_MAX_CHUNK_RAW_BYTES} bytes"
            )
        if not 0 <= deflate_level <= 9:
            raise ValueError("deflate_level must be between 0 and 9")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(paged_index, bool):
            raise TypeError("paged_index must be a boolean")
        if (isinstance(index_page_entries, bool) or not isinstance(index_page_entries, int)
                or not 1 <= index_page_entries <= 65536):
            raise ValueError("index_page_entries must be an integer in [1, 65536]")
        self.paged_index = paged_index
        self.index_page_entries = index_page_entries
        self.max_chunk_bytes = max_chunk_bytes
        self.deflate_level = deflate_level
        self.parallel_workers = resolve_parallel_workers(parallel_workers)
        self.max_pending_chunks = resolve_max_pending(
            max_pending_chunks, self.parallel_workers
        )
        self._executor: ThreadPoolExecutor | None = None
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
        # v2.0 keeps the historical Python list/dedup map. Opt-in v2.1 uses
        # RFS2's own append-only native journal and disk-resident hash table.
        self._chunk_index: list[dict[str, Any]] = []
        self._dedup: dict[tuple[str, str], str] = {}
        self._chunk_count = 0
        self._paged_index: NativeDiskIndex | None = None
        self._paged_index_path: Path | None = None
        if self.paged_index:
            index_fd, index_name = tempfile.mkstemp(
                prefix=f".{self.output_path.name}.rfs2-meta-",
                suffix=".rfsidx",
                dir=str(self.output_path.parent),
            )
            os.close(index_fd)
            self._paged_index_path = Path(index_name)
            self._paged_index_path.unlink(missing_ok=True)
            try:
                self._paged_index = NativeDiskIndex(
                    self._paged_index_path, initial_capacity=1024
                )
            except Exception:
                self._paged_index_path.unlink(missing_ok=True)
                Path(str(self._paged_index_path) + ".log").unlink(missing_ok=True)
                self._spool.close()
                self._spool_path.unlink(missing_ok=True)
                raise
        if self.parallel_workers > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.parallel_workers, thread_name_prefix="rfs2-writer"
            )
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
        self, piece: bytes, codec: str, codec_impl: Any | None
    ) -> tuple[bytes, str, str, int, int]:
        """Encode and checksum one independent chunk; safe to run on a worker."""
        if not piece:
            raise ValueError("Internal error: empty chunks are not stored")

        stored_codec = codec
        if codec == "auto":
            # Selection is independent for each chunk. Avoid tiny DEFLATE wins.
            deflated = get_codec("deflate").encode(piece, self.deflate_level)
            min_savings = max(16, (len(piece) + 99) // 100)
            if len(deflated) <= len(piece) - min_savings:
                stored_codec = "deflate"
                encoded = deflated
            else:
                stored_codec = "raw"
                encoded = piece
        else:
            if codec_impl is None:
                raise RuntimeError("Internal error: explicit codec implementation is missing")
            encoded = codec_impl.encode(piece, self.deflate_level)

        raw_hash = hashlib.sha256(piece).hexdigest()
        raw_crc32 = zlib.crc32(piece) & 0xFFFFFFFF
        return encoded, stored_codec, raw_hash, raw_crc32, len(piece)

    def _store_prepared_piece(
        self, prepared: tuple[bytes, str, str, int, int]
    ) -> str:
        """Commit a prepared chunk in deterministic order on the writer thread."""
        encoded, stored_codec, raw_hash, raw_crc32, raw_size = prepared
        dedup_key = (raw_hash, stored_codec)
        native_key = b"D" + bytes.fromhex(raw_hash) + stored_codec.encode("ascii")
        if self.paged_index:
            assert self._paged_index is not None
            existing_raw = self._paged_index.get(native_key)
            existing_id = None if existing_raw is None else existing_raw.decode("ascii")
        else:
            existing_id = self._dedup.get(dedup_key)
        if existing_id is not None:
            return existing_id

        if self._chunk_count >= MAX_CHUNKS:
            raise ValueError("Chunk count exceeds format limit")
        chunk_id = f"c{self._chunk_count:08d}"
        relative_offset = self._spool_size
        self._spool.write(encoded)
        if self.paged_index:
            assert self._paged_index is not None
            chunk_entry = {
                "id": chunk_id,
                "relative_offset": relative_offset,
                "stored_size": len(encoded),
                "raw_size": raw_size,
                "codec": stored_codec,
                "raw_sha256": raw_hash,
                "raw_crc32": raw_crc32,
            }
            chunk_key = b"C" + self._chunk_count.to_bytes(8, "big")
            created = self._paged_index.put(
                chunk_key, canonical_json_bytes(chunk_entry), allow_multiple=False
            )
            if not created:
                raise RuntimeError(f"Native RFS2 chunk ordinal already exists: {self._chunk_count}")
            dedup_created = self._paged_index.put(
                native_key, chunk_id.encode("ascii"), allow_multiple=False
            )
            if not dedup_created:
                raise RuntimeError("Native RFS2 dedup key unexpectedly exists during insertion")
        else:
            self._chunk_index.append({
                "id": chunk_id,
                "relative_offset": relative_offset,
                "stored_size": len(encoded),
                "raw_size": raw_size,
                "codec": stored_codec,
                "raw_sha256": raw_hash,
                "raw_crc32": raw_crc32,
            })
            self._dedup[dedup_key] = chunk_id
        self._spool_size += len(encoded)
        self._chunk_count += 1
        return chunk_id

    def _store_piece(self, piece: bytes, codec: str, codec_impl: Any | None) -> str:
        """Serial compatibility path used for small/single-threaded writes."""
        return self._store_prepared_piece(self._prepare_piece(piece, codec, codec_impl))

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
        """Add a tensor from contiguous raw blocks using bounded re-chunking.

        The concatenation of ``raw_blocks`` must be exactly the row-major raw
        tensor payload. Input block boundaries need not match RFS2 chunk sizes.
        Input re-chunking remains bounded. At most max_pending_chunks chunk
        preparation tasks are in flight; their results are committed in source
        order. Use ``codec="auto"`` to choose RAW or DEFLATE independently
        for each chunk; DEFLATE is used only when it saves at least max(16 bytes, 1%).
        """
        dtype, clean_shape, expected_size = self._validate_tensor(
            name, dtype, shape, metadata
        )
        codec_impl = None if codec == "auto" else get_codec(codec)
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
        index_checkpoint = (
            self._paged_index.checkpoint() if self.paged_index
            else self._chunk_count
        )
        chunk_count_checkpoint = self._chunk_count

        def commit_ready(wait_for_one: bool = False) -> None:
            while pending_futures and (wait_for_one or len(pending_futures) >= self.max_pending_chunks):
                future = pending_futures.popleft()
                chunk_ids.append(self._store_prepared_piece(future.result()))
                wait_for_one = False

        def enqueue_piece(piece: bytes) -> None:
            if self._executor is None:
                chunk_ids.append(self._store_piece(piece, codec, codec_impl))
                return
            pending_futures.append(
                self._executor.submit(self._prepare_piece, piece, codec, codec_impl)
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
            if self.paged_index:
                assert self._paged_index is not None
                self._paged_index.sync()
        except Exception:
            for future in pending_futures:
                future.cancel()
            # Wait for already-running pure preparation jobs before returning
            # from the failed transaction. Workers never mutate archive state,
            # but this releases their input/output buffers deterministically.
            for future in pending_futures:
                try:
                    future.result()
                except BaseException:
                    pass
            # Roll back any newly written chunks so a caller may safely recover
            # from a failed tensor and still finalize the other valid tensors.
            self._spool.truncate(spool_checkpoint)
            self._spool.seek(spool_checkpoint)
            self._spool_size = spool_checkpoint
            if self.paged_index:
                assert self._paged_index is not None
                self._paged_index.rollback(index_checkpoint)
            else:
                for entry in self._chunk_index[index_checkpoint:]:
                    self._dedup.pop((entry["raw_sha256"], entry["codec"]), None)
                del self._chunk_index[index_checkpoint:]
            self._chunk_count = chunk_count_checkpoint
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

    def _build_paged_index(self, data_offset: int) -> BinaryIO:
        """Serialize SQLite-backed chunk metadata one bounded page at a time."""
        if self._paged_index is None:
            raise RuntimeError("Native RFS2 paged metadata index is unavailable")
        page_count = (
            self._chunk_count + self.index_page_entries - 1
        ) // self.index_page_entries
        pages_spool = tempfile.TemporaryFile(mode="w+b")
        index_spool: BinaryIO | None = None
        descriptors: list[tuple[int, int, int, int, int, int, bytes]] = []
        try:
            first_index = 0
            page_items: list[dict[str, Any]] = []
            page_data_start = 0
            page_data_end = 0

            def flush_page() -> None:
                nonlocal first_index, page_items, page_data_start, page_data_end
                if not page_items:
                    return
                page_raw = canonical_json_bytes({"chunks": page_items})
                relative_page_offset = (
                    PAGED_INDEX_HEADER.size
                    + page_count * PAGE_DESCRIPTOR.size
                    + pages_spool.tell()
                )
                descriptors.append((
                    first_index,
                    relative_page_offset,
                    len(page_raw),
                    len(page_items),
                    page_data_start,
                    page_data_end,
                    hashlib.sha256(page_raw).digest(),
                ))
                pages_spool.write(page_raw)
                first_index += len(page_items)
                page_items = []
                page_data_start = 0
                page_data_end = 0

            for key, value in self._paged_index.iter_records():
                if not key.startswith(b"C"):
                    continue
                if len(key) != 9:
                    raise ValueError("Native RFS2 chunk ordinal key has an invalid size")
                ordinal = int.from_bytes(key[1:], "big")
                if ordinal != first_index + len(page_items):
                    raise ValueError("Native RFS2 chunk metadata order has a gap")
                item = json.loads(value)
                relative_offset = int(item["relative_offset"])
                absolute_offset = data_offset + relative_offset
                stored_size = int(item["stored_size"])
                if not page_items:
                    page_data_start = absolute_offset
                elif absolute_offset != page_data_end:
                    raise ValueError("Native RFS2 chunk metadata has a data gap or overlap")
                page_data_end = absolute_offset + stored_size
                page_items.append({
                    "id": str(item["id"]),
                    "offset": absolute_offset,
                    "stored_size": stored_size,
                    "raw_size": int(item["raw_size"]),
                    "codec": str(item["codec"]),
                    "raw_sha256": str(item["raw_sha256"]),
                    "raw_crc32": int(item["raw_crc32"]),
                })
                if len(page_items) >= self.index_page_entries:
                    flush_page()
            flush_page()

            if first_index != self._chunk_count:
                raise ValueError("Native RFS2 paged metadata record count mismatch")
            index_spool = tempfile.TemporaryFile(mode="w+b")
            index_spool.write(PAGED_INDEX_HEADER.pack(
                PAGED_INDEX_MAGIC, 1, self.index_page_entries,
                page_count, self._chunk_count,
            ))
            for descriptor in descriptors:
                index_spool.write(PAGE_DESCRIPTOR.pack(*descriptor))
            pages_spool.seek(0)
            while True:
                block = pages_spool.read(1024 * 1024)
                if not block:
                    break
                index_spool.write(block)
            index_spool.flush()
            index_spool.seek(0)
            return index_spool
        except Exception:
            if index_spool is not None:
                index_spool.close()
            raise
        finally:
            pages_spool.close()

    def finalize(self) -> Path:
        self._ensure_open()
        manifest = {
            "format": "RFS2",
            "format_version": "2.1" if self.paged_index else "2.0",
            "model": self.model_metadata,
            "tensors": self._tensors,
        }
        if self.paged_index:
            manifest["index_format"] = "paged-json-v1"
        manifest_bytes = canonical_json_bytes(manifest)
        if len(manifest_bytes) > 64 * 1024 * 1024:
            raise ValueError("Manifest exceeds 64 MiB limit")

        manifest_offset = 96
        manifest_size = len(manifest_bytes)
        data_offset = manifest_offset + manifest_size
        data_size = self._spool_size
        index_offset = data_offset + data_size

        index_spool: BinaryIO | None = None
        index_bytes: bytes | None = None
        if self.paged_index:
            index_spool = self._build_paged_index(data_offset)
            index_size = index_spool.seek(0, os.SEEK_END)
            index_spool.seek(0)
            if index_size > MAX_PAGED_INDEX_SIZE:
                index_spool.close()
                raise ValueError("Paged chunk index exceeds configured format limit")
        else:
            absolute_index = []
            for item in self._chunk_index:
                absolute_index.append({
                    "id": item["id"],
                    "offset": data_offset + item["relative_offset"],
                    "stored_size": item["stored_size"],
                    "raw_size": item["raw_size"],
                    "codec": item["codec"],
                    "raw_sha256": item["raw_sha256"],
                    "raw_crc32": item["raw_crc32"],
                })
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
            minor=PAGED_INDEX_MINOR_VERSION if self.paged_index else 0,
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
                if index_spool is not None:
                    index_spool.seek(0)
                    while True:
                        block = index_spool.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
                        digest.update(block)
                else:
                    assert index_bytes is not None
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
            if index_spool is not None:
                index_spool.close()
            self.close()

        self._finalized = True
        return self.output_path

    def close(self) -> None:
        if not self._closed:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            try:
                self._spool.close()
            finally:
                if self._paged_index is not None:
                    self._paged_index.close(remove=True)
                    self._paged_index = None
                self._spool_path.unlink(missing_ok=True)
                self._paged_index_path = None
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed or self._finalized:
            raise RuntimeError("RFS2Writer is already closed or finalized")

    def __enter__(self) -> "RFS2Writer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
