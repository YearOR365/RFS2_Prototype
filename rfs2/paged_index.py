"""Lazy, page-validated RFS2 v2.1 chunk index."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import Executor
from typing import Any, Callable

from .codecs import get_codec
from .format import MAX_CHUNKS, strict_json_loads
from .parallel import ordered_parallel_map

PAGED_INDEX_MAGIC = b"RFS2PGI1"
PAGED_INDEX_VERSION = 1
PAGED_INDEX_HEADER = __import__("struct").Struct("<8sIIQQ")
PAGE_DESCRIPTOR = __import__("struct").Struct("<QQIIQQ32s")


class PagedChunkIndex(Mapping[str, dict[str, Any]]):
    """Chunk mapping backed by bounded, SHA-256 checked index pages.

    Only the page directory and a small LRU of decoded JSON pages are retained.
    The Reader validates every page once at open without constructing a
    process-wide dict or sorting an O(chunk_count) range list.
    """

    def __init__(
        self,
        read_at: Callable[[int, int], bytes],
        index_offset: int,
        index_size: int,
        *,
        data_start: int,
        data_size: int,
        max_chunk_raw_bytes: int,
        cache_pages: int = 4,
    ) -> None:
        if isinstance(cache_pages, bool) or not isinstance(cache_pages, int) or cache_pages <= 0:
            raise ValueError("cache_pages must be a positive integer")
        if index_size < PAGED_INDEX_HEADER.size:
            raise ValueError("Paged chunk index is smaller than its fixed header")
        self._read_at = read_at
        self.index_offset = index_offset
        self.index_size = index_size
        self.data_start = data_start
        self.data_end = data_start + data_size
        self.max_chunk_raw_bytes = max_chunk_raw_bytes
        self.cache_pages = cache_pages
        self._lock = threading.RLock()
        self._pages: OrderedDict[int, tuple[list[dict[str, Any]], int]] = OrderedDict()
        raw_header = read_at(index_offset, PAGED_INDEX_HEADER.size)
        magic, version, page_entries, page_count, total_entries = PAGED_INDEX_HEADER.unpack(raw_header)
        if magic != PAGED_INDEX_MAGIC:
            raise ValueError("Paged chunk index magic is invalid")
        if version != PAGED_INDEX_VERSION:
            raise ValueError(f"Unsupported paged index version: {version}")
        if not 1 <= page_entries <= 65536:
            raise ValueError("Paged index page_entries is outside the supported range")
        if total_entries > MAX_CHUNKS:
            raise ValueError("Paged index chunk count exceeds MAX_CHUNKS")
        expected_pages = (total_entries + page_entries - 1) // page_entries
        if page_count != expected_pages:
            raise ValueError("Paged index page_count does not match total_entries")
        directory_bytes = page_count * PAGE_DESCRIPTOR.size
        payload_start = PAGED_INDEX_HEADER.size + directory_bytes
        if payload_start > index_size:
            raise ValueError("Paged index directory exceeds the declared index section")
        directory = read_at(index_offset + PAGED_INDEX_HEADER.size, directory_bytes) if directory_bytes else b""
        self.page_entries = page_entries
        self.page_count = page_count
        self.total_entries = total_entries
        # Striped locks avoid allocating one lock per page on very large indexes.
        self._page_locks = [threading.Lock() for _ in range(min(max(1, page_count), 64))]
        self._descriptors: list[tuple[int, int, int, int, int, int, bytes]] = []
        next_index = 0
        next_page_offset = payload_start
        next_data_offset = data_start
        for page_number in range(page_count):
            descriptor = PAGE_DESCRIPTOR.unpack_from(
                directory, page_number * PAGE_DESCRIPTOR.size
            )
            first_index, relative_offset, stored_size, entry_count, page_data_start, page_data_end, digest = descriptor
            expected_count = min(page_entries, total_entries - next_index)
            if first_index != next_index or entry_count != expected_count or entry_count <= 0:
                raise ValueError(f"Paged index descriptor {page_number} has invalid entry range")
            if relative_offset != next_page_offset or stored_size <= 0:
                raise ValueError(f"Paged index descriptor {page_number} has invalid page offset/size")
            if relative_offset + stored_size > index_size:
                raise ValueError(f"Paged index page {page_number} lies outside the index section")
            if page_data_start != next_data_offset or page_data_end <= page_data_start:
                raise ValueError(f"Paged index descriptor {page_number} has a data gap or overlap")
            self._descriptors.append(descriptor)
            next_index += entry_count
            next_page_offset += stored_size
            next_data_offset = page_data_end
        if next_index != total_entries or next_page_offset != index_size:
            raise ValueError("Paged index descriptors do not cover the complete index section")
        if next_data_offset != self.data_end:
            if not (total_entries == 0 and self.data_start == self.data_end):
                raise ValueError("Paged index descriptors do not cover the complete data section")

    def __len__(self) -> int:
        return self.total_entries

    def __iter__(self) -> Iterator[str]:
        for ordinal in range(self.total_entries):
            yield f"c{ordinal:08d}"

    def __getitem__(self, chunk_id: str) -> dict[str, Any]:
        if not isinstance(chunk_id, str) or len(chunk_id) != 9 or not chunk_id.startswith("c"):
            raise KeyError(chunk_id)
        digits = chunk_id[1:]
        if not digits.isdigit():
            raise KeyError(chunk_id)
        ordinal = int(digits)
        if ordinal >= self.total_entries or f"c{ordinal:08d}" != chunk_id:
            raise KeyError(chunk_id)
        page_number, entry_number = divmod(ordinal, self.page_entries)
        entries = self._load_page(page_number)
        return dict(entries[entry_number])

    def _load_page(self, page_number: int) -> list[dict[str, Any]]:
        if not 0 <= page_number < self.page_count:
            raise IndexError("Paged chunk page number is out of range")
        with self._lock:
            cached = self._pages.get(page_number)
            if cached is not None:
                self._pages.move_to_end(page_number)
                return cached[0]

        # A per-page lock coalesces duplicate misses without serializing I/O,
        # hashing and JSON validation for unrelated pages.
        with self._page_locks[page_number % len(self._page_locks)]:
            with self._lock:
                cached = self._pages.get(page_number)
                if cached is not None:
                    self._pages.move_to_end(page_number)
                    return cached[0]

            first_index, relative_offset, stored_size, entry_count, data_start, data_end, digest = (
                self._descriptors[page_number]
            )
            raw = self._read_at(self.index_offset + relative_offset, stored_size)
            if hashlib.sha256(raw).digest() != digest:
                raise ValueError(f"Paged chunk index page {page_number} SHA-256 mismatch")
            parsed = strict_json_loads(raw, section=f"paged chunk index page {page_number}")
            entries = parsed.get("chunks") if isinstance(parsed, dict) else None
            if not isinstance(entries, list) or len(entries) != entry_count:
                raise ValueError(f"Paged chunk index page {page_number} has an invalid chunks list")
            cursor = data_start
            for local_index, item in enumerate(entries):
                ordinal = first_index + local_index
                expected_id = f"c{ordinal:08d}"
                if not isinstance(item, dict) or item.get("id") != expected_id:
                    raise ValueError(f"Paged chunk index page {page_number} has an invalid chunk ID/order")
                offset = item.get("offset")
                stored = item.get("stored_size")
                raw_size = item.get("raw_size")
                if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (offset, stored, raw_size)):
                    raise ValueError(f"Chunk {expected_id}: invalid offsets or sizes")
                if offset != cursor or stored <= 0 or raw_size <= 0:
                    raise ValueError(f"Chunk {expected_id}: storage has a gap, overlap or empty payload")
                if raw_size > self.max_chunk_raw_bytes:
                    raise ValueError(f"Chunk {expected_id}: raw size exceeds reader limit")
                if offset + stored > data_end:
                    raise ValueError(f"Chunk {expected_id}: outside its declared data page")
                sha = item.get("raw_sha256")
                if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ValueError(f"Chunk {expected_id}: invalid SHA-256 field")
                crc = item.get("raw_crc32")
                if isinstance(crc, bool) or not isinstance(crc, int) or not 0 <= crc <= 0xFFFFFFFF:
                    raise ValueError(f"Chunk {expected_id}: invalid CRC32 field")
                get_codec(item.get("codec"))
                cursor += stored
            if cursor != data_end:
                raise ValueError(f"Paged chunk index page {page_number} does not cover its data range")
            with self._lock:
                self._pages[page_number] = (entries, len(raw))
                self._pages.move_to_end(page_number)
                while len(self._pages) > self.cache_pages:
                    self._pages.popitem(last=False)
            return entries

    def validate_all_pages(
        self,
        *,
        executor: Executor | None = None,
        max_pending: int = 1,
        submission_gate: Any = None,
    ) -> None:
        page_numbers = range(self.page_count)
        for _entries in ordered_parallel_map(
            executor, self._load_page, page_numbers, max_pending=max_pending,
            submission_gate=submission_gate,
        ):
            pass

    def cache_info(self) -> dict[str, int]:
        with self._lock:
            return {
                "page_count": self.page_count,
                "cached_pages": len(self._pages),
                "cached_encoded_bytes": sum(item[1] for item in self._pages.values()),
                "max_cached_pages": self.cache_pages,
            }


__all__ = [
    "PAGED_INDEX_MAGIC",
    "PAGED_INDEX_HEADER",
    "PAGE_DESCRIPTOR",
    "PagedChunkIndex",
]
