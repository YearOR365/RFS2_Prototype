"""Lazy, bounded-memory access to a DG4 graph migrated into typed RFS2 columns.

This module never opens SQLite. It reads only the RFS2 chunks needed for
indexed row lookups, using a bounded shared chunk cache. It is the legacy
base-view used while new HEL deltas are appended to the RFS2 family.
"""
from __future__ import annotations

import bisect
import hashlib
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rfs2.reader import RFS2Reader


_NUMERIC_FORMATS = {
    "U8": ("B", 1),
    "U16": ("H", 2),
    "U32": ("I", 4),
    "U64": ("Q", 8),
    "I64": ("q", 8),
    "F64": ("d", 8),
}


class _ReaderPool:
    """LRU pool that bounds open archive handles across a long RFS2 lineage."""

    def __init__(self, maximum_open: int = 16) -> None:
        if maximum_open <= 0:
            raise ValueError("maximum_open must be positive")
        self.maximum_open = int(maximum_open)
        self.readers: OrderedDict[str, RFS2Reader] = OrderedDict()

    def get(self, path: str | Path) -> RFS2Reader:
        key = str(Path(path).resolve())
        reader = self.readers.pop(key, None)
        if reader is None:
            reader = RFS2Reader(key)
        self.readers[key] = reader
        while len(self.readers) > self.maximum_open:
            _, evicted = self.readers.popitem(last=False)
            evicted.close()
        return reader

    def handle(self, path: str | Path) -> "_ReaderHandle":
        return _ReaderHandle(self, Path(path).resolve())

    def release(self, path: str | Path) -> None:
        key = str(Path(path).resolve())
        reader = self.readers.pop(key, None)
        if reader is not None:
            reader.close()

    def close(self) -> None:
        while self.readers:
            _, reader = self.readers.popitem(last=False)
            reader.close()


class _ReaderHandle:
    """Stable archive reference; the pool may close/reopen its file handle."""

    def __init__(self, pool: _ReaderPool, path: Path) -> None:
        self.pool = pool
        self.path = path

    @property
    def tensors(self) -> dict[str, dict[str, Any]]:
        return self.pool.get(self.path).tensors

    @property
    def chunks(self) -> dict[str, dict[str, Any]]:
        return self.pool.get(self.path).chunks

    def read_chunk(self, chunk_id: str) -> bytes:
        return self.pool.get(self.path).read_chunk(chunk_id)

    def close(self) -> None:
        self.pool.release(self.path)


class _ChunkCache:
    def __init__(self, maximum_bytes: int = 32 * 1024 * 1024) -> None:
        if maximum_bytes <= 0:
            raise ValueError("maximum_bytes must be positive")
        self.maximum_bytes = int(maximum_bytes)
        self.bytes_used = 0
        self.entries: OrderedDict[str, bytes] = OrderedDict()

    def get(self, reader: _ReaderHandle, chunk_id: str) -> bytes:
        cache_key = f"{reader.path.resolve()}::{chunk_id}"
        cached = self.entries.pop(cache_key, None)
        if cached is not None:
            self.entries[cache_key] = cached
            return cached
        value = reader.read_chunk(chunk_id)
        if len(value) <= self.maximum_bytes:
            self.entries[cache_key] = value
            self.bytes_used += len(value)
            while self.bytes_used > self.maximum_bytes and self.entries:
                _, removed = self.entries.popitem(last=False)
                self.bytes_used -= len(removed)
        return value

    def clear(self) -> None:
        self.entries.clear()
        self.bytes_used = 0


class _TensorRange:
    """Random row/range access over a tensor's decompressed RFS2 chunks."""

    def __init__(
        self,
        reader: _ReaderHandle,
        name: str,
        cache: _ChunkCache,
    ) -> None:
        try:
            self.descriptor = reader.tensors[name]
        except KeyError as exc:
            raise ValueError(f"Missing legacy RFS2 tensor: {name}") from exc
        self.reader = reader
        self.name = name
        self.cache = cache
        self.dtype = str(self.descriptor["dtype"])
        self.nbytes = int(self.descriptor["nbytes"])
        self.chunk_ids = list(self.descriptor["chunks"])
        self.chunk_starts: list[int] = []
        self.chunk_ends: list[int] = []
        cursor = 0
        for chunk_id in self.chunk_ids:
            self.chunk_starts.append(cursor)
            cursor += int(reader.chunks[chunk_id]["raw_size"])
            self.chunk_ends.append(cursor)
        if cursor != self.nbytes:
            raise ValueError(f"Chunk layout does not cover tensor {name!r}")

    def read(self, start: int, end: int) -> bytes:
        start, end = int(start), int(end)
        if start < 0 or end < start or end > self.nbytes:
            raise IndexError(
                f"Tensor range outside {self.name!r}: [{start}, {end})/{self.nbytes}"
            )
        if start == end:
            return b""
        pieces: list[bytes] = []
        position = start
        while position < end:
            chunk_index = bisect.bisect_right(self.chunk_starts, position) - 1
            if chunk_index < 0 or chunk_index >= len(self.chunk_ids):
                raise ValueError(f"Invalid chunk lookup for tensor {self.name!r}")
            chunk_id = self.chunk_ids[chunk_index]
            chunk_start = self.chunk_starts[chunk_index]
            chunk_end = self.chunk_ends[chunk_index]
            raw = self.cache.get(self.reader, chunk_id)
            local_start = position - chunk_start
            local_end = min(end, chunk_end) - chunk_start
            if local_end > len(raw):
                raise ValueError(f"Truncated chunk encountered in tensor {self.name!r}")
            pieces.append(raw[local_start:local_end])
            position = min(end, chunk_end)
        return b"".join(pieces)

    def numeric(self, index: int) -> int | float:
        try:
            fmt, itemsize = _NUMERIC_FORMATS[self.dtype]
        except KeyError as exc:
            raise TypeError(f"Tensor {self.name!r} is not a supported numeric dtype") from exc
        index = int(index)
        count = self.nbytes // itemsize
        if not 0 <= index < count:
            raise IndexError(index)
        raw = self.read(index * itemsize, (index + 1) * itemsize)
        return struct.unpack("<" + fmt, raw)[0]


class _LegacyColumn:
    def __init__(
        self,
        reader: _ReaderHandle,
        cache: _ChunkCache,
        *,
        revision: str,
        table_name: str,
        tensor_prefix: str,
        descriptor: Mapping[str, Any],
        row_count: int,
    ) -> None:
        self.name = str(descriptor["name"])
        self.storage = str(descriptor["storage"])
        self.dtype = descriptor.get("dtype")
        self.row_count = int(row_count)
        prefix = f"{tensor_prefix}/{self.name}"
        self.valid = _TensorRange(reader, prefix + ".valid", cache)
        if self.valid.nbytes != self.row_count:
            raise ValueError(f"Legacy null mask length mismatch: {table_name}.{self.name}")

        if self.storage == "numeric":
            if self.dtype not in _NUMERIC_FORMATS:
                raise ValueError(
                    f"Unsupported legacy numeric dtype: {table_name}.{self.name}"
                )
            self.values = _TensorRange(reader, prefix, cache)
            _, itemsize = _NUMERIC_FORMATS[str(self.dtype)]
            if self.values.nbytes != self.row_count * itemsize:
                raise ValueError(f"Legacy numeric column length mismatch: {table_name}.{self.name}")
            self.offsets = None
            self.bytes = None
        elif self.storage in {"text", "blob"}:
            self.offsets = _TensorRange(reader, prefix + ".offsets", cache)
            self.bytes = _TensorRange(reader, prefix + ".bytes", cache)
            if self.offsets.nbytes != (self.row_count + 1) * 8:
                raise ValueError(f"Legacy offsets length mismatch: {table_name}.{self.name}")
            if self.offsets.numeric(0) != 0:
                raise ValueError(f"Legacy offsets do not begin at zero: {table_name}.{self.name}")
            if self.offsets.numeric(self.row_count) != self.bytes.nbytes:
                raise ValueError(f"Legacy offsets do not cover payload: {table_name}.{self.name}")
            self.values = None
        else:
            raise ValueError(f"Unsupported legacy storage kind {self.storage!r}")

    def get(self, index: int) -> Any:
        index = int(index)
        if not 0 <= index < self.row_count:
            raise IndexError(index)
        valid = self.valid.read(index, index + 1)[0]
        if valid not in (0, 1):
            raise ValueError(f"Invalid null-mask value in column {self.name!r}")
        if not valid:
            return None
        if self.storage == "numeric":
            assert self.values is not None
            return self.values.numeric(index)
        assert self.offsets is not None and self.bytes is not None
        start = int(self.offsets.numeric(index))
        end = int(self.offsets.numeric(index + 1))
        if end < start or end > self.bytes.nbytes:
            raise ValueError(f"Invalid text offsets in column {self.name!r}")
        raw = self.bytes.read(start, end)
        return raw if self.storage == "blob" else raw.decode("utf-8")


class _LegacyTable:
    def __init__(
        self,
        reader: _ReaderHandle,
        cache: _ChunkCache,
        *,
        name: str,
        metadata: Mapping[str, Any],
        index: bool = False,
    ) -> None:
        self.name = name
        self.row_count = int(metadata["row_count"])
        if isinstance(metadata.get("columns"), list):
            self.columns_meta = list(metadata["columns"])
        elif isinstance(metadata.get("schema"), list):
            self.columns_meta = [
                {
                    "name": str(field),
                    "storage": "text" if str(dtype) == "TEXT" else "numeric",
                    "dtype": None if str(dtype) == "TEXT" else str(dtype),
                }
                for field, dtype in metadata["schema"]
            ]
        else:
            raise ValueError(f"Missing column schema for RFS2 table {name!r}")
        tensor_prefix = metadata.get("prefix")
        if tensor_prefix:
            tensor_table = f"{str(tensor_prefix)}/{name}"
        else:
            tensor_root = "hel/legacy_index" if index else "hel/legacy"
            tensor_table = f"{tensor_root}/{name}"
        self.columns = {
            str(column["name"]): _LegacyColumn(
                reader,
                cache,
                revision="",
                table_name=name,
                tensor_prefix=tensor_table,
                descriptor=column,
                row_count=self.row_count,
            )
            for column in self.columns_meta
        }
        self.column_names = tuple(self.columns)
        self.index = bool(index)

    def get(self, index: int) -> dict[str, Any]:
        return {name: column.get(index) for name, column in self.columns.items()}

    def value(self, column: str, index: int) -> Any:
        return self.columns[column].get(index)

    def range_for_prefix(
        self,
        column_names: Sequence[str],
        key: Sequence[Any],
    ) -> tuple[int, int]:
        if len(column_names) != len(key):
            raise ValueError("Index prefix field count does not match key")
        if not column_names:
            return 0, self.row_count
        for name in column_names:
            if name not in self.columns:
                raise KeyError(f"Index {self.name!r} has no column {name!r}")

        def row_prefix(index: int) -> tuple[Any, ...]:
            return tuple(self.columns[name].get(index) for name in column_names)

        target = tuple(key)
        low, high = 0, self.row_count
        while low < high:
            middle = (low + high) // 2
            if row_prefix(middle) < target:
                low = middle + 1
            else:
                high = middle
        begin = low
        low, high = begin, self.row_count
        while low < high:
            middle = (low + high) // 2
            if row_prefix(middle) <= target:
                low = middle + 1
            else:
                high = middle
        return begin, low

    def find_exact(
        self,
        column_names: Sequence[str],
        key: Sequence[Any],
    ) -> dict[str, Any] | None:
        begin, end = self.range_for_prefix(column_names, key)
        if begin >= end:
            return None
        row = self.get(begin)
        if tuple(row[name] for name in column_names) != tuple(key):
            return None
        return row

    def iter_prefix(
        self,
        column_names: Sequence[str],
        key: Sequence[Any],
        *,
        limit: int | None = None,
    ):
        begin, end = self.range_for_prefix(column_names, key)
        if limit is not None:
            end = min(end, begin + max(0, int(limit)))
        for index in range(begin, end):
            yield self.get(index)

    def iter_prefix_reverse(
        self,
        column_names: Sequence[str],
        key: Sequence[Any],
        *,
        limit: int | None = None,
    ):
        """Yield the newest rows in a sorted prefix range without materializing it."""
        begin, end = self.range_for_prefix(column_names, key)
        if limit is not None:
            begin = max(begin, end - max(0, int(limit)))
        for index in range(end - 1, begin - 1, -1):
            yield self.get(index)


class RFS2LegacyGraphView:
    """Read-only lazy view over a DG4 graph already imported into typed RFS2.

    The view maintains only RFS2 metadata and a bounded decompressed chunk
    cache. Table rows are decoded individually. Sorted secondary-index tensors
    support binary-search lookup of contexts, senses, edges and relation
    weights without loading the complete graph into process RAM.
    """

    REQUIRED_INDEXES = (
        "domain_context_index",
        "surface_context_index",
        "paragraph_sentence_index",
        "surface_sense_index",
        "sense_candidate_index",
        "pair_candidate_index",
        "context_source_index",
    )

    def __init__(
        self,
        repository: Any,
        revision: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
        cache: _ChunkCache | None = None,
        reader_pool: _ReaderPool | None = None,
    ) -> None:
        self.repository = repository
        self.store = repository.store
        self.revision = str(revision)
        self.family_graph = self.store.load_family_graph(self.revision)
        metadata = self.family_graph.metadata
        if metadata.get("hel_graph_revision_type") != "legacy_import":
            raise ValueError(f"Revision {revision!r} is not a legacy HEL import")
        self.legacy_tables_meta = metadata.get("legacy_tables")
        self.legacy_indexes_meta = metadata.get("legacy_indexes")
        if not isinstance(self.legacy_tables_meta, dict):
            raise ValueError("Legacy RFS2 revision has no table schema")
        if not isinstance(self.legacy_indexes_meta, dict):
            raise ValueError(
                "Legacy RFS2 revision has no secondary indexes; create a new "
                "typed migration revision with the current migrator"
            )
        missing = [name for name in self.REQUIRED_INDEXES if name not in self.legacy_indexes_meta]
        if missing:
            raise ValueError(
                "Legacy RFS2 revision lacks required indexes: " + ", ".join(missing)
            )

        self.archive_path = self.store._archive_path(self.revision)
        self._owns_reader_pool = reader_pool is None
        self.reader_pool = reader_pool or _ReaderPool()
        self.reader = self.reader_pool.handle(self.archive_path)
        self.cache = cache if cache is not None else _ChunkCache(cache_bytes)
        self.tables = {
            name: _LegacyTable(
                self.reader,
                self.cache,
                name=name,
                metadata=table_meta,
            )
            for name, table_meta in self.legacy_tables_meta.items()
        }
        self.indexes = {
            name: _LegacyTable(
                self.reader,
                self.cache,
                name=name,
                metadata=index_meta,
                index=True,
            )
            for name, index_meta in self.legacy_indexes_meta.items()
        }
        self.boundaries = {
            (str(item["language"]), str(item["label"])): int(item["domain_id"])
            for item in metadata.get("legacy_boundary_domains", [])
        }
        self.progress = dict(metadata.get("legacy_training_progress", {}))
        self.checkpoint = dict(metadata.get("legacy_checkpoint", {}))
        self._closed = False

        self.max_domain_id = self.tables["domains"].value(
            "domain_id", self.tables["domains"].row_count - 1
        ) if self.tables["domains"].row_count else 0
        candidates = self.tables.get("sense_candidates")
        self.max_candidate_id = (
            candidates.value("candidate_id", candidates.row_count - 1)
            if candidates is not None and candidates.row_count else 0
        )

    def domain(self, domain_id: int) -> dict[str, Any] | None:
        table = self.tables["domains"]
        row = table.find_exact(("domain_id",), (int(domain_id),))
        return row

    def surface_domain(self, language: str, normalized: str) -> int | None:
        table = self.tables["surface_index"]
        row = table.find_exact(
            ("language", "normalized"),
            (str(language), str(normalized)),
        )
        return None if row is None else int(row["surface_domain_id"])

    def boundary_domain(self, language: str, role: str) -> int | None:
        return self.boundaries.get((str(language), str(role)))

    def context(self, context_id: int) -> dict[str, Any] | None:
        table = self.tables["context_records"]
        return table.find_exact(("context_domain_id",), (int(context_id),))

    def member(
        self,
        context_id: int,
        position: int,
        role: str,
    ) -> dict[str, Any] | None:
        return self.tables["context_members"].find_exact(
            ("context_id", "position", "role"),
            (int(context_id), int(position), str(role)),
        )

    def training_source(self, source_id: str) -> dict[str, Any] | None:
        table = self.tables["training_sources"]
        return table.find_exact(("source_id",), (str(source_id),))

    def composite(self, left_domain_id: int, right_domain_id: int) -> dict[str, Any] | None:
        table = self.tables["composites"]
        return table.find_exact(
            ("left_domain_id", "right_domain_id"),
            (int(left_domain_id), int(right_domain_id)),
        )

    def domain_depth(self, domain_id: int) -> int:
        domain = self.domain(domain_id)
        if domain is None or domain["kind"] != "composite":
            return 0
        label = str(domain["label"])
        if not label.startswith("compose:"):
            return 0
        parts = label.split(":")
        if len(parts) != 3:
            return 0
        try:
            pair = (int(parts[1]), int(parts[2]))
        except ValueError:
            return 0
        composite = self.composite(*pair)
        return 0 if composite is None else int(composite["depth"])

    def senses_for_surface(self, surface_id: int) -> list[dict[str, Any]]:
        index = self.indexes["surface_sense_index"]
        return list(index.iter_prefix(
            ("surface_domain_id",),
            (int(surface_id),),
        ))

    def sense_candidate_by_key(
        self,
        surface_id: int,
        left_id: int,
        right_id: int,
        context_signature: str,
    ) -> dict[str, Any] | None:
        return self.indexes["sense_candidate_index"].find_exact(
            (
                "surface_domain_id", "left_domain_id", "right_domain_id",
                "context_signature",
            ),
            (int(surface_id), int(left_id), int(right_id), str(context_signature)),
        )

    def sense_candidate_sources(self, candidate_id: int) -> set[str]:
        rows = self.tables["sense_candidate_sources"].iter_prefix(
            ("candidate_id",), (int(candidate_id),)
        )
        return {str(row["source_id"]) for row in rows}

    def sense_occurrence(
        self,
        candidate_id: int,
        source_id: str,
        byte_start: int,
    ) -> dict[str, Any] | None:
        return self.tables["sense_candidate_occurrences"].find_exact(
            ("candidate_id", "source_id", "byte_start"),
            (int(candidate_id), str(source_id), int(byte_start)),
        )

    def sense_occurrences(self, candidate_id: int) -> list[dict[str, Any]]:
        return list(self.tables["sense_candidate_occurrences"].iter_prefix(
            ("candidate_id",), (int(candidate_id),)
        ))

    def pair_candidate(
        self,
        left_domain_id: int,
        right_domain_id: int,
    ) -> dict[str, Any] | None:
        return self.indexes["pair_candidate_index"].find_exact(
            ("left_domain_id", "right_domain_id"),
            (int(left_domain_id), int(right_domain_id)),
        )

    def pair_has_source(self, candidate_id: int, source_id: str) -> bool:
        return self.tables["candidate_sources"].find_exact(
            ("candidate_id", "source_id"),
            (int(candidate_id), str(source_id)),
        ) is not None

    def pair_source_count(self, candidate_id: int) -> int:
        begin, end = self.tables["candidate_sources"].range_for_prefix(
            ("candidate_id",), (int(candidate_id),)
        )
        return end - begin

    def pair_candidate_source_ids(self, candidate_id: int) -> set[str]:
        return {
            str(row["source_id"])
            for row in self.tables["candidate_sources"].iter_prefix(
                ("candidate_id",), (int(candidate_id),)
            )
        }

    def pair_observation_exists(
        self,
        candidate_id: int,
        source_id: str,
        byte_start: int,
    ) -> bool:
        return self.tables["pair_observations"].find_exact(
            ("candidate_id", "source_id", "byte_start"),
            (int(candidate_id), str(source_id), int(byte_start)),
        ) is not None

    def feature_weight(
        self,
        domain_id: int,
        role: str,
        feature_domain_id: int,
    ) -> dict[str, Any] | None:
        return self.tables["feature_weights"].find_exact(
            ("domain_id", "role", "feature_domain_id"),
            (int(domain_id), str(role), int(feature_domain_id)),
        )

    def features_for_domain(self, domain_id: int) -> list[dict[str, Any]]:
        return list(self.tables["feature_weights"].iter_prefix(
            ("domain_id",), (int(domain_id),)
        ))

    def edge(
        self,
        source_domain_id: int,
        target_domain_id: int,
        edge_type: str,
        role: str = "",
        ordinal: int = -1,
    ) -> dict[str, Any] | None:
        return self.tables["domain_edges"].find_exact(
            (
                "source_domain_id", "target_domain_id", "edge_type",
                "role", "ordinal",
            ),
            (
                int(source_domain_id), int(target_domain_id), str(edge_type),
                str(role), int(ordinal),
            ),
        )

    def edges_from(self, source_domain_id: int) -> list[dict[str, Any]]:
        return list(self.tables["domain_edges"].iter_prefix(
            ("source_domain_id",), (int(source_domain_id),)
        ))

    def context_member_hits(
        self,
        domain_ids: Iterable[int],
        *,
        max_per_domain: int = 4096,
        max_total: int = 32768,
    ) -> dict[int, set[int]]:
        result: dict[int, set[int]] = {}
        total = 0
        index_specs = (
            ("domain_context_index", "domain_id"),
            ("surface_context_index", "surface_id"),
        )
        for domain_id in sorted(set(int(value) for value in domain_ids)):
            seen_contexts: set[int] = set()
            for index_name, key_field in index_specs:
                remaining = max_per_domain - len(seen_contexts)
                if remaining <= 0 or total >= max_total:
                    return result
                index = self.indexes[index_name]
                for row in index.iter_prefix(
                    (key_field,),
                    (domain_id,),
                    limit=remaining,
                ):
                    context_id = int(row["context_id"])
                    if context_id in seen_contexts:
                        continue
                    seen_contexts.add(context_id)
                    result.setdefault(context_id, set()).add(domain_id)
                    total += 1
                    if total >= max_total:
                        return result
        return result


    def paragraph_sentences(
        self,
        parent_context_id: int,
        *,
        limit: int = 256,
    ) -> list[dict[str, Any]]:
        index = self.indexes["paragraph_sentence_index"]
        result: list[dict[str, Any]] = []
        for row in index.iter_prefix(
            ("parent_context_id",),
            (int(parent_context_id),),
            limit=limit,
        ):
            context = self.context(int(row["context_domain_id"]))
            if context is not None:
                result.append(context)
        return result

    def statistics(self) -> dict[str, int]:
        return {
            "domains": self.tables["domains"].row_count,
            "surface_domains": self.tables["surface_index"].row_count,
            "sense_domains": self.tables["senses"].row_count,
            "context_domains": self.tables["context_records"].row_count,
            "semantic_edges": self.tables["domain_edges"].row_count,
            "relation_parameters": self.tables["feature_weights"].row_count,
            "composites": self.tables["composites"].row_count,
            "training_sources": self.tables["training_sources"].row_count,
        }

    def close(self) -> None:
        if not self._closed:
            self.cache.clear()
            self.reader.close()
            if self._owns_reader_pool:
                self.reader_pool.close()
            self._closed = True

    def __enter__(self) -> "RFS2LegacyGraphView":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class _RevisionMetadataCache:
    """Small LRU for table directories; old segments retain only revision IDs."""

    def __init__(self, repository: Any, maximum_entries: int = 4) -> None:
        if maximum_entries <= 0:
            raise ValueError("maximum_entries must be positive")
        self.repository = repository
        self.maximum_entries = int(maximum_entries)
        self.entries: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def put(self, revision: str, metadata: Mapping[str, Any]) -> None:
        tables = metadata.get("hel_graph_tables", {})
        if not isinstance(tables, dict):
            raise ValueError(f"Revision {revision!r} has no HEL table directory")
        value = {
            "tables": dict(tables),
            "progress": dict(metadata.get("hel_graph_progress", {})),
            "config": dict(metadata.get("hel_graph_config", {})),
            "revision_type": str(metadata.get("hel_graph_revision_type", "delta")),
        }
        key = str(revision)
        self.entries.pop(key, None)
        self.entries[key] = value
        while len(self.entries) > self.maximum_entries:
            self.entries.popitem(last=False)

    def get(self, revision: str) -> dict[str, Any]:
        key = str(revision)
        value = self.entries.pop(key, None)
        if value is None:
            graph = self.repository.store.load_family_graph(key)
            self.put(key, graph.metadata)
            value = self.entries.pop(key)
        self.entries[key] = value
        return value

    def clear(self) -> None:
        self.entries.clear()


class _TableDescriptorCache:
    """Bounded LRU for materialized table/column descriptors across revisions."""

    def __init__(self, maximum_entries: int = 64) -> None:
        if maximum_entries <= 0:
            raise ValueError("maximum_entries must be positive")
        self.maximum_entries = int(maximum_entries)
        self.entries: OrderedDict[tuple[str, str], _LegacyTable] = OrderedDict()

    def get(
        self,
        reader: _ReaderHandle,
        cache: _ChunkCache,
        *,
        name: str,
        metadata: Mapping[str, Any],
    ) -> _LegacyTable:
        key = (str(reader.path.resolve()), str(name))
        table = self.entries.pop(key, None)
        if table is None:
            table = _LegacyTable(
                reader,
                cache,
                name=name,
                metadata=metadata,
            )
        self.entries[key] = table
        while len(self.entries) > self.maximum_entries:
            self.entries.popitem(last=False)
        return table

    def clear(self) -> None:
        self.entries.clear()


class _LazyTableMap:
    """Lazy table directory backed by bounded revision and descriptor LRUs."""

    def __init__(
        self,
        reader: _ReaderHandle,
        cache: _ChunkCache,
        revision: str,
        metadata_cache: _RevisionMetadataCache,
        table_cache: _TableDescriptorCache,
    ) -> None:
        self.reader = reader
        self.cache = cache
        self.revision = str(revision)
        self.metadata_cache = metadata_cache
        self.table_cache = table_cache

    def get(self, name: str, default: Any = None) -> _LegacyTable | Any:
        metadata = self.metadata_cache.get(self.revision)
        descriptor = metadata["tables"].get(str(name))
        if descriptor is None:
            return default
        return self.table_cache.get(
            self.reader,
            self.cache,
            name=str(name),
            metadata=descriptor,
        )

    def __getitem__(self, name: str) -> _LegacyTable:
        value = self.get(name)
        if value is None:
            raise KeyError(name)
        return value


class _RFS2DeltaSegment:
    """Lazy column reader for one immutable HEL delta/snapshot archive."""

    def __init__(
        self,
        repository: Any,
        revision: str,
        cache: _ChunkCache,
        reader_pool: _ReaderPool,
        metadata_cache: _RevisionMetadataCache,
        table_cache: _TableDescriptorCache,
    ) -> None:
        self.revision = str(revision)
        self.archive_path = repository.store._archive_path(self.revision)
        # Chunks are verified on first read; a full-container scan is
        # deliberately reserved for the explicit revision inspector.
        self.reader = reader_pool.handle(self.archive_path)
        metadata = metadata_cache.get(self.revision)
        self.table_row_counts = {
            str(name): int(descriptor["row_count"])
            for name, descriptor in metadata["tables"].items()
        }
        self.table_bounds = {
            str(name): (
                tuple(descriptor.get("sort_fields", ())),
                tuple(descriptor.get("sort_min", ())),
                tuple(descriptor.get("sort_max", ())),
            )
            for name, descriptor in metadata["tables"].items()
            if descriptor.get("sort_min") is not None
            and descriptor.get("sort_max") is not None
        }
        self.tables = _LazyTableMap(
            self.reader,
            cache,
            self.revision,
            metadata_cache,
            table_cache,
        )
        self.revision_type = str(metadata["revision_type"])
        self.progress = dict(metadata["progress"])
        self.config = dict(metadata["config"])
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.reader.close()
            self._closed = True


class RFS2GraphView:
    """Bounded-memory logical view over an entire HEL RFS2 revision lineage.

    The view keeps only table descriptors, binary-search indexes and a bounded
    decompressed chunk cache. It never materializes the complete semantic graph.
    A legacy SQLite import is treated as an immutable base segment; later HEL
    revisions are read as typed columnar RFS2 deltas. Entity updates use
    last-write-wins semantics, relation edges use additive deltas.
    """

    def __init__(
        self,
        repository: Any,
        revision: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        self.repository = repository
        self.store = repository.store
        self.revision = str(revision)
        self.cache = _ChunkCache(cache_bytes)
        self.reader_pool = _ReaderPool(maximum_open=16)
        self.metadata_cache = _RevisionMetadataCache(repository, maximum_entries=4)
        self.table_cache = _TableDescriptorCache(maximum_entries=16)
        self._domain_support_cache: OrderedDict[int, int] = OrderedDict()
        self._domain_support_cache_limit = 8192
        self._pair_support_cache: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._pair_support_cache_limit = 8192
        self._pair_source_count_cache: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._pair_source_count_cache_limit = 8192
        self._pair_source_presence_cache: OrderedDict[tuple[tuple[int, int], str], bool] = OrderedDict()
        self._pair_source_presence_cache_limit = 32768
        self._pair_observation_cache: OrderedDict[tuple[int, int, str, int], bool] = OrderedDict()
        self._pair_observation_cache_limit = 65536
        self._feature_weight_cache: OrderedDict[
            tuple[int, str, int], dict[str, Any] | None
        ] = OrderedDict()
        self._feature_weight_cache_limit = 65536
        self._edge_cache: OrderedDict[
            tuple[int, int, str, str, int], dict[str, Any] | None
        ] = OrderedDict()
        self._edge_cache_limit = 32768
        self.legacy: RFS2LegacyGraphView | None = None
        self.segments: list[_RFS2DeltaSegment] = []
        self._closed = False

        lineage = self.store.revision_chain(self.revision)
        if not lineage:
            raise ValueError("HEL RFS2 family has an empty revision lineage")

        latest_metadata: dict[str, Any] = {}
        try:
            for item_revision in lineage:
                graph = self.store.load_family_graph(item_revision)
                metadata = graph.metadata
                self.metadata_cache.put(item_revision, metadata)
                if metadata.get("hel_graph_format") != "HEL-DYNAMIC-GRAPH-RFS2":
                    raise ValueError(f"Revision {item_revision!r} is not a HEL graph")
                if int(metadata.get("hel_graph_schema_version", -1)) != 2:
                    raise ValueError(f"Unsupported HEL graph schema in {item_revision}")
                kind = str(metadata.get("hel_graph_revision_type", ""))
                if kind == "legacy_import":
                    if self.legacy is not None:
                        raise ValueError("A HEL lineage may contain only one legacy base")
                    self.legacy = RFS2LegacyGraphView(
                        repository,
                        item_revision,
                        cache_bytes=cache_bytes,
                        cache=self.cache,
                        reader_pool=self.reader_pool,
                    )
                elif kind in {"delta", "snapshot"}:
                    self.segments.append(
                        _RFS2DeltaSegment(
                            repository,
                            item_revision,
                            self.cache,
                            self.reader_pool,
                            self.metadata_cache,
                            self.table_cache,
                        )
                    )
                else:
                    raise ValueError(
                        f"Unknown HEL graph revision type {kind!r} in {item_revision}"
                    )
                if item_revision == self.revision:
                    latest_metadata = dict(metadata)
        except Exception:
            self.close()
            raise

        base_progress = {} if self.legacy is None else self.legacy.progress
        self.progress = dict(
            latest_metadata.get("hel_graph_progress", base_progress)
        )
        self.checkpoint = {} if self.legacy is None else self.legacy.checkpoint
        base_config: dict[str, Any] = {}
        if self.legacy is not None:
            legacy_config = self.checkpoint.get("training_config", {})
            if isinstance(legacy_config, dict):
                base_config = dict(legacy_config.get("training", legacy_config))
        self.config = dict(base_config)
        self.config.update(latest_metadata.get("hel_graph_config", {}))

        base_stats = (
            {
                "domains": 0, "surface_domains": 0, "sense_domains": 0,
                "composites": 0, "context_domains": 0, "semantic_edges": 0,
                "relation_parameters": 0, "pair_observations": 0,
                "training_sources": 0,
            }
            if self.legacy is None else self.legacy.statistics()
        )
        base_max_domain = 0 if self.legacy is None else self.legacy.max_domain_id
        base_max_candidate = 0 if self.legacy is None else self.legacy.max_candidate_id
        self.max_domain_id = int(base_max_domain)
        self.max_candidate_id = int(base_max_candidate)
        for segment in self.segments:
            domains = segment.tables.get("domains")
            if domains is not None and domains.row_count:
                self.max_domain_id = max(
                    self.max_domain_id,
                    int(domains.value("domain_id", domains.row_count - 1)),
                )
            candidates = segment.tables.get("sense_candidates")
            if candidates is not None and candidates.row_count:
                self.max_candidate_id = max(
                    self.max_candidate_id,
                    int(candidates.value("candidate_id", candidates.row_count - 1)),
                )
        self.active_epoch = int(self.progress.get("epoch", 0) or 0)
        self._base_statistics = base_stats
        self._base_max_domain_id = int(base_max_domain)

    def advance_to_revision(
        self,
        revision: str,
        *,
        delta_rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        """Append one committed child delta without reopening the older lineage."""
        revision = str(revision)
        if revision == self.revision:
            return
        graph = self.store.load_family_graph(revision)
        if graph.parent_revision != self.revision:
            raise ValueError(
                f"Cannot advance RFS2 view from {self.revision!r} to non-child "
                f"revision {revision!r}"
            )
        metadata = graph.metadata
        self.metadata_cache.put(revision, metadata)
        if metadata.get("hel_graph_format") != "HEL-DYNAMIC-GRAPH-RFS2":
            raise ValueError(f"Revision {revision!r} is not a HEL graph")
        if int(metadata.get("hel_graph_schema_version", -1)) != 2:
            raise ValueError(f"Unsupported HEL graph schema in {revision}")
        kind = str(metadata.get("hel_graph_revision_type", ""))
        if kind != "delta":
            raise ValueError(
                "Online RFS2 view advancement currently accepts delta revisions only"
            )
        segment = _RFS2DeltaSegment(
            self.repository,
            revision,
            self.cache,
            self.reader_pool,
            self.metadata_cache,
            self.table_cache,
        )
        self.segments.append(segment)
        self.revision = revision
        self.progress = dict(metadata.get("hel_graph_progress", self.progress))
        self.config.update(metadata.get("hel_graph_config", {}))
        self.active_epoch = int(self.progress.get("epoch", self.active_epoch) or 0)
        domains = segment.tables.get("domains")
        if domains is not None and domains.row_count:
            self.max_domain_id = max(
                self.max_domain_id,
                int(domains.value("domain_id", domains.row_count - 1)),
            )
        candidates = segment.tables.get("sense_candidates")
        if candidates is not None and candidates.row_count:
            self.max_candidate_id = max(
                self.max_candidate_id,
                int(candidates.value("candidate_id", candidates.row_count - 1)),
            )
        def iter_new_rows(table_name: str):
            if delta_rows is not None:
                yield from delta_rows.get(table_name, ())
                return
            table = segment.tables.get(table_name)
            if table is not None:
                yield from table.iter_prefix((), ())

        for delta in iter_new_rows("domain_support_deltas"):
            domain_id = int(delta["domain_id"])
            cached_support = self._domain_support_cache.get(domain_id)
            if cached_support is not None:
                self._domain_support_cache[domain_id] = (
                    int(cached_support) + int(delta["increment"])
                )

        for row in iter_new_rows("pair_observations"):
            pair = (
                int(row["left_domain_id"]),
                int(row["right_domain_id"]),
            )
            cached_support = self._pair_support_cache.get(pair)
            if cached_support is not None:
                self._pair_support_cache[pair] = int(cached_support) + 1
            self._pair_source_count_cache.pop(pair, None)
            source_id = str(row["source_id"])
            self._lru_put(
                self._pair_source_presence_cache,
                (pair, source_id),
                True,
                self._pair_source_presence_cache_limit,
            )
            self._lru_put(
                self._pair_observation_cache,
                (pair[0], pair[1], source_id, int(row["byte_start"])),
                True,
                self._pair_observation_cache_limit,
            )

        for row in iter_new_rows("feature_weights"):
            key = (
                int(row["domain_id"]),
                str(row["role"]),
                int(row["feature_domain_id"]),
            )
            if key in self._feature_weight_cache:
                self._lru_put(
                    self._feature_weight_cache,
                    key,
                    dict(row),
                    self._feature_weight_cache_limit,
                )

        for delta in iter_new_rows("edge_deltas"):
            key = (
                int(delta["source_domain_id"]),
                int(delta["target_domain_id"]),
                str(delta["edge_type"]),
                str(delta["role"]),
                int(delta["ordinal"]),
            )
            if key not in self._edge_cache:
                continue
            cached_edge = self._edge_cache.pop(key)
            if cached_edge is None:
                cached_edge = {
                    "source_domain_id": key[0],
                    "target_domain_id": key[1],
                    "edge_type": key[2],
                    "role": key[3],
                    "ordinal": key[4],
                    "count": 0.0,
                    "weight": 0.0,
                }
            cached_edge = dict(cached_edge)
            cached_edge["count"] = (
                float(cached_edge["count"]) + float(delta["count_delta"])
            )
            cached_edge["weight"] = (
                float(cached_edge["weight"]) + float(delta["weight_delta"])
            )
            self._lru_put(
                self._edge_cache,
                key,
                cached_edge,
                self._edge_cache_limit,
            )

    @staticmethod
    def _segment_may_contain(
        segment: _RFS2DeltaSegment,
        table_name: str,
        columns: Sequence[str] | None,
        key: Sequence[Any] | None,
    ) -> bool:
        if columns is None or key is None:
            return True
        bounds = segment.table_bounds.get(str(table_name))
        if bounds is None:
            return True
        sort_fields, minimum, maximum = bounds
        query_columns = tuple(str(field) for field in columns)
        query_key = tuple(key)
        if (
            not query_columns
            or len(query_columns) != len(query_key)
            or query_columns != sort_fields[:len(query_columns)]
        ):
            return True
        lower = minimum[:len(query_key)]
        upper = maximum[:len(query_key)]
        try:
            return lower <= query_key <= upper
        except TypeError:
            # Unknown or mixed legacy values are never used to prune a segment.
            return True

    def _segment_tables(
        self,
        table_name: str,
        columns: Sequence[str] | None = None,
        key: Sequence[Any] | None = None,
    ):
        # Segments are stored oldest-to-newest. Range metadata lets lookups
        # skip immutable revisions that cannot contain the requested key.
        for segment in self.segments:
            if not self._segment_may_contain(segment, table_name, columns, key):
                continue
            table = segment.tables.get(table_name)
            if table is not None:
                yield table

    def _segment_tables_reverse(
        self,
        table_name: str,
        columns: Sequence[str] | None = None,
        key: Sequence[Any] | None = None,
    ):
        # Exact lookups visit newest revisions first and prune by sorted ranges.
        for segment in reversed(self.segments):
            if not self._segment_may_contain(segment, table_name, columns, key):
                continue
            table = segment.tables.get(table_name)
            if table is not None:
                yield table

    @staticmethod
    def _latest_row(
        tables: Iterable[_LegacyTable],
        columns: Sequence[str],
        key: Sequence[Any],
    ) -> dict[str, Any] | None:
        # The input is a lazy newest-to-oldest iterator. Do not materialize
        # every table descriptor in a long revision lineage.
        for table in tables:
            row = table.find_exact(columns, key)
            if row is not None:
                return row
        return None

    def domain(self, domain_id: int) -> dict[str, Any] | None:
        domain_id = int(domain_id)
        row = self._latest_row(
            self._segment_tables_reverse("domains", ("domain_id",), (domain_id,)), ("domain_id",), (domain_id,)
        )
        if row is None:
            row = None if self.legacy is None else self.legacy.domain(domain_id)
        if row is None:
            return None

        # Support is an additive RFS2 delta. Cache only the resolved aggregate;
        # new immutable revisions increment already-cached domain IDs below.
        cached_support = self._domain_support_cache.pop(domain_id, None)
        if cached_support is None:
            support_count = int(row["support_count"])
            for table in self._segment_tables(
                "domain_support_deltas", ("domain_id",), (domain_id,)
            ):
                for delta in table.iter_prefix(("domain_id",), (domain_id,)):
                    support_count += int(delta["increment"])
        else:
            support_count = int(cached_support)
        self._domain_support_cache[domain_id] = support_count
        if len(self._domain_support_cache) > self._domain_support_cache_limit:
            self._domain_support_cache.popitem(last=False)
        if support_count == int(row["support_count"]):
            return row
        result = dict(row)
        result["support_count"] = support_count
        return result

    def domain_by_identity(
        self,
        kind: str,
        label: str,
        language: str,
    ) -> int | None:
        row = self._latest_row(
            self._segment_tables_reverse("domain_identity_index", ("kind", "label", "language"), (str(kind), str(label), str(language or ""))),
            ("kind", "label", "language"),
            (str(kind), str(label), str(language or "")),
        )
        if row is not None:
            return int(row["domain_id"])
        if self.legacy is not None and kind == "boundary":
            return self.legacy.boundary_domain(language, label)
        return None

    def surface_domain(self, language: str, normalized: str) -> int | None:
        row = self._latest_row(
            self._segment_tables_reverse("surface_index", ("language", "normalized"), (str(language), str(normalized))),
            ("language", "normalized"),
            (str(language), str(normalized)),
        )
        if row is not None:
            return int(row["surface_domain_id"])
        return (
            None if self.legacy is None
            else self.legacy.surface_domain(language, normalized)
        )

    def boundary_domain(self, language: str, role: str) -> int | None:
        return self.domain_by_identity("boundary", role, language)

    def context(self, context_id: int) -> dict[str, Any] | None:
        row = self._latest_row(
            self._segment_tables_reverse("contexts", ("context_domain_id",), (int(context_id),)),
            ("context_domain_id",),
            (int(context_id),),
        )
        if row is not None:
            return row
        return None if self.legacy is None else self.legacy.context(context_id)

    def member(
        self,
        context_id: int,
        position: int,
        role: str,
    ) -> dict[str, Any] | None:
        key = (int(context_id), int(position), str(role))
        row = self._latest_row(
            self._segment_tables_reverse("members", ("context_id", "position", "role"), key),
            ("context_id", "position", "role"),
            key,
        )
        if row is not None:
            return row
        return None if self.legacy is None else self.legacy.member(*key)

    def context_by_region(
        self,
        source_id: str,
        source_sha256: str,
        kind: str,
        byte_start: int,
        byte_end: int,
    ) -> int | None:
        key = (
            str(source_id), str(source_sha256), str(kind),
            int(byte_start), int(byte_end),
        )
        row = self._latest_row(
            self._segment_tables_reverse("context_source_index", ("source_id", "source_sha256", "kind", "byte_start", "byte_end"), key),
            ("source_id", "source_sha256", "kind", "byte_start", "byte_end"),
            key,
        )
        if row is not None:
            return int(row["context_domain_id"])
        if self.legacy is not None:
            index = self.legacy.indexes.get("context_source_index")
            if index is not None:
                row = index.find_exact(
                    ("source_id", "source_sha256", "kind", "byte_start", "byte_end"),
                    key,
                )
                if row is not None:
                    return int(row["context_domain_id"])
        return None

    def training_source(self, source_id: str) -> dict[str, Any] | None:
        row = self._latest_row(
            self._segment_tables_reverse("training_sources", ("source_id",), (str(source_id),)),
            ("source_id",), (str(source_id),)
        )
        if row is not None:
            return row
        return None if self.legacy is None else self.legacy.training_source(source_id)

    def composite(self, left_domain_id: int, right_domain_id: int) -> dict[str, Any] | None:
        key = (int(left_domain_id), int(right_domain_id))
        row = self._latest_row(
            self._segment_tables_reverse("composites", ("left_domain_id", "right_domain_id"), key),
            ("left_domain_id", "right_domain_id"),
            key,
        )
        if row is not None:
            return row
        return None if self.legacy is None else self.legacy.composite(*key)

    def domain_depth(self, domain_id: int) -> int:
        domain = self.domain(domain_id)
        if domain is None or domain["kind"] != "composite":
            return 0
        label = str(domain["label"])
        if not label.startswith("compose:"):
            return 0
        parts = label.split(":")
        if len(parts) != 3:
            return 0
        try:
            pair = (int(parts[1]), int(parts[2]))
        except ValueError:
            return 0
        composite = self.composite(*pair)
        return 0 if composite is None else int(composite["depth"])

    def senses_for_surface(self, surface_id: int) -> list[dict[str, Any]]:
        rows: dict[int, dict[str, Any]] = {}
        if self.legacy is not None:
            for row in self.legacy.senses_for_surface(surface_id):
                rows[int(row["sense_id"])] = dict(row)
        for table in self._segment_tables("senses", ("surface_domain_id",), (int(surface_id),)):
            for row in table.iter_prefix(
                ("surface_domain_id",), (int(surface_id),)
            ):
                rows[int(row["sense_id"])] = row
        return sorted(
            rows.values(),
            key=lambda row: (int(row["ordinal"]), int(row["sense_id"])),
        )

    def sense_candidate_by_key(
        self,
        surface_id: int,
        left_id: int,
        right_id: int,
        context_signature: str,
    ) -> dict[str, Any] | None:
        key = (int(surface_id), int(left_id), int(right_id), str(context_signature))
        row = self._latest_row(
            self._segment_tables_reverse("sense_candidate_index", ("surface_domain_id", "left_domain_id", "right_domain_id", "context_signature"), key),
            (
                "surface_domain_id", "left_domain_id", "right_domain_id",
                "context_signature",
            ),
            key,
        )
        if row is not None:
            candidate_id = int(row["candidate_id"])
            candidate = self._latest_row(
                self._segment_tables_reverse("sense_candidates", ("candidate_id",), (candidate_id,)),
                ("candidate_id",),
                (candidate_id,),
            )
            if candidate is not None:
                return candidate
        return (
            None if self.legacy is None
            else self.legacy.sense_candidate_by_key(*key)
        )

    def sense_candidate_sources(self, candidate_id: int) -> set[str]:
        sources: set[str] = set()
        if self.legacy is not None:
            sources.update(self.legacy.sense_candidate_sources(candidate_id))
        for table in self._segment_tables("sense_occurrences", ("candidate_id",), (int(candidate_id),)):
            for row in table.iter_prefix(("candidate_id",), (int(candidate_id),)):
                sources.add(str(row["source_id"]))
        return sources

    def sense_occurrence(
        self,
        candidate_id: int,
        source_id: str,
        byte_start: int,
    ) -> dict[str, Any] | None:
        key = (int(candidate_id), str(source_id), int(byte_start))
        row = self._latest_row(
            self._segment_tables_reverse("sense_occurrences", ("candidate_id", "source_id", "byte_start"), key),
            ("candidate_id", "source_id", "byte_start"),
            key,
        )
        if row is not None:
            return row
        return None if self.legacy is None else self.legacy.sense_occurrence(*key)

    def sense_occurrences(self, candidate_id: int) -> list[dict[str, Any]]:
        rows: dict[tuple[int, str, int], dict[str, Any]] = {}
        if self.legacy is not None:
            for row in self.legacy.sense_occurrences(candidate_id):
                key = (
                    int(row["candidate_id"]), str(row["source_id"]),
                    int(row["byte_start"]),
                )
                rows[key] = dict(row)
        for table in self._segment_tables(
            "sense_occurrences", ("candidate_id",), (int(candidate_id),)
        ):
            for row in table.iter_prefix(("candidate_id",), (int(candidate_id),)):
                key = (
                    int(row["candidate_id"]), str(row["source_id"]),
                    int(row["byte_start"]),
                )
                rows[key] = row
        return list(rows.values())

    def pair_candidate(
        self,
        left_domain_id: int,
        right_domain_id: int,
    ) -> dict[str, Any] | None:
        pair = (int(left_domain_id), int(right_domain_id))
        base = None if self.legacy is None else self.legacy.pair_candidate(*pair)
        support_count = self.pair_support_for_pair(*pair)
        if support_count <= 0 and base is None:
            return None
        if base is not None:
            return {
                **base,
                "support_count": support_count,
            }
        return {
            "candidate_id": -1,
            "left_domain_id": pair[0],
            "right_domain_id": pair[1],
            "support_count": support_count,
        }

    def _new_pair_rows(self, left_id: int, right_id: int):
        pair = (int(left_id), int(right_id))
        for table in self._segment_tables("pair_observations", ("left_domain_id", "right_domain_id"), pair):
            yield from table.iter_prefix(
                ("left_domain_id", "right_domain_id"), pair
            )

    @staticmethod
    def _lru_put(
        cache: OrderedDict[Any, Any],
        key: Any,
        value: Any,
        maximum_entries: int,
    ) -> None:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > maximum_entries:
            cache.popitem(last=False)

    def pair_support_for_pair(self, left_domain_id: int, right_domain_id: int) -> int:
        pair = (int(left_domain_id), int(right_domain_id))
        cached = self._pair_support_cache.pop(pair, None)
        if cached is not None:
            self._pair_support_cache[pair] = cached
            return int(cached)
        base = None if self.legacy is None else self.legacy.pair_candidate(*pair)
        result = (0 if base is None else int(base["support_count"])) + sum(
            1 for _ in self._new_pair_rows(*pair)
        )
        self._lru_put(
            self._pair_support_cache,
            pair,
            result,
            self._pair_support_cache_limit,
        )
        return result

    def pair_source_count_for_pair(self, left_domain_id: int, right_domain_id: int) -> int:
        pair = (int(left_domain_id), int(right_domain_id))
        cached = self._pair_source_count_cache.pop(pair, None)
        if cached is not None:
            self._pair_source_count_cache[pair] = cached
            return int(cached)
        base = None if self.legacy is None else self.legacy.pair_candidate(*pair)
        base_count = (
            0 if base is None
            else self.legacy.pair_source_count(int(base["candidate_id"]))
        )
        base_sources = set()
        if base is not None:
            base_sources = self.legacy.pair_candidate_source_ids(
                int(base["candidate_id"])
            )
        new_sources = {
            str(row["source_id"])
            for row in self._new_pair_rows(*pair)
            if str(row["source_id"]) not in base_sources
        }
        result = base_count + len(new_sources)
        self._lru_put(
            self._pair_source_count_cache,
            pair,
            result,
            self._pair_source_count_cache_limit,
        )
        return result

    def pair_has_source_for_pair(
        self,
        left_domain_id: int,
        right_domain_id: int,
        source_id: str,
    ) -> bool:
        pair = (int(left_domain_id), int(right_domain_id))
        key = (pair, str(source_id))
        if key in self._pair_source_presence_cache:
            cached = self._pair_source_presence_cache.pop(key)
            self._pair_source_presence_cache[key] = cached
            return bool(cached)
        found = False
        if self.legacy is not None:
            base = self.legacy.pair_candidate(*pair)
            if base is not None and self.legacy.pair_has_source(
                int(base["candidate_id"]), source_id
            ):
                found = True
        if not found:
            found = any(
                str(row["source_id"]) == str(source_id)
                for row in self._new_pair_rows(*pair)
            )
        self._lru_put(
            self._pair_source_presence_cache,
            key,
            found,
            self._pair_source_presence_cache_limit,
        )
        return found

    def pair_observation_exists_for_pair(
        self,
        left_domain_id: int,
        right_domain_id: int,
        source_id: str,
        byte_start: int,
    ) -> bool:
        pair = (int(left_domain_id), int(right_domain_id))
        key = (pair[0], pair[1], str(source_id), int(byte_start))
        if key in self._pair_observation_cache:
            cached = self._pair_observation_cache.pop(key)
            self._pair_observation_cache[key] = cached
            return bool(cached)
        found = False
        if self.legacy is not None:
            base = self.legacy.pair_candidate(*pair)
            if base is not None and self.legacy.pair_observation_exists(
                int(base["candidate_id"]), source_id, byte_start
            ):
                found = True
        if not found:
            found = any(
                str(row["source_id"]) == str(source_id)
                and int(row["byte_start"]) == int(byte_start)
                for row in self._new_pair_rows(*pair)
            )
        self._lru_put(
            self._pair_observation_cache,
            key,
            found,
            self._pair_observation_cache_limit,
        )
        return found

    def feature_weight(
        self,
        domain_id: int,
        role: str,
        feature_domain_id: int,
    ) -> dict[str, Any] | None:
        key = (int(domain_id), str(role), int(feature_domain_id))
        if key in self._feature_weight_cache:
            cached = self._feature_weight_cache.pop(key)
            self._feature_weight_cache[key] = cached
            return None if cached is None else dict(cached)
        row = self._latest_row(
            self._segment_tables_reverse("feature_weights", ("domain_id", "role", "feature_domain_id"), key),
            ("domain_id", "role", "feature_domain_id"),
            key,
        )
        if row is None and self.legacy is not None:
            row = self.legacy.feature_weight(*key)
        cached_row = None if row is None else dict(row)
        self._lru_put(
            self._feature_weight_cache,
            key,
            cached_row,
            self._feature_weight_cache_limit,
        )
        return None if cached_row is None else dict(cached_row)

    def features_for_domain(self, domain_id: int) -> list[dict[str, Any]]:
        rows: dict[tuple[int, str, int], dict[str, Any]] = {}
        if self.legacy is not None:
            for row in self.legacy.features_for_domain(domain_id):
                key = (
                    int(row["domain_id"]), str(row["role"]),
                    int(row["feature_domain_id"]),
                )
                rows[key] = dict(row)
        for table in self._segment_tables("feature_weights", ("domain_id",), (int(domain_id),)):
            for row in table.iter_prefix(("domain_id",), (int(domain_id),)):
                key = (
                    int(row["domain_id"]), str(row["role"]),
                    int(row["feature_domain_id"]),
                )
                rows[key] = row
        return list(rows.values())

    def edge(
        self,
        source_domain_id: int,
        target_domain_id: int,
        edge_type: str,
        role: str = "",
        ordinal: int = -1,
    ) -> dict[str, Any] | None:
        key = (
            int(source_domain_id), int(target_domain_id), str(edge_type),
            str(role), int(ordinal),
        )
        if key in self._edge_cache:
            cached = self._edge_cache.pop(key)
            self._edge_cache[key] = cached
            return None if cached is None else dict(cached)

        result = None if self.legacy is None else self.legacy.edge(*key)
        for table in self._segment_tables("edges", ("source_domain_id", "target_domain_id", "edge_type", "role", "ordinal"), key):
            snapshot_edge = table.find_exact(
                (
                    "source_domain_id", "target_domain_id", "edge_type",
                    "role", "ordinal",
                ),
                key,
            )
            if snapshot_edge is not None:
                result = snapshot_edge
        total_count = 0.0 if result is None else float(result["count"])
        total_weight = 0.0 if result is None else float(result["weight"])
        found = result is not None
        for table in self._segment_tables("edge_deltas", ("source_domain_id", "target_domain_id", "edge_type", "role", "ordinal"), key):
            row = table.find_exact(
                (
                    "source_domain_id", "target_domain_id", "edge_type",
                    "role", "ordinal",
                ),
                key,
            )
            if row is None:
                continue
            found = True
            total_count += float(row["count_delta"])
            total_weight += float(row["weight_delta"])
        resolved = None if not found else {
            "source_domain_id": key[0],
            "target_domain_id": key[1],
            "edge_type": key[2],
            "role": key[3],
            "ordinal": key[4],
            "count": total_count,
            "weight": total_weight,
        }
        cached = None if resolved is None else dict(resolved)
        self._lru_put(
            self._edge_cache,
            key,
            cached,
            self._edge_cache_limit,
        )
        return None if cached is None else dict(cached)


    def edges_from(self, source_domain_id: int) -> list[dict[str, Any]]:
        key_id = int(source_domain_id)
        edges: dict[tuple[int, int, str, str, int], dict[str, Any]] = {}
        if self.legacy is not None:
            for row in self.legacy.edges_from(key_id):
                key = (
                    int(row["source_domain_id"]), int(row["target_domain_id"]),
                    str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
                )
                edges[key] = dict(row)
        for table in self._segment_tables("edges", ("source_domain_id",), (key_id,)):
            for row in table.iter_prefix(("source_domain_id",), (key_id,)):
                key = (
                    int(row["source_domain_id"]), int(row["target_domain_id"]),
                    str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
                )
                edges[key] = dict(row)
        for table in self._segment_tables("edge_deltas", ("source_domain_id",), (key_id,)):
            for row in table.iter_prefix(("source_domain_id",), (key_id,)):
                key = (
                    int(row["source_domain_id"]), int(row["target_domain_id"]),
                    str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
                )
                current = edges.get(key)
                if current is None:
                    current = {
                        "source_domain_id": key[0], "target_domain_id": key[1],
                        "edge_type": key[2], "role": key[3], "ordinal": key[4],
                        "count": 0.0, "weight": 0.0,
                    }
                    edges[key] = current
                current["count"] += float(row["count_delta"])
                current["weight"] += float(row["weight_delta"])
        return list(edges.values())

    def context_member_hits(
        self,
        domain_ids: Iterable[int],
        *,
        max_per_domain: int = 4096,
        max_total: int = 32768,
    ) -> dict[int, set[int]]:
        result: dict[int, set[int]] = {}
        requested = sorted(set(int(value) for value in domain_ids))
        seen_by_domain: dict[int, set[int]] = {}
        total = 0

        if self.legacy is not None:
            base = self.legacy.context_member_hits(
                requested,
                max_per_domain=max_per_domain,
                max_total=max_total,
            )
            result.update(base)
            for context_id, hits in base.items():
                for domain_id in hits:
                    seen_by_domain.setdefault(domain_id, set()).add(context_id)
            total = sum(len(values) for values in seen_by_domain.values())

        index_specs = (
            ("domain_context_index", "domain_id"),
            ("surface_context_index", "surface_id"),
        )
        for domain_id in requested:
            seen_contexts = seen_by_domain.setdefault(domain_id, set())
            remaining_domain = max_per_domain - len(seen_contexts)
            if remaining_domain <= 0:
                continue
            for table_name, key_field in index_specs:
                if total >= max_total or remaining_domain <= 0:
                    return result
                for table in self._segment_tables(table_name, (key_field,), (domain_id,)):
                    remaining_total = max_total - total
                    take = min(remaining_domain, remaining_total)
                    if take <= 0:
                        return result
                    for row in table.iter_prefix(
                        (key_field,), (domain_id,), limit=None
                    ):
                        context_id = int(row["context_id"])
                        if context_id in seen_contexts:
                            continue
                        seen_contexts.add(context_id)
                        result.setdefault(context_id, set()).add(domain_id)
                        total += 1
                        remaining_domain -= 1
                        if total >= max_total or remaining_domain <= 0:
                            break
                if total >= max_total:
                    return result
        return result


    def paragraph_sentences(
        self,
        parent_context_id: int,
        *,
        limit: int = 256,
    ) -> list[dict[str, Any]]:
        rows: dict[int, dict[str, Any]] = {}
        if self.legacy is not None:
            for row in self.legacy.paragraph_sentences(parent_context_id, limit=limit):
                rows[int(row["context_domain_id"])] = row
        for table in self._segment_tables("paragraph_sentence_index", ("parent_context_id",), (int(parent_context_id),)):
            for item in table.iter_prefix(
                ("parent_context_id",), (int(parent_context_id),), limit=limit
            ):
                context = self.context(int(item["context_domain_id"]))
                if context is not None:
                    rows[int(context["context_domain_id"])] = context
        result = sorted(rows.values(), key=lambda row: int(row["byte_start"]))
        return result[:max(0, int(limit))]

    def agent_version_row(
        self,
        agent_id: str,
        version: str,
    ) -> dict[str, Any] | None:
        return self._latest_row(
            self._segment_tables_reverse("agent_versions", ("agent_id", "version"), (str(agent_id), str(version))),
            ("agent_id", "version"),
            (str(agent_id), str(version)),
        )

    def agent_versions_for(self, agent_id: str) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for table in self._segment_tables("agent_versions", ("agent_id",), (str(agent_id),)):
            for row in table.iter_prefix(("agent_id",), (str(agent_id),)):
                rows[str(row["version"])] = row
        return [rows[key] for key in sorted(rows)]

    def active_agent_version_row(self, agent_id: str) -> dict[str, Any] | None:
        return self._latest_row(
            self._segment_tables_reverse("agent_active", ("agent_id",), (str(agent_id),)),
            ("agent_id",),
            (str(agent_id),),
        )

    def agent_lifecycle_events(
        self,
        agent_id: str,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        newest_first: list[dict[str, Any]] = []
        for table in self._segment_tables_reverse("agent_lifecycle_events", ("agent_id",), (str(agent_id),)):
            remaining = limit - len(newest_first)
            if remaining <= 0:
                break
            newest_first.extend(
                table.iter_prefix_reverse(
                    ("agent_id",), (str(agent_id),), limit=remaining
                )
            )
        return list(reversed(newest_first))

    def statistics(self) -> dict[str, int]:
        stats = dict(self._base_statistics)
        stats["pair_observations"] = (
            0 if self.legacy is None
            else int(self.legacy.tables["pair_observations"].row_count)
        )
        stats["domains"] = (
            int(stats["domains"])
            + max(0, self.max_domain_id - self._base_max_domain_id)
        )

        def row_count(table_name: str) -> int:
            return sum(
                segment.table_row_counts.get(table_name, 0)
                for segment in self.segments
            )

        stats["surface_domains"] += row_count("surface_index")
        stats["sense_domains"] += row_count("senses")
        stats["composites"] += row_count("composites")
        stats["context_domains"] += row_count("contexts")
        stats["semantic_edges"] += (
            row_count("edges") + row_count("edge_deltas")
        )
        stats["relation_parameters"] += row_count("feature_weights")
        stats["pair_observations"] += row_count("pair_observations")
        stats["training_sources"] += row_count("training_sources")
        return stats

    def close(self) -> None:
        if self._closed:
            return
        for segment in self.segments:
            segment.close()
        if self.legacy is not None:
            self.legacy.close()
        self.cache.clear()
        self.table_cache.clear()
        self.metadata_cache.clear()
        self._domain_support_cache.clear()
        self._pair_support_cache.clear()
        self._pair_source_count_cache.clear()
        self._pair_source_presence_cache.clear()
        self._pair_observation_cache.clear()
        self._feature_weight_cache.clear()
        self._edge_cache.clear()
        self.reader_pool.close()
        self._closed = True

    def __enter__(self) -> "RFS2GraphView":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["RFS2LegacyGraphView", "RFS2GraphView"]
