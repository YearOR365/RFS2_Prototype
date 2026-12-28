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


class _ChunkCache:
    def __init__(self, maximum_bytes: int = 32 * 1024 * 1024) -> None:
        if maximum_bytes <= 0:
            raise ValueError("maximum_bytes must be positive")
        self.maximum_bytes = int(maximum_bytes)
        self.bytes_used = 0
        self.entries: OrderedDict[str, bytes] = OrderedDict()

    def get(self, reader: RFS2Reader, chunk_id: str) -> bytes:
        cached = self.entries.pop(chunk_id, None)
        if cached is not None:
            self.entries[chunk_id] = cached
            return cached
        value = reader.read_chunk(chunk_id)
        if len(value) <= self.maximum_bytes:
            self.entries[chunk_id] = value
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
        reader: RFS2Reader,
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
        reader: RFS2Reader,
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
        reader: RFS2Reader,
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
    )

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
        self.reader = RFS2Reader(self.archive_path)
        self.cache = _ChunkCache(cache_bytes)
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
        index_specs = (
            ("domain_context_index", "domain_id"),
            ("surface_context_index", "surface_id"),
        )
        total = 0
        for domain_id in sorted(set(int(value) for value in domain_ids)):
            for index_name, key_field in index_specs:
                index = self.indexes[index_name]
                for row in index.iter_prefix(
                    (key_field,),
                    (domain_id,),
                    limit=max_per_domain,
                ):
                    context_id = int(row["context_id"])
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
            self._closed = True

    def __enter__(self) -> "RFS2LegacyGraphView":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["RFS2LegacyGraphView"]
