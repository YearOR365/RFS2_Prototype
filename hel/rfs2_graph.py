"""Versioned columnar HEL cognitive graph stored in RFS2 tensors."""
from __future__ import annotations

import struct
from typing import Any, Mapping, Sequence

from rfs2.hel_native_store import RFS2HelStore, TensorPayload


HEL_GRAPH_FORMAT = "HEL-DYNAMIC-GRAPH-RFS2"
HEL_GRAPH_SCHEMA_VERSION = 2

NUMERIC_FORMATS = {
    "U8": ("B", 1),
    "U16": ("H", 2),
    "U32": ("I", 4),
    "U64": ("Q", 8),
    "I64": ("q", 8),
    "F64": ("d", 8),
}

TABLE_SCHEMAS: dict[str, tuple[tuple[str, str], ...]] = {
    "domains": (
        ("domain_id", "U64"), ("kind", "TEXT"), ("label", "TEXT"),
        ("language", "TEXT"), ("status", "TEXT"), ("support_count", "U64"),
        ("created_epoch", "U64"), ("created_at", "F64"),
    ),
    "surface_index": (
        ("language", "TEXT"), ("normalized", "TEXT"), ("surface_domain_id", "U64"),
    ),
    "contexts": (
        ("context_domain_id", "U64"), ("kind", "TEXT"),
        ("parent_context_id", "I64"), ("source_id", "TEXT"),
        ("source_sha256", "TEXT"), ("language", "TEXT"),
        ("byte_start", "U64"), ("byte_end", "U64"), ("content", "TEXT"),
        ("epoch", "U64"),
    ),
    "members": (
        ("context_id", "U64"), ("position", "U64"), ("role", "TEXT"),
        ("domain_id", "U64"), ("surface_id", "I64"), ("sense_id", "I64"),
        ("byte_start", "U64"), ("byte_end", "U64"),
    ),
    "edges": (
        ("source_domain_id", "U64"), ("target_domain_id", "U64"),
        ("edge_type", "TEXT"), ("role", "TEXT"), ("ordinal", "I64"),
        ("count", "F64"), ("weight", "F64"),
    ),
    "edge_deltas": (
        ("source_domain_id", "U64"), ("target_domain_id", "U64"),
        ("edge_type", "TEXT"), ("role", "TEXT"), ("ordinal", "I64"),
        ("count_delta", "F64"), ("weight_delta", "F64"),
    ),
    "composites": (
        ("left_domain_id", "U64"), ("right_domain_id", "U64"),
        ("composite_domain_id", "U64"), ("depth", "U64"),
        ("support_count", "U64"), ("source_count", "U64"),
    ),
    "pair_observations": (
        ("left_domain_id", "U64"), ("right_domain_id", "U64"),
        ("source_id", "TEXT"), ("byte_start", "U64"), ("epoch", "U64"),
    ),
    "senses": (
        ("sense_id", "U64"), ("surface_domain_id", "U64"),
        ("ordinal", "U64"), ("support_count", "U64"), ("status", "TEXT"),
    ),
    "sense_candidates": (
        ("candidate_id", "U64"), ("surface_domain_id", "U64"),
        ("left_domain_id", "I64"), ("right_domain_id", "I64"),
        ("support_count", "U64"), ("status", "TEXT"),
        ("promoted_sense_id", "I64"), ("context_signature", "TEXT"),
    ),
    "sense_occurrences": (
        ("candidate_id", "U64"), ("source_id", "TEXT"),
        ("byte_start", "U64"), ("context_id", "U64"), ("position", "U64"),
    ),
    "sense_candidate_index": (
        ("surface_domain_id", "U64"), ("left_domain_id", "I64"),
        ("right_domain_id", "I64"), ("context_signature", "TEXT"),
        ("candidate_id", "U64"),
    ),
    "feature_weights": (
        ("domain_id", "U64"), ("role", "TEXT"),
        ("feature_domain_id", "U64"), ("weight", "F64"),
        ("positive_count", "U64"), ("negative_count", "U64"),
    ),
    "training_sources": (
        ("source_id", "TEXT"), ("source_sha256", "TEXT"),
        ("language", "TEXT"), ("split", "TEXT"),
        ("last_epoch", "U64"), ("byte_count", "U64"),
    ),
    "domain_support_deltas": (
        ("domain_id", "U64"), ("increment", "U64"),
    ),
    "graph_meta": (
        ("key", "TEXT"), ("value", "TEXT"),
    ),
    "agent_versions": (
        ("agent_id", "TEXT"), ("version", "TEXT"),
        ("executor_id", "TEXT"), ("artifact_uri", "TEXT"),
        ("artifact_sha256", "TEXT"), ("capabilities_json", "TEXT"),
        ("status", "TEXT"), ("quality_score", "F64"),
        ("resources_json", "TEXT"), ("provenance_json", "TEXT"),
        ("validation_evidence_json", "TEXT"),
        ("created_at", "TEXT"), ("updated_at", "TEXT"),
    ),
    "agent_active": (
        ("agent_id", "TEXT"), ("version", "TEXT"),
        ("previous_version", "TEXT"),
    ),
    "agent_lifecycle_events": (
        ("event_id", "TEXT"), ("agent_id", "TEXT"),
        ("version", "TEXT"), ("action", "TEXT"),
        ("from_status", "TEXT"), ("to_status", "TEXT"),
        ("actor_id", "TEXT"), ("occurred_at", "TEXT"),
        ("evidence_sha256", "TEXT"), ("details_json", "TEXT"),
    ),
    "domain_context_index": (
        ("domain_id", "U64"), ("context_id", "U64"),
    ),
    "surface_context_index": (
        ("surface_id", "U64"), ("context_id", "U64"),
    ),
    "paragraph_sentence_index": (
        ("parent_context_id", "U64"), ("byte_start", "U64"),
        ("context_domain_id", "U64"),
    ),
    "domain_identity_index": (
        ("kind", "TEXT"), ("label", "TEXT"),
        ("language", "TEXT"), ("domain_id", "U64"),
    ),
    "context_source_index": (
        ("source_id", "TEXT"), ("source_sha256", "TEXT"),
        ("kind", "TEXT"), ("byte_start", "U64"),
        ("byte_end", "U64"), ("context_domain_id", "U64"),
    ),
}

DELTA_TABLES = frozenset({
    "domains", "surface_index", "contexts", "members", "edge_deltas",
    "composites", "pair_observations", "senses", "sense_candidates",
    "sense_occurrences", "sense_candidate_index", "feature_weights", "training_sources",
    "domain_support_deltas", "graph_meta", "agent_versions",
    "agent_active", "agent_lifecycle_events", "domain_context_index",
    "surface_context_index", "paragraph_sentence_index",
    "domain_identity_index", "context_source_index",
})
SNAPSHOT_TABLES = frozenset({
    "domains", "surface_index", "contexts", "members", "edges",
    "composites", "pair_observations", "senses", "sense_candidates",
    "sense_occurrences", "sense_candidate_index", "feature_weights", "training_sources", "graph_meta",
    "agent_versions", "agent_active", "agent_lifecycle_events",
    "domain_context_index", "surface_context_index", "paragraph_sentence_index",
    "domain_identity_index", "context_source_index",
})

TABLE_SORT_KEYS: dict[str, tuple[str, ...]] = {
    "domains": ("domain_id",),
    "surface_index": ("language", "normalized"),
    "contexts": ("context_domain_id",),
    "members": ("context_id", "position", "role"),
    "edges": ("source_domain_id", "target_domain_id", "edge_type", "role", "ordinal"),
    "edge_deltas": ("source_domain_id", "target_domain_id", "edge_type", "role", "ordinal"),
    "composites": ("left_domain_id", "right_domain_id"),
    "pair_observations": ("left_domain_id", "right_domain_id", "source_id", "byte_start"),
    "senses": ("surface_domain_id", "ordinal", "sense_id"),
    "sense_candidates": ("candidate_id",),
    "sense_candidate_index": ("surface_domain_id", "left_domain_id", "right_domain_id", "context_signature", "candidate_id"),
    "sense_occurrences": ("candidate_id", "source_id", "byte_start"),
    "feature_weights": ("domain_id", "role", "feature_domain_id"),
    "training_sources": ("source_id",),
    "domain_support_deltas": ("domain_id",),
    "graph_meta": ("key",),
    "agent_versions": ("agent_id", "version"),
    "agent_active": ("agent_id",),
    "agent_lifecycle_events": ("agent_id", "occurred_at", "event_id"),
    "domain_context_index": ("domain_id", "context_id"),
    "surface_context_index": ("surface_id", "context_id"),
    "paragraph_sentence_index": ("parent_context_id", "byte_start", "context_domain_id"),
    "domain_identity_index": ("kind", "label", "language", "domain_id"),
    "context_source_index": ("source_id", "source_sha256", "kind", "byte_start", "byte_end", "context_domain_id"),
}


def _pack_numeric(values: Sequence[Any], dtype: str) -> bytes:
    try:
        fmt, _ = NUMERIC_FORMATS[dtype]
    except KeyError as exc:
        raise ValueError(f"Unknown HEL graph numeric dtype: {dtype}") from exc
    if not values:
        return b""
    return struct.pack("<" + fmt * len(values), *values)


def _text_bytes(value: Any) -> bytes:
    if value is None:
        return b""
    return value.encode("utf-8") if isinstance(value, str) else bytes(value)


def _iter_numeric_column(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    dtype: str,
    *,
    block_rows: int = 16384,
):
    values: list[Any] = []
    is_float = dtype.startswith("F")
    for row in rows:
        value = row.get(field)
        if value is None:
            value = 0.0 if is_float else 0
        values.append(float(value) if is_float else int(value))
        if len(values) >= block_rows:
            yield _pack_numeric(values, dtype)
            values.clear()
    if values:
        yield _pack_numeric(values, dtype)


def _iter_validity_column(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    *,
    block_rows: int = 65536,
):
    values = bytearray()
    for row in rows:
        values.append(1 if row.get(field) is not None else 0)
        if len(values) >= block_rows:
            yield bytes(values)
            values.clear()
    if values:
        yield bytes(values)


def _iter_text_offsets(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    *,
    block_rows: int = 16384,
):
    offsets: list[int] = [0]
    running = 0
    for row in rows:
        running += len(_text_bytes(row.get(field)))
        offsets.append(running)
        if len(offsets) >= block_rows:
            # RFS2Writer concatenates blocks into one tensor stream. Do not
            # repeat the shared boundary: the previous block already emitted it.
            yield _pack_numeric(offsets, "U64")
            offsets.clear()
    if offsets:
        yield _pack_numeric(offsets, "U64")


def _iter_text_payload(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    *,
    block_bytes: int = 4 * 1024 * 1024,
):
    buffer = bytearray()
    for row in rows:
        raw = _text_bytes(row.get(field))
        cursor = 0
        while cursor < len(raw):
            take = min(block_bytes - len(buffer), len(raw) - cursor)
            buffer.extend(raw[cursor:cursor + take])
            cursor += take
            if len(buffer) >= block_bytes:
                yield bytes(buffer)
                buffer.clear()
    if buffer:
        yield bytes(buffer)


def _encode_table(
    table: str,
    rows: Sequence[Mapping[str, Any]],
    prefix: str,
) -> list[TensorPayload]:
    try:
        schema = TABLE_SCHEMAS[table]
    except KeyError as exc:
        raise ValueError(f"Unknown HEL graph table: {table}") from exc
    payloads: list[TensorPayload] = []
    row_count = len(rows)
    for field, dtype in schema:
        logical_name = f"{prefix}/{table}/{field}"
        if dtype == "TEXT":
            payload_size = sum(len(_text_bytes(row.get(field))) for row in rows)
            payloads.append(TensorPayload(
                name=logical_name + ".offsets",
                dtype="U64",
                shape=(row_count + 1,),
                blocks=_iter_text_offsets(rows, field),
                metadata={"table": table, "column": field, "role": "offsets"},
            ))
            payloads.append(TensorPayload(
                name=logical_name + ".bytes",
                dtype="U8",
                shape=(payload_size,),
                blocks=_iter_text_payload(rows, field),
                metadata={"table": table, "column": field, "role": "utf8"},
            ))
        else:
            payloads.append(TensorPayload(
                name=logical_name,
                dtype=dtype,
                shape=(row_count,),
                blocks=_iter_numeric_column(rows, field, dtype),
                metadata={"table": table, "column": field, "role": "values"},
            ))
        payloads.append(TensorPayload(
            name=logical_name + ".valid",
            dtype="U8",
            shape=(row_count,),
            blocks=_iter_validity_column(rows, field),
            metadata={"table": table, "column": field, "role": "null-mask"},
        ))
    return payloads


def _unpack_numeric(raw: bytes, dtype: str) -> list[Any]:
    try:
        fmt, itemsize = NUMERIC_FORMATS[dtype]
    except KeyError as exc:
        raise ValueError(f"Unknown HEL graph numeric dtype: {dtype}") from exc
    if len(raw) % itemsize:
        raise ValueError(f"Tensor byte count is not aligned for {dtype}")
    return [item[0] for item in struct.iter_unpack("<" + fmt, raw)]


def _decode_table(
    store: RFS2HelStore,
    logical_revision: str,
    table: str,
    prefix: str,
) -> list[dict[str, Any]]:
    schema = TABLE_SCHEMAS[table]
    columns: dict[str, list[Any]] = {}
    row_count: int | None = None
    for field, dtype in schema:
        logical_name = f"{prefix}/{table}/{field}"
        if dtype == "TEXT":
            offsets = _unpack_numeric(
                store.read_tensor(logical_name + ".offsets", revision=logical_revision),
                "U64",
            )
            payload = store.read_tensor(logical_name + ".bytes", revision=logical_revision)
            valid = store.read_tensor(logical_name + ".valid", revision=logical_revision)
            if not offsets or offsets[0] != 0 or offsets[-1] != len(payload):
                raise ValueError(f"Invalid offsets in HEL graph column {logical_name}")
            if len(valid) != len(offsets) - 1:
                raise ValueError(f"Invalid null mask in HEL graph column {logical_name}")
            values: list[Any] = []
            for index in range(len(offsets) - 1):
                if not valid[index]:
                    values.append(None)
                else:
                    values.append(payload[offsets[index]:offsets[index + 1]].decode("utf-8"))
        else:
            values = _unpack_numeric(
                store.read_tensor(logical_name, revision=logical_revision), dtype
            )
            valid = store.read_tensor(
                logical_name + ".valid", revision=logical_revision
            )
            if len(valid) != len(values):
                raise ValueError(f"Invalid numeric null mask in HEL graph column {logical_name}")
            values = [
                value if valid[index] else None
                for index, value in enumerate(values)
            ]
        if row_count is None:
            row_count = len(values)
        elif len(values) != row_count:
            raise ValueError(f"Column lengths disagree in HEL graph table {table}")
        columns[field] = values
    if row_count is None:
        return []
    return [
        {field: columns[field][row_index] for field, _ in schema}
        for row_index in range(row_count)
    ]


def _decode_legacy_table(
    store: RFS2HelStore,
    logical_revision: str,
    table: str,
    columns_meta: Sequence[Mapping[str, Any]],
    row_count: int,
) -> list[dict[str, Any]]:
    columns: dict[str, list[Any]] = {}
    for descriptor in columns_meta:
        name = str(descriptor["name"])
        storage = str(descriptor["storage"])
        dtype = descriptor.get("dtype")
        prefix = f"hel/legacy/{table}/{name}"
        if storage == "numeric":
            if dtype not in NUMERIC_FORMATS:
                raise ValueError(f"Unsupported legacy numeric dtype for {table}.{name}")
            values = _unpack_numeric(
                store.read_tensor(prefix, revision=logical_revision), str(dtype)
            )
            valid = store.read_tensor(
                prefix + ".valid", revision=logical_revision
            )
            if len(valid) != row_count:
                raise ValueError(f"Invalid legacy numeric null mask for {table}.{name}")
            values = [
                value if valid[index] else None
                for index, value in enumerate(values)
            ]
        else:
            offsets = _unpack_numeric(
                store.read_tensor(prefix + ".offsets", revision=logical_revision),
                "U64",
            )
            payload = store.read_tensor(prefix + ".bytes", revision=logical_revision)
            valid = store.read_tensor(prefix + ".valid", revision=logical_revision)
            if len(offsets) != row_count + 1 or offsets[0] != 0 or offsets[-1] != len(payload):
                raise ValueError(f"Invalid legacy offsets for {table}.{name}")
            if len(valid) != row_count:
                raise ValueError(f"Invalid legacy null mask for {table}.{name}")
            values = []
            for index in range(row_count):
                if not valid[index]:
                    values.append(None)
                else:
                    raw = payload[offsets[index]:offsets[index + 1]]
                    values.append(raw if storage == "blob" else raw.decode("utf-8"))
        if len(values) != row_count:
            raise ValueError(f"Legacy column length mismatch: {table}.{name}")
        columns[name] = values
    return [
        {name: values[row_index] for name, values in columns.items()}
        for row_index in range(row_count)
    ]


class RFS2GraphRepository:
    """Commit HEL graph deltas/snapshots and replay them from immutable RFS2."""

    def __init__(
        self,
        root: str,
        family_id: str = "hel.dynamic-growth",
    ) -> None:
        self.store = RFS2HelStore(root, family_id)
        self.family_id = family_id

    @staticmethod
    def _table_meta(
        prefix: str,
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for table, rows in tables.items():
            sort_fields = TABLE_SORT_KEYS.get(table, ())
            descriptor: dict[str, Any] = {
                "prefix": prefix,
                "row_count": len(rows),
                "schema": [[field, dtype] for field, dtype in TABLE_SCHEMAS[table]],
            }
            if sort_fields and rows:
                descriptor["sort_fields"] = list(sort_fields)
                descriptor["sort_min"] = [
                    rows[0][field] for field in sort_fields
                ]
                descriptor["sort_max"] = [
                    rows[-1][field] for field in sort_fields
                ]
            result[table] = descriptor
        return result

    def commit_delta(
        self,
        revision: str,
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        parent_revision: str | None,
        progress: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        unknown = set(tables) - DELTA_TABLES
        if unknown:
            raise ValueError("Invalid HEL delta tables: " + ", ".join(sorted(unknown)))
        prefix = f"hel/{revision}/delta"
        payloads: list[TensorPayload] = []
        nonempty: dict[str, Sequence[Mapping[str, Any]]] = {}
        for table in sorted(tables):
            rows = tables[table]
            if not rows:
                continue
            sort_fields = TABLE_SORT_KEYS.get(table)
            if isinstance(rows, list):
                ordered_rows = rows
                if sort_fields:
                    ordered_rows.sort(
                        key=lambda row: tuple(row[field] for field in sort_fields)
                    )
            else:
                ordered_rows = (
                    sorted(
                        rows,
                        key=lambda row: tuple(row[field] for field in sort_fields),
                    )
                    if sort_fields else list(rows)
                )
            payloads.extend(_encode_table(table, ordered_rows, prefix))
            nonempty[table] = ordered_rows
        metadata = {
            "hel_graph_format": HEL_GRAPH_FORMAT,
            "hel_graph_schema_version": HEL_GRAPH_SCHEMA_VERSION,
            "hel_graph_revision_type": "delta",
            "hel_graph_tables": self._table_meta(prefix, nonempty),
            "hel_graph_progress": dict(progress),
            "hel_graph_config": dict(config),
            "hel_graph_family_id": self.family_id,
        }
        return self.store.commit(
            revision,
            payloads,
            parent_revision=parent_revision,
            metadata=metadata,
            executor_id="hel.dynamic-growth.rfs2.reducer",
            inherit_existing=True,
        )

    def commit_snapshot(
        self,
        revision: str,
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        parent_revision: str | None,
        progress: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        unknown = set(tables) - SNAPSHOT_TABLES
        if unknown:
            raise ValueError("Invalid HEL snapshot tables: " + ", ".join(sorted(unknown)))
        prefix = f"hel/{revision}/snapshot"
        payloads: list[TensorPayload] = []
        nonempty: dict[str, Sequence[Mapping[str, Any]]] = {}
        for table in sorted(tables):
            rows = tables[table]
            if not rows:
                continue
            sort_fields = TABLE_SORT_KEYS.get(table)
            if isinstance(rows, list):
                ordered_rows = rows
                if sort_fields:
                    ordered_rows.sort(
                        key=lambda row: tuple(row[field] for field in sort_fields)
                    )
            else:
                ordered_rows = (
                    sorted(
                        rows,
                        key=lambda row: tuple(row[field] for field in sort_fields),
                    )
                    if sort_fields else list(rows)
                )
            payloads.extend(_encode_table(table, ordered_rows, prefix))
            nonempty[table] = ordered_rows
        metadata = {
            "hel_graph_format": HEL_GRAPH_FORMAT,
            "hel_graph_schema_version": HEL_GRAPH_SCHEMA_VERSION,
            "hel_graph_revision_type": "snapshot",
            "hel_graph_tables": self._table_meta(prefix, nonempty),
            "hel_graph_progress": dict(progress),
            "hel_graph_config": dict(config),
            "hel_graph_family_id": self.family_id,
        }
        return self.store.commit(
            revision,
            payloads,
            parent_revision=parent_revision,
            metadata=metadata,
            executor_id="hel.dynamic-growth.rfs2.snapshot",
            inherit_existing=False,
        )

    def commit_legacy_import(
        self,
        revision: str,
        tensors: Sequence[TensorPayload],
        *,
        parent_revision: str | None,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload = dict(metadata)
        payload.update({
            "hel_graph_format": HEL_GRAPH_FORMAT,
            "hel_graph_schema_version": HEL_GRAPH_SCHEMA_VERSION,
            "hel_graph_revision_type": "legacy_import",
            "hel_graph_family_id": self.family_id,
        })
        return self.store.commit(
            revision,
            tensors,
            parent_revision=parent_revision,
            metadata=payload,
            executor_id="hel.dynamic-growth.legacy-migration",
            inherit_existing=False,
        )

    def read_delta_tables(
        self,
        revision: str,
        tables_meta: Mapping[str, Any],
        *,
        logical_revision: str,
    ) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {}
        for table, descriptor in tables_meta.items():
            if table not in DELTA_TABLES and table not in SNAPSHOT_TABLES:
                raise ValueError(f"Unknown persisted HEL graph table: {table}")
            if descriptor.get("schema") != [
                [field, dtype] for field, dtype in TABLE_SCHEMAS[table]
            ]:
                raise ValueError(f"HEL graph schema mismatch for table {table}")
            prefix = str(descriptor["prefix"])
            rows = _decode_table(self.store, logical_revision, table, prefix)
            if len(rows) != int(descriptor["row_count"]):
                raise ValueError(f"HEL graph row count mismatch for table {table}")
            result[table] = rows
        return result

    def read_legacy_tables(
        self,
        revision: str,
        *,
        max_materialized_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> dict[str, list[dict[str, Any]]]:
        graph = self.store.load_family_graph(revision)
        metadata = graph.metadata.get("legacy_tables")
        if not isinstance(metadata, dict):
            raise ValueError("RFS2 revision has no legacy table schema")
        descriptors = self.store.list_tensors(revision)
        total_bytes = sum(int(item["nbytes"]) for item in descriptors)
        if max_materialized_bytes > 0 and total_bytes > max_materialized_bytes:
            raise MemoryError(
                f"Legacy graph tensors total {total_bytes:,} raw bytes, exceeding "
                f"the materialization budget {max_materialized_bytes:,}. The data "
                "is safely in RFS2; use a larger explicit budget or a paged reader."
            )
        result: dict[str, list[dict[str, Any]]] = {}
        for table, table_meta in metadata.items():
            result[table] = _decode_legacy_table(
                self.store,
                revision,
                table,
                table_meta["columns"],
                int(table_meta["row_count"]),
            )
        return result

    def load_state(
        self,
        revision: str | None = None,
        *,
        max_legacy_materialized_bytes: int = 2 * 1024 * 1024 * 1024,
        legacy_cache_bytes: int = 32 * 1024 * 1024,
    ) -> Any:
        """Open a bounded lazy view over the selected HEL RFS2 revision lineage.

        max_legacy_materialized_bytes is retained for API compatibility;
        the current reader no longer materializes the legacy graph.
        """
        from hel.dynamic_growth_rfs2 import HELDynamicGraphState
        from hel.legacy_view import RFS2GraphView

        target = self.store.latest_revision() if revision is None else revision
        state = HELDynamicGraphState()
        view = RFS2GraphView(
            self,
            target,
            cache_bytes=legacy_cache_bytes,
        )
        state.attach_legacy_view(view)
        state.config.update(view.config)
        state.progress = dict(view.progress)
        state.active_epoch = int(view.active_epoch)
        state.revision = target
        return state


__all__ = [
    "HEL_GRAPH_FORMAT",
    "HEL_GRAPH_SCHEMA_VERSION",
    "TABLE_SCHEMAS",
    "RFS2GraphRepository",
]
