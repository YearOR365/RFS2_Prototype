"""Columnar RFS2 persistence and read-only DG4 migration.

Every legacy table is exported as independent typed RFS2 tensors. Variable
length UTF-8/BLOB columns use offsets + byte payload + validity tensors.
SQLite is imported only here, in read-only mode, as a migration source. No
runtime or training code in this module writes to SQLite.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import quote

from hel.rfs2_graph import RFS2GraphRepository
from rfs2.hel_native_store import TensorPayload
from rfs2.reader import RFS2Reader


MIGRATION_SCHEMA_VERSION = 1
BLOCK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class ColumnDescriptor:
    name: str
    declared_type: str
    storage: str
    dtype: str | None
    nullable: bool
    primary_key_ordinal: int


def _sha256_file(path: Path, *, label: str = "file") -> str:
    digest = hashlib.sha256()
    total = max(0, int(path.stat().st_size))
    processed = 0
    next_report = time.monotonic() + 5.0
    with path.open("rb") as stream:
        while True:
            block = stream.read(BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            processed += len(block)
            now = time.monotonic()
            if now >= next_report:
                percent = 100.0 if total == 0 else processed * 100.0 / total
                print(
                    f"[DG4->RFS2] SHA-256 {label}: "
                    f"{processed / (1024**3):.2f}/{total / (1024**3):.2f} GiB "
                    f"({percent:.1f}%)",
                    flush=True,
                )
                next_report = now + 5.0
    print(
        f"[DG4->RFS2] SHA-256 {label}: complete "
        f"({processed / (1024**3):.2f} GiB)",
        flush=True,
    )
    return digest.hexdigest()


def _quote_identifier(value: str) -> str:
    if not value or "\x00" in value:
        raise ValueError("Invalid SQLite identifier")
    return '"' + value.replace('"', '""') + '"'


def _sqlite_storage(declared_type: str) -> tuple[str, str | None]:
    kind = declared_type.upper().strip()
    if "INT" in kind:
        return "numeric", "I64"
    if any(token in kind for token in ("REAL", "FLOA", "DOUB")):
        return "numeric", "F64"
    if "BLOB" in kind or not kind:
        return "blob", None
    return "text", None


def _read_file_blocks(path: Path, block_bytes: int = BLOCK_BYTES) -> Iterator[bytes]:
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_bytes)
            if not block:
                break
            yield block


def _pack_numeric(value: Any, dtype: str) -> bytes:
    if dtype == "I64":
        return struct.pack("<q", int(value))
    if dtype == "F64":
        return struct.pack("<d", float(value))
    raise ValueError(f"Unsupported migration dtype: {dtype}")


class _ColumnSpool:
    """Bounded disk spool for one typed SQLite column."""

    def __init__(
        self,
        directory: Path,
        table: str,
        column: ColumnDescriptor,
        row_count: int,
    ) -> None:
        self.directory = directory
        self.table = table
        self.column = column
        self.row_count = row_count
        self.paths: list[Path] = []
        self._streams: list[Any] = []
        self._offset = 0

        stem = hashlib.sha256(
            f"{table}\0{column.name}".encode("utf-8")
        ).hexdigest()[:20]
        if column.storage == "numeric":
            self.data_path = self._new_path(directory, f"{stem}.values")
            self.valid_path = self._new_path(directory, f"{stem}.valid")
            self.data = self._open(self.data_path)
            self.valid = self._open(self.valid_path)
        else:
            self.offsets_path = self._new_path(directory, f"{stem}.offsets")
            self.bytes_path = self._new_path(directory, f"{stem}.bytes")
            self.valid_path = self._new_path(directory, f"{stem}.valid")
            self.offsets = self._open(self.offsets_path)
            self.bytes = self._open(self.bytes_path)
            self.valid = self._open(self.valid_path)
            self.offsets.write(struct.pack("<Q", 0))

    def _new_path(self, directory: Path, suffix: str) -> Path:
        fd, name = tempfile.mkstemp(
            prefix="hel-rfs2-column-", suffix="." + suffix, dir=str(directory)
        )
        os.close(fd)
        path = Path(name)
        self.paths.append(path)
        return path

    def _open(self, path: Path) -> Any:
        stream = path.open("wb")
        self._streams.append(stream)
        return stream

    def append(self, value: Any) -> None:
        valid = value is not None
        self.valid.write(b"\x01" if valid else b"\x00")
        if self.column.storage == "numeric":
            dtype = self.column.dtype
            if dtype is None:
                raise RuntimeError("Numeric column lacks dtype")
            if not valid:
                self.data.write(b"\x00" * (8 if dtype in {"I64", "F64"} else 1))
            else:
                self.data.write(_pack_numeric(value, dtype))
            return

        if not valid:
            raw = b""
        elif self.column.storage == "text":
            raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        else:
            raw = bytes(value) if not isinstance(value, str) else value.encode("utf-8")
        self.bytes.write(raw)
        self._offset += len(raw)
        self.offsets.write(struct.pack("<Q", self._offset))

    def close(self) -> None:
        for stream in self._streams:
            if not stream.closed:
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()

    def tensor_payloads(self, prefix: str) -> list[TensorPayload]:
        self.close()
        column_prefix = f"{prefix}/{self.table}/{self.column.name}"
        payloads: list[TensorPayload] = []
        if self.column.storage == "numeric":
            assert self.column.dtype is not None
            payloads.append(TensorPayload(
                name=column_prefix,
                dtype=self.column.dtype,
                shape=(self.row_count,),
                blocks=_read_file_blocks(self.data_path),
                metadata={
                    "table": self.table,
                    "column": self.column.name,
                    "sqlite_declared_type": self.column.declared_type,
                    "storage": "fixed-width",
                },
            ))
            payloads.append(TensorPayload(
                name=column_prefix + ".valid",
                dtype="U8",
                shape=(self.row_count,),
                blocks=_read_file_blocks(self.valid_path),
                metadata={
                    "table": self.table,
                    "column": self.column.name,
                    "role": "null-mask",
                },
            ))
        else:
            payloads.extend([
                TensorPayload(
                    name=column_prefix + ".offsets",
                    dtype="U64",
                    shape=(self.row_count + 1,),
                    blocks=_read_file_blocks(self.offsets_path),
                    metadata={"table": self.table, "column": self.column.name, "role": "offsets"},
                ),
                TensorPayload(
                    name=column_prefix + ".bytes",
                    dtype="U8",
                    shape=(self.bytes_path.stat().st_size,),
                    blocks=_read_file_blocks(self.bytes_path),
                    metadata={"table": self.table, "column": self.column.name, "role": "utf8" if self.column.storage == "text" else "blob"},
                ),
            ])
        payloads.append(TensorPayload(
            name=column_prefix + ".valid",
            dtype="U8",
            shape=(self.row_count,),
            blocks=_read_file_blocks(self.valid_path),
            metadata={"table": self.table, "column": self.column.name, "role": "null-mask"},
        ))
        return payloads

    def cleanup(self) -> None:
        for stream in self._streams:
            try:
                stream.close()
            except Exception:
                pass
        for path in self.paths:
            path.unlink(missing_ok=True)


class ReadOnlySQLiteMigrator:
    """Stream a legacy DG4 SQLite graph into one immutable RFS2 revision."""

    LEGACY_TABLES = (
        "meta",
        "domains",
        "surface_index",
        "senses",
        "context_records",
        "context_members",
        "domain_edges",
        "composites",
        "pair_candidates",
        "pair_observations",
        "candidate_sources",
        "sense_candidates",
        "sense_candidate_sources",
        "sense_candidate_occurrences",
        "feature_weights",
        "training_sources",
    )

    def __init__(self, source_path: str | os.PathLike[str]) -> None:
        self.source_path = Path(source_path).expanduser().resolve(strict=True)
        if not self.source_path.is_file():
            raise FileNotFoundError(self.source_path)

    @staticmethod
    def _progress(message: str) -> None:
        print(f"[DG4->RFS2] {message}", flush=True)

    def _open_read_only(
        self,
        path: str | os.PathLike[str] | None = None,
    ) -> sqlite3.Connection:
        selected = self.source_path if path is None else Path(path).expanduser().resolve(strict=True)
        uri_path = quote(selected.as_posix(), safe="/:")
        connection = sqlite3.connect(
            f"file:{uri_path}?mode=ro",
            uri=True,
            timeout=30.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        return connection

    def _extract_checkpoint_graph_snapshot(
        self,
        checkpoint_file: Path,
        destination: Path,
    ) -> dict[str, Any]:
        expected_tensor = "hel.dynamic_domain_graph.sqlite"
        digest = hashlib.sha256()
        written = 0

        with RFS2Reader(checkpoint_file) as reader:
            self._progress("checkpoint: verifying RFS2 archive and tensor chunks...")
            reader.verify_all()
            self._progress("checkpoint: RFS2 archive integrity verified.")
            metadata = dict(reader.manifest.get("model", {}))
            if metadata.get("model_format") != "HEL-FRACTAL-DYNAMIC-GROWTH":
                raise ValueError(
                    "The supplied RFS2 checkpoint is not a HEL DG4 checkpoint"
                )
            if metadata.get("graph_tensor") != expected_tensor:
                raise ValueError(
                    "DG4 checkpoint references an unexpected graph tensor"
                )
            tensor_info = reader.tensors.get(expected_tensor)
            if tensor_info is None or tensor_info.get("dtype") != "U8":
                raise ValueError(
                    "DG4 checkpoint graph payload is missing or is not a U8 tensor"
                )

            expected_size = int(metadata.get("sqlite_snapshot_bytes", -1))
            expected_sha = metadata.get("graph_payload_sha256")
            shape = tuple(int(value) for value in tensor_info.get("shape", ()))
            if expected_size < 0 or shape != (expected_size,):
                raise ValueError(
                    "Embedded DG4 graph tensor shape does not match checkpoint metadata"
                )
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                raise ValueError(
                    "DG4 checkpoint lacks a valid graph payload SHA-256"
                )

            self._progress(
                f"checkpoint: extracting {expected_tensor} "
                f"({expected_size / (1024**3):.2f} GiB)..."
            )
            next_report = time.monotonic() + 5.0
            with destination.open("wb") as output:
                for block in reader.iter_tensor_chunks(expected_tensor):
                    output.write(block)
                    digest.update(block)
                    written += len(block)
                    now = time.monotonic()
                    if now >= next_report:
                        percent = 100.0 if expected_size == 0 else written * 100.0 / expected_size
                        self._progress(
                            f"checkpoint extraction: {written / (1024**3):.2f}/"
                            f"{expected_size / (1024**3):.2f} GiB ({percent:.1f}%)"
                        )
                        next_report = now + 5.0
                output.flush()
                os.fsync(output.fileno())
            self._progress("checkpoint: graph tensor extraction complete.")

        actual_sha = digest.hexdigest()
        if written != expected_size or destination.stat().st_size != expected_size:
            raise ValueError(
                "Extracted DG4 graph payload size differs from checkpoint metadata"
            )
        if actual_sha != expected_sha:
            raise ValueError(
                "Embedded DG4 graph payload SHA-256 differs from checkpoint metadata"
            )

        self._progress("checkpoint: checking extracted SQLite graph markers...")
        snapshot = self._open_read_only(destination)
        try:
            snapshot.execute("BEGIN")
            graph_format = snapshot.execute(
                "SELECT value FROM meta WHERE key='graph_format'"
            ).fetchone()
            schema_version = snapshot.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
            if graph_format is None or str(graph_format[0]) != "HEL-FRACTAL-DYNAMIC-DOMAIN-GRAPH":
                raise ValueError("Embedded DG4 graph format marker is invalid")
            if schema_version is None or str(schema_version[0]) != "2":
                raise ValueError("Embedded DG4 graph schema version is unsupported")
        finally:
            snapshot.close()
        self._progress("checkpoint: embedded graph payload verified.")

        return {
            "bytes": expected_size,
            "sha256": actual_sha,
            "graph_tensor": expected_tensor,
        }

    @staticmethod
    def _table_schema(
        connection: sqlite3.Connection,
        table: str,
    ) -> tuple[list[ColumnDescriptor], list[str]]:
        rows = connection.execute(
            f"PRAGMA table_info({_quote_identifier(table)})"
        ).fetchall()
        if not rows:
            raise ValueError(f"Legacy SQLite table is missing or empty-schema: {table}")
        columns: list[ColumnDescriptor] = []
        primary: list[tuple[int, str]] = []
        for row in rows:
            name = str(row["name"])
            declared = str(row["type"] or "")
            storage, dtype = _sqlite_storage(declared)
            pk_ordinal = int(row["pk"] or 0)
            columns.append(ColumnDescriptor(
                name=name,
                declared_type=declared,
                storage=storage,
                dtype=dtype,
                nullable=not bool(row["notnull"]) and pk_ordinal == 0,
                primary_key_ordinal=pk_ordinal,
            ))
            if pk_ordinal:
                primary.append((pk_ordinal, name))
        order = [name for _, name in sorted(primary)]
        return columns, order

    def _assert_logical_database_match(
        self,
        checkpoint_snapshot: Path,
        *,
        chunk_rows: int,
    ) -> dict[str, int]:
        """Compare every persisted DG4 table by schema and ordered row values.

        The RFS2 checkpoint embeds a SQLite backup, not the physical source
        database file. Raw file hashes are therefore not comparable. This
        bounded row-wise comparison proves that the supplied legacy database
        contains the same logical graph as the committed checkpoint snapshot.
        """
        source = self._open_read_only(self.source_path)
        embedded = self._open_read_only(checkpoint_snapshot)
        compared: dict[str, int] = {}
        try:
            source.execute("BEGIN")
            embedded.execute("BEGIN")
            for connection, label in (
                (source, "source SQLite"),
                (embedded, "embedded checkpoint snapshot"),
            ):
                self._progress(f"integrity_check: starting {label} (can take several minutes)...")
                rows = connection.execute("PRAGMA integrity_check").fetchall()
                integrity = [str(row[0]) for row in rows]
                if integrity != ["ok"]:
                    raise ValueError(
                        f"{label} failed SQLite integrity_check: "
                        + "; ".join(integrity[:8])
                    )
                self._progress(f"integrity_check: {label} OK.")

            source_tables = {
                str(row[0]) for row in source.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            embedded_tables = {
                str(row[0]) for row in embedded.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            required_tables = set(self.LEGACY_TABLES)
            missing_source = sorted(required_tables - source_tables)
            missing_embedded = sorted(required_tables - embedded_tables)
            extra_source = sorted(
                name for name in source_tables
                if not name.startswith("sqlite_") and name not in required_tables
            )
            extra_embedded = sorted(
                name for name in embedded_tables
                if not name.startswith("sqlite_") and name not in required_tables
            )
            if missing_source or missing_embedded or extra_source or extra_embedded:
                raise ValueError(
                    "DG4 checkpoint/source schema is not the supported DG4 table set; "
                    f"missing in source={missing_source}, "
                    f"missing in checkpoint={missing_embedded}, "
                    f"extra in source={extra_source}, "
                    f"extra in checkpoint={extra_embedded}"
                )

            for table in self.LEGACY_TABLES:
                source_columns, source_pk = self._table_schema(source, table)
                embedded_columns, embedded_pk = self._table_schema(embedded, table)
                if source_columns != embedded_columns or source_pk != embedded_pk:
                    raise ValueError(
                        f"DG4 checkpoint/source schema differs in table {table}"
                    )

                quoted_table = _quote_identifier(table)
                total_rows = int(source.execute(
                    f"SELECT COUNT(*) FROM {quoted_table}"
                ).fetchone()[0])
                self._progress(
                    f"compare: {table} ({total_rows:,} rows) started."
                )
                names = ",".join(
                    _quote_identifier(column.name) for column in source_columns
                )
                order_columns = source_pk or ["rowid"]
                order_sql = " ORDER BY " + ",".join(
                    _quote_identifier(name) for name in order_columns
                )
                source_cursor = source.execute(
                    f"SELECT {names} FROM {quoted_table}{order_sql}"
                )
                embedded_cursor = embedded.execute(
                    f"SELECT {names} FROM {quoted_table}{order_sql}"
                )
                count = 0
                next_report = time.monotonic() + 5.0
                while True:
                    source_batch = source_cursor.fetchmany(chunk_rows)
                    embedded_batch = embedded_cursor.fetchmany(chunk_rows)
                    if len(source_batch) != len(embedded_batch):
                        raise ValueError(
                            f"DG4 checkpoint/source row count differs in table {table} "
                            f"near row {count}"
                        )
                    if not source_batch:
                        break
                    for offset, (source_row, embedded_row) in enumerate(
                        zip(source_batch, embedded_batch)
                    ):
                        left = tuple(source_row)
                        right = tuple(embedded_row)
                        equal = len(left) == len(right) and all(
                            type(a) is type(b) and a == b
                            for a, b in zip(left, right)
                        )
                        if not equal:
                            raise ValueError(
                                f"DG4 checkpoint/source logical data differs in "
                                f"table {table}, row {count + offset}; "
                                "migration stopped without changing either source"
                            )
                    count += len(source_batch)
                    now = time.monotonic()
                    if now >= next_report:
                        percent = 100.0 if total_rows == 0 else count * 100.0 / total_rows
                        self._progress(
                            f"compare: {table} {count:,}/{total_rows:,} "
                            f"({percent:.1f}%)"
                        )
                        next_report = now + 5.0
                compared[table] = count
                self._progress(f"compare: {table} OK ({count:,} rows).")
        finally:
            source.close()
            embedded.close()
        return compared

    def _spool_table(
        self,
        connection: sqlite3.Connection,
        table: str,
        temp_dir: Path,
        chunk_rows: int,
    ) -> tuple[int, list[ColumnDescriptor], list[ColumnDescriptor]]:
        columns, primary_key = self._table_schema(connection, table)
        quoted_table = _quote_identifier(table)
        order_sql = (
            " ORDER BY " + ",".join(_quote_identifier(name) for name in primary_key)
            if primary_key else " ORDER BY rowid"
        )
        count = int(connection.execute(
            f"SELECT COUNT(*) FROM {quoted_table}"
        ).fetchone()[0])
        self._progress(f"export: {table} ({count:,} rows) started.")
        spools = [
            _ColumnSpool(temp_dir, table, column, count)
            for column in columns
        ]
        names = ",".join(_quote_identifier(column.name) for column in columns)
        cursor = connection.execute(
            f"SELECT {names} FROM {quoted_table}{order_sql}"
        )
        read_rows = 0
        next_report = time.monotonic() + 5.0
        try:
            while True:
                batch = cursor.fetchmany(chunk_rows)
                if not batch:
                    break
                for row in batch:
                    for index, spool in enumerate(spools):
                        spool.append(row[index])
                    read_rows += 1
                now = time.monotonic()
                if now >= next_report:
                    percent = 100.0 if count == 0 else read_rows * 100.0 / count
                    self._progress(
                        f"export: {table} {read_rows:,}/{count:,} ({percent:.1f}%)"
                    )
                    next_report = now + 5.0
            if read_rows != count:
                raise ValueError(
                    f"SQLite migration row count changed for {table}: {read_rows} != {count}"
                )
            for spool in spools:
                spool.close()
            self._progress(f"export: {table} complete ({count:,} rows).")
            return count, columns, spools
        except Exception:
            for spool in spools:
                spool.cleanup()
            raise

    def _spool_query(
        self,
        connection: sqlite3.Connection,
        *,
        table: str,
        query: str,
        columns: list[ColumnDescriptor],
        row_count: int,
        temp_dir: Path,
        chunk_rows: int,
    ) -> list[_ColumnSpool]:
        self._progress(f"index: {table} ({row_count:,} rows) started.")
        spools = [
            _ColumnSpool(temp_dir, table, column, row_count)
            for column in columns
        ]
        cursor = connection.execute(query)
        observed = 0
        next_report = time.monotonic() + 5.0
        try:
            while True:
                batch = cursor.fetchmany(chunk_rows)
                if not batch:
                    break
                for row in batch:
                    for index, spool in enumerate(spools):
                        spool.append(row[index])
                    observed += 1
                now = time.monotonic()
                if now >= next_report:
                    percent = 100.0 if row_count == 0 else observed * 100.0 / row_count
                    self._progress(
                        f"index: {table} {observed:,}/{row_count:,} ({percent:.1f}%)"
                    )
                    next_report = now + 5.0
            if observed != row_count:
                raise ValueError(
                    f"Derived RFS2 index row count changed for {table}: "
                    f"{observed} != {row_count}"
                )
            for spool in spools:
                spool.close()
            self._progress(f"index: {table} complete ({row_count:,} rows).")
            return spools
        except Exception:
            for spool in spools:
                spool.cleanup()
            raise

    def migrate(
        self,
        *,
        store_root: str | os.PathLike[str],
        family_id: str = "hel.dynamic-growth",
        revision: str,
        parent_revision: str | None = None,
        chunk_rows: int = 4096,
        checkpoint_path: str | os.PathLike[str] | None = None,
        temp_dir: str | os.PathLike[str] | None = None,
    ) -> dict[str, Any]:
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        wal_path = Path(str(self.source_path) + "-wal")
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise ValueError(
                f"Legacy SQLite has a non-empty WAL file: {wal_path}. "
                "Stop all writers and create a clean, consistent database snapshot "
                "before migration; the WAL is never modified by this migrator."
            )
        source_size = self.source_path.stat().st_size
        self._progress(f"migration started; source SQLite size={source_size / (1024**3):.2f} GiB.")
        source_sha256 = _sha256_file(self.source_path, label="legacy SQLite")
        checkpoint_metadata: dict[str, Any] = {}
        checkpoint_sha256: str | None = None
        checkpoint_graph: dict[str, Any] = {}
        logical_match_rows: dict[str, int] = {}

        temp_root = None if temp_dir is None else Path(temp_dir).expanduser().resolve(strict=True)
        if temp_root is not None and not temp_root.is_dir():
            raise NotADirectoryError(temp_root)
        spool_root = Path(tempfile.mkdtemp(
            prefix="hel-rfs2-dg4-migration-",
            dir=None if temp_root is None else str(temp_root),
        ))
        payloads: list[TensorPayload] = []
        tables_meta: dict[str, Any] = {}
        all_spools: list[_ColumnSpool] = []
        connection: sqlite3.Connection | None = None
        checkpoint_file: Path | None = None
        checkpoint_snapshot_path: Path | None = None
        try:
            migration_source_path = self.source_path
            if checkpoint_path is not None:
                checkpoint_file = Path(checkpoint_path).expanduser().resolve(strict=True)
                self._progress("checkpoint: hashing source RFS2 archive...")
                checkpoint_sha256 = _sha256_file(checkpoint_file, label="DG4 checkpoint")
                self._progress("checkpoint: source archive hash complete.")
                checkpoint_snapshot_path = spool_root / "checkpoint.graph.sqlite3"
                checkpoint_graph = self._extract_checkpoint_graph_snapshot(
                    checkpoint_file,
                    checkpoint_snapshot_path,
                )
                with RFS2Reader(checkpoint_file) as checkpoint_reader:
                    checkpoint_metadata = dict(
                        checkpoint_reader.manifest.get("model", {})
                    )

                # The checkpoint's graph hash covers its embedded SQLite backup,
                # not the external database file. Compare actual logical rows
                # instead of requiring two SQLite files to be byte-identical.
                self._progress("parity: comparing source DB with embedded checkpoint snapshot...")
                logical_match_rows = self._assert_logical_database_match(
                    checkpoint_snapshot_path,
                    chunk_rows=chunk_rows,
                )
                migration_source_path = checkpoint_snapshot_path
                self._progress(
                    "parity: all DG4 tables match; "
                    f"{sum(logical_match_rows.values()):,} rows compared."
                )

            connection = self._open_read_only(migration_source_path)
            # One read transaction pins all table/index scans to the same
            # SQLite snapshot. No source database or checkpoint is modified.
            connection.execute("BEGIN")
            if checkpoint_file is None:
                integrity_rows = connection.execute("PRAGMA integrity_check").fetchall()
                integrity = [str(row[0]) for row in integrity_rows]
                if integrity != ["ok"]:
                    raise ValueError(
                        "Legacy SQLite integrity_check failed: "
                        + "; ".join(integrity[:8])
                    )
            # With a checkpoint, _assert_logical_database_match has already
            # integrity-checked both SQLite files in full before this export.

            available = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            missing = sorted(set(self.LEGACY_TABLES) - available)
            if missing:
                raise ValueError(
                    "Legacy DG4 database does not match the known schema; missing tables: "
                    + ", ".join(missing)
                )

            self._progress("export: writing base DG4 tables to typed column spools...")
            for table in self.LEGACY_TABLES:
                row_count, columns, spools = self._spool_table(
                    connection, table, spool_root, chunk_rows
                )
                all_spools.extend(spools)
                column_descriptors: list[dict[str, Any]] = []
                for spool in spools:
                    payloads.extend(spool.tensor_payloads("hel/legacy"))
                    column_descriptors.append({
                        "name": spool.column.name,
                        "declared_type": spool.column.declared_type,
                        "storage": spool.column.storage,
                        "dtype": spool.column.dtype,
                        "nullable": spool.column.nullable,
                        "primary_key_ordinal": spool.column.primary_key_ordinal,
                    })
                tables_meta[table] = {
                    "row_count": row_count,
                    "columns": column_descriptors,
                    "ordering": "primary-key" if any(c.primary_key_ordinal for c in columns) else "rowid",
                }

            # Secondary indexes are exported as their own typed RFS2 tables.
            # They keep the old graph queryable without materializing millions
            # of context-member records into Python dictionaries.
            derived_specs = {
                "domain_context_index": (
                    "SELECT DISTINCT domain_id,context_id FROM context_members "
                    "ORDER BY domain_id,context_id",
                    [
                        ColumnDescriptor("domain_id", "INTEGER", "numeric", "I64", False, 1),
                        ColumnDescriptor("context_id", "INTEGER", "numeric", "I64", False, 2),
                    ],
                    "SELECT COUNT(*) FROM (SELECT DISTINCT domain_id,context_id FROM context_members)",
                ),
                "surface_context_index": (
                    "SELECT DISTINCT surface_id,context_id FROM context_members "
                    "WHERE surface_id IS NOT NULL "
                    "ORDER BY surface_id,context_id",
                    [
                        ColumnDescriptor("surface_id", "INTEGER", "numeric", "I64", False, 1),
                        ColumnDescriptor("context_id", "INTEGER", "numeric", "I64", False, 2),
                    ],
                    "SELECT COUNT(*) FROM (SELECT DISTINCT surface_id,context_id "
                    "FROM context_members WHERE surface_id IS NOT NULL)",
                ),
                "paragraph_sentence_index": (
                    "SELECT parent_context_id,byte_start,context_domain_id,source_id "
                    "FROM context_records WHERE kind='sentence' "
                    "ORDER BY parent_context_id,byte_start,context_domain_id",
                    [
                        ColumnDescriptor("parent_context_id", "INTEGER", "numeric", "I64", True, 1),
                        ColumnDescriptor("byte_start", "INTEGER", "numeric", "I64", False, 2),
                        ColumnDescriptor("context_domain_id", "INTEGER", "numeric", "I64", False, 3),
                        ColumnDescriptor("source_id", "TEXT", "text", None, False, 4),
                    ],
                    "SELECT COUNT(*) FROM context_records WHERE kind='sentence'",
                ),
                "context_source_index": (
                    "SELECT source_id,source_sha256,kind,byte_start,byte_end,"
                    "context_domain_id FROM context_records "
                    "ORDER BY source_id,source_sha256,kind,byte_start,byte_end,context_domain_id",
                    [
                        ColumnDescriptor("source_id", "TEXT", "text", None, False, 1),
                        ColumnDescriptor("source_sha256", "TEXT", "text", None, False, 2),
                        ColumnDescriptor("kind", "TEXT", "text", None, False, 3),
                        ColumnDescriptor("byte_start", "INTEGER", "numeric", "I64", False, 4),
                        ColumnDescriptor("byte_end", "INTEGER", "numeric", "I64", False, 5),
                        ColumnDescriptor("context_domain_id", "INTEGER", "numeric", "I64", False, 6),
                    ],
                    "SELECT COUNT(*) FROM context_records",
                ),
                "surface_sense_index": (
                    "SELECT surface_domain_id,sense_id,ordinal,support_count,status "
                    "FROM senses ORDER BY surface_domain_id,ordinal,sense_id",
                    [
                        ColumnDescriptor("surface_domain_id", "INTEGER", "numeric", "I64", False, 1),
                        ColumnDescriptor("sense_id", "INTEGER", "numeric", "I64", False, 2),
                        ColumnDescriptor("ordinal", "INTEGER", "numeric", "I64", False, 3),
                        ColumnDescriptor("support_count", "INTEGER", "numeric", "I64", False, 4),
                        ColumnDescriptor("status", "TEXT", "text", None, False, 5),
                    ],
                    "SELECT COUNT(*) FROM senses",
                ),
                "sense_candidate_index": (
                    "SELECT surface_domain_id,left_domain_id,right_domain_id,"
                    "context_signature,candidate_id,support_count,status,promoted_sense_id "
                    "FROM sense_candidates ORDER BY surface_domain_id,left_domain_id,"
                    "right_domain_id,context_signature,candidate_id",
                    [
                        ColumnDescriptor("surface_domain_id", "INTEGER", "numeric", "I64", False, 1),
                        ColumnDescriptor("left_domain_id", "INTEGER", "numeric", "I64", False, 2),
                        ColumnDescriptor("right_domain_id", "INTEGER", "numeric", "I64", False, 3),
                        ColumnDescriptor("context_signature", "TEXT", "text", None, False, 4),
                        ColumnDescriptor("candidate_id", "INTEGER", "numeric", "I64", False, 5),
                        ColumnDescriptor("support_count", "INTEGER", "numeric", "I64", False, 6),
                        ColumnDescriptor("status", "TEXT", "text", None, False, 7),
                        ColumnDescriptor("promoted_sense_id", "INTEGER", "numeric", "I64", True, 8),
                    ],
                    "SELECT COUNT(*) FROM sense_candidates",
                ),
                "pair_candidate_index": (
                    "SELECT left_domain_id,right_domain_id,candidate_id,support_count "
                    "FROM pair_candidates ORDER BY left_domain_id,right_domain_id,candidate_id",
                    [
                        ColumnDescriptor("left_domain_id", "INTEGER", "numeric", "I64", False, 1),
                        ColumnDescriptor("right_domain_id", "INTEGER", "numeric", "I64", False, 2),
                        ColumnDescriptor("candidate_id", "INTEGER", "numeric", "I64", False, 3),
                        ColumnDescriptor("support_count", "INTEGER", "numeric", "I64", False, 4),
                    ],
                    "SELECT COUNT(*) FROM pair_candidates",
                ),
            }
            derived_meta: dict[str, Any] = {}
            self._progress("export: generating typed secondary indexes...")
            for index_name, (query, columns, count_sql) in derived_specs.items():
                row_count = int(connection.execute(count_sql).fetchone()[0])
                spools = self._spool_query(
                    connection,
                    table=index_name,
                    query=query,
                    columns=columns,
                    row_count=row_count,
                    temp_dir=spool_root,
                    chunk_rows=chunk_rows,
                )
                all_spools.extend(spools)
                column_descriptors = []
                for spool in spools:
                    payloads.extend(spool.tensor_payloads("hel/legacy_index"))
                    column_descriptors.append({
                        "name": spool.column.name,
                        "declared_type": spool.column.declared_type,
                        "storage": spool.column.storage,
                        "dtype": spool.column.dtype,
                        "nullable": spool.column.nullable,
                        "primary_key_ordinal": spool.column.primary_key_ordinal,
                    })
                derived_meta[index_name] = {
                    "row_count": row_count,
                    "columns": column_descriptors,
                    "ordering": "secondary-index",
                }

            boundary_domains = [
                {
                    "domain_id": int(row["domain_id"]),
                    "language": str(row["language"] or ""),
                    "label": str(row["label"]),
                }
                for row in connection.execute(
                    "SELECT domain_id,language,label FROM domains "
                    "WHERE kind='boundary' ORDER BY language,label"
                ).fetchall()
            ]

            self._progress("finalize: rechecking that the source SQLite file did not change...")
            current_size = self.source_path.stat().st_size
            current_sha256 = _sha256_file(self.source_path, label="legacy SQLite recheck")
            if current_size != source_size or current_sha256 != source_sha256:
                raise ValueError(
                    "Legacy SQLite changed during migration; refusing to publish "
                    "a revision from a moving source."
                )
            if wal_path.exists() and wal_path.stat().st_size > 0:
                raise ValueError(
                    "A non-empty SQLite WAL appeared during migration; refusing commit."
                )

            self._progress(
                f"RFS2 commit: streaming {len(payloads):,} typed tensor payloads "
                "into an immutable revision..."
            )
            result = RFS2GraphRepository(
                str(store_root), family_id
            ).commit_legacy_import(
                revision,
                payloads,
                parent_revision=parent_revision,
                metadata={
                    "hel_graph_migration_schema_version": MIGRATION_SCHEMA_VERSION,
                    "hel_graph_row_counts": {
                        table: int(info["row_count"]) for table, info in tables_meta.items()
                    },
                    "legacy_sqlite": {
                        "source_filename": self.source_path.name,
                        "source_bytes": source_size,
                        "source_sha256": source_sha256,
                        "integrity_check": "ok",
                        "migration_mode": (
                            "read-only-columnar-export-from-embedded-checkpoint"
                            if checkpoint_file is not None
                            else "read-only-columnar-export"
                        ),
                        "checkpoint_graph_payload": checkpoint_graph,
                        "checkpoint_source_logical_match": (
                            bool(logical_match_rows) if checkpoint_file is not None else None
                        ),
                        "checkpoint_source_compared_rows": logical_match_rows,
                        "sqlite_database_is_not_runtime_storage": True,
                    },
                    "legacy_checkpoint": (
                        {
                            "source_filename": checkpoint_file.name if checkpoint_file is not None else "",
                            "source_sha256": checkpoint_sha256,
                            "graph_tensor": checkpoint_graph.get("graph_tensor"),
                            "graph_payload_sha256": checkpoint_graph.get("sha256"),
                            "sqlite_snapshot_bytes": checkpoint_graph.get("bytes"),
                            "checkpoint_revision": checkpoint_metadata.get("checkpoint_revision"),
                            "epoch": checkpoint_metadata.get("epoch"),
                            "dataset_manifest_sha256": checkpoint_metadata.get("dataset_manifest_sha256"),
                            "training_progress": checkpoint_metadata.get("training_progress", {}),
                            "training_config": checkpoint_metadata.get("config", {}),
                        }
                        if checkpoint_path is not None else {}
                    ),
                    "legacy_training_progress": (
                        checkpoint_metadata.get("training_progress", {})
                        if checkpoint_path is not None else {}
                    ),
                    "legacy_tables": tables_meta,
                    "legacy_indexes": derived_meta,
                    "legacy_boundary_domains": boundary_domains,
                },
            )
            result["source_sha256"] = source_sha256
            result["tables"] = tables_meta
            self._progress(
                f"RFS2 commit complete: revision={revision}, "
                f"archive_bytes={int(result.get('archive_bytes', 0)):,}."
            )
            return result
        finally:
            if connection is not None:
                connection.close()
            for spool in all_spools:
                spool.cleanup()
            if checkpoint_snapshot_path is not None:
                checkpoint_snapshot_path.unlink(missing_ok=True)
            try:
                spool_root.rmdir()
            except OSError:
                pass


__all__ = [
    "ColumnDescriptor",
    "ReadOnlySQLiteMigrator",
    "MIGRATION_SCHEMA_VERSION",
]
