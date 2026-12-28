"""HEL DG 0.2 multi-process executor.

Workers collect observations against one frozen HEL graph revision in isolated
SQLite shards. A single deterministic reducer remaps domain identities, merges
provenance, applies per-shard sparse relation mini-batches, and commits recursive
growth to one canonical graph.

RFS2 remains the archive/version/integrity layer: this module does not add
semantic operations to .rfs2 or .rfsrf and does not claim native runtime support.
The HEL graph remains variable-sized and recursively compositional; no global
embedding width, fixed layer count, vocabulary, or context window is introduced.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from experiments.HEL_DG_01_MODEL import HELDynamicGraph


EVENT_TABLE = "dg02_relation_events_v2"
MAX_WORKERS = 8
DEFERRED_GROWTH_LIMIT = 1 << 60


def _ensure_event_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {EVENT_TABLE} (
            shard_id INTEGER NOT NULL,
            domain_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            feature_domain_id INTEGER NOT NULL,
            positive_mass REAL NOT NULL DEFAULT 0,
            negative_mass REAL NOT NULL DEFAULT 0,
            positive_count INTEGER NOT NULL DEFAULT 0,
            negative_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(shard_id, domain_id, role, feature_domain_id)
        )
        """
    )


class HELDG02WorkerGraph(HELDynamicGraph):
    """Private epoch-frozen graph for one document shard."""

    def __init__(
        self,
        database_path: str | os.PathLike[str],
        *,
        worker_index: int = 0,
        **kwargs: Any,
    ) -> None:
        if worker_index < 0:
            raise ValueError("worker_index must be non-negative")
        self.worker_index = int(worker_index)
        kwargs["sense_min_occurrences"] = max(
            int(kwargs.get("sense_min_occurrences", 4)), DEFERRED_GROWTH_LIMIT
        )
        kwargs["sense_min_documents"] = max(
            int(kwargs.get("sense_min_documents", 2)), DEFERRED_GROWTH_LIMIT
        )
        super().__init__(database_path, **kwargs)
        _ensure_event_table(self.connection)
        self.connection.commit()

    def _update_weight(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
        target: int,
        *,
        rate_scale: float = 1.0,
    ) -> None:
        positive = int(bool(target))
        negative = 1 - positive
        self.connection.execute(
            f"""
            INSERT INTO {EVENT_TABLE}(
                shard_id,domain_id,role,feature_domain_id,
                positive_mass,negative_mass,positive_count,negative_count
            ) VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(shard_id,domain_id,role,feature_domain_id) DO UPDATE SET
                positive_mass=positive_mass+excluded.positive_mass,
                negative_mass=negative_mass+excluded.negative_mass,
                positive_count=positive_count+excluded.positive_count,
                negative_count=negative_count+excluded.negative_count
            """,
            (
                self.worker_index,
                int(domain_id),
                str(role),
                int(feature_id),
                float(rate_scale) if positive else 0.0,
                float(rate_scale) if negative else 0.0,
                positive,
                negative,
            ),
        )


def _copy_rows(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    *,
    query: str | None = None,
) -> None:
    sql = query or f"SELECT {','.join(columns)} FROM {table}"
    cursor = source.execute(sql)
    placeholders = ",".join("?" for _ in columns)
    insert_sql = f"INSERT INTO {table}({','.join(columns)}) VALUES({placeholders})"
    while True:
        rows = cursor.fetchmany(8192)
        if not rows:
            break
        target.executemany(insert_sql, [tuple(row) for row in rows])


def create_worker_seed(
    base_database: str | os.PathLike[str],
    worker_database: str | os.PathLike[str],
    model_args: dict[str, Any],
) -> Path:
    """Seed each worker with semantic state, not the full historical context DB."""
    base_path = Path(base_database).resolve(strict=True)
    worker_path = Path(worker_database).expanduser().resolve()
    worker_path.parent.mkdir(parents=True, exist_ok=True)
    worker_path.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm"):
        Path(str(worker_path) + suffix).unlink(missing_ok=True)

    source = sqlite3.connect(str(base_path))
    source.row_factory = sqlite3.Row
    try:
        with HELDynamicGraph(worker_path, **model_args) as target_model:
            target = target_model.connection
            target.execute("DELETE FROM meta")
            _copy_rows(source, target, "meta", ("key", "value"))
            _copy_rows(
                source, target, "domains",
                (
                    "domain_id", "kind", "label", "language", "status",
                    "support_count", "created_epoch", "created_at",
                ),
                query=(
                    "SELECT domain_id,kind,label,language,status,support_count,"
                    "created_epoch,created_at FROM domains "
                    "WHERE kind NOT LIKE 'context.%' ORDER BY domain_id"
                ),
            )
            _copy_rows(
                source, target, "surface_index",
                ("language", "normalized", "surface_domain_id"),
            )
            _copy_rows(
                source, target, "senses",
                ("sense_id", "surface_domain_id", "ordinal", "support_count", "status"),
            )
            _copy_rows(
                source, target, "composites",
                (
                    "left_domain_id", "right_domain_id", "composite_domain_id",
                    "depth", "support_count", "source_count",
                ),
            )
            _copy_rows(
                source, target, "feature_weights",
                (
                    "domain_id", "role", "feature_domain_id", "weight",
                    "positive_count", "negative_count",
                ),
            )
            _copy_rows(
                source, target, "sense_candidates",
                (
                    "candidate_id", "surface_domain_id", "left_domain_id",
                    "right_domain_id", "support_count", "status",
                    "promoted_sense_id", "context_signature",
                ),
            )
            _copy_rows(
                source, target, "sense_candidate_sources",
                ("candidate_id", "source_id"),
            )
            target.commit()
    finally:
        source.close()
    return worker_path


def stage_documents(
    documents: Iterable[tuple[str, str, str, str]],
    work_directory: str | os.PathLike[str],
    requested_workers: int,
) -> list[Path]:
    """Stage whole source documents into approximately byte-balanced JSONL shards."""
    if requested_workers <= 0:
        raise ValueError("workers must be positive")
    worker_limit = min(int(requested_workers), MAX_WORKERS)
    work_dir = Path(work_directory)
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = [work_dir / f"worker_{i:02d}.input.jsonl" for i in range(worker_limit)]
    loads = [0 for _ in paths]
    counts = [0 for _ in paths]
    handles = [path.open("w", encoding="utf-8", newline="\n") for path in paths]
    total_documents = 0
    try:
        for language, source_id, source_sha256, text in documents:
            index = min(range(worker_limit), key=lambda item: loads[item])
            payload_bytes = len(text.encode("utf-8"))
            row = {
                "language": language,
                "source_id": source_id,
                "source_sha256": source_sha256,
                "text": text,
            }
            handles[index].write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            loads[index] += payload_bytes
            counts[index] += 1
            total_documents += 1
            if total_documents % 5 == 0:
                print(
                    f"staging_progress documents={total_documents} "
                    f"assigned_bytes={sum(loads)}",
                    flush=True,
                )
    finally:
        for handle in handles:
            handle.close()

    if total_documents == 0:
        raise ValueError("Training manifest contains no training documents")
    active = [path for path, count in zip(paths, counts) if count > 0]
    for path, count, byte_count in zip(paths, counts, loads):
        if count:
            print(
                f"worker_shard file={path.name} documents={count} bytes={byte_count}",
                flush=True,
            )
        else:
            path.unlink(missing_ok=True)
    print(
        f"staging_complete documents={total_documents} workers={len(active)}",
        flush=True,
    )
    return active


def process_worker_shard(
    worker_index: int,
    input_path: str,
    database_path: str,
    epoch: int,
    model_args: dict[str, Any],
) -> dict[str, Any]:
    """Run one private shard in one spawned process."""
    input_file = Path(input_path)
    database_file = Path(database_path)
    started = time.perf_counter()
    totals = {
        "documents": 0,
        "paragraphs": 0,
        "sentences": 0,
        "surface_occurrences": 0,
        "composite_units": 0,
    }
    print(
        f"worker_start id={worker_index} pid={os.getpid()} input={input_file.name}",
        flush=True,
    )
    with HELDG02WorkerGraph(database_file, worker_index=worker_index, **model_args) as model:
        with input_file.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                language = str(item["language"])
                source_id = str(item["source_id"])
                source_sha256 = str(item["source_sha256"])
                text = str(item["text"])
                document_started = time.perf_counter()
                print(
                    f"worker_document_start worker={worker_index} "
                    f"document={line_number} lang={language} "
                    f"bytes={len(text.encode('utf-8'))} source={source_id[:120]}",
                    flush=True,
                )

                def report_progress(event: dict[str, Any]) -> None:
                    if event.get("event") != "sentence_progress":
                        return
                    sentence_count = int(event.get("sentences_completed", 0))
                    if sentence_count and sentence_count % 250 == 0:
                        print(
                            f"worker_document_progress worker={worker_index} "
                            f"lang={language} paragraph={event['paragraph']} "
                            f"sentences={sentence_count} "
                            f"surfaces={event['surface_occurrences']}",
                            flush=True,
                        )

                result = model.ingest_document(
                    language=language,
                    source_id=source_id,
                    source_sha256=source_sha256,
                    text=text,
                    epoch=epoch,
                    progress_callback=report_progress,
                )
                totals["documents"] += 1
                for key in (
                    "paragraphs", "sentences", "surface_occurrences", "composite_units"
                ):
                    totals[key] += int(result[key])
                print(
                    f"worker_document_complete worker={worker_index} "
                    f"lang={language} sentences={result['sentences']} "
                    f"surfaces={result['surface_occurrences']} "
                    f"elapsed={time.perf_counter() - document_started:.1f}s",
                    flush=True,
                )
        model.connection.commit()
        model.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        model.connection.commit()

    totals["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(
        f"worker_complete id={worker_index} pid={os.getpid()} "
        f"documents={totals['documents']} sentences={totals['sentences']} "
        f"surfaces={totals['surface_occurrences']} "
        f"elapsed={totals['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return totals


def read_base_domain_snapshot(
    base_database: str | os.PathLike[str],
) -> tuple[set[int], dict[int, int]]:
    connection = sqlite3.connect(str(base_database))
    try:
        domain_ids: set[int] = set()
        support_counts: dict[int, int] = {}
        for row in connection.execute(
            "SELECT domain_id,support_count FROM domains "
            "WHERE kind NOT LIKE 'context.%'"
        ):
            domain_id = int(row[0])
            domain_ids.add(domain_id)
            support_counts[domain_id] = int(row[1])
        return domain_ids, support_counts
    finally:
        connection.close()


def _map_signature(signature: str, domain_map: dict[int, int]) -> str:
    if not signature:
        return ""
    mapped_parts: list[str] = []
    for part in signature.split("|"):
        if ":" not in part:
            raise ValueError(f"Invalid sense context signature: {signature!r}")
        role, raw_id = part.rsplit(":", 1)
        old_id = int(raw_id)
        if old_id == -1:
            new_id = -1
        else:
            try:
                new_id = domain_map[old_id]
            except KeyError as exc:
                raise ValueError(
                    f"Missing domain mapping for sense feature {old_id}"
                ) from exc
        mapped_parts.append(f"{role}:{new_id}")
    return "|".join(mapped_parts)


def _merge_one_worker(
    model: HELDynamicGraph,
    worker_database: Path,
    *,
    epoch: int,
    base_domain_ids: set[int],
    base_support_counts: dict[int, int],
    shard_id: int,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> None:
    worker = sqlite3.connect(str(worker_database))
    worker.row_factory = sqlite3.Row
    domain_map: dict[int, int] = {}
    try:
        domain_query = (
            "SELECT domain_id,kind,label,language,status,support_count "
            "FROM domains ORDER BY domain_id"
        )

        def report(stage: str, processed: int, total: int) -> None:
            if progress_callback is not None and (
                processed == total or processed % 25000 == 0
            ):
                progress_callback(stage, processed, total)

        domain_total = int(worker.execute(
            "SELECT COUNT(*) FROM domains WHERE kind NOT LIKE 'context.%'"
        ).fetchone()[0])
        domain_processed = 0

        # Seed copies preserve all base IDs exactly; avoid one canonical SELECT
        # per base domain. Workers only mutate support counts, never base identity.
        for row in worker.execute(domain_query):
            local_id = int(row["domain_id"])
            kind = str(row["kind"])
            if kind.startswith("context."):
                continue
            if local_id in base_domain_ids:
                domain_map[local_id] = local_id
            elif kind == "surface":
                if row["language"] is None:
                    raise ValueError("Surface domain is missing language")
                domain_map[local_id] = model._get_surface(
                    str(row["language"]), str(row["label"]), epoch
                )
            elif kind == "boundary":
                if row["language"] is None:
                    raise ValueError("Boundary domain is missing language")
                mapped = model._get_boundary(
                    str(row["language"]), str(row["label"]), epoch
                )
                if mapped is None:
                    raise RuntimeError("Boundary resolver returned no domain")
                domain_map[local_id] = mapped
            else:
                raise ValueError(
                    "Workers may introduce only surface and boundary nodes; "
                    f"unexpected new domain kind={kind!r}"
                )
            if not kind.startswith("context."):
                domain_processed += 1
                report("domain_identity_map", domain_processed, domain_total)

        # Only these kinds change support_count during worker document ingestion.
        support_query = (
            "SELECT domain_id,kind,support_count FROM domains "
            "WHERE kind IN ('surface','boundary','composite') ORDER BY domain_id"
        )
        support_total = int(worker.execute(
            "SELECT COUNT(*) FROM domains "
            "WHERE kind IN ('surface','boundary','composite')"
        ).fetchone()[0])
        support_processed = 0
        for row in worker.execute(support_query):
            local_id = int(row["domain_id"])
            mapped_id = domain_map[local_id]
            delta = int(row["support_count"]) - base_support_counts.get(local_id, 0)
            if delta:
                model.connection.execute(
                    "UPDATE domains SET support_count=support_count+? WHERE domain_id=?",
                    (delta, mapped_id),
                )
            support_processed += 1
            report("support_count_merge", support_processed, support_total)

        # Context identities use source provenance and byte regions, never local IDs.
        context_total = int(worker.execute(
            "SELECT COUNT(*) FROM context_records"
        ).fetchone()[0])
        context_processed = 0
        context_rows = worker.execute(
            """
            SELECT cr.*,d.label
            FROM context_records cr
            JOIN domains d ON d.domain_id=cr.context_domain_id
            ORDER BY
                CASE cr.kind
                    WHEN 'document' THEN 0
                    WHEN 'paragraph' THEN 1
                    WHEN 'sentence' THEN 2
                    ELSE 3
                END,
                cr.source_id,cr.byte_start,cr.byte_end
            """
        )
        for row in context_rows:
            local_context_id = int(row["context_domain_id"])
            local_parent = row["parent_context_id"]
            if local_parent is None:
                parent_id = None
            else:
                try:
                    parent_id = domain_map[int(local_parent)]
                except KeyError as exc:
                    raise ValueError(
                        f"Missing parent context mapping: {local_parent}"
                    ) from exc

            existing = model.connection.execute(
                "SELECT context_domain_id FROM context_records "
                "WHERE source_id=? AND source_sha256=? AND kind=? "
                "AND byte_start=? AND byte_end=?",
                (
                    str(row["source_id"]), str(row["source_sha256"]),
                    str(row["kind"]), int(row["byte_start"]), int(row["byte_end"]),
                ),
            ).fetchone()
            if existing is None:
                global_context_id = model._new_domain(
                    f"context.{row['kind']}",
                    str(row["label"]),
                    str(row["language"]),
                    epoch=int(row["epoch"]),
                )
                model.connection.execute(
                    "INSERT INTO context_records(context_domain_id,kind,parent_context_id,"
                    "source_id,source_sha256,language,byte_start,byte_end,content,epoch) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        global_context_id, str(row["kind"]), parent_id,
                        str(row["source_id"]), str(row["source_sha256"]),
                        str(row["language"]), int(row["byte_start"]),
                        int(row["byte_end"]), row["content"], int(row["epoch"]),
                    ),
                )
            else:
                global_context_id = int(existing["context_domain_id"])
                model.connection.execute(
                    "UPDATE context_records SET parent_context_id=?,language=?,"
                    "content=?,epoch=? WHERE context_domain_id=?",
                    (
                        parent_id, str(row["language"]), row["content"],
                        int(row["epoch"]), global_context_id,
                    ),
                )
            domain_map[local_context_id] = global_context_id
            context_processed += 1
            report("context_records", context_processed, context_total)

        member_total = int(worker.execute(
            "SELECT COUNT(*) FROM context_members"
        ).fetchone()[0])
        member_processed = 0
        member_rows = worker.execute(
            "SELECT context_id,position,role,domain_id,surface_id,sense_id,"
            "byte_start,byte_end FROM context_members "
            "ORDER BY context_id,position,role"
        )
        for row in member_rows:
            try:
                context_id = domain_map[int(row["context_id"])]
                domain_id = domain_map[int(row["domain_id"])]
                surface_id = (
                    None if row["surface_id"] is None
                    else domain_map[int(row["surface_id"])]
                )
                sense_id = (
                    None if row["sense_id"] is None
                    else domain_map[int(row["sense_id"])]
                )
            except KeyError as exc:
                raise ValueError(f"Missing context-member mapping: {exc}") from exc
            model.connection.execute(
                "INSERT OR REPLACE INTO context_members("
                "context_id,position,role,domain_id,surface_id,sense_id,byte_start,byte_end"
                ") VALUES(?,?,?,?,?,?,?,?)",
                (
                    context_id, int(row["position"]), str(row["role"]),
                    domain_id, surface_id, sense_id,
                    int(row["byte_start"]), int(row["byte_end"]),
                ),
            )
            member_processed += 1
            report("context_members", member_processed, member_total)

        edge_total = int(worker.execute(
            "SELECT COUNT(*) FROM domain_edges"
        ).fetchone()[0])
        edge_processed = 0
        edge_rows = worker.execute(
            "SELECT source_domain_id,target_domain_id,edge_type,role,ordinal,count,weight "
            "FROM domain_edges "
            "ORDER BY source_domain_id,target_domain_id,edge_type,role,ordinal"
        )
        for row in edge_rows:
            source_id = domain_map[int(row["source_domain_id"])]
            target_id = domain_map[int(row["target_domain_id"])]
            model.connection.execute(
                "INSERT INTO domain_edges(source_domain_id,target_domain_id,edge_type,"
                "role,ordinal,count,weight) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(source_domain_id,target_domain_id,edge_type,role,ordinal) "
                "DO UPDATE SET count=count+excluded.count,weight=weight+excluded.weight",
                (
                    source_id, target_id, str(row["edge_type"]), str(row["role"]),
                    int(row["ordinal"]), float(row["count"]), float(row["weight"]),
                ),
            )
            edge_processed += 1
            report("domain_edges", edge_processed, edge_total)

        pair_total = int(worker.execute(
            "SELECT COUNT(*) FROM pair_observations"
        ).fetchone()[0])
        pair_processed = 0
        pair_rows = worker.execute(
            """
            SELECT p.left_domain_id,p.right_domain_id,
                   o.source_id,o.byte_start,o.epoch
            FROM pair_observations o
            JOIN pair_candidates p ON p.candidate_id=o.candidate_id
            ORDER BY o.source_id,o.byte_start
            """
        )
        for row in pair_rows:
            model._observe_pair(
                domain_map[int(row["left_domain_id"])],
                domain_map[int(row["right_domain_id"])],
                str(row["source_id"]),
                int(row["byte_start"]),
                int(row["epoch"]),
            )
            pair_processed += 1
            report("pair_observations", pair_processed, pair_total)

        occurrence_total = int(worker.execute(
            "SELECT COUNT(*) FROM sense_candidate_occurrences"
        ).fetchone()[0])
        occurrence_processed = 0
        occurrence_rows = worker.execute(
            """
            SELECT o.source_id,o.byte_start,o.context_id,o.position,
                   c.surface_domain_id,c.left_domain_id,c.right_domain_id,
                   c.context_signature
            FROM sense_candidate_occurrences o
            JOIN sense_candidates c ON c.candidate_id=o.candidate_id
            ORDER BY o.source_id,o.byte_start
            """
        )
        for row in occurrence_rows:
            surface_id = domain_map[int(row["surface_domain_id"])]
            left_local_id = int(row["left_domain_id"])
            right_local_id = int(row["right_domain_id"])
            left_id = -1 if left_local_id == -1 else domain_map[left_local_id]
            right_id = -1 if right_local_id == -1 else domain_map[right_local_id]
            signature = _map_signature(str(row["context_signature"]), domain_map)
            model.connection.execute(
                "INSERT OR IGNORE INTO sense_candidates("
                "surface_domain_id,left_domain_id,right_domain_id,context_signature"
                ") VALUES(?,?,?,?)",
                (surface_id, left_id, right_id, signature),
            )
            candidate = model.connection.execute(
                "SELECT candidate_id FROM sense_candidates "
                "WHERE surface_domain_id=? AND left_domain_id=? "
                "AND right_domain_id=? AND context_signature=?",
                (surface_id, left_id, right_id, signature),
            ).fetchone()
            candidate_id = int(candidate["candidate_id"])
            context_id = domain_map[int(row["context_id"])]
            source_id = str(row["source_id"])
            byte_start = int(row["byte_start"])
            existing_occurrence = model.connection.execute(
                "SELECT 1 FROM sense_candidate_occurrences "
                "WHERE candidate_id=? AND source_id=? AND byte_start=?",
                (candidate_id, source_id, byte_start),
            ).fetchone()
            if existing_occurrence is None:
                model.connection.execute(
                    "INSERT INTO sense_candidate_occurrences("
                    "candidate_id,source_id,byte_start,context_id,position"
                    ") VALUES(?,?,?,?,?)",
                    (
                        candidate_id, source_id, byte_start, context_id,
                        int(row["position"]),
                    ),
                )
                model.connection.execute(
                    "UPDATE sense_candidates SET support_count=support_count+1 "
                    "WHERE candidate_id=?",
                    (candidate_id,),
                )
                model.connection.execute(
                    "INSERT OR IGNORE INTO sense_candidate_sources(candidate_id,source_id) "
                    "VALUES(?,?)",
                    (candidate_id, source_id),
                )
            else:
                model.connection.execute(
                    "UPDATE sense_candidate_occurrences SET context_id=?,position=? "
                    "WHERE candidate_id=? AND source_id=? AND byte_start=?",
                    (
                        context_id, int(row["position"]),
                        candidate_id, source_id, byte_start,
                    ),
                )
            occurrence_processed += 1
            report("sense_candidate_occurrences", occurrence_processed, occurrence_total)

        source_rows = worker.execute(
            "SELECT source_id,source_sha256,language,split,last_epoch,byte_count "
            "FROM training_sources"
        )
        for row in source_rows:
            model.connection.execute(
                "INSERT INTO training_sources(source_id,source_sha256,language,split,"
                "last_epoch,byte_count) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(source_id) DO UPDATE SET "
                "source_sha256=excluded.source_sha256,language=excluded.language,"
                "split=excluded.split,last_epoch=excluded.last_epoch,"
                "byte_count=excluded.byte_count",
                tuple(row),
            )

        _ensure_event_table(model.connection)
        event_total = int(worker.execute(
            f"SELECT COUNT(*) FROM {EVENT_TABLE}"
        ).fetchone()[0])
        event_processed = 0
        event_rows = worker.execute(
            f"SELECT domain_id,role,feature_domain_id,positive_mass,negative_mass,"
            f"positive_count,negative_count FROM {EVENT_TABLE} "
            "ORDER BY domain_id,role,feature_domain_id"
        )
        for row in event_rows:
            domain_id = domain_map[int(row["domain_id"])]
            feature_id = domain_map[int(row["feature_domain_id"])]
            model.connection.execute(
                f"""
                INSERT INTO {EVENT_TABLE}(
                    shard_id,domain_id,role,feature_domain_id,
                    positive_mass,negative_mass,positive_count,negative_count
                ) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(shard_id,domain_id,role,feature_domain_id) DO UPDATE SET
                    positive_mass=positive_mass+excluded.positive_mass,
                    negative_mass=negative_mass+excluded.negative_mass,
                    positive_count=positive_count+excluded.positive_count,
                    negative_count=negative_count+excluded.negative_count
                """,
                (
                    shard_id, domain_id, str(row["role"]), feature_id,
                    float(row["positive_mass"]), float(row["negative_mass"]),
                    int(row["positive_count"]), int(row["negative_count"]),
                ),
            )
            event_processed += 1
            report("relation_events", event_processed, event_total)
    finally:
        worker.close()


def merge_worker_shards(
    model: HELDynamicGraph,
    worker_databases: Sequence[str | os.PathLike[str]],
    *,
    epoch: int,
) -> None:
    """Merge all shards into the canonical HEL graph; caller owns transaction."""
    base_domain_ids, base_support_counts = read_base_domain_snapshot(
        model.database_path
    )
    _ensure_event_table(model.connection)
    for shard_id, path in enumerate(worker_databases):
        _merge_one_worker(
            model,
            Path(path),
            epoch=epoch,
            base_domain_ids=base_domain_ids,
            base_support_counts=base_support_counts,
            shard_id=shard_id,
        )


def apply_relation_events(model: HELDynamicGraph) -> int:
    """Apply deterministic sparse mini-batch updates in stable shard order."""
    _ensure_event_table(model.connection)
    rows = model.connection.execute(
        f"SELECT shard_id,domain_id,role,feature_domain_id,positive_mass,negative_mass,"
        f"positive_count,negative_count FROM {EVENT_TABLE} "
        "ORDER BY shard_id,domain_id,role,feature_domain_id"
    )
    updated = 0
    for row in rows:
        domain_id = int(row["domain_id"])
        role = str(row["role"])
        feature_id = int(row["feature_domain_id"])
        positive_mass = float(row["positive_mass"])
        negative_mass = float(row["negative_mass"])
        total_examples = int(row["positive_count"]) + int(row["negative_count"])
        if total_examples <= 0:
            continue
        current = model.connection.execute(
            "SELECT weight FROM feature_weights "
            "WHERE domain_id=? AND role=? AND feature_domain_id=?",
            (domain_id, role, feature_id),
        ).fetchone()
        weight = 0.0 if current is None else float(current["weight"])
        probability = model._sigmoid(weight)
        gradient = (
            positive_mass * (1.0 - probability)
            - negative_mass * probability
        ) / total_examples - model.l2 * weight
        new_weight = max(-8.0, min(8.0, weight + model.learning_rate * gradient))
        positive_count = int(row["positive_count"])
        negative_count = int(row["negative_count"])
        if current is None:
            model.connection.execute(
                "INSERT INTO feature_weights(domain_id,role,feature_domain_id,"
                "weight,positive_count,negative_count) VALUES(?,?,?,?,?,?)",
                (
                    domain_id, role, feature_id, new_weight,
                    positive_count, negative_count,
                ),
            )
        else:
            model.connection.execute(
                "UPDATE feature_weights SET weight=?,"
                "positive_count=positive_count+?,negative_count=negative_count+? "
                "WHERE domain_id=? AND role=? AND feature_domain_id=?",
                (
                    new_weight, positive_count, negative_count,
                    domain_id, role, feature_id,
                ),
            )
        updated += 1
    model.connection.execute(f"DELETE FROM {EVENT_TABLE}")
    return updated


def promote_sense_candidates(model: HELDynamicGraph, *, epoch: int) -> int:
    """Promote senses only after evidence from every worker has been reduced."""
    rows = model.connection.execute(
        "SELECT candidate_id,support_count FROM sense_candidates "
        "WHERE status='provisional' AND support_count>=? "
        "ORDER BY support_count DESC,candidate_id",
        (model.sense_min_occurrences,),
    ).fetchall()
    promoted = 0
    for row in rows:
        source_count = model.connection.execute(
            "SELECT COUNT(*) FROM sense_candidate_sources WHERE candidate_id=?",
            (int(row["candidate_id"]),),
        ).fetchone()[0]
        if int(source_count) < model.sense_min_documents:
            continue
        model._promote_sense_candidate(int(row["candidate_id"]), epoch)
        promoted += 1
    return promoted
