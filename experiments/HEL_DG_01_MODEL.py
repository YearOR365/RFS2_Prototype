from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from rfs2.family_graph import FamilyGraph
from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer

GRAPH_FORMAT = "HEL-FRACTAL-DYNAMIC-DOMAIN-GRAPH"
GRAPH_SCHEMA_VERSION = 2
CHECKPOINT_FORMAT = "HEL-FRACTAL-DYNAMIC-GROWTH"
CHECKPOINT_VERSION = 1
GRAPH_TENSOR_NAME = "hel.dynamic_domain_graph.sqlite"
PUNCTUATION_END = frozenset(".!?。！？؟")
COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})


@dataclass(frozen=True)
class SurfaceToken:
    form: str
    normalized: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Unit:
    domain_id: int
    surface_id: int | None
    start: int
    end: int
    depth: int = 0


def _is_han_or_kana(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
    )


def normalize_surface(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    return value.casefold()


def tokenize_surface(text: str) -> list[SurfaceToken]:
    """Unicode surface segmentation; no BPE, fixed vocabulary, or token limit.

    Space-delimited scripts form lexical runs. Han/Kana characters begin as
    individual primitives; repeated sequences may later become recursive
    composite domains. Punctuation is retained as a surface signal.
    """
    result: list[SurfaceToken] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        start = i
        category = unicodedata.category(ch)

        if _is_han_or_kana(ch):
            i += 1
            while i < n and unicodedata.category(text[i]) in COMBINING_CATEGORIES:
                i += 1
        elif category[0] in {"L", "N"} or category in COMBINING_CATEGORIES:
            i += 1
            while i < n:
                nxt = text[i]
                nxt_cat = unicodedata.category(nxt)
                if _is_han_or_kana(nxt):
                    break
                if nxt_cat[0] in {"L", "N"} or nxt_cat in COMBINING_CATEGORIES:
                    i += 1
                    continue
                if nxt in {"'", "’"} and i + 1 < n:
                    after = unicodedata.category(text[i + 1])
                    if after[0] in {"L", "N"}:
                        i += 1
                        continue
                break
        else:
            i += 1
            while i < n and unicodedata.category(text[i]) in COMBINING_CATEGORIES:
                i += 1

        form = text[start:i]
        normalized = normalize_surface(form)
        if normalized:
            result.append(SurfaceToken(form, normalized, start, i))
    return result


def iter_paragraph_spans(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield non-empty paragraphs and their character offsets."""
    cursor = 0
    for match in re.finditer(r"\n[ \t]*\n+", text):
        raw_start, raw_end = cursor, match.start()
        raw = text[raw_start:raw_end]
        left_trim = len(raw) - len(raw.lstrip())
        right_trim = len(raw.rstrip())
        if right_trim > left_trim:
            start = raw_start + left_trim
            end = raw_start + right_trim
            yield text[start:end], start, end
        cursor = match.end()

    raw = text[cursor:]
    left_trim = len(raw) - len(raw.lstrip())
    right_trim = len(raw.rstrip())
    if right_trim > left_trim:
        start = cursor + left_trim
        end = cursor + right_trim
        yield text[start:end], start, end


def iter_sentence_spans(paragraph: str) -> Iterator[tuple[str, int, int]]:
    """Split at sentence punctuation/newlines without imposing a length cap."""
    start = 0
    i = 0
    while i < len(paragraph):
        ch = paragraph[i]
        boundary = False
        if ch in PUNCTUATION_END:
            if ch in "。！？؟" or i + 1 == len(paragraph) or paragraph[i + 1].isspace():
                boundary = True
        elif ch == "\n":
            boundary = True

        if boundary:
            end = i + 1
            raw = paragraph[start:end]
            left = len(raw) - len(raw.lstrip())
            right = len(raw.rstrip())
            if right > left:
                a, b = start + left, start + right
                yield paragraph[a:b], a, b
            start = end
        i += 1

    raw = paragraph[start:]
    left = len(raw) - len(raw.lstrip())
    right = len(raw.rstrip())
    if right > left:
        a, b = start + left, start + right
        yield paragraph[a:b], a, b


class HELDynamicGraph:
    """Variable-size semantic/context graph with online sparse relational learning.

    The model has no global embedding width, fixed layer count, fixed vocabulary,
    or fixed context window. Learned scalar parameters are sparse, typed relation
    weights created only when a domain-role-feature relation is observed.
    """

    def __init__(
        self,
        database_path: str | os.PathLike[str],
        *,
        learning_rate: float = 0.08,
        l2: float = 0.015,
        min_sense_fit: float = -0.12,
        sense_min_occurrences: int = 4,
        sense_min_documents: int = 2,
        pair_min_occurrences: int = 3,
        pair_min_documents: int = 2,
        negative_samples: int = 1,
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.min_sense_fit = float(min_sense_fit)
        self.sense_min_occurrences = int(sense_min_occurrences)
        self.sense_min_documents = int(sense_min_documents)
        self.pair_min_occurrences = int(pair_min_occurrences)
        self.pair_min_documents = int(pair_min_documents)
        self.negative_samples = int(negative_samples)
        # Keep only recently used composite lookups. A full Python dict of every
        # composite can itself consume hundreds of MiB in each spawned worker.
        # The SQLite composite primary key supports bounded point lookups.
        self._composite_lookup_cache: OrderedDict[
            tuple[int, int], tuple[int, int] | None
        ] = OrderedDict()
        self._composite_lookup_cache_limit = 16_384

        for name, value in (
            ("learning_rate", self.learning_rate),
            ("l2", self.l2),
            ("sense_min_occurrences", self.sense_min_occurrences),
            ("sense_min_documents", self.sense_min_documents),
            ("pair_min_occurrences", self.pair_min_occurrences),
            ("pair_min_documents", self.pair_min_documents),
            ("negative_samples", self.negative_samples),
        ):
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if min(
            self.sense_min_occurrences,
            self.sense_min_documents,
            self.pair_min_occurrences,
            self.pair_min_documents,
        ) <= 0:
            raise ValueError("Growth evidence thresholds must be positive")

        self.connection = sqlite3.connect(str(self.database_path))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA temp_store=MEMORY")
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS domains (
                domain_id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                language TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                support_count INTEGER NOT NULL DEFAULT 0,
                created_epoch INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS surface_index (
                language TEXT NOT NULL,
                normalized TEXT NOT NULL,
                surface_domain_id INTEGER NOT NULL UNIQUE,
                PRIMARY KEY(language, normalized),
                FOREIGN KEY(surface_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS senses (
                sense_id INTEGER PRIMARY KEY,
                surface_domain_id INTEGER NOT NULL,
                ordinal INTEGER NOT NULL,
                support_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                UNIQUE(surface_domain_id, ordinal),
                FOREIGN KEY(surface_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(sense_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS context_records (
                context_domain_id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                parent_context_id INTEGER,
                source_id TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                language TEXT NOT NULL,
                byte_start INTEGER NOT NULL,
                byte_end INTEGER NOT NULL,
                content TEXT,
                epoch INTEGER NOT NULL,
                FOREIGN KEY(context_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(parent_context_id) REFERENCES context_records(context_domain_id)
            );

            CREATE TABLE IF NOT EXISTS context_members (
                context_id INTEGER NOT NULL,
                position INTEGER NOT NULL,
                role TEXT NOT NULL,
                domain_id INTEGER NOT NULL,
                surface_id INTEGER,
                sense_id INTEGER,
                byte_start INTEGER NOT NULL,
                byte_end INTEGER NOT NULL,
                PRIMARY KEY(context_id, position, role),
                FOREIGN KEY(context_id) REFERENCES context_records(context_domain_id),
                FOREIGN KEY(domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS domain_edges (
                source_domain_id INTEGER NOT NULL,
                target_domain_id INTEGER NOT NULL,
                edge_type TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT '',
                ordinal INTEGER NOT NULL DEFAULT -1,
                count REAL NOT NULL DEFAULT 0,
                weight REAL NOT NULL DEFAULT 0,
                PRIMARY KEY(source_domain_id, target_domain_id, edge_type, role, ordinal),
                FOREIGN KEY(source_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(target_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS composites (
                left_domain_id INTEGER NOT NULL,
                right_domain_id INTEGER NOT NULL,
                composite_domain_id INTEGER NOT NULL UNIQUE,
                depth INTEGER NOT NULL,
                support_count INTEGER NOT NULL,
                source_count INTEGER NOT NULL,
                PRIMARY KEY(left_domain_id, right_domain_id),
                FOREIGN KEY(left_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(right_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(composite_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS pair_candidates (
                candidate_id INTEGER PRIMARY KEY,
                left_domain_id INTEGER NOT NULL,
                right_domain_id INTEGER NOT NULL,
                support_count INTEGER NOT NULL DEFAULT 0,
                UNIQUE(left_domain_id, right_domain_id),
                FOREIGN KEY(left_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(right_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS pair_observations (
                candidate_id INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                byte_start INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                PRIMARY KEY(candidate_id, source_id, byte_start),
                FOREIGN KEY(candidate_id) REFERENCES pair_candidates(candidate_id)
            );

            CREATE TABLE IF NOT EXISTS candidate_sources (
                candidate_id INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                PRIMARY KEY(candidate_id, source_id),
                FOREIGN KEY(candidate_id) REFERENCES pair_candidates(candidate_id)
            );

            CREATE TABLE IF NOT EXISTS sense_candidates (
                candidate_id INTEGER PRIMARY KEY,
                surface_domain_id INTEGER NOT NULL,
                left_domain_id INTEGER NOT NULL,
                right_domain_id INTEGER NOT NULL,
                support_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'provisional',
                promoted_sense_id INTEGER,
                context_signature TEXT NOT NULL DEFAULT '',
                UNIQUE(surface_domain_id, left_domain_id, right_domain_id, context_signature),
                FOREIGN KEY(surface_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(left_domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(right_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS sense_candidate_sources (
                candidate_id INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                PRIMARY KEY(candidate_id, source_id),
                FOREIGN KEY(candidate_id) REFERENCES sense_candidates(candidate_id)
            );

            CREATE TABLE IF NOT EXISTS sense_candidate_occurrences (
                candidate_id INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                byte_start INTEGER NOT NULL,
                context_id INTEGER NOT NULL,
                position INTEGER NOT NULL,
                PRIMARY KEY(candidate_id, source_id, byte_start),
                FOREIGN KEY(candidate_id) REFERENCES sense_candidates(candidate_id),
                FOREIGN KEY(context_id) REFERENCES context_records(context_domain_id)
            );

            CREATE TABLE IF NOT EXISTS feature_weights (
                domain_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                feature_domain_id INTEGER NOT NULL,
                weight REAL NOT NULL DEFAULT 0,
                positive_count INTEGER NOT NULL DEFAULT 0,
                negative_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(domain_id, role, feature_domain_id),
                FOREIGN KEY(domain_id) REFERENCES domains(domain_id),
                FOREIGN KEY(feature_domain_id) REFERENCES domains(domain_id)
            );

            CREATE TABLE IF NOT EXISTS training_sources (
                source_id TEXT PRIMARY KEY,
                source_sha256 TEXT NOT NULL,
                language TEXT NOT NULL,
                split TEXT NOT NULL,
                last_epoch INTEGER NOT NULL,
                byte_count INTEGER NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_context_source_region
                ON context_records(source_id,source_sha256,kind,byte_start,byte_end);
            CREATE INDEX IF NOT EXISTS idx_context_kind_epoch
                ON context_records(kind, epoch);
            CREATE INDEX IF NOT EXISTS idx_context_parent
                ON context_records(parent_context_id, byte_start);
            CREATE INDEX IF NOT EXISTS idx_context_members_surface
                ON context_members(surface_id, context_id);
            CREATE INDEX IF NOT EXISTS idx_context_members_domain
                ON context_members(domain_id, context_id);
            CREATE INDEX IF NOT EXISTS idx_edges_source_type
                ON domain_edges(source_domain_id, edge_type, weight);
            CREATE INDEX IF NOT EXISTS idx_feature_lookup
                ON feature_weights(domain_id, role, weight);
            CREATE INDEX IF NOT EXISTS idx_sense_surface
                ON senses(surface_domain_id, status);
            """
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO meta(key,value) VALUES('graph_format',?)",
            (GRAPH_FORMAT,),
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO meta(key,value) VALUES('schema_version',?)",
            (str(GRAPH_SCHEMA_VERSION),),
        )
        existing = self.get_meta("graph_format")
        if existing != GRAPH_FORMAT or self.get_meta("schema_version") != str(GRAPH_SCHEMA_VERSION):
            raise ValueError("Unsupported HEL dynamic graph schema")
        self.connection.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return default if row is None else str(row["value"])

    def set_meta(self, key: str, value: Any) -> None:
        self.connection.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )

    def _new_domain(
        self,
        kind: str,
        label: str,
        language: str | None,
        *,
        status: str = "active",
        epoch: int = 0,
    ) -> int:
        cursor = self.connection.execute(
            "INSERT INTO domains(kind,label,language,status,created_epoch,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (kind, label, language, status, epoch, time.time()),
        )
        return int(cursor.lastrowid)

    def _get_surface(self, language: str, normalized: str, epoch: int) -> int:
        row = self.connection.execute(
            "SELECT surface_domain_id FROM surface_index WHERE language=? AND normalized=?",
            (language, normalized),
        ).fetchone()
        if row is not None:
            return int(row["surface_domain_id"])
        domain_id = self._new_domain(
            "surface", normalized, language, status="provisional", epoch=epoch
        )
        self.connection.execute(
            "INSERT INTO surface_index(language,normalized,surface_domain_id) VALUES(?,?,?)",
            (language, normalized, domain_id),
        )
        return domain_id

    def _get_boundary(self, language: str, role: str, epoch: int, *, create: bool = True) -> int | None:
        row = self.connection.execute(
            "SELECT domain_id FROM domains WHERE kind='boundary' AND language=? AND label=?",
            (language, role),
        ).fetchone()
        if row is not None:
            return int(row["domain_id"])
        if not create:
            return None
        domain_id = self._new_domain(
            "boundary", role, language, status="active", epoch=epoch
        )
        return domain_id

    def _create_context(
        self,
        kind: str,
        label: str,
        language: str,
        parent_id: int | None,
        source_id: str,
        source_sha256: str,
        byte_start: int,
        byte_end: int,
        content: str | None,
        epoch: int,
    ) -> int:
        existing = self.connection.execute(
            "SELECT context_domain_id,parent_context_id FROM context_records "
            "WHERE source_id=? AND source_sha256=? AND kind=? "
            "AND byte_start=? AND byte_end=?",
            (source_id, source_sha256, kind, byte_start, byte_end),
        ).fetchone()
        if existing is not None:
            domain_id = int(existing["context_domain_id"])
            self.connection.execute(
                "UPDATE context_records SET parent_context_id=?,language=?,content=?,epoch=? "
                "WHERE context_domain_id=?",
                (parent_id, language, content, epoch, domain_id),
            )
        else:
            domain_id = self._new_domain(
                f"context.{kind}", label, language, epoch=epoch
            )
            self.connection.execute(
                "INSERT INTO context_records(context_domain_id,kind,parent_context_id,"
                "source_id,source_sha256,language,byte_start,byte_end,content,epoch) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    domain_id,
                    kind,
                    parent_id,
                    source_id,
                    source_sha256,
                    language,
                    byte_start,
                    byte_end,
                    content,
                    epoch,
                ),
            )
        if parent_id is not None:
            self._add_edge(parent_id, domain_id, "CONTAINS", role=kind)
        return domain_id

    def _add_edge(
        self,
        source_id: int,
        target_id: int,
        edge_type: str,
        *,
        role: str = "",
        ordinal: int = -1,
        amount: float = 1.0,
        weight_delta: float = 0.0,
    ) -> None:
        self.connection.execute(
            "INSERT INTO domain_edges(source_domain_id,target_domain_id,edge_type,role,"
            "ordinal,count,weight) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(source_domain_id,target_domain_id,edge_type,role,ordinal) "
            "DO UPDATE SET count=count+excluded.count, weight=weight+excluded.weight",
            (source_id, target_id, edge_type, role, ordinal, amount, weight_delta),
        )

    def _lookup_composite(
        self, left_domain_id: int, right_domain_id: int
    ) -> tuple[int, int] | None:
        key = (int(left_domain_id), int(right_domain_id))
        cache = self._composite_lookup_cache
        if key in cache:
            value = cache.pop(key)
            cache[key] = value
            return value

        row = self.connection.execute(
            "SELECT composite_domain_id,depth FROM composites "
            "WHERE left_domain_id=? AND right_domain_id=?",
            key,
        ).fetchone()
        value = (
            None
            if row is None
            else (int(row["composite_domain_id"]), int(row["depth"]))
        )
        cache[key] = value
        if len(cache) > self._composite_lookup_cache_limit:
            cache.popitem(last=False)
        return value

    def _compose_units(self, base_units: list[Unit]) -> list[Unit]:
        """Apply learned pair compositions recursively until no known pair remains."""
        units = base_units
        while len(units) > 1:
            changed = False
            output: list[Unit] = []
            index = 0
            while index < len(units):
                if index + 1 < len(units):
                    left, right = units[index], units[index + 1]
                    entry = self._lookup_composite(left.domain_id, right.domain_id)
                    if entry is not None:
                        composite_id, depth = entry
                        output.append(
                            Unit(
                                composite_id,
                                None,
                                left.start,
                                right.end,
                                depth,
                            )
                        )
                        index += 2
                        changed = True
                        continue
                output.append(units[index])
                index += 1
            units = output
            if not changed:
                break
        return units

    def _observe_pair(
        self,
        left_id: int,
        right_id: int,
        source_id: str,
        byte_start: int,
        epoch: int,
    ) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO pair_candidates(left_domain_id,right_domain_id) VALUES(?,?)",
            (left_id, right_id),
        )
        row = self.connection.execute(
            "SELECT candidate_id FROM pair_candidates WHERE left_domain_id=? AND right_domain_id=?",
            (left_id, right_id),
        ).fetchone()
        candidate_id = int(row["candidate_id"])
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO pair_observations(candidate_id,source_id,byte_start,epoch) "
            "VALUES(?,?,?,?)",
            (candidate_id, source_id, byte_start, epoch),
        )
        if cursor.rowcount:
            self.connection.execute(
                "UPDATE pair_candidates SET support_count=support_count+1 WHERE candidate_id=?",
                (candidate_id,),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO candidate_sources(candidate_id,source_id) VALUES(?,?)",
                (candidate_id, source_id),
            )

    def promote_composites(self, *, epoch: int, commit: bool = True) -> int:
        """Promote repeated ordered pairs into recursively reusable domains.

        The birth rule is corpus-evidence plus a simple description-length
        criterion: replacing two references with one reusable composite pays
        for its two child references after more than two occurrences.
        """
        rows = self.connection.execute(
            "SELECT p.candidate_id,p.left_domain_id,p.right_domain_id,p.support_count,"
            "(SELECT COUNT(*) FROM candidate_sources s WHERE s.candidate_id=p.candidate_id) "
            "AS source_count "
            "FROM pair_candidates p "
            "LEFT JOIN composites c ON c.left_domain_id=p.left_domain_id "
            "AND c.right_domain_id=p.right_domain_id "
            "WHERE c.composite_domain_id IS NULL "
            "AND p.support_count>=? "
            "ORDER BY p.support_count DESC,p.left_domain_id ASC,p.right_domain_id ASC",
            (self.pair_min_occurrences,),
        ).fetchall()

        created = 0
        for row in rows:
            source_count = int(row["source_count"])
            support_count = int(row["support_count"])
            if source_count < self.pair_min_documents:
                continue
            if support_count <= 2:
                continue

            left_id = int(row["left_domain_id"])
            right_id = int(row["right_domain_id"])
            labels = self.connection.execute(
                "SELECT domain_id,label,kind FROM domains WHERE domain_id IN (?,?)",
                (left_id, right_id),
            ).fetchall()
            by_id = {int(item["domain_id"]): item for item in labels}
            left_label = str(by_id[left_id]["label"])
            right_label = str(by_id[right_id]["label"])
            left_depth = self._domain_depth(left_id)
            right_depth = self._domain_depth(right_id)
            depth = max(left_depth, right_depth) + 1
            label = f"compose:{left_id}:{right_id}"
            composite_id = self._new_domain(
                "composite", label, None, epoch=epoch
            )
            self.connection.execute(
                "INSERT INTO composites(left_domain_id,right_domain_id,composite_domain_id,"
                "depth,support_count,source_count) VALUES(?,?,?,?,?,?)",
                (
                    left_id,
                    right_id,
                    composite_id,
                    depth,
                    support_count,
                    source_count,
                ),
            )
            self._add_edge(composite_id, left_id, "COMPOSES", role="left", ordinal=0)
            self._add_edge(composite_id, right_id, "COMPOSES", role="right", ordinal=1)
            created += 1

        if created:
            # The next sentence/batch must see the newly published compositions.
            self._composite_lookup_cache.clear()
        if commit:
            self.connection.commit()
        return created

    def _domain_depth(self, domain_id: int) -> int:
        row = self.connection.execute(
            "SELECT kind FROM domains WHERE domain_id=?", (domain_id,)
        ).fetchone()
        if row is None or row["kind"] != "composite":
            return 0
        row = self.connection.execute(
            "SELECT depth FROM composites WHERE composite_domain_id=?", (domain_id,)
        ).fetchone()
        return 0 if row is None else int(row["depth"])

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            exp_value = math.exp(-min(value, 40.0))
            return 1.0 / (1.0 + exp_value)
        exp_value = math.exp(max(value, -40.0))
        return exp_value / (1.0 + exp_value)

    def _feature_weight(self, domain_id: int, role: str, feature_id: int) -> float | None:
        row = self.connection.execute(
            "SELECT weight FROM feature_weights WHERE domain_id=? AND role=? "
            "AND feature_domain_id=?",
            (domain_id, role, feature_id),
        ).fetchone()
        return None if row is None else float(row["weight"])

    def _sense_fit(
        self,
        sense_id: int,
        context_features: Sequence[tuple[str, int]],
    ) -> float:
        values: list[float] = []
        for role, feature_id in context_features:
            weight = self._feature_weight(sense_id, role, feature_id)
            values.append(-0.25 if weight is None else weight)
        return 0.0 if not values else sum(values) / len(values)

    @staticmethod
    def _context_features(
        ids: Sequence[int | None],
        index: int,
        bos_domain_id: int | None,
        eos_domain_id: int | None,
    ) -> list[tuple[str, int]]:
        """Build dyadic context shells: 1, 2, 4, 8... until sentence boundaries.

        The scales are derived from the current sequence length. There is no
        fixed context window; only existing positions produce context features.
        """
        features: list[tuple[str, int]] = []
        distance = 1
        length = len(ids)
        while distance < length:
            left_index = index - distance
            if left_index >= 0 and ids[left_index] is not None:
                role = "left" if distance == 1 else f"left@{distance}"
                features.append((role, int(ids[left_index])))
            elif left_index < 0 and distance == 1 and bos_domain_id is not None:
                features.append(("left", int(bos_domain_id)))

            right_index = index + distance
            if right_index < length and ids[right_index] is not None:
                role = "right" if distance == 1 else f"right@{distance}"
                features.append((role, int(ids[right_index])))
            elif right_index >= length and distance == 1 and eos_domain_id is not None:
                features.append(("right", int(eos_domain_id)))

            distance *= 2

        if length == 1:
            if bos_domain_id is not None:
                features.append(("left", int(bos_domain_id)))
            if eos_domain_id is not None:
                features.append(("right", int(eos_domain_id)))
        return features

    def _promote_sense_candidate(self, candidate_id: int, epoch: int) -> int:
        candidate = self.connection.execute(
            "SELECT * FROM sense_candidates WHERE candidate_id=?",
            (candidate_id,),
        ).fetchone()
        if candidate is None:
            raise KeyError(f"Unknown sense candidate {candidate_id}")

        surface_id = int(candidate["surface_domain_id"])
        ordinal_row = self.connection.execute(
            "SELECT COALESCE(MAX(ordinal),0)+1 AS next_ordinal "
            "FROM senses WHERE surface_domain_id=?",
            (surface_id,),
        ).fetchone()
        ordinal = int(ordinal_row["next_ordinal"])
        surface = self.connection.execute(
            "SELECT label,language FROM domains WHERE domain_id=?",
            (surface_id,),
        ).fetchone()
        sense_id = self._new_domain(
            "sense",
            f"{surface['label']}#sense{ordinal}",
            surface["language"],
            epoch=epoch,
        )
        self.connection.execute(
            "INSERT INTO senses(sense_id,surface_domain_id,ordinal,support_count,status) "
            "VALUES(?,?,?,?, 'active')",
            (
                sense_id,
                surface_id,
                ordinal,
                int(candidate["support_count"]),
            ),
        )
        self._add_edge(surface_id, sense_id, "HAS_SENSE", role="surface_meaning")

        left_id = int(candidate["left_domain_id"])
        right_id = int(candidate["right_domain_id"])
        for role, feature_id in (("left", left_id), ("right", right_id)):
            if feature_id >= 0:
                self.connection.execute(
                    "INSERT OR REPLACE INTO feature_weights(domain_id,role,feature_domain_id,"
                    "weight,positive_count,negative_count) VALUES(?,?,?,?,?,?)",
                    (sense_id, role, feature_id, 0.25, 1, 0),
                )

        occurrences = self.connection.execute(
            "SELECT context_id,position FROM sense_candidate_occurrences "
            "WHERE candidate_id=?",
            (candidate_id,),
        ).fetchall()
        for occurrence in occurrences:
            context_id = int(occurrence["context_id"])
            position = int(occurrence["position"])
            self.connection.execute(
                "UPDATE context_members SET domain_id=?,sense_id=? "
                "WHERE context_id=? AND position=? AND role='base_unit' AND surface_id=?",
                (sense_id, sense_id, context_id, position, surface_id),
            )
            self._add_edge(context_id, sense_id, "OBSERVES", role="promoted_sense")
        self.connection.execute(
            "UPDATE sense_candidates SET status='promoted',promoted_sense_id=? "
            "WHERE candidate_id=?",
            (sense_id, candidate_id),
        )
        self.connection.execute(
            "UPDATE domains SET support_count=? WHERE domain_id=?",
            (int(candidate["support_count"]), sense_id),
        )
        return sense_id

    def _record_sense_candidate(
        self,
        surface_id: int,
        left_id: int | None,
        right_id: int | None,
        source_id: str,
        context_id: int,
        position: int,
        byte_start: int,
        context_features: Sequence[tuple[str, int]],
        epoch: int,
    ) -> int | None:
        left_key = -1 if left_id is None else int(left_id)
        right_key = -1 if right_id is None else int(right_id)
        context_signature = "|".join(
            f"{role}:{feature_id}" for role, feature_id in context_features
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO sense_candidates(surface_domain_id,left_domain_id,"
            "right_domain_id,context_signature) VALUES(?,?,?,?)",
            (surface_id, left_key, right_key, context_signature),
        )
        candidate = self.connection.execute(
            "SELECT * FROM sense_candidates "
            "WHERE surface_domain_id=? AND left_domain_id=? AND right_domain_id=? "
            "AND context_signature=?",
            (surface_id, left_key, right_key, context_signature),
        ).fetchone()
        candidate_id = int(candidate["candidate_id"])
        if candidate["status"] == "promoted":
            promoted_id = candidate["promoted_sense_id"]
            return None if promoted_id is None else int(promoted_id)

        existing_occurrence = self.connection.execute(
            "SELECT 1 FROM sense_candidate_occurrences "
            "WHERE candidate_id=? AND source_id=? AND byte_start=?",
            (candidate_id, source_id, byte_start),
        ).fetchone()
        self.connection.execute(
            "INSERT INTO sense_candidate_occurrences(candidate_id,source_id,byte_start,"
            "context_id,position) VALUES(?,?,?,?,?) "
            "ON CONFLICT(candidate_id,source_id,byte_start) DO UPDATE SET "
            "context_id=excluded.context_id,position=excluded.position",
            (candidate_id, source_id, byte_start, context_id, position),
        )
        if existing_occurrence is None:
            self.connection.execute(
                "UPDATE sense_candidates SET support_count=support_count+1 "
                "WHERE candidate_id=?",
                (candidate_id,),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO sense_candidate_sources(candidate_id,source_id) "
                "VALUES(?,?)",
                (candidate_id, source_id),
            )

        current = self.connection.execute(
            "SELECT support_count,(SELECT COUNT(*) FROM sense_candidate_sources s "
            "WHERE s.candidate_id=c.candidate_id) AS source_count "
            "FROM sense_candidates c WHERE candidate_id=?",
            (candidate_id,),
        ).fetchone()
        if (
            int(current["support_count"]) >= self.sense_min_occurrences
            and int(current["source_count"]) >= self.sense_min_documents
        ):
            return self._promote_sense_candidate(candidate_id, epoch)
        return None

    def _resolve_surface_domain(
        self,
        surface_id: int,
        left_id: int | None,
        right_id: int | None,
        context_features: Sequence[tuple[str, int]],
        source_id: str,
        context_id: int,
        position: int,
        byte_start: int,
        epoch: int,
    ) -> tuple[int, int | None, float]:
        senses = self.connection.execute(
            "SELECT sense_id FROM senses WHERE surface_domain_id=? AND status='active'",
            (surface_id,),
        ).fetchall()

        if not senses:
            promoted = self._record_sense_candidate(
                surface_id,
                left_id,
                right_id,
                source_id,
                context_id,
                position,
                byte_start,
                context_features,
                epoch,
            )
            if promoted is not None:
                return promoted, promoted, 0.0
            return surface_id, None, 0.0

        scored = [
            (
                self._sense_fit(int(row["sense_id"]), context_features),
                int(row["sense_id"]),
            )
            for row in senses
        ]
        scored.sort(reverse=True)
        best_score, best_sense = scored[0]

        if len(scored) > 0 and best_score < self.min_sense_fit:
            promoted = self._record_sense_candidate(
                surface_id,
                left_id,
                right_id,
                source_id,
                context_id,
                position,
                byte_start,
                context_features,
                epoch,
            )
            if promoted is not None:
                return promoted, promoted, best_score
            return surface_id, None, best_score

        return best_sense, best_sense, best_score

    def _update_weight(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
        target: int,
        *,
        rate_scale: float = 1.0,
    ) -> None:
        row = self.connection.execute(
            "SELECT weight,positive_count,negative_count FROM feature_weights "
            "WHERE domain_id=? AND role=? AND feature_domain_id=?",
            (domain_id, role, feature_id),
        ).fetchone()
        weight = 0.0 if row is None else float(row["weight"])
        probability = self._sigmoid(weight)
        gradient = float(target) - probability - self.l2 * weight
        new_weight = max(-8.0, min(8.0, weight + self.learning_rate * rate_scale * gradient))

        if row is None:
            positive = 1 if target else 0
            negative = 0 if target else 1
            self.connection.execute(
                "INSERT INTO feature_weights(domain_id,role,feature_domain_id,weight,"
                "positive_count,negative_count) VALUES(?,?,?,?,?,?)",
                (domain_id, role, feature_id, new_weight, positive, negative),
            )
        else:
            self.connection.execute(
                "UPDATE feature_weights SET weight=?,"
                "positive_count=positive_count+?,negative_count=negative_count+? "
                "WHERE domain_id=? AND role=? AND feature_domain_id=?",
                (
                    new_weight,
                    1 if target else 0,
                    0 if target else 1,
                    domain_id,
                    role,
                    feature_id,
                ),
            )

    def _train_relations(
        self,
        units: Sequence[Unit],
        selected_domains: Sequence[int],
        *,
        bos_domain_id: int,
        eos_domain_id: int,
        rate_scale: float = 1.0,
    ) -> None:
        if not units:
            return
        ids = [unit.domain_id for unit in units]
        length = len(units)
        for index, current_domain in enumerate(selected_domains):
            features = self._context_features(
                ids, index, bos_domain_id, eos_domain_id
            )
            for role, actual in features:
                self._update_weight(
                    current_domain, role, actual, 1, rate_scale=rate_scale
                )

                if self.negative_samples <= 0 or length < 4:
                    continue
                distance = 1
                if "@" in role:
                    try:
                        distance = int(role.rsplit("@", 1)[1])
                    except ValueError:
                        distance = 1
                offset = distance * 2 if role.startswith("left") else -distance * 2
                candidate_index = (index + offset) % length
                candidate = ids[candidate_index]
                if candidate in {current_domain, actual}:
                    candidate_index = (candidate_index + 1) % length
                    candidate = ids[candidate_index]
                if candidate not in {current_domain, actual}:
                    self._update_weight(
                        current_domain,
                        role,
                        candidate,
                        0,
                        rate_scale=rate_scale,
                    )

    def _add_context_member(
        self,
        context_id: int,
        position: int,
        role: str,
        domain_id: int,
        surface_id: int | None,
        sense_id: int | None,
        byte_start: int,
        byte_end: int,
    ) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO context_members(context_id,position,role,domain_id,"
            "surface_id,sense_id,byte_start,byte_end) VALUES(?,?,?,?,?,?,?,?)",
            (
                context_id,
                position,
                role,
                domain_id,
                surface_id,
                sense_id,
                byte_start,
                byte_end,
            ),
        )

    def ingest_document(
        self,
        *,
        language: str,
        source_id: str,
        source_sha256: str,
        text: str,
        epoch: int,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, int]:
        """Ingest one source document; no fixed sentence or document context length.

        Optional progress callback is observational only: it does not change the
        graph, learning updates, or transaction boundaries.
        """
        counters = {
            "paragraphs": 0,
            "sentences": 0,
            "surface_occurrences": 0,
            "composite_units": 0,
            "new_surfaces": 0,
        }
        total_bytes = len(text.encode("utf-8"))
        if progress_callback is not None:
            progress_callback({
                "event": "document_started",
                "bytes": total_bytes,
            })
        with self.connection:
            document_id = self._create_context(
                "document",
                source_id,
                language,
                None,
                source_id,
                source_sha256,
                0,
                total_bytes,
                None,
                epoch,
            )

            bos_domain_id = self._get_boundary(language, "BOS", epoch)
            eos_domain_id = self._get_boundary(language, "EOS", epoch)
            document_char_cursor = 0
            document_byte_cursor = 0

            for paragraph, paragraph_start, paragraph_end in iter_paragraph_spans(text):
                document_byte_cursor += len(
                    text[document_char_cursor:paragraph_start].encode("utf-8")
                )
                prefix_bytes = document_byte_cursor
                paragraph_bytes = len(paragraph.encode("utf-8"))
                paragraph_id = self._create_context(
                    "paragraph",
                    f"{source_id}:p{counters['paragraphs']}",
                    language,
                    document_id,
                    source_id,
                    source_sha256,
                    prefix_bytes,
                    prefix_bytes + paragraph_bytes,
                    None,
                    epoch,
                )
                counters["paragraphs"] += 1
                if progress_callback is not None:
                    progress_callback({
                        "event": "paragraph_started",
                        "paragraph": counters["paragraphs"],
                        "sentences_completed": counters["sentences"],
                    })

                paragraph_char_cursor = 0
                paragraph_byte_cursor = 0
                for sentence, sentence_start, sentence_end in iter_sentence_spans(paragraph):
                    gap = paragraph[paragraph_char_cursor:sentence_start]
                    paragraph_byte_cursor += len(gap.encode("utf-8"))
                    sentence_start_byte = prefix_bytes + paragraph_byte_cursor
                    sentence_bytes = len(sentence.encode("utf-8"))
                    sentence_end_byte = sentence_start_byte + sentence_bytes

                    sentence_id = self._create_context(
                        "sentence",
                        f"{source_id}:s{counters['sentences']}",
                        language,
                        paragraph_id,
                        source_id,
                        source_sha256,
                        sentence_start_byte,
                        sentence_end_byte,
                        sentence,
                        epoch,
                    )

                    tokens = tokenize_surface(sentence)
                    base_units: list[Unit] = []
                    token_surface_ids: list[int] = []
                    token_spans: list[tuple[int, int]] = []
                    token_byte_offsets: dict[int, int] = {}
                    local_char_cursor = 0
                    local_byte_cursor = 0

                    for token in tokens:
                        surface_id = self._get_surface(language, token.normalized, epoch)
                        self.connection.execute(
                            "UPDATE domains SET support_count=support_count+1 WHERE domain_id=?",
                            (surface_id,),
                        )
                        token_surface_ids.append(surface_id)
                        base_units.append(
                            Unit(surface_id, surface_id, token.char_start, token.char_end, 0)
                        )
                        local_byte_cursor += len(
                            sentence[local_char_cursor:token.char_start].encode("utf-8")
                        )
                        byte_start = sentence_start_byte + local_byte_cursor
                        token_byte_offsets[token.char_start] = local_byte_cursor
                        local_byte_cursor += len(token.form.encode("utf-8"))
                        byte_end = sentence_start_byte + local_byte_cursor
                        token_byte_offsets[token.char_end] = local_byte_cursor
                        token_spans.append((byte_start, byte_end))
                        local_char_cursor = token.char_end

                    counters["surface_occurrences"] += len(tokens)

                    # Preserve every original surface observation independently
                    # from later recursive composition.
                    for position, surface_id in enumerate(token_surface_ids):
                        byte_start, byte_end = token_spans[position]
                        self._add_context_member(
                            sentence_id,
                            position,
                            "surface",
                            surface_id,
                            surface_id,
                            None,
                            byte_start,
                            byte_end,
                        )

                    # Learn context-conditioned surface/sense relations before
                    # merging any recurring sequence into composite domains.
                    base_selected_domains: list[int] = []
                    base_sense_ids: list[int | None] = []
                    for position, surface_id in enumerate(token_surface_ids):
                        left_id = (
                            token_surface_ids[position - 1]
                            if position > 0 else bos_domain_id
                        )
                        right_id = (
                            token_surface_ids[position + 1]
                            if position + 1 < len(token_surface_ids) else eos_domain_id
                        )
                        byte_start, byte_end = token_spans[position]
                        left_id = (
                            token_surface_ids[position - 1]
                            if position > 0 else bos_domain_id
                        )
                        right_id = (
                            token_surface_ids[position + 1]
                            if position + 1 < len(token_surface_ids) else eos_domain_id
                        )
                        context_features = self._context_features(
                            token_surface_ids,
                            position,
                            bos_domain_id,
                            eos_domain_id,
                        )
                        selected_id, sense_id, _ = self._resolve_surface_domain(
                            surface_id,
                            left_id,
                            right_id,
                            context_features,
                            source_id,
                            sentence_id,
                            position,
                            byte_start,
                            epoch,
                        )
                        base_selected_domains.append(selected_id)
                        base_sense_ids.append(sense_id)
                        self._add_context_member(
                            sentence_id,
                            position,
                            "base_unit",
                            selected_id,
                            surface_id,
                            sense_id,
                            byte_start,
                            byte_end,
                        )
                        self._add_edge(sentence_id, selected_id, "OBSERVES", role="surface_unit")

                    if base_units:
                        self._train_relations(
                            base_units,
                            base_selected_domains,
                            bos_domain_id=bos_domain_id,
                            eos_domain_id=eos_domain_id,
                        )

                    # Reuse any previously learned compositions. The same
                    # composition operation is applied recursively; there is
                    # no prescribed depth or global representation width.
                    units = self._compose_units(base_units)
                    counters["composite_units"] += sum(
                        1 for unit in units if unit.surface_id is None
                    )

                    base_position_by_start = {
                        unit.start: index for index, unit in enumerate(base_units)
                    }
                    selected_unit_domains: list[int] = []
                    unit_byte_ranges: list[tuple[int, int]] = []
                    for position, unit in enumerate(units):
                        unit_start_byte = (
                            sentence_start_byte + token_byte_offsets[unit.start]
                        )
                        unit_end_byte = (
                            sentence_start_byte + token_byte_offsets[unit.end]
                        )
                        self.connection.execute(
                            "UPDATE domains SET support_count=support_count+1 WHERE domain_id=?",
                            (unit.domain_id,),
                        )

                        if unit.surface_id is not None:
                            base_position = base_position_by_start[unit.start]
                            selected_id = base_selected_domains[base_position]
                            sense_id = base_sense_ids[base_position]
                        else:
                            selected_id = unit.domain_id
                            sense_id = None

                        selected_unit_domains.append(selected_id)
                        unit_byte_ranges.append((unit_start_byte, unit_end_byte))
                        self._add_context_member(
                            sentence_id,
                            position,
                            "unit",
                            selected_id,
                            unit.surface_id,
                            sense_id,
                            unit_start_byte,
                            unit_end_byte,
                        )
                        self._add_edge(sentence_id, selected_id, "OBSERVES", role="recursive_unit")

                    # Composite-level relations are learned only when a
                    # non-trivial recursive unit exists; surface relations
                    # above remain intact as the primitive semantic layer.
                    if any(unit.surface_id is None for unit in units):
                        self._train_relations(
                            units,
                            selected_unit_domains,
                            bos_domain_id=bos_domain_id,
                            eos_domain_id=eos_domain_id,
                            rate_scale=0.5,
                        )

                    for position in range(len(units) - 1):
                        self._add_edge(
                            selected_unit_domains[position],
                            selected_unit_domains[position + 1],
                            "PRECEDES",
                            role="ordered_context",
                        )
                        left_unit, right_unit = units[position], units[position + 1]
                        self._observe_pair(
                            left_unit.domain_id,
                            right_unit.domain_id,
                            source_id,
                            unit_byte_ranges[position][0],
                            epoch,
                        )

                    counters["sentences"] += 1
                    if (
                        progress_callback is not None
                        and counters["sentences"] % 25 == 0
                    ):
                        progress_callback({
                            "event": "sentence_progress",
                            "paragraph": counters["paragraphs"],
                            "sentences_completed": counters["sentences"],
                            "surface_occurrences": counters["surface_occurrences"],
                            "composite_units": counters["composite_units"],
                        })
                    paragraph_char_cursor = sentence_end
                    paragraph_byte_cursor = (
                        sentence_start_byte - prefix_bytes
                        + sentence_bytes
                    )

                document_byte_cursor += paragraph_bytes
                document_char_cursor = paragraph_end

            self.connection.execute(
                "INSERT INTO training_sources(source_id,source_sha256,language,split,last_epoch,"
                "byte_count) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(source_id) DO UPDATE SET last_epoch=excluded.last_epoch",
                (source_id, source_sha256, language, "train", epoch, total_bytes),
            )
            self.set_meta("active_epoch", epoch)
            self.connection.commit()
        return counters

    def choose_sense(
        self,
        surface_id: int,
        context_features: Sequence[tuple[str, int]],
    ) -> tuple[int, int | None, float]:
        if not context_features:
            return surface_id, None, 0.0
        senses = self.connection.execute(
            "SELECT sense_id FROM senses WHERE surface_domain_id=? AND status='active'",
            (surface_id,),
        ).fetchall()
        if not senses:
            return surface_id, None, 0.0
        scored = [
            (
                self._sense_fit(int(row["sense_id"]), context_features),
                int(row["sense_id"]),
            )
            for row in senses
        ]
        scored.sort(reverse=True)
        score, sense_id = scored[0]
        if score < self.min_sense_fit:
            return surface_id, None, score
        return sense_id, sense_id, score

    def inspect_text(self, text: str, language: str) -> dict[str, Any]:
        sentences_out: list[dict[str, Any]] = []
        all_surface_ids: set[int] = set()
        all_domain_ids: set[int] = set()
        token_total = 0
        known_total = 0

        for sentence, _, _ in iter_sentence_spans(text):
            tokens = tokenize_surface(sentence)
            surface_ids: list[int | None] = []
            bos_id = self._get_boundary(language, "BOS", 0, create=False)
            eos_id = self._get_boundary(language, "EOS", 0, create=False)
            for token in tokens:
                row = self.connection.execute(
                    "SELECT surface_domain_id FROM surface_index "
                    "WHERE language=? AND normalized=?",
                    (language, token.normalized),
                ).fetchone()
                surface_ids.append(
                    None if row is None else int(row["surface_domain_id"])
                )

            interpretations: list[dict[str, Any]] = []
            selected_ids: list[int] = []
            for index, (token, surface_id) in enumerate(zip(tokens, surface_ids)):
                token_total += 1
                if surface_id is None:
                    interpretations.append(
                        {"form": token.form, "status": "unseen", "domain_id": None}
                    )
                    continue

                known_total += 1
                all_surface_ids.add(surface_id)
                context_features = self._context_features(
                    surface_ids,
                    index,
                    bos_id,
                    eos_id,
                )
                selected_id, sense_id, score = self.choose_sense(
                    surface_id, context_features
                )
                selected_ids.append(selected_id)
                all_domain_ids.add(selected_id)
                interpretations.append(
                    {
                        "form": token.form,
                        "status": "known",
                        "surface_domain_id": surface_id,
                        "sense_domain_id": sense_id,
                        "selected_domain_id": selected_id,
                        "context_fit": round(score, 4),
                    }
                )
            sentences_out.append(
                {
                    "text": sentence,
                    "interpretations": interpretations,
                    "selected_domain_ids": selected_ids,
                }
            )

        return {
            "sentences": sentences_out,
            "surface_ids": sorted(all_surface_ids),
            "domain_ids": sorted(all_domain_ids),
            "token_count": token_total,
            "known_surface_count": known_total,
            "known_surface_rate": (
                known_total / token_total if token_total else 0.0
            ),
        }

    def _expand_domains(
        self, seed_ids: set[int], *, depth: int = 1, per_domain: int = 8
    ) -> set[int]:
        expanded = set(seed_ids)
        frontier = set(seed_ids)
        for _ in range(max(0, depth)):
            next_frontier: set[int] = set()
            for domain_id in frontier:
                rows = self.connection.execute(
                    "SELECT feature_domain_id FROM feature_weights "
                    "WHERE domain_id=? AND weight>0.15 "
                    "ORDER BY weight DESC,positive_count DESC LIMIT ?",
                    (domain_id, per_domain),
                ).fetchall()
                next_frontier.update(int(row["feature_domain_id"]) for row in rows)
                edge_rows = self.connection.execute(
                    "SELECT target_domain_id FROM domain_edges "
                    "WHERE source_domain_id=? AND edge_type IN ('PRECEDES','HAS_SENSE') "
                    "ORDER BY count DESC LIMIT ?",
                    (domain_id, per_domain),
                ).fetchall()
                next_frontier.update(int(row["target_domain_id"]) for row in edge_rows)
            next_frontier -= expanded
            expanded.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return expanded

    def retrieve_evidence(
        self,
        inspected: dict[str, Any],
        *,
        limit: int = 12,
        expansion_depth: int = 1,
    ) -> list[dict[str, Any]]:
        seed_ids = set(inspected["surface_ids"]) | set(inspected["domain_ids"])
        if not seed_ids:
            return []
        expanded = self._expand_domains(seed_ids, depth=expansion_depth)
        self.connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS active_query_domains ("
            "domain_id INTEGER PRIMARY KEY)"
        )
        self.connection.execute("DELETE FROM active_query_domains")
        self.connection.executemany(
            "INSERT OR IGNORE INTO active_query_domains(domain_id) VALUES(?)",
            ((domain_id,) for domain_id in expanded),
        )
        rows = self.connection.execute(
            """
            SELECT cr.context_domain_id,cr.parent_context_id,cr.source_id,
                   cr.byte_start,cr.byte_end,cr.content,cr.epoch,
                   COUNT(DISTINCT cm.domain_id) AS matched_domains,
                   COUNT(DISTINCT cm.surface_id) AS matched_surfaces
            FROM context_records cr
            JOIN context_members cm ON cm.context_id=cr.context_domain_id
            WHERE cr.kind='sentence'
              AND EXISTS (
                  SELECT 1 FROM active_query_domains q
                  WHERE q.domain_id=cm.domain_id OR q.domain_id=cm.surface_id
              )
            GROUP BY cr.context_domain_id
            ORDER BY matched_surfaces DESC,matched_domains DESC,cr.source_id
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        self.connection.execute("DELETE FROM active_query_domains")

        evidence: list[dict[str, Any]] = []
        for row in rows:
            paragraph_id = row["parent_context_id"]
            sibling_rows = self.connection.execute(
                "SELECT content,source_id,byte_start,byte_end FROM context_records "
                "WHERE parent_context_id=? AND kind='sentence' "
                "AND context_domain_id<>? ORDER BY byte_start",
                (paragraph_id, int(row["context_domain_id"])),
            ).fetchall()
            current_offset = int(row["byte_start"])
            previous_rows = [item for item in sibling_rows if int(item["byte_end"]) <= current_offset]
            next_rows = [item for item in sibling_rows if int(item["byte_start"]) >= int(row["byte_end"])]
            neighbors = []
            if previous_rows:
                neighbors.append(str(previous_rows[-1]["content"] or ""))
            if next_rows:
                neighbors.append(str(next_rows[0]["content"] or ""))
            evidence.append(
                {
                    "source_id": str(row["source_id"]),
                    "byte_start": int(row["byte_start"]),
                    "byte_end": int(row["byte_end"]),
                    "matched_domains": int(row["matched_domains"]),
                    "matched_surfaces": int(row["matched_surfaces"]),
                    "sentence": row["content"] or "",
                    "neighboring_sentences": neighbors,
                }
            )
        return evidence

    def query(
        self,
        text: str,
        language: str,
        *,
        evidence_limit: int = 12,
        expansion_depth: int = 1,
    ) -> dict[str, Any]:
        inspected = self.inspect_text(text, language)
        evidence = self.retrieve_evidence(
            inspected,
            limit=evidence_limit,
            expansion_depth=expansion_depth,
        )
        return {"interpretation": inspected, "evidence": evidence}

    def evaluate_coverage(self, text: str, language: str) -> dict[str, float]:
        inspected = self.inspect_text(text, language)
        return {
            "known_surface_rate": float(inspected["known_surface_rate"]),
            "known_surfaces": float(inspected["known_surface_count"]),
            "total_surfaces": float(inspected["token_count"]),
        }

    def promote_safe_dormancy(self, *, minimum_support: int = 1) -> int:
        """Mark never-used provisional entries as dormant; never delete payloads."""
        cursor = self.connection.execute(
            "UPDATE domains SET status='dormant' "
            "WHERE kind='surface' AND status='provisional' AND support_count<?",
            (minimum_support,),
        )
        self.connection.commit()
        return int(cursor.rowcount)

    def statistics(self) -> dict[str, int]:
        def count(sql: str) -> int:
            row = self.connection.execute(sql).fetchone()
            return int(row[0])

        return {
            "domains": count("SELECT COUNT(*) FROM domains"),
            "surface_domains": count("SELECT COUNT(*) FROM domains WHERE kind='surface'"),
            "sense_domains": count("SELECT COUNT(*) FROM domains WHERE kind='sense'"),
            "composite_domains": count("SELECT COUNT(*) FROM domains WHERE kind='composite'"),
            "context_domains": count("SELECT COUNT(*) FROM domains WHERE kind LIKE 'context.%'"),
            "relation_parameters": count("SELECT COUNT(*) FROM feature_weights"),
            "semantic_edges": count("SELECT COUNT(*) FROM domain_edges"),
            "provisional_sense_candidates": count(
                "SELECT COUNT(*) FROM sense_candidates WHERE status='provisional'"
            ),
        }

    def _snapshot_database(self, destination: Path) -> None:
        target = sqlite3.connect(str(destination))
        try:
            self.connection.commit()
            self.connection.backup(target)
            target.commit()
        finally:
            target.close()

    def save_rfs2_checkpoint(
        self,
        checkpoint_path: str | os.PathLike[str],
        *,
        epoch: int,
        dataset_manifest_sha256: str,
        config: dict[str, Any],
    ) -> Path:
        destination = Path(checkpoint_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot = destination.with_suffix(destination.suffix + ".snapshot.sqlite3")
        try:
            self._snapshot_database(snapshot)
            snapshot_size = snapshot.stat().st_size
            graph_payload_sha256 = sha256_file(snapshot)
            stats = self.statistics()
            metadata = {
                "model_format": CHECKPOINT_FORMAT,
                "model_schema_version": CHECKPOINT_VERSION,
                "executor": str(config.get("checkpoint_executor", "HELDynamicGraph")),
                "training_executor_id": str(config.get("rfs2_executor_id", "hel.dynamic_growth.cpu_graph.v1")),
                "training_executor_version": str(config.get("rfs2_executor_version", "0.1")),
                "training_execution_mode": str(config.get("training_execution_mode", "single_process_online_sgd")),
                "relation_weight_policy": str(config.get("relation_weight_policy", "online_per_observation")),
                "in_epoch_weight_policy": str(config.get("in_epoch_weight_policy", "updated_after_each_observation")),
                "growth_commit_policy": str(config.get("growth_commit_policy", "per_epoch")),
                "training_workers": int(config.get("workers", 1)),
                "training_workers_requested": int(config.get("workers_requested", config.get("workers", 1))),
                "graph_format": GRAPH_FORMAT,
                "graph_schema_version": GRAPH_SCHEMA_VERSION,
                "graph_tensor": GRAPH_TENSOR_NAME,
                "graph_storage": (
                    "HEL-level SQLite domain graph embedded as a U8 tensor; "
                    "not a generic RFS2 Family Compute Graph interpreter"
                ),
                "architecture": "recursive_variable_domain_semantic_context_graph",
                "fixed_global_width": False,
                "fixed_layer_count": False,
                "fixed_vocabulary": False,
                "fixed_context_window": False,
                "growth_policy": "evidence_gated_recursive_domain_birth",
                "context_representation": (
                    "persistent document/paragraph/sentence graph plus dynamic dyadic "
                    "surface relations at sequence distances 1,2,4,8,..."
                ),
                "parameter_definition": (
                    "one trainable scalar per sparse typed domain-role-feature relation"
                ),
                "epoch": int(epoch),
                "checkpoint_revision": str(
                    config.get("checkpoint_revision", f"epoch-{epoch:08d}")
                ),
                "training_progress": dict(config.get("training_progress", {})),
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "parameter_count": stats["relation_parameters"],
                "domain_count": stats["domains"],
                "statistics": stats,
                "config": config,
                "sqlite_snapshot_bytes": snapshot_size,
                "graph_payload_sha256": graph_payload_sha256,
            }
            with RFS2Writer(
                destination,
                model_metadata=metadata,
                max_chunk_bytes=4 * 1024 * 1024,
                deflate_level=6,
            ) as writer:
                writer.add_tensor_stream(
                    GRAPH_TENSOR_NAME,
                    _read_file_chunks(snapshot),
                    dtype="U8",
                    shape=[snapshot_size],
                    codec="deflate",
                    metadata={
                        "payload_kind": "HEL_DYNAMIC_DOMAIN_GRAPH",
                        "schema_version": GRAPH_SCHEMA_VERSION,
                    },
                )
                writer.finalize()

            archive_sha256 = sha256_file(destination)
            family_revision = str(
                config.get("family_revision", f"epoch-{epoch:08d}")
            )
            family_parent_revision = config.get(
                "family_parent_revision",
                f"epoch-{epoch - 1:08d}" if epoch > 1 else None,
            )
            family_archive_name = str(
                config.get("family_archive_name", destination.name)
            )
            family = FamilyGraph(
                family_id="hel.dynamic-growth",
                revision=family_revision,
                parent_revision=family_parent_revision,
                metadata={
                    "model": "HEL Fractal Dynamic Growth",
                    "model_schema_version": CHECKPOINT_VERSION,
                    "archive_path": family_archive_name,
                    "archive_sha256": archive_sha256,
                    "graph_tensor": GRAPH_TENSOR_NAME,
                    "graph_payload_sha256": graph_payload_sha256,
                    "executor_status": "declared_not_yet_registered_in_runtime",
                },
            )
            version = family_revision
            family.add_data_ref(
                "hel_dynamic_graph_payload",
                provider="rfs2.archive",
                uri=family_archive_name,
                key=GRAPH_TENSOR_NAME,
                version=version,
                data_kind="tensor",
                dtype="U8",
                shape=[snapshot_size],
                sha256=graph_payload_sha256,
                metadata={
                    "graph_format": GRAPH_FORMAT,
                    "graph_schema_version": GRAPH_SCHEMA_VERSION,
                    "payload_kind": "HEL_DYNAMIC_DOMAIN_GRAPH",
                },
                provenance={"archive_sha256": archive_sha256},
            )
            family.add_data_ref(
                "hel_rfs2_archive",
                provider="local.artifact",
                uri=str(config.get("family_archive_uri", destination.as_posix())),
                key="archive",
                version=version,
                data_kind="artifact",
                sha256=archive_sha256,
                metadata={"container_format": "RFS2", "format_version": "2.0"},
            )
            family.add_compute_node(
                "hel_dynamic_growth_executor",
                node_type="model_executor",
                executor_id=str(config.get("rfs2_executor_id", "hel.dynamic_growth.cpu_graph.v1")),
                version=str(config.get("rfs2_executor_version", "0.1")),
                capabilities=list(config.get("rfs2_executor_capabilities", [
                    "recursive_domain_lookup",
                    "context_resolution",
                    "evidence_retrieval",
                    "online_sparse_relation_learning",
                ])),
                config={
                    "graph_format": GRAPH_FORMAT,
                    "graph_schema_version": GRAPH_SCHEMA_VERSION,
                    "fixed_global_width": False,
                    "fixed_context_window": False,
                    "training_execution_mode": str(config.get("training_execution_mode", "single_process_online_sgd")),
                    "relation_weight_policy": str(config.get("relation_weight_policy", "online_per_observation")),
                    "in_epoch_weight_policy": str(config.get("in_epoch_weight_policy", "updated_after_each_observation")),
                    "growth_commit_policy": str(config.get("growth_commit_policy", "per_epoch")),
                    "worker_count": int(config.get("workers", 1)),
                },
                resources={
                    "preferred_backend": "cpu_with_optional_cuda_sparse_gradient",
                    "gpu_required": False,
                    "memory_policy": "bounded_active_subgraph_and_adaptive_75_percent_budget",
                    "resource_policy": dict(config.get("resource_policy", {})),
                    "gpu_scope": (
                        "optional sparse relation-gradient chunks only; "
                        "SQLite graph mutation and provenance remain CPU"
                    ),
                },
                provenance={"archive_sha256": archive_sha256},
            )
            family.add_edge(
                "READS",
                "hel_dynamic_growth_executor",
                "hel_dynamic_graph_payload",
                spec={"purpose": "load variable recursive domain graph"},
            )
            family.add_edge(
                "READS",
                "hel_dynamic_growth_executor",
                "hel_rfs2_archive",
                spec={"purpose": "verify source RFS2 archive and provenance"},
            )
            family.save(destination.with_suffix(".family.json"))
            return destination
        finally:
            snapshot.unlink(missing_ok=True)

    @staticmethod
    def restore_rfs2_checkpoint(
        checkpoint_path: str | os.PathLike[str],
        database_path: str | os.PathLike[str],
    ) -> dict[str, Any]:
        destination = Path(database_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with RFS2Reader(checkpoint_path) as reader:
            reader.verify_integrity()
            metadata = reader.manifest.get("model", {})
            if (
                not isinstance(metadata, dict)
                or metadata.get("model_format") != CHECKPOINT_FORMAT
                or metadata.get("model_schema_version") != CHECKPOINT_VERSION
            ):
                raise ValueError("Unsupported HEL Dynamic Growth checkpoint")
            tensor_name = metadata.get("graph_tensor")
            if tensor_name != GRAPH_TENSOR_NAME:
                raise ValueError("Checkpoint graph tensor name is invalid")
            tensor_info = reader.tensors.get(GRAPH_TENSOR_NAME)
            if tensor_info is None or tensor_info.get("dtype") != "U8":
                raise ValueError("Checkpoint graph payload is missing or not U8")

            temporary = destination.with_suffix(destination.suffix + ".restore.tmp")
            try:
                with temporary.open("wb") as output:
                    for block in reader.iter_tensor_chunks(GRAPH_TENSOR_NAME):
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
                expected_size = int(metadata.get("sqlite_snapshot_bytes", -1))
                if temporary.stat().st_size != expected_size:
                    raise ValueError("Embedded HEL graph payload size differs from checkpoint metadata")
                expected_sha = metadata.get("graph_payload_sha256")
                if not isinstance(expected_sha, str) or sha256_file(temporary) != expected_sha:
                    raise ValueError("Embedded HEL graph payload SHA-256 differs from checkpoint metadata")
                check = sqlite3.connect(str(temporary))
                try:
                    result = check.execute("PRAGMA quick_check").fetchone()
                    if result is None or result[0] != "ok":
                        raise ValueError("Embedded HEL graph database failed integrity check")
                    graph_format = check.execute(
                        "SELECT value FROM meta WHERE key='graph_format'"
                    ).fetchone()
                    schema_version = check.execute(
                        "SELECT value FROM meta WHERE key='schema_version'"
                    ).fetchone()
                    if graph_format is None or graph_format[0] != GRAPH_FORMAT:
                        raise ValueError("Embedded HEL graph format marker is invalid")
                    if schema_version is None or schema_version[0] != str(GRAPH_SCHEMA_VERSION):
                        raise ValueError("Embedded HEL graph schema version is unsupported")
                finally:
                    check.close()
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            return metadata

    def close(self) -> None:
        if getattr(self, "connection", None) is not None:
            self.connection.commit()
            self.connection.close()
            self.connection = None  # type: ignore[assignment]

    def __enter__(self) -> "HELDynamicGraph":
        return self

    def __exit__(self, exc_type: Any, exc, tb) -> None:
        self.close()


def _read_file_chunks(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> Iterator[bytes]:
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk_bytes)
            if not block:
                break
            yield block


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
