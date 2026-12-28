"""HEL Dynamic Growth reducer over typed immutable RFS2 graph segments.

The semantic graph is a HEL-level structure. RFS2 stores its variable-sized
columns, tensor payloads and revision lineage; the RFS2 Family Compute Graph
only identifies trusted executor/data dependencies. Worker processes emit
observation shards and never receive a copy of the active semantic graph.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hel.observation_worker import (
    read_observation_shard,
    tokenize_surface,
)
from hel.rfs2_graph import (
    HEL_GRAPH_FORMAT,
    HEL_GRAPH_SCHEMA_VERSION,
    RFS2GraphRepository,
    SNAPSHOT_TABLES,
    TABLE_SCHEMAS,
)


_PENDING_ADDITIVE_KEYS = {
    "domain_support_deltas": ("domain_id",),
    "edge_deltas": (
        "source_domain_id", "target_domain_id", "edge_type", "role", "ordinal"
    ),
}
def _unique_pair_index_rows(
    rows: Iterable[Mapping[str, Any]],
    first_field: str,
    second_field: str,
) -> list[dict[str, int]]:
    pairs = sorted(
        (int(row[first_field]), int(row[second_field]))
        for row in rows
    )
    result: list[dict[str, int]] = []
    previous: tuple[int, int] | None = None
    for first_value, second_value in pairs:
        pair = (first_value, second_value)
        if pair == previous:
            continue
        result.append({
            first_field: first_value,
            second_field: second_value,
        })
        previous = pair
    return result


_PENDING_ENTITY_KEYS = {
    "domains": ("domain_id",),
    "surface_index": ("language", "normalized"),
    "contexts": ("context_domain_id",),
    "members": ("context_id", "position", "role"),
    "composites": ("left_domain_id", "right_domain_id"),
    "pair_observations": (
        "left_domain_id", "right_domain_id", "source_id", "byte_start"
    ),
    "senses": ("sense_id",),
    "sense_candidates": ("candidate_id",),
    "sense_occurrences": ("candidate_id", "source_id", "byte_start"),
    "feature_weights": ("domain_id", "role", "feature_domain_id"),
    "training_sources": ("source_id",),
    "graph_meta": ("key",),
}


@dataclass(frozen=True)
class Unit:
    domain_id: int
    surface_id: int | None
    start: int
    end: int
    depth: int = 0


class HELDynamicGraphState:
    """Variable-size semantic/context graph with sparse relation learning.

    The active batch is materialized in one coordinator process only. Its
    durable representation is a sequence of typed immutable RFS2 delta
    segments. Lazy lineages are never compacted by loading the whole graph
    into coordinator RAM; compaction requires a separate streaming RFS2
    snapshot writer. No fixed graph width, layer count, vocabulary or global
    context window is introduced.
    """

    def __init__(
        self,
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
        self.config = {
            "learning_rate": float(learning_rate),
            "l2": float(l2),
            "min_sense_fit": float(min_sense_fit),
            "sense_min_occurrences": int(sense_min_occurrences),
            "sense_min_documents": int(sense_min_documents),
            "pair_min_occurrences": int(pair_min_occurrences),
            "pair_min_documents": int(pair_min_documents),
            "negative_samples": int(negative_samples),
        }
        if not math.isfinite(self.config["learning_rate"]) or self.config["learning_rate"] <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.config["l2"]) or self.config["l2"] < 0:
            raise ValueError("l2 must be finite and non-negative")
        if not math.isfinite(self.config["min_sense_fit"]):
            raise ValueError("min_sense_fit must be finite")
        for key in (
            "sense_min_occurrences", "sense_min_documents",
            "pair_min_occurrences", "pair_min_documents",
        ):
            if self.config[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if self.config["negative_samples"] < 0:
            raise ValueError("negative_samples must be non-negative")

        self.revision: str | None = None
        self.progress: dict[str, Any] = {}
        self._reset_state()

    def _reset_state(self) -> None:
        self.domains: dict[int, dict[str, Any]] = {}
        self.domain_lookup: dict[tuple[str, str, str], int] = {}
        self.surface_index: dict[tuple[str, str], int] = {}
        self._surface_lookup_cache: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._surface_lookup_cache_limit = 32768
        self.contexts: dict[int, dict[str, Any]] = {}
        self.context_lookup: dict[tuple[str, str, str, int, int], int] = {}
        self.members: dict[tuple[int, int, str], dict[str, Any]] = {}
        self.edges: dict[tuple[int, int, str, str, int], dict[str, Any]] = {}
        self.composites: dict[tuple[int, int], dict[str, Any]] = {}
        self.pair_observations: dict[tuple[int, int, str, int], int] = {}
        self.pair_sources: dict[tuple[int, int], set[str]] = {}
        self.pair_support: dict[tuple[int, int], int] = {}
        self.pair_base_source_counts: dict[tuple[int, int], int] = {}
        self.senses: dict[int, dict[str, Any]] = {}
        self.senses_by_surface: dict[int, list[int]] = {}
        self.sense_candidates: dict[int, dict[str, Any]] = {}
        self.sense_candidate_index: dict[tuple[int, int, int, str], int] = {}
        self.sense_candidate_sources: dict[int, set[str]] = {}
        self.sense_occurrences: dict[tuple[int, str, int], dict[str, Any]] = {}
        self.feature_weights: dict[tuple[int, str, int], dict[str, Any]] = {}
        self.features_by_domain: dict[int, set[tuple[int, str, int]]] = {}
        self.edges_by_source: dict[int, set[tuple[int, int, str, str, int]]] = {}
        self.composite_depth: dict[int, int] = {}
        self.unpromoted_pairs: set[tuple[int, int]] = set()
        self.training_sources: dict[str, dict[str, Any]] = {}
        self.next_domain_id = 1
        self.next_candidate_id = 1
        self.active_epoch = 0
        self.pending: dict[str, list[dict[str, Any]]] = {}
        self._pending_index: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
        self.legacy_view: Any | None = None

    def attach_legacy_view(self, view: Any) -> None:
        """Attach an immutable RFS2 legacy base without materializing its rows."""
        if self.legacy_view is not None:
            self.legacy_view.close()
        self.legacy_view = view
        self.next_domain_id = max(self.next_domain_id, int(view.max_domain_id) + 1)
        self.next_candidate_id = max(
            self.next_candidate_id, int(view.max_candidate_id) + 1
        )
        self.active_epoch = max(
            self.active_epoch, int(view.progress.get("epoch", 0) or 0)
        )

    def close(self) -> None:
        if self.legacy_view is not None:
            self.legacy_view.close()
            self.legacy_view = None

    def refresh_after_commit(
        self,
        repository: RFS2GraphRepository,
        revision: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        """Release batch dictionaries and continue from committed RFS2 columns."""
        from hel.legacy_view import RFS2GraphView

        previous_next_domain = self.next_domain_id
        previous_next_candidate = self.next_candidate_id
        view = self.legacy_view
        if isinstance(view, RFS2GraphView):
            view.advance_to_revision(
                revision,
                delta_rows=self.pending,
            )
        else:
            if view is not None:
                view.close()
            view = RFS2GraphView(
                repository,
                revision,
                cache_bytes=cache_bytes,
            )

        # _reset_state releases every per-batch Python graph dictionary and
        # pending write buffer. The immutable RFS2 view becomes the read base.
        self._reset_state()
        self.legacy_view = view
        self.next_domain_id = max(
            previous_next_domain, int(view.max_domain_id) + 1
        )
        self.next_candidate_id = max(
            previous_next_candidate, int(view.max_candidate_id) + 1
        )
        self.active_epoch = int(view.active_epoch)
        self.progress = dict(view.progress)
        self.config.update(view.config)
        self.revision = str(revision)

    def _domain_row(self, domain_id: int) -> dict[str, Any] | None:
        row = self.domains.get(int(domain_id))
        if row is not None:
            return row
        if self.legacy_view is not None:
            return self.legacy_view.domain(int(domain_id))
        return None

    def _surface_domain(self, language: str, normalized: str) -> int | None:
        key = (str(language), str(normalized))
        domain_id = self.surface_index.get(key)
        if domain_id is not None:
            return int(domain_id)
        cached = self._surface_lookup_cache.pop(key, None)
        if cached is not None:
            self._surface_lookup_cache[key] = cached
            return int(cached)
        if self.legacy_view is None:
            return None
        domain_id = self.legacy_view.surface_domain(*key)
        if domain_id is None:
            return None
        self._surface_lookup_cache[key] = int(domain_id)
        if len(self._surface_lookup_cache) > self._surface_lookup_cache_limit:
            self._surface_lookup_cache.popitem(last=False)
        return int(domain_id)

    def _senses_for_surface(self, surface_id: int) -> list[dict[str, Any]]:
        senses: dict[int, dict[str, Any]] = {}
        if self.legacy_view is not None:
            for row in self.legacy_view.senses_for_surface(surface_id):
                senses[int(row["sense_id"])] = dict(row)
        for sense_id in self.senses_by_surface.get(int(surface_id), []):
            row = self.senses.get(sense_id)
            if row is not None:
                senses[int(sense_id)] = row
        return sorted(
            senses.values(),
            key=lambda row: (int(row["ordinal"]), int(row["sense_id"])),
        )

    def _emit(self, table: str, row: Mapping[str, Any]) -> None:
        """Coalesce same-key writes inside the current reducer batch.

        Additive observations are summed. Entity/index rows are last-write
        wins. This prevents repeated token/context updates from bloating a
        delta segment with redundant copies of the same logical row.
        """
        value = dict(row)
        key_fields = _PENDING_ADDITIVE_KEYS.get(table)
        if key_fields is not None:
            key = tuple(value[field] for field in key_fields)
            index = self._pending_index.setdefault(table, {})
            existing = index.get(key)
            if existing is None:
                index[key] = value
                self.pending.setdefault(table, []).append(value)
            elif table == "domain_support_deltas":
                existing["increment"] = int(existing["increment"]) + int(value["increment"])
            else:
                existing["count_delta"] = (
                    float(existing["count_delta"]) + float(value["count_delta"])
                )
                existing["weight_delta"] = (
                    float(existing["weight_delta"]) + float(value["weight_delta"])
                )
            return

        key_fields = _PENDING_ENTITY_KEYS.get(table)
        if key_fields is None:
            self.pending.setdefault(table, []).append(value)
            return
        key = tuple(value[field] for field in key_fields)
        index = self._pending_index.setdefault(table, {})
        existing = index.get(key)
        if existing is None:
            index[key] = value
            self.pending.setdefault(table, []).append(value)
        else:
            existing.clear()
            existing.update(value)

    @staticmethod
    def _domain_key(kind: str, label: str, language: str | None) -> tuple[str, str, str]:
        return kind, label, "" if language is None else language

    def _new_domain(
        self,
        kind: str,
        label: str,
        language: str | None,
        *,
        status: str = "active",
        epoch: int,
    ) -> int:
        domain_id = self.next_domain_id
        self.next_domain_id += 1
        row = {
            "domain_id": domain_id,
            "kind": str(kind),
            "label": str(label),
            "language": "" if language is None else str(language),
            "status": str(status),
            "support_count": 0,
            "created_epoch": int(epoch),
            "created_at": time.time(),
        }
        self.domains[domain_id] = row
        key = self._domain_key(kind, label, language)
        self.domain_lookup.setdefault(key, domain_id)
        self._emit("domains", row)
        return domain_id

    def _update_support(self, domain_id: int, amount: int = 1) -> None:
        if amount <= 0:
            return
        domain = self.domains.get(domain_id)
        if domain is None:
            if self.legacy_view is None:
                raise KeyError(f"Unknown HEL domain {domain_id}")
            domain = self.legacy_view.domain(domain_id)
            if domain is None:
                raise KeyError(f"Unknown HEL domain {domain_id}")
            domain = dict(domain)
            self.domains[domain_id] = domain
            domain["support_count"] = int(domain["support_count"]) + amount
            self._emit("domain_support_deltas", {
                "domain_id": domain_id,
                "increment": amount,
            })
            return
        domain["support_count"] = int(domain["support_count"]) + amount
        self._emit("domain_support_deltas", {
            "domain_id": domain_id,
            "increment": amount,
        })

    def _get_surface(self, language: str, normalized: str, epoch: int) -> int:
        key = (language, normalized)
        existing = self._surface_domain(language, normalized)
        if existing is not None:
            return existing
        domain_id = self._new_domain(
            "surface",
            normalized,
            language,
            status="provisional",
            epoch=epoch,
        )
        self.surface_index[key] = domain_id
        self._surface_lookup_cache[key] = domain_id
        if len(self._surface_lookup_cache) > self._surface_lookup_cache_limit:
            self._surface_lookup_cache.popitem(last=False)
        self._emit("surface_index", {
            "language": language,
            "normalized": normalized,
            "surface_domain_id": domain_id,
        })
        return domain_id

    def _get_boundary(self, language: str, role: str, epoch: int) -> int:
        key = self._domain_key("boundary", role, language)
        existing = self.domain_lookup.get(key)
        if existing is not None:
            return existing
        if self.legacy_view is not None:
            existing = self.legacy_view.boundary_domain(language, role)
            if existing is not None:
                return int(existing)
        return self._new_domain("boundary", role, language, epoch=epoch)

    def _create_context(
        self,
        kind: str,
        label: str,
        language: str,
        parent_id: int,
        source_id: str,
        source_sha256: str,
        byte_start: int,
        byte_end: int,
        content: str | None,
        epoch: int,
    ) -> int:
        key = (
            source_id, source_sha256, kind,
            int(byte_start), int(byte_end),
        )
        existing = self.context_lookup.get(key)
        if existing is None and self.legacy_view is not None:
            existing = self.legacy_view.context_by_region(*key)
        if existing is not None:
            return int(existing)
        domain_id = self._new_domain(
            f"context.{kind}",
            label,
            language,
            epoch=epoch,
        )
        row = {
            "context_domain_id": domain_id,
            "kind": kind,
            "parent_context_id": parent_id,
            "source_id": source_id,
            "source_sha256": source_sha256,
            "language": language,
            "byte_start": int(byte_start),
            "byte_end": int(byte_end),
            "content": content,
            "epoch": int(epoch),
        }
        self.contexts[domain_id] = row
        self.context_lookup[key] = domain_id
        self._emit("contexts", row)
        if parent_id >= 0:
            self._add_edge(parent_id, domain_id, "CONTAINS", role=kind)
        return domain_id

    def _add_member(
        self,
        context_id: int,
        position: int,
        role: str,
        domain_id: int,
        surface_id: int,
        sense_id: int,
        byte_start: int,
        byte_end: int,
    ) -> None:
        key = (int(context_id), int(position), str(role))
        row = {
            "context_id": int(context_id),
            "position": int(position),
            "role": str(role),
            "domain_id": int(domain_id),
            "surface_id": int(surface_id),
            "sense_id": int(sense_id),
            "byte_start": int(byte_start),
            "byte_end": int(byte_end),
        }
        existing = self.members.get(key)
        if existing is None and self.legacy_view is not None:
            existing = self.legacy_view.member(*key)
        if existing is not None:
            comparable = dict(existing)
            comparable["surface_id"] = (
                -1 if comparable.get("surface_id") is None
                else int(comparable["surface_id"])
            )
            comparable["sense_id"] = (
                -1 if comparable.get("sense_id") is None
                else int(comparable["sense_id"])
            )
            for field in (
                "context_id", "position", "domain_id",
                "byte_start", "byte_end",
            ):
                if comparable.get(field) is not None:
                    comparable[field] = int(comparable[field])
            if all(comparable.get(field) == value for field, value in row.items()):
                return
        self.members[key] = row
        self._emit("members", row)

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
        count_new_evidence: bool = True,
    ) -> None:
        key = (
            int(source_id), int(target_id), str(edge_type),
            str(role), int(ordinal),
        )
        row = self.edges.get(key)
        if row is None and self.legacy_view is not None:
            base_edge = self.legacy_view.edge(*key)
            if base_edge is not None:
                if not count_new_evidence:
                    return
                row = dict(base_edge)
                self.edges[key] = row
                self.edges_by_source.setdefault(key[0], set()).add(key)
        elif row is not None and not count_new_evidence:
            return
        if row is None:
            row = {
                "source_domain_id": key[0],
                "target_domain_id": key[1],
                "edge_type": key[2],
                "role": key[3],
                "ordinal": key[4],
                "count": 0.0,
                "weight": 0.0,
            }
            self.edges[key] = row
            self.edges_by_source.setdefault(key[0], set()).add(key)
        row["count"] = float(row["count"]) + float(amount)
        row["weight"] = float(row["weight"]) + float(weight_delta)
        self._emit("edge_deltas", {
            "source_domain_id": key[0],
            "target_domain_id": key[1],
            "edge_type": key[2],
            "role": key[3],
            "ordinal": key[4],
            "count_delta": float(amount),
            "weight_delta": float(weight_delta),
        })

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            exp_value = math.exp(-min(value, 40.0))
            return 1.0 / (1.0 + exp_value)
        exp_value = math.exp(max(value, -40.0))
        return exp_value / (1.0 + exp_value)

    def _feature_weight_row(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
    ) -> dict[str, Any] | None:
        key = (int(domain_id), str(role), int(feature_id))
        row = self.feature_weights.get(key)
        if row is not None:
            return row
        if self.legacy_view is not None:
            return self.legacy_view.feature_weight(*key)
        return None

    def _feature_weight(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
    ) -> float | None:
        row = self._feature_weight_row(domain_id, role, feature_id)
        return None if row is None else float(row["weight"])

    def _sense_fit(
        self,
        sense_id: int,
        context_features: Sequence[tuple[str, int]],
    ) -> float:
        values = []
        for role, feature_id in context_features:
            weight = self._feature_weight(sense_id, role, feature_id)
            values.append(-0.25 if weight is None else weight)
        return 0.0 if not values else sum(values) / len(values)

    @staticmethod
    def _context_features(
        ids: Sequence[int | None],
        index: int,
        bos_domain_id: int,
        eos_domain_id: int,
    ) -> list[tuple[str, int]]:
        features: list[tuple[str, int]] = []
        distance = 1
        length = len(ids)
        while distance < length:
            left_index = index - distance
            if left_index >= 0 and ids[left_index] is not None:
                role = "left" if distance == 1 else f"left@{distance}"
                features.append((role, int(ids[left_index])))
            elif left_index < 0 and distance == 1:
                features.append(("left", int(bos_domain_id)))

            right_index = index + distance
            if right_index < length and ids[right_index] is not None:
                role = "right" if distance == 1 else f"right@{distance}"
                features.append((role, int(ids[right_index])))
            elif right_index >= length and distance == 1:
                features.append(("right", int(eos_domain_id)))
            distance *= 2

        if length == 1:
            features.extend((
                ("left", int(bos_domain_id)),
                ("right", int(eos_domain_id)),
            ))
        return features

    def _put_feature(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
        weight: float,
        positive_count: int,
        negative_count: int,
    ) -> None:
        key = (int(domain_id), str(role), int(feature_id))
        row = {
            "domain_id": key[0],
            "role": key[1],
            "feature_domain_id": key[2],
            "weight": float(weight),
            "positive_count": int(positive_count),
            "negative_count": int(negative_count),
        }
        self.feature_weights[key] = row
        self.features_by_domain.setdefault(key[0], set()).add(key)
        self._emit("feature_weights", row)

    def _update_weight(
        self,
        domain_id: int,
        role: str,
        feature_id: int,
        target: int,
        *,
        rate_scale: float = 1.0,
    ) -> None:
        key = (domain_id, role, feature_id)
        old = self._feature_weight_row(domain_id, role, feature_id)
        weight = 0.0 if old is None else float(old["weight"])
        positive = 0 if old is None else int(old["positive_count"])
        negative = 0 if old is None else int(old["negative_count"])
        probability = self._sigmoid(weight)
        gradient = float(target) - probability - self.config["l2"] * weight
        new_weight = max(
            -8.0,
            min(
                8.0,
                weight + self.config["learning_rate"] * rate_scale * gradient,
            ),
        )
        self._put_feature(
            domain_id,
            role,
            feature_id,
            new_weight,
            positive + (1 if target else 0),
            negative + (0 if target else 1),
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
                if self.config["negative_samples"] <= 0 or length < 4:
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

    def _promote_sense_candidate(self, candidate_id: int, epoch: int) -> int:
        candidate = self.sense_candidates.get(candidate_id)
        if candidate is None:
            raise KeyError(f"Unknown sense candidate {candidate_id}")
        surface_id = int(candidate["surface_domain_id"])
        surface = self._domain_row(surface_id)
        if surface is None:
            raise KeyError(f"Missing surface domain {surface_id}")
        existing = self._senses_for_surface(surface_id)
        ordinal = 1 + max(
            (int(row["ordinal"]) for row in existing),
            default=0,
        )
        sense_id = self._new_domain(
            "sense",
            f"{surface['label']}#sense{ordinal}",
            str(surface["language"]),
            epoch=epoch,
        )
        sense_row = {
            "sense_id": sense_id,
            "surface_domain_id": surface_id,
            "ordinal": ordinal,
            "support_count": int(candidate["support_count"]),
            "status": "active",
        }
        self.senses[sense_id] = sense_row
        self.senses_by_surface.setdefault(surface_id, []).append(sense_id)
        self._emit("senses", sense_row)
        if int(candidate["support_count"]) > 0:
            self._update_support(sense_id, int(candidate["support_count"]))
        self._add_edge(surface_id, sense_id, "HAS_SENSE", role="surface_meaning")

        for role, feature_id in (
            ("left", int(candidate["left_domain_id"])),
            ("right", int(candidate["right_domain_id"])),
        ):
            if feature_id >= 0:
                self._put_feature(sense_id, role, feature_id, 0.25, 1, 0)

        occurrences = [
            row for row in self.sense_occurrences.values()
            if int(row["candidate_id"]) == candidate_id
        ]
        if self.legacy_view is not None:
            occurrences.extend(
                self.legacy_view.sense_occurrences(candidate_id)
            )
        for occurrence in occurrences:
            context_id = int(occurrence["context_id"])
            position = int(occurrence["position"])
            existing_member = self.members.get((context_id, position, "base_unit"))
            if existing_member is None and self.legacy_view is not None:
                existing_member = self.legacy_view.member(
                    context_id, position, "base_unit"
                )
            if existing_member is not None:
                self._add_member(
                    context_id,
                    position,
                    "base_unit",
                    sense_id,
                    surface_id,
                    sense_id,
                    int(existing_member["byte_start"]),
                    int(existing_member["byte_end"]),
                )
            self._add_edge(context_id, sense_id, "OBSERVES", role="promoted_sense")

        candidate["status"] = "promoted"
        candidate["promoted_sense_id"] = sense_id
        self._emit("sense_candidates", candidate)
        return sense_id

    def _record_sense_candidate(
        self,
        surface_id: int,
        left_id: int,
        right_id: int,
        source_id: str,
        context_id: int,
        position: int,
        byte_start: int,
        context_features: Sequence[tuple[str, int]],
        epoch: int,
    ) -> int | None:
        signature = "|".join(
            f"{role}:{feature_id}" for role, feature_id in context_features
        )
        key = (surface_id, left_id, right_id, signature)
        candidate_id = self.sense_candidate_index.get(key)
        if candidate_id is None and self.legacy_view is not None:
            base_candidate = self.legacy_view.sense_candidate_by_key(*key)
            if base_candidate is not None:
                candidate_id = int(base_candidate["candidate_id"])
                self.sense_candidates[candidate_id] = dict(base_candidate)
                self.sense_candidate_index[key] = candidate_id
                self.sense_candidate_sources[candidate_id] = (
                    self.legacy_view.sense_candidate_sources(candidate_id)
                )
        if candidate_id is None:
            candidate_id = self.next_candidate_id
            self.next_candidate_id += 1
            candidate = {
                "candidate_id": candidate_id,
                "surface_domain_id": surface_id,
                "left_domain_id": left_id,
                "right_domain_id": right_id,
                "support_count": 0,
                "status": "provisional",
                "promoted_sense_id": -1,
                "context_signature": signature,
            }
            self.sense_candidates[candidate_id] = candidate
            self.sense_candidate_index[key] = candidate_id
            self.sense_candidate_sources[candidate_id] = set()
            self._emit("sense_candidates", candidate)

        candidate = self.sense_candidates[candidate_id]
        if candidate["status"] == "promoted":
            raw_sense = candidate.get("promoted_sense_id")
            sense_id = -1 if raw_sense is None else int(raw_sense)
            return None if sense_id < 0 else sense_id

        occurrence_key = (candidate_id, source_id, int(byte_start))
        base_occurrence_exists = (
            self.legacy_view is not None
            and self.legacy_view.sense_occurrence(*occurrence_key) is not None
        )
        if occurrence_key not in self.sense_occurrences and not base_occurrence_exists:
            occurrence = {
                "candidate_id": candidate_id,
                "source_id": source_id,
                "byte_start": int(byte_start),
                "context_id": int(context_id),
                "position": int(position),
            }
            self.sense_occurrences[occurrence_key] = occurrence
            self.sense_candidate_sources.setdefault(candidate_id, set()).add(source_id)
            candidate["support_count"] = int(candidate["support_count"]) + 1
            self._emit("sense_occurrences", occurrence)
            self._emit("sense_candidates", candidate)

        source_count = len(self.sense_candidate_sources.get(candidate_id, set()))
        if (
            int(candidate["support_count"]) >= self.config["sense_min_occurrences"]
            and source_count >= self.config["sense_min_documents"]
        ):
            return self._promote_sense_candidate(candidate_id, epoch)
        return None

    def _resolve_surface_domain(
        self,
        surface_id: int,
        left_id: int,
        right_id: int,
        context_features: Sequence[tuple[str, int]],
        source_id: str,
        context_id: int,
        position: int,
        byte_start: int,
        epoch: int,
    ) -> tuple[int, int, float]:
        senses = [
            int(row["sense_id"])
            for row in self._senses_for_surface(surface_id)
            if row["status"] == "active"
        ]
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
            return surface_id, -1, 0.0

        scored = [
            (self._sense_fit(sense_id, context_features), sense_id)
            for sense_id in senses
        ]
        scored.sort(reverse=True)
        best_score, best_sense = scored[0]
        if best_score < self.config["min_sense_fit"]:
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
            return surface_id, -1, best_score
        return best_sense, best_sense, best_score

    def _observe_pair(
        self,
        left_id: int,
        right_id: int,
        source_id: str,
        byte_start: int,
        epoch: int,
    ) -> None:
        key = (int(left_id), int(right_id), source_id, int(byte_start))
        if key in self.pair_observations:
            return

        pair = (int(left_id), int(right_id))
        composite_exists = (
            pair in self.composites
            or (
                self.legacy_view is not None
                and self.legacy_view.composite(*pair) is not None
            )
        )

        # Seed the in-memory promotion candidate from the complete committed
        # RFS2 lineage before checking whether this exact occurrence already
        # exists. This allows old, still-unpromoted pairs to be reconsidered
        # in later epochs without duplicating their evidence.
        if not composite_exists and pair not in self.pair_support:
            self.pair_support[pair] = (
                0 if self.legacy_view is None
                else self.legacy_view.pair_support_for_pair(*pair)
            )
            self.pair_base_source_counts[pair] = (
                0 if self.legacy_view is None
                else self.legacy_view.pair_source_count_for_pair(*pair)
            )
            self.pair_sources.setdefault(pair, set())
            self.unpromoted_pairs.add(pair)

        already_committed = (
            self.legacy_view is not None
            and self.legacy_view.pair_observation_exists_for_pair(
                pair[0], pair[1], source_id, int(byte_start)
            )
        )
        if already_committed:
            return

        self.pair_observations[key] = int(epoch)
        if not composite_exists:
            self.pair_support[pair] = self.pair_support.get(pair, 0) + 1
            base_has_source = (
                self.legacy_view is not None
                and self.legacy_view.pair_has_source_for_pair(
                    pair[0], pair[1], source_id
                )
            )
            if not base_has_source:
                self.pair_sources.setdefault(pair, set()).add(source_id)
        self._emit("pair_observations", {
            "left_domain_id": int(left_id),
            "right_domain_id": int(right_id),
            "source_id": source_id,
            "byte_start": int(byte_start),
            "epoch": int(epoch),
        })


    def _domain_depth(self, domain_id: int) -> int:
        depth = self.composite_depth.get(domain_id)
        if depth is not None:
            return int(depth)
        if self.legacy_view is not None:
            return int(self.legacy_view.domain_depth(domain_id))
        return 0

    def _compose_units(self, base_units: list[Unit]) -> list[Unit]:
        units = base_units
        while len(units) > 1:
            changed = False
            output: list[Unit] = []
            index = 0
            while index < len(units):
                if index + 1 < len(units):
                    left, right = units[index], units[index + 1]
                    entry = self.composites.get((left.domain_id, right.domain_id))
                    if entry is None and self.legacy_view is not None:
                        entry = self.legacy_view.composite(
                            left.domain_id, right.domain_id
                        )
                    if entry is not None:
                        output.append(Unit(
                            int(entry["composite_domain_id"]),
                            None,
                            left.start,
                            right.end,
                            int(entry["depth"]),
                        ))
                        index += 2
                        changed = True
                        continue
                output.append(units[index])
                index += 1
            units = output
            if not changed:
                break
        return units

    def promote_composites(self, *, epoch: int) -> int:
        candidates = [
            (
                pair,
                self.pair_support.get(pair, 0),
                self.pair_base_source_counts.get(pair, 0)
                + len(self.pair_sources.get(pair, set())),
            )
            for pair in self.unpromoted_pairs
        ]
        candidates.sort(key=lambda item: (-item[1], item[0][0], item[0][1]))
        created = 0
        for (left_id, right_id), support_count, source_count in candidates:
            if support_count < self.config["pair_min_occurrences"]:
                continue
            if source_count < self.config["pair_min_documents"]:
                continue
            if support_count <= 2:
                continue
            depth = max(self._domain_depth(left_id), self._domain_depth(right_id)) + 1
            composite_id = self._new_domain(
                "composite",
                f"compose:{left_id}:{right_id}",
                None,
                epoch=epoch,
            )
            row = {
                "left_domain_id": left_id,
                "right_domain_id": right_id,
                "composite_domain_id": composite_id,
                "depth": depth,
                "support_count": support_count,
                "source_count": source_count,
            }
            self.composites[(left_id, right_id)] = row
            self.composite_depth[composite_id] = depth
            if support_count > 0:
                self._update_support(composite_id, support_count)
            self.unpromoted_pairs.discard((left_id, right_id))
            self._emit("composites", row)
            self._add_edge(composite_id, left_id, "COMPOSES", role="left", ordinal=0)
            self._add_edge(composite_id, right_id, "COMPOSES", role="right", ordinal=1)
            created += 1
        return created

    def _ingest_sentence(
        self,
        sentence: Mapping[str, Any],
        *,
        sentence_id: int,
        source_id: str,
        language: str,
        epoch: int,
        bos_domain_id: int,
        eos_domain_id: int,
        count_new_evidence: bool,
    ) -> dict[str, int]:
        tokens = list(sentence["tokens"])
        counters = {"surface_occurrences": 0, "composite_units": 0}
        surface_ids: list[int] = []
        token_units: list[Unit] = []
        token_spans: list[tuple[int, int]] = []

        for token in tokens:
            surface_id = self._get_surface(language, str(token["normalized"]), epoch)
            if count_new_evidence:
                self._update_support(surface_id, 1)
            surface_ids.append(surface_id)
            token_units.append(Unit(
                surface_id,
                surface_id,
                len(token_units),
                len(token_units) + 1,
                0,
            ))
            token_spans.append((int(token["byte_start"]), int(token["byte_end"])))
            self._add_member(
                sentence_id,
                len(token_units) - 1,
                "surface",
                surface_id,
                surface_id,
                -1,
                int(token["byte_start"]),
                int(token["byte_end"]),
            )

        counters["surface_occurrences"] = len(tokens)
        base_selected: list[int] = []
        base_senses: list[int] = []
        for position, surface_id in enumerate(surface_ids):
            left_id = surface_ids[position - 1] if position > 0 else bos_domain_id
            right_id = surface_ids[position + 1] if position + 1 < len(surface_ids) else eos_domain_id
            features = self._context_features(
                surface_ids, position, bos_domain_id, eos_domain_id
            )
            selected_id, sense_id, _ = self._resolve_surface_domain(
                surface_id,
                left_id,
                right_id,
                features,
                source_id,
                sentence_id,
                position,
                token_spans[position][0],
                epoch,
            )
            base_selected.append(selected_id)
            base_senses.append(sense_id)
            self._add_member(
                sentence_id,
                position,
                "base_unit",
                selected_id,
                surface_id,
                sense_id,
                token_spans[position][0],
                token_spans[position][1],
            )
            self._add_edge(
                sentence_id,
                selected_id,
                "OBSERVES",
                role="surface_unit",
                count_new_evidence=count_new_evidence,
            )

        if token_units:
            self._train_relations(
                token_units,
                base_selected,
                bos_domain_id=bos_domain_id,
                eos_domain_id=eos_domain_id,
            )

        units = self._compose_units(token_units)
        counters["composite_units"] = sum(
            1 for unit in units if unit.surface_id is None
        )
        base_position_by_start = {
            unit.start: index for index, unit in enumerate(token_units)
        }
        selected_units: list[int] = []
        unit_byte_ranges: list[tuple[int, int]] = []
        for position, unit in enumerate(units):
            start_index = unit.start
            end_index = unit.end - 1
            if start_index < 0 or end_index >= len(token_spans):
                raise ValueError("Recursive unit token span is outside sentence")
            byte_start = token_spans[start_index][0]
            byte_end = token_spans[end_index][1]
            if count_new_evidence:
                self._update_support(unit.domain_id, 1)
            if unit.surface_id is not None:
                base_position = base_position_by_start[unit.start]
                selected_id = base_selected[base_position]
                sense_id = base_senses[base_position]
            else:
                selected_id = unit.domain_id
                sense_id = -1
            selected_units.append(selected_id)
            unit_byte_ranges.append((byte_start, byte_end))
            self._add_member(
                sentence_id,
                position,
                "unit",
                selected_id,
                -1 if unit.surface_id is None else unit.surface_id,
                sense_id,
                byte_start,
                byte_end,
            )
            self._add_edge(
                sentence_id,
                selected_id,
                "OBSERVES",
                role="recursive_unit",
                count_new_evidence=count_new_evidence,
            )

        if any(unit.surface_id is None for unit in units):
            self._train_relations(
                units,
                selected_units,
                bos_domain_id=bos_domain_id,
                eos_domain_id=eos_domain_id,
                rate_scale=0.5,
            )

        for position in range(len(units) - 1):
            self._add_edge(
                selected_units[position],
                selected_units[position + 1],
                "PRECEDES",
                role="ordered_context",
                count_new_evidence=count_new_evidence,
            )
            self._observe_pair(
                units[position].domain_id,
                units[position + 1].domain_id,
                source_id,
                unit_byte_ranges[position][0],
                epoch,
            )
        return counters

    def ingest_observation(
        self,
        observation: Mapping[str, Any],
        *,
        epoch: int,
    ) -> dict[str, int]:
        metadata = dict(observation["metadata"])
        source_id = str(metadata["source_id"])
        source_sha256 = str(metadata["source_sha256"])
        language = str(metadata["language"])
        source_bytes = int(metadata["source_byte_count"])
        existing_source = self.training_sources.get(source_id)
        if existing_source is None and self.legacy_view is not None:
            existing_source = self.legacy_view.training_source(source_id)
        count_new_evidence = existing_source is None
        if existing_source is not None:
            if existing_source["source_sha256"] != source_sha256:
                raise ValueError(
                    f"Source ID {source_id!r} already exists with a different SHA-256"
                )
            # Each source contributes evidence once per source/byte region.
            # On later epochs its contexts and evidence are resolved from RFS2,
            # while sparse relation weights can be refined again.
            if int(existing_source["last_epoch"]) >= int(epoch):
                return {
                    "documents": 0, "paragraphs": 0, "sentences": 0,
                    "surface_occurrences": 0, "composite_units": 0,
                    "skipped_duplicate": 1,
                }

        document_id = self._create_context(
            "document",
            source_id,
            language,
            -1,
            source_id,
            source_sha256,
            0,
            source_bytes,
            None,
            epoch,
        )
        bos_domain_id = self._get_boundary(language, "BOS", epoch)
        eos_domain_id = self._get_boundary(language, "EOS", epoch)

        paragraphs = list(observation["paragraphs"])
        sentences = list(observation["sentences"])
        by_paragraph: dict[int, list[Mapping[str, Any]]] = {}
        for sentence in sentences:
            by_paragraph.setdefault(int(sentence["paragraph_index"]), []).append(sentence)

        counters = {
            "documents": 1,
            "paragraphs": len(paragraphs),
            "sentences": len(sentences),
            "surface_occurrences": 0,
            "composite_units": 0,
            "skipped_duplicate": 0,
        }
        for paragraph_index, paragraph in enumerate(paragraphs):
            paragraph_id = self._create_context(
                "paragraph",
                f"{source_id}:p{paragraph_index}",
                language,
                document_id,
                source_id,
                source_sha256,
                int(paragraph["byte_start"]),
                int(paragraph["byte_end"]),
                None,
                epoch,
            )
            for sentence_index, sentence in enumerate(by_paragraph.get(paragraph_index, [])):
                sentence_id = self._create_context(
                    "sentence",
                    f"{source_id}:s{sentence_index}",
                    language,
                    paragraph_id,
                    source_id,
                    source_sha256,
                    int(sentence["byte_start"]),
                    int(sentence["byte_end"]),
                    str(sentence["text"]),
                    epoch,
                )
                result = self._ingest_sentence(
                    sentence,
                    sentence_id=sentence_id,
                    source_id=source_id,
                    language=language,
                    epoch=epoch,
                    bos_domain_id=bos_domain_id,
                    eos_domain_id=eos_domain_id,
                    count_new_evidence=count_new_evidence,
                )
                counters["surface_occurrences"] += result["surface_occurrences"]
                counters["composite_units"] += result["composite_units"]

        training_row = {
            "source_id": source_id,
            "source_sha256": source_sha256,
            "language": language,
            "split": "train",
            "last_epoch": int(epoch),
            "byte_count": source_bytes,
        }
        self.training_sources[source_id] = training_row
        self._emit("training_sources", training_row)
        self.active_epoch = int(epoch)
        self.promote_composites(epoch=epoch)
        return counters

    def inspect_text(self, text: str, language: str) -> dict[str, Any]:
        sentences_out: list[dict[str, Any]] = []
        surface_ids_all: set[int] = set()
        domain_ids_all: set[int] = set()
        token_total = 0
        known_total = 0
        bos_id = self.domain_lookup.get(
            self._domain_key("boundary", "BOS", language), -1
        )
        eos_id = self.domain_lookup.get(
            self._domain_key("boundary", "EOS", language), -1
        )
        if self.legacy_view is not None:
            if bos_id < 0:
                base_bos = self.legacy_view.boundary_domain(language, "BOS")
                bos_id = -1 if base_bos is None else int(base_bos)
            if eos_id < 0:
                base_eos = self.legacy_view.boundary_domain(language, "EOS")
                eos_id = -1 if base_eos is None else int(base_eos)

        for sentence in _sentence_texts(text):
            tokens = tokenize_surface(sentence)
            surface_ids: list[int | None] = []
            for token in tokens:
                surface_ids.append(
                    self._surface_domain(language, str(token["normalized"]))
                )
            interpretations: list[dict[str, Any]] = []
            selected_ids: list[int] = []
            for index, (token, surface_id) in enumerate(zip(tokens, surface_ids)):
                token_total += 1
                if surface_id is None:
                    interpretations.append({
                        "form": token["form"],
                        "status": "unseen",
                        "domain_id": None,
                    })
                    continue
                known_total += 1
                surface_ids_all.add(surface_id)
                features = self._context_features(
                    surface_ids,
                    index,
                    bos_id,
                    eos_id,
                )
                senses = [
                    int(row["sense_id"])
                    for row in self._senses_for_surface(surface_id)
                    if row["status"] == "active"
                ]
                if senses and features:
                    scored = sorted(
                        ((self._sense_fit(sense_id, features), sense_id) for sense_id in senses),
                        reverse=True,
                    )
                    score, sense_id = scored[0]
                    if score >= self.config["min_sense_fit"]:
                        selected_id = sense_id
                    else:
                        selected_id = surface_id
                        sense_id = -1
                else:
                    score = 0.0
                    selected_id = surface_id
                    sense_id = -1
                selected_ids.append(selected_id)
                domain_ids_all.add(selected_id)
                interpretations.append({
                    "form": token["form"],
                    "status": "known",
                    "surface_domain_id": surface_id,
                    "sense_domain_id": None if sense_id < 0 else sense_id,
                    "selected_domain_id": selected_id,
                    "context_fit": round(float(score), 4),
                })
            sentences_out.append({
                "text": sentence,
                "interpretations": interpretations,
                "selected_domain_ids": selected_ids,
            })
        return {
            "sentences": sentences_out,
            "surface_ids": sorted(surface_ids_all),
            "domain_ids": sorted(domain_ids_all),
            "token_count": token_total,
            "known_surface_count": known_total,
            "known_surface_rate": known_total / token_total if token_total else 0.0,
        }

    def _expand_domains(
        self,
        seed_ids: set[int],
        *,
        depth: int = 1,
        per_domain: int = 8,
    ) -> set[int]:
        expanded = set(seed_ids)
        frontier = set(seed_ids)
        for _ in range(max(0, depth)):
            next_frontier: set[int] = set()
            for domain_id in frontier:
                feature_map = {
                    key: self.feature_weights[key]
                    for key in self.features_by_domain.get(domain_id, ())
                }
                edge_map = {
                    key: self.edges[key]
                    for key in self.edges_by_source.get(domain_id, ())
                }
                if self.legacy_view is not None:
                    for row in self.legacy_view.features_for_domain(domain_id):
                        key = (
                            int(row["domain_id"]),
                            str(row["role"]),
                            int(row["feature_domain_id"]),
                        )
                        feature_map.setdefault(key, row)
                    for row in self.legacy_view.edges_from(domain_id):
                        key = (
                            int(row["source_domain_id"]),
                            int(row["target_domain_id"]),
                            str(row["edge_type"]),
                            str(row["role"]),
                            int(row["ordinal"]),
                        )
                        edge_map.setdefault(key, row)
                feature_rows = [
                    row for row in feature_map.values()
                    if float(row["weight"]) > 0.15
                ]
                feature_rows.sort(
                    key=lambda row: (-float(row["weight"]), -int(row["positive_count"]))
                )
                next_frontier.update(
                    int(row["feature_domain_id"]) for row in feature_rows[:per_domain]
                )
                edge_rows = [
                    row for row in edge_map.values()
                    if row["edge_type"] in {"PRECEDES", "HAS_SENSE"}
                ]
                edge_rows.sort(
                    key=lambda row: (-float(row["count"]), int(row["target_domain_id"]))
                )
                next_frontier.update(
                    int(row["target_domain_id"]) for row in edge_rows[:per_domain]
                )
            next_frontier -= expanded
            expanded.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return expanded

    def retrieve_evidence(
        self,
        inspected: Mapping[str, Any],
        *,
        limit: int = 12,
        expansion_depth: int = 1,
    ) -> list[dict[str, Any]]:
        seeds = set(inspected["surface_ids"]) | set(inspected["domain_ids"])
        if not seeds:
            return []
        expanded = self._expand_domains(seeds, depth=expansion_depth)
        matched: dict[int, set[int]] = {}
        if self.legacy_view is not None:
            matched.update(self.legacy_view.context_member_hits(expanded))
        for member in self.members.values():
            domain_id = int(member["domain_id"])
            surface_id = int(member["surface_id"])
            if domain_id in expanded or surface_id in expanded:
                matched.setdefault(int(member["context_id"]), set()).add(
                    domain_id if domain_id in expanded else surface_id
                )
        candidates: list[tuple[int, int, dict[str, Any]]] = []
        for context_id, hits in matched.items():
            context = self.contexts.get(context_id)
            if context is None and self.legacy_view is not None:
                context = self.legacy_view.context(context_id)
            if context is None or context["kind"] != "sentence":
                continue
            candidates.append((
                len(hits),
                int(context["byte_start"]),
                {
                    "source_id": context["source_id"],
                    "source_sha256": context["source_sha256"],
                    "byte_start": int(context["byte_start"]),
                    "byte_end": int(context["byte_end"]),
                    "matched_domains": len(hits),
                    "sentence": context["content"] or "",
                    "neighboring_sentences": [],
                    "context_id": context_id,
                },
            ))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        selected = [item[2] for item in candidates[:max(0, int(limit))]]
        for item in selected:
            context_id = int(item["context_id"])
            context = self.contexts.get(context_id)
            if context is None and self.legacy_view is not None:
                context = self.legacy_view.context(context_id)
            if context is None:
                item["neighboring_sentences"] = []
                item.pop("context_id", None)
                continue
            parent_id = context["parent_context_id"]
            parent = -1 if parent_id is None else int(parent_id)
            if parent < 0:
                item["neighboring_sentences"] = []
                item.pop("context_id", None)
                continue
            if context_id in self.contexts:
                siblings = [
                    candidate for candidate in self.contexts.values()
                    if candidate["kind"] == "sentence"
                    and int(candidate["parent_context_id"]) == parent
                    and int(candidate["context_domain_id"]) != context_id
                ]
            elif self.legacy_view is not None:
                siblings = self.legacy_view.paragraph_sentences(parent)
            else:
                siblings = []
            previous = [
                candidate for candidate in siblings
                if int(candidate["byte_end"]) <= int(item["byte_start"])
            ]
            following = [
                candidate for candidate in siblings
                if int(candidate["byte_start"]) >= int(item["byte_end"])
            ]
            previous.sort(key=lambda candidate: int(candidate["byte_start"]))
            following.sort(key=lambda candidate: int(candidate["byte_start"]))
            neighbors = []
            if previous:
                neighbors.append(str(previous[-1]["content"] or ""))
            if following:
                neighbors.append(str(following[0]["content"] or ""))
            item["neighboring_sentences"] = neighbors
            item.pop("context_id", None)
        return selected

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

    def statistics(self) -> dict[str, int]:
        if self.legacy_view is None:
            base = {
                "domains": 0,
                "surface_domains": 0,
                "sense_domains": 0,
                "composite_domains": 0,
                "context_domains": 0,
                "semantic_edges": 0,
                "relation_parameters": 0,
                "pair_observations": 0,
                "training_sources": 0,
            }
        else:
            view_stats = self.legacy_view.statistics()
            base = {
                "domains": int(view_stats["domains"]),
                "surface_domains": int(view_stats["surface_domains"]),
                "sense_domains": int(view_stats["sense_domains"]),
                "composite_domains": int(view_stats["composites"]),
                "context_domains": int(view_stats["context_domains"]),
                "semantic_edges": int(view_stats["semantic_edges"]),
                "relation_parameters": int(view_stats["relation_parameters"]),
                "pair_observations": int(view_stats["pair_observations"]),
                "training_sources": int(view_stats["training_sources"]),
            }
            base["domains"] += sum(
                1 for domain_id in self.domains
                if domain_id > self.legacy_view.max_domain_id
            )
            base["surface_domains"] += len(self.surface_index)
            base["sense_domains"] += sum(
                1 for sense_id in self.senses
                if sense_id > self.legacy_view.max_domain_id
            )
            base["composite_domains"] += sum(
                1 for row in self.composites.values()
                if int(row["composite_domain_id"]) > self.legacy_view.max_domain_id
            )
            base["context_domains"] += sum(
                1 for context_id in self.contexts
                if context_id > self.legacy_view.max_domain_id
            )
            base["semantic_edges"] += sum(
                1 for key in self.edges
                if self.legacy_view.edge(*key) is None
            )
            base["relation_parameters"] += sum(
                1 for key in self.feature_weights
                if self.legacy_view.feature_weight(*key) is None
            )
            base["pair_observations"] += len(self.pair_observations)
            base["training_sources"] += sum(
                1 for source_id in self.training_sources
                if self.legacy_view.training_source(source_id) is None
            )
        if self.legacy_view is None:
            base.update({
                "domains": len(self.domains),
                "surface_domains": sum(
                    1 for row in self.domains.values() if row["kind"] == "surface"
                ),
                "sense_domains": len(self.senses),
                "composite_domains": len(self.composites),
                "context_domains": len(self.contexts),
                "semantic_edges": len(self.edges),
                "relation_parameters": len(self.feature_weights),
                "pair_observations": len(self.pair_observations),
                "training_sources": len(self.training_sources),
            })
        return base

    def snapshot_tables(self) -> dict[str, list[dict[str, Any]]]:
        meta = {
            "active_epoch": str(self.active_epoch),
            "next_domain_id": str(self.next_domain_id),
            "next_candidate_id": str(self.next_candidate_id),
        }
        meta.update({f"config.{key}": str(value) for key, value in self.config.items()})
        return {
            "domains": [dict(row) for _, row in sorted(self.domains.items())],
            "surface_index": [
                {"language": language, "normalized": normalized, "surface_domain_id": domain_id}
                for (language, normalized), domain_id in sorted(self.surface_index.items())
            ],
            "contexts": [dict(row) for _, row in sorted(self.contexts.items())],
            "members": [dict(row) for _, row in sorted(self.members.items())],
            "edges": [dict(row) for _, row in sorted(self.edges.items())],
            "composites": [dict(row) for _, row in sorted(self.composites.items())],
            "pair_observations": [
                {
                    "left_domain_id": left,
                    "right_domain_id": right,
                    "source_id": source,
                    "byte_start": byte_start,
                    "epoch": epoch,
                }
                for (left, right, source, byte_start), epoch
                in sorted(self.pair_observations.items())
            ],
            "senses": [dict(row) for _, row in sorted(self.senses.items())],
            "sense_candidates": [dict(row) for _, row in sorted(self.sense_candidates.items())],
            "sense_occurrences": [dict(row) for _, row in sorted(self.sense_occurrences.items())],
            "feature_weights": [dict(row) for _, row in sorted(self.feature_weights.items())],
            "training_sources": [dict(row) for _, row in sorted(self.training_sources.items())],
            "graph_meta": [{"key": key, "value": value} for key, value in sorted(meta.items())],
            "domain_context_index": _unique_pair_index_rows(
                self.members.values(), "domain_id", "context_id"
            ),
            "surface_context_index": _unique_pair_index_rows(
                (
                    row for row in self.members.values()
                    if int(row["surface_id"]) >= 0
                ),
                "surface_id",
                "context_id",
            ),
            "paragraph_sentence_index": [
                {
                    "parent_context_id": int(row["parent_context_id"]),
                    "byte_start": int(row["byte_start"]),
                    "context_domain_id": int(row["context_domain_id"]),
                }
                for row in self.contexts.values()
                if row["kind"] == "sentence" and int(row["parent_context_id"]) >= 0
            ],
            "sense_candidate_index": [
                {
                    "surface_domain_id": int(row["surface_domain_id"]),
                    "left_domain_id": int(row["left_domain_id"]),
                    "right_domain_id": int(row["right_domain_id"]),
                    "context_signature": str(row["context_signature"]),
                    "candidate_id": int(row["candidate_id"]),
                }
                for row in self.sense_candidates.values()
            ],
            "domain_identity_index": [
                {
                    "kind": str(row["kind"]),
                    "label": str(row["label"]),
                    "language": str(row.get("language") or ""),
                    "domain_id": int(row["domain_id"]),
                }
                for row in self.domains.values()
            ],
            "context_source_index": [
                {
                    "source_id": str(row["source_id"]),
                    "source_sha256": str(row["source_sha256"]),
                    "kind": str(row["kind"]),
                    "byte_start": int(row["byte_start"]),
                    "byte_end": int(row["byte_end"]),
                    "context_domain_id": int(row["context_domain_id"]),
                }
                for row in self.contexts.values()
            ],
        }

    def export_delta_tables(self) -> dict[str, list[dict[str, Any]]]:
        result = {key: value for key, value in self.pending.items() if value}

        members = result.get("members", [])
        result["domain_context_index"] = _unique_pair_index_rows(
            members, "domain_id", "context_id"
        )
        result["surface_context_index"] = _unique_pair_index_rows(
            (
                row for row in members
                if int(row["surface_id"]) >= 0
            ),
            "surface_id",
            "context_id",
        )

        result["sense_candidate_index"] = [
            {
                "surface_domain_id": int(row["surface_domain_id"]),
                "left_domain_id": int(row["left_domain_id"]),
                "right_domain_id": int(row["right_domain_id"]),
                "context_signature": str(row["context_signature"]),
                "candidate_id": int(row["candidate_id"]),
            }
            for row in result.get("sense_candidates", [])
        ]

        contexts = result.get("contexts", [])
        result["paragraph_sentence_index"] = [
            {
                "parent_context_id": int(row["parent_context_id"]),
                "byte_start": int(row["byte_start"]),
                "context_domain_id": int(row["context_domain_id"]),
            }
            for row in contexts
            if row["kind"] == "sentence" and int(row["parent_context_id"]) >= 0
        ]
        result["domain_identity_index"] = [
            {
                "kind": str(row["kind"]),
                "label": str(row["label"]),
                "language": str(row.get("language") or ""),
                "domain_id": int(row["domain_id"]),
            }
            for row in result.get("domains", [])
        ]
        result["context_source_index"] = [
            {
                "source_id": str(row["source_id"]),
                "source_sha256": str(row["source_sha256"]),
                "kind": str(row["kind"]),
                "byte_start": int(row["byte_start"]),
                "byte_end": int(row["byte_end"]),
                "context_domain_id": int(row["context_domain_id"]),
            }
            for row in contexts
        ]
        return result

    def clear_pending(self) -> None:
        self.pending.clear()
        self._pending_index.clear()

    def _rebuild_indexes(self) -> None:
        self.domain_lookup = {}
        for domain_id, row in self.domains.items():
            key = self._domain_key(
                str(row["kind"]), str(row["label"]), str(row.get("language") or "")
            )
            self.domain_lookup.setdefault(key, domain_id)
        self.context_lookup = {}
        for context_id, row in self.contexts.items():
            key = (
                str(row["source_id"]), str(row["source_sha256"]), str(row["kind"]),
                int(row["byte_start"]), int(row["byte_end"]),
            )
            self.context_lookup[key] = context_id
        self.edges_by_source = {}
        for edge_key in self.edges:
            self.edges_by_source.setdefault(edge_key[0], set()).add(edge_key)
        self.features_by_domain = {}
        for feature_key in self.feature_weights:
            self.features_by_domain.setdefault(feature_key[0], set()).add(feature_key)
        self.composite_depth = {
            int(row["composite_domain_id"]): int(row["depth"])
            for row in self.composites.values()
        }
        self.senses_by_surface = {}
        for sense_id, row in self.senses.items():
            self.senses_by_surface.setdefault(int(row["surface_domain_id"]), []).append(sense_id)
        for values in self.senses_by_surface.values():
            values.sort(key=lambda sense_id: int(self.senses[sense_id]["ordinal"]))
        self.sense_candidate_index = {}
        for candidate_id, row in self.sense_candidates.items():
            self.sense_candidate_index[(
                int(row["surface_domain_id"]),
                int(row["left_domain_id"]),
                int(row["right_domain_id"]),
                str(row["context_signature"]),
            )] = candidate_id
        self.sense_candidate_sources = {}
        for candidate_id in self.sense_candidates:
            base_sources = (
                set() if self.legacy_view is None
                else self.legacy_view.sense_candidate_sources(candidate_id)
            )
            self.sense_candidate_sources[candidate_id] = base_sources
        for occurrence in self.sense_occurrences.values():
            self.sense_candidate_sources.setdefault(
                int(occurrence["candidate_id"]), set()
            ).add(str(occurrence["source_id"]))
        self.pair_support = {}
        self.pair_sources = {}
        self.pair_base_source_counts = {}
        self.unpromoted_pairs = set()
        for left, right, source, byte_start in sorted(self.pair_observations):
            pair = (left, right)
            if pair not in self.pair_support:
                self.pair_support[pair] = (
                    0 if self.legacy_view is None
                    else self.legacy_view.pair_support_for_pair(*pair)
                )
                self.pair_base_source_counts[pair] = (
                    0 if self.legacy_view is None
                    else self.legacy_view.pair_source_count_for_pair(*pair)
                )
                if (
                    pair not in self.composites
                    and (
                        self.legacy_view is None
                        or self.legacy_view.composite(left, right) is None
                    )
                ):
                    self.unpromoted_pairs.add(pair)
            base_has_source = (
                self.legacy_view is not None
                and self.legacy_view.pair_has_source_for_pair(left, right, source)
            )
            if not base_has_source:
                self.pair_sources.setdefault(pair, set()).add(source)
        

    def load_snapshot_tables(self, tables: Mapping[str, list[dict[str, Any]]]) -> None:
        self._reset_state()
        self.domains = {
            int(row["domain_id"]): dict(row) for row in tables.get("domains", [])
        }
        self.surface_index = {
            (str(row["language"]), str(row["normalized"])): int(row["surface_domain_id"])
            for row in tables.get("surface_index", [])
        }
        self.contexts = {
            int(row["context_domain_id"]): dict(row) for row in tables.get("contexts", [])
        }
        self.members = {
            (int(row["context_id"]), int(row["position"]), str(row["role"])): dict(row)
            for row in tables.get("members", [])
        }
        self.edges = {
            (
                int(row["source_domain_id"]), int(row["target_domain_id"]),
                str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
            ): dict(row)
            for row in tables.get("edges", [])
        }
        self.composites = {
            (int(row["left_domain_id"]), int(row["right_domain_id"])): dict(row)
            for row in tables.get("composites", [])
        }
        self.pair_observations = {
            (
                int(row["left_domain_id"]), int(row["right_domain_id"]),
                str(row["source_id"]), int(row["byte_start"]),
            ): int(row["epoch"])
            for row in tables.get("pair_observations", [])
        }
        self.senses = {
            int(row["sense_id"]): dict(row) for row in tables.get("senses", [])
        }
        self.sense_candidates = {
            int(row["candidate_id"]): dict(row)
            for row in tables.get("sense_candidates", [])
        }
        self.sense_occurrences = {
            (
                int(row["candidate_id"]), str(row["source_id"]), int(row["byte_start"])
            ): dict(row)
            for row in tables.get("sense_occurrences", [])
        }
        self.feature_weights = {
            (
                int(row["domain_id"]), str(row["role"]), int(row["feature_domain_id"])
            ): dict(row)
            for row in tables.get("feature_weights", [])
        }
        self.training_sources = {
            str(row["source_id"]): dict(row)
            for row in tables.get("training_sources", [])
        }
        meta = {
            str(row["key"]): str(row["value"])
            for row in tables.get("graph_meta", [])
        }
        self.active_epoch = int(meta.get("active_epoch", 0))
        self.next_domain_id = int(meta.get(
            "next_domain_id", max(self.domains, default=0) + 1
        ))
        self.next_candidate_id = int(meta.get(
            "next_candidate_id", max(self.sense_candidates, default=0) + 1
        ))
        for key in self.config:
            if f"config.{key}" in meta:
                raw = meta[f"config.{key}"]
                self.config[key] = (
                    float(raw) if key in {"learning_rate", "l2", "min_sense_fit"}
                    else int(raw)
                )
        self._rebuild_indexes()
        self.pending.clear()

    def apply_delta_tables(self, tables: Mapping[str, list[dict[str, Any]]]) -> None:
        for row in tables.get("domains", []):
            domain_id = int(row["domain_id"])
            self.domains[domain_id] = dict(row)
            self.domain_lookup.setdefault(
                self._domain_key(
                    str(row["kind"]), str(row["label"]), str(row.get("language") or "")
                ),
                domain_id,
            )
            self.next_domain_id = max(self.next_domain_id, domain_id + 1)

        for row in tables.get("surface_index", []):
            self.surface_index[(str(row["language"]), str(row["normalized"]))] = int(
                row["surface_domain_id"]
            )

        for row in tables.get("contexts", []):
            context_id = int(row["context_domain_id"])
            self.contexts[context_id] = dict(row)
            key = (
                str(row["source_id"]), str(row["source_sha256"]), str(row["kind"]),
                int(row["byte_start"]), int(row["byte_end"]),
            )
            self.context_lookup[key] = context_id

        for row in tables.get("members", []):
            key = (
                int(row["context_id"]), int(row["position"]), str(row["role"])
            )
            self.members[key] = dict(row)

        for row in tables.get("edge_deltas", []):
            key = (
                int(row["source_domain_id"]), int(row["target_domain_id"]),
                str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
            )
            edge = self.edges.get(key)
            if edge is None and self.legacy_view is not None:
                base_edge = self.legacy_view.edge(*key)
                if base_edge is not None:
                    edge = dict(base_edge)
            if edge is None:
                edge = {
                    "source_domain_id": key[0],
                    "target_domain_id": key[1],
                    "edge_type": key[2],
                    "role": key[3],
                    "ordinal": key[4],
                    "count": 0.0,
                    "weight": 0.0,
                }
            self.edges[key] = edge
            edge["count"] = float(edge["count"]) + float(row["count_delta"])
            edge["weight"] = float(edge["weight"]) + float(row["weight_delta"])
            self.edges_by_source.setdefault(key[0], set()).add(key)

        for row in tables.get("composites", []):
            key = (int(row["left_domain_id"]), int(row["right_domain_id"]))
            self.composites[key] = dict(row)
            self.composite_depth[int(row["composite_domain_id"])] = int(row["depth"])
            self.unpromoted_pairs.discard(key)

        for row in tables.get("pair_observations", []):
            key = (
                int(row["left_domain_id"]), int(row["right_domain_id"]),
                str(row["source_id"]), int(row["byte_start"]),
            )
            self.pair_observations.setdefault(key, int(row["epoch"]))

        for row in tables.get("senses", []):
            sense_id = int(row["sense_id"])
            self.senses[sense_id] = dict(row)

        for row in tables.get("sense_candidates", []):
            candidate_id = int(row["candidate_id"])
            self.sense_candidates[candidate_id] = dict(row)
            self.next_candidate_id = max(self.next_candidate_id, candidate_id + 1)

        for row in tables.get("sense_occurrences", []):
            key = (
                int(row["candidate_id"]), str(row["source_id"]), int(row["byte_start"])
            )
            self.sense_occurrences[key] = dict(row)

        for row in tables.get("feature_weights", []):
            key = (
                int(row["domain_id"]), str(row["role"]), int(row["feature_domain_id"])
            )
            self.feature_weights[key] = dict(row)
            self.features_by_domain.setdefault(key[0], set()).add(key)

        for row in tables.get("training_sources", []):
            self.training_sources[str(row["source_id"])] = dict(row)

        for row in tables.get("domain_support_deltas", []):
            domain_id = int(row["domain_id"])
            domain = self.domains.get(domain_id)
            if domain is None and self.legacy_view is not None:
                base_domain = self.legacy_view.domain(domain_id)
                if base_domain is not None:
                    domain = dict(base_domain)
                    self.domains[domain_id] = domain
            if domain is None:
                raise ValueError(f"Support delta references missing domain {domain_id}")
            domain["support_count"] = int(domain["support_count"]) + int(row["increment"])

        meta = {
            str(row["key"]): str(row["value"])
            for row in tables.get("graph_meta", [])
        }
        self.active_epoch = int(meta.get("active_epoch", self.active_epoch))
        self.next_domain_id = int(meta.get("next_domain_id", self.next_domain_id))
        self.next_candidate_id = int(meta.get("next_candidate_id", self.next_candidate_id))
        for key in self.config:
            if f"config.{key}" in meta:
                raw = meta[f"config.{key}"]
                self.config[key] = (
                    float(raw) if key in {"learning_rate", "l2", "min_sense_fit"}
                    else int(raw)
                )
        self._rebuild_indexes()

    def load_legacy_tables(self, tables: Mapping[str, list[dict[str, Any]]]) -> None:
        """Map DG4 legacy relational tables into the HEL in-memory graph."""
        self._reset_state()
        self.domains = {
            int(row["domain_id"]): {
                "domain_id": int(row["domain_id"]),
                "kind": str(row["kind"]),
                "label": str(row["label"]),
                "language": "" if row["language"] is None else str(row["language"]),
                "status": str(row["status"]),
                "support_count": int(row["support_count"]),
                "created_epoch": int(row["created_epoch"]),
                "created_at": float(row["created_at"]),
            }
            for row in tables.get("domains", [])
        }
        self.surface_index = {
            (str(row["language"]), str(row["normalized"])): int(row["surface_domain_id"])
            for row in tables.get("surface_index", [])
        }
        self.senses = {
            int(row["sense_id"]): {
                "sense_id": int(row["sense_id"]),
                "surface_domain_id": int(row["surface_domain_id"]),
                "ordinal": int(row["ordinal"]),
                "support_count": int(row["support_count"]),
                "status": str(row["status"]),
            }
            for row in tables.get("senses", [])
        }
        self.contexts = {
            int(row["context_domain_id"]): {
                "context_domain_id": int(row["context_domain_id"]),
                "kind": str(row["kind"]),
                "parent_context_id": -1 if row["parent_context_id"] is None else int(row["parent_context_id"]),
                "source_id": str(row["source_id"]),
                "source_sha256": str(row["source_sha256"]),
                "language": str(row["language"]),
                "byte_start": int(row["byte_start"]),
                "byte_end": int(row["byte_end"]),
                "content": row["content"],
                "epoch": int(row["epoch"]),
            }
            for row in tables.get("context_records", [])
        }
        self.members = {
            (
                int(row["context_id"]), int(row["position"]), str(row["role"])
            ): {
                "context_id": int(row["context_id"]),
                "position": int(row["position"]),
                "role": str(row["role"]),
                "domain_id": int(row["domain_id"]),
                "surface_id": -1 if row["surface_id"] is None else int(row["surface_id"]),
                "sense_id": -1 if row["sense_id"] is None else int(row["sense_id"]),
                "byte_start": int(row["byte_start"]),
                "byte_end": int(row["byte_end"]),
            }
            for row in tables.get("context_members", [])
        }
        self.edges = {
            (
                int(row["source_domain_id"]), int(row["target_domain_id"]),
                str(row["edge_type"]), str(row["role"]), int(row["ordinal"]),
            ): {
                "source_domain_id": int(row["source_domain_id"]),
                "target_domain_id": int(row["target_domain_id"]),
                "edge_type": str(row["edge_type"]),
                "role": str(row["role"]),
                "ordinal": int(row["ordinal"]),
                "count": float(row["count"]),
                "weight": float(row["weight"]),
            }
            for row in tables.get("domain_edges", [])
        }
        self.composites = {
            (int(row["left_domain_id"]), int(row["right_domain_id"])): {
                "left_domain_id": int(row["left_domain_id"]),
                "right_domain_id": int(row["right_domain_id"]),
                "composite_domain_id": int(row["composite_domain_id"]),
                "depth": int(row["depth"]),
                "support_count": int(row["support_count"]),
                "source_count": int(row["source_count"]),
            }
            for row in tables.get("composites", [])
        }
        pair_candidates = {
            int(row["candidate_id"]): (
                int(row["left_domain_id"]), int(row["right_domain_id"])
            )
            for row in tables.get("pair_candidates", [])
        }
        self.pair_observations = {}
        for row in tables.get("pair_observations", []):
            pair = pair_candidates.get(int(row["candidate_id"]))
            if pair is None:
                continue
            key = (pair[0], pair[1], str(row["source_id"]), int(row["byte_start"]))
            self.pair_observations[key] = int(row["epoch"])

        self.sense_candidates = {
            int(row["candidate_id"]): {
                "candidate_id": int(row["candidate_id"]),
                "surface_domain_id": int(row["surface_domain_id"]),
                "left_domain_id": int(row["left_domain_id"]),
                "right_domain_id": int(row["right_domain_id"]),
                "support_count": int(row["support_count"]),
                "status": str(row["status"]),
                "promoted_sense_id": -1 if row["promoted_sense_id"] is None else int(row["promoted_sense_id"]),
                "context_signature": str(row["context_signature"] or ""),
            }
            for row in tables.get("sense_candidates", [])
        }
        self.sense_occurrences = {
            (
                int(row["candidate_id"]), str(row["source_id"]), int(row["byte_start"])
            ): {
                "candidate_id": int(row["candidate_id"]),
                "source_id": str(row["source_id"]),
                "byte_start": int(row["byte_start"]),
                "context_id": int(row["context_id"]),
                "position": int(row["position"]),
            }
            for row in tables.get("sense_candidate_occurrences", [])
        }
        self.feature_weights = {
            (
                int(row["domain_id"]), str(row["role"]), int(row["feature_domain_id"])
            ): {
                "domain_id": int(row["domain_id"]),
                "role": str(row["role"]),
                "feature_domain_id": int(row["feature_domain_id"]),
                "weight": float(row["weight"]),
                "positive_count": int(row["positive_count"]),
                "negative_count": int(row["negative_count"]),
            }
            for row in tables.get("feature_weights", [])
        }
        self.training_sources = {
            str(row["source_id"]): {
                "source_id": str(row["source_id"]),
                "source_sha256": str(row["source_sha256"]),
                "language": str(row["language"]),
                "split": str(row["split"]),
                "last_epoch": int(row["last_epoch"]),
                "byte_count": int(row["byte_count"]),
            }
            for row in tables.get("training_sources", [])
        }
        meta = {str(row["key"]): str(row["value"]) for row in tables.get("meta", [])}
        self.active_epoch = int(meta.get("active_epoch", 0))
        self.next_domain_id = max(self.domains, default=0) + 1
        self.next_candidate_id = max(self.sense_candidates, default=0) + 1
        self._rebuild_indexes()
        self.pending.clear()

    def commit_delta(
        self,
        repository: RFS2GraphRepository,
        revision: str,
        *,
        progress: Mapping[str, Any],
        parent_revision: str | None = None,
    ) -> dict[str, Any]:
        tables = self.export_delta_tables()
        if not tables and not progress:
            raise ValueError("No HEL graph delta or progress metadata to commit")
        meta_rows = [{
            "key": "active_epoch",
            "value": str(self.active_epoch),
        }, {
            "key": "next_domain_id",
            "value": str(self.next_domain_id),
        }, {
            "key": "next_candidate_id",
            "value": str(self.next_candidate_id),
        }]
        meta_rows.extend({
            "key": f"config.{key}",
            "value": str(value),
        } for key, value in self.config.items())
        meta_rows.extend({
            "key": f"progress.{key}",
            "value": str(value),
        } for key, value in progress.items())
        tables["graph_meta"] = meta_rows
        parent = self.revision if parent_revision is None else parent_revision
        result = repository.commit_delta(
            revision,
            tables,
            parent_revision=parent,
            progress=progress,
            config=self.config,
        )
        self.revision = revision
        self.progress = dict(progress)
        self.clear_pending()
        return result

    def compact(
        self,
        repository: RFS2GraphRepository,
        revision: str,
        *,
        progress: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.legacy_view is not None:
            raise RuntimeError(
                "Cannot compact a lazy RFS2 lineage in coordinator RAM. "
                "Keep immutable RFS2 parent segments; a streaming snapshot "
                "compactor is not yet implemented."
            )
        tables = self.snapshot_tables()
        parent = self.revision
        result = repository.commit_snapshot(
            revision,
            tables,
            parent_revision=parent,
            progress=self.progress if progress is None else progress,
            config=self.config,
        )
        self.revision = revision
        self.clear_pending()
        return result


def _sentence_texts(text: str) -> list[str]:
    from hel.observation_worker import iter_paragraph_spans, iter_sentence_spans
    sentences = []
    for paragraph, _, _ in iter_paragraph_spans(text):
        for sentence, _, _ in iter_sentence_spans(paragraph):
            sentences.append(sentence)
    return sentences


__all__ = ["Unit", "HELDynamicGraphState"]
