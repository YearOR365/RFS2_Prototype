"""Versioned HEL semantic graph primitives.

This is a logical cognition-layer contract. It does not interpret meaning,
execute graph-supplied code, or change any RFS2 wire format.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from typing import Any

GRAPH_FORMAT = "HEL-SEMANTIC-GRAPH"
GRAPH_SCHEMA_VERSION = 1

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_LIFECYCLE_STATES = frozenset(
    {"candidate", "active", "dormant", "archived", "superseded", "tombstoned"}
)
_RELATION_POLARITIES = frozenset({"supports", "contradicts"})


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_id(value: Any, name: str) -> str:
    return _require_text(value, name)


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _require_timestamp(value: Any, name: str) -> str:
    _require_text(value, name)
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include an explicit timezone")
    return value


def _require_language(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _LANGUAGE_RE.fullmatch(value):
        raise ValueError(f"{name} must be a BCP-47-like language tag")
    return value.lower()


def _require_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _string_tuple(value: Any, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of strings")
    result = tuple(_require_text(item, name) for item in value)
    if not allow_empty and not result:
        raise ValueError(f"{name} must contain at least one item")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _datetime_value(value: str) -> datetime:
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)


@dataclass(frozen=True, slots=True)
class Evidence:
    """Immutable pointer to a byte range in an immutable source object."""

    evidence_id: str
    source_id: str
    source_sha256: str
    source_byte_count: int
    byte_start: int
    byte_end: int
    language: str
    observed_at: str

    def __post_init__(self) -> None:
        _require_id(self.evidence_id, "evidence_id")
        _require_id(self.source_id, "source_id")
        _require_sha256(self.source_sha256, "source_sha256")
        size = _require_nonnegative_int(self.source_byte_count, "source_byte_count")
        start = _require_nonnegative_int(self.byte_start, "byte_start")
        end = _require_nonnegative_int(self.byte_end, "byte_end")
        if end <= start or end > size:
            raise ValueError("Evidence byte range must be non-empty and inside source_byte_count")
        object.__setattr__(self, "language", _require_language(self.language, "language"))
        _require_timestamp(self.observed_at, "observed_at")


@dataclass(frozen=True, slots=True)
class SurfaceForm:
    """One observed language form; multiple forms never auto-merge concepts."""

    form: str
    language: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text(self.form, "surface form")
        object.__setattr__(self, "language", _require_language(self.language, "surface language"))
        object.__setattr__(
            self,
            "evidence_ids",
            _string_tuple(self.evidence_ids, "surface evidence_ids"),
        )


@dataclass(frozen=True, slots=True)
class Concept:
    concept_id: str
    kind: str
    evidence_ids: tuple[str, ...]
    surface_forms: tuple[SurfaceForm, ...] = ()
    lifecycle: str = "candidate"

    def __post_init__(self) -> None:
        _require_id(self.concept_id, "concept_id")
        _require_text(self.kind, "concept kind")
        object.__setattr__(
            self, "evidence_ids", _string_tuple(self.evidence_ids, "concept evidence_ids")
        )
        if not isinstance(self.surface_forms, (tuple, list)) or any(
            not isinstance(item, SurfaceForm) for item in self.surface_forms
        ):
            raise ValueError("surface_forms must contain SurfaceForm records")
        forms = tuple(self.surface_forms)
        identities = [(item.language, item.form) for item in forms]
        if len(set(identities)) != len(identities):
            raise ValueError("A concept cannot contain duplicate language/form pairs")
        object.__setattr__(self, "surface_forms", forms)
        if self.lifecycle not in _LIFECYCLE_STATES:
            raise ValueError(f"Unsupported concept lifecycle state: {self.lifecycle!r}")


@dataclass(frozen=True, slots=True)
class EpisodeRole:
    role: str
    concept_id: str

    def __post_init__(self) -> None:
        _require_text(self.role, "episode role")
        _require_id(self.concept_id, "episode role concept_id")


@dataclass(frozen=True, slots=True)
class Episode:
    """A specific observation/event plus task and discourse context."""

    episode_id: str
    evidence_ids: tuple[str, ...]
    observed_at: str
    task: str | None = None
    focus_concept_ids: tuple[str, ...] = ()
    participant_roles: tuple[EpisodeRole, ...] = ()
    previous_episode_ids: tuple[str, ...] = ()
    discourse_context: str | None = None
    constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.episode_id, "episode_id")
        object.__setattr__(
            self, "evidence_ids", _string_tuple(self.evidence_ids, "episode evidence_ids")
        )
        _require_timestamp(self.observed_at, "episode observed_at")
        if self.task is not None:
            _require_text(self.task, "episode task")
        if self.discourse_context is not None:
            _require_text(self.discourse_context, "episode discourse_context")
        object.__setattr__(
            self,
            "focus_concept_ids",
            _string_tuple(self.focus_concept_ids, "focus_concept_ids", allow_empty=True),
        )
        object.__setattr__(
            self,
            "previous_episode_ids",
            _string_tuple(self.previous_episode_ids, "previous_episode_ids", allow_empty=True),
        )
        object.__setattr__(
            self,
            "constraints",
            _string_tuple(self.constraints, "episode constraints", allow_empty=True),
        )
        if not isinstance(self.participant_roles, (tuple, list)) or any(
            not isinstance(item, EpisodeRole) for item in self.participant_roles
        ):
            raise ValueError("participant_roles must contain EpisodeRole records")
        object.__setattr__(self, "participant_roles", tuple(self.participant_roles))


@dataclass(frozen=True, slots=True)
class Relation:
    relation_id: str
    subject_concept_id: str
    predicate: str
    object_concept_id: str
    evidence_ids: tuple[str, ...]
    polarity: str = "supports"
    confidence: float = 1.0
    episode_id: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.relation_id, "relation_id")
        _require_id(self.subject_concept_id, "subject_concept_id")
        _require_text(self.predicate, "relation predicate")
        _require_id(self.object_concept_id, "object_concept_id")
        if self.subject_concept_id == self.object_concept_id:
            raise ValueError("Self-relations are not accepted in semantic graph v1")
        object.__setattr__(
            self, "evidence_ids", _string_tuple(self.evidence_ids, "relation evidence_ids")
        )
        if self.polarity not in _RELATION_POLARITIES:
            raise ValueError(f"Unsupported relation polarity: {self.polarity!r}")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("relation confidence must be numeric")
        value = float(self.confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("relation confidence must be finite and between 0 and 1")
        object.__setattr__(self, "confidence", value)
        if self.episode_id is not None:
            _require_id(self.episode_id, "relation episode_id")
        if self.valid_from is not None:
            _require_timestamp(self.valid_from, "relation valid_from")
        if self.valid_to is not None:
            _require_timestamp(self.valid_to, "relation valid_to")
        if self.valid_from is not None and self.valid_to is not None:
            if _datetime_value(self.valid_to) <= _datetime_value(self.valid_from):
                raise ValueError("relation valid_to must be later than valid_from")


@dataclass(frozen=True, slots=True)
class MutationCandidate:
    candidate_id: str
    base_revision: int
    proposed_at: str
    rationale: str
    evidence: tuple[Evidence, ...] = ()
    concepts: tuple[Concept, ...] = ()
    episodes: tuple[Episode, ...] = ()
    relations: tuple[Relation, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.candidate_id, "candidate_id")
        _require_nonnegative_int(self.base_revision, "candidate base_revision")
        _require_timestamp(self.proposed_at, "candidate proposed_at")
        _require_text(self.rationale, "candidate rationale")
        for field_name, expected_type in (
            ("evidence", Evidence),
            ("concepts", Concept),
            ("episodes", Episode),
            ("relations", Relation),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, (tuple, list)) or any(
                not isinstance(item, expected_type) for item in value
            ):
                raise ValueError(f"candidate {field_name} has invalid record types")
            object.__setattr__(self, field_name, tuple(value))


@dataclass(frozen=True, slots=True)
class MutationApproval:
    """External gate attestation; the semantic evaluator itself is not part of v1."""

    candidate_id: str
    approved: bool
    approved_by: str
    decided_at: str
    validation_report_sha256: str
    validation_dataset_sha256: str
    rationale: str

    def __post_init__(self) -> None:
        _require_id(self.candidate_id, "approval candidate_id")
        if not isinstance(self.approved, bool):
            raise ValueError("approval approved field must be boolean")
        _require_text(self.approved_by, "approval approved_by")
        _require_timestamp(self.decided_at, "approval decided_at")
        _require_sha256(self.validation_report_sha256, "validation_report_sha256")
        _require_sha256(self.validation_dataset_sha256, "validation_dataset_sha256")
        _require_text(self.rationale, "approval rationale")


@dataclass(frozen=True, slots=True)
class MutationRecord:
    candidate_id: str
    from_revision: int
    to_revision: int
    approved_by: str
    decided_at: str
    validation_report_sha256: str
    validation_dataset_sha256: str
    rationale: str

    def __post_init__(self) -> None:
        _require_id(self.candidate_id, "mutation candidate_id")
        _require_nonnegative_int(self.from_revision, "mutation from_revision")
        _require_nonnegative_int(self.to_revision, "mutation to_revision")
        if self.to_revision != self.from_revision + 1:
            raise ValueError("mutation revisions must advance by exactly one")
        _require_text(self.approved_by, "mutation approved_by")
        _require_timestamp(self.decided_at, "mutation decided_at")
        _require_sha256(self.validation_report_sha256, "validation_report_sha256")
        _require_sha256(self.validation_dataset_sha256, "validation_dataset_sha256")
        _require_text(self.rationale, "mutation rationale")


@dataclass(frozen=True, slots=True)
class SemanticGraph:
    graph_id: str
    revision: int
    parent_revision: int | None
    created_at: str
    updated_at: str
    evidence: tuple[Evidence, ...] = ()
    concepts: tuple[Concept, ...] = ()
    episodes: tuple[Episode, ...] = ()
    relations: tuple[Relation, ...] = ()
    mutation_log: tuple[MutationRecord, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.graph_id, "graph_id")
        _require_nonnegative_int(self.revision, "graph revision")
        if self.revision == 0:
            if self.parent_revision is not None:
                raise ValueError("revision zero must not have a parent_revision")
        elif self.parent_revision != self.revision - 1:
            raise ValueError("parent_revision must be the immediately preceding revision")
        _require_timestamp(self.created_at, "graph created_at")
        _require_timestamp(self.updated_at, "graph updated_at")
        for field_name, expected_type in (
            ("evidence", Evidence),
            ("concepts", Concept),
            ("episodes", Episode),
            ("relations", Relation),
            ("mutation_log", MutationRecord),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, (tuple, list)) or any(
                not isinstance(item, expected_type) for item in value
            ):
                raise ValueError(f"graph {field_name} has invalid record types")
            object.__setattr__(self, field_name, tuple(value))


@dataclass(frozen=True, slots=True)
class SurfaceMatch:
    """One exact lexical candidate with its own concept identity and evidence."""

    concept_id: str
    kind: str
    lifecycle: str
    matching_forms: tuple[SurfaceForm, ...]
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SurfaceLookup:
    """Read-only candidate list; contextual hints never remove other candidates."""

    query_form: str
    language: str
    candidates: tuple[SurfaceMatch, ...]
    context_episode_id: str | None = None
    contextual_concept_ids: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        if not self.candidates:
            return "not_found"
        return "unique" if len(self.candidates) == 1 else "ambiguous"

    @property
    def context_status(self) -> str:
        if self.context_episode_id is None:
            return "not_provided"
        if not self.contextual_concept_ids:
            return "no_explicit_candidate_match"
        if len(self.contextual_concept_ids) == 1:
            return "single_candidate_hint"
        return "multiple_candidate_hints"


@dataclass(frozen=True, slots=True)
class EvidenceInspection:
    """Exact source evidence; excerpt_bytes is present only after full-source verification."""

    evidence_id: str
    source_id: str
    source_sha256: str
    byte_start: int
    byte_end: int
    language: str
    status: str
    excerpt_bytes: bytes | None

    def __post_init__(self) -> None:
        if self.status not in {"verified", "source_unavailable"}:
            raise ValueError("Unsupported evidence inspection status")
        if self.status == "verified" and not isinstance(self.excerpt_bytes, bytes):
            raise ValueError("Verified evidence must include exact excerpt bytes")
        if self.status == "source_unavailable" and self.excerpt_bytes is not None:
            raise ValueError("Unavailable evidence must not include excerpt bytes")


@dataclass(frozen=True, slots=True)
class RelationInspection:
    """A direct relation anchored to the requested context episode."""

    relation: Relation
    evidence: tuple[EvidenceInspection, ...]


@dataclass(frozen=True, slots=True)
class SurfaceCandidateInspection:
    match: SurfaceMatch
    evidence: tuple[EvidenceInspection, ...]
    relations: tuple[RelationInspection, ...]


@dataclass(frozen=True, slots=True)
class SurfaceContextInspection:
    episode: Episode
    evidence: tuple[EvidenceInspection, ...]


@dataclass(frozen=True, slots=True)
class SurfaceInspection:
    graph_id: str
    graph_revision: int
    lookup: SurfaceLookup
    candidates: tuple[SurfaceCandidateInspection, ...]
    context: SurfaceContextInspection | None
    related_contexts: tuple[SurfaceContextInspection, ...] = ()


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    """Conservative assessment; this API never selects a semantic concept."""

    decision: str
    reason_codes: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    selected_concept_id: str | None = None
    unverified_evidence_ids: tuple[str, ...] = ()
    conflicting_relation_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.decision not in {"abstain", "review_required"}:
            raise ValueError("decision must be abstain or review_required")
        if self.selected_concept_id is not None:
            raise ValueError("The v1 ambiguity evaluator must never select a concept")


def lookup_surface_candidates(
    graph: SemanticGraph,
    form: str,
    language: str,
    *,
    context_episode_id: str | None = None,
) -> SurfaceLookup:
    """Return all exact lexical candidates and a separate explicit context hint.

    Unicode NFC + casefold normalizes surface matching. Context comes only from
    an Episode's declared focus/participant roles. It annotates candidates but
    never filters them or claims that one meaning is correct.
    """
    validate_graph(graph)
    query_form = _require_text(form, "surface query")
    query_language = _require_language(language, "surface query language")
    normalized_query = unicodedata.normalize("NFC", query_form).casefold()

    context_concepts: set[str] = set()
    if context_episode_id is not None:
        _require_id(context_episode_id, "context_episode_id")
        episode = next(
            (item for item in graph.episodes if item.episode_id == context_episode_id),
            None,
        )
        if episode is None:
            raise ValueError(f"Unknown context episode: {context_episode_id}")
        context_concepts.update(episode.focus_concept_ids)
        context_concepts.update(role.concept_id for role in episode.participant_roles)

    matches: list[SurfaceMatch] = []
    contextual: list[str] = []
    for concept in graph.concepts:
        matching_forms = tuple(
            surface
            for surface in concept.surface_forms
            if surface.language == query_language
            and unicodedata.normalize("NFC", surface.form).casefold() == normalized_query
        )
        if not matching_forms:
            continue
        evidence_ids = tuple(
            sorted({evidence_id for item in matching_forms for evidence_id in item.evidence_ids})
        )
        matches.append(
            SurfaceMatch(
                concept_id=concept.concept_id,
                kind=concept.kind,
                lifecycle=concept.lifecycle,
                matching_forms=matching_forms,
                evidence_ids=evidence_ids,
            )
        )
        if concept.concept_id in context_concepts:
            contextual.append(concept.concept_id)

    matches.sort(key=lambda item: item.concept_id)
    return SurfaceLookup(
        query_form=query_form,
        language=query_language,
        candidates=tuple(matches),
        context_episode_id=context_episode_id,
        contextual_concept_ids=tuple(sorted(contextual)),
    )


def inspect_surface_candidates(
    graph: SemanticGraph,
    lookup: SurfaceLookup,
    *,
    source_bytes_by_id: Mapping[str, bytes] | None = None,
    related_context_episode_ids: tuple[str, ...] = (),
) -> SurfaceInspection:
    """Inspect candidate evidence across explicitly selected Episodes.

    The lookup's Episode remains the primary context. Additional Episodes must
    be named by the caller; previous_episode_ids and graph traversal are never
    followed automatically. Every supplied source is verified as a complete
    immutable byte stream before an excerpt is returned.
    """
    validate_graph(graph)
    if not isinstance(lookup, SurfaceLookup):
        raise TypeError("lookup must be a SurfaceLookup")
    if source_bytes_by_id is not None and not isinstance(source_bytes_by_id, Mapping):
        raise TypeError("source_bytes_by_id must be a mapping of source IDs to bytes")
    if not isinstance(related_context_episode_ids, (tuple, list)):
        raise TypeError("related_context_episode_ids must be a sequence of Episode IDs")

    selected_episode_ids: list[str] = []
    if lookup.context_episode_id is not None:
        selected_episode_ids.append(lookup.context_episode_id)
    for episode_id in related_context_episode_ids:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("related context Episode IDs must be non-empty strings")
        if episode_id in selected_episode_ids:
            raise ValueError("context Episode IDs must not contain duplicates")
        selected_episode_ids.append(episode_id)

    expected = lookup_surface_candidates(
        graph,
        lookup.query_form,
        lookup.language,
        context_episode_id=lookup.context_episode_id,
    )
    if lookup != expected:
        raise ValueError("lookup does not match the current graph candidate set")

    episodes_by_id = {item.episode_id: item for item in graph.episodes}
    selected_episodes: list[Episode] = []
    for episode_id in selected_episode_ids:
        episode = episodes_by_id.get(episode_id)
        if episode is None:
            raise ValueError(f"Unknown context episode: {episode_id}")
        selected_episodes.append(episode)

    evidence_by_id = {item.evidence_id: item for item in graph.evidence}
    evidence_cache: dict[str, EvidenceInspection] = {}

    def inspect_evidence_ids(evidence_ids: tuple[str, ...]) -> tuple[EvidenceInspection, ...]:
        inspected: list[EvidenceInspection] = []
        for evidence_id in sorted(set(evidence_ids)):
            cached = evidence_cache.get(evidence_id)
            if cached is not None:
                inspected.append(cached)
                continue
            evidence = evidence_by_id[evidence_id]
            source_bytes = (
                None
                if source_bytes_by_id is None
                else source_bytes_by_id.get(evidence.source_id)
            )
            if source_bytes is None:
                item = EvidenceInspection(
                    evidence_id=evidence.evidence_id,
                    source_id=evidence.source_id,
                    source_sha256=evidence.source_sha256,
                    byte_start=evidence.byte_start,
                    byte_end=evidence.byte_end,
                    language=evidence.language,
                    status="source_unavailable",
                    excerpt_bytes=None,
                )
            else:
                excerpt = verify_evidence_source(evidence, source_bytes)
                item = EvidenceInspection(
                    evidence_id=evidence.evidence_id,
                    source_id=evidence.source_id,
                    source_sha256=evidence.source_sha256,
                    byte_start=evidence.byte_start,
                    byte_end=evidence.byte_end,
                    language=evidence.language,
                    status="verified",
                    excerpt_bytes=excerpt,
                )
            evidence_cache[evidence_id] = item
            inspected.append(item)
        return tuple(inspected)

    context_inspections = tuple(
        SurfaceContextInspection(
            episode=episode,
            evidence=inspect_evidence_ids(episode.evidence_ids),
        )
        for episode in selected_episodes
    )
    if lookup.context_episode_id is None:
        primary_context = None
        related_contexts = context_inspections
    else:
        primary_context = context_inspections[0] if context_inspections else None
        related_contexts = context_inspections[1:]

    selected_episode_id_set = set(selected_episode_ids)
    candidate_inspections: list[SurfaceCandidateInspection] = []
    for match in lookup.candidates:
        direct_relations = tuple(
            sorted(
                (
                    relation
                    for relation in graph.relations
                    if relation.episode_id in selected_episode_id_set
                    and match.concept_id
                    in (relation.subject_concept_id, relation.object_concept_id)
                ),
                key=lambda relation: (relation.episode_id or "", relation.relation_id),
            )
        )
        relation_inspections = tuple(
            RelationInspection(
                relation=relation,
                evidence=inspect_evidence_ids(relation.evidence_ids),
            )
            for relation in direct_relations
        )
        candidate_inspections.append(
            SurfaceCandidateInspection(
                match=match,
                evidence=inspect_evidence_ids(match.evidence_ids),
                relations=relation_inspections,
            )
        )

    return SurfaceInspection(
        graph_id=graph.graph_id,
        graph_revision=graph.revision,
        lookup=lookup,
        candidates=tuple(candidate_inspections),
        context=primary_context,
        related_contexts=related_contexts,
    )


def evaluate_surface_ambiguity(inspection: SurfaceInspection) -> AbstentionDecision:
    """Apply a deterministic abstention gate without ranking or selecting concepts.

    A single exact lexical match is still only sent for external review. Multiple
    matches, unavailable evidence, or contradictory context relations cause
    abstention. Explicit context hints annotate the result but never resolve it.
    """
    if not isinstance(inspection, SurfaceInspection):
        raise TypeError("inspection must be a SurfaceInspection")

    candidate_ids = tuple(item.match.concept_id for item in inspection.candidates)
    all_evidence: list[EvidenceInspection] = []
    relations_by_id: dict[str, Relation] = {}
    for candidate in inspection.candidates:
        all_evidence.extend(candidate.evidence)
        for relation_inspection in candidate.relations:
            all_evidence.extend(relation_inspection.evidence)
            relations_by_id[relation_inspection.relation.relation_id] = (
                relation_inspection.relation
            )
    contexts = (
        ((inspection.context,) if inspection.context is not None else ())
        + inspection.related_contexts
    )
    for context in contexts:
        all_evidence.extend(context.evidence)

    unverified_ids = tuple(
        sorted(
            {
                item.evidence_id
                for item in all_evidence
                if item.status != "verified"
            }
        )
    )

    polarities: dict[tuple[str, str, str], dict[str, set[str]]] = {}
    for relation in relations_by_id.values():
        key = (
            relation.subject_concept_id,
            relation.predicate,
            relation.object_concept_id,
        )
        polarities.setdefault(key, {}).setdefault(relation.polarity, set()).add(
            relation.relation_id
        )
    conflicting_ids: set[str] = set()
    for polarity_ids in polarities.values():
        if "supports" in polarity_ids and "contradicts" in polarity_ids:
            conflicting_ids.update(polarity_ids["supports"])
            conflicting_ids.update(polarity_ids["contradicts"])

    reasons: list[str] = []
    if not candidate_ids:
        reasons.append("no_lexical_candidates")
    if unverified_ids:
        reasons.append("evidence_not_verified")
    if len(candidate_ids) > 1:
        if len(inspection.lookup.contextual_concept_ids) == 0:
            reasons.append("multiple_lexical_candidates")
        elif len(inspection.lookup.contextual_concept_ids) == 1:
            reasons.append("context_hint_is_not_resolution")
        else:
            reasons.append("multiple_context_hints")
    if conflicting_ids:
        reasons.append("contradictory_context_relations")

    if (
        len(candidate_ids) == 1
        and not unverified_ids
        and not conflicting_ids
    ):
        decision = "review_required"
        reasons.append("single_lexical_match_requires_external_semantic_validation")
    else:
        decision = "abstain"

    return AbstentionDecision(
        decision=decision,
        reason_codes=tuple(reasons),
        candidate_ids=candidate_ids,
        selected_concept_id=None,
        unverified_evidence_ids=unverified_ids,
        conflicting_relation_ids=tuple(sorted(conflicting_ids)),
    )


def create_empty_graph(graph_id: str, created_at: str) -> SemanticGraph:
    graph = SemanticGraph(
        graph_id=graph_id,
        revision=0,
        parent_revision=None,
        created_at=created_at,
        updated_at=created_at,
    )
    validate_graph(graph)
    return graph


def verify_evidence_source(evidence: Evidence, source_bytes: bytes) -> bytes:
    """Verify immutable source identity and return the exact recorded byte range."""
    if not isinstance(source_bytes, bytes):
        raise TypeError("source_bytes must be bytes")
    if len(source_bytes) != evidence.source_byte_count:
        raise ValueError("Evidence source byte count mismatch")
    if hashlib.sha256(source_bytes).hexdigest() != evidence.source_sha256:
        raise ValueError("Evidence source SHA-256 mismatch")
    if evidence.byte_end > len(source_bytes):
        raise ValueError("Evidence byte range is outside supplied source")
    return source_bytes[evidence.byte_start:evidence.byte_end]


def validate_graph(graph: SemanticGraph) -> None:
    if not isinstance(graph, SemanticGraph):
        raise TypeError("graph must be a SemanticGraph")

    evidence = {item.evidence_id: item for item in graph.evidence}
    concepts = {item.concept_id: item for item in graph.concepts}
    episodes = {item.episode_id: item for item in graph.episodes}
    relations = {item.relation_id: item for item in graph.relations}
    if len(evidence) != len(graph.evidence):
        raise ValueError("Duplicate evidence_id in graph")
    if len(concepts) != len(graph.concepts):
        raise ValueError("Duplicate concept_id in graph")
    if len(episodes) != len(graph.episodes):
        raise ValueError("Duplicate episode_id in graph")
    if len(relations) != len(graph.relations):
        raise ValueError("Duplicate relation_id in graph")

    for concept in graph.concepts:
        missing = set(concept.evidence_ids) - evidence.keys()
        if missing:
            raise ValueError(f"Concept {concept.concept_id} references missing evidence")
        for surface in concept.surface_forms:
            if not set(surface.evidence_ids) <= set(concept.evidence_ids):
                raise ValueError(
                    f"Surface form on {concept.concept_id} references evidence "
                    "not attached to the concept"
                )

    for episode in graph.episodes:
        if set(episode.evidence_ids) - evidence.keys():
            raise ValueError(f"Episode {episode.episode_id} references missing evidence")
        if set(episode.focus_concept_ids) - concepts.keys():
            raise ValueError(f"Episode {episode.episode_id} references missing focus concepts")
        if set(episode.previous_episode_ids) - episodes.keys():
            raise ValueError(f"Episode {episode.episode_id} references missing prior episodes")
        if episode.episode_id in episode.previous_episode_ids:
            raise ValueError("An episode cannot be its own predecessor")
        if any(role.concept_id not in concepts for role in episode.participant_roles):
            raise ValueError(f"Episode {episode.episode_id} has an unknown participant concept")

    for relation in graph.relations:
        if relation.subject_concept_id not in concepts or relation.object_concept_id not in concepts:
            raise ValueError(f"Relation {relation.relation_id} references a missing concept")
        if set(relation.evidence_ids) - evidence.keys():
            raise ValueError(f"Relation {relation.relation_id} references missing evidence")
        if relation.episode_id is not None and relation.episode_id not in episodes:
            raise ValueError(f"Relation {relation.relation_id} references a missing episode")

    if len(graph.mutation_log) != graph.revision:
        raise ValueError("Mutation log length must equal the graph revision")
    candidates: set[str] = set()
    for expected_revision, mutation in enumerate(graph.mutation_log):
        if mutation.from_revision != expected_revision or mutation.to_revision != expected_revision + 1:
            raise ValueError("Mutation log revisions are not a contiguous history")
        if mutation.candidate_id in candidates:
            raise ValueError("Duplicate candidate_id in mutation log")
        candidates.add(mutation.candidate_id)


def commit_candidate(
    graph: SemanticGraph,
    candidate: MutationCandidate,
    approval: MutationApproval,
) -> SemanticGraph:
    """Append a reviewed candidate as a new immutable graph revision.

    This function enforces structure and approval provenance. It does not implement
    semantic evaluation, MDL scoring, reasoning, or an independent Critic.
    """
    validate_graph(graph)
    if not isinstance(candidate, MutationCandidate) or not isinstance(approval, MutationApproval):
        raise TypeError("candidate and approval must use their typed records")
    if candidate.base_revision != graph.revision:
        raise ValueError("Candidate was proposed against a stale graph revision")
    if approval.candidate_id != candidate.candidate_id:
        raise ValueError("Approval candidate_id does not match the candidate")
    if not approval.approved:
        raise ValueError("Rejected candidate cannot be committed")
    if not any((candidate.evidence, candidate.concepts, candidate.episodes, candidate.relations)):
        raise ValueError("Candidate contains no graph additions")
    if _datetime_value(approval.decided_at) < _datetime_value(candidate.proposed_at):
        raise ValueError("Approval time cannot precede candidate proposal time")
    if any(item.candidate_id == candidate.candidate_id for item in graph.mutation_log):
        raise ValueError("Candidate has already been committed")

    def unique_new_ids(existing: set[str], values: tuple[Any, ...], attr: str, label: str) -> None:
        new_ids = [getattr(item, attr) for item in values]
        if len(new_ids) != len(set(new_ids)) or existing.intersection(new_ids):
            raise ValueError(f"Candidate contains duplicate or existing {label}")

    unique_new_ids({x.evidence_id for x in graph.evidence}, candidate.evidence, "evidence_id", "evidence IDs")
    unique_new_ids({x.concept_id for x in graph.concepts}, candidate.concepts, "concept_id", "concept IDs")
    unique_new_ids({x.episode_id for x in graph.episodes}, candidate.episodes, "episode_id", "episode IDs")
    unique_new_ids({x.relation_id for x in graph.relations}, candidate.relations, "relation_id", "relation IDs")

    mutation = MutationRecord(
        candidate_id=candidate.candidate_id,
        from_revision=graph.revision,
        to_revision=graph.revision + 1,
        approved_by=approval.approved_by,
        decided_at=approval.decided_at,
        validation_report_sha256=approval.validation_report_sha256,
        validation_dataset_sha256=approval.validation_dataset_sha256,
        rationale=approval.rationale,
    )
    updated = SemanticGraph(
        graph_id=graph.graph_id,
        revision=graph.revision + 1,
        parent_revision=graph.revision,
        created_at=graph.created_at,
        updated_at=approval.decided_at,
        evidence=graph.evidence + candidate.evidence,
        concepts=graph.concepts + candidate.concepts,
        episodes=graph.episodes + candidate.episodes,
        relations=graph.relations + candidate.relations,
        mutation_log=graph.mutation_log + (mutation,),
    )
    validate_graph(updated)
    return updated


def serialize_graph(graph: SemanticGraph) -> bytes:
    validate_graph(graph)
    payload = {
        "format": GRAPH_FORMAT,
        "schema_version": GRAPH_SCHEMA_VERSION,
        "graph": asdict(graph),
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _expect_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} has missing or unknown fields")
    return value


def _construct(cls: type[Any], value: Any) -> Any:
    expected = {item.name for item in fields(cls)}
    return cls(**_expect_keys(value, expected, cls.__name__))


def deserialize_graph(payload: bytes) -> SemanticGraph:
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    try:
        root = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Semantic graph payload is not valid UTF-8 JSON") from exc
    root = _expect_keys(root, {"format", "schema_version", "graph"}, "semantic graph envelope")
    if root["format"] != GRAPH_FORMAT:
        raise ValueError("Unsupported semantic graph format")
    if root["schema_version"] != GRAPH_SCHEMA_VERSION:
        raise ValueError(f"Unsupported semantic graph schema version: {root['schema_version']}")

    raw_graph = _expect_keys(
        root["graph"],
        {item.name for item in fields(SemanticGraph)},
        "SemanticGraph",
    )
    evidence = tuple(_construct(Evidence, item) for item in raw_graph["evidence"])
    concepts = []
    for item in raw_graph["concepts"]:
        item = _expect_keys(item, {field.name for field in fields(Concept)}, "Concept")
        forms = tuple(_construct(SurfaceForm, form) for form in item["surface_forms"])
        concepts.append(Concept(
            concept_id=item["concept_id"],
            kind=item["kind"],
            evidence_ids=tuple(item["evidence_ids"]),
            surface_forms=forms,
            lifecycle=item["lifecycle"],
        ))
    episodes = []
    for item in raw_graph["episodes"]:
        item = _expect_keys(item, {field.name for field in fields(Episode)}, "Episode")
        roles = tuple(_construct(EpisodeRole, role) for role in item["participant_roles"])
        episodes.append(Episode(
            episode_id=item["episode_id"],
            evidence_ids=tuple(item["evidence_ids"]),
            observed_at=item["observed_at"],
            task=item["task"],
            focus_concept_ids=tuple(item["focus_concept_ids"]),
            participant_roles=roles,
            previous_episode_ids=tuple(item["previous_episode_ids"]),
            discourse_context=item["discourse_context"],
            constraints=tuple(item["constraints"]),
        ))
    relations = tuple(_construct(Relation, item) for item in raw_graph["relations"])
    mutations = tuple(_construct(MutationRecord, item) for item in raw_graph["mutation_log"])
    graph = SemanticGraph(
        graph_id=raw_graph["graph_id"],
        revision=raw_graph["revision"],
        parent_revision=raw_graph["parent_revision"],
        created_at=raw_graph["created_at"],
        updated_at=raw_graph["updated_at"],
        evidence=evidence,
        concepts=tuple(concepts),
        episodes=tuple(episodes),
        relations=relations,
        mutation_log=mutations,
    )
    validate_graph(graph)
    if serialize_graph(graph) != payload:
        raise ValueError("Semantic graph payload is not canonical JSON")
    return graph


def graph_sha256(graph: SemanticGraph) -> str:
    return hashlib.sha256(serialize_graph(graph)).hexdigest()
