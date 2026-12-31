from __future__ import annotations

import hashlib

import pytest

from hel.semantic_memory import (
    Concept,
    Episode,
    EpisodeRole,
    Evidence,
    MutationApproval,
    MutationCandidate,
    Relation,
    SemanticGraph,
    SurfaceForm,
    evaluate_surface_ambiguity,
    inspect_surface_candidates,
    lookup_surface_candidates,
    commit_candidate,
    create_empty_graph,
    deserialize_graph,
    serialize_graph,
    validate_graph,
    verify_evidence_source,
)
from hel.semantic_rfs2 import load_semantic_graph, save_semantic_graph
from hel.semantic_evaluation import SemanticEvaluationCase, evaluate_semantic_cases, load_evaluation_corpus


TIME_1 = "2026-12-31T10:00:00+00:00"
TIME_2 = "2026-12-31T10:01:00+00:00"


def _evidence(evidence_id: str, source_id: str, raw: bytes, language: str) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        source_id=source_id,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_byte_count=len(raw),
        byte_start=0,
        byte_end=len(raw),
        language=language,
        observed_at=TIME_1,
    )


def _committed_graph() -> SemanticGraph:
    graph = create_empty_graph("memory-test", TIME_1)
    raw_dog_en = b"dog"
    raw_dog_ru = "собака".encode("utf-8")
    raw_animal_en = b"animal"
    evidence = (
        _evidence("ev-dog-en", "doc-en-1", raw_dog_en, "en"),
        _evidence("ev-dog-ru", "doc-ru-1", raw_dog_ru, "ru"),
        _evidence("ev-animal-en", "doc-en-2", raw_animal_en, "en"),
    )
    dog = Concept(
        concept_id="concept-dog",
        kind="entity",
        evidence_ids=("ev-dog-en", "ev-dog-ru"),
        surface_forms=(
            SurfaceForm("dog", "en", ("ev-dog-en",)),
            SurfaceForm("собака", "ru", ("ev-dog-ru",)),
        ),
        lifecycle="active",
    )
    animal = Concept(
        concept_id="concept-animal",
        kind="class",
        evidence_ids=("ev-animal-en",),
        surface_forms=(SurfaceForm("animal", "en", ("ev-animal-en",)),),
        lifecycle="active",
    )
    episode = Episode(
        episode_id="episode-1",
        evidence_ids=("ev-dog-en", "ev-dog-ru", "ev-animal-en"),
        observed_at=TIME_1,
        task="fact-observation",
        focus_concept_ids=("concept-dog", "concept-animal"),
        participant_roles=(
            EpisodeRole("instance", "concept-dog"),
            EpisodeRole("class", "concept-animal"),
        ),
        discourse_context="An example links a dog to the animal class.",
        constraints=("retain-source-provenance",),
    )
    relation = Relation(
        relation_id="relation-dog-is-animal",
        subject_concept_id="concept-dog",
        predicate="is_a",
        object_concept_id="concept-animal",
        evidence_ids=("ev-dog-en", "ev-animal-en"),
        polarity="supports",
        confidence=0.9,
        episode_id="episode-1",
    )
    candidate = MutationCandidate(
        candidate_id="candidate-1",
        base_revision=0,
        proposed_at=TIME_1,
        rationale="A typed concept and relation extracted from independent source spans.",
        evidence=evidence,
        concepts=(dog, animal),
        episodes=(episode,),
        relations=(relation,),
    )
    approval = MutationApproval(
        candidate_id="candidate-1",
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at=TIME_2,
        validation_report_sha256=hashlib.sha256(b"validation-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"held-out-dataset").hexdigest(),
        rationale="External acceptance evidence is recorded; semantic evaluation remains external.",
    )
    return commit_candidate(graph, candidate, approval)


def test_semantic_graph_keeps_concept_and_surface_forms_separate() -> None:
    graph = _committed_graph()
    dog = next(item for item in graph.concepts if item.concept_id == "concept-dog")

    assert graph.revision == 1
    assert {item.language for item in dog.surface_forms} == {"en", "ru"}
    assert set(dog.evidence_ids) == {"ev-dog-en", "ev-dog-ru"}
    assert len({item.source_id for item in graph.evidence}) == 3
    assert graph.mutation_log[0].validation_dataset_sha256 == hashlib.sha256(
        b"held-out-dataset"
    ).hexdigest()
    validate_graph(graph)


def test_evidence_verification_uses_original_bytes_and_offsets() -> None:
    graph = _committed_graph()
    evidence = next(item for item in graph.evidence if item.evidence_id == "ev-dog-ru")
    raw = "собака".encode("utf-8")

    assert verify_evidence_source(evidence, raw) == raw
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_evidence_source(evidence, b"x" * len(raw))


def test_candidate_rejects_stale_revision_and_missing_approval() -> None:
    graph = _committed_graph()
    candidate = MutationCandidate(
        candidate_id="stale-candidate",
        base_revision=0,
        proposed_at=TIME_2,
        rationale="Stale write must not overwrite a newer graph.",
        evidence=(),
        concepts=(),
        episodes=(),
        relations=(),
    )
    approval = MutationApproval(
        candidate_id="stale-candidate",
        approved=True,
        approved_by="reviewer",
        decided_at=TIME_2,
        validation_report_sha256=hashlib.sha256(b"r").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"d").hexdigest(),
        rationale="Test approval.",
    )
    with pytest.raises(ValueError, match="stale graph revision"):
        commit_candidate(graph, candidate, approval)

    rejected = MutationApproval(
        candidate_id="next-candidate",
        approved=False,
        approved_by="reviewer",
        decided_at=TIME_2,
        validation_report_sha256=hashlib.sha256(b"r").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"d").hexdigest(),
        rationale="Explicit rejection.",
    )
    with pytest.raises(ValueError, match="Rejected candidate"):
        commit_candidate(
            create_empty_graph("empty", TIME_1),
            MutationCandidate(
                candidate_id="next-candidate",
                base_revision=0,
                proposed_at=TIME_1,
                rationale="Rejected additions.",
                evidence=(_evidence("ev", "source", b"x", "en"),),
            ),
            rejected,
        )


def test_ambiguous_surface_forms_and_contradicting_relations_are_preserved() -> None:
    graph = _committed_graph()
    bank_finance = Concept(
        concept_id="concept-bank-finance",
        kind="sense",
        evidence_ids=("ev-bank-finance",),
        surface_forms=(
            SurfaceForm("bank", "en", ("ev-bank-finance",)),
        ),
        lifecycle="candidate",
    )
    bank_river = Concept(
        concept_id="concept-bank-river",
        kind="sense",
        evidence_ids=("ev-bank-river",),
        surface_forms=(
            SurfaceForm("bank", "en", ("ev-bank-river",)),
        ),
        lifecycle="candidate",
    )
    contradiction = Relation(
        relation_id="relation-dog-not-animal",
        subject_concept_id="concept-dog",
        predicate="is_a",
        object_concept_id="concept-animal",
        evidence_ids=("ev-contrary-observation",),
        polarity="contradicts",
        confidence=0.4,
        episode_id="episode-1",
    )
    candidate = MutationCandidate(
        candidate_id="candidate-ambiguity-contradiction",
        base_revision=graph.revision,
        proposed_at="2026-12-31T10:02:00+00:00",
        rationale="Retain two lexical senses and an incompatible evidence-backed relation.",
        evidence=(
            _evidence("ev-bank-finance", "doc-bank-finance", b"financial bank", "en"),
            _evidence("ev-bank-river", "doc-bank-river", b"river bank", "en"),
            _evidence("ev-contrary-observation", "doc-contrary", b"not an animal", "en"),
        ),
        concepts=(bank_finance, bank_river),
        relations=(contradiction,),
    )
    approval = MutationApproval(
        candidate_id=candidate.candidate_id,
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at="2026-12-31T10:03:00+00:00",
        validation_report_sha256=hashlib.sha256(b"ambiguity-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"ambiguity-holdout").hexdigest(),
        rationale="Preserve ambiguity and contradictory evidence for a later resolver.",
    )

    updated = commit_candidate(graph, candidate, approval)
    bank_senses = [
        concept for concept in updated.concepts
        if any(form.form == "bank" and form.language == "en" for form in concept.surface_forms)
    ]
    dog_animal_relations = [
        relation for relation in updated.relations
        if relation.subject_concept_id == "concept-dog"
        and relation.object_concept_id == "concept-animal"
        and relation.predicate == "is_a"
    ]

    assert {concept.concept_id for concept in bank_senses} == {
        "concept-bank-finance",
        "concept-bank-river",
    }
    assert {relation.polarity for relation in dog_animal_relations} == {
        "supports",
        "contradicts",
    }
    assert len(dog_animal_relations) == 2
    assert graph.revision == 1
    assert updated.revision == 2


def test_surface_lookup_returns_all_candidates_and_only_adds_context_hints() -> None:
    graph = _committed_graph()
    candidate = MutationCandidate(
        candidate_id="candidate-bank-context",
        base_revision=graph.revision,
        proposed_at="2026-12-31T10:02:00+00:00",
        rationale="Add two evidence-backed bank senses and an episode with explicit focus.",
        evidence=(
            _evidence("ev-bank-finance", "doc-bank-finance", b"financial bank", "en"),
            _evidence("ev-bank-river", "doc-bank-river", b"river bank", "en"),
        ),
        concepts=(
            Concept(
                concept_id="concept-bank-finance",
                kind="sense",
                evidence_ids=("ev-bank-finance",),
                surface_forms=(SurfaceForm("Bank", "en", ("ev-bank-finance",)),),
            ),
            Concept(
                concept_id="concept-bank-river",
                kind="sense",
                evidence_ids=("ev-bank-river",),
                surface_forms=(SurfaceForm("bank", "en", ("ev-bank-river",)),),
            ),
        ),
        episodes=(
            Episode(
                episode_id="episode-bank-finance",
                evidence_ids=("ev-bank-finance",),
                observed_at="2026-12-31T10:02:00+00:00",
                task="lexical-observation",
                focus_concept_ids=("concept-bank-finance",),
                previous_episode_ids=("episode-1",),
                discourse_context="A finance-related context explicitly focuses on one sense.",
            ),
        ),
    )
    approval = MutationApproval(
        candidate_id=candidate.candidate_id,
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at="2026-12-31T10:03:00+00:00",
        validation_report_sha256=hashlib.sha256(b"surface-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"surface-holdout").hexdigest(),
        rationale="Preserve candidates and attach only an explicit context hint.",
    )
    updated = commit_candidate(graph, candidate, approval)

    all_candidates = lookup_surface_candidates(updated, "BANK", "EN")
    contextual = lookup_surface_candidates(
        updated,
        "bank",
        "en",
        context_episode_id="episode-bank-finance",
    )

    assert all_candidates.status == "ambiguous"
    assert {item.concept_id for item in all_candidates.candidates} == {
        "concept-bank-finance",
        "concept-bank-river",
    }
    assert contextual.status == "ambiguous"
    assert contextual.context_status == "single_candidate_hint"
    assert contextual.contextual_concept_ids == ("concept-bank-finance",)
    assert {item.concept_id for item in contextual.candidates} == {
        "concept-bank-finance",
        "concept-bank-river",
    }
    assert {
        item.evidence_ids[0] for item in contextual.candidates
    } == {"ev-bank-finance", "ev-bank-river"}


def test_surface_lookup_rejects_unknown_context_and_reports_missing_form() -> None:
    graph = _committed_graph()

    missing = lookup_surface_candidates(graph, "unknown", "en")
    assert missing.status == "not_found"
    assert missing.context_status == "not_provided"

    with pytest.raises(ValueError, match="Unknown context episode"):
        lookup_surface_candidates(
            graph,
            "dog",
            "en",
            context_episode_id="missing-episode",
        )



def _ambiguous_bank_context_graph() -> SemanticGraph:
    graph = _committed_graph()
    candidate = MutationCandidate(
        candidate_id="candidate-bank-inspection",
        base_revision=graph.revision,
        proposed_at="2026-12-31T10:02:00+00:00",
        rationale="Attach ambiguous bank senses to exact source evidence and one explicit episode.",
        evidence=(
            _evidence("ev-bank-finance", "doc-bank-finance", b"financial bank", "en"),
            _evidence("ev-bank-river", "doc-bank-river", b"river bank", "en"),
            _evidence("ev-bank-context", "doc-bank-context", b"banking context", "en"),
        ),
        concepts=(
            Concept(
                concept_id="concept-bank-finance",
                kind="sense",
                evidence_ids=("ev-bank-finance",),
                surface_forms=(SurfaceForm("bank", "en", ("ev-bank-finance",)),),
            ),
            Concept(
                concept_id="concept-bank-river",
                kind="sense",
                evidence_ids=("ev-bank-river",),
                surface_forms=(SurfaceForm("bank", "en", ("ev-bank-river",)),),
            ),
        ),
        episodes=(
            Episode(
                episode_id="episode-bank-context",
                evidence_ids=("ev-bank-finance", "ev-bank-context"),
                observed_at="2026-12-31T10:02:00+00:00",
                task="context-inspection",
                focus_concept_ids=("concept-bank-finance",),
                participant_roles=(EpisodeRole("focus", "concept-bank-finance"),),
                previous_episode_ids=("episode-1",),
                discourse_context="An explicit finance context; the other lexical candidate remains present.",
            ),
        ),
        relations=(
            Relation(
                relation_id="relation-bank-finance-dog",
                subject_concept_id="concept-bank-finance",
                predicate="associated_with",
                object_concept_id="concept-dog",
                evidence_ids=("ev-bank-context",),
                polarity="supports",
                confidence=0.8,
                episode_id="episode-bank-context",
            ),
        ),
    )
    approval = MutationApproval(
        candidate_id=candidate.candidate_id,
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at="2026-12-31T10:03:00+00:00",
        validation_report_sha256=hashlib.sha256(b"bank-inspection-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"bank-inspection-holdout").hexdigest(),
        rationale="Preserve explicit evidence and keep the two senses unresolved.",
    )
    return commit_candidate(graph, candidate, approval)


def test_surface_inspection_verifies_exact_spans_and_direct_context_relations() -> None:
    graph = _ambiguous_bank_context_graph()
    lookup = lookup_surface_candidates(
        graph, "BANK", "en", context_episode_id="episode-bank-context"
    )
    sources = {
        "doc-bank-finance": b"financial bank",
        "doc-bank-river": b"river bank",
        "doc-bank-context": b"banking context",
    }

    inspection = inspect_surface_candidates(
        graph, lookup, source_bytes_by_id=sources
    )
    assert inspection.graph_id == graph.graph_id
    assert inspection.graph_revision == graph.revision
    assert len(inspection.candidates) == 2

    by_concept = {item.match.concept_id: item for item in inspection.candidates}
    finance = by_concept["concept-bank-finance"]
    river = by_concept["concept-bank-river"]
    assert finance.evidence[0].status == "verified"
    assert finance.evidence[0].excerpt_bytes == b"financial bank"
    assert river.evidence[0].excerpt_bytes == b"river bank"
    assert len(finance.relations) == 1
    assert finance.relations[0].relation.relation_id == "relation-bank-finance-dog"
    assert finance.relations[0].evidence[0].excerpt_bytes == b"banking context"
    assert river.relations == ()
    assert inspection.context is not None
    assert {item.evidence_id for item in inspection.context.evidence} == {
        "ev-bank-finance",
        "ev-bank-context",
    }

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_surface_candidates(
            graph,
            lookup,
            source_bytes_by_id={
                **sources,
                "doc-bank-finance": b"financiaL bank",
            },
        )


def test_abstention_gate_never_resolves_ambiguous_or_unverified_candidates() -> None:
    graph = _ambiguous_bank_context_graph()
    lookup = lookup_surface_candidates(
        graph, "bank", "en", context_episode_id="episode-bank-context"
    )
    complete = inspect_surface_candidates(
        graph,
        lookup,
        source_bytes_by_id={
            "doc-bank-finance": b"financial bank",
            "doc-bank-river": b"river bank",
            "doc-bank-context": b"banking context",
        },
    )
    decision = evaluate_surface_ambiguity(complete)
    assert decision.decision == "abstain"
    assert decision.selected_concept_id is None
    assert set(decision.candidate_ids) == {
        "concept-bank-finance",
        "concept-bank-river",
    }
    assert "context_hint_is_not_resolution" in decision.reason_codes

    incomplete = inspect_surface_candidates(
        graph, lookup, source_bytes_by_id={"doc-bank-finance": b"financial bank"}
    )
    incomplete_decision = evaluate_surface_ambiguity(incomplete)
    assert incomplete_decision.decision == "abstain"
    assert "evidence_not_verified" in incomplete_decision.reason_codes
    assert set(incomplete_decision.unverified_evidence_ids) >= {
        "ev-bank-river",
        "ev-bank-context",
    }


def test_abstention_gate_requires_review_for_one_verified_candidate() -> None:
    graph = _committed_graph()
    lookup = lookup_surface_candidates(graph, "dog", "en", context_episode_id="episode-1")
    inspection = inspect_surface_candidates(
        graph,
        lookup,
        source_bytes_by_id={
            "doc-en-1": b"dog",
            "doc-ru-1": "собака".encode("utf-8"),
            "doc-en-2": b"animal",
        },
    )
    decision = evaluate_surface_ambiguity(inspection)
    assert decision.decision == "review_required"
    assert decision.selected_concept_id is None
    assert decision.candidate_ids == ("concept-dog",)
    assert decision.reason_codes == (
        "single_lexical_match_requires_external_semantic_validation",
    )


def test_abstention_gate_detects_contradictory_context_relations() -> None:
    graph = _committed_graph()
    candidate = MutationCandidate(
        candidate_id="candidate-dog-contradiction",
        base_revision=graph.revision,
        proposed_at="2026-12-31T10:02:00+00:00",
        rationale="Preserve an opposing observation for the same context relation.",
        evidence=(
            _evidence("ev-dog-contradiction", "doc-dog-contradiction", b"not an animal", "en"),
        ),
        relations=(
            Relation(
                relation_id="relation-dog-is-not-animal",
                subject_concept_id="concept-dog",
                predicate="is_a",
                object_concept_id="concept-animal",
                evidence_ids=("ev-dog-contradiction",),
                polarity="contradicts",
                confidence=0.4,
                episode_id="episode-1",
            ),
        ),
    )
    approval = MutationApproval(
        candidate_id=candidate.candidate_id,
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at="2026-12-31T10:03:00+00:00",
        validation_report_sha256=hashlib.sha256(b"contradiction-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"contradiction-holdout").hexdigest(),
        rationale="Retain both polarities and require abstention.",
    )
    updated = commit_candidate(graph, candidate, approval)
    lookup = lookup_surface_candidates(updated, "dog", "en", context_episode_id="episode-1")
    inspection = inspect_surface_candidates(
        updated,
        lookup,
        source_bytes_by_id={
            "doc-en-1": b"dog",
            "doc-ru-1": "собака".encode("utf-8"),
            "doc-en-2": b"animal",
            "doc-dog-contradiction": b"not an animal",
        },
    )
    decision = evaluate_surface_ambiguity(inspection)
    assert decision.decision == "abstain"
    assert "contradictory_context_relations" in decision.reason_codes
    assert set(decision.conflicting_relation_ids) == {
        "relation-dog-is-animal",
        "relation-dog-is-not-animal",
    }
    assert decision.selected_concept_id is None

def test_graph_rejects_dangling_relations_and_invalid_evidence_spans() -> None:
    graph = _committed_graph()
    broken = Relation(
        relation_id="dangling",
        subject_concept_id="concept-dog",
        predicate="is_a",
        object_concept_id="missing-concept",
        evidence_ids=("ev-dog-en",),
    )
    with pytest.raises(ValueError, match="missing concept"):
        validate_graph(
            SemanticGraph(
                graph_id=graph.graph_id,
                revision=graph.revision,
                parent_revision=graph.parent_revision,
                created_at=graph.created_at,
                updated_at=graph.updated_at,
                evidence=graph.evidence,
                concepts=graph.concepts,
                episodes=graph.episodes,
                relations=graph.relations + (broken,),
                mutation_log=graph.mutation_log,
            )
        )
    with pytest.raises(ValueError, match="byte range"):
        Evidence(
            evidence_id="bad",
            source_id="source",
            source_sha256=hashlib.sha256(b"x").hexdigest(),
            source_byte_count=1,
            byte_start=0,
            byte_end=2,
            language="en",
            observed_at=TIME_1,
        )


def test_graph_json_is_canonical_and_schema_versioned() -> None:
    graph = _committed_graph()
    first = serialize_graph(graph)
    second = serialize_graph(graph)

    assert first == second
    assert deserialize_graph(first) == graph
    with pytest.raises(ValueError, match="schema version"):
        deserialize_graph(first.replace(b'"schema_version":1', b'"schema_version":999'))


def test_semantic_graph_roundtrips_as_opaque_rfs2_u8_payload(tmp_path) -> None:
    graph = _committed_graph()
    target = tmp_path / "semantic-graph.rfs2"

    save_semantic_graph(target, graph)
    restored = load_semantic_graph(target)

    assert restored == graph
    assert restored.revision == 1
    assert restored.evidence == graph.evidence



def _cross_episode_dog_graph() -> tuple[SemanticGraph, dict[str, bytes]]:
    graph = _committed_graph()
    negative = b"dog is not an animal"
    historical = b"an earlier contradictory note"
    candidate = MutationCandidate(
        candidate_id="candidate-cross-episode-relations",
        base_revision=graph.revision,
        proposed_at="2026-12-31T10:02:00+00:00",
        rationale="Add independently sourced context Episodes with competing direct observations.",
        evidence=(
            _evidence("ev-dog-cross-negative", "doc-dog-cross-negative", negative, "en"),
            _evidence("ev-dog-historical", "doc-dog-historical", historical, "en"),
        ),
        episodes=(
            Episode(
                episode_id="episode-dog-cross-negative",
                evidence_ids=("ev-dog-cross-negative",),
                observed_at="2026-12-31T10:02:00+00:00",
                task="cross-context-observation",
                focus_concept_ids=("concept-dog",),
                previous_episode_ids=("episode-1",),
                discourse_context="A later explicitly selected episode records an opposing observation.",
            ),
            Episode(
                episode_id="episode-dog-unselected-history",
                evidence_ids=("ev-dog-historical",),
                observed_at="2026-12-31T10:03:00+00:00",
                task="unselected-history",
                focus_concept_ids=("concept-dog",),
                previous_episode_ids=("episode-dog-cross-negative",),
                discourse_context="This Episode is reachable only through history and must not be traversed.",
            ),
        ),
        relations=(
            Relation(
                relation_id="relation-dog-cross-contradicts",
                subject_concept_id="concept-dog",
                predicate="is_a",
                object_concept_id="concept-animal",
                evidence_ids=("ev-dog-cross-negative",),
                polarity="contradicts",
                confidence=0.6,
                episode_id="episode-dog-cross-negative",
            ),
            Relation(
                relation_id="relation-dog-unselected-contradicts",
                subject_concept_id="concept-dog",
                predicate="is_a",
                object_concept_id="concept-animal",
                evidence_ids=("ev-dog-historical",),
                polarity="contradicts",
                confidence=0.2,
                episode_id="episode-dog-unselected-history",
            ),
        ),
    )
    approval = MutationApproval(
        candidate_id=candidate.candidate_id,
        approved=True,
        approved_by="independent-evaluator-v1",
        decided_at="2026-12-31T10:04:00+00:00",
        validation_report_sha256=hashlib.sha256(b"cross-episode-report").hexdigest(),
        validation_dataset_sha256=hashlib.sha256(b"cross-episode-fixture").hexdigest(),
        rationale="Retain cross-Episode evidence without allowing implicit history traversal.",
    )
    updated = commit_candidate(graph, candidate, approval)
    sources = {
        "doc-en-1": b"dog",
        "doc-ru-1": "собака".encode("utf-8"),
        "doc-en-2": b"animal",
        "doc-dog-cross-negative": negative,
        "doc-dog-historical": historical,
    }
    return updated, sources


def test_surface_inspection_aggregates_only_explicitly_selected_context_episodes() -> None:
    graph, sources = _cross_episode_dog_graph()
    lookup = lookup_surface_candidates(graph, "dog", "en", context_episode_id="episode-1")

    primary_only = inspect_surface_candidates(
        graph, lookup, source_bytes_by_id=sources
    )
    assert primary_only.context is not None
    assert primary_only.related_contexts == ()
    assert [item.relation.relation_id for item in primary_only.candidates[0].relations] == [
        "relation-dog-is-animal"
    ]
    assert evaluate_surface_ambiguity(primary_only).decision == "review_required"

    cross_context = inspect_surface_candidates(
        graph,
        lookup,
        source_bytes_by_id=sources,
        related_context_episode_ids=("episode-dog-cross-negative",),
    )
    assert cross_context.context is not None
    assert cross_context.context.episode.episode_id == "episode-1"
    assert tuple(item.episode.episode_id for item in cross_context.related_contexts) == (
        "episode-dog-cross-negative",
    )
    relation_ids = {
        relation.relation.relation_id
        for candidate in cross_context.candidates
        for relation in candidate.relations
    }
    assert relation_ids == {
        "relation-dog-is-animal",
        "relation-dog-cross-contradicts",
    }
    assert "relation-dog-unselected-contradicts" not in relation_ids
    decision = evaluate_surface_ambiguity(cross_context)
    assert decision.decision == "abstain"
    assert set(decision.conflicting_relation_ids) == {
        "relation-dog-is-animal",
        "relation-dog-cross-contradicts",
    }
    assert decision.candidate_ids == ("concept-dog",)
    assert decision.selected_concept_id is None

    with pytest.raises(ValueError, match="must not contain duplicates"):
        inspect_surface_candidates(
            graph,
            lookup,
            related_context_episode_ids=("episode-1",),
        )
    with pytest.raises(ValueError, match="Unknown context episode"):
        inspect_surface_candidates(
            graph,
            lookup,
            related_context_episode_ids=("missing-episode",),
        )


def test_independent_semantic_evaluation_reports_abstention_and_candidate_metrics() -> None:
    graph = _committed_graph()
    cases = (
        SemanticEvaluationCase(
            case_id="verified-single-candidate",
            form="dog",
            language="en",
            gold_candidate_ids=("concept-dog",),
            gold_decision="review_required",
        ),
        SemanticEvaluationCase(
            case_id="unavailable-single-candidate",
            form="animal",
            language="en",
            gold_candidate_ids=("concept-animal",),
            gold_decision="abstain",
        ),
    )
    report = evaluate_semantic_cases(
        graph,
        cases,
        {"doc-en-1": b"dog"},
        corpus_id="fixture-independent-corpus",
        annotator_id="test-annotator",
        annotation_policy="Gold decision is review_required only when all lexical Evidence is available and intact.",
        split="independent_test",
        manifest_sha256=hashlib.sha256(b"manifest").hexdigest(),
        cases_sha256=hashlib.sha256(b"cases").hexdigest(),
    )
    assert report["metrics"]["case_count"] == 2
    assert report["metrics"]["decision_accuracy"] == 1.0
    assert report["metrics"]["abstention"] == {
        "true_positive": 1,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 1,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "rate": 0.5,
    }
    assert report["metrics"]["candidate_set_exact_accuracy"] == 1.0
    assert report["metrics"]["candidate_micro"]["f1"] == 1.0
    assert all(item["selected_concept_id"] is None for item in report["cases"])
    assert "not mechanically compared" in report["corpus"]["independence_claim"]

    with pytest.raises(ValueError, match="independent_test"):
        evaluate_semantic_cases(
            graph,
            cases,
            {"doc-en-1": b"dog"},
            corpus_id="fixture",
            annotator_id="test",
            annotation_policy="test",
            split="validation",
            manifest_sha256=hashlib.sha256(b"m").hexdigest(),
            cases_sha256=hashlib.sha256(b"c").hexdigest(),
        )


def test_semantic_evaluation_corpus_loader_checks_split_paths_and_case_identity(tmp_path) -> None:
    import json

    source = tmp_path / "sources" / "doc.txt"
    source.parent.mkdir()
    source.write_bytes(b"dog")
    manifest = {
        "format": "HEL-SEMANTIC-EVAL-CORPUS",
        "schema_version": 1,
        "corpus_id": "tiny-independent-set",
        "split": "independent_test",
        "annotator_id": "human-reviewer-01",
        "annotation_policy": "Label abstain when evidence is unavailable or conflicts remain.",
        "sources": {"doc-en-1": "sources/doc.txt"},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "dog-01",
                "form": "dog",
                "language": "en",
                "gold_candidate_ids": ["concept-dog"],
                "gold_decision": "review_required",
            }
        ) + "\n",
        encoding="utf-8",
    )
    corpus = load_evaluation_corpus(manifest_path, cases_path)
    assert corpus.corpus_id == "tiny-independent-set"
    assert corpus.source_bytes_by_id == {"doc-en-1": b"dog"}
    assert corpus.cases[0].case_id == "dog-01"
    assert corpus.source_bytes_loaded == 3

    invalid_manifest = dict(manifest, split="validation")
    manifest_path.write_text(json.dumps(invalid_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="independent_test"):
        load_evaluation_corpus(manifest_path, cases_path)

    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    unsafe_manifest = dict(manifest, sources={"doc-en-1": "../outside.txt"})
    manifest_path.write_text(json.dumps(unsafe_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe relative source path"):
        load_evaluation_corpus(manifest_path, cases_path)




def test_semantic_evaluation_case_parser_rejects_scalar_id_lists() -> None:
    with pytest.raises(ValueError, match="gold_candidate_ids must be a list of IDs"):
        SemanticEvaluationCase.from_mapping(
            {
                "case_id": "bad-ids",
                "form": "dog",
                "language": "en",
                "gold_candidate_ids": "concept-dog",
                "gold_decision": "review_required",
            }
        )
    with pytest.raises(ValueError, match="related_context_episode_ids must be a list of IDs"):
        SemanticEvaluationCase.from_mapping(
            {
                "case_id": "bad-related-contexts",
                "form": "dog",
                "language": "en",
                "gold_candidate_ids": ["concept-dog"],
                "gold_decision": "review_required",
                "related_context_episode_ids": "episode-1",
            }
        )
