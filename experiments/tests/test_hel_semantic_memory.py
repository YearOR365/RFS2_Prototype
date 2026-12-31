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
    lookup_surface_candidates,
    commit_candidate,
    create_empty_graph,
    deserialize_graph,
    serialize_graph,
    validate_graph,
    verify_evidence_source,
)
from hel.semantic_rfs2 import load_semantic_graph, save_semantic_graph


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
