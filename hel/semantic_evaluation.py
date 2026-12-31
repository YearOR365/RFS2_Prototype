"""Read-only, corpus-labelled evaluation for HEL Semantic Memory abstention.

This module evaluates the existing deterministic policy. It does not train a
resolver, change graph records, or publish RFS2 revisions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from hel.semantic_memory import (
    SemanticGraph,
    evaluate_surface_ambiguity,
    inspect_surface_candidates,
    lookup_surface_candidates,
)

_CORPUS_FORMAT = "HEL-SEMANTIC-EVAL-CORPUS"
_REPORT_FORMAT = "HEL-SEMANTIC-EVALUATION-REPORT"
_SHA256_LENGTH = 64
_ALLOWED_CASE_FIELDS = {
    "case_id",
    "form",
    "language",
    "gold_candidate_ids",
    "gold_decision",
    "context_episode_id",
    "related_context_episode_ids",
}


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _unique_ids(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of IDs")
    result = tuple(_nonempty(item, label) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return tuple(sorted(result))


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key}")
        result[key] = value
    return result


def _read_regular_file(path: str | Path, label: str) -> tuple[Path, bytes]:
    raw_path = Path(path).expanduser().absolute()
    for component in (raw_path, *raw_path.parents):
        if component.is_symlink():
            raise ValueError(f"{label} path must not contain symlinks")
    if not raw_path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return raw_path.resolve(strict=True), raw_path.read_bytes()


@dataclass(frozen=True, slots=True)
class SemanticEvaluationCase:
    case_id: str
    form: str
    language: str
    gold_candidate_ids: tuple[str, ...]
    gold_decision: str
    context_episode_id: str | None = None
    related_context_episode_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.case_id, "case_id")
        _nonempty(self.form, "form")
        _nonempty(self.language, "language")
        object.__setattr__(
            self, "gold_candidate_ids", _unique_ids(self.gold_candidate_ids, "gold_candidate_ids")
        )
        object.__setattr__(
            self,
            "related_context_episode_ids",
            _unique_ids(self.related_context_episode_ids, "related_context_episode_ids"),
        )
        if self.context_episode_id is not None:
            _nonempty(self.context_episode_id, "context_episode_id")
            if self.context_episode_id in self.related_context_episode_ids:
                raise ValueError("primary context Episode must not repeat in related contexts")
        if self.gold_decision not in {"abstain", "review_required"}:
            raise ValueError("gold_decision must be 'abstain' or 'review_required'")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SemanticEvaluationCase":
        if not isinstance(value, Mapping):
            raise ValueError("Each evaluation case must be a JSON object")
        extra = set(value) - _ALLOWED_CASE_FIELDS
        required = {"case_id", "form", "language", "gold_candidate_ids", "gold_decision"}
        missing = required - set(value)
        if extra or missing:
            raise ValueError(
                f"Invalid case fields: missing={sorted(missing)}, unexpected={sorted(extra)}"
            )
        return cls(
            case_id=value["case_id"],
            form=value["form"],
            language=value["language"],
            gold_candidate_ids=value["gold_candidate_ids"],
            gold_decision=value["gold_decision"],
            context_episode_id=value.get("context_episode_id"),
            related_context_episode_ids=value.get("related_context_episode_ids", ()),
        )


@dataclass(frozen=True, slots=True)
class SemanticEvaluationCorpus:
    corpus_id: str
    annotator_id: str
    annotation_policy: str
    manifest_sha256: str
    cases_sha256: str
    cases: tuple[SemanticEvaluationCase, ...]
    source_bytes_by_id: Mapping[str, bytes]
    source_bytes_loaded: int
    source_paths: tuple[Path, ...]


def load_evaluation_corpus(
    manifest_path: str | Path,
    cases_path: str | Path,
    *,
    max_source_bytes: int = 128 * 1024 * 1024,
) -> SemanticEvaluationCorpus:
    """Load a user-supplied independent test manifest and JSONL labels.

    Source paths are relative to the manifest directory, never URLs. The loader
    rejects symlinks/path traversal and applies a bounded aggregate source budget.
    """
    if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or max_source_bytes <= 0:
        raise ValueError("max_source_bytes must be a positive integer")
    manifest_file, manifest_raw = _read_regular_file(manifest_path, "corpus manifest")
    cases_file, cases_raw = _read_regular_file(cases_path, "evaluation cases")
    try:
        manifest = json.loads(manifest_raw.decode("utf-8"), object_pairs_hook=_strict_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Corpus manifest must be valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Corpus manifest must be a JSON object")
    if manifest.get("format") != _CORPUS_FORMAT or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported semantic evaluation corpus format/schema")
    if manifest.get("split") != "independent_test":
        raise ValueError("Semantic evaluation requires split='independent_test'")
    corpus_id = _nonempty(manifest.get("corpus_id"), "corpus_id")
    annotator_id = _nonempty(manifest.get("annotator_id"), "annotator_id")
    annotation_policy = _nonempty(manifest.get("annotation_policy"), "annotation_policy")
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("Corpus manifest sources must map source IDs to relative file paths")

    corpus_root = manifest_file.parent.resolve(strict=True)
    source_bytes: dict[str, bytes] = {}
    seen_paths: set[str] = set()
    source_paths: list[Path] = []
    total_bytes = 0
    for source_id, relative_path in sorted(sources.items()):
        source_id = _nonempty(source_id, "source_id")
        relative_path = _nonempty(relative_path, f"source path for {source_id}")
        if "\\" in relative_path:
            raise ValueError("Source paths must use relative POSIX separators")
        if relative_path.startswith("/") or any(part in {"", ".", ".."} for part in relative_path.split("/")):
            raise ValueError(f"Unsafe relative source path: {relative_path}")
        pure = PurePosixPath(relative_path)
        if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
            raise ValueError(f"Unsafe relative source path: {relative_path}")
        canonical_relative = pure.as_posix()
        if canonical_relative in seen_paths:
            raise ValueError("A corpus source path must identify only one source_id")
        seen_paths.add(canonical_relative)
        candidate = corpus_root.joinpath(*pure.parts)
        for component in (candidate, *candidate.parents):
            if component == corpus_root.parent:
                break
            if component.is_symlink():
                raise ValueError(f"Corpus source must not contain symlinks: {relative_path}")
            if component == corpus_root:
                break
        resolved = candidate.resolve(strict=True)
        if corpus_root not in resolved.parents or not resolved.is_file():
            raise ValueError(f"Corpus source escapes the corpus directory: {relative_path}")
        size = resolved.stat().st_size
        if size < 0 or total_bytes + size > max_source_bytes:
            raise ValueError("Corpus source bytes exceed max_source_bytes")
        payload = resolved.read_bytes()
        if len(payload) != size:
            raise ValueError(f"Corpus source changed while being read: {relative_path}")
        total_bytes += len(payload)
        source_bytes[source_id] = payload
        source_paths.append(resolved)

    try:
        cases_text = cases_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Evaluation cases must be UTF-8 JSONL") from exc
    cases: list[SemanticEvaluationCase] = []
    seen_case_ids: set[str] = set()
    for line_number, line in enumerate(cases_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=_strict_object)
            case = SemanticEvaluationCase.from_mapping(record)
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid evaluation JSONL at line {line_number}") from exc
        if case.case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id at line {line_number}: {case.case_id}")
        seen_case_ids.add(case.case_id)
        cases.append(case)
    if not cases:
        raise ValueError("Evaluation corpus must contain at least one labelled case")

    return SemanticEvaluationCorpus(
        corpus_id=corpus_id,
        annotator_id=annotator_id,
        annotation_policy=annotation_policy,
        manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
        cases_sha256=hashlib.sha256(cases_raw).hexdigest(),
        cases=tuple(cases),
        source_bytes_by_id=source_bytes,
        source_bytes_loaded=total_bytes,
        source_paths=tuple(source_paths),
    )


def evaluate_semantic_cases(
    graph: SemanticGraph,
    cases: Sequence[SemanticEvaluationCase],
    source_bytes_by_id: Mapping[str, bytes],
    *,
    corpus_id: str,
    annotator_id: str,
    annotation_policy: str,
    split: str,
    manifest_sha256: str,
    cases_sha256: str,
    graph_archive_sha256: str | None = None,
    source_bytes_loaded: int | None = None,
) -> dict[str, Any]:
    """Evaluate the deterministic gate against human labels; never mutates graph."""
    if split != "independent_test":
        raise ValueError("Semantic evaluation refuses any split other than independent_test")
    _nonempty(corpus_id, "corpus_id")
    _nonempty(annotator_id, "annotator_id")
    _nonempty(annotation_policy, "annotation_policy")
    for value, label in ((manifest_sha256, "manifest_sha256"), (cases_sha256, "cases_sha256")):
        if not isinstance(value, str) or len(value) != _SHA256_LENGTH or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    if graph_archive_sha256 is not None and (
        not isinstance(graph_archive_sha256, str)
        or len(graph_archive_sha256) != _SHA256_LENGTH
        or any(c not in "0123456789abcdef" for c in graph_archive_sha256)
    ):
        raise ValueError("graph_archive_sha256 must be a lowercase SHA-256 digest")
    if not cases:
        raise ValueError("At least one labelled case is required")
    if not isinstance(source_bytes_by_id, Mapping):
        raise TypeError("source_bytes_by_id must be a mapping")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Evaluation case IDs must be unique")

    abstain_tp = abstain_fp = abstain_fn = abstain_tn = 0
    candidate_tp = candidate_fp = candidate_fn = 0
    correct_decisions = 0
    exact_candidate_sets = 0
    cases_with_unverified_evidence = 0
    cases_with_conflicting_relations = 0
    case_results: list[dict[str, Any]] = []
    for case in cases:
        lookup = lookup_surface_candidates(
            graph,
            case.form,
            case.language,
            context_episode_id=case.context_episode_id,
        )
        inspection = inspect_surface_candidates(
            graph,
            lookup,
            source_bytes_by_id=source_bytes_by_id,
            related_context_episode_ids=case.related_context_episode_ids,
        )
        decision = evaluate_surface_ambiguity(inspection)
        predicted_ids = tuple(sorted(item.match.concept_id for item in inspection.candidates))
        gold_ids = case.gold_candidate_ids
        exact = predicted_ids == gold_ids
        exact_candidate_sets += int(exact)
        candidate_tp += len(set(predicted_ids) & set(gold_ids))
        candidate_fp += len(set(predicted_ids) - set(gold_ids))
        candidate_fn += len(set(gold_ids) - set(predicted_ids))

        predicted_abstain = decision.decision == "abstain"
        gold_abstain = case.gold_decision == "abstain"
        if predicted_abstain and gold_abstain:
            abstain_tp += 1
        elif predicted_abstain and not gold_abstain:
            abstain_fp += 1
        elif not predicted_abstain and gold_abstain:
            abstain_fn += 1
        else:
            abstain_tn += 1
        correct = decision.decision == case.gold_decision
        correct_decisions += int(correct)

        all_evidence = [
            evidence
            for candidate in inspection.candidates
            for evidence in (
                list(candidate.evidence)
                + [item for rel in candidate.relations for item in rel.evidence]
            )
        ]
        contexts = (
            ((inspection.context,) if inspection.context is not None else ())
            + inspection.related_contexts
        )
        all_evidence.extend(
            evidence for context in contexts for evidence in context.evidence
        )
        unverified = sorted(
            {item.evidence_id for item in all_evidence if item.status != "verified"}
        )
        cases_with_unverified_evidence += int(bool(unverified))
        cases_with_conflicting_relations += int(bool(decision.conflicting_relation_ids))
        case_results.append(
            {
                "case_id": case.case_id,
                "gold_decision": case.gold_decision,
                "predicted_decision": decision.decision,
                "decision_correct": correct,
                "gold_candidate_ids": list(gold_ids),
                "predicted_candidate_ids": list(predicted_ids),
                "candidate_set_exact": exact,
                "context_episode_ids": [
                    item for item in (
                        case.context_episode_id,
                        *case.related_context_episode_ids,
                    ) if item is not None
                ],
                "reason_codes": list(decision.reason_codes),
                "unverified_evidence_ids": unverified,
                "conflicting_relation_ids": list(decision.conflicting_relation_ids),
                "selected_concept_id": decision.selected_concept_id,
            }
        )

    case_count = len(cases)
    precision = _ratio(abstain_tp, abstain_tp + abstain_fp)
    recall = _ratio(abstain_tp, abstain_tp + abstain_fn)
    f1 = (
        2 * abstain_tp / (2 * abstain_tp + abstain_fp + abstain_fn)
        if (2 * abstain_tp + abstain_fp + abstain_fn)
        else None
    )
    candidate_precision = _ratio(candidate_tp, candidate_tp + candidate_fp)
    candidate_recall = _ratio(candidate_tp, candidate_tp + candidate_fn)
    candidate_f1 = (
        2 * candidate_tp / (2 * candidate_tp + candidate_fp + candidate_fn)
        if (2 * candidate_tp + candidate_fp + candidate_fn)
        else None
    )
    return {
        "format": _REPORT_FORMAT,
        "schema_version": 1,
        "corpus": {
            "corpus_id": corpus_id,
            "split": split,
            "annotator_id": annotator_id,
            "annotation_policy": annotation_policy,
            "manifest_sha256": manifest_sha256,
            "cases_sha256": cases_sha256,
            "source_bytes_loaded": source_bytes_loaded,
            "independence_claim": "declared_by_manifest; not mechanically compared with training or validation corpora",
        },
        "graph": {
            "graph_id": graph.graph_id,
            "revision": graph.revision,
            "archive_sha256": graph_archive_sha256,
        },
        "metrics": {
            "case_count": case_count,
            "decision_accuracy": correct_decisions / case_count,
            "abstention": {
                "true_positive": abstain_tp,
                "false_positive": abstain_fp,
                "false_negative": abstain_fn,
                "true_negative": abstain_tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "rate": sum(
                    item["predicted_decision"] == "abstain" for item in case_results
                ) / case_count,
            },
            "candidate_set_exact_accuracy": exact_candidate_sets / case_count,
            "evidence_diagnostics": {
                "cases_with_unverified_evidence": cases_with_unverified_evidence,
                "cases_with_conflicting_relations": cases_with_conflicting_relations,
            },
            "candidate_micro": {
                "true_positive": candidate_tp,
                "false_positive": candidate_fp,
                "false_negative": candidate_fn,
                "precision": candidate_precision,
                "recall": candidate_recall,
                "f1": candidate_f1,
            },
        },
        "cases": case_results,
        "limits": [
            "The gate never selects a Concept; review_required is not semantic resolution.",
            "Gold decisions and candidate sets are human annotations supplied by the corpus owner.",
            "The independent_test split label is a declaration, not proof of source-disjointness.",
            "Synthetic CPU fixtures validate orchestration only; real corpus results are required for quality claims.",
        ],
    }
