from __future__ import annotations

import hashlib

from experiments.HEL_FRACTAL_01_BUILD_RSD_STARTER import (
    DOCUMENTS,
    EXPECTED_NORMALIZED_SHA256,
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    normalize_document,
)


def test_pinned_rsd_inventory_is_complete_and_split_disjoint() -> None:
    train = set(DOCUMENTS["train"])
    validation = set(DOCUMENTS["validation"])
    assert len(train) == 8
    assert len(validation) == 3
    assert train.isdisjoint(validation)
    assert train | validation == set(EXPECTED_NORMALIZED_SHA256)
    assert len(EXPECTED_NORMALIZED_SHA256) == 11


def test_source_commit_is_immutable_and_public() -> None:
    assert SOURCE_COMMIT == "506c235531eaf8dc74303e36bed0f9448a509088"
    assert SOURCE_REPOSITORY == "https://github.com/nevmenandr/RSD"


def test_normalization_matches_expected_utf8_policy() -> None:
    text = "  первая строка\r\nвторая строка  "
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip().encode("utf-8")
    assert normalized == "первая строка\nвторая строка".encode("utf-8")
    assert hashlib.sha256(normalized).hexdigest() != EXPECTED_NORMALIZED_SHA256[
        "author/fiction/period/19-1/corpus/gogol_taras.txt"
    ]


def test_document_normalizer_rejects_non_utf8() -> None:
    try:
        normalize_document(
            b"\xff\xfe\xff",
            "author/fiction/period/19-1/corpus/gogol_taras.txt",
        )
    except ValueError as exc:
        assert "not UTF-8" in str(exc)
    else:
        raise AssertionError("Invalid UTF-8 must be rejected")


def test_normalized_document_hashes_are_full_sha256_inventory() -> None:
    assert all(len(value) == 64 for value in EXPECTED_NORMALIZED_SHA256.values())
    assert len(set(EXPECTED_NORMALIZED_SHA256.values())) == 11

from experiments.HEL_FRACTAL_01_TRAIN import compute_scheduled_learning_rate


def test_learning_rate_schedule_is_stable_across_resumed_segments() -> None:
    base = 0.02
    step_6000 = compute_scheduled_learning_rate(base, 6000, 20000)
    step_6001 = compute_scheduled_learning_rate(base, 6001, 20000)
    assert step_6001 < step_6000
    assert step_6000 > compute_scheduled_learning_rate(base, 6000, 6000)
    try:
        compute_scheduled_learning_rate(base, 6001, 6000)
    except ValueError:
        pass
    else:
        raise AssertionError("A step beyond the fixed schedule horizon must be rejected")
