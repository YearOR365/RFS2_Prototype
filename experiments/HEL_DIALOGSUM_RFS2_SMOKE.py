from __future__ import annotations

from experiments.HEL_DOWNLOAD_DIALOGSUM_RU_RFS2 import (
    _contains_dialogsum_provenance,
    _exclude_train_prompt_overlap,
    make_task_records,
)
from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 import record_split_id


def main() -> None:
    example = {
        "id": "train_0001",
        "dialogue": "#Person1#: Привет. #Person2#: Здравствуйте.",
        "summary": "Два человека приветствуют друг друга.",
        "topic": "Приветствие",
    }
    train = make_task_records(example, "train")
    validation = make_task_records({**example, "id": "val_0001"}, "validation")
    test = make_task_records({**example, "id": "test_0001"}, "test")
    assert len(train) == len(validation) == len(test) == 2
    assert train[0]["output"] == example["summary"]
    assert train[1]["output"] == example["topic"]
    assert train[0]["instruction"] != train[1]["instruction"]
    assert train[0]["input"] == train[1]["input"]
    assert all(item["_hel_split"] == "train" for item in train)
    assert all(item["_hel_split"] == "validation" for item in validation)
    assert all(item["_hel_split"] == "test" for item in test)
    assert record_split_id({"_hel_split": "train"}, b"prompt") == 0
    assert record_split_id({"_hel_split": "validation"}, b"prompt") == 1

    # Distinct official IDs can still contain the same dialogue text.
    # Preserve validation and exclude the overlapping training dialogue as a whole.
    shared_dialogue = "#Person1#: Same prompt. #Person2#: Same reply."
    train_rows = [
        {"id": "train_overlap", "dialogue": shared_dialogue,
         "summary": "Train summary.", "topic": "Train topic."},
        {"id": "train_unique", "dialogue": "A unique train dialogue.",
         "summary": "Unique summary.", "topic": "Unique topic."},
    ]
    validation_rows = [
        {"id": "validation_overlap", "dialogue": shared_dialogue,
         "summary": "Validation summary.", "topic": "Validation topic."},
    ]
    filtered_train, overlap_manifest = _exclude_train_prompt_overlap(
        train_rows, validation_rows
    )
    assert [row["id"] for row in filtered_train] == ["train_unique"]
    assert overlap_manifest["overlapping_train_dialogue_rows_removed"] == 1
    assert overlap_manifest["train_task_records_removed"] == 2

    try:
        record_split_id({"_hel_split": "test"}, b"prompt")
    except ValueError:
        pass
    else:
        raise AssertionError("The test partition must not enter the RFS2 train/validation archive")

    try:
        make_task_records({**example, "summary": ""}, "train")
    except ValueError:
        pass
    else:
        raise AssertionError("Empty labels must be rejected")

    assert _contains_dialogsum_provenance({
        "source_manifest": [{
            "external_provenance": {"dataset_id": "d0rj/dialogsum-ru"}
        }]
    }), "DialogSum provenance must be detected in a source manifest"
    assert _contains_dialogsum_provenance({
        "previous_source_manifest": [{
            "external_provenance": {"dataset_id": "d0rj/dialogsum-ru"}
        }]
    }), "Nested rehydrated DialogSum provenance must be detected"
    assert not _contains_dialogsum_provenance({
        "source_manifest": [{
            "external_provenance": {"dataset_id": "another/dataset"}
        }]
    }), "Other datasets must not be mistaken for DialogSum"

    print(
        "HEL DIALOGSUM-RU SMOKE PASS | "
        "all tasks/record | official split preserved | prompt overlap filtered | "
        "test excluded from RFS2"
    )


if __name__ == "__main__":
    main()
