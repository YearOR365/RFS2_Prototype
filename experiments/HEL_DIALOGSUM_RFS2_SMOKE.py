from __future__ import annotations

from experiments.HEL_DOWNLOAD_DIALOGSUM_RU_RFS2 import make_task_records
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

    print(
        "HEL DIALOGSUM-RU SMOKE PASS | "
        "all tasks/record | official split preserved | test excluded from RFS2"
    )


if __name__ == "__main__":
    main()
