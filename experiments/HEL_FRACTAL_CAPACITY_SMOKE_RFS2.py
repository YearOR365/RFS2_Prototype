from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from hel.fractal_capacity import build_dataset_capacity_profile, plan_growth_capacity
from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 import prepare_sources
from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_RFS2 import DATA_FAMILY_ID
from rfs2.hel_native_store import RFS2HelStore
from rfs2.reader import RFS2Reader


def rows_for_split(prefix: str, domain: str, train_count: int, validation_count: int):
    rows = []
    got_train = got_validation = 0
    index = 0
    while got_train < train_count or got_validation < validation_count:
        prompt = "%s: explain test concept %d." % (prefix, index)
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        is_validation = int.from_bytes(digest[:8], "little") % 100 < 10
        if (is_validation and got_validation < validation_count) or (
            not is_validation and got_train < train_count
        ):
            rows.append({
                "instruction": prompt,
                "output": "%s: a detailed test explanation for concept %d." % (domain, index),
                "domain": domain,
            })
            if is_validation:
                got_validation += 1
            else:
                got_train += 1
        index += 1
    return rows


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="hel-fractal-capacity-") as temp:
        root = Path(temp)
        rows_a = rows_for_split("language", "linguistics", 14, 4)
        rows_b = rows_for_split("physics", "physics", 14, 4)
        # One exact cross-source duplicate must be removed globally.
        rows_b.append(dict(rows_a[0]))
        source_a = root / "language.jsonl"
        source_b = root / "physics.jsonl"
        write_jsonl(source_a, rows_a)
        write_jsonl(source_b, rows_b)

        store_path = root / "rfs2_dataset_store"
        revision = prepare_sources([source_a, source_b], store_path)
        store = RFS2HelStore(store_path, DATA_FAMILY_ID)
        metadata = store.load_family_graph(revision).metadata["dataset"]

        check(metadata["source_count"] == 2, "composite source count not persisted")
        check(len(metadata["source_manifest"]) == 2, "source manifest incomplete")
        check(metadata["duplicates_removed"] == 1, "cross-source exact deduplication failed")
        check(metadata["records"] == 36, "wrong unique composite record count")
        check(metadata["train_records"] > 0 and metadata["validation_records"] > 0, "split is empty")

        # Plain-text pretraining records intentionally share a synthetic prompt.
        # Their split identity must therefore be document content, not that prompt.
        text_rows = []
        text_train = text_validation = 0
        text_index = 0
        while text_train < 12 or text_validation < 4:
            document = "Проверочный языковой документ номер %d. " % text_index
            document += "Он содержит связный русский текст для предварительного обучения."
            digest = hashlib.sha256(
                "### Продолжи текст:\n".encode("utf-8")
                + b"\x00"
                + document.encode("utf-8")
            ).digest()
            is_validation = int.from_bytes(digest[:8], "little") % 100 < 10
            if (is_validation and text_validation < 4) or (
                not is_validation and text_train < 12
            ):
                text_rows.append({"text": document, "domain": "language"})
                if is_validation:
                    text_validation += 1
                else:
                    text_train += 1
            text_index += 1
        text_source = root / "plain_text_pretraining.jsonl"
        write_jsonl(text_source, text_rows)
        text_revision = prepare_sources([text_source], root / "text_only_store")
        text_store = RFS2HelStore(root / "text_only_store", DATA_FAMILY_ID)
        text_metadata = text_store.load_family_graph(text_revision).metadata["dataset"]
        check(
            text_metadata["train_records"] == 12
            and text_metadata["validation_records"] == 4,
            "plain-text continuation corpus collapsed into one split",
        )

        with RFS2Reader(store.archive_path(revision)) as reader:
            source_indices = reader.read_tensor("dataset.record_source_index")
            source_lines = reader.read_tensor("dataset.record_source_line")
        check(len(source_indices) == 36 * 2, "source-index tensor byte length mismatch")
        check(len(source_lines) == 36 * 8, "source-line tensor byte length mismatch")

        profile = build_dataset_capacity_profile(metadata)
        check(profile["profile_confidence"] == "measured", "new profile not recognized")
        check(profile["assistant_target_bytes"] > 0, "target-byte load is missing")
        check(profile["source_count"] == 2 and profile["domain_count"] == 2, "source/domain descriptors missing")
        check(profile["diversity_signal"] > 0.2, "diversity score unexpectedly low")
        check(profile["answer_length_variability"] is not None, "answer-length variation was not profiled")

        unlabeled = dict(metadata)
        unlabeled["information_profile"] = dict(metadata["information_profile"])
        unlabeled["information_profile"]["domain_counts"] = {}
        unlabeled_profile = build_dataset_capacity_profile(unlabeled)
        check(
            unlabeled_profile["domain_entropy_normalized"] is None,
            "missing domain tags must be treated as unavailable, not zero diversity",
        )

        validation = {
            "mean_loss": 1.10,
            "full_split": True,
            "strata": {"short": 1.24, "medium": 1.09, "long": 1.03},
        }
        plan = plan_growth_capacity(metadata, validation, max_growth_rounds=8, heads=6)
        plan_again = plan_growth_capacity(metadata, validation, max_growth_rounds=8, heads=6)
        check(plan == plan_again, "capacity plan is not deterministic")
        check(0 <= plan["proposal_budget"] <= 8, "proposal budget exceeds configured ceiling")
        check(plan["width_increment"] % 6 == 0, "width increment breaks head divisibility")
        check(plan["rank_increment"] >= 8, "rank increment is invalid")

        repetitive = dict(metadata)
        repetitive["information_profile"] = dict(metadata["information_profile"])
        repetitive["information_profile"].update({
            "unique_prompt_groups": 1,
            "assistant_byte_histogram": [0] * 255 + [100000],
            "answer_trigram_occupancy": 0.0001,
            "answer_length_cv": 0.0,
            "domain_counts": {"one-domain": 1000},
        })
        repetitive_profile = build_dataset_capacity_profile(repetitive)
        check(
            profile["diversity_signal"] > repetitive_profile["diversity_signal"],
            "diverse corpus did not score above a repetitive corpus of equal size",
        )

        incomplete = dict(validation)
        incomplete["full_split"] = False
        try:
            plan_growth_capacity(metadata, incomplete)
        except ValueError:
            pass
        else:
            raise AssertionError("adaptive planner accepted sampled validation")

        legacy = build_dataset_capacity_profile({
            "records": 100,
            "token_count": 50000,
            "source_name": "legacy.jsonl",
            "source_bytes": 20000,
            "parse_ratio": 0.95,
            "nonempty_source_records": 110,
            "duplicates_removed": 10,
        })
        check(legacy["profile_confidence"] == "legacy-or-partial", "legacy fallback not labelled")
        legacy_plan = plan_growth_capacity(
            {
                "records": 100,
                "token_count": 50000,
                "source_name": "legacy.jsonl",
                "source_bytes": 20000,
                "parse_ratio": 0.95,
                "nonempty_source_records": 110,
                "duplicates_removed": 10,
            },
            validation,
            max_growth_rounds=8,
            heads=6,
        )
        check(
            legacy_plan["proposal_budget"] == 0
            and legacy_plan["proposal_reason"] == "measured-dataset-profile-required",
            "legacy proxy data must not trigger architectural expansion",
        )
        print(
            "HEL FRACTAL CAPACITY SMOKE PASS | revision=%s sources=2 records=%d pressure=%.4f proposals=%d"
            % (revision, metadata["records"], plan["pressure_score"], plan["proposal_budget"])
        )


if __name__ == "__main__":
    main()
