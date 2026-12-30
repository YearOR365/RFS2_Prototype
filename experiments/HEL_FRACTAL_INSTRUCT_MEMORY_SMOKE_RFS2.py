from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from experiments.HEL_FRACTAL_INSTRUCT_PREPARE_MULTI_RFS2 import prepare_sources
from hel.fractal_instruct_storage import DATA_FAMILY_ID, load_instruction_dataset
from hel.rfs2_graph import RFS2GraphRepository
from rfs2.hel_native_store import RFS2HelStore


def rows_for_split(prefix: str, domain: str, train_count: int, validation_count: int):
    rows = []
    got_train = got_validation = 0
    index = 0
    while got_train < train_count or got_validation < validation_count:
        prompt = "%s: что означает понятие %d?" % (prefix, index)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).digest()
        is_validation = int.from_bytes(prompt_hash[:8], "little") % 100 < 10
        if (is_validation and got_validation < validation_count) or (
            not is_validation and got_train < train_count
        ):
            rows.append({
                "instruction": prompt,
                "output": (
                    "%s. Это проверочный текст о понятии %d. "
                    "Он содержит связное описание, термины и несколько предложений."
                ) % (domain, index),
                "domain": domain,
            })
            if is_validation:
                got_validation += 1
            else:
                got_train += 1
        index += 1
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def run_sync(
    root: Path,
    dataset_revision: str,
    *,
    allow_transition: bool,
    epochs: int,
) -> None:
    command = [
        sys.executable,
        "-u",
        "-m",
        "experiments.HEL_FRACTAL_INSTRUCT_SYNC_MEMORY_RFS2",
        "--dataset-revision", dataset_revision,
        "--data-store-dir", str(root / "datasets"),
        "--memory-store-dir", str(root / "memory"),
        "--family-id", "hel.fractal-instruct.memory.smoke",
        "--epochs", str(epochs),
        "--batch-documents", "4",
        "--workers", "1",
    ]
    if allow_transition:
        command.append("--allow-queue-transition")
    subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="hel-instruct-memory-smoke-") as temp:
        root = Path(temp)
        source_a = root / "language.jsonl"
        source_b = root / "science.jsonl"
        rows_a = rows_for_split("язык", "Лингвистика", 10, 4)
        rows_b = rows_for_split("наука", "Физика", 6, 3)
        write_jsonl(source_a, rows_a)
        write_jsonl(source_b, rows_b)

        dataset_store = root / "datasets"
        memory_store = root / "memory"
        first_revision = prepare_sources([source_a], dataset_store)
        first_dataset = load_instruction_dataset(dataset_store, first_revision)
        if not first_dataset.train_ids or not first_dataset.validation_ids:
            raise AssertionError("The first RFS2 dataset split is empty")

        run_sync(root, first_revision, allow_transition=False, epochs=1)

        repository = RFS2GraphRepository(
            str(memory_store), "hel.fractal-instruct.memory.smoke"
        )
        first_graph_revision = repository.store.latest_revision()
        graph_state = repository.load_state(first_graph_revision, legacy_cache_bytes=8 * 1024 * 1024)
        try:
            first_stats = graph_state.statistics()
            first_progress = dict(graph_state.progress)
            if first_stats["training_sources"] != len(first_dataset.train_ids):
                raise AssertionError(
                    "The semantic graph did not ingest exactly the training split: "
                    f"{first_stats['training_sources']} vs {len(first_dataset.train_ids)}"
                )
            if not first_progress.get("epoch_complete"):
                raise AssertionError("The initial RFS2 memory epoch was not committed")
        finally:
            if hasattr(graph_state, "close"):
                graph_state.close()

        # The second composite dataset includes the first source plus a new one.
        # Existing documents have content-addressed IDs; only genuinely new
        # records add new persistent evidence to the same graph family.
        second_revision = prepare_sources([source_a, source_b], dataset_store)
        second_dataset = load_instruction_dataset(dataset_store, second_revision)
        run_sync(root, second_revision, allow_transition=True, epochs=2)

        latest_revision = repository.store.latest_revision()
        latest_graph = repository.load_state(latest_revision, legacy_cache_bytes=8 * 1024 * 1024)
        try:
            latest_stats = latest_graph.statistics()
            latest_progress = dict(latest_graph.progress)
            transitions = latest_progress.get("queue_transition_history", [])
            if len(transitions) != 1:
                raise AssertionError(
                    f"Expected exactly one queue transition, got {len(transitions)}"
                )
            if latest_stats["training_sources"] != len(second_dataset.train_ids):
                raise AssertionError(
                    "The second RFS2 memory revision did not preserve/extend sources: "
                    f"{latest_stats['training_sources']} vs {len(second_dataset.train_ids)}"
                )
            if not latest_progress.get("epoch_complete"):
                raise AssertionError("The appended RFS2 memory epoch was not committed")
            result = latest_graph.query(
                "Что означает понятие?", "ru", evidence_limit=4, expansion_depth=1
            )
            if not isinstance(result.get("evidence"), list):
                raise AssertionError("RFS2 semantic memory query returned no evidence collection")
        finally:
            if hasattr(latest_graph, "close"):
                latest_graph.close()

        print(
            "HEL FRACTAL INSTRUCT RFS2 MEMORY SMOKE PASS | "
            f"first_sources={first_stats['training_sources']} "
            f"latest_sources={latest_stats['training_sources']} "
            f"transition_count={len(transitions)} "
            f"dataset_revision={second_revision}"
        )


if __name__ == "__main__":
    main()
