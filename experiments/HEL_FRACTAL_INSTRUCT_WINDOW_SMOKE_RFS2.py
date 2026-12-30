from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import math

import torch

from hel.fractal_instruct import BOS_ID, EOS_ID, PAD_ID
from hel.fractal_context import build_training_aligned_context
from experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 import (
    build_target_windows,
    make_batch,
    sample_stratified_target_windows,
    select_stratified_hard_windows,
    _anchored_target_positions,
    select_stratified_hard_records,
    build_transition_training_windows,
    restore_saved_training_curriculum,
    candidate_resource_budget,
    batch_probe_candidates,
)


def make_dataset():
    prompts = [
        ("Инструкция: " + "сохраняй все ограничения и исходную задачу; " * 28).encode("utf-8"),
        ("Краткая инструкция: " + "ответь точно.").encode("utf-8"),
        ("Третья инструкция: " + "не теряй смысл и условия. " * 12).encode("utf-8"),
        ("Четвёртая инструкция: " + "проверяй каждый шаг. " * 5).encode("utf-8"),
        ("Пятая инструкция: " + "используй контекст. " * 20).encode("utf-8"),
        ("Шестая инструкция: " + "объясни аккуратно. " * 2).encode("utf-8"),
    ]
    answers = [
        bytes((65 + (index % 26) for index in range(520))),
        b"small answer",
        bytes((97 + (index % 26) for index in range(340))),
        bytes((48 + (index % 10) for index in range(180))),
        bytes((65 + (index % 26) for index in range(470))),
        bytes((97 + (index % 26) for index in range(80))),
    ]
    offsets = [0]
    ranges = []
    values = []
    for prompt, answer in zip(prompts, answers):
        record = [BOS_ID, *prompt, *answer, EOS_ID]
        answer_start = 1 + len(prompt)
        values.extend(record)
        offsets.append(len(values))
        ranges.append((answer_start, answer_start + len(answer) + 1))
    dataset = SimpleNamespace(
        tokens=torch.tensor(values, dtype=torch.int16),
        offsets=torch.tensor(offsets, dtype=torch.long),
        answer_ranges=torch.tensor(ranges, dtype=torch.long),
        source_indices=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int32),
    )
    return dataset, answers



def check_batch_probe_candidates():
    expected = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]
    assert batch_probe_candidates(128, 1000) == expected
    assert batch_probe_candidates(64, 1000) == expected[:15]
    assert batch_probe_candidates(128, 50) == expected[:13]
    assert batch_probe_candidates(16, 0) == []


def check_growth_vram_budget():
    free_bytes = 2_000_000_000
    total_bytes = 4_000_000_000
    with (
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        report = candidate_resource_budget(
            1,
            sequence_bytes=384,
            batch_size=1,
            candidate_width=1,
            device=torch.device("cuda"),
            growth_vram_free_fraction=0.90,
        )
    assert report["free_vram_fraction"] == 0.90
    assert report["safe_budget_bytes"] == int(free_bytes * 0.90)
    assert report["fits"], "90% growth budget should admit this tiny mocked candidate"

def check_target_coverage(dataset, sequence_bytes: int) -> list[tuple[int, int, int]]:
    windows = build_target_windows(dataset, list(range(len(dataset.answer_ranges))), sequence_bytes)
    generator = torch.Generator(device="cpu").manual_seed(7)
    for record_id in range(len(dataset.answer_ranges)):
        selected = [window for window in windows if window[0] == record_id]
        covered = 0
        for window in selected:
            _inputs, targets = make_batch(
                dataset, [window], sequence_bytes, generator, torch.device("cpu")
            )
            count = int((targets != -100).sum().item())
            assert count == window[2] - window[1], (window, count)
            covered += count
        answer_start, answer_end = map(int, dataset.answer_ranges[record_id].tolist())
        assert covered == answer_end - answer_start, (record_id, covered, answer_end-answer_start)
    return windows


def check_long_instruction_anchor(dataset, answers, sequence_bytes: int):
    windows = build_target_windows(dataset, [0], sequence_bytes)
    first = windows[0]
    late = next(window for window in windows if window[1] >= first[1] + 4 * (sequence_bytes // 2))
    generator = torch.Generator(device="cpu").manual_seed(11)

    first_positions = _anchored_target_positions(
        dataset, first[0], first[1], first[2], sequence_bytes
    )
    assert -1 in first_positions, (
        "long prompt must create an explicit internal gap; "
        f"prompt_bytes={int(dataset.answer_ranges[0, 0]) - 1} "
        f"context_budget={sequence_bytes - (first[2] - first[1]) + 1} "
        f"position_count={len(first_positions)}"
    )

    first_inputs, first_targets = make_batch(
        dataset, [first], sequence_bytes, generator, torch.device("cpu")
    )
    first_row = first_inputs[0]
    internal_gap_count = int((first_row == PAD_ID).sum().item())
    print(
        f"instruction-window probe | prompt_bytes={int(dataset.answer_ranges[0, 0]) - 1} "
        f"context_budget={sequence_bytes - (first[2] - first[1]) + 1} "
        f"explicit_gaps={first_positions.count(-1)} "
        f"batch_gap_tokens={internal_gap_count}",
        flush=True,
    )
    assert int(first_row[0]) == BOS_ID
    assert internal_gap_count >= 1, (
        "batch builder failed to encode the internal context gap as PAD_ID; "
        f"input_values={first_row.tolist()}"
    )
    assert int((first_targets != -100).sum().item()) == first[2] - first[1]

    late_inputs, late_targets = make_batch(
        dataset, [late], sequence_bytes, generator, torch.device("cpu")
    )
    late_row = late_inputs[0]
    prompt_length = int(dataset.answer_ranges[0, 0])
    target_start = late[1]
    history_length = target_start - prompt_length
    context_budget = sequence_bytes - (late[2] - late[1]) + 1
    history_budget = min(history_length, context_budget // 3)
    expected_history = torch.tensor(
        list(answers[0][history_length-history_budget:history_length]),
        dtype=torch.long,
    )
    locations = [
        index for index in range(sequence_bytes - history_budget + 1)
        if torch.equal(late_row[index:index + history_budget], expected_history)
    ]
    assert locations, "late target windows must retain the most recent answer history"
    assert int((late_targets != -100).sum().item()) == late[2] - late[1]

    # The runtime context builder must reproduce the trainer's selected byte
    # positions exactly, both for the first answer window and for later windows
    # carrying recent generated-answer history.
    base = int(dataset.offsets[0])
    answer_start = int(dataset.answer_ranges[0, 0])
    prompt_ids = [
        int(value) for value in dataset.tokens[base : base + answer_start].tolist()
    ]
    alignment_results = []
    for window in (first, late):
        target_start, target_end = int(window[1]), int(window[2])
        target_length = target_end - target_start
        positions = _anchored_target_positions(
            dataset, 0, target_start, target_end, sequence_bytes
        )
        trainer_context = [
            PAD_ID if position < 0 else int(dataset.tokens[position].item())
            for position in positions[:-target_length]
        ]
        answer_history = [
            int(value)
            for value in dataset.tokens[base + answer_start : base + target_start].tolist()
        ]
        runtime_context = build_training_aligned_context(
            prompt_ids,
            answer_history,
            sequence_bytes,
            target_length=target_length,
        )
        assert runtime_context == trainer_context, (
            f"runtime/trainer context mismatch for window {window}: "
            f"runtime={runtime_context}, trainer={trainer_context}"
        )
        alignment_results.append(len(runtime_context))
    print(
        f"runtime/trainer context parity | first={alignment_results[0]} "
        f"late={alignment_results[1]} | PASS",
        flush=True,
    )


def check_stratified_growth_sample(dataset, windows, sequence_bytes: int):
    sample_a = sample_stratified_target_windows(
        windows, dataset, 12, sequence_bytes=sequence_bytes, seed=2026
    )
    sample_b = sample_stratified_target_windows(
        windows, dataset, 12, sequence_bytes=sequence_bytes, seed=2026
    )
    assert sample_a == sample_b, "candidate sampling must be deterministic"
    assert len(sample_a) == 12
    source_ids = {int(dataset.source_indices[item[0]].item()) for item in sample_a}
    assert source_ids == {0, 1, 2}, source_ids
    replay = sample_stratified_target_windows(
        windows, dataset, 5, sequence_bytes=sequence_bytes, seed=9,
        exclude=set(sample_a),
    )
    assert len(replay) == 5
    assert not (set(replay) & set(sample_a)), "general replay must exclude the hard probe"

    scored = [(window, float(index)) for index, window in enumerate(windows)]
    hard = select_stratified_hard_windows(
        scored, dataset, sequence_bytes=sequence_bytes, fraction=0.35
    )
    hard_sources = {int(dataset.source_indices[item[0]].item()) for item in hard}
    assert hard_sources == {0, 1, 2}, hard_sources
    groups = {}
    source_ids = dataset.source_indices
    for window, score in scored:
        record_id = window[0]
        length = int(dataset.offsets[record_id + 1] - dataset.offsets[record_id])
        bucket = "short" if length <= sequence_bytes else ("medium" if length <= 4 * sequence_bytes else "long")
        key = (int(source_ids[record_id]), bucket)
        groups.setdefault(key, []).append((window, score))
    expected = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda item: (-item[1], item[0]))
        expected.extend(item[0] for item in ranked[:max(1, math.ceil(len(ranked) * 0.35))])
    assert hard == expected, "hard-example selection must be top-loss within every source/length stratum"


def check_full_corpus_growth_curriculum(dataset, sequence_bytes: int):
    # Three source groups: two prior sources and one newly added Russian corpus.
    dataset.metadata = {
        "source_manifest": [
            {"source_id": "old-instructions-a"},
            {"source_id": "old-instructions-b"},
            {"source_id": "new-russian-text"},
        ]
    }
    windows = build_target_windows(
        dataset, list(range(len(dataset.answer_ranges))), sequence_bytes
    )
    selected, report = build_transition_training_windows(
        windows,
        dataset,
        sequence_bytes=sequence_bytes,
        prior_replay_ratio=0.25,
        seed=20261230,
    )
    restored_selected, restored_report = build_transition_training_windows(
        windows,
        dataset,
        sequence_bytes=sequence_bytes,
        prior_replay_ratio=report["prior_replay_ratio_to_primary"],
        seed=20261230,
    )
    assert restored_selected == selected, "curriculum reconstruction must be deterministic"
    assert restored_report == report, "curriculum reconstruction must preserve the saved counts"

    resumed_selected, resumed_report = restore_saved_training_curriculum(
        windows,
        dataset,
        report,
        sequence_bytes=sequence_bytes,
        seed=20261230,
    )
    assert resumed_selected == selected, "ordinary resume must restore the exact saved curriculum"
    assert resumed_report == report, "ordinary resume must preserve the saved curriculum report"
    assert len(selected) < len(windows), "the transition curriculum must remain distinct from all raw source windows"
    newest_index = len(dataset.metadata["source_manifest"]) - 1
    newest_windows = [
        item for item in windows
        if int(dataset.source_indices[item[0]].item()) == newest_index
    ]
    assert len(newest_windows) == report["primary_windows"]
    assert set(newest_windows).issubset(set(selected)), (
        "every target window from the newest dataset source must be used"
    )
    assert report["prior_replay_windows"] == max(
        0, round(len(newest_windows) * 0.25)
    )
    assert len(selected) == report["primary_windows"] + report["prior_replay_windows"]

    # Two long records in one source/length stratum must be ranked by their
    # byte-weighted per-record loss, rather than by their number of windows.
    hard_dataset = SimpleNamespace(
        offsets=dataset.offsets,
        source_indices=torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.int32),
    )
    scored = [(window, float(window[0])) for window in windows]
    hard_records = select_stratified_hard_records(
        scored,
        hard_dataset,
        sequence_bytes=sequence_bytes,
        fraction=0.50,
    )
    assert 2 in hard_records and 0 not in hard_records, (
        "hard-record mining must select the higher-loss record within "
        "the shared source/length stratum"
    )
    return report, hard_records


def main() -> None:
    dataset, answers = make_dataset()
    sequence_bytes = 128
    check_batch_probe_candidates()
    check_growth_vram_budget()
    windows = check_target_coverage(dataset, sequence_bytes)
    check_long_instruction_anchor(dataset, answers, sequence_bytes)
    check_stratified_growth_sample(dataset, windows, sequence_bytes)
    curriculum, hard_records = check_full_corpus_growth_curriculum(
        dataset, sequence_bytes
    )
    print(
        "HEL INSTRUCTION WINDOW SMOKE PASS | "
        f"records={len(dataset.answer_ranges)} windows={len(windows)} "
        "policy=instruction-anchor+recent-answer "
        f"curriculum_windows={curriculum['selected_training_windows']} "
        f"prior_replay={curriculum['prior_replay_windows']} "
        f"hard_records={len(hard_records)}"
    )


if __name__ == "__main__":
    main()
