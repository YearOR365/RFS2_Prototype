from __future__ import annotations

import hashlib
import zlib

from rfs2 import RFS2Reader
from experiments.research.rfs2_qopt import (
    Candidate,
    PlannedRFS2Writer,
    _qubo_definition,
    _qubo_energy,
    exact_knapsack,
    simulated_annealing_qubo,
)


def test_exact_knapsack_matches_bruteforce_for_small_problem() -> None:
    items = [
        Candidate("a", 100, 84, cost_units=4, benefit_bytes=12),
        Candidate("b", 100, 86, cost_units=3, benefit_bytes=10),
        Candidate("c", 100, 87, cost_units=2, benefit_bytes=9),
        Candidate("d", 100, 80, cost_units=7, benefit_bytes=20),
    ]
    result = exact_knapsack(items, 7)
    assert result["exact"] is True
    assert result["estimated_savings_bytes"] == 22
    assert set(result["selected_keys"]) == {"a", "b"}
    assert result["estimated_encode_cost_units"] <= 7


def test_qubo_factorized_energy_matches_expanded_binary_qubo() -> None:
    items = [
        Candidate("a", 1024, 500, cost_units=1, benefit_bytes=500),
        Candidate("b", 1024, 700, cost_units=2, benefit_bytes=300),
    ]
    budget = 2
    definition = _qubo_definition(items, budget)
    eligible = definition["eligible"]
    weights = definition["weights"]
    linear = definition["linear"]
    penalty = definition["penalty_lambda"]
    constant = penalty * budget * budget
    variable_count = len(weights)

    for mask in range(1 << variable_count):
        bits = [(mask >> i) & 1 for i in range(variable_count)]
        expanded = constant + sum(linear[i] * bits[i] for i in range(variable_count))
        for i in range(variable_count):
            for j in range(i + 1, variable_count):
                expanded += 2.0 * penalty * weights[i] * weights[j] * bits[i] * bits[j]
        selected = {i for i in range(len(eligible)) if bits[i]}
        slack = sum(
            weights[len(eligible) + j] * bits[len(eligible) + j]
            for j in range(variable_count - len(eligible))
        )
        factored = _qubo_energy(selected, slack, eligible, budget, penalty)
        assert abs(expanded - factored) < 1e-8


def test_simulated_annealing_returns_feasible_deterministic_candidate() -> None:
    items = [
        Candidate("a", 4096, 1000, cost_units=4, benefit_bytes=3092),
        Candidate("b", 4096, 1500, cost_units=3, benefit_bytes=2592),
        Candidate("c", 4096, 2000, cost_units=2, benefit_bytes=2092),
        Candidate("d", 4096, 3000, cost_units=1, benefit_bytes=1092),
    ]
    first = simulated_annealing_qubo(items, 5, 4000, seed=73)
    second = simulated_annealing_qubo(items, 5, 4000, seed=73)
    assert first == second
    assert first["feasible"] is True
    assert first["estimated_encode_cost_units"] <= 5
    assert first["qubo_coefficient_sha256"]
    assert len(first["qubo_coefficient_sha256"]) == 64


def test_planned_writer_uses_real_rfs2_writer_and_preserves_dedup_roundtrip(tmp_path) -> None:
    chunk_a = b"A" * 64
    chunk_b = bytes(range(64))
    payload = chunk_a + chunk_b + chunk_a
    plan = {}
    for chunk in (chunk_a, chunk_b):
        key = hashlib.sha256(chunk).hexdigest()
        plan[key] = "deflate" if len(zlib.compress(chunk, 6)) < len(chunk) - 4 else "raw"

    archive = tmp_path / "qopt-planned.rfs2"
    writer = PlannedRFS2Writer(
        archive, codec_plan=plan, max_chunk_bytes=64, paged_index=True,
        parallel_workers=2, max_pending_chunks=3,
    )
    with writer:
        writer.add_tensor_stream(
            "weights", [payload[:41], payload[41:101], payload[101:]],
            dtype="U8", shape=(len(payload),), codec="auto",
        )
        writer.finalize()

    assert set(writer._qopt_seen) == set(plan)
    assert sum(writer._qopt_seen.values()) == 3
    with RFS2Reader(archive, parallel_workers=2) as reader:
        assert reader.verify_integrity()
        assert reader.read_tensor("weights") == payload
        assert reader.verify_all()["ok"] is True
