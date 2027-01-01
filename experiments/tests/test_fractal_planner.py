"""F7 bounded global planner regression tests."""
from __future__ import annotations

import pytest

from rfs2 import FractalPlannerConfig, plan_fractal_graph


def _candidate(target_id, target_order, source_id, source_order, storage, *,
               mode="LOSSLESS_DOMAIN_REF", quality="BYTE_EXACT", error=0.0,
               approved=True):
    return {
        "target": {"block_id": target_id},
        "source": {"block_id": source_id},
        "target_order": target_order,
        "source_order": source_order,
        "mode": mode,
        "transform": "identity",
        "baseline_estimated_bytes": 100,
        "candidate_estimated_bytes": storage,
        "source_variant_raw_bytes": 100,
        "raw_residual_bytes": 0,
        "quality_gate": quality,
        "quality_approved": approved,
        "relative_l2_error": error,
        "fingerprint_similarity": 1.0,
    }


def test_f7_beam_accounts_for_source_fanout_not_only_local_cost() -> None:
    report = {
        "format": "RFS2-FRACTAL-DISCOVERY",
        "summary": {"block_count": 3},
        "candidates": [
            _candidate("B", 1, "A", 0, 10),
            _candidate("C", 2, "A", 0, 10),
            _candidate("C", 2, "B", 1, 150),
        ],
    }
    config = FractalPlannerConfig(
        beam_width=16, window_blocks=8, max_source_fanout=1,
        byte_weight=1.0, decode_weight=0, memory_weight=0,
        read_amplification_weight=0, fanout_weight=0, depth_weight=0,
    )
    result = plan_fractal_graph(report, config)
    decisions = {item["target_block_id"]: item for item in result["decisions"]}

    assert decisions["B"]["choice"] == "DOMAIN_REF"
    assert decisions["B"]["source_block_id"] == "A"
    assert decisions["C"]["choice"] == "LEAF"
    assert result["summary"]["maximum_source_fanout"] == 1
    assert result["summary"]["estimated_savings_bytes"] == 90


def test_f7_rejects_controlled_loss_unless_explicitly_approved_and_bounded() -> None:
    report = {
        "format": "RFS2-FRACTAL-DISCOVERY",
        "summary": {"block_count": 2},
        "candidates": [
            _candidate(
                "B", 1, "A", 0, 20, mode="CONTROLLED_LOSS_AFFINE",
                quality="WITHIN_DISCOVERY_BUDGET", error=0.01, approved=True,
            )
        ],
    }
    exact_only = plan_fractal_graph(report)
    assert exact_only["summary"]["domain_ref_count"] == 0

    allowed = plan_fractal_graph(
        report,
        FractalPlannerConfig(
            allow_controlled_loss=True, max_relative_l2=0.02,
        ),
    )
    decision = allowed["decisions"][0]
    assert decision["choice"] == "DOMAIN_REF"
    assert decision["encoder_eligible"] is False
    assert allowed["summary"]["controlled_loss_count"] == 1

    with pytest.raises(ValueError, match="requires an explicit max_relative_l2"):
        FractalPlannerConfig(allow_controlled_loss=True)


def test_f7_is_deterministic_and_leaf_fallback_is_always_available() -> None:
    report = {
        "format": "RFS2-FRACTAL-DISCOVERY",
        "summary": {"block_count": 2},
        "candidates": [_candidate("B", 1, "A", 0, 200)],
    }
    first = plan_fractal_graph(report)
    second = plan_fractal_graph(report)
    assert first == second
    assert first["decisions"][0]["choice"] == "LEAF"
    assert first["summary"]["estimated_savings_bytes"] == 0
