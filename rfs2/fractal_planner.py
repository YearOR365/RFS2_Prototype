"""Bounded-beam F7 global graph planning for fractal storage."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class FractalPlannerConfig:
    beam_width: int = 32
    window_blocks: int = 128
    max_candidates_per_target: int = 16
    max_graph_depth: int = 32
    max_source_fanout: int = 64
    max_working_bytes_per_edge: int = 256 * 1024 * 1024
    byte_weight: float = 1.0
    decode_weight: float = 0.05
    memory_weight: float = 0.05
    read_amplification_weight: float = 0.1
    fanout_weight: float = 0.1
    depth_weight: float = 0.05
    expected_read_frequency: float = 1.0
    allow_controlled_loss: bool = False
    max_relative_l2: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "beam_width", "window_blocks", "max_candidates_per_target",
            "max_graph_depth", "max_source_fanout", "max_working_bytes_per_edge",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "byte_weight", "decode_weight", "memory_weight",
            "read_amplification_weight", "fanout_weight", "depth_weight",
            "expected_read_frequency",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or float(value) < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if not isinstance(self.allow_controlled_loss, bool):
            raise ValueError("allow_controlled_loss must be a boolean")
        if self.max_relative_l2 is not None:
            value = self.max_relative_l2
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or float(value) < 0
            ):
                raise ValueError("max_relative_l2 must be finite and non-negative")
        if self.allow_controlled_loss and self.max_relative_l2 is None:
            raise ValueError(
                "controlled-loss planning requires an explicit max_relative_l2"
            )


@dataclass
class _BeamState:
    score: float
    decisions: tuple[dict[str, Any], ...]
    depth_by_order: dict[int, int]
    fanout_by_order: dict[int, int]


def _candidate_is_allowed(
    candidate: Mapping[str, Any], config: FractalPlannerConfig
) -> bool:
    mode = candidate.get("mode")
    if mode == "LOSSLESS_DOMAIN_REF":
        return candidate.get("quality_gate") == "BYTE_EXACT"
    if mode != "CONTROLLED_LOSS_AFFINE" or not config.allow_controlled_loss:
        return False
    error = candidate.get("relative_l2_error")
    return (
        bool(candidate.get("quality_approved", False))
        and isinstance(error, (int, float)) and not isinstance(error, bool)
        and math.isfinite(float(error))
        and float(error) <= float(config.max_relative_l2)
    )


def _decision_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    source_order = item.get("source_order")
    return (
        int(item["target_order"]),
        str(item["target_block_id"]),
        str(item["choice"]),
        -1 if source_order is None else int(source_order),
        str(item.get("transform", "")),
        str(item.get("mode", "")),
    )


def _edge_objective(
    candidate: Mapping[str, Any],
    source_depth: int,
    next_fanout: int,
    read_frequency: float,
    config: FractalPlannerConfig,
) -> tuple[float, dict[str, Any]]:
    storage_bytes = int(candidate["candidate_estimated_bytes"])
    source_bytes = int(candidate.get("source_variant_raw_bytes", 0))
    residual_bytes = int(candidate.get("raw_residual_bytes") or 0)
    working_bytes = source_bytes + residual_bytes
    depth = source_depth + 1
    decode_work = source_bytes * max(1, source_depth) + residual_bytes
    read_amplification = depth * (
        1.0 + residual_bytes / float(max(1, source_bytes))
    )
    fanout_work = float(next_fanout * next_fanout) * max(1, source_bytes)
    objective = (
        config.byte_weight * storage_bytes
        + config.decode_weight * decode_work * read_frequency
        + config.memory_weight * working_bytes
        + config.read_amplification_weight
          * read_amplification * max(1, source_bytes) * read_frequency
        + config.fanout_weight * fanout_work * read_frequency
        + config.depth_weight * depth * max(1, source_bytes) * read_frequency
    )
    return objective, {
        "estimated_storage_bytes": storage_bytes,
        "estimated_working_bytes": working_bytes,
        "estimated_decode_work_bytes": decode_work,
        "estimated_read_amplification": read_amplification,
        "graph_depth": depth,
        "source_fanout_after": next_fanout,
        "objective_cost": objective,
    }


def plan_fractal_graph(
    discovery_report: Mapping[str, Any],
    config: FractalPlannerConfig | None = None,
    *,
    baseline_bytes_by_target: Mapping[str, int] | None = None,
    read_frequency_by_target: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Plan a deterministic graph with bounded lookahead and LEAF fallbacks.

    This is an analysis planner, not an archive mutation API. It optimizes a
    weighted estimate of archive bytes, decode work, working memory, graph
    depth, source fanout and read amplification.
    """
    cfg = config or FractalPlannerConfig()
    if discovery_report.get("format") != "RFS2-FRACTAL-DISCOVERY":
        raise ValueError("Expected an RFS2-FRACTAL-DISCOVERY report")
    candidates = discovery_report.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Discovery report candidates must be a list")
    baseline_overrides = baseline_bytes_by_target or {}
    frequency_overrides = read_frequency_by_target or {}

    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    baseline_by_key: dict[tuple[int, str], int] = {}
    target_identity: dict[tuple[int, str], Mapping[str, Any]] = {}
    ignored_candidates = 0
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise TypeError("Each discovery candidate must be an object")
        target = candidate.get("target")
        source = candidate.get("source")
        if (
            not isinstance(target, Mapping) or not isinstance(target.get("block_id"), str)
            or not target["block_id"]
        ):
            raise ValueError("Candidate target must identify a non-empty block_id")
        if (
            not isinstance(source, Mapping) or not isinstance(source.get("block_id"), str)
            or not source["block_id"]
        ):
            raise ValueError("Candidate source must identify a non-empty block_id")
        target_order = candidate.get("target_order")
        source_order = candidate.get("source_order")
        if (
            isinstance(target_order, bool) or not isinstance(target_order, int)
            or isinstance(source_order, bool) or not isinstance(source_order, int)
            or source_order < 0 or source_order >= target_order
        ):
            raise ValueError("Every source_order must be a non-negative integer before target_order")
        key = (target_order, target["block_id"])
        grouped.setdefault(key, []).append(candidate)
        target_identity[key] = target
        baseline = baseline_overrides.get(target["block_id"], candidate.get("baseline_estimated_bytes"))
        if isinstance(baseline, bool) or not isinstance(baseline, int) or baseline < 0:
            raise ValueError(f"Target {target['block_id']} has no valid LEAF baseline")
        previous = baseline_by_key.get(key)
        if previous is not None and previous != baseline:
            raise ValueError(f"Candidates for {target['block_id']} disagree on LEAF baseline")
        baseline_by_key[key] = baseline

    target_keys = sorted(grouped)
    filtered: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for key in target_keys:
        allowed = [item for item in grouped[key] if _candidate_is_allowed(item, cfg)]
        ignored_candidates += len(grouped[key]) - len(allowed)
        allowed.sort(key=lambda item: (
            int(item.get("candidate_estimated_bytes", 2**63 - 1)),
            int(item.get("raw_residual_bytes") or 0),
            int(item.get("source_order", -1)),
            str(item.get("transform", "identity")),
            str(item.get("mode", "")),
            str(item["source"]["block_id"]),
        ))
        filtered[key] = allowed[:cfg.max_candidates_per_target]

    global_depth: dict[int, int] = {}
    global_fanout: dict[int, int] = {}
    committed: list[dict[str, Any]] = []
    objective_total = 0.0
    max_depth = 1
    max_fanout = 0
    window_count = 0

    for window_start in range(0, len(target_keys), cfg.window_blocks):
        window = target_keys[window_start:window_start + cfg.window_blocks]
        beam = [_BeamState(0.0, (), {}, {})]
        for target_order, target_id in window:
            key = (target_order, target_id)
            baseline = baseline_by_key[key]
            frequency = float(frequency_overrides.get(
                target_id, cfg.expected_read_frequency
            ))
            if not math.isfinite(frequency) or frequency < 0:
                raise ValueError(f"Read frequency for {target_id} must be finite and non-negative")

            options: list[tuple[Mapping[str, Any] | None, dict[str, Any]]] = []
            options.append((None, {
                "target_block_id": target_id,
                "target_order": target_order,
                "choice": "LEAF",
                "mode": "LEAF_FALLBACK",
                "source_block_id": None,
                "source_order": None,
                "transform": "identity",
                "estimated_storage_bytes": baseline,
                "estimated_savings_bytes": 0,
                "estimated_working_bytes": 0,
                "graph_depth": 1,
                "source_fanout_after": None,
                "exact": True,
                "encoder_eligible": True,
            }))
            for candidate in filtered[key]:
                source_bytes = int(candidate.get("source_variant_raw_bytes", 0))
                residual_bytes = int(candidate.get("raw_residual_bytes") or 0)
                working_bytes = source_bytes + residual_bytes
                if working_bytes > cfg.max_working_bytes_per_edge:
                    ignored_candidates += 1
                    continue
                options.append((candidate, {
                    "target_block_id": target_id,
                    "target_order": target_order,
                    "choice": "DOMAIN_REF",
                    "mode": str(candidate["mode"]),
                    "source_block_id": str(candidate["source"]["block_id"]),
                    "source_order": int(candidate["source_order"]),
                    "transform": str(candidate.get("transform", "identity")),
                    "estimated_storage_bytes": int(candidate["candidate_estimated_bytes"]),
                    "estimated_savings_bytes": baseline - int(candidate["candidate_estimated_bytes"]),
                    "estimated_working_bytes": working_bytes,
                    "graph_depth": None,
                    "source_fanout_after": None,
                    "exact": candidate.get("quality_gate") == "BYTE_EXACT",
                    "encoder_eligible": candidate.get("mode") == "LOSSLESS_DOMAIN_REF",
                }))

            expanded: list[_BeamState] = []
            for state in beam:
                for candidate, decision_template in options:
                    decision = dict(decision_template)
                    depth_map = dict(state.depth_by_order)
                    fanout_map = dict(state.fanout_by_order)
                    objective = 0.0
                    if candidate is None:
                        objective = (
                            cfg.byte_weight * baseline
                            + cfg.decode_weight * baseline * frequency
                            + cfg.memory_weight * baseline
                            + cfg.read_amplification_weight * baseline * frequency
                            + cfg.depth_weight * baseline * frequency
                        )
                        depth_map[target_order] = 1
                        decision["objective_cost"] = objective
                    else:
                        source_order = int(candidate["source_order"])
                        source_depth = depth_map.get(
                            source_order, global_depth.get(source_order, 1)
                        )
                        source_fanout = fanout_map.get(
                            source_order, global_fanout.get(source_order, 0)
                        )
                        next_fanout = source_fanout + 1
                        next_depth = source_depth + 1
                        if next_fanout > cfg.max_source_fanout or next_depth > cfg.max_graph_depth:
                            continue
                        objective, cost_fields = _edge_objective(
                            candidate, source_depth, next_fanout, frequency, cfg
                        )
                        decision.update(cost_fields)
                        decision["fingerprint_similarity"] = candidate.get("fingerprint_similarity")
                        decision["relative_l2_error"] = candidate.get("relative_l2_error", 0.0)
                        depth_map[target_order] = next_depth
                        fanout_map[source_order] = next_fanout

                    expanded.append(_BeamState(
                        state.score + objective,
                        state.decisions + (decision,),
                        depth_map,
                        fanout_map,
                    ))
            if not expanded:
                raise ValueError(
                    f"No feasible graph plan remains for target {target_id}; "
                    "increase graph depth, fanout or working-memory limits"
                )
            expanded.sort(key=lambda state: (
                state.score,
                tuple(_decision_key(item) for item in state.decisions),
            ))
            beam = expanded[:cfg.beam_width]

        winner = beam[0]
        committed.extend(winner.decisions)
        objective_total += winner.score
        global_depth.update(winner.depth_by_order)
        global_fanout.update(winner.fanout_by_order)
        max_depth = max(max_depth, max(winner.depth_by_order.values(), default=1))
        max_fanout = max(max_fanout, max(winner.fanout_by_order.values(), default=0))
        window_count += 1

    committed.sort(key=lambda item: (item["target_order"], item["target_block_id"]))
    leaf_baseline_bytes = 0
    selected_storage_bytes = 0
    for item in committed:
        selected_storage_bytes += int(item["estimated_storage_bytes"])
        leaf_baseline_bytes += baseline_by_key[
            (int(item["target_order"]), str(item["target_block_id"]))
        ]

    refs = [item for item in committed if item["choice"] == "DOMAIN_REF"]
    controlled = [item for item in refs if not item["exact"]]
    report_summary = discovery_report.get("summary", {})
    total_blocks = report_summary.get("block_count", len(target_keys))
    if isinstance(total_blocks, bool) or not isinstance(total_blocks, int) or total_blocks < len(target_keys):
        total_blocks = len(target_keys)

    return {
        "format": "RFS2-FRACTAL-GLOBAL-PLAN",
        "version": 1,
        "status": "ANALYSIS_ONLY",
        "objective": {
            "description": (
                "Weighted estimated archive bytes, decode work, explicit working "
                "memory, graph depth, source fanout and read amplification."
            ),
            "weights": {
                "bytes": cfg.byte_weight,
                "decode": cfg.decode_weight,
                "memory": cfg.memory_weight,
                "read_amplification": cfg.read_amplification_weight,
                "fanout": cfg.fanout_weight,
                "depth": cfg.depth_weight,
                "expected_read_frequency": cfg.expected_read_frequency,
            },
            "bounded_lookahead": True,
            "globally_optimal": False,
        },
        "config": {
            "beam_width": cfg.beam_width,
            "window_blocks": cfg.window_blocks,
            "max_candidates_per_target": cfg.max_candidates_per_target,
            "max_graph_depth": cfg.max_graph_depth,
            "max_source_fanout": cfg.max_source_fanout,
            "max_working_bytes_per_edge": cfg.max_working_bytes_per_edge,
            "allow_controlled_loss": cfg.allow_controlled_loss,
            "max_relative_l2": cfg.max_relative_l2,
        },
        "summary": {
            "candidate_targets_planned": len(committed),
            "unplanned_leaf_only_blocks": max(0, total_blocks - len(target_keys)),
            "domain_ref_count": len(refs),
            "controlled_loss_count": len(controlled),
            "lossless_exact_count": len(refs) - len(controlled),
            "leaf_fallback_count": len(committed) - len(refs),
            "leaf_baseline_bytes_for_planned_targets": leaf_baseline_bytes,
            "selected_storage_bytes_for_planned_targets": selected_storage_bytes,
            "estimated_savings_bytes": leaf_baseline_bytes - selected_storage_bytes,
            "objective_cost": objective_total,
            "maximum_graph_depth": max_depth,
            "maximum_source_fanout": max_fanout,
            "planning_windows": window_count,
            "ignored_candidates": ignored_candidates,
            "source_fanout": {
                str(order): count for order, count in sorted(global_fanout.items()) if count
            },
        },
        "decisions": committed,
        "limitations": [
            "The deterministic bounded-beam heuristic is not a proof of global optimality.",
            "Targets without discovery candidates are implicit LEAF-only blocks.",
            "Byte, decode, working-memory and read-amplification terms are estimates, not measured target-runtime costs.",
            "Lossless mode admits BYTE_EXACT DomainRef candidates only.",
            "Controlled-loss mode requires explicit approval and relative-L2 threshold; such decisions are RFSRF3-only and never RFSRF2 exact-writer compatible.",
            "The plan is analysis-only and does not mutate an archive or change the current local RFSRF2 encoder.",
        ],
    }


__all__ = ["FractalPlannerConfig", "plan_fractal_graph"]
