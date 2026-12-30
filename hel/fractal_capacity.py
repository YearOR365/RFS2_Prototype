"""Dataset-aware capacity planning for HEL Fractal Instruct.

The governor proposes bounded architecture experiments. It never mutates model
weights, builds blocks, changes optimizer state, or writes RFS2. The HEL trainer
remains the only owner of candidate construction and publication.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

POLICY_VERSION = "HEL-FRACTAL-INFORMATION-PRESSURE-v1"
PROFILE_VERSION = "HEL-DATASET-INFORMATION-PROFILE-v1"


def _finite_nonnegative(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not math.isfinite(result) or result < 0:
        return float(default)
    return result


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def normalized_entropy(counts: Mapping[Any, Any] | None) -> float | None:
    """Shannon entropy normalized by log2(category_count); None means unavailable."""
    if not isinstance(counts, Mapping):
        return None
    values = [_finite_nonnegative(value) for value in counts.values()]
    values = [value for value in values if value > 0]
    if not values:
        return 0.0
    if len(values) <= 1:
        return 0.0
    total = sum(values)
    entropy = -sum((value / total) * math.log2(value / total) for value in values)
    return _clamp(entropy / math.log2(len(values)))


def _normalized_entropy_from_histogram(histogram: Any) -> float | None:
    if not isinstance(histogram, list) or not histogram:
        return None
    values = [_finite_nonnegative(item) for item in histogram]
    total = sum(values)
    if total <= 0:
        return None
    nonzero = [value for value in values if value > 0]
    if len(nonzero) <= 1:
        return 0.0
    entropy = -sum((value / total) * math.log2(value / total) for value in nonzero)
    # HEL has 256 data-byte values, so the fixed maximum entropy is 8 bits.
    return _clamp(entropy / 8.0)


def build_dataset_capacity_profile(dataset_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize legacy or profiled RFS2 dataset metadata into capacity signals.

    File size is only a saturating volume term. Diversity, deduplicated prompt
    groups, target-byte entropy and source/domain balance have separate terms.
    Missing legacy measurements are labelled and treated neutrally, not invented.
    """
    if not isinstance(dataset_metadata, Mapping):
        raise TypeError("dataset_metadata must be a mapping")

    info = dataset_metadata.get("information_profile")
    if not isinstance(info, Mapping):
        info = {}

    record_count = int(_finite_nonnegative(dataset_metadata.get("records", 0)))
    source_manifest = dataset_metadata.get("source_manifest")
    if isinstance(source_manifest, list):
        source_counts = {
            str(item.get("source_id", index)): _finite_nonnegative(
                item.get("unique_records", item.get("parsed_unique_records", 0))
            )
            for index, item in enumerate(source_manifest)
            if isinstance(item, Mapping)
        }
        source_entropy = normalized_entropy(source_counts)
        source_count = len(source_counts)
    else:
        source_entropy = None
        source_count = 1 if dataset_metadata.get("source_name") else 0

    domain_counts = info.get("domain_counts")
    domain_entropy = (
        normalized_entropy(domain_counts)
        if isinstance(domain_counts, Mapping) and domain_counts
        else None
    )
    domain_count = len(domain_counts) if isinstance(domain_counts, Mapping) else 0

    unique_prompts_raw = info.get("unique_prompt_groups")
    if unique_prompts_raw is None:
        unique_prompts = None
        prompt_diversity = None
    else:
        unique_prompts = int(_finite_nonnegative(unique_prompts_raw))
        prompt_diversity = _clamp(unique_prompts / max(1, record_count))

    byte_entropy = _normalized_entropy_from_histogram(info.get("assistant_byte_histogram"))
    if byte_entropy is None:
        byte_entropy = _clamp(_finite_nonnegative(info.get("answer_byte_entropy_normalized", 0.5)))
        byte_entropy_available = "answer_byte_entropy_normalized" in info
    else:
        byte_entropy_available = True

    trigram_raw = info.get("answer_trigram_occupancy")
    trigram_occupancy = (
        _clamp(_finite_nonnegative(trigram_raw)) if trigram_raw is not None else None
    )
    answer_length_cv_raw = info.get("answer_length_cv")
    answer_length_cv = (
        _finite_nonnegative(answer_length_cv_raw)
        if answer_length_cv_raw is not None else None
    )
    answer_length_variability = (
        _clamp(answer_length_cv / 1.5)
        if answer_length_cv is not None else None
    )

    target_bytes = int(_finite_nonnegative(
        info.get("assistant_target_bytes", dataset_metadata.get("assistant_target_bytes", 0))
    ))
    if target_bytes <= 0:
        # Legacy fallback is deliberately labelled: token_count includes prompts.
        target_bytes = int(_finite_nonnegative(dataset_metadata.get("token_count", 0)) * 0.5)
        target_bytes_basis = "legacy-half-token-count-proxy"
    else:
        target_bytes_basis = "deduplicated-assistant-target-bytes-including-eos"

    parse_ratio = _clamp(_finite_nonnegative(dataset_metadata.get("parse_ratio", 0.8)))
    duplicates = _finite_nonnegative(dataset_metadata.get("duplicates_removed", 0))
    nonempty = max(1.0, _finite_nonnegative(dataset_metadata.get("nonempty_source_records", 0)))
    duplicate_ratio = _clamp(duplicates / nonempty)

    prompt_signal = 0.5 if prompt_diversity is None else prompt_diversity
    domain_signal = 0.5 if domain_entropy is None else domain_entropy
    source_signal = 0.5 if source_entropy is None else source_entropy
    trigram_signal = 0.5 if trigram_occupancy is None else trigram_occupancy
    length_signal = 0.5 if answer_length_variability is None else answer_length_variability

    # Independent statistical dimensions. Large repeated sources cannot win
    # merely by containing many copies of the same examples.
    diversity_signal = _clamp(
        0.28 * prompt_signal
        + 0.22 * byte_entropy
        + 0.16 * domain_signal
        + 0.13 * source_signal
        + 0.10 * trigram_signal
        + 0.11 * length_signal
    )
    data_quality_signal = _clamp(parse_ratio * (1.0 - 0.35 * duplicate_ratio))
    volume_signal = _clamp(
        math.log1p(target_bytes / (1024.0 * 1024.0)) / math.log1p(512.0)
    )
    information_load = _clamp(
        (volume_signal * (0.20 + 0.80 * diversity_signal) * data_quality_signal) ** (1.0 / 3.0)
        if volume_signal > 0 and data_quality_signal > 0 else 0.0
    )

    return {
        "profile_version": str(info.get("profile_version", "legacy-inferred-v1")),
        "profile_confidence": "measured" if info.get("profile_version") == PROFILE_VERSION else "legacy-or-partial",
        "records": record_count,
        "source_count": source_count,
        "domain_count": domain_count,
        "unique_prompt_groups": unique_prompts,
        "assistant_target_bytes": target_bytes,
        "assistant_target_bytes_basis": target_bytes_basis,
        "prompt_diversity": prompt_diversity,
        "answer_byte_entropy_normalized": byte_entropy,
        "answer_byte_entropy_measured": byte_entropy_available,
        "source_entropy_normalized": source_entropy,
        "domain_entropy_normalized": domain_entropy,
        "answer_trigram_occupancy": trigram_occupancy,
        "answer_length_cv": answer_length_cv,
        "answer_length_variability": answer_length_variability,
        "parse_ratio": parse_ratio,
        "duplicate_ratio": duplicate_ratio,
        "volume_signal": volume_signal,
        "diversity_signal": diversity_signal,
        "data_quality_signal": data_quality_signal,
        "information_load": information_load,
    }


def plan_growth_capacity(
    dataset_metadata: Mapping[str, Any],
    validation_report: Mapping[str, Any],
    *,
    max_growth_rounds: int = 8,
    heads: int = 6,
    base_width_increment: int = 48,
    base_rank_increment: int = 16,
    minimum_pressure: float = 0.08,
) -> dict[str, Any]:
    """Create a bounded candidate budget from information load and holdout demand.

    The output is a proposal budget, not a promise to add that many blocks.
    Every candidate must still pass the trainer's held-out improvement,
    per-stratum regression and runtime resource gates.
    """
    if isinstance(max_growth_rounds, bool) or not 0 <= int(max_growth_rounds) <= 32:
        raise ValueError("max_growth_rounds must be between 0 and 32")
    if isinstance(heads, bool) or int(heads) <= 0:
        raise ValueError("heads must be positive")
    if int(base_width_increment) <= 0 or int(base_rank_increment) <= 0:
        raise ValueError("base width/rank increments must be positive")
    if not math.isfinite(float(minimum_pressure)) or not 0.0 <= float(minimum_pressure) < 1.0:
        raise ValueError("minimum_pressure must be finite and in [0, 1)")
    if not isinstance(validation_report, Mapping) or not bool(validation_report.get("full_split", False)):
        raise ValueError("adaptive capacity planning requires complete held-out validation")

    mean_loss = _finite_nonnegative(validation_report.get("mean_loss"), default=float("nan"))
    if not math.isfinite(mean_loss):
        raise ValueError("validation_report.mean_loss must be finite and non-negative")

    profile = build_dataset_capacity_profile(dataset_metadata)
    loss_demand = _clamp(mean_loss / 2.5)
    strata = validation_report.get("strata")
    if isinstance(strata, Mapping) and len(strata) >= 2:
        values = [_finite_nonnegative(value) for value in strata.values()]
        spread = max(values) - min(values) if values else 0.0
        imbalance_demand = _clamp(spread / max(0.25, mean_loss))
    else:
        spread = None
        imbalance_demand = 0.5

    validation_demand = _clamp(0.72 * loss_demand + 0.28 * imbalance_demand)
    pressure = _clamp(profile["information_load"] * validation_demand)

    proposal_reason = "eligible_for_candidate_experiments"
    if int(max_growth_rounds) == 0:
        proposals = 0
        proposal_reason = "growth_disabled_by_resource_or_run_budget"
    elif profile["profile_confidence"] != "measured":
        # Legacy file-size/token-count proxies are insufficient evidence for
        # increasing architecture capacity. Base training remains available.
        proposals = 0
        proposal_reason = "measured_multi-source_dataset_profile_required"
    elif profile["data_quality_signal"] < 0.55:
        proposals = 0
        proposal_reason = "dataset_quality_below_growth_gate"
    elif pressure < float(minimum_pressure):
        proposals = 0
        proposal_reason = "information_pressure_below_growth_threshold"
    else:
        scaled = (pressure - float(minimum_pressure)) / max(1e-12, 1.0 - float(minimum_pressure))
        proposals = min(
            int(max_growth_rounds),
            max(1, int(math.ceil(scaled * int(max_growth_rounds)))),
        )

    diversity = float(profile["diversity_signal"])
    raw_width = float(base_width_increment) * (0.65 + 0.70 * diversity)
    width_increment = max(
        int(heads),
        int(round(raw_width / int(heads))) * int(heads),
    )
    rank_increment = max(
        8,
        int(round(float(base_rank_increment) * (0.70 + 0.60 * diversity))),
    )

    return {
        "policy": POLICY_VERSION,
        "proposal_budget": proposals,
        "decision": "propose" if proposals else "do-not-grow",
        "proposal_reason": proposal_reason,
        "max_growth_rounds": int(max_growth_rounds),
        "minimum_pressure": float(minimum_pressure),
        "pressure_score": pressure,
        "information_load": profile["information_load"],
        "validation_demand": validation_demand,
        "validation_loss_demand": loss_demand,
        "validation_stratum_imbalance": imbalance_demand,
        "validation_stratum_spread": spread,
        "width_increment": width_increment,
        "rank_increment": rank_increment,
        "dataset_profile": profile,
        "acceptance_note": "A proposal is not an accepted block; each candidate still requires held-out improvement, regression and resource gates.",
    }
