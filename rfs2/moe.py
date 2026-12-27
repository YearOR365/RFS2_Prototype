"""Deterministic, budget-aware Mixture-of-Experts routing.

This is a transparent baseline router, not a learned gating network. It only
routes to published, available expert versions and applies hard resource and
capability constraints before scoring candidates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


class RoutingError(ValueError):
    """Raised when an MoE routing request is invalid or cannot be satisfied."""


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise RoutingError(f"{name} must be a non-negative number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RoutingError(f"{name} must be a non-negative number") from exc
    if not math.isfinite(result) or result < 0:
        raise RoutingError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class ExpertProfile:
    agent_id: str
    version: str
    executor_id: str
    capabilities: frozenset[str]
    quality_score: float
    estimated_latency_ms: float = 0.0
    estimated_memory_bytes: int = 0
    cost_units: float = 0.0
    reliability_score: float = 1.0
    available: bool = True
    status: str = "published"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("agent_id", "version", "executor_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise RoutingError(f"{name} must be a non-empty string")
        quality = _finite_nonnegative(self.quality_score, "quality_score")
        reliability = _finite_nonnegative(self.reliability_score, "reliability_score")
        if quality > 1 or reliability > 1:
            raise RoutingError("quality_score and reliability_score must be between 0 and 1")
        _finite_nonnegative(self.estimated_latency_ms, "estimated_latency_ms")
        memory = _finite_nonnegative(self.estimated_memory_bytes, "estimated_memory_bytes")
        if int(memory) != memory:
            raise RoutingError("estimated_memory_bytes must be an integer")
        _finite_nonnegative(self.cost_units, "cost_units")
        if not isinstance(self.available, bool):
            raise RoutingError("available must be boolean")
        if self.status not in {"candidate", "validated", "published", "deprecated", "rejected"}:
            raise RoutingError("Unknown agent publication state")
        if not all(isinstance(item, str) and item for item in self.capabilities):
            raise RoutingError("capabilities must contain non-empty strings")

    @classmethod
    def from_agent_version(cls, agent: Any) -> "ExpertProfile":
        resources = dict(getattr(agent, "resources", {}) or {})
        return cls(
            agent_id=str(agent.agent_id),
            version=str(agent.version),
            executor_id=str(agent.executor_id),
            capabilities=frozenset(agent.capabilities),
            quality_score=float(agent.quality_score),
            estimated_latency_ms=float(resources.get("estimated_latency_ms", 0.0)),
            estimated_memory_bytes=(
                int(resources.get("estimated_memory_bytes", 0))
                + int(resources.get("resident_memory_bytes", 0))
            ),
            cost_units=float(resources.get("cost_units", 0.0)),
            reliability_score=float(resources.get("reliability_score", 1.0)),
            available=bool(resources.get("available", True)),
            status=str(agent.status),
            metadata={
                "artifact_uri": str(agent.artifact_uri),
                "artifact_sha256": str(agent.artifact_sha256),
            },
        )


@dataclass(frozen=True)
class RouteWeights:
    capability: float = 0.25
    quality: float = 0.35
    latency: float = 0.15
    memory: float = 0.10
    cost: float = 0.10
    reliability: float = 0.05

    def normalized(self) -> dict[str, float]:
        values = {
            "capability": _finite_nonnegative(self.capability, "weight.capability"),
            "quality": _finite_nonnegative(self.quality, "weight.quality"),
            "latency": _finite_nonnegative(self.latency, "weight.latency"),
            "memory": _finite_nonnegative(self.memory, "weight.memory"),
            "cost": _finite_nonnegative(self.cost, "weight.cost"),
            "reliability": _finite_nonnegative(self.reliability, "weight.reliability"),
        }
        total = sum(values.values())
        if total <= 0:
            raise RoutingError("At least one route weight must be positive")
        return {key: value / total for key, value in values.items()}


@dataclass(frozen=True)
class RoutingRequest:
    required_capabilities: frozenset[str] = frozenset()
    top_k: int = 1
    max_latency_ms: float | None = None
    max_memory_bytes: int | None = None
    max_cost_units: float | None = None
    min_quality: float = 0.0
    min_reliability: float = 0.0
    weights: RouteWeights = field(default_factory=RouteWeights)

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise RoutingError("top_k must be a positive integer")
        for value, name in (
            (self.max_latency_ms, "max_latency_ms"),
            (self.max_memory_bytes, "max_memory_bytes"),
            (self.max_cost_units, "max_cost_units"),
        ):
            if value is not None:
                numeric = _finite_nonnegative(value, name)
                if name == "max_memory_bytes" and (
                    isinstance(value, bool) or not isinstance(value, int) or numeric != int(numeric)
                ):
                    raise RoutingError("max_memory_bytes must be a non-negative integer")
        for value, name in ((self.min_quality, "min_quality"), (self.min_reliability, "min_reliability")):
            score = _finite_nonnegative(value, name)
            if score > 1:
                raise RoutingError(f"{name} must be between 0 and 1")
        if not all(isinstance(item, str) and item for item in self.required_capabilities):
            raise RoutingError("required_capabilities must contain non-empty strings")
        self.weights.normalized()


@dataclass(frozen=True)
class RouteCandidate:
    agent_id: str
    version: str
    executor_id: str
    score: float
    component_scores: Mapping[str, float]
    reason: str


@dataclass(frozen=True)
class RoutingDecision:
    policy_id: str
    selected: tuple[RouteCandidate, ...]
    eligible_count: int
    rejected: tuple[Mapping[str, str], ...]
    request: RoutingRequest

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "eligible_count": self.eligible_count,
            "selected": [
                {
                    "agent_id": item.agent_id,
                    "version": item.version,
                    "executor_id": item.executor_id,
                    "score": item.score,
                    "component_scores": dict(item.component_scores),
                    "reason": item.reason,
                }
                for item in self.selected
            ],
            "rejected": [dict(item) for item in self.rejected],
            "request": {
                "required_capabilities": sorted(self.request.required_capabilities),
                "top_k": self.request.top_k,
                "max_latency_ms": self.request.max_latency_ms,
                "max_memory_bytes": self.request.max_memory_bytes,
                "max_cost_units": self.request.max_cost_units,
                "min_quality": self.request.min_quality,
                "min_reliability": self.request.min_reliability,
            },
        }


class MoERouter:
    """Hard-filter and deterministically rank published experts."""

    def __init__(
        self,
        *,
        policy_id: str = "deterministic-capability-v1",
        weights: RouteWeights | None = None,
    ) -> None:
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise RoutingError("policy_id must be a non-empty string")
        self.policy_id = policy_id
        self.weights = weights or RouteWeights()

    @staticmethod
    def _efficiency(value: float, budget: float | None, scale: float) -> float:
        reference = float(budget) if budget is not None and float(budget) > 0 else scale
        return 1.0 / (1.0 + value / max(reference, 1.0))

    def route(
        self,
        profiles: Iterable[ExpertProfile],
        request: RoutingRequest,
    ) -> RoutingDecision:
        if not isinstance(request, RoutingRequest):
            raise RoutingError("request must be a RoutingRequest")
        weights = request.weights.normalized()
        eligible: list[RouteCandidate] = []
        rejected: list[Mapping[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for profile in profiles:
            identity = (profile.agent_id, profile.version)
            if identity in seen:
                rejected.append({
                    "agent_id": profile.agent_id,
                    "version": profile.version,
                    "reason": "duplicate profile",
                })
                continue
            seen.add(identity)
            reason = None
            if profile.status != "published":
                reason = "not published"
            elif not profile.available:
                reason = "unavailable"
            elif not request.required_capabilities.issubset(profile.capabilities):
                missing = sorted(request.required_capabilities - profile.capabilities)
                reason = "missing capabilities: " + ", ".join(missing)
            elif profile.quality_score < request.min_quality:
                reason = "quality below minimum"
            elif profile.reliability_score < request.min_reliability:
                reason = "reliability below minimum"
            elif request.max_latency_ms is not None and profile.estimated_latency_ms > request.max_latency_ms:
                reason = "latency budget exceeded"
            elif request.max_memory_bytes is not None and profile.estimated_memory_bytes > request.max_memory_bytes:
                reason = "memory budget exceeded"
            elif request.max_cost_units is not None and profile.cost_units > request.max_cost_units:
                reason = "cost budget exceeded"
            if reason is not None:
                rejected.append({
                    "agent_id": profile.agent_id,
                    "version": profile.version,
                    "reason": reason,
                })
                continue

            components = {
                "capability": 1.0,
                "quality": profile.quality_score,
                "latency": self._efficiency(profile.estimated_latency_ms, request.max_latency_ms, 1000.0),
                "memory": self._efficiency(float(profile.estimated_memory_bytes), request.max_memory_bytes, float(1024**3)),
                "cost": self._efficiency(profile.cost_units, request.max_cost_units, 1.0),
                "reliability": profile.reliability_score,
            }
            score = sum(weights[key] * components[key] for key in weights)
            eligible.append(RouteCandidate(
                agent_id=profile.agent_id,
                version=profile.version,
                executor_id=profile.executor_id,
                score=score,
                component_scores=components,
                reason="published, available, capability-compatible and within resource budgets",
            ))

        eligible.sort(key=lambda item: (
            -item.score,
            -item.component_scores["quality"],
            -item.component_scores["reliability"],
            item.agent_id,
            item.version,
        ))
        return RoutingDecision(
            policy_id=self.policy_id,
            selected=tuple(eligible[:request.top_k]),
            eligible_count=len(eligible),
            rejected=tuple(rejected),
            request=request,
        )


__all__ = [
    "ExpertProfile", "MoERouter", "RouteCandidate", "RouteWeights",
    "RoutingDecision", "RoutingError", "RoutingRequest",
]
