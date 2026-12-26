"""HEL cognitive controller over the RFS2 compute-family runtime.

The data/control graph remains acyclic. Bounded reflection is an outer
request-scoped controller loop: reasoning graph -> critic graph -> next pass.
No graph node can mutate agent publication or model weights through this loop.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from rfs2.agent_registry import AgentCatalog
from rfs2.compute_runtime import (
    ComputeExecutionResult,
    ComputeGraphRuntime,
    ExecutionBudget,
)
from rfs2.family_graph import FamilyGraph
from rfs2.hel_memory import HELMemoryCatalog
from rfs2.moe import RoutingRequest


class HELControllerError(RuntimeError):
    """Raised when a HEL request cannot be executed under its controller policy."""


@dataclass(frozen=True)
class HELTask:
    task_id: str
    objective: str
    modality: str = "text"
    payload: Any = None
    input_ref: Mapping[str, Any] | None = None
    owner_scope: str = "default"
    required_capabilities: tuple[str, ...] = ()
    max_reasoning_steps: int = 3
    min_accepted_quality: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name in ("task_id", "objective", "modality", "owner_scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise HELControllerError(f"{name} must be a non-empty string")
        if isinstance(self.max_reasoning_steps, bool) or not 1 <= self.max_reasoning_steps <= 16:
            raise HELControllerError("max_reasoning_steps must be between 1 and 16")
        if not 0.0 <= float(self.min_accepted_quality) <= 1.0:
            raise HELControllerError("min_accepted_quality must be between 0 and 1")
        if not all(isinstance(item, str) and item for item in self.required_capabilities):
            raise HELControllerError("required_capabilities must contain non-empty strings")
        if self.input_ref is not None:
            required = {"provider", "uri", "key", "version", "data_kind"}
            missing = required - set(self.input_ref)
            if missing:
                raise HELControllerError("input_ref is missing fields: " + ", ".join(sorted(missing)))


@dataclass(frozen=True)
class HELReflectionStep:
    step: int
    reasoning: ComputeExecutionResult
    critic: ComputeExecutionResult | None
    accepted: bool
    quality_score: float | None
    feedback: str


@dataclass(frozen=True)
class HELResponse:
    task_id: str
    output: Any
    accepted: bool
    quality_score: float | None
    steps: tuple[HELReflectionStep, ...]
    metrics: Mapping[str, Any]
    memory_record_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "output": self.output,
            "accepted": self.accepted,
            "quality_score": self.quality_score,
            "steps": [
                {
                    "step": item.step,
                    "accepted": item.accepted,
                    "quality_score": item.quality_score,
                    "feedback": item.feedback,
                    "reasoning_metrics": dict(item.reasoning.metrics),
                    "critic_metrics": dict(item.critic.metrics) if item.critic else None,
                    "route_decisions": [
                        decision.to_dict() for decision in item.reasoning.route_decisions
                    ],
                }
                for item in self.steps
            ],
            "metrics": dict(self.metrics),
            "memory_record_id": self.memory_record_id,
        }


class HELController:
    """Bounded cognitive loop using explicit RFS2 compute nodes."""

    def __init__(
        self,
        runtime: ComputeGraphRuntime,
        agent_catalog: AgentCatalog,
        memory: HELMemoryCatalog | None = None,
        *,
        max_total_wall_time_ms: int = 60_000,
        max_total_executor_calls: int = 256,
    ) -> None:
        if max_total_wall_time_ms <= 0 or max_total_executor_calls <= 0:
            raise ValueError("HEL controller limits must be positive")
        self.runtime = runtime
        self.agent_catalog = agent_catalog
        self.memory = memory or HELMemoryCatalog()
        self.max_total_wall_time_ms = max_total_wall_time_ms
        self.max_total_executor_calls = max_total_executor_calls

    def process(
        self,
        graph: FamilyGraph,
        task: HELTask,
        *,
        reasoning_entry_node_id: str,
        critic_entry_node_id: str | None = None,
        execution_budget: ExecutionBudget | None = None,
        routing_request: RoutingRequest | None = None,
        cancellation_check: Callable[[], bool] | None = None,
        remember_output_ref: Mapping[str, Any] | None = None,
        source_refs: tuple[Mapping[str, Any], ...] = (),
    ) -> HELResponse:
        task.validate()
        graph_report = graph.validate()
        if reasoning_entry_node_id not in graph.nodes:
            raise HELControllerError(f"Unknown reasoning entry node: {reasoning_entry_node_id}")
        if critic_entry_node_id is not None and critic_entry_node_id not in graph.nodes:
            raise HELControllerError(f"Unknown critic entry node: {critic_entry_node_id}")

        prior_attempt: Any = None
        critic_feedback = ""
        steps: list[HELReflectionStep] = []
        total_calls = 0
        total_nodes = 0
        total_elapsed = 0.0
        accepted = critic_entry_node_id is None
        final_output: Any = None
        final_quality: float | None = None
        started = time.monotonic()

        for index in range(1, task.max_reasoning_steps + 1):
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if elapsed_ms >= self.max_total_wall_time_ms:
                raise HELControllerError("HEL total request wall-time budget exceeded")
            if total_calls >= self.max_total_executor_calls:
                raise HELControllerError("HEL total executor-call budget exceeded")
            if cancellation_check is not None and cancellation_check():
                raise HELControllerError("HEL request was cancelled")

            memory_context = [
                record.to_dict()
                for record in self.memory.search(
                    owner_scope=task.owner_scope,
                    kinds=("episodic", "semantic", "skill"),
                    tags_any=task.required_capabilities,
                    limit=32,
                )
            ]
            cycle_input = {
                "task": {
                    "task_id": task.task_id,
                    "objective": task.objective,
                    "modality": task.modality,
                    "payload": task.payload,
                    "input_ref": dict(task.input_ref) if task.input_ref else None,
                    "required_capabilities": list(task.required_capabilities),
                    "metadata": dict(task.metadata),
                },
                "memory_context": memory_context,
                "cycle": index,
                "previous_attempt": prior_attempt,
                "critic_feedback": critic_feedback,
            }
            reasoning = self.runtime.execute(
                graph,
                reasoning_entry_node_id,
                inputs=cycle_input,
                routing_request=routing_request or RoutingRequest(
                    required_capabilities=frozenset(task.required_capabilities)
                ),
                budget=execution_budget or ExecutionBudget(),
                request_id=f"{task.task_id}:reason:{index}",
                cancellation_check=cancellation_check,
            )
            total_calls += int(reasoning.metrics.get("executor_call_count", 0))
            total_nodes += int(reasoning.metrics.get("executed_node_count", 0))
            total_elapsed += float(reasoning.metrics.get("elapsed_ms", 0.0))
            final_output = reasoning.output
            accepted_this_step = critic_entry_node_id is None
            quality_score: float | None = None
            feedback = ""
            critic_result: ComputeExecutionResult | None = None

            if critic_entry_node_id is not None:
                critic_input = {
                    "task": cycle_input["task"],
                    "candidate_output": reasoning.output,
                    "cycle": index,
                    "previous_feedback": critic_feedback,
                    "memory_context": memory_context,
                }
                critic_result = self.runtime.execute(
                    graph,
                    critic_entry_node_id,
                    inputs=critic_input,
                    budget=execution_budget or ExecutionBudget(),
                    request_id=f"{task.task_id}:critic:{index}",
                    cancellation_check=cancellation_check,
                )
                total_calls += int(critic_result.metrics.get("executor_call_count", 0))
                total_nodes += int(critic_result.metrics.get("executed_node_count", 0))
                total_elapsed += float(critic_result.metrics.get("elapsed_ms", 0.0))
                if not isinstance(critic_result.output, Mapping):
                    raise HELControllerError("Critic executor must return an object with accepted/feedback")
                raw_accepted = critic_result.output.get("accepted")
                if not isinstance(raw_accepted, bool):
                    raise HELControllerError("Critic output must contain a boolean 'accepted'")
                accepted_this_step = raw_accepted
                raw_quality = critic_result.output.get("quality_score")
                if raw_quality is not None:
                    try:
                        quality_score = float(raw_quality)
                    except (TypeError, ValueError) as exc:
                        raise HELControllerError("Critic quality_score must be numeric") from exc
                    if not 0.0 <= quality_score <= 1.0:
                        raise HELControllerError("Critic quality_score must be between 0 and 1")
                feedback = str(critic_result.output.get("feedback", ""))
                if quality_score is not None and quality_score < task.min_accepted_quality:
                    accepted_this_step = False
                prior_attempt = reasoning.output
                critic_feedback = feedback

            accepted = accepted_this_step
            final_quality = quality_score
            steps.append(HELReflectionStep(
                step=index,
                reasoning=reasoning,
                critic=critic_result,
                accepted=accepted_this_step,
                quality_score=quality_score,
                feedback=feedback,
            ))
            if accepted:
                break

        memory_record_id = None
        if remember_output_ref is not None:
            record_id = hashlib.sha256(
                f"{task.task_id}:{task.owner_scope}:episodic".encode("utf-8")
            ).hexdigest()[:32]
            provenance = {
                "task_id": task.task_id,
                "objective": task.objective,
                "accepted": accepted,
                "quality_score": final_quality,
                "controller": "HELController-v1",
            }
            self.memory.add(
                record_id,
                kind="episodic",
                owner_scope=task.owner_scope,
                data_ref=remember_output_ref,
                summary=f"HEL task result: {task.objective[:256]}",
                tags=task.required_capabilities,
                source_refs=source_refs or ((dict(task.input_ref),) if task.input_ref else (dict(remember_output_ref),)),
                provenance=provenance,
                confidence=final_quality if final_quality is not None else (1.0 if accepted else 0.5),
            )
            memory_record_id = record_id

        return HELResponse(
            task_id=task.task_id,
            output=final_output,
            accepted=accepted,
            quality_score=final_quality,
            steps=tuple(steps),
            metrics={
                "graph": graph_report,
                "reasoning_steps": len(steps),
                "executor_calls": total_calls,
                "executed_nodes": total_nodes,
                "sum_cycle_elapsed_ms": total_elapsed,
                "total_wall_time_ms": (time.monotonic() - started) * 1000.0,
                "max_reasoning_steps": task.max_reasoning_steps,
                "accepted": accepted,
            },
            memory_record_id=memory_record_id,
        )


__all__ = [
    "HELController", "HELControllerError", "HELReflectionStep",
    "HELResponse", "HELTask",
]
