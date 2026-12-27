"""HEL cognitive controller over the RFS2 compute-family runtime.

The data/control graph remains acyclic. Bounded reflection is an outer
request-scoped controller loop: reasoning graph -> critic graph -> next pass.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from rfs2.agent_registry import AgentCatalog
from rfs2.compute_runtime import (
    ComputeExecutionResult,
    ComputeGraphRuntime,
    ExecutionBudget,
    ExecutionBudgetState,
    ExecutionContext,
)
from rfs2.family_graph import FamilyGraph
from rfs2.hel_memory import HELMemoryCatalog
from rfs2.moe import RoutingRequest

from .context import ContextCatalog, ContextPack
from .improvement import ImprovementPlanner, ImprovementPlannerError
from .modalities import ModalityPipeline, SUPPORTED_MODALITIES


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
    output_modality: str | None = None
    working_memory_ref: Mapping[str, Any] | None = None
    working_memory_ttl_seconds: int = 900
    context_budget_tokens: int = 0
    required_context_segment_ids: tuple[str, ...] = ()
    context_tags_all: tuple[str, ...] = ()
    context_tags_any: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name in ("task_id", "objective", "modality", "owner_scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise HELControllerError(f"{name} must be a non-empty string")
        if self.modality not in SUPPORTED_MODALITIES:
            raise HELControllerError(f"Unsupported task modality: {self.modality}")
        if self.output_modality is not None and self.output_modality not in SUPPORTED_MODALITIES:
            raise HELControllerError(f"Unsupported output modality: {self.output_modality}")
        if isinstance(self.max_reasoning_steps, bool) or not isinstance(self.max_reasoning_steps, int):
            raise HELControllerError("max_reasoning_steps must be an integer")
        if not 1 <= self.max_reasoning_steps <= 16:
            raise HELControllerError("max_reasoning_steps must be between 1 and 16")
        if (
            isinstance(self.min_accepted_quality, bool)
            or not isinstance(self.min_accepted_quality, (int, float))
            or not math.isfinite(float(self.min_accepted_quality))
            or not 0.0 <= float(self.min_accepted_quality) <= 1.0
        ):
            raise HELControllerError("min_accepted_quality must be between 0 and 1")
        if not isinstance(self.required_capabilities, (tuple, list)) or not all(
            isinstance(item, str) and item for item in self.required_capabilities
        ):
            raise HELControllerError("required_capabilities must be a sequence of non-empty strings")
        if (
            isinstance(self.working_memory_ttl_seconds, bool)
            or not isinstance(self.working_memory_ttl_seconds, int)
            or self.working_memory_ttl_seconds <= 0
        ):
            raise HELControllerError("working_memory_ttl_seconds must be a positive integer")
        if (
            isinstance(self.context_budget_tokens, bool)
            or not isinstance(self.context_budget_tokens, int)
            or self.context_budget_tokens < 0
        ):
            raise HELControllerError("context_budget_tokens must be a non-negative integer")
        for values in (
            self.required_context_segment_ids,
            self.context_tags_all,
            self.context_tags_any,
        ):
            if not isinstance(values, (tuple, list)) or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise HELControllerError("Context segment IDs and tags must be sequences of non-empty strings")
        if not isinstance(self.metadata, Mapping):
            raise HELControllerError("task metadata must be a mapping")
        for ref_name in ("input_ref", "working_memory_ref"):
            ref = getattr(self, ref_name)
            if ref is not None:
                if not isinstance(ref, Mapping):
                    raise HELControllerError(f"{ref_name} must be a mapping")
                required = {"provider", "uri", "key", "version", "data_kind"}
                missing = required - set(ref)
                if missing:
                    raise HELControllerError(
                        f"{ref_name} is missing fields: " + ", ".join(sorted(missing))
                    )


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
                    "reasoning_trace": [
                        event.to_dict() for event in item.reasoning.trace
                    ],
                    "critic_trace": (
                        [event.to_dict() for event in item.critic.trace]
                        if item.critic else []
                    ),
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
        context_catalog: ContextCatalog | None = None,
        improvement_planner: ImprovementPlanner | None = None,
        runtime_services: Mapping[str, Any] | None = None,
        modality_pipeline: ModalityPipeline | None = None,
        request_services: Mapping[str, Any] | None = None,
        max_total_wall_time_ms: int = 60_000,
        max_total_executor_calls: int = 256,
    ) -> None:
        if (
            isinstance(max_total_wall_time_ms, bool)
            or not isinstance(max_total_wall_time_ms, int)
            or max_total_wall_time_ms <= 0
            or isinstance(max_total_executor_calls, bool)
            or not isinstance(max_total_executor_calls, int)
            or max_total_executor_calls <= 0
        ):
            raise ValueError("HEL controller limits must be positive integers")
        if runtime.agent_catalog is None:
            runtime.agent_catalog = agent_catalog
        elif runtime.agent_catalog is not agent_catalog:
            raise ValueError("HELController and ComputeGraphRuntime must share one AgentCatalog instance")
        self.runtime = runtime
        self.agent_catalog = agent_catalog
        self.memory = memory if memory is not None else HELMemoryCatalog()
        self.context_catalog = context_catalog if context_catalog is not None else ContextCatalog()
        self.improvement_planner = (
            improvement_planner if improvement_planner is not None else ImprovementPlanner()
        )
        self.runtime_services = dict(runtime_services or {})
        self.modality_pipeline = modality_pipeline
        self.request_services = dict(request_services or {})
        self.max_total_wall_time_ms = max_total_wall_time_ms
        self.max_total_executor_calls = max_total_executor_calls

    @staticmethod
    def _resolve_context_tokenizer(
        graph: FamilyGraph,
        task: HELTask,
    ) -> tuple[str, str]:
        declared_id = task.metadata.get("context_tokenizer_id")
        declared_version = task.metadata.get("context_tokenizer_version")
        if declared_id is not None or declared_version is not None:
            if (
                not isinstance(declared_id, str) or not declared_id
                or not isinstance(declared_version, str) or not declared_version
            ):
                raise HELControllerError("Both context_tokenizer_id and context_tokenizer_version are required")
            return declared_id, declared_version

        pairs = {
            (
                str(node.spec.get("config", {}).get("tokenizer_id", "")),
                str(node.spec.get("config", {}).get("tokenizer_version", "")),
            )
            for node in graph.nodes.values()
            if node.node_type == "model_executor"
        }
        pairs.discard(("", ""))
        if len(pairs) != 1:
            raise HELControllerError(
                "Context packing requires one unambiguous tokenizer pair or explicit task metadata"
            )
        return next(iter(pairs))

    def _remaining_budget(
        self,
        base: ExecutionBudget,
        *,
        started_at: float,
        calls_used: int,
    ) -> ExecutionBudget:
        remaining_ms = self.max_total_wall_time_ms - int(
            (time.monotonic() - started_at) * 1000
        )
        remaining_calls = self.max_total_executor_calls - calls_used
        if remaining_ms <= 0:
            raise HELControllerError("HEL total request wall-time budget exceeded")
        if remaining_calls <= 0:
            raise HELControllerError("HEL total executor-call budget exceeded")
        return ExecutionBudget(
            max_nodes=base.max_nodes,
            max_depth=base.max_depth,
            max_calls=min(base.max_calls, remaining_calls),
            max_wall_time_ms=min(base.max_wall_time_ms, remaining_ms),
            max_estimated_memory_bytes=base.max_estimated_memory_bytes,
            max_trace_events=base.max_trace_events,
            max_router_candidates=base.max_router_candidates,
            max_data_reads=base.max_data_reads,
            max_data_writes=base.max_data_writes,
        )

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
        agent_version_pins: Mapping[str, str] | None = None,
    ) -> HELResponse:
        task.validate()
        graph_report = graph.validate()
        if reasoning_entry_node_id not in graph.nodes:
            raise HELControllerError(f"Unknown reasoning entry node: {reasoning_entry_node_id}")
        if critic_entry_node_id is not None and critic_entry_node_id not in graph.nodes:
            raise HELControllerError(f"Unknown critic entry node: {critic_entry_node_id}")

        started = time.monotonic()
        base_budget = execution_budget or ExecutionBudget()
        phase_count = task.max_reasoning_steps * (2 if critic_entry_node_id is not None else 1)
        request_budget = ExecutionBudget(
            max_nodes=base_budget.max_nodes * phase_count,
            max_depth=base_budget.max_depth,
            max_calls=self.max_total_executor_calls,
            max_wall_time_ms=self.max_total_wall_time_ms,
            max_estimated_memory_bytes=base_budget.max_estimated_memory_bytes,
            max_trace_events=base_budget.max_trace_events,
            max_router_candidates=base_budget.max_router_candidates,
            max_data_reads=base_budget.max_data_reads,
            max_data_writes=base_budget.max_data_writes,
        )
        request_budget_state = ExecutionBudgetState(
            request_budget,
            started_at=started,
        )
        request_execution_context = ExecutionContext(
            budget=request_budget,
            request_id=task.task_id,
            cancellation_check=cancellation_check,
            budget_state=request_budget_state,
        )
        input_payload = task.payload
        input_data_refs: tuple[Mapping[str, Any], ...] = ()
        modality_metadata: Mapping[str, Any] = {}
        if self.modality_pipeline is not None:
            supported = task.metadata.get("supported_input_modalities", sorted(SUPPORTED_MODALITIES))
            envelope = self.modality_pipeline.prepare_input(
                task.modality,
                task.payload,
                supported_modalities=supported,
                metadata=task.metadata.get("modality_metadata", {}),
            )
            input_payload = envelope.payload
            input_data_refs = envelope.data_refs
            modality_metadata = envelope.metadata

        # Resolve external input refs once; the providers return lazy views.
        resolved_input_ref = (
            self.runtime.read_data_ref(
                task.input_ref,
                ref_id=f"{task.task_id}:input",
                context=request_execution_context,
            )
            if task.input_ref is not None else None
        )
        resolved_modality_refs = [
            self.runtime.read_data_ref(
                ref,
                ref_id=f"{task.task_id}:modality:{index}",
                context=request_execution_context,
            )
            for index, ref in enumerate(input_data_refs)
        ]

        working_memory_record_id = None
        if task.working_memory_ref is not None:
            working_memory_record_id = hashlib.sha256(
                f"{task.task_id}:{task.owner_scope}:working".encode("utf-8")
            ).hexdigest()[:32]
            self.memory.add(
                working_memory_record_id,
                kind="working",
                owner_scope=task.owner_scope,
                data_ref=task.working_memory_ref,
                summary=f"Working state for HEL task: {task.objective[:256]}",
                tags=task.required_capabilities,
                source_refs=(dict(task.input_ref),) if task.input_ref else (),
                provenance={
                    "task_id": task.task_id,
                    "memory_role": "request_working_state",
                    "controller": "HELController-v1",
                },
                ttl_seconds=task.working_memory_ttl_seconds,
            )

        context_pack: ContextPack | None = None
        if task.context_budget_tokens > 0:
            tokenizer_id, tokenizer_version = self._resolve_context_tokenizer(graph, task)
            context_pack = self.context_catalog.pack(
                owner_scope=task.owner_scope,
                tokenizer_id=tokenizer_id,
                tokenizer_version=tokenizer_version,
                token_budget=task.context_budget_tokens,
                required_segment_ids=task.required_context_segment_ids,
                tags_all=task.context_tags_all,
                tags_any=task.context_tags_any,
            )

        request_services = {
            **self.request_services,
            "agent_catalog": self.agent_catalog,
            "memory_catalog": self.memory,
            "context_catalog": self.context_catalog,
            "improvement_planner": self.improvement_planner,
        }
        prior_attempt: Any = None
        critic_feedback = ""
        steps: list[HELReflectionStep] = []
        total_calls = 0
        total_nodes = 0
        total_elapsed = 0.0
        accepted = critic_entry_node_id is None
        final_output: Any = None
        final_quality: float | None = None
        self.memory.purge_expired_working()

        for index in range(1, task.max_reasoning_steps + 1):
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if elapsed_ms >= self.max_total_wall_time_ms:
                raise HELControllerError("HEL total request wall-time budget exceeded")
            if total_calls >= self.max_total_executor_calls:
                raise HELControllerError("HEL total executor-call budget exceeded")
            if cancellation_check is not None and cancellation_check():
                raise HELControllerError("HEL request was cancelled")

            memory_records = self.memory.search(
                owner_scope=task.owner_scope,
                kinds=("working", "episodic", "semantic", "skill"),
                tags_any=task.required_capabilities,
                limit=32,
            )
            memory_context = []
            for record in memory_records:
                memory_item = record.to_dict()
                memory_item["data_view"] = self.runtime.read_data_ref(
                    record.data_ref,
                    ref_id=f"{task.task_id}:memory:{record.record_id}",
                    context=request_execution_context,
                )
                memory_context.append(memory_item)

            context_segment_views = []
            if context_pack is not None:
                for segment in context_pack.segments:
                    context_segment_views.append({
                        **segment.to_dict(),
                        "data_view": self.runtime.read_data_ref(
                            segment.data_ref,
                            ref_id=f"{task.task_id}:context:{segment.segment_id}",
                            context=request_execution_context,
                        ),
                    })

            cycle_input = {
                "task": {
                    "task_id": task.task_id,
                    "owner_scope": task.owner_scope,
                    "objective": task.objective,
                    "modality": task.modality,
                    "output_modality": task.output_modality,
                    "payload": input_payload,
                    "input_ref": dict(task.input_ref) if task.input_ref else None,
                    "resolved_input_ref": resolved_input_ref,
                    "input_data_refs": [dict(item) for item in input_data_refs],
                    "input_data_views": resolved_modality_refs,
                    "modality_metadata": dict(modality_metadata),
                    "required_capabilities": list(task.required_capabilities),
                    "metadata": dict(task.metadata),
                },
                "memory_context": memory_context,
                "context_pack": context_pack.to_dict() if context_pack is not None else None,
                "context_segment_views": context_segment_views,
                "cycle": index,
                "previous_attempt": prior_attempt,
                "critic_feedback": critic_feedback,
            }
            per_cycle_budget = self._remaining_budget(
                base_budget, started_at=started, calls_used=total_calls
            )
            reasoning = self.runtime.execute(
                graph,
                reasoning_entry_node_id,
                inputs=cycle_input,
                routing_request=routing_request,
                budget=per_cycle_budget,
                request_id=f"{task.task_id}:reason:{index}",
                cancellation_check=cancellation_check,
                agent_version_pins=agent_version_pins,
                required_capabilities=frozenset(task.required_capabilities),
                request_services=request_services,
                budget_state=request_budget_state,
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
                    "context_pack": cycle_input["context_pack"],
                    "context_segment_views": context_segment_views,
                }
                critic_budget = self._remaining_budget(
                    base_budget, started_at=started, calls_used=total_calls
                )
                critic_result = self.runtime.execute(
                    graph,
                    critic_entry_node_id,
                    inputs=critic_input,
                    budget=critic_budget,
                    request_id=f"{task.task_id}:critic:{index}",
                    cancellation_check=cancellation_check,
                    agent_version_pins=agent_version_pins,
                    required_capabilities=frozenset(task.required_capabilities),
                    request_services=request_services,
                    budget_state=request_budget_state,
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
                    if (
                        isinstance(raw_quality, bool)
                        or not isinstance(raw_quality, (int, float))
                        or not math.isfinite(float(raw_quality))
                    ):
                        raise HELControllerError("Critic quality_score must be finite numeric")
                    quality_score = float(raw_quality)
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

        if (time.monotonic() - started) * 1000.0 > self.max_total_wall_time_ms:
            raise HELControllerError("HEL total request wall-time budget exceeded")

        if task.output_modality is not None:
            if self.modality_pipeline is None:
                raise HELControllerError("output_modality requires a configured ModalityPipeline")
            supported_outputs = task.metadata.get("supported_output_modalities", [task.output_modality])
            final_output = self.modality_pipeline.render_output(
                task.output_modality,
                final_output,
                supported_modalities=supported_outputs,
                metadata=task.metadata.get("output_modality_metadata", {}),
            )

        improvement_signal_id = None
        if not accepted and task.required_capabilities:
            improvement_sources = tuple(dict(item) for item in source_refs)
            if task.input_ref is not None:
                improvement_sources = (dict(task.input_ref),) + improvement_sources
            if context_pack is not None:
                improvement_sources += tuple(
                    dict(segment.data_ref) for segment in context_pack.segments
                )
            try:
                failure_signal = self.improvement_planner.record_failure(
                    task_id=task.task_id,
                    owner_scope=task.owner_scope,
                    objective_summary=task.objective,
                    requested_capabilities=task.required_capabilities,
                    pinned_agent_versions=dict(agent_version_pins or {}),
                    critic_feedback=steps[-1].feedback if steps else "No reflection step produced",
                    quality_score=final_quality,
                    source_refs=improvement_sources,
                    execution_trace=(
                        (
                            [
                                {"phase": "reasoning", **event.to_dict()}
                                for event in steps[-1].reasoning.trace
                            ]
                            + (
                                [
                                    {"phase": "critic", **event.to_dict()}
                                    for event in steps[-1].critic.trace
                                ]
                                if steps[-1].critic is not None else []
                            )
                        )[-128:]
                        if steps else []
                    ),
                )
                improvement_signal_id = failure_signal.signal_id
            except ImprovementPlannerError:
                # A missing capability/source signal must not turn a rejected
                # user request into a second failure path.
                improvement_signal_id = None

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
            durable_sources = tuple(dict(item) for item in source_refs)
            if not durable_sources:
                if task.input_ref is not None:
                    durable_sources = (dict(task.input_ref),)
                else:
                    durable_sources = (dict(remember_output_ref),)
            self.memory.add(
                record_id,
                kind="episodic",
                owner_scope=task.owner_scope,
                data_ref=remember_output_ref,
                summary=f"HEL task result: {task.objective[:256]}",
                tags=task.required_capabilities,
                source_refs=durable_sources,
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
                "trace_event_count": sum(
                    len(step.reasoning.trace) + (len(step.critic.trace) if step.critic else 0)
                    for step in steps
                ),
                "trace_truncated": any(
                    bool(result.metrics.get("trace_truncated", False))
                    for step in steps
                    for result in ((step.reasoning, step.critic) if step.critic else (step.reasoning,))
                ),
                "sum_cycle_elapsed_ms": total_elapsed,
                "total_wall_time_ms": (time.monotonic() - started) * 1000.0,
                "max_reasoning_steps": task.max_reasoning_steps,
                "accepted": accepted,
                "working_memory_record_id": working_memory_record_id,
                "improvement_signal_id": improvement_signal_id,
                "context_tokens": context_pack.token_count if context_pack is not None else 0,
                "context_segments": len(context_pack.segments) if context_pack is not None else 0,
                "execution_budget": request_budget_state.snapshot(),
                "input_modality": task.modality,
                "output_modality": task.output_modality,
            },
            memory_record_id=memory_record_id,
        )


__all__ = [
    "HELController", "HELControllerError", "HELReflectionStep",
    "HELResponse", "HELTask",
]
