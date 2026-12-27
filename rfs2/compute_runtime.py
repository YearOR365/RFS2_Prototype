"""Bounded execution runtime for the typed RFS2 Family Graph.

Graph metadata never imports or evaluates code. Applications explicitly
register trusted executor callables and data-provider adapters. Agent nodes
must be published in AgentCatalog before the runtime will execute them.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .agent_registry import AgentCatalog
from .family_graph import CONTROL_EDGE_TYPES, FamilyGraph, FamilyGraphError, GraphDomain, GraphNode
from .moe import ExpertProfile, MoERouter, RoutingDecision, RoutingRequest


class ComputeRuntimeError(RuntimeError):
    """Raised when graph execution cannot proceed safely."""


class ExecutionBudgetExceeded(ComputeRuntimeError):
    """Raised when an execution budget is exceeded."""


@dataclass(frozen=True)
class ExecutionBudget:
    max_nodes: int = 256
    max_depth: int = 32
    max_calls: int = 128
    max_wall_time_ms: int = 30_000
    max_estimated_memory_bytes: int = 8 * 1024**3
    max_trace_events: int = 20_000
    max_router_candidates: int = 4_096
    max_data_reads: int = 4_096
    max_data_writes: int = 4_096
    max_parallelism: int = 4

    def __post_init__(self) -> None:
        for name in (
            "max_nodes", "max_depth", "max_calls", "max_wall_time_ms",
            "max_estimated_memory_bytes", "max_trace_events",
            "max_router_candidates", "max_data_reads", "max_data_writes",
            "max_parallelism",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")




class ExecutionBudgetState:
    """Thread-safe counters shared by every graph phase of one HEL request."""

    def __init__(
        self,
        budget: ExecutionBudget,
        *,
        started_at: float | None = None,
    ) -> None:
        if not isinstance(budget, ExecutionBudget):
            raise TypeError("budget must be an ExecutionBudget")
        self.budget = budget
        self.started_at = time.monotonic() if started_at is None else float(started_at)
        self._lock = threading.RLock()
        self.started_nodes = 0
        self.executor_calls = 0
        self.data_reads = 0
        self.data_writes = 0
        self.router_candidates = 0
        self.trace_events = 0
        self.reserved_memory_bytes = 0
        self.peak_reserved_memory_bytes = 0
        self.persistent_memory_reservations: dict[str, int] = {}

    def _consume(self, attribute: str, amount: int, limit: int, label: str) -> int:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ComputeRuntimeError(f"{label} increment must be a positive integer")
        with self._lock:
            current = int(getattr(self, attribute))
            projected = current + amount
            if projected > limit:
                raise ExecutionBudgetExceeded(
                    f"{label} budget exceeded: {projected} > {limit}"
                )
            setattr(self, attribute, projected)
            return projected

    def consume_node(self) -> int:
        return self._consume("started_nodes", 1, self.budget.max_nodes, "Started node")

    def consume_executor_call(self) -> int:
        return self._consume("executor_calls", 1, self.budget.max_calls, "Executor call")

    def consume_data_read(self, limit: int) -> int:
        return self._consume("data_reads", 1, min(limit, self.budget.max_data_reads), "Data read")

    def refund_data_read(self) -> None:
        with self._lock:
            if self.data_reads > 0:
                self.data_reads -= 1

    def consume_data_write(self, limit: int) -> int:
        return self._consume("data_writes", 1, min(limit, self.budget.max_data_writes), "Data write")

    def consume_router_candidate(self, limit: int) -> int:
        return self._consume(
            "router_candidates", 1,
            min(limit, self.budget.max_router_candidates),
            "Router candidate",
        )

    def consume_trace_event(self) -> int:
        return self._consume(
            "trace_events", 1, self.budget.max_trace_events, "Execution trace event"
        )

    def reserve(self, amount: int, limit: int) -> int:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ComputeRuntimeError("Node memory estimate must be a non-negative integer")
        with self._lock:
            projected = self.reserved_memory_bytes + amount
            effective_limit = min(limit, self.budget.max_estimated_memory_bytes)
            if projected > effective_limit:
                raise ExecutionBudgetExceeded(
                    f"Estimated working-memory budget exceeded: {projected} > "
                    f"{effective_limit} bytes"
                )
            self.reserved_memory_bytes = projected
            self.peak_reserved_memory_bytes = max(self.peak_reserved_memory_bytes, projected)
            return projected

    def reserve_persistent(self, key: str, amount: int, limit: int) -> bool:
        if not isinstance(key, str) or not key.strip():
            raise ComputeRuntimeError("Persistent memory reservation key must be non-empty")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ComputeRuntimeError("Persistent memory estimate must be a non-negative integer")
        if amount == 0:
            return False
        with self._lock:
            previous = self.persistent_memory_reservations.get(key)
            if previous is not None:
                if previous != amount:
                    raise ComputeRuntimeError(
                        f"Persistent memory estimate changed within request for {key}"
                    )
                return False
            projected = self.reserved_memory_bytes + amount
            effective_limit = min(limit, self.budget.max_estimated_memory_bytes)
            if projected > effective_limit:
                raise ExecutionBudgetExceeded(
                    f"Persistent resident-memory budget exceeded: {projected} > "
                    f"{effective_limit} bytes"
                )
            self.persistent_memory_reservations[key] = amount
            self.reserved_memory_bytes = projected
            self.peak_reserved_memory_bytes = max(self.peak_reserved_memory_bytes, projected)
            return True

    def release(self, amount: int) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ComputeRuntimeError("Released memory estimate must be a non-negative integer")
        with self._lock:
            self.reserved_memory_bytes = max(0, self.reserved_memory_bytes - amount)

    def check_deadline(self) -> None:
        elapsed_ms = (time.monotonic() - self.started_at) * 1000.0
        if elapsed_ms > self.budget.max_wall_time_ms:
            raise ExecutionBudgetExceeded("Maximum request wall-time budget exceeded")

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "started_nodes": self.started_nodes,
                "executor_calls": self.executor_calls,
                "data_reads": self.data_reads,
                "data_writes": self.data_writes,
                "router_candidates": self.router_candidates,
                "trace_events": self.trace_events,
                "reserved_memory_bytes": self.reserved_memory_bytes,
                "persistent_memory_bytes": sum(self.persistent_memory_reservations.values()),
                "persistent_memory_reservation_count": len(self.persistent_memory_reservations),
                "peak_reserved_memory_bytes": self.peak_reserved_memory_bytes,
                "elapsed_ms": max(0.0, (time.monotonic() - self.started_at) * 1000.0),
                "max_parallelism": self.budget.max_parallelism,
            }

@dataclass(frozen=True)
class ExecutionTraceEvent:
    sequence: int
    request_id: str
    event_type: str
    timestamp: str
    node_id: str | None = None
    depth: int | None = None
    elapsed_ms: float | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "request_id": self.request_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "node_id": self.node_id,
            "depth": self.depth,
            "elapsed_ms": self.elapsed_ms,
            "details": dict(self.details),
        }


@dataclass
class ExecutionContext:
    budget: ExecutionBudget
    request_id: str
    cancellation_check: Callable[[], bool] | None = None
    agent_version_pins: Mapping[str, str] = field(default_factory=dict)
    required_capabilities: frozenset[str] = frozenset()
    services: Mapping[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)
    started_nodes: set[str] = field(default_factory=set)
    executed_nodes: set[str] = field(default_factory=set)
    active_nodes: set[str] = field(default_factory=set)
    outputs: dict[str, Any] = field(default_factory=dict)
    route_decisions: list[RoutingDecision] = field(default_factory=list)
    trace: list[ExecutionTraceEvent] = field(default_factory=list)
    trace_truncated: bool = False
    calls: int = 0
    reserved_memory_bytes: int = 0
    peak_reserved_memory_bytes: int = 0
    data_read_count: int = 0
    data_write_count: int = 0
    router_candidate_count: int = 0
    budget_state: ExecutionBudgetState | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _cancellation_lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
    )
    _thread_local: threading.local = field(default_factory=threading.local, init=False, repr=False)
    _parallel_slots: threading.BoundedSemaphore | None = field(default=None, init=False, repr=False)
    _node_flights: dict[str, threading.Event] = field(default_factory=dict, init=False, repr=False)
    _node_errors: dict[str, BaseException] = field(default_factory=dict, init=False, repr=False)
    _failure: BaseException | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.budget_state is None:
            self.budget_state = ExecutionBudgetState(
                self.budget,
                started_at=self.started_at,
            )
        if self.budget.max_parallelism > 1:
            # The caller thread executes one branch itself. A shared, non-blocking
            # semaphore bounds all additional worker threads across nested forks.
            self._parallel_slots = threading.BoundedSemaphore(
                self.budget.max_parallelism - 1
            )

    def before_data_read(self) -> None:
        self.check_deadline()
        assert self.budget_state is not None
        self.budget_state.consume_data_read(self.budget.max_data_reads)
        with self._lock:
            self.data_read_count += 1

    def before_data_block_read(self) -> None:
        """Reserve one physical archive/blob block read before attempting it."""
        self.before_data_read()

    def refund_empty_data_block_read(self) -> None:
        """Refund a reserved block slot when a lazy iterator reaches EOF."""
        assert self.budget_state is not None
        self.budget_state.refund_data_read()
        with self._lock:
            self.data_read_count = max(0, self.data_read_count - 1)

    def before_data_write(self) -> None:
        self.check_deadline()
        assert self.budget_state is not None
        self.budget_state.consume_data_write(self.budget.max_data_writes)
        with self._lock:
            self.data_write_count += 1

    def before_router_candidate(self) -> None:
        self.check_deadline()
        assert self.budget_state is not None
        self.budget_state.consume_router_candidate(self.budget.max_router_candidates)
        with self._lock:
            self.router_candidate_count += 1

    def record_event(
        self,
        event_type: str,
        *,
        node_id: str | None = None,
        depth: int | None = None,
        elapsed_ms: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ExecutionTraceEvent:
        with self._lock:
            if self.trace_truncated:
                return self.trace[-1]
            if len(self.trace) >= self.budget.max_trace_events - 1:
                self.trace_truncated = True
                event_type = "trace_truncated"
                safe_details = {
                    "max_trace_events": self.budget.max_trace_events,
                    "reason": "execution trace event limit reached",
                }
                node_id = None
                depth = None
                elapsed_ms = None
            else:
                safe_details = dict(details or {})
            assert self.budget_state is not None
            try:
                self.budget_state.consume_trace_event()
            except ExecutionBudgetExceeded:
                self.trace_truncated = True
                if self.trace:
                    return self.trace[-1]
                return ExecutionTraceEvent(
                    sequence=0,
                    request_id=self.request_id,
                    event_type="trace_truncated",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    details={
                        "max_trace_events": self.budget.max_trace_events,
                        "reason": "request-wide execution trace event limit reached",
                    },
                )
            event = ExecutionTraceEvent(
                sequence=len(self.trace) + 1,
                request_id=self.request_id,
                event_type=event_type,
                timestamp=datetime.now(timezone.utc).isoformat(),
                node_id=node_id,
                depth=depth,
                elapsed_ms=elapsed_ms,
                details=safe_details,
            )
            self.trace.append(event)
            return event

    def fail(self, error: BaseException) -> None:
        """Cancel undispatched work after the first branch failure."""
        with self._lock:
            if self._failure is None:
                self._failure = error

    @property
    def failure(self) -> BaseException | None:
        with self._lock:
            return self._failure

    def consume_executor_call(self) -> None:
        assert self.budget_state is not None
        with self._lock:
            if self.calls >= self.budget.max_calls:
                raise ExecutionBudgetExceeded("Maximum phase executor call count exceeded")
            self.budget_state.consume_executor_call()
            self.calls += 1

    def append_route_decision(self, decision: RoutingDecision) -> None:
        with self._lock:
            self.route_decisions.append(decision)

    def ordered_trace(self) -> tuple[ExecutionTraceEvent, ...]:
        """Return a stable node-grouped trace independent of thread completion order."""
        with self._lock:
            events = list(self.trace)

        def sort_key(event: ExecutionTraceEvent) -> tuple[int, str, int]:
            if event.event_type == "request_started":
                phase = 0
            elif event.event_type in {"request_completed", "request_failed"}:
                phase = 2
            elif event.event_type == "trace_truncated":
                phase = 3
            else:
                phase = 1
            return (phase, event.node_id or "", event.sequence)
        ordered = sorted(events, key=sort_key)
        return tuple(
            ExecutionTraceEvent(
                sequence=index,
                request_id=event.request_id,
                event_type=event.event_type,
                timestamp=event.timestamp,
                node_id=event.node_id,
                depth=event.depth,
                elapsed_ms=event.elapsed_ms,
                details=event.details,
            )
            for index, event in enumerate(ordered, start=1)
        )

    def snapshot_outputs(self) -> dict[str, Any]:
        with self._lock:
            return dict(sorted(self.outputs.items()))

    def ordered_route_decisions(self) -> tuple[RoutingDecision, ...]:
        with self._lock:
            decisions = list(self.route_decisions)
        return tuple(sorted(
            decisions,
            key=lambda item: (
                item.policy_id,
                tuple((candidate.agent_id, candidate.version) for candidate in item.selected),
                item.eligible_count,
            ),
        ))

    def check(
        self,
        depth: int,
        *,
        starting_node: bool = True,
        node_id: str | None = None,
    ) -> None:
        if depth > self.budget.max_depth:
            raise ExecutionBudgetExceeded("Maximum graph execution depth exceeded")
        self.check_deadline()
        with self._lock:
            failure = self._failure
            if failure is None and starting_node:
                if len(self.started_nodes) >= self.budget.max_nodes:
                    raise ExecutionBudgetExceeded("Maximum phase started-node count exceeded")
                assert self.budget_state is not None
                self.budget_state.consume_node()
                if node_id is not None:
                    self.started_nodes.add(node_id)
        if failure is not None:
            raise ComputeRuntimeError("Execution cancelled after a concurrent node failure") from failure

    def reserve_external_memory(self, amount: int) -> None:
        """Charge eager provider materialization to the whole request.

        This reservation intentionally remains until the request budget object
        is discarded, because the returned bytes/array may outlive the provider
        call and feed downstream graph nodes or the critic phase.
        """
        self.check_deadline()
        assert self.budget_state is not None
        self.budget_state.reserve(amount, self.budget.max_estimated_memory_bytes)

    def release_external_memory(self, amount: int) -> None:
        assert self.budget_state is not None
        self.budget_state.release(amount)

    def reserve_persistent_memory(self, key: str, amount: int) -> None:
        """Charge resident executor/model weights once for this whole request."""
        self.check_deadline()
        assert self.budget_state is not None
        self.budget_state.reserve_persistent(
            key,
            amount,
            self.budget.max_estimated_memory_bytes,
        )

    def reserve(self, amount: int) -> None:
        assert self.budget_state is not None
        self.budget_state.reserve(amount, self.budget.max_estimated_memory_bytes)
        with self._lock:
            self.reserved_memory_bytes += amount
            self.peak_reserved_memory_bytes = max(
                self.peak_reserved_memory_bytes,
                self.reserved_memory_bytes,
            )

    def release(self, amount: int) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ComputeRuntimeError("Released memory estimate must be a non-negative integer")
        assert self.budget_state is not None
        self.budget_state.release(amount)
        with self._lock:
            self.reserved_memory_bytes = max(0, self.reserved_memory_bytes - amount)

    def check_deadline(self) -> None:
        elapsed_ms = (time.monotonic() - self.started_at) * 1000.0
        if elapsed_ms > self.budget.max_wall_time_ms:
            raise ExecutionBudgetExceeded("Maximum execution wall time exceeded")
        assert self.budget_state is not None
        self.budget_state.check_deadline()
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise ComputeRuntimeError("Execution cancelled after a concurrent node failure") from failure
        if self.cancellation_check is not None:
            with self._cancellation_lock:
                cancelled = self.cancellation_check()
            if cancelled:
                raise ComputeRuntimeError("Execution was cancelled")


@dataclass(frozen=True)
class ComputeRequest:
    node: GraphNode
    inputs: Any
    dependencies: Mapping[str, Any]
    data: Mapping[str, Any]
    context: ExecutionContext


@dataclass(frozen=True)
class ExecutionProduct:
    """Executor return type for an output value plus explicit data writes."""

    value: Any
    writes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComputeExecutionResult:
    entry_node_id: str
    output: Any
    node_outputs: Mapping[str, Any]
    route_decisions: tuple[RoutingDecision, ...]
    trace: tuple[ExecutionTraceEvent, ...]
    metrics: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution metadata without materializing arbitrary outputs."""
        return {
            "entry_node_id": self.entry_node_id,
            "node_output_ids": sorted(self.node_outputs),
            "route_decisions": [
                decision.to_dict() for decision in self.route_decisions
            ],
            "trace": [event.to_dict() for event in self.trace],
            "metrics": dict(self.metrics),
        }


ExecutorCallable = Callable[[ComputeRequest], Any]
DataReaderCallable = Callable[[GraphNode, ExecutionContext], Any]
DataWriterCallable = Callable[[GraphNode, Any, ExecutionContext], Any]


class ExecutorRegistry:
    """Allowlist of application-owned executor functions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executors: dict[str, ExecutorCallable] = {}
        self._execution_slots: dict[str, Any] = {}

    def register(
        self,
        executor_id: str,
        handler: ExecutorCallable,
        *,
        max_concurrency: int = 1,
    ) -> None:
        if not isinstance(executor_id, str) or not executor_id.strip():
            raise ValueError("executor_id must be a non-empty string")
        if not callable(handler):
            raise TypeError("executor handler must be callable")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency <= 0
        ):
            raise ValueError("max_concurrency must be a positive integer")
        with self._lock:
            if executor_id in self._executors:
                raise ComputeRuntimeError(
                    f"Executor identity is immutable and already registered: {executor_id}"
                )
            self._executors[executor_id] = handler
            self._execution_slots[executor_id] = (
                threading.RLock()
                if max_concurrency == 1
                else threading.BoundedSemaphore(max_concurrency)
            )

    def invoke(self, executor_id: str, request: ComputeRequest) -> Any:
        with self._lock:
            handler = self._executors.get(executor_id)
            slots = self._execution_slots.get(executor_id)
        if handler is None or slots is None:
            raise ComputeRuntimeError(f"No trusted executor registered for {executor_id!r}")
        while not slots.acquire(timeout=0.05):
            request.context.check_deadline()
        try:
            request.context.check_deadline()
            return handler(request)
        finally:
            slots.release()

    def get(self, executor_id: str) -> ExecutorCallable:
        with self._lock:
            try:
                return self._executors[executor_id]
            except KeyError as exc:
                raise ComputeRuntimeError(f"No trusted executor registered for {executor_id!r}") from exc

    def contains(self, executor_id: str) -> bool:
        with self._lock:
            return executor_id in self._executors

    def executor_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._executors))


class DataProviderRegistry:
    """Explicit reader/writer adapters for data-reference providers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._providers: dict[
            str,
            tuple[
                DataReaderCallable,
                DataWriterCallable | None,
                Any,
            ],
        ] = {}

    def register(
        self,
        provider_id: str,
        reader: DataReaderCallable,
        writer: DataWriterCallable | None = None,
        *,
        replace: bool = False,
        max_concurrency: int = 1,
    ) -> None:
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise ValueError("provider_id must be a non-empty string")
        if not callable(reader) or (writer is not None and not callable(writer)):
            raise TypeError("data provider handlers must be callable")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency <= 0
        ):
            raise ValueError("max_concurrency must be a positive integer")
        with self._lock:
            if provider_id in self._providers and not replace:
                raise ComputeRuntimeError(f"Data provider is already registered: {provider_id}")
            self._providers[provider_id] = (
                reader,
                writer,
                (
                    threading.RLock()
                    if max_concurrency == 1
                    else threading.BoundedSemaphore(max_concurrency)
                ),
            )

    @staticmethod
    def _invoke_provider(
        callback: Callable[..., Any],
        args: tuple[Any, ...],
        context: ExecutionContext | None,
        slots: Any,
    ) -> Any:
        while not slots.acquire(timeout=0.05):
            if context is not None:
                context.check_deadline()
        try:
            if context is not None:
                context.check_deadline()
            return callback(*args)
        finally:
            slots.release()

    def read(self, node: GraphNode, context: ExecutionContext) -> Any:
        provider_id = str(node.spec["provider"])
        with self._lock:
            provider = self._providers.get(provider_id)
        if provider is None:
            raise ComputeRuntimeError(f"No data provider registered for {provider_id!r}")
        context.before_data_read()
        return self._invoke_provider(
            provider[0],
            (node, context),
            context,
            provider[2],
        )

    def read_ref(
        self,
        data_ref: Mapping[str, Any],
        *,
        context: ExecutionContext | None = None,
        ref_id: str = "external-data-ref",
    ) -> Any:
        if not isinstance(data_ref, Mapping):
            raise ComputeRuntimeError("External data reference must be a mapping")
        required = ("provider", "uri", "key", "version", "data_kind")
        missing = [
            key for key in required
            if not isinstance(data_ref.get(key), str) or not data_ref.get(key).strip()
        ]
        if missing:
            raise ComputeRuntimeError(
                "External data reference is missing fields: " + ", ".join(missing)
            )
        node_types = {
            "tensor": "tensor_ref",
            "artifact": "artifact_ref",
            "token": "token_ref",
            "context": "context_ref",
            "kv_cache": "kv_cache_ref",
            "state": "state_ref",
        }
        node_type = node_types.get(str(data_ref["data_kind"]))
        if node_type is None:
            raise ComputeRuntimeError("External data reference has an unsupported data_kind")
        if "sha256" in data_ref:
            digest = str(data_ref["sha256"]).lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ComputeRuntimeError("External data reference has an invalid SHA-256")
        if not isinstance(ref_id, str) or not ref_id.strip():
            raise ComputeRuntimeError("External data reference id must be non-empty")
        provider_id = str(data_ref["provider"])
        with self._lock:
            provider = self._providers.get(provider_id)
        if provider is None:
            raise ComputeRuntimeError(f"No data provider registered for {provider_id!r}")
        if context is not None:
            context.before_data_read()
        node = GraphNode(
            node_id=ref_id,
            node_type=node_type,
            version=str(data_ref["version"]),
            spec=dict(data_ref),
            provenance={},
        )
        return self._invoke_provider(
            provider[0],
            (node, context),
            context,
            provider[2],
        )

    def contains(self, provider_id: str) -> bool:
        with self._lock:
            return provider_id in self._providers

    def provider_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._providers))

    def can_write(self, provider_id: str) -> bool:
        with self._lock:
            provider = self._providers.get(provider_id)
            return bool(provider is not None and provider[1] is not None)

    def write(self, node: GraphNode, value: Any, context: ExecutionContext) -> Any:
        provider_id = str(node.spec["provider"])
        with self._lock:
            provider = self._providers.get(provider_id)
        if provider is None or provider[1] is None:
            raise ComputeRuntimeError(f"No writable data provider registered for {provider_id!r}")
        if not node.spec.get("writable", False):
            raise ComputeRuntimeError(f"Data reference is not writable: {node.node_id}")
        context.before_data_write()
        return self._invoke_provider(
            provider[1],
            (node, value, context),
            context,
            provider[2],
        )


class ComputeGraphRuntime:
    """Execute a Family Graph through explicit executor/provider registries."""

    def __init__(
        self,
        executors: ExecutorRegistry,
        data_providers: DataProviderRegistry,
        *,
        agent_catalog: AgentCatalog | None = None,
        router: MoERouter | None = None,
    ) -> None:
        self.executors = executors
        self.data_providers = data_providers
        self.agent_catalog = agent_catalog
        self.router = router or MoERouter()

    def read_data_ref(
        self,
        data_ref: Mapping[str, Any],
        *,
        ref_id: str = "external-data-ref",
        context: ExecutionContext | None = None,
    ) -> Any:
        return self.data_providers.read_ref(
            data_ref,
            context=context,
            ref_id=ref_id,
        )

    def execute(
        self,
        graph: FamilyGraph,
        entry_node_id: str,
        inputs: Any = None,
        *,
        routing_request: RoutingRequest | None = None,
        budget: ExecutionBudget | None = None,
        request_id: str = "request",
        cancellation_check: Callable[[], bool] | None = None,
        agent_version_pins: Mapping[str, str] | None = None,
        required_capabilities: frozenset[str] = frozenset(),
        request_services: Mapping[str, Any] | None = None,
        budget_state: ExecutionBudgetState | None = None,
    ) -> ComputeExecutionResult:
        try:
            graph.validate()
        except FamilyGraphError as exc:
            raise ComputeRuntimeError(f"Family Graph validation failed: {exc}") from exc
        if entry_node_id not in graph.nodes:
            raise ComputeRuntimeError(f"Unknown entry node: {entry_node_id}")
        if graph.nodes[entry_node_id].domain is not GraphDomain.COMPUTE:
            raise ComputeRuntimeError("Execution entry must be a compute node")
        context = ExecutionContext(
            budget=budget or ExecutionBudget(),
            request_id=request_id,
            cancellation_check=cancellation_check,
            agent_version_pins=dict(agent_version_pins or {}),
            required_capabilities=frozenset(required_capabilities),
            services=dict(request_services or {}),
            budget_state=budget_state,
        )
        context.record_event(
            "request_started",
            node_id=entry_node_id,
            details={
                "family_id": graph.family_id,
                "graph_revision": graph.revision,
                "max_nodes": context.budget.max_nodes,
                "max_depth": context.budget.max_depth,
                "max_calls": context.budget.max_calls,
                "max_wall_time_ms": context.budget.max_wall_time_ms,
                "max_estimated_memory_bytes": context.budget.max_estimated_memory_bytes,
                "max_trace_events": context.budget.max_trace_events,
                "max_router_candidates": context.budget.max_router_candidates,
                "max_data_reads": context.budget.max_data_reads,
                "max_data_writes": context.budget.max_data_writes,
                "max_parallelism": context.budget.max_parallelism,
            },
        )
        try:
            output = self._run_node(
                graph, entry_node_id, inputs, context, routing_request, depth=0
            )
        except Exception as exc:
            context.record_event(
                "request_failed",
                node_id=entry_node_id,
                elapsed_ms=(time.monotonic() - context.started_at) * 1000.0,
                details={
                    "error_type": type(exc).__name__,
                },
            )
            raise
        try:
            context.check_deadline()
        except Exception as exc:
            context.record_event(
                "request_failed",
                node_id=entry_node_id,
                elapsed_ms=(time.monotonic() - context.started_at) * 1000.0,
                details={
                    "error_type": type(exc).__name__,
                },
            )
            raise
        elapsed_ms = (time.monotonic() - context.started_at) * 1000.0
        context.record_event(
            "request_completed",
            node_id=entry_node_id,
            elapsed_ms=elapsed_ms,
            details={
                "executed_node_count": len(context.executed_nodes),
                "executor_call_count": context.calls,
                "route_decision_count": len(context.route_decisions),
            },
        )
        return ComputeExecutionResult(
            entry_node_id=entry_node_id,
            output=output,
            node_outputs=context.snapshot_outputs(),
            route_decisions=context.ordered_route_decisions(),
            trace=context.ordered_trace(),
            metrics={
                "request_id": request_id,
                "executed_node_count": len(context.executed_nodes),
                "started_node_count": len(context.started_nodes),
                "executor_call_count": context.calls,
                "elapsed_ms": elapsed_ms,
                "peak_estimated_working_memory_bytes": (
                    context.budget_state.snapshot()["peak_reserved_memory_bytes"]
                    if context.budget_state is not None
                    else context.peak_reserved_memory_bytes
                ),
                "data_read_count": context.data_read_count,
                "data_write_count": context.data_write_count,
                "router_candidate_count": context.router_candidate_count,
                "request_budget": context.budget_state.snapshot() if context.budget_state else {},
                "trace_event_count": len(context.trace),
                "trace_truncated": context.trace_truncated,
                "completed": True,
            },
        )

    def _branch_resource_accesses(
        self,
        graph: FamilyGraph,
        entry_node_id: str,
    ) -> tuple[
        frozenset[tuple[str, str, str, str]],
        frozenset[tuple[str, str, str, str]],
    ]:
        """Collect declared read/write resources, including reachable routed experts."""
        pending = [entry_node_id]
        visited: set[str] = set()
        reads: set[tuple[str, str, str, str]] = set()
        writes: set[tuple[str, str, str, str]] = set()
        traversal_edges = set(CONTROL_EDGE_TYPES) | {"ROUTES_TO"}
        while pending:
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            for edge in graph.edges_from(node_id, {"READS", "WRITES", "PRODUCES"}):
                spec = graph.nodes[edge.target].spec
                resource = (
                    str(spec["provider"]),
                    str(spec["uri"]),
                    str(spec["key"]),
                    str(spec["version"]),
                )
                if edge.edge_type == "READS":
                    reads.add(resource)
                else:
                    writes.add(resource)
            pending.extend(
                edge.target
                for edge in graph.edges_from(node_id, traversal_edges)
            )
        return frozenset(reads), frozenset(writes)

    def _run_children(
        self,
        graph: FamilyGraph,
        parent_node_id: str,
        child_node_ids: list[str],
        inputs: Any,
        context: ExecutionContext,
        routing_request: RoutingRequest | None,
        *,
        depth: int,
    ) -> dict[str, Any]:
        """Run independent children with bounded work-first fork/join scheduling.

        The caller always executes work inline. Additional threads are created
        only after a non-blocking request-wide slot acquisition. Worker threads
        may fork recursively, but the shared semaphore keeps the total number
        of concurrently running graph branches within max_parallelism.
        """
        ordered_children = list(dict.fromkeys(child_node_ids))
        if not ordered_children:
            return {}

        conflict_pair: tuple[
            str,
            str,
            tuple[str, str, str, str],
            str,
        ] | None = None
        if len(ordered_children) > 1 and context.budget.max_parallelism > 1:
            accesses_by_child = {
                child_id: self._branch_resource_accesses(graph, child_id)
                for child_id in ordered_children
            }
            for index, left_id in enumerate(ordered_children):
                left_reads, left_writes = accesses_by_child[left_id]
                for right_id in ordered_children[index + 1:]:
                    right_reads, right_writes = accesses_by_child[right_id]
                    write_write = left_writes & right_writes
                    left_write_right_read = left_writes & right_reads
                    right_write_left_read = right_writes & left_reads
                    conflicts = [
                        (resource, "write_write")
                        for resource in write_write
                    ] + [
                        (resource, "write_read")
                        for resource in left_write_right_read | right_write_left_read
                    ]
                    if conflicts:
                        resource, access_conflict = sorted(
                            conflicts,
                            key=lambda item: (item[0], item[1]),
                        )[0]
                        conflict_pair = (
                            left_id,
                            right_id,
                            resource,
                            access_conflict,
                        )
                        break
                if conflict_pair is not None:
                    break

        if (
            len(ordered_children) == 1
            or context.budget.max_parallelism == 1
            or context._parallel_slots is None
            or conflict_pair is not None
        ):
            if conflict_pair is not None:
                context.record_event(
                    "parallel_scheduling_skipped",
                    node_id=parent_node_id,
                    depth=depth,
                    details={
                        "reason": "declared_resource_access_conflict",
                        "access_conflict": conflict_pair[3],
                        "ordering_semantics": "stable_child_order_only; add a CONTROL dependency for producer-consumer ordering",
                        "sequential_order": list(ordered_children),
                        "left_branch": conflict_pair[0],
                        "right_branch": conflict_pair[1],
                        "provider": conflict_pair[2][0],
                        "key": conflict_pair[2][2],
                        "version": conflict_pair[2][3],
                    },
                )
            results: dict[str, Any] = {}
            for child_id in ordered_children:
                context.check(depth, starting_node=False)
                results[child_id] = self._run_node(
                    graph, child_id, inputs, context, routing_request, depth=depth + 1
                )
            return results

        context.record_event(
            "parallel_group_scheduled",
            node_id=parent_node_id,
            depth=depth,
            details={
                "branch_count": len(ordered_children),
                "max_parallelism": context.budget.max_parallelism,
            },
        )
        results = {}
        worker_threads: list[threading.Thread] = []

        def run_worker(child_id: str) -> None:
            try:
                value = self._run_node(
                    graph, child_id, inputs, context, routing_request, depth=depth + 1
                )
                with context._lock:
                    results[child_id] = value
            except BaseException as exc:
                context.fail(exc)
            finally:
                assert context._parallel_slots is not None
                context._parallel_slots.release()

        try:
            for child_id in ordered_children:
                if context.failure is not None:
                    break
                context.check(depth, starting_node=False)
                semaphore = context._parallel_slots
                assert semaphore is not None
                if semaphore.acquire(blocking=False):
                    worker = threading.Thread(
                        target=run_worker,
                        args=(child_id,),
                        name="rfs2-compute-worker",
                        daemon=False,
                    )
                    try:
                        worker.start()
                    except Exception:
                        semaphore.release()
                        try:
                            value = self._run_node(
                                graph, child_id, inputs, context, routing_request,
                                depth=depth + 1,
                            )
                            with context._lock:
                                results[child_id] = value
                        except BaseException as exc:
                            context.fail(exc)
                            break
                    else:
                        worker_threads.append(worker)
                else:
                    try:
                        value = self._run_node(
                            graph, child_id, inputs, context, routing_request,
                            depth=depth + 1,
                        )
                        with context._lock:
                            results[child_id] = value
                    except BaseException as exc:
                        context.fail(exc)
                        break
        except BaseException as exc:
            context.fail(exc)
        finally:
            # Never return while a worker can still mutate request state.
            # Callbacks must poll ExecutionContext.check_deadline() to stop promptly.
            for worker in worker_threads:
                worker.join()

        failure = context.failure
        if failure is not None:
            raise failure
        missing = [child_id for child_id in ordered_children if child_id not in results]
        if missing:
            raise ComputeRuntimeError(
                "Parallel graph scheduler did not produce outputs for: "
                + ", ".join(missing)
            )
        return {child_id: results[child_id] for child_id in ordered_children}

    def _run_node(
        self,
        graph: FamilyGraph,
        node_id: str,
        inputs: Any,
        context: ExecutionContext,
        routing_request: RoutingRequest | None,
        *,
        depth: int,
    ) -> Any:
        stack = getattr(context._thread_local, "node_stack", ())
        if node_id in stack:
            context.record_event(
                "node_cycle_detected",
                node_id=node_id,
                depth=depth,
            )
            raise ComputeRuntimeError(f"Runtime recursion cycle detected at {node_id}")

        with context._lock:
            if node_id in context.outputs:
                cached = True
                flight = None
                owner = False
            else:
                cached = False
                flight = context._node_flights.get(node_id)
                owner = flight is None
                if owner:
                    flight = threading.Event()
                    context._node_flights[node_id] = flight

        if cached:
            context.check(depth, starting_node=False)
            context.record_event("node_cache_hit", node_id=node_id, depth=depth)
            with context._lock:
                return context.outputs[node_id]

        assert flight is not None
        if not owner:
            while not flight.wait(timeout=0.05):
                context.check(depth, starting_node=False)
            with context._lock:
                error = context._node_errors.get(node_id)
                if error is not None:
                    raise error
                if node_id not in context.outputs:
                    raise ComputeRuntimeError(
                        f"Shared graph dependency completed without an output: {node_id}"
                    )
                return context.outputs[node_id]

        context._thread_local.node_stack = (*stack, node_id)
        node_started_at = time.monotonic()
        try:
            context.check(depth, node_id=node_id)
            node = graph.nodes[node_id]
            if node.domain is not GraphDomain.COMPUTE:
                raise ComputeRuntimeError(f"Cannot execute data node directly: {node_id}")
            with context._lock:
                context.active_nodes.add(node_id)
            context.record_event(
                "node_started",
                node_id=node_id,
                depth=depth,
                details={
                    "node_type": node.node_type,
                    "version": node.version,
                    "executor_id": node.spec.get("executor_id"),
                },
            )

            control_edges = sorted(
                graph.edges_from(node_id, CONTROL_EDGE_TYPES),
                key=lambda edge: edge.target,
            )
            dependency_outputs = self._run_children(
                graph,
                node_id,
                [edge.target for edge in control_edges],
                inputs,
                context,
                routing_request,
                depth=depth,
            )

            data_inputs: dict[str, Any] = {}
            for edge in graph.edges_from(node_id, {"READS"}):
                context.check(depth, starting_node=False)
                data_node = graph.nodes[edge.target]
                data_inputs[edge.target] = self.data_providers.read(data_node, context)
                context.record_event(
                    "data_read",
                    node_id=node_id,
                    depth=depth,
                    details={
                        "data_node_id": data_node.node_id,
                        "provider": data_node.spec.get("provider"),
                        "key": data_node.spec.get("key"),
                        "version": data_node.spec.get("version"),
                        "data_kind": data_node.spec.get("data_kind"),
                        "dtype": data_node.spec.get("dtype"),
                        "shape": data_node.spec.get("shape"),
                    },
                )

            if node.node_type == "router":
                result = self._run_router(
                    graph, node, inputs, dependency_outputs, data_inputs,
                    context, routing_request, depth=depth,
                )
            else:
                result = self._run_executor(
                    node, inputs, dependency_outputs, data_inputs, context
                )

            declared_writes = graph.edges_from(node_id, {"WRITES", "PRODUCES"})
            if isinstance(result, ExecutionProduct):
                self._apply_writes(graph, node, result.writes, context)
                value = result.value
            else:
                if declared_writes:
                    raise ComputeRuntimeError(
                        f"Node {node_id} declares WRITES/PRODUCES and must return ExecutionProduct"
                    )
                value = result
            with context._lock:
                context.outputs[node_id] = value
                context.executed_nodes.add(node_id)
            context.record_event(
                "node_completed",
                node_id=node_id,
                depth=depth,
                elapsed_ms=(time.monotonic() - node_started_at) * 1000.0,
                details={
                    "node_type": node.node_type,
                    "declared_write_count": len(declared_writes),
                    "dependency_count": len(control_edges),
                    "read_count": len(data_inputs),
                },
            )
            return value
        except BaseException as exc:
            context.fail(exc)
            context.record_event(
                "node_failed",
                node_id=node_id,
                depth=depth,
                elapsed_ms=(time.monotonic() - node_started_at) * 1000.0,
                details={"error_type": type(exc).__name__},
            )
            with context._lock:
                context._node_errors[node_id] = exc
            raise
        finally:
            with context._lock:
                context.active_nodes.discard(node_id)
                flight.set()
            context._thread_local.node_stack = stack

    def _run_executor(
        self,
        node: GraphNode,
        inputs: Any,
        dependencies: Mapping[str, Any],
        data_inputs: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Any:
        if node.node_type in {"agent", "expert"}:
            self._require_published_agent(node, context)
        executor_id = str(node.spec["executor_id"])
        resources = dict(node.spec.get("resources", {}))
        memory = resources.get("estimated_memory_bytes", 0)
        if isinstance(memory, bool) or not isinstance(memory, int) or memory < 0:
            raise ComputeRuntimeError(f"Invalid estimated_memory_bytes on {node.node_id}")
        resident_memory = resources.get("resident_memory_bytes", 0)
        if (
            isinstance(resident_memory, bool)
            or not isinstance(resident_memory, int)
            or resident_memory < 0
        ):
            raise ComputeRuntimeError(f"Invalid resident_memory_bytes on {node.node_id}")
        context.check(0, starting_node=False)
        if resident_memory:
            context.reserve_persistent_memory(f"executor:{executor_id}", resident_memory)
        context.reserve(memory)
        try:
            context.consume_executor_call()
            return self.executors.invoke(executor_id, ComputeRequest(
                node=node,
                inputs=inputs,
                dependencies=dict(dependencies),
                data=dict(data_inputs),
                context=context,
            ))
        finally:
            context.release(memory)

    def _require_published_agent(self, node: GraphNode, context: ExecutionContext) -> None:
        if node.spec.get("status") != "published":
            raise ComputeRuntimeError(f"Agent node is not published: {node.node_id}")
        if self.agent_catalog is None:
            raise ComputeRuntimeError("AgentCatalog is required to execute agent/expert nodes")
        agent_id = str(node.spec.get("agent_id", ""))
        version = str(node.spec.get("agent_version", node.version))
        pinned = context.agent_version_pins.get(agent_id)
        if context.agent_version_pins and pinned != version:
            raise ComputeRuntimeError(
                f"Agent version is not part of this serving generation: {agent_id}@{version}"
            )
        if not self.agent_catalog.is_runnable(agent_id, version, pinned=bool(pinned)):
            raise ComputeRuntimeError(f"Agent version is not runnable: {agent_id}@{version}")
        registered = self.agent_catalog.get(agent_id, version)
        if registered.executor_id != node.spec.get("executor_id"):
            raise ComputeRuntimeError(f"Executor identity mismatch for agent {agent_id}@{version}")
        if tuple(node.spec.get("capabilities", [])) != tuple(sorted(registered.capabilities)):
            raise ComputeRuntimeError(f"Agent capabilities differ from catalog for {agent_id}@{version}")
        try:
            graph_quality = float(node.spec.get("quality_score", -1.0))
        except (TypeError, ValueError):
            graph_quality = -1.0
        if graph_quality != float(registered.quality_score):
            raise ComputeRuntimeError(f"Agent quality_score differs from catalog for {agent_id}@{version}")
        if dict(node.spec.get("resources", {})) != dict(registered.resources):
            raise ComputeRuntimeError(f"Agent resource estimates differ from catalog for {agent_id}@{version}")
        expected_hash = node.spec.get("artifact_sha256")
        if expected_hash != registered.artifact_sha256:
            raise ComputeRuntimeError(f"Agent artifact hash mismatch for {agent_id}@{version}")

    def _run_router(
        self,
        graph: FamilyGraph,
        node: GraphNode,
        inputs: Any,
        dependencies: Mapping[str, Any],
        data_inputs: Mapping[str, Any],
        context: ExecutionContext,
        routing_request: RoutingRequest | None,
        *,
        depth: int,
    ) -> Any:
        route_edges = graph.edges_from(node.node_id, {"ROUTES_TO"})
        if not route_edges:
            raise ComputeRuntimeError(f"Router has no ROUTES_TO expert edges: {node.node_id}")
        profiles: list[ExpertProfile] = []
        node_by_identity: dict[tuple[str, str], str] = {}
        for edge in route_edges:
            context.before_router_candidate()
            expert_node = graph.nodes[edge.target]
            spec = expert_node.spec
            active = False
            agent_id = str(spec.get("agent_id", ""))
            agent_version = str(spec.get("agent_version", expert_node.version))
            if self.agent_catalog is not None:
                pinned = context.agent_version_pins.get(agent_id)
                if context.agent_version_pins:
                    active = (
                        pinned == agent_version
                        and self.agent_catalog.is_runnable(agent_id, agent_version, pinned=True)
                    )
                else:
                    active = self.agent_catalog.is_published(agent_id, agent_version)
            catalog_version = None
            if active and self.agent_catalog is not None:
                catalog_version = self.agent_catalog.get(agent_id, agent_version)
                if (
                    tuple(spec.get("capabilities", [])) != tuple(sorted(catalog_version.capabilities))
                    or float(spec.get("quality_score", -1.0)) != float(catalog_version.quality_score)
                    or dict(spec.get("resources", {})) != dict(catalog_version.resources)
                    or spec.get("artifact_sha256") != catalog_version.artifact_sha256
                    or spec.get("executor_id") != catalog_version.executor_id
                ):
                    raise ComputeRuntimeError(
                        f"Router {node.node_id} sees graph metadata that differs from "
                        f"AgentCatalog for {agent_id}@{agent_version}"
                    )
            resources = dict(spec.get("resources", {}))
            profile = ExpertProfile(
                agent_id=str(spec.get("agent_id", expert_node.node_id)),
                version=str(spec.get("agent_version", expert_node.version)),
                executor_id=str(spec.get("executor_id", "")),
                capabilities=frozenset(spec.get("capabilities", [])),
                quality_score=float(spec.get("quality_score", 0.0)),
                estimated_latency_ms=float(resources.get("estimated_latency_ms", 0.0)),
                estimated_memory_bytes=(
                    int(resources.get("estimated_memory_bytes", 0))
                    + int(resources.get("resident_memory_bytes", 0))
                ),
                cost_units=float(resources.get("cost_units", 0.0)),
                reliability_score=float(resources.get("reliability_score", 1.0)),
                available=bool(resources.get("available", True)) and active,
                status="published" if spec.get("status") == "published" and active else "candidate",
                metadata={"graph_node_id": expert_node.node_id},
            )
            profiles.append(profile)
            identity = (profile.agent_id, profile.version)
            if identity in node_by_identity:
                raise ComputeRuntimeError(
                    f"Router {node.node_id} contains duplicate agent target {profile.agent_id}@{profile.version}"
                )
            node_by_identity[identity] = expert_node.node_id

        node_request = self._routing_request_from_node(
            node, context.required_capabilities
        )
        if routing_request is None:
            request = node_request
        else:
            request = RoutingRequest(
                required_capabilities=frozenset(
                    set(node_request.required_capabilities)
                    | set(routing_request.required_capabilities)
                ),
                top_k=min(node_request.top_k, routing_request.top_k),
                max_latency_ms=self._stricter_max(
                    node_request.max_latency_ms, routing_request.max_latency_ms
                ),
                max_memory_bytes=self._stricter_max(
                    node_request.max_memory_bytes, routing_request.max_memory_bytes
                ),
                max_cost_units=self._stricter_max(
                    node_request.max_cost_units, routing_request.max_cost_units
                ),
                min_quality=max(node_request.min_quality, routing_request.min_quality),
                min_reliability=max(
                    node_request.min_reliability, routing_request.min_reliability
                ),
                # Scoring weights are runtime deployment policy, not a
                # per-request override; generation fingerprint pins them.
                weights=self.router.weights,
            )
        local_router = MoERouter(
            policy_id=str(node.spec.get("policy_id", self.router.policy_id)),
            weights=self.router.weights,
        )
        decision = local_router.route(profiles, request)
        context.append_route_decision(decision)
        context.record_event(
            "route_decision",
            node_id=node.node_id,
            depth=depth,
            details={
                "policy_id": decision.policy_id,
                "top_k": request.top_k,
                "eligible_count": decision.eligible_count,
                "selected": [
                    {
                        "agent_id": item.agent_id,
                        "version": item.version,
                        "executor_id": item.executor_id,
                        "score": item.score,
                    }
                    for item in decision.selected
                ],
                "rejected": [dict(item) for item in decision.rejected],
            },
        )
        if not decision.selected:
            raise ComputeRuntimeError(
                f"No published expert satisfies router {node.node_id}; "
                f"rejected={len(decision.rejected)}"
            )

        selected_targets = [
            (f"{candidate.agent_id}@{candidate.version}",
             node_by_identity[(candidate.agent_id, candidate.version)])
            for candidate in decision.selected
        ]
        expert_node_ids = [target_id for _, target_id in selected_targets]
        routed_outputs = self._run_children(
            graph,
            node.node_id,
            expert_node_ids,
            inputs,
            context,
            routing_request,
            depth=depth,
        )
        expert_outputs = {
            label: routed_outputs[target_id]
            for label, target_id in selected_targets
        }

        aggregation_id = node.spec.get("aggregation_executor_id")
        if aggregation_id:
            context.check(depth + 1, starting_node=False)
            resources = dict(node.spec.get("resources", {}))
            memory = resources.get("estimated_memory_bytes", 0)
            resident_memory = resources.get("resident_memory_bytes", 0)
            if isinstance(memory, bool) or not isinstance(memory, int) or memory < 0:
                raise ComputeRuntimeError(
                    f"Invalid router aggregation memory estimate on {node.node_id}"
                )
            if (
                isinstance(resident_memory, bool)
                or not isinstance(resident_memory, int)
                or resident_memory < 0
            ):
                raise ComputeRuntimeError(
                    f"Invalid router aggregation resident-memory estimate on {node.node_id}"
                )
            if resident_memory:
                context.reserve_persistent_memory(
                    f"executor:{aggregation_id}",
                    resident_memory,
                )
            context.reserve(memory)
            try:
                context.consume_executor_call()
                return self.executors.invoke(str(aggregation_id), ComputeRequest(
                    node=node,
                    inputs=inputs,
                    dependencies={**dict(dependencies), **expert_outputs},
                    data=dict(data_inputs),
                    context=context,
                ))
            finally:
                context.release(memory)
        return {
            "routing": decision.to_dict(),
            "expert_outputs": expert_outputs,
        }

    @staticmethod
    def _stricter_max(left: Any, right: Any) -> Any:
        if left is None:
            return right
        if right is None:
            return left
        return min(left, right)

    def _routing_request_from_node(
        self,
        node: GraphNode,
        task_capabilities: frozenset[str] = frozenset(),
    ) -> RoutingRequest:
        config = dict(node.spec.get("routing", {}))
        return RoutingRequest(
            required_capabilities=frozenset(
                set(config.get("required_capabilities", [])) | set(task_capabilities)
            ),
            top_k=int(config.get("top_k", node.spec.get("top_k", 1))),
            max_latency_ms=config.get("max_latency_ms"),
            max_memory_bytes=config.get("max_memory_bytes"),
            max_cost_units=config.get("max_cost_units"),
            min_quality=float(config.get("min_quality", 0.0)),
            min_reliability=float(config.get("min_reliability", 0.0)),
            weights=self.router.weights,
        )

    def _apply_writes(
        self,
        graph: FamilyGraph,
        node: GraphNode,
        writes: Mapping[str, Any],
        context: ExecutionContext,
    ) -> None:
        if not isinstance(writes, Mapping):
            raise ComputeRuntimeError("ExecutionProduct.writes must map data node ids to values")
        write_edges = {
            edge.target
            for edge in graph.edges_from(node.node_id, {"WRITES", "PRODUCES"})
        }
        for target_id in writes:
            if target_id not in write_edges:
                raise ComputeRuntimeError(
                    f"Executor attempted an undeclared graph write: {node.node_id} -> {target_id}"
                )
        missing = write_edges - set(writes)
        if missing:
            raise ComputeRuntimeError(
                "Executor did not provide values for declared data writes: " + ", ".join(sorted(missing))
            )
        for target_id in sorted(write_edges):
            data_node = graph.nodes[target_id]
            write_result = self.data_providers.write(data_node, writes[target_id], context)
            details = {
                "data_node_id": target_id,
                "provider": data_node.spec.get("provider"),
                "key": data_node.spec.get("key"),
                "version": data_node.spec.get("version"),
                "data_kind": data_node.spec.get("data_kind"),
            }
            if isinstance(write_result, Mapping):
                for key in ("bytes", "sha256"):
                    if key in write_result:
                        details[key] = write_result[key]
            context.record_event(
                "data_written",
                node_id=node.node_id,
                details=details,
            )


__all__ = [
    "ComputeExecutionResult", "ComputeGraphRuntime", "ComputeRequest",
    "ComputeRuntimeError", "DataProviderRegistry", "ExecutionBudget",
    "ExecutionBudgetExceeded", "ExecutionBudgetState", "ExecutionContext", "ExecutionProduct",
    "ExecutorRegistry",
]
