"""Core data structures for HEL's experimental cognitive workspace.

This package is an architectural starter, not a trained reasoning model.
It deliberately uses plain Python data structures before connecting a
transformer or the project's RFS2 storage implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NodeKind(str, Enum):
    FACT = "FACT"
    CLAIM = "CLAIM"
    HYPOTHESIS = "HYPOTHESIS"
    PREDICTION = "PREDICTION"
    TEST = "TEST"
    RESULT = "RESULT"
    ERROR = "ERROR"


class NodeStatus(str, Enum):
    OPEN = "OPEN"
    ACTIVE = "ACTIVE"
    UNVERIFIED = "UNVERIFIED"
    SUPPORTED = "SUPPORTED"
    WEAKENED = "WEAKENED"
    CONTRADICTED = "CONTRADICTED"
    REFUTED = "REFUTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    RESOLVED = "RESOLVED"
    COMPLETED = "COMPLETED"
    SUPERSEDED = "SUPERSEDED"


class Relation(str, Enum):
    SUPPORTS = "SUPPORTS"
    WEAKENS = "WEAKENS"
    CONTRADICTS = "CONTRADICTS"
    PREDICTS = "PREDICTS"
    TESTS = "TESTS"
    DEPENDS_ON = "DEPENDS_ON"
    EXPLAINS = "EXPLAINS"
    ALTERNATIVE_TO = "ALTERNATIVE_TO"
    DERIVED_FROM = "DERIVED_FROM"


class Action(str, Enum):
    CONTINUE = "CONTINUE"
    RETRIEVE = "RETRIEVE"
    TEST = "TEST"
    REVISE = "REVISE"
    ANSWER = "ANSWER"
    ABSTAIN = "ABSTAIN"


@dataclass(slots=True)
class GraphNode:
    id: str
    kind: NodeKind
    content: str
    status: NodeStatus = NodeStatus.ACTIVE
    source_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    @classmethod
    def create(
        cls,
        kind: NodeKind,
        content: str,
        *,
        status: NodeStatus = NodeStatus.ACTIVE,
        source_refs: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> "GraphNode":
        return cls(
            id=new_id(kind.value.lower()),
            kind=kind,
            content=content,
            status=status,
            source_refs=source_refs,
            metadata=metadata or {},
        )


@dataclass(slots=True)
class GraphEdge:
    id: str
    source_id: str
    relation: Relation
    target_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    @classmethod
    def create(
        cls,
        source_id: str,
        relation: Relation,
        target_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> "GraphEdge":
        return cls(
            id=new_id("edge"),
            source_id=source_id,
            relation=relation,
            target_id=target_id,
            metadata=metadata or {},
        )


@dataclass(slots=True)
class WorkspaceSlots:
    """Compact task state; detailed claims and evidence live in the graph."""

    goal: str
    context: list[str] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    known_fact_ids: list[str] = field(default_factory=list)
    active_hypothesis_ids: list[str] = field(default_factory=list)
    current_claim_ids: list[str] = field(default_factory=list)
    uncertainty: list[str] = field(default_factory=list)
    next_action: Action | None = None
    summary: str = ""


@dataclass(slots=True)
class StateUpdate:
    """A proposed, reviewable change to a task workspace."""

    add_nodes: list[GraphNode] = field(default_factory=list)
    add_edges: list[GraphEdge] = field(default_factory=list)
    node_status_updates: dict[str, NodeStatus] = field(default_factory=dict)
    slot_updates: dict[str, Any] = field(default_factory=dict)
    suggested_action: Action = Action.CONTINUE
    rationale: str = ""


@dataclass(slots=True)
class Review:
    accepted: bool
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Decision:
    action: Action
    reason: str
    target_id: str | None = None


@dataclass(slots=True)
class ActionResult:
    """Output from a retrieval/test executor; it does not imply truth by itself."""

    summary: str
    update: StateUpdate = field(default_factory=StateUpdate)
    succeeded: bool = True


@dataclass(slots=True)
class TaskWorkspace:
    task_id: str
    created_at: str
    updated_at: str
    slots: WorkspaceSlots
    graph_nodes: dict[str, GraphNode] = field(default_factory=dict)
    graph_edges: dict[str, GraphEdge] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    cycle_index: int = 0
    status: str = "ACTIVE"

    @classmethod
    def create(cls, goal: str, context: list[str] | None = None) -> "TaskWorkspace":
        now = utc_now()
        workspace = cls(
            task_id=new_id("task"),
            created_at=now,
            updated_at=now,
            slots=WorkspaceSlots(goal=goal, context=context or []),
        )
        workspace.append_event("TASK_CREATED", {"goal": goal})
        return workspace

    def append_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Append-only in-memory journal. Durable storage is a later adapter."""
        self.events.append(
            {
                "sequence": len(self.events) + 1,
                "event_id": new_id("evt"),
                "timestamp": utc_now(),
                "event_type": event_type,
                "payload": payload,
            }
        )
        self.updated_at = utc_now()
