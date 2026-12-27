"""Validated state updates for a task workspace."""

from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any

from .experimental_core_starter__graph import validate_update
from .experimental_core_starter__models import Action, NodeStatus, StateUpdate, TaskWorkspace, WorkspaceSlots


class WorkspaceUpdateError(ValueError):
    pass


_ALLOWED_SLOT_FIELDS = {item.name for item in fields(WorkspaceSlots)}


def apply_update(workspace: TaskWorkspace, update: StateUpdate, *, actor: str = "reasoner") -> None:
    """Apply a proposed update after validating the entire change.

    Updates are all-or-nothing at the Python-object level. The event is appended
    only after validation succeeds. Durable implementations must make journal
    append and materialized-state update transactional in storage.
    """
    unknown_slots = set(update.slot_updates) - _ALLOWED_SLOT_FIELDS
    if unknown_slots:
        raise WorkspaceUpdateError(f"Unknown workspace slot fields: {sorted(unknown_slots)}")

    for field_name, value in update.slot_updates.items():
        if field_name == "goal" and (not isinstance(value, str) or not value.strip()):
            raise WorkspaceUpdateError("The task goal cannot be empty.")
        if field_name in {"context", "plan", "known_fact_ids", "active_hypothesis_ids", "current_claim_ids", "uncertainty"}:
            if not isinstance(value, list):
                raise WorkspaceUpdateError(f"Slot '{field_name}' must be a list.")
            if not all(isinstance(item, str) for item in value):
                raise WorkspaceUpdateError(f"Every item in slot '{field_name}' must be a string.")
        if field_name == "summary" and not isinstance(value, str):
            raise WorkspaceUpdateError("Slot 'summary' must be a string.")
        if field_name == "next_action" and value is not None and not isinstance(value, Action):
            raise WorkspaceUpdateError("Slot 'next_action' must be an Action or None.")

    if not isinstance(update.suggested_action, Action):
        raise WorkspaceUpdateError("suggested_action must be an Action value.")
    if not isinstance(update.rationale, str):
        raise WorkspaceUpdateError("rationale must be a string.")
    for node_id, status in update.node_status_updates.items():
        if not isinstance(status, NodeStatus):
            raise WorkspaceUpdateError(f"Status update for '{node_id}' must be a NodeStatus value.")

    validate_update(workspace, update.add_nodes, update.add_edges, update.node_status_updates)

    next_nodes = dict(workspace.graph_nodes)
    next_edges = dict(workspace.graph_edges)
    next_nodes.update({node.id: node for node in update.add_nodes})
    next_edges.update({edge.id: edge for edge in update.add_edges})

    next_slots = WorkspaceSlots(**asdict(workspace.slots))
    for field_name, value in update.slot_updates.items():
        setattr(next_slots, field_name, value)

    for node_id, status in update.node_status_updates.items():
        next_nodes[node_id].status = status

    workspace.graph_nodes = next_nodes
    workspace.graph_edges = next_edges
    workspace.slots = next_slots
    workspace.cycle_index += 1
    workspace.append_event(
        "STATE_UPDATED",
        {
            "actor": actor,
            "added_node_ids": [node.id for node in update.add_nodes],
            "added_edge_ids": [edge.id for edge in update.add_edges],
            "node_status_updates": {key: value.value for key, value in update.node_status_updates.items()},
            "slot_updates": sorted(update.slot_updates),
            "suggested_action": update.suggested_action.value,
            "rationale": update.rationale,
        },
    )


def record_event(workspace: TaskWorkspace, event_type: str, payload: dict[str, Any]) -> None:
    workspace.append_event(event_type, payload)
