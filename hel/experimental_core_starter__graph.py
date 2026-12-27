"""Typed graph helpers and structural validation."""

from __future__ import annotations

from dataclasses import dataclass

from .experimental_core_starter__models import GraphEdge, GraphNode, NodeKind, Relation, TaskWorkspace


class GraphValidationError(ValueError):
    pass


@dataclass(slots=True)
class GraphView:
    nodes: dict[str, GraphNode]
    edges: dict[str, GraphEdge]

    @classmethod
    def from_workspace(cls, workspace: TaskWorkspace) -> "GraphView":
        return cls(nodes=workspace.graph_nodes, edges=workspace.graph_edges)

    def incoming(self, node_id: str, relation: Relation | None = None) -> list[GraphEdge]:
        return [
            edge for edge in self.edges.values()
            if edge.target_id == node_id and (relation is None or edge.relation == relation)
        ]

    def outgoing(self, node_id: str, relation: Relation | None = None) -> list[GraphEdge]:
        return [
            edge for edge in self.edges.values()
            if edge.source_id == node_id and (relation is None or edge.relation == relation)
        ]

    def dependents(self, node_id: str) -> set[str]:
        """For A DEPENDS_ON B, asking for dependents(B) returns A."""
        result: set[str] = set()
        frontier = [node_id]
        while frontier:
            current = frontier.pop()
            for edge in self.edges.values():
                if edge.relation == Relation.DEPENDS_ON and edge.target_id == current:
                    if edge.source_id not in result:
                        result.add(edge.source_id)
                        frontier.append(edge.source_id)
        return result


def validate_update(
    workspace: TaskWorkspace,
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    node_status_updates: dict[str, object] | None = None,
) -> None:
    new_ids = [node.id for node in nodes]
    if len(new_ids) != len(set(new_ids)):
        raise GraphValidationError("The update contains duplicate node IDs.")

    existing_ids = set(workspace.graph_nodes)
    collisions = existing_ids.intersection(new_ids)
    if collisions:
        raise GraphValidationError(f"Node IDs already exist: {sorted(collisions)}")

    available_ids = existing_ids.union(new_ids)
    edge_ids = [edge.id for edge in edges]
    if len(edge_ids) != len(set(edge_ids)):
        raise GraphValidationError("The update contains duplicate edge IDs.")
    if set(edge_ids).intersection(workspace.graph_edges):
        raise GraphValidationError("An edge ID already exists in the workspace.")

    for edge in edges:
        if edge.source_id not in available_ids:
            raise GraphValidationError(f"Unknown edge source: {edge.source_id}")
        if edge.target_id not in available_ids:
            raise GraphValidationError(f"Unknown edge target: {edge.target_id}")

    for node_id in (node_status_updates or {}):
        if node_id not in available_ids:
            raise GraphValidationError(f"Cannot update unknown node: {node_id}")

    all_nodes = dict(workspace.graph_nodes)
    all_nodes.update({node.id: node for node in nodes})
    for edge in edges:
        source = all_nodes[edge.source_id]
        target = all_nodes[edge.target_id]
        if edge.relation in {Relation.SUPPORTS, Relation.WEAKENS, Relation.CONTRADICTS}:
            if source.kind not in {NodeKind.FACT, NodeKind.RESULT} or target.kind not in {NodeKind.CLAIM, NodeKind.HYPOTHESIS}:
                raise GraphValidationError(
                    f"{edge.relation.value} must connect FACT/RESULT -> CLAIM/HYPOTHESIS."
                )
        elif edge.relation == Relation.PREDICTS:
            if source.kind != NodeKind.HYPOTHESIS or target.kind != NodeKind.PREDICTION:
                raise GraphValidationError("PREDICTS must connect HYPOTHESIS -> PREDICTION.")
        elif edge.relation == Relation.TESTS:
            if source.kind != NodeKind.TEST or target.kind not in {NodeKind.HYPOTHESIS, NodeKind.PREDICTION}:
                raise GraphValidationError("TESTS must connect TEST -> HYPOTHESIS/PREDICTION.")
        elif edge.relation == Relation.ALTERNATIVE_TO:
            if source.kind != NodeKind.HYPOTHESIS or target.kind != NodeKind.HYPOTHESIS:
                raise GraphValidationError("ALTERNATIVE_TO must connect two HYPOTHESIS nodes.")
