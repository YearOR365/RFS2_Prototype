"""A conservative structural critic used only as a bootstrap baseline."""

from __future__ import annotations

from .experimental_core_starter__models import NodeKind, NodeStatus, Relation, Review, StateUpdate, TaskWorkspace


class StructuralCritic:
    """Checks graph consistency and prevents unsupported claims being marked supported.

    This is not a semantic verifier. It cannot determine whether natural-language
    reasoning is true; it only enforces a few explicit structural constraints.
    """

    def review(self, workspace: TaskWorkspace, update: StateUpdate) -> Review:
        issues: list[str] = []
        candidate_nodes = dict(workspace.graph_nodes)
        candidate_nodes.update({node.id: node for node in update.add_nodes})
        candidate_edges = list(workspace.graph_edges.values()) + update.add_edges

        for node in update.add_nodes:
            if not node.content.strip():
                issues.append(f"Node {node.id} has empty content.")
            if node.kind in {NodeKind.CLAIM, NodeKind.HYPOTHESIS} and node.status == NodeStatus.SUPPORTED:
                has_support = any(
                    edge.target_id == node.id and edge.relation == Relation.SUPPORTS
                    for edge in candidate_edges
                )
                if not has_support:
                    issues.append(f"Claim {node.id} is marked SUPPORTED but has no SUPPORTS evidence edge.")

        for node_id, status in update.node_status_updates.items():
            node = candidate_nodes.get(node_id)
            if node and node.kind == NodeKind.CLAIM and status == NodeStatus.SUPPORTED:
                has_support = any(
                    edge.target_id == node_id and edge.relation == Relation.SUPPORTS
                    for edge in candidate_edges
                )
                if not has_support:
                    issues.append(f"Claim {node_id} cannot become SUPPORTED without evidence links.")

        return Review(accepted=not issues, issues=issues)
