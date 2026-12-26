"""Bind only published agent versions into a new Family Graph revision."""
from __future__ import annotations

from typing import Iterable, Mapping, Any

from .agent_registry import AgentCatalog, AgentLifecycleError
from .family_graph import FamilyGraph, FamilyGraphError


class AgentGraphBindingError(RuntimeError):
    """Raised when an agent version cannot be safely bound into the Family Graph."""


def add_published_agent_to_graph(
    graph: FamilyGraph,
    catalog: AgentCatalog,
    agent_id: str,
    version: str,
    *,
    new_revision: str,
    node_id: str,
    router_node_ids: Iterable[str],
    node_type: str = "expert",
    provenance: Mapping[str, Any] | None = None,
) -> FamilyGraph:
    """Fork a graph and add an active published agent as an expert route target.

    The base graph is not mutated. The candidate must already be published in
    the AgentCatalog, and every router endpoint must exist in the base graph.
    """
    if node_type not in {"agent", "expert"}:
        raise AgentGraphBindingError("node_type must be 'agent' or 'expert'")
    if not catalog.is_published(agent_id, version):
        raise AgentGraphBindingError(f"Agent version is not active and published: {agent_id}@{version}")
    try:
        agent = catalog.get(agent_id, version)
    except AgentLifecycleError as exc:
        raise AgentGraphBindingError(str(exc)) from exc

    routers = tuple(sorted(set(router_node_ids)))
    if not routers:
        raise AgentGraphBindingError("At least one router node must be specified")
    for router_id in routers:
        router = graph.nodes.get(router_id)
        if router is None or router.node_type != "router":
            raise AgentGraphBindingError(f"Router node does not exist: {router_id}")
    if node_id in graph.nodes:
        raise AgentGraphBindingError(f"Agent graph node already exists: {node_id}")

    child = graph.fork(new_revision)
    agent_provenance = {
        **dict(agent.provenance),
        **dict(provenance or {}),
        "agent_catalog": {
            "agent_id": agent.agent_id,
            "version": agent.version,
            "artifact_sha256": agent.artifact_sha256,
            "validation_evidence": (
                dict(agent.validation_evidence) if agent.validation_evidence else None
            ),
        },
    }
    child.add_compute_node(
        node_id,
        node_type=node_type,
        executor_id=agent.executor_id,
        version=agent.version,
        agent_id=agent.agent_id,
        agent_version=agent.version,
        capabilities=agent.capabilities,
        status="published",
        quality_score=agent.quality_score,
        resources=agent.resources,
        provenance=agent_provenance,
        artifact_sha256=agent.artifact_sha256,
    )
    for router_id in routers:
        child.add_edge(
            "ROUTES_TO",
            router_id,
            node_id,
            spec={
                "agent_id": agent.agent_id,
                "agent_version": agent.version,
                "catalog_status": "published",
            },
        )
    child.validate()
    return child


__all__ = ["AgentGraphBindingError", "add_published_agent_to_graph"]
