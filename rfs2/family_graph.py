"""Typed RFS2 Family Graph.

The existing .rfsrf archive remains the data-reconstruction graph (SPLIT,
LEAF, XOR, REF). This module adds a versioned family-level graph that links
immutable data references to computation, agents, routers and executors.
The two domains share family/revision identity and provenance contracts, but
their node and edge semantics remain deliberately separate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping


GRAPH_FORMAT = "RFS2-FAMILY-GRAPH"
GRAPH_SCHEMA_VERSION = 1
MAX_GRAPH_FILE_BYTES = 64 * 1024 * 1024
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DATA_NODE_TYPES = frozenset({
    "tensor_ref", "artifact_ref", "token_ref", "context_ref",
    "kv_cache_ref", "state_ref",
})
COMPUTE_NODE_TYPES = frozenset({
    "agent", "expert", "router", "operation", "model_executor",
})
ALL_NODE_TYPES = DATA_NODE_TYPES | COMPUTE_NODE_TYPES
DATA_EDGE_TYPES = frozenset({"DATA_DERIVES_FROM", "DATA_VERSION_OF"})
COMPUTE_EDGE_TYPES = frozenset({"DEPENDS_ON", "CALLS", "HANDOFF_TO", "ROUTES_TO"})
RESOURCE_EDGE_TYPES = frozenset({"READS", "WRITES", "PRODUCES"})
ALL_EDGE_TYPES = DATA_EDGE_TYPES | COMPUTE_EDGE_TYPES | RESOURCE_EDGE_TYPES
CONTROL_EDGE_TYPES = frozenset({"DEPENDS_ON", "CALLS", "HANDOFF_TO"})
DATA_LINEAGE_EDGE_TYPES = frozenset({"DATA_DERIVES_FROM", "DATA_VERSION_OF"})
AGENT_STATES = frozenset({"candidate", "validated", "published", "deprecated", "rejected"})


class FamilyGraphError(ValueError):
    """Raised when a family graph violates its schema or semantic contracts."""


class GraphDomain(str, Enum):
    DATA = "data"
    COMPUTE = "compute"


def _non_empty_string(value: Any, field_name: str, max_length: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise FamilyGraphError(f"{field_name} must be a non-empty string of at most {max_length} characters")
    return value


def _validate_json_value(value: Any, path: str = "value", depth: int = 0) -> None:
    if depth > 64:
        raise FamilyGraphError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FamilyGraphError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise FamilyGraphError(f"{path} contains a non-string object key")
            _validate_json_value(item, f"{path}.{key}", depth + 1)
        return
    raise FamilyGraphError(f"{path} contains a non-JSON value: {type(value).__name__}")


def _canonical_json_bytes(value: Any) -> bytes:
    _validate_json_value(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _validate_identifier(value: str, field_name: str) -> str:
    value = _non_empty_string(value, field_name, 128)
    if not _NODE_ID_RE.fullmatch(value):
        raise FamilyGraphError(f"{field_name} contains unsupported characters")
    return value


def _validate_shape(shape: Any) -> list[int]:
    if not isinstance(shape, (list, tuple)) or len(shape) > 32:
        raise FamilyGraphError("data shape must be a list/tuple with at most 32 dimensions")
    result: list[int] = []
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
            raise FamilyGraphError("data shape dimensions must be non-negative integers")
        result.append(dimension)
    return result


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    node_type: str
    version: str
    spec: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def domain(self) -> GraphDomain:
        return GraphDomain.DATA if self.node_type in DATA_NODE_TYPES else GraphDomain.COMPUTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "version": self.version,
            "spec": self.spec,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GraphNode":
        return cls(
            node_id=str(value["node_id"]),
            node_type=str(value["node_type"]),
            version=str(value.get("version", "1")),
            spec=copy.deepcopy(dict(value.get("spec", {}))),
            provenance=copy.deepcopy(dict(value.get("provenance", {}))),
        )


@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    edge_type: str
    source: str
    target: str
    spec: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "edge_type": self.edge_type,
            "source": self.source,
            "target": self.target,
            "spec": self.spec,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GraphEdge":
        return cls(
            edge_id=str(value["edge_id"]),
            edge_type=str(value["edge_type"]),
            source=str(value["source"]),
            target=str(value["target"]),
            spec=copy.deepcopy(dict(value.get("spec", {}))),
        )


class FamilyGraph:
    """Versioned graph joining data references and compute/agent nodes.

    Data reconstruction internals stay in their archive formats. A data node
    identifies a logical tensor/artifact/token/context/KV resource. Compute
    nodes reference those resources through typed READS/WRITES/PRODUCES edges.
    """

    def __init__(
        self,
        family_id: str,
        revision: str,
        *,
        parent_revision: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.family_id = _validate_identifier(family_id, "family_id")
        self.revision = _validate_identifier(revision, "revision")
        if parent_revision is not None:
            parent_revision = _validate_identifier(parent_revision, "parent_revision")
            if parent_revision == revision:
                raise FamilyGraphError("A graph revision cannot be its own parent")
        self.parent_revision = parent_revision
        self.metadata = copy.deepcopy(dict(metadata or {}))
        _validate_json_value(self.metadata, "metadata")
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self._out_edges: dict[str, list[GraphEdge]] = {}
        self._in_edges: dict[str, list[GraphEdge]] = {}
        self._next_edge = 1

    def add_node(
        self,
        node_id: str,
        node_type: str,
        *,
        version: str = "1",
        spec: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> GraphNode:
        node_id = _validate_identifier(node_id, "node_id")
        if node_id in self.nodes:
            raise FamilyGraphError(f"Node already exists: {node_id}")
        if node_type not in ALL_NODE_TYPES:
            raise FamilyGraphError(f"Unsupported node_type: {node_type!r}")
        version = _non_empty_string(version, "node version", 80)
        node = GraphNode(
            node_id=node_id,
            node_type=node_type,
            version=version,
            spec=copy.deepcopy(dict(spec or {})),
            provenance=copy.deepcopy(dict(provenance or {})),
        )
        _validate_json_value(node.spec, f"node[{node_id}].spec")
        _validate_json_value(node.provenance, f"node[{node_id}].provenance")
        self._validate_node(node)
        self.nodes[node_id] = node
        return node

    def add_data_ref(
        self,
        node_id: str,
        *,
        provider: str,
        uri: str,
        key: str,
        version: str,
        data_kind: str = "tensor",
        dtype: str | None = None,
        shape: Iterable[int] | None = None,
        sha256: str | None = None,
        writable: bool = False,
        metadata: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> GraphNode:
        node_type_by_kind = {
            "tensor": "tensor_ref",
            "artifact": "artifact_ref",
            "token": "token_ref",
            "context": "context_ref",
            "kv_cache": "kv_cache_ref",
            "state": "state_ref",
        }
        try:
            node_type = node_type_by_kind[data_kind]
        except KeyError as exc:
            raise FamilyGraphError(f"Unsupported data_kind: {data_kind!r}") from exc
        spec: dict[str, Any] = {
            "provider": provider,
            "uri": uri,
            "key": key,
            "version": version,
            "data_kind": data_kind,
            "writable": writable,
            "metadata": copy.deepcopy(dict(metadata or {})),
        }
        if dtype is not None:
            spec["dtype"] = dtype
        if shape is not None:
            spec["shape"] = list(shape)
        if sha256 is not None:
            spec["sha256"] = sha256
        return self.add_node(
            node_id, node_type, version=version, spec=spec, provenance=provenance
        )

    def add_compute_node(
        self,
        node_id: str,
        *,
        node_type: str,
        executor_id: str,
        version: str = "1",
        capabilities: Iterable[str] = (),
        config: Mapping[str, Any] | None = None,
        resources: Mapping[str, Any] | None = None,
        status: str = "published",
        provenance: Mapping[str, Any] | None = None,
        quality_score: float | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        artifact_sha256: str | None = None,
    ) -> GraphNode:
        if node_type not in {"agent", "expert", "operation", "model_executor"}:
            raise FamilyGraphError("add_compute_node supports agent/expert/operation/model_executor")
        spec: dict[str, Any] = {
            "executor_id": executor_id,
            "capabilities": sorted(set(capabilities)),
            "config": copy.deepcopy(dict(config or {})),
            "resources": copy.deepcopy(dict(resources or {})),
        }
        if node_type in {"agent", "expert"}:
            spec.update({
                "agent_id": agent_id or node_id,
                "agent_version": agent_version or version,
                "status": status,
            })
            if quality_score is not None:
                spec["quality_score"] = quality_score
            if artifact_sha256 is not None:
                spec["artifact_sha256"] = artifact_sha256
        return self.add_node(
            node_id, node_type, version=version, spec=spec, provenance=provenance
        )

    def add_router_node(
        self,
        node_id: str,
        *,
        top_k: int = 1,
        policy_id: str = "deterministic-capability-v1",
        routing: Mapping[str, Any] | None = None,
        aggregation_executor_id: str | None = None,
        version: str = "1",
        resources: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> GraphNode:
        spec: dict[str, Any] = {
            "policy_id": policy_id,
            "top_k": top_k,
            "routing": copy.deepcopy(dict(routing or {})),
        }
        if aggregation_executor_id is not None:
            spec["aggregation_executor_id"] = aggregation_executor_id
        if resources is not None:
            spec["resources"] = copy.deepcopy(dict(resources))
        return self.add_node(
            node_id, "router", version=version, spec=spec, provenance=provenance
        )

    def add_edge(
        self,
        edge_type: str,
        source: str,
        target: str,
        *,
        spec: Mapping[str, Any] | None = None,
        edge_id: str | None = None,
    ) -> GraphEdge:
        if edge_type not in ALL_EDGE_TYPES:
            raise FamilyGraphError(f"Unsupported edge_type: {edge_type!r}")
        if source not in self.nodes or target not in self.nodes:
            raise FamilyGraphError(f"Both edge endpoints must exist: {source!r} -> {target!r}")
        existing_ids = {edge.edge_id for edge in self.edges}
        if edge_id is None:
            while True:
                candidate = f"e{self._next_edge:010d}"
                self._next_edge += 1
                if candidate not in existing_ids:
                    edge_id = candidate
                    break
        edge_id = _validate_identifier(edge_id, "edge_id")
        if edge_id in existing_ids:
            raise FamilyGraphError(f"Edge already exists: {edge_id}")
        edge = GraphEdge(
            edge_id=edge_id,
            edge_type=edge_type,
            source=source,
            target=target,
            spec=copy.deepcopy(dict(spec or {})),
        )
        _validate_json_value(edge.spec, f"edge[{edge_id}].spec")
        self._validate_edge(edge)
        signature = (edge.edge_type, edge.source, edge.target, _canonical_json_bytes(edge.spec))
        for existing in self.edges:
            existing_signature = (
                existing.edge_type, existing.source, existing.target,
                _canonical_json_bytes(existing.spec),
            )
            if signature == existing_signature:
                raise FamilyGraphError("Duplicate graph edge")
        self.edges.append(edge)
        self._out_edges.setdefault(source, []).append(edge)
        self._in_edges.setdefault(target, []).append(edge)
        return edge

    def _rebuild_edge_indexes(self) -> None:
        outgoing: dict[str, list[GraphEdge]] = {}
        incoming: dict[str, list[GraphEdge]] = {}
        for edge in self.edges:
            outgoing.setdefault(edge.source, []).append(edge)
            incoming.setdefault(edge.target, []).append(edge)
        self._out_edges = outgoing
        self._in_edges = incoming

    def edges_from(self, source: str, edge_types: Iterable[str] | None = None) -> list[GraphEdge]:
        allowed = set(edge_types) if edge_types is not None else None
        edges = self._out_edges.get(source, ())
        if allowed is None:
            return list(edges)
        return [edge for edge in edges if edge.edge_type in allowed]

    def edges_to(self, target: str, edge_types: Iterable[str] | None = None) -> list[GraphEdge]:
        allowed = set(edge_types) if edge_types is not None else None
        edges = self._in_edges.get(target, ())
        if allowed is None:
            return list(edges)
        return [edge for edge in edges if edge.edge_type in allowed]

    @staticmethod
    def _validate_node(node: GraphNode) -> None:
        if node.domain is GraphDomain.DATA:
            spec = node.spec
            for key in ("provider", "uri", "key", "version", "data_kind"):
                _non_empty_string(spec.get(key), f"{node.node_id}.{key}")
            if spec["data_kind"] not in {"tensor", "artifact", "token", "context", "kv_cache", "state"}:
                raise FamilyGraphError(f"Invalid data_kind on node {node.node_id}")
            if "shape" in spec:
                spec["shape"] = _validate_shape(spec["shape"])
            if "sha256" in spec and not _SHA256_RE.fullmatch(str(spec["sha256"])):
                raise FamilyGraphError(f"Invalid SHA-256 on data node {node.node_id}")
            if not isinstance(spec.get("writable", False), bool):
                raise FamilyGraphError(f"writable must be boolean on data node {node.node_id}")
            if not isinstance(spec.get("metadata", {}), dict):
                raise FamilyGraphError(f"metadata must be an object on data node {node.node_id}")
            if spec["data_kind"] == "tensor":
                _non_empty_string(spec.get("dtype"), f"{node.node_id}.dtype")
                if "shape" not in spec:
                    raise FamilyGraphError(f"Tensor data node {node.node_id} must declare shape")
        else:
            spec = node.spec
            if node.node_type in {"agent", "expert", "operation", "model_executor"}:
                _non_empty_string(spec.get("executor_id"), f"{node.node_id}.executor_id")
                capabilities = spec.get("capabilities", [])
                if not isinstance(capabilities, list) or any(
                    not isinstance(item, str) or not item for item in capabilities
                ):
                    raise FamilyGraphError(f"Invalid capabilities on compute node {node.node_id}")
                if len(set(capabilities)) != len(capabilities):
                    raise FamilyGraphError(f"Duplicate capabilities on compute node {node.node_id}")
                if not isinstance(spec.get("config", {}), dict) or not isinstance(spec.get("resources", {}), dict):
                    raise FamilyGraphError(f"config and resources must be objects on compute node {node.node_id}")
                resources = spec.get("resources", {})
                for resource_key in ("estimated_latency_ms", "cost_units"):
                    if resource_key in resources:
                        resource_value = resources[resource_key]
                        if (
                            isinstance(resource_value, bool)
                            or not isinstance(resource_value, (int, float))
                            or not math.isfinite(float(resource_value))
                            or float(resource_value) < 0
                        ):
                            raise FamilyGraphError(
                                f"{resource_key} must be finite and non-negative on {node.node_id}"
                            )
                for memory_key in ("estimated_memory_bytes", "resident_memory_bytes"):
                    if memory_key in resources:
                        memory_value = resources[memory_key]
                        if (
                            isinstance(memory_value, bool)
                            or not isinstance(memory_value, int)
                            or memory_value < 0
                        ):
                            raise FamilyGraphError(
                                f"{memory_key} must be a non-negative integer on {node.node_id}"
                            )
                if "reliability_score" in resources:
                    reliability = resources["reliability_score"]
                    if (
                        isinstance(reliability, bool)
                        or not isinstance(reliability, (int, float))
                        or not math.isfinite(float(reliability))
                        or not 0 <= float(reliability) <= 1
                    ):
                        raise FamilyGraphError(
                            f"reliability_score must be between 0 and 1 on {node.node_id}"
                        )
                if "available" in resources and not isinstance(resources["available"], bool):
                    raise FamilyGraphError(f"resources.available must be boolean on {node.node_id}")
            if node.node_type in {"agent", "expert"}:
                for key in ("agent_id", "agent_version"):
                    _non_empty_string(spec.get(key), f"{node.node_id}.{key}")
                if spec.get("status") not in AGENT_STATES:
                    raise FamilyGraphError(f"Invalid agent state on node {node.node_id}")
                if "quality_score" in spec:
                    score = float(spec["quality_score"])
                    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                        raise FamilyGraphError(f"quality_score must be between 0 and 1 on {node.node_id}")
                if "artifact_sha256" in spec and not _SHA256_RE.fullmatch(str(spec["artifact_sha256"])):
                    raise FamilyGraphError(f"Invalid artifact SHA-256 on {node.node_id}")
            if node.node_type == "router":
                resources = spec.get("resources", {})
                if not isinstance(resources, dict):
                    raise FamilyGraphError(f"router resources must be an object on {node.node_id}")
                for memory_key in ("estimated_memory_bytes", "resident_memory_bytes"):
                    if memory_key in resources:
                        memory_value = resources[memory_key]
                        if (
                            isinstance(memory_value, bool)
                            or not isinstance(memory_value, int)
                            or memory_value < 0
                        ):
                            raise FamilyGraphError(
                                f"{memory_key} must be a non-negative integer on {node.node_id}"
                            )
                _non_empty_string(spec.get("policy_id"), f"{node.node_id}.policy_id")
                top_k = spec.get("top_k", 1)
                if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                    raise FamilyGraphError(f"router top_k must be a positive integer on {node.node_id}")
                routing = spec.get("routing", {})
                if not isinstance(routing, dict):
                    raise FamilyGraphError(f"router routing config must be an object on {node.node_id}")
                required_capabilities = routing.get("required_capabilities", [])
                if (
                    not isinstance(required_capabilities, list)
                    or any(not isinstance(item, str) or not item for item in required_capabilities)
                    or len(set(required_capabilities)) != len(required_capabilities)
                ):
                    raise FamilyGraphError(
                        f"router required_capabilities must be unique non-empty strings on {node.node_id}"
                    )
                configured_top_k = routing.get("top_k", top_k)
                if (
                    isinstance(configured_top_k, bool)
                    or not isinstance(configured_top_k, int)
                    or configured_top_k < 1
                ):
                    raise FamilyGraphError(
                        f"router routing.top_k must be a positive integer on {node.node_id}"
                    )
                for budget_key in ("max_latency_ms", "max_cost_units"):
                    if budget_key in routing:
                        budget_value = routing[budget_key]
                        if (
                            isinstance(budget_value, bool)
                            or not isinstance(budget_value, (int, float))
                            or not math.isfinite(float(budget_value))
                            or float(budget_value) < 0
                        ):
                            raise FamilyGraphError(
                                f"router {budget_key} must be finite and non-negative on {node.node_id}"
                            )
                if "max_memory_bytes" in routing:
                    memory_budget = routing["max_memory_bytes"]
                    if (
                        isinstance(memory_budget, bool)
                        or not isinstance(memory_budget, int)
                        or memory_budget < 0
                    ):
                        raise FamilyGraphError(
                            f"router max_memory_bytes must be a non-negative integer on {node.node_id}"
                        )
                for score_key in ("min_quality", "min_reliability"):
                    if score_key in routing:
                        score_value = routing[score_key]
                        if (
                            isinstance(score_value, bool)
                            or not isinstance(score_value, (int, float))
                            or not math.isfinite(float(score_value))
                            or not 0 <= float(score_value) <= 1
                        ):
                            raise FamilyGraphError(
                                f"router {score_key} must be between 0 and 1 on {node.node_id}"
                            )
                aggregation = spec.get("aggregation_executor_id")
                if aggregation is not None:
                    _non_empty_string(aggregation, f"{node.node_id}.aggregation_executor_id")

    def _validate_edge(self, edge: GraphEdge) -> None:
        source = self.nodes[edge.source]
        target = self.nodes[edge.target]
        source_compute = source.domain is GraphDomain.COMPUTE
        target_compute = target.domain is GraphDomain.COMPUTE
        source_data = source.domain is GraphDomain.DATA
        target_data = target.domain is GraphDomain.DATA
        if edge.edge_type in DATA_EDGE_TYPES and not (source_data and target_data):
            raise FamilyGraphError(f"{edge.edge_type} must connect data nodes")
        if edge.edge_type in CONTROL_EDGE_TYPES and not (source_compute and target_compute):
            raise FamilyGraphError(f"{edge.edge_type} must connect compute nodes")
        if edge.edge_type == "ROUTES_TO":
            if source.node_type != "router" or target.node_type not in {"agent", "expert"}:
                raise FamilyGraphError("ROUTES_TO must connect a router to an agent/expert node")
        if edge.edge_type in RESOURCE_EDGE_TYPES and not (source_compute and target_data):
            raise FamilyGraphError(f"{edge.edge_type} must connect a compute node to a data node")
        if edge.edge_type in {"WRITES", "PRODUCES"} and not target.spec.get("writable", False):
            raise FamilyGraphError(f"{edge.edge_type} target must be declared writable: {target.node_id}")

    @staticmethod
    def _assert_acyclic(nodes: Iterable[str], edges: Iterable[tuple[str, str]], label: str) -> None:
        adjacency: dict[str, list[str]] = {node: [] for node in nodes}
        indegree: dict[str, int] = {node: 0 for node in adjacency}
        for source, target in edges:
            adjacency.setdefault(source, []).append(target)
            indegree.setdefault(target, 0)
            indegree[target] += 1
        ready = [node for node, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for child in adjacency.get(node, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(indegree):
            raise FamilyGraphError(f"Cycle detected in {label}")

    def validate(self) -> dict[str, Any]:
        if not self.family_id or not self.revision:
            raise FamilyGraphError("Graph family_id and revision are required")
        _validate_json_value(self.metadata, "metadata")
        if len(self.nodes) > 1_000_000 or len(self.edges) > 4_000_000:
            raise FamilyGraphError("Graph exceeds configured node/edge limits")
        for node_id, node in self.nodes.items():
            if node_id != node.node_id:
                raise FamilyGraphError(f"Node index mismatch for {node_id}")
            _validate_identifier(node_id, "node_id")
            if node.node_type not in ALL_NODE_TYPES:
                raise FamilyGraphError(f"Unsupported node type: {node.node_type}")
            _validate_json_value(node.spec, f"node[{node_id}].spec")
            _validate_json_value(node.provenance, f"node[{node_id}].provenance")
            self._validate_node(node)
        seen_edge_ids: set[str] = set()
        for edge in self.edges:
            if edge.edge_id in seen_edge_ids:
                raise FamilyGraphError(f"Duplicate edge id: {edge.edge_id}")
            seen_edge_ids.add(edge.edge_id)
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise FamilyGraphError(f"Missing endpoint in edge {edge.edge_id}")
            self._validate_edge(edge)
        compute_ids = [node_id for node_id, node in self.nodes.items() if node.domain is GraphDomain.COMPUTE]
        data_ids = [node_id for node_id, node in self.nodes.items() if node.domain is GraphDomain.DATA]
        self._assert_acyclic(
            compute_ids,
            (
                (edge.source, edge.target)
                for edge in self.edges
                if edge.edge_type in CONTROL_EDGE_TYPES or edge.edge_type == "ROUTES_TO"
            ),
            "compute/control/routing graph",
        )
        self._assert_acyclic(
            data_ids,
            ((edge.source, edge.target) for edge in self.edges if edge.edge_type in DATA_LINEAGE_EDGE_TYPES),
            "data lineage graph",
        )
        self._rebuild_edge_indexes()
        return {
            "ok": True,
            "family_id": self.family_id,
            "revision": self.revision,
            "node_count": len(self.nodes),
            "data_node_count": len(data_ids),
            "compute_node_count": len(compute_ids),
            "edge_count": len(self.edges),
            "edge_types": {
                edge_type: sum(1 for edge in self.edges if edge.edge_type == edge_type)
                for edge_type in sorted(ALL_EDGE_TYPES)
                if any(edge.edge_type == edge_type for edge in self.edges)
            },
        }

    def to_manifest(self) -> dict[str, Any]:
        self.validate()
        return {
            "format": GRAPH_FORMAT,
            "schema_version": GRAPH_SCHEMA_VERSION,
            "family_id": self.family_id,
            "revision": self.revision,
            "parent_revision": self.parent_revision,
            "metadata": self.metadata,
            "nodes": [self.nodes[key].to_dict() for key in sorted(self.nodes)],
            "edges": [edge.to_dict() for edge in self.edges],
        }

    def to_dict(self) -> dict[str, Any]:
        manifest = self.to_manifest()
        return {
            "manifest": manifest,
            "sha256": hashlib.sha256(_canonical_json_bytes(manifest)).hexdigest(),
        }

    @classmethod
    def from_dict(cls, envelope: Mapping[str, Any]) -> "FamilyGraph":
        if not isinstance(envelope, Mapping) or not isinstance(envelope.get("manifest"), Mapping):
            raise FamilyGraphError("Invalid Family Graph envelope")
        manifest = dict(envelope["manifest"])
        expected_hash = envelope.get("sha256")
        if not isinstance(expected_hash, str) or not _SHA256_RE.fullmatch(expected_hash):
            raise FamilyGraphError("Family Graph envelope is missing a valid SHA-256")
        actual_hash = hashlib.sha256(_canonical_json_bytes(manifest)).hexdigest()
        if actual_hash != expected_hash:
            raise FamilyGraphError("Family Graph manifest SHA-256 mismatch")
        if manifest.get("format") != GRAPH_FORMAT:
            raise FamilyGraphError(f"Unsupported graph format: {manifest.get('format')!r}")
        schema_version = manifest.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != GRAPH_SCHEMA_VERSION
        ):
            raise FamilyGraphError(f"Unsupported graph schema version: {schema_version!r}")
        graph = cls(
            family_id=manifest["family_id"],
            revision=manifest["revision"],
            parent_revision=manifest.get("parent_revision"),
            metadata=manifest.get("metadata", {}),
        )
        nodes = manifest.get("nodes")
        edges = manifest.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise FamilyGraphError("Family Graph nodes and edges must be arrays")
        for item in nodes:
            node = GraphNode.from_dict(item)
            if node.node_id in graph.nodes:
                raise FamilyGraphError(f"Duplicate node id: {node.node_id}")
            graph.nodes[node.node_id] = node
        for item in edges:
            edge = GraphEdge.from_dict(item)
            graph.edges.append(edge)
        graph._rebuild_edge_indexes()
        graph._next_edge = len(graph.edges) + 1
        graph.validate()
        return graph

    def save(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json_bytes(self.to_dict())
        if len(payload) > MAX_GRAPH_FILE_BYTES:
            raise FamilyGraphError(f"Serialized graph exceeds {MAX_GRAPH_FILE_BYTES} bytes")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return {
            "ok": True,
            "path": str(destination),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "FamilyGraph":
        source = Path(path)
        size = source.stat().st_size
        if size > MAX_GRAPH_FILE_BYTES:
            raise FamilyGraphError(f"Graph file exceeds {MAX_GRAPH_FILE_BYTES} bytes")
        with source.open("rb") as stream:
            raw = stream.read(MAX_GRAPH_FILE_BYTES + 1)
        if len(raw) > MAX_GRAPH_FILE_BYTES:
            raise FamilyGraphError("Graph file grew beyond configured size limit")
        try:
            envelope = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FamilyGraphError("Graph file is not valid UTF-8 JSON") from exc
        return cls.from_dict(envelope)

    def fork(self, revision: str, *, metadata: Mapping[str, Any] | None = None) -> "FamilyGraph":
        """Create a new graph revision with this revision as parent."""
        child = FamilyGraph(
            self.family_id,
            revision,
            parent_revision=self.revision,
            metadata=copy.deepcopy(self.metadata if metadata is None else dict(metadata)),
        )
        child.nodes = copy.deepcopy(self.nodes)
        child.edges = copy.deepcopy(self.edges)
        child._rebuild_edge_indexes()
        child._next_edge = self._next_edge
        return child


__all__ = [
    "AGENT_STATES", "ALL_EDGE_TYPES", "ALL_NODE_TYPES", "COMPUTE_NODE_TYPES",
    "DATA_EDGE_TYPES", "DATA_NODE_TYPES", "FamilyGraph", "FamilyGraphError",
    "GraphDomain", "GraphEdge", "GraphNode",
]
