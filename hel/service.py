"""End-to-end HEL serving facade with graph hash and generation pinning."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from rfs2.agent_registry import AgentCatalog
from rfs2.family_catalog import FamilyGraphCatalog
from rfs2.family_graph import FamilyGraph

from .controller import HELController, HELResponse, HELTask
from .serving import HELServingRegistry, ServingError, ServingGeneration


class HELServiceError(RuntimeError):
    """Raised when a pinned HEL serving generation cannot handle the request."""


@dataclass(frozen=True)
class HELServiceResponse:
    result: HELResponse
    generation_id: str
    graph_sha256: str
    pinned_agent_versions: dict[str, str]


class HELService:
    """Load an immutable graph generation and execute each request on that pin."""

    def __init__(
        self,
        serving: HELServingRegistry,
        controller: HELController,
        agent_catalog: AgentCatalog,
        *,
        graph_roots: Iterable[str | Path],
        family_graph_catalog: FamilyGraphCatalog | None = None,
    ) -> None:
        roots = tuple(Path(root).expanduser().resolve() for root in graph_roots)
        if not roots:
            raise ValueError("HELService requires at least one allowlisted graph root")
        if controller.agent_catalog is not agent_catalog:
            raise ValueError("HELService and HELController must share the same AgentCatalog")
        self.serving = serving
        self.controller = controller
        self.agent_catalog = agent_catalog
        self.family_graph_catalog = family_graph_catalog
        self.graph_roots = roots

    def _resolve_graph_path(self, uri: str) -> Path:
        candidate = Path(uri).expanduser()
        if not candidate.is_absolute():
            candidate = self.graph_roots[0] / candidate
        resolved = candidate.resolve(strict=True)
        for root in self.graph_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise HELServiceError("Generation graph URI resolves outside configured graph roots")

    def _load_generation_graph(
        self,
        generation: ServingGeneration,
        *,
        allow_deprecated: bool = False,
    ) -> FamilyGraph:
        path = self._resolve_graph_path(generation.graph_uri)
        if not path.is_file():
            raise HELServiceError(f"Generation graph file is missing: {path.name}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != generation.graph_sha256:
            raise HELServiceError("Serving generation graph SHA-256 mismatch")
        if self.family_graph_catalog is not None:
            try:
                revision_record = self.family_graph_catalog.get(
                    generation.family_id,
                    generation.graph_revision,
                )
            except Exception as exc:
                raise HELServiceError(
                    "Serving graph revision is absent from FamilyGraphCatalog"
                ) from exc
            if revision_record.sha256 != digest:
                raise HELServiceError("Serving graph hash differs from FamilyGraphCatalog")
            if Path(revision_record.uri).resolve() != path.resolve():
                raise HELServiceError("Serving graph URI differs from FamilyGraphCatalog")
            if not self.family_graph_catalog.is_runnable(
                generation.family_id,
                generation.graph_revision,
                pinned=allow_deprecated,
            ):
                state = "published" if not allow_deprecated else "published/retained"
                raise HELServiceError(
                    f"Serving graph revision is not {state}: "
                    f"{generation.family_id}@{generation.graph_revision}"
                )
        try:
            graph = FamilyGraph.load(path)
        except Exception as exc:
            raise HELServiceError(f"Serving generation graph cannot be loaded: {exc}") from exc
        if graph.family_id != generation.family_id:
            raise HELServiceError("Loaded graph family_id does not match the serving generation")
        if graph.revision != generation.graph_revision:
            raise HELServiceError("Loaded graph revision does not match the serving generation")
        return graph

    def _validate_runtime_bindings(self, graph: FamilyGraph) -> None:
        runtime = self.controller.runtime
        for node in graph.nodes.values():
            if node.node_type in {"agent", "expert", "operation", "model_executor"}:
                executor_id = str(node.spec.get("executor_id", ""))
                if not runtime.executors.contains(executor_id):
                    raise HELServiceError(
                        f"Graph executor is not registered: {node.node_id} -> {executor_id}"
                    )
            if node.node_type == "model_executor":
                config = dict(node.spec.get("config", {}))
                tokenizer_id = config.get("tokenizer_id")
                tokenizer_version = config.get("tokenizer_version")
                if (
                    not isinstance(tokenizer_id, str)
                    or not isinstance(tokenizer_version, str)
                    or not runtime.tokenizers.contains(tokenizer_id, tokenizer_version)
                ):
                    raise HELServiceError(
                        f"Model tokenizer is not registered for {node.node_id}: "
                        f"{tokenizer_id}@{tokenizer_version}"
                    )
                tokenizer_descriptor = runtime.tokenizers.get(
                    tokenizer_id,
                    tokenizer_version,
                )
                expected_tokenizer_sha = config.get("tokenizer_artifact_sha256")
                expected_vocab_size = config.get("tokenizer_vocab_size")
                if (
                    not isinstance(expected_tokenizer_sha, str)
                    or isinstance(expected_vocab_size, bool)
                    or not isinstance(expected_vocab_size, int)
                    or tokenizer_descriptor.artifact_sha256 != expected_tokenizer_sha.lower()
                    or tokenizer_descriptor.vocab_size != expected_vocab_size
                ):
                    raise HELServiceError(
                        f"Registered tokenizer differs from pinned model contract: "
                        f"{tokenizer_id}@{tokenizer_version}"
                    )
                missing_inputs = [
                    modality for modality in config.get("input_modalities", [])
                    if not runtime.modality_adapters.has_input(modality)
                ]
                missing_outputs = [
                    modality for modality in config.get("output_modalities", [])
                    if not runtime.modality_adapters.has_output(modality)
                ]
                if missing_inputs or missing_outputs:
                    raise HELServiceError(
                        f"Model modality adapters are missing for {node.node_id}: "
                        f"inputs={missing_inputs}, outputs={missing_outputs}"
                    )
            if node.node_type == "router":
                aggregation_id = node.spec.get("aggregation_executor_id")
                if aggregation_id and not runtime.executors.contains(str(aggregation_id)):
                    raise HELServiceError(
                        f"Router aggregation executor is not registered: {node.node_id} -> {aggregation_id}"
                    )
        for edge in graph.edges:
            if edge.edge_type not in {"READS", "WRITES", "PRODUCES"}:
                continue
            data_node = graph.nodes[edge.target]
            provider_id = str(data_node.spec.get("provider", ""))
            if not runtime.data_providers.contains(provider_id):
                raise HELServiceError(
                    f"Graph data provider is not registered: {data_node.node_id} -> {provider_id}"
                )
            if edge.edge_type in {"WRITES", "PRODUCES"} and not runtime.data_providers.can_write(provider_id):
                raise HELServiceError(
                    f"Graph data provider has no writer: {data_node.node_id} -> {provider_id}"
                )

    def _validate_pinned_agents(
        self,
        generation: ServingGeneration,
        *,
        allow_deprecated: bool = False,
    ) -> None:
        for agent_id, version in generation.agent_versions.items():
            runnable = (
                self.agent_catalog.is_runnable(agent_id, version, pinned=True)
                if allow_deprecated
                else self.agent_catalog.is_published(agent_id, version)
            )
            if not runnable:
                state = "published/retained" if allow_deprecated else "active published"
                raise HELServiceError(
                    f"Pinned agent version is not {state}: {agent_id}@{version}"
                )

    def route_policy_sha256(
        self,
        graph: FamilyGraph,
        route_policy_id: str,
    ) -> str:
        """Fingerprint every router spec and global MoE score weights for one policy."""
        routers = sorted(
            (
                node for node in graph.nodes.values()
                if node.node_type == "router"
                and node.spec.get("policy_id") == route_policy_id
            ),
            key=lambda node: node.node_id,
        )
        if not routers:
            raise HELServiceError(f"No router found for route policy {route_policy_id!r}")
        manifest = {
            "policy_id": route_policy_id,
            "routers": [
                {
                    "node_id": node.node_id,
                    "node_version": node.version,
                    "spec": dict(node.spec),
                }
                for node in routers
            ],
            "weights": self.controller.runtime.router.weights.normalized(),
        }
        try:
            payload = json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise HELServiceError("Route policy manifest is not canonical JSON") from exc
        return hashlib.sha256(payload).hexdigest()

    def _validate_generation_graph_contract(
        self,
        graph: FamilyGraph,
        generation: ServingGeneration,
    ) -> None:
        model_matches: list[Mapping[str, Any]] = []
        router_matches: list[str] = []
        graph_agents: dict[tuple[str, str], list[Any]] = {}
        for node in graph.nodes.values():
            if node.node_type == "model_executor":
                config = dict(node.spec.get("config", {}))
                if (
                    config.get("model_id") == generation.model_id
                    and config.get("model_version") == generation.model_version
                    and config.get("contract_sha256") == generation.model_contract_sha256
                ):
                    model_matches.append(config)
            elif node.node_type == "router":
                if node.spec.get("policy_id") == generation.route_policy_id:
                    router_matches.append(node.node_id)
            elif node.node_type in {"agent", "expert"}:
                identity = (
                    str(node.spec.get("agent_id", "")),
                    str(node.spec.get("agent_version", node.version)),
                )
                graph_agents.setdefault(identity, []).append(node)

        if not model_matches:
            raise HELServiceError(
                "Pinned graph has no model_executor matching model_id, model_version and contract SHA-256"
            )
        expected_inputs = set(generation.input_modalities)
        expected_outputs = set(generation.output_modalities)
        if not any(
            set(config.get("input_modalities", [])) == expected_inputs
            and set(config.get("output_modalities", [])) == expected_outputs
            for config in model_matches
        ):
            raise HELServiceError(
                "Serving generation modalities do not match the pinned model executor contract"
            )
        if not router_matches:
            raise HELServiceError(
                "Pinned graph has no router matching the serving route policy"
            )
        actual_route_policy_sha256 = self.route_policy_sha256(
            graph,
            generation.route_policy_id,
        )
        if actual_route_policy_sha256 != generation.route_policy_sha256:
            raise HELServiceError(
                "Pinned graph/router configuration or MoE score weights differ from route policy SHA-256"
            )

        for agent_id, version in generation.agent_versions.items():
            matching_nodes = graph_agents.get((agent_id, version), [])
            if not matching_nodes:
                raise HELServiceError(
                    f"Pinned graph is missing agent version {agent_id}@{version}"
                )
            catalog_version = self.agent_catalog.get(agent_id, version)
            valid_nodes = [
                node for node in matching_nodes
                if node.spec.get("status") == "published"
                and node.spec.get("executor_id") == catalog_version.executor_id
                and tuple(node.spec.get("capabilities", [])) == tuple(sorted(catalog_version.capabilities))
                and float(node.spec.get("quality_score", -1.0)) == float(catalog_version.quality_score)
                and dict(node.spec.get("resources", {})) == dict(catalog_version.resources)
                and node.spec.get("artifact_sha256") == catalog_version.artifact_sha256
            ]
            if not valid_nodes:
                raise HELServiceError(
                    f"Graph metadata does not match the published artifact/executor for {agent_id}@{version}"
                )
            reachable = any(
                edge.edge_type == "ROUTES_TO"
                and edge.target in {node.node_id for node in valid_nodes}
                and edge.source in router_matches
                for edge in graph.edges
            )
            if not reachable:
                raise HELServiceError(
                    f"Pinned agent {agent_id}@{version} is not reachable from the serving route policy"
                )

    @staticmethod
    def _validate_entrypoints(
        graph: FamilyGraph,
        reasoning_entry: str,
        critic_entry: str | None,
    ) -> None:
        for label, node_id in (("reasoning", reasoning_entry), ("critic", critic_entry)):
            if node_id is None:
                continue
            node = graph.nodes.get(node_id)
            if node is None or node.domain.value != "compute":
                raise HELServiceError(f"{label} entrypoint is not a compute node in the pinned graph: {node_id}")

    @staticmethod
    def _validate_reasoning_route_reachability(
        graph: FamilyGraph,
        reasoning_entry: str,
        router_node_ids: set[str],
        pinned_agent_versions: Mapping[str, str],
    ) -> None:
        pending = [reasoning_entry]
        visited: set[str] = set()
        control_types = {"DEPENDS_ON", "CALLS", "HANDOFF_TO"}
        while pending:
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            pending.extend(
                edge.target
                for edge in graph.edges_from(node_id, control_types)
                if edge.target not in visited
            )
            if node_id in router_node_ids:
                pending.extend(
                    edge.target
                    for edge in graph.edges_from(node_id, {"ROUTES_TO"})
                    if edge.target not in visited
                )

        reachable_routers = visited.intersection(router_node_ids)
        if not reachable_routers:
            raise HELServiceError(
                "Reasoning entrypoint cannot reach a router using the serving route policy"
            )

        missing_agents = []
        for agent_id, version in pinned_agent_versions.items():
            reachable = any(
                node_id in visited
                and graph.nodes[node_id].node_type in {"agent", "expert"}
                and graph.nodes[node_id].spec.get("agent_id") == agent_id
                and graph.nodes[node_id].spec.get("agent_version", graph.nodes[node_id].version) == version
                for node_id in visited
            )
            if not reachable:
                missing_agents.append(f"{agent_id}@{version}")
        if missing_agents:
            raise HELServiceError(
                "Reasoning entrypoint cannot route to pinned agents: "
                + ", ".join(sorted(missing_agents))
            )

    @staticmethod
    def _entrypoints(generation: ServingGeneration) -> tuple[str, str | None]:
        entrypoints = generation.provenance.get("entrypoints")
        if not isinstance(entrypoints, dict):
            raise HELServiceError("Serving generation provenance must contain an entrypoints object")
        reasoning = entrypoints.get("reasoning")
        critic = entrypoints.get("critic")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise HELServiceError("Serving generation is missing a reasoning entrypoint")
        if critic is not None and (not isinstance(critic, str) or not critic.strip()):
            raise HELServiceError("Serving generation critic entrypoint is invalid")
        return reasoning, critic

    def handle(self, task: HELTask, *, lease_seconds: int = 300, **controller_options: Any) -> HELServiceResponse:
        task.validate()
        lease = self.serving.acquire(
            request_id=task.task_id,
            owner_scope=task.owner_scope,
            lease_seconds=lease_seconds,
        )
        generation = lease.generation
        external_cancellation_check = controller_options.get("cancellation_check")
        if external_cancellation_check is not None and not callable(external_cancellation_check):
            self.serving.release(lease.lease_token, owner_scope=task.owner_scope)
            raise HELServiceError("cancellation_check must be callable")

        def renew_generation_lease() -> bool:
            self.serving.renew(
                lease.lease_token,
                owner_scope=task.owner_scope,
                lease_seconds=lease_seconds,
            )
            return bool(
                external_cancellation_check()
                if external_cancellation_check is not None
                else False
            )

        try:
            self.serving.renew(
                lease.lease_token,
                owner_scope=task.owner_scope,
                lease_seconds=lease_seconds,
            )
            controller_options["cancellation_check"] = renew_generation_lease
            # Resolve the current lease, rather than a potentially changed active generation.
            pinned = self.serving.resolve_lease(
                lease.lease_token,
                owner_scope=task.owner_scope,
            )
            if pinned.generation_id != generation.generation_id:
                raise HELServiceError("Serving lease generation pin changed unexpectedly")
            if task.modality not in generation.input_modalities:
                raise HELServiceError(
                    f"Active generation does not accept input modality {task.modality!r}"
                )
            if task.output_modality is not None and task.output_modality not in generation.output_modalities:
                raise HELServiceError(
                    f"Active generation does not produce output modality {task.output_modality!r}"
                )
            # acquire() returns only the current active generation. This lease
            # pins that generation even if a concurrent publication moves it to
            # draining immediately after resolve_lease().
            allow_deprecated = True
            if pinned.status not in {"active", "draining"}:
                raise HELServiceError(
                    f"Serving generation is not runnable: {pinned.status}"
                )
            self._validate_pinned_agents(
                generation,
                allow_deprecated=allow_deprecated,
            )
            graph = self._load_generation_graph(
                generation,
                allow_deprecated=allow_deprecated,
            )
            self._validate_runtime_bindings(graph)
            self._validate_generation_graph_contract(graph, generation)
            reasoning_entry, critic_entry = self._entrypoints(generation)
            self._validate_entrypoints(graph, reasoning_entry, critic_entry)
            matching_routers = {
                node.node_id for node in graph.nodes.values()
                if node.node_type == "router"
                and node.spec.get("policy_id") == generation.route_policy_id
            }
            self._validate_reasoning_route_reachability(
                graph,
                reasoning_entry,
                matching_routers,
                generation.agent_versions,
            )
            result = self.controller.process(
                graph,
                task,
                reasoning_entry_node_id=reasoning_entry,
                critic_entry_node_id=critic_entry,
                agent_version_pins=dict(generation.agent_versions),
                **controller_options,
            )
            return HELServiceResponse(
                result=result,
                generation_id=generation.generation_id,
                graph_sha256=generation.graph_sha256,
                pinned_agent_versions=dict(generation.agent_versions),
            )
        except ServingError as exc:
            raise HELServiceError(str(exc)) from exc
        finally:
            self.serving.release(
                lease.lease_token,
                owner_scope=task.owner_scope,
            )


__all__ = ["HELService", "HELServiceError", "HELServiceResponse"]
