"""Unified HEL application runtime wiring all RFS2/HEL subsystems."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from rfs2.agent_graph import add_published_agent_to_graph
from rfs2.family_graph import FamilyGraph
from rfs2.family_catalog import FamilyGraphCatalog, FamilyGraphRevision

from rfs2.agent_registry import AgentCatalog
from rfs2.builtin_providers import BuiltInFamilyProviders
from rfs2.compute_runtime import (
    ComputeGraphRuntime,
    DataProviderRegistry,
    ExecutionBudget,
    ExecutorRegistry,
)
from rfs2.hel_memory import HELMemoryCatalog
from rfs2.learning_pipeline import (
    EvaluationSource,
    LearningPipeline,
    SkillTrainingSpec,
    TrainerCallable,
    TrainingSource,
    EvaluatorCallable,
)
from rfs2.moe import MoERouter, RouteWeights

from .controller import HELController, HELTask
from .context import ContextCatalog
from .kv_cache import KVCacheCatalog
from .improvement import ImprovementPlanner, SkillProposal
from .modalities import ModalityAdapterRegistry, ModalityPipeline, register_text_utf8
from .model_adapter import ModelContract, ModelExecutorAdapter
from .serving import HELServingRegistry
from .service import HELService, HELServiceResponse
from .tokenizers import TokenizerBackend, TokenizerRegistry


_RUNTIME_STATE_FORMAT = "HEL-RUNTIME-CHECKPOINT"
_RUNTIME_STATE_SCHEMA_VERSION = 2
_RUNTIME_STATE_FILES = (
    "agents.json",
    "family_graphs.json",
    "memory.json",
    "context.json",
    "improvement.json",
    "serving_generations.json",
    "kv_cache.json",
)
_RUNTIME_STATE_MAX_MANIFEST_BYTES = 1024 * 1024
_RUNTIME_STATE_MAX_FILE_BYTES = 64 * 1024 * 1024
_RUNTIME_STATE_HASH_BLOCK_BYTES = 1024 * 1024


def _canonical_runtime_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _fsync_runtime_directory(path: Path) -> bool:
    """Return whether directory-entry durability was confirmed."""
    if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
        return False
    try:
        directory_fd = os.open(str(path), os.O_DIRECTORY | os.O_RDONLY)
    except OSError as exc:
        if exc.errno in {errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)}:
            return False
        raise
    try:
        os.fsync(directory_fd)
    except OSError as exc:
        if exc.errno in {
            errno.EINVAL,
            errno.ENOTSUP,
            getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
        }:
            return False
        raise
    finally:
        os.close(directory_fd)
    return True


class _RuntimeManifestPublishError(RuntimeError):
    """The manifest rename happened, but its parent directory could not be synced."""


def _replace_runtime_path(source: Path, destination: Path) -> bool:
    """Atomically replace a path; use Windows write-through rename when available."""
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move_file_ex = kernel32.MoveFileExW
        move_file_ex.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        move_file_ex.restype = ctypes.c_int
        flags = 0x1 | 0x8  # MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        if not move_file_ex(str(source), str(destination), flags):
            error = ctypes.get_last_error()
            raise OSError(error, os.strerror(error), str(destination))
        return True
    os.replace(source, destination)
    return False


def _atomic_runtime_write(path: Path, payload: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        write_through_replace = _replace_runtime_path(Path(temporary), path)
        try:
            directory_fsynced = (
                _fsync_runtime_directory(path.parent) or write_through_replace
            )
        except OSError as exc:
            raise _RuntimeManifestPublishError(
                "Runtime manifest was replaced but parent-directory durability is uncertain"
            ) from exc
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return {
        "ok": True,
        "path": str(path),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "directory_fsynced": directory_fsynced,
    }


def _hash_runtime_state_file(path: Path) -> str:
    """Hash one checkpoint catalog in bounded memory and enforce restore limits."""
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"HEL runtime checkpoint file is not a regular file: {path.name}")
    size = path.stat().st_size
    if size > _RUNTIME_STATE_MAX_FILE_BYTES:
        raise RuntimeError(
            f"HEL runtime checkpoint file exceeds 64 MiB: {path.name}"
        )
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(_RUNTIME_STATE_HASH_BLOCK_BYTES)
            if not block:
                break
            total += len(block)
            if total > _RUNTIME_STATE_MAX_FILE_BYTES:
                raise RuntimeError(
                    f"HEL runtime checkpoint file grew beyond 64 MiB: {path.name}"
                )
            digest.update(block)
    if total != size:
        raise RuntimeError(
            f"HEL runtime checkpoint file changed while hashing: {path.name}"
        )
    return digest.hexdigest()


def _resolve_runtime_manifest(
    state_dir: Path,
    manifest_name: str,
) -> tuple[Path, dict[str, Any]]:
    manifest_path = state_dir / manifest_name
    if manifest_path.is_symlink():
        raise RuntimeError(f"HEL runtime manifest must not be a symlink: {manifest_name}")
    if not manifest_path.is_file():
        raise RuntimeError(f"HEL runtime manifest is missing: {manifest_name}")
    try:
        manifest_path.resolve().relative_to(state_dir.resolve())
    except ValueError as exc:
        raise RuntimeError("HEL runtime manifest path escapes state_dir") from exc
    if manifest_path.stat().st_size > _RUNTIME_STATE_MAX_MANIFEST_BYTES:
        raise RuntimeError("HEL runtime state manifest exceeds 1 MiB")
    try:
        envelope = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("HEL runtime state manifest is not valid UTF-8 JSON") from exc
    if not isinstance(envelope, Mapping):
        raise RuntimeError("Invalid HEL runtime state manifest envelope")
    body = envelope.get("manifest")
    digest = envelope.get("sha256")
    if not isinstance(body, Mapping) or not isinstance(digest, str):
        raise RuntimeError("Invalid HEL runtime state manifest envelope")
    if hashlib.sha256(_canonical_runtime_json(dict(body))).hexdigest() != digest:
        raise RuntimeError("HEL runtime state manifest SHA-256 mismatch")
    schema_version = body.get("schema_version")
    if (
        body.get("format") != _RUNTIME_STATE_FORMAT
        or isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version not in {1, _RUNTIME_STATE_SCHEMA_VERSION}
    ):
        raise RuntimeError("Unsupported HEL runtime state manifest schema")

    checkpoint_id = body.get("checkpoint_id")
    if (
        not isinstance(checkpoint_id, str)
        or len(checkpoint_id) != 32
        or any(char not in "0123456789abcdef" for char in checkpoint_id)
    ):
        raise RuntimeError("Invalid HEL runtime checkpoint identity")
    expected_directory = f"checkpoints/checkpoint-{checkpoint_id}"
    if body.get("directory") != expected_directory:
        raise RuntimeError("HEL runtime checkpoint directory does not match its identity")
    checkpoints_candidate = state_dir / "checkpoints"
    if checkpoints_candidate.is_symlink():
        raise RuntimeError("HEL runtime checkpoints directory must not be a symlink")
    if not checkpoints_candidate.is_dir():
        raise RuntimeError("HEL runtime checkpoints directory is missing")
    checkpoints_root = checkpoints_candidate.resolve()
    try:
        checkpoints_root.relative_to(state_dir.resolve())
        source_candidate = checkpoints_root / f"checkpoint-{checkpoint_id}"
        if source_candidate.is_symlink():
            raise RuntimeError("HEL runtime checkpoint snapshot directory must not be a symlink")
        source = source_candidate.resolve(strict=True)
        source.relative_to(checkpoints_root)
    except ValueError as exc:
        raise RuntimeError("HEL runtime checkpoint path escapes the state directory") from exc
    created_at = body.get("created_at")
    if not isinstance(created_at, str):
        raise RuntimeError("HEL runtime checkpoint timestamp is missing")
    try:
        timestamp = datetime.fromisoformat(created_at)
        if timestamp.tzinfo is None:
            raise ValueError("naive timestamp")
    except ValueError as exc:
        raise RuntimeError("HEL runtime checkpoint timestamp is invalid") from exc

    raw_files = body.get("files")
    if not isinstance(raw_files, Mapping) or set(raw_files) != set(_RUNTIME_STATE_FILES):
        raise RuntimeError("HEL runtime checkpoint has an incomplete file manifest")
    for filename in _RUNTIME_STATE_FILES:
        expected_sha = raw_files.get(filename)
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha)
        ):
            raise RuntimeError(f"Invalid checkpoint SHA-256 for {filename}")
        target_candidate = source / filename
        if target_candidate.is_symlink():
            raise RuntimeError(f"HEL runtime checkpoint file must not be a symlink: {filename}")
        target = target_candidate.resolve(strict=True)
        try:
            target.relative_to(source)
        except ValueError as exc:
            raise RuntimeError(f"Checkpoint file escapes snapshot directory: {filename}") from exc
        if not target.is_file():
            raise RuntimeError(f"HEL runtime checkpoint is missing {filename}")
        if _hash_runtime_state_file(target) != expected_sha:
            raise RuntimeError(f"HEL runtime checkpoint file SHA-256 mismatch: {filename}")
    return source, dict(body)


def _resolve_runtime_state_source(state_dir: Path) -> tuple[Path, dict[str, Any] | None]:
    current_name = "runtime_state.json"
    previous_name = "runtime_state.previous.json"
    current_path = state_dir / current_name
    previous_path = state_dir / previous_name
    if current_path.is_symlink():
        raise RuntimeError("HEL runtime state manifest must not be a symlink")
    if previous_path.is_symlink():
        raise RuntimeError("HEL previous runtime manifest must not be a symlink")
    if current_path.exists() and not current_path.is_file():
        raise RuntimeError("HEL runtime state manifest path is not a regular file")
    if previous_path.exists() and not previous_path.is_file():
        raise RuntimeError("HEL previous runtime manifest path is not a regular file")

    if current_path.is_file():
        try:
            return _resolve_runtime_manifest(state_dir, current_name)
        except Exception as current_error:
            if previous_path.is_file():
                try:
                    return _resolve_runtime_manifest(state_dir, previous_name)
                except Exception as previous_error:
                    raise RuntimeError(
                        "Both current and previous HEL runtime checkpoints are invalid"
                    ) from current_error
            raise
    if previous_path.is_file():
        return _resolve_runtime_manifest(state_dir, previous_name)

    # Legacy flat catalogs predate checkpoint directories. Once checkpoint
    # storage exists, missing both manifests is ambiguous (for example, both
    # pointers may have been deleted); never reinterpret that as empty legacy
    # state and accidentally start with a partial runtime.
    checkpoints_path = state_dir / "checkpoints"
    if checkpoints_path.is_symlink():
        raise RuntimeError("HEL runtime checkpoints directory must not be a symlink")
    if checkpoints_path.exists():
        if not checkpoints_path.is_dir():
            raise RuntimeError("HEL runtime checkpoints path is not a directory")
        raise RuntimeError(
            "HEL runtime checkpoint manifests are missing; refusing legacy state fallback"
        )

    # One-time compatibility path for state directories created before
    # manifest-committed checkpoints were introduced.
    return state_dir, None


def _validated_current_manifest_bytes(
    path: Path,
    expected_manifest: Mapping[str, Any] | None,
) -> bytes | None:
    if not isinstance(expected_manifest, Mapping) or path.is_symlink() or not path.is_file():
        return None
    if path.stat().st_size > _RUNTIME_STATE_MAX_MANIFEST_BYTES:
        return None
    try:
        raw = path.read_bytes()
        envelope = json.loads(raw.decode("utf-8"))
        if not isinstance(envelope, Mapping):
            return None
        body = envelope.get("manifest")
        digest = envelope.get("sha256")
        if not isinstance(body, Mapping) or not isinstance(digest, str):
            return None
        if dict(body) != dict(expected_manifest):
            return None
        if hashlib.sha256(_canonical_runtime_json(dict(body))).hexdigest() != digest:
            return None
        return raw
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


class HELRuntime:
    """Owns the shared registries and runtime lifecycle for one HEL process.

    The caller supplies real model backends, trusted executors, trainer and
    evaluator callbacks. This class wires them to one AgentCatalog, one data
    provider registry, one memory catalog and one serving generation registry.
    """

    def __init__(
        self,
        *,
        archive_roots: Iterable[str | Path],
        graph_roots: Iterable[str | Path],
        state_dir: str | Path | None = None,
        blob_roots: Iterable[str | Path] | None = None,
        route_weights: RouteWeights | None = None,
        rfsrf_cache_bytes: int = 64 * 1024 * 1024,
        max_blob_bytes: int = 1024 * 1024 * 1024,
        max_controller_wall_time_ms: int = 60_000,
        max_controller_executor_calls: int = 256,
    ) -> None:
        self.archive_roots = tuple(Path(root).expanduser().resolve() for root in archive_roots)
        self.graph_roots = tuple(Path(root).expanduser().resolve() for root in graph_roots)
        if not self.archive_roots:
            raise ValueError("archive_roots must include at least one allowlisted directory")
        if not self.graph_roots:
            raise ValueError("graph_roots must include at least one allowlisted directory")

        self.state_dir = Path(state_dir).expanduser().resolve() if state_dir is not None else None
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        self._state_source_dir, self._loaded_checkpoint = (
            _resolve_runtime_state_source(self.state_dir)
            if self.state_dir is not None
            else (None, None)
        )
        if self._loaded_checkpoint is not None:
            raw_weights = self._loaded_checkpoint.get("route_weights")
            expected_weight_keys = {
                "capability", "quality", "latency", "memory", "cost", "reliability",
            }
            checkpoint_schema = self._loaded_checkpoint.get("schema_version")
            if raw_weights is None and checkpoint_schema == 1:
                # Schema-v1 checkpoints predate route-weight pinning. Keep the
                # caller's supplied configuration (or deterministic defaults);
                # retained serving generations still have to pass route-hash
                # integrity checks before the runtime can start.
                pass
            else:
                if not isinstance(raw_weights, Mapping) or set(raw_weights) != expected_weight_keys:
                    raise RuntimeError("HEL runtime checkpoint has invalid MoE route weights")
                try:
                    restored_weights = RouteWeights(**dict(raw_weights))
                    restored_normalized = restored_weights.normalized()
                except Exception as exc:
                    raise RuntimeError("HEL runtime checkpoint has invalid MoE route weights") from exc
                if route_weights is None:
                    route_weights = restored_weights
                elif any(
                    abs(route_weights.normalized()[key] - restored_normalized[key]) > 1e-12
                    for key in expected_weight_keys
                ):
                    raise RuntimeError(
                        "Configured MoE route weights differ from the committed HEL checkpoint"
                    )
        source_dir = self._state_source_dir
        agents_path = source_dir / "agents.json" if source_dir is not None else None
        memory_path = source_dir / "memory.json" if source_dir is not None else None
        context_path = source_dir / "context.json" if source_dir is not None else None
        improvement_path = source_dir / "improvement.json" if source_dir is not None else None
        family_graph_path = source_dir / "family_graphs.json" if source_dir is not None else None
        kv_cache_path = source_dir / "kv_cache.json" if source_dir is not None else None
        serving_path = source_dir / "serving_generations.json" if source_dir is not None else None

        self.family_graph_catalog = FamilyGraphCatalog(
            self.graph_roots,
            catalog_path=family_graph_path if family_graph_path is not None and family_graph_path.is_file() else None,
        )
        self.agent_catalog = (
            AgentCatalog.load(agents_path)
            if agents_path is not None and agents_path.is_file()
            else AgentCatalog()
        )
        self.memory = (
            HELMemoryCatalog.load(memory_path)
            if memory_path is not None and memory_path.is_file()
            else HELMemoryCatalog()
        )
        self.context_catalog = (
            ContextCatalog.load(context_path)
            if context_path is not None and context_path.is_file()
            else ContextCatalog()
        )
        self.improvement_planner = (
            ImprovementPlanner.load(improvement_path)
            if improvement_path is not None and improvement_path.is_file()
            else ImprovementPlanner()
        )
        self.kv_cache = KVCacheCatalog(
            catalog_path=kv_cache_path if kv_cache_path is not None and kv_cache_path.is_file() else None
        )
        self.serving_registry = HELServingRegistry(
            catalog_path=serving_path if serving_path is not None and serving_path.is_file() else None
        )

        # HELRuntime owns cross-catalog commits. Disable per-file persistence
        # after loading so a mutation cannot update only one active checkpoint.
        self.family_graph_catalog.catalog_path = None
        self.kv_cache.catalog_path = None
        self.serving_registry.catalog_path = None

        self.executors = ExecutorRegistry()
        self.data_providers = DataProviderRegistry()
        self.builtin_providers = BuiltInFamilyProviders(
            archive_roots=self.archive_roots,
            rfsrf_cache_bytes=rfsrf_cache_bytes,
            blob_roots=blob_roots,
            max_blob_bytes=max_blob_bytes,
        )
        self.builtin_providers.register(self.data_providers)

        self.router = MoERouter(weights=route_weights)
        self.compute_runtime = ComputeGraphRuntime(
            self.executors,
            self.data_providers,
            agent_catalog=self.agent_catalog,
            router=self.router,
        )

        self.tokenizers = TokenizerRegistry()
        self.modality_adapters = ModalityAdapterRegistry()
        register_text_utf8(self.modality_adapters)
        self.modality_pipeline = ModalityPipeline(self.modality_adapters)

        self.runtime_services = {
            "agent_catalog": self.agent_catalog,
            "family_graph_catalog": self.family_graph_catalog,
            "memory_catalog": self.memory,
            "context_catalog": self.context_catalog,
            "improvement_planner": self.improvement_planner,
            "kv_cache_catalog": self.kv_cache,
            "tokenizer_registry": self.tokenizers,
            "modality_adapters": self.modality_adapters,
            "data_providers": self.data_providers,
            "executor_registry": self.executors,
            "serving_registry": self.serving_registry,
        }
        self.controller = HELController(
            self.compute_runtime,
            self.agent_catalog,
            self.memory,
            context_catalog=self.context_catalog,
            improvement_planner=self.improvement_planner,
            runtime_services=self.runtime_services,
            modality_pipeline=self.modality_pipeline,
            request_services={
                "kv_cache_catalog": self.kv_cache,
                "tokenizer_registry": self.tokenizers,
                "modality_adapter_registry": self.modality_adapters,
                "serving_registry": self.serving_registry,
            },
            max_total_wall_time_ms=max_controller_wall_time_ms,
            max_total_executor_calls=max_controller_executor_calls,
        )
        self.learning = LearningPipeline(self.agent_catalog)
        self._managed_backends: dict[str, Any] = {}
        self.service = HELService(
            self.serving_registry,
            self.controller,
            self.agent_catalog,
            graph_roots=self.graph_roots,
            family_graph_catalog=self.family_graph_catalog,
        )
        self._condition = threading.Condition(threading.RLock())
        self._deployment_lock = threading.RLock()
        self._checkpoint_lock = threading.RLock()
        self._active_requests = 0
        self._checkpoint_in_progress = False
        self._closing = False
        self._closed = False
        self._persistence_error: Exception | None = None
        self._validate_restored_state_integrity()

    def _validate_restored_state_integrity(self) -> None:
        """Check catalog links and every retained/pinned graph before serving."""
        graph_cache: dict[tuple[str, str], FamilyGraph] = {}

        for record in self.family_graph_catalog.list_revisions():
            if record.status not in {"published", "deprecated"}:
                continue
            graph = self.family_graph_catalog.load_revision(
                record.family_id,
                record.revision,
            )
            self._validate_graph_agent_references(graph)
            # Python provider callbacks are application-owned and are
            # re-registered after HELRuntime construction. Provider availability
            # is enforced at activation and every dispatch, not at restore.
            graph_cache[(record.family_id, record.revision)] = graph

        runnable_generation_states = {
            "validated", "active", "draining", "retired",
        }
        for generation in self.serving_registry.list_generations():
            if generation.status not in runnable_generation_states:
                continue
            try:
                graph_record = self.family_graph_catalog.get(
                    generation.family_id,
                    generation.graph_revision,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Restored serving generation references a missing Family Graph revision: "
                    f"{generation.family_id}@{generation.graph_revision}"
                ) from exc
            if (
                graph_record.status not in {"published", "deprecated"}
                or graph_record.sha256 != generation.graph_sha256
                or graph_record.uri != generation.graph_uri
            ):
                raise RuntimeError(
                    f"Restored serving generation does not match its retained graph: {generation.generation_id}"
                )
            key = (generation.family_id, generation.graph_revision)
            graph = graph_cache.get(key)
            if graph is None:
                graph = self.family_graph_catalog.load_revision(*key)
                self._validate_graph_agent_references(graph)
                graph_cache[key] = graph

            try:
                self.service._validate_generation_graph_contract(graph, generation)
                reasoning_entry, critic_entry = self.service._entrypoints(generation)
                self.service._validate_entrypoints(graph, reasoning_entry, critic_entry)
                matching_routers = {
                    node.node_id for node in graph.nodes.values()
                    if node.node_type == "router"
                    and node.spec.get("policy_id") == generation.route_policy_id
                }
                self.service._validate_reasoning_route_reachability(
                    graph,
                    reasoning_entry,
                    matching_routers,
                    generation.agent_versions,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Restored serving generation contract is inconsistent: {generation.generation_id}"
                ) from exc

            for agent_id, version in generation.agent_versions.items():
                if not self.agent_catalog.is_runnable(agent_id, version, pinned=True):
                    raise RuntimeError(
                        f"Restored serving generation references a non-runnable agent: {agent_id}@{version}"
                    )

    def register_graph_revision(
        self,
        graph: FamilyGraph,
        uri: str,
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> FamilyGraphRevision:
        with self._deployment_lock:
            self._ensure_open()
            record = self.family_graph_catalog.register_revision(
                graph,
                uri,
                provenance=provenance,
            )
            self._commit_persistent_state()
            return record

    def _validate_graph_agent_references(self, graph: FamilyGraph) -> None:
        required_gates = (
            "provenance",
            "schema",
            "held_out_quality",
            "regression",
            "safety",
            "resource_budget",
        )
        for node in graph.nodes.values():
            if node.node_type not in {"agent", "expert"}:
                continue
            agent_id = str(node.spec.get("agent_id", ""))
            version = str(node.spec.get("agent_version", node.version))
            try:
                agent = self.agent_catalog.get(agent_id, version)
            except Exception as exc:
                raise RuntimeError(
                    f"Graph references an unknown agent version: {agent_id}@{version}"
                ) from exc
            if agent.status not in {"published", "deprecated"}:
                raise RuntimeError(
                    f"Graph references a candidate/rejected agent version: {agent_id}@{version}"
                )
            if node.spec.get("status") != "published":
                raise RuntimeError(
                    f"Graph agent node is not marked published: {agent_id}@{version}"
                )
            if agent.executor_id != node.spec.get("executor_id"):
                raise RuntimeError(
                    f"Graph agent executor_id differs from AgentCatalog: {agent_id}@{version}"
                )
            if tuple(node.spec.get("capabilities", [])) != tuple(sorted(agent.capabilities)):
                raise RuntimeError(
                    f"Graph agent capabilities differ from AgentCatalog: {agent_id}@{version}"
                )
            if float(node.spec.get("quality_score", -1.0)) != float(agent.quality_score):
                raise RuntimeError(
                    f"Graph agent quality_score differs from AgentCatalog: {agent_id}@{version}"
                )
            if dict(node.spec.get("resources", {})) != dict(agent.resources):
                raise RuntimeError(
                    f"Graph agent resource estimates differ from AgentCatalog: {agent_id}@{version}"
                )
            if node.spec.get("artifact_sha256") != agent.artifact_sha256:
                raise RuntimeError(
                    f"Graph agent artifact SHA-256 differs from AgentCatalog: {agent_id}@{version}"
                )
            if not isinstance(agent.validation_evidence, Mapping) or not all(
                agent.validation_evidence.get("gates", {}).get(gate) is True
                for gate in required_gates
            ):
                raise RuntimeError(
                    f"Graph references an agent version without passing validation gates: {agent_id}@{version}"
                )

    def _validate_graph_runtime_bindings(self, graph: FamilyGraph) -> None:
        for node in graph.nodes.values():
            if node.domain.value == "compute":
                if node.node_type in {"agent", "expert", "operation", "model_executor"}:
                    executor_id = str(node.spec.get("executor_id", ""))
                    if not self.executors.contains(executor_id):
                        raise RuntimeError(
                            f"Family Graph executor is not registered: {node.node_id} -> {executor_id}"
                        )
                if node.node_type == "model_executor":
                    config = dict(node.spec.get("config", {}))
                    tokenizer_id = config.get("tokenizer_id")
                    tokenizer_version = config.get("tokenizer_version")
                    if (
                        not isinstance(tokenizer_id, str)
                        or not isinstance(tokenizer_version, str)
                        or not self.tokenizers.contains(tokenizer_id, tokenizer_version)
                    ):
                        raise RuntimeError(
                            f"Model tokenizer is not registered for graph node {node.node_id}: "
                            f"{tokenizer_id}@{tokenizer_version}"
                        )
                    tokenizer_descriptor = self.tokenizers.get(
                        tokenizer_id,
                        tokenizer_version,
                    )
                    expected_tokenizer_sha = config.get("tokenizer_artifact_sha256")
                    expected_vocab_size = config.get("tokenizer_vocab_size")
                    if (
                        not isinstance(expected_tokenizer_sha, str)
                        or tokenizer_descriptor.artifact_sha256 != expected_tokenizer_sha.lower()
                        or isinstance(expected_vocab_size, bool)
                        or not isinstance(expected_vocab_size, int)
                        or tokenizer_descriptor.vocab_size != expected_vocab_size
                    ):
                        raise RuntimeError(
                            f"Registered tokenizer artifacts differ from immutable graph contract: "
                            f"{tokenizer_id}@{tokenizer_version}"
                        )
                    missing_inputs = [
                        modality for modality in config.get("input_modalities", [])
                        if not self.modality_adapters.has_input(modality)
                    ]
                    missing_outputs = [
                        modality for modality in config.get("output_modalities", [])
                        if not self.modality_adapters.has_output(modality)
                    ]
                    if missing_inputs or missing_outputs:
                        raise RuntimeError(
                            f"Model modality adapters are missing for {node.node_id}: "
                            f"inputs={missing_inputs}, outputs={missing_outputs}"
                        )
                if node.node_type == "router":
                    aggregation_id = node.spec.get("aggregation_executor_id")
                    if aggregation_id and not self.executors.contains(str(aggregation_id)):
                        raise RuntimeError(
                            f"Router aggregation executor is not registered: {node.node_id} -> {aggregation_id}"
                        )

        self._validate_graph_data_provider_bindings(graph)

    def _validate_graph_data_provider_bindings(self, graph: FamilyGraph) -> None:
        for edge in graph.edges:
            if edge.edge_type not in {"READS", "WRITES", "PRODUCES"}:
                continue
            data_node = graph.nodes[edge.target]
            provider_id = str(data_node.spec.get("provider", ""))
            if not self.data_providers.contains(provider_id):
                raise RuntimeError(
                    f"Family Graph data provider is not registered: {data_node.node_id} -> {provider_id}"
                )
            if edge.edge_type in {"WRITES", "PRODUCES"} and not self.data_providers.can_write(provider_id):
                raise RuntimeError(
                    f"Family Graph data provider has no writer: {data_node.node_id} -> {provider_id}"
                )

    def validate_graph_revision(
        self,
        family_id: str,
        revision: str,
        *,
        evidence_id: str,
        evaluator: str,
        gates: Mapping[str, bool],
        metrics: Mapping[str, Any] | None = None,
        notes: str = "",
    ) -> FamilyGraphRevision:
        with self._deployment_lock:
            self._ensure_open()
            graph = self.family_graph_catalog.load_revision(family_id, revision)
            self._validate_graph_agent_references(graph)
            self._validate_graph_runtime_bindings(graph)
            record = self.family_graph_catalog.record_validation(
                family_id,
                revision,
                evidence_id=evidence_id,
                evaluator=evaluator,
                gates=gates,
                metrics=metrics,
                notes=notes,
            )
            self._commit_persistent_state()
            return record

    def publish_graph_revision(
        self,
        family_id: str,
        revision: str,
    ) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            graph = self.family_graph_catalog.load_revision(family_id, revision)
            self._validate_graph_agent_references(graph)
            self._validate_graph_runtime_bindings(graph)
            result = self.family_graph_catalog.publish(family_id, revision)
            self._commit_persistent_state()
            return result

    def rollback_graph_revision(
        self,
        family_id: str,
        revision: str,
    ) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            graph = self.family_graph_catalog.load_revision(family_id, revision)
            self._validate_graph_agent_references(graph)
            self._validate_graph_runtime_bindings(graph)
            result = self.family_graph_catalog.rollback(family_id, revision)
            self._commit_persistent_state()
            return result

    def load_graph_revision(self, family_id: str, revision: str) -> FamilyGraph:
        self._ensure_open()
        return self.family_graph_catalog.load_revision(family_id, revision)

    def extend_graph_with_published_agent(
        self,
        graph: FamilyGraph,
        agent_id: str,
        version: str,
        *,
        new_revision: str,
        node_id: str,
        router_node_ids: Iterable[str],
        provenance: Mapping[str, Any] | None = None,
    ) -> FamilyGraph:
        with self._deployment_lock:
            self._ensure_open()
            return add_published_agent_to_graph(
                graph,
                self.agent_catalog,
                agent_id,
                version,
                new_revision=new_revision,
                node_id=node_id,
                router_node_ids=router_node_ids,
                provenance=provenance,
            )

    def _save_persistent_state(self, *, include_working_memory: bool = False) -> dict[str, Any]:
        if self.state_dir is None:
            return {"persisted": False, "reason": "state_dir_not_configured"}

        primary_manifest_path = self.state_dir / "runtime_state.json"
        previous_manifest_path = self.state_dir / "runtime_state.previous.json"
        if primary_manifest_path.is_symlink():
            raise RuntimeError("HEL runtime state manifest must not be a symlink")
        if previous_manifest_path.is_symlink():
            raise RuntimeError("HEL previous runtime manifest must not be a symlink")
        checkpoints_dir = self.state_dir / "checkpoints"
        if checkpoints_dir.is_symlink():
            raise RuntimeError("HEL runtime checkpoints directory must not be a symlink")
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        try:
            checkpoints_dir.resolve().relative_to(self.state_dir.resolve())
        except ValueError as exc:
            raise RuntimeError("HEL runtime checkpoints directory escapes state_dir") from exc
        previous_checkpoint_id = (
            self._loaded_checkpoint.get("checkpoint_id")
            if isinstance(self._loaded_checkpoint, Mapping)
            else None
        )
        checkpoint_id = uuid.uuid4().hex
        staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=str(checkpoints_dir)))
        final_dir = checkpoints_dir / f"checkpoint-{checkpoint_id}"
        if final_dir.exists() or final_dir.is_symlink():
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise RuntimeError("New HEL runtime checkpoint directory unexpectedly already exists")
        committed = False
        try:
            save_results = {
                "agents": self.agent_catalog.save(staging_dir / "agents.json"),
                "family_graphs": self.family_graph_catalog.save(staging_dir / "family_graphs.json"),
                "memory": self.memory.save(
                    staging_dir / "memory.json",
                    include_working=include_working_memory,
                ),
                "context": self.context_catalog.save(staging_dir / "context.json"),
                "improvement": self.improvement_planner.save(staging_dir / "improvement.json"),
                "serving_generations": self.serving_registry.save(
                    staging_dir / "serving_generations.json"
                ),
                "kv_cache": self.kv_cache.save(staging_dir / "kv_cache.json"),
            }
            # Hash in bounded blocks and reject anything restore would refuse.
            # Do this before moving the snapshot or publishing either manifest.
            file_hashes = {
                filename: _hash_runtime_state_file(staging_dir / filename)
                for filename in _RUNTIME_STATE_FILES
            }
            staging_directory_fsynced = _fsync_runtime_directory(staging_dir)
            snapshot_write_through = _replace_runtime_path(staging_dir, final_dir)
            staging_directory_durable = staging_directory_fsynced or snapshot_write_through
            checkpoints_directory_fsynced = (
                _fsync_runtime_directory(checkpoints_dir) or snapshot_write_through
            )

            manifest_body = {
                "format": _RUNTIME_STATE_FORMAT,
                "schema_version": _RUNTIME_STATE_SCHEMA_VERSION,
                "checkpoint_id": checkpoint_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "directory": f"checkpoints/checkpoint-{checkpoint_id}",
                "route_weights": self.router.weights.normalized(),
                "files": file_hashes,
            }
            manifest_payload = {
                "manifest": manifest_body,
                "sha256": hashlib.sha256(
                    _canonical_runtime_json(manifest_body)
                ).hexdigest(),
            }
            previous_manifest_result = None
            trusted_previous_manifest = (
                self._loaded_checkpoint
                if isinstance(self._loaded_checkpoint, Mapping)
                else None
            )
            previous_manifest_bytes = _validated_current_manifest_bytes(
                primary_manifest_path,
                trusted_previous_manifest,
            )
            previous_manifest_durable = (
                previous_checkpoint_id is None
                and not primary_manifest_path.exists()
            )
            if previous_manifest_bytes is not None:
                previous_manifest_result = _atomic_runtime_write(
                    previous_manifest_path,
                    previous_manifest_bytes,
                )
                previous_manifest_durable = bool(
                    previous_manifest_result.get("directory_fsynced")
                )
            elif previous_checkpoint_id is not None:
                # The process may have started from the backup because the
                # primary manifest was corrupt. Preserve that already-verified
                # backup rather than copying the corrupt primary over it.
                existing_backup = _validated_current_manifest_bytes(
                    previous_manifest_path,
                    trusted_previous_manifest,
                )
                if existing_backup is not None:
                    previous_manifest_result = {
                        "ok": True,
                        "path": str(previous_manifest_path),
                        "bytes": len(existing_backup),
                        "sha256": hashlib.sha256(existing_backup).hexdigest(),
                        "reused_verified_backup": True,
                        "directory_fsynced": True,
                    }
                    previous_manifest_durable = True
            try:
                manifest_result = _atomic_runtime_write(
                    primary_manifest_path,
                    _canonical_runtime_json(manifest_payload),
                )
            except _RuntimeManifestPublishError:
                # The atomic rename already occurred. Preserve the referenced
                # checkpoint; fail closed because crash durability is uncertain.
                committed = True
                self._state_source_dir = final_dir
                self._loaded_checkpoint = manifest_body
                raise
            committed = True
            self._state_source_dir = final_dir
            self._loaded_checkpoint = manifest_body

            # Only garbage-collect old snapshots when both the new snapshot
            # directory and the manifest directory entry have confirmed fsync.
            # On Windows or filesystems without directory fsync, retaining old
            # checkpoints is safer than risking a dangling last-good manifest.
            garbage_collection_checks = {
                "snapshot_directory_durable": staging_directory_durable,
                "checkpoint_parent_durable": checkpoints_directory_fsynced,
                "current_manifest_parent_durable": bool(manifest_result.get("directory_fsynced")),
                "previous_manifest_durable": previous_manifest_durable,
            }
            garbage_collection_blockers = sorted(
                name for name, confirmed in garbage_collection_checks.items()
                if not confirmed
            )
            garbage_collection_safe = not garbage_collection_blockers
            retained = {f"checkpoint-{checkpoint_id}"}
            if (
                isinstance(previous_checkpoint_id, str)
                and len(previous_checkpoint_id) == 32
                and all(char in "0123456789abcdef" for char in previous_checkpoint_id)
            ):
                retained.add(f"checkpoint-{previous_checkpoint_id}")
            try:
                if garbage_collection_safe:
                    for child in checkpoints_dir.iterdir():
                        if child.name.startswith(".staging-"):
                            shutil.rmtree(child, ignore_errors=True)
                        elif child.name.startswith("checkpoint-") and child.name not in retained:
                            shutil.rmtree(child, ignore_errors=True)
            except OSError:
                # Checkpoint GC is best effort. It must not invalidate a commit
                # whose manifest has already been atomically published.
                pass

            for filename, result in save_results.items():
                target_name = {
                    "agents": "agents.json",
                    "family_graphs": "family_graphs.json",
                    "memory": "memory.json",
                    "context": "context.json",
                    "improvement": "improvement.json",
                    "serving_generations": "serving_generations.json",
                    "kv_cache": "kv_cache.json",
                }[filename]
                result["path"] = str(final_dir / target_name)
            return {
                "persisted": True,
                "checkpoint_id": checkpoint_id,
                "directory": manifest_body["directory"],
                "manifest": manifest_result,
                "previous_manifest": previous_manifest_result,
                "files": save_results,
                "file_sha256": file_hashes,
                "garbage_collection": (
                    "completed" if garbage_collection_safe else "deferred"
                ),
                "garbage_collection_checks": garbage_collection_checks,
                "garbage_collection_blockers": garbage_collection_blockers,
            }
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if not committed and final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            raise

    def _commit_persistent_state(
        self,
        *,
        include_working_memory: bool = False,
    ) -> dict[str, Any]:
        if self.state_dir is None:
            return {"persisted": False, "reason": "state_dir_not_configured"}

        # Lock order is deployment -> checkpoint -> condition. Request
        # completion decrements its active count before asking for a checkpoint,
        # so a deployment checkpoint can safely wait for in-flight requests.
        with self._deployment_lock:
            with self._checkpoint_lock:
                with self._condition:
                    if self._persistence_error is not None:
                        raise RuntimeError(
                            "HELRuntime is fail-closed after a persistence error"
                        ) from self._persistence_error
                    if self._closing or self._closed:
                        return {
                            "persisted": False,
                            "skipped": "runtime_closing",
                        }
                    self._checkpoint_in_progress = True
                    self._condition.notify_all()
                    while self._active_requests:
                        self._condition.wait()
                try:
                    return self._save_persistent_state(
                        include_working_memory=include_working_memory
                    )
                except Exception as exc:
                    self._persistence_error = exc
                    raise RuntimeError(
                        "HEL runtime mutation was applied in memory but its atomic checkpoint failed; "
                        "the runtime is now fail-closed and must be restarted from the last committed checkpoint"
                    ) from exc
                finally:
                    with self._condition:
                        self._checkpoint_in_progress = False
                        self._condition.notify_all()

    def save_persistent_state(
        self,
        *,
        include_working_memory: bool = False,
    ) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            if self.state_dir is None:
                raise RuntimeError("HELRuntime was created without state_dir")
            return self._commit_persistent_state(
                include_working_memory=include_working_memory
            )

    def _validate_serving_generation_inputs(self, generation: Any) -> None:
        active_graph = self.family_graph_catalog.active_revision(generation.family_id)
        if (
            active_graph is None
            or active_graph.revision != generation.graph_revision
            or active_graph.sha256 != generation.graph_sha256
            or active_graph.uri != generation.graph_uri
        ):
            raise RuntimeError(
                "A new serving generation must pin the currently published Family Graph revision"
            )
        for agent_id, version in generation.agent_versions.items():
            if not self.agent_catalog.is_published(agent_id, version):
                raise RuntimeError(
                    f"A new serving generation must pin active published agents: {agent_id}@{version}"
                )
        graph = self.family_graph_catalog.load_revision(
            generation.family_id,
            generation.graph_revision,
        )
        self._validate_graph_runtime_bindings(graph)
        self.service._validate_generation_graph_contract(graph, generation)
        reasoning_entry, critic_entry = self.service._entrypoints(generation)
        self.service._validate_entrypoints(graph, reasoning_entry, critic_entry)
        matching_routers = {
            node.node_id for node in graph.nodes.values()
            if node.node_type == "router"
            and node.spec.get("policy_id") == generation.route_policy_id
        }
        self.service._validate_reasoning_route_reachability(
            graph,
            reasoning_entry,
            matching_routers,
            generation.agent_versions,
        )

    def create_agent_candidate(
        self,
        spec: SkillTrainingSpec,
        training_sources: Iterable[TrainingSource],
        *,
        evaluation_sources: Iterable[EvaluationSource],
        quality_score_hint: float = 0.0,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            candidate = self.learning.create_candidate(
                spec,
                training_sources,
                evaluation_sources=evaluation_sources,
                quality_score_hint=quality_score_hint,
            )
            self._commit_persistent_state()
            return candidate

    def create_agent_candidate_from_proposal(
        self,
        proposal: SkillProposal,
        *,
        version: str,
        trainer_id: str,
        evaluator_id: str,
        executor_id: str,
        training_sources: Iterable[TrainingSource],
        evaluation_sources: Iterable[EvaluationSource],
        min_quality_score: float = 0.0,
        training_config: Mapping[str, Any] | None = None,
        resource_estimates: Mapping[str, Any] | None = None,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            candidate = self.improvement_planner.create_candidate(
                self.learning,
                proposal,
                version=version,
                trainer_id=trainer_id,
                evaluator_id=evaluator_id,
                executor_id=executor_id,
                training_sources=training_sources,
                evaluation_sources=evaluation_sources,
                min_quality_score=min_quality_score,
                training_config=training_config,
                resource_estimates=resource_estimates,
            )
            self._commit_persistent_state()
            return candidate

    def publish_agent_candidate(self, agent_id: str, version: str) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            candidate = self.agent_catalog.get(agent_id, version)
            if not self.executors.contains(candidate.executor_id):
                raise RuntimeError(
                    f"Agent executor must be registered before publication: {candidate.executor_id}"
                )
            result = self.learning.publish_candidate(agent_id, version)
            self._commit_persistent_state()
            return result

    def reject_agent_candidate(
        self,
        agent_id: str,
        version: str,
        reason: str,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            rejected = self.agent_catalog.reject(agent_id, version, reason)
            self._commit_persistent_state()
            return rejected

    def deprecate_agent_version(self, agent_id: str, version: str) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            active_generation = self.serving_registry.active_generation()
            if (
                active_generation is not None
                and active_generation.agent_versions.get(agent_id) == version
            ):
                # A pinned active generation can continue to serve its retained
                # specialist, but deprecation is an operational state change;
                # deployment should use a new generation to stop new requests.
                raise RuntimeError(
                    f"{agent_id}@{version} is pinned by active serving generation "
                    f"{active_generation.generation_id}; deploy a replacement generation first"
                )
            deprecated = self.agent_catalog.deprecate(agent_id, version)
            self._commit_persistent_state()
            return deprecated

    def rollback_agent_version(self, agent_id: str, version: str) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            active_generation = self.serving_registry.active_generation()
            if active_generation is not None:
                pinned = active_generation.agent_versions.get(agent_id)
                if pinned is not None and pinned != version:
                    raise RuntimeError(
                        f"Active serving generation {active_generation.generation_id} pins "
                        f"{agent_id}@{pinned}; use a coordinated serving-generation rollback"
                    )
            target = self.agent_catalog.get(agent_id, version)
            if not self.executors.contains(target.executor_id):
                raise RuntimeError(
                    f"Rollback agent executor must be registered: {target.executor_id}"
                )
            result = self.agent_catalog.rollback(agent_id, version)
            self._commit_persistent_state()
            return result

    def route_policy_sha256(self, graph: FamilyGraph, route_policy_id: str) -> str:
        self._ensure_open()
        graph.validate()
        return self.service.route_policy_sha256(graph, route_policy_id)

    def register_serving_candidate(self, **generation_fields: Any) -> Any:
        """Register a generation through the runtime's atomic checkpoint boundary."""
        with self._deployment_lock:
            self._ensure_open()
            candidate = self.serving_registry.register_candidate(**generation_fields)
            self._commit_persistent_state()
            return candidate

    def validate_serving_generation(
        self,
        generation_id: str,
        *,
        evidence_id: str,
        evaluator: str,
        gates: Mapping[str, bool],
        metrics: Mapping[str, Any] | None = None,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            generation = self.serving_registry.get_generation(generation_id)
            self._validate_serving_generation_inputs(generation)
            validated = self.serving_registry.record_validation(
                generation_id,
                evidence_id=evidence_id,
                evaluator=evaluator,
                gates=gates,
                metrics=metrics,
            )
            self._commit_persistent_state()
            return validated

    def activate_serving_generation(self, generation_id: str) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            generation = self.serving_registry.get_generation(generation_id)
            self._validate_serving_generation_inputs(generation)
            result = self.serving_registry.activate(generation_id)
            self._commit_persistent_state()
            return result

    def rollback_serving_generation(self, generation_id: str) -> dict[str, Any]:
        with self._deployment_lock:
            self._ensure_open()
            generation = self.serving_registry.get_generation(generation_id)
            if generation.status not in {"draining", "retired"}:
                raise RuntimeError(
                    "Serving rollback target must be a previously active draining/retired generation"
                )

            graph_record = self.family_graph_catalog.get(
                generation.family_id,
                generation.graph_revision,
            )
            if graph_record.status not in {"published", "deprecated"}:
                raise RuntimeError(
                    f"Family Graph revision is not rollback-eligible: {generation.family_id}@{generation.graph_revision}"
                )
            if not all(graph_record.gates.get(gate) is True for gate in (
                "graph_schema", "data_refs", "compute_dag",
                "agent_versions", "resource_budget", "security",
            )):
                raise RuntimeError("Family Graph rollback target has failing validation gates")

            for agent_id, version in generation.agent_versions.items():
                agent = self.agent_catalog.get(agent_id, version)
                if agent.status not in {"published", "deprecated"} or not agent.validation_evidence:
                    raise RuntimeError(
                        f"Agent rollback target is not previously validated: {agent_id}@{version}"
                    )
                if not all(agent.validation_evidence.get("gates", {}).get(gate) is True for gate in (
                    "provenance", "schema", "held_out_quality",
                    "regression", "safety", "resource_budget",
                )):
                    raise RuntimeError(f"Agent rollback target has failing gates: {agent_id}@{version}")
                if not self.agent_catalog.is_runnable(agent_id, version, pinned=True):
                    raise RuntimeError(f"Agent rollback target is not runnable: {agent_id}@{version}")

            # Preflight the exact old generation's graph, route contract and
            # pinned experts before any catalog is mutated.
            if (
                graph_record.sha256 != generation.graph_sha256
                or graph_record.uri != generation.graph_uri
            ):
                raise RuntimeError("Serving rollback target graph URI/hash differs from FamilyGraphCatalog")
            rollback_graph = self.family_graph_catalog.load_revision(
                generation.family_id,
                generation.graph_revision,
            )
            self._validate_graph_agent_references(rollback_graph)
            self._validate_graph_runtime_bindings(rollback_graph)
            self.service._validate_generation_graph_contract(rollback_graph, generation)
            reasoning_entry, critic_entry = self.service._entrypoints(generation)
            self.service._validate_entrypoints(rollback_graph, reasoning_entry, critic_entry)
            matching_routers = {
                node.node_id for node in rollback_graph.nodes.values()
                if node.node_type == "router"
                and node.spec.get("policy_id") == generation.route_policy_id
            }
            self.service._validate_reasoning_route_reachability(
                rollback_graph,
                reasoning_entry,
                matching_routers,
                generation.agent_versions,
            )

            # Preflight is complete. Any unexpected failure after the serving
            # pointer changes is fail-closed: do not continue serving from a
            # partially rolled-back set of catalogs.
            result = self.serving_registry.rollback(generation_id)
            try:
                graph_result = self.family_graph_catalog.rollback(
                    generation.family_id,
                    generation.graph_revision,
                )
                agent_rollback_results = {}
                for agent_id, version in generation.agent_versions.items():
                    active = self.agent_catalog.active_version(agent_id)
                    if active is None or active.version != version:
                        agent_rollback_results[agent_id] = self.agent_catalog.rollback(agent_id, version)

                active_graph = self.family_graph_catalog.active_revision(generation.family_id)
                if (
                    active_graph is None
                    or active_graph.revision != generation.graph_revision
                    or active_graph.sha256 != generation.graph_sha256
                ):
                    raise RuntimeError("FamilyGraph rollback did not restore the serving generation's graph")
                self._validate_serving_generation_inputs(generation)
                persisted = self._commit_persistent_state()
            except Exception as exc:
                self._persistence_error = exc
                raise RuntimeError(
                    "Serving rollback changed one or more catalogs but did not complete; "
                    "HELRuntime is fail-closed and must be restarted from the last committed checkpoint"
                ) from exc
            return {
                **result,
                "family_graph_rollback": graph_result,
                "agent_rollbacks": agent_rollback_results,
                "persisted_state": persisted,
            }

    def add_context_segment(self, segment_id: str, **segment_fields: Any) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            segment = self.context_catalog.add(segment_id, **segment_fields)
            self._commit_persistent_state()
            return segment

    def add_memory_record(self, record_id: str, **record_fields: Any) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            record = self.memory.add(record_id, **record_fields)
            self._commit_persistent_state()
            return record

    def delete_memory_record(
        self,
        record_id: str,
        *,
        owner_scope: str | None = None,
    ) -> bool:
        with self._deployment_lock:
            self._ensure_open()
            removed = self.memory.delete(record_id, owner_scope=owner_scope)
            if removed:
                self._commit_persistent_state()
            return removed

    def purge_expired_working_memory(self) -> int:
        with self._deployment_lock:
            self._ensure_open()
            removed = self.memory.purge_expired_working()
            if removed:
                self._commit_persistent_state()
            return removed

    def compact_context(
        self,
        source_segment_ids: Iterable[str],
        **segment_fields: Any,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            segment = self.context_catalog.compact(
                source_segment_ids,
                **segment_fields,
            )
            self._commit_persistent_state()
            return segment

    def pack_context(self, **pack_fields: Any) -> Any:
        self._ensure_open()
        return self.context_catalog.pack(**pack_fields)

    def search_memory(self, **search_fields: Any) -> Any:
        self._ensure_open()
        return self.memory.search(**search_fields)

    def create_kv_cache_snapshot(self, **snapshot_fields: Any) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            snapshot = self.kv_cache.create_snapshot(**snapshot_fields)
            self._commit_persistent_state()
            return snapshot

    def get_kv_cache_snapshot(self, cache_id: str, *, owner_scope: str) -> Any:
        self._ensure_open()
        return self.kv_cache.get(cache_id, owner_scope=owner_scope)

    def acquire_kv_cache_lease(self, cache_id: str, **lease_fields: Any) -> Any:
        # Live leases are process-local and deliberately excluded from checkpoints.
        self._ensure_open()
        return self.kv_cache.acquire(cache_id, **lease_fields)

    def renew_kv_cache_lease(
        self,
        cache_id: str,
        lease_token: str,
        *,
        lease_seconds: int = 60,
    ) -> Any:
        self._ensure_open()
        return self.kv_cache.renew(
            cache_id,
            lease_token,
            lease_seconds=lease_seconds,
        )

    def release_kv_cache_lease(self, cache_id: str, lease_token: str) -> bool:
        self._ensure_open()
        return self.kv_cache.release(cache_id, lease_token)

    def advance_kv_cache_snapshot(
        self,
        cache_id: str,
        lease_token: str,
        **snapshot_fields: Any,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            snapshot = self.kv_cache.advance_snapshot(
                cache_id,
                lease_token,
                **snapshot_fields,
            )
            self._commit_persistent_state()
            return snapshot

    def purge_expired_kv_cache(self) -> dict[str, int]:
        with self._deployment_lock:
            self._ensure_open()
            result = self.kv_cache.purge_expired()
            if result["snapshots_removed"]:
                self._commit_persistent_state()
            return result

    def promote_memory_record(
        self,
        source_record_id: str,
        target_record_id: str,
        *,
        target_kind: str,
        summary: str | None = None,
        additional_provenance: Mapping[str, Any] | None = None,
    ) -> Any:
        with self._deployment_lock:
            self._ensure_open()
            record = self.memory.promote(
                source_record_id,
                target_record_id,
                target_kind=target_kind,
                summary=summary,
                additional_provenance=additional_provenance,
            )
            self._commit_persistent_state()
            return record

    def propose_skill_gap(
        self,
        capability: str,
        *,
        owner_scope: str,
        min_support: int = 3,
        max_signals: int = 100,
    ) -> SkillProposal | None:
        self._ensure_open()
        return self.improvement_planner.propose_skill(
            capability,
            owner_scope=owner_scope,
            min_support=min_support,
            max_signals=max_signals,
        )

    def register_executor(
        self,
        executor_id: str,
        handler: Callable[..., Any],
        *,
        max_concurrency: int = 1,
    ) -> None:
        """Register a trusted executor; concurrent calls are opt-in."""
        with self._deployment_lock:
            self._ensure_open()
            self.executors.register(
                executor_id,
                handler,
                max_concurrency=max_concurrency,
            )
            if callable(getattr(handler, "close", None)):
                self._managed_backends[executor_id] = handler

    def register_streaming_linear_executor(
        self,
        executor_id: str,
        *,
        accelerator: Callable[..., Any] | None = None,
        max_block_bytes: int = 4 * 1024 * 1024,
        max_output_bytes: int = 256 * 1024 * 1024,
        max_concurrency: int = 1,
    ) -> None:
        """Register a bounded W @ x executor backed by lazy RFS2 tensor views."""
        with self._deployment_lock:
            self._ensure_open()
            from rfs2.streaming_ops import make_streaming_linear_executor
            handler = make_streaming_linear_executor(
                accelerator=accelerator,
                max_block_bytes=max_block_bytes,
                max_output_bytes=max_output_bytes,
            )
            self.executors.register(
                executor_id,
                handler,
                max_concurrency=max_concurrency,
            )

    def register_data_provider(
        self,
        provider_id: str,
        reader: Callable[..., Any],
        writer: Callable[..., Any] | None = None,
        *,
        replace: bool = False,
        max_concurrency: int = 1,
    ) -> None:
        """Register a provider; concurrent callback calls are opt-in."""
        with self._deployment_lock:
            self._ensure_open()
            if replace:
                raise RuntimeError(
                    "HELRuntime provider identities are immutable; register a new versioned provider_id instead"
                )
            self.data_providers.register(
                provider_id,
                reader,
                writer,
                replace=False,
                max_concurrency=max_concurrency,
            )

    def runtime_status(self) -> dict[str, Any]:
        """Return a metadata-only inventory of runtime lifecycle and registrations."""
        with self._deployment_lock:
            self._ensure_open()
            active_graphs = {}
            for record in self.family_graph_catalog.list_revisions(status="published"):
                active_graphs[record.family_id] = {
                    "revision": record.revision,
                    "sha256": record.sha256,
                    "uri": record.uri,
                }
            active_generation = self.serving_registry.active_generation()
            required_providers: set[str] = set()
            required_executors: set[str] = set()
            required_input_modalities: set[str] = set()
            required_output_modalities: set[str] = set()
            required_tokenizers: set[tuple[str, str]] = set()
            for record in self.family_graph_catalog.list_revisions():
                if record.status not in {"published", "deprecated"}:
                    continue
                graph = self.family_graph_catalog.load_revision(
                    record.family_id,
                    record.revision,
                )
                for node in graph.nodes.values():
                    if node.node_type in {"agent", "expert", "operation", "model_executor"}:
                        executor_id = str(node.spec.get("executor_id", ""))
                        if executor_id:
                            required_executors.add(executor_id)
                    elif node.node_type == "router":
                        aggregation_id = node.spec.get("aggregation_executor_id")
                        if isinstance(aggregation_id, str) and aggregation_id:
                            required_executors.add(aggregation_id)
                    if node.node_type == "model_executor":
                        config = dict(node.spec.get("config", {}))
                        required_input_modalities.update(config.get("input_modalities", []))
                        required_output_modalities.update(config.get("output_modalities", []))
                        tokenizer_id = config.get("tokenizer_id")
                        tokenizer_version = config.get("tokenizer_version")
                        if isinstance(tokenizer_id, str) and isinstance(tokenizer_version, str):
                            required_tokenizers.add((tokenizer_id, tokenizer_version))
                for edge in graph.edges:
                    if edge.edge_type in {"READS", "WRITES", "PRODUCES"}:
                        provider_id = str(graph.nodes[edge.target].spec.get("provider", ""))
                        if provider_id:
                            required_providers.add(provider_id)
            missing_providers = sorted(
                provider_id for provider_id in required_providers
                if not self.data_providers.contains(provider_id)
            )
            registered_executors = set(self.executors.executor_ids())
            missing_executors = sorted(required_executors - registered_executors)
            adapter_inventory = self.modality_adapters.describe()
            missing_input_modalities = sorted(
                required_input_modalities - set(adapter_inventory["input_adapters"])
            )
            missing_output_modalities = sorted(
                required_output_modalities - set(adapter_inventory["output_adapters"])
            )
            registered_tokenizers = set(self.tokenizers.list_tokenizers())
            missing_tokenizers = sorted(
                f"{tokenizer_id}@{version}"
                for tokenizer_id, version in required_tokenizers
                if (tokenizer_id, version) not in registered_tokenizers
            )
            invalid_tokenizers: list[str] = []
            for tokenizer_id, version in sorted(required_tokenizers & registered_tokenizers):
                descriptor = self.tokenizers.get(tokenizer_id, version)
                matching_contracts = []
                for record in self.family_graph_catalog.list_revisions():
                    if record.status not in {"published", "deprecated"}:
                        continue
                    graph = self.family_graph_catalog.load_revision(record.family_id, record.revision)
                    for node in graph.nodes.values():
                        if node.node_type != "model_executor":
                            continue
                        config = dict(node.spec.get("config", {}))
                        if (
                            config.get("tokenizer_id") == tokenizer_id
                            and config.get("tokenizer_version") == version
                        ):
                            matching_contracts.append(config)
                if any(
                    not isinstance(config.get("tokenizer_artifact_sha256"), str)
                    or config.get("tokenizer_artifact_sha256", "").lower() != descriptor.artifact_sha256
                    or isinstance(config.get("tokenizer_vocab_size"), bool)
                    or not isinstance(config.get("tokenizer_vocab_size"), int)
                    or config.get("tokenizer_vocab_size") != descriptor.vocab_size
                    for config in matching_contracts
                ):
                    invalid_tokenizers.append(f"{tokenizer_id}@{version}")

            active_dependencies = {
                "ready": False,
                "missing_executors": [],
                "missing_data_providers": [],
                "missing_data_provider_writers": [],
                "missing_tokenizers": [],
                "invalid_tokenizers": [],
                "missing_input_modalities": [],
                "missing_output_modalities": [],
                "missing_agents": [],
            }
            if active_generation is None:
                active_dependencies["reason"] = "no_active_serving_generation"
            else:
                try:
                    active_graph = self.family_graph_catalog.load_revision(
                        active_generation.family_id,
                        active_generation.graph_revision,
                    )
                    active_record = self.family_graph_catalog.get(
                        active_generation.family_id,
                        active_generation.graph_revision,
                    )
                    if (
                        active_record.sha256 != active_generation.graph_sha256
                        or active_record.uri != active_generation.graph_uri
                    ):
                        raise RuntimeError("active_graph_catalog_pin_mismatch")
                    active_executor_ids: set[str] = set()
                    active_provider_ids: set[str] = set()
                    active_writer_ids: set[str] = set()
                    active_tokenizers: set[tuple[str, str]] = set()
                    active_inputs: set[str] = set()
                    active_outputs: set[str] = set()
                    for node in active_graph.nodes.values():
                        if node.node_type in {"agent", "expert", "operation", "model_executor"}:
                            executor_id = str(node.spec.get("executor_id", ""))
                            if executor_id:
                                active_executor_ids.add(executor_id)
                        elif node.node_type == "router":
                            aggregation_id = node.spec.get("aggregation_executor_id")
                            if isinstance(aggregation_id, str) and aggregation_id:
                                active_executor_ids.add(aggregation_id)
                        if node.node_type == "model_executor":
                            config = dict(node.spec.get("config", {}))
                            active_inputs.update(config.get("input_modalities", []))
                            active_outputs.update(config.get("output_modalities", []))
                            tokenizer_id = config.get("tokenizer_id")
                            tokenizer_version = config.get("tokenizer_version")
                            if isinstance(tokenizer_id, str) and isinstance(tokenizer_version, str):
                                active_tokenizers.add((tokenizer_id, tokenizer_version))
                    for edge in active_graph.edges:
                        if edge.edge_type in {"READS", "WRITES", "PRODUCES"}:
                            provider_id = str(
                                active_graph.nodes[edge.target].spec.get("provider", "")
                            )
                            if provider_id:
                                active_provider_ids.add(provider_id)
                                if edge.edge_type in {"WRITES", "PRODUCES"}:
                                    active_writer_ids.add(provider_id)
                    active_dependencies["missing_executors"] = sorted(
                        active_executor_ids - registered_executors
                    )
                    active_dependencies["missing_data_providers"] = sorted(
                        provider_id for provider_id in active_provider_ids
                        if not self.data_providers.contains(provider_id)
                    )
                    active_dependencies["missing_data_provider_writers"] = sorted(
                        provider_id for provider_id in active_writer_ids
                        if not self.data_providers.can_write(provider_id)
                    )
                    active_dependencies["missing_tokenizers"] = sorted(
                        f"{tokenizer_id}@{version}"
                        for tokenizer_id, version in active_tokenizers
                        if (tokenizer_id, version) not in registered_tokenizers
                    )
                    active_dependencies["invalid_tokenizers"] = sorted(
                        f"{tokenizer_id}@{version}"
                        for tokenizer_id, version in active_tokenizers & registered_tokenizers
                        if any(
                            config.get("tokenizer_id") == tokenizer_id
                            and config.get("tokenizer_version") == version
                            and (
                                not isinstance(config.get("tokenizer_artifact_sha256"), str)
                                or config.get("tokenizer_artifact_sha256", "").lower()
                                != self.tokenizers.get(tokenizer_id, version).artifact_sha256
                                or isinstance(config.get("tokenizer_vocab_size"), bool)
                                or not isinstance(config.get("tokenizer_vocab_size"), int)
                                or config.get("tokenizer_vocab_size")
                                != self.tokenizers.get(tokenizer_id, version).vocab_size
                            )
                            for node in active_graph.nodes.values()
                            if node.node_type == "model_executor"
                            for config in [dict(node.spec.get("config", {}))]
                        )
                    )
                    active_dependencies["missing_input_modalities"] = sorted(
                        active_inputs - set(adapter_inventory["input_adapters"])
                    )
                    active_dependencies["missing_output_modalities"] = sorted(
                        active_outputs - set(adapter_inventory["output_adapters"])
                    )
                    active_dependencies["missing_agents"] = sorted(
                        f"{agent_id}@{version}"
                        for agent_id, version in active_generation.agent_versions.items()
                        if not self.agent_catalog.is_runnable(agent_id, version, pinned=True)
                    )
                    active_dependencies["ready"] = not any(
                        active_dependencies[key]
                        for key in (
                            "missing_executors",
                            "missing_data_providers",
                            "missing_data_provider_writers",
                            "missing_tokenizers",
                            "invalid_tokenizers",
                            "missing_input_modalities",
                            "missing_output_modalities",
                            "missing_agents",
                        )
                    )
                except Exception as exc:
                    active_dependencies["error_type"] = type(exc).__name__

            return {
                "runtime": "open",
                "state_dir_configured": self.state_dir is not None,
                "checkpoint_id": (
                    self._loaded_checkpoint.get("checkpoint_id")
                    if isinstance(self._loaded_checkpoint, Mapping)
                    else None
                ),
                "families": active_graphs,
                "active_serving_generation": (
                    active_generation.generation_id if active_generation else None
                ),
                "active_generation_dependencies": active_dependencies,
                "agent_counts": {
                    state: len(self.agent_catalog.list_agents(status=state))
                    for state in ("candidate", "validated", "published", "deprecated", "rejected")
                },
                "data_providers": list(self.data_providers.provider_ids()),
                "required_data_providers": sorted(required_providers),
                "missing_data_providers": missing_providers,
                "executor_ids": sorted(registered_executors),
                "required_executors": sorted(required_executors),
                "missing_executors": missing_executors,
                "managed_backend_ids": sorted(self._managed_backends),
                "tokenizers": self.tokenizers.describe(),
                "required_tokenizers": [
                    {"tokenizer_id": tokenizer_id, "version": version}
                    for tokenizer_id, version in sorted(required_tokenizers)
                ],
                "missing_tokenizers": missing_tokenizers,
                "invalid_tokenizers": sorted(set(invalid_tokenizers)),
                "modality_adapters": adapter_inventory,
                "frozen_modalities": self.modality_adapters.frozen_modalities(),
                "required_input_modalities": sorted(required_input_modalities),
                "missing_input_modalities": missing_input_modalities,
                "required_output_modalities": sorted(required_output_modalities),
                "missing_output_modalities": missing_output_modalities,
            }

    def modality_adapter_manifest(
        self,
        input_modalities: Iterable[str],
        output_modalities: Iterable[str],
    ) -> dict[str, dict[str, str]]:
        self._ensure_open()
        available = self.modality_adapters.describe()
        inputs = sorted(set(input_modalities))
        outputs = sorted(set(output_modalities))
        missing_inputs = [item for item in inputs if item not in available["input_adapters"]]
        missing_outputs = [item for item in outputs if item not in available["output_adapters"]]
        if missing_inputs or missing_outputs:
            raise ValueError(
                "Requested model modalities lack registered adapters; "
                f"input_missing={missing_inputs}, output_missing={missing_outputs}"
            )
        return {
            "input": {key: available["input_adapters"][key] for key in inputs},
            "output": {key: available["output_adapters"][key] for key in outputs},
        }

    def modality_adapter_set_sha256(
        self,
        input_modalities: Iterable[str],
        output_modalities: Iterable[str],
    ) -> str:
        manifest = self.modality_adapter_manifest(input_modalities, output_modalities)
        return hashlib.sha256(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    def bind_model(
        self,
        graph: Any,
        contract: ModelContract,
        backend: Any,
        *,
        executor_id: str,
        node_id: str = "hel.model_executor",
        provenance: Mapping[str, Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> str:
        with self._deployment_lock:
            self._ensure_open()
            if resources is not None:
                if not isinstance(resources, Mapping):
                    raise TypeError("resources must be a mapping")
                json.dumps(dict(resources), ensure_ascii=False, sort_keys=True, allow_nan=False)
                for memory_key in ("estimated_memory_bytes", "resident_memory_bytes"):
                    memory_value = resources.get(memory_key, 0)
                    if (
                        isinstance(memory_value, bool)
                        or not isinstance(memory_value, int)
                        or memory_value < 0
                    ):
                        raise ValueError(f"{memory_key} must be a non-negative integer")
            missing_input_adapters = [
                modality for modality in contract.input_modalities
                if not self.modality_adapters.has_input(modality)
            ]
            missing_output_adapters = [
                modality for modality in contract.output_modalities
                if not self.modality_adapters.has_output(modality)
            ]
            if missing_input_adapters or missing_output_adapters:
                missing = sorted(set(missing_input_adapters + missing_output_adapters))
                raise ValueError(
                    "Model modality adapters must be registered before bind_model: "
                    + ", ".join(missing)
                )
            adapter_manifest = self.modality_adapter_manifest(
                contract.input_modalities,
                contract.output_modalities,
            )
            adapter_manifest_sha256 = hashlib.sha256(
                json.dumps(
                    adapter_manifest,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            declared_manifest = contract.metadata.get("modality_adapter_manifest")
            if declared_manifest is not None and declared_manifest != adapter_manifest:
                raise ValueError("ModelContract modality adapter manifest differs from registered adapters")
            if (
                contract.kv_cache_compatibility is not None
                and contract.kv_cache_compatibility.adapter_set_sha256 != adapter_manifest_sha256
            ):
                raise ValueError("KV-cache adapter_set_sha256 does not match registered modality adapters")
            pinned_contract = replace(
                contract,
                metadata={
                    **dict(contract.metadata),
                    "modality_adapter_manifest": adapter_manifest,
                    "modality_adapter_set_sha256": adapter_manifest_sha256,
                },
            )
            adapter = ModelExecutorAdapter(
                pinned_contract,
                backend,
                executor_id=executor_id,
                tokenizer_registry=self.tokenizers,
            )
            node = adapter.attach(
                graph,
                self.executors,
                node_id=node_id,
                provenance=provenance,
                resources=resources,
            )
            if callable(getattr(backend, "close", None)):
                self._managed_backends[executor_id] = backend
            self.modality_adapters.freeze(
                contract.input_modalities,
                contract.output_modalities,
            )
            return node

    def bind_local_transformers_model(
        self,
        graph: FamilyGraph,
        contract: ModelContract,
        manifest: Any,
        *,
        executor_id: str,
        node_id: str = "hel.model_executor",
        device: str = "cpu",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 2_048,
        prompt_builder: Callable[[ModelContract, Mapping[str, Any]], str] | None = None,
        prompt_builder_sha256: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> str:
        """Bind an allowlisted, manifest-verified local Transformers causal LM."""
        with self._deployment_lock:
            self._ensure_open()
            from .backends.transformers import (
                LocalTransformersManifest,
                TransformersCausalLMBackend,
                TransformersTokenizerBackend,
            )
            if not isinstance(manifest, LocalTransformersManifest):
                raise TypeError("manifest must be a LocalTransformersManifest")
            contract.validate()
            manifest.validate_contract(contract)
            graph.validate()
            if node_id in graph.nodes:
                raise RuntimeError(f"Model executor node already exists: {node_id}")
            if self.executors.contains(executor_id):
                raise RuntimeError(f"Executor id is already registered: {executor_id}")
            missing_input_adapters = [
                modality for modality in contract.input_modalities
                if not self.modality_adapters.has_input(modality)
            ]
            missing_output_adapters = [
                modality for modality in contract.output_modalities
                if not self.modality_adapters.has_output(modality)
            ]
            if missing_input_adapters or missing_output_adapters:
                missing = sorted(set(missing_input_adapters + missing_output_adapters))
                raise RuntimeError(
                    "Model modality adapters must be registered before local model binding: "
                    + ", ".join(missing)
                )
            if contract.tensor_bindings:
                raise RuntimeError(
                    "Local Transformers artifact mode uses the external manifest and requires tensor_bindings=()"
                )
            adapter_manifest = self.modality_adapter_manifest(
                contract.input_modalities,
                contract.output_modalities,
            )
            adapter_manifest_sha256 = hashlib.sha256(
                json.dumps(
                    adapter_manifest,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            declared_manifest = contract.metadata.get("modality_adapter_manifest")
            if declared_manifest is not None and declared_manifest != adapter_manifest:
                raise RuntimeError(
                    "ModelContract modality adapter manifest differs from registered adapters"
                )
            if (
                contract.kv_cache_compatibility is not None
                and contract.kv_cache_compatibility.adapter_set_sha256 != adapter_manifest_sha256
            ):
                raise RuntimeError(
                    "KV-cache adapter_set_sha256 differs from registered modality adapters"
                )
            if provenance is not None:
                json.dumps(dict(provenance), ensure_ascii=False, sort_keys=True, allow_nan=False)
            if resources is not None:
                if not isinstance(resources, Mapping):
                    raise TypeError("resources must be a mapping")
                json.dumps(dict(resources), ensure_ascii=False, sort_keys=True, allow_nan=False)
                for memory_key in ("estimated_memory_bytes", "resident_memory_bytes"):
                    memory_value = resources.get(memory_key, 0)
                    if (
                        isinstance(memory_value, bool)
                        or not isinstance(memory_value, int)
                        or memory_value < 0
                    ):
                        raise ValueError(f"{memory_key} must be a non-negative integer")

            # Resolve or construct the tokenizer and model adapters before the
            # immutable registry write. All predictable graph/executor/
            # modality collisions are rejected above, before any registration.
            tokenizer_backend = None
            tokenizer_needs_registration = False
            if self.tokenizers.contains(contract.tokenizer_id, contract.tokenizer_version):
                descriptor = self.tokenizers.get(
                    contract.tokenizer_id,
                    contract.tokenizer_version,
                )
                if (
                    descriptor.artifact_sha256 != manifest.tokenizer_artifact_sha256
                    or descriptor.vocab_size != manifest.tokenizer_vocab_size
                ):
                    raise RuntimeError(
                        "Registered tokenizer does not match the local Transformers artifact manifest"
                    )
                if not isinstance(descriptor.backend, TransformersTokenizerBackend):
                    raise RuntimeError(
                        "Local Transformers model binding requires a TransformersTokenizerBackend "
                        "for the same tokenizer_id@version"
                    )
                tokenizer_backend = descriptor.backend
            else:
                tokenizer_backend = TransformersTokenizerBackend(manifest)
                tokenizer_needs_registration = True

            backend = TransformersCausalLMBackend(
                manifest,
                device=device,
                max_prompt_chars=max_prompt_chars,
                generation_defaults=generation_defaults,
                max_new_tokens_limit=max_new_tokens_limit,
                tokenizer_backend=tokenizer_backend,
                prompt_builder=prompt_builder,
                prompt_builder_sha256=prompt_builder_sha256,
            )
            pinned_contract = replace(
                contract,
                metadata={
                    **dict(contract.metadata),
                    "local_execution_profile": backend.execution_profile(),
                    "local_execution_profile_sha256": backend.execution_profile_sha256(),
                },
            )
            backend.validate_contract(pinned_contract)
            try:
                if tokenizer_needs_registration:
                    self.register_tokenizer(
                        contract.tokenizer_id,
                        contract.tokenizer_version,
                        tokenizer_backend,
                        vocab_size=manifest.tokenizer_vocab_size,
                        artifact_sha256=manifest.tokenizer_artifact_sha256,
                    )
                return self.bind_model(
                    graph,
                    pinned_contract,
                    backend,
                    executor_id=executor_id,
                    node_id=node_id,
                    provenance={
                        **dict(provenance or {}),
                        "local_artifact_manifest_sha256": manifest.manifest_sha256,
                    },
                    resources=resources,
                )
            except Exception:
                backend.close()
                if tokenizer_needs_registration:
                    self.tokenizers._rollback_registration(
                        contract.tokenizer_id,
                        contract.tokenizer_version,
                        tokenizer_backend,
                    )
                raise

    def register_local_transformers_model(
        self,
        graph: FamilyGraph,
        contract: ModelContract,
        manifest: Any,
        *,
        executor_id: str,
        node_id: str = "hel.model_executor",
        device: str = "cpu",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 2_048,
        prompt_builder: Callable[[ModelContract, Mapping[str, Any]], str] | None = None,
        prompt_builder_sha256: str | None = None,
    ) -> str:
        """Rebind a persisted local Transformers model_executor after restart.

        Unlike bind_local_transformers_model(), this method never mutates the
        FamilyGraph. It verifies the immutable model_executor contract already
        stored in the graph and only registers the trusted runtime callback.
        """
        with self._deployment_lock:
            self._ensure_open()
            from .backends.transformers import (
                LocalTransformersManifest,
                TransformersCausalLMBackend,
                TransformersTokenizerBackend,
            )
            if not isinstance(manifest, LocalTransformersManifest):
                raise TypeError("manifest must be a LocalTransformersManifest")
            contract.validate()
            manifest.validate_contract(contract)
            graph.validate()

            node = graph.nodes.get(node_id)
            if node is None or node.node_type != "model_executor":
                raise RuntimeError(
                    f"Persisted FamilyGraph has no model_executor node: {node_id}"
                )
            if node.version != contract.model_version:
                raise RuntimeError(
                    "Requested model version differs from the persisted model_executor node version"
                )
            if node.spec.get("executor_id") != executor_id:
                raise RuntimeError(
                    "Requested executor_id differs from the persisted model_executor node"
                )
            if self.executors.contains(executor_id):
                raise RuntimeError(f"Executor id is already registered: {executor_id}")

            missing_input_adapters = [
                modality for modality in contract.input_modalities
                if not self.modality_adapters.has_input(modality)
            ]
            missing_output_adapters = [
                modality for modality in contract.output_modalities
                if not self.modality_adapters.has_output(modality)
            ]
            if missing_input_adapters or missing_output_adapters:
                missing = sorted(set(missing_input_adapters + missing_output_adapters))
                raise RuntimeError(
                    "Model modality adapters must be re-registered before model executor binding: "
                    + ", ".join(missing)
                )

            adapter_manifest = self.modality_adapter_manifest(
                contract.input_modalities,
                contract.output_modalities,
            )
            adapter_manifest_sha256 = hashlib.sha256(
                json.dumps(
                    adapter_manifest,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            declared_manifest = contract.metadata.get("modality_adapter_manifest")
            if declared_manifest is not None and declared_manifest != adapter_manifest:
                raise RuntimeError(
                    "ModelContract modality adapter manifest differs from re-registered adapters"
                )
            if (
                contract.kv_cache_compatibility is not None
                and contract.kv_cache_compatibility.adapter_set_sha256 != adapter_manifest_sha256
            ):
                raise RuntimeError(
                    "KV-cache adapter_set_sha256 differs from re-registered modality adapters"
                )
            if contract.tensor_bindings:
                raise RuntimeError(
                    "Local Transformers rebind requires tensor_bindings=()"
                )
            execution_profile = TransformersCausalLMBackend.build_execution_profile(
                device=device,
                max_prompt_chars=max_prompt_chars,
                generation_defaults=generation_defaults,
                max_new_tokens_limit=max_new_tokens_limit,
                prompt_builder=prompt_builder,
                prompt_builder_sha256=prompt_builder_sha256,
            )
            execution_profile_sha256 = TransformersCausalLMBackend.execution_profile_digest(
                execution_profile
            )
            pinned_contract = replace(
                contract,
                metadata={
                    **dict(contract.metadata),
                    "modality_adapter_manifest": adapter_manifest,
                    "modality_adapter_set_sha256": adapter_manifest_sha256,
                    "local_execution_profile": execution_profile,
                    "local_execution_profile_sha256": execution_profile_sha256,
                },
            )
            expected_contract_sha = ModelExecutorAdapter.contract_sha256_for(
                pinned_contract,
                binding_manifest=(),
            )
            stored_config = dict(node.spec.get("config", {}))
            exact_fields = {
                "model_id": pinned_contract.model_id,
                "model_version": pinned_contract.model_version,
                "architecture": pinned_contract.architecture,
                "contract_sha256": expected_contract_sha,
                "tokenizer_id": pinned_contract.tokenizer_id,
                "tokenizer_version": pinned_contract.tokenizer_version,
                "tokenizer_artifact_sha256": pinned_contract.tokenizer_artifact_sha256.lower(),
                "tokenizer_vocab_size": pinned_contract.tokenizer_vocab_size,
                "input_modalities": sorted(pinned_contract.input_modalities),
                "output_modalities": sorted(pinned_contract.output_modalities),
                "max_context_tokens": pinned_contract.max_context_tokens,
                "compute_dtype": pinned_contract.compute_dtype,
                "tensor_bindings": [],
                "metadata": dict(pinned_contract.metadata),
                "kv_cache_compatibility": (
                    pinned_contract.kv_cache_compatibility.compatibility_key()
                    if pinned_contract.kv_cache_compatibility is not None else None
                ),
            }
            if any(stored_config.get(key) != value for key, value in exact_fields.items()):
                raise RuntimeError(
                    "Local model/tokenizer contract differs from the immutable persisted model_executor node"
                )

            tokenizer_backend = None
            tokenizer_needs_registration = False
            if self.tokenizers.contains(contract.tokenizer_id, contract.tokenizer_version):
                descriptor = self.tokenizers.get(
                    contract.tokenizer_id,
                    contract.tokenizer_version,
                )
                if (
                    descriptor.artifact_sha256 != manifest.tokenizer_artifact_sha256
                    or descriptor.vocab_size != manifest.tokenizer_vocab_size
                ):
                    raise RuntimeError(
                        "Registered tokenizer does not match the pinned local artifact manifest"
                    )
                if not isinstance(descriptor.backend, TransformersTokenizerBackend):
                    raise RuntimeError(
                        "Local Transformers rebind requires the original TransformersTokenizerBackend "
                        "for this tokenizer_id@version"
                    )
                tokenizer_backend = descriptor.backend
            else:
                tokenizer_backend = TransformersTokenizerBackend(manifest)
                tokenizer_needs_registration = True

            backend = TransformersCausalLMBackend(
                manifest,
                device=device,
                max_prompt_chars=max_prompt_chars,
                generation_defaults=generation_defaults,
                max_new_tokens_limit=max_new_tokens_limit,
                tokenizer_backend=tokenizer_backend,
                prompt_builder=prompt_builder,
                prompt_builder_sha256=prompt_builder_sha256,
            )
            if (
                backend.execution_profile() != execution_profile
                or backend.execution_profile_sha256() != execution_profile_sha256
            ):
                backend.close()
                raise RuntimeError("Local Transformers execution profile changed during rebind")
            backend.validate_contract(pinned_contract)
            try:
                if tokenizer_needs_registration:
                    self.register_tokenizer(
                        contract.tokenizer_id,
                        contract.tokenizer_version,
                        tokenizer_backend,
                        vocab_size=manifest.tokenizer_vocab_size,
                        artifact_sha256=manifest.tokenizer_artifact_sha256,
                    )
                adapter = ModelExecutorAdapter(
                    pinned_contract,
                    backend,
                    executor_id=executor_id,
                    tokenizer_registry=self.tokenizers,
                )
                adapter.register_existing(graph, self.executors, node_id=node_id)
                self._managed_backends[executor_id] = backend
                self.modality_adapters.freeze(
                    contract.input_modalities,
                    contract.output_modalities,
                )
            except Exception:
                backend.close()
                if tokenizer_needs_registration:
                    self.tokenizers._rollback_registration(
                        contract.tokenizer_id,
                        contract.tokenizer_version,
                        tokenizer_backend,
                    )
                raise
            return executor_id

    def bind_local_hel_lm_zero_model(
        self,
        graph: FamilyGraph,
        manifest: Any,
        *,
        executor_id: str,
        node_id: str = "hel.model_executor",
        device: str = "cpu",
        compute_dtype: str = "F32",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 256,
        provenance: Mapping[str, Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> str:
        """Bind an allowlisted local HEL-LM-Zero checkpoint to a new graph node."""
        with self._deployment_lock:
            self._ensure_open()
            from .backends.hel_lm_zero import (
                bind_local_hel_lm_zero_model as bind_local_model,
            )
            return bind_local_model(
                self,
                graph,
                manifest,
                executor_id=executor_id,
                node_id=node_id,
                device=device,
                compute_dtype=compute_dtype,
                max_prompt_chars=max_prompt_chars,
                generation_defaults=generation_defaults,
                max_new_tokens_limit=max_new_tokens_limit,
                provenance=provenance,
                resources=resources,
            )

    def register_local_hel_lm_zero_model(
        self,
        graph: FamilyGraph,
        manifest: Any,
        *,
        executor_id: str,
        node_id: str = "hel.model_executor",
        device: str = "cpu",
        compute_dtype: str = "F32",
        max_prompt_chars: int = 262_144,
        generation_defaults: Mapping[str, Any] | None = None,
        max_new_tokens_limit: int = 256,
    ) -> str:
        """Rebind a persisted local HEL-LM-Zero executor after HELRuntime restart."""
        with self._deployment_lock:
            self._ensure_open()
            from .backends.hel_lm_zero import (
                register_local_hel_lm_zero_model as register_local_model,
            )
            return register_local_model(
                self,
                graph,
                manifest,
                executor_id=executor_id,
                node_id=node_id,
                device=device,
                compute_dtype=compute_dtype,
                max_prompt_chars=max_prompt_chars,
                generation_defaults=generation_defaults,
                max_new_tokens_limit=max_new_tokens_limit,
            )

    def register_tokenizer(
        self,
        tokenizer_id: str,
        version: str,
        backend: TokenizerBackend,
        *,
        vocab_size: int,
        artifact_sha256: str,
    ) -> None:
        with self._deployment_lock:
            self._ensure_open()
            self.tokenizers.register(
                tokenizer_id, version, backend,
                vocab_size=vocab_size,
                artifact_sha256=artifact_sha256,
            )

    def register_input_modality(
        self,
        modality: str,
        adapter_id: str,
        handler: Callable[..., Any],
        *,
        replace: bool = False,
    ) -> None:
        with self._deployment_lock:
            self._ensure_open()
            self.modality_adapters.register_input(
                modality, adapter_id, handler, replace=replace
            )

    def register_output_modality(
        self,
        modality: str,
        adapter_id: str,
        handler: Callable[..., Any],
        *,
        replace: bool = False,
    ) -> None:
        with self._deployment_lock:
            self._ensure_open()
            self.modality_adapters.register_output(
                modality, adapter_id, handler, replace=replace
            )

    def register_trainer(
        self,
        trainer_id: str,
        handler: TrainerCallable,
        *,
        replace: bool = False,
    ) -> None:
        with self._deployment_lock:
            self._ensure_open()
            self.learning.register_trainer(trainer_id, handler, replace=replace)

    def register_evaluator(
        self,
        evaluator_id: str,
        handler: EvaluatorCallable,
        *,
        replace: bool = False,
    ) -> None:
        with self._deployment_lock:
            self._ensure_open()
            self.learning.register_evaluator(evaluator_id, handler, replace=replace)

    def handle(
        self,
        task: HELTask,
        *,
        lease_seconds: int = 300,
        execution_budget: ExecutionBudget | None = None,
        **controller_options: Any,
    ) -> HELServiceResponse:
        with self._condition:
            while self._checkpoint_in_progress and not self._closing:
                self._condition.wait()
            self._ensure_open()
            self._active_requests += 1
        try:
            return self.service.handle(
                task,
                lease_seconds=lease_seconds,
                execution_budget=execution_budget,
                **controller_options,
            )
        finally:
            with self._condition:
                self._active_requests = max(0, self._active_requests - 1)
                # The last request owns the request-side checkpoint. If a
                # deployment checkpoint or close() is already in progress,
                # that operation will include this request's mutations.
                should_checkpoint = (
                    self._active_requests == 0
                    and not self._checkpoint_in_progress
                    and not self._closing
                    and not self._closed
                )
                self._condition.notify_all()
            if should_checkpoint:
                self._commit_persistent_state()

    def provider_inventory(self) -> dict[str, Any]:
        self._ensure_open()
        return {
            "data_providers": list(self.data_providers.provider_ids()),
            "modality_adapters": self.modality_adapters.describe(),
            "tokenizers": [
                {"tokenizer_id": tokenizer_id, "version": version}
                for tokenizer_id, version in self.tokenizers.list_tokenizers()
            ],
            "executor_ids": list(self.executors.executor_ids()),
        }

    def _ensure_open(self) -> None:
        with self._condition:
            if self._persistence_error is not None:
                raise RuntimeError(
                    "HELRuntime is fail-closed after a persistence error; close it and restart from the last committed checkpoint"
                ) from self._persistence_error
            if self._closed or self._closing:
                raise RuntimeError("HELRuntime is closing or closed")

    def close(self, *, include_working_memory: bool = False) -> dict[str, Any]:
        with self._condition:
            if self._closed:
                return {"closed": True, "already_closed": True}
            if self._closing:
                while not self._closed:
                    self._condition.wait()
                return {"closed": True, "already_closed": True}
            self._closing = True
            while self._active_requests:
                self._condition.wait()

        persisted: dict[str, Any]
        persistence_error: Exception | None = None
        provider_error: Exception | None = None
        backend_errors: list[Exception] = []
        # Wait for any deployment transition that began before closing. New
        # transitions acquire this lock and then fail _ensure_open().
        with self._deployment_lock:
            if self._persistence_error is not None:
                # Never overwrite the last committed checkpoint with a
                # partially-mutated in-memory state after a failed commit.
                persisted = {
                    "persisted": False,
                    "skipped": "runtime_fail_closed",
                    "last_committed_checkpoint": (
                        self._loaded_checkpoint.get("checkpoint_id")
                        if isinstance(self._loaded_checkpoint, Mapping)
                        else None
                    ),
                }
                persistence_error = self._persistence_error
            else:
                try:
                    persisted = self._save_persistent_state(
                        include_working_memory=include_working_memory
                    )
                except Exception as exc:
                    persisted = {"persisted": False, "error": str(exc)}
                    persistence_error = exc
            backends = list({id(item): item for item in self._managed_backends.values()}.values())
            self._managed_backends.clear()
            for backend in reversed(backends):
                try:
                    backend.close()
                except Exception as exc:
                    backend_errors.append(exc)
            try:
                self.builtin_providers.close()
            except Exception as exc:
                provider_error = exc
            finally:
                with self._condition:
                    self._closed = True
                    self._closing = False
                    self._condition.notify_all()

        if persistence_error is not None:
            raise RuntimeError(
                "HELRuntime closed, but persistent state could not be fully saved"
            ) from persistence_error
        if provider_error is not None:
            raise RuntimeError(
                "HELRuntime state was saved, but one or more data providers failed to close"
            ) from provider_error
        if backend_errors:
            raise RuntimeError(
                f"HELRuntime state was saved, but {len(backend_errors)} model/executor backends failed to close"
            ) from backend_errors[0]
        return {"closed": True, "persisted_state": persisted}

    def __enter__(self) -> "HELRuntime":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["HELRuntime"]
