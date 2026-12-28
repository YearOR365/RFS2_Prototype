"""RFS2-native immutable storage for HEL model state.

Durable tensors are stored only in RFS2 archives. Each commit is an immutable
revision; FamilyGraph, embedded as an RFS2 U8 tensor, resolves logical tensor
names to the archive and key that currently own them. No SQLite database,
JSON sidecar, mutable checkpoint, or external HEAD file is used.

The store deliberately does not define HEL's semantic graph schema. It is the
storage substrate on which the typed semantic tensors and generation state can
be built.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .family_graph import FamilyGraph, GraphNode, MAX_GRAPH_FILE_BYTES
from .format import DTYPE_SIZES
from .reader import RFS2Reader
from .writer import RFS2Writer


FAMILY_GRAPH_TENSOR = "__rfs2_family_graph__"
STORE_FORMAT = "HEL-RFS2-NATIVE-STORE"
STORE_SCHEMA_VERSION = 1
DEFAULT_MAX_CHUNK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class TensorPayload:
    """A logical tensor to add to one immutable HEL revision.

    blocks must yield contiguous row-major bytes matching dtype and shape.
    Use a generator for large tensors so the writer remains bounded by its
    chunk size instead of materializing a complete tensor in memory.
    """

    name: str
    dtype: str
    shape: Sequence[int]
    blocks: Iterable[bytes | bytearray | memoryview]
    codec: str = "deflate"
    metadata: Mapping[str, Any] = field(default_factory=dict)


def tensor_from_bytes(
    name: str,
    raw: bytes | bytearray | memoryview,
    *,
    dtype: str,
    shape: Sequence[int],
    codec: str = "deflate",
    metadata: Mapping[str, Any] | None = None,
) -> TensorPayload:
    """Convenience constructor for already materialized, usually small tensors."""
    return TensorPayload(
        name=name,
        dtype=dtype,
        shape=tuple(shape),
        blocks=(raw,),
        codec=codec,
        metadata={} if metadata is None else dict(metadata),
    )


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _hashing_blocks(
    blocks: Iterable[bytes | bytearray | memoryview],
    digest: Any,
) -> Iterator[memoryview]:
    for block in blocks:
        view = memoryview(block).cast("B")
        if view:
            digest.update(view)
            yield view


def _sha256_file(path: Path, block_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class RFS2HelStore:
    """Append-only, revisioned HEL tensor store backed exclusively by RFS2.

    Each revision archive contains only tensors changed in that revision plus
    the current FamilyGraph envelope. Each FamilyGraph carries only its local
    tensor heads; the Reader resolves unchanged logical tensors by traversing
    immutable parent revisions without copying their bytes or reference maps.

    Concurrent writers must use distinct revision identifiers. Candidate
    branches are supported by specifying their parent revision explicitly.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        family_id: str,
        *,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        deflate_level: int = 6,
    ) -> None:
        FamilyGraph(family_id=family_id, revision="store-init")
        if max_chunk_bytes <= 0:
            raise ValueError("max_chunk_bytes must be positive")
        if not 0 <= deflate_level <= 9:
            raise ValueError("deflate_level must be between 0 and 9")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.family_id = family_id
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.deflate_level = int(deflate_level)

    def _family_file_key(self) -> str:
        return hashlib.sha256(self.family_id.encode("utf-8")).hexdigest()[:32]

    def _archive_name(self, revision: str) -> str:
        FamilyGraph(family_id=self.family_id, revision=revision)
        revision_key = hashlib.sha256(revision.encode("utf-8")).hexdigest()[:32]
        return f"hel-{self._family_file_key()}__rev-{revision_key}.rfs2"

    def _archive_path(self, revision: str) -> Path:
        return self.root / self._archive_name(revision)

    def archive_path(self, revision: str) -> Path:
        """Return the deterministic path of an immutable revision archive."""
        return self._archive_path(revision)

    def _resolve_archive_uri(self, uri: str) -> Path:
        expected_prefix = f"hel-{self._family_file_key()}__rev-"
        if (
            not isinstance(uri, str)
            or not uri
            or "/" in uri
            or "\\" in uri
            or ":" in uri
            or not uri.startswith(expected_prefix)
            or not uri.endswith(".rfs2")
        ):
            raise ValueError(f"Unsafe RFS2 archive URI in FamilyGraph: {uri!r}")
        path = (self.root / uri).resolve()
        root = self.root.resolve()
        if path.parent != root:
            raise ValueError(f"RFS2 archive URI escapes the store root: {uri!r}")
        return path

    def _load_family_graph_from_path(self, archive_path: Path) -> FamilyGraph:
        with RFS2Reader(archive_path) as reader:
            model_meta = reader.manifest.get("model", {})
            if model_meta.get("hel_store_format") != STORE_FORMAT:
                raise ValueError(f"{archive_path.name} is not a {STORE_FORMAT} archive")
            if model_meta.get("hel_store_schema_version") != STORE_SCHEMA_VERSION:
                raise ValueError("Unsupported HEL RFS2 store schema version")
            if model_meta.get("family_id") != self.family_id:
                raise ValueError("RFS2 archive belongs to a different HEL family")
            raw = reader.read_tensor(FAMILY_GRAPH_TENSOR)
        try:
            envelope = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Embedded FamilyGraph tensor is invalid JSON") from exc
        graph = FamilyGraph.from_dict(envelope)
        if graph.family_id != self.family_id:
            raise ValueError("Embedded FamilyGraph family_id mismatch")
        if graph.revision != model_meta.get("revision"):
            raise ValueError("Embedded FamilyGraph revision mismatch")
        if graph.parent_revision != model_meta.get("parent_revision"):
            raise ValueError("Embedded FamilyGraph parent revision mismatch")
        heads = graph.metadata.get("tensor_heads")
        if not isinstance(heads, dict):
            raise ValueError("FamilyGraph tensor_heads index is missing")
        for logical_name, node_id in heads.items():
            if not isinstance(logical_name, str) or not isinstance(node_id, str):
                raise ValueError("FamilyGraph tensor_heads entries must be strings")
            node = graph.nodes.get(node_id)
            if node is None or node.node_type != "tensor_ref":
                raise ValueError(f"FamilyGraph tensor head is invalid: {logical_name!r}")
        return graph

    def load_family_graph(self, revision: str) -> FamilyGraph:
        """Load and validate the embedded FamilyGraph for one revision."""
        path = self._archive_path(revision)
        if not path.is_file():
            raise FileNotFoundError(path)
        graph = self._load_family_graph_from_path(path)
        if graph.revision != revision:
            raise ValueError("RFS2 archive filename and FamilyGraph revision disagree")
        return graph

    def commit(
        self,
        revision: str,
        tensors: Iterable[TensorPayload],
        *,
        parent_revision: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        executor_id: str = "hel.rfs2.native-store",
        inherit_existing: bool = True,
        inherit_tensor_heads: bool = False,
    ) -> dict[str, Any]:
        """Commit changed tensors as a new immutable RFS2 revision.

        The RFS2 archive is fully written and verified before it becomes
        visible at its final revision path. Existing revisions are never
        overwritten. A failed commit leaves the parent revision untouched.
        """
        destination = self._archive_path(revision)
        if destination.exists():
            raise FileExistsError(f"Immutable RFS2 revision already exists: {destination}")
        if parent_revision == revision:
            raise ValueError("A revision cannot be its own parent")

        parent_graph: FamilyGraph | None = None
        if parent_revision is not None:
            parent_graph = self.load_family_graph(parent_revision)
        elif any(self.root.glob(
            f"hel-{self._family_file_key()}__rev-*.rfs2"
        )):
            raise ValueError(
                "parent_revision is required after the first revision; "
                "refusing to create an accidental second root"
            )

        if parent_graph is None:
            graph = FamilyGraph(
                family_id=self.family_id,
                revision=revision,
                metadata={
                    "store_schema_version": STORE_SCHEMA_VERSION,
                    "tensor_heads": {},
                },
            )
            tensor_heads: dict[str, str] = {}
        else:
            inherited_metadata = copy.deepcopy(parent_graph.metadata)
            inherited_heads = inherited_metadata.get("tensor_heads")
            if not isinstance(inherited_heads, dict):
                raise ValueError("Parent FamilyGraph has no valid tensor_heads index")
            tensor_heads = dict(inherited_heads) if inherit_tensor_heads else {}
            graph = FamilyGraph(
                family_id=self.family_id,
                revision=revision,
                parent_revision=parent_revision,
                metadata=inherited_metadata,
            )
            # Tensor-head inheritance is opt-in. HEL deltas keep a sparse
            # local head map and resolve unchanged tensors through lineage.
            if inherit_tensor_heads:
                for logical_name, node_id in tensor_heads.items():
                    parent_node = parent_graph.nodes.get(node_id)
                    if parent_node is None or parent_node.node_type != "tensor_ref":
                        raise ValueError(
                            f"Parent FamilyGraph head is invalid: {logical_name!r}"
                        )
                    graph.nodes[node_id] = copy.deepcopy(parent_node)

        supplied_metadata = {} if metadata is None else dict(metadata)
        reserved = {
            "tensor_heads", "store_schema_version", "inherit_existing",
        }
        if reserved.intersection(supplied_metadata):
            raise ValueError(
                "metadata cannot override reserved FamilyGraph keys: "
                + ", ".join(sorted(reserved.intersection(supplied_metadata)))
            )
        graph.metadata.update(copy.deepcopy(supplied_metadata))
        graph.metadata["store_schema_version"] = STORE_SCHEMA_VERSION
        graph.metadata["inherit_existing"] = bool(inherit_existing)

        seen_names: set[str] = set()
        changed: list[dict[str, Any]] = []
        pending_fd, pending_name = tempfile.mkstemp(
            prefix=f".{destination.stem}.",
            suffix=".pending.rfs2",
            dir=str(self.root),
        )
        os.close(pending_fd)
        pending_path = Path(pending_name)
        pending_path.unlink(missing_ok=True)

        try:
            model_metadata = {
                "hel_store_format": STORE_FORMAT,
                "hel_store_schema_version": STORE_SCHEMA_VERSION,
                "family_id": self.family_id,
                "revision": revision,
                "parent_revision": parent_revision,
                "changed_tensor_count": 0,
            }
            with RFS2Writer(
                pending_path,
                model_metadata=model_metadata,
                max_chunk_bytes=self.max_chunk_bytes,
                deflate_level=self.deflate_level,
            ) as writer:
                for payload in tensors:
                    if not isinstance(payload, TensorPayload):
                        raise TypeError("tensors must contain TensorPayload instances")
                    if not isinstance(payload.name, str) or not payload.name:
                        raise ValueError("Tensor names must be non-empty strings")
                    if payload.name == FAMILY_GRAPH_TENSOR:
                        raise ValueError(f"{FAMILY_GRAPH_TENSOR!r} is a reserved tensor name")
                    if payload.name in seen_names:
                        raise ValueError(f"Duplicate logical tensor in commit: {payload.name!r}")
                    seen_names.add(payload.name)
                    tensor_metadata = dict(payload.metadata)
                    digest = hashlib.sha256()
                    writer.add_tensor_stream(
                        payload.name,
                        _hashing_blocks(payload.blocks, digest),
                        dtype=payload.dtype,
                        shape=tuple(payload.shape),
                        codec=payload.codec,
                        metadata=tensor_metadata,
                    )
                    node_id = "tensor." + hashlib.sha256(
                        f"{revision}:{payload.name}".encode("utf-8")
                    ).hexdigest()[:32]
                    graph.add_data_ref(
                        node_id,
                        provider="rfs2",
                        uri=destination.name,
                        key=payload.name,
                        version=revision,
                        data_kind="tensor",
                        dtype=payload.dtype.upper(),
                        shape=payload.shape,
                        sha256=digest.hexdigest(),
                        writable=False,
                        metadata={
                            "logical_name": payload.name,
                            "tensor_metadata": tensor_metadata,
                        },
                    )
                    previous_node_id = tensor_heads.get(payload.name)
                    if previous_node_id is not None:
                        # The previous archive remains immutable and reachable
                        # through older revisions. The current revision only
                        # needs the new head for this logical tensor.
                        graph.nodes.pop(previous_node_id, None)
                    tensor_heads[payload.name] = node_id
                    changed.append(
                        {
                            "name": payload.name,
                            "dtype": payload.dtype.upper(),
                            "shape": list(payload.shape),
                            "sha256": digest.hexdigest(),
                        }
                    )

                graph.metadata["tensor_heads"] = tensor_heads
                executor_node_id = "executor." + hashlib.sha256(
                    f"{self.family_id}:{revision}".encode("utf-8")
                ).hexdigest()[:32]
                graph.add_compute_node(
                    executor_node_id,
                    node_type="model_executor",
                    executor_id=executor_id,
                    version=revision,
                    capabilities=[
                        "read-rfs2-tensors",
                        "write-immutable-rfs2-revisions",
                    ],
                    config={
                        "family_id": self.family_id,
                        "revision": revision,
                        "changed_tensor_count": len(changed),
                    },
                    provenance={
                        "storage_format": STORE_FORMAT,
                        "parent_revision": parent_revision,
                    },
                )
                # Only this revision's changed tensor heads are read
                # dependencies of its writer/executor. Inherited immutable
                # tensors remain addressed by FamilyGraph data refs; adding a
                # fresh READS edge for every historical tensor on every
                # revision would make commits quadratic in lineage length.
                for item in changed:
                    logical_name = str(item["name"])
                    graph.add_edge(
                        "READS",
                        executor_node_id,
                        tensor_heads[logical_name],
                        spec={"logical_tensor": logical_name},
                    )

                graph_bytes = _json_bytes(graph.to_dict())
                if len(graph_bytes) > MAX_GRAPH_FILE_BYTES:
                    raise ValueError(
                        f"Embedded FamilyGraph exceeds {MAX_GRAPH_FILE_BYTES} bytes"
                    )
                writer.add_tensor(
                    FAMILY_GRAPH_TENSOR,
                    graph_bytes,
                    dtype="U8",
                    shape=(len(graph_bytes),),
                    codec="deflate",
                    metadata={
                        "kind": "rfs2-family-graph-envelope",
                        "schema_version": 1,
                    },
                )
                writer.model_metadata["changed_tensor_count"] = len(changed)
                writer.model_metadata["logical_tensor_count"] = len(tensor_heads)
                writer.finalize()

            with RFS2Reader(pending_path) as reader:
                integrity = reader.verify_all()
                stored_graph = self._load_family_graph_from_path(pending_path)
                if stored_graph.revision != revision:
                    raise ValueError("RFS2 FamilyGraph did not round-trip the revision")
                if stored_graph.parent_revision != parent_revision:
                    raise ValueError("RFS2 FamilyGraph did not round-trip the parent revision")
                if len(stored_graph.metadata["tensor_heads"]) != len(tensor_heads):
                    raise ValueError("RFS2 FamilyGraph tensor index did not round-trip")

            if destination.exists():
                raise FileExistsError(
                    f"Immutable RFS2 revision appeared during commit: {destination}"
                )
            os.replace(pending_path, destination)
            archive_sha256 = _sha256_file(destination)
            return {
                "ok": True,
                "format": STORE_FORMAT,
                "family_id": self.family_id,
                "revision": revision,
                "parent_revision": parent_revision,
                "path": str(destination),
                "archive_bytes": destination.stat().st_size,
                "archive_sha256": archive_sha256,
                "changed_tensor_count": len(changed),
                "logical_tensor_count": len(tensor_heads),
                "changed_tensors": changed,
                "integrity": integrity,
                "family_graph": stored_graph.validate(),
            }
        except Exception:
            pending_path.unlink(missing_ok=True)
            raise

    def _resolve_tensor_head(
        self,
        logical_name: str,
        revision: str,
    ) -> tuple[FamilyGraph, GraphNode, str]:
        """Resolve a logical tensor through sparse per-revision FamilyGraphs."""
        current: str | None = revision
        visited: set[str] = set()
        while current is not None:
            if current in visited:
                raise ValueError(f"Cycle detected while resolving tensor {logical_name!r}")
            visited.add(current)
            graph = self.load_family_graph(current)
            heads = graph.metadata.get("tensor_heads")
            if not isinstance(heads, dict):
                raise ValueError(f"Revision {current!r} has no tensor-head map")
            node_id = heads.get(logical_name)
            if node_id is not None:
                node = graph.nodes.get(str(node_id))
                if node is None or node.node_type != "tensor_ref":
                    raise ValueError(
                        f"Revision {current!r} has an invalid tensor head for {logical_name!r}"
                    )
                return graph, node, current
            if not bool(graph.metadata.get("inherit_existing", True)):
                break
            current = graph.parent_revision
        raise KeyError(
            f"Tensor {logical_name!r} is not present in revision lineage {revision!r}"
        )

    def _iter_tensor_refs(
        self,
        revision: str,
    ) -> Iterator[tuple[str, GraphNode, str]]:
        """Yield visible tensor heads while retaining only one FamilyGraph at a time."""
        seen: set[str] = set()
        for owner_revision in reversed(self.revision_chain(revision)):
            graph = self.load_family_graph(owner_revision)
            heads = graph.metadata.get("tensor_heads")
            if not isinstance(heads, dict):
                raise ValueError(f"Revision {owner_revision!r} has no tensor-head map")
            for logical_name, node_id in heads.items():
                logical_name = str(logical_name)
                if logical_name in seen:
                    continue
                node = graph.nodes.get(str(node_id))
                if node is None or node.node_type != "tensor_ref":
                    raise ValueError(
                        f"Revision {owner_revision!r} has an invalid tensor head"
                    )
                seen.add(logical_name)
                yield logical_name, node, owner_revision

    def iter_tensors(self, revision: str) -> Iterator[dict[str, Any]]:
        """Stream visible descriptors in newest-to-oldest lineage order."""
        for logical_name, node, owner_revision in self._iter_tensor_refs(revision):
            yield {
                "name": logical_name,
                "node_id": node.node_id,
                "owner_revision": owner_revision,
                "uri": str(node.spec["uri"]),
                "key": str(node.spec["key"]),
                "dtype": str(node.spec["dtype"]),
                "shape": list(node.spec["shape"]),
                "nbytes": (
                    math.prod(int(value) for value in node.spec["shape"])
                    * DTYPE_SIZES[str(node.spec["dtype"]).upper()]
                ),
                "sha256": node.spec.get("sha256"),
            }

    def list_tensors(self, revision: str) -> list[dict[str, Any]]:
        """Return a name-sorted list for explicit catalog/inspection consumers."""
        return sorted(
            self.iter_tensors(revision),
            key=lambda item: str(item["name"]),
        )


    def iter_tensor_chunks(
        self,
        logical_name: str,
        *,
        revision: str,
    ) -> Iterator[bytes]:
        """Stream a logical tensor from the immutable archive owning its head."""
        graph, node, _owner_revision = self._resolve_tensor_head(
            logical_name, revision
        )
        if str(node.spec["uri"]) != self._archive_name(str(node.spec["version"])):
            raise ValueError("FamilyGraph tensor URI does not match its owning revision")
        archive_path = self._resolve_archive_uri(str(node.spec["uri"]))
        with RFS2Reader(archive_path) as reader:
            tensor = reader.tensors.get(str(node.spec["key"]))
            if tensor is None:
                raise ValueError("FamilyGraph points to a missing RFS2 tensor")
            self._verify_tensor_descriptor(node, tensor)
            digest = hashlib.sha256()
            for chunk in reader.iter_tensor_chunks(str(node.spec["key"])):
                digest.update(chunk)
                yield chunk
            expected_sha = node.spec.get("sha256")
            if expected_sha is not None and digest.hexdigest() != expected_sha:
                raise ValueError(f"Tensor payload hash mismatch for {logical_name!r}")

    @staticmethod
    def _verify_tensor_descriptor(node: GraphNode, tensor: Mapping[str, Any]) -> None:
        if tensor.get("dtype") != node.spec.get("dtype"):
            raise ValueError(f"Tensor dtype mismatch for FamilyGraph node {node.node_id}")
        if tensor.get("shape") != node.spec.get("shape"):
            raise ValueError(f"Tensor shape mismatch for FamilyGraph node {node.node_id}")
        expected_sha = node.spec.get("sha256")
        if expected_sha is not None and tensor.get("raw_sha256") != expected_sha:
            raise ValueError(f"Tensor SHA-256 mismatch for FamilyGraph node {node.node_id}")

    def read_tensor(self, logical_name: str, *, revision: str) -> bytes:
        """Read a complete logical tensor; use iter_tensor_chunks for large tensors."""
        graph, node, _owner_revision = self._resolve_tensor_head(
            logical_name, revision
        )
        if str(node.spec["uri"]) != self._archive_name(str(node.spec["version"])):
            raise ValueError("FamilyGraph tensor URI does not match its owning revision")
        archive_path = self._resolve_archive_uri(str(node.spec["uri"]))
        with RFS2Reader(archive_path) as reader:
            tensor = reader.tensors.get(str(node.spec["key"]))
            if tensor is None:
                raise ValueError("FamilyGraph points to a missing RFS2 tensor")
            self._verify_tensor_descriptor(node, tensor)
            raw = reader.read_tensor(str(node.spec["key"]))
        expected_sha = node.spec.get("sha256")
        if expected_sha is not None and hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"Tensor payload hash mismatch for {logical_name!r}")
        return raw

    def verify_revision(self, revision: str) -> dict[str, Any]:
        """Verify one revision and its visible tensors without retaining the full lineage."""
        path = self._archive_path(revision)
        graph = self.load_family_graph(revision)
        with RFS2Reader(path) as reader:
            result = reader.verify_all()

        verified_archives = {path.resolve()}
        logical_tensor_count = 0
        for logical_name, node, _owner_revision in self._iter_tensor_refs(revision):
            logical_tensor_count += 1
            if str(node.spec["uri"]) != self._archive_name(str(node.spec["version"])):
                raise ValueError(
                    f"Tensor URI does not match owning revision: {logical_name!r}"
                )
            source_path = self._resolve_archive_uri(str(node.spec["uri"]))
            if source_path.resolve() not in verified_archives:
                with RFS2Reader(source_path) as reader:
                    reader.verify_all()
                verified_archives.add(source_path.resolve())
            with RFS2Reader(source_path) as reader:
                tensor = reader.tensors.get(str(node.spec["key"]))
                if tensor is None:
                    raise ValueError(f"Missing logical tensor {logical_name!r}")
                self._verify_tensor_descriptor(node, tensor)

        return {
            "ok": True,
            "family_id": self.family_id,
            "revision": revision,
            "archive": result,
            "logical_tensor_count": logical_tensor_count,
            "family_graph": graph.validate(),
        }

    def revision_chain(self, revision: str) -> list[str]:
        """Return the retained revision chain, oldest first.

        A compaction revision (inherit_existing=False) is a new storage root
        even though its parent_revision preserves historical provenance.
        """
        chain: list[str] = []
        seen: set[str] = set()
        current: str | None = revision
        while current is not None:
            if current in seen:
                raise ValueError(
                    f"Cycle detected in RFS2 revision lineage at {current!r}"
                )
            seen.add(current)
            graph = self.load_family_graph(current)
            chain.append(current)
            if not bool(graph.metadata.get("inherit_existing", True)):
                break
            current = graph.parent_revision
        chain.reverse()
        return chain

    def latest_revision(self) -> str:
        """Return the sole leaf revision using compact IDs, not retained graph objects."""
        archives = sorted(
            self.root.glob(f"hel-{self._family_file_key()}__rev-*.rfs2")
        )
        if not archives:
            raise FileNotFoundError(f"No RFS2 revisions found for family {self.family_id!r}")

        revisions: set[str] = set()
        parents: set[str] = set()
        required_parents: set[str] = set()
        for path in archives:
            graph = self._load_family_graph_from_path(path)
            if path.name != self._archive_name(graph.revision):
                raise ValueError(
                    f"RFS2 archive filename does not match embedded revision: {path.name}"
                )
            if graph.revision in revisions:
                raise ValueError(f"Duplicate RFS2 revision archive: {graph.revision}")
            revisions.add(graph.revision)
            if graph.parent_revision is not None:
                parents.add(graph.parent_revision)
                if bool(graph.metadata.get("inherit_existing", True)):
                    required_parents.add(graph.parent_revision)
            # Do not keep full FamilyGraph objects alive across iterations.
            del graph

        missing_parents = sorted(required_parents - revisions)
        if missing_parents:
            raise ValueError(
                "RFS2 revision lineage is missing required parent archives: "
                + ", ".join(missing_parents)
            )

        heads = sorted(revisions - parents.intersection(revisions))
        if len(heads) != 1:
            raise ValueError(
                "RFS2 family has multiple revision heads; select a candidate explicitly: "
                + ", ".join(heads)
            )
        return heads[0]
