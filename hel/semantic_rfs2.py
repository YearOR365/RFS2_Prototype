"""RFS2 adapter for versioned HEL semantic graph snapshots.

The archive stores an opaque U8 JSON tensor. RFS2 validates bytes and integrity;
HEL code validates and interprets the semantic graph schema.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer

from hel.semantic_memory import (
    GRAPH_FORMAT,
    GRAPH_SCHEMA_VERSION,
    SemanticGraph,
    deserialize_graph,
    serialize_graph,
    validate_graph,
)

SEMANTIC_GRAPH_TENSOR = "hel.semantic.graph.json"


def save_semantic_graph(path: str | Path, graph: SemanticGraph) -> Path:
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("Semantic graph destination must not be a symlink")
    validate_graph(graph)
    payload = serialize_graph(graph)
    digest = hashlib.sha256(payload).hexdigest()
    model_metadata = {
        "artifact_type": "HEL_SEMANTIC_GRAPH_SNAPSHOT",
        "semantic_graph": {
            "format": GRAPH_FORMAT,
            "schema_version": GRAPH_SCHEMA_VERSION,
            "graph_id": graph.graph_id,
            "revision": graph.revision,
            "payload_tensor": SEMANTIC_GRAPH_TENSOR,
            "payload_sha256": digest,
            "storage_contract": "opaque RFS2 U8 tensor; semantic interpretation belongs to HEL",
        },
    }
    with RFS2Writer(
        destination,
        model_metadata=model_metadata,
        max_chunk_bytes=1024 * 1024,
        deflate_level=1,
    ) as writer:
        writer.add_tensor(
            SEMANTIC_GRAPH_TENSOR,
            payload,
            dtype="U8",
            shape=(len(payload),),
            codec="deflate",
            metadata={
                "logical_format": GRAPH_FORMAT,
                "schema_version": GRAPH_SCHEMA_VERSION,
                "payload_sha256": digest,
            },
        )
        writer.finalize()
    return destination


def load_semantic_graph(path: str | Path) -> SemanticGraph:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Semantic graph source must be a regular, non-symlink file")
    with RFS2Reader(source) as reader:
        reader.verify_integrity()
        model_metadata = reader.manifest.get("model", {})
        artifact = model_metadata.get("semantic_graph") if isinstance(model_metadata, dict) else None
        if not isinstance(artifact, dict):
            raise ValueError("RFS2 file does not contain HEL semantic graph metadata")
        if artifact.get("format") != GRAPH_FORMAT:
            raise ValueError("Unsupported HEL semantic graph format in RFS2 metadata")
        if artifact.get("schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError("Unsupported HEL semantic graph schema version in RFS2 metadata")
        if artifact.get("payload_tensor") != SEMANTIC_GRAPH_TENSOR:
            raise ValueError("Unexpected HEL semantic graph payload tensor name")
        if set(reader.tensors) != {SEMANTIC_GRAPH_TENSOR}:
            raise ValueError("Semantic graph snapshot must contain exactly one graph tensor")

        payload = reader.read_tensor(SEMANTIC_GRAPH_TENSOR)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != artifact.get("payload_sha256"):
            raise ValueError("Semantic graph payload digest mismatch")
        tensor_metadata = reader.tensors[SEMANTIC_GRAPH_TENSOR].get("metadata", {})
        if tensor_metadata.get("payload_sha256") != digest:
            raise ValueError("Semantic graph tensor metadata digest mismatch")
        graph = deserialize_graph(payload)
        if graph.graph_id != artifact.get("graph_id") or graph.revision != artifact.get("revision"):
            raise ValueError("Semantic graph payload identity differs from RFS2 manifest")
        return graph
