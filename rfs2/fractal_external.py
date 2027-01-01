"""Native RFS2 external-memory fractal discovery (F2/F3).

This module uses RFS2-owned append-only index journals, open-addressed hash
slots and a checksummed blob spool. It does not use a general-purpose database.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .family import _xor_block
from .fractal_discovery import (
    DiscoveryConfig, FractalBlock, _affine_fit, _fingerprint,
    _hamming_similarity, _leaf_codec_estimate, _make_candidate,
    _make_projection_matrix, _quantized_residual_options, _raw_bytes,
    _reference_size, _sha256, _source_variants,
)
from .native_index import NativeBlobStore, NativeDiskIndex
from .recursive_family import _NP_DTYPE_BY_NAME
from .format import canonical_json_bytes


def _key_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _variant_key(variant_id: int) -> bytes:
    return b"V" + struct.pack(">Q", variant_id)


def _variant_id(raw: bytes) -> int:
    if len(raw) != 8:
        raise ValueError("Native F2 variant ID record has an invalid size")
    return struct.unpack(">Q", raw)[0]


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_variant(
    records: NativeDiskIndex,
    blobs: NativeBlobStore,
    variant_id: int,
) -> tuple[FractalBlock, np.ndarray, dict[str, Any]]:
    raw_meta = records.get(_variant_key(variant_id))
    if raw_meta is None:
        raise RuntimeError(f"Native F2 index lost variant {variant_id}")
    variant = json.loads(raw_meta)
    block_key = b"B" + str(variant["block_id"]).encode("utf-8")
    raw_block_meta = records.get(block_key)
    if raw_block_meta is None:
        raise RuntimeError(f"Native F2 index lost source block {variant['block_id']}")
    block_meta = json.loads(raw_block_meta)
    dtype_name = str(block_meta["dtype_name"])
    dtype = _NP_DTYPE_BY_NAME[dtype_name]
    base_raw = blobs.read(
        int(block_meta["raw_offset"]),
        expected_size=int(block_meta["raw_size"]),
        expected_sha256=str(block_meta["raw_sha256"]),
    )
    base_shape = tuple(int(dim) for dim in block_meta["shape"])
    base_values = np.frombuffer(base_raw, dtype=dtype).reshape(base_shape)
    source = FractalBlock(
        block_id=str(block_meta["block_id"]),
        values=base_values,
        object_id=str(block_meta["object_id"]),
        version_id=str(block_meta["version_id"]),
        tensor_name=str(block_meta["tensor_name"]),
        region=tuple(tuple(int(v) for v in pair) for pair in block_meta["region"]),
        group=str(block_meta["group_name"]),
        dtype_name=dtype_name,
    )
    variant_raw = blobs.read(
        int(variant["raw_offset"]),
        expected_size=int(variant["raw_size"]),
        expected_sha256=str(variant["raw_sha256"]),
    )
    variant_shape = tuple(int(dim) for dim in variant["shape"])
    variant_values = np.frombuffer(variant_raw, dtype=dtype).reshape(variant_shape)
    return source, variant_values, {
        "source_index": int(variant["source_index"]),
        "transform": str(variant["transform"]),
        "raw_sha256": str(variant["raw_sha256"]),
        "signature": (
            None if variant["signature_hex"] is None
            else int(variant["signature_hex"], 16)
        ),
    }


def _write_native_manifest(
    manifest_path: Path,
    files: list[tuple[str, Path]],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    entries = []
    for role, path in files:
        entries.append({
            "role": role,
            "name": path.name,
            "size": path.stat().st_size,
            "sha256": _hash_file(path),
        })
    manifest = {
        "format": "RFS2-NATIVE-FRACTAL-INDEX",
        "format_version": "1.0",
        "index_engine": "RFS2-native-open-addressed-hash-and-append-log-v2",
        "blob_engine": "RFS2-native-append-only-blob-store",
        "files": entries,
        "summary": dict(summary),
    }
    raw = canonical_json_bytes(manifest)
    temp_path = Path(str(manifest_path) + ".tmp")
    with temp_path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, manifest_path)
    return manifest


def _rewrite_native_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    raw = canonical_json_bytes(dict(manifest))
    temp_path = Path(str(path) + ".rewrite")
    with temp_path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def _native_distinct_count(index: NativeDiskIndex, prefix: bytes) -> int:
    # Statistics are stored as unique keys in the native journal. Count by
    # sequential scan so discovery does not retain an input-sized Python set.
    return sum(1 for key, _value in index.iter_records() if key.startswith(prefix))


def discover_fractal_patterns_external(
    blocks: Iterable[FractalBlock],
    config: DiscoveryConfig | None = None,
    *,
    index_path: str | os.PathLike[str] | None = None,
    native_index_initial_capacity: int = 1024,
) -> dict[str, Any]:
    """Run deterministic, bounded F2 discovery using native RFS2 disk indexes.

    Source bytes are written to a checksummed native blob spool. Exact digest,
    LSH bands, block descriptors and variant descriptors are stored in native
    append-only index journals with disk-resident open-addressed hash tables.
    Only the current target, one selected source variant and bounded candidate
    output/shortlists are retained in process memory.

    index_path, when supplied, names a native index manifest. Its neighboring
    sidecars are RFS2-owned .rfsidx/.log files and a .rfsblob file.
    """
    cfg = config or DiscoveryConfig()
    if (
        isinstance(native_index_initial_capacity, bool)
        or not isinstance(native_index_initial_capacity, int)
        or native_index_initial_capacity <= 0
    ):
        raise ValueError("native_index_initial_capacity must be a positive integer")

    temporary_directory: Path | None = None
    if index_path is None:
        temporary_directory = Path(tempfile.mkdtemp(prefix="rfs2-fractal-native-"))
        manifest_path = temporary_directory / "fractal-index.rfsidx"
    else:
        manifest_path = Path(index_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sidecars = {
        "records": Path(str(manifest_path) + ".records.rfsidx"),
        "exact": Path(str(manifest_path) + ".exact.rfsidx"),
        "lsh": Path(str(manifest_path) + ".lsh.rfsidx"),
        "summary": Path(str(manifest_path) + ".summary.rfsidx"),
        "blobs": Path(str(manifest_path) + ".blocks.rfsblob"),
    }
    all_paths = [manifest_path]
    for path in sidecars.values():
        all_paths.extend((path, Path(str(path) + ".log")))
    if any(path.exists() for path in all_paths):
        if temporary_directory is not None:
            shutil.rmtree(temporary_directory, ignore_errors=True)
        raise FileExistsError(f"Refusing to overwrite native RFS2 F2 index: {manifest_path}")

    records: NativeDiskIndex | None = None
    exact_index: NativeDiskIndex | None = None
    lsh_index: NativeDiskIndex | None = None
    summary_index: NativeDiskIndex | None = None
    blobs: NativeBlobStore | None = None
    iterator = iter(blocks)
    projections = _make_projection_matrix(cfg)
    mask = (1 << cfg.projection_bits) - 1
    band_mask = (1 << cfg.band_bits) - 1

    candidates: list[dict[str, Any]] = []
    total_input_bytes = 0
    block_count = 0
    input_truncated_reason: str | None = None
    search_truncated = False
    pair_evaluations = 0
    pair_raw_bytes = 0
    index_entries = 0
    exact_index_entries_scanned = 0
    exact_byte_matches = 0
    shortlist_entries_unique = 0
    lossless_count = 0
    controlled_loss_count = 0
    variant_count = 0
    stop_search = False

    try:
        records = NativeDiskIndex(
            sidecars["records"], initial_capacity=native_index_initial_capacity
        )
        exact_index = NativeDiskIndex(
            sidecars["exact"], initial_capacity=native_index_initial_capacity
        )
        lsh_index = NativeDiskIndex(
            sidecars["lsh"], initial_capacity=native_index_initial_capacity
        )
        summary_index = NativeDiskIndex(
            sidecars["summary"], initial_capacity=native_index_initial_capacity
        )
        blobs = NativeBlobStore(sidecars["blobs"])

        for target in iterator:
            if block_count >= cfg.max_blocks:
                input_truncated_reason = "max_blocks"
                search_truncated = True
                break
            if not isinstance(target, FractalBlock):
                raise TypeError("Discovery input items must be FractalBlock instances")
            raw_size = int(target.values.nbytes)
            if raw_size <= 0:
                raise ValueError(f"Empty block is not supported: {target.block_id}")
            if raw_size > cfg.max_block_bytes:
                raise ValueError(
                    f"Block {target.block_id} exceeds max_block_bytes={cfg.max_block_bytes}"
                )
            if total_input_bytes + raw_size > cfg.max_total_input_bytes:
                input_truncated_reason = "max_total_input_bytes"
                search_truncated = True
                break

            block_key = b"B" + target.block_id.encode("utf-8")
            if records.get(block_key) is not None:
                raise ValueError("block_id values must be unique within one discovery pass")

            target_index = block_count
            target_raw = _raw_bytes(target.values)
            target_shape = tuple(int(dim) for dim in target.values.shape)
            dtype_key = str(target.dtype_name)
            pool_key = "*" if cfg.cross_group_search else target.group
            target_digest = _sha256(target_raw)
            baseline_bytes, baseline_payload_bytes, baseline_descriptor_bytes = (
                _leaf_codec_estimate(
                    target_raw, target_shape, int(target.values.dtype.itemsize), cfg
                )
            )
            target_candidates_emitted = 0
            exact_match_keys: set[tuple[int, str]] = set()
            reference_cache: dict[str, int] = {}

            exact_key = _key_bytes([
                "exact", target.object_id, pool_key, dtype_key,
                list(target_shape), target_digest,
            ])
            exact_ids_raw = exact_index.get_all(
                exact_key, limit=cfg.max_bucket_entries_per_target + 1
            )
            exact_scan_bytes = max(0, cfg.max_pair_raw_bytes - pair_raw_bytes)
            exact_scan_by_bytes = exact_scan_bytes // max(1, 2 * len(target_raw))
            exact_scan_by_count = max(0, cfg.max_pair_evaluations - pair_evaluations)
            exact_scan_count = min(
                len(exact_ids_raw), cfg.max_bucket_entries_per_target,
                exact_scan_by_bytes, exact_scan_by_count,
            )
            if len(exact_ids_raw) > exact_scan_count:
                search_truncated = True
            pair_evaluations += exact_scan_count
            exact_index_entries_scanned += exact_scan_count
            pair_raw_bytes += exact_scan_count * 2 * len(target_raw)

            for encoded_id in exact_ids_raw[:exact_scan_count]:
                variant_id = _variant_id(encoded_id)
                source, source_values, variant_meta = _load_variant(
                    records, blobs, variant_id
                )
                variant_raw = _raw_bytes(source_values)
                if variant_raw != target_raw:
                    continue
                source_index = int(variant_meta["source_index"])
                transform = str(variant_meta["transform"])
                exact_byte_matches += 1
                exact_match_keys.add((source_index, transform))
                reference_bytes = reference_cache.get(source.block_id)
                if reference_bytes is None:
                    reference_bytes = _reference_size(source, cfg)
                    reference_cache[source.block_id] = reference_bytes
                candidate = _make_candidate(
                    target=target, source=source,
                    target_index=target_index, source_index=source_index,
                    transform=transform, mode="LOSSLESS_DOMAIN_REF",
                    baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=reference_bytes,
                    residual_payload_bytes=0, residual_metadata_bytes=0,
                    estimated_error={
                        "relative_l2": 0.0, "max_abs_error": 0.0,
                        "rmse": 0.0, "cosine_similarity": 1.0,
                    },
                    fingerprint_similarity=1.0, config=cfg, residual_format="none",
                )
                candidate["exact_byte_match"] = True
                candidate["raw_residual_bytes"] = 0
                candidate["residual_raw_sha256"] = None
                candidate["target_raw_sha256"] = target_digest
                candidate["source_variant_sha256"] = str(variant_meta["raw_sha256"])
                candidate["quality_gate"] = "BYTE_EXACT"
                candidate["quality_approved"] = True
                candidate["eligible_for_encoder"] = candidate["estimated_savings_bytes"] > 0
                if candidate["eligible_for_encoder"] or cfg.include_non_saving:
                    candidates.append(candidate)
                    lossless_count += 1
                    target_candidates_emitted += 1
                    if len(candidates) >= cfg.max_total_candidates:
                        search_truncated = True
                        stop_search = True
                        break
            if stop_search:
                block_count += 1
                total_input_bytes += raw_size
                break

            target_signature = _fingerprint(target.values, cfg, projections)
            shortlist: dict[tuple[int, str], tuple[int, float]] = {}
            bucket_entries_seen = 0
            if target_signature is not None:
                for band in range(cfg.lsh_bands):
                    band_value = (target_signature >> (band * cfg.band_bits)) & band_mask
                    remaining_bucket = cfg.max_bucket_entries_per_target - bucket_entries_seen
                    if remaining_bucket <= 0:
                        search_truncated = True
                        break
                    bucket_key = _key_bytes([
                        "lsh", band, band_value, target.object_id,
                        pool_key, dtype_key, list(target_shape),
                    ])
                    bucket_ids = lsh_index.get_all(
                        bucket_key, limit=remaining_bucket + 1
                    )
                    if len(bucket_ids) > remaining_bucket:
                        search_truncated = True
                        bucket_ids = bucket_ids[:remaining_bucket]
                    bucket_entries_seen += len(bucket_ids)
                    for encoded_id in bucket_ids:
                        variant_id = _variant_id(encoded_id)
                        raw_meta = records.get(_variant_key(variant_id))
                        if raw_meta is None:
                            raise RuntimeError(f"Native F2 variant {variant_id} is missing")
                        meta = json.loads(raw_meta)
                        signature_hex = meta.get("signature_hex")
                        if signature_hex is None:
                            continue
                        source_signature = int(signature_hex, 16)
                        similarity = max(
                            _hamming_similarity(
                                target_signature, source_signature, cfg.projection_bits
                            ),
                            _hamming_similarity(
                                (~target_signature) & mask,
                                source_signature, cfg.projection_bits,
                            ),
                        )
                        key = (int(meta["source_index"]), str(meta["transform"]))
                        old = shortlist.get(key)
                        if old is None or similarity > old[1]:
                            shortlist[key] = (variant_id, similarity)
            shortlist_entries_unique += len(shortlist)
            ranked = sorted(
                (
                    (key, value) for key, value in shortlist.items()
                    if key not in exact_match_keys
                ),
                key=lambda item: (-item[1][1], item[0][0], item[0][1]),
            )
            ranked = [
                item for item in ranked
                if item[1][1] >= cfg.min_fingerprint_similarity
            ]
            remaining_slots = cfg.max_candidates_per_target - target_candidates_emitted
            if len(ranked) > remaining_slots:
                search_truncated = True
                ranked = ranked[:remaining_slots]

            for (source_index, transform), (variant_id, similarity) in ranked:
                if len(candidates) >= cfg.max_total_candidates:
                    search_truncated = True
                    stop_search = True
                    break
                if target_candidates_emitted >= cfg.max_candidates_per_target:
                    search_truncated = True
                    break
                if pair_evaluations >= cfg.max_pair_evaluations:
                    search_truncated = True
                    break
                pair_bytes = 2 * len(target_raw)
                if pair_raw_bytes + pair_bytes > cfg.max_pair_raw_bytes:
                    search_truncated = True
                    break
                pair_evaluations += 1
                pair_raw_bytes += pair_bytes

                source, source_values, variant_meta = _load_variant(
                    records, blobs, variant_id
                )
                if tuple(source_values.shape) != target_shape or source.dtype_name != dtype_key:
                    continue
                source_raw = _raw_bytes(source_values)
                if source_raw == target_raw:
                    continue
                reference_bytes = reference_cache.get(source.block_id)
                if reference_bytes is None:
                    reference_bytes = _reference_size(source, cfg)
                    reference_cache[source.block_id] = reference_bytes
                xor_delta = _xor_block(np, source_raw, target_raw)
                _, xor_payload, xor_descriptor = _leaf_codec_estimate(
                    xor_delta, target_shape, int(target.values.dtype.itemsize), cfg
                )
                exact_candidate = _make_candidate(
                    target=target, source=source,
                    target_index=target_index, source_index=source_index,
                    transform=transform, mode="LOSSLESS_DOMAIN_REF",
                    baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=reference_bytes,
                    residual_payload_bytes=xor_payload,
                    residual_metadata_bytes=xor_descriptor,
                    estimated_error={
                        "relative_l2": 0.0, "max_abs_error": 0.0,
                        "rmse": 0.0, "cosine_similarity": 1.0,
                    },
                    fingerprint_similarity=similarity, config=cfg,
                    residual_format="exact_xor",
                )
                exact_candidate["exact_byte_match"] = False
                exact_candidate["raw_residual_bytes"] = len(xor_delta)
                exact_candidate["residual_raw_sha256"] = _sha256(xor_delta)
                exact_candidate["target_raw_sha256"] = target_digest
                exact_candidate["source_variant_sha256"] = variant_meta["raw_sha256"]
                exact_candidate["quality_gate"] = "BYTE_EXACT"
                exact_candidate["quality_approved"] = True
                exact_candidate["eligible_for_encoder"] = exact_candidate["estimated_savings_bytes"] > 0
                if exact_candidate["eligible_for_encoder"] or cfg.include_non_saving:
                    candidates.append(exact_candidate)
                    lossless_count += 1
                    target_candidates_emitted += 1

                if (
                    not cfg.allow_approximate
                    or target.values.dtype.kind != "f"
                    or target.values.nbytes > cfg.max_approximate_block_bytes
                    or source_values.nbytes > cfg.max_approximate_block_bytes
                ):
                    continue
                source_float = source_values.astype(np.float64, copy=False)
                target_float = target.values.astype(np.float64, copy=False)
                if not (np.isfinite(source_float).all() and np.isfinite(target_float).all()):
                    continue
                alpha, bias, residual = _affine_fit(source_values, target.values)
                if not (
                    math.isfinite(alpha) and math.isfinite(bias)
                    and np.isfinite(residual).all()
                ):
                    continue
                options = _quantized_residual_options(
                    residual, target.values, alpha, bias, source_values, cfg
                )
                for option in options:
                    if len(candidates) >= cfg.max_total_candidates:
                        search_truncated = True
                        stop_search = True
                        break
                    if target_candidates_emitted >= cfg.max_candidates_per_target:
                        search_truncated = True
                        break
                    candidate = _make_candidate(
                        target=target, source=source,
                        target_index=target_index, source_index=source_index,
                        transform=transform, mode="CONTROLLED_LOSS_AFFINE",
                        baseline_bytes=baseline_bytes,
                        baseline_payload_bytes=baseline_payload_bytes,
                        baseline_metadata_bytes=baseline_descriptor_bytes,
                        reference_bytes=reference_bytes,
                        residual_payload_bytes=int(option["payload_bytes"]),
                        residual_metadata_bytes=int(option["metadata_bytes"]),
                        estimated_error=option, fingerprint_similarity=similarity,
                        config=cfg, residual_format=str(option["residual_format"]),
                        alpha=alpha, bias=bias,
                        quantization_scale=option["quantization_scale"],
                        quality_gate=str(option["quality_gate"]),
                        quality_approved=bool(option["quality_approved"]),
                    )
                    candidate["exact_byte_match"] = False
                    candidate["target_raw_sha256"] = target_digest
                    candidate["source_variant_sha256"] = variant_meta["raw_sha256"]
                    candidate["raw_residual_bytes"] = int(option["raw_residual_bytes"])
                    candidate["residual_nonzero_count"] = int(option["residual_nonzero_count"])
                    candidate["residual_element_count"] = int(option["residual_element_count"])
                    candidate["residual_nonzero_fraction"] = float(option["residual_nonzero_fraction"])
                    candidate["estimated_sparse_coo_bytes"] = int(option["estimated_sparse_coo_bytes"])
                    candidate["error_budget"] = option["error_budget"]
                    if candidate["estimated_savings_bytes"] > 0 or cfg.include_non_saving:
                        candidates.append(candidate)
                        controlled_loss_count += 1
                        target_candidates_emitted += 1
            if stop_search:
                block_count += 1
                total_input_bytes += raw_size
                break

            prepared: list[tuple[str, tuple[int, ...], str, bytes, int | None]] = []
            seen_variants: set[tuple[tuple[int, ...], str]] = set()
            for transform_name, values in _source_variants(target, cfg.allow_transpose):
                variant_shape = tuple(int(dim) for dim in values.shape)
                variant_raw = _raw_bytes(values)
                variant_digest = _sha256(variant_raw)
                variant_key = (variant_shape, variant_digest)
                if variant_key in seen_variants:
                    continue
                seen_variants.add(variant_key)
                signature = _fingerprint(values, cfg, projections)
                prepared.append((
                    transform_name, variant_shape, variant_digest,
                    variant_raw, signature,
                ))
            required_entries = sum(
                1 + (2 * cfg.lsh_bands if item[4] is not None else 0)
                for item in prepared
            )

            block_raw_offset, block_raw_size, block_raw_sha256 = blobs.append(target_raw)
            block_meta = {
                "block_id": target.block_id,
                "object_id": target.object_id,
                "version_id": target.version_id,
                "tensor_name": target.tensor_name,
                "region": [list(pair) for pair in target.region],
                "group_name": target.group,
                "dtype_name": dtype_key,
                "shape": list(target_shape),
                "raw_offset": block_raw_offset,
                "raw_size": block_raw_size,
                "raw_sha256": block_raw_sha256,
                "source_index": target_index,
            }
            records.put(block_key, canonical_json_bytes(block_meta), allow_multiple=False)
            summary_index.put(b"O" + target.object_id.encode("utf-8"), b"", allow_multiple=False)
            summary_index.put(b"V" + target.version_id.encode("utf-8"), b"", allow_multiple=False)
            summary_index.put(b"T" + _key_bytes([target.object_id, target.version_id, target.tensor_name]), b"", allow_multiple=False)
            summary_index.put(b"G" + _key_bytes([target.object_id, target.group]), b"", allow_multiple=False)

            block_count += 1
            total_input_bytes += raw_size
            if index_entries + required_entries > cfg.max_index_entries:
                search_truncated = True
                stop_search = True
                break

            for transform_name, variant_shape, variant_digest, variant_raw, signature in prepared:
                if variant_raw == target_raw:
                    variant_raw_offset = block_raw_offset
                    variant_raw_size = block_raw_size
                    variant_blob_sha256 = block_raw_sha256
                else:
                    variant_raw_offset, variant_raw_size, variant_blob_sha256 = blobs.append(variant_raw)
                variant_meta = {
                    "variant_id": variant_count,
                    "source_index": target_index,
                    "block_id": target.block_id,
                    "transform": transform_name,
                    "shape": list(variant_shape),
                    "raw_offset": variant_raw_offset,
                    "raw_size": variant_raw_size,
                    "raw_sha256": variant_blob_sha256,
                    "signature_hex": None if signature is None else format(signature, "x"),
                }
                records.put(
                    _variant_key(variant_count),
                    canonical_json_bytes(variant_meta),
                    allow_multiple=False,
                )
                variant_value = struct.pack(">Q", variant_count)
                exact_index.put(
                    _key_bytes([
                        "exact", target.object_id, pool_key, dtype_key,
                        list(variant_shape), variant_digest,
                    ]),
                    variant_value,
                    allow_multiple=True,
                )
                index_entries += 1
                if signature is not None:
                    for signed in (signature, (~signature) & mask):
                        for band in range(cfg.lsh_bands):
                            band_value = (signed >> (band * cfg.band_bits)) & band_mask
                            lsh_index.put(
                                _key_bytes([
                                    "lsh", band, band_value, target.object_id,
                                    pool_key, dtype_key, list(variant_shape),
                                ]),
                                variant_value,
                                allow_multiple=True,
                            )
                            index_entries += 1
                variant_count += 1

        candidates.sort(
            key=lambda item: (
                item["target"]["block_id"],
                not item["eligible_for_encoder"],
                item["candidate_estimated_bytes"],
                item["relative_l2_error"],
                -item["estimated_savings_bytes"],
                item["source_order"],
            )
        )
        counts_by_mode: dict[str, int] = {}
        eligible_count = 0
        for item in candidates:
            counts_by_mode[item["mode"]] = counts_by_mode.get(item["mode"], 0) + 1
            eligible_count += int(item["eligible_for_encoder"])

        for index in (records, exact_index, lsh_index, summary_index):
            index.verify()
        blobs.sync()
        sidecar_files = [
            ("records_table", sidecars["records"]),
            ("records_journal", Path(str(sidecars["records"]) + ".log")),
            ("exact_table", sidecars["exact"]),
            ("exact_journal", Path(str(sidecars["exact"]) + ".log")),
            ("lsh_table", sidecars["lsh"]),
            ("lsh_journal", Path(str(sidecars["lsh"]) + ".log")),
            ("summary_table", sidecars["summary"]),
            ("summary_journal", Path(str(sidecars["summary"]) + ".log")),
            ("blob_store", sidecars["blobs"]),
        ]
        index_summary = {
            "block_count": block_count,
            "variant_count": variant_count,
            "index_entries": index_entries,
            "input_bytes": total_input_bytes,
            "object_count": _native_distinct_count(summary_index, b"O"),
            "version_count": _native_distinct_count(summary_index, b"V"),
            "tensor_count": _native_distinct_count(summary_index, b"T"),
            "group_count": _native_distinct_count(summary_index, b"G"),
        }
        native_manifest = _write_native_manifest(
            manifest_path, sidecar_files, index_summary
        )
        external_index_bytes = (
            sum(path.stat().st_size for _, path in sidecar_files)
            + manifest_path.stat().st_size
        )
        summary = {
            **index_summary,
            "total_input_raw_bytes": total_input_bytes,
            "retained_input_bytes_upper_bound": 0,
            "max_source_blocks_retained_in_memory": 1,
            "max_input_block_bytes": cfg.max_block_bytes,
            "input_truncated": input_truncated_reason is not None,
            "input_truncated_reason": input_truncated_reason,
            "candidate_count": len(candidates),
            "eligible_candidate_count": eligible_count,
            "lossless_candidate_count": lossless_count,
            "controlled_loss_candidate_count": controlled_loss_count,
            "max_index_entries": cfg.max_index_entries,
            "exact_index_entries_scanned": exact_index_entries_scanned,
            "exact_byte_matches": exact_byte_matches,
            "shortlist_entries_unique": shortlist_entries_unique,
            "pair_evaluations": pair_evaluations,
            "pair_raw_bytes_processed_estimate": pair_raw_bytes,
            "search_truncated": search_truncated,
            "candidate_counts_by_mode": counts_by_mode,
            "external_index_bytes": external_index_bytes,
            "external_index_path": str(manifest_path) if temporary_directory is None else None,
            "native_index_engine": "RFS2-native-open-addressed-hash-and-append-log-v2",
            "native_blob_engine": "RFS2-native-append-only-blob-store",
        }
        return {
            "format": "RFS2-FRACTAL-DISCOVERY",
            "version": 1,
            "status": "ANALYSIS_ONLY",
            "candidate_generation": "rfs2_native_external_exact_digest_plus_simhash_lsh",
            "source_order_policy": (
                "Only earlier input blocks may be sources; source order is persisted "
                "in the native RFS2 index and every candidate edge is acyclic."
            ),
            "config": {
                "max_blocks": cfg.max_blocks,
                "max_block_bytes": cfg.max_block_bytes,
                "max_total_input_bytes": cfg.max_total_input_bytes,
                "max_approximate_block_bytes": cfg.max_approximate_block_bytes,
                "fingerprint_samples": cfg.fingerprint_samples,
                "projection_bits": cfg.projection_bits,
                "lsh_bands": cfg.lsh_bands,
                "band_bits": cfg.band_bits,
                "min_fingerprint_similarity": cfg.min_fingerprint_similarity,
                "max_candidates_per_target": cfg.max_candidates_per_target,
                "max_total_candidates": cfg.max_total_candidates,
                "max_bucket_entries_per_target": cfg.max_bucket_entries_per_target,
                "max_index_entries": cfg.max_index_entries,
                "max_pair_evaluations": cfg.max_pair_evaluations,
                "max_pair_raw_bytes": cfg.max_pair_raw_bytes,
                "max_relative_l2": cfg.max_relative_l2,
                "compression_level": cfg.compression_level,
                "allow_transpose": cfg.allow_transpose,
                "allow_approximate": cfg.allow_approximate,
                "include_non_saving": cfg.include_non_saving,
                "cross_group_search": cfg.cross_group_search,
                "seed": cfg.seed,
                "native_index_initial_capacity": native_index_initial_capacity,
            },
            "summary": summary,
            "candidates": candidates,
            "native_index_manifest": native_manifest if temporary_directory is None else None,
            "limitations": [
                "Source block bytes, exact digest index and LSH buckets use RFS2-owned binary journals and hash tables; no external database engine is used.",
                "Only the current target and one source variant at a time are materialized; candidate output remains bounded in memory by max_total_candidates.",
                "Native hash tables and append-only blob records are checksum-validated; their temporary files are scratch structures, not part of an RFS2 archive.",
                "SimHash/LSH and configured bucket/probe limits may omit similar source candidates.",
                "Controlled-loss candidates remain diagnostics only and are not eligible for the RFSRF2 exact writer.",
                "The full RFSRF2 archive builder still needs a streaming block-to-node pipeline; this discoverer alone does not make the entire archive build out-of-core.",
                "Discovery suggestions are analysis output and must be revalidated by an exact encoder.",
            ],
        }
    finally:
        close_iterator = getattr(iterator, "close", None)
        if callable(close_iterator):
            close_iterator()
        for index in (records, exact_index, lsh_index, summary_index):
            if index is not None:
                index.close(remove=temporary_directory is not None)
        if blobs is not None:
            blobs.close(remove=temporary_directory is not None)
        if temporary_directory is not None:
            shutil.rmtree(temporary_directory, ignore_errors=True)


def verify_native_fractal_index(
    manifest_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify a persisted native F2 index bundle and recover its hash tables."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_bytes())
    if manifest.get("format") != "RFS2-NATIVE-FRACTAL-INDEX" or manifest.get("format_version") != "1.0":
        raise ValueError("Unsupported native RFS2 F2 index manifest")
    verified_files = []
    index_reports = []
    blob_report = None
    recovered_tables: list[str] = []
    recovered_journals: list[str] = []
    manifest_changed = False
    for item in manifest.get("files", []):
        file_path = path.parent / item["name"]
        if not file_path.is_file():
            raise ValueError(f"Native RFS2 F2 index file is missing: {item['name']}")
        if item["role"].endswith("_table"):
            # Hash slots are a rebuildable acceleration structure. The
            # append-only journal is authoritative, so rebuild the table first
            # and then update its manifest digest if recovery changed it.
            before_size = file_path.stat().st_size
            before_sha = _hash_file(file_path)
            needs_recovery = before_size != item["size"] or before_sha != item["sha256"]
            journal_role = item["role"].removesuffix("_table") + "_journal"
            journal_item = next(
                (entry for entry in manifest.get("files", [])
                 if entry.get("role") == journal_role),
                None,
            )
            journal_path = (
                path.parent / journal_item["name"]
                if journal_item is not None else None
            )
            before_journal_size = (
                journal_path.stat().st_size if journal_path is not None else None
            )
            before_journal_sha = (
                _hash_file(journal_path) if journal_path is not None else None
            )
            index = NativeDiskIndex(file_path, create=False)
            try:
                report = index.verify()
            finally:
                index.close()
            recovered_size = file_path.stat().st_size
            recovered_sha = _hash_file(file_path)
            if needs_recovery:
                recovered_tables.append(item["name"])
            if recovered_size != item["size"] or recovered_sha != item["sha256"]:
                item["size"] = recovered_size
                item["sha256"] = recovered_sha
                manifest_changed = True
            if journal_item is not None and journal_path is not None:
                journal_size = journal_path.stat().st_size
                journal_sha = _hash_file(journal_path)
                if (
                    journal_size != before_journal_size
                    or journal_sha != before_journal_sha
                ):
                    recovered_journals.append(journal_item["name"])
                if (
                    journal_size != journal_item["size"]
                    or journal_sha != journal_item["sha256"]
                ):
                    journal_item["size"] = journal_size
                    journal_item["sha256"] = journal_sha
                    manifest_changed = True
            index_reports.append(report)
        else:
            if file_path.stat().st_size != item["size"]:
                raise ValueError(f"Native RFS2 F2 index file size mismatch: {item['name']}")
            if _hash_file(file_path) != item["sha256"]:
                raise ValueError(f"Native RFS2 F2 index SHA-256 mismatch: {item['name']}")
            if item["role"] == "blob_store":
                blob_store = NativeBlobStore(file_path, create=False)
                try:
                    blob_report = blob_store.verify()
                finally:
                    blob_store.close()
        verified_files.append(item["name"])
    if manifest_changed:
        _rewrite_native_manifest(path, manifest)
    return {
        "ok": True,
        "format": manifest["format"],
        "version": manifest["format_version"],
        "verified_files": verified_files,
        "indexes": index_reports,
        "blob_store": blob_report,
        "recovered_hash_tables": recovered_tables,
        "recovered_journals": recovered_journals,
        "manifest_updated": manifest_changed,
        "summary": manifest.get("summary", {}),
    }


__all__ = [
    "discover_fractal_patterns_external",
    "verify_native_fractal_index",
]
