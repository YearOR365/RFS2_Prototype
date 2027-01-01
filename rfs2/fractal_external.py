"""SQLite-backed external-memory F2 pattern discovery.

Source block bytes and exact/LSH indexes live on disk. Only the current target,
one selected source variant and the bounded candidate output are held in RAM.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .family import _xor_block
from .fractal_discovery import (
    DiscoveryConfig, FractalBlock, _affine_fit, _fingerprint,
    _hamming_similarity, _leaf_codec_estimate, _make_candidate,
    _make_projection_matrix, _quantized_residual_options, _reference_size,
    _raw_bytes, _sha256, _source_variants,
)
from .recursive_family import _NP_DTYPE_BY_NAME


def _shape_key(shape: tuple[int, ...]) -> str:
    return json.dumps(list(shape), separators=(",", ":"))


def _load_variant(connection: sqlite3.Connection, variant_id: int):
    row = connection.execute(
        """
        SELECT v.source_index, v.block_id, v.object_id, v.shape_json,
               v.raw_sha256, v.transform, v.raw_blob, v.signature_hex,
               b.version_id, b.tensor_name, b.region_json, b.group_name,
               b.dtype_name, b.shape_json, b.raw_blob
        FROM variants AS v JOIN blocks AS b ON b.block_id = v.block_id
        WHERE v.id = ?
        """,
        (variant_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"External discovery index lost variant {variant_id}")
    (
        source_index, block_id, object_id, variant_shape_json, digest,
        transform, variant_raw, signature_hex, version_id, tensor_name,
        region_json, group_name, dtype_name, base_shape_json, base_raw,
    ) = row
    dtype = _NP_DTYPE_BY_NAME[dtype_name]
    base_shape = tuple(json.loads(base_shape_json))
    base_values = np.frombuffer(base_raw, dtype=dtype).reshape(base_shape)
    source = FractalBlock(
        block_id=block_id, values=base_values, object_id=object_id,
        version_id=version_id, tensor_name=tensor_name,
        region=tuple(tuple(pair) for pair in json.loads(region_json)),
        group=group_name, dtype_name=dtype_name,
    )
    variant_shape = tuple(json.loads(variant_shape_json))
    variant_values = np.frombuffer(variant_raw, dtype=dtype).reshape(variant_shape)
    return source, variant_values, {
        "source_index": int(source_index),
        "transform": transform,
        "raw_sha256": digest,
        "signature": None if signature_hex is None else int(signature_hex, 16),
    }


def discover_fractal_patterns_external(
    blocks: Iterable[FractalBlock],
    config: DiscoveryConfig | None = None,
    *,
    index_path: str | os.PathLike[str] | None = None,
    sqlite_cache_kib: int = 32 * 1024,
) -> dict[str, Any]:
    """Run deterministic, bounded F2 discovery with a disk-backed source index.

    This mirrors the in-memory algorithm's exact-digest and SimHash/LSH search.
    Source order is strict: the current target is not indexed until its own
    candidate search is complete. Controlled-loss probes remain diagnostics.
    """
    cfg = config or DiscoveryConfig()
    if isinstance(sqlite_cache_kib, bool) or not isinstance(sqlite_cache_kib, int) or sqlite_cache_kib <= 0:
        raise ValueError("sqlite_cache_kib must be a positive integer")

    temporary_index = index_path is None
    if temporary_index:
        fd, path_text = tempfile.mkstemp(prefix="rfs2-fractal-index-", suffix=".sqlite")
        os.close(fd)
        database_path = Path(path_text)
    else:
        database_path = Path(index_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        if database_path.exists():
            raise FileExistsError(f"Refusing to overwrite external index: {database_path}")

    connection = None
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
    stop_search = False

    try:
        connection = sqlite3.connect(str(database_path))
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute(f"PRAGMA cache_size=-{sqlite_cache_kib}")
        connection.execute("PRAGMA mmap_size=0")
        connection.executescript(
            """
            CREATE TABLE blocks (
                source_index INTEGER NOT NULL,
                block_id TEXT PRIMARY KEY,
                object_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                tensor_name TEXT NOT NULL,
                region_json TEXT NOT NULL,
                group_name TEXT NOT NULL,
                dtype_name TEXT NOT NULL,
                shape_json TEXT NOT NULL,
                raw_blob BLOB NOT NULL
            );
            CREATE TABLE variants (
                id INTEGER PRIMARY KEY,
                source_index INTEGER NOT NULL,
                block_id TEXT NOT NULL,
                object_id TEXT NOT NULL,
                pool_key TEXT NOT NULL,
                dtype_key TEXT NOT NULL,
                shape_json TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL,
                transform TEXT NOT NULL,
                raw_blob BLOB NOT NULL,
                signature_hex TEXT
            );
            CREATE TABLE lsh (
                variant_id INTEGER NOT NULL,
                band INTEGER NOT NULL,
                band_value INTEGER NOT NULL,
                PRIMARY KEY (variant_id, band, band_value)
            );
            CREATE INDEX exact_variant_lookup
                ON variants(object_id, pool_key, dtype_key, shape_json,
                            raw_sha256, source_index, transform);
            CREATE INDEX lsh_bucket_lookup ON lsh(band, band_value, variant_id);
            """
        )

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
            if connection.execute(
                "SELECT 1 FROM blocks WHERE block_id = ?", (target.block_id,)
            ).fetchone():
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

            exact_rows = connection.execute(
                """
                SELECT id, source_index, transform, raw_sha256
                FROM variants
                WHERE object_id = ? AND pool_key = ? AND dtype_key = ?
                  AND shape_json = ? AND raw_sha256 = ?
                ORDER BY source_index, transform
                LIMIT ?
                """,
                (
                    target.object_id, pool_key, dtype_key, _shape_key(target_shape),
                    target_digest, cfg.max_bucket_entries_per_target + 1,
                ),
            ).fetchall()
            remaining_bytes = max(0, cfg.max_pair_raw_bytes - pair_raw_bytes)
            exact_by_bytes = remaining_bytes // max(1, 2 * len(target_raw))
            exact_by_count = max(0, cfg.max_pair_evaluations - pair_evaluations)
            exact_scan_count = min(
                len(exact_rows), cfg.max_bucket_entries_per_target,
                exact_by_bytes, exact_by_count,
            )
            if len(exact_rows) > exact_scan_count:
                search_truncated = True
            pair_evaluations += exact_scan_count
            exact_index_entries_scanned += exact_scan_count
            pair_raw_bytes += exact_scan_count * 2 * len(target_raw)

            for variant_id, source_index, transform, variant_digest in exact_rows[:exact_scan_count]:
                source, source_values, _meta = _load_variant(connection, int(variant_id))
                if _raw_bytes(source_values) != target_raw:
                    continue
                exact_byte_matches += 1
                exact_match_keys.add((int(source_index), str(transform)))
                ref_size = reference_cache.get(source.block_id)
                if ref_size is None:
                    ref_size = _reference_size(source, cfg)
                    reference_cache[source.block_id] = ref_size
                candidate = _make_candidate(
                    target=target, source=source, target_index=target_index,
                    source_index=int(source_index), transform=str(transform),
                    mode="LOSSLESS_DOMAIN_REF", baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=ref_size, residual_payload_bytes=0,
                    residual_metadata_bytes=0,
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
                candidate["source_variant_sha256"] = str(variant_digest)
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

            signature = _fingerprint(target.values, cfg, projections)
            shortlist: dict[tuple[int, str], tuple[int, float]] = {}
            bucket_entries_seen = 0
            if signature is not None:
                for band in range(cfg.lsh_bands):
                    shift = band * cfg.band_bits
                    band_value = (signature >> shift) & band_mask
                    remaining_bucket = cfg.max_bucket_entries_per_target - bucket_entries_seen
                    if remaining_bucket <= 0:
                        search_truncated = True
                        break
                    rows = connection.execute(
                        """
                        SELECT v.id, v.source_index, v.transform, v.signature_hex
                        FROM lsh AS l JOIN variants AS v ON v.id = l.variant_id
                        WHERE l.band = ? AND l.band_value = ?
                          AND v.object_id = ? AND v.pool_key = ?
                          AND v.dtype_key = ? AND v.shape_json = ?
                        ORDER BY v.source_index, v.transform
                        LIMIT ?
                        """,
                        (
                            band, band_value, target.object_id, pool_key, dtype_key,
                            _shape_key(target_shape), remaining_bucket + 1,
                        ),
                    ).fetchall()
                    if len(rows) > remaining_bucket:
                        search_truncated = True
                        rows = rows[:remaining_bucket]
                    bucket_entries_seen += len(rows)
                    for variant_id, source_index, transform, signature_hex in rows:
                        if signature_hex is None:
                            continue
                        source_signature = int(signature_hex, 16)
                        similarity = max(
                            _hamming_similarity(signature, source_signature, cfg.projection_bits),
                            _hamming_similarity((~signature) & mask, source_signature, cfg.projection_bits),
                        )
                        key = (int(source_index), str(transform))
                        old = shortlist.get(key)
                        if old is None or similarity > old[1]:
                            shortlist[key] = (int(variant_id), similarity)
                    if search_truncated and bucket_entries_seen >= cfg.max_bucket_entries_per_target:
                        break

            shortlist_entries_unique += len(shortlist)
            ranked = sorted(
                ((key, value) for key, value in shortlist.items() if key not in exact_match_keys),
                key=lambda item: (-item[1][1], item[0][0], item[0][1]),
            )
            ranked = [item for item in ranked if item[1][1] >= cfg.min_fingerprint_similarity]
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

                source, source_values, variant_meta = _load_variant(connection, variant_id)
                if tuple(source_values.shape) != target_shape or source.dtype_name != dtype_key:
                    continue
                source_raw = _raw_bytes(source_values)
                if source_raw == target_raw:
                    continue
                ref_size = reference_cache.get(source.block_id)
                if ref_size is None:
                    ref_size = _reference_size(source, cfg)
                    reference_cache[source.block_id] = ref_size
                xor_delta = _xor_block(np, source_raw, target_raw)
                _, xor_payload, xor_descriptor = _leaf_codec_estimate(
                    xor_delta, target_shape, int(target.values.dtype.itemsize), cfg
                )
                exact_candidate = _make_candidate(
                    target=target, source=source, target_index=target_index,
                    source_index=source_index, transform=transform,
                    mode="LOSSLESS_DOMAIN_REF", baseline_bytes=baseline_bytes,
                    baseline_payload_bytes=baseline_payload_bytes,
                    baseline_metadata_bytes=baseline_descriptor_bytes,
                    reference_bytes=ref_size, residual_payload_bytes=xor_payload,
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
                if not (np.isfinite(source_values).all() and np.isfinite(target.values).all()):
                    continue
                alpha, bias, residual = _affine_fit(source_values, target.values)
                if not (math.isfinite(alpha) and math.isfinite(bias) and np.isfinite(residual).all()):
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
                        target=target, source=source, target_index=target_index,
                        source_index=source_index, transform=transform,
                        mode="CONTROLLED_LOSS_AFFINE", baseline_bytes=baseline_bytes,
                        baseline_payload_bytes=baseline_payload_bytes,
                        baseline_metadata_bytes=baseline_descriptor_bytes,
                        reference_bytes=ref_size,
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

            prepared = []
            seen_variants: set[tuple[tuple[int, ...], str]] = set()
            for transform_name, values in _source_variants(target, cfg.allow_transpose):
                variant_shape = tuple(int(dim) for dim in values.shape)
                variant_raw = _raw_bytes(values)
                variant_digest = _sha256(variant_raw)
                key = (variant_shape, variant_digest)
                if key in seen_variants:
                    continue
                seen_variants.add(key)
                variant_signature = _fingerprint(values, cfg, projections)
                prepared.append((transform_name, variant_shape, variant_digest, variant_raw, variant_signature))
            required_entries = sum(
                1 + (2 * cfg.lsh_bands if item[4] is not None else 0)
                for item in prepared
            )

            connection.execute(
                """
                INSERT INTO blocks(
                    source_index, block_id, object_id, version_id, tensor_name,
                    region_json, group_name, dtype_name, shape_json, raw_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_index, target.block_id, target.object_id, target.version_id,
                    target.tensor_name,
                    json.dumps([list(pair) for pair in target.region], separators=(",", ":")),
                    target.group, str(target.dtype_name), _shape_key(target_shape),
                    sqlite3.Binary(target_raw),
                ),
            )
            block_count += 1
            total_input_bytes += raw_size
            if index_entries + required_entries > cfg.max_index_entries:
                search_truncated = True
                stop_search = True
                break

            for transform_name, variant_shape, digest, variant_raw, variant_signature in prepared:
                cursor = connection.execute(
                    """
                    INSERT INTO variants(
                        source_index, block_id, object_id, pool_key, dtype_key,
                        shape_json, raw_sha256, transform, raw_blob, signature_hex
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_index, target.block_id, target.object_id, pool_key,
                        dtype_key, _shape_key(variant_shape), digest, transform_name,
                        sqlite3.Binary(variant_raw),
                        None if variant_signature is None else format(variant_signature, "x"),
                    ),
                )
                variant_id = int(cursor.lastrowid)
                index_entries += 1
                if variant_signature is not None:
                    for signed in (variant_signature, (~variant_signature) & mask):
                        for band in range(cfg.lsh_bands):
                            band_value = (signed >> (band * cfg.band_bits)) & band_mask
                            connection.execute(
                                "INSERT OR IGNORE INTO lsh(variant_id, band, band_value) VALUES (?, ?, ?)",
                                (variant_id, band, band_value),
                            )
                            index_entries += 1
            if block_count % 64 == 0:
                connection.commit()

        connection.commit()
        candidates.sort(
            key=lambda item: (
                item["target"]["block_id"], not item["eligible_for_encoder"],
                item["candidate_estimated_bytes"], item["relative_l2_error"],
                -item["estimated_savings_bytes"], item["source_order"],
            )
        )
        counts_by_mode: dict[str, int] = {}
        eligible_count = 0
        for item in candidates:
            counts_by_mode[item["mode"]] = counts_by_mode.get(item["mode"], 0) + 1
            eligible_count += int(item["eligible_for_encoder"])
        distinct = connection.execute(
            """
            SELECT COUNT(DISTINCT object_id), COUNT(DISTINCT version_id),
                   COUNT(DISTINCT tensor_name || char(1) || object_id || char(1) || version_id),
                   COUNT(DISTINCT object_id || char(1) || group_name)
            FROM blocks
            """
        ).fetchone()
        index_bytes = database_path.stat().st_size
        return {
            "format": "RFS2-FRACTAL-DISCOVERY",
            "version": 1,
            "status": "ANALYSIS_ONLY",
            "candidate_generation": "sqlite_external_exact_digest_plus_simhash_lsh",
            "source_order_policy": (
                "Only earlier input blocks may be sources; source order is persisted "
                "in the external index and every candidate edge is acyclic."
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
                "sqlite_cache_kib": sqlite_cache_kib,
            },
            "summary": {
                "block_count": block_count,
                "object_count": int(distinct[0] or 0),
                "version_count": int(distinct[1] or 0),
                "tensor_count": int(distinct[2] or 0),
                "group_count": int(distinct[3] or 0),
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
                "index_entries": index_entries,
                "max_index_entries": cfg.max_index_entries,
                "exact_index_entries_scanned": exact_index_entries_scanned,
                "exact_byte_matches": exact_byte_matches,
                "shortlist_entries_unique": shortlist_entries_unique,
                "pair_evaluations": pair_evaluations,
                "pair_raw_bytes_processed_estimate": pair_raw_bytes,
                "search_truncated": search_truncated,
                "candidate_counts_by_mode": counts_by_mode,
                "external_index_bytes": index_bytes,
                "external_index_path": str(database_path) if not temporary_index else None,
            },
            "candidates": candidates,
            "limitations": [
                "Source block bytes, exact digest index and LSH buckets are stored on disk in SQLite.",
                "Only the current target and one source variant at a time are materialized; candidate output remains bounded in memory by max_total_candidates.",
                "SQLite page cache is bounded by sqlite_cache_kib; OS filesystem cache, Python object overhead, allocator fragmentation and native workspaces are not a process RSS limit.",
                "SimHash/LSH is approximate and configured bucket/probe limits can omit candidates.",
                "Controlled-loss candidates remain diagnostics only and are not eligible for the RFSRF2 exact writer.",
                "The full RFSRF2 archive builder still needs a streaming block-to-node pipeline; this discoverer alone does not make the entire archive build out-of-core.",
                "Discovery suggestions are analysis output and must be revalidated by an exact encoder.",
            ],
        }
    finally:
        close_iterator = getattr(iterator, "close", None)
        if callable(close_iterator):
            close_iterator()
        if connection is not None:
            connection.close()
        if temporary_index:
            try:
                database_path.unlink(missing_ok=True)
            except OSError:
                pass
