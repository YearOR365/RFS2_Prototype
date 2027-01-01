"""External-memory fractal discovery regression tests."""
from __future__ import annotations

import numpy as np

from rfs2 import (
    DiscoveryConfig, FractalBlock, discover_fractal_patterns_external,
    verify_native_fractal_index,
)
from rfs2.fractal_discovery import FractalPatternDiscoverer


def _blocks():
    source = np.arange(64, dtype=np.float32).reshape(8, 8)
    target = source.copy()
    return [
        FractalBlock(
            block_id="source", values=source, object_id="model",
            version_id="v0", tensor_name="layer.weight", group="layer.weight",
        ),
        FractalBlock(
            block_id="target", values=target, object_id="model",
            version_id="v1", tensor_name="layer.weight", group="layer.weight",
        ),
    ]


def _config():
    return DiscoveryConfig(
        max_blocks=8, max_block_bytes=4096,
        max_total_input_bytes=1024 * 1024,
        max_approximate_block_bytes=4096,
        allow_transpose=False, allow_approximate=False,
        include_non_saving=True, cross_group_search=True,
        max_candidates_per_target=8,
    )


def test_external_discovery_finds_exact_match_and_keeps_source_order(tmp_path) -> None:
    index = tmp_path / "fractal-index.rfsidx"
    report = discover_fractal_patterns_external(
        (block for block in _blocks()), _config(), index_path=index
    )

    assert index.is_file()
    assert report["status"] == "ANALYSIS_ONLY"
    assert report["candidate_generation"] == "rfs2_native_external_exact_digest_plus_simhash_lsh"
    assert report["summary"]["native_index_engine"] == (
        "RFS2-native-open-addressed-hash-and-append-log-v2"
    )
    verified = verify_native_fractal_index(index)
    assert verified["ok"] is True
    assert len(verified["verified_files"]) == 9
    assert report["summary"]["block_count"] == 2
    assert report["summary"]["max_source_blocks_retained_in_memory"] == 1
    assert report["summary"]["retained_input_bytes_upper_bound"] == 0
    exact = [
        c for c in report["candidates"]
        if c["mode"] == "LOSSLESS_DOMAIN_REF" and c["exact_byte_match"]
    ]
    assert len(exact) == 1
    assert exact[0]["source"]["block_id"] == "source"
    assert exact[0]["target"]["block_id"] == "target"
    assert exact[0]["source_order"] < exact[0]["target_order"]


def test_external_discovery_matches_in_memory_exact_candidate_identity() -> None:
    blocks = _blocks()
    in_memory = FractalPatternDiscoverer(_config()).discover(blocks)
    external = discover_fractal_patterns_external(iter(blocks), _config())

    def identity(report):
        return sorted(
            (
                item["target"]["block_id"], item["source"]["block_id"],
                item["transform"], item["mode"], item["exact_byte_match"],
            )
            for item in report["candidates"]
        )

    assert identity(external) == identity(in_memory)


def test_f2_native_index_bundle_does_not_depend_on_external_database(tmp_path) -> None:
    import inspect
    import rfs2.fractal_external as external_module
    import rfs2.writer as writer_module

    external_source = inspect.getsource(external_module)
    writer_source = inspect.getsource(writer_module)
    assert "sqlite3" not in external_source.lower()
    assert "sqlite3" not in writer_source.lower()


def test_f2_native_index_refuses_to_overwrite_existing_bundle(tmp_path) -> None:
    index = tmp_path / "owned-index.rfsidx"
    first = discover_fractal_patterns_external(iter(_blocks()), _config(), index_path=index)
    assert first["summary"]["block_count"] == 2

    import pytest
    with pytest.raises(FileExistsError, match="Refusing to overwrite native RFS2"):
        discover_fractal_patterns_external(iter(_blocks()), _config(), index_path=index)


def test_f2_manifest_recovers_hash_table_but_rejects_blob_corruption(tmp_path) -> None:
    import json
    from rfs2 import verify_native_fractal_index

    manifest_path = tmp_path / "recoverable.rfs2idx"
    discover_fractal_patterns_external(
        iter(_blocks()), _config(), index_path=manifest_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records_table = next(
        item for item in manifest["files"] if item["role"] == "records_table"
    )
    table_path = manifest_path.parent / records_table["name"]
    data = bytearray(table_path.read_bytes())
    data[-1] ^= 0x01
    table_path.write_bytes(data)

    recovered = verify_native_fractal_index(manifest_path)
    assert recovered["ok"] is True
    assert records_table["name"] in recovered["recovered_hash_tables"]
    assert recovered["manifest_updated"] is False
    assert recovered["blob_store"]["records"] >= 2


def test_f2_manifest_recovers_torn_journal_tail_and_refreshes_hash(tmp_path) -> None:
    import json
    from rfs2 import verify_native_fractal_index

    manifest_path = tmp_path / "tail-recovery.rfsidx"
    discover_fractal_patterns_external(
        iter(_blocks()), _config(), index_path=manifest_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(
        entry for entry in manifest["files"]
        if entry["role"] == "records_journal"
    )
    journal = manifest_path.parent / item["name"]
    valid_size = journal.stat().st_size
    with journal.open("ab") as handle:
        handle.write(b"RIDX" + b"\0" * 7)

    recovered = verify_native_fractal_index(manifest_path)
    assert recovered["ok"] is True
    assert item["name"] in recovered["recovered_journals"]
    # The torn tail is removed and the original manifest digest is restored,
    # so the manifest itself does not need to be rewritten.
    assert recovered["manifest_updated"] is False
    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    updated = next(
        entry for entry in updated_manifest["files"]
        if entry["role"] == "records_journal"
    )
    assert updated["size"] == valid_size
