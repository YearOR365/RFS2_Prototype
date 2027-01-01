"""External-memory fractal discovery regression tests."""
from __future__ import annotations

import numpy as np

from rfs2 import DiscoveryConfig, FractalBlock, discover_fractal_patterns_external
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
    index = tmp_path / "fractal-index.sqlite"
    report = discover_fractal_patterns_external(
        (block for block in _blocks()), _config(), index_path=index
    )

    assert index.is_file()
    assert report["status"] == "ANALYSIS_ONLY"
    assert report["candidate_generation"] == "sqlite_external_exact_digest_plus_simhash_lsh"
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
