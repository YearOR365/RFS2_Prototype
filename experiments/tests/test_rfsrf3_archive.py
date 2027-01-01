"""Physical RFSRF3 archive and arithmetic-contract tests."""
from __future__ import annotations

import numpy as np
import pytest

from rfs2 import RFSRF3Reader, RFSRF3Writer
from rfs2.fractal_approx import fit_affine_only_approximation


def _fit():
    source = np.arange(16, dtype=np.float32).reshape(4, 4)
    row_bias = np.asarray([0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    target = source * np.float32(2.0) + row_bias.reshape(4, 1)
    descriptor, payloads = fit_affine_only_approximation(
        source, target, dtype="F32", bias_mode="output_channel",
        error_budget=1e-5,
    )
    return source, target, descriptor, payloads


def _write(path):
    source, target, descriptor, payloads = _fit()
    with RFSRF3Writer(path) as writer:
        writer.add_block(
            "layer.weight.block0", descriptor, payloads,
            source_archive_sha256="a" * 64, source_node_id="rfsrf2-node-0001",
        )
        writer.finalize()
    return source, target, descriptor, payloads


def test_rfsrf3_physical_archive_roundtrip_and_materialized_decode(tmp_path) -> None:
    archive = tmp_path / "weights.rfsrf3"
    source, target, descriptor, payloads = _write(archive)

    with RFSRF3Reader(archive) as reader:
        assert reader.manifest["format_version"] == "3.0"
        assert reader.manifest["lossless"] is False
        assert reader.manifest["execution_contract"] == "rfsrf3-f4-materialized-v1"
        assert reader.manifest["operator_contract"] == (
            "f4-direct-factorized-v1-non-equivalent"
        )
        decoded = reader.decode_block(
            "layer.weight.block0", source,
            source_archive_sha256="a" * 64, source_node_id="rfsrf2-node-0001",
        )
        np.testing.assert_array_equal(decoded, target)
        assert reader.verify_all()["ok"] is True
        np.testing.assert_array_equal(
            reader.read_payload("layer.weight.block0", "bias"), payloads["bias"]
        )


def test_rfsrf3_requires_exact_source_archive_and_node_locator(tmp_path) -> None:
    archive = tmp_path / "source-locator.rfsrf3"
    source, _, _, _ = _write(archive)
    with RFSRF3Reader(archive) as reader:
        with pytest.raises(ValueError, match="source archive SHA-256"):
            reader.decode_block(
                "layer.weight.block0", source,
                source_archive_sha256="b" * 64, source_node_id="rfsrf2-node-0001",
            )
        with pytest.raises(ValueError, match="node ID"):
            reader.decode_block(
                "layer.weight.block0", source,
                source_archive_sha256="a" * 64, source_node_id="wrong-node",
            )


def test_rfsrf3_payload_digest_is_checked_even_without_footer_scan(tmp_path) -> None:
    archive = tmp_path / "payload-corrupt.rfsrf3"
    _write(archive)
    with RFSRF3Reader(archive, verify_footer=False) as reader:
        payload_offset = reader.payload_offset + reader.blocks[
            "layer.weight.block0"
        ]["payloads"][0]["offset"]
    data = bytearray(archive.read_bytes())
    data[payload_offset] ^= 0x01
    archive.write_bytes(data)

    with RFSRF3Reader(archive, verify_footer=False) as reader:
        with pytest.raises(ValueError, match="payload SHA-256 mismatch|payload CRC32 mismatch"):
            reader.read_payload("layer.weight.block0", "bias")


def test_rfsrf3_footer_digest_rejects_modified_archive(tmp_path) -> None:
    archive = tmp_path / "footer-corrupt.rfsrf3"
    _write(archive)
    data = bytearray(archive.read_bytes())
    data[-1] ^= 0x01
    archive.write_bytes(data)
    with pytest.raises(ValueError, match="footer SHA-256 mismatch"):
        RFSRF3Reader(archive)


def test_rfsrf3_is_a_distinct_magic_and_rejects_other_formats(tmp_path) -> None:
    archive = tmp_path / "not-rfsrf3.rfsrf3"
    archive.write_bytes(b"RFS2\r\n\x1a\n" + b"\x00" * 128)
    with pytest.raises(ValueError, match="magic mismatch"):
        RFSRF3Reader(archive)
