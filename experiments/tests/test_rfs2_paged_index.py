"""RFS2 v2.1 paged chunk index compatibility tests."""
from __future__ import annotations

import numpy as np
import pytest

from rfs2 import RFS2Reader, RFS2Writer
from rfs2.format import HEADER_SIZE, parse_header
from rfs2.paged_index import PAGE_DESCRIPTOR, PAGED_INDEX_HEADER, PagedChunkIndex


def _write_paged(path, *, page_entries=2):
    payload = bytes(range(80))
    with RFS2Writer(
        path, max_chunk_bytes=8, paged_index=True,
        index_page_entries=page_entries,
    ) as writer:
        writer.add_tensor(
            "weights", payload, dtype="U8", shape=(len(payload),), codec="raw"
        )
        writer.finalize()
    return payload


def test_paged_index_v21_reads_chunks_across_multiple_pages(tmp_path) -> None:
    archive = tmp_path / "paged.rfs2"
    expected = _write_paged(archive, page_entries=2)

    with RFS2Reader(archive) as reader:
        assert reader.header["minor"] == 1
        assert reader.manifest["format_version"] == "2.1"
        assert isinstance(reader.chunks, PagedChunkIndex)
        assert len(reader.chunks) == 10
        assert reader.read_tensor("weights") == expected
        assert reader.verify_all()["ok"] is True
        assert reader.chunks.cache_info()["cached_pages"] <= 4


def test_paged_index_v21_page_digest_failure_is_rejected_on_open(tmp_path) -> None:
    archive = tmp_path / "paged-corrupt.rfs2"
    _write_paged(archive)
    content = bytearray(archive.read_bytes())
    header = parse_header(bytes(content[:HEADER_SIZE]))
    index_offset = header["index_offset"]
    magic, version, page_entries, page_count, total_entries = PAGED_INDEX_HEADER.unpack_from(
        content, index_offset
    )
    assert page_count > 0
    descriptor_offset = index_offset + PAGED_INDEX_HEADER.size
    descriptor = PAGE_DESCRIPTOR.unpack_from(content, descriptor_offset)
    page_offset = index_offset + descriptor[1]
    content[page_offset + 3] ^= 0x01
    archive.write_bytes(content)

    with pytest.raises(ValueError, match="page .* SHA-256 mismatch"):
        RFS2Reader(archive)


def test_default_writer_remains_rfs2_v20(tmp_path) -> None:
    archive = tmp_path / "legacy-v20.rfs2"
    with RFS2Writer(archive) as writer:
        writer.add_tensor("x", b"legacy", dtype="U8", shape=(6,), codec="raw")
        writer.finalize()
    with RFS2Reader(archive) as reader:
        assert reader.header["minor"] == 0
        assert reader.manifest["format_version"] == "2.0"
        assert reader.read_tensor("x") == b"legacy"
