from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


def _main_root():
    value = os.environ.get("RFS2_MAIN_ROOT")
    if not value:
        pytest.skip("RFS2_MAIN_ROOT is supplied by the CI compatibility job")
    return value


def _run_main_python(main_root, script, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(main_root)
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, args)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


def test_main_reader_opens_candidate_v20_archive(tmp_path):
    main_root = _main_root()
    archive = tmp_path / "candidate-v20.rfs2"
    payload = (b"HEL-RFS2-compatibility-" * 9000) + bytes(range(251))

    with RFS2Writer(
        archive,
        model_metadata={"compatibility": "candidate-to-main"},
        max_chunk_bytes=4096,
        parallel_workers=4,
        max_pending_chunks=4,
    ) as writer:
        writer.add_tensor(
            "weights", payload, dtype="U8", shape=[len(payload)], codec="deflate"
        )
        writer.finalize()

    _run_main_python(
        main_root,
        """
        import sys
        from rfs2.reader import RFS2Reader
        path = sys.argv[1]
        with RFS2Reader(path) as reader:
            reader.verify_all()
            expected = (b"HEL-RFS2-compatibility-" * 9000) + bytes(range(251))
            assert reader.read_tensor("weights") == expected
            assert reader.manifest["format_version"] == "2.0"
        """,
        archive,
    )


def test_candidate_reader_opens_main_v20_archive(tmp_path):
    main_root = _main_root()
    archive = tmp_path / "main-v20.rfs2"
    payload = bytes((index * 37 + index // 5) & 0xFF for index in range(170_003))

    _run_main_python(
        main_root,
        """
        import sys
        from rfs2.writer import RFS2Writer
        path = sys.argv[1]
        payload = bytes((index * 37 + index // 5) & 0xFF for index in range(170_003))
        with RFS2Writer(
            path,
            model_metadata={"compatibility": "main-to-candidate"},
            max_chunk_bytes=4096,
        ) as writer:
            writer.add_tensor(
                "weights", payload, dtype="U8", shape=[len(payload)], codec="deflate"
            )
            writer.finalize()
        """,
        archive,
    )

    with RFS2Reader(archive, parallel_workers=4, max_pending_chunks=4) as reader:
        assert reader.verify_all()["ok"] is True
        assert reader.read_tensor("weights") == payload
        assert reader.manifest["format_version"] == "2.0"
