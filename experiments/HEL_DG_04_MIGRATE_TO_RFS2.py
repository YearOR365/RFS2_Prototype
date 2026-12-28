from __future__ import annotations

import argparse
import json
from pathlib import Path

from hel.rfs2_columns import ReadOnlySQLiteMigrator


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only DG4 SQLite export into typed, immutable RFS2 tensor columns. "
            "The SQLite source and source checkpoint are never modified."
        )
    )
    parser.add_argument("--legacy-sqlite", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--family-id", type=str, default="hel.dynamic-growth")
    parser.add_argument("--revision", type=str, required=True)
    parser.add_argument("--parent-revision", type=str)
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument(
        "--temp-dir",
        type=Path,
        help="Directory for raw column spools; use a drive with several GiB free",
    )
    args = parser.parse_args()

    result = ReadOnlySQLiteMigrator(args.legacy_sqlite).migrate(
        store_root=args.output_dir,
        family_id=args.family_id,
        revision=args.revision,
        parent_revision=args.parent_revision,
        chunk_rows=args.chunk_rows,
        checkpoint_path=args.checkpoint,
        temp_dir=args.temp_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
