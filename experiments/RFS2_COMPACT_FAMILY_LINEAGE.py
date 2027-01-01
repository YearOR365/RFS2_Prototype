from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from rfs2.compactor import compact_family_lineage  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Losslessly compact an ordered chain of RFS2-FAMILY-XOR archives "
            "from the first Base to the last Target using bounded streaming."
        )
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source family archive in lineage order; repeat once per revision pair.",
    )
    parser.add_argument("--output", required=True, help="New compacted .rfs2 family archive.")
    parser.add_argument(
        "--io-block-kib",
        type=int,
        default=1024,
        help="Bounded XOR/reblocking buffer size in KiB (default: 1024).",
    )
    parser.add_argument(
        "--chunk-mib",
        type=int,
        default=4,
        help="Output RFS2 chunk size in MiB (default: 4; maximum: 64).",
    )
    parser.add_argument(
        "--deflate-level",
        type=int,
        default=6,
        choices=range(10),
        metavar="0..9",
        help="Output DEFLATE level (default: 6).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output archive; source archives are never overwritten.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.io_block_kib <= 0:
        raise SystemExit("--io-block-kib must be positive")
    if args.chunk_mib <= 0:
        raise SystemExit("--chunk-mib must be positive")

    report = compact_family_lineage(
        args.source,
        args.output,
        max_chunk_bytes=args.chunk_mib * 1024 * 1024,
        io_block_bytes=args.io_block_kib * 1024,
        deflate_level=args.deflate_level,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
