from __future__ import annotations

import argparse
import json
from pathlib import Path

from hel.elastic_fractal import compact_rfs2_history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicitly compact only HEL Elastic Fractal-owned RFS2 history."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/hel_elastic_fractal/checkpoints_rfs2"),
    )
    parser.add_argument("--keep-last-revisions", type=int, default=8)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required to authorize pruning unreferenced model-owned RFS2 files.",
    )
    args = parser.parse_args()

    if args.keep_last_revisions < 1:
        raise ValueError("--keep-last-revisions must be positive")
    if not args.confirm:
        print(
            "No files were deleted. Re-run with --confirm to compact only "
            "model-revision-*.rfs2 and unreferenced branch-*.rfs2 files "
            "inside the selected Elastic Fractal output directory."
        )
        return

    output_dir = args.output_dir.expanduser().resolve(strict=True)
    report = compact_rfs2_history(
        output_dir,
        keep_last_revisions=args.keep_last_revisions,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
