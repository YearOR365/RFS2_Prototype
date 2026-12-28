from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hel.rfs2_graph import RFS2GraphRepository


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only verification and inspection of an immutable HEL RFS2 "
            "graph revision and its full tensor lineage."
        )
    )
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--family-id", default="hel.dynamic-growth")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache-mib", type=int, default=32)
    args = parser.parse_args()

    if args.cache_mib <= 0:
        raise ValueError("--cache-mib must be positive")
    store_dir = args.store_dir.expanduser().resolve(strict=True)
    repository = RFS2GraphRepository(str(store_dir), args.family_id)

    integrity = repository.store.verify_revision(args.revision)
    state = repository.load_state(
        args.revision,
        legacy_cache_bytes=args.cache_mib * 1024 * 1024,
    )
    try:
        report: dict[str, Any] = {
            "ok": bool(integrity["ok"]),
            "family_id": args.family_id,
            "revision": args.revision,
            "revision_chain": repository.store.revision_chain(args.revision),
            "integrity": integrity,
            "statistics": state.statistics(),
            "progress": state.progress,
            "config": state.config,
            "latest_revision": repository.store.latest_revision(),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    finally:
        state.close()


if __name__ == "__main__":
    main()
