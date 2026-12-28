"""Retired SQLite DG04 worker/reducer compatibility stub; no SQLite graph code is retained here.

Use the RFS2-native HEL_DG_05 pipeline. DG4 SQLite is accepted only as a
read-only source by HEL_DG_04_MIGRATE_TO_RFS2.
"""
from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "SQLite DG04 worker/reducer is retired. "
        "Do not run a SQLite-backed DG0x workflow. "
        "Use experiments.HEL_DG_04_MIGRATE_TO_RFS2 for verified read-only "
        "migration and experiments.HEL_DG_05_TRAIN_RFS2 for graph learning."
    )


def __getattr__(name: str):
    raise RuntimeError(
        "HEL_DG_04_RESOURCE_EXECUTOR is retired and does not expose SQLite-backed runtime objects. "
        "Use the RFS2-native hel package."
    )


if __name__ == "__main__":
    main()
