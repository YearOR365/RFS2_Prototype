"""Retired DG0.4 entrypoint.

DG0.4 uses SQLite as its canonical writable graph and is not a supported
training backend. Preserve the old SQLite database/checkpoint as read-only
migration sources. Use HEL_DG_04_MIGRATE_TO_RFS2 for one-way migration and
HEL_DG_05_TRAIN_RFS2 for all new graph learning.
"""
from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "HEL DG0.4 SQLite training is retired. "
        "Do not resume or start a DG0.4 run. "
        "Migrate a verified checkpoint with "
        "experiments.HEL_DG_04_MIGRATE_TO_RFS2, then use "
        "experiments.HEL_DG_05_TRAIN_RFS2."
    )


if __name__ == "__main__":
    main()
