# RFS2 format 2.1 — native paged chunk index

Version 2.0 remains the default writer format and is read without a layout
change. Version 2.1 is opt-in via `RFS2Writer(..., paged_index=True)`; its
96-byte fixed header uses minor version 1 and its manifest declares
`format_version=2.1` and `index_format=paged-json-v1`.

The archive index section contains a fixed header, a bounded page directory
and independently SHA-256-checked canonical-JSON chunk pages. The Reader loads
the directory, validates the pages and exposes `chunks` as a Mapping backed
by a bounded page LRU. The v2.0 full JSON index/dict/ranges sort remains
unchanged.

## Writer's native metadata index

When paged mode is enabled, chunk metadata and dedup keys are stored in RFS2's
own temporary native index:
- open-addressed on-disk hash table with bounded probe behavior and collision
  checks against the full key;
- append-only binary journal with linked duplicate-key records;
- SHA-256 key fingerprints, per-record CRC32 and a checksummed header;
- rollback by truncating the journal to a transaction checkpoint and rebuilding
  the disk hash table from the authoritative journal;
- recovery on reopen by validating the journal and rebuilding the hash table.
The journal and hash table are RFS2-defined scratch structures; there is no
SQLite, SQL engine, or external database dependency.

Finalization sequentially scans native journal entries and serializes chunk
metadata into canonical pages in bounded batches. It does not construct a
Python list/dict of all chunks or a Python dedup map.

## Remaining bound

The tensor manifest and each tensor's chunk-reference list are still
accumulated in memory and the manifest remains capped at 64 MiB. Thus v2.1
removes the O(chunk_count) Python chunk-index/dedup structures, but does not
claim constant-memory writing for arbitrarily large tensor manifests.
