# RFS2 format 2.1 — paged chunk index

Version 2.0 remains the default writer format and is read without a layout
change. Version 2.1 is opt-in via `RFS2Writer(..., paged_index=True)`; its
96-byte fixed header uses minor version 1 and its manifest declares
`format_version=2.1` and `index_format=paged-json-v1`.

The index section contains a fixed header, a bounded page directory and
independently SHA-256-checked canonical-JSON chunk pages. Page descriptors
carry sequential chunk ordinal ranges, index offsets and the corresponding
data-byte ranges. The Reader loads the small directory, validates the pages
one at a time, and exposes `chunks` as a Mapping backed by a bounded page LRU.
The previous v2.0 full JSON index/dict/ranges sort remains unchanged.

The page directory and one JSON page are bounded in RAM; the Reader no longer
constructs an O(chunk_count) dict or sorted ranges list for v2.1. Open-time
validation still scans every page, so validation time is O(chunk_count), while
metadata RAM is O(page_directory + one page + LRU).

**Writer metadata path:** with `paged_index=True`, chunk metadata and the
dedup key table are stored in a temporary SQLite side index with an 8 MiB
configured SQLite page cache. Finalization reads that table in batches of
`index_page_entries` and writes canonical pages to a spool; it does not build
a Python list/dict of all chunks. The default v2.0 Writer continues using the
historical in-memory metadata structures.

**Remaining bound:** the tensor manifest and each tensor's chunk-reference
list are still accumulated in memory and the manifest remains capped at 64 MiB.
Thus v2.1 removes the O(chunk_count) Python chunk-index/dedup structures, but
does not claim fully constant-memory writing when one manifest contains an
extremely large number of tensor-to-chunk references. A disk-backed writer/dedup index is a separate follow-up.
