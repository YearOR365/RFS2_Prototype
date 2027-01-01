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

**Important limitation:** this first writer implementation still accumulates
`_chunk_index` and the dedup table in Python memory while writing. It bounds
index serialization and enables low-memory reading, but it does not yet make
the complete write path O(page_size). The manifest also retains tensor-to-chunk
references. A disk-backed writer/dedup index is a separate follow-up.
