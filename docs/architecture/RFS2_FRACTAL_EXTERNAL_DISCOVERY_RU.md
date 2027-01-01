# F2 — native RFS2 external-memory discovery

**Status:** opt-in analysis path in PR #5. The in-memory
`FractalPatternDiscoverer.discover()` API remains unchanged.

API: `discover_fractal_patterns_external(blocks, config, index_path=None,
native_index_initial_capacity=1024)`.

The external path uses only RFS2-owned binary scratch structures:
- append-only index journal records with per-record CRC32;
- open-addressed disk hash tables with SHA-256 key fingerprints and full-key
  collision checks;
- linked record chains for multi-value exact and LSH buckets;
- a native blob spool with per-record SHA-256 and CRC32;
- a native manifest that inventories sidecars by size and SHA-256.

No external database engine, SQL schema, or SQL query layer is used. When
`index_path` is supplied it names the native manifest; neighboring
`.rfsidx`, `.log`, and `.rfsblob` sidecars form the discovery index bundle.
`verify_native_fractal_index()` checks the manifest, sidecar digests and native
index journals. An incomplete final index-log record is truncated to the last
complete record during recovery; checksum failures in complete records fail
closed.

The input iterable is consumed once. Source block bytes, exact digest index
and SimHash/LSH buckets live on disk. A target is queried before it is indexed,
so every candidate source precedes its target. In memory remain the current
target, one selected source variant, bounded shortlist and candidate output
limited by `max_total_candidates`.

Exact byte-match and exact-XOR candidate generation are retained. Controlled
loss candidates remain diagnostics and are not eligible for the RFSRF2 exact
writer.

This removes the Python block list and input-sized exact/LSH dictionaries.
It does not make the entire RFSRF2 archive build out-of-core: the current
writer still keeps tensor inputs and graph/manifest metadata in memory.
