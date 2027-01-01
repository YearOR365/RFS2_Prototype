# RFSRF3 physical format 3.0 — controlled-loss blocks

RFSRF3 is a distinct physical archive with magic `RFSRF3\r\n`, version 3.0,
its own 80-byte CRC32-protected header, canonical JSON manifest, payload section
and SHA-256 footer. Every raw payload also carries SHA-256 and CRC32. Unknown
magic/version/contracts fail closed. RFSRF2 exact graphs and RFS2 tensor
archives are not reinterpreted as RFSRF3.

## Source locator and decoding

Each block records the SHA-256 of its source RFSRF2 archive, a source node ID,
source tensor SHA-256 and transform. The caller must resolve that exact archive
and node, then supply both locator values and the source array to
`RFSRF3Reader.decode_block()`. The decoder verifies the archive/node locator
and F4 verifies source shape and byte digest before decoding. This module does
not silently open an arbitrary archive or resolve node IDs on the caller's
behalf.

Payload arrays are canonical little-endian raw arrays. The descriptor's payload
keys, shapes and dtypes are validated by the F4 reference validator at write
and decode time. RFSRF3 Writer spools payload bytes; it keeps descriptors and
the block manifest in process memory.

## Explicit numerical contract

The archive execution contract is `rfsrf3-f4-materialized-v1`:
1. Accumulate the F4 reconstruction in FP32 for F16/BF16/F32 storage, or FP64
   for F64 storage.
2. Apply the descriptor's specified transform and residual in the prescribed
   F4 reference order.
3. Round the reconstructed matrix once to the descriptor's storage dtype
   (F4 L1 materialized decode semantics).
4. Consumers that need matrix semantics use this materialized matrix.

A separate optional operator path has contract
`f4-direct-factorized-v1-non-equivalent`: it applies factors directly in the
accumulator dtype and is **not guaranteed** to equal
`decode_block(...) @ X`, because it does not round every reconstructed
weight element first. The archive never claims parity between those paths.

The descriptor's relative-L2 and other metrics are weight-level fitting
measurements. The decoder validates schema, hashes and the stored APPROVED
attestation, but it does not possess the original target block and therefore
cannot independently prove target error or model/output error. The source
archive locator is a reference identity, not proof the external source archive
has remained available; the caller must resolve and verify it.

## Limits

Version 3.0 stores raw payloads only; compression and random-access indexes can
be added in a later version. Reader open validates structure and footer;
payload hashes are checked on read. Manifest and per-block payload size limits
are explicit. This first Writer still retains block descriptors/manifest
metadata in RAM.
