# RFS2 Native Disk Index — binary specification 1.0

**Status:** internal storage primitive used by the opt-in .rfs2 v2.1 Writer
metadata path and the F2 external discovery index. This is an RFS2-owned
scratch/index format, not a dependency on an external database and not a
replacement for the final .rfs2 archive layout.

All integer fields below are little-endian unless a specific key encoding says
otherwise. File offsets are absolute from the beginning of their own file.

## 1. Hash table file: RFSIDX02

The hash-table file starts with a fixed 64-byte header.

| Field | Width | Meaning |
|---|---:|---|
| magic | 8 | ASCII bytes RFSIDX02 |
| version | u32 | 1 |
| flags | u32 | 0 in version 2 |
| capacity | u64 | power-of-two slot count |
| record_count | u64 | journal records inserted |
| key_count | u64 | unique keys |
| header_crc32 | u32 | CRC32 of the complete header with this field zeroed |
| reserved | 4 + 16 | all zero |

It is followed by capacity fixed 24-byte slots:

- 16-byte key fingerprint: first 16 bytes of SHA-256(full key bytes);
- 8-byte journal record offset, where zero denotes an empty slot.

The table uses linear open addressing with a power-of-two mask. Growth begins
before the unique-key load factor exceeds 70%. A 128-bit fingerprint is only a
probe accelerator: a matching slot is confirmed by comparing the complete key
stored in the journal, so fingerprint collisions do not alias distinct keys.

## 2. Append journal: RFSLOG02

The journal starts with a 32-byte header:

- 8-byte magic RFSLOG02;
- u32 version 2;
- u32 header size (32);
- 16 reserved zero bytes.

Each append record has a fixed 40-byte header followed by key bytes and value
bytes:

| Field | Width | Meaning |
|---|---:|---|
| record_magic | 4 | RIDX |
| key_fingerprint | 16 | first 16 bytes of SHA-256(key) |
| previous_same_key_offset | u64 | prior record for this exact key, or zero |
| key_size | u32 | key byte count |
| value_size | u32 | value byte count |
| record_crc32 | u32 | CRC32(key bytes concatenated with value bytes) |

The CRC32 covers the key fingerprint, previous-record pointer, key/value
lengths, key and value bytes. This prevents a modified duplicate-chain pointer
from silently redirecting a key's value history. Recovery also resolves each
previous pointer and confirms it belongs to the same full key.

The previous-record pointer implements a native multimap without an external
index engine. A single-value lookup returns the newest record; get-all follows
the chain and restores insertion order. Journal order is also the sequential
iteration order used by paged Writer finalization.

## 3. Blob store: RFSBLB01

The blob file starts with a 32-byte header:

- 8-byte magic RFSBLB01;
- u32 version 2;
- u32 header size (32);
- 16 reserved zero bytes.

Each blob record starts with a 48-byte header:

- 4-byte record magic RBLO;
- u64 raw payload size;
- u32 CRC32;
- 32-byte SHA-256;
- followed immediately by raw bytes.

The Reader validates size, SHA-256 and CRC32 before returning a blob. Blob
records are append-only and addressed by their record-start offset.

## 4. Transaction and recovery rules

- A writer records the journal byte offset before a tensor transaction.
- Rollback truncates the append journal to that offset and rebuilds the hash
  table from the surviving journal; associated payload spool bytes are
  truncated to the matching data checkpoint.
- On reopen, the journal is authoritative. The hash table is rebuilt
  sequentially from journal records, not trusted as the source of truth.
- An incomplete final record header or payload is a torn tail and is truncated
  to the last complete record.
- A complete record with invalid magic, key SHA-256, or CRC32 is corruption and
  fails closed.
- The hash table may be rebuilt if its header/slots are damaged while the
  journal remains valid. The F2 native manifest is updated when the rebuilt
  table's size/hash changes.
- Blob records are not silently repaired: malformed lengths, SHA-256 or CRC32
  mismatches fail closed.

The index uses bounded key/value limits (1 MiB keys, 256 MiB values/blobs in
version 2). The open-addressed slot table grows on disk; journal and blob
payload bytes do not need to be held in RAM.

## 5. Version 2 and compatibility

NativeDiskIndex version 2 uses new RFSIDX02/RFSLOG02 magic and version fields.
It strengthens the record CRC to cover duplicate-chain pointers and lengths.
Version 1 scratch journals are deliberately rejected by the v2 Reader rather
than being silently reinterpreted. These are branch-local scratch formats and
are not part of a published RFS2 archive compatibility promise. The blob
spool remains RFSBLB01 version 1 because its record semantics did not change.

## 6. Boundaries and compatibility

The RFS2 v2.1 archive contains its own versioned paged chunk index and
SHA-256-protected page directory. The native hash table/journal used while
writing v2.1 is temporary Writer metadata and is not embedded in the final
archive. F2 may preserve a native sidecar bundle for analysis/reuse; its
manifest is separate from the .rfs2 archive.

The format is RFS2-specific and versioned independently. SQL, SQLite file
formats, database schemas and database query semantics are not part of the
RFS2 implementation contract. External tools may import/export index data
through adapters, but the native reader/writer does not delegate its storage
or recovery behaviour to them.


The native binary index implementation is part of the 23-file fail-closed E1 production source inventory.