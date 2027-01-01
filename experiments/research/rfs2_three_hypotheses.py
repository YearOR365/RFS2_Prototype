#!/usr/bin/env python3
"""Experimental, exact RFS2 research probes for three weight-structure hypotheses.

No third-party compression libraries are used. This is a research prototype,
not a production codec and not a claim of novelty. It compares its own
bit-topology predictor + sparse-gap bitstream on pinned real BF16 checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import time
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

MIB = 1024 * 1024
BASE_SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
INSTRUCT_SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
TWO_BYTE_DTYPES = {"BF16", "F16", "U16", "I16"}
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
TILE_BYTES = 64 * 1024
MIN_ADAPTIVE_BYTES = 256 * 1024
MAX_ADAPTIVE_BYTES = 1024 * 1024
ADAPTIVE_THRESHOLD = 0.075


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def parse_safetensors(path: Path, label: str, expected_sha: str) -> dict[str, Any]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(f"{label} source SHA-256 mismatch: {actual}")
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("truncated Safetensors header")
        header_len = struct.unpack("<Q", head)[0]
        if not 0 < header_len <= min(size - 8, 100 * MIB):
            raise ValueError(f"invalid header length: {header_len}")
        header_raw = f.read(header_len)
    header = json.loads(header_raw.decode("utf-8"))
    data_offset = 8 + header_len
    records = {}
    ranges = []
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        dtype = str(desc["dtype"])
        shape = [int(x) for x in desc["shape"]]
        start, stop = map(int, desc["data_offsets"])
        itemsize = 2 if dtype in TWO_BYTE_DTYPES else {
            "BOOL": 1, "U8": 1, "I8": 1, "U32": 4, "I32": 4,
            "F32": 4, "U64": 8, "I64": 8, "F64": 8
        }.get(dtype, 0)
        expected = math.prod(shape) * itemsize
        if itemsize == 0 or start < 0 or stop < start or stop - start != expected:
            raise ValueError(f"unsupported or invalid tensor descriptor: {label}/{name}")
        absolute = data_offset + start
        if absolute + expected > size:
            raise ValueError(f"tensor exceeds file: {label}/{name}")
        records[name] = {
            "name": name, "dtype": dtype, "shape": shape,
            "offset": absolute, "length": expected,
        }
        ranges.append((absolute, absolute + expected, name))
    cursor = data_offset
    for start, stop, name in sorted(ranges):
        if start != cursor:
            raise ValueError(f"Safetensors gap/overlap at {label}/{name}")
        cursor = stop
    if cursor != size:
        raise ValueError(f"unreferenced data in {label} file")
    return {"label": label, "path": path, "sha256": actual,
            "size": size, "tensors": records}


def read_tensor(model: dict[str, Any], tensor: dict[str, Any]) -> bytes:
    with model["path"].open("rb") as f:
        f.seek(tensor["offset"])
        raw = f.read(tensor["length"])
    if len(raw) != tensor["length"]:
        raise ValueError("truncated tensor read")
    return raw


def gapblock_encode(gaps: np.ndarray) -> bytes:
    """RFS experimental gap blocks: 32 deltas share a locally chosen bit width."""
    vals = np.asarray(gaps, dtype=np.uint32)
    out = bytearray()
    for start in range(0, len(vals), 32):
        group = vals[start:start + 32]
        width = max(1, max((int(x).bit_length() for x in group), default=1))
        if width > 32:
            raise ValueError("gap value exceeds experimental 32-bit block limit")
        shifts = np.arange(width, dtype=np.uint32)
        bit_matrix = ((group[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        out.extend((width, len(group)))
        out.extend(np.packbits(bit_matrix.reshape(-1), bitorder="little").tobytes())
    return bytes(out)


def gapblock_decode(payload: bytes, count: int) -> np.ndarray:
    values = []
    pos = 0
    while len(values) < count:
        if pos + 2 > len(payload):
            raise ValueError("truncated experimental gap block")
        width, group_count = payload[pos], payload[pos + 1]
        pos += 2
        if not 1 <= width <= 32 or not 1 <= group_count <= 32:
            raise ValueError("invalid experimental gap block header")
        if len(values) + group_count > count:
            raise ValueError("experimental gap block exceeds declared count")
        bit_count = group_count * width
        byte_count = (bit_count + 7) // 8
        if pos + byte_count > len(payload):
            raise ValueError("truncated experimental gap block payload")
        bit_values = np.unpackbits(
            np.frombuffer(payload[pos:pos + byte_count], dtype=np.uint8),
            count=bit_count, bitorder="little"
        ).reshape(group_count, width).astype(np.uint64)
        shifts = np.arange(width, dtype=np.uint64)
        decoded = np.sum(bit_values << shifts[None, :], axis=1, dtype=np.uint64)
        values.extend(int(x) for x in decoded)
        pos += byte_count
    if pos != len(payload):
        raise ValueError("experimental gap stream has trailing bytes")
    return np.asarray(values, dtype=np.uint32)

def pack_plane(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()


def unpack_plane(payload: bytes, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8),
                         count=n, bitorder="little").astype(np.uint8, copy=False)


def feature_sample(words: np.ndarray, ref: np.ndarray | None, bit: int,
                   desc: int, sample: np.ndarray) -> np.ndarray:
    if desc >= 16:
        lag = LAGS[desc - 16]
        return ((words[sample - lag] >> bit) & 1).astype(np.uint8)
    if desc == 4:
        return ((words[sample] >> (bit - 1)) & 1).astype(np.uint8)
    if desc == 5:
        return ((words[sample] >> (bit - 2)) & 1).astype(np.uint8)
    if ref is None:
        raise ValueError("reference feature requested without reference")
    ref_bit = bit if desc == 6 else (bit - 1 if desc == 7 else bit + 1)
    return ((ref[sample] >> ref_bit) & 1).astype(np.uint8)


def feature_full(words: np.ndarray, ref: np.ndarray | None, bit: int,
                 desc: int) -> np.ndarray:
    n = len(words)
    if desc >= 16:
        lag = LAGS[desc - 16]
        out = np.zeros(n, dtype=np.uint8)
        out[lag:] = ((words[:-lag] >> bit) & 1).astype(np.uint8)
        return out
    if desc == 4:
        return ((words >> (bit - 1)) & 1).astype(np.uint8)
    if desc == 5:
        return ((words >> (bit - 2)) & 1).astype(np.uint8)
    if ref is None:
        raise ValueError("reference feature requested without reference")
    ref_bit = bit if desc == 6 else (bit - 1 if desc == 7 else bit + 1)
    return ((ref >> ref_bit) & 1).astype(np.uint8)


def candidate_descs(bit: int, with_ref: bool, n: int) -> tuple[list[int], list[int]]:
    known = []
    if bit >= 1:
        known.append(4)
    if bit >= 2:
        known.append(5)
    if with_ref:
        known.append(6)
        if bit >= 1:
            known.append(7)
        if bit <= 14:
            known.append(8)
    # Explore multiple spatial scales in the linearized tensor, not only
    # immediate neighbours. Candidate lags remain causal and exactly invertible.
    lag_descs = [16 + i for i, lag in enumerate(LAGS) if lag < max(2, n // 4)]
    return known, lag_descs


def learn_plane_model(words: np.ndarray, ref: np.ndarray | None,
                      bit: int) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    n = len(words)
    if n <= 32:
        return [], None
    known_descs, lag_descs = candidate_descs(bit, ref is not None, n)
    first_sample = max((LAGS[i - 16] for i in lag_descs), default=1) + 1
    if first_sample >= n:
        return [], None
    sample = np.linspace(first_sample, n - 1,
                         num=min(1024, n - first_sample), dtype=np.int64)
    target = ((words[sample] >> bit) & 1).astype(np.uint8)
    residual = target.copy()
    selected_known: list[tuple[int, int]] = []
    remaining = list(known_descs)

    # Greedy XOR dependency selection, limited to two same-position features.
    for _ in range(2):
        best = None
        for desc in remaining:
            feat = feature_sample(words, ref, bit, desc, sample)
            err = int(np.count_nonzero(residual ^ feat))
            inv = int(err > len(sample) // 2)
            score = min(err, len(sample) - err)
            if best is None or score < best[0]:
                best = (score, desc, inv, feat)
        if best is None or best[0] / len(sample) >= 0.47:
            break
        _, desc, inv, feat = best
        selected_known.append((desc, inv))
        residual ^= feat ^ inv
        remaining.remove(desc)

    # At most one autoregressive lag per plane keeps decoding vectorizable.
    best_lag = None
    for desc in lag_descs:
        feat = feature_sample(words, None, bit, desc, sample)
        err = int(np.count_nonzero(residual ^ feat))
        inv = int(err > len(sample) // 2)
        score = min(err, len(sample) - err)
        if best_lag is None or score < best_lag[0]:
            best_lag = (score, desc, inv)
    if best_lag is not None and best_lag[0] / len(sample) < 0.47:
        lag = (best_lag[1], best_lag[2])
    else:
        lag = None
    return selected_known, lag


def encode_plane(residual: np.ndarray) -> tuple[int, int, bytes]:
    """Store the rarer residual bit positions using self-contained gap coding."""
    n = len(residual)
    ones = int(np.count_nonzero(residual))
    polarity = int(ones > n - ones)
    selected = np.flatnonzero(residual == (1 - polarity)).astype(np.uint32)
    bitmap = pack_plane(residual)
    # A sparse gap stream cannot win once the minority population is dense.
    # This conservative gate prevents constructing huge candidate streams.
    if selected.size > max(1, int(n * 0.08)):
        return 0, 0, bitmap
    gaps = np.empty_like(selected)
    if selected.size:
        gaps[0] = selected[0]
        gaps[1:] = selected[1:] - selected[:-1] - 1
    sparse = gapblock_encode(gaps)
    if len(sparse) + 4 < len(bitmap):
        return 1, polarity, struct.pack("<I", len(selected)) + sparse
    return 0, 0, bitmap


def decode_plane(mode: int, polarity: int, payload: bytes, n: int) -> np.ndarray:
    if mode == 0:
        if len(payload) != (n + 7) // 8:
            raise ValueError("bitplane bitmap length mismatch")
        return unpack_plane(payload, n)
    if mode != 1 or len(payload) < 4:
        raise ValueError("unknown bitplane encoding")
    count = struct.unpack("<I", payload[:4])[0]
    gaps = gapblock_decode(payload[4:], count).astype(np.uint64)
    positions = np.cumsum(gaps + 1, dtype=np.uint64) - 1
    if positions.size and int(positions[-1]) >= n:
        raise ValueError("sparse bit position outside plane")
    out = np.full(n, polarity, dtype=np.uint8)
    out[positions.astype(np.int64)] = 1 - polarity
    return out


def encode_segment(raw: bytes, ref_raw: bytes | None) -> bytes:
    if not raw:
        return b"\x00"
    if len(raw) % 2:
        raise ValueError("16-bit segment is not element aligned")
    words = np.frombuffer(raw, dtype="<u2")
    ref = None if ref_raw is None else np.frombuffer(ref_raw, dtype="<u2")
    if ref is not None and len(ref) != len(words):
        raise ValueError("reference segment shape mismatch")
    n = len(words)
    out = bytearray(b"\x01" + struct.pack("<I", n))
    for bit in range(16):
        known, lag = learn_plane_model(words, ref, bit)
        residual = ((words >> bit) & 1).astype(np.uint8)
        for desc, inv in known:
            residual ^= feature_full(words, ref, bit, desc) ^ inv
        if lag is not None:
            desc, inv = lag
            prev = feature_full(words, None, bit, desc)
            residual ^= prev ^ inv

        mode, polarity, payload = encode_plane(residual)
        lag_byte = 0xFF if lag is None else (lag[0] | (lag[1] << 7))
        out.extend(struct.pack("<BBBBI", len(known), lag_byte, mode, polarity, len(payload)))
        for desc, inv in known:
            out.append(desc | (inv << 7))
        out.extend(payload)
    if len(out) >= len(raw) + 1:
        return b"\x00" + raw
    return bytes(out)


def decode_segment(encoded: bytes, ref_raw: bytes | None) -> bytes:
    if not encoded:
        raise ValueError("empty experimental segment")
    if encoded[0] == 0:
        return encoded[1:]
    if encoded[0] != 1 or len(encoded) < 5:
        raise ValueError("unknown experimental segment")
    n = struct.unpack("<I", encoded[1:5])[0]
    ref = None if ref_raw is None else np.frombuffer(ref_raw, dtype="<u2")
    if ref is not None and len(ref) != n:
        raise ValueError("reference decode length mismatch")
    pos = 5
    models = []
    residuals = []
    for bit in range(16):
        if pos + 8 > len(encoded):
            raise ValueError("truncated plane descriptor")
        known_count, lag_byte, mode, polarity, payload_len = struct.unpack(
            "<BBBBI", encoded[pos:pos + 8]
        )
        pos += 8
        if known_count > 2 or pos + known_count + payload_len > len(encoded):
            raise ValueError("invalid plane descriptor sizes")
        known = []
        for _ in range(known_count):
            desc_byte = encoded[pos]
            pos += 1
            known.append((desc_byte & 0x7F, desc_byte >> 7))
        lag = None if lag_byte == 0xFF else (lag_byte & 0x7F, lag_byte >> 7)
        if lag is not None and (lag[0] < 16 or lag[0] >= 16 + len(LAGS) or len(known) > 2):
            raise ValueError("invalid lag descriptor")
        payload = encoded[pos:pos + payload_len]
        pos += payload_len
        residuals.append(decode_plane(mode, polarity, payload, n))
        models.append((known, lag))
    if pos != len(encoded):
        raise ValueError("experimental segment has trailing data")

    words = np.zeros(n, dtype=np.uint16)
    for bit, ((known, lag), residual) in enumerate(zip(models, residuals)):
        value = residual.copy()
        for desc, inv in known:
            if desc == 4:
                feat = ((words >> (bit - 1)) & 1).astype(np.uint8)
            elif desc == 5:
                feat = ((words >> (bit - 2)) & 1).astype(np.uint8)
            elif desc in (6, 7, 8):
                if ref is None:
                    raise ValueError("missing reference for encoded dependency")
                ref_bit = bit if desc == 6 else (bit - 1 if desc == 7 else bit + 1)
                feat = ((ref >> ref_bit) & 1).astype(np.uint8)
            else:
                raise ValueError("invalid known dependency")
            value ^= feat ^ inv
        if lag is not None:
            lag_code, inv = lag
            lag_n = LAGS[lag_code - 16]
            value ^= inv
            plane = np.empty(n, dtype=np.uint8)
            full = (n // lag_n) * lag_n
            if full:
                lanes = value[:full].reshape(-1, lag_n).T
                plane[:full] = np.bitwise_xor.accumulate(lanes, axis=1).T.reshape(-1)
            tail = n - full
            if tail:
                plane[full:] = value[full:] ^ plane[full - lag_n:full - lag_n + tail]
            value = plane
        words |= value.astype(np.uint16) << bit
    return words.astype("<u2", copy=False).tobytes()


def encode_decode_tensor(raw: bytes, ref_raw: bytes | None,
                         boundaries: list[tuple[int, int]]) -> tuple[int, int, float]:
    encoded_parts: list[tuple[bytes, bytes | None]] = []
    write_start = time.perf_counter()
    for start, stop in boundaries:
        src = raw[start:stop]
        ref = None if ref_raw is None else ref_raw[start:stop]
        enc = encode_segment(src, ref)
        encoded_parts.append((enc, ref))
    write_seconds = time.perf_counter() - write_start

    digest = hashlib.sha256()
    read_start = time.perf_counter()
    restored_bytes = 0
    for enc, ref in encoded_parts:
        restored = decode_segment(enc, ref)
        digest.update(restored)
        restored_bytes += len(restored)
    read_seconds = time.perf_counter() - read_start
    if restored_bytes != len(raw) or digest.digest() != hashlib.sha256(raw).digest():
        raise RuntimeError("experimental lossless round-trip SHA-256 mismatch")
    total = sum(len(enc) for enc, _ in encoded_parts)
    return total, len(boundaries), write_seconds, read_seconds


def adaptive_boundaries(raw: bytes) -> list[tuple[int, int]]:
    """Partition on changes in bit-plane density/transition topology."""
    n = len(raw)
    if n <= MIN_ADAPTIVE_BYTES:
        return [(0, n)]
    words = np.frombuffer(raw, dtype="<u2")
    tile_words = TILE_BYTES // 2
    signatures = []
    for start in range(0, len(words), tile_words):
        tile = words[start:start + tile_words]
        if len(tile) < 2:
            continue
        planes = ((tile[:, None] >> np.arange(16, dtype=np.uint16)) & 1).astype(np.float32)
        density = planes.mean(axis=0)
        transitions = np.abs(planes[1:] - planes[:-1]).mean(axis=0)
        signatures.append(np.concatenate([density, transitions]))
    if len(signatures) <= 1:
        return [(0, n)]
    boundaries = []
    start_tile = 0
    group = [signatures[0]]
    for i in range(1, len(signatures)):
        avg = np.mean(np.stack(group), axis=0)
        distance = float(np.mean(np.abs(np.asarray(signatures[i]) - avg)))
        current_bytes = (i - start_tile) * TILE_BYTES
        force = current_bytes >= MAX_ADAPTIVE_BYTES
        split = current_bytes >= MIN_ADAPTIVE_BYTES and distance > ADAPTIVE_THRESHOLD
        if force or split:
            start = start_tile * TILE_BYTES
            stop = min(i * TILE_BYTES, n)
            boundaries.append((start, stop))
            start_tile = i
            group = [signatures[i]]
        else:
            group.append(signatures[i])
    boundaries.append((start_tile * TILE_BYTES, n))
    # Coalesce a tiny tail into its predecessor; retain dtype alignment.
    if len(boundaries) > 1 and boundaries[-1][1] - boundaries[-1][0] < MIN_ADAPTIVE_BYTES:
        boundaries[-2] = (boundaries[-2][0], boundaries[-1][1])
        boundaries.pop()
    return boundaries


def fixed_boundaries(n: int, chunk_bytes: int = 1024 * 1024) -> list[tuple[int, int]]:
    if n == 0:
        return []
    return [(start, min(start + chunk_bytes, n)) for start in range(0, n, chunk_bytes)]


def run_method(models: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """Independently measure encode, decode, archive write and archive read."""
    raw_cache: dict[str, bytes] = {}
    records: list[dict[str, Any]] = []
    raw_total = eligible_bytes = eligible_tensor_count = 0

    # Load original files before timing codec operations.
    for model in models:
        for name, tensor in model["tensors"].items():
            key = model["label"] + "/" + name
            raw = read_tensor(model, tensor)
            raw_cache[key] = raw
            raw_total += len(raw)
            if tensor["dtype"] in TWO_BYTE_DTYPES:
                eligible_bytes += len(raw)
                eligible_tensor_count += 1
            records.append({
                "key": key, "model": model["label"], "name": name,
                "dtype": tensor["dtype"], "shape": tensor["shape"],
                "raw_bytes": len(raw), "raw_sha256": hashlib.sha256(raw).hexdigest(),
            })

    by_model_name = {(e["model"], e["name"]): e for e in records}
    prior_by_schema: dict[str, dict[tuple[str, tuple[int, ...]], str]] = {
        model["label"]: {} for model in models
    }
    reference_pairs = 0
    for entry in records:
        ref_key = None
        if entry["dtype"] in TWO_BYTE_DTYPES:
            if method == "B_intertensor":
                schema = (entry["dtype"], tuple(entry["shape"]))
                ref_key = prior_by_schema[entry["model"]].get(schema)
            elif method == "B_cross_checkpoint" and entry["model"] == models[1]["label"]:
                source_entry = by_model_name.get((models[0]["label"], entry["name"]))
                if (source_entry is not None
                        and source_entry["dtype"] == entry["dtype"]
                        and source_entry["shape"] == entry["shape"]):
                    ref_key = source_entry["key"]
        entry["ref_key"] = ref_key
        if ref_key is not None:
            reference_pairs += 1
        if method == "B_intertensor" and entry["dtype"] in TWO_BYTE_DTYPES:
            schema = (entry["dtype"], tuple(entry["shape"]))
            prior_by_schema[entry["model"]][schema] = entry["key"]

    # 1) Encoding throughput: transform and bitstream generation in memory.
    encode_start = time.perf_counter()
    for entry in records:
        raw = raw_cache[entry["key"]]
        ref_raw = raw_cache.get(entry["ref_key"]) if entry["ref_key"] else None
        if entry["dtype"] in TWO_BYTE_DTYPES:
            bounds = (adaptive_boundaries(raw) if method == "C_adaptive_geometry"
                      else fixed_boundaries(len(raw), 1024 * 1024))
            entry["segments"] = []
            for seg_start, seg_stop in bounds:
                ref_segment = None if ref_raw is None else ref_raw[seg_start:seg_stop]
                encoded = encode_segment(raw[seg_start:seg_stop], ref_segment)
                entry["segments"].append({
                    "raw_start": seg_start, "raw_stop": seg_stop, "data": encoded,
                })
        else:
            entry["segments"] = [{"raw_start": 0, "raw_stop": len(raw), "data": raw}]
    encode_seconds = time.perf_counter() - encode_start

    # 2) Decoding throughput: dependencies are reconstructed in source order.
    decode_start = time.perf_counter()
    restored: dict[str, bytes] = {}
    for entry in records:
        ref_raw = restored.get(entry["ref_key"]) if entry["ref_key"] else None
        pieces = []
        for segment in entry["segments"]:
            seg_start, seg_stop = segment["raw_start"], segment["raw_stop"]
            if entry["dtype"] in TWO_BYTE_DTYPES:
                ref_segment = None if ref_raw is None else ref_raw[seg_start:seg_stop]
                piece = decode_segment(segment["data"], ref_segment)
            else:
                piece = segment["data"]
            if len(piece) != seg_stop - seg_start:
                raise RuntimeError(f"decoded segment length mismatch: {entry['key']}")
            pieces.append(piece)
        rebuilt = b"".join(pieces)
        original = raw_cache[entry["key"]]
        if (rebuilt != original
                or hashlib.sha256(rebuilt).hexdigest() != entry["raw_sha256"]):
            raise RuntimeError(f"bit-exact decode verification failed: {entry['key']}")
        restored[entry["key"]] = rebuilt
    decode_seconds = time.perf_counter() - decode_start

    # Assemble a self-contained research archive with explicit references.
    payload_parts: list[bytes] = []
    manifest_entries = []
    payload_offset = 0
    segment_count = 0
    for entry in records:
        segment_descriptors = []
        for segment in entry["segments"]:
            data = segment["data"]
            segment_descriptors.append({
                "raw_start": segment["raw_start"], "raw_stop": segment["raw_stop"],
                "payload_offset": payload_offset, "payload_length": len(data),
            })
            payload_parts.append(data)
            payload_offset += len(data)
            segment_count += 1
        manifest_entries.append({
            "key": entry["key"], "name": entry["name"], "model": entry["model"],
            "dtype": entry["dtype"], "shape": entry["shape"],
            "raw_bytes": entry["raw_bytes"], "raw_sha256": entry["raw_sha256"],
            "ref_key": entry["ref_key"], "segments": segment_descriptors,
        })
    manifest = json.dumps({
        "format": "RFS2-HYPOTHESIS-RESEARCH-ARCHIVE-1",
        "method": method, "entries": manifest_entries,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    magic = b"RFSXHYP1"
    header = magic + struct.pack("<Q", len(manifest))
    temp_dir = Path(tempfile.mkdtemp(prefix="rfs2-hypothesis-"))
    archive_path = temp_dir / f"{method}.rfsx"
    archive_hash = hashlib.sha256()

    # 3) Write throughput: complete archive, directory, payload and digest footer.
    write_start = time.perf_counter()
    with archive_path.open("wb") as target:
        for block in (header, manifest):
            target.write(block)
            archive_hash.update(block)
        for data in payload_parts:
            target.write(data)
            archive_hash.update(data)
        target.write(archive_hash.digest())
        target.flush()
        os.fsync(target.fileno())
    write_seconds = time.perf_counter() - write_start
    archive_bytes = archive_path.stat().st_size

    # 4) Read throughput: read complete file, parse directory and verify footer.
    read_start = time.perf_counter()
    with archive_path.open("rb") as source:
        read_magic = source.read(8)
        len_raw = source.read(8)
        if read_magic != magic or len(len_raw) != 8:
            raise RuntimeError("experimental archive header invalid")
        manifest_len = struct.unpack("<Q", len_raw)[0]
        if manifest_len > 256 * MIB:
            raise RuntimeError("experimental archive manifest exceeds limit")
        manifest_raw = source.read(manifest_len)
        if len(manifest_raw) != manifest_len:
            raise RuntimeError("truncated experimental archive manifest")
        parsed_manifest = json.loads(manifest_raw.decode("utf-8"))
        remaining = archive_bytes - 24 - manifest_len - 32
        if remaining < 0:
            raise RuntimeError("experimental archive size is invalid")
        payload_read = bytearray()
        digest = hashlib.sha256()
        digest.update(read_magic + len_raw + manifest_raw)
        while remaining:
            block = source.read(min(8 * MIB, remaining))
            if not block:
                raise RuntimeError("truncated experimental archive payload")
            payload_read.extend(block)
            digest.update(block)
            remaining -= len(block)
        footer = source.read(32)
        if len(footer) != 32 or source.read(1):
            raise RuntimeError("experimental archive footer or file length invalid")
        if digest.digest() != footer:
            raise RuntimeError("experimental archive SHA-256 footer mismatch")
        if parsed_manifest.get("format") != "RFS2-HYPOTHESIS-RESEARCH-ARCHIVE-1":
            raise RuntimeError("experimental archive format marker invalid")
    read_seconds = time.perf_counter() - read_start

    # A second decode from bytes actually read from disk verifies I/O artefact.
    archive_decode_start = time.perf_counter()
    disk_restored: dict[str, bytes] = {}
    for entry in parsed_manifest["entries"]:
        ref_raw = disk_restored.get(entry["ref_key"]) if entry["ref_key"] else None
        pieces = []
        for segment in entry["segments"]:
            p0 = segment["payload_offset"]
            p1 = p0 + segment["payload_length"]
            encoded = bytes(payload_read[p0:p1])
            seg_start, seg_stop = segment["raw_start"], segment["raw_stop"]
            if entry["dtype"] in TWO_BYTE_DTYPES:
                ref_segment = None if ref_raw is None else ref_raw[seg_start:seg_stop]
                piece = decode_segment(encoded, ref_segment)
            else:
                piece = encoded
            pieces.append(piece)
        rebuilt = b"".join(pieces)
        if (len(rebuilt) != entry["raw_bytes"]
                or hashlib.sha256(rebuilt).hexdigest() != entry["raw_sha256"]):
            raise RuntimeError(f"disk archive decode verification failed: {entry['key']}")
        disk_restored[entry["key"]] = rebuilt
    archive_decode_seconds = time.perf_counter() - archive_decode_start

    encoded_bytes = sum(len(part) for part in payload_parts)
    metadata_bytes = len(header) + len(manifest) + 32
    result = {
        "logical_bytes": raw_total,
        "eligible_16bit_bytes": eligible_bytes,
        "eligible_tensor_count": eligible_tensor_count,
        "tensor_count": len(records),
        "segment_count": segment_count,
        "reference_pairs": reference_pairs,
        "encoded_payload_bytes": encoded_bytes,
        "metadata_and_footer_bytes": metadata_bytes,
        "archive_bytes": archive_bytes,
        "archive_mib": archive_bytes / MIB,
        "payload_mib": encoded_bytes / MIB,
        "savings_percent": (1.0 - archive_bytes / raw_total) * 100.0,
        "ratio_raw_over_archive": raw_total / archive_bytes if archive_bytes else 1.0,
        "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
        "write_seconds": write_seconds, "read_seconds": read_seconds,
        "archive_decode_seconds": archive_decode_seconds,
        "encode_mib_s": raw_total / MIB / encode_seconds if encode_seconds else 0.0,
        "decode_mib_s": raw_total / MIB / decode_seconds if decode_seconds else 0.0,
        "write_mib_s": raw_total / MIB / write_seconds if write_seconds else 0.0,
        "read_mib_s": raw_total / MIB / read_seconds if read_seconds else 0.0,
        "physical_write_mib_s": archive_bytes / MIB / write_seconds if write_seconds else 0.0,
        "physical_read_mib_s": archive_bytes / MIB / read_seconds if read_seconds else 0.0,
        "archive_decode_mib_s": raw_total / MIB / archive_decode_seconds if archive_decode_seconds else 0.0,
        "mean_segment_bytes": float(np.mean([
            seg["raw_stop"] - seg["raw_start"]
            for entry in records for seg in entry["segments"]
        ])) if segment_count else 0.0,
        "bit_exact_roundtrip": True, "archive_footer_verified": True,
        "timing_scope": {
            "encode": "in-memory transform + bitstream generation; source reads excluded",
            "decode": "in-memory decode; reference tensors must have been reconstructed earlier",
            "write": "custom full research archive write, SHA-256 footer and fsync",
            "read": "complete archive sequential read, manifest parse and SHA-256 footer verification; likely warm OS cache",
            "archive_decode": "decode from bytes read back from disk; reported as additional end-to-end validation",
        },
    }
    archive_path.unlink(missing_ok=True)
    temp_dir.rmdir()
    return result

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--instruct", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-sha256", default=BASE_SHA)
    p.add_argument("--instruct-sha256", default=INSTRUCT_SHA)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    models = [
        parse_safetensors(a.base, "base", a.base_sha256),
        parse_safetensors(a.instruct, "instruct", a.instruct_sha256),
    ]
    if set(models[0]["tensors"]) != set(models[1]["tensors"]):
        raise ValueError("checkpoint tensor inventories differ")
    for model in models:
        for name, tensor in model["tensors"].items():
            other = models[1 if model is models[0] else 0]["tensors"].get(name)
            if other and (tensor["shape"] != other["shape"] or tensor["dtype"] != other["dtype"]):
                continue

    methods = {}
    for method in ("A_bit_topology", "B_intertensor", "B_cross_checkpoint", "C_adaptive_geometry"):
        print(f"RUN {method}", flush=True)
        methods[method] = run_method(models, method)
        print(json.dumps({method: methods[method]}, sort_keys=True), flush=True)

    raw = methods["A_bit_topology"]["logical_bytes"]
    report = {
        "schema": "RFS2-THREE-HYPOTHESES-RESEARCH-V1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu": next((line.split(":", 1)[1].strip()
                         for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), "unknown"),
        },
        "sources": [
            {"label": m["label"], "sha256": m["sha256"],
             "file_bytes": m["size"], "tensor_count": len(m["tensors"])}
            for m in models
        ],
        "logical_bytes": raw,
        "methods": methods,
        "methodology": {
            "codec": "experimental RFS bit-topology prototype; no external compression library",
            "A": "up to two local same-position bit dependencies plus one causal lag per bit plane, searched at offsets from 1 through 4096 words; exact sparse-gap or bit-map residual representation",
            "B": "same exact local predictor with either a prior same-checkpoint tensor of identical schema or the most recent earlier same-checkpoint tensor with identical dtype/shape, or the aligned Base tensor from the other checkpoint; measured as separate runs",
            "C": "same exact local predictor with variable boundaries chosen from 64 KiB bit-plane density/transition signatures; 256 KiB minimum and 1 MiB maximum",
            "limits": [
                "archive is a self-contained research wrapper with complete manifest, payload and SHA-256 footer; it is not the production .rfs2 container",
                "encode/decode are measured in memory; write/read measure the research archive on the runner filesystem",
                "read timing includes complete sequential file read, manifest parse and SHA-256 check; OS page cache is likely warm after write",
                "write/read throughput columns are normalized by original logical tensor bytes; physical archive MiB/s are also present in JSON",
                "the prototype is a research probe, not a claim of novelty or state-of-the-art performance",
            ],
        },
    }
    (a.output_dir / "rfs2_three_hypotheses_results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# RFS2: three weight-structure hypotheses",
        "",
        f"- Logical tensor bytes: {raw / MIB:.2f} MiB",
        "- Sources: official SmolLM2-135M and SmolLM2-135M-Instruct, source SHA-256 verified.",
        "- Round-trip: every coded segment was decoded and checked via SHA-256.",
        "",
        "| Hypothesis | Archive | Savings | Encode MiB/s | Decode MiB/s | Write MiB/s* | Read MiB/s* | Segments | Ref pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    titles = {
        "A_bit_topology": "A — bit dependency topology",
        "B_intertensor": "B — intertensor dependency",
        "B_cross_checkpoint": "B2 — cross-checkpoint reference",
        "C_adaptive_geometry": "C — adaptive geometry",
    }
    for key, title in titles.items():
        v = methods[key]
        lines.append(
            f"| {title} | {v['archive_mib']:.2f} MiB | "
            f"{v['savings_percent']:.2f}% | {v['encode_mib_s']:.1f} | "
            f"{v['decode_mib_s']:.1f} | {v['write_mib_s']:.1f} | "
            f"{v['read_mib_s']:.1f} | {v['segment_count']} | {v['reference_pairs']} |"
        )
    lines += ["", "*Write/read MiB/s are normalized by original logical bytes; JSON also reports physical archive throughput.", "", "## Method limits", ""]
    lines += ["- " + item for item in report["methodology"]["limits"]]
    lines += ["", "## Environment", "",
              f"- CPU: {report['environment']['cpu']}",
              f"- Python: {report['environment']['python']}; NumPy: {report['environment']['numpy']}", ""]
    (a.output_dir / "rfs2_three_hypotheses_results.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
