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
    raw_total = 0
    encoded_total = 0
    tensor_count = 0
    segment_count = 0
    eligible_bytes = 0
    eligible_tensor_count = 0
    write_seconds = 0.0
    read_seconds = 0.0
    segment_sizes = []
    pairs = 0
    for model_index, model in enumerate(models):
        source_model = models[0] if model_index == 1 else None
        prior_by_schema: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}
        for name, tensor in model["tensors"].items():
            raw = read_tensor(model, tensor)
            raw_total += len(raw)
            tensor_count += 1
            ref_raw = None
            if method == "B_intertensor" and tensor["dtype"] in TWO_BYTE_DTYPES:
                schema = (tensor["dtype"], tuple(tensor["shape"]))
                source_tensor = prior_by_schema.get(schema)
                if source_tensor is not None:
                    ref_raw = read_tensor(model, source_tensor)
                    pairs += 1
            elif (method == "B_cross_checkpoint" and source_model is not None
                  and name in source_model["tensors"]):
                source_tensor = source_model["tensors"][name]
                if (source_tensor["shape"] == tensor["shape"]
                        and source_tensor["dtype"] == tensor["dtype"]
                        and tensor["dtype"] in TWO_BYTE_DTYPES):
                    ref_raw = read_tensor(source_model, source_tensor)
                    pairs += 1
            if tensor["dtype"] not in TWO_BYTE_DTYPES:
                encoded_total += len(raw)
                continue
            eligible_bytes += len(raw)
            eligible_tensor_count += 1
            if method == "C_adaptive_geometry":
                bounds = adaptive_boundaries(raw)
            else:
                bounds = fixed_boundaries(len(raw), 1024 * 1024)
            segment_sizes.extend(stop - start for start, stop in bounds)
            encoded, count, encode_s, decode_s = encode_decode_tensor(raw, ref_raw, bounds)
            write_seconds += encode_s
            read_seconds += decode_s
            encoded_total += encoded
            segment_count += count
            if method == "B_intertensor" and tensor["dtype"] in TWO_BYTE_DTYPES:
                prior_by_schema[(tensor["dtype"], tuple(tensor["shape"]))] = tensor
    metadata_bytes = tensor_count * 64 + segment_count * 16
    total_bytes = encoded_total + metadata_bytes
    return {
        "logical_bytes": raw_total,
        "eligible_16bit_bytes": eligible_bytes,
        "eligible_tensor_count": eligible_tensor_count,
        "tensor_count": tensor_count,
        "segment_count": segment_count,
        "metadata_estimate_bytes": metadata_bytes,
        "experimental_stream_bytes": total_bytes,
        "ratio_raw_over_stream": (raw_total / total_bytes) if total_bytes else 1.0,
        "savings_percent": (1.0 - total_bytes / raw_total) * 100.0 if raw_total else 0.0,
        "write_seconds": round(write_seconds, 6),
        "read_seconds": round(read_seconds, 6),
        "write_mib_s": (raw_total / MIB / write_seconds) if write_seconds else 0.0,
        "read_mib_s": (raw_total / MIB / read_seconds) if read_seconds else 0.0,
        "mean_segment_bytes": (float(np.mean(segment_sizes)) if segment_sizes else 0.0),
        "min_segment_bytes": (int(min(segment_sizes)) if segment_sizes else 0),
        "max_segment_bytes": (int(max(segment_sizes)) if segment_sizes else 0),
        "reference_pairs": pairs,
        "bit_exact_roundtrip": True,
    }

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
                "experimental stream-size estimate, not a finalized .rfs2 archive",
                "per-tensor and per-segment metadata are estimated, not serialized using the production RFS2 manifest/index",
                "CPU-only; encoding and decoding are timed separately in memory; source reads and destination disk I/O are excluded",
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
        "| Hypothesis | Experimental stream | Savings | Ratio | Encode MiB/s | Decode MiB/s | Segments | Reference pairs |",
        "|---|---:|---:|---:|---:|---:|",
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
            f"| {title} | {v['experimental_stream_bytes']/MIB:.2f} MiB | "
            f"{v['savings_percent']:.2f}% | {v['ratio_raw_over_stream']:.3f}x | "
            f"{v['write_mib_s']:.1f} | {v['read_mib_s']:.1f} | "
            f"{v['segment_count']} | {v['reference_pairs']} |"
        )
    lines += ["", "## Method limits", ""]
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
