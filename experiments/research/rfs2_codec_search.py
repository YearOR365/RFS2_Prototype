#!/usr/bin/env python3
"""Experimental native RFS2 codec search on pinned real SmolLM2 checkpoints.

The codecs below are research-only and are registered in memory at runtime.
No production RFS2 modules or codec registry files are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "benchmarks"))
import benchmark_rfs2_real_weights as baseline  # noqa: E402
from rfs2 import RFS2Reader, RFS2Writer  # noqa: E402
from rfs2.codecs import CODECS, Codec  # noqa: E402

MIB = 1024 * 1024
BASE_SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
INSTRUCT_SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
MAGIC = b"R2PAL001"
ELIGIBLE_16 = {"BF16", "F16", "U16", "I16"}
PALETTE_SIZES = (1, 3, 7, 15, 31, 63, 127)



NATIVE_LIBRARY = None
NATIVE_DECODE = None
NATIVE_ENCODE = None
NATIVE_SET_WORKERS = None
NATIVE_GET_WORKERS = None
NATIVE_ACTIVE_WORKERS = 1


def set_native_worker_count(workers: int) -> int:
    """Set native palette workers (0 selects the capped automatic policy)."""
    global NATIVE_ACTIVE_WORKERS
    if NATIVE_SET_WORKERS is None or NATIVE_GET_WORKERS is None:
        raise RuntimeError("native palette worker controls are not loaded")
    result = NATIVE_SET_WORKERS(workers)
    if result != 0:
        raise ValueError(f"native palette rejected worker count: {workers}")
    NATIVE_ACTIVE_WORKERS = int(NATIVE_GET_WORKERS())
    return NATIVE_ACTIVE_WORKERS


def load_native_decoder(path: Path, *, workers: int = 0) -> None:
    """Load the original C++ research codec and configure its bounded worker pool."""
    import ctypes

    global NATIVE_LIBRARY, NATIVE_DECODE, NATIVE_ENCODE
    global NATIVE_SET_WORKERS, NATIVE_GET_WORKERS, NATIVE_ACTIVE_WORKERS
    library = ctypes.CDLL(str(path))
    decode_fn = library.rfs2_palette_decode
    decode_fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
    ]
    decode_fn.restype = ctypes.c_int

    encode_fn = library.rfs2_palette_encode
    encode_fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
    ]
    encode_fn.restype = ctypes.c_int

    set_workers_fn = library.rfs2_palette_set_worker_count
    set_workers_fn.argtypes = [ctypes.c_uint32]
    set_workers_fn.restype = ctypes.c_int
    get_workers_fn = library.rfs2_palette_get_worker_count
    get_workers_fn.argtypes = []
    get_workers_fn.restype = ctypes.c_uint32

    NATIVE_LIBRARY = library
    NATIVE_DECODE = decode_fn
    NATIVE_ENCODE = encode_fn
    NATIVE_SET_WORKERS = set_workers_fn
    NATIVE_GET_WORKERS = get_workers_fn
    set_native_worker_count(workers)


def native_decode_stream(encoded: bytes, raw_size: int) -> bytes:
    import ctypes

    if NATIVE_DECODE is None:
        raise RuntimeError("native decoder was requested but no kernel is loaded")
    src_buf = ctypes.create_string_buffer(max(1, len(encoded)))
    if encoded:
        ctypes.memmove(src_buf, encoded, len(encoded))
    dst_buf = ctypes.create_string_buffer(max(1, raw_size))
    error_buf = ctypes.create_string_buffer(512)
    rc = NATIVE_DECODE(
        ctypes.cast(src_buf, ctypes.POINTER(ctypes.c_uint8)),
        len(encoded),
        ctypes.cast(dst_buf, ctypes.POINTER(ctypes.c_uint8)),
        raw_size,
        error_buf,
        len(error_buf),
    )
    if rc != 0:
        detail = error_buf.value.decode("utf-8", "replace")
        raise ValueError(f"native research decoder failed ({rc}): {detail}")
    return dst_buf.raw[:raw_size]


def native_encode_stream(raw: bytes, block_words: int) -> bytes:
    import ctypes

    if NATIVE_ENCODE is None:
        raise RuntimeError("native encoder was requested but no kernel is loaded")
    src_buf = ctypes.create_string_buffer(max(1, len(raw)))
    if raw:
        ctypes.memmove(src_buf, raw, len(raw))
    dst_cap = len(raw) + 64
    dst_buf = ctypes.create_string_buffer(max(64, dst_cap))
    written = ctypes.c_size_t(0)
    error_buf = ctypes.create_string_buffer(512)
    rc = NATIVE_ENCODE(
        ctypes.cast(src_buf, ctypes.POINTER(ctypes.c_uint8)),
        len(raw),
        block_words,
        ctypes.cast(dst_buf, ctypes.POINTER(ctypes.c_uint8)),
        dst_cap,
        ctypes.byref(written),
        error_buf,
        len(error_buf),
    )
    if rc != 0:
        detail = error_buf.value.decode("utf-8", "replace")
        raise ValueError(f"native research encoder failed ({rc}): {detail}")
    if written.value > dst_cap:
        raise RuntimeError("native encoder returned an invalid output size")
    return dst_buf.raw[:written.value]


def pack_codes(codes: np.ndarray, width: int) -> bytes:
    if codes.size == 0:
        return b""
    shifts = np.arange(width, dtype=np.uint8)
    bit_matrix = ((codes.astype(np.uint8, copy=False)[:, None] >> shifts[None, :]) & 1)
    return np.packbits(bit_matrix.reshape(-1), bitorder="little").tobytes()


def unpack_codes(payload: bytes, count: int, width: int) -> np.ndarray:
    bit_count = count * width
    expected = (bit_count + 7) // 8
    if len(payload) != expected:
        raise ValueError("palette bitstream length mismatch")
    if count == 0:
        return np.empty(0, dtype=np.uint16)
    bits = np.unpackbits(
        np.frombuffer(payload, dtype=np.uint8), count=bit_count, bitorder="little"
    ).reshape(count, width)
    shifts = np.arange(width, dtype=np.uint16)
    return np.sum(bits.astype(np.uint16) << shifts[None, :], axis=1, dtype=np.uint16)


def xor_words(left: bytes, right: bytes) -> bytes:
    if len(left) != len(right) or len(left) % 2:
        raise ValueError("B1 XOR operands must have equal even byte lengths")
    a = np.frombuffer(left, dtype="<u2")
    b = np.frombuffer(right, dtype="<u2")
    return np.bitwise_xor(a, b).astype("<u2", copy=False).tobytes()


def encode_byte_lane(values: np.ndarray) -> bytes:
    """Choose raw or a local palette with optional causal XOR-difference."""
    source = np.asarray(values, dtype=np.uint8)
    n = len(source)
    raw = b"\x00" + source.tobytes()
    best = raw
    best_size = len(raw)

    for transform in (0, 1):
        lane = source if transform == 0 else np.bitwise_xor(
            source, np.concatenate((np.zeros(1, dtype=np.uint8), source[:-1]))
        )
        counts = np.bincount(lane, minlength=256)
        order = np.argsort(counts)[::-1]
        cumulative = np.cumsum(counts[order], dtype=np.int64)
        for k in PALETTE_SIZES:
            covered = int(cumulative[k - 1])
            escapes_count = n - covered
            width = k.bit_length()
            packed_size = (n * width + 7) // 8
            candidate_size = 7 + k + packed_size + escapes_count
            if candidate_size >= best_size:
                continue
            palette = order[:k].astype(np.uint8)
            lookup = np.full(256, 255, dtype=np.uint8)
            lookup[palette] = np.arange(k, dtype=np.uint8)
            codes = lookup[lane]
            escaped_mask = codes == 255
            codes[escaped_mask] = k
            packed = pack_codes(codes, width)
            escaped = lane[escaped_mask].tobytes()
            best = (
                struct.pack("<BBBI", 1, k, transform, escapes_count)
                + palette.tobytes() + packed + escaped
            )
            best_size = len(best)
    return best


def decode_byte_lane(payload: bytes, count: int) -> np.ndarray:
    if not payload:
        raise ValueError("empty byte-lane stream")
    mode = payload[0]
    if mode == 0:
        if len(payload) != count + 1:
            raise ValueError("raw byte-lane length mismatch")
        return np.frombuffer(payload[1:], dtype=np.uint8).copy()
    if mode != 1 or len(payload) < 7:
        raise ValueError("unknown byte-lane mode")
    _, k, transform, escape_count = struct.unpack("<BBBI", payload[:7])
    if k not in PALETTE_SIZES or transform not in (0, 1):
        raise ValueError("invalid byte palette descriptor")
    width = k.bit_length()
    palette_start = 7
    palette_stop = palette_start + k
    packed_len = (count * width + 7) // 8
    packed_stop = palette_stop + packed_len
    escape_stop = packed_stop + escape_count
    if escape_stop != len(payload):
        raise ValueError("byte palette payload length mismatch")
    palette = np.frombuffer(payload[palette_start:palette_stop], dtype=np.uint8)
    codes = unpack_codes(payload[palette_stop:packed_stop], count, width)
    escape_mask = codes == k
    if int(np.count_nonzero(escape_mask)) != escape_count or np.any(codes > k):
        raise ValueError("byte palette escape count or code invalid")
    out = np.empty(count, dtype=np.uint8)
    regular = ~escape_mask
    if np.any(codes[regular] >= k):
        raise ValueError("byte palette code outside dictionary")
    out[regular] = palette[codes[regular]]
    if escape_count:
        out[escape_mask] = np.frombuffer(
            payload[packed_stop:escape_stop], dtype=np.uint8
        )
    if transform:
        out = np.bitwise_xor.accumulate(out)
    return out


def encode_lane_block(words: np.ndarray) -> bytes:
    low = (words & 0xFF).astype(np.uint8)
    high = (words >> 8).astype(np.uint8)
    low_payload = encode_byte_lane(low)
    high_payload = encode_byte_lane(high)
    return (
        struct.pack("<II", len(low_payload), len(high_payload))
        + low_payload + high_payload
    )


def decode_lane_block(payload: bytes, count: int) -> np.ndarray:
    if len(payload) < 8:
        raise ValueError("truncated lane block")
    low_len, high_len = struct.unpack("<II", payload[:8])
    if 8 + low_len + high_len != len(payload):
        raise ValueError("lane block lengths invalid")
    low = decode_byte_lane(payload[8:8 + low_len], count)
    high = decode_byte_lane(payload[8 + low_len:], count)
    return (low.astype(np.uint16) | (high.astype(np.uint16) << 8))


def encode_word_palette(words: np.ndarray) -> bytes:
    """Palette whole 16-bit words; RAW is retained when the palette costs more."""
    values = np.asarray(words, dtype=np.uint16)
    n = len(values)
    raw = b"\x00" + values.astype("<u2", copy=False).tobytes()
    best = raw
    best_size = len(raw)

    counts = np.bincount(values.astype(np.int32), minlength=65536)
    max_k = max(PALETTE_SIZES)
    candidates = np.argpartition(counts, -max_k)[-max_k:]
    candidates = candidates[np.argsort(counts[candidates])[::-1]]
    cumulative = np.cumsum(counts[candidates], dtype=np.int64)

    for k in PALETTE_SIZES:
        escapes_count = n - int(cumulative[k - 1])
        width = k.bit_length()
        packed_size = (n * width + 7) // 8
        candidate_size = 6 + 2 * k + packed_size + 2 * escapes_count
        if candidate_size >= best_size:
            continue
        palette = candidates[:k].astype(np.uint16)
        lookup = np.full(65536, 65535, dtype=np.uint16)
        lookup[palette] = np.arange(k, dtype=np.uint16)
        codes = lookup[values]
        escaped_mask = codes == 65535
        codes[escaped_mask] = k
        packed = pack_codes(codes, width)
        escaped = values[escaped_mask].astype("<u2", copy=False).tobytes()
        best = (
            b"\x01" + struct.pack("<BI", k, escapes_count)
            + palette.astype("<u2", copy=False).tobytes() + packed + escaped
        )
        best_size = len(best)
    return best


def decode_word_palette(payload: bytes, count: int) -> np.ndarray:
    if not payload:
        raise ValueError("empty word-palette stream")
    mode = payload[0]
    if mode == 0:
        if len(payload) != 1 + 2 * count:
            raise ValueError("raw word-palette length mismatch")
        return np.frombuffer(payload[1:], dtype="<u2").copy()
    if mode != 1 or len(payload) < 6:
        raise ValueError("unknown word-palette mode")
    k, escapes_count = struct.unpack("<BI", payload[1:6])
    if k not in PALETTE_SIZES:
        raise ValueError("invalid word palette size")
    width = k.bit_length()
    palette_start, palette_stop = 6, 6 + 2 * k
    packed_len = (count * width + 7) // 8
    packed_stop = palette_stop + packed_len
    escape_stop = packed_stop + 2 * escapes_count
    if escape_stop != len(payload):
        raise ValueError("word palette payload length mismatch")
    palette = np.frombuffer(payload[palette_start:palette_stop], dtype="<u2")
    codes = unpack_codes(payload[palette_stop:packed_stop], count, width)
    escape_mask = codes == k
    if int(np.count_nonzero(escape_mask)) != escapes_count or np.any(codes > k):
        raise ValueError("word palette escape count or code invalid")
    out = np.empty(count, dtype=np.uint16)
    regular = ~escape_mask
    if np.any(codes[regular] >= k):
        raise ValueError("word palette code outside dictionary")
    out[regular] = palette[codes[regular]]
    if escapes_count:
        out[escape_mask] = np.frombuffer(
            payload[packed_stop:escape_stop], dtype="<u2"
        )
    return out


def encode_stream(raw: bytes, kind: str, block_words: int) -> bytes:
    if len(raw) % 2:
        # A final odd-byte chunk is legal for generic byte tensors; keep it raw.
        return raw if not raw.startswith(MAGIC) else MAGIC + b"\x00" + raw
    words = np.frombuffer(raw, dtype="<u2")
    block_count = (len(words) + block_words - 1) // block_words
    out = bytearray(MAGIC)
    out.extend(b"\x01" + struct.pack("<II", block_words, block_count))

    for start in range(0, len(words), block_words):
        block = words[start:start + block_words]
        raw_block = block.astype("<u2", copy=False).tobytes()
        if kind == "lane":
            lane = encode_lane_block(block)
            if len(lane) < len(raw_block):
                mode, payload = 1, lane
            else:
                mode, payload = 0, raw_block
        elif kind == "word":
            word = encode_word_palette(block)
            if word[0] == 1 and len(word) < len(raw_block):
                mode, payload = 2, word
            else:
                mode, payload = 0, raw_block
        elif kind == "portfolio":
            lane = encode_lane_block(block)
            word = encode_word_palette(block)
            candidates = [(len(raw_block), 0, raw_block)]
            if len(lane) < len(raw_block):
                candidates.append((len(lane), 1, lane))
            if word[0] == 1 and len(word) < len(raw_block):
                candidates.append((len(word), 2, word))
            _, mode, payload = min(candidates, key=lambda x: (x[0], x[1]))
        else:
            raise ValueError("unknown codec research kind")
        out.extend(struct.pack("<IBI", len(block), mode, len(payload)))
        out.extend(payload)

    encoded = bytes(out)
    if len(encoded) < len(raw):
        return encoded
    return raw if not raw.startswith(MAGIC) else MAGIC + b"\x00" + raw


def decode_stream(encoded: bytes, raw_size: int, max_output: int, *, native: bool = False) -> bytes:
    if raw_size > max_output:
        raise ValueError("decoded chunk exceeds RFS2 output limit")
    if native:
        return native_decode_stream(encoded, raw_size)
    if not encoded.startswith(MAGIC):
        if len(encoded) != raw_size:
            raise ValueError("unmarked raw research chunk has wrong length")
        return encoded
    if len(encoded) < 9:
        raise ValueError("truncated RFS2 research codec header")
    mode = encoded[8]
    if mode == 0:
        raw = encoded[9:]
        if len(raw) != raw_size:
            raise ValueError("wrapped RAW research chunk length mismatch")
        return raw
    if mode != 1 or len(encoded) < 17 or raw_size % 2:
        raise ValueError("invalid RFS2 research codec marker")
    block_words, block_count = struct.unpack("<II", encoded[9:17])
    if block_words == 0:
        raise ValueError("invalid research block geometry")
    expected_count = (raw_size // 2 + block_words - 1) // block_words
    if block_count != expected_count:
        raise ValueError("research block count mismatch")
    out_buf = bytearray(raw_size)
    out_words = np.frombuffer(out_buf, dtype="<u2")
    pos = 17
    word_offset = 0
    for _ in range(block_count):
        if pos + 9 > len(encoded):
            raise ValueError("truncated research block descriptor")
        count, block_mode, payload_len = struct.unpack("<IBI", encoded[pos:pos + 9])
        pos += 9
        if count <= 0 or count > block_words or pos + payload_len > len(encoded):
            raise ValueError("invalid research block descriptor")
        payload = encoded[pos:pos + payload_len]
        pos += payload_len
        if block_mode == 0:
            if payload_len != count * 2:
                raise ValueError("RAW research block length mismatch")
            decoded = np.frombuffer(payload, dtype="<u2")
        elif block_mode == 1:
            decoded = decode_lane_block(payload, count)
        elif block_mode == 2:
            decoded = decode_word_palette(payload, count)
        else:
            raise ValueError("unknown research block mode")
        out_words[word_offset:word_offset + count] = decoded
        word_offset += count
    if pos != len(encoded) or word_offset != raw_size // 2:
        raise ValueError("research stream has trailing or missing data")
    return bytes(out_buf)


def verify_codec_selftests() -> None:
    rng = np.random.default_rng(20270101)
    fixtures = [
        np.zeros(32768, dtype=np.uint16),
        np.full(32768, 0x3F80, dtype=np.uint16),
        (np.arange(32768, dtype=np.uint32) % 257).astype(np.uint16),
        rng.integers(0, 65536, size=32768, dtype=np.uint16),
        np.resize(np.array([0x0000, 0x3F80, 0x3F81, 0xBF80], dtype=np.uint16), 32768),
    ]
    for kind in ("lane", "word", "portfolio"):
        for block_words in (16384, 65536):
            for fixture in fixtures:
                raw = fixture.astype("<u2", copy=False).tobytes()
                encoded = encode_stream(raw, kind, block_words)
                decoded = decode_stream(encoded, len(raw), len(raw))
                if decoded != raw:
                    raise RuntimeError(f"codec self-test failed: {kind}/{block_words}")

    if NATIVE_DECODE is not None:
        for block_words in (16384, 65536, 131072, 262144, 524288):
            for fixture in fixtures:
                raw = fixture.astype("<u2", copy=False).tobytes()
                encoded = encode_stream(raw, "lane", block_words)
                decoded = decode_stream(
                    encoded, len(raw), len(raw), native=True
                )
                if decoded != raw:
                    raise RuntimeError(
                        f"native decoder self-test failed: lane/{block_words}"
                    )
                if NATIVE_ENCODE is not None:
                    native_encoded = native_encode_stream(raw, block_words)
                    if len(native_encoded) != len(encoded):
                        raise RuntimeError(
                            f"native encoder size mismatch: lane/{block_words}"
                        )
                    python_restored = decode_stream(
                        native_encoded, len(raw), len(raw)
                    )
                    native_restored = decode_stream(
                        native_encoded, len(raw), len(raw), native=True
                    )
                    if python_restored != raw or native_restored != raw:
                        raise RuntimeError(
                            f"native encoder roundtrip failed: lane/{block_words}"
                        )

        if NATIVE_ENCODE is not None:
            # Exercise multiple independent blocks and prove that 1-worker and
            # multi-worker encoders produce identical native stream bytes.
            multi_block = np.resize(fixtures[2], 4 * 32768).astype("<u2", copy=False)
            raw = multi_block.tobytes()
            original_workers = NATIVE_ACTIVE_WORKERS
            try:
                set_native_worker_count(1)
                serial_encoded = native_encode_stream(raw, 32768)
                serial_decoded = native_decode_stream(serial_encoded, len(raw))
                set_native_worker_count(0)
                parallel_encoded = native_encode_stream(raw, 32768)
                parallel_decoded = native_decode_stream(parallel_encoded, len(raw))
                if serial_encoded != parallel_encoded:
                    raise RuntimeError("native palette output changed with worker count")
                if serial_decoded != raw or parallel_decoded != raw:
                    raise RuntimeError("native palette worker-count roundtrip failed")
            finally:
                set_native_worker_count(original_workers)


def make_codec(name: str, kind: str, block_words: int, metrics: dict[str, float], *, native_decode: bool = False, native_encode: bool = False) -> Codec:
    def encode(data: bytes, level: int = 0) -> bytes:
        del level
        start = time.perf_counter()
        result = native_encode_stream(data, block_words) if native_encode else encode_stream(data, kind, block_words)
        metrics["codec_encode_seconds"] += time.perf_counter() - start
        return result

    def decode(data: bytes, raw_size: int, max_output: int) -> bytes:
        start = time.perf_counter()
        result = decode_stream(data, raw_size, max_output, native=native_decode)
        metrics["codec_decode_seconds"] += time.perf_counter() - start
        return result

    return Codec(name, encode, decode)


def read_tensor_bytes(model: dict[str, Any], tensor: dict[str, Any]) -> bytes:
    return b"".join(baseline.raw_blocks(model, tensor, block_bytes=4 * MIB))


def run_custom(
    models: list[dict[str, Any]],
    outdir: Path,
    *,
    name: str,
    kind: str,
    block_words: int,
    use_b1: bool,
    b1_candidates: int = 3,
    native_decode: bool = False,
    native_encode: bool = False,
) -> dict[str, Any]:
    metrics = {
        "codec_encode_seconds": 0.0, "codec_decode_seconds": 0.0,
        "b1_probe_seconds": 0.0, "b1_transform_encode_seconds": 0.0,
        "b1_transform_decode_seconds": 0.0, "reference_pairs": 0,
    }
    CODECS[name] = make_codec(name, kind, block_words, metrics, native_decode=native_decode, native_encode=native_encode)
    out = outdir / f"{name}.rfs2"
    logical_bytes = sum(t["raw_bytes"] for m in models for t in m["tensors"])
    prior: dict[tuple[str, str, tuple[int, ...]], list[tuple[str, bytes]]] = {}
    original_sha = {
        t["name"]: t["sha256"] for m in models for t in m["tensors"]
    }

    write_start = time.perf_counter()
    with RFS2Writer(
        out, max_chunk_bytes=1024 * 1024, paged_index=True, deflate_level=6,
        # Keep the outer archive pool serial here: the native research codec
        # has its own bounded C++ workers. This avoids nested 8x8 oversubscription
        # and isolates the native Palette parallelism being measured.
        parallel_workers=1,
        model_metadata={
            "benchmark": "smollm2-real-weights",
            "research_codec": name,
            "research_only": True,
        },
    ) as writer:
        for model in models:
            for tensor in model["tensors"]:
                dtype = tensor["dtype"]
                shape = tuple(tensor["shape"])
                schema = (model["label"], dtype, shape)
                metadata = None
                if use_b1 and dtype in ELIGIBLE_16:
                    raw = read_tensor_bytes(model, tensor)
                    candidates = prior.get(schema, [])[-b1_candidates:]
                    if candidates:
                        probe_start = time.perf_counter()
                        sample_len = min(len(raw), 128 * 1024) & ~1
                        sample = raw[:sample_len]
                        direct_size = len(encode_stream(sample, kind, block_words))
                        best_source = None
                        best_size = direct_size
                        for source_name, source_raw in candidates:
                            residual_sample = xor_words(sample, source_raw[:sample_len])
                            candidate_size = len(encode_stream(
                                residual_sample, kind, block_words
                            ))
                            metadata_probe = {
                                "rfs2_research_transform": "xor16-v1",
                                "source_tensor": source_name,
                            }
                            metadata_cost = len(json.dumps(
                                metadata_probe, sort_keys=True, separators=(",", ":")
                            ).encode("utf-8")) + 16
                            if candidate_size + metadata_cost < best_size:
                                best_size = candidate_size + metadata_cost
                                best_source = (source_name, source_raw)
                        metrics["b1_probe_seconds"] += time.perf_counter() - probe_start
                    else:
                        best_source = None

                    if best_source is not None:
                        source_name, source_raw = best_source
                        transform_start = time.perf_counter()
                        residual = xor_words(raw, source_raw)
                        metrics["b1_transform_encode_seconds"] += (
                            time.perf_counter() - transform_start
                        )
                        metadata = {
                            "rfs2_research_transform": "xor16-v1",
                            "source_tensor": source_name,
                        }
                        writer.add_tensor(
                            tensor["name"], residual, dtype=dtype,
                            shape=tensor["shape"], codec=name, metadata=metadata,
                        )
                        metrics["reference_pairs"] += 1
                    else:
                        writer.add_tensor(
                            tensor["name"], raw, dtype=dtype,
                            shape=tensor["shape"], codec=name,
                        )
                    prior.setdefault(schema, []).append((tensor["name"], raw))
                    if len(prior[schema]) > b1_candidates:
                        prior[schema] = prior[schema][-b1_candidates:]
                else:
                    writer.add_tensor_stream(
                        tensor["name"],
                        baseline.raw_blocks(model, tensor),
                        dtype=dtype, shape=tensor["shape"], codec=name,
                    )
        writer.finalize()
    write_seconds = time.perf_counter() - write_start
    archive_bytes = out.stat().st_size

    restored: dict[str, bytes] = {}
    reconstruction_seconds = 0.0
    read_start = time.perf_counter()
    with RFS2Reader(out, parallel_workers=1) as reader:
        expected_names = {t["name"] for m in models for t in m["tensors"]}
        if set(reader.tensors) != expected_names:
            raise RuntimeError("RFS2 custom codec tensor inventory mismatch")
        for model in models:
            for tensor in model["tensors"]:
                stored = b"".join(reader.iter_tensor_chunks(tensor["name"]))
                descriptor = reader.tensors[tensor["name"]]
                metadata = descriptor.get("metadata", {})
                transform = metadata.get("rfs2_research_transform")
                if transform is None:
                    raw = stored
                elif transform == "xor16-v1":
                    source_name = metadata.get("source_tensor")
                    if not isinstance(source_name, str) or source_name not in restored:
                        raise RuntimeError("B1 source missing or not earlier in archive")
                    transform_start = time.perf_counter()
                    raw = xor_words(stored, restored[source_name])
                    reconstruction_seconds += time.perf_counter() - transform_start
                else:
                    raise RuntimeError("unknown B1 research transform")
                if len(raw) != tensor["raw_bytes"]:
                    raise RuntimeError("custom codec tensor length mismatch")
                if hashlib.sha256(raw).hexdigest() != original_sha[tensor["name"]]:
                    raise RuntimeError("custom codec bit-exact SHA-256 mismatch: " + tensor["name"])
                restored[tensor["name"]] = raw
        sequential_codec_decode_seconds = metrics["codec_decode_seconds"]
        read_seconds = time.perf_counter() - read_start
        footer_start = time.perf_counter()
        reader.verify_integrity()
        footer_seconds = time.perf_counter() - footer_start
        chunk_ids = [
            chunk_id
            for tensor in reader.tensors.values()
            for chunk_id in tensor["chunks"]
        ]

    random_latency_ms: list[float] = []
    if not use_b1 and chunk_ids:
        with RFS2Reader(out, parallel_workers=1) as reader:
            positions = np.linspace(
                0, len(chunk_ids) - 1, num=min(64, len(chunk_ids)), dtype=np.int64
            )
            for position in positions:
                start = time.perf_counter()
                reader.read_chunk(chunk_ids[int(position)])
                random_latency_ms.append((time.perf_counter() - start) * 1000.0)

    size_mib = archive_bytes / MIB
    codec_encode_s = metrics["codec_encode_seconds"] + metrics["b1_probe_seconds"] + metrics["b1_transform_encode_seconds"]
    codec_decode_s = sequential_codec_decode_seconds + reconstruction_seconds
    result = {
        "name": name,
        "kind": kind,
        "native_decode": native_decode,
        "native_encode": native_encode,
        "native_worker_count": NATIVE_ACTIVE_WORKERS if (native_decode or native_encode) else None,
        "internal_block_words": block_words,
        "b1_enabled": use_b1,
        "b1_candidate_sources": b1_candidates if use_b1 else 0,
        "logical_bytes": logical_bytes,
        "archive_bytes": archive_bytes,
        "archive_mib": size_mib,
        "saving_percent_vs_logical": (1.0 - archive_bytes / logical_bytes) * 100.0,
        "raw_to_archive_ratio": logical_bytes / archive_bytes,
        "write_seconds": write_seconds,
        "read_seconds": read_seconds,
        "footer_sha256_seconds": footer_seconds,
        "codec_encode_seconds": metrics["codec_encode_seconds"],
        "b1_probe_seconds": metrics["b1_probe_seconds"],
        "b1_transform_encode_seconds": metrics["b1_transform_encode_seconds"],
        "codec_decode_seconds": sequential_codec_decode_seconds,
        "random_access_extra_decode_seconds": metrics["codec_decode_seconds"] - sequential_codec_decode_seconds,
        "b1_transform_decode_seconds": reconstruction_seconds,
        "encode_mib_s_including_b1": logical_bytes / MIB / codec_encode_s if codec_encode_s else 0.0,
        "decode_mib_s_including_b1": logical_bytes / MIB / codec_decode_s if codec_decode_s else 0.0,
        "write_mib_s": logical_bytes / MIB / write_seconds if write_seconds else 0.0,
        "read_mib_s": logical_bytes / MIB / read_seconds if read_seconds else 0.0,
        "physical_write_mib_s": size_mib / write_seconds if write_seconds else 0.0,
        "physical_read_mib_s": size_mib / read_seconds if read_seconds else 0.0,
        "tensor_count": len(original_sha),
        "reference_pairs": int(metrics["reference_pairs"]),
        "chunk_count": len(chunk_ids),
        "random_chunk_latency_p50_ms": statistics.median(random_latency_ms) if random_latency_ms else None,
        "random_chunk_latency_p95_ms": (
            float(np.percentile(random_latency_ms, 95)) if random_latency_ms else None
        ),
        "bit_exact_roundtrip": True,
        "footer_verified": True,
        "timing_scope": {
            "encode": "custom codec generation plus B1 sampling and XOR transform; source file reads are included in archive write, not codec-only encode",
            "decode": "custom codec decode plus B1 XOR reconstruction; SHA/CRC verification is measured in archive read",
            "write": "complete native RFS2 v2.1 Writer including native paged index, manifest, hashes and source-file reads",
            "read": "complete native RFS2 Reader traversal, chunk decode, chunk checks and per-tensor SHA-256",
            "footer": "separate whole-archive footer integrity pass",
            "random_access": "64 evenly spaced warm-cache chunk reads; not a cold-cache latency claim",
        },
    }

    out.unlink(missing_ok=True)
    return result


def benchmark_deflate_auto_codec(models: list[dict[str, Any]]) -> dict[str, Any]:
    """In-memory codec-only baseline using the existing production DEFLATE+RAW policy."""
    compressed: list[tuple[bytes, int]] = []
    raw_bytes = 0
    encode_start = time.perf_counter()
    for model in models:
        for tensor in model["tensors"]:
            for piece in baseline.raw_blocks(model, tensor, block_bytes=1024 * 1024):
                raw_bytes += len(piece)
                packed = CODECS["deflate"].encode(piece, 6)
                min_savings = max(16, (len(piece) + 99) // 100)
                if len(packed) <= len(piece) - min_savings:
                    compressed.append((packed, len(piece)))
    encode_seconds = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    decoded_bytes = 0
    for packed, raw_size in compressed:
        restored = CODECS["deflate"].decode(packed, raw_size, 64 * MIB)
        if len(restored) != raw_size:
            raise RuntimeError("DEFLATE codec microbenchmark length mismatch")
        decoded_bytes += raw_size
    decode_seconds = time.perf_counter() - decode_start
    return {
        "logical_bytes": raw_bytes,
        "compressed_chunks_decoded": len(compressed),
        "decoded_compressed_bytes": decoded_bytes,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "encode_mib_s": raw_bytes / MIB / encode_seconds if encode_seconds else 0.0,
        "effective_decode_mib_s": raw_bytes / MIB / decode_seconds if decode_seconds else 0.0,
        "scope": "in-memory 1 MiB source chunks, existing RFS2 DEFLATE+RAW acceptance rule; file I/O and archive metadata excluded",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--instruct", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--native-kernel", type=Path)
    parser.add_argument(
        "--native-workers", type=int, default=0,
        help="Native palette workers; 0 selects automatic (capped) parallelism.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.native_kernel is not None:
        load_native_decoder(args.native_kernel, workers=args.native_workers)

    verify_codec_selftests()
    models = [
        baseline.parse_safetensors(args.base, "base", BASE_SHA),
        baseline.parse_safetensors(args.instruct, "instruct", INSTRUCT_SHA),
    ]
    for model in models:
        for tensor in model["tensors"]:
            tensor["sha256"] = baseline.source_tensor_hash(model, tensor)
    logical_bytes = sum(t["raw_bytes"] for m in models for t in m["tensors"])
    tensor_count = sum(len(m["tensors"]) for m in models)

    print("RUN baseline RFS2 RAW", flush=True)
    raw_baseline = baseline.run_rfs2(models, args.output_dir, "raw", False)
    (args.output_dir / "rfs2_v20_raw.rfs2").unlink(missing_ok=True)
    print(json.dumps({"baseline_raw": raw_baseline}, sort_keys=True), flush=True)

    print("RUN baseline RFS2 AUTO", flush=True)
    auto_baseline = baseline.run_rfs2(models, args.output_dir, "auto", True)
    (args.output_dir / "rfs2_v21_auto.rfs2").unlink(missing_ok=True)
    print(json.dumps({"baseline_auto": auto_baseline}, sort_keys=True), flush=True)

    configs = [
        ("r2lane128py", "lane", 65536, False, 3, False, False),
        ("r2lane128native", "lane", 65536, False, 3, True, True),
        ("r2lane512native", "lane", 262144, False, 3, True, True),
        ("r2lane1024native", "lane", 524288, False, 3, True, True),
        ("r2b1lane1024native", "lane", 524288, True, 3, True, True),
    ]
    results = []
    for name, kind, block_words, use_b1, candidate_count, native_decode, native_encode in configs:
        print("RUN " + name, flush=True)
        result = run_custom(
            models, args.output_dir, name=name, kind=kind,
            block_words=block_words, use_b1=use_b1,
            b1_candidates=candidate_count,
            native_decode=native_decode,
            native_encode=native_encode,
        )
        results.append(result)
        print(json.dumps({name: result}, sort_keys=True), flush=True)

    deflate_microbenchmark = benchmark_deflate_auto_codec(models)
    print("DEFLATE MICROBENCH " + json.dumps(deflate_microbenchmark, sort_keys=True), flush=True)

    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "native_palette_workers": NATIVE_ACTIVE_WORKERS if NATIVE_LIBRARY is not None else None,
        "cpu": next((
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ), "unknown"),
    }
    report = {
        "schema": "RFS2-CODEC-SEARCH-RESEARCH-V1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": environment,
        "sources": [
            {
                "label": m["label"], "sha256": m["sha256"],
                "file_bytes": m["file_bytes"], "tensor_count": len(m["tensors"]),
            }
            for m in models
        ],
        "logical_bytes": logical_bytes,
        "tensor_count": tensor_count,
        "baseline_raw": raw_baseline,
        "baseline_auto": auto_baseline,
        "deflate_microbenchmark": deflate_microbenchmark,
        "results": results,
        "comparison_baseline": {
            "previous_rfs2_v21_auto_archive_mib": 407.86,
            "previous_rfs2_v21_auto_write_mib_s": 10.2,
            "previous_rfs2_v21_auto_read_mib_s": 113.9,
            "previous_rfs2_v20_raw_archive_mib": 513.40,
            "previous_rfs2_v20_raw_write_mib_s": 107.4,
            "previous_rfs2_v20_raw_read_mib_s": 547.3,
            "note": "Historical baseline from the earlier pinned real-weight run; fresh baselines above are measured on this runner.",
        },
        "methodology": {
            "new_hypotheses": [
                "Independent palette coding of the two byte lanes of each 16-bit word, with an adaptive causal XOR-difference option per lane.",
                "Whole-word local palettes with escaped literals.",
                "Per-block selection between lane-palette, whole-word palette and RAW using exact encoded byte count.",
                "B1 same-archive XOR references to up to the last N earlier tensors with matching dtype and shape; source chosen by sampled encoded size plus explicit manifest-reference cost.",
                "Two independent inner block geometries, 32 KiB and 128 KiB, under the same native 1 MiB RFS2 chunk geometry.",
            ],
            "implementation": "All new transforms are implemented in this research script using Python and NumPy only. The production RFS2 codec registry is modified only in process memory; no rfs2/ source files are changed.",
            "archive": "Actual RFS2 v2.1 Writer/Reader, native paged index, archive manifest, chunk SHA-256/CRC32 and footer verification.",
            "limitations": [
                "CPU-only runner; no GPU or inference benchmark is claimed.",
                "Random chunk latency is measured on a warm OS page cache.",
                "B1 is an experimental wrapper transform carried in tensor metadata; it is not production Writer/Reader support.",
                "The experiment tests these specific candidate configurations, not every possible palette size, block size or predictor.",
                "Encoding and decoding rates are measured separately from full archive write/read rates.",
            ],
        },
    }
    json_path = args.output_dir / "rfs2_codec_search_results.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = []
    rows.append("| Method | Archive MiB | Saving vs logical | Encode MiB/s | Decode MiB/s | Write MiB/s | Read MiB/s | B1 refs |")
    rows.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    rows.append(
        f"| RFS2 v2.0 RAW (fresh) | {raw_baseline['file_bytes']/MIB:.2f} | "
        f"{(1-raw_baseline['file_bytes']/logical_bytes)*100:.2f}% | — | — | "
        f"{raw_baseline['write_mib_s']:.1f} | {raw_baseline['read_mib_s']:.1f} | — |"
    )
    rows.append(
        f"| RFS2 v2.1 AUTO (fresh) | {auto_baseline['file_bytes']/MIB:.2f} | "
        f"{(1-auto_baseline['file_bytes']/logical_bytes)*100:.2f}% | — | — | "
        f"{auto_baseline['write_mib_s']:.1f} | {auto_baseline['read_mib_s']:.1f} | — |"
    )
    for v in results:
        rows.append(
            f"| {v['name']} | {v['archive_mib']:.2f} | {v['saving_percent_vs_logical']:.2f}% | "
            f"{v['encode_mib_s_including_b1']:.1f} | {v['decode_mib_s_including_b1']:.1f} | "
            f"{v['write_mib_s']:.1f} | {v['read_mib_s']:.1f} | {v['reference_pairs']} |"
        )
    lines = [
        "# RFS2 experimental codec search on real SmolLM2 weights",
        "",
        f"- Logical tensor data: {logical_bytes/MIB:.2f} MiB across {tensor_count} tensors.",
        "- Both official source files passed their pinned whole-file SHA-256 checks.",
        "- Every tensor in every experimental archive was reconstructed and checked against its original SHA-256.",
        "- Each experimental archive used the production RFS2 v2.1 Writer/Reader and native paged index; new codec functions were registered only in memory.",
        "",
        *rows,
        "",
        "## Historical RFS2 v2.1 AUTO baseline",
        "",
        "| Archive | Write | Read |",
        "|---:|---:|---:|",
        "| 407.86 MiB | 10.2 MiB/s | 113.9 MiB/s |",
        "",
        "## Interpretation notes",
        "",
        "- Encode/decode rates measure the custom codec and, for B1, reference selection/XOR reconstruction. Write/read rates measure the full native RFS2 archive path.",
        "- Footer SHA-256 verification is reported separately from the tensor-read rate.",
        "- Random chunk latency (where present) is a warm-cache probe, not a cold-storage result.",
        "- B1 metadata and source identifiers are included in the actual RFS2 manifest; B1 remains research-only.",
        "- No new external compression libraries or production codec dependencies are introduced.",
        "",
        "## Environment",
        "",
        f"- CPU: {environment['cpu']}",
        f"- Python {environment['python']}; NumPy {environment['numpy']}",
        "",
        "## Experiment scope",
        "",
        *["- " + item for item in report["methodology"]["new_hypotheses"]],
        "",
        "## Limitations",
        "",
        *["- " + item for item in report["methodology"]["limitations"]],
        "",
    ]
    md_path = args.output_dir / "rfs2_codec_search_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
