"""Built-in independent chunk codecs. The registry is intentionally small."""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Codec:
    name: str
    encode: Callable[[bytes, int], bytes]
    decode: Callable[[bytes, int, int], bytes]


def _raw_encode(data: bytes, level: int = 0) -> bytes:
    del level
    return data


def _raw_decode(data: bytes, raw_size: int, max_output: int) -> bytes:
    if raw_size > max_output:
        raise ValueError("Decoded chunk exceeds configured output limit")
    if len(data) != raw_size:
        raise ValueError("RAW chunk stored size does not match raw size")
    return data


def _deflate_encode(data: bytes, level: int = 6) -> bytes:
    if not 0 <= level <= 9:
        raise ValueError("DEFLATE level must be between 0 and 9")
    return zlib.compress(data, level)


def _deflate_decode(data: bytes, raw_size: int, max_output: int) -> bytes:
    if raw_size > max_output:
        raise ValueError("Decoded chunk exceeds configured output limit")
    decoder = zlib.decompressobj()
    # Limit output to declared size + 1 so an adversarial stream cannot
    # expand without bound before its declared length is checked.
    out = decoder.decompress(data, raw_size + 1)
    if len(out) > raw_size:
        raise ValueError("DEFLATE chunk expands beyond declared raw size")
    if decoder.unconsumed_tail:
        raise ValueError("DEFLATE chunk has unconsumed compressed data")
    remaining = raw_size + 1 - len(out)
    tail = decoder.flush(remaining)
    out += tail
    if len(out) != raw_size:
        raise ValueError(f"DEFLATE size mismatch: declared {raw_size}, decoded {len(out)}")
    if not decoder.eof:
        raise ValueError("DEFLATE stream is incomplete")
    if decoder.unused_data:
        raise ValueError("DEFLATE chunk contains trailing bytes")
    return out


CODECS = {
    "raw": Codec("raw", _raw_encode, _raw_decode),
    "deflate": Codec("deflate", _deflate_encode, _deflate_decode),
}


def get_codec(name: str) -> Codec:
    try:
        return CODECS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported codec: {name}") from exc
