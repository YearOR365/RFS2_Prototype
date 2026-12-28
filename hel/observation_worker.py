"""RFS2-native document observation workers.

Workers receive only source documents. They never receive or clone the HEL
graph, never open SQLite, and never write model state. Each worker emits one
immutable RFS2 observation shard containing paragraph, sentence and token
columns with exact source byte offsets and provenance.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
from array import array
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from rfs2.reader import RFS2Reader
from rfs2.writer import RFS2Writer


OBSERVATION_FORMAT = "HEL-RFS2-OBSERVATION-SHARD"
OBSERVATION_SCHEMA_VERSION = 1
PUNCTUATION_END = frozenset(".!?。！？؟")
COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})


def _is_han_or_kana(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
    )


def normalize_surface(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def tokenize_surface(text: str) -> list[dict[str, Any]]:
    """Unicode-aware surface segmentation without a fixed vocabulary."""
    result: list[dict[str, Any]] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        start = i
        category = unicodedata.category(ch)
        if _is_han_or_kana(ch):
            i += 1
            while i < len(text) and unicodedata.category(text[i]) in COMBINING_CATEGORIES:
                i += 1
        elif category[0] in {"L", "N"} or category in COMBINING_CATEGORIES:
            i += 1
            while i < len(text):
                nxt = text[i]
                nxt_cat = unicodedata.category(nxt)
                if _is_han_or_kana(nxt):
                    break
                if nxt_cat[0] in {"L", "N"} or nxt_cat in COMBINING_CATEGORIES:
                    i += 1
                    continue
                if nxt in {"'", "’"} and i + 1 < len(text):
                    after = unicodedata.category(text[i + 1])
                    if after[0] in {"L", "N"}:
                        i += 1
                        continue
                break
        else:
            i += 1
            while i < len(text) and unicodedata.category(text[i]) in COMBINING_CATEGORIES:
                i += 1
        form = text[start:i]
        normalized = normalize_surface(form)
        if normalized:
            result.append({
                "form": form,
                "normalized": normalized,
                "char_start": start,
                "char_end": i,
            })
    return result


def iter_paragraph_spans(text: str) -> Iterator[tuple[str, int, int]]:
    cursor = 0
    for match in re.finditer(r"\r?\n[ \t\r]*\r?\n+", text):
        raw = text[cursor:match.start()]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right > left:
            start = cursor + left
            end = cursor + right
            yield text[start:end], start, end
        cursor = match.end()
    raw = text[cursor:]
    left = len(raw) - len(raw.lstrip())
    right = len(raw.rstrip())
    if right > left:
        yield text[cursor + left:cursor + right], cursor + left, cursor + right


def iter_sentence_spans(paragraph: str) -> Iterator[tuple[str, int, int]]:
    start = 0
    for index, char in enumerate(paragraph):
        boundary = False
        if char in PUNCTUATION_END:
            boundary = (
                char in "。！？؟"
                or index + 1 == len(paragraph)
                or paragraph[index + 1].isspace()
            )
        elif char == "\n":
            boundary = True
        if not boundary:
            continue
        end = index + 1
        raw = paragraph[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right > left:
            yield paragraph[start + left:start + right], start + left, start + right
        start = end
    raw = paragraph[start:]
    left = len(raw) - len(raw.lstrip())
    right = len(raw.rstrip())
    if right > left:
        yield paragraph[start + left:start + right], start + left, start + right


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pack_u64(values: Sequence[int]) -> bytes:
    if not values:
        return b""
    import struct
    return struct.pack("<" + "Q" * len(values), *values)


def _pack_u32(values: Sequence[int]) -> bytes:
    if not values:
        return b""
    import struct
    return struct.pack("<" + "I" * len(values), *values)


def _write_text_column(
    writer: RFS2Writer,
    prefix: str,
    values: Sequence[str],
) -> None:
    import struct
    offsets = [0]
    payload = bytearray()
    for value in values:
        raw = value.encode("utf-8")
        payload.extend(raw)
        offsets.append(len(payload))
    writer.add_tensor(
        prefix + ".offsets",
        _pack_u64(offsets),
        dtype="U64",
        shape=(len(offsets),),
        metadata={"encoding": "utf-8", "role": "offsets"},
    )
    writer.add_tensor(
        prefix + ".bytes",
        bytes(payload),
        dtype="U8",
        shape=(len(payload),),
        metadata={"encoding": "utf-8", "role": "payload"},
    )


def _read_numeric(reader: RFS2Reader, name: str, dtype: str) -> list[int]:
    import struct
    raw = reader.read_tensor(name)
    if dtype == "U64":
        return [item[0] for item in struct.iter_unpack("<Q", raw)]
    if dtype == "U32":
        return [item[0] for item in struct.iter_unpack("<I", raw)]
    raise ValueError(f"Unsupported observation dtype: {dtype}")


def _read_text_column(reader: RFS2Reader, prefix: str) -> list[str]:
    import struct
    offsets_raw = reader.read_tensor(prefix + ".offsets")
    payload = reader.read_tensor(prefix + ".bytes")
    offsets = [item[0] for item in struct.iter_unpack("<Q", offsets_raw)]
    if not offsets or offsets[0] != 0 or offsets[-1] != len(payload):
        raise ValueError(f"Invalid text offsets for observation column {prefix}")
    if any(right < left for left, right in zip(offsets, offsets[1:])):
        raise ValueError(f"Non-monotonic text offsets for observation column {prefix}")
    return [
        payload[offsets[i]:offsets[i + 1]].decode("utf-8")
        for i in range(len(offsets) - 1)
    ]


def build_observation_shard(
    document: MappingLike,
    output_path: str | Path,
    *,
    epoch: int,
    document_index: int,
) -> dict[str, Any]:
    """Tokenize one document and commit a verified RFS2 observation shard."""
    text = str(document.get("text", ""))
    source_id = str(document.get("source_id", "")).strip()
    language = str(document.get("language", "")).strip().lower()
    if not source_id:
        raise ValueError("Observation document requires source_id")
    if not language:
        raise ValueError("Observation document requires language")
    if not text:
        raise ValueError(f"Observation document {source_id!r} is empty")
    source_sha256 = str(document.get("source_sha256") or _sha256_text(text))
    actual_sha256 = _sha256_text(text)
    if source_sha256 != actual_sha256:
        raise ValueError(f"Source SHA-256 mismatch for {source_id!r}")

    # Build absolute UTF-8 byte offsets once. Re-encoding every prefix for
    # every token makes observation O(n^2) on long documents.
    char_to_byte = array("Q", [0])
    byte_cursor = 0
    for char in text:
        byte_cursor += len(char.encode("utf-8"))
        char_to_byte.append(byte_cursor)

    paragraphs: list[dict[str, int]] = []
    sentences: list[dict[str, Any]] = []
    tokens: list[dict[str, Any]] = []
    for paragraph_text, paragraph_char_start, paragraph_char_end in iter_paragraph_spans(text):
        paragraph_byte_start = char_to_byte[paragraph_char_start]
        paragraph_byte_end = char_to_byte[paragraph_char_end]
        paragraph_index = len(paragraphs)
        paragraphs.append({
            "char_start": paragraph_char_start,
            "char_end": paragraph_char_end,
            "byte_start": paragraph_byte_start,
            "byte_end": paragraph_byte_end,
        })
        for sentence_text, local_start, local_end in iter_sentence_spans(paragraph_text):
            sentence_char_start = paragraph_char_start + local_start
            sentence_char_end = paragraph_char_start + local_end
            sentence_byte_start = char_to_byte[sentence_char_start]
            sentence_byte_end = char_to_byte[sentence_char_end]
            sentence_index = len(sentences)
            sentences.append({
                "paragraph_index": paragraph_index,
                "char_start": sentence_char_start,
                "char_end": sentence_char_end,
                "byte_start": sentence_byte_start,
                "byte_end": sentence_byte_end,
                "text": sentence_text,
            })
            for token in tokenize_surface(sentence_text):
                token_char_start = sentence_char_start + int(token["char_start"])
                token_char_end = sentence_char_start + int(token["char_end"])
                token_byte_start = char_to_byte[token_char_start]
                token_byte_end = char_to_byte[token_char_end]
                tokens.append({
                    "sentence_index": sentence_index,
                    "char_start": token_char_start,
                    "char_end": token_char_end,
                    "byte_start": token_byte_start,
                    "byte_end": token_byte_end,
                    "form": str(token["form"]),
                    "normalized": str(token["normalized"]),
                })

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": OBSERVATION_FORMAT,
        "schema_version": OBSERVATION_SCHEMA_VERSION,
        "source_id": source_id,
        "source_sha256": source_sha256,
        "language": language,
        "source_byte_count": len(text.encode("utf-8")),
        "document_index": int(document_index),
        "epoch": int(epoch),
        "paragraph_count": len(paragraphs),
        "sentence_count": len(sentences),
        "token_count": len(tokens),
        "offset_unit": "absolute UTF-8 bytes from source start",
    }
    with RFS2Writer(destination, model_metadata=metadata) as writer:
        for field in ("char_start", "char_end", "byte_start", "byte_end"):
            writer.add_tensor(
                f"obs.paragraph.{field}",
                _pack_u64([int(row[field]) for row in paragraphs]),
                dtype="U64",
                shape=(len(paragraphs),),
            )
        for field in ("paragraph_index", "char_start", "char_end", "byte_start", "byte_end"):
            writer.add_tensor(
                f"obs.sentence.{field}",
                _pack_u64([int(row[field]) for row in sentences]),
                dtype="U64",
                shape=(len(sentences),),
            )
        _write_text_column(
            writer, "obs.sentence.text",
            [str(row["text"]) for row in sentences],
        )
        for field in ("sentence_index", "char_start", "char_end", "byte_start", "byte_end"):
            writer.add_tensor(
                f"obs.token.{field}",
                _pack_u64([int(row[field]) for row in tokens]),
                dtype="U64",
                shape=(len(tokens),),
            )
        _write_text_column(
            writer, "obs.token.form",
            [str(row["form"]) for row in tokens],
        )
        _write_text_column(
            writer, "obs.token.normalized",
            [str(row["normalized"]) for row in tokens],
        )
        writer.finalize()

    with RFS2Reader(destination) as reader:
        verification = reader.verify_all()
    return {
        "path": str(destination),
        "source_id": source_id,
        "source_sha256": source_sha256,
        "document_index": int(document_index),
        "paragraphs": len(paragraphs),
        "sentences": len(sentences),
        "tokens": len(tokens),
        "archive_bytes": int(verification["container_bytes"]),
        "integrity": bool(verification["ok"]),
    }


class MappingLike(dict):
    """Pickle-friendly type alias for JSON-like document records."""


def read_observation_shard(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one worker shard into one-document observation records."""
    with RFS2Reader(path) as reader:
        reader.verify_integrity()
        metadata = dict(reader.manifest.get("model", {}))
        if metadata.get("format") != OBSERVATION_FORMAT:
            raise ValueError(f"Not a HEL observation shard: {path}")
        if metadata.get("schema_version") != OBSERVATION_SCHEMA_VERSION:
            raise ValueError("Unsupported HEL observation schema version")
        paragraph_fields = {
            field: _read_numeric(reader, f"obs.paragraph.{field}", "U64")
            for field in ("char_start", "char_end", "byte_start", "byte_end")
        }
        sentence_fields = {
            field: _read_numeric(reader, f"obs.sentence.{field}", "U64")
            for field in ("paragraph_index", "char_start", "char_end", "byte_start", "byte_end")
        }
        sentence_text = _read_text_column(reader, "obs.sentence.text")
        token_fields = {
            field: _read_numeric(reader, f"obs.token.{field}", "U64")
            for field in ("sentence_index", "char_start", "char_end", "byte_start", "byte_end")
        }
        token_forms = _read_text_column(reader, "obs.token.form")
        token_normalized = _read_text_column(reader, "obs.token.normalized")

    paragraph_count = int(metadata.get("paragraph_count", 0))
    sentence_count = int(metadata.get("sentence_count", 0))
    token_count = int(metadata.get("token_count", 0))
    if any(len(values) != paragraph_count for values in paragraph_fields.values()):
        raise ValueError("Observation paragraph tensor lengths disagree")
    if any(len(values) != sentence_count for values in sentence_fields.values()):
        raise ValueError("Observation sentence tensor lengths disagree")
    if len(sentence_text) != sentence_count:
        raise ValueError("Observation sentence text count disagrees")
    if any(len(values) != token_count for values in token_fields.values()):
        raise ValueError("Observation token tensor lengths disagree")
    if len(token_forms) != token_count or len(token_normalized) != token_count:
        raise ValueError("Observation token text count disagrees")

    paragraphs = [
        {field: int(paragraph_fields[field][i]) for field in paragraph_fields}
        for i in range(paragraph_count)
    ]
    sentences = [
        {
            **{field: int(sentence_fields[field][i]) for field in sentence_fields},
            "text": sentence_text[i],
            "tokens": [],
        }
        for i in range(sentence_count)
    ]
    for i in range(token_count):
        sentence_index = int(token_fields["sentence_index"][i])
        if sentence_index >= sentence_count:
            raise ValueError("Observation token references a missing sentence")
        sentences[sentence_index]["tokens"].append({
            "char_start": int(token_fields["char_start"][i]),
            "char_end": int(token_fields["char_end"][i]),
            "byte_start": int(token_fields["byte_start"][i]),
            "byte_end": int(token_fields["byte_end"][i]),
            "form": token_forms[i],
            "normalized": token_normalized[i],
        })
    for sentence in sentences:
        sentence["tokens"].sort(key=lambda row: row["byte_start"])
    return {
        "metadata": metadata,
        "paragraphs": paragraphs,
        "sentences": sentences,
    }


def _worker_task(args: tuple[dict[str, Any], str, int, int]) -> dict[str, Any]:
    document, output_path, epoch, document_index = args
    return build_observation_shard(
        MappingLike(document),
        output_path,
        epoch=epoch,
        document_index=document_index,
    )


def build_observation_shards(
    documents: Sequence[dict[str, Any]],
    work_dir: str | Path,
    *,
    epoch: int,
    first_document_index: int,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Run isolated observation workers; no graph seed is copied to workers."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[dict[str, Any], str, int, int]] = []
    for offset, document in enumerate(documents):
        index = first_document_index + offset
        shard = root / f"observation_{index:08d}.rfs2"
        tasks.append((dict(document), str(shard), int(epoch), index))

    results: list[dict[str, Any]] = []
    if workers == 1 or len(tasks) <= 1:
        for task in tasks:
            results.append(_worker_task(task))
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=context,
        ) as executor:
            futures = [executor.submit(_worker_task, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(key=lambda row: int(row["document_index"]))
    return results


__all__ = [
    "OBSERVATION_FORMAT",
    "OBSERVATION_SCHEMA_VERSION",
    "tokenize_surface",
    "normalize_surface",
    "iter_paragraph_spans",
    "iter_sentence_spans",
    "build_observation_shard",
    "read_observation_shard",
    "build_observation_shards",
]
