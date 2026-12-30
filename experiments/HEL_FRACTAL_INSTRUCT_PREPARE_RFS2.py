from __future__ import annotations

import argparse
import array
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from rfs2.hel_native_store import RFS2HelStore, TensorPayload

DATA_FAMILY_ID = "hel.fractal-instruct.dataset"
DATA_FORMAT = "HEL-FRACTAL-INSTRUCT-RFS2-DATA-v1"
BOS_ID = 257
EOS_ID = 256
DEFAULT_SOURCE = Path("datasets/raw/russian_instructions_2_cleaned.jsonl")
DEFAULT_STORE = Path("experiments/hel_fractal_instruct_rfs2/data_store")


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(part for part in (_text(item) for item in value) if part)
    if isinstance(value, dict):
        for key in ("content", "text", "value", "answer", "output"):
            if key in value:
                found = _text(value[key])
                if found:
                    return found
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _first_nonempty(item: dict[str, Any], names: Iterable[str]) -> str:
    for name in names:
        if name in item:
            value = _text(item[name])
            if value:
                return value
    return ""


def _normalise_role(value: Any) -> str:
    role = str(value or "user").strip().lower()
    if role in {"human", "user", "prompt", "instruction"}:
        return "user"
    if role in {"assistant", "gpt", "bot", "model", "chatgpt"}:
        return "assistant"
    if role in {"system", "developer"}:
        return "system"
    return "user"


def extract_instruction_pair(item: dict[str, Any]) -> tuple[str, str] | None:
    """Accept Alpaca, prompt/completion, QA and common chat JSONL schemas."""
    # Keep RFS2-rehydrated serialized prompts byte-for-byte unchanged.
    if "_hel_serialized_prompt" in item or "_hel_serialized_answer" in item:
        prompt = item.get("_hel_serialized_prompt")
        answer = item.get("_hel_serialized_answer")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            return None
        if not prompt or not answer:
            return None
        return prompt, answer
    messages = item.get("messages")
    if not isinstance(messages, list):
        messages = item.get("conversations")
    if isinstance(messages, list) and messages:
        parsed: list[tuple[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = _normalise_role(
                message.get("role", message.get("from", message.get("speaker")))
            )
            text = _first_nonempty(message, ("content", "value", "text", "message"))
            if text:
                parsed.append((role, text))
        assistant_positions = [
            index for index, (role, _) in enumerate(parsed) if role == "assistant"
        ]
        if assistant_positions:
            answer_index = assistant_positions[-1]
            answer = parsed[answer_index][1]
            history = parsed[:answer_index]
            role_labels = {
                "system": "Система",
                "user": "Инструкция",
                "assistant": "Предыдущий ответ",
            }
            prompt_parts = [
                f"### {role_labels[role]}:\n{text}"
                for role, text in history
            ]
            if prompt_parts and answer:
                prompt = "\n".join(prompt_parts) + "\n### Ответ:\n"
                return prompt, answer


    instruction = _first_nonempty(
        item, ("instruction", "task", "question", "query", "prompt", "user")
    )
    answer = _first_nonempty(
        item, ("output", "response", "answer", "completion", "target", "assistant")
    )
    context = _first_nonempty(item, ("input", "context", "additional_context"))
    system = _first_nonempty(item, ("system", "system_prompt"))

    if instruction and answer:
        parts: list[str] = []
        if system:
            parts.append("### Система:\n" + system)
        parts.append("### Инструкция:\n" + instruction)
        if context:
            parts.append("### Контекст:\n" + context)
        prefix = "\n".join(parts) + "\n### Ответ:\n"
        return prefix, answer

    if answer and context:
        return "### Инструкция:\n" + context + "\n### Ответ:\n", answer

    text = _first_nonempty(item, ("text", "document", "content"))
    if text:
        return "### Продолжи текст:\n", text
    return None


def _iter_blocks(view: memoryview, chunk_bytes: int = 4 * 1024 * 1024):
    for start in range(0, len(view), chunk_bytes):
        yield view[start : start + chunk_bytes]


def _revision_number(revision: str) -> int:
    try:
        return int(revision.rsplit("v", 1)[1])
    except (IndexError, ValueError):
        return 0


def prepare(source: Path, store_root: Path, max_records: int | None = None) -> str:
    source = source.expanduser().resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(source)

    corpus = array.array("H")
    offsets = array.array("Q", [0])
    answer_ranges = array.array("Q")
    split_ids = bytearray()
    seen: set[bytes] = set()
    source_digest = hashlib.sha256()
    parsed = 0
    duplicates = 0
    skipped = 0
    nonempty_records = 0
    train_count = 0
    validation_count = 0
    started = time.perf_counter()

    with source.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            source_digest.update(raw_line)
            if not raw_line.strip():
                continue
            nonempty_records += 1
            try:
                line = raw_line.decode("utf-8-sig" if line_number == 1 else "utf-8")
                item = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid UTF-8 JSONL at line {line_number}: {exc}") from exc
            if not isinstance(item, dict):
                skipped += 1
                continue
            pair = extract_instruction_pair(item)
            if pair is None:
                skipped += 1
                continue
            prompt, answer = pair
            if not answer:
                skipped += 1
                continue

            prefix_bytes = prompt.encode("utf-8")
            answer_bytes = answer.encode("utf-8")
            identity = hashlib.sha256(prefix_bytes + b"\x00" + answer_bytes).digest()
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)

            record = array.array("H")
            record.append(BOS_ID)
            record.extend(prefix_bytes)
            record.extend(answer_bytes)
            record.append(EOS_ID)

            record_length = len(record)
            answer_start = 1 + len(prefix_bytes)
            answer_end = answer_start + len(answer_bytes) + 1
            base_offset = len(corpus)
            corpus.extend(record)
            offsets.append(len(corpus))
            answer_ranges.extend((answer_start, answer_end))

            # Stable, content-addressed split prevents exact duplicates crossing train/validation.
            # Keep every identical instruction prompt in one split even when
            # it has several distinct target answers.
            split_identity = hashlib.sha256(prefix_bytes).digest()
            split = int.from_bytes(split_identity[:8], "little") % 100 < 10
            split_ids.append(1 if split else 0)
            if split:
                validation_count += 1
            else:
                train_count += 1
            parsed += 1

            if max_records is not None and parsed >= max_records:
                break
            if parsed % 5000 == 0:
                rate = parsed / max(0.001, time.perf_counter() - started)
                print(
                    f"prepare rows={parsed:,} tokens={len(corpus):,} "
                    f"rate={rate:,.0f} records/s",
                    flush=True,
                )

    if parsed < 2:
        raise ValueError(
            f"Only {parsed} usable instruction records found. "
            "The JSONL schema may need another explicit field mapping."
        )
    parse_ratio = (parsed + duplicates) / max(1, nonempty_records)
    if parse_ratio < 0.80:
        raise ValueError(
            f"Only {parse_ratio:.1%} of non-empty JSONL rows matched the supported "
            "instruction schemas. Refusing to write an incomplete RFS2 dataset. "
            "The source JSONL field mapping must be reviewed first."
        )
    if validation_count == 0 or train_count == 0:
        raise ValueError(
            "The deterministic prompt-group split produced an empty partition. "
            "The corpus needs at least two distinct instruction prompts with "
            "a usable train/validation split; refusing to create a leaked hold-out."
        )

    source_sha = source_digest.hexdigest()
    store = RFS2HelStore(store_root, DATA_FAMILY_ID)
    parent_revision = None
    revision_number = 1
    try:
        parent_revision = store.latest_revision()
        parent_graph = store.load_family_graph(parent_revision)
        previous_meta = parent_graph.metadata.get("dataset", {})
        if previous_meta.get("source_sha256") == source_sha and previous_meta.get("format") == DATA_FORMAT:
            print(
                f"Dataset is already prepared in RFS2: revision={parent_revision}; "
                f"records={previous_meta.get('records')}; no new archive written."
            )
            return parent_revision
        revision_number = _revision_number(parent_revision) + 1
    except FileNotFoundError:
        pass

    if sys.byteorder != "little":
        corpus.byteswap()
        offsets.byteswap()
        answer_ranges.byteswap()

    token_view = memoryview(corpus).cast("B")
    offsets_view = memoryview(offsets).cast("B")
    ranges_view = memoryview(answer_ranges).cast("B")
    split_view = memoryview(split_ids)

    revision = f"dataset-v{revision_number:06d}"
    payloads = [
        TensorPayload(
            "dataset.tokens_u16",
            "U16",
            (len(corpus),),
            _iter_blocks(token_view),
            metadata={"semantic_type": "utf8-byte-token-stream", "special_ids": {"eos": EOS_ID, "bos": BOS_ID}},
        ),
        TensorPayload(
            "dataset.record_offsets",
            "U64",
            (len(offsets),),
            _iter_blocks(offsets_view),
            metadata={"semantic_type": "record-boundaries", "unit": "token-id"},
        ),
        TensorPayload(
            "dataset.answer_ranges",
            "U64",
            (parsed, 2),
            _iter_blocks(ranges_view),
            metadata={"semantic_type": "assistant-target-ranges", "unit": "record-relative-token-index"},
        ),
        TensorPayload(
            "dataset.split",
            "U8",
            (parsed,),
            _iter_blocks(split_view),
            metadata={"semantic_type": "split-id", "values": {"train": 0, "validation": 1}},
        ),
    ]

    metadata = {
        "dataset": {
            "format": DATA_FORMAT,
            "source_name": source.name,
            "source_bytes": source.stat().st_size,
            "source_sha256": source_sha,
            "parser": "HEL-INSTRUCTION-JSONL-PARSER-v1",
            "tokenizer": "UTF8-BYTE-ALPHABET-v1",
            "vocab_size": 259,
            "special_ids": {"eos": EOS_ID, "bos": BOS_ID, "pad": 258},
            "records": parsed,
            "nonempty_source_records": nonempty_records,
            "parse_ratio": parse_ratio,
            "train_records": train_count,
            "validation_records": validation_count,
            "duplicates_removed": duplicates,
            "unsupported_records": skipped,
            "token_count": len(corpus),
            "split_policy": "sha256-prompt-group-mod-100; validation=10%; exact-pair-dedup-before-split",
            "max_records": max_records,
        }
    }

    result = store.commit(
        revision,
        payloads,
        parent_revision=parent_revision,
        metadata=metadata,
        executor_id="hel.fractal-instruct.dataset-preparer",
        inherit_existing=False,
    )
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "status": "prepared",
                "revision": revision,
                "archive": result.get("path"),
                "records": parsed,
                "nonempty_source_records": nonempty_records,
                "parse_ratio": round(parse_ratio, 4),
                "train_records": train_count,
                "validation_records": validation_count,
                "tokens": len(corpus),
                "source_bytes": source.stat().st_size,
                "source_sha256": source_sha,
                "duplicates_removed": duplicates,
                "unsupported_records": skipped,
                "elapsed_seconds": round(elapsed, 2),
                "store": str(store_root),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return revision


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Russian instruction JSONL into an immutable RFS2 token dataset."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--store-dir", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()
    if args.max_records is not None and args.max_records < 2:
        raise ValueError("--max-records must be at least 2")
    prepare(args.source, args.store_dir, args.max_records)


if __name__ == "__main__":
    main()
