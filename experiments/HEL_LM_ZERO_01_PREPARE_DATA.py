from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable

import numpy as np

LANGUAGES = ("ru", "en", "zh")
LANG_TAGS = {"ru": "<|ru|>", "en": "<|en|>", "zh": "<|zh|>"}
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", *LANG_TAGS.values()]


def require_tokenizers():
    try:
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError(
            "Не найден пакет tokenizers. Установи его активной командой: python -m pip install tokenizers"
        ) from exc
    return Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


def _split_text(text: str, target_chars: int = 4000) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= target_chars:
            chunks.append(paragraph)
            continue
        pieces = re.split(r"(?<=[.!?。！？])\s+", paragraph)
        buffer = ""
        for piece in pieces:
            if buffer and len(buffer) + len(piece) + 1 > target_chars:
                chunks.append(buffer.strip())
                buffer = piece
            else:
                buffer = f"{buffer} {piece}".strip()
        if buffer.strip():
            chunks.append(buffer.strip())
    filtered = [chunk for chunk in chunks if len(chunk) >= 80]
    return filtered or ([max(chunks, key=len)] if chunks else [])


def load_documents(raw_dir: Path) -> dict[str, list[tuple[str, str]]]:
    result: dict[str, list[tuple[str, str]]] = {}
    for language in LANGUAGES:
        folder = raw_dir / language
        files = sorted(folder.rglob("*.txt")) if folder.exists() else []
        if len(files) < 2:
            raise FileNotFoundError(
                f"Для языка {language} нужны минимум два отдельных UTF-8 .txt файла в {folder}. "
                "Разделение по файлам не допускает попадания частей одного документа одновременно в train и validation."
            )
        docs: list[tuple[str, str]] = []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Файл должен быть в UTF-8: {path}") from exc
            chunks = _split_text(text)
            docs.extend((str(path.relative_to(folder)), chunk) for chunk in chunks)
        if len(docs) < 2:
            raise ValueError(f"Для {language} найдено недостаточно текста в {folder}")
        result[language] = docs
    return result


def train_tokenizer(documents: dict[str, list[str]], output_path: Path, vocab_size: int):
    Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers = require_tokenizers()
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.NFC()
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.pre_tokenizer = byte_level
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    per_language_chars = min(
        2_000_000,
        min(sum(len(text) for text in documents[lang]) for lang in LANGUAGES),
    )
    training_texts: list[str] = []
    for language in LANGUAGES:
        ordered = list(documents[language])
        random.Random(42 + LANGUAGES.index(language)).shuffle(ordered)
        remaining = per_language_chars
        for text in ordered:
            if remaining <= 0:
                break
            sample = text[:remaining]
            if sample:
                training_texts.append(sample)
                remaining -= len(sample)
    tokenizer.train_from_iterator(training_texts, trainer=trainer, length=len(training_texts))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer


def split_documents(
    docs: list[tuple[str, str]], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    source_names = sorted({source for source, _text in docs})
    if len(source_names) < 2:
        raise ValueError("Нужно минимум два исходных документа для train/validation split")
    shuffled = source_names[:]
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_fraction)))
    val_count = min(val_count, len(shuffled) - 1)
    val_sources = set(shuffled[:val_count])
    train_docs = [text for source, text in docs if source not in val_sources]
    val_docs = [text for source, text in docs if source in val_sources]
    return train_docs, val_docs


def encode_docs(tokenizer, docs: Iterable[str], language: str, eos_id: int) -> np.ndarray:
    tag_id = tokenizer.token_to_id(LANG_TAGS[language])
    if tag_id is None:
        raise RuntimeError(f"Не найден специальный токен языка: {LANG_TAGS[language]}")
    ids: list[int] = []
    for doc in docs:
        ids.append(tag_id)
        ids.extend(tokenizer.encode(doc, add_special_tokens=False).ids)
        ids.append(eos_id)
    if len(ids) < 2:
        raise ValueError(f"Недостаточно токенов после обработки для языка {language}")
    max_id = int(max(ids))
    dtype = np.uint16 if max_id < np.iinfo(np.uint16).max else np.uint32
    return np.asarray(ids, dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HEL BPE tokenizer and prepare language token streams.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.01 <= args.val_fraction <= 0.25:
        raise ValueError("val-fraction must be between 0.01 and 0.25")
    if args.vocab_size < 512:
        raise ValueError("vocab-size should be at least 512")

    documents = load_documents(args.raw_dir)
    split_by_language = {
        language: split_documents(
            documents[language], args.val_fraction, args.seed + LANGUAGES.index(language)
        )
        for language in LANGUAGES
    }
    tokenizer_training_docs = {
        language: split_by_language[language][0]
        for language in LANGUAGES
    }
    tokenizer_path = args.out_dir / "tokenizer.json"
    tokenizer = train_tokenizer(tokenizer_training_docs, tokenizer_path, args.vocab_size)
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise RuntimeError("Tokenizer has no [EOS] token")

    metadata = {
        "format": "HEL-LM-Zero-token-stream-v1",
        "vocab_size": tokenizer.get_vocab_size(),
        "languages": {},
        "tokenizer": "tokenizer.json",
        "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
        "language_tags": {lang: tokenizer.token_to_id(tag) for lang, tag in LANG_TAGS.items()},
        "seed": args.seed,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for language in LANGUAGES:
        train_docs, val_docs = split_by_language[language]
        for split_name, split_docs_list in (("train", train_docs), ("val", val_docs)):
            tokens = encode_docs(tokenizer, split_docs_list, language, eos_id)
            out_file = args.out_dir / f"{split_name}_{language}.bin"
            tokens.tofile(out_file)
            metadata["languages"].setdefault(language, {})[split_name] = {
                "documents": len(split_docs_list),
                "tokens": int(tokens.size),
                "file": out_file.name,
                "dtype": str(tokens.dtype),
            }
        print(
            f"{language}: train={metadata['languages'][language]['train']['tokens']:,} tokens, "
            f"val={metadata['languages'][language]['val']['tokens']:,} tokens"
        )

    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Tokenizer vocab: {tokenizer.get_vocab_size():,}")
    print(f"Prepared data: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
