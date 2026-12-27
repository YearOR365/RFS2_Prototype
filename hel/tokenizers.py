"""Version-pinned tokenizer registry and token sequence contract for HEL."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol


class TokenizerError(ValueError):
    """Raised when a tokenizer identity, version or token sequence is invalid."""


@dataclass(frozen=True)
class TokenSequence:
    tokenizer_id: str
    tokenizer_version: str
    token_ids: tuple[int, ...]
    source_text_sha256: str
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_version": self.tokenizer_version,
            "token_ids": list(self.token_ids),
            "source_text_sha256": self.source_text_sha256,
            "token_count": self.token_count,
        }


class TokenizerBackend(Protocol):
    vocab_size: int

    def encode(self, text: str) -> Iterable[int]:
        ...

    def decode(self, token_ids: Iterable[int]) -> str:
        ...


@dataclass(frozen=True)
class TokenizerDescriptor:
    tokenizer_id: str
    version: str
    vocab_size: int
    artifact_sha256: str
    backend: TokenizerBackend

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer_id, str) or not self.tokenizer_id.strip():
            raise TokenizerError("tokenizer_id must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise TokenizerError("tokenizer version must be a non-empty string")
        digest = str(self.artifact_sha256).lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise TokenizerError("tokenizer artifact_sha256 must be a 64-character hexadecimal SHA-256")
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            raise TokenizerError("vocab_size must be a positive integer")
        if not callable(getattr(self.backend, "encode", None)) or not callable(getattr(self.backend, "decode", None)):
            raise TokenizerError("Tokenizer backend must implement encode() and decode()")
        backend_vocab = getattr(self.backend, "vocab_size", self.vocab_size)
        if isinstance(backend_vocab, bool) or not isinstance(backend_vocab, int) or backend_vocab != self.vocab_size:
            raise TokenizerError("Tokenizer descriptor vocab_size does not match backend vocab_size")


class TokenizerRegistry:
    """Allowlist of explicitly installed, immutable tokenizer implementations."""

    def __init__(self) -> None:
        self._tokenizers: dict[tuple[str, str], TokenizerDescriptor] = {}

    def register(
        self,
        tokenizer_id: str,
        version: str,
        backend: TokenizerBackend,
        *,
        vocab_size: int,
        artifact_sha256: str,
    ) -> TokenizerDescriptor:
        descriptor = TokenizerDescriptor(
            tokenizer_id=tokenizer_id,
            version=version,
            vocab_size=vocab_size,
            artifact_sha256=artifact_sha256,
            backend=backend,
        )
        key = (tokenizer_id, version)
        if key in self._tokenizers:
            raise TokenizerError(
                f"Tokenizer identity/version is immutable and already registered: {tokenizer_id}@{version}"
            )
        self._tokenizers[key] = descriptor
        return descriptor

    def _rollback_registration(
        self,
        tokenizer_id: str,
        version: str,
        backend: TokenizerBackend,
    ) -> bool:
        """Remove only the exact backend inserted by an incomplete runtime bind."""
        key = (tokenizer_id, version)
        descriptor = self._tokenizers.get(key)
        if descriptor is None or descriptor.backend is not backend:
            return False
        self._tokenizers.pop(key, None)
        return True

    def get(self, tokenizer_id: str, version: str) -> TokenizerDescriptor:
        try:
            return self._tokenizers[(tokenizer_id, version)]
        except KeyError as exc:
            raise TokenizerError(f"Tokenizer is not registered: {tokenizer_id}@{version}") from exc

    def encode(self, tokenizer_id: str, version: str, text: str) -> TokenSequence:
        if not isinstance(text, str):
            raise TokenizerError("Tokenizer input must be text")
        descriptor = self.get(tokenizer_id, version)
        try:
            raw_tokens = tuple(descriptor.backend.encode(text))
        except Exception as exc:
            raise TokenizerError(f"Tokenizer {tokenizer_id}@{version} failed to encode text") from exc
        token_ids: list[int] = []
        for index, value in enumerate(raw_tokens):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TokenizerError(f"Tokenizer returned a non-integer token at index {index}")
            if value < 0 or value >= descriptor.vocab_size:
                raise TokenizerError(f"Tokenizer returned out-of-vocabulary token id {value} at index {index}")
            token_ids.append(value)
        return TokenSequence(
            tokenizer_id=tokenizer_id,
            tokenizer_version=version,
            token_ids=tuple(token_ids),
            source_text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            token_count=len(token_ids),
        )

    def decode(
        self,
        tokenizer_id: str,
        version: str,
        token_ids: Iterable[int],
    ) -> str:
        descriptor = self.get(tokenizer_id, version)
        clean: list[int] = []
        for index, value in enumerate(token_ids):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TokenizerError(f"Token sequence has a non-integer value at index {index}")
            if value < 0 or value >= descriptor.vocab_size:
                raise TokenizerError(f"Token id {value} is outside tokenizer vocabulary")
            clean.append(value)
        try:
            result = descriptor.backend.decode(clean)
        except Exception as exc:
            raise TokenizerError(f"Tokenizer {tokenizer_id}@{version} failed to decode tokens") from exc
        if not isinstance(result, str):
            raise TokenizerError("Tokenizer decode() must return a string")
        return result

    def contains(self, tokenizer_id: str, version: str) -> bool:
        return (tokenizer_id, version) in self._tokenizers

    def artifact_sha256(self, tokenizer_id: str, version: str) -> str:
        return self.get(tokenizer_id, version).artifact_sha256

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "tokenizer_id": item.tokenizer_id,
                "version": item.version,
                "vocab_size": item.vocab_size,
                "artifact_sha256": item.artifact_sha256,
            }
            for _key, item in sorted(self._tokenizers.items())
        ]

    def list_tokenizers(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._tokenizers))


__all__ = [
    "TokenSequence", "TokenizerBackend", "TokenizerDescriptor",
    "TokenizerError", "TokenizerRegistry",
]
