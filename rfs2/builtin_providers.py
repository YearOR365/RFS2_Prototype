"""Convenience bundle for registering built-in RFS2 data providers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .blob_provider import AllowlistedBlobProvider
from .family_providers import (
    RFS2ArchiveDataProvider,
    RFS2FamilyXORDataProvider,
    RFSRFDataProvider,
)


class BuiltInFamilyProviders:
    """Owns archive and optional local-blob readers installed in a registry."""

    def __init__(
        self,
        *,
        archive_roots: Iterable[str | Path],
        rfsrf_verify_footer: bool = True,
        rfsrf_cache_bytes: int = 64 * 1024 * 1024,
        blob_roots: Iterable[str | Path] | None = None,
        max_blob_bytes: int = 1024 * 1024 * 1024,
    ) -> None:
        clean_archive_roots = tuple(Path(root).expanduser().resolve() for root in archive_roots)
        if not clean_archive_roots:
            raise ValueError("archive_roots must include at least one allowlisted directory")
        self.rfsrf = RFSRFDataProvider(
            verify_footer=rfsrf_verify_footer,
            cache_bytes=rfsrf_cache_bytes,
            allowed_roots=clean_archive_roots,
        )
        self.rfs2 = RFS2ArchiveDataProvider(allowed_roots=clean_archive_roots)
        self.rfs2_family_xor = RFS2FamilyXORDataProvider(allowed_roots=clean_archive_roots)
        self.blob = (
            AllowlistedBlobProvider(list(blob_roots), max_blob_bytes=max_blob_bytes)
            if blob_roots is not None else None
        )
        self._installed = False

    def register(self, registry: Any, *, replace: bool = False) -> Any:
        """Register rfsrf, rfs2, rfs2_family_xor and optional blob providers."""
        if self._installed:
            raise RuntimeError("Built-in Family providers are already installed")
        provider_ids = ["rfsrf", "rfs2", "rfs2_family_xor"]
        if self.blob is not None:
            provider_ids.append("blob")
        if not replace:
            conflicts = [provider_id for provider_id in provider_ids if registry.contains(provider_id)]
            if conflicts:
                raise RuntimeError(
                    "Provider IDs are already registered: " + ", ".join(sorted(conflicts))
                )
        registry.register("rfsrf", self.rfsrf.read, replace=replace)
        registry.register("rfs2", self.rfs2.read, replace=replace)
        registry.register("rfs2_family_xor", self.rfs2_family_xor.read, replace=replace)
        if self.blob is not None:
            registry.register("blob", self.blob.read, self.blob.write, replace=replace)
        self._installed = True
        return registry

    def close(self) -> None:
        self.rfsrf.close()
        self.rfs2.close()
        self.rfs2_family_xor.close()
        self._installed = False

    def __enter__(self) -> "BuiltInFamilyProviders":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["BuiltInFamilyProviders"]
