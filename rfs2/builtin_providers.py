"""Convenience bundle for registering built-in RFS2 data providers."""
from __future__ import annotations

from typing import Any

from .family_providers import (
    RFS2ArchiveDataProvider,
    RFS2FamilyXORDataProvider,
    RFSRFDataProvider,
)


class BuiltInFamilyProviders:
    """Owns the reader pools installed into a DataProviderRegistry."""

    def __init__(
        self,
        *,
        rfsrf_verify_footer: bool = True,
        rfsrf_cache_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.rfsrf = RFSRFDataProvider(
            verify_footer=rfsrf_verify_footer,
            cache_bytes=rfsrf_cache_bytes,
        )
        self.rfs2 = RFS2ArchiveDataProvider()
        self.rfs2_family_xor = RFS2FamilyXORDataProvider()
        self._installed = False

    def register(self, registry: Any, *, replace: bool = False) -> Any:
        """Register provider ids rfsrf, rfs2 and rfs2_family_xor."""
        if self._installed:
            raise RuntimeError("Built-in Family providers are already installed")
        registry.register("rfsrf", self.rfsrf.read, replace=replace)
        registry.register("rfs2", self.rfs2.read, replace=replace)
        registry.register("rfs2_family_xor", self.rfs2_family_xor.read, replace=replace)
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
