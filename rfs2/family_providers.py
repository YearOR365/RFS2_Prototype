"""Built-in lazy data providers for RFS2 archives and RFSRF family archives.

Providers return data views instead of eagerly materializing full tensors.
Each view exposes block iteration and an explicit read_bytes convenience path.
"""
from __future__ import annotations

import hashlib
import inspect
import threading
from itertools import product
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .family_graph import GraphNode
from .format import DTYPE_SIZES
from .reader import RFS2Reader


class DataProviderError(RuntimeError):
    """Raised when a graph data reference cannot be resolved or verified."""


def _resolve_archive_path(uri: str, allowed_roots: tuple[Path, ...], provider_name: str) -> str:
    if not allowed_roots:
        raise DataProviderError(f"{provider_name} requires explicit allowlisted archive_roots")
    candidate = Path(uri).expanduser()
    if not candidate.is_absolute():
        candidate = allowed_roots[0] / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise DataProviderError(f"{provider_name} archive cannot be resolved") from exc
    if not resolved.is_file():
        raise DataProviderError(f"{provider_name} archive path is not a file")
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return str(resolved)
        except ValueError:
            continue
    raise DataProviderError(f"{provider_name} archive URI resolves outside configured roots")


def _accepts_keyword(callable_object: Any, keyword: str) -> bool:
    try:
        parameters = inspect.signature(callable_object).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (
            item.name == keyword
            and item.kind in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        )
        or item.kind is inspect.Parameter.VAR_KEYWORD
        for item in parameters
    )


def _call_with_context(
    method: Any,
    *args: Any,
    context: Any = None,
    **kwargs: Any,
) -> Any:
    if _accepts_keyword(method, "context"):
        kwargs["context"] = context
    elif context is not None:
        raise DataProviderError(
            "Custom RFSRF reader method must accept context to enforce request budgets"
        )
    return method(*args, **kwargs)


def _reader_tensor_descriptor(reader: Any, tensor_name: str) -> dict[str, Any] | None:
    descriptors = getattr(reader, "tensors", None)
    if isinstance(descriptors, Mapping):
        value = descriptors.get(tensor_name)
        if isinstance(value, Mapping):
            result = dict(value)
            result.setdefault("name", tensor_name)
            return result
    manifest = getattr(reader, "manifest", None)
    if isinstance(manifest, Mapping):
        items = manifest.get("tensors")
        if isinstance(items, Mapping):
            value = items.get(tensor_name)
            if isinstance(value, Mapping):
                result = dict(value)
                result.setdefault("name", tensor_name)
                return result
        if isinstance(items, list):
            matches = [
                item for item in items
                if isinstance(item, Mapping) and item.get("name") == tensor_name
            ]
            if len(matches) == 1:
                result = dict(matches[0])
                result.setdefault("name", tensor_name)
                return result
    return None


def _verify_reader_integrity(reader: Any, context: Any = None) -> None:
    for method_name in ("verify_integrity", "verify_all"):
        method = getattr(reader, method_name, None)
        if callable(method):
            if isinstance(reader, RFS2Reader) and method_name == "verify_integrity":
                report = method(context=context)
            else:
                report = method()
            if report is False:
                raise DataProviderError("RFS2 reader reported failed archive integrity")
            if isinstance(report, Mapping) and report.get("ok") is False:
                raise DataProviderError("RFS2 reader reported failed archive integrity")
            return
    raise DataProviderError("RFS2 reader does not expose an integrity verification method")


def _region_from_metadata(metadata: dict[str, Any], full_shape: Sequence[int]) -> tuple[slice, ...] | None:
    raw_region = metadata.get("region")
    if raw_region is None:
        return None
    if not isinstance(raw_region, list) or len(raw_region) != len(full_shape):
        raise DataProviderError("metadata.region must contain one [start, stop] pair per tensor dimension")
    result: list[slice] = []
    for axis, pair in enumerate(raw_region):
        if (
            not isinstance(pair, list) or len(pair) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in pair)
        ):
            raise DataProviderError(f"Invalid region bounds for dimension {axis}")
        start, stop = pair
        if start < 0 or stop < start or stop > int(full_shape[axis]):
            raise DataProviderError(f"Region bounds are outside dimension {axis}")
        result.append(slice(start, stop))
    return tuple(result)


def _region_shape(region: tuple[slice, ...] | None, full_shape: Sequence[int]) -> list[int]:
    if region is None:
        return [int(value) for value in full_shape]
    return [int(part.stop) - int(part.start) for part in region]


class RFSRFDataView:
    """Lazy view into one logical tensor in a .rfsrf archive."""

    def __init__(
        self,
        reader: Any,
        *,
        version: str,
        tensor_name: str,
        descriptor: dict[str, Any],
        region: tuple[slice, ...] | None,
        expected_sha256: str | None,
        context: Any = None,
    ) -> None:
        self.reader = reader
        self.context = context
        self.version = version
        self.tensor_name = tensor_name
        self.descriptor = dict(descriptor)
        self.region = region
        self.expected_sha256 = expected_sha256
        self.shape = _region_shape(region, descriptor["shape"])
        self.dtype = descriptor["dtype"]
        self.itemsize = DTYPE_SIZES[self.dtype]
        self.nbytes = self.itemsize
        for dimension in self.shape:
            self.nbytes *= int(dimension)

    def _iter_region_blocks(self, max_block_bytes: int) -> Iterator[bytes]:
        assert self.region is not None
        if not self.shape:
            yield _call_with_context(
                self.reader.read_region_bytes,
                self.version,
                self.tensor_name,
                self.region,
                context=self.context,
            )[0]
            return
        base = self.region
        if len(self.shape) == 1:
            items_per_block = max(1, max_block_bytes // self.itemsize)
            start = int(base[0].start)
            stop = int(base[0].stop)
            for position in range(start, stop, items_per_block):
                region = (slice(position, min(stop, position + items_per_block)),)
                yield _call_with_context(
                    self.reader.read_region_bytes,
                    self.version,
                    self.tensor_name,
                    region,
                    context=self.context,
                )[0]
            return
        # Walk each prefix coordinate and split the final axis into byte-bounded
        # slices. This preserves C-order byte layout while also bounding very
        # wide rows that would exceed max_block_bytes as a single row block.
        prefix_ranges = [
            range(int(part.start), int(part.stop))
            for part in base[:-1]
        ]
        items_per_block = max(1, max_block_bytes // self.itemsize)
        last_start = int(base[-1].start)
        last_stop = int(base[-1].stop)
        for prefix in product(*prefix_ranges):
            for position in range(last_start, last_stop, items_per_block):
                region = tuple(
                    slice(index, index + 1) for index in prefix
                ) + (
                    slice(position, min(last_stop, position + items_per_block)),
                )
                yield _call_with_context(
                    self.reader.read_region_bytes,
                    self.version,
                    self.tensor_name,
                    region,
                    context=self.context,
                )[0]

    def iter_blocks(self, *, max_block_bytes: int = 4 * 1024 * 1024) -> Iterator[bytes]:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int) or max_block_bytes <= 0:
            raise ValueError("max_block_bytes must be a positive integer")
        if self.region is None:
            blocks = _call_with_context(
                self.reader.iter_tensor_blocks,
                self.version,
                self.tensor_name,
                max_block_bytes=max_block_bytes,
                verify_tensor_hash=True,
                context=self.context,
            )
        else:
            blocks = self._iter_region_blocks(max_block_bytes)
        digest = hashlib.sha256()
        total = 0
        itemsize = DTYPE_SIZES[self.dtype]
        largest_expected_block = itemsize
        if self.region is None and len(self.shape) > 1:
            for dimension in self.shape[1:]:
                largest_expected_block *= int(dimension)
        block_budget = max(max_block_bytes, largest_expected_block)
        iterator = iter(blocks)
        while True:
            if self.context is not None:
                self.context.check_deadline()
                # Recursive region assembly can hold a leaf, intermediate
                # arrays and the final block concurrently. Use the actual
                # minimum row block size, not only the requested block size.
                self.context.reserve_external_memory(block_budget * 3)
            try:
                block = next(iterator)
            except StopIteration:
                if self.context is not None:
                    self.context.release_external_memory(block_budget * 3)
                break
            except Exception:
                if self.context is not None:
                    self.context.release_external_memory(block_budget * 3)
                raise
            actual_size = len(block)
            reservation = block_budget * 3
            if actual_size < block_budget:
                if self.context is not None:
                    self.context.release_external_memory(reservation - actual_size)
                reservation = actual_size
            elif actual_size > block_budget:
                extra = (actual_size - block_budget) * 3
                if self.context is not None:
                    try:
                        self.context.reserve_external_memory(extra)
                    except Exception:
                        self.context.release_external_memory(reservation)
                        raise
                    self.context.release_external_memory(actual_size * 3 - actual_size)
                reservation = actual_size
            try:
                digest.update(block)
                total += actual_size
                yield block
            finally:
                if self.context is not None:
                    self.context.release_external_memory(reservation)
        if total != self.nbytes:
            raise DataProviderError(
                f"RFSRF tensor view size mismatch: received {total}, expected {self.nbytes}"
            )
        if self.expected_sha256 and digest.hexdigest() != self.expected_sha256:
            raise DataProviderError(f"RFSRF data reference SHA-256 mismatch: {self.tensor_name}")

    def read_bytes(self) -> bytes:
        reservation = self.nbytes * 2
        reserved = self.context is not None
        if reserved:
            self.context.reserve_external_memory(reservation)
        try:
            return b"".join(self.iter_blocks())
        except Exception:
            if reserved:
                self.context.release_external_memory(reservation)
            raise

    def read_numpy(self) -> Any:
        reservation = self.nbytes * 2
        reserved = self.context is not None
        if reserved:
            self.context.reserve_external_memory(reservation)
        try:
            if self.context is not None:
                self.context.check_deadline()
            if self.region is None:
                value = _call_with_context(
                    self.reader.read_tensor,
                    self.version,
                    self.tensor_name,
                    context=self.context,
                )
            else:
                value = _call_with_context(
                    self.reader.read_region,
                    self.version,
                    self.tensor_name,
                    self.region,
                    context=self.context,
                )
            if self.expected_sha256 and hashlib.sha256(value.tobytes(order="C")).hexdigest() != self.expected_sha256:
                raise DataProviderError(f"RFSRF data reference SHA-256 mismatch: {self.tensor_name}")
            if self.context is not None:
                self.context.check_deadline()
            return value
        except Exception:
            if reserved:
                self.context.release_external_memory(reservation)
            raise


@dataclass
class _RFSRFEntry:
    reader: Any


class RFSRFDataProvider:
    """Reader pool for .rfsrf archives; one footer verification per open archive."""

    def __init__(
        self,
        *,
        verify_footer: bool = True,
        cache_bytes: int = 64 * 1024 * 1024,
        reader_factory: Any | None = None,
        allowed_roots: Sequence[str | Path] = (),
    ) -> None:
        self.verify_footer = verify_footer
        self.cache_bytes = cache_bytes
        self.reader_factory = reader_factory
        self.allowed_roots = tuple(Path(root).expanduser().resolve() for root in allowed_roots)
        self._lock = threading.RLock()
        self._entries: dict[str, _RFSRFEntry] = {}

    def _get_reader(self, uri: str, context: Any = None) -> Any:
        path = _resolve_archive_path(uri, self.allowed_roots, "RFSRFDataProvider")
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None:
                if context is not None:
                    context.check_deadline()
                return entry.reader
            if self.reader_factory is None:
                from .recursive_family import RFSRecursiveFamilyReader
                factory = RFSRecursiveFamilyReader
                supports_context = True
            else:
                factory = self.reader_factory
                supports_context = _accepts_keyword(factory, "context")
            if context is not None and not supports_context:
                raise DataProviderError(
                    "A custom RFSRF reader_factory must accept a context keyword "
                    "to enforce request read/memory/deadline budgets"
                )
            kwargs = {
                "verify_footer": self.verify_footer,
                "cache_bytes": self.cache_bytes,
            }
            if context is not None:
                context.check_deadline()
                kwargs["context"] = context
            reader = factory(path, **kwargs)
            if not callable(getattr(reader, "close", None)):
                raise DataProviderError(
                    "RFSRF reader_factory must return a reader with close()"
                )
            if context is not None and self.reader_factory is not None:
                for method_name in (
                    "iter_tensor_blocks",
                    "read_region_bytes",
                    "read_region",
                    "read_tensor",
                ):
                    method = getattr(reader, method_name, None)
                    if method is not None and (
                        not callable(method) or not _accepts_keyword(method, "context")
                    ):
                        reader.close()
                        raise DataProviderError(
                            f"Custom RFSRF reader method {method_name} must accept context"
                        )
            self._entries[path] = _RFSRFEntry(reader=reader)
            return reader

    def read(self, node: GraphNode, context: Any = None) -> RFSRFDataView:
        spec = node.spec
        reader = self._get_reader(str(spec["uri"]), context)
        version = str(spec["version"])
        tensor_name = str(spec["key"])
        try:
            descriptor = reader.get_tensor_descriptor(tensor_name)
        except KeyError as exc:
            raise DataProviderError(f"Unknown RFSRF tensor: {tensor_name}") from exc
        if descriptor["dtype"] != spec.get("dtype"):
            raise DataProviderError(f"RFSRF dtype mismatch for {tensor_name}")
        region = _region_from_metadata(dict(spec.get("metadata", {})), descriptor["shape"])
        selected_shape = _region_shape(region, descriptor["shape"])
        if selected_shape != list(spec.get("shape", [])):
            raise DataProviderError(f"RFSRF shape mismatch for {tensor_name}: {selected_shape}")
        expected_sha256 = spec.get("sha256")
        if region is None and expected_sha256:
            actual_sha = reader.tensors[tensor_name]["sha256"].get(version)
            if actual_sha != expected_sha256:
                raise DataProviderError(f"RFSRF manifest SHA-256 mismatch for {tensor_name}/{version}")
            expected_sha256 = None
        return RFSRFDataView(
            reader,
            version=version,
            tensor_name=tensor_name,
            descriptor=descriptor,
            region=region,
            expected_sha256=expected_sha256,
            context=context,
        )

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.reader.close()

    def __enter__(self) -> "RFSRFDataProvider":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass
class _RFS2Entry:
    reader: RFS2Reader
    lock: threading.RLock
    family_metadata_validated: bool = False


def _locked_tensor_chunks(
    entry: _RFS2Entry,
    tensor_name: str,
    context: Any = None,
) -> Iterator[bytes]:
    try:
        tensor = entry.reader.tensors[tensor_name]
    except KeyError as exc:
        raise DataProviderError(f"Unknown RFS2 tensor: {tensor_name}") from exc
    for chunk_id in tensor["chunks"]:
        if context is not None:
            context.check_deadline()
        try:
            descriptor = entry.reader.chunks[chunk_id]
        except KeyError as exc:
            raise DataProviderError(f"RFS2 tensor references missing chunk: {chunk_id}") from exc
        # The reader holds encoded and decoded bytes simultaneously during
        # decode. Reserve both sizes before invoking read_chunk().
        reservation = int(descriptor["stored_size"]) + int(descriptor["raw_size"])
        reserved = context is not None
        if reserved:
            context.reserve_external_memory(reservation)
        try:
            if context is not None:
                context.before_data_block_read()
            with entry.lock:
                if context is not None:
                    context.check_deadline()
                block = entry.reader.read_chunk(chunk_id)
            if context is not None:
                context.check_deadline()
            if len(block) != int(descriptor["raw_size"]):
                raise DataProviderError(f"RFS2 chunk decoded to an unexpected byte count: {chunk_id}")
            yield block
        finally:
            if reserved:
                context.release_external_memory(reservation)


class RFS2TensorView:
    """Lazy block view into a tensor in a standard .rfs2 archive."""

    def __init__(
        self,
        entry: _RFS2Entry,
        descriptor: dict[str, Any],
        expected_sha256: str | None = None,
        context: Any = None,
    ) -> None:
        self._entry = entry
        self.context = context
        self.descriptor = dict(descriptor)
        self.tensor_name = str(descriptor["name"])
        self.dtype = str(descriptor["dtype"])
        self.shape = list(descriptor["shape"])
        self.nbytes = int(descriptor["nbytes"])
        self.expected_sha256 = expected_sha256 or descriptor.get("raw_sha256") or descriptor.get("sha256")

    def iter_blocks(self, *, max_block_bytes: int = 4 * 1024 * 1024) -> Iterator[bytes]:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int) or max_block_bytes <= 0:
            raise ValueError("max_block_bytes must be a positive integer")
        digest = hashlib.sha256()
        total = 0
        iterator = iter(
            _locked_tensor_chunks(
                self._entry,
                self.tensor_name,
                context=self.context,
            )
        )
        while True:
            if self.context is not None:
                self.context.check_deadline()
            try:
                block = next(iterator)
            except StopIteration:
                break
            view = memoryview(block)
            for offset in range(0, len(view), max_block_bytes):
                if self.context is not None:
                    self.context.check_deadline()
                part = view[offset:offset + max_block_bytes]
                if offset == 0 and len(part) == len(view):
                    output_block = block
                    output_reserved = False
                else:
                    output_reserved = self.context is not None
                    if output_reserved:
                        self.context.reserve_external_memory(len(part))
                    try:
                        output_block = bytes(part)
                    except Exception:
                        if output_reserved:
                            self.context.release_external_memory(len(part))
                        raise
                try:
                    digest.update(part)
                    total += len(part)
                    yield output_block
                finally:
                    if output_reserved:
                        self.context.release_external_memory(len(part))
        if total != self.nbytes:
            raise DataProviderError(f"RFS2 tensor byte count mismatch: {self.tensor_name}")
        if self.expected_sha256 and digest.hexdigest() != self.expected_sha256:
            raise DataProviderError(f"RFS2 tensor SHA-256 mismatch: {self.tensor_name}")

    def read_bytes(self) -> bytes:
        reservation = self.nbytes * 2
        reserved = self.context is not None
        if reserved:
            self.context.reserve_external_memory(reservation)
        try:
            return b"".join(self.iter_blocks())
        except Exception:
            if reserved:
                self.context.release_external_memory(reservation)
            raise


class RFS2ArchiveDataProvider:
    """Lazy provider for ordinary .rfs2 tensor archives."""

    def __init__(self, *, allowed_roots: Sequence[str | Path] = ()) -> None:
        self.allowed_roots = tuple(Path(root).expanduser().resolve() for root in allowed_roots)
        self._lock = threading.RLock()
        self._entries: dict[str, _RFS2Entry] = {}

    def _get_entry(self, uri: str, context: Any = None) -> _RFS2Entry:
        path = _resolve_archive_path(uri, self.allowed_roots, "RFS2ArchiveDataProvider")
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None:
                return entry
            if context is not None:
                context.check_deadline()
            reader = RFS2Reader(path, context=context)
            try:
                _verify_reader_integrity(reader, context)
                entry = _RFS2Entry(reader=reader, lock=threading.RLock())
                self._entries[path] = entry
                return entry
            except Exception:
                reader.close()
                raise

    def read(self, node: GraphNode, context: Any = None) -> RFS2TensorView:
        spec = node.spec
        entry = self._get_entry(str(spec["uri"]), context)
        tensor_name = str(spec["key"])
        descriptor = _reader_tensor_descriptor(entry.reader, tensor_name)
        if descriptor is None:
            raise DataProviderError(f"Unknown RFS2 tensor: {tensor_name}")
        if str(descriptor["dtype"]) != str(spec.get("dtype")):
            raise DataProviderError(f"RFS2 dtype mismatch for {tensor_name}")
        if list(descriptor["shape"]) != list(spec.get("shape", [])):
            raise DataProviderError(f"RFS2 shape mismatch for {tensor_name}")
        if spec.get("version") != "archive":
            raise DataProviderError("Standard RFS2 archive references must use version='archive'")
        if spec.get("metadata", {}).get("region") is not None:
            raise DataProviderError("Region reads are available through the RFSRF provider")
        return RFS2TensorView(entry, descriptor, spec.get("sha256"), context=context)

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.reader.close()

    def __enter__(self) -> "RFS2ArchiveDataProvider":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _budgeted_chunks(
    blocks: Iterator[bytes],
    context: Any = None,
    *,
    max_block_bytes: int | None = None,
) -> Iterator[bytes]:
    """Charge each physical source chunk, not only the XOR output chunk."""
    iterator = iter(blocks)
    while True:
        if context is not None:
            context.check_deadline()
        try:
            block = next(iterator)
        except StopIteration:
            return
        view = memoryview(block)
        if max_block_bytes is None:
            if context is not None:
                context.check_deadline()
            yield block
        else:
            for offset in range(0, len(view), max_block_bytes):
                if context is not None:
                    context.check_deadline()
                part = view[offset:offset + max_block_bytes]
                reserved = context is not None
                if reserved:
                    context.reserve_external_memory(len(part))
                try:
                    output_block = bytes(part)
                    yield output_block
                finally:
                    if reserved:
                        context.release_external_memory(len(part))


def _xor_aligned(
    left_blocks: Iterator[bytes],
    right_blocks: Iterator[bytes],
    expected_bytes: int,
    *,
    max_block_bytes: int,
    context: Any = None,
) -> Iterator[bytes]:
    """XOR two differently chunked streams without copying whole chunks to buffers."""
    left_iterator = iter(left_blocks)
    right_iterator = iter(right_blocks)
    left_block: bytes | None = None
    right_block: bytes | None = None
    left_view: memoryview | None = None
    right_view: memoryview | None = None
    left_offset = 0
    right_offset = 0
    left_done = False
    right_done = False
    total = 0

    while True:
        if left_view is None or left_offset >= len(left_view):
            left_view = None
            left_block = None
            left_offset = 0
            next_left = next(left_iterator, None)
            if next_left is None:
                left_done = True
            else:
                left_block = next_left
                left_view = memoryview(left_block)

        if right_view is None or right_offset >= len(right_view):
            right_view = None
            right_block = None
            right_offset = 0
            next_right = next(right_iterator, None)
            if next_right is None:
                right_done = True
            else:
                right_block = next_right
                right_view = memoryview(right_block)

        if left_done and right_done and left_view is None and right_view is None:
            break
        if left_view is None or right_view is None:
            raise DataProviderError("RFS2 Family base/delta streams have different lengths")

        count = min(
            len(left_view) - left_offset,
            len(right_view) - right_offset,
        )
        total += count
        for offset in range(0, count, max_block_bytes):
            if context is not None:
                context.check_deadline()
            part_count = min(max_block_bytes, count - offset)
            left_part = left_view[
                left_offset + offset:left_offset + offset + part_count
            ]
            right_part = right_view[
                right_offset + offset:right_offset + offset + part_count
            ]
            output_reserved = context is not None
            if output_reserved:
                context.reserve_external_memory(part_count)
            try:
                output_block = bytes(a ^ b for a, b in zip(left_part, right_part))
                yield output_block
            finally:
                if output_reserved:
                    context.release_external_memory(part_count)
        left_offset += count
        right_offset += count
    if total != expected_bytes:
        raise DataProviderError(
            f"RFS2 Family XOR size mismatch: received {total}, expected {expected_bytes}"
        )


class RFS2FamilyXORView:
    """Lazy view that resolves a base or target logical tensor in RFS2 Family XOR."""

    def __init__(
        self,
        entry: _RFS2Entry,
        pair: dict[str, Any],
        version: str,
        base_version: str,
        target_version: str,
        expected_sha256: str | None = None,
        context: Any = None,
    ) -> None:
        self._entry = entry
        self.context = context
        self.pair = dict(pair)
        self.version = version
        self.base_version = base_version
        self.target_version = target_version
        self.dtype = str(pair["dtype"])
        self.shape = list(pair["shape"])
        self.nbytes = int(pair["nbytes"])
        manifest_sha = pair["base_sha256"] if version == base_version else pair["target_sha256"]
        self.expected_sha256 = expected_sha256 or manifest_sha

    def iter_blocks(self, *, max_block_bytes: int = 4 * 1024 * 1024) -> Iterator[bytes]:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int) or max_block_bytes <= 0:
            raise ValueError("max_block_bytes must be a positive integer")
        if (
            self.version == self.base_version
            or self.pair.get("base_sha256") == self.pair.get("target_sha256")
        ):
            base = _locked_tensor_chunks(
                self._entry,
                str(self.pair["base_tensor"]),
                context=self.context,
            )
            source = _budgeted_chunks(
                base,
                self.context,
                max_block_bytes=max_block_bytes,
            )
        else:
            delta_name = self.pair.get("delta_tensor")
            if not isinstance(delta_name, str) or not delta_name:
                raise DataProviderError(
                    f"RFS2 Family Delta tensor is missing for {self.pair['logical_name']}"
                )
            base = _budgeted_chunks(
                _locked_tensor_chunks(
                    self._entry,
                    str(self.pair["base_tensor"]),
                    context=self.context,
                ),
                self.context,
            )
            delta = _budgeted_chunks(
                _locked_tensor_chunks(
                    self._entry,
                    delta_name,
                    context=self.context,
                ),
                self.context,
            )
            source = _xor_aligned(
                base,
                delta,
                self.nbytes,
                max_block_bytes=max_block_bytes,
                context=self.context,
            )
        digest = hashlib.sha256()
        total = 0
        iterator = iter(source)
        while True:
            if self.context is not None:
                self.context.check_deadline()
            try:
                block = next(iterator)
            except StopIteration:
                break
            if len(block) > max_block_bytes:
                raise DataProviderError(
                    "RFS2 Family source emitted a block above the requested bound"
                )
            digest.update(block)
            total += len(block)
            # _budgeted_chunks and _xor_aligned already bound every yielded
            # block; pass it directly to the streaming row-block assembler.
            yield block
        if total != self.nbytes:
            raise DataProviderError(f"RFS2 Family tensor size mismatch: {self.pair['logical_name']}")
        if self.expected_sha256 and digest.hexdigest() != self.expected_sha256:
            raise DataProviderError(f"RFS2 Family tensor SHA-256 mismatch: {self.pair['logical_name']}")

    def read_bytes(self) -> bytes:
        # b"".join retains yielded chunks and then allocates the contiguous
        # result. Base and Delta source chunks are accounted independently by
        # _locked_tensor_chunks while each is live.
        reservation = self.nbytes * 2
        reserved = self.context is not None
        if reserved:
            self.context.reserve_external_memory(reservation)
        try:
            return b"".join(self.iter_blocks())
        except Exception:
            if reserved:
                self.context.release_external_memory(reservation)
            raise


class RFS2FamilyXORDataProvider:
    """Lazy provider for the existing RFS2-FAMILY-XOR archive format."""

    @staticmethod
    def _validate_family_metadata(
        entry: _RFS2Entry,
        context: Any = None,
    ) -> None:
        with entry.lock:
            if context is not None:
                context.check_deadline()
            if entry.family_metadata_validated:
                return
            model = entry.reader.manifest.get("model", {})
            if model.get("family_format") != "RFS2-FAMILY-XOR":
                raise DataProviderError("Archive is not an RFS2-FAMILY-XOR container")
            family_version = model.get("family_version", 1)
            if isinstance(family_version, bool) or family_version != 1:
                raise DataProviderError("Unsupported RFS2 Family format version")
            if model.get("delta_encoding") != "bytewise_xor":
                raise DataProviderError("Unsupported RFS2 Family delta encoding")
            base_version = model.get("base_version")
            target_version = model.get("target_version")
            if (
                not isinstance(base_version, str) or not base_version
                or not isinstance(target_version, str) or not target_version
                or base_version == target_version
            ):
                raise DataProviderError("RFS2 Family version labels are invalid")

            pairs = model.get("tensor_pairs")
            if not isinstance(pairs, list) or not pairs:
                raise DataProviderError("RFS2 Family manifest is missing tensor_pairs")
            tensor_count = model.get("tensor_count", len(pairs))
            if (
                isinstance(tensor_count, bool)
                or not isinstance(tensor_count, int)
                or tensor_count != len(pairs)
            ):
                raise DataProviderError("RFS2 Family tensor_count does not match tensor_pairs")

            logical_names: set[str] = set()
            physical_names: set[str] = set()
            expected_physical: set[str] = set()
            for pair in pairs:
                if context is not None:
                    context.check_deadline()
                if not isinstance(pair, Mapping):
                    raise DataProviderError("RFS2 Family tensor pair must be an object")
                logical_name = pair.get("logical_name")
                base_name = pair.get("base_tensor")
                delta_name = pair.get("delta_tensor")
                dtype = pair.get("dtype")
                shape = pair.get("shape")
                nbytes = pair.get("nbytes")
                if not isinstance(logical_name, str) or not logical_name or logical_name in logical_names:
                    raise DataProviderError("RFS2 Family logical tensor names are invalid or duplicated")
                if not isinstance(base_name, str) or not base_name:
                    raise DataProviderError(f"RFS2 Family Base tensor name is invalid: {logical_name}")
                base_sha = pair.get("base_sha256")
                target_sha = pair.get("target_sha256")
                same_content = (
                    isinstance(base_sha, str)
                    and isinstance(target_sha, str)
                    and base_sha == target_sha
                )
                if delta_name is None and not same_content:
                    raise DataProviderError(
                        f"RFS2 Family Delta tensor is required when Base and Target differ: {logical_name}"
                    )
                if delta_name is not None and (
                    not isinstance(delta_name, str) or not delta_name or base_name == delta_name
                ):
                    raise DataProviderError(f"RFS2 Family Delta tensor name is invalid: {logical_name}")
                names_for_pair = [base_name] + ([delta_name] if delta_name is not None else [])
                if any(name in physical_names for name in names_for_pair):
                    raise DataProviderError(f"RFS2 Family physical tensor name is reused: {logical_name}")
                if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
                    raise DataProviderError(f"RFS2 Family dtype is unsupported: {logical_name}")
                if not isinstance(shape, list) or len(shape) > 32:
                    raise DataProviderError(f"RFS2 Family tensor shape is invalid: {logical_name}")
                elements = 1
                for dimension in shape:
                    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
                        raise DataProviderError(f"RFS2 Family tensor dimension is invalid: {logical_name}")
                    elements *= dimension
                expected_nbytes = elements * DTYPE_SIZES[dtype]
                if (
                    isinstance(nbytes, bool)
                    or not isinstance(nbytes, int)
                    or nbytes != expected_nbytes
                ):
                    raise DataProviderError(f"RFS2 Family tensor byte count is invalid: {logical_name}")

                hashes = [pair.get("base_sha256"), pair.get("target_sha256")]
                if delta_name is not None:
                    hashes.append(pair.get("delta_sha256"))
                for value in hashes:
                    if (
                        not isinstance(value, str)
                        or len(value) != 64
                        or any(ch not in "0123456789abcdef" for ch in value)
                    ):
                        raise DataProviderError(f"RFS2 Family tensor hashes are invalid: {logical_name}")
                if same_content and base_sha != target_sha:
                    raise DataProviderError(f"RFS2 Family identical tensor hashes differ: {logical_name}")

                base_desc = _reader_tensor_descriptor(entry.reader, base_name)
                delta_desc = (
                    _reader_tensor_descriptor(entry.reader, delta_name)
                    if delta_name is not None else None
                )
                if base_desc is None or (delta_name is not None and delta_desc is None):
                    raise DataProviderError(f"RFS2 Family physical tensors are missing: {logical_name}")
                for descriptor in (base_desc, delta_desc):
                    if descriptor is None:
                        continue
                    if (
                        descriptor.get("dtype") != dtype
                        or list(descriptor.get("shape", [])) != shape
                        or descriptor.get("nbytes") != nbytes
                    ):
                        raise DataProviderError(f"RFS2 Family physical schema mismatch: {logical_name}")
                if base_desc.get("raw_sha256") != pair["base_sha256"]:
                    raise DataProviderError(f"RFS2 Family Base descriptor SHA-256 mismatch: {logical_name}")
                if delta_desc is not None and delta_desc.get("raw_sha256") != pair["delta_sha256"]:
                    raise DataProviderError(f"RFS2 Family Delta descriptor SHA-256 mismatch: {logical_name}")

                logical_names.add(logical_name)
                physical_names.update(names_for_pair)
                expected_physical.update(names_for_pair)

            if set(entry.reader.tensors) != expected_physical:
                raise DataProviderError("RFS2 Family archive contains missing or unreferenced physical tensors")
            entry.family_metadata_validated = True

    def __init__(self, *, allowed_roots: Sequence[str | Path] = ()) -> None:
        self.allowed_roots = tuple(Path(root).expanduser().resolve() for root in allowed_roots)
        self._lock = threading.RLock()
        self._entries: dict[str, _RFS2Entry] = {}

    def _get_entry(self, uri: str, context: Any = None) -> _RFS2Entry:
        path = _resolve_archive_path(uri, self.allowed_roots, "RFS2FamilyXORDataProvider")
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None:
                return entry
            if context is not None:
                context.check_deadline()
            reader = RFS2Reader(path, context=context)
            try:
                _verify_reader_integrity(reader, context)
                entry = _RFS2Entry(reader=reader, lock=threading.RLock())
                self._entries[path] = entry
                return entry
            except Exception:
                reader.close()
                raise

    def read(self, node: GraphNode, context: Any = None) -> RFS2FamilyXORView:
        spec = node.spec
        entry = self._get_entry(str(spec["uri"]), context)
        self._validate_family_metadata(entry, context)
        model = entry.reader.manifest.get("model", {})
        logical_name = str(spec["key"])
        pairs = model["tensor_pairs"]
        matches = [item for item in pairs if item["logical_name"] == logical_name]
        if len(matches) != 1:
            raise DataProviderError(f"Unknown or duplicate RFS2 Family tensor: {logical_name}")
        pair = matches[0]
        if pair["dtype"] != spec.get("dtype") or list(pair["shape"]) != list(spec.get("shape", [])):
            raise DataProviderError(f"RFS2 Family schema mismatch: {logical_name}")
        version = str(spec["version"])
        base_version = str(model.get("base_version"))
        target_version = str(model.get("target_version"))
        if version not in {base_version, target_version}:
            raise DataProviderError(
                f"RFS2 Family archive only exposes {base_version!r} and {target_version!r}"
            )
        if spec.get("sha256") and spec["sha256"] != (
            pair["base_sha256"] if version == base_version else pair["target_sha256"]
        ):
            raise DataProviderError(f"RFS2 Family reference SHA-256 mismatch: {logical_name}")
        base_desc = _reader_tensor_descriptor(entry.reader, str(pair["base_tensor"]))
        delta_name = pair.get("delta_tensor")
        delta_desc = (
            _reader_tensor_descriptor(entry.reader, str(delta_name))
            if delta_name is not None else None
        )
        same_content = pair.get("base_sha256") == pair.get("target_sha256")
        if base_desc is None or (delta_name is not None and delta_desc is None):
            raise DataProviderError(f"RFS2 Family physical tensors are missing: {logical_name}")
        for descriptor in (base_desc, delta_desc):
            if descriptor is None:
                continue
            if (
                descriptor["dtype"] != pair["dtype"]
                or list(descriptor["shape"]) != list(pair["shape"])
                or int(descriptor["nbytes"]) != int(pair["nbytes"])
            ):
                raise DataProviderError(f"RFS2 Family physical schema mismatch: {logical_name}")
        if base_desc.get("raw_sha256") != pair.get("base_sha256"):
            raise DataProviderError(f"RFS2 Family Base descriptor SHA-256 mismatch: {logical_name}")
        if delta_desc is not None and delta_desc.get("raw_sha256") != pair.get("delta_sha256"):
            raise DataProviderError(f"RFS2 Family Delta descriptor SHA-256 mismatch: {logical_name}")
        if delta_desc is None and not same_content:
            raise DataProviderError(f"RFS2 Family Delta tensor is missing: {logical_name}")
        if not isinstance(pair.get("target_sha256"), str) or len(pair["target_sha256"]) != 64:
            raise DataProviderError(f"RFS2 Family Target SHA-256 metadata is missing: {logical_name}")
        return RFS2FamilyXORView(
            entry, pair, version, base_version, target_version,
            spec.get("sha256"), context=context,
        )

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.reader.close()

    def __enter__(self) -> "RFS2FamilyXORDataProvider":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DataProviderError",
    "RFS2ArchiveDataProvider",
    "RFS2FamilyXORDataProvider",
    "RFS2FamilyXORView",
    "RFS2TensorView",
    "RFSRFDataProvider",
    "RFSRFDataView",
]
