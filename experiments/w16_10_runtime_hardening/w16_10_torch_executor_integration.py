"""W16.10-E PyTorch Executor integration over ServingGenerationRuntime.

This is an integration seam for real torch.nn.Module objects. It does not patch
W15.12 or W16.5-W16.9 source files; the production runner must supply the
existing RFS2 Target builder and request forward/generation callback.
"""
from __future__ import annotations

import inspect
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import replace
from threading import RLock
from typing import Any, Callable, Optional

from w16_10_serving_generation_isolation import (
    RequestLease,
    ServingArtifact,
    ServingGenerationRuntime,
)


class TorchIntegrationError(RuntimeError):
    pass


class ModelSchemaMismatch(TorchIntegrationError):
    pass


class SharedTensorStorage(TorchIntegrationError):
    pass


class UnsupportedTensorLayout(TorchIntegrationError):
    pass


class UnsupportedAsyncResult(TorchIntegrationError):
    pass


class RequestCleanupError(TorchIntegrationError):
    pass


def _torch(torch_module: Any = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        import torch
    except Exception as exc:
        raise TorchIntegrationError(
            "PyTorch is required for W16.10-E; install the project's torch build"
        ) from exc
    return torch


def _named_tensors(module: Any, method_name: str) -> list[tuple[str, Any]]:
    method = getattr(module, method_name, None)
    if not callable(method):
        raise ModelSchemaMismatch(f"model has no {method_name}()")
    try:
        return list(method(recurse=True, remove_duplicate=False))
    except TypeError:
        # Compatibility with older PyTorch versions.
        return list(method(recurse=True))


def _storage_descriptor(tensor: Any) -> dict[str, Any]:
    if getattr(tensor, "layout", None) is not None and str(tensor.layout) != "torch.strided":
        raise UnsupportedTensorLayout(
            f"only strided model state is supported; got layout={tensor.layout}"
        )
    if bool(getattr(tensor, "is_meta", False)):
        raise UnsupportedTensorLayout("meta tensors cannot be published for inference")
    try:
        storage = tensor.untyped_storage()
        pointer = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
        cdata = getattr(storage, "_cdata", None)
    except Exception as exc:
        raise UnsupportedTensorLayout(
            f"cannot inspect backing storage for tensor: {type(exc).__name__}: {exc}"
        ) from exc
    return {
        "device": str(tensor.device),
        "pointer": pointer,
        "nbytes": nbytes,
        "cdata": int(cdata) if cdata is not None else None,
    }


def _storage_overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left["device"] != right["device"]:
        return False
    if left["cdata"] is not None and right["cdata"] is not None:
        if left["cdata"] == right["cdata"]:
            return True
    left_size = left["nbytes"]
    right_size = right["nbytes"]
    if left_size <= 0 or right_size <= 0:
        return False
    left_start = left["pointer"]
    right_start = right["pointer"]
    if left_start <= 0 or right_start <= 0:
        return False
    return max(left_start, right_start) < min(
        left_start + left_size, right_start + right_size
    )


def assert_private_torch_module(
    base_model: Any,
    target_model: Any,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Fail closed unless Target is a structurally compatible, storage-private Module.

    Checks parameter/buffer names, shape, dtype, device and layout, then compares
    every Target backing storage against every Base backing storage. Checking only
    Python Module/Parameter identity is insufficient because distinct wrappers can
    still share the same underlying Storage.
    """
    torch = _torch(torch_module)
    if not isinstance(base_model, torch.nn.Module):
        raise TypeError("Base model must be torch.nn.Module")
    if not isinstance(target_model, torch.nn.Module):
        raise TypeError("Target model must be torch.nn.Module")
    if type(base_model) is not type(target_model):
        raise ModelSchemaMismatch(
            f"model class mismatch: {type(base_model).__name__} != "
            f"{type(target_model).__name__}"
        )

    checked = 0
    shared = []
    group_counts: dict[str, int] = {}
    for kind, method_name in (
        ("parameter", "named_parameters"),
        ("buffer", "named_buffers"),
    ):
        base_items = _named_tensors(base_model, method_name)
        target_items = _named_tensors(target_model, method_name)
        base_map = dict(base_items)
        target_map = dict(target_items)
        if set(base_map) != set(target_map):
            missing = sorted(set(base_map) - set(target_map))
            extra = sorted(set(target_map) - set(base_map))
            raise ModelSchemaMismatch(
                f"{kind} names differ; missing={missing[:8]}, extra={extra[:8]}"
            )

        base_storage = []
        for name, tensor in base_items:
            if tensor is None:
                continue
            desc = _storage_descriptor(tensor)
            desc["name"] = name
            desc["kind"] = kind
            base_storage.append(desc)

        for name, tensor in target_items:
            if tensor is None:
                continue
            base_tensor = base_map[name]
            if tensor is base_tensor:
                raise SharedTensorStorage(
                    f"Target {kind} {name!r} reuses the Base Tensor object"
                )
            if tuple(tensor.shape) != tuple(base_tensor.shape):
                raise ModelSchemaMismatch(f"{kind} {name!r} shape differs")
            if tensor.dtype != base_tensor.dtype:
                raise ModelSchemaMismatch(f"{kind} {name!r} dtype differs")
            if tensor.device != base_tensor.device:
                raise ModelSchemaMismatch(f"{kind} {name!r} device differs")
            if tensor.layout != base_tensor.layout:
                raise ModelSchemaMismatch(f"{kind} {name!r} layout differs")

            target_desc = _storage_descriptor(tensor)
            for base_desc in base_storage:
                if _storage_overlaps(base_desc, target_desc):
                    shared.append(
                        f"{kind}:{name} shares storage with "
                        f"{base_desc['kind']}:{base_desc['name']}"
                    )
            checked += 1
        group_counts[kind] = len(target_items)

    if shared:
        raise SharedTensorStorage(
            "Target shares backing storage with Base: " + "; ".join(shared[:8])
        )
    return {
        "ok": True,
        "parameter_count": group_counts.get("parameter", 0),
        "buffer_count": group_counts.get("buffer", 0),
        "tensor_state_count": checked,
        "shared_storage_count": 0,
    }


class TorchExecutorKernel:
    """Distinct per-generation callable that delegates to a model forward function.

    forward_fn signature: forward_fn(model, kv_cache, *args, **kwargs).
    Instantiate one kernel object per ServingArtifact generation.
    """

    def __init__(self, forward_fn: Callable[..., Any], label: str = "torch-executor"):
        if not callable(forward_fn):
            raise TypeError("forward_fn must be callable")
        self.forward_fn = forward_fn
        self.label = str(label)

    def __call__(self, model: Any, kv_cache: Any, *args: Any, **kwargs: Any) -> Any:
        return self.forward_fn(model, kv_cache, *args, **kwargs)


class LeasedTorchIterator(Iterator):
    """Streaming result that holds its RequestLease through exhaustion or close."""

    def __init__(
        self,
        iterator: Iterator,
        lease: RequestLease,
        torch_module: Any,
        release: Callable[[RequestLease, str], None],
    ):
        self._iterator = iterator
        self._lease: Optional[RequestLease] = lease
        self._torch = torch_module
        self._release = release
        self._lock = RLock()
        self._closed = False

    def __iter__(self) -> "LeasedTorchIterator":
        return self

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def __next__(self) -> Any:
        with self._lock:
            if self._closed:
                raise StopIteration
            try:
                with self._torch.inference_mode():
                    return next(self._iterator)
            except StopIteration:
                self._finish_locked("completed")
                raise
            except BaseException as original:
                try:
                    self._finish_locked("failed")
                except BaseException as cleanup:
                    raise RequestCleanupError(
                        "stream failed and request lease cleanup also failed"
                    ) from cleanup
                raise original

    def _finish_locked(self, status: str) -> None:
        if self._closed:
            return
        self._closed = True
        first_error = None
        close_fn = getattr(self._iterator, "close", None)
        if callable(close_fn):
            try:
                with self._torch.inference_mode():
                    close_fn()
            except BaseException as exc:
                first_error = exc
        lease = self._lease
        self._lease = None
        self._iterator = iter(())
        if lease is not None:
            try:
                self._release(lease, status)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        with self._lock:
            self._finish_locked("cancelled")

    def __enter__(self) -> "LeasedTorchIterator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._lock:
            self._finish_locked("failed" if exc_type is not None else "cancelled")

    def __del__(self):
        try:
            self.close()
        except BaseException:
            pass


class TorchRequestExecutor:
    """Request adapter: one generation, one request-local cache, one inference scope.

    Synchronous calls and synchronous iterators are supported. Futures are awaited
    before lease release. Native async/awaitable APIs are deliberately rejected;
    they need a dedicated async adapter which holds the lease across await.
    """

    def __init__(self, runtime: ServingGenerationRuntime, torch_module: Any = None):
        self.runtime = runtime
        self.torch = _torch(torch_module)
        self._lock = RLock()
        self._pending_cleanup: dict[int, tuple[RequestLease, str]] = {}
        self._unsupported_async: dict[int, tuple[Any, RequestLease]] = {}
        self._stats = {
            "requests_started": 0,
            "requests_completed": 0,
            "requests_failed": 0,
            "requests_cancelled": 0,
            "cleanup_pending": 0,
            "cleanup_retried": 0,
            "unsupported_async_pending": 0,
        }

    def _start(self) -> None:
        with self._lock:
            self._stats["requests_started"] += 1

    def _release(self, lease: RequestLease, status: str) -> None:
        try:
            lease.close()
        except BaseException:
            with self._lock:
                self._pending_cleanup[id(lease)] = (lease, status)
                self._stats["cleanup_pending"] = len(self._pending_cleanup)
            raise
        with self._lock:
            self._pending_cleanup.pop(id(lease), None)
            key = {
                "completed": "requests_completed",
                "failed": "requests_failed",
                "cancelled": "requests_cancelled",
            }[status]
            self._stats[key] += 1
            self._stats["cleanup_pending"] = len(self._pending_cleanup)

    def retry_cache_cleanup(self) -> dict[str, int]:
        with self._lock:
            pending = list(self._pending_cleanup.items())
        retried = 0
        still_pending = 0
        for lease_id, (lease, status) in pending:
            try:
                lease.close()
            except BaseException:
                still_pending += 1
                continue
            with self._lock:
                current = self._pending_cleanup.get(lease_id)
                if current is not None and current[0] is lease:
                    self._pending_cleanup.pop(lease_id, None)
                    key = {
                        "completed": "requests_completed",
                        "failed": "requests_failed",
                        "cancelled": "requests_cancelled",
                    }[status]
                    self._stats[key] += 1
                    self._stats["cleanup_retried"] += 1
            retried += 1
        with self._lock:
            self._stats["cleanup_pending"] = len(self._pending_cleanup)
            still_pending = len(self._pending_cleanup)
        return {"retried": retried, "pending": still_pending}

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            result = dict(self._stats)
            result["unsupported_async_pending"] = len(self._unsupported_async)
            return result

    def _async_lease_done(self, lease: RequestLease) -> None:
        try:
            self._release(lease, "cancelled")
        except BaseException:
            # _release retains the lease in _pending_cleanup for explicit retry.
            pass

    def release_deferred_awaitable(self, awaitable: Any) -> bool:
        """Release a lease only after a non-standard awaitable has stopped running."""
        with self._lock:
            entry = self._unsupported_async.pop(id(awaitable), None)
            self._stats["unsupported_async_pending"] = len(self._unsupported_async)
        if entry is None or entry[0] is not awaitable:
            return False
        self._release(entry[1], "cancelled")
        return True

    def run(self, *args: Any, **kwargs: Any) -> Any:
        lease = self.runtime.acquire_request()
        self._start()
        artifact = lease.artifact
        deferred_async = False
        try:
            executor = artifact.executor
            if not callable(executor):
                raise TypeError("ServingArtifact.executor must be callable")
            with self.torch.inference_mode():
                result = executor(
                    artifact.model, lease.kv_cache, *args, **kwargs
                )
            if inspect.isawaitable(result):
                close_fn = getattr(result, "close", None)
                if callable(close_fn):
                    # A never-awaited coroutine can be closed synchronously.
                    close_fn()
                else:
                    add_done = getattr(result, "add_done_callback", None)
                    cancel = getattr(result, "cancel", None)
                    if callable(add_done):
                        if callable(cancel):
                            cancel()
                        add_done(lambda _done, owned=lease: self._async_lease_done(owned))
                        deferred_async = True
                    else:
                        # Fail safe: do not release a generation while an unknown
                        # awaitable may still be executing. Caller must explicitly
                        # confirm it has stopped via release_deferred_awaitable().
                        with self._lock:
                            self._unsupported_async[id(result)] = (result, lease)
                            self._stats["unsupported_async_pending"] = len(self._unsupported_async)
                        deferred_async = True
                raise UnsupportedAsyncResult(
                    "awaitable result rejected; use a lease-aware async adapter; "
                    "the generation lease is retained until cancellation/drain"
                )
            if isinstance(result, Future):
                # The worker must itself establish torch.inference_mode(), because
                # PyTorch inference mode is thread-local and is not inherited.
                result = result.result()
            if isinstance(result, Iterator):
                return LeasedTorchIterator(
                    result, lease, self.torch, self._release
                )
        except BaseException as original:
            if deferred_async:
                raise original
            try:
                self._release(lease, "failed")
            except BaseException as cleanup:
                raise RequestCleanupError(
                    "request failed and request lease cleanup also failed"
                ) from cleanup
            raise original

        try:
            self._release(lease, "completed")
        except BaseException as cleanup:
            raise RequestCleanupError(
                "inference completed but KV-cache cleanup failed; retry_cache_cleanup() "
                "retains and retries the request lease"
            ) from cleanup
        return result


def build_target_generation(
    runtime: ServingGenerationRuntime,
    target_version: str,
    builder: Callable[[ServingArtifact, str], ServingArtifact],
    verifier: Callable[[ServingArtifact, ServingArtifact, dict[str, Any]], bool],
    torch_module: Any = None,
) -> int:
    """Build a private PyTorch Target and CAS-publish it over the pinned Base.

    builder(base_artifact, target_version) must create a new nn.Module, apply the
    RFS2 Target privately (e.g. through the selected W16.5-W16.9 delta pipeline),
    and return a complete ServingArtifact with a fresh Executor and cache factory.
    verifier(base, candidate, isolation_report) must perform the real RFS2 integrity
    and model-state checks and return literal True.
    """
    if not callable(builder) or not callable(verifier):
        raise TypeError("builder and verifier must be callable")
    ticket = runtime.begin_build(target_version)
    candidate: Optional[ServingArtifact] = None
    base: Optional[ServingArtifact] = None
    publish_attempted = False
    try:
        with ticket.work() as pinned_base:
            base = pinned_base
            ticket.checkpoint()
            candidate = builder(pinned_base, target_version)
            ticket.checkpoint()

        if not isinstance(candidate, ServingArtifact):
            raise TypeError("builder must return a ServingArtifact")
        if not callable(candidate.executor):
            raise TypeError("Target Executor must be callable")
        if not callable(candidate.kv_cache_factory):
            raise TypeError("Target KV-cache factory must be callable")

        # A staging cleanup callback must only drop Target-owned references/resources.
        # It must never mutate Base tensors. Defaulting to a no-op lets Python/Torch
        # reclaim a rejected private candidate by normal reference counting/GC.
        if candidate.dispose_staging is None:
            candidate = replace(candidate, dispose_staging=lambda _model: None)

        def strict_verify(published_candidate: ServingArtifact) -> bool:
            if base is None:
                raise TorchIntegrationError("Base snapshot was not retained")
            isolation = assert_private_torch_module(
                base.model, published_candidate.model, torch_module
            )
            result = verifier(base, published_candidate, isolation)
            return result is True

        publish_attempted = True
        return ticket.publish(candidate, strict_verify)
    except BaseException:
        if candidate is not None and not publish_attempted:
            # Route a late/cancelled candidate through Runtime's staging cleanup.
            try:
                ticket.publish(candidate, lambda _candidate: False)
            except BaseException:
                pass
        ticket.cancel()
        raise
