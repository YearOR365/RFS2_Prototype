"""Request-scoped Executor adapter for the isolated W16.10-D generation prototype.

The adapter pins exactly one GenerationLease for the complete inference call.
A synchronous Future is awaited before release. Iterators keep the lease until
exhaustion or explicit close. The payload itself must be an immutable per-generation
Executor/model/storage object; this module cannot freeze arbitrary PyTorch state.
"""
from __future__ import annotations

import inspect
from collections.abc import Iterator
from concurrent.futures import Future
from threading import Lock
from typing import Any, Callable

from w16_10_d_transaction_coordinator_prototype import Coordinator, Generation, GenerationLease


class ExecutorAdapterError(RuntimeError):
    pass


class LeasedResultIterator(Iterator):
    """Iterator whose generation lease lives until exhaustion, error, or close.

    A single consumer thread is expected, matching normal token streaming. Calling
    close() is idempotent. If iteration is abandoned, callers should close explicitly
    or use it as a context manager.
    """

    def __init__(
        self,
        iterator: Iterator,
        lease: GenerationLease,
        on_finish: Callable[[str], None],
    ):
        self._iterator = iterator
        self._lease = lease
        self._on_finish = on_finish
        self._lock = Lock()
        self._closed = False

    def __iter__(self):
        return self

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def __next__(self):
        with self._lock:
            if self._closed:
                raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self._finish("completed")
            raise
        except BaseException:
            self._finish("failed")
            raise

    def _finish(self, status: str):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            close = getattr(self._iterator, "close", None)
            if close is not None:
                close()
        finally:
            self._on_finish(status)

    def close(self):
        self._finish("cancelled")

    def __del__(self):
        try:
            self.close()
        except BaseException:
            # Best-effort last-resort release; explicit close/context management
            # remains the deterministic lifecycle contract.
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._finish("failed")
        elif not self.closed:
            self._finish("cancelled")


class GenerationExecutorAdapter:
    """Invoke one executor request against one leased generation snapshot.

    executor_fn signature:
        executor_fn(generation: Generation, *args, **kwargs) -> result

    Contract:
    - executor_fn must use only the supplied generation for the whole request;
    - generation.payload must reference immutable per-generation model/storage;
    - it must not read Coordinator.active or mutate a shared active PyTorch module;
    - if it returns an iterator, the lease remains held until exhausted/closed;
    - if it returns concurrent.futures.Future, the adapter waits for completion
      before releasing the lease;
    - native async/awaitable results are rejected; use a dedicated async adapter
      that holds the lease across await.
    """

    def __init__(
        self,
        coordinator: Coordinator,
        executor_fn: Callable[..., Any],
    ):
        if not callable(executor_fn):
            raise TypeError("executor_fn must be callable")
        self._coordinator = coordinator
        self._executor_fn = executor_fn
        self._lock = Lock()
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_failed = 0
        self._requests_cancelled = 0
        self._active_by_generation: dict[int, int] = {}

    def _begin(self, generation_id: int):
        with self._lock:
            self._requests_started += 1
            self._active_by_generation[generation_id] = (
                self._active_by_generation.get(generation_id, 0) + 1
            )

    def _finish(self, lease: GenerationLease, generation_id: int, status: str):
        try:
            lease.close()
        finally:
            with self._lock:
                count = self._active_by_generation.get(generation_id, 0)
                if count <= 1:
                    self._active_by_generation.pop(generation_id, None)
                else:
                    self._active_by_generation[generation_id] = count - 1
                if status == "completed":
                    self._requests_completed += 1
                elif status == "failed":
                    self._requests_failed += 1
                elif status == "cancelled":
                    self._requests_cancelled += 1

    def run(self, *args, **kwargs):
        """Run one inference request and retain its lease through completion.

        For iterator results, returns LeasedResultIterator. The caller must exhaust
        or explicitly close it. For Future results, blocks until the Future resolves.
        """
        lease = self._coordinator.acquire_active_generation()
        generation = lease.generation
        generation_id = generation.generation_id
        self._begin(generation_id)

        finished = False

        def finish(status: str):
            nonlocal finished
            if finished:
                return
            finished = True
            self._finish(lease, generation_id, status)

        try:
            result = self._executor_fn(generation, *args, **kwargs)
            if isinstance(result, Future):
                result = result.result()
            if inspect.isawaitable(result):
                close = getattr(result, "close", None)
                if close is not None:
                    close()
                raise ExecutorAdapterError(
                    "Executor returned an awaitable; async inference needs an "
                    "adapter that holds GenerationLease across await"
                )
            if isinstance(result, Iterator):
                return LeasedResultIterator(result, lease, finish)
            finish("completed")
            return result
        except BaseException:
            finish("failed")
            raise

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests_started": self._requests_started,
                "requests_completed": self._requests_completed,
                "requests_failed": self._requests_failed,
                "requests_cancelled": self._requests_cancelled,
                "active_requests": sum(self._active_by_generation.values()),
                "active_by_generation": {
                    str(key): value
                    for key, value in sorted(self._active_by_generation.items())
                },
            }
