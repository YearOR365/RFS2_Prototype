"""Bounded ordered parallel execution primitives for RFS2."""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Executor, Future
from typing import Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")
R = TypeVar("R")

MAX_WORKERS = 32


def resolve_parallel_workers(workers: int = 1) -> int:
    """Validate an explicit worker count. One worker preserves serial behavior."""
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or workers < 1
        or workers > MAX_WORKERS
    ):
        raise ValueError(f"parallel_workers must be an integer from 1 to {MAX_WORKERS}")
    return workers


def resolve_max_pending(max_pending: int | None, workers: int) -> int:
    """Bound queued plus running tasks to cap transient memory."""
    if max_pending is None:
        return max(1, workers * 2)
    if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
        raise ValueError("max_pending_chunks must be a positive integer or None")
    return max_pending


def ordered_parallel_map(
    executor: Executor | None,
    function: Callable[[T], R],
    items: Iterable[T],
    *,
    max_pending: int,
    admission_gate: threading.BoundedSemaphore | None = None,
) -> Iterator[R]:
    """Run independent tasks concurrently and yield results in input order.

    At most max_pending futures are submitted by this iterator. An optional
    shared admission gate additionally caps queued/running tasks across multiple
    iterators that share an executor. On early close, queued tasks are cancelled.
    The worker function must not mutate shared archive state.
    """
    if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
        raise ValueError("max_pending must be a positive integer")
    if executor is None:
        for item in items:
            yield function(item)
        return

    iterator = iter(items)
    pending: deque[Future[R]] = deque()
    exhausted = False

    def submit_one() -> None:
        nonlocal exhausted
        if exhausted:
            return
        try:
            item = next(iterator)
        except StopIteration:
            exhausted = True
            return
        if admission_gate is not None:
            admission_gate.acquire()
        try:
            future = executor.submit(function, item)
        except BaseException:
            if admission_gate is not None:
                admission_gate.release()
            raise
        if admission_gate is not None:
            future.add_done_callback(lambda _future: admission_gate.release())
        pending.append(future)

    try:
        for _ in range(max_pending):
            submit_one()
            if exhausted:
                break
        while pending:
            future = pending.popleft()
            result = future.result()
            yield result
            submit_one()
    finally:
        for future in pending:
            future.cancel()
