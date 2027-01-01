"""Bounded in-process parallel execution primitives for RFS2."""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import Executor, Future
from threading import BoundedSemaphore
from typing import Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_DEFAULT_WORKER_CAP = 8
_MAX_WORKERS = 64


def resolve_parallel_workers(workers: int | None = None) -> int:
    """Resolve a safe worker count; explicit 1 selects the serial path."""
    if workers is None:
        return max(1, min(os.cpu_count() or 1, _DEFAULT_WORKER_CAP))
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or workers < 1
        or workers > _MAX_WORKERS
    ):
        raise ValueError(
            f"parallel_workers must be an integer from 1 to {_MAX_WORKERS}, or None"
        )
    return workers


def resolve_max_pending(max_pending: int | None, workers: int) -> int:
    """Bound queued plus running work to limit temporary memory."""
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
    submission_gate: BoundedSemaphore | None = None,
) -> Iterator[R]:
    """Apply function concurrently while yielding in input order.

    At most max_pending futures are submitted at a time. On early generator
    close or a worker failure, not-yet-started tasks are cancelled. Functions
    must be independent and must not mutate shared archive state.
    """
    if max_pending < 1:
        raise ValueError("max_pending must be positive")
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
        if submission_gate is not None:
            submission_gate.acquire()
        try:
            future = executor.submit(function, item)
        except BaseException:
            if submission_gate is not None:
                submission_gate.release()
            raise
        if submission_gate is not None:
            future.add_done_callback(lambda _future: submission_gate.release())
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
