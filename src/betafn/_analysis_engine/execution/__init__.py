"""Internal process execution: numeric payloads, bounded queues, ordered results."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from itertools import islice
from multiprocessing import get_context
from typing import TypeVar

from betafn._analysis_engine.core.errors import ConfigurationError

T = TypeVar("T")
R = TypeVar("R")


def validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ConfigurationError("workers must be a positive integer; 1 executes serially")


_UNSET = object()
_SHARED: object = None


def _initialize_worker(shared: object = _UNSET) -> None:
    # A process pool supplies the outer parallelism for TLN's numba kernels.
    from numba import set_num_threads
    set_num_threads(1)
    global _SHARED
    _SHARED = shared


def _run_batch(function: Callable[[T], R], batch: tuple[T, ...]) -> tuple[R, ...]:
    return tuple(function(task) for task in batch)


def _run_shared_batch(function: Callable[[object, T], R], batch: tuple[T, ...]) -> tuple[R, ...]:
    return tuple(function(_SHARED, task) for task in batch)


def ordered_map(
    function: Callable[..., R], tasks: Iterable[T], *, workers: int, batch_size: int = 1,
    on_wait: Callable[[], None] | None = None, shared: object = _UNSET,
) -> Generator[R, None, None]:
    """Bound in-flight work and preserve input order, including diagnostics.

    Worker functions must be importable module functions. Callers supply only
    numeric data and ordinary metadata, never existing gvar estimates. Spawn
    avoids inheriting gvar registries and numerical thread pools via fork.

    ``shared`` (e.g. a covariance common to every task) is sent to each worker
    once, when it starts, and ``function`` is then called as function(shared,
    task): tasks stay small, so batch_size=1 balances uneven task times.
    Work is submitted whenever any worker frees up, not only when the oldest
    batch finishes, so a slow batch never idles the others; finished results
    wait (at most 16 x workers batches, e.g. ~200 MB of joint-fit results at 12
    workers) to be yielded in order.
    """
    validate_workers(workers)
    if workers == 1:
        if shared is _UNSET:
            yield from map(function, tasks)
        else:
            yield from (function(shared, task) for task in tasks)
        return
    iterator = iter(tasks)
    first = tuple(islice(iterator, batch_size))
    if not first:
        return
    runner = _run_batch if shared is _UNSET else _run_shared_batch
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                   initializer=_initialize_worker, initargs=(shared,))
    pending: deque[Future[tuple[R, ...]]] = deque()
    exhausted = False

    def top_up() -> None:
        # Keep about two batches per worker running; bound finished-but-unyielded results.
        nonlocal exhausted
        while not exhausted and len(pending) < 16*workers and sum(not f.done() for f in pending) < 2*workers:
            batch = tuple(islice(iterator, batch_size))
            if not batch:
                exhausted = True
                return
            pending.append(executor.submit(runner, function, batch))

    try:
        pending.append(executor.submit(runner, function, first))
        top_up()
        while pending:
            head = pending[0]
            while not head.done():
                running = [f for f in pending if not f.done()]
                if not wait(running, timeout=10., return_when=FIRST_COMPLETED).done and on_wait is not None:
                    on_wait()
                top_up()
            pending.popleft()
            result = head.result()
            top_up()
            yield from result
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
