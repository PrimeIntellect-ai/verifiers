"""Asyncio helpers shared across the framework."""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")
K = TypeVar("K")


def loop_resource(
    resources: dict[asyncio.AbstractEventLoop, T], factory: Callable[[], T]
) -> T:
    """Reuse a resource within its event loop and discard closed loops on a miss."""
    loop = asyncio.get_running_loop()
    if loop not in resources:
        for stale in list(resources):
            if stale.is_closed():
                resources.pop(stale, None)
        resources[loop] = factory()
    return resources[loop]


def loop_lock(
    locks: dict[asyncio.AbstractEventLoop, dict[K, asyncio.Lock]], key: K
) -> asyncio.Lock:
    """Return the lock for this key in the running loop."""
    current = loop_resource(locks, dict)
    if key not in current:
        current[key] = asyncio.Lock()
    return current[key]


async def run_shielded(coro: Awaitable[T]) -> T:
    """Run `coro` to completion even if the surrounding task is cancelled, then re-raise
    the cancellation. A bare `asyncio.shield` is not enough: on cancellation it re-raises
    immediately while the inner task runs on orphaned — and the loop's shutdown then
    cancels that orphan mid-await anyway. This keeps awaiting (absorbing repeated task
    cancellations) until `coro` finishes, then re-raises the cancellation.
    If `coro` raises without a cancellation, the error propagates unchanged; with one,
    the cancellation wins and the error is chained under it (`from`), so it is never
    silently lost."""
    task = asyncio.ensure_future(coro)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as e:
            cancelled = e
        except BaseException:  # noqa: BLE001, S110 - re-raised or chained below
            pass  # `coro` itself failed → task is done; re-raised (or chained) below
    if cancelled is not None:
        raise cancelled from (None if task.cancelled() else task.exception())
    return task.result()


async def run_concurrently(*calls: Coroutine[Any, Any, object]) -> None:
    """Cancel and join siblings, keeping the first failure catchable by retry rules."""
    try:
        async with asyncio.TaskGroup() as group:
            for call in calls:
                group.create_task(call)
    except ExceptionGroup as failed:
        first = failed.exceptions[0]
        raise first from (failed if len(failed.exceptions) > 1 else first.__cause__)
