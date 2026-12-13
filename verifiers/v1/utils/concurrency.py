"""Keep the lifetime of concurrent work inside the resources it uses."""

import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar, cast

from verifiers.v1.utils.aio import run_shielded

T = TypeVar("T")


async def gather_owned(
    coros: Iterable[Coroutine[Any, Any, T]],
    *,
    max_pending: int | None = None,
    collect: bool = True,
) -> list[T]:
    """Gather in order and join all children before propagating a failure.

    A plain gather can return as soon as one child fails or finishes cancelling,
    while its siblings still need their runtime or have a pending write.
    With a limit, pull work only when a slot frees up, including any time
    spent writing the result. With collect=False, discard each result.
    """
    if max_pending is not None and max_pending < 1:
        raise ValueError("max_pending must be positive")
    tasks: dict[asyncio.Task[T], int] = {}
    finished: asyncio.Queue[asyncio.Task[T]] = asyncio.Queue()
    results: list[T | None] = []

    async def reap() -> None:
        task = await finished.get()
        index = tasks.pop(task)
        value = task.result()
        if collect:
            results[index] = value

    try:
        for index, coro in enumerate(coros):
            task = asyncio.create_task(coro)
            tasks[task] = index
            if max_pending is not None:
                if collect:
                    results.append(None)
                task.add_done_callback(finished.put_nowait)
                if len(tasks) == max_pending:
                    await reap()
        if max_pending is None:
            values = await asyncio.gather(*tasks)
            return values if collect else []
        while tasks:
            await reap()
        # Every pending task has filled its slot, including those returning None.
        return cast(list[T], results)
    except BaseException:
        for task in tasks:
            # Gather may have already delivered cancellation. Don't interrupt
            # cleanup a second time in that case.
            if not task.cancelling():
                task.cancel()
        await run_shielded(asyncio.gather(*tasks, return_exceptions=True))
        raise
