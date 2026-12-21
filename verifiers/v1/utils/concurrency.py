"""Keep the lifetime of concurrent work inside the resources it uses."""

import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar

from verifiers.v1.utils.aio import run_shielded

T = TypeVar("T")


async def gather_owned(coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Gather in order and join all children before propagating a failure.

    A plain gather can return as soon as one child fails or finishes cancelling,
    while its siblings still need their runtime or have a pending write.
    """
    tasks: list[asyncio.Task[T]] = []
    try:
        for coro in coros:
            tasks.append(asyncio.create_task(coro))
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            # Gather may have already delivered cancellation. Don't interrupt
            # cleanup a second time in that case.
            if not task.cancelling():
                task.cancel()
        await run_shielded(asyncio.gather(*tasks, return_exceptions=True))
        raise
