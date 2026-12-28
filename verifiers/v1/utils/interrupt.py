"""Signal handling for the run, validate and debug CLIs."""

import asyncio
import signal
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T")
_preparing = ContextVar("preparing_taskset", default=False)


@contextmanager
def preparing_taskset() -> Iterator[None]:
    """Mark synchronous loading that cannot observe a queued cancellation."""
    token = _preparing.set(True)
    try:
        yield
    finally:
        _preparing.reset(token)


def run_interruptible(coro: Coroutine[Any, Any, T]) -> T:
    """Cancel the CLI task once, allowing it to drain writes before loop shutdown."""
    interrupted = False

    async def main() -> T:
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()
        assert owner is not None

        def interrupt() -> None:
            nonlocal interrupted
            if owner.done():
                return
            if interrupted:
                logger.warning("Cleaning up - please wait (interrupt ignored)")
                return
            interrupted = True
            logger.warning("Cleaning up after an interrupt - please wait")
            owner.cancel()

        def handle(*_) -> None:
            nonlocal interrupted
            if (
                not interrupted
                and _preparing.get()
                and asyncio.current_task(loop) is owner
            ):
                # A synchronous loader can block in e.g. subprocess.run. Unwind
                # that call now, before any work from the taskset is running.
                interrupted = True
                raise asyncio.CancelledError
            # Raising KeyboardInterrupt in the loop itself would cancel every
            # pending task, including the inner tasks protected by asyncio.shield.
            loop.call_soon_threadsafe(interrupt)

        previous = {}
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, handle)
            return await coro
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    try:
        return asyncio.run(main())
    except asyncio.CancelledError:
        if interrupted:
            raise KeyboardInterrupt from None
        raise
