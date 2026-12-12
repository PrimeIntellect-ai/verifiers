"""Signal handling for the run, validate and debug CLIs."""

import asyncio
import signal
from collections.abc import Coroutine
from typing import Any, TypeVar

from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T")


def run_interruptible(coro: Coroutine[Any, Any, T]) -> T:
    """Cancel the CLI task once, allowing it to drain writes before loop shutdown."""
    interrupted = False

    async def main() -> T:
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()
        assert owner is not None

        def interrupt() -> None:
            nonlocal interrupted
            if interrupted:
                logger.warning("Cleaning up - please wait (interrupt ignored)")
                return
            interrupted = True
            logger.warning("Cleaning up after an interrupt - please wait")
            owner.cancel()

        def handle(*_) -> None:
            # Raising KeyboardInterrupt here would make asyncio.run cancel every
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
        result = asyncio.run(main())
    except asyncio.CancelledError:
        if interrupted:
            raise KeyboardInterrupt from None
        raise
    if interrupted:
        raise KeyboardInterrupt
    return result
