"""`invoke_all` joins every scoring handler before propagating a failure."""

import asyncio

import pytest

from verifiers.v1.utils.decorators import invoke_all


async def test_invoke_all_cancels_and_joins_sibling_on_failure() -> None:
    events: list[str] = []

    async def slow(trace) -> float:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            events.append("slow cancelled")
            raise
        events.append("slow finished")
        return 1.0

    async def failing(trace) -> float:
        raise RuntimeError("judge call failed")

    with pytest.raises(RuntimeError, match="judge call failed"):
        await invoke_all([slow, failing], {"trace": None})

    # The sibling was cancelled and joined before the failure propagated,
    # so nothing can record onto the trace after scoring returns.
    assert events == ["slow cancelled"]
    await asyncio.sleep(0)
    assert events == ["slow cancelled"]


async def test_invoke_all_waits_for_sibling_cleanup() -> None:
    cleaned = asyncio.Event()

    async def slow(trace) -> float:
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            cleaned.set()

    async def failing(trace) -> float:
        raise RuntimeError("judge call failed")

    with pytest.raises(RuntimeError, match="judge call failed"):
        await invoke_all([slow, failing], {"trace": None})

    assert cleaned.is_set()


async def test_invoke_all_returns_results_in_order() -> None:
    async def first(trace) -> float:
        await asyncio.sleep(0.05)
        return 1.0

    async def second(trace) -> float:
        return 2.0

    assert await invoke_all([first, second], {"trace": None}) == [1.0, 2.0]
    assert await invoke_all([second], {"trace": None}) == [2.0]
    assert await invoke_all([], {"trace": None}) == []


async def test_invoke_all_cancellation_joins_handlers() -> None:
    events: list[str] = []

    async def slow(trace) -> float:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        return 1.0

    task = asyncio.create_task(invoke_all([slow, slow], {"trace": None}))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == ["cancelled", "cancelled"]
