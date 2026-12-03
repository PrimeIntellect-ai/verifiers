"""Checkpointable component lifecycle protocol for rollout-managed components."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Checkpointable(Protocol):
    """Lifecycle contract for host-side components attached to a rollout.

    Components registered on `Rollout` participate uniformly in checkpointing
    (`checkpoint` / `reattach`), cross-process restore (`restore`), and teardown
    (`aclose`).
    """

    async def checkpoint(self) -> dict[str, Any] | None: ...

    async def reattach(self) -> None: ...

    async def restore(self, state: dict[str, Any]) -> None: ...

    async def aclose(self, *, abandon: bool = False) -> None: ...
