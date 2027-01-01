"""The interception contract: hand each rollout a slot on a host interception server.

Three shapes, picked by `InterceptionConfig` type (see `make_interception`): a single
`InterceptionServer`, a fixed `StaticInterceptionPool`, or an on-demand
`ElasticInterceptionPool`. From the outside they behave the same: start/stop (or the async
context manager wrapping them) bound the lifecycle — one eval, one topology run, or one
agent `.run` — and each rollout `acquire`s a slot and frees it. An `Interception` can be
shared: whoever entered it owns the lifecycle; borrowers only `acquire`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from verifiers.v1.interception.server import InterceptionServer
    from verifiers.v1.runtimes import Runtime
    from verifiers.v1.session import RolloutSession


@dataclass(frozen=True)
class Slot:
    """One evaluator registration, with separate model and state capabilities."""

    server: InterceptionServer
    model_secret: str = field(repr=False)
    state_secret: str = field(repr=False)

    def url(self, runtime: Runtime) -> str:
        """Use loopback for local consumers even when another role needs a tunnel."""
        base = (
            f"http://127.0.0.1:{self.server.port}"
            if runtime.is_local
            else self.server.base_url.rstrip("/")
        )
        return runtime.host_url(base).rstrip("/")


class Interception(ABC):
    """How rollouts reach the host interception server. `start` brings the servers up (or
    arms lazy growth), `stop` tears every server (+ its tunnel) down via `stack` — LIFO,
    even if one teardown fails; `async with` wraps the two. Each rollout `acquire`s a slot
    and frees it on exit."""

    def __init__(self, *, requires_tunnel: bool = False) -> None:
        self.stack = AsyncExitStack()
        self.requires_tunnel = requires_tunnel

    @abstractmethod
    async def start(self) -> None:
        """Bring the interception up; resources land on `stack` so `stop` frees them."""

    async def stop(self) -> None:
        await self.stack.aclose()

    async def __aenter__(self) -> Self:
        try:
            await self.start()
        except BaseException:
            # unwind whatever `start` already put on the stack
            await self.stop()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    @abstractmethod
    def acquire(self, session: RolloutSession) -> AbstractAsyncContextManager[Slot]:
        """Register `session` on a server (bringing one up if needed) and yield its `Slot`;
        free it on exit."""
