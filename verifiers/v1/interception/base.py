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
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from verifiers.v1.session import RolloutSession


# (base_url, model_secret, state_secret): model inference and task state deliberately use
# separate capabilities. `base_url` is universally reachable — the interception is exposed
# whenever any consumer is remote.
Slot = tuple[str, str, str]


class Interception(ABC):
    """How rollouts reach the host interception server. `start` brings the servers up (or
    arms lazy growth), `stop` tears every server (+ its tunnel) down via `stack` — LIFO,
    even if one teardown fails; `async with` wraps the two. Each rollout `acquire`s a slot
    and frees it on exit."""

    def __init__(
        self, *, requires_tunnel: bool = False, uses_prime_lan: bool = False
    ) -> None:
        self.stack = AsyncExitStack()
        self.requires_tunnel = requires_tunnel
        self.uses_prime_lan = uses_prime_lan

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
    def acquire(
        self,
        session: RolloutSession,
        *,
        lan_network_id: str | None = None,
    ) -> AbstractAsyncContextManager[Slot]:
        """Register `session` on a server (bringing one up if needed) and yield its `Slot`;
        free it on exit. When `lan_network_id` is given and the interception runs inside a
        Prime VM, that VM joins the rollout's private LAN for the duration of the slot."""
