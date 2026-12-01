"""Pools of shared interception servers, so N concurrent rollouts need ~N/multiplex
servers + tunnels rather than one each.

Behind a remote consumer each interception server needs a tunnel, and prime tunnel creation
is rate-capped per API token — so one-tunnel-per-rollout caps how wide a remote eval (or env
server) can fan out. Each shared `InterceptionServer` multiplexes rollouts behind one
tunnel; the harness is unchanged, authenticating with a per-rollout secret the server routes
by. Two shapes: `ElasticInterceptionPool` warms one server, then grows on demand (`multiplex`
rollouts each, always prime tunnels — the only kind the framework can mint) and fits both a
bounded eval runner and an unbounded request load; `StaticInterceptionPool` is a
fixed set of servers (each with its own tunnel choice, e.g. bring-your-own endpoints), balanced
least-loaded.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from verifiers.v1.configs.interception import (
    ElasticInterceptionPoolConfig,
    InterceptionServerConfig,
    PrimeTunnelConfig,
    StaticInterceptionPoolConfig,
)
from verifiers.v1.errors import TunnelError
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.prime_lan import (
    MAX_LANS_PER_SANDBOX,
    PrimeLanInterceptionServer,
)
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.session import RolloutSession
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger, isolated

logger = get_logger(__name__)


class StaticInterceptionPool(Interception):
    """A fixed set of interception servers, all started up front; `acquire` hands a rollout
    a slot on the least-loaded one. No capacity cap — sizing the set to the load is the
    operator's call (it's the shape for pre-provisioned/bring-your-own endpoints)."""

    def __init__(
        self,
        config: StaticInterceptionPoolConfig,
        requires_tunnel: bool = False,
        state_service_secrets: tuple[str, ...] = (),
    ) -> None:
        super().__init__(requires_tunnel=requires_tunnel)
        self.config = config
        self.servers = [
            InterceptionServer(server, requires_tunnel, state_service_secrets)
            for server in config.servers
        ]

    async def start(self) -> None:
        for server in self.servers:
            await self.stack.enter_async_context(server)

    @asynccontextmanager
    async def acquire(
        self,
        session: RolloutSession,
        *,
        lan_network_id: str | None = None,
    ) -> AsyncIterator[Slot]:
        # server.acquire registers before its first yield, so concurrent acquires see the
        # updated load before choosing their own least-loaded server.
        healthy = [server for server in self.servers if server.healthy]
        if not healthy:
            raise TunnelError(
                "no interception servers left: all their tunnels are gone"
            )
        server = min(healthy, key=lambda s: s.load)
        async with server.acquire(session, lan_network_id=lan_network_id) as slot:
            yield slot


class ElasticInterceptionPool(Interception):
    """Warm the first interception server on start, then grow on demand: `multiplex`
    rollouts share one server (one prime tunnel behind a remote consumer, or one Prime
    LAN interception VM when `use_prime_lan=True`, capped at 32 LANs per VM); `acquire`
    hands a rollout a slot on one, bringing up a new server when all are at capacity."""

    def __init__(
        self,
        config: ElasticInterceptionPoolConfig | None = None,
        requires_tunnel: bool = False,
        state_service_secrets: tuple[str, ...] = (),
        *,
        use_prime_lan: bool = False,
    ) -> None:
        super().__init__(requires_tunnel=requires_tunnel, uses_prime_lan=use_prime_lan)
        self.config = config or ElasticInterceptionPoolConfig()
        self.use_prime_lan = use_prime_lan
        self.multiplex = (
            max(1, min(self.config.multiplex, MAX_LANS_PER_SANDBOX))
            if use_prime_lan
            else self.config.multiplex
        )
        self.state_service_secrets = state_service_secrets
        self.servers: list[InterceptionServer | PrimeLanInterceptionServer] = []
        self._lock = asyncio.Lock()
        self._warm_task: (
            asyncio.Task[InterceptionServer | PrimeLanInterceptionServer] | None
        ) = None

    async def start(self) -> None:
        self._warm_task = asyncio.create_task(self._server())

    async def stop(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._warm_task
        await super().stop()

    async def _free_retired(self) -> None:
        """Stop retired servers whose rollouts have left. A rollout still on one is using
        its client, so that server waits for a later call. Shielded: an acquire cancelled
        mid-stop would leave the listener open, with nothing left to close it."""
        for server in [s for s in self.servers if not s.healthy and s.load == 0]:
            self.servers.remove(server)
            try:
                await run_shielded(server.stop())
            except Exception:
                logger.warning(
                    "Failed to stop a retired interception server", exc_info=True
                )

    async def _server(self) -> InterceptionServer | PrimeLanInterceptionServer:
        """A server with spare capacity — reuse one under `multiplex`, else bring up a new
        one (its own tunnel or Prime LAN VM, on `stack`, torn down with the pool). Acquires
        hold `_lock`; the warm task runs before they reach this path."""
        await self._free_retired()
        for server in self.servers:
            if (
                server.healthy
                and server.load < self.multiplex
                and (
                    not isinstance(server, PrimeLanInterceptionServer)
                    or server.lan_count < MAX_LANS_PER_SANDBOX
                )
            ):
                return server
        if self.use_prime_lan:
            server: InterceptionServer | PrimeLanInterceptionServer = (
                PrimeLanInterceptionServer(
                    state_service_secrets=self.state_service_secrets
                )
            )
        else:
            # Pin prime explicitly — the only tunnel kind that can be minted on demand.
            server = InterceptionServer(
                InterceptionServerConfig(tunnel=PrimeTunnelConfig()),
                self.requires_tunnel,
                self.state_service_secrets,
            )
        # The pool outlives the rollout that grows it: its server (and the tasks the
        # server starts) log without that rollout's scope.
        with isolated():
            await self.stack.enter_async_context(server)
            self.servers.append(server)
            logger.info(
                "Grew interception pool to %d server(s) multiplex=%d",
                len(self.servers),
                self.multiplex,
            )
        return server

    @asynccontextmanager
    async def acquire(
        self,
        session: RolloutSession,
        *,
        lan_network_id: str | None = None,
    ) -> AsyncIterator[Slot]:
        if self._warm_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(self._warm_task)
            self._warm_task = None
        # Register under `_lock` so concurrent acquires see each other's load, then
        # run any LAN control-plane I/O outside `_lock` so rollouts don't serialize.
        async with self._lock:
            server = await self._server()
            model_secret, state_secret = server.register(session)
        attached = False
        try:
            if lan_network_id is not None and isinstance(
                server, PrimeLanInterceptionServer
            ):
                await server.attach_lan(lan_network_id)
                attached = True
            yield server.base_url, model_secret, state_secret
        finally:
            server.unregister(model_secret, state_secret)
            if (
                attached
                and lan_network_id is not None
                and isinstance(server, PrimeLanInterceptionServer)
            ):
                await run_shielded(server.detach_lan(lan_network_id))
