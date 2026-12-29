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
    async def acquire(self, session: RolloutSession) -> AsyncIterator[Slot]:
        # server.acquire registers before its first yield, so concurrent acquires see the
        # updated load before choosing their own least-loaded server.
        server = None
        least = None
        for candidate in self.servers:
            if not candidate.healthy:
                continue
            load = candidate.load
            if least is None or load < least:
                server, least = candidate, load
                if not load:
                    break
        if server is None:
            raise TunnelError(
                "no interception servers left: all their tunnels are gone"
            )
        async with server.acquire(session) as slot:
            yield slot


class ElasticInterceptionPool(Interception):
    """Warm the first interception server on start, then grow on demand: `multiplex`
    rollouts share one server (one prime tunnel behind a remote consumer); `acquire` hands
    a rollout a slot on one, bringing up a new server when all are at capacity."""

    def __init__(
        self,
        config: ElasticInterceptionPoolConfig | None = None,
        requires_tunnel: bool = False,
        state_service_secrets: tuple[str, ...] = (),
    ) -> None:
        super().__init__(requires_tunnel=requires_tunnel)
        self.config = config or ElasticInterceptionPoolConfig()
        self.state_service_secrets = state_service_secrets
        self.servers: list[InterceptionServer] = []
        self._lock = asyncio.Lock()
        self._warm_task: asyncio.Task[InterceptionServer] | None = None

    async def start(self) -> None:
        self._warm_task = asyncio.create_task(self._server())

    async def stop(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._warm_task
            self._warm_task = None
        # Own live servers in one place. Register their exits only at shutdown so
        # a long-lived pool doesn't keep every retired server and its clients alive.
        for server in self.servers:
            self.stack.push_async_exit(server)
        self.servers.clear()
        await super().stop()

    async def _retire(self, server: InterceptionServer) -> None:
        try:
            await server.stop()
        except BaseException:
            # A failed stop still gets its original second chance at pool shutdown.
            self.stack.push_async_callback(server.stop)
            raise

    async def _free_retired(self) -> None:
        """Stop retired servers whose rollouts have left. A rollout still on one is using
        its client, so that server waits for a later call. Claimed one at a time and
        shielded: cancelling mid-stop finishes the claimed server without orphaning
        the rest or racing concurrent acquires."""
        while (
            server := next(
                (s for s in self.servers if not s.healthy and s.load == 0), None
            )
        ) is not None:
            self.servers.remove(server)
            try:
                await run_shielded(self._retire(server))
            except Exception:
                logger.warning(
                    "Failed to stop a retired interception server", exc_info=True
                )

    def _pick(self) -> InterceptionServer | None:
        limit = self.config.multiplex
        for server in self.servers:
            if server.healthy and server.load < limit:
                return server
        return None

    async def _server(self) -> InterceptionServer:
        """A server with spare capacity — reuse one under `multiplex`, else bring up a new
        one with its own tunnel. Acquires hold the lock only when growing.
        The warm task runs before they reach this path."""
        await self._free_retired()
        if (server := self._pick()) is not None:
            return server
        # Pin prime explicitly — the only tunnel kind that can be minted on demand.
        server = InterceptionServer(
            InterceptionServerConfig(tunnel=PrimeTunnelConfig()),
            self.requires_tunnel,
            self.state_service_secrets,
        )
        # The pool outlives the rollout that grows it: its server (and the tasks the
        # server starts) log without that rollout's scope.
        with isolated():
            # __aenter__ unwinds a partial start. From here either retirement
            # or pool shutdown owns the exit.
            await server.__aenter__()
            self.servers.append(server)
            logger.info(
                "Grew interception pool to %d server(s) multiplex=%d",
                len(self.servers),
                self.config.multiplex,
            )
        return server

    @asynccontextmanager
    async def acquire(self, session: RolloutSession) -> AsyncIterator[Slot]:
        if self._warm_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(self._warm_task)
            self._warm_task = None
        await self._free_retired()
        # Fast path: register synchronously on a healthy server with spare capacity,
        # without waiting behind another rollout bringing up a new tunnel.
        if (server := self._pick()) is not None:
            model_secret, state_secret = server.register(session)
        else:
            # Register under the lock so concurrent grows see each other's load.
            async with self._lock:
                server = await self._server()
                model_secret, state_secret = server.register(session)
        try:
            yield server.base_url, model_secret, state_secret
        finally:
            server.unregister(model_secret, state_secret)
