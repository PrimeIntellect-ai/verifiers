from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

from verifiers.v1.configs.interception import (
    BaseInterceptionConfig,
    ElasticInterceptionPoolConfig,
    InterceptionConfig,
    InterceptionServerConfig,
    StaticInterceptionPoolConfig,
)
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.launcher import HarnessSessionHandle
from verifiers.v1.interception.pool import (
    ElasticInterceptionPool,
    StaticInterceptionPool,
)
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.mcp import SharedToolServer, Toolset
from verifiers.v1.mcp.toolset import BaseToolsetConfig
from verifiers.v1.runtimes import Runtime, runtime_is_local
from verifiers.v1.session import RolloutSession


def tools_need_tunnel(
    toolsets: Iterable[Toolset], shared: Iterable[SharedToolServer]
) -> bool:
    """Remote tool runtimes reach the evaluator's state endpoint independently."""
    return any(s.runtime and not s.runtime.is_local for s in shared) or any(
        isinstance(cfg := tool.config, BaseToolsetConfig)
        and not cfg.url
        and (getattr(cfg, "service", None) or not runtime_is_local(cfg.runtime))
        for tool in toolsets
    )


def make_interception(
    config: InterceptionConfig,
    *,
    requires_tunnel: bool,
    state_service_secrets: tuple[str, ...] = (),
) -> Interception:
    """The interception for a config, picked by type (the host-side counterpart to
    `make_backend`). With `requires_tunnel`, each server is exposed through its configured
    tunnel; otherwise it remains on host loopback. The caller computes this requirement."""
    if isinstance(config, InterceptionServerConfig):
        return InterceptionServer(config, requires_tunnel, state_service_secrets)
    if isinstance(config, StaticInterceptionPoolConfig):
        return StaticInterceptionPool(config, requires_tunnel, state_service_secrets)
    return ElasticInterceptionPool(config, requires_tunnel, state_service_secrets)


@asynccontextmanager
async def serve_interception(
    interception: Interception | None,
    runtime: Runtime,
    session: RolloutSession,
    shared_tools: dict[str, SharedToolServer],
    toolsets: Iterable[Toolset] = (),
) -> AsyncIterator[Slot]:
    """Borrow the shared server only if every consumer can reach it."""
    tunnel = not runtime.is_local or tools_need_tunnel(toolsets, shared_tools.values())
    if interception is not None and (not tunnel or interception.requires_tunnel):
        async with interception.acquire(session) as slot:
            yield slot
        return
    server = InterceptionServer(
        requires_tunnel=tunnel,
        state_service_secrets=tuple(
            tool.state_secret for tool in shared_tools.values() if tool.state_secret
        ),
    )
    async with server, server.acquire(session) as slot:
        yield slot


__all__ = [
    "BaseInterceptionConfig",
    "ElasticInterceptionPool",
    "ElasticInterceptionPoolConfig",
    "HarnessSessionHandle",
    "Interception",
    "InterceptionConfig",
    "InterceptionServer",
    "InterceptionServerConfig",
    "Slot",
    "StaticInterceptionPool",
    "StaticInterceptionPoolConfig",
    "make_interception",
    "serve_interception",
    "tools_need_tunnel",
]
