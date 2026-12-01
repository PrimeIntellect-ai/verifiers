from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from pydantic_config import BaseConfig

from verifiers.v1.configs.interception import (
    BaseInterceptionConfig,
    CustomTunnelConfig,
    ElasticInterceptionPoolConfig,
    InterceptionConfig,
    InterceptionServerConfig,
    StaticInterceptionPoolConfig,
)
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.pool import (
    ElasticInterceptionPool,
    StaticInterceptionPool,
)
from verifiers.v1.interception.prime_lan import PrimeLanInterceptionServer
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.runtimes import PrimeConfig, Runtime, runtime_is_local
from verifiers.v1.session import RolloutSession

if TYPE_CHECKING:
    from verifiers.v1.mcp import SharedToolServer


def _uses_custom_tunnel(config: InterceptionConfig) -> bool:
    if isinstance(config, InterceptionServerConfig):
        return isinstance(config.tunnel, CustomTunnelConfig)
    if isinstance(config, StaticInterceptionPoolConfig):
        return any(isinstance(s.tunnel, CustomTunnelConfig) for s in config.servers)
    return False


def requires_tunnel(
    harness_is_local: bool,
    server_configs: Iterable[BaseConfig] = (),
    shared: "Iterable[SharedToolServer]" = (),
    *,
    uses_prime_lan: bool = False,
) -> bool:
    """Whether the interception must be exposed via a tunnel — some consumer is off the
    host network: the harness itself, a live `shared` server in a remote runtime, or a
    tool server config placing one there (each reaches the `/state` channel from
    its own runtime). Task-format adapters share the harness's locality. Skipped as
    non-consumers: a config-`url` server (external —
    it connects out), and an `external` shared server (outside the state machinery
    entirely). With `uses_prime_lan=True`, Prime harnesses and their private-LAN tool
    VMs reach a Prime-VM interception server over the rollout LAN without a tunnel;
    a tunnel is still required if a non-LAN remote consumer (such as a remote shared
    server or non-Prime remote tool server) needs `/state`."""
    from verifiers.v1.mcp.toolset import BaseToolsetConfig, ToolsetConfig

    if not harness_is_local and not uses_prime_lan:
        return True
    if any(not s.external and not s.local for s in shared):
        return True
    for config in server_configs:
        if not isinstance(config, BaseToolsetConfig) or config.url:
            continue
        if runtime_is_local(config.runtime):
            continue
        # On a Prime LAN rollout, per-task Prime tool VMs join the same rollout LAN
        # and reach the Prime interception VM directly without a tunnel.
        if (
            uses_prime_lan
            and isinstance(config, ToolsetConfig)
            and isinstance(config.runtime, PrimeConfig)
            and config.service is None
        ):
            continue
        return True
    return False


def make_interception(
    config: InterceptionConfig,
    *,
    requires_tunnel: bool,
    state_service_secrets: tuple[str, ...] = (),
    use_prime_lan: bool = False,
) -> Interception:
    """The interception for a config, picked by type (the host-side counterpart to
    `make_backend`). With `use_prime_lan` (and no explicit custom tunnel or external
    tunnel requirement), interception runs inside a Prime VM joined to each rollout's
    private LAN — no `PrimeTunnel` is opened. Otherwise, with `requires_tunnel`, each
    host server is exposed through its configured tunnel; else it stays on host loopback."""
    if use_prime_lan and not requires_tunnel and not _uses_custom_tunnel(config):
        if isinstance(config, InterceptionServerConfig):
            return PrimeLanInterceptionServer(
                state_service_secrets=state_service_secrets
            )
        pool_cfg = (
            config
            if isinstance(config, ElasticInterceptionPoolConfig)
            else ElasticInterceptionPoolConfig()
        )
        return ElasticInterceptionPool(
            pool_cfg,
            requires_tunnel=False,
            state_service_secrets=state_service_secrets,
            use_prime_lan=True,
        )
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
    servers: list,
    shared_tools: "dict[str, SharedToolServer]",
    *,
    lan_network_id: str | None = None,
) -> AsyncIterator[Slot]:
    """A slot on the shared interception when one was injected (its owner keeps the
    lifecycle), else on a per-rollout interception server owned — brought up and torn
    down — by the caller's context. When `lan_network_id` is set and all remote
    consumers are on the Prime LAN, a per-rollout `PrimeLanInterceptionServer` joins
    the LAN with no tunnel."""
    session.state_service_secrets = frozenset(
        tool.state_secret for tool in shared_tools.values() if tool.state_secret
    )
    # A remote runtime cannot reach a loopback-only shared interception, and a
    # Prime LAN interception VM can only serve rollouts that pass a `lan_network_id`.
    is_prime_lan = isinstance(interception, PrimeLanInterceptionServer) or (
        isinstance(interception, ElasticInterceptionPool) and interception.use_prime_lan
    )
    if interception is not None and (
        (is_prime_lan and lan_network_id is not None and runtime.type == "prime")
        or (not is_prime_lan and (runtime.is_local or interception.requires_tunnel))
    ):
        async with interception.acquire(session, lan_network_id=lan_network_id) as slot:
            yield slot
        return
    use_prime_lan = lan_network_id is not None and runtime.type == "prime"
    needs_tunnel = requires_tunnel(
        runtime.is_local,
        [server.config for server in servers],
        shared_tools.values(),
        uses_prime_lan=use_prime_lan,
    )
    if use_prime_lan and not needs_tunnel:
        server: Interception = PrimeLanInterceptionServer(
            state_service_secrets=tuple(session.state_service_secrets),
        )
    else:
        server = InterceptionServer(
            requires_tunnel=needs_tunnel,
            state_service_secrets=tuple(session.state_service_secrets),
        )
    async with server, server.acquire(session, lan_network_id=lan_network_id) as slot:
        yield slot


__all__ = [
    "BaseInterceptionConfig",
    "ElasticInterceptionPool",
    "ElasticInterceptionPoolConfig",
    "Interception",
    "InterceptionConfig",
    "InterceptionServer",
    "InterceptionServerConfig",
    "PrimeLanInterceptionServer",
    "Slot",
    "StaticInterceptionPool",
    "StaticInterceptionPoolConfig",
    "make_interception",
    "requires_tunnel",
    "serve_interception",
]
