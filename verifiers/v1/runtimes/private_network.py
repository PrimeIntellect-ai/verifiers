"""Prime task services and tool servers, reached over a rollout's private LAN.

A Prime VM's egress policy covers the whole VM, so a tool server whose egress or
isolation differs from the workspace's, such as one that calls public APIs beside a
workspace with none, or one that runs agent-submitted code with none, runs on a Prime
runtime of its own (`ToolsetConfig.runtime`). Independent tool VMs accept connections
from the workspace and harness. Task-declared services follow their network rules. The harness reaches a server at its VM's LAN name,
`<sandbox-id>.sandbox.internal`, which the LAN's DNS keeps current.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator, Collection, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager

from prime_sandboxes import LanRule

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeBackend, PrimeConfig, RuntimeBackend
from verifiers.v1.runtimes.backends.prime import _can_gang, leased_client
from verifiers.v1.runtimes.base import register
from verifiers.v1.runtimes.limiters import CreationLimiter
from verifiers.v1.utils.aio import run_concurrently, run_shielded
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.retries import retrying
from verifiers.v1.utils.scope import run_scope

logger = get_logger(__name__)

# Pace concurrent `POST /sandbox/networks` bursts across worker processes sharing a
# run scope (`VF_RUN_ID`) so multi-task rollouts do not trip edge burst blocks.
_LANS_PER_MIN = 240


class _PermanentLanError(Exception):
    pass


def _lan_limiter() -> CreationLimiter:
    return CreationLimiter("prime-lan", run_scope(), _LANS_PER_MIN / 60)


def _is_rate_or_edge_block(exc: BaseException) -> bool:
    msg = str(exc)
    return "Blocked at edge" in msg or "HTTP 429" in msg


def _is_server_5xx(exc: BaseException) -> bool:
    msg = str(exc)
    return any(f"HTTP {code}" in msg for code in (500, 502, 503, 504))


WORKSPACE_TAG = "vf-workspace"
HARNESS_TAG = "vf-harness"
TASK_TAG = "vf-task"
SANDBOXD_LAN_PORT = 49983
"""Direct sandboxd LAN port used by `AsyncSandboxClient(direct_lan=True)`."""


def tool_vms(toolsets, workspace, *, borrowed: bool) -> dict[str, PrimeConfig]:
    """The task's tool servers that join the workspace over the rollout's private
    network, by server name: those on Prime runtimes of their own beside a Prime
    workspace of the rollout's own."""
    from verifiers.v1.mcp.toolset import ToolsetConfig

    if borrowed or not isinstance(workspace, PrimeConfig):
        return {}
    vms = {
        toolset.server_name: toolset.config.runtime
        for toolset in toolsets
        if isinstance(toolset.config, ToolsetConfig)
        and isinstance(toolset.config.runtime, PrimeConfig)
        and not toolset.config.url
        and toolset.config.service is None
    }
    if "main" in vms:
        raise ValueError("a tool server on a VM of its own cannot be named 'main'")
    return vms


def lan_host(backend: RuntimeBackend) -> str:
    """The name a LAN member resolves a VM by."""
    return f"{backend.info.id}.sandbox.internal"


def _rule(source: str, target: str, ports: list[int] | None = None) -> LanRule:
    return LanRule(from_=f"tag:{source}", to=f"tag:{target}", ports=ports)


@asynccontextmanager
async def keepalive(backend: PrimeBackend):
    """Keep a VM active while its tools or servers see only relay traffic."""
    idle = backend.config.idle_timeout
    if idle is None:
        yield
        return

    async def pulse() -> None:
        while not backend.stopped:
            await asyncio.sleep(max(10.0, idle / 3))
            if not backend.stopped:
                with contextlib.suppress(Exception):
                    await backend.bind().run(["true"], {})

    task = asyncio.create_task(pulse())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@asynccontextmanager
async def private_network(
    workspace: RuntimeBackend,
    members: Mapping[str, PrimeConfig],
    *,
    interconnect: bool = False,
    networks: Mapping[str, Sequence[str]] | None = None,
    workspace_only: Iterable[str] = (),
    boot_offline: Iterable[str] = (),
    harness: PrimeBackend | None = None,
    harness_peers: Collection[str] = (),
) -> AsyncIterator[dict[str, PrimeBackend]]:
    """Own one rollout's workspace, services and optional harness on a private LAN."""
    if not isinstance(workspace, PrimeBackend):
        raise TypeError(
            "tool servers on Prime runtimes of their own join the workspace over a "
            f"private network, which needs the workspace on Prime, not "
            f"{workspace.config.type}"
        )

    # Server names need not be valid LAN tags; a member's position names it instead.
    tags = {name: f"vf-tool-{index}" for index, name in enumerate(members)}
    offline = set(boot_offline)
    backends = {}
    group = {workspace: [WORKSPACE_TAG]}
    for name, tag in tags.items():
        vm = backends[name] = PrimeBackend(members[name], f"{workspace.name}-{tag}")
        vm.boot_offline = name in offline
        group[vm] = [tag]
    workspace._lan_has_peers = bool(backends)

    restricted = set(workspace_only)
    if networks is not None:
        groups = {f"vf-network-{i}": names for i, names in enumerate(networks.values())}
    elif interconnect:
        # Only task services share a network with each other and the workspace.
        tag = "vf-services" if restricted else TASK_TAG
        groups = {tag: [name for name in ("main", *members) if name not in restricted]}
    else:
        groups = {}
        restricted = set(tags)
    rules = []
    for tag, names in groups.items():
        if names:
            rules.append(_rule(tag, tag))
            for name in dict.fromkeys(names):
                group[workspace if name == "main" else backends[name]].append(tag)
    for name, tag in tags.items():
        if name in restricted:
            rules.append(_rule(WORKSPACE_TAG, tag))
    if harness is not None:
        # MCP servers are the harness's direct service consumers; workspace tools
        # reach the workspace's sandboxd over the LAN on port 49983.
        group[harness] = [HARNESS_TAG]
        for name, tag in tags.items():
            if not interconnect or name in restricted or name in harness_peers:
                rules.append(_rule(HARNESS_TAG, tag))
        ports = None if "main" in harness_peers else [SANDBOXD_LAN_PORT]
        rules.append(_rule(HARNESS_TAG, WORKSPACE_TAG, ports))
    async with _lan_group(group, rules):
        yield backends


@asynccontextmanager
async def shared_tool_network(
    config: PrimeConfig,
) -> AsyncIterator[tuple[PrimeBackend, str]]:
    """An eval-wide server on a separate LAN. Only harnesses join as consumers."""
    backend = PrimeBackend(config)
    rules = [_rule("consumer", "tool")]
    async with _lan_group({backend: ["tool"]}, rules) as network_id:
        yield backend, network_id


async def join_shared_tool_network(network_id: str, consumer: RuntimeBackend) -> None:
    if not isinstance(consumer, PrimeBackend):
        raise TypeError("a shared Prime tool server requires a Prime consumer")
    async with leased_client() as client:
        await client._join_lan(network_id, consumer.info.id, ["consumer"])


@asynccontextmanager
async def _lan_group(
    members: dict[PrimeBackend, list[str]], rules: list[LanRule]
) -> AsyncIterator[str]:
    """Start and release the LAN and all its VMs together, including partial boots."""
    vms = list(members)
    limiter = _lan_limiter()
    async with leased_client() as client, AsyncExitStack() as stack:

        async def delete_network(network_id: str) -> None:
            try:
                async for attempt in retrying(
                    retries=2,
                    label=f"delete prime LAN {network_id}",
                ):
                    with attempt:
                        try:
                            await client.delete_lan_network(network_id)
                        except Exception as exc:
                            if "HTTP 404" in str(exc):
                                return
                            raise
            except Exception:
                logger.warning(
                    "Failed to delete private LAN %s", network_id, exc_info=True
                )

        async def teardown(network_id: str) -> None:
            await run_shielded(
                asyncio.gather(
                    *(vm.stop() for vm in vms),
                    delete_network(network_id),
                    return_exceptions=True,
                )
            )

        async def create() -> str:
            name = f"vf-{uuid.uuid4().hex[:16]}"
            # Back off through a full 60s edge rate-limit window, matching PrimeTunnel.
            try:
                async for attempt in retrying(
                    retries=7,
                    give_up=_PermanentLanError,
                    label="create prime LAN",
                ):
                    with attempt:
                        async with limiter:
                            try:
                                network = await client.create_lan_network(
                                    name, rules=rules
                                )
                            except Exception as exc:
                                if _is_server_5xx(exc):
                                    # Clean up any half-created LAN with this name before
                                    # retrying so ambiguous 5xx responses never leak.
                                    with contextlib.suppress(Exception):
                                        for item in await client.list_lan_networks():
                                            if item.name == name:
                                                await delete_network(item.id)
                                elif not _is_rate_or_edge_block(exc):
                                    raise _PermanentLanError(str(exc)) from exc
                                raise
                        stack.push_async_callback(teardown, network.id)
                        return network.id
            except _PermanentLanError as exc:
                cause = exc.__cause__ or exc
                raise SandboxError(f"prime LAN provisioning failed: {cause}") from cause
            except Exception as exc:
                raise SandboxError(f"prime LAN provisioning failed: {exc}") from exc
            raise AssertionError("unreachable")

        network_id = await run_shielded(create())
        for vm, tags in members.items():
            register(vm)
            vm.lan = network_id, tags
        stack_lock = asyncio.Lock()
        registered: set[PrimeBackend] = set()

        async def enter_keepalive(vm: PrimeBackend) -> None:
            async with stack_lock:
                if vm in registered:
                    return
                registered.add(vm)
                await stack.enter_async_context(keepalive(vm))

        if _can_gang(vms):
            for vm in vms:
                vm._on_booted = lambda v=vm: run_shielded(enter_keepalive(v))
            try:
                await PrimeBackend.start_gang(vms)
            finally:
                for vm in vms:
                    vm._on_booted = None
            for vm in vms:
                await enter_keepalive(vm)
        else:

            async def start_and_keepalive(vm: PrimeBackend) -> None:
                await vm.start()
                await run_shielded(enter_keepalive(vm))

            await run_concurrently(*(start_and_keepalive(vm) for vm in vms))
        logger.debug("Joined private LAN %s with %d VMs", network_id, len(vms))
        yield network_id
