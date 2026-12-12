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
from collections.abc import (
    AsyncIterator,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager

from verifiers.v1.runtimes import (
    PrimeBackend,
    PrimeConfig,
    RuntimeBackend,
    make_backend,
)
from verifiers.v1.runtimes.backends.prime import _can_gang, leased_client
from verifiers.v1.runtimes.base import register
from verifiers.v1.utils.aio import run_concurrently, run_shielded
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

WORKSPACE_TAG = "vf-workspace"
HARNESS_TAG = "vf-harness"
TASK_TAG = "vf-task"
SANDBOXD_LAN_PORT = 49983
"""Direct sandboxd LAN port used by `AsyncSandboxClient(direct_lan=True)`."""


def tool_vms(toolsets, workspace, *, borrowed: bool) -> dict[str, PrimeConfig]:
    """The task's tool servers that join the workspace over the rollout's private
    network, by server name: those on Prime runtimes of their own beside a Prime
    workspace of the rollout's own. Any other server keeps its runtime's published
    port, which takes no network policy."""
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


def _tag(index: int) -> str:
    # Server names need not be valid LAN tags; a member's position names it instead.
    return f"vf-tool-{index}"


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
    from prime_sandboxes import LanRule

    tags = {name: _tag(index) for index, name in enumerate(members)}
    memberships = {
        "main": [WORKSPACE_TAG],
        **{name: [tag] for name, tag in tags.items()},
    }
    restricted = set(workspace_only)
    rules: list[LanRule] = []
    if networks is not None:
        for index, names in enumerate(networks.values()):
            unique = list(dict.fromkeys(names))
            if not unique:
                continue
            tag = f"vf-network-{index}"
            rules.append(LanRule(from_=f"tag:{tag}", to=f"tag:{tag}"))
            for name in unique:
                memberships[name].append(tag)
    elif interconnect:
        # Only task services share a network with each other and the workspace.
        tag = "vf-services" if restricted else TASK_TAG
        rules.append(LanRule(from_=f"tag:{tag}", to=f"tag:{tag}"))
        for name, member_tags in memberships.items():
            if name not in restricted:
                member_tags.append(tag)
    else:
        restricted = set(tags)
    rules.extend(
        LanRule(from_=f"tag:{WORKSPACE_TAG}", to=f"tag:{tag}")
        for name, tag in tags.items()
        if name in restricted
    )
    if harness is not None:
        # MCP servers are the harness's direct service consumers; workspace tools
        # reach the workspace's sandboxd over the LAN on port 49983.
        destinations = (
            tags[name]
            for name in tags
            if not interconnect or name in restricted or name in harness_peers
        )
        rules.extend(
            LanRule(from_=f"tag:{HARNESS_TAG}", to=f"tag:{tag}") for tag in destinations
        )
        rules.append(
            LanRule(
                from_=f"tag:{HARNESS_TAG}",
                to=f"tag:{WORKSPACE_TAG}",
                ports=None if "main" in harness_peers else [SANDBOXD_LAN_PORT],
            )
        )
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(leased_client())
        name = f"vf-{uuid.uuid4().hex[:16]}"

        prime_vms: list[PrimeBackend] = []

        async def delete_network(network_id: str) -> None:
            try:
                await client.delete_lan_network(network_id)
            except Exception:
                logger.warning(
                    "Failed to delete private LAN %s", network_id, exc_info=True
                )

        async def teardown_network_and_vms(network_id: str) -> None:
            await asyncio.gather(
                *(vm.stop() for vm in prime_vms),
                delete_network(network_id),
                return_exceptions=True,
            )

        async def create_network() -> str:
            network = await client.create_lan_network(name, rules=rules)
            stack.push_async_callback(
                lambda nid=network.id: run_shielded(teardown_network_and_vms(nid))
            )
            return network.id

        network_id = await run_shielded(create_network())
        offline = set(boot_offline)
        backends: dict[str, PrimeBackend] = {}
        for member_name, cfg in members.items():
            member_backend = make_backend(cfg, f"{workspace.name}-{tags[member_name]}")
            assert isinstance(member_backend, PrimeBackend)
            member_backend.boot_offline = member_name in offline
            backends[member_name] = member_backend
        workspace._lan_has_peers = bool(backends)
        workspace.lan = network_id, memberships["main"]
        for name, backend in backends.items():
            backend.lan = network_id, memberships[name]
        prime_vms.extend([workspace, *backends.values()])
        if harness is not None:
            harness.lan = network_id, [HARNESS_TAG]
            prime_vms.append(harness)

        # This context owns all LAN members, including partial startups.
        for vm in prime_vms:
            register(vm)
        if _can_gang(prime_vms):
            await PrimeBackend.start_gang(prime_vms)
        else:
            if len(prime_vms) > 1:
                logger.debug(
                    "Skipping Prime gang scheduling for %d VMs (outside gang limits)",
                    len(prime_vms),
                )
            await run_concurrently(*(vm.start() for vm in prime_vms))
        for vm in prime_vms:
            if vm is not workspace or harness is not None:
                await stack.enter_async_context(keepalive(vm))
        logger.debug("Joined private LAN %s with %d VMs", network_id, len(prime_vms))
        yield backends
