"""Prime task services and tool servers, reached over a rollout's private LAN.

A Prime VM's egress policy covers the whole VM, so a tool server whose egress or
isolation differs from the workspace's, such as one that calls public APIs beside a
workspace with none, or one that runs agent-submitted code with none, runs on a Prime
runtime of its own (`ToolsetConfig.runtime`). Independent tool VMs accept connections
only from the workspace; task-declared services can also call each other and the
workspace. The harness reaches a server at its VM's LAN name,
`<sandbox-id>.sandbox.internal`, which the LAN's DNS keeps current.
"""

import asyncio
import contextlib
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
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
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

WORKSPACE_TAG = "vf-workspace"


def tool_vms(toolsets, workspace, *, borrowed: bool) -> dict[str, PrimeConfig]:
    """The task's tool servers that join the workspace over the rollout's private
    network, by server name: those on Prime runtimes of their own beside an owned
    Prime workspace."""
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


async def _keepalive(runtime, every: float) -> None:
    while True:
        await asyncio.sleep(every)
        with contextlib.suppress(Exception):
            await runtime.run(["true"], {})


def _register_keepalive(stack: AsyncExitStack, backend: PrimeBackend) -> None:
    # LAN traffic is not activity to the platform, and a server's VM sees no
    # commands of its own: keep it inside its idle timeout until it is released.
    if backend.config.idle_timeout is None:
        return

    async def stop(task: asyncio.Task) -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    every = max(10.0, backend.config.idle_timeout / 3)
    stack.push_async_callback(
        stop, asyncio.create_task(_keepalive(backend.bind(), every))
    )


@asynccontextmanager
async def _lan_network(rules):
    """Own a LAN network until every member VM has been released."""
    async with leased_client() as client:
        network = await client.create_lan_network(
            f"vf-{uuid.uuid4().hex[:16]}", rules=rules
        )

        async def delete_network() -> None:
            try:
                await client.delete_lan_network(network.id)
            except Exception:
                logger.warning(
                    "LAN network %s deletion failed", network.id, exc_info=True
                )

        try:
            yield client, network.id
        finally:
            await run_shielded(delete_network())


@asynccontextmanager
async def shared_tool_network(
    config: PrimeConfig,
) -> AsyncIterator[tuple[RuntimeBackend, str]]:
    """Run one eval-wide tool VM on a private LAN that Prime workspaces join."""
    from prime_sandboxes import LanRule

    rules = [LanRule(from_="tag:consumer", to="tag:tool")]
    async with _lan_network(rules) as (_, network_id), AsyncExitStack() as stack:
        backend = make_backend(config)
        assert isinstance(backend, PrimeBackend)
        backend.lan = (network_id, ["tool"])
        stack.push_async_callback(backend.stop)
        await backend.start()
        _register_keepalive(stack, backend)
        yield backend, network_id


async def join_shared_tool_network(network_id: str, consumer: RuntimeBackend) -> None:
    """Give a Prime workspace private access to an eval-wide tool VM."""
    if not isinstance(consumer, PrimeBackend):
        raise TypeError("a shared Prime tool server requires a Prime consumer")
    async with leased_client() as client:
        await client._join_lan(network_id, consumer.info.id, ["consumer"])


@asynccontextmanager
async def private_network(
    workspace: RuntimeBackend,
    members: Mapping[str, PrimeConfig],
    start_workspace: Callable[[], Awaitable[object]],
    *,
    interconnect: bool = False,
    networks: Mapping[str, Sequence[str]] | None = None,
    workspace_only: Iterable[str] = (),
    boot_offline: Iterable[str] = (),
    own_workspace: Callable[[], Awaitable[object]] | None = None,
) -> AsyncIterator[dict[str, RuntimeBackend]]:
    """Boot the workspace's VM and one VM per member together, each joining a LAN
    network of the rollout's own as it boots."""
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
    if networks is not None:
        rules = []
        for index, names in enumerate(networks.values()):
            unique = list(dict.fromkeys(names))
            if not unique:
                continue
            tag = f"vf-network-{index}"
            rules.append(LanRule(from_=f"tag:{tag}", to=f"tag:{tag}"))
            for name in unique:
                memberships[name].append(tag)
        rules.extend(
            LanRule(from_=f"tag:{WORKSPACE_TAG}", to=f"tag:{tags[name]}")
            for name in members
            if name in restricted
        )
    elif interconnect and restricted:
        service_tag = "vf-services"
        memberships["main"].append(service_tag)
        for name in members:
            if name not in restricted:
                memberships[name].append(service_tag)
        rules = [
            LanRule(from_=f"tag:{service_tag}", to=f"tag:{service_tag}"),
            *(
                LanRule(from_=f"tag:{WORKSPACE_TAG}", to=f"tag:{tags[name]}")
                for name in members
                if name in restricted
            ),
        ]
    elif interconnect:
        rules = [LanRule(from_="*", to="*")]
    else:
        rules = [
            LanRule(from_=f"tag:{WORKSPACE_TAG}", to=f"tag:{tag}")
            for tag in tags.values()
        ]
    # Install connectivity before boot: Compose peers must share a network;
    # independent tool servers accept only workspace connections.
    async with _lan_network(rules) as (_, network_id), AsyncExitStack() as stack:
        # Failed startup unwinds this stack before the deployment's workspace owner.
        stack.push_async_callback(workspace.stop)

        backends: dict[str, RuntimeBackend] = {}
        offline = set(boot_offline)

        def make_member(name: str, config: PrimeConfig) -> PrimeBackend:
            backend = make_backend(config, f"{workspace.name}-{tags[name]}")
            assert isinstance(backend, PrimeBackend)
            backend.lan = (network_id, memberships[name])
            backend.boot_offline = backend.boot_offline or (name in offline)
            # Pushed before `start()`: a failed start may already hold a paid sandbox.
            stack.push_async_callback(backend.stop)
            return backend

        workspace.lan = (network_id, memberships["main"])
        member_backends = {
            name: make_member(name, config) for name, config in members.items()
        }
        all_backends = [workspace, *member_backends.values()]
        if _can_gang(all_backends):
            if own_workspace is not None:
                await own_workspace()
            member_names = {id(b): name for name, b in member_backends.items()}

            def on_ready(backend: PrimeBackend) -> None:
                name = member_names.get(id(backend))
                if name is not None:
                    backends[name] = backend
                    _register_keepalive(stack, backend)

            await PrimeBackend.start_gang(all_backends, on_ready=on_ready)
        else:
            if len(all_backends) > 1:
                logger.debug(
                    "Skipping Prime gang scheduling for %d VMs (outside gang limits)",
                    len(all_backends),
                )

            async def provision(name: str, backend: PrimeBackend) -> None:
                await backend.start()  # running, and joined to the network
                backends[name] = backend
                _register_keepalive(stack, backend)

            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(start_workspace())
                    for name, backend in member_backends.items():
                        group.create_task(provision(name, backend))
            except ExceptionGroup as failed:
                raise failed.exceptions[0]  # one VM's failure, typed for retries
        logger.debug(
            "Joined LAN network %s from %s to %s",
            network_id,
            workspace.info.id,
            {name: backend.info.id for name, backend in backends.items()},
        )
        yield backends
