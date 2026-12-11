"""Attempt-scoped target ownership, independent of placement."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, cast

from verifiers.v1.configs.deployment import DeploymentConfig
from verifiers.v1.runtimes import (
    DockerBackend,
    PrimeBackend,
    PrimeConfig,
    Runtime,
    RuntimeBackend,
    RuntimeConfig,
    provision_backend,
)
from verifiers.v1.runtimes.base import Snapshot, register
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.trace import HARNESS, WORKSPACE, tool_snapshot_key
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

__all__ = [
    "Deployment",
    "ExecutionConnection",
    "HarnessSpec",
    "ServicesSpec",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class HarnessSpec:
    """Split-execution harness specification passed to `Deployment`."""

    image: Callable[[str], str] | None = None
    restore: Any = None
    network: RuntimeConfig | None = None
    needs_workspace_fs: bool = False


@dataclass(frozen=True)
class ServicesSpec:
    """Named Prime VMs beside the task's `main` workspace, on one private LAN.

    Each config selects a service's image and resources. Task setup starts its
    processes through `deployment.target(name)` and waits for them to be ready.
    `deployment.hosts` maps every target, including `main`, to its LAN hostname.

    By default every target in `{"main", *services}` can reach every other. Set
    `networks` to partition the LAN into named peer groups (mapping network name
    to member target names, each in `{"main", *services}`): members of a network
    can reach each other, and targets that share no network cannot reach each
    other. Set `internal` to service names that should have no internet egress
    from startup onward (no setup internet and no framework egress routes during
    execution).
    """

    services: dict[str, PrimeConfig]
    networks: Mapping[str, Sequence[str]] | None = None
    internal: Collection[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if "main" in self.services:
            raise ValueError(
                "'main' is the task workspace; name its services separately"
            )
        if any(
            not isinstance(runtime, PrimeConfig) for runtime in self.services.values()
        ):
            raise ValueError("Native services require PrimeConfig runtimes")
        targets = {"main", *self.services}
        if self.networks is not None:
            if not isinstance(self.networks, Mapping):
                raise TypeError(
                    "networks must be a mapping of network names to members"
                )
            normalized: dict[str, list[str]] = {}
            for network, members in self.networks.items():
                if not isinstance(network, str) or not network:
                    raise ValueError(
                        f"network name must be a non-empty string, got {network!r}"
                    )
                if isinstance(members, (str, bytes)) or not isinstance(
                    members, Sequence
                ):
                    raise TypeError(
                        f"network {network!r} members must be a sequence of target names"
                    )
                unknown = [name for name in members if name not in targets]
                if unknown:
                    names = ", ".join(repr(name) for name in dict.fromkeys(unknown))
                    raise ValueError(
                        f"network {network!r} references unknown target(s): {names}"
                    )
                normalized[network] = list(dict.fromkeys(members))
            object.__setattr__(self, "networks", normalized)
        if isinstance(self.internal, (str, bytes)) or not isinstance(
            self.internal, Collection
        ):
            raise TypeError("internal must be a collection of service names")
        if internal := frozenset(self.internal):
            if unknown_internal := internal - set(self.services):
                names = ", ".join(repr(name) for name in sorted(unknown_internal))
                raise ValueError(
                    f"internal services must name declared services, got unknown: {names}"
                )
            # Internal services have no internet egress (including during setup),
            # matching native Compose `internal: true` services.
            services = dict(self.services)
            for name in internal:
                services[name] = services[name].model_copy(
                    update={"allow": [], "block": ["*"]}
                )
            object.__setattr__(self, "services", services)
        object.__setattr__(self, "internal", internal)


class _DeploymentStrategy:
    """Placement, connectivity and lifecycle hooks for one deployment attempt."""

    async def start(self, deployment: Deployment) -> None:
        raise NotImplementedError

    async def prepare_execution(
        self,
        deployment: Deployment,
        routes: list[str],
        state_route: str | None = None,
        control_routes: list[str] | None = None,
    ) -> None:
        raise NotImplementedError

    async def stop_execution(self, deployment: Deployment) -> None:
        return

    async def close(self, deployment: Deployment) -> None:
        return

    async def prepare_verifier(self, deployment: Deployment) -> None:
        return

    @asynccontextmanager
    async def verifier(
        self, deployment: Deployment, config: RuntimeConfig, env: dict[str, str]
    ) -> AsyncIterator[RuntimeBackend]:
        async with provision_backend(config, env=env, workspace=True) as backend:
            yield backend


class Deployment:
    """Coordinate the execution resources for one rollout attempt.

    Provisions and connects the harness, task workspace, and supporting services,
    and cleans up resources it acquires, including fresh verification environments.
    Runtimes implement resource operations; the rollout controls agent execution.
    """

    def __init__(
        self,
        backend: RuntimeBackend,
        *,
        spec: ComposeSpec | ServicesSpec | None = None,
        tool_vms: Mapping[str, PrimeConfig] | None = None,
        tool_services: Collection[str] = (),
        env: dict[str, str] | None = None,
        config: DeploymentConfig | None = None,
        borrowed_runtime: Runtime | None = None,
        harness: HarnessSpec | None = None,
    ):
        self.backend = backend
        self.spec = spec
        self.tool_vms = dict(tool_vms or {})
        """Tool servers on Prime runtimes of their own, by server name, which join the
        workspace over the rollout's private network."""
        self.tool_services = frozenset(tool_services)
        """Task services that host tool servers, which the harness connects to."""
        self.env = dict(env or {})
        self.config = config or DeploymentConfig()
        self.borrowed_runtime = borrowed_runtime
        self.harness = harness
        self.execution_network = (
            harness.network
            if harness is not None and harness.network is not None
            else backend.config
        )
        from verifiers.v1.runtimes.strategies import _deployment_strategy

        self._strategy = _deployment_strategy(
            backend,
            spec,
            self.tool_vms,
            has_harness=self.has_harness,
            borrowed=self.borrowed_runtime is not None,
        )
        self.target_backends: dict[str, RuntimeBackend] = {}
        self.hosts: dict[str, str] = {}
        """LAN hostnames of native services or tool servers on their own VMs."""
        self.harness_backend: RuntimeBackend | None = None
        self.execution_backend: RuntimeBackend | None = None
        self._stack = AsyncExitStack()
        self._owned: set[int] = set()
        self._owned_backends: list[RuntimeBackend] = []
        self._close_task: asyncio.Task[None] | None = None

    @property
    def has_harness(self) -> bool:
        """Whether this deployment provisions a dedicated harness runtime for an agent."""
        return self.harness is not None

    @property
    def destroys_workspace_on_close(self) -> bool:
        """Whether closing this deployment deletes the workspace VM outright (so
        host-side worker cleanup can be skipped on shutdown)."""
        return (
            self.borrowed_runtime is None
            and self.execution_backend is not None
            and self.execution_backend.type == "prime"
        )

    async def own(
        self, backend: RuntimeBackend, *, start: bool = True
    ) -> RuntimeBackend:
        """Acquire a target; register cleanup before startup can partially fail."""
        if id(backend) in self._owned:
            raise ValueError("runtime already owned by this deployment")
        self._owned.add(id(backend))
        self._owned_backends.append(backend)
        register(backend)
        if start:
            await backend.start()
        return backend

    async def enter(self, resource):
        """Own a provider resource such as a network or composed service group."""
        return await self._stack.enter_async_context(resource)

    async def start(self) -> None:
        try:
            # Only an owned Docker workspace needs filtering support at creation.
            # Prime applies policies dynamically; local Compose owns its networks.
            if (
                self.has_harness
                and self.borrowed_runtime is None
                and self.spec is None
                and isinstance(self.backend, DockerBackend)
            ):
                self.backend.filter_workspace = True
            await self._strategy.start(self)
            if self.execution_backend is None or (
                self.has_harness and self.harness_backend is None
            ):
                raise ValueError(
                    "deployment strategy must bind execution and harness roles"
                )
        except BaseException:
            try:
                await self.close()
            except Exception:
                logger.warning(
                    "Failed to tear down the deployment after a startup error",
                    exc_info=True,
                )
            raise

    def connection(self, workspace: Runtime) -> ExecutionConnection:
        """Bind workspace execution to one connection, independent of the runtime backend."""
        if self.harness_backend is None:
            raise ValueError(
                "harness execution requires a dedicated harness runtime apart from the workspace"
            )
        return ExecutionConnection(workspace)

    @property
    def workspace(self) -> Runtime:
        """Runtime view where task commands execute and task files live."""
        assert self.execution_backend is not None
        if self.borrowed_runtime is not None:
            return self.borrowed_runtime.with_env(self.env)
        return self.execution_backend.bind(env=self.env)

    @property
    def _harness_runtime(self) -> Runtime:
        """The trusted harness view, separate from the task workspace."""
        assert self.harness_backend is not None
        return self.harness_backend.bind(env={})

    def target(self, name: str) -> Runtime:
        """Access a named service or workspace through an execution view."""
        return (
            self.workspace
            if self.target_backends[name] is self.execution_backend
            else self.target_backends[name].bind()
        )

    @asynccontextmanager
    async def verifier(
        self, config: RuntimeConfig, env: dict[str, str]
    ) -> AsyncIterator[Runtime]:
        # Parent ownership is registered before acquisition, including cancellation.
        stack = AsyncExitStack()
        self._stack.push_async_callback(stack.aclose)
        async with stack:
            backend = await stack.enter_async_context(
                self._strategy.verifier(self, config, env)
            )
            yield backend.bind()

    async def prepare_verifier(self) -> None:
        """Release solver resources after collection, outside verifier budgets.

        Finish cleanup even if the caller is cancelled, then propagate cancellation.
        """

        async def _release() -> None:
            tasks = [self._strategy.prepare_verifier(self)]
            if self.harness_backend is not None and not self.harness_backend.stopped:
                tasks.append(self.harness_backend.stop())
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    logger.warning(
                        "Failed to tear down solver runtimes before grading",
                        exc_info=res,
                    )

        await run_shielded(_release())

    async def stop_execution(self) -> None:
        """Stop the harness and solver workspace while keeping service targets alive."""
        tasks = [self._strategy.stop_execution(self)]
        if self.harness_backend is not None and not self.harness_backend.stopped:
            tasks.append(self.harness_backend.stop())
        await asyncio.gather(*tasks)

    async def prepare_execution(
        self,
        routes: list[str],
        *,
        state_route: str | None = None,
        control_routes: list[str] | None = None,
    ) -> None:
        """Apply each target's execution policy: the harness's keeps `routes`, the
        workspace keeps `control_routes`, and a tool server's own VM keeps only
        `state_route`, its state channel."""
        await self._strategy.prepare_execution(
            self,
            routes,
            state_route=state_route,
            control_routes=control_routes,
        )

    async def update_harness_routes(self, routes: list[str]) -> None:
        """Update only the harness runtime's egress routes (e.g. after tunnel reroute)."""
        assert self.harness_backend is not None
        await self.harness_backend.prepare_execution(routes)

    async def snapshot(
        self, on_taken: Callable[[dict[str, Snapshot]], None] | None = None
    ) -> dict[str, Snapshot]:
        """Snapshot the workspace, harness, and any tool server VMs by role
        (`Checkpoint.snapshots`).

        `on_taken` receives the complete role->Snapshot map once the provider has
        named every VM's snapshot, before the stop ends. Every part stays with the
        workspace's strays until it becomes durable.
        """
        assert self.execution_backend is not None
        backend = self.execution_backend
        harness_backend = self.harness_backend

        use_network = (
            getattr(self, "borrowed_runtime", None) is None
            and isinstance(backend, PrimeBackend)
            and getattr(backend, "lan", None) is not None
        ) or bool(self.tool_vms)

        if not use_network:
            if harness_backend is None:
                snap = await backend.snapshot(
                    (lambda s: on_taken({WORKSPACE: s}))
                    if on_taken is not None
                    else None
                )
                return {WORKSPACE: snap}

            taken_parts: dict[str, Snapshot] = {}
            notified = False

            def sync_strays(ws: Snapshot, harness: Snapshot) -> dict[str, Snapshot]:
                harness_backend.stray_snapshots[:] = [
                    s for s in harness_backend.stray_snapshots if s.id != harness.id
                ]
                if all(s.id != harness.id for s in backend.stray_snapshots):
                    backend.stray_snapshots.append(harness)
                return {WORKSPACE: ws, HARNESS: harness}

            def record(role: str, snap: Snapshot) -> None:
                nonlocal notified
                taken_parts[role] = snap
                if not notified and on_taken is not None and len(taken_parts) == 2:
                    notified = True
                    on_taken(sync_strays(taken_parts[WORKSPACE], taken_parts[HARNESS]))

            ws_done, harness_done = await asyncio.gather(
                backend.snapshot(lambda s: record(WORKSPACE, s)),
                harness_backend.snapshot(lambda s: record(HARNESS, s)),
            )
            result = sync_strays(ws_done, harness_done)
            if not notified and on_taken is not None:
                on_taken(result)
            return result

        peers: dict[str, RuntimeBackend] = {}
        if harness_backend is not None:
            peers[HARNESS] = harness_backend
        for name in self.tool_vms:
            peers[tool_snapshot_key(name)] = self.target_backends[name]
        roles = [WORKSPACE, *peers]
        snapshots = await cast(PrimeBackend, backend).snapshot_network(
            cast(list[PrimeBackend], list(peers.values())),
            (lambda named: on_taken(dict(zip(roles, named))))
            if on_taken is not None
            else None,
        )
        return dict(zip(roles, snapshots))

    def stray_snapshots(self) -> list[Snapshot]:
        """Collect all stray snapshots across workspace, harness, and tool VMs."""
        strays: list[Snapshot] = []
        seen: set[str] = set()
        candidates = (
            self.execution_backend,
            self.harness_backend,
            *(self.target_backends.get(name) for name in self.tool_vms),
        )
        for backend in candidates:
            if backend is None:
                continue
            for snap in backend.stray_snapshots:
                if snap.id not in seen:
                    seen.add(snap.id)
                    strays.append(snap)
        return strays

    async def close(self) -> None:
        async def release():
            try:
                await self._strategy.close(self)
            finally:
                await asyncio.gather(
                    self._stack.aclose(),
                    *(b.stop() for b in self._owned_backends),
                    return_exceptions=True,
                )
                for b in self._owned_backends:
                    if getattr(b, "_owns_workspace_volume", False):
                        await asyncio.to_thread(b.cleanup)

        if self._close_task is None:
            self._close_task = asyncio.create_task(release())
        await run_shielded(self._close_task)
