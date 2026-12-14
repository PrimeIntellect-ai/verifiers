"""Attempt-scoped target ownership, independent of placement."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import cast

from verifiers.v1.configs.deployment import DeploymentConfig, harness_image
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerBackend,
    PrimeBackend,
    PrimeConfig,
    Runtime,
    RuntimeBackend,
    RuntimeConfig,
    provision_backend,
)
from verifiers.v1.runtimes.base import Snapshot, register, require_separate_harness
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.trace import HARNESS, WORKSPACE, tool_snapshot_key
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

__all__ = [
    "Deployment",
    "HarnessSpec",
    "ServicesSpec",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class HarnessSpec:
    """Image, file access and restore settings for the dedicated harness."""

    image: Callable[[str], str] = harness_image
    restore: Snapshot | None = None
    needs_workspace_fs: bool = False


_DEFAULT_HARNESS = HarnessSpec()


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

    async def start(
        self, deployment: Deployment, harness: HarnessSpec | None, /
    ) -> None:
        raise NotImplementedError

    async def prepare_execution(
        self,
        deployment: Deployment,
        /,
        routes: list[str],
        state_route: str | None = None,
        control_routes: list[str] | None = None,
    ) -> None:
        assert deployment.harness_backend is not None
        await deployment.harness_backend.prepare_execution(routes)

    async def stop_execution(self, deployment: Deployment, /) -> None:
        if deployment.borrowed_runtime is None:
            await deployment.execution_backend.stop()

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
    Every agent deployment starts a dedicated harness.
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
    ):
        self.execution_backend = (
            backend if borrowed_runtime is None else borrowed_runtime.backend
        )
        self.spec = spec
        self.tool_vms = dict(tool_vms or {})
        """Tool servers on Prime runtimes of their own, by server name, which join the
        workspace over the rollout's private network."""
        self.tool_services = frozenset(tool_services)
        """Task services that host tool servers, which the harness connects to."""
        self.env = dict(env or {})
        self.config = config or DeploymentConfig()
        self.borrowed_runtime = borrowed_runtime
        self.workspace_root: str | None = None
        from verifiers.v1.runtimes.strategies import _deployment_strategy

        self._strategy = _deployment_strategy(self)
        self.target_backends: dict[str, RuntimeBackend] = {
            "main": self.execution_backend
        }
        self.hosts: dict[str, str] = {}
        """LAN hostnames of native services or tool servers on their own VMs."""
        self.harness_backend: RuntimeBackend | None = None
        self.resources = AsyncExitStack()
        self._close_task: asyncio.Task[None] | None = None

    @property
    def destroys_workspace_on_close(self) -> bool:
        """Whether closing this deployment deletes the workspace VM outright (so
        host-side worker cleanup can be skipped on shutdown)."""
        return self.borrowed_runtime is None and self.execution_backend.type == "prime"

    async def own(self, backend: RuntimeBackend) -> None:
        """Register cleanup before startup can partially fail."""
        register(backend)
        self.resources.push_async_callback(backend.stop)
        await backend.start()

    async def start(self, harness: HarnessSpec = _DEFAULT_HARNESS) -> None:
        """Start the task and its dedicated harness."""
        if not isinstance(harness, HarnessSpec):
            raise TypeError("agent deployment requires a dedicated harness")
        await self._start_task(harness)

    async def _start_task(self, harness: HarnessSpec | None = None) -> None:
        """Validation and grading only need task resources."""
        try:
            await self._strategy.start(self, harness)
            if harness is not None:
                require_separate_harness(self.harness_backend, self.execution_backend)
        except BaseException:
            await self.close()
            raise

    @property
    def workspace(self) -> Runtime:
        """Runtime view where task commands execute and task files live."""
        if self.borrowed_runtime is not None:
            return self.borrowed_runtime.with_env(self.env)
        return self.execution_backend.bind(env=self.env)

    async def bind_harness(self, workspace: Runtime) -> Runtime:
        """Run native file tools with the same access as workspace commands."""
        assert self.harness_backend is not None
        runtime = self.harness_backend.bind(env={})
        # FUSE uses the workspace view for each request. A Docker volume
        # checks the harness process's numeric identity instead.
        if (
            isinstance(self.harness_backend, DockerBackend)
            and self.harness_backend._workspace_volume
        ):
            uid, gid = await workspace.user_ids()
            if uid or gid:
                user = runtime.with_user(f"{uid}:{gid}")
                home = await user.run(["mktemp", "-d", "/tmp/vf-home-XXXXXXXX"], {})
                if home.exit_code:
                    raise SandboxError(f"creating harness home: {home.stderr.strip()}")
                return user.with_user(user.user, home=home.stdout.strip())
        return runtime

    @property
    def service_names(self) -> set[str]:
        """Task services exclude independent tools and standalone workspaces."""
        return (
            self.target_backends.keys() - self.tool_vms.keys()
            if self.spec is not None
            else set()
        )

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
        async with AsyncExitStack() as stack:
            self.resources.push_async_callback(stack.aclose)
            backend = await stack.enter_async_context(
                self._strategy.verifier(self, config, env)
            )
            yield backend.bind()

    async def prepare_verifier(self) -> None:
        """Release solver resources in reverse acquisition order, before grading."""
        await run_shielded(self._release_resources())

    async def _release_resources(self) -> None:
        try:
            await self.resources.aclose()
        except Exception:
            logger.warning("Failed to tear down deployment resources", exc_info=True)

    async def stop_execution(self) -> None:
        """Stop the harness and solver workspace while keeping service targets alive."""
        harness = self.harness_backend
        if harness is None or harness.stopped:
            await self._strategy.stop_execution(self)
        elif isinstance(harness, DockerBackend):
            # Release the shared volume before the workspace owner removes it.
            try:
                await harness.stop()
            finally:
                await self._strategy.stop_execution(self)
        else:
            await asyncio.gather(harness.stop(), self._strategy.stop_execution(self))

    async def prepare_execution(
        self,
        routes: list[str],
        *,
        state_route: str | None = None,
        control_routes: list[str] | None = None,
    ) -> None:
        """Allow the harness to reach `routes`, block `control_routes` in the
        workspace and give tool VMs only their state channel."""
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

    @property
    def snapshot_backends(self) -> dict[str, RuntimeBackend]:
        """Live rollout roles, also available during cleanup after partial startup."""
        roles = {WORKSPACE: self.execution_backend}
        if self.harness_backend is not None:
            roles[HARNESS] = self.harness_backend
        for name in self.tool_vms:
            if name in self.target_backends:
                roles[tool_snapshot_key(name)] = self.target_backends[name]
        return roles

    async def snapshot(
        self, on_taken: Callable[[dict[str, Snapshot]], None] | None = None
    ) -> dict[str, Snapshot]:
        """Name the complete live rollout checkpoint before its VMs finish pausing."""
        roles = self.snapshot_backends
        if HARNESS not in roles:
            raise ValueError("a live checkpoint requires both workspace and harness")
        workspace = roles[WORKSPACE]
        if self.borrowed_runtime is None:
            # The workspace leads one atomic network pause of all the owned VMs.
            def named(parts: list[Snapshot]) -> dict[str, Snapshot]:
                return dict(zip(roles, parts, strict=True))

            members = cast(list[PrimeBackend], list(roles.values()))
            parts = await members[0].snapshot_network(
                members[1:],
                (lambda parts: on_taken(named(parts))) if on_taken else None,
            )
            return named(parts)

        # A borrowed workspace cannot join a new LAN. Let each VM finish its pause
        # and resume even if the other fails. The workspace tracks both uploads.
        snapshots: dict[str, Snapshot] = {}

        async def capture(role: str, backend: RuntimeBackend) -> None:
            def record(part: Snapshot) -> None:
                if role in snapshots:
                    return
                snapshots[role] = part
                if backend is not workspace:
                    if part in backend.stray_snapshots:
                        backend.stray_snapshots.remove(part)
                    workspace.stray_snapshots.append(part)
                if len(snapshots) == len(roles) and on_taken is not None:
                    on_taken(snapshots)

            record(await backend.snapshot(record))

        results = await asyncio.gather(
            *(capture(key, vm) for key, vm in roles.items()), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return snapshots

    def stray_snapshots(self) -> list[Snapshot]:
        return list(
            {
                snap.id: snap
                for vm in self.snapshot_backends.values()
                for snap in vm.stray_snapshots
            }.values()
        )

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._release_resources())
        await run_shielded(self._close_task)
