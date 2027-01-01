"""Attempt-scoped target ownership, independent of placement."""

from __future__ import annotations

import asyncio
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import cast

from verifiers.v1.configs.deployment import DeploymentConfig, harness_image
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerBackend,
    DockerConfig,
    PrimeBackend,
    PrimeConfig,
    Runtime,
    RuntimeBackend,
    RuntimeConfig,
    provision_runtime,
)
from verifiers.v1.runtimes.base import (
    Snapshot,
    WorkspaceNetworkRestoreError,
    register,
    require_separate_harness,
)
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.trace import HARNESS, WORKSPACE, tool_snapshot_key
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

__all__ = ["Deployment", "HarnessSpec", "ServicesSpec"]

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
        if not all(isinstance(vm, PrimeConfig) for vm in self.services.values()):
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
                if not isinstance(members, Sequence) or isinstance(
                    members, (str, bytes)
                ):
                    raise TypeError(
                        f"network {network!r} members must be a sequence of target names"
                    )
                normalized[network] = list(dict.fromkeys(members))
                unknown = [repr(n) for n in normalized[network] if n not in targets]
                if unknown:
                    raise ValueError(
                        f"network {network!r} references unknown target(s): {', '.join(unknown)}"
                    )
            object.__setattr__(self, "networks", normalized)
        if isinstance(self.internal, (str, bytes)) or not isinstance(
            self.internal, Collection
        ):
            raise TypeError("internal must be a collection of service names")
        if internal := frozenset(self.internal):
            if unknown := internal - self.services.keys():
                names = ", ".join(map(repr, sorted(unknown)))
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
        tool_containers: Mapping[str, DockerConfig] | None = None,
        tool_services: Collection[str] = (),
        env: dict[str, str] | None = None,
        config: DeploymentConfig | None = None,
        borrowed_runtime: Runtime | None = None,
    ):
        if borrowed_runtime is not None:
            backend = borrowed_runtime.backend
        self.execution_backend = backend
        self.spec = spec
        self.tool_vms = dict(tool_vms or {})
        """Tool servers on Prime runtimes of their own, by server name, which join the
        workspace over the rollout's private network."""
        self.tool_containers = dict(tool_containers or {})
        """Per-task Docker tool servers budgeted upfront with this deployment."""
        self.tool_services = frozenset(tool_services)
        """Task services that host tool servers, which the harness connects to."""
        self.env = dict(env or {})
        self.config = config or DeploymentConfig()
        self.borrowed_runtime = borrowed_runtime
        self.workspace_root: str | None = None
        self.memory_label: str | None = None
        from verifiers.v1.runtimes.strategies import _deployment_strategy

        self._strategy = _deployment_strategy(self)
        self.target_backends: dict[str, RuntimeBackend] = {"main": backend}
        self.hosts: dict[str, str] = {}
        """LAN hostnames of native services or tool servers on their own VMs."""
        self.harness_backend: RuntimeBackend | None = None
        self._update_workspace_routes: Callable[[list[str]], Awaitable[None]] | None = (
            None
        )
        self.resources = AsyncExitStack()
        self._close_task: asyncio.Task[None] | None = None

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
        if harness is not None:
            from verifiers.v1.utils.compile import reject_subprocess_agent_runtime

            reject_subprocess_agent_runtime(
                self.execution_backend.type,
                borrowed=self.borrowed_runtime is not None,
            )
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
        harness = self.harness_backend
        assert harness is not None
        runtime = harness.bind(env={})
        if not isinstance(harness, DockerBackend) or not harness._workspace_volume:
            return runtime
        # A shared volume enforces the caller's numeric identity, even for root-owned tasks.
        uid, gid = await workspace.user_ids()
        user = runtime.with_user(f"{uid}:{gid}")
        home = await user.run(["mktemp", "-d", "/tmp/vf-home-XXXXXXXX"], {})
        if home.exit_code:
            raise SandboxError(f"creating harness home: {home.stderr.strip()}")
        return user.with_user(user.user, home=home.stdout.strip())

    @property
    def service_names(self) -> set[str]:
        """Task services exclude independent tools and standalone workspaces."""
        return (
            self.target_backends.keys() - self.tool_vms.keys() if self.spec else set()
        )

    def target(self, name: str) -> Runtime:
        """Access a named service or workspace through an execution view."""
        backend = self.target_backends[name]
        return self.workspace if backend is self.execution_backend else backend.bind()

    @asynccontextmanager
    async def verifier(
        self, config: RuntimeConfig, env: dict[str, str]
    ) -> AsyncIterator[Runtime]:
        # Parent ownership is registered before acquisition, including cancellation.
        async with AsyncExitStack() as stack:
            self.resources.push_async_callback(stack.aclose)
            env = self._strategy.verifier_env(config, env)
            yield await stack.enter_async_context(provision_runtime(config, env=env))

    async def prepare_verifier(self) -> None:
        """Release solver resources in reverse acquisition order, before grading."""
        await run_shielded(self._release_resources())

    async def _release_resources(self) -> None:
        try:
            await self.resources.aclose()
        except WorkspaceNetworkRestoreError:
            # The owner may continue using this box after the borrower exits.
            raise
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
            results = await run_shielded(
                asyncio.gather(
                    harness.stop(),
                    self._strategy.stop_execution(self),
                    return_exceptions=True,
                )
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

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
            self, routes, state_route, control_routes
        )

    async def update_harness_routes(
        self, routes: list[str], *, control_routes: list[str] | None = None
    ) -> None:
        """Update harness egress routes and reserved workspace control routes."""
        assert self.harness_backend is not None
        if control_routes is not None and self._update_workspace_routes is not None:
            await self._update_workspace_routes(control_routes)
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
        if len(roles) != 2 + len(self.tool_vms):
            raise ValueError("a live checkpoint requires every tool server VM")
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

    def stray_snapshots(self) -> dict[str, Snapshot]:
        return {
            snap.id: snap
            for vm in self.snapshot_backends.values()
            for snap in vm.stray_snapshots
        }

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._release_resources())
        await run_shielded(self._close_task)
