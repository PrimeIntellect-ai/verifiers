"""Split execution, local Compose, and native Prime service VMs."""

import uuid
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import PurePosixPath

from verifiers.v1.configs.runtime import DockerConfig, NetworkPolicyConfig, mount_target
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerBackend,
    PrimeBackend,
    PrimeConfig,
    RuntimeBackend,
    backend_cls,
    make_backend,
)
from verifiers.v1.runtimes.compose import compose_services
from verifiers.v1.runtimes.deployment import (
    Deployment,
    HarnessSpec,
    ServicesSpec,
    _DeploymentStrategy,
)
from verifiers.v1.runtimes.private_network import (
    keepalive,
    lan_host,
    private_network,
)
from verifiers.v1.utils.aio import run_concurrently

# Other /usr children, such as /usr/src/app in Node images, hold no harness files.
_SYSTEM_DIRS = tuple(
    PurePosixPath(path)
    for path in (
        "/bin",
        "/dev",
        "/etc",
        "/lib",
        "/lib64",
        "/proc",
        "/run",
        "/sbin",
        "/sys",
        "/usr/bin",
        "/usr/include",
        "/usr/lib",
        "/usr/lib32",
        "/usr/lib64",
        "/usr/libexec",
        "/usr/libx32",
        "/usr/local",
        "/usr/sbin",
        "/usr/share",
    )
)


def _prepare_harness_backend(
    d: Deployment, spec: HarnessSpec | None
) -> RuntimeBackend | None:
    """Give the harness the workspace's placement and policy, never its task image,
    checkpoint, GPU, mounts or environment."""
    if spec is None:
        return None
    workspace = config = d.execution_backend.config
    if isinstance(workspace, (DockerConfig, PrimeConfig)):
        if spec.needs_workspace_fs:
            try:
                path = mount_target(workspace.workdir or "/app")
            except ValueError as exc:
                raise SandboxError(f"invalid workspace mount: {exc}") from exc
            # Task files must not replace harness executables, system files or HOME.
            if (
                any(
                    path.is_relative_to(system) or system.is_relative_to(path)
                    for system in _SYSTEM_DIRS
                )
                or str(path) == "/root"
                or str(path).startswith("/root/.")
            ):
                raise SandboxError(
                    f"workspace mount {path} covers private harness files"
                )
            d.workspace_root = str(path)
        # Copy only placement and network fields. Docker ignores Prime-only keys.
        config = type(workspace)(
            image=spec.image(workspace.type),
            workdir=d.workspace_root or workspace.workdir,
            cpu=1,
            memory=4,
            disk=4,
            **workspace.model_dump(
                include={
                    "allow",
                    "block",
                    "region",
                    "labels",
                    "idle_timeout",
                    "creates_per_min",
                    "snapshots_per_min",
                }
            ),
        )
    elif "mounts" in type(workspace).model_fields:
        config = workspace.model_copy(update={"mounts": {}})
    if spec.restore is not None:
        config = backend_cls(config).restore_config(config, spec.restore)
    harness = make_backend(config, name=f"{d.execution_backend.name}-harness")
    if spec.needs_workspace_fs and isinstance(d.execution_backend, DockerBackend):
        assert isinstance(harness, DockerBackend)
        harness._workspace_volume = d.execution_backend._workspace_volume
        if harness._workspace_volume is None:
            raise SandboxError(
                "Docker file tools require a shared volume at a non-root workspace workdir"
            )
    return harness


class _DirectDeployment(_DeploymentStrategy):
    """Local, borrowed, or standalone deployment without a Prime LAN."""

    async def start(self, d, harness):
        workspace = d.execution_backend
        docker = harness is not None and isinstance(workspace, DockerBackend)
        pending = []
        if d.borrowed_runtime is None:
            workspace.env = d.env
            if docker:
                workspace.filter_workspace = True
            if docker and harness.needs_workspace_fs:
                # Seed from the task image first. Its resolved WORKDIR also
                # determines where the harness mounts the shared volume.
                workspace.ensure_workspace_volume()
                await d.own(workspace)
            else:
                pending.append(workspace)
        elif docker and not workspace._restricted:
            raise SandboxError(
                "borrowed Docker workspace cannot enforce the agent network policy; provision it with agent.provision() or provision_runtime()"
            )

        d.harness_backend = _prepare_harness_backend(d, harness)
        if d.harness_backend is not None:
            pending.append(d.harness_backend)
        await run_concurrently(*(d.own(backend) for backend in pending))
        if isinstance(d.harness_backend, PrimeBackend):
            await d.resources.enter_async_context(keepalive(d.harness_backend))

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        await super().prepare_execution(d, routes)
        if isinstance(d.execution_backend.config, NetworkPolicyConfig):
            await _prepare_split_workspace(d, control_routes or [])


async def _prepare_split_workspace(d, control_routes: list[str]):
    await d.resources.enter_async_context(
        d.execution_backend.workspace_network(
            d.execution_backend.config,
            control_routes,
            borrowed=d.borrowed_runtime is not None,
        )
    )


class _ContainerDeployment(_DeploymentStrategy):
    async def start(self, d, harness):
        needs_fs = harness is not None and harness.needs_workspace_fs
        ws_volume = f"vf-ws-{uuid.uuid4().hex[:16]}" if needs_fs else None
        services, self._stop_main = await d.resources.enter_async_context(
            compose_services(
                d.execution_backend.config,
                d.spec,
                d.env,
                trust_compose=d.config.trust_compose,
                workspace_volume=ws_volume,
            )
        )
        d.target_backends = dict(services)
        d.execution_backend = services[d.spec.workspace]
        d.harness_backend = _prepare_harness_backend(d, harness)
        if d.harness_backend is not None:
            await d.own(d.harness_backend)

    async def stop_execution(self, d):
        await self._stop_main()


class _PrivateNetworkDeployment(_DeploymentStrategy):
    _networks: Mapping[str, Sequence[str]] | None = None
    _internal: frozenset[str] = frozenset()
    _apply_internal_at_start: bool = True

    async def start(self, d, harness):
        if harness is None and not d.tool_vms and d.spec is None:
            return await _DirectDeployment().start(d, harness)
        native = isinstance(d.spec, ServicesSpec)
        services = d.spec.services if native else {}
        if native:
            self._networks = d.spec.networks
            self._internal = frozenset(d.spec.internal)
        if overlap := services.keys() & d.tool_vms.keys():
            names = ", ".join(sorted(overlap))
            raise ValueError(f"tool server VM name collides with task service: {names}")
        members = {**services, **d.tool_vms}
        d.execution_backend.env = d.env
        d.harness_backend = _prepare_harness_backend(d, harness)
        assert d.harness_backend is None or isinstance(d.harness_backend, PrimeBackend)
        vms = await d.resources.enter_async_context(
            private_network(
                d.execution_backend,
                members,
                interconnect=native,
                networks=self._networks,
                workspace_only=d.tool_vms,
                boot_offline=self._internal,
                harness=d.harness_backend,
                harness_peers=d.tool_services,
            )
        )
        d.target_backends = {"main": d.execution_backend, **vms}
        d.hosts = {name: lan_host(backend) for name, backend in vms.items()}
        if native:
            d.hosts["main"] = lan_host(d.execution_backend)
        if self._apply_internal_at_start and self._internal:
            await run_concurrently(
                *(
                    d.target_backends[name].prepare_execution([])
                    for name in self._internal
                    if name in d.target_backends
                )
            )

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        calls = [super().prepare_execution(d, routes)]
        for name, backend in d.target_backends.items():
            if name == "main":
                calls.append(_prepare_split_workspace(d, control_routes or []))
            else:
                own = (
                    [backend.host_url(state_route)]
                    if state_route and name not in self._internal
                    else []
                )
                calls.append(backend.prepare_execution(own))
        await run_concurrently(*calls)


class _NativeComposeDeployment(_PrivateNetworkDeployment):
    _apply_internal_at_start = False

    @asynccontextmanager
    async def verifier(self, deployment, config, env):
        main = self._processes.services["main"]
        if isinstance(config, PrimeConfig) and config.image == main.config.image:
            # Dockerfile ENV cannot preserve multiline values; pass image defaults
            # directly, excluding the solver's Compose and rollout overrides.
            env = main.image_env | env
        async with super().verifier(deployment, config, env) as backend:
            yield backend

    async def start(self, d, harness):
        from verifiers.v1.runtimes.native_compose import NativeProcesses, prepare_native

        services = await prepare_native(
            d.execution_backend.config.model_copy(
                update={"workdir": d.execution_backend._workdir_override}
            ),
            d.spec,
            d.env,
        )
        main = services["main"]
        d.execution_backend.config = main.config
        for field, value in main.config.model_dump().items():
            setattr(d.execution_backend.info, field, value)
        d.env = main.env
        networks_by_name: dict[str, list[str]] = {}
        for name, service in services.items():
            # Default-bridge peers share IP connectivity without Compose aliases.
            networks = [
                f"project:{network}" for network in service.definition["networks"]
            ]
            for network in networks or ["bridge"]:
                networks_by_name.setdefault(network, []).append(name)
        internal = frozenset(
            name
            for name, service in services.items()
            if service.internal and name != "main"
        )
        d.spec = ServicesSpec(
            {
                name: service.config
                for name, service in services.items()
                if name != "main"
            },
            networks=networks_by_name,
            internal=internal,
        )
        await super().start(d, harness)
        processes = self._processes = NativeProcesses(services)

        async def stop_processes():
            await processes.stop(d, reversed(list(processes.processes)))

        d.resources.push_async_callback(stop_processes)
        await processes.start(d)

    async def stop_execution(self, d):
        await self._processes.stop(d, ["main"])
        await super().stop_execution(d)


def _deployment_strategy(d: Deployment) -> _DeploymentStrategy:
    backend, spec = d.execution_backend, d.spec
    if d.borrowed_runtime is not None:
        if spec is not None or d.tool_vms:
            raise ValueError("a deployment with services cannot borrow a single target")
        return _DirectDeployment()
    if isinstance(spec, ServicesSpec):
        if not isinstance(backend, PrimeBackend):
            raise TypeError("Native service VMs require a Prime workspace")
        return _PrivateNetworkDeployment()
    if spec is not None:
        if isinstance(backend, PrimeBackend):
            return _NativeComposeDeployment()
        if not backend.SUPPORTS_COMPOSE:
            raise ValueError(
                f"the task deploys Compose services, but the {backend.type} runtime "
                "cannot run Compose services; use ServicesSpec on Prime or local Docker"
            )
        return _ContainerDeployment()
    if isinstance(backend, PrimeBackend):
        return _PrivateNetworkDeployment()
    return _DirectDeployment()
