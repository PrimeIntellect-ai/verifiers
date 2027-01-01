"""Split execution, local Compose, and native Prime service VMs."""

import uuid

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
from verifiers.v1.runtimes.compose import ComposeSpec, compose_services
from verifiers.v1.runtimes.deployment import Deployment, HarnessSpec, ServicesSpec
from verifiers.v1.runtimes.docker_memory import GIB, container_bytes, reserve_workspace
from verifiers.v1.runtimes.private_network import keepalive, lan_host, private_network
from verifiers.v1.utils.concurrency import gather_owned

_HARNESS_MEMORY_GIB = 4
_SYSTEM_DIRS = frozenset(
    ["bin", "dev", "etc", "lib", "lib64", "proc", "run", "sbin", "sys", "usr"]
)


def _prepare_harness_backend(
    d: Deployment, spec: HarnessSpec | None
) -> RuntimeBackend | None:
    """Give the harness the workspace's placement and policy, never its task image,
    checkpoint, GPU, mounts or environment."""
    if spec is None:
        return None
    from verifiers.v1.utils.compile import reject_subprocess_agent_runtime

    backend = d.execution_backend
    workspace = config = backend.config
    reject_subprocess_agent_runtime(
        workspace.type, borrowed=d.borrowed_runtime is not None
    )
    if isinstance(workspace, (DockerConfig, PrimeConfig)):
        if spec.needs_workspace_fs:
            try:
                path = mount_target(workspace.workdir or "/app")
            except ValueError as exc:
                raise SandboxError(f"invalid workspace mount: {exc}") from exc
            # Task files must not replace harness executables, system files or HOME.
            if (
                path.parts[1] in _SYSTEM_DIRS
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
            memory=_HARNESS_MEMORY_GIB,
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
    harness = make_backend(config, name=f"{backend.name}-harness")
    if spec.needs_workspace_fs and isinstance(backend, DockerBackend):
        assert isinstance(harness, DockerBackend)
        harness._workspace_volume = backend._workspace_volume
        if harness._workspace_volume is None:
            raise SandboxError(
                "Docker file tools require a shared volume at a non-root workdir without overlapping mounts"
            )
    return harness


class _DirectDeployment:
    """Local, borrowed, or standalone deployment without a Prime LAN."""

    def verifier_env(self, config, env):
        return env

    async def start(self, d, harness):
        pending = await self._workspace(d, harness)
        d.harness_backend = _prepare_harness_backend(d, harness)
        if isinstance(d.harness_backend, DockerBackend):
            d.harness_backend.memory_label = d.memory_label
        if d.harness_backend is not None:
            pending.append(d.harness_backend)
        await gather_owned(d.own(backend) for backend in pending)
        if isinstance(d.harness_backend, PrimeBackend):
            await d.resources.enter_async_context(keepalive(d.harness_backend))

    async def _workspace(self, d, harness):
        """Prepare the workspace, returning any backend still needing startup."""
        workspace = d.execution_backend
        docker = harness is not None and isinstance(workspace, DockerBackend)
        if docker:
            services = sum(map(container_bytes, d.tool_containers.values()))
            # Reserve the whole pair before even the volume-seeding workspace starts.
            d.memory_label = await d.resources.enter_async_context(
                reserve_workspace(
                    workspace,
                    harness=_HARNESS_MEMORY_GIB * GIB,
                    services=services,
                    borrowed=d.borrowed_runtime is not None,
                )
            )
        if d.borrowed_runtime is None:
            workspace.env = d.env
            if docker and harness.needs_workspace_fs:
                # Seed from the task image first. Its resolved WORKDIR also
                # determines where the harness mounts the shared volume.
                workspace.ensure_workspace_volume()
                await d.own(workspace)
                return []
            return [workspace]
        return []

    async def stop_execution(self, d):
        if d.borrowed_runtime is None:
            await d.execution_backend.stop()

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        await d.update_harness_routes(routes)
        # Local Compose has no workspace policy; its harness is still isolated.
        if d.spec is None and isinstance(
            d.execution_backend.config, NetworkPolicyConfig
        ):
            await _prepare_split_workspace(d, control_routes)


async def _prepare_split_workspace(d, control_routes):
    workspace = d.execution_backend
    network = workspace.workspace_network(
        workspace.config, control_routes or [], borrowed=d.borrowed_runtime is not None
    )
    d._update_workspace_routes = await d.resources.enter_async_context(network)


class _ContainerDeployment(_DirectDeployment):
    async def _workspace(self, d, harness):
        needs_fs = harness is not None and harness.needs_workspace_fs
        ws_volume = f"vf-ws-{uuid.uuid4().hex[:16]}" if needs_fs else None
        tool_memory = (
            sum(map(container_bytes, d.tool_containers.values()))
            if harness is not None
            else 0
        )
        services, self._stop_main = await d.resources.enter_async_context(
            compose_services(
                d.execution_backend.config,
                d.spec,
                d.env,
                trust_compose=d.config.trust_compose,
                workspace_volume=ws_volume,
                harness_memory=_HARNESS_MEMORY_GIB * GIB if harness is not None else 0,
                tool_memory=tool_memory,
            )
        )
        d.target_backends = services
        d.execution_backend = services[d.spec.workspace]
        d.memory_label = d.execution_backend.memory_label
        return []

    async def stop_execution(self, d):
        await self._stop_main()


class _PrivateNetworkDeployment(_DirectDeployment):
    _internal: frozenset[str] = frozenset()
    _apply_internal_at_start: bool = True

    async def start(self, d, harness):
        if harness is None and not d.tool_vms and d.spec is None:
            return await super().start(d, harness)
        spec = d.spec or ServicesSpec({})
        self._internal = frozenset(spec.internal)
        if overlap := spec.services.keys() & d.tool_vms.keys():
            names = ", ".join(sorted(overlap))
            raise ValueError(f"tool server VM name collides with task service: {names}")
        d.execution_backend.env = d.env
        d.harness_backend = _prepare_harness_backend(d, harness)
        assert d.harness_backend is None or isinstance(d.harness_backend, PrimeBackend)
        vms = await d.resources.enter_async_context(
            private_network(
                d.execution_backend,
                spec.services | d.tool_vms,
                interconnect=d.spec is not None,
                networks=spec.networks,
                workspace_only=d.tool_vms,
                boot_offline=self._internal,
                harness=d.harness_backend,
                harness_peers=d.tool_services,
            )
        )
        d.target_backends.update(vms)
        hosts = d.target_backends if d.spec is not None else vms
        d.hosts = {name: lan_host(vm) for name, vm in hosts.items()}
        if self._apply_internal_at_start and self._internal:
            await gather_owned(
                vms[name].prepare_execution([]) for name in self._internal
            )

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        assert d.harness_backend is not None
        calls = [
            d.harness_backend.prepare_execution(routes),
            _prepare_split_workspace(d, control_routes),
        ]
        for name, backend in d.target_backends.items():
            if name == "main":
                continue
            state = state_route and name not in self._internal
            calls.append(
                backend.prepare_execution(
                    [backend.host_url(state_route)] if state else []
                )
            )
        await gather_owned(calls)


class _NativeComposeDeployment(_PrivateNetworkDeployment):
    _apply_internal_at_start = False

    def verifier_env(self, config, env):
        main = self._processes.services["main"]
        if isinstance(config, PrimeConfig) and config.image == main.config.image:
            # Dockerfile ENV cannot preserve multiline values; pass image defaults
            # directly, excluding the solver's Compose and rollout overrides.
            return main.image_env | env
        return env

    async def start(self, d, harness):
        from verifiers.v1.runtimes.native_compose import NativeProcesses, prepare_native

        workspace = d.execution_backend
        config = workspace.config.model_copy(
            update={"workdir": workspace._workdir_override}
        )
        services = await prepare_native(config, d.spec, d.env)
        main = services["main"]
        workspace.config = main.config
        for field, value in main.config.model_dump().items():
            setattr(workspace.info, field, value)
        d.env = main.env
        groups: dict[str, list[str]] = {}
        sidecars, internal = {}, set()
        for name, service in services.items():
            if name != "main":
                sidecars[name] = service.config
                if service.internal:
                    internal.add(name)
            # Default-bridge peers share IP connectivity without Compose aliases.
            networks = [f"project:{net}" for net in service.definition["networks"]]
            for network in networks or ["bridge"]:
                groups.setdefault(network, []).append(name)
        d.spec = ServicesSpec(sidecars, networks=groups, internal=internal)
        await super().start(d, harness)
        processes = self._processes = NativeProcesses(services)
        d.resources.push_async_callback(
            lambda: processes.stop(d, reversed(list(processes.processes)))
        )
        await processes.start(d)

    async def stop_execution(self, d):
        await self._processes.stop(d, ["main"])
        await super().stop_execution(d)


def _deployment_strategy(d: Deployment) -> _DirectDeployment:
    backend, spec = d.execution_backend, d.spec
    if d.borrowed_runtime is not None:
        if spec is not None or d.tool_vms:
            raise ValueError("a deployment with services cannot borrow a single target")
        return _DirectDeployment()
    if isinstance(backend, PrimeBackend):
        if isinstance(spec, ComposeSpec):
            return _NativeComposeDeployment()
        return _PrivateNetworkDeployment()
    if isinstance(spec, ServicesSpec):
        raise TypeError("Native service VMs require a Prime workspace")
    if spec is not None:
        if not backend.SUPPORTS_COMPOSE:
            raise ValueError(
                f"the task deploys Compose services, but the {backend.type} runtime "
                "cannot run Compose services; use ServicesSpec on Prime or local Docker"
            )
        return _ContainerDeployment()
    return _DirectDeployment()
