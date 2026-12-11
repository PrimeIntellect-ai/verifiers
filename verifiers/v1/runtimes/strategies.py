"""Split execution, local Compose, and native Prime service VMs."""

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerBackend,
    PrimeBackend,
    PrimeConfig,
    backend_cls,
    make_backend,
)
from verifiers.v1.runtimes.compose import compose_services
from verifiers.v1.runtimes.deployment import ServicesSpec, _DeploymentStrategy
from verifiers.v1.runtimes.private_network import (
    keepalive,
    lan_host,
    private_network,
)


def _make_harness(d):
    """Place the harness beside the workspace using its dedicated image and resources."""
    workspace = d.execution_backend.config
    policy = (
        d.execution_network
        if isinstance(d.execution_network, NetworkPolicyConfig)
        else None
    )
    config = workspace.harness_runtime_config(
        d.config.harness,
        network=policy,
        default_image=d.harness.image if d.harness is not None else None,
    )
    if d.harness is not None and d.harness.restore is not None:
        config = backend_cls(config).restore_config(config, d.harness.restore)
    return make_backend(config, name=f"{d.execution_backend.name}-harness")


def _prepare_harness_backend(d):
    harness = _make_harness(d)
    needs_fs = d.harness is not None and d.harness.needs_workspace_fs
    if (
        needs_fs
        and isinstance(harness, DockerBackend)
        and isinstance(d.execution_backend, DockerBackend)
    ):
        if (
            d.execution_backend._workspace_volume is None
            and not d.execution_backend.info.borrowed
        ):
            d.execution_backend.ensure_workspace_volume()
        if d.execution_backend._workspace_volume is not None:
            harness._workspace_volume = d.execution_backend._workspace_volume
    return harness


class _DirectDeployment(_DeploymentStrategy):
    """Split (workspace + harness) or standalone workspace deployment without a Prime LAN."""

    async def start(self, d):
        if d.borrowed_runtime is not None:
            d.execution_backend = d.borrowed_runtime.backend
            if (
                d.has_harness
                and isinstance(d.execution_backend, DockerBackend)
                and not d.execution_backend._restricted
            ):
                raise SandboxError(
                    "borrowed Docker workspace cannot enforce the agent network policy; provision it with agent.provision() or provision_runtime()"
                )
        else:
            d.execution_backend = d.backend
            d.backend.env = d.env
        if d.has_harness:
            d.harness_backend = _prepare_harness_backend(d)
        to_start = [
            b
            for b in (
                None if d.borrowed_runtime is not None else d.backend,
                d.harness_backend,
            )
            if b is not None
        ]
        if to_start:
            if (
                d.has_harness
                and d.borrowed_runtime is None
                and isinstance(d.execution_backend, DockerBackend)
                and isinstance(d.harness_backend, DockerBackend)
                and d.harness_backend._workspace_volume is not None
            ):
                # Start the workspace container first so Docker populates the named
                # volume from the task image's `workdir` before the harness mounts it.
                await d.own(d.execution_backend)
                d.harness_backend._workspace_volume = (
                    d.execution_backend._workspace_volume
                )
                if d.execution_backend.config.workdir:
                    d.harness_backend.config = d.harness_backend.config.model_copy(
                        update={"workdir": d.execution_backend.config.workdir}
                    )
                    d.harness_backend.info.workdir = d.execution_backend.config.workdir
                await d.own(d.harness_backend)
            else:
                try:
                    async with asyncio.TaskGroup() as group:
                        for backend in to_start:
                            group.create_task(d.own(backend))
                except ExceptionGroup as failed:
                    raise failed.exceptions[0]
            if d.has_harness:
                for backend in to_start:
                    if isinstance(backend, PrimeBackend):
                        await d.enter(keepalive(backend))
        d.target_backends = {"main": d.execution_backend}

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        assert d.harness_backend is not None
        await d.harness_backend.prepare_execution(routes)
        if isinstance(d.execution_network, NetworkPolicyConfig):
            await _prepare_split_workspace(d, control_routes or [])

    async def stop_execution(self, d):
        if d.borrowed_runtime is None and d.execution_backend is not None:
            await d.execution_backend.stop()

    async def prepare_verifier(self, d):
        await self.stop_execution(d)


async def _prepare_split_workspace(d, control_routes: list[str]):
    await d.enter(
        d.execution_backend.workspace_network(
            d.execution_network,
            control_routes,
            borrowed=d.borrowed_runtime is not None,
        )
    )


class _ContainerDeployment(_DeploymentStrategy):
    async def start(self, d):
        if d.borrowed_runtime is not None:
            raise ValueError("a composed deployment cannot borrow a single target")
        needs_fs = d.harness is not None and d.harness.needs_workspace_fs
        ws_volume = f"vf-ws-{uuid.uuid4().hex[:16]}" if needs_fs else None
        self._services = await d.enter(AsyncExitStack())
        services, self._stop_main = await self._services.enter_async_context(
            compose_services(
                d.backend.config,
                d.spec,
                d.env,
                trust_compose=d.config.trust_compose,
                workspace_volume=ws_volume,
            )
        )
        d.target_backends = dict(services)
        d.execution_backend = services[d.spec.workspace]
        if d.has_harness:
            d.harness_backend = await d.own(_prepare_harness_backend(d))

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        assert d.harness_backend is not None
        await d.harness_backend.prepare_execution(routes)

    async def stop_execution(self, d):
        await self._stop_main()

    async def prepare_verifier(self, deployment):
        await self._services.aclose()


class _PrivateNetworkDeployment(_DeploymentStrategy):
    _networks: Mapping[str, Sequence[str]] | None = None
    _internal: frozenset[str] = frozenset()
    _apply_internal_at_start: bool = True

    async def start(self, d):
        if d.borrowed_runtime is not None:
            raise ValueError(
                "a deployment with service VMs cannot borrow a single target"
            )
        native = isinstance(d.spec, ServicesSpec)
        services = d.spec.services if native else {}
        if native:
            self._networks = d.spec.networks
            self._internal = frozenset(d.spec.internal)
        if overlap := services.keys() & d.tool_vms.keys():
            names = ", ".join(sorted(overlap))
            raise ValueError(f"tool server VM name collides with task service: {names}")
        members = {**services, **d.tool_vms}
        d.backend.env = d.env
        d.execution_backend = d.backend
        if d.has_harness:
            d.harness_backend = _make_harness(d)
        self._services = await d.enter(AsyncExitStack())
        vms = await self._services.enter_async_context(
            private_network(
                d.execution_backend,
                members,
                interconnect=native,
                networks=self._networks,
                workspace_only=d.tool_vms,
                boot_offline=self._internal,
                harness=d.harness_backend,
                harness_peers=d.tool_services,
                own_workspace=partial(d.own, d.backend, start=False),
            )
        )
        d.target_backends = {"main": d.execution_backend, **vms}
        d.hosts = {name: lan_host(backend) for name, backend in vms.items()}
        if native:
            d.hosts["main"] = lan_host(d.execution_backend)
        if self._apply_internal_at_start and self._internal:
            await asyncio.gather(
                *(
                    d.target_backends[name].prepare_execution([])
                    for name in self._internal
                    if name in d.target_backends
                )
            )

    async def prepare_execution(self, d, routes, state_route=None, control_routes=None):
        assert d.harness_backend is not None
        calls = [d.harness_backend.prepare_execution(routes)]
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
        await asyncio.gather(*calls)

    async def stop_execution(self, d):
        if d.execution_backend is not None:
            await d.execution_backend.stop()

    async def prepare_verifier(self, deployment):
        await self._services.aclose()


class _NativeComposeDeployment(_PrivateNetworkDeployment):
    _processes = None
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

    async def start(self, d):
        from verifiers.v1.runtimes.native_compose import NativeProcesses, prepare_native

        if d.borrowed_runtime is not None:
            raise ValueError("a composed deployment cannot borrow a single target")
        services = await prepare_native(
            d.backend.config.model_copy(
                update={"workdir": d.backend._workdir_override}
            ),
            d.spec,
            d.env,
        )
        main = services["main"]
        d.backend.config = main.config
        d.execution_network = main.config
        for field, value in main.config.model_dump().items():
            setattr(d.backend.info, field, value)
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
        await super().start(d)
        self._processes = NativeProcesses(services)
        await self._processes.start(d)

    async def stop_execution(self, d):
        await self._processes.stop(d, ["main"])
        await super().stop_execution(d)

    async def _stop_all_processes(self, deployment) -> None:
        if self._processes is not None:
            await self._processes.stop(
                deployment, reversed(list(self._processes.processes))
            )

    async def prepare_verifier(self, deployment):
        await self._stop_all_processes(deployment)
        await super().prepare_verifier(deployment)

    async def close(self, deployment):
        await self._stop_all_processes(deployment)


def _deployment_strategy(
    backend, spec, tool_vms=None, *, has_harness: bool = False, borrowed: bool = False
):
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
    # Every owned Prime split rollout (even 2-VM workspace + harness with no tool VMs)
    # joins a Prime private LAN so both VMs share gang placement, LAN rules, and
    # atomic network snapshots. Borrowed Prime workspaces (e.g. agent.provision()) are
    # already booted outside a LAN and stay on _DirectDeployment.
    if isinstance(backend, PrimeBackend) and (
        tool_vms or (has_harness and not borrowed)
    ):
        return _PrivateNetworkDeployment()
    return _DirectDeployment()
