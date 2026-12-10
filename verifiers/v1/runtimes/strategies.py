"""Colocated execution, local Compose, and native Prime service VMs."""

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial

from verifiers.v1.runtimes import PrimeBackend, PrimeConfig
from verifiers.v1.runtimes.compose import compose_services
from verifiers.v1.runtimes.deployment import ServicesSpec, _DeploymentStrategy
from verifiers.v1.runtimes.private_network import lan_host, private_network
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)


class _ColocatedDeployment(_DeploymentStrategy):
    async def start(self, d):
        if d.borrowed_runtime is not None:
            d.execution_backend = d.harness_backend = d.borrowed_runtime.backend
        else:
            d.backend.env = d.env
            await d.own(d.backend)
            d.execution_backend = d.harness_backend = d.backend
        d.target_backends = {"main": d.execution_backend}

    async def prepare_verifier(self, deployment):
        # Borrowed solvers belong to their caller; owned solvers can release their
        # resources now that metrics and submission artifacts have been collected.
        if deployment.borrowed_runtime is None:
            try:
                await deployment.execution_backend.stop()
            except Exception:
                logger.warning(
                    "Failed to tear down the solver before grading", exc_info=True
                )


class _ContainerDeployment(_DeploymentStrategy):
    async def start(self, d):
        if d.borrowed_runtime is not None:
            raise ValueError("a composed deployment cannot borrow a single target")
        self._services = await d.enter(AsyncExitStack())
        services, self._stop_main = await self._services.enter_async_context(
            compose_services(
                d.backend.config, d.spec, d.env, trust_compose=d.config.trust_compose
            )
        )
        d.target_backends = dict(services)
        d.execution_backend = d.harness_backend = services[d.spec.workspace]

    async def stop_execution(self, d):
        await self._stop_main()

    async def prepare_verifier(self, deployment):
        # Evidence is collected; release the solver before the verifier clock starts.
        try:
            await self._services.aclose()
        except Exception:
            logger.warning(
                "Failed to tear down the solver services before grading",
                exc_info=True,
            )


class _PrivateNetworkDeployment(_DeploymentStrategy):
    _networks: Mapping[str, Sequence[str]] | None = None
    _internal: frozenset[str] = frozenset()
    _apply_internal_at_start: bool = True

    async def start(self, d):
        if d.borrowed_runtime is not None:
            raise ValueError(
                "a deployment with services on VMs of their own cannot borrow a "
                "single target"
            )
        d.backend.env = d.env
        native = isinstance(d.spec, ServicesSpec)
        services = d.spec.services if native else {}
        if native:
            self._networks = d.spec.networks
            self._internal = frozenset(d.spec.internal)
        if overlap := services.keys() & d.tool_vms.keys():
            names = ", ".join(sorted(overlap))
            raise ValueError(f"tool server VM name collides with task service: {names}")
        members = {**services, **d.tool_vms}
        self._services = await d.enter(AsyncExitStack())
        vms = await self._services.enter_async_context(
            private_network(
                d.backend,
                members,
                partial(d.own, d.backend),
                interconnect=native,
                networks=self._networks,
                workspace_only=d.tool_vms,
                boot_offline=self._internal,
                own_workspace=partial(d.own, d.backend, start=False),
            )
        )
        d.target_backends = {"main": d.backend, **vms}
        d.hosts = {name: lan_host(backend) for name, backend in vms.items()}
        if native:
            d.hosts["main"] = lan_host(d.backend)
        d.execution_backend = d.harness_backend = d.backend
        if self._apply_internal_at_start and self._internal:
            await asyncio.gather(
                *(
                    d.target_backends[name].prepare_execution([])
                    for name in self._internal
                    if name in d.target_backends
                )
            )

    async def prepare_execution(self, d, routes, state_route=None):
        # Each VM enforces its own policy. A tool server's VM keeps only its state
        # channel, reached as the server reaches it; LAN traffic is unaffected by either.
        def own(name, backend):
            if name == "main":
                return routes
            if name in self._internal:
                return []
            return [backend.host_url(state_route)] if state_route else []

        await asyncio.gather(
            *(
                backend.prepare_execution(own(name, backend))
                for name, backend in d.target_backends.items()
            ),
        )

    async def stop_execution(self, d):
        # Nothing the agent left running may reach services while their evidence is
        # collected.
        await d.execution_backend.stop()

    async def prepare_verifier(self, deployment):
        # Evidence is collected; release the solver's VMs before the verifier clock
        # starts, the workspace's even if the service VMs' or the network's release
        # fails.
        for release, what in (
            (deployment.execution_backend.stop, "workspace VM"),
            (self._services.aclose, "service VMs"),
        ):
            try:
                await release()
            except Exception:
                logger.warning(
                    "Failed to tear down %s before grading", what, exc_info=True
                )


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

    async def prepare_verifier(self, deployment):
        await self.close(deployment)
        await super().prepare_verifier(deployment)

    async def close(self, deployment):
        if self._processes is not None:
            await self._processes.stop(
                deployment, reversed(list(self._processes.processes))
            )


def _deployment_strategy(config, backend, spec, tool_vms=None):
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
    if tool_vms:
        return _PrivateNetworkDeployment()
    return _ColocatedDeployment()
