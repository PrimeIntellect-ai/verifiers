from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

from pydantic import Field

from verifiers.v1.configs.runtime import (
    CustomRuntimeConfig,
    DockerConfig,
    NetworkPolicyConfig,
    PrimeConfig,
    RuntimeConfig,
    SubprocessConfig,
)
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo, import_backend
from verifiers.v1.runtimes.backends.docker import DockerBackend, DockerRuntimeInfo
from verifiers.v1.runtimes.backends.prime import (
    PrimeBackend,
    PrimeRuntimeInfo,
    set_base_sandbox_labels,
)
from verifiers.v1.runtimes.backends.subprocess import (
    SubprocessBackend,
    SubprocessRuntimeInfo,
)
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeLoss,
    RuntimeProcess,
    Snapshot,
    register,
)
from verifiers.v1.runtimes.docker_memory import reserve_service, reserve_workspace
from verifiers.v1.runtimes.runtime import Runtime

RuntimeInfo = Annotated[
    SubprocessRuntimeInfo | DockerRuntimeInfo | PrimeRuntimeInfo | CustomRuntimeInfo,
    Field(discriminator="type"),
]


def backend_cls(config: RuntimeConfig) -> type[RuntimeBackend]:
    """The backend class for `config`, whose class attributes declare its capabilities."""
    if isinstance(config, CustomRuntimeConfig):
        return import_backend(config.import_path)
    return {
        "subprocess": SubprocessBackend,
        "docker": DockerBackend,
        "prime": PrimeBackend,
    }[config.type]


def make_backend(config: RuntimeConfig, name: str | None = None) -> RuntimeBackend:
    backend = backend_cls(config)(config, name)
    register(backend)
    return backend


@asynccontextmanager
async def provision_backend(
    config: RuntimeConfig,
    name: str | None = None,
    env: dict[str, str] | None = None,
    *,
    workspace: bool = False,
    memory_label: str | None = None,
) -> AsyncIterator[RuntimeBackend]:
    """Provision a box from `config` and tear it down on exit.

    Register `stop()` before `start()`: a failed start may already hold a paid sandbox."""
    backend = make_backend(config, name)
    async with AsyncExitStack() as stack:
        if isinstance(backend, DockerBackend):
            if workspace:
                await stack.enter_async_context(reserve_workspace(backend))
                backend.ensure_workspace_volume()
            else:
                await stack.enter_async_context(
                    reserve_service(backend, label=memory_label)
                )
        backend.env = dict(env or {})
        stack.push_async_callback(backend.stop)
        await backend.start()
        yield backend


@asynccontextmanager
async def provision_runtime(
    config: RuntimeConfig,
    name: str | None = None,
    env: dict[str, str] | None = None,
) -> AsyncIterator[Runtime]:
    """Lend an execution view; the context owns provisioning and cleanup."""
    async with provision_backend(config, name, env, workspace=True) as backend:
        yield backend.bind()


def runtime_is_local(config: RuntimeConfig) -> bool:
    """Whether a runtime of this config exchanges host-local URLs without a public
    tunnel, read off the runtime class without provisioning one."""
    return backend_cls(config).is_local


__all__ = [
    "BaseRuntimeInfo",
    "CustomRuntimeConfig",
    "CustomRuntimeInfo",
    "DockerBackend",
    "DockerConfig",
    "DockerRuntimeInfo",
    "NetworkPolicyConfig",
    "PrimeBackend",
    "PrimeConfig",
    "PrimeRuntimeInfo",
    "Program",
    "ProgramResult",
    "Runtime",
    "RuntimeBackend",
    "RuntimeConfig",
    "RuntimeInfo",
    "RuntimeLoss",
    "RuntimeProcess",
    "Snapshot",
    "SubprocessBackend",
    "SubprocessConfig",
    "SubprocessRuntimeInfo",
    "backend_cls",
    "make_backend",
    "provision_backend",
    "provision_runtime",
    "runtime_is_local",
    "set_base_sandbox_labels",
]
