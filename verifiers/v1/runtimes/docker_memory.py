"""Reserve hard limits on the Docker daemon, across runs and client processes."""

import asyncio
import math
import os
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from verifiers.v1.configs.runtime import DockerConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.docker import DockerBackend, _checked
from verifiers.v1.runtimes.base import register_after_cleanup
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.scope import run_scope

logger = get_logger(__name__)

GIB = 1024**3
DEFAULT_WORKSPACE_GIB = 2
_LOCK = "vf-memory-lock"
_LABEL = "verifiers.memory"
_CLI_TIMEOUT = 10
# Only failed creates in this process can be retried on a later admission.
# An empty reservation owned by another launcher may still be starting up.
_UNCONFIRMED: dict[tuple[int, str], Callable[[], None]] = {}


def workspace_bytes(memory: float) -> int:
    if not math.isfinite(memory) or memory <= 0:
        raise SandboxError("Set Docker runtime.memory to a positive limit in GiB")
    return math.ceil(memory * GIB)


def container_bytes(config: DockerConfig) -> int:
    memory = DEFAULT_WORKSPACE_GIB if config.memory is None else config.memory
    return workspace_bytes(memory)


def apply_default_memory(backend: DockerBackend) -> int:
    if backend.config.memory is None:
        backend.config = backend.config.model_copy(
            update={"memory": DEFAULT_WORKSPACE_GIB}
        )
        backend.info.memory = DEFAULT_WORKSPACE_GIB
    assert backend.config.memory is not None
    return workspace_bytes(backend.config.memory)


def tool_containers(toolsets, workspace, *, exclude=()) -> dict[str, DockerConfig]:
    """Per-task Docker tool servers budgeted upfront with a Docker deployment."""
    from verifiers.v1.mcp.toolset import Toolset, ToolsetConfig

    if not isinstance(workspace, DockerConfig):
        return {}
    containers: dict[str, DockerConfig] = {}
    for toolset in toolsets:
        cfg = toolset.config
        if (
            type(toolset).serve is Toolset.serve
            and isinstance(cfg, ToolsetConfig)
            and isinstance(cfg.runtime, DockerConfig)
            and not cfg.url
            and cfg.service is None
            and not cfg.runtime.network_restricted
            and toolset.server_name not in exclude
            and toolset.server_name not in containers
        ):
            containers[toolset.server_name] = cfg.runtime
    return containers


async def _docker(*args: str) -> str:
    # Acquisition and release outlive caller cancellation. A stalled daemon
    # must not hold teardown open indefinitely.
    try:
        async with asyncio.timeout(_CLI_TIMEOUT):
            return await _checked("Docker memory reservation failed", *args)
    except TimeoutError as exc:
        raise SandboxError(f"Docker memory reservation timed out: {args[0]}") from exc
    except FileNotFoundError as exc:
        raise SandboxError("Docker runtime requires the `docker` CLI") from exc


async def _try_lock(owner: str) -> dict[str, str]:
    # Named local volumes are create-if-absent. A losing create also succeeds,
    # but cannot change the winner's label. Only that owner may remove the lock.
    try:
        await _docker("volume", "create", f"--label={_LABEL}={owner}", _LOCK)
        records = await _docker(
            "volume",
            "ls",
            f"--filter=label={_LABEL}",
            '--format={{.Name}} {{.Label "verifiers.memory"}}',
        )
        return dict(line.split() for line in records.splitlines())
    except (SandboxError, OSError, ValueError):
        # A lost reply does not mean the daemon rolled back our create.
        owned = await _docker("volume", "ls", "-q", f"--filter=label={_LABEL}={owner}")
        if owned == _LOCK:
            await _docker("volume", "rm", _LOCK)
        raise


def _release(lease: str, *, created: bool) -> bool:
    """Shared by normal teardown (off-loop) and the synchronous exit hook."""

    def docker(*args: str) -> str:
        try:
            result = subprocess.run(
                ["docker", *args],
                capture_output=True,
                text=True,
                timeout=_CLI_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxError(f"Docker memory release failed: {exc}") from exc
        if result.returncode:
            raise SandboxError(f"Docker memory release failed: {result.stderr.strip()}")
        return result.stdout.strip()

    # A failed create may have committed on the daemon before its reply was lost.
    if not created:
        volumes = docker("volume", "ls", "-q", f"--filter=name=^{lease}$")
        if lease not in volumes.splitlines():
            # A timed-out request can still complete after this lookup.
            return False
    # Docker rm and Compose down are best effort. Even stopped containers can restart.
    remaining = docker("ps", "-aq", f"--filter=label={_LABEL}={lease}")
    if remaining:
        logger.warning(
            "Keeping Docker memory reservation %s for remaining containers: %s",
            lease,
            ", ".join(remaining.splitlines()),
        )
        return False
    docker("volume", "rm", "--force", lease)
    return True


@asynccontextmanager
async def reserve_memory(
    *, workspace: int = 0, harness: int = 0, services: int = 0
) -> AsyncIterator[str]:
    """Yield the Docker label every container covered by this reservation must carry."""
    info = await _docker("info", "--format={{.MemTotal}} {{.MemoryLimit}}")
    size, supported = info.split()
    total = int(size)
    if supported != "true" or total <= 0:
        raise SandboxError(
            "Docker must report host RAM and support container memory limits"
        )
    requested = workspace + harness + services
    lease = f"vf-memory-{uuid.uuid4().hex}"
    owner = os.getpid()
    label = f"{_LABEL}={lease}"
    created = False
    unregister: Callable[[], None] | None = None

    def release() -> None:
        nonlocal unregister
        if unregister is not None and _release(lease, created=created):
            _UNCONFIRMED.pop((owner, lease), None)
            unregister()
            unregister = None

    async def try_acquire() -> str:
        nonlocal created, unregister
        leases = await _try_lock(lease)
        holder = leases.pop(_LOCK, "")
        if holder != lease:
            return holder
        try:
            for name in list(leases):
                if retry := _UNCONFIRMED.get((owner, name)):
                    await asyncio.to_thread(retry)
                    if (owner, name) not in _UNCONFIRMED:
                        del leases[name]
            reserved = sum(int(size) for size in leases.values())
            available = max(0, total - reserved)
            if requested > available:
                raise SandboxError(
                    f"Docker requested {requested / GIB:.2f} GiB "
                    f"(harness {harness / GIB:g}, workspace {workspace / GIB:g}, services {services / GIB:g}); "
                    f"{available / GIB:.2f} GiB available on the daemon "
                    f"({total / GIB:.2f} GiB total, {reserved / GIB:.2f} GiB reserved). "
                    "Lower runtime.memory or concurrency, or increase Docker's memory allocation."
                )
            unregister = register_after_cleanup(release)
            await _docker(
                "volume",
                "create",
                f"--label={_LABEL}={requested}",
                f"--label=verifiers.run={run_scope()}",
                lease,
            )
            created = True
            return lease
        finally:
            try:
                await _docker("volume", "rm", _LOCK)
            except (SandboxError, OSError):
                if created:
                    raise
                logger.warning("Could not release Docker memory lock", exc_info=True)

    try:
        # Shield each write transaction, not the wait behind other launches.
        # A healthy owner can spend four CLI calls acquiring and releasing the
        # lock. Only time out if the same owner has made no progress for longer.
        previous = None
        while (holder := await run_shielded(try_acquire())) != lease:
            if holder != previous:
                previous = holder
                deadline = time.monotonic() + 5 * _CLI_TIMEOUT
            elif time.monotonic() >= deadline:
                raise SandboxError(
                    f"Docker memory admission busy; check volume {_LOCK} for a stale lock"
                )
            await asyncio.sleep(0.1)
        yield label
    finally:
        if unregister is not None:
            try:
                await run_shielded(asyncio.to_thread(release))
            except SandboxError:
                if created:
                    raise
                logger.warning(
                    "Could not check failed Docker reservation %s", lease, exc_info=True
                )
            finally:
                if not created and unregister is not None:
                    _UNCONFIRMED[owner, lease] = release


@asynccontextmanager
async def reserve_workspace(
    backend: DockerBackend,
    *,
    harness: int = 0,
    services: int = 0,
    borrowed: bool = False,
) -> AsyncIterator[str]:
    """The workspace owner pays once. Each borrower adds its harness and services."""
    if borrowed:
        if not backend.memory_label or not backend._restricted:
            raise SandboxError(
                "borrowed Docker workspace requires memory admission and network enforcement; "
                "provision it with agent.provision() or provision_runtime()"
            )
        async with reserve_memory(harness=harness, services=services) as label:
            yield label
        return

    backend.filter_workspace = True
    size = apply_default_memory(backend)
    async with reserve_memory(
        workspace=size, harness=harness, services=services
    ) as label:
        backend.memory_label = label
        try:
            yield label
        finally:
            backend.memory_label = None


@asynccontextmanager
async def reserve_service(
    backend: DockerBackend, *, label: str | None = None
) -> AsyncIterator[str]:
    """Cap a standalone Docker service container and reserve it unless pre-budgeted."""
    size = apply_default_memory(backend)
    if label is not None:
        backend.memory_label = label
        try:
            yield label
        finally:
            backend.memory_label = None
        return
    async with reserve_memory(services=size) as lease:
        backend.memory_label = lease
        try:
            yield lease
        finally:
            backend.memory_label = None
