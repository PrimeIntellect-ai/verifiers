"""Reserve hard limits on the Docker daemon, across runs and client processes."""

import asyncio
import math
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.docker import DockerBackend, _checked
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.scope import run_scope

GIB = 1024**3
DEFAULT_WORKSPACE_GIB = 2
_LOCK = "vf-memory-lock"
_LABEL = "verifiers.memory"


def workspace_bytes(memory: float) -> int:
    if not math.isfinite(memory) or memory <= 0:
        raise SandboxError("Set Docker runtime.memory to a positive limit in GiB")
    return math.ceil(memory * GIB)


async def _docker(*args: str) -> str:
    # Acquisition and release outlive caller cancellation. A stalled daemon
    # must not hold teardown open indefinitely.
    try:
        async with asyncio.timeout(10):
            return await _checked("Docker memory reservation failed", *args)
    except TimeoutError as exc:
        raise SandboxError(f"Docker memory reservation timed out: {args[0]}") from exc
    except FileNotFoundError as exc:
        raise SandboxError("Docker runtime requires the `docker` CLI") from exc


@asynccontextmanager
async def _admission_lock(owner: str) -> AsyncIterator[int]:
    # Named local volumes are create-if-absent. A losing create also succeeds,
    # but cannot change the winner's label. Only that owner may remove the lock.
    deadline = time.monotonic() + 5
    while True:
        try:
            await _docker("volume", "create", f"--label={_LABEL}={owner}", _LOCK)
            records = await _docker(
                "volume",
                "ls",
                f"--filter=label={_LABEL}",
                '--format={{.Name}} {{.Label "verifiers.memory"}}',
            )
            leases = dict(line.split() for line in records.splitlines())
        except (SandboxError, OSError, ValueError):
            # A lost reply does not mean the daemon rolled back our create.
            owned = await _docker(
                "volume", "ls", "-q", f"--filter=label={_LABEL}={owner}"
            )
            if owned == _LOCK:
                await _docker("volume", "rm", _LOCK)
            raise
        if leases.pop(_LOCK, None) == owner:
            break
        if time.monotonic() >= deadline:
            raise SandboxError(
                f"Docker memory admission busy; check volume {_LOCK} for a stale lock"
            )
        await asyncio.sleep(0.05)
    try:
        yield sum(int(size) for size in leases.values())
    finally:
        await _docker("volume", "rm", _LOCK)


@asynccontextmanager
async def reserve_memory(
    *, workspace: int = 0, harness: int = 0, services: int = 0
) -> AsyncIterator[None]:
    """Hold one daemon-visible receipt until all its containers have stopped."""
    info = await _docker("info", "--format={{.MemTotal}} {{.MemoryLimit}}")
    size, supported = info.split()
    total = int(size)
    if supported != "true" or total <= 0:
        raise SandboxError(
            "Docker must report host RAM and support container memory limits"
        )
    requested = workspace + harness + services
    lease = f"vf-memory-{uuid.uuid4().hex}"
    created = False

    async def acquire() -> None:
        nonlocal created
        async with _admission_lock(lease) as reserved:
            available = max(0, total - reserved)
            if requested > available:
                raise SandboxError(
                    f"Docker requested {requested / GIB:.2f} GiB "
                    f"(harness {harness / GIB:g}, workspace {workspace / GIB:g}, services {services / GIB:g}); "
                    f"{available / GIB:.2f} GiB available on the daemon "
                    f"({total / GIB:.2f} GiB total, {reserved / GIB:.2f} GiB reserved). "
                    "Lower runtime.memory or concurrency, or increase Docker's memory allocation."
                )
            created = True
            await _docker(
                "volume",
                "create",
                f"--label={_LABEL}={requested}",
                f"--label=verifiers.run={run_scope()}",
                lease,
            )

    try:
        # Never cancel between a daemon-side write and learning its outcome.
        await run_shielded(acquire())
        yield
    finally:
        if created:
            await run_shielded(_docker("volume", "rm", "--force", lease))


@asynccontextmanager
async def reserve_workspace(
    backend: DockerBackend, *, harness: int = 0, borrowed: bool = False
) -> AsyncIterator[None]:
    """The workspace owner pays once. Each borrower adds only its own harness."""
    if borrowed:
        if not backend.workspace_reserved or not backend._restricted:
            raise SandboxError(
                "borrowed Docker workspace requires memory admission and network enforcement; "
                "provision it with agent.provision() or provision_runtime()"
            )
        async with reserve_memory(harness=harness):
            yield
        return

    backend.filter_workspace = True
    memory = backend.config.memory
    if memory is None:
        memory = DEFAULT_WORKSPACE_GIB
        backend.config = backend.config.model_copy(update={"memory": memory})
        backend.info.memory = memory
    async with reserve_memory(workspace=workspace_bytes(memory), harness=harness):
        backend.workspace_reserved = True
        try:
            yield
        finally:
            backend.workspace_reserved = False
