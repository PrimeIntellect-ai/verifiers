"""Remote Prime VM sandbox runtime."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import shlex
import tempfile
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from urllib.parse import urlsplit

from prime_sandboxes.models import validate_egress_lists

from verifiers.v1.configs.runtime import NetworkPolicyConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
    Snapshot,
    parse_gpu,
)
from verifiers.v1.runtimes.limiters import creation_limiter
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import validate_runtime_mounts
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.prime import ensure_prime_auth
from verifiers.v1.utils.retries import retrying
from verifiers.v1.utils.scope import run_scope

logger = get_logger(__name__)

_CHECKPOINT_DURABLE_SECONDS = 600
"""How long a snapshot may take to become restorable. With 1,000 boxes paused together
(2026-11-19), the last ones took 294 s."""
_SNAPSHOTS_IN_FLIGHT = 250
"""Memory snapshots one process takes at once. With 1,000 boxes paused together
(2026-11-19), 250 in flight finished fastest: 21 boxes per second at 10 s each. Without
a cap the pause requests waited over 20 s for one of the client's 100 connections,
close to its 30 s pool timeout, and the whole batch ran at 9.5 boxes per second."""
_snapshot_slots: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Semaphore
] = weakref.WeakKeyDictionary()
_DEAD_STATUSES = ("ERROR", "TERMINATED", "TIMEOUT")
_NOT_PAUSED = ("RUNNING", "GONE", *_DEAD_STATUSES)
"""Statuses of a box that needs no resume; `GONE` is a 404."""
_PAUSE_SETTLE_SECONDS = 120
"""How long a pause or a resume gets to take effect. With 10,000 boxes paused together
(2026-11-23), the platform paused them in about 28 s at the median."""
_FORK_ATTEMPTS = 3
"""Creates of a box from a memory snapshot before its restore counts as failed."""
_RESUME_RETRY_SECONDS = 600
"""How long a refused resume is asked again: the pause freed the box's memory on its
node, and the node may have no room until other boxes leave."""
_LOST_PAUSE_SECONDS = 30
"""How long a lost network pause answer is looked for: the platform may still be taking
the request that the client gave up on."""
_OUTPUT_TAIL_BYTES = 10 * 1024 * 1024
"""Maximum retained bytes per command output stream."""


BASE_LABELS: list[str] = []


@dataclass
class _SharedClient:
    client: Any
    leases: int = 0


# One `AsyncSandboxClient` per event loop, leased by every live runtime on it. The SDK
# coalesces concurrent creation, pause and resume polls per client into batched
# requests (up to 100 ids each), so sharing a client turns N runtimes' polls into a few
# batch calls. Keyed by loop (not plain process-global) so a client's tasks stay on the
# loop that created it.
_shared_clients: dict[asyncio.AbstractEventLoop, _SharedClient] = {}


def _lease_client() -> Any:
    from prime_sandboxes import AsyncSandboxClient

    loop = asyncio.get_running_loop()
    shared = _shared_clients.get(loop)
    if shared is None:
        shared = _shared_clients[loop] = _SharedClient(AsyncSandboxClient())
    shared.leases += 1
    return shared.client


async def _release_client(client: Any) -> None:
    loop = asyncio.get_running_loop()
    shared = _shared_clients[loop]
    shared.leases -= 1
    if not shared.leases:  # the last lease on this loop closes the client
        del _shared_clients[loop]
        with contextlib.suppress(Exception):
            await client.aclose()


async def _wait_durable(client: Any, checkpoint_id: str) -> Any:
    """Wait for an upload to finish before teardown or a cross-node restore."""
    remaining = float(_CHECKPOINT_DURABLE_SECONDS)
    deadline = time.monotonic() + remaining
    for delay in (0.5, 1.0, None):
        try:
            return await client.wait_for_checkpoint(
                checkpoint_id, timeout_seconds=remaining
            )
        except Exception as error:
            from prime_sandboxes import APIError

            # The SDK retries 502–504, but a 500 on a status read can end the
            # wait while a snapshot is still uploading. Keep retries of the
            # same failed batch together so the SDK can combine them again.
            if (
                delay is not None
                and isinstance(error, APIError)
                and str(error).startswith("HTTP 500:")
                and time.monotonic() + delay < deadline
            ):
                await asyncio.sleep(delay)
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    continue
            raise SandboxError(f"prime checkpoint {checkpoint_id}: {error}") from error


@asynccontextmanager
async def leased_client() -> AsyncIterator[Any]:
    """This event loop's shared client, for calls that belong to no one sandbox, such as
    LAN networks."""
    client = _lease_client()
    try:
        yield client
    finally:
        await _release_client(client)


def set_base_sandbox_labels(labels: list[str]) -> None:
    """Set process-wide base labels attached to every Prime sandbox, extended by each
    runtime's ``PrimeConfig.labels``. Call it in the process that creates the sandboxes
    (a host that spawns worker processes sets it in each one) — e.g. a trainer stamps its run
    name so every sandbox of a run is findable on the platform."""
    global BASE_LABELS
    BASE_LABELS = list(labels)


class PrimeRuntimeInfo(PrimeConfig, BaseRuntimeInfo):
    image_cached: bool | None = None
    """Whether the platform already had the image at create (None until then). False means
    a first-use auto-build ran while this sandbox waited to start."""


class PrimeProcess(RuntimeProcess):
    def __init__(self, process) -> None:
        self._process = process
        self.stdout: AsyncIterator[bytes] = process.stdout
        self.stderr: AsyncIterator[bytes] = process.stderr

    async def write(self, data: bytes) -> None:
        await self._process.write_stdin(data)

    async def wait(self) -> int:
        return await self._process.wait()

    async def poll(self) -> int | None:
        return self._process.returncode

    async def terminate(self) -> None:
        await self._process.terminate()

    async def kill(self) -> None:
        await self._process.kill()


_GANG_MAX_MEMBERS = 12
"""Maximum sandboxes Prime's `/sandbox/gang` schedules together on one node."""
_GANG_MAX_CPU = 48.0
_GANG_MAX_MEMORY_GB = 48.0
_GANG_MAX_DISK_GB = 1000.0
_GANG_MAX_GPUS = 8


def _can_gang(backends: list[PrimeBackend]) -> bool:
    """Whether `backends` fit Prime's gang-scheduling limits (co-located on one node)."""
    if len(backends) < 2 or len(backends) > _GANG_MAX_MEMBERS:
        return False
    gpus = [parse_gpu(backend.config.gpu) for backend in backends]
    if any(backend.config.checkpoint for backend in backends):
        return False
    # Prime allows mixing GPU VMs of one GPU type with CPU-only (gpu_count=0) VMs on a
    # GPU node; reject multiple GPU types or an unspecified type on a GPU-bearing VM.
    gpu_types = {gpu_type for gpu_type, count in gpus if count > 0}
    if len(gpu_types) > 1 or None in gpu_types:
        return False
    if len({backend.config.region for backend in backends}) > 1:
        return False
    return (
        sum(backend.config.cpu for backend in backends) <= _GANG_MAX_CPU
        and sum(backend.config.memory for backend in backends) <= _GANG_MAX_MEMORY_GB
        and sum(backend.config.disk for backend in backends) <= _GANG_MAX_DISK_GB
        and sum(gpu_count for _, gpu_count in gpus) <= _GANG_MAX_GPUS
    )


_HOLD_TTL_SECONDS = 60
_HOLD_RENEW_INTERVAL_SECONDS = 40.0
_HOLD_MAX_DURATION_SECONDS = (
    115.0  # Platform caps a single hold at 120s incl. renewals.
)


def _classify_hold_error(exc: Exception) -> tuple[bool, bool]:
    """Classify a `hold()` error as `(rejected_by_server, disable_for_launch)`.

    `rejected_by_server` is True when a 404/409 response guarantees the platform did
    not activate the hold (so no compensating `release()` is needed).
    `disable_for_launch` is True when subsequent holds on this sandbox launch will
    also fail (endpoint absent, feature disabled, GPU/arm64 unsupported, cap reached).
    """
    status_code = getattr(exc, "status_code", None)
    code = str(getattr(exc, "code", "") or "").lower()
    if status_code is None:
        msg = str(exc)
        if "HTTP 404" in msg:
            status_code = 404
        elif "HTTP 409" in msg:
            status_code = 409
    if status_code == 404:
        return True, True
    if status_code == 409:
        transient_conflict = any(
            token in code for token in ("conflict", "active", "lease")
        )
        return True, not transient_conflict
    return False, False


class PrimeBackend(RuntimeBackend):
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_USER_SWITCHING: ClassVar[bool] = True
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = True
    SUPPORTS_DISK_LIMIT: ClassVar[bool] = True
    SUPPORTS_COMPOSE: ClassVar[bool] = True
    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = True

    def __init__(self, config: PrimeConfig, name: str | None = None) -> None:
        ensure_prime_auth()
        super().__init__(name)
        self.user: str | None = None
        self._workdir_override = config.workdir
        self.config = config.model_copy(update={"workdir": config.workdir or "/app"})
        self.info = PrimeRuntimeInfo(**self.config.model_dump())
        self._client = None
        # A LAN network (id, tags) to join as the sandbox boots: prime-sandboxes joins it
        # once it is running, within `wait_for_creation` on the creating client.
        self.lan: tuple[str, list[str]] | None = None
        # When True, include `network_allowlist=[]` in the sandbox creation request so
        # internal services have no internet egress from boot (including memory restores).
        self.boot_offline: bool = False
        self._applied_egress: dict[str, list[str]] | None = None
        self._egress_lock = asyncio.Lock()
        self._clock_lock = asyncio.Lock()
        self._latest_clock_epoch: float | None = None
        self._freeze_lock = asyncio.Lock()
        self._baseline_pids: list[int] = []
        self._unheld = asyncio.Event()
        """Cleared while a VM time hold (`hold()`) pauses the sandbox."""
        self._unheld.set()
        self._hold_lease_id: str | None = None
        self._hold_started_at: float | None = None
        self._hold_renew_task: asyncio.Task[None] | None = None
        self._hold_disabled: bool = False
        self._fallback_frozen: bool = False
        self._awake = asyncio.Event()
        """Cleared while a memory snapshot stops the box: the platform refuses every
        call into a stopped box, so calls wait for it."""
        self._awake.set()
        self._snapshots = 0
        """Memory snapshots taken of this box. Each one ended the open streams into it."""
        self._network_pauses: set[str] = set()
        """Network checkpoints of this box's pauses: a lost pause answer is a newer one."""

    def bind(self, *, env: Mapping[str, str] | None = None) -> Runtime:
        return super().bind(env=env).with_user(self.user)

    def _create_request(self, scope: str) -> Any:
        from prime_sandboxes import CreateSandboxRequest

        # Map the resources onto prime's API (minutes, split GPU; memory/disk are already
        # GB). gpu_type/region are only sent when set (else provider-chosen).
        gpu_type, gpu_count = parse_gpu(self.config.gpu)
        # prime's idle timeout is in whole minutes; convert from the seconds config surface
        # (raised to the SDK's 1-minute minimum).
        idle_minutes = (
            max(1, math.ceil(self.config.idle_timeout / 60))
            if self.config.idle_timeout is not None
            else None
        )
        options: dict[str, Any] = {
            "cpu_cores": self.config.cpu,
            "memory_gb": self.config.memory,
            "gpu_count": gpu_count,
            "timeout_minutes": -1,
            "idle_timeout_minutes": idle_minutes,
            "gpu_type": gpu_type,
            "region": self.config.region,
        }
        if self.config.mounts:
            options["volumes"] = [
                {"mount_path": target, **mount.model_dump()}
                for target, mount in self.config.mounts.items()
            ]
        memory = bool(self.config.checkpoint and self.config.restore_memory)
        if memory:
            # The box continues the snapshot's own processes: the platform fixes its
            # shape, environment and volumes to the paused box's and refuses others.
            source = {"checkpoint_id": self.config.checkpoint, "restore_memory": True}
            options = {"timeout_minutes": -1, "idle_timeout_minutes": idle_minutes}
        elif self.config.checkpoint:
            source = {"checkpoint_id": self.config.checkpoint}
        else:
            source = {
                "docker_image": self.config.image,
                "disk_size_gb": self.config.disk,
            }
        if self.lan is not None:
            options["lan_network_id"], options["lan_tags"] = self.lan
        if self.boot_offline:
            options["network_allowlist"] = []
        elif memory and self.network_restricted:
            # A memory restore resumes the paused processes immediately, and the platform
            # otherwise inherits the source sandbox's current persisted egress policy,
            # which may have changed after the snapshot (for example, opened during
            # shared scoring). Enforce this config's egress policy from boot before
            # `prepare_execution()` adds this rollout's framework routes.
            if self.config.allow == ["*"]:
                options["network_denylist"] = list(self.config.block)
            else:
                options["network_allowlist"] = list(self.config.allow)
        labels = [*BASE_LABELS, *self.config.labels, scope]
        return CreateSandboxRequest(
            name=self.name,
            labels=list(dict.fromkeys(labels)),
            **({} if memory else {"environment_vars": self.env}),
            **source,
            **{k: v for k, v in options.items() if v is not None},
        )

    @staticmethod
    async def _prepare_creation(backends: list[PrimeBackend], scope: str) -> None:
        from prime_sandboxes import APIError

        # Members of a gang share a client and volume namespace. Each VM keeps
        # its own mounts, but creating the same volume again only yields a 409.
        client = backends[0]._client
        names = (
            mount.name
            for backend in backends
            for mount in backend.config.mounts.values()
        )
        for name in dict.fromkeys(names):
            try:
                await client.volumes.create(name)
            except APIError as error:
                # Another runtime can create the same volume concurrently.
                if not str(error).startswith("HTTP 409:"):
                    raise

        # Volume setup can block. Reserve one slot per VM after it finishes,
        # even when one create_gang request starts the entire group.
        for backend in backends:
            limiter = creation_limiter(
                (backend.config.creates_per_min or 0) / 60, "prime-sandbox", scope
            )
            if limiter is not None:
                await limiter.wait()

    def _record_created(self, sandbox: Any) -> None:
        # The create response says whether the platform already has the image:
        # `pending_image_build_id` set means a first-use auto-build is running and the
        # sandbox stays PENDING until it finishes (`wait_for_creation` gives that phase
        # its own budget, separate from the normal boot attempts).
        self.info.image_cached = sandbox.pending_image_build_id is None
        if not self.info.image_cached:
            logger.warning(
                "Building image %s on the platform for prime runtime %s - the "
                "first use of an image can take ~10 minutes, later runs start "
                "in seconds",
                self.config.image,
                self.info.id,
            )

    async def _prepare_booted(self) -> None:
        # Check `/etc/hosts` directly rather than `getent hosts`: offline VMs
        # (`boot_offline=True`) block DNS to `8.8.8.8`, so an NSS fallback to DNS
        # stalls for 5–20 s on glibc's resolver timeout.
        await self._client.execute_command(
            self.info.id,
            f"mkdir -p {shlex.quote(self.config.workdir)} && "
            'h="$(cat /proc/sys/kernel/hostname)" && '
            '(awk -v h="$h" \'{ sub(/#.*/, ""); for (i = 2; i <= NF; i++) '
            "if ($i == h) { ok = 1; exit } } END { exit !ok }' /etc/hosts 2>/dev/null || "
            'printf "127.0.1.1 %s\\n" "$h" >> /etc/hosts)',
        )
        await validate_runtime_mounts(self.bind(), [])

    async def start(self) -> None:
        from prime_sandboxes import SandboxNotRunningError

        started = time.perf_counter()
        self._client = _lease_client()
        memory = bool(self.config.checkpoint and self.config.restore_memory)
        scope = run_scope()
        try:
            request = self._create_request(scope)
            if memory:
                # A save returns before its snapshot is uploaded: a box on another
                # node restores only a durable one. One that never gets there fails
                # this boot, and the rollout starts over.
                await self._wait_durable(self.config.checkpoint)

            # Capture the id even if the caller is cancelled during the POST,
            # so teardown can delete the sandbox.
            async def create_and_capture_id():
                sandbox = await self._client.create(request)
                self.info.id = sandbox.id
                return sandbox

            attempts = _FORK_ATTEMPTS if memory else 1
            for attempt in range(attempts):
                await self._prepare_creation([self], scope)
                sandbox = await run_shielded(create_and_capture_id())
                self._record_created(sandbox)
                try:
                    await self._client.wait_for_creation(self.info.id, max_attempts=900)
                    break
                except SandboxNotRunningError as error:
                    # A box that continues an old memory snapshot also continues its
                    # idle clock: the platform can end it as idle before it runs.
                    if attempt + 1 == attempts:
                        raise
                    logger.warning(
                        "Prime runtime %s ended before it ran from memory snapshot "
                        "%s; creating it again (attempt %d/%d) - %s",
                        self.info.id,
                        self.config.checkpoint,
                        attempt + 2,
                        attempts,
                        error,
                    )
                    # Teardown deletes only the newest id.
                    with contextlib.suppress(Exception):
                        await self._client.delete(self.info.id)
            logger.debug(
                "Started prime runtime %s in %s image=%s%s",
                self.info.id,
                format_time(time.perf_counter() - started),
                self.config.image,
                f" checkpoint={self.config.checkpoint}"
                if self.config.checkpoint
                else "",
            )
            if memory:
                # The paused box was already prepared; its processes run again.
                return
            await self._prepare_booted()
        except (
            Exception
        ) as e:  # provisioning failure is one rollout's problem, not the eval's
            raise SandboxError(f"prime sandbox provisioning failed: {e}") from e

    @classmethod
    async def start_gang(
        cls,
        backends: list[PrimeBackend],
        *,
        on_ready: Callable[[PrimeBackend], None] | None = None,
    ) -> None:
        """Create and boot `backends` together on one node via Prime gang scheduling."""
        started = time.perf_counter()
        scope = run_scope()
        for backend in backends:
            backend._client = _lease_client()
        client = backends[0]._client
        try:
            requests = [backend._create_request(scope) for backend in backends]
            await cls._prepare_creation(backends, scope)

            # Shielded through the id capture: a cancel that aborts the POST
            # mid-flight leaves the platform creating sandboxes this side never
            # learned the ids of — teardown() then cannot delete them.
            async def create_and_capture_ids():
                sandboxes = await client.create_gang(requests)
                for backend, sandbox in zip(backends, sandboxes, strict=True):
                    backend.info.id = sandbox.id
                return sandboxes

            sandboxes = await run_shielded(create_and_capture_ids())
            for backend, sandbox in zip(backends, sandboxes, strict=True):
                backend._record_created(sandbox)

            # Wait concurrently so each VM checks reachability and joins the LAN as
            # soon as it is running (`wait_for_gang` checks reachability serially and
            # holds all LAN joins until the slowest VM boots). The shared client still
            # coalesces status polls into one batch request, and `private_network`'s
            # exit stack tears down every member if any one fails.
            async def wait_and_prepare(backend: PrimeBackend) -> None:
                await client.wait_for_creation(backend.info.id, max_attempts=900)
                logger.debug(
                    "Started prime runtime %s in %s (gang) image=%s",
                    backend.info.id,
                    format_time(time.perf_counter() - started),
                    backend.config.image,
                )
                await backend._prepare_booted()
                if on_ready is not None:
                    on_ready(backend)

            try:
                async with asyncio.TaskGroup() as group:
                    for backend in backends:
                        group.create_task(wait_and_prepare(backend))
            except ExceptionGroup as failed:
                raise failed.exceptions[0] from failed
        except (
            Exception
        ) as e:  # provisioning failure is one rollout's problem, not the eval's
            raise SandboxError(f"prime sandbox gang provisioning failed: {e}") from e

    async def snapshot(
        self, taken: Callable[[Snapshot], None] | None = None
    ) -> Snapshot:
        [snapshot] = await self.snapshot_network(
            [], None if taken is None else lambda named: taken(named[0])
        )
        return snapshot

    async def snapshot_network(
        self,
        peers: list[PrimeBackend],
        taken: Callable[[list[Snapshot]], None] | None = None,
    ) -> list[Snapshot]:
        """Snapshot this box and its LAN peers in one stop, in the order
        `[self, *peers]`. With peers, the stop is a network pause: the platform pauses
        every member or none, and its network resume brings each one back with its
        LAN routes."""
        # A pause is the platform's memory snapshot: it stops the box, and the resume
        # continues it. The platform uploads the snapshot after the pause. Until it is
        # durable the snapshot is stray: the platform refuses to delete it while this
        # box lives, so the rollout discards it after the box stops.
        members = [self, *peers]
        network = self.lan[0] if peers and self.lan is not None else None
        assert network is not None or not peers

        async def create() -> list[Snapshot]:
            # Release any active VM time hold before pausing for a memory snapshot.
            for member in members:
                if member._hold_lease_id is not None:
                    await member.unfreeze_processes()
            # Shielded as one: a member left paused never runs its rollout again.
            for member in members:
                member._awake.clear()
                member._snapshots += 1
            resume: str | None = None
            try:
                try:
                    if network is None:
                        paused = await self._client.pause(self.info.id)
                        snapshots = [Snapshot(id=paused.checkpoint_id)]
                    else:
                        paused = await self._client.pause_lan_network(network)
                        resume = paused.id
                        self._network_pauses.add(paused.id)
                        ids = {m.sandbox_id: m.checkpoint_id for m in paused.members}
                        snapshots = [Snapshot(id=ids[m.info.id]) for m in members]
                except BaseException:
                    # The platform may have accepted a pause whose answer was lost:
                    # each member must run again. A network pause freezes its members
                    # seconds after it is accepted, so only its checkpoint shows it.
                    with contextlib.suppress(Exception):
                        if (
                            network is not None
                            or (await self._statuses([self]))[0] not in _NOT_PAUSED
                        ):
                            await self._resume(peers, resume)
                    raise
                # Kept whatever comes next: a pause that was not seen to finish can
                # still have made the snapshot.
                self.stray_snapshots.extend(snapshots)
                try:
                    if taken is not None:
                        taken(snapshots)
                    if network is None:
                        await self._client.wait_for_pause(
                            self.info.id, timeout_seconds=_PAUSE_SETTLE_SECONDS
                        )
                    else:
                        await self._wait_network_pause(network, paused.id)
                finally:
                    # The pause was accepted, so every member stops or has stopped.
                    # Each must run again also when the wait for it failed.
                    await self._resume(peers, resume)
            finally:
                for member in members:
                    member._awake.set()
            return snapshots

        try:
            return await run_shielded(create())
        except Exception as e:
            raise SandboxError(f"prime checkpoint failed: {e}") from e

    async def _wait_network_pause(self, network: str, checkpoint_id: str) -> None:
        deadline = time.monotonic() + _PAUSE_SETTLE_SECONDS
        while True:
            paused = await self._client.get_lan_network_checkpoint(
                network, checkpoint_id
            )
            if paused.status == "FAILED":
                errors = [m.error for m in paused.members if m.error]
                raise SandboxError(f"network {network} pause failed: {errors}")
            if paused.status != "PENDING":
                return
            if time.monotonic() > deadline:
                raise SandboxError(
                    f"network {network} did not pause in {_PAUSE_SETTLE_SECONDS}s"
                )
            await asyncio.sleep(1)

    async def _statuses(self, members: list[PrimeBackend]) -> list[str]:
        """Each member's status: `GONE` for a 404, `UNKNOWN` for another failed
        lookup."""

        async def status(member: PrimeBackend) -> str:
            try:
                return (await self._client.get(member.info.id)).status
            except Exception as e:  # noqa: BLE001 - decides only the resume
                if "HTTP 404" in str(e) or "not found" in str(e).lower():
                    return "GONE"
                return "UNKNOWN"

        return list(await asyncio.gather(*(status(member) for member in members)))

    @asynccontextmanager
    async def snapshot_pace(self, vms: int = 1) -> AsyncIterator[None]:
        limiter = creation_limiter(
            (self.config.snapshots_per_min or 0) / 60, "prime-snapshot", run_scope()
        )
        if limiter is not None:
            for _ in range(vms):
                async with limiter:
                    pass
        loop = asyncio.get_running_loop()
        slots = _snapshot_slots.get(loop)
        if slots is None:
            slots = _snapshot_slots[loop] = asyncio.Semaphore(_SNAPSHOTS_IN_FLIGHT)
        async with slots:
            yield

    async def _resume(
        self, peers: list[PrimeBackend], network_checkpoint: str | None
    ) -> None:
        """Resume the paused box, and its peers from their network pause. The pause
        freed their memory on their nodes, which other boxes may have taken: the
        platform then refuses a resume until there is room again, so ask until every
        one runs or `_RESUME_RETRY_SECONDS` passed. A network resume that is refused
        for one member still resumes the others."""
        members = [self, *peers]
        deadline = time.monotonic() + _RESUME_RETRY_SECONDS
        lost_deadline = time.monotonic() + _LOST_PAUSE_SECONDS
        delay = 1.0
        while True:
            try:
                if peers:
                    assert self.lan is not None
                    network = self.lan[0]
                    if network_checkpoint is None:
                        # The pause's answer was lost: it is the newest, unless that
                        # is an earlier pause of this box.
                        latest = await self._client.list_lan_network_checkpoints(
                            network
                        )
                        if not latest or latest[0].id in self._network_pauses:
                            if time.monotonic() > lost_deadline:
                                return
                            raise SandboxError(f"no new pause of network {network} yet")
                        network_checkpoint = latest[0].id
                        self._network_pauses.add(network_checkpoint)
                        self.stray_snapshots.extend(
                            Snapshot(id=m.checkpoint_id) for m in latest[0].members
                        )
                    # The members of a pending pause may still freeze: resume after.
                    while (
                        await self._client.get_lan_network_checkpoint(
                            network, network_checkpoint
                        )
                    ).status == "PENDING":
                        if time.monotonic() > deadline:
                            raise SandboxError(f"network {network} did not pause")
                        await asyncio.sleep(1)
                # An earlier request may have taken effect after it was given up on.
                # A member that died or is gone is left as it is.
                statuses = await self._statuses(members)
                if "UNKNOWN" in statuses:
                    raise SandboxError("a member's status lookup failed")
                paused = [
                    member
                    for member, status in zip(members, statuses)
                    if status not in _NOT_PAUSED
                ]
                if not paused:
                    return
                if not peers:
                    await self._client.resume(self.info.id)
                else:
                    assert network_checkpoint is not None
                    await self._client.resume_lan_network(network, network_checkpoint)
                await asyncio.gather(
                    *(
                        self._client.wait_for_resume(
                            member.info.id, timeout_seconds=_PAUSE_SETTLE_SECONDS
                        )
                        for member in paused
                    )
                )
                return
            except Exception as e:
                if time.monotonic() > deadline:
                    raise SandboxError(
                        f"prime sandbox {self.info.id} did not resume after its "
                        f"memory snapshot: {e}"
                    ) from e
                logger.warning(
                    "prime: sandbox %s did not resume, asking again in %.0fs: %s",
                    self.info.id,
                    delay,
                    e,
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15)

    def _stopped_by_snapshot(self, error: Exception) -> bool:
        """Whether a call failed because a memory snapshot had stopped the box: the
        call is safe to repeat once the box runs again."""
        return not self._awake.is_set() or "sandbox is paused" in str(error).lower()

    async def _wait_durable(self, checkpoint_id: str) -> Any:
        """The checkpoint once it is DURABLE, the only state a box on another node can
        restore from."""
        return await _wait_durable(self._client, checkpoint_id)

    @classmethod
    async def wait_restorable(cls, snapshot: Snapshot) -> None:
        async with leased_client() as client:
            await _wait_durable(client, snapshot.id)

    async def wait_snapshot(self, snapshot: Snapshot) -> int | None:
        started = time.monotonic()
        durable = await self._wait_durable(snapshot.id)
        self.stray_snapshots.remove(snapshot)
        logger.debug(
            "prime: checkpoint %s durable after %.1fs on sandbox %s",
            snapshot.id,
            time.monotonic() - started,
            self.info.id,
        )
        return durable.stored_bytes

    @classmethod
    async def discard(cls, snapshots: list[Snapshot]) -> list[str]:
        # The platform refuses only the newest checkpoint of a running box (the parent
        # of its live state); older ones go while it runs, their data kept as long as a
        # newer one needs it. Usually called after teardown released `_client`.
        deleted = []
        async with leased_client() as client:
            for snapshot in snapshots:
                removed = False
                try:
                    # Retry transient 5xx/transport errors; leave HTTP 409 unretried
                    # because callers intentionally call discard while a box is still
                    # running (which refuses the active tip with 409) and retry later.
                    async for attempt in retrying(
                        on=Exception,
                        retries=2,
                        label=f"delete prime checkpoint {snapshot.id}",
                    ):
                        with attempt:
                            try:
                                await client.delete_checkpoint(snapshot.id)
                                removed = True
                            except Exception as e:
                                message = str(e)
                                if "HTTP 404" in message:
                                    # Already gone: an owner that asks again must not ask forever.
                                    removed = True
                                    break
                                if "HTTP 409" in message or "HTTP 400" in message:
                                    logger.warning(
                                        "prime: failed to delete checkpoint %s: %s",
                                        snapshot.id,
                                        e,
                                    )
                                    break
                                raise
                except Exception as e:  # noqa: BLE001 - provider cleanup is best-effort
                    logger.warning(
                        "prime: failed to delete checkpoint %s: %s", snapshot.id, e
                    )
                if removed:
                    deleted.append(snapshot.id)
        return deleted

    @classmethod
    def restore_config(cls, config: PrimeConfig, snapshot: Snapshot) -> PrimeConfig:
        return config.model_copy(
            update={"checkpoint": snapshot.id, "restore_memory": True}
        )

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        """Apply the host policy, or `network`, after setup and wait until the platform
        enforces it."""
        if not self.network_restricted:
            return
        config = network or self.config
        try:
            if routes is None:
                policy = {"allow": ["*"]}
            else:
                hosts = list(
                    dict.fromkeys(
                        h for h in (urlsplit(route).hostname for route in routes) if h
                    )
                )
                if config.allow == ["*"]:
                    policy = {"deny": list(config.block)}
                else:
                    entries = list(dict.fromkeys([*hosts, *config.allow]))
                    validate_egress_lists(entries, None)
                    policy = {"allow": entries} if entries else {"deny": ["*"]}
            async with self._egress_lock:
                if policy == self._applied_egress:
                    return
                was_initial = self._applied_egress is None
                self._applied_egress = None
                if policy == {"deny": ["*"]} and self.boot_offline and was_initial:
                    # Booted with `network_allowlist=[]` (deny-all); confirm the platform has
                    # finished applying that initial policy instead of bumping its generation.
                    status = await self._client.get_network(self.info.id)
                    current = status.policy
                    if (
                        current.allowlist != []
                        or current.denylist is not None
                        or current.rules
                    ):
                        status = await self._client.set_network(self.info.id, **policy)
                else:
                    status = await self._client.set_network(self.info.id, **policy)
                try:
                    async with asyncio.timeout(60):
                        delay = 0.1
                        while not status.applied:
                            await asyncio.sleep(delay)
                            delay = min(delay * 2, 3)
                            status = await self._client.get_network(self.info.id)
                except TimeoutError as e:
                    raise SandboxError(
                        "prime egress policy was not applied within 60s on sandbox "
                        f"{self.info.id}; refusing to start the agent unrestricted"
                    ) from e
                self._applied_egress = policy
        except SandboxError:
            raise
        except Exception as e:
            raise SandboxError(f"prime egress policy failed: {e}") from e
        logger.debug(
            "Applied egress policy to prime runtime %s allow=%s block=%s",
            self.info.id,
            policy.get("allow"),
            policy.get("deny"),
        )

    async def sync_clock(self, epoch_seconds: float) -> bool:
        """Synchronize the Prime microVM guest clock (`CLOCK_REALTIME`) to `epoch_seconds`.

        Waits for any active VM pause or time hold to end, then applies `epoch_seconds`
        via root `clock_settime` (with `date -u -s` fallback). Serialized with a
        monotonic high-water mark so concurrent advances never step backwards.
        """
        if self.stopped or not self.info.id or self._client is None:
            return False
        target = float(epoch_seconds)
        if not math.isfinite(target) or target < 0.0:
            return False
        async with self._clock_lock:
            if (
                self._latest_clock_epoch is not None
                and target < self._latest_clock_epoch
            ):
                return True
            await self._awake.wait()
            await self._unheld.wait()
            if self.stopped or not self.info.id or self._client is None:
                return False
            try:
                epoch_str = f"{target:.6f}"
                epoch_int = int(target)
                cmd = (
                    "if command -v python3 >/dev/null 2>&1; then "
                    "python3 -c 'import time; "
                    f"time.clock_settime(time.CLOCK_REALTIME, {epoch_str})'; "
                    f"else date -u -s '@{epoch_str}' >/dev/null 2>&1 "
                    f"|| date -u -s '@{epoch_int}'; fi"
                )
                res = await self._client.execute_command(
                    self.info.id, cmd, user="root", timeout=15
                )
                if getattr(res, "exit_code", 1) != 0:
                    return False
            except Exception as e:  # noqa: BLE001 - clock sync is best-effort
                logger.warning(
                    "Failed to sync clock on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return False
            self._latest_clock_epoch = target
            return True

    async def _run_fallback_freeze(
        self, action: str, exclude_pids: Sequence[int] | None = None
    ) -> dict[str, Any]:
        """Fallback in-guest cgroup v2 / SIGSTOP helper for older `prime-sandboxes` SDKs."""
        payload = json.dumps(
            {
                "action": action,
                "cgroup": "prime_freeze",
                "exclude_pids": list(exclude_pids or ()),
                "exclude_comms": ["init", "sandboxd", "sshd", "frpc"],
            }
        )
        script = (
            "import json,os,signal,sys,time\n"
            "cfg=json.loads(sys.argv[1]);act=cfg['action'];cg=cfg['cgroup']\n"
            "ex_p=set(int(x) for x in cfg['exclude_pids']);ex_c=set(cfg['exclude_comms'])\n"
            "procs={}\n"
            "for n in os.listdir('/proc'):\n"
            " if not n.isdigit():continue\n"
            " p=int(n)\n"
            " try:\n"
            "  st=open(f'/proc/{p}/stat').read();l=st.find('(');r=st.rfind(')')\n"
            "  comm=st[l+1:r];rs=st[r+2:].split();cmd=open(f'/proc/{p}/cmdline','rb').read().replace(b'\\0',b' ').decode('utf-8','replace').strip()\n"
            " except OSError:continue\n"
            " if p==2 or int(rs[1])==2 or not cmd or rs[0]=='Z':continue\n"
            " procs[p]=(comm,int(rs[1]),rs[19],cmd)\n"
            "if act=='snapshot_pids':\n"
            " print(json.dumps({'pids':sorted(p for p in procs if p!=os.getpid())}));sys.exit(0)\n"
            "prot={1,os.getpid()}|ex_p\n"
            "r_pids=set()\n"
            "for p,(c,pp,_,cmd) in procs.items():\n"
            " if c in ex_c or '/tmp/vf-relay' in cmd:prot.add(p)\n"
            " if '/tmp/vf-relay' in cmd:r_pids.add(p)\n"
            "if r_pids:\n"
            " def inodes(pid):\n"
            "  s=set()\n"
            "  try:\n"
            "   for fd in os.listdir(f'/proc/{pid}/fd'):\n"
            "    try:\n"
            "     t=os.readlink(f'/proc/{pid}/fd/{fd}')\n"
            "     if t.startswith('socket:[') and t.endswith(']'):s.add(t[8:-1])\n"
            "    except OSError:pass\n"
            "  except OSError:pass\n"
            "  return s\n"
            " ri=set().union(*(inodes(p) for p in r_pids))\n"
            " rows=[];lp=set()\n"
            " for fn in ('/proc/net/tcp','/proc/net/tcp6'):\n"
            "  try:\n"
            "   for ln in open(fn).readlines()[1:]:\n"
            "    ps=ln.split()\n"
            "    if len(ps)<10:continue\n"
            "    la,lpt=ps[1].split(':',1);ra,rpt=ps[2].split(':',1);s_=ps[3].upper();ino=ps[9]\n"
            "    rows.append((ra.upper(),rpt.upper(),s_,ino))\n"
            "    if s_=='0A' and ino in ri:lp.add(lpt.upper())\n"
            "  except OSError:pass\n"
            " lb={'0100007F','00000000000000000000000001000000','0000000000000000FFFF00000100007F'}\n"
            " ei={ino for ra,rpt,s_,ino in rows if s_=='01' and rpt in lp and ra in lb}\n"
            " for p in procs:\n"
            "  if p not in r_pids and (inodes(p)&ei):prot.add(p)\n"
            "for p in list(prot):\n"
            " cur=p;seen=set()\n"
            " while cur in procs and cur not in seen:\n"
            "  seen.add(cur);pp=procs[cur][1]\n"
            "  if pp<=1:break\n"
            "  prot.add(pp);cur=pp\n"
            "cands=sorted(p for p in procs if p not in prot)\n"
            "cgd=f'/sys/fs/cgroup/{cg}';ff=f'{cgd}/cgroup.freeze';pf=f'{cgd}/cgroup.procs'\n"
            "use_cg=os.path.isfile('/sys/fs/cgroup/cgroup.controllers')\n"
            "if use_cg:\n"
            " try:os.makedirs(cgd,exist_ok=True)\n"
            " except OSError:use_cg=False\n"
            " use_cg=use_cg and os.path.exists(ff)\n"
            "if use_cg:\n"
            " if act=='freeze':\n"
            "  if not cands:print(json.dumps({'frozen':False,'process_count':0}));sys.exit(0)\n"
            "  for p in cands:\n"
            "   try:open(pf,'a').write(f'{p}\\n')\n"
            "   except OSError:pass\n"
            "  open(ff,'w').write('1\\n');print(json.dumps({'frozen':True,'process_count':len(cands)}))\n"
            " elif act=='unfreeze':\n"
            "  live=[int(x) for x in open(pf).read().split() if x.isdigit()] if os.path.exists(pf) else []\n"
            "  try:open(ff,'w').write('0\\n')\n"
            "  except OSError:pass\n"
            "  for p in live:\n"
            "   try:open('/sys/fs/cgroup/cgroup.procs','a').write(f'{p}\\n')\n"
            "   except OSError:pass\n"
            "  print(json.dumps({'frozen':False,'process_count':len(live)}))\n"
            " else:\n"
            "  fr=open(ff).read().strip()=='1' if os.path.exists(ff) else False\n"
            "  print(json.dumps({'frozen':fr,'process_count':len(cands)}))\n"
            "else:\n"
            " sp=f'/tmp/.prime-freeze-{cg}.json'\n"
            " if act=='freeze':\n"
            "  st=[]\n"
            "  for p in cands:\n"
            "   try:os.kill(p,signal.SIGSTOP);st.append([p,procs[p][2]])\n"
            "   except OSError:pass\n"
            "  if st:json.dump(st,open(sp,'w'))\n"
            "  print(json.dumps({'frozen':bool(st),'process_count':len(st)}))\n"
            " elif act=='unfreeze':\n"
            "  n=0\n"
            "  if os.path.exists(sp):\n"
            "   for p,s_ in json.load(open(sp)):\n"
            "    if p in procs and procs[p][2]==s_:\n"
            "     try:os.kill(p,signal.SIGCONT);n+=1\n"
            "     except OSError:pass\n"
            "   try:os.remove(sp)\n"
            "   except OSError:pass\n"
            "  print(json.dumps({'frozen':False,'process_count':n}))\n"
            " else:print(json.dumps({'frozen':os.path.exists(sp),'process_count':len(cands)}))\n"
        )
        cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(payload)}"
        res = await self._client.execute_command(
            self.info.id, cmd, user="root", timeout=15
        )
        if getattr(res, "exit_code", 1) != 0:
            return {}
        lines = [
            line.strip()
            for line in (getattr(res, "stdout", "") or "").splitlines()
            if line.strip()
        ]
        if not lines:
            return {}
        return json.loads(lines[-1])

    def _merged_exclude_pids(
        self, exclude_pids: Sequence[int] | None = None
    ) -> list[int]:
        merged = list(self._baseline_pids)
        if exclude_pids:
            seen = set(merged)
            for pid in exclude_pids:
                if pid not in seen:
                    seen.add(pid)
                    merged.append(pid)
        return merged

    async def _cancel_hold_renew(self) -> None:
        task, self._hold_renew_task = self._hold_renew_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _renew_hold_loop(self, lease_id: str) -> None:
        """Renew an active VM hold before its TTL expires, up to the platform 120s cap."""
        while (
            self._hold_lease_id == lease_id
            and not self.stopped
            and self.info.id
            and self._client is not None
        ):
            await asyncio.sleep(_HOLD_RENEW_INTERVAL_SECONDS)
            if (
                self._hold_lease_id != lease_id
                or self.stopped
                or not self.info.id
                or self._client is None
            ):
                return
            started = self._hold_started_at or time.monotonic()
            elapsed = time.monotonic() - started
            remaining = _HOLD_MAX_DURATION_SECONDS - elapsed
            if remaining <= 1.0:
                return
            ttl = max(1, min(_HOLD_TTL_SECONDS, math.ceil(remaining)))
            hold_fn = getattr(self._client, "hold", None)
            if not callable(hold_fn):
                return
            try:
                res = await hold_fn(self.info.id, ttl_seconds=ttl, lease_id=lease_id)
                if not getattr(res, "held", False):
                    return
            except Exception as e:  # noqa: BLE001 - renewal is best-effort
                rejected, disable = _classify_hold_error(e)
                if disable:
                    self._hold_disabled = True
                log_fn = logger.debug if rejected else logger.warning
                log_fn(
                    "Failed to renew VM hold on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return

    async def _release_hold_locked(self) -> bool:
        """Release the active VM hold lease (caller holds `self._freeze_lock`)."""
        await self._cancel_hold_renew()
        lease_id = self._hold_lease_id
        self._hold_lease_id = None
        self._hold_started_at = None
        try:
            if (
                lease_id is None
                or self.stopped
                or not self.info.id
                or self._client is None
            ):
                return True
            release_fn = getattr(self._client, "release", None)
            if not callable(release_fn):
                return False
            await release_fn(self.info.id, lease_id)
            return True
        except Exception as e:  # noqa: BLE001 - release is best-effort
            logger.warning(
                "Failed to release VM hold on prime sandbox %s: %s",
                self.info.id,
                e,
            )
            return False
        finally:
            self._unheld.set()

    async def snapshot_process_ids(self) -> list[int]:
        """Record and return baseline user PIDs inside the sandbox before agent run."""
        if self.stopped or not self.info.id or self._client is None:
            return []
        await self._awake.wait()
        await self._unheld.wait()
        async with self._freeze_lock:
            await self._awake.wait()
            if (
                self.stopped
                or not self.info.id
                or self._client is None
                or self._hold_lease_id is not None
            ):
                return []
            try:
                data = await self._run_fallback_freeze("snapshot_pids")
                pids = [int(p) for p in data.get("pids", ())]
            except Exception as e:  # noqa: BLE001 - best-effort baseline snapshot
                logger.warning(
                    "Failed to snapshot process IDs on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return []
            self._baseline_pids = pids
            return list(pids)

    async def freeze_processes(
        self, *, exclude_pids: Sequence[int] | None = None
    ) -> int:
        """Freeze the Prime microVM sandbox while waiting on an LLM call.

        Prefers the platform VM time-hold API (`AsyncSandboxClient.hold()`), which
        pauses the entire VM and its guest clocks in place without executing commands
        inside the guest. Falls back to in-guest cgroup v2 / SIGSTOP process freezing
        when `hold()` is unavailable or rejected (404/409: rollout pending, GPU/arm64,
        feature disabled, or launch hold cap reached).
        """
        if self.stopped or not self.info.id or self._client is None:
            return 0
        excluded = self._merged_exclude_pids(exclude_pids)
        async with self._freeze_lock:
            await self._awake.wait()
            if self.stopped or not self.info.id or self._client is None:
                return 0
            if self._hold_lease_id is not None:
                return 1
            hold_fn = getattr(self._client, "hold", None)
            if callable(hold_fn) and not self._hold_disabled:
                lease_id = str(uuid.uuid4())
                # Record lease before awaiting so a lost reply or mid-flight cancel
                # can still idempotently release the hold on the platform.
                self._hold_lease_id = lease_id
                self._hold_started_at = time.monotonic()
                self._unheld.clear()
                try:
                    res = await hold_fn(
                        self.info.id,
                        ttl_seconds=_HOLD_TTL_SECONDS,
                        lease_id=lease_id,
                    )
                except asyncio.CancelledError:
                    await run_shielded(self._release_hold_locked())
                    raise
                except Exception as e:  # noqa: BLE001 - fall back to in-guest freeze
                    rejected, disable = _classify_hold_error(e)
                    if disable:
                        self._hold_disabled = True
                    if rejected:
                        self._hold_lease_id = None
                        self._hold_started_at = None
                        self._unheld.set()
                        logger.info(
                            "VM hold unavailable on prime sandbox %s (%s); "
                            "falling back to in-guest freeze",
                            self.info.id,
                            getattr(e, "code", None) or e,
                        )
                    else:
                        logger.warning(
                            "VM hold failed on prime sandbox %s (%s); "
                            "releasing lease and falling back to in-guest freeze",
                            self.info.id,
                            e,
                        )
                        await run_shielded(self._release_hold_locked())
                else:
                    if getattr(res, "held", False):
                        self._hold_renew_task = asyncio.create_task(
                            self._renew_hold_loop(lease_id)
                        )
                        return 1
                    self._hold_lease_id = None
                    self._hold_started_at = None
                    self._unheld.set()
            try:
                data = await self._run_fallback_freeze("freeze", excluded)
                frozen = bool(data.get("frozen"))
                self._fallback_frozen = frozen
                return int(data.get("process_count", 0)) if frozen else 0
            except Exception as e:  # noqa: BLE001 - freeze is best-effort
                logger.warning(
                    "Failed to freeze processes on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return 0

    async def unfreeze_processes(self) -> bool:
        """Resume the Prime microVM sandbox (release VM hold or unfreeze in-guest)."""
        if self.stopped or not self.info.id or self._client is None:
            await self._cancel_hold_renew()
            self._hold_lease_id = None
            self._hold_started_at = None
            self._fallback_frozen = False
            self._unheld.set()
            return False
        async with self._freeze_lock:
            await self._awake.wait()
            if self.stopped or not self.info.id or self._client is None:
                await self._cancel_hold_renew()
                self._hold_lease_id = None
                self._hold_started_at = None
                self._fallback_frozen = False
                self._unheld.set()
                return False
            if self._hold_lease_id is not None:
                return await self._release_hold_locked()
            if not self._fallback_frozen:
                return True
            self._fallback_frozen = False
            try:
                await self._run_fallback_freeze("unfreeze")
                return True
            except Exception as e:  # noqa: BLE001 - unfreeze is best-effort
                logger.warning(
                    "Failed to unfreeze processes on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return False

    async def count_background_processes(
        self, *, exclude_pids: Sequence[int] | None = None
    ) -> int:
        """Return count of live non-protected background processes in the sandbox."""
        if self.stopped or not self.info.id or self._client is None:
            return 0
        excluded = self._merged_exclude_pids(exclude_pids)
        await self._awake.wait()
        await self._unheld.wait()
        async with self._freeze_lock:
            await self._awake.wait()
            if (
                self.stopped
                or not self.info.id
                or self._client is None
                or self._hold_lease_id is not None
            ):
                return 0
            try:
                data = await self._run_fallback_freeze("status", excluded)
                return int(data.get("process_count", 0))
            except Exception as e:  # noqa: BLE001 - status check is best-effort
                logger.warning(
                    "Failed to check background processes on prime sandbox %s: %s",
                    self.info.id,
                    e,
                )
                return 0

    async def run(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        program: Program | None = None,
    ) -> ProgramResult:
        await self._awake.wait()
        try:
            # Command sessions survive task cleanup of shared scratch directories.
            # Close stdin explicitly: the live-process API keeps it open by default.
            process = await self._client.open_process(
                self.info.id,
                "exec "
                + shlex.join(["sh", "-c", 'exec "$@" < /dev/null', "sh", *argv]),
                working_dir=self.config.workdir,
                env=runtime.process_env(env),
                user=runtime.user,
            )
        except (
            Exception
        ) as e:  # a sandbox/API failure is one rollout's problem, not the eval's
            raise SandboxError(f"prime exec failed: {e}") from e
        if program is not None:
            program.job = {"session": process.session_uuid}
        try:
            return await self._collect(process)
        finally:
            if program is not None:
                program.job = None

    async def attach(
        self,
        runtime: Runtime,
        job: dict[str, Any],
        *,
        program: Program | None = None,
    ) -> ProgramResult:
        while True:
            await self._awake.wait()
            snapshots = self._snapshots
            try:
                # The session and its process came with the snapshot; only the box is
                # new.
                process = await self._client.attach_process(
                    self.info.id, job["session"]
                )
                break
            except Exception as e:
                # The running harness can take a snapshot while this attaches. Only a
                # new snapshot is waited out: a box that stays paused fails here.
                if snapshots == self._snapshots:
                    raise SandboxError(f"prime attach failed: {e}") from e
        if program is not None:
            program.job = dict(job)
        try:
            return await self._collect(process)
        finally:
            if program is not None:
                program.job = None

    async def _collect(self, process: Any) -> ProgramResult:
        """Wait for `process` and keep the tail of each output stream. A memory
        snapshot stops the box, which ends the stream but not the process: attach to
        it again when the box runs."""

        async def collect(stream: AsyncIterator[bytes], tail: bytearray) -> None:
            async for chunk in stream:
                tail.extend(chunk[-_OUTPUT_TAIL_BYTES:])
                del tail[:-_OUTPUT_TAIL_BYTES]

        stdout, stderr = bytearray(), bytearray()
        try:
            while True:
                snapshots = self._snapshots
                try:
                    *_, exit_code = await asyncio.gather(
                        collect(process.stdout, stdout),
                        collect(process.stderr, stderr),
                        process.wait(),
                    )
                    break
                except Exception as e:
                    if snapshots == self._snapshots and not self._stopped_by_snapshot(
                        e
                    ):
                        raise
                    session = process.session_uuid
                    # A close would signal the process; a detach only drops the stream.
                    await run_shielded(process.detach())
                    await self._awake.wait()
                    process = await self._client.attach_process(self.info.id, session)
                    # The new stream replays the output sandboxd kept from the start.
                    stdout.clear()
                    stderr.clear()
        except (
            Exception
        ) as e:  # a sandbox/API failure is one rollout's problem, not the eval's
            raise SandboxError(f"prime exec failed: {e}") from e
        finally:
            # Closing signals and reaps a running process, then releases its stream.
            await run_shielded(process.aclose())
        return ProgramResult(
            exit_code=exit_code,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        try:
            process = await self._client.open_process(
                self.info.id,
                shlex.join(argv),
                working_dir=self.config.workdir,
                env=runtime.process_env(env),
                user=runtime.user,
            )
        except Exception as e:
            raise SandboxError(f"prime streaming process failed to start: {e}") from e
        return PrimeProcess(process)

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        await self._awake.wait()
        # A server-owned job runs without a client stream for its whole life.
        command = f"exec {shlex.join(argv)} > {shlex.quote(log)} 2>&1 < /dev/null"
        try:
            await self._client.start_background_job(
                self.info.id,
                command,
                working_dir=self.config.workdir,
                env=runtime.process_env(env),
                user=runtime.user,
            )
        except Exception as e:
            raise SandboxError(f"prime background launch failed: {e}") from e

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        await self._awake.wait()
        # The file API acts as the default user; a user view reads through exec.
        if max_bytes is not None or runtime.user is not None:
            reader = "cat" if max_bytes is None else f"head -c {max_bytes}"
            try:
                # Stream binary output and bound the source read and host buffer independently.
                process = await self._client.open_process(
                    self.info.id,
                    f"{reader} -- {shlex.quote(path)}",
                    working_dir=self.config.workdir,
                    env=runtime.process_env({}),
                    user=runtime.user,
                )
                async with contextlib.aclosing(process):
                    with io.BytesIO() as data:
                        async for chunk in process.stdout:
                            if (
                                max_bytes is not None
                                and data.tell() + len(chunk) > max_bytes
                            ):
                                raise SandboxError(
                                    "read stream exceeded its byte limit"
                                )
                            data.write(chunk)
                        stderr = b""
                        async for chunk in process.stderr:
                            stderr = (stderr + chunk)[-500:]
                        if await process.wait():
                            raise SandboxError(stderr.decode(errors="replace").strip())
                        return data.getvalue()
            except Exception as exc:
                raise SandboxError(f"read {path!r}: {exc}") from exc
        # The temporary file is removed on every exit, and its byte read stays off the event loop.
        target = (
            path
            if path.startswith("/")
            else f"{self.config.workdir.rstrip('/')}/{path}"
        )
        from prime_sandboxes import (
            SandboxFileNotFoundError,
            SandboxNotRunningError,
            UnauthorizedError,
        )

        permanent = (
            SandboxError,
            SandboxFileNotFoundError,
            SandboxNotRunningError,
            UnauthorizedError,
        )
        try:
            async for attempt in retrying(
                on=Exception,
                give_up=permanent,
                retries=2,
                label=f"prime read {path!r}",
            ):
                with attempt:
                    try:
                        with tempfile.TemporaryDirectory() as directory:
                            download = Path(directory) / "download"
                            await self._client.download_file(
                                self.info.id, target, str(download)
                            )
                            return await asyncio.to_thread(download.read_bytes)
                    except Exception as e:
                        if "HTTP 404" in str(e) or "HTTP 400" in str(e):
                            raise SandboxError(f"read {path!r}: {e}") from e
                        raise
        except SandboxError:
            raise
        except Exception as e:
            raise SandboxError(f"read {path!r}: {e}") from e

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        await self._awake.wait()
        # The gateway creates missing parents and uploads binary data without command-line
        # limits. Resolve relative paths here because uploads do not use this runtime's workdir.
        target = (
            path
            if path.startswith("/")
            else f"{self.config.workdir.rstrip('/')}/{path}"
        )
        if runtime.user is None:
            from prime_sandboxes import (
                SandboxDiskFullError,
                SandboxNotRunningError,
                UnauthorizedError,
            )

            permanent = (
                SandboxError,
                SandboxDiskFullError,
                SandboxNotRunningError,
                UnauthorizedError,
            )
            try:
                async for attempt in retrying(
                    on=Exception,
                    give_up=permanent,
                    retries=2,
                    label=f"prime write {path!r}",
                ):
                    with attempt:
                        try:
                            await self._client.upload_bytes(
                                self.info.id,
                                target,
                                data,
                                filename=PurePosixPath(target).name,
                            )
                        except Exception as e:
                            if "HTTP 400" in str(e) or "HTTP 404" in str(e):
                                raise SandboxError(f"write {path!r}: {e}") from e
                            raise
            except SandboxError:
                raise
            except Exception as e:
                raise SandboxError(f"write {path!r}: {e}") from e
            return
        # Uploads act as the default user: stage the bytes, then copy them in as the user.
        root = runtime.with_user(None)
        staged = f"/tmp/runtime-write-{uuid.uuid4().hex}"
        try:
            await root.write(staged, data)
            await root.run(["chmod", "644", staged], {})
            copy = 'mkdir -p "$(dirname "$1")" && cat -- "$2" > "$1"'
            result = await runtime.run(["sh", "-c", copy, "sh", target, staged], {})
        finally:
            await root.run(["rm", "-f", staged], {})
        if result.exit_code != 0:
            raise SandboxError(f"write {path!r}: {result.stderr.strip()[-500:]}")

    def cleanup(self) -> None:
        # Synchronous atexit backstop (the async client can't run once the loop is gone): delete
        # the sandbox via the sync client, so the costly resource isn't left to its max-lifetime.
        # Idempotent — the async `stop` deletes it on the normal path, a second delete 404s.
        if self.info.id is not None:
            from prime_sandboxes import SandboxClient
            from prime_sandboxes.core import APIClient

            client = SandboxClient(APIClient())
            with contextlib.suppress(Exception):
                client.delete(self.info.id)

    async def teardown(self) -> None:
        # Best-effort, idempotent teardown: delete the sandbox (the costly resource). Runs via
        # `stop`, shielded from cancellation, so it fires on success, error, and Ctrl-C.
        await self._cancel_hold_renew()
        self._hold_lease_id = None
        self._hold_started_at = None
        self._fallback_frozen = False
        self._unheld.set()
        client, self._client = self._client, None  # `_client` is the idempotency guard
        if client is None:
            return
        try:
            try:
                if self.info.id is not None:  # keep info.id available after teardown
                    async for attempt in retrying(
                        on=Exception,
                        retries=2,
                        label=f"delete prime runtime {self.info.id}",
                    ):
                        with attempt:
                            try:
                                await client.delete(self.info.id)
                            except Exception as e:
                                if "HTTP 404" in str(e):
                                    break
                                raise
            except Exception as e:  # noqa: BLE001 - provider teardown is best-effort
                logger.warning(
                    "Failed to delete prime runtime %s - %s: %s",
                    self.info.id,
                    type(e).__name__,
                    e,
                )
        finally:
            await _release_client(client)

    async def verify_stopped(self) -> None:
        from prime_sandboxes.core import APIError

        if not self.stopped or self.info.borrowed:
            raise SandboxError(
                "cannot confirm termination of a live or borrowed sandbox"
            )
        if self.info.id is None:
            return
        try:
            async with asyncio.timeout(60), leased_client() as client:
                delay = 0.2
                while True:
                    try:
                        sandbox = await client.get(self.info.id)
                    except APIError as error:
                        if str(error).startswith("HTTP 404"):
                            return
                        raise
                    if (
                        sandbox.status in {"TERMINATED", "TIMEOUT"}
                        and sandbox.terminated_at is not None
                    ):
                        return
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 3)
        except Exception as error:
            raise SandboxError("could not confirm Prime sandbox termination") from error
