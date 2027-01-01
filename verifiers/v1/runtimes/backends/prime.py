"""Remote Prime VM sandbox runtime."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import posixpath
import shlex
import tempfile
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar
from urllib.parse import urlsplit

import prime_sandboxes as prime
from prime_sandboxes import sandbox as sdk
from prime_sandboxes.core import APIClient
from prime_sandboxes.models import validate_egress_lists

from verifiers.v1.configs.runtime import NetworkPolicyConfig, PrimeConfig
from verifiers.v1.errors import SandboxError, boundary
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeLoss,
    RuntimeProcess,
    Snapshot,
    _drain,
    background_command,
    collect_tail,
    parse_gpu,
    read_argv,
)
from verifiers.v1.runtimes.limiters import creation_limiter
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import loop_resource, run_concurrently, run_shielded
from verifiers.v1.utils.artifacts import validate_runtime_mounts
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger
from verifiers.v1.utils.prime import ensure_prime_auth
from verifiers.v1.utils.retries import retrying
from verifiers.v1.utils.scope import run_scope

logger = get_logger(__name__)
_T = TypeVar("_T")

_CHECKPOINT_DURABLE_SECONDS = 600
"""How long a snapshot may take to become restorable. With 1,000 boxes paused together
(2026-11-19), the last ones took 294 s."""
_SNAPSHOTS_IN_FLIGHT = 250
"""Memory snapshots one process takes at once. With 1,000 boxes paused together
(2026-11-19), 250 in flight finished fastest: 21 boxes per second at 10 s each. Without
a cap the pause requests waited over 20 s for one of the client's 100 connections,
close to its 30 s pool timeout, and the whole batch ran at 9.5 boxes per second."""
_snapshot_slots: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}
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
    shared = loop_resource(
        _shared_clients, lambda: _SharedClient(prime.AsyncSandboxClient())
    )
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
            # The SDK retries 502–504, but a 500 on a status read can end the
            # wait while a snapshot is still uploading. Keep retries of the
            # same failed batch together so the SDK can combine them again.
            if (
                delay is not None
                and isinstance(error, prime.APIError)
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


@contextlib.contextmanager
def _process_errors():
    try:
        yield
    except (prime.APIError, ConnectionError) as error:
        raise SandboxError(f"prime process I/O failed: {error}") from error


async def _attach_process_at(
    client: Any, sandbox_id: str, session_uuid: str, cursor: int
) -> Any:
    """Resume the SDK's stream at the last frame received before the snapshot."""
    if not cursor:
        return await client.attach_process(sandbox_id, session_uuid)

    from types import FunctionType

    # The SDK starts both Connect and its replay cursor at zero. Until
    # attach_process accepts a cursor, give this invocation of its factory
    # local bindings. Never patch global SDK functions across concurrent VMs.
    class ResumedProcess(sdk.AsyncSandboxProcess):
        async def _pump(self):
            self._cursor.sequence = cursor
            await super()._pump()

    def connect(*, session_uuid, after_sequence=0):
        return sdk.build_command_session_connect_request(
            session_uuid=session_uuid, after_sequence=after_sequence or cursor
        )

    factory = sdk.AsyncSandboxClient._live_process
    bindings = vars(sdk) | {
        "AsyncSandboxProcess": ResumedProcess,
        "build_command_session_connect_request": connect,
    }
    attach = FunctionType(factory.__code__, bindings, argdefs=factory.__defaults__)
    return await attach(
        client, sandbox_id, session_uuid, sdk._LIVE_PROCESS_NO_TIMEOUT_MS
    )


class PrimeProcess(RuntimeProcess):
    """Read the SDK streams directly, saving unread bytes only across a detachment."""

    def __init__(self, process: Any, backend: PrimeBackend) -> None:
        self._process = process
        self._backend = backend
        self.session_uuid: str = process.session_uuid
        self._after_sequence = 0
        self._exit_code: int | None = None
        self._pending: dict[str, deque[bytes]] = {"stdout": deque(), "stderr": deque()}
        self._attached = asyncio.Event()
        self._attached.set()

    @property
    def stdout(self) -> AsyncIterator[bytes]:
        return self._stream("stdout")

    @property
    def stderr(self) -> AsyncIterator[bytes]:
        return self._stream("stderr")

    async def _stream(self, name: str) -> AsyncIterator[bytes]:
        pending = self._pending[name]
        while True:
            await self._attached.wait()
            if pending:
                yield pending.popleft()
                continue
            proc = self._process
            if proc is None:
                return
            try:
                async for chunk in getattr(proc, name):
                    yield chunk
            except Exception as error:
                if proc is self._process:
                    raise SandboxError(f"prime process I/O failed: {error}") from error
            # Detaching ends the old SDK stream, not the worker's output.
            if proc is self._process:
                return

    async def _disconnect(self) -> Any:
        proc, self._process = self._process, None
        if proc is None:
            return None
        try:
            await asyncio.wait_for(proc.detach(), timeout=1.0)
        except Exception:  # noqa: BLE001 - release the lease even if detach failed
            release = getattr(proc, "_release_transport", None)
            if release is not None:
                proc._release_transport = None
                with contextlib.suppress(Exception):
                    release()
        return proc

    async def detach(self) -> bool:
        self._attached.clear()
        proc = await self._disconnect()
        if proc is not None:
            # The SDK cursor counts *received* data from both pipes. Preserve
            # everything it queued before freezing, including trailing output
            # from a worker that exited just before the checkpoint.
            for name, pending in self._pending.items():
                queue = getattr(proc, name)._queue
                while not queue.empty():
                    item = queue.get_nowait()
                    if not isinstance(item, bytes):
                        queue.put_nowait(item)  # Leave EOF for a waiting reader.
                        break
                    pending.append(item)
            self._after_sequence = proc._cursor.sequence
            self._exit_code = proc.returncode
        return True

    async def reattach(self) -> None:
        if self._attached.is_set():
            return
        if self._exit_code is None:
            vm = self._backend
            await vm._awake.wait()
            assert vm.info.id is not None
            self._process = await _attach_process_at(
                vm._client, vm.info.id, self.session_uuid, self._after_sequence
            )
        self._attached.set()

    async def write(self, data: bytes) -> None:
        # The session drains stdin before a checkpoint. The SDK owns the
        # input UUID and retries for this single write.
        await self._attached.wait()
        if self._process is None:
            raise SandboxError("cannot write to an exited Prime process")
        with _process_errors():
            await self._process.write_stdin(data)

    async def wait(self) -> int:
        while True:
            await self._attached.wait()
            proc = self._process
            if proc is None:
                return self._exit_code if self._exit_code is not None else -9
            try:
                return await proc.wait()
            except Exception as error:
                if proc is self._process:
                    raise SandboxError(f"prime process I/O failed: {error}") from error

    async def poll(self) -> int | None:
        return getattr(self._process, "returncode", self._exit_code)

    async def terminate(self) -> None:
        if self._process is not None:
            with _process_errors():
                await self._process.terminate()

    async def kill(self) -> None:
        if self._process is not None:
            with _process_errors():
                await self._process.kill()
            return
        client, box = self._backend._client, self._backend.info.id
        if self._exit_code is None and client is not None and box is not None:
            # Detached sessions still need a signal, using the *current* VM's auth.
            with contextlib.suppress(Exception):
                request = sdk.build_command_session_send_signal_request(
                    session_uuid=self.session_uuid,
                    signal="kill",
                    signal_uuid=str(uuid.uuid4()),
                )
                await client._execute_process_control_rpc(
                    box,
                    request,
                    sdk.COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
                    sdk._PROCESS_SIGNAL_TIMEOUT_MS,
                    "signal",
                )
        if self._exit_code is None:
            self._exit_code = -9
        self._attached.set()

    async def abandon(self) -> None:
        await self._disconnect()
        self._attached.set()


async def _ensure_volumes(client: Any, backends: list[PrimeBackend]) -> None:
    """Create any declared volumes up front (deduplicated; 409 means already created)."""
    names = (m.name for b in backends for m in b.config.mounts.values())
    for name in dict.fromkeys(names):
        try:
            await client.volumes.create(name)
        except prime.APIError as error:
            # Create returns 409 when this scoped name already exists,
            # including when another runtime creates it concurrently.
            if not str(error).startswith("HTTP 409:"):
                raise


async def _reserve(rate: int | None, name: str, scope: str, count: int = 1) -> None:
    """Reserve one leaky-bucket slot per VM, including for a single gang request."""
    if limiter := creation_limiter((rate or 0) / 60, name, scope):
        for _ in range(count):
            await limiter.wait()


async def _delete(delete, resource_id: str, *, checkpoint: bool = False) -> bool:
    """Best effort: retry transport/provider failures and count 404 as already gone."""
    kind = "checkpoint" if checkpoint else "runtime"
    label = f"delete prime {kind} {resource_id}"
    try:
        async for attempt in retrying(retries=2, label=label):
            with attempt:
                try:
                    await delete(resource_id)
                    return True
                except Exception as exc:
                    if "HTTP 404" in str(exc):
                        return True
                    # A live box still needs its active tip. The owner retries later.
                    busy = "HTTP 409" in str(exc) or "HTTP 400" in str(exc)
                    if checkpoint and busy:
                        logger.warning("Failed to %s: %s", label, exc)
                        return False
                    raise
    except Exception as exc:  # noqa: BLE001 - provider cleanup is best-effort
        logger.warning("Failed to %s: %s", label, exc)
    return False


_GANG_MAX_MEMBERS = 12
"""Maximum sandboxes Prime's `/sandbox/gang` schedules together on one node."""
_GANG_MAX_CPU = 48.0
_GANG_MAX_MEMORY_GB = 48.0
_GANG_MAX_DISK_GB = 1000.0
_GANG_MAX_GPUS = 8


def _can_gang(backends: list[PrimeBackend]) -> bool:
    """Whether `backends` fit Prime's gang-scheduling limits (co-located on one node)."""
    if not 2 <= len(backends) <= _GANG_MAX_MEMBERS:
        return False
    configs = [b.config for b in backends]
    gpus = [parse_gpu(c.gpu) for c in configs]
    # Prime allows mixing GPU VMs of one GPU type with CPU-only (gpu_count=0) VMs on a
    # GPU node; reject multiple GPU types or an unspecified type on a GPU-bearing VM.
    gpu_types = {gpu_type for gpu_type, count in gpus if count > 0}
    return (
        not any(c.checkpoint for c in configs)
        and len(gpu_types) <= 1
        and None not in gpu_types
        and len({c.region for c in configs}) == 1
        and sum(c.cpu for c in configs) <= _GANG_MAX_CPU
        and sum(c.memory for c in configs) <= _GANG_MAX_MEMORY_GB
        and sum(c.disk for c in configs) <= _GANG_MAX_DISK_GB
        and sum(gpu_count for _, gpu_count in gpus) <= _GANG_MAX_GPUS
    )


class PrimeBackend(RuntimeBackend[PrimeRuntimeInfo]):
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
        self._workdir_override = config.workdir
        self._init_access(
            config.model_copy(update={"workdir": config.workdir or "/app"})
        )
        # A LAN network (id, tags) to join as the sandbox boots: prime-sandboxes joins it
        # once it is running, within `wait_for_creation` on the creating client.
        self.lan: tuple[str, list[str]] | None = None
        # When True, include `network_allowlist=[]` in the sandbox creation request so
        # internal services have no internet egress from boot (including memory restores).
        self.boot_offline: bool = False
        self._lan_has_peers = False
        self._gang_scheduled: bool = False
        self._on_booted: Callable[[], Awaitable[None]] | None = None
        self._egress_enforced: bool = False
        self._applied_egress: dict[str, list[str]] | None = None
        self._egress_lock = asyncio.Lock()
        self._network_pauses: set[str] = set()
        """Network checkpoints of this box's pauses: a lost pause answer is a newer one."""

    def _init_access(self, config: PrimeConfig) -> None:
        """Process and file access shared with scoped clients, without host credentials."""
        self.config = config
        self.info = PrimeRuntimeInfo(**config.model_dump())
        self.user: str | None = None
        self._client: Any = None
        self._awake = asyncio.Event()
        """Cleared while a memory snapshot stops the box: the platform refuses every
        call into a stopped box, so calls wait for it."""
        self._awake.set()
        self._snapshots = 0
        """Memory snapshots taken of this box. Each one ended the open streams into it."""

    def _pause_access(self) -> None:
        self._awake.clear()
        self._snapshots += 1

    def bind(self, *, env: Mapping[str, str] | None = None) -> Runtime:
        return super().bind(env=env).with_user(self.user)

    def _create_request(self, scope: str) -> Any:
        cfg = self.config
        options: dict[str, Any] = {"timeout_minutes": -1}
        if cfg.idle_timeout is not None:
            options["idle_timeout_minutes"] = max(1, math.ceil(cfg.idle_timeout / 60))
        if cfg.checkpoint:
            options["checkpoint_id"] = cfg.checkpoint
        else:
            options.update(docker_image=cfg.image, disk_size_gb=cfg.disk)
        memory = bool(cfg.checkpoint and cfg.restore_memory)
        if memory:
            # Restored processes already own their resources and environment.
            options["restore_memory"] = True
        else:
            gpu, count = parse_gpu(cfg.gpu)
            options.update(
                cpu_cores=cfg.cpu,
                memory_gb=cfg.memory,
                gpu_type=gpu,
                gpu_count=count,
                region=cfg.region,
                environment_vars=self.env,
            )
            if cfg.mounts:
                options["volumes"] = [
                    {"mount_path": target, **mount.model_dump()}
                    for target, mount in cfg.mounts.items()
                ]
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
            if cfg.allow == ["*"]:
                options["network_denylist"] = list(cfg.block)
            else:
                options["network_allowlist"] = list(cfg.allow)
        labels = [*BASE_LABELS, *self.config.labels, scope]
        return prime.CreateSandboxRequest(
            name=self.name,
            labels=list(dict.fromkeys(labels)),
            **{k: v for k, v in options.items() if v is not None},
        )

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
        assert self.config.workdir is not None
        init_cmd = (
            f"mkdir -p {shlex.quote(self.config.workdir)} && "
            '({ h="$(cat /proc/sys/kernel/hostname)" && '
            '(awk -v h="$h" \'{ sub(/#.*/, ""); for (i = 2; i <= NF; i++) '
            "if ($i == h) { ok = 1; exit } } END { exit !ok }' /etc/hosts 2>/dev/null || "
            'printf "127.0.1.1 %s\\n" "$h" >> /etc/hosts); } 2>/dev/null || true)'
        )
        init_response = await self._client.execute_command(
            self.info.id, init_cmd, timeout=30
        )
        if init_response.exit_code:
            raise SandboxError(
                f"could not initialize workspace {self.config.workdir!r} - {clip(init_response.stderr)}"
            )
        await validate_runtime_mounts(self.bind(), [])

    async def start(self) -> None:
        await self._provision([self], gang=False)

    @classmethod
    async def start_gang(cls, backends: list[PrimeBackend]) -> None:
        """Create and boot `backends` together on one node via Prime gang scheduling."""
        await cls._provision(backends, gang=True)

    @staticmethod
    async def _provision(vms: list[PrimeBackend], *, gang: bool) -> None:
        started = time.perf_counter()
        scope = run_scope()
        for vm in vms:
            vm._client = _lease_client()
        client = vms[0]._client

        async def create() -> list[Any]:
            # Shield the POST through id capture: teardown must know every id even
            # if the caller cancels before receiving the response.
            boxes: list[Any] = []
            for delay in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, None):
                try:
                    if gang:
                        boxes = await client.create_gang(requests)
                    else:
                        boxes = [await client.create(requests[0])]
                    break
                except prime.APIError as exc:
                    if delay is None or not (
                        "Blocked at edge" in str(exc) or "HTTP 429" in str(exc)
                    ):
                        raise
                    await asyncio.sleep(delay)
            for vm, box in zip(vms, boxes, strict=True):
                vm.info.id = box.id
            return boxes

        async def boot(vm: PrimeBackend) -> None:
            await client.wait_for_creation(vm.info.id, max_attempts=900)
            logger.debug(
                "Started prime runtime %s in %s image=%s checkpoint=%s gang=%s",
                vm.info.id,
                format_time(time.perf_counter() - started),
                vm.config.image,
                vm.config.checkpoint,
                gang,
            )
            if not restore:
                await vm._prepare_booted()
            if vm._on_booted is not None:
                on_booted, vm._on_booted = vm._on_booted, None
                await on_booted()

        try:
            requests = [vm._create_request(scope) for vm in vms]
            restore = not gang and requests[0].restore_memory
            if restore:
                # A save returns before upload; another node needs a durable snapshot.
                await _wait_durable(client, requests[0].checkpoint_id)
            attempts = _FORK_ATTEMPTS if restore else 1
            for attempt in range(1, attempts + 1):
                # Volume setup can block. Reserve slots only after it finishes.
                await _ensure_volumes(client, vms)
                for vm in vms:
                    await _reserve(vm.config.creates_per_min, "prime-sandbox", scope)
                boxes = await run_shielded(create())
                for vm, box in zip(vms, boxes, strict=True):
                    vm._gang_scheduled = gang
                    vm._record_created(box)
                # Each member joins the LAN as soon as it boots. The shared client
                # batches status polls; private_network tears down partial gangs.
                if gang:
                    return await run_concurrently(*(boot(vm) for vm in vms))
                try:
                    return await boot(vms[0])
                except prime.SandboxNotRunningError as error:
                    # The restored idle clock can expire before the box runs.
                    if attempt == attempts:
                        raise
                    logger.warning(
                        "Prime runtime %s ended before restore; retrying (%d/%d) - %s",
                        vms[0].info.id,
                        attempt + 1,
                        attempts,
                        error,
                    )
                    # Teardown deletes only the newest id.
                    with contextlib.suppress(Exception):
                        await client.delete(vms[0].info.id)
        except Exception as exc:
            kind = "sandbox gang" if gang else "sandbox"
            raise SandboxError(f"prime {kind} provisioning failed: {exc}") from exc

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
        client = self._client

        async def create() -> list[Snapshot]:
            resume: str | None = None
            try:
                if network is None:
                    paused = await client.pause(self.info.id)
                    snapshots = [Snapshot(id=paused.checkpoint_id)]
                else:
                    # Back-to-back saves can hit 409 while the previous checkpoint clears.
                    deadline = time.monotonic() + 15
                    while True:
                        try:
                            paused = await client.pause_lan_network(network)
                            break
                        except Exception as exc:
                            if (
                                "already queued" not in str(exc).lower()
                                or time.monotonic() >= deadline
                            ):
                                raise
                            await asyncio.sleep(1)
                    resume = paused.id
                    self._network_pauses.add(paused.id)
                    ids = {m.sandbox_id: m.checkpoint_id for m in paused.members}
                    snapshots = [Snapshot(id=ids[m.info.id]) for m in members]
            except BaseException as exc:
                # Except for explicit rejections a lost response may mean an accepted
                # pause. A LAN can freeze seconds later; only the checkpoint tells us.
                rejected = (400, 403, 404, 409, 429)
                if not any(f"HTTP {code}" in str(exc) for code in rejected):
                    with contextlib.suppress(Exception):
                        if peers or await self._status(self.info.id) not in _NOT_PAUSED:
                            await self._resume(peers, resume)
                raise
            # An accepted pause can leave a snapshot even if the wait fails.
            self.stray_snapshots.extend(snapshots)
            try:
                if taken is not None:
                    taken(snapshots)
                if network is None:
                    await client.wait_for_pause(
                        self.info.id, timeout_seconds=_PAUSE_SETTLE_SECONDS
                    )
                else:
                    await self._wait_network_pause(network, paused.id)
                return snapshots
            finally:
                await self._resume(peers, resume)

        # Shield pause through resume: no caller may see a member awake before then.
        for member in members:
            member._pause_access()
        try:
            return await run_shielded(create())
        except Exception as e:
            raise SandboxError(f"prime checkpoint failed: {e}") from e
        finally:
            for member in members:
                member._awake.set()

    async def _wait_network_pause(
        self, network: str, checkpoint_id: str, *, resume_by: float | None = None
    ) -> Any:
        deadline = resume_by or time.monotonic() + _PAUSE_SETTLE_SECONDS
        while True:
            cp = await self._client.get_lan_network_checkpoint(network, checkpoint_id)
            if resume_by is None and cp.status == "FAILED":
                errors = [m.error for m in cp.members if m.error]
                raise SandboxError(f"network {network} pause failed: {errors}")
            # Even FAILED checkpoints may have pending members. Wait for them
            # before recovery, or a late pause can strand a member.
            pending = resume_by is not None and any(
                getattr(m, "state", None) == "PENDING" for m in cp.members
            )
            if cp.status != "PENDING" and not pending:
                return cp
            if time.monotonic() > deadline:
                detail = f" in {_PAUSE_SETTLE_SECONDS}s" if resume_by is None else ""
                raise SandboxError(f"network {network} did not pause{detail}")
            await asyncio.sleep(1)

    async def _status(self, sandbox_id: str | None) -> str:
        """Member status: `GONE` for a 404, `UNKNOWN` for another failed lookup."""
        try:
            return (await self._client.get(sandbox_id)).status
        except Exception as e:  # noqa: BLE001 - decides only the resume
            if "HTTP 404" in str(e) or "not found" in str(e).lower():
                return "GONE"
            return "UNKNOWN"

    @asynccontextmanager
    async def snapshot_pace(self, vms: int = 1) -> AsyncIterator[None]:
        await _reserve(
            self.config.snapshots_per_min, "prime-snapshot", run_scope(), vms
        )
        slots = loop_resource(
            _snapshot_slots, lambda: asyncio.Semaphore(_SNAPSHOTS_IN_FLIGHT)
        )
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
        client = self._client
        members = {vm.info.id: vm for vm in [self, *peers]}
        deadline = time.monotonic() + _RESUME_RETRY_SECONDS
        lost_deadline = time.monotonic() + _LOST_PAUSE_SECONDS
        delay = 1.0
        resumed: set[str | None] = set()
        # Per-VM resume is asynchronous. Keep the LAN join pending across
        # retries, including a lost response after a VM reached RUNNING.
        rejoin = set() if peers else {self.info.id}
        while True:
            try:
                frozen: set[str] = set()
                if peers:
                    assert self.lan is not None
                    network = self.lan[0]
                    if network_checkpoint is None:
                        # The pause's answer was lost: it is the newest, unless that
                        # is an earlier pause of this box.
                        latest = await client.list_lan_network_checkpoints(network)
                        if not latest or latest[0].id in self._network_pauses:
                            if time.monotonic() > lost_deadline:
                                return
                            raise SandboxError(f"no new pause of network {network} yet")
                        network_checkpoint = latest[0].id
                        self._network_pauses.add(network_checkpoint)
                        self.stray_snapshots.extend(
                            Snapshot(id=m.checkpoint_id) for m in latest[0].members
                        )
                    cp = await self._wait_network_pause(
                        network, network_checkpoint, resume_by=deadline
                    )
                    # RUNNING can briefly lag behind a frozen checkpoint. Don't
                    # wait again on members resumed by an earlier attempt.
                    frozen = {
                        m.sandbox_id
                        for m in cp.members
                        if getattr(m, "state", None) in ("FROZEN", "DURABLE")
                        and m.sandbox_id not in resumed
                    }
                status_deadline = min(deadline, time.monotonic() + 10.0)
                while True:
                    statuses = await asyncio.gather(*(self._status(s) for s in members))
                    if "UNKNOWN" in statuses:
                        raise SandboxError("a member's status lookup failed")
                    running = {
                        s for s, state in zip(members, statuses) if state == "RUNNING"
                    }
                    if not frozen & running or time.monotonic() >= status_deadline:
                        break
                    await asyncio.sleep(0.5)

                paused = [
                    s for s, state in zip(members, statuses) if state not in _NOT_PAUSED
                ]
                resumed.update(running)
                rejoin.intersection_update(running.union(paused))  # Drop dead VMs.
                if paused and not peers:
                    await client.resume(self.info.id)
                elif paused:
                    try:
                        await client.resume_lan_network(network, network_checkpoint)
                    except Exception:
                        # Capacity refusals must retry the network resume. Only a
                        # terminal failure needs individual resumes and LAN joins.
                        if cp.status != "FAILED":
                            raise
                        rejoin.update(paused)
                        await run_concurrently(*(client.resume(s) for s in paused))
                waits = (
                    client.wait_for_resume(s, timeout_seconds=_PAUSE_SETTLE_SECONDS)
                    for s in paused
                )
                await run_concurrently(*waits)
                resumed.update(paused)
                joins = (
                    client._join_lan(lan[0], s, lan[1])
                    for s in rejoin
                    if s is not None and (lan := members[s].lan)
                )
                await run_concurrently(*joins)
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

    async def ensure_running(self) -> None:
        """Recover a late pause, including LAN routes even if the VM is running."""
        if self._client is None or self.info.id is None:
            raise SandboxError("cannot recover a missing Prime VM")
        await self._resume([], None)

    def _stopped_by_snapshot(self, error: Exception) -> bool:
        """Whether a call failed because a memory snapshot had stopped the box: the
        call is safe to repeat once the box runs again."""
        return not self._awake.is_set() or "sandbox is paused" in str(error).lower()

    @classmethod
    async def wait_restorable(cls, snapshot: Snapshot) -> None:
        async with leased_client() as client:
            await _wait_durable(client, snapshot.id)

    async def wait_snapshot(self, snapshot: Snapshot) -> int | None:
        started = time.monotonic()
        durable = await _wait_durable(self._client, snapshot.id)
        self.stray_snapshots[:] = [
            s for s in self.stray_snapshots if s.id != snapshot.id
        ]
        logger.debug(
            "prime: checkpoint %s durable after %.1fs on sandbox %s",
            snapshot.id,
            time.monotonic() - started,
            self.info.id,
        )
        return durable.stored_bytes or None

    @classmethod
    async def discard(cls, snapshots: list[Snapshot]) -> list[str]:
        # The platform refuses only the newest checkpoint of a running box (the parent
        # of its live state); older ones go while it runs, their data kept as long as a
        # newer one needs it. Usually called after teardown released `_client`.
        async with leased_client() as client:
            return [
                s.id
                for s in snapshots
                if await _delete(client.delete_checkpoint, s.id, checkpoint=True)
            ]

    @classmethod
    def restore_config(cls, config: PrimeConfig, snapshot: Snapshot) -> PrimeConfig:
        return config.model_copy(
            update={"checkpoint": snapshot.id, "restore_memory": True}
        )

    async def lost(self) -> RuntimeLoss | None:
        if self._client is None or self.info.id is None or self.stopped:
            return None
        # The provider may still report a powered-off guest as running. Give it a
        # bounded window to confirm a loss only when the guest no longer responds.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(120):
                while True:
                    if loss := await self._reported_loss():
                        return loss
                    # A transient command failure must not cost the entire
                    # provider grace period if the guest is reachable again.
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(5):
                            if await self.bind().alive():
                                return None
                    await asyncio.sleep(2)
        return None

    async def _reported_loss(self) -> RuntimeLoss | None:
        try:
            async with asyncio.timeout(10):
                sandbox = await self._client.get(self.info.id)
        except Exception as error:  # a failed observation is not a confirmed loss
            logger.warning(
                "Failed to check workspace status - %s: %s",
                type(error).__name__,
                clip(str(error)),
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            return None
        if sandbox.status not in _DEAD_STATUSES:
            return None
        error, reason = sandbox.error_type, sandbox.termination_reason
        # A guest that powers itself off, crashes or kills its own init reports
        # TERMINATED with neither a reason nor an error, or explicitly as
        # `GUEST_SHUTDOWN` / `sandbox_exited`. Anything else Prime explains, such
        # as an idle timeout, a lost host or an OOM kill, is its own doing or can't be
        # told apart from it.
        guest_shutdown = sandbox.status == "TERMINATED" and (
            (not error and not reason)
            or (
                error in (None, "GUEST_SHUTDOWN") and reason in (None, "sandbox_exited")
            )
        )
        fields = (
            "status",
            "termination_reason",
            "exit_code",
            "error_type",
            "error_message",
        )
        return RuntimeLoss(
            str(error or reason or "sandbox_terminated"),
            infra=not guest_shutdown,
            evidence={key: getattr(sandbox, key, None) for key in fields},
        )

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        """Apply the host policy, or `network`, after setup and wait until the platform
        enforces it."""
        reopening = routes is None and self._egress_enforced
        if network is None and not self.network_restricted and not reopening:
            return
        config = network or self.config
        async with boundary(SandboxError, "prime egress policy failed"):
            if routes is None or (config.allow == ["*"] and not config.block):
                policy = {"allow": ["*"]}
            elif config.allow == ["*"]:
                policy = {"deny": list(config.block)}
            else:
                hosts = [host for route in routes if (host := urlsplit(route).hostname)]
                entries = list(dict.fromkeys([*hosts, *config.allow]))
                validate_egress_lists(entries, None)
                policy = {"allow": entries} if entries else {"deny": ["*"]}

            async with self._egress_lock:
                if policy == self._applied_egress:
                    return
                initial_boot = self.boot_offline and self._applied_egress is None
                offline = initial_boot and policy == {"deny": ["*"]}
                self._applied_egress = None
                status = None
                if offline:
                    # Keep the boot policy's generation if it already denies all egress.
                    initial = await self._client.get_network(self.info.id)
                    current = initial.policy
                    if (
                        current.allowlist == []
                        and current.denylist is None
                        and not current.rules
                    ):
                        status = initial

                attempts, seconds = (1, 60) if offline else (2, 45)
                for attempt in range(attempts):
                    if status is None:
                        status = await self._client.set_network(self.info.id, **policy)
                    try:
                        async with asyncio.timeout(seconds):
                            delay = 0.1
                            while not status.applied:
                                await asyncio.sleep(delay)
                                delay = min(delay * 1.5, 0.75)
                                status = await self._client.get_network(self.info.id)
                        break
                    except TimeoutError as exc:
                        if attempt + 1 == attempts:
                            raise SandboxError(
                                f"prime egress policy was not applied within {attempts * seconds}s on sandbox "
                                f"{self.info.id}; refusing to start the agent unrestricted"
                            ) from exc
                        status = None
                self._applied_egress = policy
        self._egress_enforced = routes is not None
        logger.debug(
            "Applied egress policy to prime runtime %s allow=%s block=%s",
            self.info.id,
            policy.get("allow"),
            policy.get("deny"),
        )

    async def _open_process(
        self,
        runtime: Runtime,
        command: str,
        env: dict[str, str],
        working_dir: str | None = None,
        *,
        background: bool = False,
    ) -> Any:
        assert self.info.id is not None
        await self._awake.wait()
        task = asyncio.current_task()
        cancels = task.cancelling() if task else 0
        try:
            client = self._client
            launch = client.start_background_job if background else client.open_process
            return await launch(
                self.info.id,
                command,
                working_dir=working_dir or self.config.workdir,
                env=runtime.process_env(env),
                user=runtime.user,
            )
        except asyncio.CancelledError as exc:
            # A cancelled SDK stream is a retryable failure of this sandbox.
            # Only cancellation of our caller should stop the whole rollout.
            if background or (task and task.cancelling() > cancels):
                raise
            raise SandboxError(
                "prime command stream cancelled unexpectedly (unavailable)"
            ) from exc
        except Exception as exc:
            action = "background launch" if background else "exec"
            raise SandboxError(f"prime {action} failed: {exc}") from exc

    async def exec(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        working_dir: str | None = None,
    ) -> RuntimeProcess:
        process = await self._open_process(runtime, shlex.join(argv), env, working_dir)
        return PrimeProcess(process, self)

    async def run(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        program: Program | None = None,
        working_dir: str | None = None,
    ) -> ProgramResult:
        # Unlike a streaming worker, a command must see EOF on stdin.
        process = await self._open_process(
            runtime, f"exec {shlex.join(argv)} < /dev/null", env, working_dir
        )
        return await self._collect(process, program)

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
        return await self._collect(process, program)

    async def _collect(self, process: Any, program: Program | None) -> ProgramResult:
        """Track the same job across VM pauses and keep the tail of both pipes."""
        if program is not None:
            program.job = {"session": process.session_uuid}
        try:
            while True:
                snapshots = self._snapshots
                try:
                    stdout, stderr, exit_code = await asyncio.gather(
                        collect_tail(process.stdout),
                        collect_tail(process.stderr),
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
        except Exception as e:
            raise SandboxError(f"prime exec failed: {e}") from e
        finally:
            if program is not None:
                program.job = None
            # Closing signals and reaps a running process, then releases its stream.
            await run_shielded(process.aclose())
        return ProgramResult.from_bytes(exit_code, stdout, stderr)

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        # A server-owned job runs without a client stream for its whole life.
        await self._open_process(
            runtime, background_command(argv, log), env, background=True
        )

    async def _transfer(
        self, verb: str, path: str, transfer: Callable[[str], Awaitable[_T]]
    ) -> _T:
        """The file gateway expects absolute paths and can retry transient failures."""
        await self._awake.wait()
        target = posixpath.join(self.config.workdir or "/app", path)
        label = f"{verb} {path!r}"

        async def attempt() -> _T:
            try:
                return await transfer(target)
            except Exception as exc:
                if "HTTP 400" in str(exc) or "HTTP 404" in str(exc):
                    raise SandboxError(f"{label}: {exc}") from exc
                raise

        async with boundary(SandboxError, label):
            return await retrying(
                retries=2,
                label=f"prime {label}",
                give_up=(
                    SandboxError,
                    prime.SandboxDiskFullError,
                    prime.SandboxFileNotFoundError,
                    prime.SandboxNotRunningError,
                    prime.UnauthorizedError,
                ),
            )(attempt)

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        assert self.info.id is not None
        # The file API acts as the default user; a user view reads through exec.
        if max_bytes is not None or runtime.user is not None:
            command = shlex.join(read_argv(path, max_bytes))
            try:
                # Stream binary output and bound the source read and host buffer independently.
                async with contextlib.aclosing(
                    await self._open_process(runtime, command, {})
                ) as process:
                    data = await _drain(process.stdout, max_bytes)
                    stderr = await collect_tail(process.stderr, 500)
                    if await process.wait():
                        raise SandboxError(stderr.decode(errors="replace").strip())
                    return data
            except Exception as exc:
                raise SandboxError(f"read {path!r}: {exc}") from exc

        async def download(target: str) -> bytes:
            with tempfile.TemporaryDirectory() as directory:
                file = Path(directory) / "download"
                await self._client.download_file(self.info.id, target, str(file))
                return await asyncio.to_thread(file.read_bytes)

        return await self._transfer("read", path, download)

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        assert self.info.id is not None
        if runtime.user is None:

            async def upload(target: str) -> None:
                await self._client.upload_bytes(
                    self.info.id, target, data, filename=posixpath.basename(target)
                )

            return await self._transfer("write", path, upload)

        # Uploads act as the default user: stage the bytes, then copy them in as the user.
        root = runtime.with_user(None)
        staged = f"/tmp/runtime-write-{uuid.uuid4().hex}"
        try:
            await root.write(staged, data)
            await root.run(["chmod", "644", staged], {})
            copy = 'mkdir -p -- "$(dirname -- "$1")" && cat -- "$2" > "$1"'
            result = await runtime.run(["sh", "-c", copy, "sh", path, staged], {})
        finally:
            await root.run(["rm", "-f", staged], {})
        if result.exit_code != 0:
            raise SandboxError(f"write {path!r}: {result.stderr.strip()[-500:]}")

    def cleanup(self) -> None:
        # Synchronous atexit backstop (the async client can't run once the loop is gone): delete
        # the sandbox via the sync client, so the costly resource isn't left to its max-lifetime.
        # Idempotent — the async `stop` deletes it on the normal path, a second delete 404s.
        if self.info.id is not None:
            client = prime.SandboxClient(APIClient())
            with contextlib.suppress(Exception):
                client.delete(self.info.id)

    async def teardown(self) -> None:
        # Best-effort, idempotent teardown: delete the sandbox (the costly resource). Runs via
        # `stop`, shielded from cancellation, so it fires on success, error, and Ctrl-C.
        client, self._client = self._client, None  # `_client` is the idempotency guard
        if client is None:
            return
        try:
            if self.info.id is not None:  # keep info.id available after teardown
                await _delete(client.delete, self.info.id)
        finally:
            await _release_client(client)

    async def verify_stopped(self) -> None:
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
                    except prime.APIError as error:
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
