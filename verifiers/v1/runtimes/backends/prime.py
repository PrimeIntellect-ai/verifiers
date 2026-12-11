"""Remote Prime VM sandbox runtime."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
import shlex
import tempfile
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from urllib.parse import urlsplit

from prime_sandboxes.models import validate_egress_lists

from verifiers.v1.configs.runtime import NetworkPolicyConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.base import (
    SERVICE_PORT,
    BaseRuntimeInfo,
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeLoss,
    RuntimeProcess,
    Snapshot,
    parse_gpu,
)
from verifiers.v1.runtimes.limiters import creation_limiter
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import validate_runtime_mounts
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger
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
_PUBLIC_DOMAIN = "sandbox-v2-prod.pinfra.io"
"""Domain of the public URLs `https://<port>-<sandbox-id>.<domain>` that a LAN network's
`internet` rule publishes ports at."""
_EXPOSE_TAG = "vf-exposed"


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


def _patch_connect_stream_cleanup() -> None:
    """Ensure `ConnectClient.execute_server_stream` closes its HTTP stream on early exit.

    `prime_sandboxes` breaks out of `async for event in stream:` in `execute_command`
    once the `EndEvent` frame arrives without awaiting `stream.aclose()`, leaving the
    underlying `pyqwest` HTTP/2 stream generator suspended at `yield message` until
    transport or event-loop shutdown (where `GeneratorExit` triggers `RuntimeError:
    generator didn't stop after athrow()`). Wrapping the returned iterator with
    `contextlib.aclosing` closes the stream cleanly on every return/break/exception.
    """
    with contextlib.suppress(ImportError):
        from connectrpc.client import ConnectClient

        if getattr(ConnectClient, "_vf_stream_aclosing", False):
            return
        orig = ConnectClient.execute_server_stream

        def _closing_server_stream(self: Any, *args: Any, **kwargs: Any):
            raw = orig(self, *args, **kwargs)

            async def _wrapped():
                async with contextlib.aclosing(raw) as it:
                    async for item in it:
                        yield item

            return _wrapped()

        ConnectClient.execute_server_stream = _closing_server_stream  # type: ignore[method-assign]
        ConnectClient._vf_stream_aclosing = True  # type: ignore[attr-defined]


async def _guard_uncancelled(coro: Any, label: str) -> Any:
    """Convert an uncancelled inner `CancelledError` into `SandboxError(unavailable)`.

    When a pooled command stream or Rust future aborts without the calling asyncio
    `Task` itself having been cancelled (`task.cancelling()` unchanged), surfacing a
    bare `CancelledError` escapes `except Exception:` boundaries and aborts the test
    or eval runner instead of triggering rollout/episode `SandboxError` retries.
    """
    task = asyncio.current_task()
    cancels_before = task.cancelling() if task is not None else 0
    try:
        return await coro
    except asyncio.CancelledError as err:
        if task is not None and task.cancelling() > cancels_before:
            raise
        raise SandboxError(
            f"{label}: command stream cancelled unexpectedly (unavailable)"
        ) from err


def _lease_client() -> Any:
    from prime_sandboxes import AsyncSandboxClient

    _patch_connect_stream_cleanup()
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
    try:
        return await client.wait_for_checkpoint(
            checkpoint_id, timeout_seconds=_CHECKPOINT_DURABLE_SECONDS
        )
    except Exception as e:
        raise SandboxError(f"prime checkpoint {checkpoint_id}: {e}") from e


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
    from prime_sandboxes import APIError

    try:
        yield
    except (APIError, ConnectionError) as error:
        raise SandboxError(f"prime process I/O failed: {error}") from error


async def _send_input_rpc(
    client: Any,
    sandbox_id: str,
    session_uuid: str,
    data: bytes,
    input_uuid: str | None = None,
) -> None:
    from prime_sandboxes.rpc_command_session import (
        COMMAND_SESSION_SEND_INPUT_RPC_METHOD,
        build_command_session_send_input_request,
    )
    from prime_sandboxes.sandbox import _PROCESS_INPUT_TIMEOUT_MS

    await client._execute_process_control_rpc(
        sandbox_id,
        build_command_session_send_input_request(
            session_uuid=session_uuid,
            data=data,
            input_uuid=input_uuid or str(uuid.uuid4()),
        ),
        COMMAND_SESSION_SEND_INPUT_RPC_METHOD,
        _PROCESS_INPUT_TIMEOUT_MS,
        "stdin",
    )


_ATTACH_LOCK: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def _process_sequence(proc: Any, default: int = 0) -> int:
    cursor = getattr(proc, "_cursor", None)
    seq = getattr(cursor, "sequence", None)
    if isinstance(seq, int):
        return seq
    legacy = getattr(proc, "_output_sequence", None)
    return legacy if isinstance(legacy, int) else default


async def _attach_process_at(
    client: Any,
    sandbox_id: str,
    session_uuid: str,
    after_sequence: int = 0,
) -> Any:
    """Attach to an existing sandboxd `command_session` strictly after `after_sequence`.

    Delegates to `client.attach_process` (preserving its `reconnect` handler and
    command-pool lease) and scopes the Connect/init override strictly to `session_uuid`
    so concurrent processes on the same event loop are never affected.
    """
    if after_sequence == 0:
        return await client.attach_process(sandbox_id, session_uuid)

    from prime_sandboxes import process as proc_mod
    from prime_sandboxes import sandbox as sb_mod

    loop = asyncio.get_running_loop()
    lock = _ATTACH_LOCK.setdefault(loop, asyncio.Lock())
    async with lock:
        orig_build = sb_mod.build_command_session_connect_request
        orig_init = proc_mod.AsyncSandboxProcess.__init__
        target_session = session_uuid
        target_seq = after_sequence

        def patched_build(session_uuid: str, after_sequence: int = 0):
            if session_uuid == target_session and after_sequence == 0:
                return orig_build(session_uuid=session_uuid, after_sequence=target_seq)
            return orig_build(session_uuid=session_uuid, after_sequence=after_sequence)

        def patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if self.session_uuid == target_session:
                cursor = getattr(self, "_cursor", None)
                if cursor is not None and hasattr(cursor, "sequence"):
                    cursor.sequence = target_seq
                else:
                    self._output_sequence = target_seq

        sb_mod.build_command_session_connect_request = patched_build
        proc_mod.AsyncSandboxProcess.__init__ = patched_init
        try:
            return await client.attach_process(sandbox_id, session_uuid)
        finally:
            sb_mod.build_command_session_connect_request = orig_build
            proc_mod.AsyncSandboxProcess.__init__ = orig_init


class PrimeProcess(RuntimeProcess):
    """Pause-aware, reattachable wrapper around a Prime `AsyncSandboxProcess`.

    Drains `stdout` and `stderr` into internal queues so that `detach()` captures the
    exact `(session_uuid, after_sequence, pending_stdout, pending_stderr)` cursor
    atomically with releasing the host stream — losing or duplicating zero bytes across
    in-place pause/resume or cross-process `restore_memory=True`.
    """

    def __init__(self, process: Any, backend: PrimeBackend) -> None:
        self._process = process
        self._backend = backend
        self.session_uuid: str | None = getattr(process, "session_uuid", None)
        self._after_sequence = 0
        self._stdout_q: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        self._stderr_q: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        self._exit_code: int | None = None
        self._exit_future: asyncio.Future[int] = (
            asyncio.get_running_loop().create_future()
        )
        self._exit_future.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )
        self._detached = False
        self._closed = False
        self._pump_tasks: list[asyncio.Task[None]] = []
        if process is not None:
            self._start_pumps()

    @property
    def stdout(self) -> AsyncIterator[bytes]:
        # Fresh async iterator per consumer so cancelling a pump across detach()
        # does not permanently close the queue iterator for reattach().
        return self._iter_queue(self._stdout_q)

    @property
    def stderr(self) -> AsyncIterator[bytes]:
        return self._iter_queue(self._stderr_q)

    def _finish(
        self, *, code: int | None = None, error: BaseException | None = None
    ) -> None:
        if not self._exit_future.done():
            if error is not None:
                self._exit_future.set_exception(error)
            else:
                self._exit_future.set_result(code if code is not None else -9)
        self._stdout_q.put_nowait(None)
        self._stderr_q.put_nowait(None)

    async def _stop_pumps(self) -> None:
        for task in self._pump_tasks:
            task.cancel()
        await asyncio.gather(*self._pump_tasks, return_exceptions=True)
        self._pump_tasks.clear()

    def _start_pumps(self) -> None:
        proc = self._process
        assert proc is not None

        async def pump_stream(
            stream: AsyncIterator[bytes],
            target: asyncio.Queue[bytes | BaseException | None],
        ) -> None:
            try:
                async for chunk in stream:
                    if self._detached or self._closed:
                        return
                    seq = _process_sequence(proc, self._after_sequence)
                    self._after_sequence = max(self._after_sequence, seq)
                    target.put_nowait(chunk)
            except asyncio.CancelledError:
                return
            except Exception as error:  # noqa: BLE001 - forward provider stream failures
                if self._detached or self._closed:
                    return
                if self._backend._stopped_by_snapshot(error):
                    return
                target.put_nowait(SandboxError(f"prime process I/O failed: {error}"))

        async def pump_exit(
            stream_tasks: tuple[asyncio.Task[None], asyncio.Task[None]],
        ) -> None:
            try:
                code = await proc.wait()
            except asyncio.CancelledError:
                return
            except Exception as error:  # noqa: BLE001 - forward provider exit failures
                if self._detached or self._closed:
                    return
                if self._backend._stopped_by_snapshot(error):
                    return
                await asyncio.gather(*stream_tasks, return_exceptions=True)
                if self._detached or self._closed:
                    return
                self._finish(error=SandboxError(f"prime process I/O failed: {error}"))
                return
            if self._detached or self._closed:
                return
            # Wait for both stream pumps to drain every chunk queued before EOF
            # so `_finish()` does not enqueue the EOF sentinel ahead of trailing output.
            await asyncio.gather(*stream_tasks, return_exceptions=True)
            if self._detached or self._closed:
                return
            self._exit_code = code
            self._finish(code=code)

        stdout_task = asyncio.create_task(pump_stream(proc.stdout, self._stdout_q))
        stderr_task = asyncio.create_task(pump_stream(proc.stderr, self._stderr_q))
        self._pump_tasks = [
            stdout_task,
            stderr_task,
            asyncio.create_task(pump_exit((stdout_task, stderr_task))),
        ]

    @staticmethod
    async def _iter_queue(
        queue: asyncio.Queue[bytes | BaseException | None],
    ) -> AsyncIterator[bytes]:
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def detach(self) -> bool:
        if self.session_uuid is None:
            return False
        self._detached = True
        await self._stop_pumps()
        proc, self._process = self._process, None
        if proc is not None:
            # Cancel the SDK pump first, then bound `proc.detach()` so an active h2c
            # server-stream close over direct LAN never blocks snapshot quiescing.
            proc._detaching = True
            pump = getattr(proc, "_pump_task", None)
            if pump is not None and not pump.done():
                pump.cancel()
            try:
                await asyncio.wait_for(proc.detach(), timeout=1.0)
            except BaseException:  # noqa: BLE001
                release = getattr(proc, "_release_transport", None)
                if callable(release):
                    proc._release_transport = None
                    with contextlib.suppress(Exception):
                        release()
            for src, dst in (
                (proc.stdout._queue, self._stdout_q),
                (proc.stderr._queue, self._stderr_q),
            ):
                while not src.empty():
                    item = src.get_nowait()
                    if isinstance(item, bytes):
                        dst.put_nowait(item)
            seq = _process_sequence(proc, self._after_sequence)
            self._after_sequence = max(self._after_sequence, seq)
        return True

    async def reattach(self) -> None:
        if not self._detached or self._closed or self._exit_code is not None:
            return
        if self.session_uuid is None:
            raise SandboxError("cannot reattach PrimeProcess without session")
        await self._backend._awake.wait()
        proc = await _attach_process_at(
            self._backend._client,
            self._backend.info.id,
            self.session_uuid,
            after_sequence=self._after_sequence,
        )
        self._process = proc
        self._detached = False
        self._start_pumps()

    async def write(self, data: bytes, *, input_uuid: str | None = None) -> None:
        if not data:
            return
        token = input_uuid or str(uuid.uuid4())
        for attempt in range(4):
            await self._backend._awake.wait()
            snapshots = self._backend._snapshots
            try:
                if (
                    self._backend._client is not None
                    and self._backend.info.id is not None
                    and self.session_uuid is not None
                ):
                    with _process_errors():
                        await _send_input_rpc(
                            self._backend._client,
                            self._backend.info.id,
                            self.session_uuid,
                            data,
                            input_uuid=token,
                        )
                    return
                assert self._process is not None
                with _process_errors():
                    await self._process.write_stdin(data)
                return
            except Exception as error:
                if attempt < 3 and (
                    snapshots != self._backend._snapshots
                    or (
                        not self._backend._awake.is_set()
                        and self._backend._stopped_by_snapshot(error)
                    )
                ):
                    await self._backend._awake.wait()
                    continue
                raise

    async def wait(self) -> int:
        return await asyncio.shield(self._exit_future)

    async def poll(self) -> int | None:
        if self._exit_code is not None:
            return self._exit_code
        return self._process.returncode if self._process is not None else None

    async def terminate(self) -> None:
        if self._process is not None:
            with _process_errors():
                await self._process.terminate()

    async def kill(self) -> None:
        if self._process is not None:
            with _process_errors():
                await self._process.kill()
        else:
            if (
                self._backend._client is not None
                and self._backend.info.id is not None
                and self.session_uuid is not None
            ):
                from prime_sandboxes.rpc_command_session import (
                    COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
                    build_command_session_send_signal_request,
                )
                from prime_sandboxes.sandbox import _PROCESS_SIGNAL_TIMEOUT_MS

                with contextlib.suppress(Exception):
                    await self._backend._client._execute_process_control_rpc(
                        self._backend.info.id,
                        build_command_session_send_signal_request(
                            session_uuid=self.session_uuid,
                            signal="kill",
                            signal_uuid=str(uuid.uuid4()),
                        ),
                        COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
                        _PROCESS_SIGNAL_TIMEOUT_MS,
                        "signal",
                    )
            self._closed = True
            self._finish(code=-9)

    async def abandon(self) -> None:
        self._closed = True
        await self._stop_pumps()
        proc, self._process = self._process, None
        if proc is not None:
            proc._detaching = True
            pump = getattr(proc, "_pump_task", None)
            if pump is not None and not pump.done():
                pump.cancel()
            try:
                await asyncio.wait_for(proc.detach(), timeout=1.0)
            except BaseException:  # noqa: BLE001
                release = getattr(proc, "_release_transport", None)
                if callable(release):
                    proc._release_transport = None
                    with contextlib.suppress(Exception):
                        release()


async def _collect_tail(stream: AsyncIterator[bytes], tail: bytearray) -> None:
    async for chunk in stream:
        tail.extend(chunk[-_OUTPUT_TAIL_BYTES:])
        del tail[:-_OUTPUT_TAIL_BYTES]


async def _ensure_volumes(client: Any, backends: list[PrimeBackend]) -> None:
    """Create any declared volumes up front (deduplicated; 409 means already created)."""
    from prime_sandboxes import APIError

    for name in dict.fromkeys(
        m.name for b in backends for m in b.config.mounts.values()
    ):
        try:
            await client.volumes.create(name)
        except APIError as error:
            # Create returns 409 when this scoped name already exists,
            # including when another runtime creates it concurrently.
            if not str(error).startswith("HTTP 409:"):
                raise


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


class PrimeBackend(RuntimeBackend):
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_USER_SWITCHING: ClassVar[bool] = True
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = True
    SUPPORTS_DISK_LIMIT: ClassVar[bool] = True
    SUPPORTS_COMPOSE: ClassVar[bool] = True
    SUPPORTS_PORT_EXPOSURE: ClassVar[bool] = True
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
        self._gang_scheduled: bool = False
        self._egress_enforced: bool = False
        self._applied_egress: dict[str, list[str]] | None = None
        self._egress_lock = asyncio.Lock()
        # Exposure state: a LAN network created on the first `expose`, separate from
        # `lan`, and the ports its `internet` rule publishes.
        self._expose_network_id: str | None = None
        self._exposed_ports: list[int] = []
        self._expose_lock = asyncio.Lock()
        self._awake = asyncio.Event()
        """Cleared while a memory snapshot stops the box: the platform refuses every
        call into a stopped box, so calls wait for it."""
        self._awake.set()
        self._snapshots = 0
        """Memory snapshots taken of this box. Each one ended the open streams into it."""
        self._network_pauses: set[str] = set()
        """Network checkpoints of this box's pauses: a lost pause answer is a newer one."""

    @property
    def published_port(self) -> int:
        # Any port can be exposed, but the public URL reaches only servers bound to
        # 0.0.0.0, which `serve_in_runtime` arranges for a fixed published port.
        return SERVICE_PORT

    def bind(self, *, env: Mapping[str, str] | None = None) -> Runtime:
        return super().bind(env=env).with_user(self.user)

    def _create_request(self, scope: str) -> Any:
        from prime_sandboxes import CreateSandboxRequest

        # Map the resources onto prime's API (minutes, split GPU; memory/disk are already
        # GB). gpu_type/region are only sent when set (else provider-chosen).
        gpu_type, gpu_count = parse_gpu(self.config.gpu)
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
            source: dict[str, Any] = {
                "checkpoint_id": self.config.checkpoint,
                "restore_memory": True,
            }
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
        labels = [*BASE_LABELS, *self.config.labels, scope]
        return CreateSandboxRequest(
            name=self.name,
            labels=list(dict.fromkeys(labels)),
            **({} if memory else {"environment_vars": self.env}),
            **source,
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
        init_cmd = (
            f"mkdir -p {shlex.quote(self.config.workdir)} && "
            '({ h="$(cat /proc/sys/kernel/hostname)" && '
            '(awk -v h="$h" \'{ sub(/#.*/, ""); for (i = 2; i <= NF; i++) '
            "if ($i == h) { ok = 1; exit } } END { exit !ok }' /etc/hosts 2>/dev/null || "
            'printf "127.0.1.1 %s\\n" "$h" >> /etc/hosts); } 2>/dev/null || true) && '
            'printf "VF_ARCH=%s\\nVF_PYTHON=%s\\n" '
            '"$(uname -m)" "$(command -v python3 || command -v python || true)"'
        )
        init_response = await self._client.execute_command(
            self.info.id, init_cmd, timeout=30
        )
        if init_response.exit_code:
            raise SandboxError(
                f"could not initialize workspace {self.config.workdir!r} - {clip(init_response.stderr)}"
            )
        for line in init_response.stdout.splitlines():
            if line.startswith("VF_ARCH="):
                self.cache.arch = line.removeprefix("VF_ARCH=").strip() or None
            elif line.startswith("VF_PYTHON="):
                self.cache.system_python = (
                    line.removeprefix("VF_PYTHON=").strip() or None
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
            attempts = _FORK_ATTEMPTS if memory else 1
            for attempt in range(attempts):
                async with (
                    creation_limiter(
                        (self.config.creates_per_min or 0) / 60,
                        "prime-sandbox",
                        scope,
                    )
                    or contextlib.nullcontext()
                ):
                    await _ensure_volumes(self._client, [self])

                    # Shielded through the id capture: a cancel that aborts the POST
                    # mid-flight leaves the platform creating a sandbox this side
                    # never learned the id of — teardown() then cannot delete it
                    async def create_and_capture_id():
                        sandbox = await self._client.create(request)
                        self.info.id = sandbox.id
                        return sandbox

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
            await _ensure_volumes(client, backends)
            # Reserve one creation slot per VM before the single `create_gang` call
            # so aggregate sandbox creation rate still respects `creates_per_min`
            # (same leaky-bucket pattern as `snapshot_pace(vms=...)`).
            for backend in backends:
                async with (
                    creation_limiter(
                        (backend.config.creates_per_min or 0) / 60,
                        "prime-sandbox",
                        scope,
                    )
                    or contextlib.nullcontext()
                ):
                    pass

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
                backend._gang_scheduled = True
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
                        # Back-to-back saves on a resumed LAN network can briefly hit
                        # HTTP 409 while Prime clears a previous member's queued
                        # checkpoint record; retry briefly before giving up.
                        pause_deadline = time.monotonic() + 15.0
                        while True:
                            try:
                                paused = await self._client.pause_lan_network(network)
                                break
                            except Exception as e:
                                if (
                                    "already queued" in str(e).lower()
                                    and time.monotonic() < pause_deadline
                                ):
                                    await asyncio.sleep(1)
                                    continue
                                raise
                        resume = paused.id
                        self._network_pauses.add(paused.id)
                        ids = {m.sandbox_id: m.checkpoint_id for m in paused.members}
                        snapshots = [Snapshot(id=ids[m.info.id]) for m in members]
                except BaseException as exc:
                    # The platform may have accepted a pause whose answer was lost:
                    # each member must run again. A network pause freezes its members
                    # seconds after it is accepted, so only its checkpoint shows it.
                    # Explicit HTTP 4xx rejections (e.g. 429 quota, 409, 400) never
                    # created a pause, so skip the 30s lost-pause wait.
                    rejected_cleanly = any(
                        code in str(exc)
                        for code in (
                            "HTTP 400",
                            "HTTP 403",
                            "HTTP 404",
                            "HTTP 409",
                            "HTTP 429",
                        )
                    )
                    if not rejected_cleanly:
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
        self,
        peers: list[PrimeBackend],
        network_checkpoint: str | None,
        *,
        retry_seconds: float = _RESUME_RETRY_SECONDS,
    ) -> None:
        """Resume the paused box, and its peers from their network pause. The pause
        freed their memory on their nodes, which other boxes may have taken: the
        platform then refuses a resume until there is room again, so ask until every
        one runs or `retry_seconds` passed. A network resume that is refused
        for one member still resumes the others."""
        members = [self, *peers]
        deadline = time.monotonic() + retry_seconds
        lost_deadline = time.monotonic() + _LOST_PAUSE_SECONDS
        delay = 1.0
        already_resumed: set[str] = set()
        while True:
            try:
                cp = None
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
                    # A FAILED network checkpoint can still have another member in
                    # PENDING whose pause lands seconds later, and even a FROZEN
                    # member's sandbox status can briefly lag as RUNNING before
                    # flipping to PAUSED.
                    cp = await self._client.get_lan_network_checkpoint(
                        network, network_checkpoint
                    )
                    while cp.status == "PENDING" or any(
                        getattr(m, "state", None) == "PENDING" for m in cp.members
                    ):
                        if time.monotonic() > deadline:
                            raise SandboxError(f"network {network} did not pause")
                        await asyncio.sleep(1)
                        cp = await self._client.get_lan_network_checkpoint(
                            network, network_checkpoint
                        )
                    # Wait for any member whose checkpoint froze/became durable (and
                    # has not yet been resumed by an earlier attempt) to finish
                    # transitioning out of RUNNING before deciding who needs resuming.
                    frozen_ids = {
                        m.sandbox_id
                        for m in cp.members
                        if getattr(m, "state", None) in ("FROZEN", "DURABLE")
                        and m.sandbox_id not in already_resumed
                    }
                    if frozen_ids:
                        status_deadline = min(deadline, time.monotonic() + 10.0)
                        while True:
                            statuses = await self._statuses(members)
                            if "UNKNOWN" in statuses:
                                raise SandboxError("a member's status lookup failed")
                            lagging = [
                                member
                                for member, status in zip(members, statuses)
                                if member.info.id in frozen_ids and status == "RUNNING"
                            ]
                            if not lagging or time.monotonic() >= status_deadline:
                                break
                            await asyncio.sleep(0.5)
                    else:
                        statuses = await self._statuses(members)
                        if "UNKNOWN" in statuses:
                            raise SandboxError("a member's status lookup failed")
                else:
                    # An earlier request may have taken effect after it was given up on.
                    # A member that died or is gone is left as it is.
                    statuses = await self._statuses(members)
                    if "UNKNOWN" in statuses:
                        raise SandboxError("a member's status lookup failed")
                for member, status in zip(members, statuses):
                    if member.info.id is not None and status in _NOT_PAUSED:
                        already_resumed.add(member.info.id)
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
                    try:
                        await self._client.resume_lan_network(
                            network, network_checkpoint
                        )
                    except Exception:
                        # Only fall back to per-VM resume + LAN rejoin when the network
                        # checkpoint itself terminal-FAILED (e.g. a peer died before
                        # queueing). Transient capacity refusals must re-enter the outer
                        # retry loop so `resume_lan_network` restores LAN routes cleanly.
                        if getattr(cp, "status", None) != "FAILED":
                            raise
                        await asyncio.gather(
                            *(self._client.resume(member.info.id) for member in paused)
                        )
                        join_lan = getattr(self._client, "_join_lan", None)
                        if callable(join_lan):
                            await asyncio.gather(
                                *(
                                    join_lan(
                                        member.lan[0], member.info.id, member.lan[1]
                                    )
                                    for member in paused
                                    if member.lan is not None
                                    and member.info.id is not None
                                )
                            )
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

    async def ensure_running(
        self, *, retry_seconds: float = _RESUME_RETRY_SECONDS
    ) -> bool:
        """Resume this VM if Prime still reports it as PAUSED (e.g. after a failed
        network pause whose member pause landed asynchronously). Returns whether a
        resume was performed."""
        if self._client is None or self.info.id is None:
            return False
        if (await self._statuses([self]))[0] not in _NOT_PAUSED:
            await self._resume([], None, retry_seconds=retry_seconds)
            join_lan = getattr(self._client, "_join_lan", None)
            if self.lan is not None and callable(join_lan):
                await join_lan(self.lan[0], self.info.id, self.lan[1])
            return True
        return False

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
        self.stray_snapshots[:] = [
            s for s in self.stray_snapshots if s.id != snapshot.id
        ]
        total = (durable.stored_bytes or 0) or None
        logger.debug(
            "prime: checkpoint %s durable after %.1fs on sandbox %s",
            snapshot.id,
            time.monotonic() - started,
            self.info.id,
        )
        return total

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

    async def lost(self) -> RuntimeLoss | None:
        if self._client is None or self.info.id is None or self.stopped:
            return None
        # The provider may still report a powered-off guest as running. Give it a
        # bounded window to confirm a loss only when the guest no longer responds.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(120):
                loss = await self._reported_loss()
                if loss is None:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(5):
                            if await self.bind().alive():
                                return None
                while loss is None:
                    await asyncio.sleep(2)
                    loss = await self._reported_loss()
                return loss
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
        if sandbox.status not in {"TERMINATED", "ERROR", "TIMEOUT"}:
            return None
        cause = str(
            sandbox.error_type or sandbox.termination_reason or "sandbox_terminated"
        )
        # A guest that powers itself off, crashes or kills its own init reports
        # TERMINATED with neither a reason nor an error, or explicitly as
        # `GUEST_SHUTDOWN` / `sandbox_exited`. Anything else Prime explains, such
        # as an idle timeout, a lost host or an OOM kill, is its own doing or can't be
        # told apart from it.
        guest_shutdown = sandbox.status == "TERMINATED" and (
            (not sandbox.error_type and not sandbox.termination_reason)
            or (
                sandbox.error_type in (None, "GUEST_SHUTDOWN")
                and sandbox.termination_reason in (None, "sandbox_exited")
            )
        )
        return RuntimeLoss(
            cause,
            infra=not guest_shutdown,
            evidence={
                key: getattr(sandbox, key, None)
                for key in (
                    "status",
                    "termination_reason",
                    "exit_code",
                    "error_type",
                    "error_message",
                )
            },
        )

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        """Apply the host policy, or `network`, after setup and wait until the platform
        enforces it."""
        if (
            network is None
            and not self.network_restricted
            and not (routes is None and self._egress_enforced)
        ):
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
                    policy = (
                        {"deny": list(config.block)}
                        if config.block
                        else {"allow": ["*"]}
                    )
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
                    try:
                        async with asyncio.timeout(60):
                            delay = 0.1
                            while not status.applied:
                                await asyncio.sleep(delay)
                                delay = min(delay * 1.5, 0.75)
                                status = await self._client.get_network(self.info.id)
                    except TimeoutError as e:
                        raise SandboxError(
                            "prime egress policy was not applied within 60s on sandbox "
                            f"{self.info.id}; refusing to start the agent unrestricted"
                        ) from e
                else:
                    for attempt in range(2):
                        status = await self._client.set_network(self.info.id, **policy)
                        try:
                            async with asyncio.timeout(45):
                                delay = 0.1
                                while not status.applied:
                                    await asyncio.sleep(delay)
                                    delay = min(delay * 1.5, 0.75)
                                    status = await self._client.get_network(
                                        self.info.id
                                    )
                            break
                        except TimeoutError as e:
                            if attempt == 0:
                                continue
                            raise SandboxError(
                                "prime egress policy was not applied within 90s on sandbox "
                                f"{self.info.id}; refusing to start the agent unrestricted"
                            ) from e
                self._applied_egress = policy
        except SandboxError:
            raise
        except Exception as e:
            raise SandboxError(f"prime egress policy failed: {e}") from e
        self._egress_enforced = routes is not None
        logger.debug(
            "Applied egress policy to prime runtime %s allow=%s block=%s",
            self.info.id,
            policy.get("allow"),
            policy.get("deny"),
        )

    async def run(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        program: Program | None = None,
    ) -> ProgramResult:
        assert self.info.id is not None
        await self._awake.wait()
        try:
            # Command sessions survive task cleanup of shared scratch directories.
            # Close stdin explicitly: the live-process API keeps it open by default.
            process = await _guard_uncancelled(
                self._client.open_process(
                    self.info.id,
                    "exec "
                    + shlex.join(["sh", "-c", 'exec "$@" < /dev/null', "sh", *argv]),
                    working_dir=self.config.workdir,
                    env=runtime.process_env(env),
                    user=runtime.user,
                ),
                "prime exec failed",
            )
        except SandboxError:
            raise
        except Exception as e:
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
        stdout, stderr = bytearray(), bytearray()
        try:
            while True:
                snapshots = self._snapshots
                try:
                    *_, exit_code = await asyncio.gather(
                        _collect_tail(process.stdout, stdout),
                        _collect_tail(process.stderr, stderr),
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
        assert self.info.id is not None
        await self._awake.wait()
        try:
            process = await _guard_uncancelled(
                self._client.open_process(
                    self.info.id,
                    shlex.join(argv),
                    working_dir=self.config.workdir,
                    env=runtime.process_env(env),
                    user=runtime.user,
                ),
                "prime streaming process failed to start",
            )
        except SandboxError:
            raise
        except Exception as e:
            raise SandboxError(f"prime streaming process failed to start: {e}") from e
        return PrimeProcess(process, self)

    async def expose(self, port: int) -> str:
        """Publish `port` through a LAN network whose `internet` rule exposes it on this
        sandbox. The URL has no Prime authentication."""
        from prime_sandboxes import LanRule

        async with self._expose_lock:
            if port not in self._exposed_ports:
                ports = [*self._exposed_ports, port]
                rules = [
                    LanRule(from_="internet", to=f"tag:{_EXPOSE_TAG}", ports=ports)
                ]
                try:
                    if self._expose_network_id is None:
                        # Shielded through the id capture, as in `start()`: a cancel
                        # mid-POST would leave a network teardown cannot delete.
                        async def create_and_capture_id() -> None:
                            network = await self._client.create_lan_network(
                                f"{self.name}-exposed", rules=rules
                            )
                            self._expose_network_id = network.id

                        await run_shielded(create_and_capture_id())
                    else:
                        await self._client.set_lan_rules(self._expose_network_id, rules)
                    # Joins (an idempotent PUT, so a retry re-adds a failed join) and
                    # waits until the platform has pushed the membership and rules.
                    await self._client._join_lan(
                        self._expose_network_id,
                        self.info.id,
                        [_EXPOSE_TAG],
                    )
                except Exception as e:
                    raise SandboxError(f"prime expose port {port} failed: {e}") from e
                self._exposed_ports = ports
        return f"https://{port}-{self.info.id}.{_PUBLIC_DOMAIN}"

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        # A server-owned job runs without a client stream for its whole life.
        assert self.info.id is not None
        await self._awake.wait()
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
        assert self.info.id is not None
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
        assert self.info.id is not None
        await self._awake.wait()
        # The gateway creates missing parents and uploads binary data without command-line
        # limits. Resolve relative paths here because uploads do not use this runtime's workdir.
        workdir = self.config.workdir
        target = path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"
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
            if self._expose_network_id is not None:
                with contextlib.suppress(Exception):
                    client.delete_lan_network(self._expose_network_id)

    async def teardown(self) -> None:
        # Best-effort, idempotent teardown: delete the sandbox and any expose LAN
        # concurrently. Runs via `stop`, shielded from cancellation, so it fires on
        # success, error, and Ctrl-C.
        client, self._client = self._client, None  # `_client` is the idempotency guard
        if client is None:
            return
        try:

            async def _delete_sandbox() -> None:
                if self.info.id is None:
                    return
                try:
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

            async def _delete_expose_lan() -> None:
                net_id, self._expose_network_id = self._expose_network_id, None
                if net_id is None:
                    return
                try:
                    await client.delete_lan_network(net_id)
                except Exception as e:  # noqa: BLE001 - provider teardown is best-effort
                    logger.warning(
                        "Failed to delete LAN network %s - %s: %s",
                        net_id,
                        type(e).__name__,
                        e,
                    )

            await asyncio.gather(_delete_sandbox(), _delete_expose_lan())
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
