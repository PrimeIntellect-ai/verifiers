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

from verifiers.v1.configs.deployment import HARNESS_IMAGE, HARNESS_IMAGE_PREFIX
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
_MISSING_HARNESS_IMAGES: set[str] = set()
"""Per-harness Prime images the platform reported as missing; skip straight to `HARNESS_IMAGE`."""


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

    def __init__(
        self,
        process: Any,
        backend: PrimeBackend,
        *,
        session_uuid: str | None = None,
        after_sequence: int = 0,
        pending_stdout: list[bytes] = (),
        pending_stderr: list[bytes] = (),
        exit_code: int | None = None,
    ) -> None:
        self._process = process
        self._backend = backend
        self.session_uuid: str | None = session_uuid or getattr(
            process, "session_uuid", None
        )
        self._after_sequence = after_sequence
        self._stdout_q: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        self._stderr_q: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        for chunk in pending_stdout:
            self._stdout_q.put_nowait(chunk)
        for chunk in pending_stderr:
            self._stderr_q.put_nowait(chunk)
        self._exit_code: int | None = exit_code
        self._exit_future: asyncio.Future[int] = (
            asyncio.get_running_loop().create_future()
        )
        self._exit_future.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )
        self._detached = False
        self._closed = False
        self._pump_tasks: list[asyncio.Task[None]] = []
        if exit_code is not None:
            self._finish(code=exit_code)
        elif process is not None:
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
                    seq = getattr(proc, "_output_sequence", self._after_sequence)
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

    @staticmethod
    def _drain_queue(queue: asyncio.Queue[bytes | BaseException | None]) -> list[bytes]:
        items: list[bytes] = []
        while not queue.empty():
            item = queue.get_nowait()
            if isinstance(item, bytes):
                items.append(item)
        return items

    async def detach(self) -> dict[str, Any] | None:
        if self.session_uuid is None:
            return None
        self._detached = True
        await self._stop_pumps()
        proc = self._process
        if proc is not None:
            # Stop the SDK pump FIRST (`proc.detach()`) so `_output_sequence` and
            # `proc.stdout._queue`/`stderr._queue` are completely quiescent before we
            # snapshot them — zero chunks lost or raced between drain and cancel.
            with contextlib.suppress(Exception):
                await run_shielded(proc.detach())
            for src, dst in (
                (proc.stdout._queue, self._stdout_q),
                (proc.stderr._queue, self._stderr_q),
            ):
                while not src.empty():
                    item = src.get_nowait()
                    if isinstance(item, bytes):
                        dst.put_nowait(item)
            seq = getattr(proc, "_output_sequence", self._after_sequence)
            self._after_sequence = max(self._after_sequence, seq)
            self._process = None
        pending_stdout = self._drain_queue(self._stdout_q)
        pending_stderr = self._drain_queue(self._stderr_q)
        # Re-seed local queues so an in-place reattach keeps every unread chunk
        # (and EOF sentinel if the process had already exited).
        for chunk in pending_stdout:
            self._stdout_q.put_nowait(chunk)
        for chunk in pending_stderr:
            self._stderr_q.put_nowait(chunk)
        if self._exit_code is not None:
            self._stdout_q.put_nowait(None)
            self._stderr_q.put_nowait(None)
        return {
            "session_uuid": self.session_uuid,
            "after_sequence": self._after_sequence,
            "pending_stdout": pending_stdout,
            "pending_stderr": pending_stderr,
            "exit_code": self._exit_code,
        }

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
        if self._process is not None:
            self._process._remote_exited = True
            with contextlib.suppress(Exception):
                await self._process.aclose()
            self._process = None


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
        self._egress_enforced: bool = False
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

    def _build_create_request(self) -> tuple[Any, bool]:
        """Build `CreateSandboxRequest` + `memory` flag for single or gang creation."""
        from prime_sandboxes import CreateSandboxRequest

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
            image = self.config.image
            if image in _MISSING_HARNESS_IMAGES:
                image = HARNESS_IMAGE
                self.config = self.config.model_copy(update={"image": image})
                self.info.image = image
            source = {
                "docker_image": image,
                "disk_size_gb": self.config.disk,
            }
        if self.lan is not None:
            options["lan_network_id"], options["lan_tags"] = self.lan
        scope = run_scope()
        labels = [*BASE_LABELS, *self.config.labels, scope]
        req_kwargs = {
            "name": self.name,
            "labels": list(dict.fromkeys(labels)),
            **({} if memory else {"environment_vars": self.env}),
            **{k: v for k, v in options.items() if v is not None},
        }
        return CreateSandboxRequest(**req_kwargs, **source), memory

    async def _finish_boot(self, *, memory: bool) -> None:
        if memory:
            return
        init_cmd = (
            f"mkdir -p {shlex.quote(self.config.workdir)} && "
            '({ getent hosts "$(cat /proc/sys/kernel/hostname)" >/dev/null || '
            'printf "127.0.1.1 %s\\n" "$(cat /proc/sys/kernel/hostname)" >> /etc/hosts; } 2>/dev/null || true) && '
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

    @classmethod
    def can_gang(cls, backends: list[PrimeBackend]) -> bool:
        """Whether `backends` satisfy Prime gang scheduling constraints (same GPU type,
        no memory-restore checkpoint, <= 12 members, CPU/RAM/disk within node caps)."""
        if len(backends) < 2 or len(backends) > 12:
            return False
        if any(b.config.checkpoint and b.config.restore_memory for b in backends):
            return False
        gpu_types = {parse_gpu(b.config.gpu)[0] for b in backends}
        if len(gpu_types) > 1:
            return False
        total_cpu = sum(b.config.cpu for b in backends)
        total_mem = sum(b.config.memory for b in backends)
        total_disk = sum(b.config.disk for b in backends)
        total_gpu = sum(parse_gpu(b.config.gpu)[1] for b in backends)
        return (
            total_cpu <= 48
            and total_mem <= 48
            and total_disk <= 1000
            and total_gpu <= 8
        )

    @classmethod
    async def start_gang(cls, backends: list[PrimeBackend]) -> None:
        """Boot `backends` together on one physical Prime node via `create_gang`."""
        from prime_sandboxes import APIError

        started = time.perf_counter()
        scope = run_scope()
        for b in backends:
            b._client = _lease_client()
        client = backends[0]._client
        try:
            # Create any declared volumes up front (deduplicated).
            vol_names = list(
                dict.fromkeys(
                    m.name for b in backends for m in b.config.mounts.values()
                )
            )
            for name in vol_names:
                try:
                    await client.volumes.create(name)
                except APIError as error:
                    if not str(error).startswith("HTTP 409:"):
                        raise

            requests: list[Any] = []
            memories: list[bool] = []
            for b in backends:
                req, mem = b._build_create_request()
                requests.append(req)
                memories.append(mem)

            async def create_and_capture():
                try:
                    sandboxes = await client.create_gang(requests)
                except APIError as error:
                    # Fall back to HARNESS_IMAGE if a per-harness tag isn't published yet.
                    if "image not found" in str(error).lower():
                        changed = False
                        for i, (b, req) in enumerate(
                            zip(backends, requests, strict=True)
                        ):
                            img = getattr(req, "docker_image", None)
                            if (
                                isinstance(img, str)
                                and img.startswith(f"{HARNESS_IMAGE_PREFIX}-")
                                and img != HARNESS_IMAGE
                            ):
                                _MISSING_HARNESS_IMAGES.add(img)
                                b.config = b.config.model_copy(
                                    update={"image": HARNESS_IMAGE}
                                )
                                b.info.image = HARNESS_IMAGE
                                requests[i], _ = b._build_create_request()
                                changed = True
                        if changed:
                            sandboxes = await client.create_gang(requests)
                        else:
                            raise
                    else:
                        raise
                for b, sb in zip(backends, sandboxes, strict=True):
                    b.info.id = sb.id
                    b.info.image_cached = sb.pending_image_build_id is None
                return sandboxes

            limiter = creation_limiter(
                (backends[0].config.creates_per_min or 0) / 60,
                "prime-sandbox",
                scope,
            )
            async with limiter or contextlib.nullcontext():
                await run_shielded(create_and_capture())

            await client.wait_for_gang([b.info.id for b in backends], max_attempts=900)
            logger.debug(
                "Started prime gang (%d VMs: %s) on one node in %s",
                len(backends),
                ", ".join(str(b.info.id) for b in backends),
                format_time(time.perf_counter() - started),
            )
            await asyncio.gather(
                *(
                    b._finish_boot(memory=mem)
                    for b, mem in zip(backends, memories, strict=True)
                )
            )
        except Exception as e:
            raise SandboxError(f"prime gang provisioning failed: {e}") from e

    async def start(self) -> None:
        from prime_sandboxes import (
            APIError,
            CreateSandboxRequest,
            SandboxNotRunningError,
        )

        started = time.perf_counter()
        self._client = _lease_client()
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
            source: dict[str, Any] = {
                "checkpoint_id": self.config.checkpoint,
                "restore_memory": True,
            }
            options = {"timeout_minutes": -1, "idle_timeout_minutes": idle_minutes}
        elif self.config.checkpoint:
            source = {"checkpoint_id": self.config.checkpoint}
        else:
            image = self.config.image
            if image in _MISSING_HARNESS_IMAGES:
                image = HARNESS_IMAGE
                self.config = self.config.model_copy(update={"image": image})
                self.info.image = image
            source = {
                "docker_image": image,
                "disk_size_gb": self.config.disk,
            }
        if self.lan is not None:
            options["lan_network_id"], options["lan_tags"] = self.lan
        scope = run_scope()
        labels = [*BASE_LABELS, *self.config.labels, scope]
        try:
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
                    for name in dict.fromkeys(
                        m.name for m in self.config.mounts.values()
                    ):
                        try:
                            await self._client.volumes.create(name)
                        except APIError as error:
                            # Create returns 409 when this scoped name already exists,
                            # including when another runtime creates it concurrently.
                            if not str(error).startswith("HTTP 409:"):
                                raise

                    # Shielded through the id capture: a cancel that aborts the POST
                    # mid-flight leaves the platform creating a sandbox this side
                    # never learned the id of — teardown() then cannot delete it
                    async def create_and_capture_id():
                        req_kwargs = {
                            "name": self.name,
                            "labels": list(dict.fromkeys(labels)),
                            **({} if memory else {"environment_vars": self.env}),
                            **{k: v for k, v in options.items() if v is not None},
                        }
                        try:
                            sandbox = await self._client.create(
                                CreateSandboxRequest(**req_kwargs, **source)
                            )
                        except APIError as error:
                            requested = source.get("docker_image")
                            if (
                                isinstance(requested, str)
                                and requested.startswith(f"{HARNESS_IMAGE_PREFIX}-")
                                and requested != HARNESS_IMAGE
                                and "image not found" in str(error).lower()
                            ):
                                if requested not in _MISSING_HARNESS_IMAGES:
                                    _MISSING_HARNESS_IMAGES.add(requested)
                                    logger.warning(
                                        "Harness image %s is not published on Prime; "
                                        "falling back to %s and installing at setup",
                                        requested,
                                        HARNESS_IMAGE,
                                    )
                                source["docker_image"] = HARNESS_IMAGE
                                self.config = self.config.model_copy(
                                    update={"image": HARNESS_IMAGE}
                                )
                                self.info.image = HARNESS_IMAGE
                                sandbox = await self._client.create(
                                    CreateSandboxRequest(**req_kwargs, **source)
                                )
                            else:
                                raise
                        self.info.id = sandbox.id
                        return sandbox

                    sandbox = await run_shielded(create_and_capture_id())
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
            init_cmd = (
                f"mkdir -p {shlex.quote(self.config.workdir)} && "
                '({ getent hosts "$(cat /proc/sys/kernel/hostname)" >/dev/null || '
                'printf "127.0.1.1 %s\\n" "$(cat /proc/sys/kernel/hostname)" >> /etc/hosts; } 2>/dev/null || true) && '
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
        except (
            Exception
        ) as e:  # provisioning failure is one rollout's problem, not the eval's
            raise SandboxError(f"prime sandbox provisioning failed: {e}") from e

    _default_start = start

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
        parts = [snapshot, *snapshot.peers.values()]
        durables = await asyncio.gather(*(self._wait_durable(p.id) for p in parts))
        part_ids = {p.id for p in parts}
        self.stray_snapshots[:] = [
            s for s in self.stray_snapshots if s.id not in part_ids
        ]
        total = sum(d.stored_bytes or 0 for d in durables) or None
        logger.debug(
            "prime: checkpoint %s durable after %.1fs on sandbox %s peers=%d",
            snapshot.id,
            time.monotonic() - started,
            self.info.id,
            len(snapshot.peers),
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
                ids = [snapshot.id, *(peer.id for peer in snapshot.peers.values())]
                all_deleted = True
                for checkpoint_id in ids:
                    try:
                        await client.delete_checkpoint(checkpoint_id)
                    except Exception as e:  # noqa: BLE001 - provider cleanup is best-effort
                        if "HTTP 404" in str(e):
                            continue
                        all_deleted = False
                        logger.warning(
                            "prime: failed to delete checkpoint %s: %s",
                            checkpoint_id,
                            e,
                        )
                if all_deleted:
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
            async with asyncio.timeout(60):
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
        # TERMINATED with neither a reason nor an error. Anything Prime explains, such
        # as an idle timeout, a lost host or an OOM kill, is its own doing or can't be
        # told apart from it.
        return RuntimeLoss(
            cause,
            infra=sandbox.status != "TERMINATED"
            or bool(sandbox.error_type or sandbox.termination_reason),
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
                        {"deny": config.block} if config.block else {"allow": ["*"]}
                    )
                else:
                    entries = list(dict.fromkeys([*hosts, *config.allow]))
                    validate_egress_lists(entries, None)
                    policy = {"allow": entries} if entries else {"deny": ["*"]}
            for attempt in range(2):
                status = await self._client.set_network(self.info.id, **policy)
                try:
                    async with asyncio.timeout(45):
                        delay = 0.1
                        while not status.applied:
                            await asyncio.sleep(delay)
                            delay = min(delay * 1.5, 0.75)
                            status = await self._client.get_network(self.info.id)
                    break
                except TimeoutError as e:
                    if attempt == 0:
                        continue
                    raise SandboxError(
                        "prime egress policy was not applied within 90s on sandbox "
                        f"{self.info.id}; refusing to start the agent unrestricted"
                    ) from e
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
        await self._awake.wait()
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
        return PrimeProcess(process, self)

    async def attach_exec(
        self,
        runtime: Runtime,
        state: dict[str, Any],
    ) -> RuntimeProcess:
        del runtime
        session_uuid = state["session_uuid"]
        after_sequence = int(state.get("after_sequence", 0))
        exit_code = state.get("exit_code")
        proc = None
        if exit_code is None:
            await self._awake.wait()
            try:
                proc = await _attach_process_at(
                    self._client,
                    self.info.id,
                    session_uuid,
                    after_sequence=after_sequence,
                )
            except Exception as e:
                raise SandboxError(f"prime streaming attach failed: {e}") from e
        return PrimeProcess(
            proc,
            self,
            session_uuid=session_uuid,
            after_sequence=after_sequence,
            pending_stdout=list(state.get("pending_stdout") or ()),
            pending_stderr=list(state.get("pending_stderr") or ()),
            exit_code=int(exit_code) if exit_code is not None else None,
        )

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
        workdir = self.config.workdir
        target = path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"
        try:
            with tempfile.TemporaryDirectory() as directory:
                download = Path(directory) / "download"
                await self._client.download_file(self.info.id, target, str(download))
                return await asyncio.to_thread(download.read_bytes)
        except Exception as e:
            raise SandboxError(f"read {path!r}: {e}") from e

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        await self._awake.wait()
        # The gateway creates missing parents and uploads binary data without command-line
        # limits. Resolve relative paths here because uploads do not use this runtime's workdir.
        workdir = self.config.workdir
        target = path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"
        if runtime.user is None:
            try:
                await self._client.upload_bytes(
                    self.info.id, target, data, filename=PurePosixPath(target).name
                )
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
        # Best-effort, idempotent teardown: delete the sandbox (the costly resource). Runs via
        # `stop`, shielded from cancellation, so it fires on success, error, and Ctrl-C.
        client, self._client = self._client, None  # `_client` is the idempotency guard
        if client is None:
            return
        try:
            try:
                if self.info.id is not None:  # keep info.id available after teardown
                    await client.delete(self.info.id)
            except Exception as e:  # noqa: BLE001 - provider teardown is best-effort
                logger.warning(
                    "Failed to delete prime runtime %s - %s: %s",
                    self.info.id,
                    type(e).__name__,
                    e,
                )
            if self._expose_network_id is not None:
                try:
                    await client.delete_lan_network(self._expose_network_id)
                    self._expose_network_id = None
                except Exception as e:  # noqa: BLE001 - provider teardown is best-effort
                    logger.warning(
                        "Failed to delete LAN network %s - %s: %s",
                        self._expose_network_id,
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
