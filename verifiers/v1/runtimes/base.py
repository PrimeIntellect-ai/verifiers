"""RuntimeBackend ownership and provider operations."""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import logging
import shlex
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import urlsplit

from pydantic import BaseModel
from pydantic_config import BaseConfig

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

logger = get_logger(__name__)

# Ensure `uv` supports `--script` commands. Prefer pip on Python images, then fall back to
# downloading uv directly into ~/.local/bin (unmanaged so no shared receipt is written under
# $HOME/.config/uv when root and an agent user share HOME).
_DOWNLOAD_UV = (
    "{ command -v curl >/dev/null 2>&1 && curl -LsSf https://astral.sh/uv/install.sh "
    '| UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh; } '
    "|| $(command -v python3 || command -v python) -c '"
    "import io, os, platform, tarfile, urllib.request; "
    "m = platform.machine().lower(); s = platform.system(); "
    'arch = "aarch64" if m in ("aarch64", "arm64") else "x86_64"; '
    'target = f"{arch}-apple-darwin" if s == "Darwin" else f"{arch}-unknown-linux-musl"; '
    'req = urllib.request.Request(f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.tar.gz", headers={"User-Agent": "verifiers"}); '
    'dest = os.path.expanduser("~/.local/bin"); os.makedirs(dest, exist_ok=True); '
    'tf = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(req, timeout=60).read()), mode="r:gz"); '
    '[open(os.path.join(dest, os.path.basename(e.name)), "wb").write(tf.extractfile(e).read()) and os.chmod(os.path.join(dest, os.path.basename(e.name)), 0o755) for e in tf if e.isfile()]'
    "'"
)
_ENSURE_UV = (
    'export PATH="$HOME/.local/bin:$PATH" UV_INSTALL_DIR="$HOME/.local/bin"; '
    "uv_supports_scripts() { "
    "uv sync --help 2>/dev/null | grep -q -- '--script' "
    "&& uv python find --help 2>/dev/null | grep -q -- '--script'; }; "
    "uv_supports_scripts "
    "|| { pip install -q -U --user uv 2>/dev/null && hash -r && uv_supports_scripts; } "
    f"|| {{ {_DOWNLOAD_UV} && hash -r && uv_supports_scripts; }}"
)

# The single port a sandbox runtime forwards out for a server hosted in it, e.g. a host
# loopback port on Docker. A server placed in such
# a runtime binds this (on 0.0.0.0) and is reached at the URL `expose` returns.
SERVICE_PORT = 8000


@dataclass(frozen=True)
class ProgramResult:
    exit_code: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class RuntimeLoss:
    """A runtime its provider reports gone, as the provider explains it."""

    cause: str
    infra: bool
    """Whether the provider's own infrastructure lost it, such as a lost host."""
    evidence: dict = field(default_factory=dict)


class RuntimeProcess(ABC):
    """A process whose stdio streams across a runtime boundary."""

    stdout: AsyncIterator[bytes]
    stderr: AsyncIterator[bytes]

    @abstractmethod
    async def write(self, data: bytes, *, input_uuid: str | None = None) -> None:
        pass

    @abstractmethod
    async def wait(self) -> int:
        pass

    @abstractmethod
    async def poll(self) -> int | None:
        """Return the underlying process's exit code without waiting for it to exit."""

    @abstractmethod
    async def terminate(self) -> None:
        pass

    @abstractmethod
    async def kill(self) -> None:
        pass

    async def abandon(self) -> None:
        """Release local client resources without remote signals when the VM is stopping."""

    async def detach(self) -> bool:
        """Release the stream while leaving the remote process running for `reattach()`."""
        return False

    async def reattach(self) -> None:
        """Reconnect a detached process stream after a VM pause/resume or restore."""


OUTPUT_TAIL_BYTES = 10 * 1024 * 1024


async def _drain(stream: AsyncIterator[bytes]) -> bytes:
    return b"".join([chunk async for chunk in stream])


async def collect_tail(stream: AsyncIterator[bytes]) -> bytearray:
    """Drain continuously but retain only the last 10 MiB of command output."""
    data = bytearray()
    async for chunk in stream:
        data.extend(chunk[-OUTPUT_TAIL_BYTES:])
        del data[:-OUTPUT_TAIL_BYTES]
    return data


async def collect_process(
    process: RuntimeProcess,
    *,
    collect: Callable[[AsyncIterator[bytes]], Awaitable[bytes | bytearray]] = _drain,
    stdin: bytes = b"",
) -> ProgramResult:
    """Drain while sending input and reap the process, including on cancellation."""
    tasks = (
        asyncio.ensure_future(collect(process.stdout)),
        asyncio.ensure_future(collect(process.stderr)),
        asyncio.create_task(process.wait()),
    )
    drain = asyncio.gather(*tasks)

    async def stop() -> None:
        # Keep draining while stopping the guest. A full output pipe can
        # prevent Docker from completing even the exec that sends the signal.
        try:
            async with asyncio.timeout(5):
                await process.kill()
                await drain
        except Exception:  # noqa: BLE001 - preserve the original command failure
            await process.abandon()
        finally:
            # On a stream error gather leaves its other readers running.
            for task in tasks:
                task.cancel()
            await asyncio.gather(drain, *tasks, return_exceptions=True)

    try:
        for offset in range(0, len(stdin), 65536):
            await process.write(stdin[offset : offset + 65536])
        stdout, stderr, exit_code = await asyncio.shield(drain)
    except BaseException:
        with contextlib.suppress(Exception):
            await run_shielded(stop())
        raise
    return ProgramResult(
        exit_code, stdout.decode(errors="replace"), stderr.decode(errors="replace")
    )


def parse_gpu(gpu: str | None) -> tuple[str | None, int]:
    """A GPU spec -> (type, count) for providers that want them split:
    "A100" -> ("A100", 1), "A100:2" -> ("A100", 2), "2" -> (None, 2) (count only,
    provider-chosen type), None/"" -> (None, 0)."""
    if not gpu:
        return None, 0
    head, _, tail = gpu.partition(":")
    if tail:
        return head, int(tail)
    if head.isdigit():
        return None, int(head)
    return head, 1


# `stop()` frees a runtime's external resource on the normal path (the rollout's `finally`),
# shielded so a Ctrl-C / SIGTERM task cancellation can't cut it short. A second Ctrl-C
# raises KeyboardInterrupt out of the event loop itself — no task-level shield survives
# that — so runtimes are also tracked in `_LIVE` and freed by a *synchronous* `atexit`
# hook (`cleanup`), sync because the loop is gone at interpreter shutdown. SIGKILL runs
# none of this.
_LIVE: weakref.WeakSet[RuntimeBackend] = weakref.WeakSet()
_atexit_armed = False


def register(backend: RuntimeBackend) -> None:
    """Track a runtime so the atexit hook can free it if a signal cuts its `finally` short.
    Weak, so a finished rollout's runtime drops out on its own; arms the hook once."""
    global _atexit_armed
    _LIVE.add(backend)
    if not _atexit_armed:
        _atexit_armed = True
        atexit.register(cleanup_at_exit)


def cleanup_at_exit() -> None:
    """Synchronously free any runtime still live at interpreter shutdown — a Ctrl-C /
    SIGTERM cancelled its `finally` mid-teardown. Sync on purpose (the event loop is gone);
    best-effort and idempotent (a clean `stop` already ran it)."""
    for backend in list(_LIVE):
        with contextlib.suppress(Exception):
            backend.cleanup()


class BaseRuntimeInfo(BaseConfig):
    id: str | None = None
    borrowed: bool = False
    """Whether the run was placed into a live box owned by someone else
    (`Agent.run(runtime=...)`) rather than provisioning its own."""


class Snapshot(BaseModel):
    """A snapshot of a box's files and memory (`RuntimeBackend.snapshot`). A new box
    made from it (`restore_config`) continues every process where the snapshot stopped
    it; any number of boxes can."""

    id: str
    """The provider's id for the snapshot."""


@dataclass
class Program:
    """A harness's main program, as its runtime started it
    (`Runtime.run(..., program=)`). A box that boots from a memory snapshot still runs
    it, and `Runtime.attach` waits for it there."""

    job: dict[str, Any] | None = None
    """The provider's handle of the program while it runs; None before and after."""


current_program: ContextVar[Program | None] = ContextVar(
    "vf_current_program", default=None
)
"""The `Program` of the harness segment this task runs (`HarnessSession.turn`), for the
launch that runs the segment's main program."""


@dataclass
class RuntimeCache:
    """Framework state for one provisioned resource, kept off the backend contract:
    prepared uv scripts and the tool-server sources installed into it."""

    uv_interpreters: dict[str, str] = field(default_factory=dict)
    uv_locks: dict[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = field(
        default_factory=dict
    )
    uv_ready: set[str] = field(default_factory=set)
    """Users (`""` for the runtime's own) whose uv bootstrap succeeded."""
    uv_bootstrap_locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = field(
        default_factory=dict
    )
    """Held by a script preparation that may bootstrap uv: two bootstraps at once race
    (concurrent `pip install --user`, downloads to one path, apt's lock)."""
    curl_ready: bool = False
    mcp_workdir: str | None = None
    mcp_sources: set[str] = field(default_factory=set)
    mcp_shared: bool = False
    mcp_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    setup_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    system_python: str | None = None
    arch: str | None = None
    installed: set[str] = field(default_factory=set)

    def uv_lock(self, path: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        locks = self.uv_locks.get(loop)
        if locks is None:
            for stale in [k for k in list(self.uv_locks) if k.is_closed()]:
                self.uv_locks.pop(stale, None)
            locks = self.uv_locks.setdefault(loop, {})
        lock = locks.get(path)
        if lock is None:
            lock = locks[path] = asyncio.Lock()
        return lock

    def uv_bootstrap_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self.uv_bootstrap_locks.get(loop)
        if lock is None:
            for stale in [k for k in list(self.uv_bootstrap_locks) if k.is_closed()]:
                self.uv_bootstrap_locks.pop(stale, None)
            lock = self.uv_bootstrap_locks.setdefault(loop, asyncio.Lock())
        return lock


class RuntimeBackend(ABC):
    """Provider implementation for one container, VM, or local execution environment.

    A backend implements `start`, `exec`, `write`, and `cleanup` or `teardown`, and
    may override `run`, `read`, `expose`, `prepare_execution`, and `host_url`. Its
    `SUPPORTS_*` flags declare optional features. Tasks and harnesses use it through
    `Runtime` views (`bind`), which add user and environment bindings.
    """

    is_local: bool = False
    """Whether this runtime exchanges host-local URLs without a public tunnel, as
    subprocess and docker do. Remote runtimes use a host `Tunnel` inward plus `expose`
    outward."""

    SUPPORTS_TASK_IMAGES: ClassVar[bool] = False
    """Whether the runtime boots a task image in its own filesystem. Tasks with an image,
    container-only harnesses, and isolated grading require it."""

    SUPPORTS_USER_SWITCHING: ClassVar[bool] = False
    """Whether handles can bind another existing user."""

    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = False
    """Whether `verify_stopped` can confirm the provider resource was terminated."""

    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = False
    """Whether a positive `config.memory` enforces a runtime-wide memory ceiling."""

    SUPPORTS_DISK_LIMIT: ClassVar[bool] = False
    """Whether a positive `config.disk` enforces a runtime-wide storage ceiling."""

    SUPPORTS_PORT_EXPOSURE: ClassVar[bool] = False
    """Whether `expose` can publish a port inside this runtime to the outside, so a
    server here is reachable from another runtime."""

    SUPPORTS_COMPOSE: ClassVar[bool] = False
    """Whether the runtime can run a task's Docker Compose services."""

    # Prime mounts /tmp separately, so image-baked scripts must live on the rootfs.
    scripts_dir: ClassVar[str] = "/var/tmp/vf-scripts"
    """Digest-keyed PEP 723 scripts inside the runtime. Sandboxes own their `/tmp`;
    the host subprocess runtime overrides this with its per-user cache."""

    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False
    """Whether `snapshot` captures the box's memory with its files, so a new box
    continues the processes of the old one (`restore_config`, `attach`)."""

    info: BaseRuntimeInfo

    def __init__(self, name: str | None = None) -> None:
        self.name = name or f"vf-{uuid.uuid4().hex[:12]}"
        # Per-run task values live on the runtime rather than its serializable config/info.
        # Explicit process values (model credentials, proxy settings, etc.) override these.
        self.env: dict[str, str] = {}
        self.active_network: NetworkPolicyConfig | None = None
        """Latest network policy applied via `Runtime.set_network`, if overridden."""
        self.cache = RuntimeCache()
        self.stray_snapshots: list[Snapshot] = []
        """Snapshots this box took that never became restorable (a failed or cancelled
        durability wait), so no trace records them; freed after the box is gone."""
        self._setup_claimed = False
        self._workspace_routes: dict[object, tuple[str, ...]] = {}
        self._workspace_network_lock = asyncio.Lock()
        self._background: list[RuntimeProcess] = []
        self._stop_task: asyncio.Task[None] | None = None
        self.stopped = False
        """Whether teardown has begun (set by `stop`). A stopped runtime is dead: a rollout
        refuses to borrow one — the owner tore it down, so any use is a lifetime bug in the
        borrowing program, caught up front instead of failing opaquely mid-harness."""

    def bind(self, *, env: Mapping[str, str] | None = None) -> Runtime:
        """Access this resource with immutable bindings; does not provision anything."""
        from verifiers.v1.runtimes.runtime import Runtime

        return Runtime(self, env=self.env if env is None else env)

    def deploy(self, **kwargs):
        from verifiers.v1.runtimes.deployment import Deployment

        return Deployment(self, **kwargs)

    @property
    def type(self) -> str:
        return self.config.type

    @abstractmethod
    async def start(self) -> None:
        pass

    async def snapshot(
        self, taken: Callable[[Snapshot], None] | None = None
    ) -> Snapshot:
        """Snapshot the box's files and memory. The box stops while the snapshot is
        taken and runs again when this returns; its connections to the outside may be
        dead by then. `taken` gets the snapshot as soon as the provider names it,
        before the box has stopped; a snapshot that fails after that still raises
        here. The snapshot becomes restorable only later (`wait_snapshot`)."""
        raise NotImplementedError(f"{type(self).__name__} does not support snapshots")

    def snapshot_pace(self, vms: int = 1) -> AbstractAsyncContextManager[Any]:
        """Entered around a snapshot and what holds the box for it: a backend that
        paces snapshots (`snapshots_per_min`) waits for its turn here, before the box
        is held. `vms` counts the VMs that stop together (the box and its tool server
        VMs), each one snapshot of the pace."""
        return contextlib.nullcontext()

    async def attach(
        self,
        runtime: Runtime,
        job: dict[str, Any],
        *,
        program: Program | None = None,
    ) -> ProgramResult:
        """Wait for a program that a box started before the memory snapshot this box
        booted from (`Program.job`), and return its result like `run`."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support memory snapshots"
        )

    async def wait_snapshot(self, snapshot: Snapshot) -> int | None:
        """Wait until `snapshot` is restorable and return its stored size in bytes,
        when the provider reports it. Raises if it never becomes restorable. The box
        must stay alive until then: its teardown fails a pending snapshot."""
        raise NotImplementedError(f"{type(self).__name__} does not support snapshots")

    async def discard_snapshots(self, snapshots: list[Snapshot]) -> list[str]:
        """Free snapshots nothing will restore from and return the ids it freed.
        Best-effort: a provider may refuse one a live box still needs (prime: the
        newest one of a running box)."""
        return await self.discard(snapshots)

    @classmethod
    async def discard(cls, snapshots: list[Snapshot]) -> list[str]:
        """`discard_snapshots` without a box: for an owner that holds snapshots past
        the boxes that took them (`Checkpoint.pinned`)."""
        return []

    @classmethod
    async def wait_restorable(cls, snapshot: Snapshot) -> None:
        """Wait until a new box can continue `snapshot`, without a box of this kind:
        for a restore whose box is made later, under a stricter budget."""

    @classmethod
    def restore_config(cls, config: Any, snapshot: Snapshot) -> Any:
        """The runtime config for a new box that continues `snapshot` instead of
        booting the task's image."""
        raise NotImplementedError(f"{cls.__name__} does not support snapshots")

    async def stop(self) -> None:
        """Free the provisioned resource on the normal path (the owner's `finally`),
        shielded from cancellation: a Ctrl-C / SIGTERM cancels that `finally` mid-await,
        and an interrupted teardown leaks the container / paid sandbox. Runs `teardown`
        to completion, then re-raises the cancellation. Framework method — override
        `teardown`, not this."""
        self.stopped = True  # before the await: no new borrows once teardown begins
        if self._stop_task is None:

            async def _run_stop() -> None:
                started = time.perf_counter()
                await self.teardown()
                # A local runtime's id is its working directory; its last part is the name.
                logger.debug(
                    "Stopped %s runtime %s in %s",
                    self.config.type,
                    (self.info.id or self.name).rsplit("/", 1)[-1],
                    format_time(time.perf_counter() - started),
                )

            self._stop_task = asyncio.create_task(_run_stop())
        await run_shielded(self._stop_task)

    async def teardown(self) -> None:
        """Free the provisioned resource, off the event loop. Override only for teardown
        that must be async (e.g. a remote API call); `stop` shields it from cancellation.
        Best-effort and idempotent, like `cleanup`. An override must not consume state
        `cleanup` keys off before its first await: if the event loop dies mid-teardown
        (second Ctrl-C), the atexit backstop must still find the resource."""
        try:
            # Stop background commands before removing their working directory.
            for process in self._background:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(5):
                        await process.kill()
                        await process.wait()
            self._background.clear()
        finally:
            await asyncio.to_thread(self.cleanup)

    def cleanup(self) -> None:
        """Synchronously free the provisioned resource — best-effort and idempotent. The
        source of truth for teardown: usable from the atexit backstop where async machinery
        is dead, and run off the event loop by `stop` on the normal path. Default no-op."""

    async def verify_stopped(self) -> None:
        """Confirm provider termination after `stop`, or raise without returning a
        result whose safety depends on cleanup. Ordinary rollout cleanup remains
        best-effort; callers that execute untrusted submissions use this check."""
        raise SandboxError(f"the {self.type} runtime cannot confirm termination")

    @abstractmethod
    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        """Start `argv` as `runtime.user` in the working directory, with
        `runtime.process_env(env)`, and return a handle that streams its stdio."""

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        """Run `argv` to completion. Override when the provider has a cheaper or sturdier
        blocking call; the default drains an `exec`, with stdin closed."""
        process = await self.exec(
            runtime, ["sh", "-c", 'exec "$@" < /dev/null', "sh", *argv], env
        )
        return await collect_process(process)

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        """Start `argv` with its combined output in `log`, a path in the working
        directory, and return; it runs until teardown ends the runtime. The default
        keeps an `exec` handle open for the process's life. Override when the provider
        runs detached jobs, so a long-lived server holds no client connection."""
        script = f'exec "$@" > {shlex.quote(log)} 2>&1 < /dev/null'
        process = await self.exec(runtime, ["sh", "-c", script, "sh", *argv], env)
        # Prune in place: another start can append while `poll` awaits.
        self._background.append(process)
        for handle in list(self._background):
            if await handle.poll() is not None and handle in self._background:
                self._background.remove(handle)

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        """Read at most `max_bytes` bytes at the source, or the whole file if None.

        Overrides must accept `max_bytes` and enforce it before transferring data.
        `Runtime.read` checks for overflow using one extra byte. The default reads
        through `run`, base64-encoded because `run` returns decoded text.
        """
        # Through a temp file, not a pipe: `head | base64` exits with base64's 0
        # even when the path is missing, and a missing file must raise here just
        # as it does from a native binary read.
        result = await runtime.run(
            [
                "sh",
                "-c",
                (
                    "t=$(mktemp) || exit 1; "
                    'if [ -n "$1" ]; then head -c "$1" -- "$2"; else cat -- "$2"; fi '
                    '> "$t" || { rm -f "$t"; exit 1; }; '
                    'base64 < "$t"; rc=$?; rm -f "$t"; exit $rc'
                ),
                "sh",
                "" if max_bytes is None else str(max_bytes),
                path,
            ],
            {},
        )
        if result.exit_code:
            raise SandboxError(f"read {path!r}: {result.stderr.strip()[-500:]}")
        return base64.b64decode(result.stdout)

    @abstractmethod
    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        """Write `data` to `path`, creating parent directories."""

    def host_url(self, url: str) -> str:
        """The URL a program inside this runtime uses to reach a host-bound `url`."""
        return url

    async def prepare_setup(self) -> None:
        """Open egress for trusted setup when reusing a restricted runtime."""
        if not self.network_restricted:
            return
        async with self._workspace_network_lock:
            if self._setup_claimed and not self._workspace_routes:
                await self.prepare_execution(None)
            self._setup_claimed = True

    @contextlib.asynccontextmanager
    async def workspace_network(
        self, policy: NetworkPolicyConfig, routes: list[str], *, borrowed: bool
    ):
        """Reserve evaluator routes while a rollout uses this workspace."""
        if not routes:
            raise SandboxError("workspace has no control-plane routes")
        key = object()
        previous_policy: NetworkPolicyConfig | None = None
        try:
            async with self._workspace_network_lock:
                if borrowed:
                    previous_policy = NetworkPolicyConfig(
                        allow=list(self.config.allow),
                        block=list(self.config.block),
                    )
                self._workspace_routes[key] = tuple(routes)
                await self._apply_workspace_network(policy)
            yield
        finally:
            async with self._workspace_network_lock:
                self._workspace_routes.pop(key, None)
                if borrowed and not self.stopped:
                    assert previous_policy is not None
                    try:
                        await self._apply_workspace_network(previous_policy)
                    except Exception:
                        logger.warning(
                            "Failed to restore borrowed workspace egress",
                            exc_info=logger.isEnabledFor(logging.DEBUG),
                        )

    async def _apply_workspace_network(self, policy: NetworkPolicyConfig) -> None:
        # The caller holds the lock across the provider update. Multiple borrows,
        # including a nested judge, must retain every live evaluator endpoint.
        hosts = set()
        for routes in self._workspace_routes.values():
            for route in routes:
                parsed = urlsplit(route)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    raise SandboxError("workspace has an invalid control-plane route")
                if policy.allow != ["*"] and policy.permits(
                    parsed.scheme,
                    parsed.hostname,
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                ):
                    raise SandboxError(
                        "task network allowlist includes a framework endpoint"
                    )
                if not parsed.hostname.endswith(".sandbox.internal"):
                    hosts.add(parsed.hostname)
        block = (
            list(dict.fromkeys([*policy.block, *sorted(hosts)]))
            if policy.allow == ["*"]
            else policy.block
        )
        effective = type(self.config).model_validate(
            {**self.config.model_dump(), "allow": policy.allow, "block": block}
        )
        if effective.network_restricted:
            await self.prepare_execution([], effective)
        else:
            await self.prepare_execution(None)
        # The config describes task requirements; the trace records the applied rules.
        self.config = self.config.model_copy(
            update={"allow": policy.allow, "block": policy.block}
        )
        self.info.allow, self.info.block = effective.allow, effective.block

    async def lost(self) -> RuntimeLoss | None:
        """The provider's report that this runtime is gone; None while it runs, and
        whenever the provider cannot say: an unreachable provider proves nothing."""
        return None

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        """Last setup step, right before the agent starts. Restricted runtimes enforce
        their policy here, or `network` instead of it; `routes` identifies the
        interception and MCP endpoints. None restores unrestricted egress for another
        trusted setup phase."""

    @property
    def network_restricted(self) -> bool:
        """Whether the agent phase uses filtered networking (see `prepare_execution`)."""
        return (
            isinstance(self.config, NetworkPolicyConfig)
            and self.config.network_restricted
        )

    @property
    def published_port(self) -> int | None:
        """A fixed port this runtime exposes to the outside at startup, declared up front to the
        provider (some forward only ports named at creation). When set, a server placed
        here binds it instead of a host-chosen free port, and `expose` returns its public URL.
        `None` for runtimes whose services already sit on host loopback (subprocess),
        which pick a free port."""
        return None

    async def expose(self, port: int) -> str:
        """Publish a port running *inside this runtime* to a URL reachable from the host/outside.
        A runtime on the host network is reached at host loopback as is; a sandbox overrides
        this with its port exposure (e.g. a container engine's published port), torn
        down with the sandbox in `stop()`. The reverse of a
        host `Tunnel` (interception.tunnel, which reaches a host port from inside a runtime)."""
        return f"http://127.0.0.1:{port}"
