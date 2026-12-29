"""RuntimeBackend ownership and provider operations."""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import io
import os
import shlex
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel
from pydantic_config import BaseConfig

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.utils.aio import loop_lock, run_shielded
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.runtimes import RuntimeInfo
    from verifiers.v1.runtimes.deployment import Deployment
    from verifiers.v1.runtimes.runtime import Runtime

logger = get_logger(__name__)

# Ensure `uv` supports `--script` commands. Prefer pip on Python images, then fall back to
# downloading uv directly into ~/.local/bin (unmanaged so no shared receipt is written under
# $HOME/.config/uv when root and an agent user share HOME).
_INSTALL_CURL = (  # only when the image has no downloader; needs a known package manager
    "{ command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1; } "
    "|| { apt-get update -qq && apt-get install -y -qq curl ca-certificates; } "
    "|| apk add --no-cache curl ca-certificates"
)
_DOWNLOAD_UV = (
    "{ command -v curl >/dev/null 2>&1 && curl -LsSf https://astral.sh/uv/install.sh "
    '| UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh; } '
    "|| { command -v wget >/dev/null 2>&1 && wget -qO- https://astral.sh/uv/install.sh "
    '| UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh; } '
    '|| { py=$(command -v python3 || command -v python) && "$py" -c \''
    "import io, os, platform, tarfile, urllib.request; "
    "m = platform.machine().lower(); s = platform.system(); "
    'arch = "aarch64" if m in ("aarch64", "arm64") else "x86_64"; '
    'target = f"{arch}-apple-darwin" if s == "Darwin" else f"{arch}-unknown-linux-musl"; '
    'req = urllib.request.Request(f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.tar.gz", headers={"User-Agent": "verifiers"}); '
    'dest = os.path.expanduser("~/.local/bin"); os.makedirs(dest, exist_ok=True); '
    'tf = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(req, timeout=60).read()), mode="r:gz"); '
    '[open(os.path.join(dest, os.path.basename(e.name)), "wb").write(tf.extractfile(e).read()) and os.chmod(os.path.join(dest, os.path.basename(e.name)), 0o755) for e in tf if e.isfile()]'
    "'; }"
)
_ENSURE_UV = (
    'export PATH="$HOME/.local/bin:$PATH" UV_INSTALL_DIR="$HOME/.local/bin"; '
    "uv_supports_scripts() { "
    "uv sync --help 2>/dev/null | grep -q -- '--script' "
    "&& uv python find --help 2>/dev/null | grep -q -- '--script'; }; "
    "uv_supports_scripts "
    "|| { pip install -q -U --user uv 2>/dev/null && hash -r && uv_supports_scripts; } "
    f"|| {{ {{ {_INSTALL_CURL}; {_DOWNLOAD_UV}; }} && hash -r && uv_supports_scripts; }}"
)

# The single port a local sandbox runtime forwards to host loopback for a server
# hosted in it, e.g. Docker's published port. A server placed in such a runtime
# binds this (on 0.0.0.0) and is reached at the URL `local_service_url` returns.
SERVICE_PORT = 8000


@dataclass(frozen=True)
class ProgramResult:
    exit_code: int
    stdout: str
    stderr: str

    @classmethod
    def from_bytes(
        cls, code: int, stdout: bytes | bytearray, stderr: bytes | bytearray
    ) -> ProgramResult:
        return cls(
            code, stdout.decode(errors="replace"), stderr.decode(errors="replace")
        )


@dataclass(frozen=True)
class RuntimeLoss:
    """A runtime its provider reports gone, as the provider explains it."""

    cause: str
    infra: bool
    """Whether the provider's own infrastructure lost it, such as a lost host."""
    evidence: dict = field(default_factory=dict)


class RuntimeProcess(ABC):
    """A process whose stdio streams across a runtime boundary."""

    # Providers may store streams directly or open a new reader on access.
    if TYPE_CHECKING:

        @property
        def stdout(self) -> AsyncIterator[bytes]: ...

        @property
        def stderr(self) -> AsyncIterator[bytes]: ...

    @abstractmethod
    async def write(self, data: bytes) -> None:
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


async def _drain(stream: AsyncIterator[bytes], max_bytes: int | None = None) -> bytes:
    with io.BytesIO() as data:
        async for chunk in stream:
            if max_bytes is not None and data.tell() + len(chunk) > max_bytes:
                raise SandboxError("read stream exceeded its byte limit")
            data.write(chunk)
        return data.getvalue()


async def collect_tail(
    stream: AsyncIterator[bytes], limit: int = OUTPUT_TAIL_BYTES
) -> bytearray:
    """Drain continuously but retain only the last `limit` bytes (default 10 MiB)."""
    data = bytearray()
    async for chunk in stream:
        if limit <= 0:
            continue
        data.extend(chunk[-limit:])
        del data[:-limit]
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
    return ProgramResult.from_bytes(exit_code, stdout, stderr)


def read_argv(path: str, max_bytes: int | None) -> list[str]:
    command = ["cat"] if max_bytes is None else ["head", "-c", str(max_bytes)]
    return [*command, "--", path]


def background_command(argv: list[str], log: str) -> str:
    return f"exec {shlex.join(argv)} > {shlex.quote(log)} 2>&1 < /dev/null"


def network_fields(policy: NetworkPolicyConfig) -> dict[str, list[str]]:
    """A policy may itself be a runtime config. Never copy unrelated fields."""
    return {"allow": policy.allow, "block": policy.block}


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
# shielded against cancellation. If the loop exits before teardown finishes, a
# synchronous atexit hook cleans up any runtimes still tracked in `_LIVE`.
_LIVE: weakref.WeakSet[RuntimeBackend] = weakref.WeakSet()
_AFTER_CLEANUP: set[tuple[int, Callable[[], None]]] = set()
_atexit_armed = False


def register(backend: RuntimeBackend) -> None:
    """Track a runtime so the atexit hook can free it if a signal cuts its `finally` short.
    Weak, so a finished rollout's runtime drops out on its own; arms the hook once."""
    _LIVE.add(backend)
    _arm_atexit()


def register_after_cleanup(callback: Callable[[], None]) -> Callable[[], None]:
    """Run after runtime cleanup in this process. Return an unregister function."""
    entry = (os.getpid(), callback)
    _AFTER_CLEANUP.add(entry)
    _arm_atexit()
    return lambda: _AFTER_CLEANUP.discard(entry)


def _arm_atexit() -> None:
    global _atexit_armed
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
    for owner, callback in list(_AFTER_CLEANUP):
        if owner == os.getpid():
            with contextlib.suppress(Exception):
                callback()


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


@dataclass
class ScriptCache:
    """PEP 723 environments on one filesystem, keyed by script path."""

    interpreters: dict[str, str] = field(default_factory=dict)
    locks: dict[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = field(
        default_factory=dict
    )
    ready: set[str] = field(default_factory=set)

    def lock(self, path: str) -> asyncio.Lock:
        return loop_lock(self.locks, path)


@dataclass
class RuntimeCache:
    """Framework state for one provisioned resource."""

    scripts: ScriptCache = field(default_factory=ScriptCache)
    workspace_worker: str | None = None
    harness_worker: str | None = None
    mcp_workdir: str | None = None
    mcp_sources: dict[str, str] = field(default_factory=dict)
    mcp_shared: bool = False
    mcp_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def require_separate_harness(
    harness: RuntimeBackend | None, workspace: RuntimeBackend
) -> None:
    """Two views of one resource cannot isolate the harness from task code."""
    if (
        harness is None
        or harness is workspace
        or (
            harness.info.id
            and harness.type == workspace.type
            and harness.info.id == workspace.info.id
        )
    ):
        raise ValueError(
            "the harness requires its own runtime apart from the workspace"
        )


class WorkspaceNetworkRestoreError(SandboxError):
    """A borrowed workspace may still have the borrower's egress permissions."""


InfoT = TypeVar("InfoT", bound="RuntimeInfo")


class RuntimeBackend(ABC, Generic[InfoT]):
    """Provider implementation for one container, VM, or local execution environment.

    A backend implements `start`, `exec`, `write`, and `cleanup` or `teardown`, and
    may override `run`, `read`, `local_service_url`, `prepare_execution`, and `host_url`. Its
    `SUPPORTS_*` flags declare optional features. Tasks and harnesses use it through
    `Runtime` views (`bind`), which add user and environment bindings.
    """

    is_local: ClassVar[bool] = False
    """Whether this runtime exchanges host-local URLs without a public tunnel, as
    subprocess and docker do. Remote runtimes use a host `Tunnel` inward."""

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

    SUPPORTS_COMPOSE: ClassVar[bool] = False
    """Whether the runtime can run a task's Docker Compose services."""

    # Prime mounts /tmp separately, so image-baked scripts must live on the rootfs.
    scripts_dir: ClassVar[str] = "/var/tmp/vf-scripts"
    """Digest-keyed PEP 723 scripts inside the runtime. Sandboxes own their `/tmp`;
    the host subprocess runtime overrides this with its per-user cache."""

    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False
    """Whether `snapshot` captures the box's memory with its files, so a new box
    continues the processes of the old one (`restore_config`, `attach`)."""

    info: InfoT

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
        self._workspace_routes: dict[
            object, tuple[NetworkPolicyConfig, tuple[str, ...]]
        ] = {}
        self._borrowed_base_policy: NetworkPolicyConfig | None = None
        self._workspace_network_lock = asyncio.Lock()
        self._started_restricted: bool | None = None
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

    def deploy(self, **kwargs) -> Deployment:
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
        script = (
            "t=$(mktemp) || exit 1; trap 'rm -f \"$t\"' EXIT; "
            '"$@" > "$t" || exit 1; base64 < "$t"'
        )
        result = await runtime.run(
            ["sh", "-c", script, "sh", *read_argv(path, max_bytes)], {}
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

        async def update_routes(new_routes: list[str]) -> None:
            async with self._workspace_network_lock:
                if key not in self._workspace_routes or self.stopped:
                    return
                current_policy, _ = self._workspace_routes[key]
                self._workspace_routes[key] = (current_policy, tuple(new_routes))
                active_policy, _ = next(reversed(self._workspace_routes.values()))
                await self._apply_workspace_network(active_policy)

        try:
            async with self._workspace_network_lock:
                if borrowed and not self._workspace_routes:
                    self._borrowed_base_policy = NetworkPolicyConfig(
                        **network_fields(self.active_network or self.config)
                    )
                self._workspace_routes[key] = (policy, tuple(routes))
                await self._apply_workspace_network(policy)
            yield update_routes
        finally:
            async with self._workspace_network_lock:
                self._workspace_routes.pop(key, None)
                if not self.stopped:
                    restore: NetworkPolicyConfig | None = None
                    if self._workspace_routes:
                        restore, _ = next(reversed(self._workspace_routes.values()))
                    elif self._borrowed_base_policy is not None:
                        restore, self._borrowed_base_policy = (
                            self._borrowed_base_policy,
                            None,
                        )
                    if restore is not None:
                        try:
                            await self._apply_workspace_network(restore)
                        except Exception as exc:
                            raise WorkspaceNetworkRestoreError(
                                f"Failed to restore borrowed workspace egress: {exc}"
                            ) from exc

    async def _apply_workspace_network(self, policy: NetworkPolicyConfig) -> None:
        # The caller holds the lock across the provider update. Multiple borrows,
        # including a nested judge, must retain every live evaluator endpoint.
        hosts = set()
        fields = network_fields(policy)
        wildcard = "*" in policy.allow
        for _, routes in self._workspace_routes.values():
            for route in routes:
                parsed = urlsplit(route)
                scheme, host = parsed.scheme, parsed.hostname
                if scheme not in ("http", "https") or not host:
                    raise SandboxError("workspace has an invalid control-plane route")
                if wildcard:
                    if not host.endswith(".sandbox.internal"):
                        hosts.add(host)
                else:
                    port = parsed.port or (443 if scheme == "https" else 80)
                    if policy.permits(scheme, host, port):
                        raise SandboxError(
                            "task network allowlist includes a framework endpoint"
                        )
        if wildcard:
            fields["block"] = list(dict.fromkeys([*policy.block, *sorted(hosts)]))
        effective = type(self.config).model_validate(self.config.model_dump() | fields)
        if effective.network_restricted:
            await self.prepare_execution([], effective)
        else:
            await self.prepare_execution(None)
        if self._started_restricted is None:
            self._started_restricted = self.network_restricted
        # The config describes task requirements; the trace records the applied rules.
        self.config = self.config.model_copy(update=network_fields(policy))
        self.info = self.info.model_copy(update=network_fields(effective))
        self.active_network = policy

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
        """Whether the current task policy filters egress."""
        config = self.config
        return isinstance(config, NetworkPolicyConfig) and config.network_restricted

    @property
    def published_port(self) -> int | None:
        """A fixed service port published to host loopback at startup, if any."""
        return None

    def local_service_url(self, port: int) -> str:
        """Host-loopback URL for a service in a local runtime."""
        if not self.is_local:
            raise ValueError(f"{self.type} runtime has no host-local service URL")
        return f"http://127.0.0.1:{port}"
