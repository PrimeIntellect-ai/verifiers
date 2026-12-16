"""Immutable process and file access bindings for a provisioned runtime."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import sys
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Any, Self

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.base import (
    _ENSURE_UV,
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
)


@lru_cache
def python_program(main: Path | ModuleType, *modules: ModuleType) -> bytes:
    """Build an isolated zipapp from a harness entry point and its VF imports."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as app:
        app.writestr(
            "__main__.py",
            main.read_bytes() if isinstance(main, Path) else inspect.getsource(main),
        )
        packages = set()
        for module in modules:
            path = PurePosixPath(*module.__name__.split(".")).with_suffix(".py")
            app.writestr(str(path), inspect.getsource(module))
            packages.update(parent for parent in path.parents if parent.parts)
        # Never import a local installation of verifiers or its package initializers.
        for package in packages:
            app.writestr(f"{package}/__init__.py", b"")
    return data.getvalue()


async def stage_program(
    runtime: Runtime,
    program: bytes,
    request: dict,
    *,
    prefix: str | None = None,
    python: str | None = None,
) -> list[str]:
    """The prepared interpreter gets a private request file, keeping prompts and keys off argv."""
    if python is None:
        python = sys.executable if runtime.type == "subprocess" else "python3"
    prefix = prefix or runtime.temp_path(f"vf-{uuid.uuid4().hex}")
    script, config = f"{prefix}.pyz", f"{prefix}.json"
    await asyncio.gather(
        runtime.write(script, program),
        runtime.write(config, json.dumps(request).encode()),
    )
    return [python, "-I", "-u", script, config]


async def run_control(runtime: Runtime, argv: list[str]) -> ProgramResult:
    """Keep health checks and cleanup independent of FUSE and a missing workdir."""
    from verifiers.v1.runtimes.backends.docker import DockerBackend
    from verifiers.v1.runtimes.backends.prime import PrimeBackend

    backend = getattr(runtime, "backend", None)
    if isinstance(backend, (DockerBackend, PrimeBackend)):
        return await backend.run(runtime, argv, {}, working_dir="/")
    return await runtime.run(argv, {})


async def start_control(
    runtime: Runtime,
    argv: list[str],
    env: dict[str, str],
    *,
    log: str,
    ready: str,
) -> None:
    """Wait inside the harness for the daemon's private Unix socket."""
    await runtime.run_background(
        [
            "sh",
            "-c",
            'ready=$1; shift; "$@" || touch "$ready.failed"',
            "vf",
            ready,
            *argv,
        ],
        env,
        log=log,
    )
    result = await run_control(
        runtime,
        [
            "timeout",
            "120",
            "sh",
            "-c",
            'until [ -S "$1" ]; do [ ! -e "$1.failed" ] || exit 1; sleep 0.05; done',
            "vf",
            ready,
        ],
    )
    if result.exit_code:
        tail = await run_control(runtime, ["tail", "-c", "2000", log])
        reason = "timed out" if result.exit_code == 124 else "failed"
        raise RuntimeError(
            f"harness daemon startup {reason}: {tail.stdout.strip() or result.stderr}"
        )


async def post_control(
    runtime: Runtime,
    socket: str,
    route: str,
    payload: dict[str, Any],
    *,
    program: Program | None = None,
    reply: str | None = None,
) -> ProgramResult:
    """POST to a private socket in the harness. Keep prompts and credentials off argv."""
    command = [
        "curl",
        "-qsS",
        "--fail-with-body",
        "--noproxy",
        "*",
        "--unix-socket",
        socket,
        "--header",
        "Content-Type: application/json",
        "--data-binary",
        "@-" if payload else "{}",
        f"http://localhost{route}",
    ]
    if reply:
        # A prompt's reply must survive a snapshot, even if it exceeds stdout limits.
        command.extend(["--output", reply])
    if payload:
        path = f"{socket}.{uuid.uuid4().hex}.json"
        await runtime.write(path, json.dumps(payload).encode())
        command = [
            "sh",
            "-ec",
            'exec < "$1"; rm -f -- "$1"; shift; exec "$@"',
            "vf-control",
            path,
            *command,
        ]
    if program is not None:
        return await runtime.run(command, {}, program=program)
    return await run_control(runtime, [*command, "--max-time", "120"])


@dataclass(frozen=True, eq=False)
class Runtime:
    """Command and file access with immutable user and environment bindings.

    Derived views share one backend, including provider state and lifecycle.
    Creating a view neither provisions a resource nor creates isolation:
    the backend enforces the selected user's permissions.
    """

    backend: RuntimeBackend
    env: Mapping[str, str] = field(default_factory=dict)
    user: str | None = None
    home: str | None = None

    def __post_init__(self) -> None:
        if self.user is not None and not self.backend.SUPPORTS_USER_SWITCHING:
            raise ValueError(
                f"the {self.backend.type} runtime cannot run as another user"
            )
        if self.user is None and self.home is not None:
            raise ValueError("home requires a user binding")
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))

    def with_env(self, env: Mapping[str, str]) -> Self:
        return replace(self, env=env)

    def with_user(self, user: str | None, home: str | None = None) -> Self:
        return replace(self, user=user, home=home if user is not None else None)

    async def user_ids(self) -> tuple[int, int]:
        """Return the effective uid and primary gid of this runtime view."""
        result = await self.run(["sh", "-ec", "id -u; id -g"], {})
        ids = result.stdout.split()
        if result.exit_code or len(ids) != 2 or not all(s.isdecimal() for s in ids):
            raise SandboxError(
                f"could not resolve runtime user: {result.stderr.strip()}"
            )
        return int(ids[0]), int(ids[1])

    def process_env(self, env: dict[str, str]) -> dict[str, str]:
        home = {} if self.home is None else {"HOME": self.home}
        return {**self.env, **home, **env}

    @property
    def config(self):
        return self.backend.config

    @property
    def info(self):
        return self.backend.info

    @property
    def name(self) -> str:
        return self.backend.name

    @property
    def type(self) -> str:
        return self.backend.type

    @property
    def is_local(self) -> bool:
        return self.backend.is_local

    @property
    def network_restricted(self) -> bool:
        return self.backend.network_restricted

    @property
    def published_port(self) -> int | None:
        return self.backend.published_port

    def host_url(self, url: str) -> str:
        return self.backend.host_url(url)

    def local_service_url(self, port: int) -> str:
        return self.backend.local_service_url(port)

    async def set_network(
        self, network: NetworkPolicyConfig, *, routes: Sequence[str] = ()
    ) -> None:
        """Enforce `network` as given, in place of the policy the runtime started with,
        on the whole runtime rather than only this view; return once the provider
        enforces it. Framework routes are only added when passed in `routes`. A runtime
        that started without a policy can only stay open."""
        async with self.backend._workspace_network_lock:
            if self.backend._workspace_routes and not routes:
                await self.backend._apply_workspace_network(network)
                self.backend.active_network = network
                return
            if not network.network_restricted:
                await self.backend.prepare_execution(None)
                self.backend.active_network = NetworkPolicyConfig()
                return
            config = self.backend.config
            if not self.backend.network_restricted or not isinstance(
                config, NetworkPolicyConfig
            ):
                raise SandboxError(
                    f"runtime {self.name!r} started without a network policy, so it cannot "
                    "take one"
                )
            policy = type(config).model_validate(
                {**config.model_dump(), "allow": network.allow, "block": network.block}
            )
            await self.backend.prepare_execution(list(routes), policy)
            self.backend.active_network = network

    async def run(
        self, argv: list[str], env: dict[str, str], *, program: Program | None = None
    ) -> ProgramResult:
        """Run `argv` to completion and collect its output. `program` marks the run as
        a harness's main program: a runtime that takes memory snapshots records the
        job there while it runs, for `attach`."""
        if program is not None and self.backend.SUPPORTS_MEMORY_SNAPSHOTS:
            return await self.backend.run(self, argv, env, program=program)
        return await self.backend.run(self, argv, env)

    async def attach(
        self, job: dict[str, Any], *, program: Program | None = None
    ) -> ProgramResult:
        """Wait for the job a box started before the memory snapshot this box booted
        from, and return its result like `run`. `program` records the job while it
        runs, as `run` does, so the restored box can be snapshotted again."""
        return await self.backend.attach(self, job, program=program)

    async def exec(self, argv: list[str], env: dict[str, str]) -> RuntimeProcess:
        """Start `argv` and return a handle that streams its stdio."""
        return await self.backend.exec(self, argv, env)

    async def run_background(
        self, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        """Start `argv` with its combined output in `log`, a path in the working
        directory, and return. The process runs until the runtime stops."""
        await self.backend.run_background(self, argv, env, log)

    async def write(self, path: str, data: bytes) -> None:
        await self.backend.write(self, path, data)

    async def alive(self) -> bool:
        """Whether the box still executes anything. Not every runtime raises when
        the box is gone — some surface it as `exec`'s own non-zero result,
        indistinguishable from the command failing. One probe on the failure path
        tells the two apart before we blame anyone."""
        try:
            return (await run_control(self.with_env({}), ["true"])).exit_code == 0
        except Exception:  # noqa: BLE001 - failing to exec at all means the box is gone
            return False

    def temp_path(
        self,
        *parts: str,
        env: Mapping[str, str] | None = None,
        default: str | None = None,
    ) -> str:
        """Framework scratch path under the process's explicit TMPDIR, or /tmp.

        Without TMPDIR, an established ``default`` path is retained. Callers choose
        it from task configuration so setup, execution and cleanup agree across views.
        The selected directory still needs to exist and be writable in the view.
        """
        directory = (env or {}).get("TMPDIR") or self.env.get("TMPDIR")
        if not directory and default is not None:
            return default
        if (
            not directory
            and getattr(self, "type", None) == "subprocess"
            and getattr(getattr(self, "backend", None), "info", None) is not None
            and self.backend.info.id
        ):
            directory = self.backend.info.id
        return str(PurePosixPath(directory or "/tmp").joinpath(*parts))

    def _script_directory(self) -> str:
        directory = self.backend.scripts_dir
        if self.user is not None:
            directory += f"-{self.user}"
        if self.home is not None:
            directory += "-" + hashlib.sha256(self.home.encode()).hexdigest()[:16]
        return directory

    async def prepare_uv_script(
        self,
        script: str | bytes,
        env: dict[str, str] | None = None,
        *,
        activate: bool = True,
    ) -> list[str]:
        """Prepare a PEP 723 script and return an argv that runs it.

        ``activate=False`` invokes the resolved script interpreter directly, keeping
        its environment variables out of child processes spawned by the script.
        """
        data = script.encode() if isinstance(script, str) else script
        digest = hashlib.sha256(data).hexdigest()
        # Each user needs its own writable script dir and uv environment.
        directory = self._script_directory()
        path = f"{directory}/{digest}.py"
        cache = self.backend.cache.scripts
        async with cache.lock(path):
            if path not in cache.interpreters:
                tmp = f"{path}.{uuid.uuid4().hex}.tmp"
                await self.write(tmp, data)
                command = (
                    'mv -f "$1" "$2" && '
                    f"{{ {_ENSURE_UV}; }} && "
                    'uv sync --script "$2" -q --no-config && '
                    'uv python find --script "$2" --no-config'
                )
                # Bootstrap only once per user at a time. Leave the task's
                # offline settings intact for the actual program.
                uv_env = {**(env or {}), "UV_OFFLINE": "false"}
                if "UV_CACHE_DIR" not in self.env:
                    uv_env.setdefault("UV_CACHE_DIR", f"{directory}/.uv-cache")
                async with (
                    cache.lock(directory)
                    if directory not in cache.ready
                    else nullcontext()
                ):
                    result = await self.run(
                        ["sh", "-c", command, "uv-prepare", tmp, path], uv_env
                    )
                    if result.exit_code or not result.stdout.strip():
                        raise RuntimeError(
                            f"failed to prepare uv script: {result.stderr.strip()[-2000:]}"
                        )
                    cache.ready.add(directory)
                    cache.interpreters[path] = result.stdout.strip().splitlines()[-1]
        interpreter = cache.interpreters[path]
        if not activate:
            return [interpreter, path]
        venv = str(PurePosixPath(interpreter).parent.parent)
        command = (
            'export VIRTUAL_ENV="$1" PATH="${1}/bin:$HOME/.local/bin:$PATH" '
            'UV_INSTALL_DIR="$HOME/.local/bin" UV_RUN_RECURSION_DEPTH=1; '
            'shift; exec "$@"'
        )
        return [
            "sh",
            "-c",
            command,
            "uv-script",
            venv,
            interpreter,
            path,
        ]

    async def run_uv_script(
        self,
        script: str | bytes,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> ProgramResult:
        """The script is written to a stable, content-addressed path rather than the per-rollout
        workspace: uv keys its per-script environment by the script's full path, so a
        unique path per call would mint a fresh env every rollout. A path derived from the
        content means identical scripts share one path → uv reuses one env, bounded by the
        number of distinct scripts. Published via a unique temp + atomic `mv`, so
        concurrent rollouts writing the same content never race a half-written read."""
        argv = await self.prepare_uv_script(script, env)
        return await self.run([*argv, *(args or [])], env or {})

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        """Read `path` into host memory. `max_bytes` caps the transfer, raising past
        the cap — for a file written by something we don't control, whose size we
        can't assume. The cap is enforced inside the box rather than after the
        transfer. Backends implement `RuntimeBackend.read`."""
        if max_bytes is None:
            return await self.backend.read(self, path)
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        # One extra byte distinguishes an exact fit from a truncated file.
        data = await self.backend.read(self, path, max_bytes=max_bytes + 1)
        if len(data) > max_bytes:
            raise SandboxError(f"read {path!r}: over the {max_bytes} byte limit")
        return data
