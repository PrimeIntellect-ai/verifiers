"""Local subprocess runtime."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import stat
import tempfile
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar

from verifiers.v1.configs.runtime import SubprocessConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.base import (
    BaseRuntimeInfo,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
    ScriptCache,
    collect_process,
)
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.paths import CACHE_DIR

_BACKGROUND_STOP_TIMEOUT = 5

# Implicit host inheritance removes every name containing "API_KEY" while keeping
# harmless settings such as PATH, HOME, and cache locations. The explicit `env`
# argument is merged afterward, so callers can deliberately pass credentials and
# child processes inherit them. Containers and sandboxes inherit no host environment.


class SubprocessRuntimeInfo(SubprocessConfig, BaseRuntimeInfo):
    pass


async def read_stream(reader: asyncio.StreamReader) -> AsyncIterator[bytes]:
    while chunk := await reader.read(64 * 1024):
        yield chunk


async def spawn(
    *argv: str,
    stdin: bool = True,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> Process:
    """Host child with its own process group, also used by the Docker CLI."""
    return await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        cwd=cwd,
        start_new_session=True,
        stdin=PIPE if stdin else DEVNULL,
        stdout=PIPE,
        stderr=PIPE,
    )


def signal_process(process: Process, signal_: signal.Signals) -> None:
    if process.returncode is not None:
        return
    # exec() creates a new session, so pgid == pid and signalling the
    # group reaps the complete process tree.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(os.getpgid(process.pid), signal_)


class SubprocessProcess(RuntimeProcess):
    def __init__(self, process: Process) -> None:
        self._process = process
        assert process.stdout is not None
        assert process.stderr is not None
        self.stdout = read_stream(process.stdout)
        self.stderr = read_stream(process.stderr)

    async def write(self, data: bytes) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(data)
        await self._process.stdin.drain()

    async def wait(self) -> int:
        return await self._process.wait()

    async def poll(self) -> int | None:
        return self._process.returncode

    async def terminate(self) -> None:
        signal_process(self._process, signal.SIGTERM)

    async def kill(self) -> None:
        if self._process.returncode is not None:
            return
        signal_process(self._process, signal.SIGKILL)
        transport = getattr(self._process, "_transport", None)
        for fd, stream in ((1, self._process.stdout), (2, self._process.stderr)):
            if stream is not None:
                stream._limit = 16 * 1024 * 1024
            if (
                transport is not None
                and (pipe := transport.get_pipe_transport(fd)) is not None
            ):
                pipe.resume_reading()


# Shared across the worker's per-rollout runtimes, which use one host script cache.
_SCRIPTS = ScriptCache()


class SubprocessBackend(RuntimeBackend):
    is_local: ClassVar[bool] = True
    # Share prepared script environments across the worker's per-rollout runtimes.
    scripts_dir: ClassVar[str] = str(CACHE_DIR / "runtimes" / "scripts")

    def __init__(self, config: SubprocessConfig, name: str | None = None) -> None:
        super().__init__(name)
        self.cache.scripts = _SCRIPTS
        self.config = config
        self.info = SubprocessRuntimeInfo(**config.model_dump())
        self.workdir: Path
        self._children: list[Process] = []

    async def start(self) -> None:
        root = CACHE_DIR / "runtimes" / "subprocess"
        root.mkdir(parents=True, exist_ok=True)
        # Names repeat across retries, and a failed teardown can leave a workdir behind.
        self.workdir = Path(tempfile.mkdtemp(prefix=f"{self.name}-", dir=root))
        self.info.id = str(self.workdir)

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        return await collect_process(await self._spawn(runtime, argv, env, stdin=False))

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        return await self._spawn(runtime, argv, env, stdin=True)

    async def _spawn(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], *, stdin: bool
    ) -> SubprocessProcess:
        full_env = {k: v for k, v in os.environ.items() if "API_KEY" not in k.upper()}
        full_env.update(runtime.process_env(env))
        proc = await spawn(*argv, env=full_env, cwd=self.workdir, stdin=stdin)
        if stdin:
            self._children = [p for p in self._children if p.returncode is None]
            self._children.append(proc)
        return SubprocessProcess(proc)

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        if max_bytes is None:
            return await asyncio.to_thread((self.workdir / path).read_bytes)

        # Leave special files to the cancellable shell path without opening a
        # FIFO and waking its writer. A nonblocking open and descriptor check
        # also cover a regular path being replaced by a FIFO after the stat.
        def read() -> bytes | None:
            target = self.workdir / path
            if not stat.S_ISREG(target.stat().st_mode):
                return None
            fd = os.open(target, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                    return None
                return file.read(max_bytes)

        try:
            data = await asyncio.to_thread(read)
        except OSError as exc:
            raise SandboxError(f"read {path!r}: {exc}") from exc
        return (
            data if data is not None else await super().read(runtime, path, max_bytes)
        )

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        target = self.workdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_bytes, data)

    async def teardown(self) -> None:
        """Stop and reap background servers before their event loop closes."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for proc in self._children:
                signal_process(proc, sig)
            try:
                async with asyncio.timeout(_BACKGROUND_STOP_TIMEOUT):
                    await asyncio.gather(
                        *(proc.wait() for proc in self._children),
                        return_exceptions=True,
                    )
                break
            except TimeoutError:
                continue
        self._children.clear()
        await asyncio.to_thread(self.cleanup)

    def cleanup(self) -> None:
        for proc in self._children:
            signal_process(proc, signal.SIGTERM)
        self._children.clear()
        if self.info.id is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
