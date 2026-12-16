"""Registered workspace processes and their resumable streams."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verifiers.v1.errors import HarnessError, SandboxError
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime, run_control
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

_MAX_STREAM_BUF_BYTES = 2 * 1024 * 1024

# Some tasks leave a service running for the grader. Record the worker's
# original group so cleanup can distinguish these jobs from attached children.
_KEEP_DETACHED = """
read -r pid name state parent group rest </proc/self/stat
export VF_EXEC_ID="$VF_EXEC_ID:$group"
exec "$@"
"""
_STOP = """
marker=$1
for proc in /proc/[0-9]*; do
    marked= group=
    while IFS= read -r -d '' entry; do
        case "$entry" in
            "$marker") marked=1; break;;
            "$marker":*) marked=1; group=${entry##*:}; break;;
        esac
    done 2>/dev/null < "$proc/environ"
    [ -n "$marked" ] || continue
    if [ -n "$group" ]; then
        read -r stat 2>/dev/null < "$proc/stat" || continue
        stat=${stat##*) }
        set -- $stat
        [ "$3" = "$group" ] || continue
    fi
    kill -9 "${proc#/proc/}" 2>/dev/null
done
exit 0
"""


@dataclass
class _StreamBuffer:
    """Pull one chunk on demand and keep a bounded window for reconnects."""

    seq: int = 0
    chunks: OrderedDict[int, bytes] = field(default_factory=OrderedDict)
    size: int = 0
    reader: AsyncIterator[bytes] | None = None
    pending: asyncio.Task[None] | None = None
    eof: bool = False
    error: Exception | None = None

    async def read(self, process: RuntimeProcess, stream: str) -> None:
        try:
            if self.reader is None:
                self.reader = process.stdout if stream == "stdout" else process.stderr
            chunk = await anext(self.reader, None)
        except asyncio.CancelledError:
            # Detach before a checkpoint. Readers resume on the new transport.
            return
        except Exception as exc:  # noqa: BLE001 - surface the same failure to every reader
            self.error = exc
            return
        if chunk is None:
            self.eof = True
        elif chunk:
            self.seq += 1
            self.chunks[self.seq] = chunk
            self.size += len(chunk)
            while self.size > _MAX_STREAM_BUF_BYTES and len(self.chunks) > 1:
                self.size -= len(self.chunks.popitem(last=False)[1])


@dataclass
class _Worker:
    name: str
    process: RuntimeProcess
    streams: dict[str, _StreamBuffer] = field(default_factory=dict)
    input_seq: int = 0
    input_digest: bytes = b""
    last_write: asyncio.Task[dict] | None = None
    proxy_owner: object | None = None


class ExecutionConnection:
    """Serve registered workers in the Prime harness VM or on the local evaluator.

    Harnesses can open only registered workers; neither model nor MCP credentials
    enter the worker sandbox. Writes are ordered per process, including retries.
    """

    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.commands: dict[str, tuple[list[str], dict[str, str]]] = {}
        self.workers: dict[str, _Worker] = {}
        self._released: set[str] = set()
        self._open_lock = asyncio.Lock()
        self._attached = asyncio.Event()
        self._attached.set()
        self.closed = False
        self._marker: str | None = None
        self._home: str | None = None
        self._active_mutations: set[asyncio.Task[Any]] = set()

    @property
    def worker_home(self) -> str:
        """Private, disposable workspace state, separate from cached worker bundles."""
        if self._home is None:
            self._home = f"/tmp/vf-worker-{uuid.uuid4().hex}"
        return self._home

    def register(
        self,
        name: str,
        argv: list[str],
        env: dict[str, str],
        *,
        keep_detached: bool = False,
    ) -> None:
        if self.closed or name in self.commands or not argv:
            raise HarnessError(f"invalid worker registration {name!r}")
        if keep_detached:
            argv = ["sh", "-ec", _KEEP_DETACHED, "sh", *argv]
        self.commands[name] = (list(argv), dict(env))

    async def register_process_worker(self) -> None:
        """Opt a harness into native launches on its workspace runtime."""
        from verifiers.v1.runtimes.worker_install import workspace_python

        python = await workspace_python(self.runtime, process=True)
        source = Path(__file__).with_name("process_worker.py").read_text()
        self.register("process", [python, "-I", "-S", "-u", "-c", source], {})

    async def exec_worker(self, name: str) -> RuntimeProcess:
        """Start a registered process in the workspace and mark it for teardown."""
        if self.closed or not isinstance(name, str) or name not in self.commands:
            raise HarnessError("split execution requested an unregistered worker")
        argv, env = self.commands[name]
        if self._marker is None:
            self._marker = uuid.uuid4().hex
        return await self.runtime.exec(argv, {**env, "VF_EXEC_ID": self._marker})

    def _mutate(self, operation: Coroutine[Any, Any, dict]) -> asyncio.Task[dict]:
        """Finish launches and relay writes before detaching the streams."""
        task = asyncio.create_task(operation)
        self._active_mutations.add(task)
        task.add_done_callback(self._active_mutations.discard)
        return task

    def _worker(self, process_id: str) -> _Worker:
        if self.closed:
            raise HarnessError("split execution bridge is closed")
        worker = self.workers.get(process_id)
        if worker is None:
            raise HarnessError("split execution requested an unknown process")
        return worker

    def _stop_readers(self) -> list[asyncio.Task[None]]:
        tasks = []
        for worker in self.workers.values():
            for buf in worker.streams.values():
                if buf.pending is not None:
                    buf.pending.cancel()
                    tasks.append(buf.pending)
                    buf.pending = None
                buf.reader = None
        return tasks

    async def iter_stream(
        self, process_id: str, stream: str, *, after_seq: int = 0
    ) -> AsyncGenerator[tuple[int, bytes], None]:
        """A slow HTTP consumer applies backpressure directly to the process."""
        worker = self._worker(process_id)
        if stream not in ("stdout", "stderr"):
            raise HarnessError("invalid split output stream")
        buf = worker.streams.setdefault(stream, _StreamBuffer())
        if after_seq > buf.seq:
            raise HarnessError("split execution cursor exceeds the output sequence")
        while True:
            await self._attached.wait()
            if self.closed:
                return
            if after_seq < buf.seq:
                chunk = buf.chunks.get(after_seq + 1)
                if chunk is None:
                    raise HarnessError(
                        f"split execution {stream} buffer overflowed past sequence {after_seq}"
                    )
                after_seq += 1
                yield after_seq, chunk
            elif buf.error is not None:
                raise HarnessError(
                    f"worker {worker.name} {stream} failed"
                ) from buf.error
            elif buf.eof:
                return
            else:
                # Share a single read even if the previous HTTP consumer disconnects.
                if buf.pending is None or buf.pending.done():
                    buf.pending = asyncio.create_task(buf.read(worker.process, stream))
                await asyncio.shield(buf.pending)

    async def drain(self) -> None:
        """A cancelled checkpoint must leave in-flight commands running."""
        while self._active_mutations:
            await asyncio.wait(self._active_mutations)

    async def detach_streams(self) -> None:
        """Detach every live worker stream once the held session has drained."""
        self._attached.clear()
        await asyncio.gather(*self._stop_readers(), return_exceptions=True)
        for worker in self.workers.values():
            if not await worker.process.detach():
                raise SandboxError(
                    f"worker {worker.name!r} does not support stream detach"
                )

    async def reattach(self) -> None:
        """Reattach every detached worker stream after a VM pause/resume or restore."""
        results = await asyncio.gather(
            *(w.process.reattach() for w in self.workers.values()),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self._attached.set()

    def open_worker(self, process_id: str, name: str) -> asyncio.Task[dict]:
        async def start() -> dict:
            async with self._open_lock:
                if self.closed:
                    raise HarnessError("split execution bridge is closed")
                if process_id in self._released:
                    raise HarnessError("split process_id was already released")
                existing = self.workers.get(process_id)
                if existing is None:
                    process = await self.exec_worker(name)
                    self.workers[process_id] = _Worker(name, process)
                elif existing.name != name:
                    raise HarnessError("split process_id was reused")
            return {"process_id": process_id}

        # Finish acquiring the process handle so close() can reap it on cancellation.
        return self._mutate(run_shielded(start()))

    async def _release(self, process_id: str) -> dict:
        # A native launch is short lived. Drop its replay window but remember
        # the ID so a delayed open cannot run the command a second time.
        async with self._open_lock:
            if process_id in self._released:
                return {}
            worker = self._worker(process_id)
            if await worker.process.poll() is None:
                await worker.process.terminate()
                try:
                    async with asyncio.timeout(2):
                        await worker.process.wait()
                except TimeoutError:
                    await worker.process.kill()
                    await worker.process.wait()
            self._released.add(process_id)
            del self.workers[process_id]
            return {}

    def _write_worker(
        self, process_id: str, data: bytes, seq: int
    ) -> asyncio.Task[dict]:
        # The relay waits for each acknowledgement before sending the next
        # input. A retry joins the same write, even if its first caller left.
        worker = self._worker(process_id)
        digest = hashlib.sha256(data).digest()
        prior = worker.last_write
        if prior and seq == worker.input_seq and digest == worker.input_digest:
            return prior
        if seq != worker.input_seq + 1 or (prior and not prior.done()):
            raise HarnessError("reused or out-of-order worker input sequence")

        async def write() -> dict:
            try:
                await worker.process.write(data)
            except (ConnectionError, SandboxError):
                # A short command can finish before a pipe EOF or resize
                # arrives. Only a clean worker exit guarantees the final
                # frame (which carries the command's own exit status).
                if (
                    worker.name != "process"
                    or seq == 1
                    or await worker.process.poll() != 0
                ):
                    raise
            return {}

        worker.input_seq, worker.input_digest = seq, digest
        worker.last_write = self._mutate(write())
        return worker.last_write

    async def handle(self, body: dict) -> dict:
        """Open or address a registered worker by its stable process ID."""
        process_id = body.get("process_id")
        if not isinstance(process_id, str) or not process_id:
            raise HarnessError("split execution requires a process_id")
        operation = body.get("operation")
        if operation in {"wait", "kill"}:
            process = self._worker(process_id).process
            if operation == "kill":

                async def kill() -> dict:
                    await process.kill()
                    return {"exit_code": await process.wait()}

                return await asyncio.shield(self._mutate(kill()))
            return {"exit_code": await process.wait()}

        if operation == "open":
            task = self.open_worker(process_id, body.get("worker", ""))
        elif operation == "release":
            task = self._mutate(self._release(process_id))
        elif operation == "write":
            seq = body.get("seq")
            if type(seq) is not int or seq < 1:
                raise HarnessError("invalid worker input sequence")
            try:
                data = base64.b64decode(body["data"], validate=True)
            except (KeyError, ValueError, TypeError) as error:
                raise HarnessError("invalid split stdin payload") from error
            task = self._write_worker(process_id, data, seq)
        else:
            raise HarnessError(f"unknown split execution operation {operation!r}")
        return await asyncio.shield(task)

    async def _reap(self) -> None:
        if self._marker is None:
            return
        # Run as the worker's user, without sourcing task BASH_ENV or task PATH.
        argv = [
            "/usr/bin/env",
            "-i",
            "PATH=/usr/bin:/bin",
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-c",
            _STOP,
            "worker-cleanup",
            f"VF_EXEC_ID={self._marker}",
        ]
        await self._cleanup(argv)

    async def _cleanup(self, argv: list[str]) -> None:
        try:
            result = await run_control(self.runtime.with_env({}), argv)
            if result.exit_code:
                logger.warning(
                    "Worker cleanup failed: %s", clip(result.stderr or result.stdout)
                )
        except Exception as error:
            logger.warning(
                "Worker cleanup failed: %s",
                clip(str(error)),
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )

    async def aclose(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._attached.set()
        tasks: list[asyncio.Future[Any]] = [
            *self._active_mutations,
            *self._stop_readers(),
        ]
        for task in tasks:
            if not task.done():
                task.cancel()
        try:
            async with asyncio.timeout(10):
                await asyncio.gather(*tasks, return_exceptions=True)
                processes = [worker.process for worker in self.workers.values()]
                await asyncio.gather(
                    *(proc.kill() for proc in processes), return_exceptions=True
                )
                await asyncio.gather(
                    *(proc.wait() for proc in processes), return_exceptions=True
                )
        except TimeoutError:
            logger.warning(
                "Timed out waiting for split workers to exit",
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
        self.workers.clear()
        await self._reap()
        if self._home is not None:
            await self._cleanup(["/bin/rm", "-rf", "--", self._home])
