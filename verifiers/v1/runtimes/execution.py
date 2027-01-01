"""Registered workspace processes and their resumable streams."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import logging
import uuid
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Coroutine,
    Iterator,
)
from dataclasses import dataclass, field
from typing import Any

from verifiers.v1.errors import HarnessError, SandboxError
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime, run_control
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

_MAX_STREAM_BUF_BYTES = 2 * 1024 * 1024

_STOP = """
marker=$1
unfinished=$2
for proc in /proc/[0-9]*; do
    marked= owner=
    while IFS= read -r -d '' entry; do
        case "$entry" in
            "$marker") marked=1; break;;
            "$marker":*) marked=1; owner=${entry##*:}; break;;
        esac
    done 2>/dev/null < "$proc/environ"
    [ -n "$marked" ] || continue
    if [ -n "$owner" ]; then
        case "$unfinished" in
            *" $owner "*) ;;
            *) continue ;;
        esac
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
    saw_exit: bool = False
    error: Exception | None = None
    on_detached_ready: Callable[[], None] | None = None
    tail: bytes = b""
    skip_line: bool = False

    async def read(self, process: RuntimeProcess, stream: str) -> None:
        if self.reader is None:
            self.reader = getattr(process, stream)
        pull = asyncio.create_task(anext(self.reader, None))
        try:
            chunk = await pull
        except asyncio.CancelledError:
            # Detach before a checkpoint. Keep only non-empty bytes `pull` resolved
            # with; never record a detach EOF or cleanup exception on the stream.
            if not pull.done():
                pull.cancel()
                while not pull.done():
                    with contextlib.suppress(BaseException):
                        await pull
            if pull.cancelled() or pull.exception() is not None:
                return
            chunk = pull.result()
            if not chunk:
                return
        except Exception as exc:  # noqa: BLE001 - surface the same failure to every reader
            self.error = exc
            return
        if chunk is None:
            self.eof = True
        elif chunk:
            if chunk.startswith(b'{"exit":') or b'\n{"exit":' in chunk:
                self.saw_exit = True
            if self.on_detached_ready is not None:
                data = self.tail + chunk
                parts = data.split(b"\n")
                if len(parts) == 1:
                    self.skip_line = self.skip_line or len(data) > 64
                    self.tail = b"" if self.skip_line else data
                else:
                    if self.skip_line:
                        parts[0] = b""
                    tail = parts.pop()
                    self.skip_line = len(tail) > 64
                    self.tail = b"" if self.skip_line else tail
                    if b'{"detached_ready":true}' in parts:
                        self.on_detached_ready()
                        self.on_detached_ready = None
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
    on_completed: Callable[[], None] | None = None
    input_seq: int = 0
    input_digest: bytes = b""
    last_write: asyncio.Task[dict] | None = None
    proxy_owner: object | None = None

    def _record_exit(self, code: int | None) -> None:
        if code == 0 and self.on_completed is not None:
            self.on_completed()
            self.on_completed = None

    def _drain_pipes(self) -> list[asyncio.Task[None]]:
        """Pull output into `_StreamBuffer` while reaping `self.process` so a full OS
        pipe never stalls `process.wait()` on Subprocess or Docker transports."""
        tasks: list[asyncio.Task[None]] = []
        for stream in ("stdout", "stderr"):
            buf = self.streams.setdefault(stream, _StreamBuffer())

            async def pump(s: str = stream, b: _StreamBuffer = buf) -> None:
                while not b.eof and b.error is None:
                    if b.pending is None or b.pending.done():
                        b.pending = asyncio.create_task(b.read(self.process, s))
                    await asyncio.shield(b.pending)

            tasks.append(asyncio.create_task(pump()))
        return tasks

    async def kill(self) -> dict:
        pumps = self._drain_pipes()
        try:
            await self.process.kill()
            code = await self.process.wait()
            self._record_exit(code)
            return {"exit_code": code}
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)

    async def stop(self) -> None:
        """Let a process worker stop its command's group before it exits."""
        code = await self.process.poll()
        if code is not None:
            self._record_exit(code)
            return
        pumps = self._drain_pipes()
        try:
            if self.name == "process":
                await self.process.terminate()
                try:
                    async with asyncio.timeout(2):
                        self._record_exit(await self.process.wait())
                    return
                except TimeoutError:
                    pass
            await self.process.kill()
            self._record_exit(await self.process.wait())
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)


class ExecutionConnection:
    """Serve workspace process launches in the Prime harness VM or on the evaluator.

    Every remote launch runs through `vf-worker exec`; neither model nor MCP
    credentials enter the workspace sandbox. Writes are ordered per process.
    """

    def __init__(self, runtime: Runtime, *, worker: str | None = None) -> None:
        self.runtime = runtime
        self.worker = worker
        self.workers: dict[str, _Worker] = {}
        self._released: set[str] = set()
        self._open_lock = asyncio.Lock()
        self._attached = asyncio.Event()
        self._attached.set()
        self.closed = False
        self._marker: str | None = None
        self._next_seq = 0
        self._unfinished: set[int] = set()
        self._home: str | None = None
        self._active_mutations: set[asyncio.Task[Any]] = set()

    @property
    def enabled(self) -> bool:
        return self.worker is not None

    @property
    def worker_home(self) -> str:
        """Private, disposable workspace state, separate from cached worker bundles."""
        if self._home is None:
            self._home = f"/tmp/vf-worker-{uuid.uuid4().hex}"
        return self._home

    async def enable(self) -> str:
        """Stage `vf-worker` and enable `/execution` process launches."""
        if self.closed:
            raise HarnessError("split execution bridge is closed")
        if self.worker is None:
            from verifiers.v1.runtimes.worker_install import workspace_worker

            self.worker = await workspace_worker(self.runtime)
        return self.worker

    def _target_user(self) -> str | None:
        user = self.runtime.user or getattr(self.runtime.backend, "_image_user", None)
        if user in (None, "", "0", "0:0", "root", "root:root"):
            return None
        return user

    async def _spawn(
        self, argv: list[str], *, seq: int = 0, as_root: bool = False
    ) -> RuntimeProcess:
        self._marker = self._marker or uuid.uuid4().hex
        env = {"VF_EXEC_ID": self._marker}
        if seq > 0:
            env["VF_EXEC_SEQ"] = str(seq)
        target = self.runtime
        if as_root and target.backend.SUPPORTS_USER_SWITCHING:
            env = target.process_env(env)
            target = target.with_user("0" if target.type == "docker" else None)
        try:
            return await target.exec(argv, env)
        except SandboxError:
            cache = getattr(self.runtime.backend, "cache", None)
            if (
                not argv
                or self.worker is None
                or argv[0] != self.worker
                or getattr(cache, "workspace_worker", None) != self.worker
            ):
                raise
            from verifiers.v1.runtimes.worker_install import workspace_worker

            self.worker = await workspace_worker(self.runtime, refresh=True)
            return await target.exec([self.worker, *argv[1:]], env)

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

    def _stop_readers(self) -> Iterator[asyncio.Task[None]]:
        for worker in self.workers.values():
            for buf in worker.streams.values():
                buf.reader = None
                if pending := buf.pending:
                    buf.pending = None
                    pending.cancel()
                    yield pending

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
                message = f"worker {worker.name} {stream} failed"
                raise HarnessError(message) from buf.error
            elif buf.eof:
                if worker.name == "process" and stream == "stdout" and not buf.saw_exit:
                    buf.saw_exit = True
                    code = await worker.process.poll()
                    if code is None:
                        with contextlib.suppress(TimeoutError, Exception):
                            async with asyncio.timeout(0.5):
                                code = await worker.process.wait()
                    # In unprivileged containers without nested PID namespaces,
                    # `kill -9 -1` kills `vf-worker exec` alongside the shell.
                    # Report the signal exit when the container itself is alive.
                    if (
                        code is not None
                        and (code < 0 or 128 < code < 192)
                        and code != 130
                        and await self.runtime.backend.lost() is None
                    ):
                        sig = code if code < 0 else -(code - 128)
                        synthetic = f'{{"exit":{sig}}}\n'.encode()
                        buf.seq += 1
                        buf.chunks[buf.seq] = synthetic
                        after_seq += 1
                        yield after_seq, synthetic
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
        calls = (w.process.reattach() for w in self.workers.values())
        for result in await asyncio.gather(*calls, return_exceptions=True):
            if isinstance(result, BaseException):
                raise result
        self._attached.set()

    def _start_worker(
        self, process_id: str, kind: str, argv: list[str], *, as_root: bool = False
    ) -> asyncio.Task[dict]:
        async def start() -> dict:
            async with self._open_lock:
                if self.closed:
                    raise HarnessError("split execution bridge is closed")
                if process_id in self._released:
                    raise HarnessError("split process_id was already released")
                existing = self.workers.get(process_id)
                if existing is None:
                    seq = 0
                    if kind == "process":
                        self._next_seq += 1
                        seq = self._next_seq
                        self._unfinished.add(seq)
                    process = await self._spawn(argv, seq=seq, as_root=as_root)
                    done_cb = (
                        (lambda s=seq: self._unfinished.discard(s)) if seq > 0 else None
                    )
                    streams = (
                        {"stdout": _StreamBuffer(on_detached_ready=done_cb)}
                        if done_cb is not None
                        else {}
                    )
                    worker = _Worker(
                        kind, process, streams=streams, on_completed=done_cb
                    )
                    if self.closed:
                        await worker.stop()
                        raise HarnessError("split execution bridge is closed")
                    self.workers[process_id] = worker
                elif existing.name != kind:
                    raise HarnessError("split process_id was reused")
            return {"process_id": process_id}

        # Finish acquiring the process handle so close() can reap it on cancellation.
        return self._mutate(run_shielded(start()))

    def open_daemon(self, process_id: str, argv: list[str]) -> asyncio.Task[dict]:
        """Start an internal session daemon (such as FUSE `vf-worker fs`)."""
        return self._start_worker(process_id, "fs", argv)

    def open_process(self, process_id: str) -> asyncio.Task[dict]:
        if self.worker is None:
            raise HarnessError("split execution is not enabled for this session")
        argv = [self.worker, "exec"]
        as_root = False
        if self.runtime.type != "subprocess":
            argv.append("--confine")
            user = self._target_user()
            if user is not None and self.runtime.backend.SUPPORTS_USER_SWITCHING:
                argv.extend(["--user", user])
                as_root = True
        return self._start_worker(process_id, "process", argv, as_root=as_root)

    async def _release(self, process_id: str) -> dict:
        # A native launch is short lived. Drop its replay window but remember
        # the ID so a delayed open cannot run the command a second time.
        async with self._open_lock:
            if process_id in self._released:
                return {}
            if (worker := self.workers.get(process_id)) is not None:
                await worker.stop()
                self.workers.pop(process_id, None)
            self._released.add(process_id)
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
                # A short command can finish before a pipe EOF, drain, or resize
                # arrives; wait briefly for SIGCHLD if the pipe closed first.
                late_input = worker.name == "process" and seq > 1
                code = await worker.process.poll() if late_input else None
                if late_input and code is None:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(0.5):
                            code = await worker.process.wait()
                if not late_input or code not in (0, 2):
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
        if operation == "wait":
            worker = self._worker(process_id)
            code = await worker.process.wait()
            worker._record_exit(code)
            return {"exit_code": code}
        if operation == "kill":
            task = self._mutate(self._worker(process_id).kill())
        elif operation == "open":
            task = self.open_process(process_id)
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

    async def _cleanup(self, argv: list[str]) -> None:
        try:
            target = self.runtime.with_env({})
            if target.type != "subprocess" and target.backend.SUPPORTS_USER_SWITCHING:
                target = target.with_user("0" if target.type == "docker" else None)
            result = await run_control(target, argv)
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
        tasks = [*self._active_mutations, *self._stop_readers()]
        for task in self._active_mutations:
            task.cancel()
        deadline = asyncio.get_running_loop().time() + 10
        timed_out = False
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=10)
            for task in done:
                if not task.cancelled():
                    task.exception()
            for task in pending:
                task.add_done_callback(
                    lambda t: None if t.cancelled() else t.exception()
                )
            timed_out = bool(pending)
        if self.workers:
            remaining = deadline - asyncio.get_running_loop().time()
            budget = remaining if timed_out else max(remaining, 1.0)
            if budget <= 0:
                timed_out = True
            else:
                stop_tasks = [
                    asyncio.create_task(worker.stop())
                    for worker in self.workers.values()
                ]
                done, pending = await asyncio.wait(stop_tasks, timeout=budget)
                if pending:
                    timed_out = True
                    for stop_task in pending:
                        stop_task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                for stop_task in done:
                    if not stop_task.cancelled():
                        stop_task.exception()
        if timed_out:
            logger.warning(
                "Timed out waiting for split workers to exit",
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
        for worker in list(self.workers.values()):
            worker._record_exit(await worker.process.poll())
        self.workers.clear()
        if self._marker is not None:
            # Run as the worker's user, without sourcing task BASH_ENV or task PATH.
            clean = ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin"]
            bash = ["/bin/bash", "--noprofile", "--norc", "-c", _STOP, "worker-cleanup"]
            marker_arg = f"VF_EXEC_ID={self._marker}"
            ordered = [str(s) for s in sorted(self._unfinished)]
            batches: list[str] = [""]
            if ordered:
                batches = []
                cur: list[str] = []
                cur_len = 2
                for item in ordered:
                    if cur and cur_len + len(item) + 1 > 65536:
                        batches.append(" " + " ".join(cur) + " ")
                        cur, cur_len = [], 2
                    cur.append(item)
                    cur_len += len(item) + 1
                if cur:
                    batches.append(" " + " ".join(cur) + " ")
            for unfinished in batches:
                await self._cleanup([*clean, *bash, marker_arg, unfinished])
            self._unfinished.clear()
        if self._home is not None:
            await self._cleanup(["/bin/rm", "-rf", "--", self._home])
