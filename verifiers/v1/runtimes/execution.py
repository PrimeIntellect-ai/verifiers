"""Host-owned worker-sandbox process registration, stdio relay, and checkpointing."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

from verifiers.v1.errors import HarnessError, SandboxError
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime, run_control
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

_MAX_RECEIPTS = 100_000
_RECEIPT_CHECKPOINT_WINDOW = 30.0
_MAX_STREAM_BUF_BYTES = 2 * 1024 * 1024
_EXEC_INPUT_NAMESPACE = uuid.UUID("c4b7f87d-8f59-4e64-9a4a-40e026e27041")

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
    stdin_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    streams: dict[str, _StreamBuffer] = field(default_factory=dict)


@dataclass
class _Receipt:
    fingerprint: bytes
    task: asyncio.Task[dict]
    sent: bool = False


class ExecutionConnection:
    """Host-owned registration, stdio relay, and lifecycle for worker-sandbox processes.

    Harnesses can open only registered workers; neither model nor MCP credentials
    enter the worker sandbox. Receipts preserve calls across transport retries.
    """

    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.commands: dict[str, tuple[list[str], dict[str, str]]] = {}
        self.workers: dict[str, _Worker] = {}
        self.receipts: dict[str, _Receipt] = {}
        self._delivered: deque[tuple[float, str]] = deque()
        self._open_lock = asyncio.Lock()
        self._attached = asyncio.Event()
        self._attached.set()
        self.closed = False
        self._marker: str | None = None
        self._active_mutations: set[asyncio.Task[Any]] = set()

    def _evict_receipts(self) -> None:
        """Expire only delivered replies, in delivery order, without scanning live calls."""
        cutoff = time.monotonic() - _RECEIPT_CHECKPOINT_WINDOW
        while self._delivered and self._delivered[0][0] < cutoff:
            _, request_id = self._delivered.popleft()
            del self.receipts[request_id]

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

    async def exec_worker(self, name: str) -> RuntimeProcess:
        """Start a registered process in the workspace and mark it for teardown."""
        if self.closed or not isinstance(name, str) or name not in self.commands:
            raise HarnessError("split execution requested an unregistered worker")
        argv, env = self.commands[name]
        if self._marker is None:
            self._marker = uuid.uuid4().hex
        return await self.runtime.exec(argv, {**env, "VF_EXEC_ID": self._marker})

    def mark_sent(self, request_id: str) -> None:
        receipt = self.receipts.get(request_id)
        if receipt is not None and not receipt.sent:
            receipt.sent = True
            self._delivered.append((time.monotonic(), request_id))
            self._evict_receipts()

    def _mutate(self, operation: Coroutine[Any, Any, dict]) -> asyncio.Task[dict]:
        """Track both local and HTTP mutations until it is safe to detach the streams."""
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
                existing = self.workers.get(process_id)
                if existing is None:
                    process = await self.exec_worker(name)
                    self.workers[process_id] = _Worker(name, process)
                elif existing.name != name:
                    raise HarnessError("split process_id was reused")
            return {"process_id": process_id}

        # Finish acquiring the process handle so close() can reap it on cancellation.
        return self._mutate(run_shielded(start()))

    def write_worker(
        self, process_id: str, data: bytes, request_id: str
    ) -> asyncio.Task[dict]:
        worker = self._worker(process_id)

        async def write() -> dict:
            async with worker.stdin_lock:
                await worker.process.write(
                    data, input_uuid=str(uuid.uuid5(_EXEC_INPUT_NAMESPACE, request_id))
                )
            return {}

        return self._mutate(write())

    async def handle(self, body: dict) -> dict:
        """Replay open/write HTTP requests. Local FUSE calls need no replay receipts."""
        if self.closed:
            raise HarnessError("split execution bridge is closed")
        request_id = body.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise HarnessError("split execution requires a request_id")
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

        fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).digest()
        if receipt := self.receipts.get(request_id):
            if receipt.fingerprint != fingerprint:
                raise HarnessError("split execution request_id was reused")
            return await asyncio.shield(receipt.task)

        self._evict_receipts()
        if len(self.receipts) >= _MAX_RECEIPTS:
            raise HarnessError("split execution exceeded its request receipt budget")
        if operation == "open":
            task = self.open_worker(process_id, body.get("worker", ""))
        elif operation == "write":
            try:
                data = base64.b64decode(body["data"], validate=True)
            except (KeyError, ValueError, TypeError) as error:
                raise HarnessError("invalid split stdin payload") from error
            task = self.write_worker(process_id, data, request_id)
        else:
            raise HarnessError(f"unknown split execution operation {operation!r}")

        def forget_failure(done: asyncio.Task[dict]) -> None:
            if done.cancelled() or done.exception() is not None:
                self.receipts.pop(request_id, None)

        task.add_done_callback(forget_failure)
        self.receipts[request_id] = _Receipt(fingerprint, task)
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
        self.receipts.clear()
        self._delivered.clear()
        self.workers.clear()
        await self._reap()
