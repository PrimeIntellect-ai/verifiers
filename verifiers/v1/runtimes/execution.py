"""Host-owned worker-sandbox process registration, stdio relay, and checkpointing."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncGenerator, Coroutine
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
_RETAIN_UNACKED_BYTES = 2 * 1024 * 1024
_MAX_STREAM_BUF_BYTES = 16 * 1024 * 1024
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
    """Sequence-numbered ring buffer for one worker output stream."""

    seq: int = 0
    chunks: dict[int, bytes] = field(default_factory=dict)
    total_bytes: int = 0
    dropped_seq: int = 0
    acked_seq: int = 0
    waiting_bytes: int = 0
    eof: bool = False
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    pump: asyncio.Task[None] | None = None

    def append(self, chunk: bytes) -> None:
        self.seq += 1
        self.chunks[self.seq] = chunk
        self.total_bytes += len(chunk)

    def trim_through(self, cursor: int, *, retain_bytes: int = 0) -> None:
        while self.dropped_seq < min(cursor, self.seq):
            seq = self.dropped_seq + 1
            remaining = self.total_bytes - len(self.chunks[seq])
            if seq > self.acked_seq and remaining < retain_bytes:
                break
            del self.chunks[seq]
            self.dropped_seq, self.total_bytes = seq, remaining


@dataclass
class _Worker:
    name: str
    process: RuntimeProcess
    stdin_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    streams: dict[str, _StreamBuffer] = field(
        default_factory=lambda: {"stdout": _StreamBuffer(), "stderr": _StreamBuffer()}
    )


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

    async def _stop_worker_pumps(self, worker: _Worker) -> None:
        pumps: list[asyncio.Task[None]] = []
        for buf in worker.streams.values():
            if buf.pump is not None:
                pumps.append(buf.pump)
                buf.pump = None
        for task in pumps:
            if not task.done():
                task.cancel()
        if pumps:
            await asyncio.gather(*pumps, return_exceptions=True)

    def _ensure_stream_pump(self, worker: _Worker, stream: str) -> None:
        buf = worker.streams[stream]
        if buf.pump is not None and not buf.pump.done():
            return

        async def pump() -> None:
            pending_chunk: bytes | None = None
            cancelled = False
            try:
                async for chunk in getattr(worker.process, stream):
                    if not chunk:
                        continue
                    pending_chunk = chunk
                    async with buf.cond:
                        # Apply backpressure instead of silently discarding unread bytes
                        # when a consumer lags behind or is held during a snapshot.
                        chunk_len = len(chunk)
                        buf.waiting_bytes = chunk_len
                        buf.cond.notify_all()
                        try:
                            await buf.cond.wait_for(
                                lambda size=chunk_len: (
                                    buf.total_bytes + size <= _MAX_STREAM_BUF_BYTES
                                    or buf.total_bytes == 0
                                    or self.closed
                                )
                            )
                        finally:
                            buf.waiting_bytes = 0
                        if self.closed:
                            pending_chunk = None
                            break
                        buf.append(chunk)
                        pending_chunk = None
                        buf.cond.notify_all()
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception:
                logger.debug("Worker %s closed %s", worker.name, stream, exc_info=True)
            finally:
                async with buf.cond:
                    # The provider cursor advanced before backpressure could block.
                    # A checkpoint must retain that last chunk and wake its reader.
                    if pending_chunk is not None and not self.closed:
                        buf.append(pending_chunk)
                    buf.eof = not cancelled
                    buf.cond.notify_all()

        buf.pump = asyncio.create_task(pump())

    async def iter_stream(
        self, process_id: str, stream: str, *, after_seq: int = 0, replay: bool = True
    ) -> AsyncGenerator[tuple[int, bytes], None]:
        """Stream from a sequence cursor. Only remote readers need a replay window."""
        worker = self._worker(process_id)
        if stream not in worker.streams:
            raise HarnessError("invalid split output stream")
        buf = worker.streams[stream]
        if after_seq > buf.seq:
            raise HarnessError("split execution cursor exceeds the output sequence")
        buf.acked_seq = max(after_seq, buf.acked_seq)
        if not buf.eof:
            self._ensure_stream_pump(worker, stream)
        cursor = after_seq
        retain = min(_RETAIN_UNACKED_BYTES, _MAX_STREAM_BUF_BYTES // 4) if replay else 0
        while True:
            async with buf.cond:
                if cursor < buf.dropped_seq:
                    raise HarnessError(
                        f"split execution {stream} buffer overflowed past sequence {cursor}"
                    )
                # Retain a trailing window for HTTP reconnects unless it would
                # block the producer. FUSE consumes each chunk in this same VM.
                if (
                    not replay
                    or buf.total_bytes >= _MAX_STREAM_BUF_BYTES // 2
                    or buf.waiting_bytes
                ):
                    buf.trim_through(cursor, retain_bytes=retain)
                    if buf.total_bytes + buf.waiting_bytes > _MAX_STREAM_BUF_BYTES:
                        buf.trim_through(cursor)
                    if buf.waiting_bytes:
                        buf.cond.notify_all()
                if cursor == buf.seq:
                    if buf.eof or self.closed:
                        return
                    await buf.cond.wait()
                    continue
                cursor += 1
                chunk = buf.chunks[cursor]
            yield cursor, chunk

    async def drain(self) -> None:
        """A cancelled checkpoint must leave in-flight commands running."""
        while self._active_mutations:
            await asyncio.wait(self._active_mutations)

    async def detach_streams(self) -> None:
        """Detach every live worker stream once the held session has drained."""
        for worker in self.workers.values():
            await self._stop_worker_pumps(worker)
            if not await worker.process.detach():
                raise SandboxError(
                    f"worker {worker.name!r} does not support stream detach"
                )

    async def reattach(self) -> None:
        """Reattach every detached worker stream after a VM pause/resume or restore."""
        workers = [
            worker
            for worker in self.workers.values()
            if getattr(worker.process, "_detached", True)
        ]
        if not workers:
            return
        results = await asyncio.gather(
            *(worker.process.reattach() for worker in workers),
            return_exceptions=True,
        )
        first_error: BaseException | None = None
        for worker, result in zip(workers, results):
            if isinstance(result, BaseException):
                if first_error is None:
                    first_error = result
                continue
            for stream, buf in worker.streams.items():
                if not buf.eof:
                    self._ensure_stream_pump(worker, stream)
        if first_error is not None:
            raise first_error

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
        tasks: list[asyncio.Future[Any]] = list(self._active_mutations)
        for worker in self.workers.values():
            for buf in worker.streams.values():
                if buf.pump is not None:
                    tasks.append(buf.pump)
                    buf.pump = None
                async with buf.cond:
                    buf.cond.notify_all()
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
