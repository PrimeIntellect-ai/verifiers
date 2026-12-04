"""Host-owned worker-sandbox process registration, stdio relay, and checkpointing."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from verifiers.v1.errors import HarnessError, SandboxError
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

_MAX_RECEIPTS = 100_000
_RECEIPT_CHECKPOINT_WINDOW = 30.0
_RETAIN_UNACKED_BYTES = 2 * 1024 * 1024
_MAX_STREAM_BUF_BYTES = 16 * 1024 * 1024
_EXEC_INPUT_NAMESPACE = uuid.UUID("c4b7f87d-8f59-4e64-9a4a-40e026e27041")

_MARK = "VF_EXEC_ID"
"""Environment variable that marks a worker and every process its tools start, which
inherit it through detaching and reparenting."""
_EXITED = "vf-exec: worker exited"
_WRAPPER = f'"$@"; echo "{_EXITED} ($?)"'
"""The script a worker runs under, which reports the worker's exit."""
_STOP = """
for proc in /proc/[0-9]*; do
    while IFS= read -r -d '' entry; do
        if [ "$entry" = "$1" ]; then kill -9 "${proc#/proc/}" 2>/dev/null; break; fi
    done 2>/dev/null < "$proc/environ"
done
exit 0
"""
"""Kill every process whose environment holds the marker `$1`, as the worker's user,
so it reaches nothing that user could not signal itself."""
_STOP_GROUP = """
marker=$1 wrapper=$2 group=
marked() {
    while IFS= read -r -d '' entry; do
        [ "$entry" = "$marker" ] && return 0
    done 2>/dev/null < "$1/environ"
    return 1
}
group_of() {
    local stat
    read -r stat 2>/dev/null < "$1/stat" || return
    stat=${stat##*) }
    set -- $stat
    echo "$3"
}
for proc in /proc/[0-9]*; do
    marked "$proc" || continue
    while IFS= read -r -d '' arg; do
        if [ "$arg" = "$wrapper" ]; then group=$(group_of "$proc"); break; fi
    done 2>/dev/null < "$proc/cmdline"
    [ -n "$group" ] && break
done
[ -n "$group" ] || exit 0
for proc in /proc/[0-9]*; do
    if marked "$proc" && [ "$(group_of "$proc")" = "$group" ]; then
        kill -9 "${proc#/proc/}" 2>/dev/null
    fi
done
exit 0
"""
"""Kill the worker whose wrapper runs the script `$2`, with what runs in its process
group: the processes there whose environment holds the marker `$1`, as the worker's
user."""


class WorkerGroup:
    """Reap marked workers and their descendants, including detached children."""

    def __init__(self) -> None:
        self._listeners: list[tuple[Runtime, str, bool]] = []

    def mark(self, runtime: Runtime, *, keep_detached: bool = False) -> dict[str, str]:
        worker = uuid.uuid4().hex
        self._listeners.append((runtime, f"{_MARK}={worker}", keep_detached))
        return {_MARK: worker}

    async def close(self) -> None:
        workers, self._listeners = self._listeners, []

        async def reap_one(runtime: Runtime, marker: str, keep_detached: bool) -> None:
            # Cleanup is trusted control code. Do not source task BASH_ENV or use
            # task PATH while reaping the worker under its original Unix user.
            runtime = runtime.with_env({})
            argv = [
                "/usr/bin/env",
                "-i",
                "PATH=/usr/bin:/bin",
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                _STOP_GROUP if keep_detached else _STOP,
                "worker-cleanup",
                marker,
                *([_WRAPPER] if keep_detached else []),
            ]
            try:
                result = await runtime.run(argv, {})
                if result.exit_code:
                    logger.warning(
                        "Failed to stop execution worker - %s",
                        clip(result.stderr or result.stdout),
                    )
            except Exception as error:
                logger.warning(
                    "Failed to stop execution worker - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )

        if workers:
            await asyncio.gather(
                *(
                    reap_one(runtime, marker, keep_detached)
                    for runtime, marker, keep_detached in workers
                )
            )


@dataclass
class _StreamBuffer:
    """Sequence-numbered ring buffer for one worker output stream."""

    seq: int = 0
    chunks: list[tuple[int, bytes]] = field(default_factory=list)
    total_bytes: int = 0
    dropped_seq: int = 0
    acked_seq: int = 0
    waiting_bytes: int = 0
    eof: bool = False
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    pump: asyncio.Task[None] | None = None

    def append(self, chunk: bytes) -> None:
        self.seq += 1
        self.chunks.append((self.seq, chunk))
        self.total_bytes += len(chunk)

    def trim_through(self, cursor: int, *, retain_bytes: int = 0) -> None:
        while self.chunks and self.chunks[0][0] <= cursor:
            if (
                retain_bytes > 0
                and self.chunks[0][0] > self.acked_seq
                and self.total_bytes - len(self.chunks[0][1]) < retain_bytes
            ):
                break
            seq, dropped = self.chunks.pop(0)
            self.dropped_seq = max(self.dropped_seq, seq)
            self.total_bytes -= len(dropped)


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
    task: asyncio.Future[dict] | None = None
    completed_at: float | None = None
    result: dict | None = None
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
        self._open_lock = asyncio.Lock()
        self.closed = False
        self._workers = WorkerGroup()
        self._stdio_marker: dict[str, str] | None = None
        self._active_mutations: set[asyncio.Task[Any]] = set()

    def _evict_receipts(self) -> None:
        """Drop delivered receipts past the checkpoint window to keep memory bounded."""
        cutoff = time.monotonic() - _RECEIPT_CHECKPOINT_WINDOW
        for req_id in [
            req_id
            for req_id, rec in self.receipts.items()
            if rec.sent and rec.completed_at is not None and rec.completed_at < cutoff
        ]:
            self.receipts.pop(req_id, None)

    def register(self, name: str, argv: list[str], env: dict[str, str]) -> None:
        if self.closed or name in self.commands or not argv:
            raise HarnessError(f"invalid split worker registration {name!r}")
        self.commands[name] = (list(argv), dict(env))

    async def _exec(self, argv: list[str], env: dict[str, str]) -> RuntimeProcess:
        if self._stdio_marker is None:
            self._stdio_marker = self._workers.mark(self.runtime)
        return await self.runtime.exec(argv, {**env, **self._stdio_marker})

    def mark_sent(self, request_id: str) -> None:
        receipt = self.receipts.get(request_id)
        if receipt is not None:
            receipt.sent = True
        if len(self.receipts) > 256:
            self._evict_receipts()

    def _track_mutation(self, task: asyncio.Task[Any]) -> None:
        self._active_mutations.add(task)
        task.add_done_callback(self._active_mutations.discard)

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
                async with buf.cond:
                    buf.eof = True
                    buf.cond.notify_all()
            except asyncio.CancelledError:
                if pending_chunk is not None and not self.closed:
                    # Preserve an in-flight chunk popped before cancellation (e.g.
                    # `_stop_worker_pumps()` during `checkpoint()`) so zero bytes are
                    # lost between `PrimeProcess._after_sequence` and `stream_buf`.
                    buf.append(pending_chunk)
                    pending_chunk = None
                raise
            except Exception:  # noqa: BLE001 - end stream cleanly on provider read error
                if pending_chunk is not None and not self.closed:
                    buf.append(pending_chunk)
                    pending_chunk = None
                async with buf.cond:
                    buf.eof = True
                    buf.cond.notify_all()

        buf.pump = asyncio.create_task(pump())

    async def iter_stream(
        self, process_id: str, stream: str, *, after_seq: int = 0
    ) -> AsyncIterator[tuple[int, bytes]]:
        """Yield `(seq, chunk)` pairs for `process_id`'s `stream` strictly after `after_seq`.

        Safe to disconnect and reconnect across pause/resume or checkpoint restore:
        chunks remain buffered while a pump runs, and `checkpoint()` stops pumps cleanly
        and persists `(seq, chunks)`.
        """
        if self.closed:
            raise HarnessError("split execution bridge is closed")
        worker = self.workers.get(process_id)
        if worker is None:
            raise HarnessError("split execution requested an unknown process")
        if stream not in worker.streams:
            raise HarnessError("invalid split output stream")
        buf = worker.streams[stream]
        # A consumer reconnecting at `after_seq` has durably received every chunk
        # through `after_seq`, so those chunks are safe to reclaim immediately.
        if after_seq > buf.acked_seq:
            buf.acked_seq = after_seq
            if buf.total_bytes >= _MAX_STREAM_BUF_BYTES // 2 or buf.waiting_bytes > 0:
                buf.trim_through(buf.acked_seq)
        if not buf.eof:
            self._ensure_stream_pump(worker, stream)
        cursor = after_seq
        retain = min(_RETAIN_UNACKED_BYTES, _MAX_STREAM_BUF_BYTES // 4)
        while True:
            batch: list[tuple[int, bytes]] = []
            done = False
            async with buf.cond:
                while True:
                    if buf.dropped_seq > cursor:
                        raise HarnessError(
                            f"split execution {stream} buffer overflowed past sequence {cursor}"
                        )
                    batch = [item for item in buf.chunks if item[0] > cursor]
                    if batch:
                        cursor = batch[-1][0]
                        break
                    if (
                        buf.waiting_bytes > 0
                        and buf.total_bytes + buf.waiting_bytes > _MAX_STREAM_BUF_BYTES
                    ):
                        buf.trim_through(cursor)
                        buf.cond.notify_all()
                    if buf.eof or self.closed:
                        done = True
                        break
                    await buf.cond.wait()
            for item in batch:
                yield item
            async with buf.cond:
                # Trim delivered chunks once the buffer is under pressure while keeping
                # a trailing unacknowledged window for reconnects across mid-flight
                # snapshots; only force-evict down to `cursor` when the pump is blocked
                # on a waiting chunk that would otherwise deadlock.
                if (
                    buf.waiting_bytes > 0
                    and buf.total_bytes + buf.waiting_bytes > _MAX_STREAM_BUF_BYTES
                ):
                    buf.trim_through(cursor, retain_bytes=retain)
                    if buf.total_bytes + buf.waiting_bytes > _MAX_STREAM_BUF_BYTES:
                        buf.trim_through(cursor)
                    buf.cond.notify_all()
                elif buf.total_bytes >= _MAX_STREAM_BUF_BYTES // 2:
                    buf.trim_through(cursor, retain_bytes=retain)
                    buf.cond.notify_all()
            if done:
                return

    async def checkpoint(self) -> dict[str, Any]:
        """Detach every live worker stream and serialize state for `Checkpoint.session`."""
        while self._active_mutations:
            await asyncio.gather(*list(self._active_mutations), return_exceptions=True)
        workers: dict[str, Any] = {}
        for process_id, worker in self.workers.items():
            await self._stop_worker_pumps(worker)
            proc_state = await worker.process.detach()
            if proc_state is None:
                raise SandboxError(
                    f"worker {worker.name!r} does not support stream detach"
                )
            workers[process_id] = {
                "name": worker.name,
                "eof": sorted(s for s, b in worker.streams.items() if b.eof),
                "stream_seq": {s: b.seq for s, b in worker.streams.items()},
                "stream_buf": {
                    s: [(seq, chunk) for seq, chunk in b.chunks]
                    for s, b in worker.streams.items()
                },
                "process": proc_state,
            }
        now = time.monotonic()
        recent_receipts: dict[str, dict[str, Any]] = {}
        for req_id, rec in self.receipts.items():
            if rec.result is None or rec.completed_at is None:
                continue
            if not rec.sent or now - rec.completed_at <= _RECEIPT_CHECKPOINT_WINDOW:
                recent_receipts[req_id] = {
                    "fingerprint": rec.fingerprint,
                    "result": rec.result,
                }
        return {
            "commands": {
                name: [list(argv), dict(env)]
                for name, (argv, env) in self.commands.items()
            },
            "stdio_marker": dict(self._stdio_marker) if self._stdio_marker else None,
            "worker_group": [
                {"marker": marker, "keep_detached": keep_detached}
                for _, marker, keep_detached in self._workers._listeners
            ],
            "workers": workers,
            "receipts": recent_receipts,
        }

    async def reattach(self) -> None:
        """Reattach every detached worker stream after an in-place pause/resume."""
        if not self.workers:
            return
        workers = list(self.workers.values())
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

    async def restore(self, data: dict[str, Any]) -> None:
        """Rebuild worker handles, commands, receipts, and cleanup markers from a checkpoint."""
        self.commands = {
            name: (list(pair[0]), dict(pair[1]))
            for name, pair in (data.get("commands") or {}).items()
        }
        marker = data.get("stdio_marker")
        self._stdio_marker = dict(marker) if isinstance(marker, dict) else None
        self._workers._listeners = [
            (self.runtime, entry["marker"], bool(entry.get("keep_detached", False)))
            for entry in (data.get("worker_group") or ())
        ]
        now = time.monotonic()
        for req_id, entry in (data.get("receipts") or {}).items():
            fut: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
            result = entry["result"]
            fut.set_result(result)
            self.receipts[req_id] = _Receipt(
                fingerprint=bytes(entry["fingerprint"]),
                task=fut,
                completed_at=now,
                result=result,
                sent=False,
            )
        workers_data = data.get("workers") or {}
        if workers_data:

            async def attach_one(pid: str, info: dict[str, Any]) -> None:
                proc = await self.runtime.attach_exec(info["process"])
                eof_set = set(info.get("eof") or ())
                raw_seq = info.get("stream_seq") or {}
                raw_buf = info.get("stream_buf") or {}
                streams = {}
                for s in ("stdout", "stderr"):
                    chunks = [(int(seq), bytes(c)) for seq, c in raw_buf.get(s, ())]
                    streams[s] = _StreamBuffer(
                        seq=int(raw_seq.get(s, 0)),
                        chunks=chunks,
                        total_bytes=sum(len(c) for _, c in chunks),
                        eof=s in eof_set,
                    )
                self.workers[pid] = _Worker(
                    name=info["name"],
                    process=proc,
                    streams=streams,
                )

            await asyncio.gather(
                *(attach_one(pid, info) for pid, info in workers_data.items())
            )

    async def handle(self, body: dict) -> dict:
        if self.closed:
            raise HarnessError("split execution bridge is closed")
        request_id = body.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise HarnessError("split execution requires a request_id")
        operation = body.get("operation")
        if operation == "wait":
            return await self._handle(body, request_id)
        if operation == "kill":
            task = asyncio.create_task(self._handle(body, request_id))
            self._track_mutation(task)
            return await asyncio.shield(task)
        encoded = json.dumps(body, sort_keys=True).encode()
        fingerprint = hashlib.sha256(encoded).digest()
        receipt = self.receipts.get(request_id)
        if receipt is None:
            if len(self.receipts) >= _MAX_RECEIPTS:
                self._evict_receipts()
            if len(self.receipts) >= _MAX_RECEIPTS:
                raise HarnessError(
                    "split execution exceeded its request receipt budget"
                )
            record = _Receipt(fingerprint=fingerprint)

            async def execute() -> dict:
                try:
                    result = await self._handle(body, request_id)
                    record.result = result
                    record.completed_at = time.monotonic()
                    return result
                except BaseException:
                    if self.receipts.get(request_id) is record:
                        self.receipts.pop(request_id, None)
                    raise

            task = asyncio.create_task(execute())
            record.task = task
            if operation in {"open", "write"}:
                self._track_mutation(task)
            self.receipts[request_id] = record
            receipt = record
        elif receipt.fingerprint != fingerprint:
            raise HarnessError("split execution request_id was reused")
        assert receipt.task is not None
        return await asyncio.shield(receipt.task)

    async def _handle(self, body: dict, request_id: str) -> dict:
        operation = body.get("operation")
        process_id = body.get("process_id")
        if not isinstance(process_id, str) or not process_id:
            raise HarnessError("split execution requires a process_id")
        if operation == "open":
            name = body.get("worker")
            if not isinstance(name, str) or name not in self.commands:
                raise HarnessError("split execution requested an unregistered worker")
            argv, env = self.commands[name]
            async with self._open_lock:
                existing = self.workers.get(process_id)
                if existing is not None and existing.name == name:
                    return {"process_id": process_id}
                if process_id in self.workers:
                    raise HarnessError("split process_id was reused")

                async def start() -> None:
                    process = await self._exec(argv, env)
                    self.workers[process_id] = _Worker(name, process)

                await run_shielded(start())
            return {"process_id": process_id}
        worker = self.workers.get(process_id)
        if worker is None:
            raise HarnessError("split execution requested an unknown process")
        if operation == "write":
            try:
                data = base64.b64decode(body["data"], validate=True)
            except (KeyError, ValueError, TypeError) as error:
                raise HarnessError("invalid split stdin payload") from error
            input_uuid = str(uuid.uuid5(_EXEC_INPUT_NAMESPACE, request_id))
            async with worker.stdin_lock:
                await worker.process.write(data, input_uuid=input_uuid)
            return {}
        if operation in {"wait", "kill"}:
            if operation == "kill":
                await worker.process.kill()
            return {"exit_code": await worker.process.wait()}
        raise HarnessError(f"unknown split execution operation {operation!r}")

    async def start_background(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        keep_detached: bool = False,
    ) -> str:
        """Start `argv` in the worker sandbox in the background and return its log path."""
        marker = self._workers.mark(runtime, keep_detached=keep_detached)
        log = runtime.temp_path(f"vf-exec-{marker[_MARK]}.log")
        await runtime.run_background(
            ["sh", "-c", _WRAPPER, "sh", *argv],
            {**env, **marker},
            log,
        )
        return log

    async def serve(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        announce: re.Pattern[str],
        *,
        keep_detached: bool = False,
    ) -> int:
        """Start `argv` in the worker sandbox and return the port it announces."""
        log = await self.start_background(
            runtime, argv, env, keep_detached=keep_detached
        )
        output = ""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(60):
                while True:
                    with contextlib.suppress(SandboxError):
                        output = (await runtime.read(log)).decode(errors="replace")
                    if _EXITED in output:
                        break
                    if found := announce.search(output):
                        return int(found.group(1))
                    await asyncio.sleep(0.2)
        raise SandboxError(f"execution worker did not start: {output[-2000:]}")

    async def abandon(self) -> None:
        await self.aclose(abandon=True)

    async def close(self) -> None:
        await self.aclose(abandon=False)

    async def aclose(self, *, abandon: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        tasks: list[asyncio.Future[Any]] = [
            rec.task for rec in self.receipts.values() if rec.task is not None
        ]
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
        processes = [worker.process for worker in self.workers.values()]
        if abandon:
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(
                *(proc.abandon() for proc in processes), return_exceptions=True
            )
            self._workers._listeners.clear()
        else:
            try:
                async with asyncio.timeout(10):
                    await asyncio.gather(*tasks, return_exceptions=True)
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
        self.workers.clear()
        if not abandon:
            await self._workers.close()
