"""Stdlib-only binary-framed RPC over an async byte stream.

Wire format (big-endian):
    [4-byte header_len][4-byte payload_len][UTF-8 JSON header][raw payload bytes]

Outgoing frames are coalesced onto a bounded async queue so concurrent replies share a
single provider `SendInput` RPC instead of serializing one RTT each.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import struct

MAX_FRAME = 64 * 1024 * 1024
MAX_WRITE_BATCH = 4 * 1024 * 1024
MAX_OUT_QUEUE = 256
_HEADER_STRUCT = struct.Struct("!II")


def encode_frame(header: dict, payload: bytes = b"") -> bytes:
    hdr = json.dumps(header, separators=(",", ":")).encode()
    if len(hdr) + len(payload) > MAX_FRAME:
        raise RuntimeError("interception RPC frame exceeds 64 MiB")
    return _HEADER_STRUCT.pack(len(hdr), len(payload)) + hdr + payload


async def iter_frames(chunks):
    """Decode `(header, payload)` frames across arbitrary chunk boundaries."""
    buffer = bytearray()
    async for chunk in chunks:
        buffer.extend(chunk)
        offset = 0
        size = len(buffer)
        while size - offset >= 8:
            hdr_size, payload_size = _HEADER_STRUCT.unpack_from(buffer, offset)
            total = hdr_size + payload_size
            if total > MAX_FRAME:
                raise RuntimeError("interception RPC frame exceeds 64 MiB")
            end = offset + 8 + total
            if size < end:
                break
            header = json.loads(buffer[offset + 8 : offset + 8 + hdr_size])
            payload = bytes(buffer[offset + 8 + hdr_size : end])
            offset = end
            yield header, payload
        if offset:
            del buffer[:offset]
    if buffer:
        raise RuntimeError("incomplete interception RPC frame")


class FramedRPC:
    """Bidirectional multiplexed binary-framed RPC with batched writes."""

    def __init__(self, chunks, write, handler) -> None:
        self._chunks = chunks
        self._write = write
        self._handler = handler
        self._pending: dict[str, asyncio.Future] = {}
        self._tasks: set[asyncio.Task] = set()
        self._out_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=MAX_OUT_QUEUE)
        self._closed: BaseException | None = None
        self._closed_event = asyncio.Event()
        self._next_id = 0
        self._writer = asyncio.create_task(self._write_loop())
        self._reader = asyncio.create_task(self._read_loop())

    @property
    def closed(self) -> bool:
        return self._closed is not None

    async def _write_loop(self) -> None:
        try:
            while True:
                batch = bytearray(await self._out_queue.get())
                while not self._out_queue.empty() and len(batch) < MAX_WRITE_BATCH:
                    batch.extend(self._out_queue.get_nowait())
                await self._write(bytes(batch))
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # noqa: BLE001 - propagate transport write failure
            self._fail(error)

    def _fail(self, error: BaseException) -> None:
        if self._closed is None:
            self._closed = error
        self._closed_event.set()
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(error)
        for task in (self._reader, self._writer):
            if not task.done() and task is not asyncio.current_task():
                task.cancel()

    async def _enqueue(self, header: dict, payload: bytes = b"") -> None:
        if self._closed is not None:
            raise self._closed
        await self._out_queue.put(encode_frame(header, payload))

    async def _dispatch(self, header: dict, payload: bytes) -> None:
        request_id = header.get("id")
        try:
            outcome = await self._handler(
                header["op"], header.get("params") or {}, payload
            )
        except Exception as error:  # noqa: BLE001 - serialize RPC handler errors
            if request_id is not None:
                with contextlib.suppress(Exception):
                    await self._enqueue(
                        {
                            "reply": request_id,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
            return
        if request_id is not None:
            result, reply_payload = (
                (outcome[0], bytes(outcome[1]))
                if isinstance(outcome, tuple)
                and len(outcome) == 2
                and isinstance(outcome[1], (bytes, bytearray))
                else (outcome, b"")
            )
            with contextlib.suppress(Exception):
                await self._enqueue(
                    {"reply": request_id, "result": result}, reply_payload
                )

    async def _read_loop(self) -> None:
        try:
            async for header, payload in iter_frames(self._chunks):
                if "reply" in header:
                    future = self._pending.get(header["reply"])
                    if future is not None and not future.done():
                        if "error" in header:
                            future.set_exception(RuntimeError(str(header["error"])))
                        else:
                            future.set_result((header.get("result"), payload))
                elif "op" in header:
                    task = asyncio.create_task(self._dispatch(header, payload))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            raise EOFError("interception RPC stream closed")
        except BaseException as error:  # noqa: BLE001 - fail all waiters on EOF/cancellation
            self._fail(error)

    async def call_binary(self, op: str, *, payload: bytes = b"", **params):
        if self._closed is not None:
            raise self._closed
        self._next_id += 1
        request_id = str(self._next_id)
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._enqueue({"id": request_id, "op": op, "params": params}, payload)
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, op: str, *, payload: bytes = b"", **params) -> None:
        if self._closed is not None:
            return
        with contextlib.suppress(Exception):
            await self._enqueue({"op": op, "params": params}, payload)

    async def wait_closed(self) -> BaseException | None:
        await self._closed_event.wait()
        return self._closed

    async def close(self) -> None:
        self._fail(EOFError("interception RPC closed"))
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(self._reader, self._writer, *tasks, return_exceptions=True)
