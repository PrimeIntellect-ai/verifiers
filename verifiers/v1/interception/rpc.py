"""Stdlib-only framed binary RPC over an async byte stream.

Wire format (big-endian):
    [4-byte header_len][4-byte payload_len][UTF-8 JSON header][raw payload bytes]

Keeping HTTP request/response bodies as raw binary payloads avoids base64's 33%
size expansion and encode/decode CPU overhead on large multimodal or long-context
turns. Outgoing frames are coalesced onto an async queue so concurrent replies
share a single provider `SendInput` RPC instead of serializing one RTT each.
"""

from __future__ import annotations

import asyncio
import contextlib
import json

MAX_FRAME = 64 * 1024 * 1024
MAX_WRITE_BATCH = 4 * 1024 * 1024


def encode_frame(header: dict, payload: bytes = b"") -> bytes:
    hdr = json.dumps(header, separators=(",", ":")).encode()
    if len(hdr) + len(payload) > MAX_FRAME:
        raise RuntimeError("interception RPC frame exceeds 64 MiB")
    return len(hdr).to_bytes(4, "big") + len(payload).to_bytes(4, "big") + hdr + payload


async def iter_frames(chunks):
    """Decode `(header, payload)` frames across arbitrary chunk boundaries."""
    buffer = bytearray()
    async for chunk in chunks:
        buffer.extend(chunk)
        while len(buffer) >= 8:
            hdr_size = int.from_bytes(buffer[:4], "big")
            payload_size = int.from_bytes(buffer[4:8], "big")
            total = hdr_size + payload_size
            if total > MAX_FRAME:
                raise RuntimeError("interception RPC frame exceeds 64 MiB")
            if len(buffer) < 8 + total:
                break
            header = json.loads(buffer[8 : 8 + hdr_size])
            payload = bytes(buffer[8 + hdr_size : 8 + total])
            del buffer[: 8 + total]
            yield header, payload
    if buffer:
        raise RuntimeError("incomplete interception RPC frame")


class FramedRPC:
    """Bidirectional multiplexed binary-framed RPC over an async byte stream.

    Both peers can initiate calls (`call`) and handle incoming calls (`handler`).
    Requests carry `op` (and `id`); responses carry `reply` (matching `id`) with
    either `result` or `error` (and optional raw `payload` bytes). Notifications
    carry `op` without `id`.
    """

    def __init__(self, chunks, write, handler) -> None:
        self._chunks = chunks
        self._write = write
        self._handler = handler
        self._pending: dict[str, asyncio.Future] = {}
        self._tasks: set[asyncio.Task] = set()
        self._out_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._closed: BaseException | None = None
        self._next_id = 0
        self._writer = asyncio.create_task(self._write_loop())
        self._reader = asyncio.create_task(self._read_loop())

    @property
    def closed(self) -> bool:
        return self._closed is not None

    async def _write_loop(self) -> None:
        try:
            while True:
                first = await self._out_queue.get()
                batch = bytearray(first)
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
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(error)

    def _enqueue(self, header: dict, payload: bytes = b"") -> None:
        if self._closed is not None:
            raise self._closed
        self._out_queue.put_nowait(encode_frame(header, payload))

    async def _dispatch(self, header: dict, payload: bytes) -> None:
        request_id = header.get("id")
        try:
            outcome = await self._handler(
                header["op"], header.get("params") or {}, payload
            )
        except Exception as error:  # noqa: BLE001 - serialize RPC handler errors
            if request_id is not None:
                with contextlib.suppress(Exception):
                    self._enqueue(
                        {
                            "reply": request_id,
                            "error": {
                                "type": type(error).__name__,
                                "message": str(error),
                                "status_code": getattr(error, "status_code", None),
                            },
                        }
                    )
            return
        if request_id is not None:
            if (
                isinstance(outcome, tuple)
                and len(outcome) == 2
                and isinstance(outcome[1], (bytes, bytearray))
            ):
                result, reply_payload = outcome[0], bytes(outcome[1])
            else:
                result, reply_payload = outcome, b""
            with contextlib.suppress(Exception):
                self._enqueue({"reply": request_id, "result": result}, reply_payload)

    async def _read_loop(self) -> None:
        try:
            async for header, payload in iter_frames(self._chunks):
                if "reply" in header:
                    future = self._pending.get(header["reply"])
                    if future is not None and not future.done():
                        if "error" in header:
                            future.set_exception(RPCError(header["error"]))
                        else:
                            future.set_result((header.get("result"), payload))
                elif "op" in header:
                    task = asyncio.create_task(self._dispatch(header, payload))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            raise EOFError("interception RPC stream closed")
        except BaseException as error:  # noqa: BLE001 - fail all waiters on EOF/cancellation
            self._fail(error)

    async def call(self, op: str, *, payload: bytes = b"", **params):
        if self._closed is not None:
            raise self._closed
        self._next_id += 1
        request_id = str(self._next_id)
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            self._enqueue({"id": request_id, "op": op, "params": params}, payload)
            result, _ = await future
            return result
        finally:
            self._pending.pop(request_id, None)

    async def call_binary(self, op: str, *, payload: bytes = b"", **params):
        if self._closed is not None:
            raise self._closed
        self._next_id += 1
        request_id = str(self._next_id)
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            self._enqueue({"id": request_id, "op": op, "params": params}, payload)
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, op: str, *, payload: bytes = b"", **params) -> None:
        if self._closed is not None:
            return
        with contextlib.suppress(Exception):
            self._enqueue({"op": op, "params": params}, payload)

    async def wait_closed(self) -> BaseException | None:
        try:
            await asyncio.shield(self._reader)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - return stream closure cause
            return error
        return self._closed

    async def close(self) -> None:
        for task in (self._reader, self._writer):
            if not task.done():
                task.cancel()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(self._reader, self._writer, *tasks, return_exceptions=True)


class RPCError(Exception):
    def __init__(self, payload: dict | str) -> None:
        if isinstance(payload, dict):
            self.remote_type = str(payload.get("type") or "Error")
            self.remote_message = str(payload.get("message") or "")
            self.status_code = payload.get("status_code")
            super().__init__(f"{self.remote_type}: {self.remote_message}")
        else:
            self.remote_type = "Error"
            self.remote_message = str(payload)
            self.status_code = None
            super().__init__(self.remote_message)
