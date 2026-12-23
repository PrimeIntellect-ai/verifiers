"""Resumable workspace process I/O for programs in the harness image."""

import asyncio
import base64
import contextlib
import json
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from verifiers.v1.runtimes.session_client import (
    STREAM_ERROR,
    STREAM_HEADER,
    STREAM_READY,
    SessionClient,
)


def pack(message: dict) -> bytes:
    return json.dumps(message).encode() + b"\n"


async def packets(
    chunks: AsyncIterator[bytes], *, limit: int = 16 * 1024 * 1024
) -> AsyncIterator[dict]:
    """Decode bounded JSON lines emitted by vf-worker."""
    buffer = bytearray()
    async for chunk in chunks:
        buffer.extend(chunk)
        while buffer:
            size = buffer.find(b"\n") + 1
            if (size or len(buffer)) > limit:
                raise ValueError("oversized execution frame")
            if not size:
                break
            yield json.loads(buffer[:size])
            del buffer[:size]
    if buffer:
        raise ValueError("incomplete execution frame")


class Bridge:
    def __init__(self, client: SessionClient):
        self.client = client
        self.pid = uuid.uuid4().hex
        self.writing = asyncio.Lock()
        self.input_seq = 0

    async def rpc(self, operation: str, **kwargs) -> dict:
        return await self.client.rpc(
            "execution", operation=operation, process_id=self.pid, **kwargs
        )

    @contextlib.asynccontextmanager
    async def open(self, worker: str):
        try:
            await self.rpc("open", worker=worker)
            yield self
        finally:
            # The workspace can finish launching even if we lost the reply.
            with contextlib.suppress(httpx.HTTPError, TimeoutError):
                await asyncio.wait_for(self.rpc("release"), 5)

    async def write(self, data: bytes) -> None:
        async with self.writing:
            payload = base64.b64encode(data).decode()
            await self.rpc("write", seq=self.input_seq + 1, data=payload)
            self.input_seq += 1

    async def chunks(
        self, stream: str, connected: asyncio.Event | None = None
    ) -> AsyncIterator[bytes]:
        """Resume after the last complete frame if a checkpoint drops the stream."""
        params = {"process_id": self.pid, "stream": stream, "after_seq": "0"}
        retries = 0
        while True:
            pending = bytearray()
            opened = time.monotonic()
            ready = False
            try:
                request = self.client.stream("GET", "execution/stream", params=params)
                async with request as reply:
                    status = reply.status_code
                    if status in (502, 503, 504):
                        error = f"execution stream returned HTTP {status}"
                        raise httpx.ReadError(error)
                    reply.raise_for_status()
                    async for chunk in reply.aiter_bytes():
                        pending.extend(chunk)
                        while len(pending) >= STREAM_HEADER.size:
                            seq, size = STREAM_HEADER.unpack_from(pending)
                            end = STREAM_HEADER.size + size
                            if len(pending) < end:
                                break
                            data = bytes(memoryview(pending)[STREAM_HEADER.size : end])
                            del pending[:end]
                            if seq == 0:
                                return
                            if seq == STREAM_ERROR:
                                raise RuntimeError(data.decode(errors="replace"))
                            if seq == STREAM_READY:
                                ready = True
                                if connected is not None:
                                    connected.set()
                                continue
                            params["after_seq"] = str(seq)
                            retries = 0
                            yield data
                raise httpx.ReadError("execution stream closed before EOF")
            except httpx.TransportError:
                if ready and time.monotonic() - opened >= 2:
                    await asyncio.sleep(0.1)
                    continue
                retries += 1
                if retries > 60:
                    raise
                await asyncio.sleep(min(0.2 * retries, 2.0))

    async def _read_input(self) -> None:
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
        )
        with contextlib.closing(transport):
            while data := await reader.read(65536):
                await self.write(data)
            await self.rpc("kill")

    async def stdout(self) -> None:
        async for data in self.chunks("stdout"):
            await asyncio.to_thread(sys.stdout.buffer.write, data)

    async def stderr(self, connected: asyncio.Event | None = None) -> None:
        async for data in self.chunks("stderr", connected):
            await asyncio.to_thread(sys.stderr.buffer.write, data)

    async def connect_stderr(self, tasks: asyncio.TaskGroup) -> None:
        """Establish the lifetime stream before launching a child that could outlive us."""
        connected = asyncio.Event()
        tasks.create_task(self.stderr(connected))
        await connected.wait()

    async def run(self, worker: str) -> int:
        async with self.open(worker), asyncio.TaskGroup() as tasks:
            outputs = [tasks.create_task(pipe()) for pipe in (self.stdout, self.stderr)]
            stdin = tasks.create_task(self._read_input())
            result = await self.rpc("wait")
            stdin.cancel()
            async with asyncio.timeout(10):
                await asyncio.gather(*outputs)
        return result["exit_code"]


if __name__ == "__main__":

    async def main(base_url: str, secret: str, worker: str) -> int:
        async with SessionClient(base_url, secret, timeout=3600) as client:
            return await Bridge(client).run(worker)

    raise SystemExit(asyncio.run(main(**json.loads(Path(sys.argv[1]).read_bytes()))))
