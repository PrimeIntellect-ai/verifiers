"""Stdio adapter run in the harness image. Requires only Python and httpx."""

import asyncio
import base64
import contextlib
import importlib
import json
import struct
import sys
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx

from verifiers.v1.runtimes.session_client import (
    STREAM_ERROR,
    STREAM_HEADER,
    STREAM_READY,
    SessionClient,
)

_LIMIT = 16 * 1024 * 1024
_REFUSED = "Supervisor callbacks are unavailable in split execution"
_UNKNOWN_METHOD = {"code": -32601, "message": _REFUSED}
_RLM_GATED = {"host", "jobs", "services", "watch"}
_DISPLAY_TYPES = {
    "application/vnd.prime-agent.diff+json",
    "application/vnd.prime-agent.attachment+json",
    "application/vnd.prime-agent.bash-command+json",
}


def _pack(message: dict, framed: bool = False) -> bytes:
    data = json.dumps(message).encode()
    return struct.pack("!I", len(data)) + data if framed else data + b"\n"


def _packets(buffer: bytearray, framed: bool) -> Iterator[tuple[bytes, dict]]:
    """RLM uses length-prefixed JSON. Codex and Prime Agent use JSON lines."""
    prefix = 4 if framed else 0
    while buffer and len(buffer) >= prefix:
        if framed:
            size = struct.unpack_from("!I", buffer)[0] + prefix
        else:
            size = buffer.find(b"\n") + 1
        if (size or len(buffer)) > _LIMIT + prefix:
            raise ValueError("execution frame exceeds 16 MiB")
        if not size or len(buffer) < size:
            return
        packet = bytes(memoryview(buffer)[:size])
        del buffer[:size]
        yield packet, json.loads(packet[prefix:])


class Bridge:
    def __init__(self, client: SessionClient, protocol: str, mcp_configs: dict):
        self.client = client
        self.protocol = protocol
        self.mcp_configs = mcp_configs
        self.pid = uuid.uuid4().hex
        self.history: dict[str, asyncio.Future] = {}
        self.writing = asyncio.Lock()
        self.input_seq = 0
        self.output = asyncio.Lock()
        self.slots = asyncio.Semaphore(16)

    async def rpc(self, operation: str, **kwargs) -> dict:
        return await self.client.rpc(
            "execution", operation=operation, process_id=self.pid, **kwargs
        )

    async def write(self, data: bytes) -> None:
        async with self.writing:
            payload = base64.b64encode(data).decode()
            await self.rpc("write", seq=self.input_seq + 1, data=payload)
            self.input_seq += 1

    async def emit(self, data: bytes) -> None:
        async with self.output:
            await asyncio.to_thread(sys.stdout.buffer.write, data)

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

    async def rlm_input(self, packet: bytes, message: dict) -> None:
        method = message.get("method", "")
        params = message.get("params") or {}
        # Status polling launches no work. Keep it available after a denied call.
        if method == "tool":
            name, args = params["name"], params["args"]
        elif method != "host.events" and method.partition(".")[0] in _RLM_GATED:
            name, args = method, params
        else:
            return await self.write(packet)
        verdict = await self.client.tool("rlm:" + str(message["id"]), name, args)
        action = verdict["action"]
        if action == "allow":
            return await self.write(packet)
        if action == "stop":
            text = verdict.get("reason")
        elif action in ("deny", "result"):
            text = verdict.get("message", {}).get("content", "")
        else:
            raise RuntimeError(f"Unknown tool gate action {action!r}")
        if not isinstance(text, str):
            text = json.dumps(text)
        if method == "tool":
            # Advance the worker's history without executing the blocked command.
            key = "vf-history-" + uuid.uuid4().hex
            receipt = self.history[key] = asyncio.get_running_loop().create_future()
            try:
                update = {"id": key, "method": "history", "params": params["history"]}
                await self.write(_pack(update, True))
                if await asyncio.wait_for(receipt, 30):
                    raise RuntimeError("execution worker rejected blocked-call history")
            finally:
                del self.history[key]
            result = {
                "output": text,
                "omitted": None,
                "images": [],
                "metric_events": [],
                "notices": [],
                "tool_log": "",
            }
            reply = {"result": result}
        else:
            reply = {"error": text or "execution blocked by policy"}
        await self.emit(_pack({"id": message["id"], **reply}, True))

    async def stdin(self) -> None:
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
        )
        pending = bytearray()
        with contextlib.closing(transport):
            while data := await reader.read(65536):
                if self.protocol == "rlm":
                    pending.extend(data)
                    for packet, message in _packets(pending, True):
                        await self.rlm_input(packet, message)
                else:
                    await self.write(data)
            await self.rpc("kill")

    async def mcp_request(self, kind: str, data: dict):
        # The pinned kernel's MCP library asks the supervisor for credentials.
        # Only the harness-side library can ask for a config.
        async def lookup(method, payload):
            if method == "mcp.config":
                return self.mcp_configs.get(payload.get("server"))
            if method == "mcp.list_connections":
                connections = [
                    {"connectionId": n, "label": n, "service": n, "status": "connected"}
                    for n in self.mcp_configs
                ]
                return {"connections": connections}
            if method in ("mcp.list_plugins", "mcp.search_plugins"):
                return {"plugins": [], "nextCursor": None}
            raise RuntimeError(_REFUSED)

        if not self.mcp_configs or kind == "mcp.config":
            raise RuntimeError(_REFUSED)
        if kind not in ("mcp.tools", "mcp.call", "mcp.describe", "mcp.search"):
            return await lookup(kind, data)
        mcp = importlib.import_module("rlm.mcp")
        for module in (importlib.import_module("rlm"), mcp):
            vars(module)["host_request"] = lookup
        if kind == "mcp.search":
            return await mcp.search_tools(
                data["query"], data.get("server"), data.get("limit", 20)
            )
        server = data["server"]
        if kind == "mcp.tools":
            return await mcp.list_tools(server)
        if kind == "mcp.call":
            return await mcp.call_tool(server, data["tool"], data.get("arguments"))
        return await mcp.describe_tool(server, data["tool"])

    async def prime_reply(self, message: dict) -> None:
        reply = {"type": "host_reply", "id": message["id"]}
        try:
            data = message.get("data") or {}
            async with asyncio.timeout(630):
                result = await self.mcp_request(data.get("type", ""), data)
            if hasattr(result, "model_dump"):
                result = result.model_dump(mode="json", by_alias=True)
            packet = _pack({**reply, "data": {"status": "ok", "result": result}})
        except Exception as exc:  # noqa: BLE001 - send the kernel a failed call
            packet = _pack({**reply, "data": {"status": "error", "error": str(exc)}})
        await self.write(packet)

    async def stdout(self) -> None:
        framed = self.protocol == "rlm"
        pending = bytearray()
        async with asyncio.TaskGroup() as calls:
            async for data in self.chunks("stdout"):
                if self.protocol == "raw":
                    await self.emit(data)
                    continue
                pending.extend(data)
                for packet, message in _packets(pending, framed):
                    if self.protocol == "prime":
                        if message.get("event") == "host_request":
                            await self.slots.acquire()
                            task = calls.create_task(self.prime_reply(message))
                            task.add_done_callback(lambda _: self.slots.release())
                            continue
                        if message.get("event") == "display":
                            # A kernel cannot name supervisor PIDs or send agent messages.
                            message["data"] = {
                                k: v
                                for k, v in (message.get("data") or {}).items()
                                if k in _DISPLAY_TYPES
                            }
                            packet = _pack(message)
                    elif "method" in message and (
                        message["method"] != "broker" if framed else "id" in message
                    ):
                        error = _REFUSED if framed else _UNKNOWN_METHOD
                        refusal = {"id": message.get("id"), "error": error}
                        await self.write(_pack(refusal, framed))
                        continue
                    elif framed and (receipt := self.history.get(message.get("id"))):
                        if not receipt.done():
                            receipt.set_result(message.get("error"))
                        continue
                    await self.emit(packet)

    async def stderr(self, connected: asyncio.Event | None = None) -> None:
        async for data in self.chunks("stderr", connected):
            await asyncio.to_thread(sys.stderr.buffer.write, data)

    async def run(self, worker: str) -> int:
        probe = self.protocol == "prime" and sys.argv[2:5] == ["-P", "-s", "-c"]
        await self.rpc("open", worker="prime_probe" if probe else worker)
        try:
            if probe:
                # The supervisor closes stdin for probes. Run its one-line import
                # check in the same workspace interpreter as the real kernel.
                await self.write(sys.argv[5].encode() + b"\n")
                return (await self.rpc("wait"))["exit_code"]
            async with asyncio.TaskGroup() as tasks:
                outputs = [
                    tasks.create_task(pipe()) for pipe in (self.stdout, self.stderr)
                ]
                stdin = tasks.create_task(self.stdin())
                result = await self.rpc("wait")
                stdin.cancel()
                async with asyncio.timeout(10):
                    await asyncio.gather(*outputs)
            return result["exit_code"]
        finally:
            with contextlib.suppress(httpx.HTTPError, TimeoutError):
                await asyncio.wait_for(self.rpc("kill"), 5)


async def main(
    base_url: str, secret: str, worker: str, module_dir: str | None = None, **config
) -> int:
    if module_dir:
        sys.path.insert(0, module_dir)
    async with SessionClient(base_url, secret, timeout=3600) as client:
        return await Bridge(client, **config).run(worker)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(**json.loads(Path(sys.argv[1]).read_bytes()))))
