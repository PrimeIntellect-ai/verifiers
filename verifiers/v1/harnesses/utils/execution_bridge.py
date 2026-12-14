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

_HEADER = struct.Struct("!QI")
_LIMIT = 16 * 1024 * 1024
_REFUSED = "Supervisor callbacks are unavailable in split execution"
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
    while buffer:
        if framed:
            if len(buffer) < 4:
                return
            size = struct.unpack_from("!I", buffer)[0] + 4
        else:
            size = buffer.find(b"\n") + 1
        if (size or len(buffer)) > _LIMIT + (4 if framed else 0):
            raise ValueError("execution frame exceeds 16 MiB")
        if not size or len(buffer) < size:
            return
        packet = bytes(buffer[:size])
        del buffer[:size]
        yield packet, json.loads(packet[4:] if framed else packet)


class Bridge:
    def __init__(
        self, client: httpx.AsyncClient, base_url: str, protocol: str, mcp_configs: dict
    ):
        self.client = client
        self.protocol = protocol
        self.url = f"{base_url}/execution"
        self.tool_url = f"{base_url}/tool"
        self.mcp_configs = mcp_configs
        self.pid = uuid.uuid4().hex
        self.history: dict[str, asyncio.Future] = {}
        self.writing = asyncio.Lock()
        self.output = asyncio.Lock()
        self.slots = asyncio.Semaphore(16)

    async def post(self, url: str, body: dict) -> dict:
        for attempt in range(4):
            try:
                response = await self.client.post(url, json=body)
                return response.raise_for_status().json()
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))
        raise AssertionError("unreachable")

    async def rpc(self, operation: str, **kwargs) -> dict:
        # Keep the receipt ID stable across transport retries.
        return await self.post(
            self.url,
            dict(
                operation=operation,
                process_id=self.pid,
                request_id=uuid.uuid4().hex,
                **kwargs,
            ),
        )

    async def write(self, data: bytes) -> None:
        async with self.writing:
            await self.rpc("write", data=base64.b64encode(data).decode())

    async def emit(self, data: bytes) -> None:
        async with self.output:
            await asyncio.to_thread(sys.stdout.buffer.write, data)

    async def chunks(self, stream: str) -> AsyncIterator[bytes]:
        """Resume after the last complete frame if a checkpoint drops the stream."""
        params = {"process_id": self.pid, "stream": stream, "after_seq": "0"}
        retries = 0
        while True:
            pending = bytearray()
            opened = time.monotonic()
            ready = False
            try:
                async with self.client.stream(
                    "GET", self.url + "/stream", params=params
                ) as reply:
                    if reply.status_code in (502, 503, 504):
                        raise httpx.ReadError(
                            f"execution stream returned HTTP {reply.status_code}"
                        )
                    reply.raise_for_status()
                    async for chunk in reply.aiter_bytes():
                        pending.extend(chunk)
                        while len(pending) >= _HEADER.size:
                            seq, size = _HEADER.unpack_from(pending)
                            end = _HEADER.size + size
                            if len(pending) < end:
                                break
                            data = bytes(pending[_HEADER.size : end])
                            del pending[:end]
                            if seq == 0:
                                return
                            if seq == (1 << 64) - 1:
                                raise RuntimeError(data.decode(errors="replace"))
                            if not size:
                                ready = True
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
        # Status polling launches no work. Keep it available after a denied call.
        if method == "host.events" or (
            method != "tool"
            and method.partition(".")[0] not in {"host", "jobs", "services", "watch"}
        ):
            return await self.write(packet)
        params = message.get("params") or {}
        verdict = await self.post(
            self.tool_url,
            {
                "tool_call_id": "rlm:" + str(message["id"]),
                "name": params["name"] if method == "tool" else method,
                "arguments": params["args"] if method == "tool" else params,
            },
        )
        action = verdict["action"]
        if action == "allow":
            return await self.write(packet)
        if action not in ("deny", "stop", "result"):
            raise RuntimeError(f"Unknown tool gate action {action!r}")
        text = (
            verdict.get("reason")
            if action == "stop"
            else verdict.get("message", {}).get("content", "")
        )
        if not isinstance(text, str):
            text = json.dumps(text)
        if method == "tool":
            # Advance the worker's history without executing the blocked command.
            key = "vf-history-" + uuid.uuid4().hex
            receipt = self.history[key] = asyncio.get_running_loop().create_future()
            try:
                await self.write(
                    _pack(
                        {"id": key, "method": "history", "params": params["history"]},
                        True,
                    )
                )
                if await asyncio.wait_for(receipt, 30):
                    raise RuntimeError("execution worker rejected blocked-call history")
            finally:
                del self.history[key]
            reply = {
                "result": {
                    "output": text,
                    "omitted": None,
                    "metric_events": [],
                    "notices": [],
                    "tool_log": "",
                }
            }
        else:
            reply = {"error": text or "execution blocked by policy"}
        await self.emit(_pack({"id": message["id"], **reply}, True))

    async def stdin(self) -> None:
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
        )
        pending = bytearray()
        try:
            while data := await reader.read(65536):
                if self.protocol == "rlm":
                    pending.extend(data)
                    for packet, message in _packets(pending, True):
                        await self.rlm_input(packet, message)
                else:
                    await self.write(data)
            await self.rpc("kill")
        finally:
            transport.close()

    async def mcp_request(self, kind: str, data: dict):
        # The pinned kernel's MCP library asks the supervisor for credentials.
        # Only the harness-side library can ask for a config.
        async def lookup(method, payload):
            if method == "mcp.config":
                return self.mcp_configs.get(payload.get("server"))
            if method == "mcp.list_connections":
                return {
                    "connections": [
                        {
                            "connectionId": n,
                            "label": n,
                            "service": n,
                            "status": "connected",
                        }
                        for n in self.mcp_configs
                    ]
                }
            if method in ("mcp.list_plugins", "mcp.search_plugins"):
                return {"plugins": [], "nextCursor": None}
            raise RuntimeError(_REFUSED)

        if not self.mcp_configs or kind == "mcp.config":
            raise RuntimeError(_REFUSED)
        if kind not in ("mcp.tools", "mcp.call", "mcp.describe", "mcp.search"):
            return await lookup(kind, data)
        mcp = importlib.import_module("rlm.mcp")
        importlib.import_module("rlm").host_request = mcp.host_request = lookup
        if kind == "mcp.tools":
            return await mcp.list_tools(data["server"])
        if kind == "mcp.call":
            return await mcp.call_tool(
                data["server"], data["tool"], data.get("arguments")
            )
        if kind == "mcp.describe":
            return await mcp.describe_tool(data["server"], data["tool"])
        return await mcp.search_tools(
            data["query"], data.get("server"), data.get("limit", 20)
        )

    async def prime_reply(self, message: dict) -> None:
        try:
            data = message.get("data") or {}
            async with asyncio.timeout(630):
                result = await self.mcp_request(data.get("type", ""), data)
            response = {"status": "ok", "result": result}
        except Exception as exc:  # noqa: BLE001 - send the kernel a failed call
            response = {"status": "error", "error": str(exc)}
        await self.write(
            _pack({"type": "host_reply", "id": message["id"], "data": response})
        )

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
                            calls.create_task(
                                self.prime_reply(message)
                            ).add_done_callback(lambda _: self.slots.release())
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
                        error = (
                            _REFUSED
                            if framed
                            else {"code": -32601, "message": _REFUSED}
                        )
                        await self.write(
                            _pack({"id": message.get("id"), "error": error}, framed)
                        )
                        continue
                    elif framed and (receipt := self.history.get(message.get("id"))):
                        if not receipt.done():
                            receipt.set_result(message.get("error"))
                        continue
                    await self.emit(packet)

    async def stderr(self) -> None:
        async for data in self.chunks("stderr"):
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
                    tasks.create_task(self.stdout()),
                    tasks.create_task(self.stderr()),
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
    secret: str, worker: str, module_dir: str | None = None, **config
) -> int:
    if module_dir:
        sys.path.insert(0, module_dir)
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {secret}"},
        timeout=httpx.Timeout(3600, connect=10),
        trust_env=False,
    ) as client:
        return await Bridge(client, **config).run(worker)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(**json.loads(Path(sys.argv[1]).read_bytes()))))
