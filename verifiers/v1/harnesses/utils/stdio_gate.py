"""Harness-local stdio firewall for framed and JSON-RPC workspace kernels.

Runs locally inside the harness sandbox (`{env.agent_dir}`) so tool-gate
verdicts and MCP credentials stay in the harness, while the child kernel
subprocess is routed to the workspace by `exec_supervisor` + `vf-worker relay`.
"""

import asyncio
import contextlib
import importlib
import json
import signal
import struct
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

from verifiers.v1.runtimes.session_client import SessionClient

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


class StdioGate:
    def __init__(
        self,
        client: SessionClient,
        command: list[str],
        protocol: str,
        mcp_configs: dict,
        probe_python: list[str] | None = None,
    ) -> None:
        self.client = client
        self.command = command
        self.protocol = protocol
        self.mcp_configs = mcp_configs
        self.probe_python = probe_python
        self.history: dict[str, asyncio.Future] = {}
        self.writing = asyncio.Lock()
        self.output = asyncio.Lock()
        self.slots = asyncio.Semaphore(16)

    async def write(self, proc: asyncio.subprocess.Process, data: bytes) -> None:
        async with self.writing:
            assert proc.stdin is not None
            if proc.stdin.is_closing():
                return
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass

    @staticmethod
    def _write_stdout(data: bytes) -> None:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    async def emit(self, data: bytes) -> None:
        async with self.output:
            await asyncio.to_thread(self._write_stdout, data)

    async def rlm_input(
        self, proc: asyncio.subprocess.Process, packet: bytes, message: dict
    ) -> None:
        method = message.get("method", "")
        params = message.get("params") or {}
        # Status polling launches no work. Keep it available after a denied call.
        if method == "tool":
            name, args = params["name"], params["args"]
        elif method != "host.events" and method.partition(".")[0] in _RLM_GATED:
            name, args = method, params
        else:
            return await self.write(proc, packet)
        verdict = await self.client.tool("rlm:" + str(message["id"]), name, args)
        action = verdict["action"]
        if action == "allow":
            return await self.write(proc, packet)
        if action == "stop":
            text = verdict.get("reason")
        elif action == "deny":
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
                await self.write(proc, _pack(update, True))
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

    async def stdin(self, proc: asyncio.subprocess.Process) -> None:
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
                        await self.rlm_input(proc, packet, message)
                else:
                    await self.write(proc, data)
            if proc.stdin is not None:
                proc.stdin.close()
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()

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

    async def prime_reply(
        self, proc: asyncio.subprocess.Process, message: dict
    ) -> None:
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
        await self.write(proc, packet)

    async def stdout(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        framed = self.protocol == "rlm"
        pending = bytearray()
        async with asyncio.TaskGroup() as calls:
            while data := await proc.stdout.read(65536):
                pending.extend(data)
                for packet, message in _packets(pending, framed):
                    if self.protocol == "prime":
                        if message.get("event") == "host_request":
                            await self.slots.acquire()
                            task = calls.create_task(self.prime_reply(proc, message))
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
                        await self.write(proc, _pack(refusal, framed))
                        continue
                    elif framed and (receipt := self.history.get(message.get("id"))):
                        if not receipt.done():
                            receipt.set_result(message.get("error"))
                        continue
                    await self.emit(packet)

    async def run(self) -> int:
        if self.protocol == "prime" and sys.argv[2:5] == ["-P", "-s", "-c"]:
            assert self.probe_python is not None
            probe = await asyncio.create_subprocess_exec(
                *self.probe_python,
                "-c",
                sys.argv[5],
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            return await probe.wait()

        proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.TaskGroup() as tasks:
                out_task = tasks.create_task(self.stdout(proc))
                in_task = tasks.create_task(self.stdin(proc))
                code = await proc.wait()
                in_task.cancel()
                async with asyncio.timeout(10):
                    await out_task
            return code
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), 5)
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), 2)


async def main(
    base_url: str, secret: str, module_dir: str | None = None, **config
) -> int:
    if module_dir:
        sys.path.insert(0, module_dir)
    task = asyncio.current_task()
    assert task is not None
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, task.cancel)
    async with SessionClient(base_url, secret, timeout=3600) as client:
        return await StdioGate(client, **config).run()


if __name__ == "__main__":
    try:
        rc = asyncio.run(main(**json.loads(Path(sys.argv[1]).read_bytes())))
    except asyncio.CancelledError:
        rc = 143
    raise SystemExit(rc)
