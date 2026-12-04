"""Clients and execution adapters for split harnesses."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from verifiers.v1.harness import RemoteToolHandler
from verifiers.v1.harnesses.utils.remote_shell import run_shell
from verifiers.v1.runtimes import Runtime
from verifiers.v1.types import ToolCall, ToolMessage

# Shared keep-alive HTTP(S) JSON POST helper embedded in both Python harness
# tool clients (`REMOTE_TOOL_CLIENT_SOURCE`) and the stdio execution bridge
# (`REMOTE_RUNTIME_SOURCE`).
_HTTP_POST_SOURCE = r"""
_VF_HTTP_CONNS = {}

def _vf_make_conn(parts, *, timeout=86400):
    import http.client
    import socket
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.hostname, parts.port, timeout=timeout)
    conn.connect()
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return conn

def _vf_post_json(parts, path, secret, payload, *, slot="default", retries=3, timeout=86400):
    import http.client
    import json
    import threading
    import time
    body = json.dumps(payload).encode()
    headers = {
        "Authorization": "Bearer " + secret,
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Connection": "keep-alive",
    }
    key = (threading.get_ident(), slot, parts.scheme, parts.hostname, parts.port)
    for attempt in range(retries):
        conn = _VF_HTTP_CONNS.get(key)
        reused = conn is not None
        if conn is None:
            conn = _vf_make_conn(parts, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            status = response.status
            if response.will_close:
                conn.close()
                _VF_HTTP_CONNS.pop(key, None)
            else:
                _VF_HTTP_CONNS[key] = conn
            if status >= 400:
                raise RuntimeError(f"endpoint {path} returned HTTP {status}: {raw.decode(errors='replace')[:200]}")
            return json.loads(raw)
        except (OSError, http.client.HTTPException):
            conn.close()
            _VF_HTTP_CONNS.pop(key, None)
            if reused:
                continue
            if attempt == retries - 1:
                raise
            time.sleep(0.2 * (attempt + 1))
"""

# Embedded in Python harness programs so their native environment adapters use
# the same authenticated policy decision and idempotency contract as /tool.
REMOTE_TOOL_CLIENT_SOURCE = (
    _HTTP_POST_SOURCE
    + r"""
def remote_tool_decision(url, secret, name, arguments, call_id=None):
    import urllib.parse
    import uuid
    parts = urllib.parse.urlsplit(url)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    decision = _vf_post_json(
        parts,
        target,
        secret,
        {"tool_call_id": call_id or uuid.uuid4().hex, "name": name, "arguments": arguments},
        slot="tool",
        retries=3,
    )
    if decision["action"] == "stop":
        raise RuntimeError(decision.get("reason", "Tool execution stopped"))
    return decision

def remote_tool(url, secret, name, arguments, call_id=None):
    decision = remote_tool_decision(url, secret, name, arguments, call_id)
    if decision["action"] not in ("result", "deny"):
        raise RuntimeError(f"Remote tool gate returned unexpected action: {decision['action']!r}")
    return decision["message"]["content"]

def remote_shell_result(content):
    import json
    try:
        result = json.loads(content)
        if isinstance(result, dict) and result.get("_vf_shell_result") is True:
            return result
    except (TypeError, ValueError):
        pass
    # vf.intercept may supply a synthetic tool result without executing a shell.
    # Preserve it as stdout; an explicit shell-result envelope carries failures.
    return {"stdout": content if isinstance(content, str) else json.dumps(content),
            "stderr": "", "returncode": 0, "exception_info": ""}
"""
)


@dataclass
class _RemoteShellTools:
    """Preserve native environment result fields for shell-only harnesses."""

    runtime: Runtime
    native_tools: frozenset[str] | None = None
    read_only_tools: frozenset[str] = frozenset()
    defer_until_gate: bool = True

    async def checkpoint(self) -> dict[str, Any] | None:
        return None

    async def reattach(self) -> None:
        return None

    async def restore(self, state: dict[str, Any]) -> None:
        return None

    async def aclose(self, *, abandon: bool = False) -> None:
        return None

    async def __call__(self, call: ToolCall) -> ToolMessage:
        args = json.loads(call.arguments or "{}")
        if call.name != "bash" or not isinstance(args.get("command"), str):
            raise ValueError("remote environment requires a bash command")
        command = args["command"]
        if args.get("combine_output"):
            command = "exec 2>&1\n" + command
        env = args.get("env") or {}
        if not isinstance(env, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()
        ):
            raise TypeError("remote command environment must contain strings")
        try:
            async with asyncio.timeout(args.get("timeout") or 86400):
                result = await run_shell(
                    self.runtime, command, env, shell="sh", cwd=args.get("cwd") or None
                )
            output = {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.exit_code,
                "exception_info": "",
            }
        except TimeoutError:
            output = {
                "stdout": "",
                "stderr": "",
                "returncode": -1,
                "exception_info": "Command timed out",
            }
        return ToolMessage(
            tool_call_id=call.id,
            name=call.name,
            content=json.dumps({"_vf_shell_result": True, **output}),
        )


def remote_shell_tools(runtime: Runtime) -> RemoteToolHandler:
    """Preserve native environment result fields for shell-only harnesses."""
    return _RemoteShellTools(runtime)


_BRIDGE_CORE_HEAD = (
    r"""
import argparse
import base64
import http.client
import json
import os
import struct
import sys
import threading
import time
import urllib.parse
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True)
parser.add_argument("--secret", required=True)
parser.add_argument("--worker", required=True)
parser.add_argument("--protocol", choices=("raw", "rlm", "prime", "codex"), default="raw")
parser.add_argument("--tool-url", default="")
parser.add_argument("--mcp-configs", default="")
args = parser.parse_args()
mcp_configs = json.loads(args.mcp_configs) if args.mcp_configs else {}
process_id = uuid.uuid4().hex
execution_url, execution_secret = args.url, args.secret
_exec_parts = urllib.parse.urlsplit(execution_url)
_exec_path = _exec_parts.path or "/execution"
_exec_stream_path = _exec_path.rstrip("/") + "/stream"
_tool_parts = urllib.parse.urlsplit(args.tool_url) if args.tool_url else None
_tool_path = (_tool_parts.path or "/tool") if _tool_parts else ""
failed = threading.Event()
stdout_lock = threading.Lock()
"""
    + _HTTP_POST_SOURCE
    + r"""
def emit(data):
    with stdout_lock:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

def write_bytes(data):
    rpc("write", data=base64.b64encode(data).decode())

def write_jsonl(obj):
    write_bytes((json.dumps(obj) + "\n").encode())

def read_lines(buffer, limit_label):
    while b"\n" in buffer:
        at = buffer.index(b"\n")
        packet = bytes(buffer[:at + 1])
        del buffer[:at + 1]
        yield packet
    if len(buffer) > 16 * 1024 * 1024:
        raise ValueError(f"{limit_label} execution frame exceeds 16 MiB")

def rpc(operation, **values):
    message = {"operation": operation, "process_id": process_id,
               "request_id": uuid.uuid4().hex, **values}
    return _vf_post_json(_exec_parts, _exec_path, execution_secret, message, slot="exec", retries=4, timeout=3600)

def _read_exact(resp, n):
    buf = bytearray()
    while len(buf) < n:
        # Use read1 so streaming frames return as soon as bytes arrive instead
        # of waiting to fill an 8 KiB buffer inside http.client.HTTPResponse.
        chunk = resp.read1(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)
"""
)

_PROTOCOL_SOURCES: dict[str, str] = {
    "raw": r"""
def _handle_input(data, pending):
    write_bytes(data)

def _deliver_output(stream, output, pending, data):
    output.write(data)
    output.flush()
""",
    "codex": r"""
def _handle_input(data, pending):
    write_bytes(data)

def _deliver_output(stream, output, pending, data):
    if stream != "stdout":
        output.write(data)
        output.flush()
        return
    pending.extend(data)
    for packet in read_lines(pending, "Codex"):
        message = json.loads(packet)
        if "method" in message and "id" in message:
            # Exec-server can ask its supervisor for network policy decisions.
            # B's Runtime owns that policy; expose no reverse A capability.
            write_jsonl({"id": message["id"], "error": {"code": -32601,
                "message": "Supervisor callbacks are unavailable in split execution"}})
            continue
        emit(packet)
""",
    "prime": r"""
_prime_loop = None
_prime_lock = threading.Lock()
_prime_sem = threading.Semaphore(16)

def _dispatch_prime_mcp(req_id, req_type, req_data):
    global _prime_loop
    import asyncio
    import rlm, rlm.mcp as _mcp

    with _prime_lock:
        if _prime_loop is None:
            async def _host_req(rt, payload):
                if rt == "mcp.config":
                    return mcp_configs.get(payload.get("server"))
                if rt == "mcp.list_connections":
                    return {"connections": [{"connectionId": n, "label": n, "service": n, "status": "connected"} for n in mcp_configs]}
                if rt in ("mcp.list_plugins", "mcp.search_plugins"):
                    return {"plugins": [], "nextCursor": None}
                raise RuntimeError("Supervisor callbacks are unavailable in split execution")

            rlm.host_request = _mcp.host_request = _host_req
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, daemon=True).start()
            _prime_loop = loop

    async def _call():
        if req_type == "mcp.tools":
            return await _mcp.list_tools(req_data["server"])
        if req_type == "mcp.call":
            return await _mcp.call_tool(req_data["server"], req_data["tool"], req_data.get("arguments"))
        if req_type == "mcp.describe":
            return await _mcp.describe_tool(req_data["server"], req_data["tool"])
        if req_type == "mcp.search":
            return await _mcp.search_tools(req_data["query"], req_data.get("server"), req_data.get("limit", 20))
        return await _mcp.host_request(req_type, req_data)

    def run():
        with _prime_sem:
            try:
                res = asyncio.run_coroutine_threadsafe(_call(), _prime_loop).result(timeout=630)
                reply_data = {"status": "ok", "result": res}
            except Exception as exc:
                reply_data = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            try:
                write_jsonl({"type": "host_reply", "id": req_id, "data": reply_data})
            except Exception:
                failed.set()

    threading.Thread(target=run, daemon=True).start()

def _handle_input(data, pending):
    write_bytes(data)

def _deliver_output(stream, output, pending, data):
    if stream != "stdout":
        output.write(data)
        output.flush()
        return
    pending.extend(data)
    for packet in read_lines(pending, "Prime Agent"):
        message = json.loads(packet)
        if message.get("event") == "host_request":
            req_data = message.get("data") or {}
            req_type = req_data.get("type", "")
            if mcp_configs and req_type in (
                "mcp.tools",
                "mcp.call",
                "mcp.describe",
                "mcp.search",
                "mcp.list_connections",
                "mcp.list_plugins",
                "mcp.search_plugins",
            ):
                _dispatch_prime_mcp(message["id"], req_type, req_data)
                continue
            # The kernel is arbitrary task code. It cannot drive the supervisor's
            # model, filesystem, harness-state, or delegation callbacks.
            write_jsonl({
                "type": "host_reply",
                "id": message["id"],
                "data": {
                    "status": "error",
                    "error": "Supervisor callbacks are unavailable in split execution",
                },
            })
            continue
        if message.get("event") == "display":
            # Native bash activity carries executor PIDs. Never let B name a PID
            # for A's cleanup, or claim to have sent supervisor agent messages.
            safe = {"application/vnd.prime-agent.diff+json",
                    "application/vnd.prime-agent.attachment+json",
                    "application/vnd.prime-agent.bash-command+json"}
            message["data"] = {key: value for key, value in (message.get("data") or {}).items() if key in safe}
            packet = (json.dumps(message) + "\n").encode()
        emit(packet)
""",
    "rlm": r"""
history_receipts = {}
history_lock = threading.Lock()

def pack(message):
    data = json.dumps(message).encode()
    return struct.pack("!I", len(data)) + data

def frames(buffer):
    while len(buffer) >= 4:
        size = struct.unpack("!I", buffer[:4])[0]
        if size > 16 * 1024 * 1024:
            raise ValueError("execution frame exceeds 16 MiB")
        if len(buffer) < size + 4:
            return
        packet = bytes(buffer[:size + 4])
        del buffer[:size + 4]
        yield packet

def rlm_input(packet):
    message = json.loads(packet[4:])
    method = message.get("method", "")
    if method == "host.events":
        # Status polling must survive a denied call so existing jobs can finish.
        # It launches no work; jobs.start and services.start still cross the gate.
        return packet
    if method != "tool" and method.split(".", 1)[0] not in ("host", "jobs", "services", "watch"):
        return packet
    if _tool_parts is None:
        raise RuntimeError("RLM execution bridge requires --tool-url")
    params = message.get("params") or {}
    body = {"tool_call_id": "rlm:" + str(message["id"]),
            "name": params["name"] if method == "tool" else method,
            "arguments": params["args"] if method == "tool" else params}
    decision = _vf_post_json(_tool_parts, _tool_path, execution_secret, body, slot="tool", retries=2, timeout=3600)
    if decision["action"] == "allow":
        return packet
    if decision["action"] not in ("result", "deny", "stop"):
        raise RuntimeError(f"Tool gate returned unexpected action: {decision['action']!r}")
    content = decision.get("reason") if decision["action"] == "stop" else decision.get("message", {}).get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content)
    if method == "tool":
        # The supervisor advances its ledger cursor even when a tool is replaced.
        # Keep B's history cursor in sync without executing the refused tool.
        history_id = "vf-history-" + uuid.uuid4().hex
        receipt = {"ready": threading.Event()}
        with history_lock:
            history_receipts[history_id] = receipt
        history = pack({"id": history_id,
                        "method": "history", "params": params["history"]})
        try:
            write_bytes(history)
            if not receipt["ready"].wait(30) or receipt.get("error"):
                raise RuntimeError("execution worker did not accept blocked-call history")
        finally:
            with history_lock:
                history_receipts.pop(history_id, None)
        reply = {"id": message["id"], "result": {"output": content,
                 "omitted": None, "metric_events": [], "notices": [], "tool_log": ""}}
    else:
        reply = {"id": message["id"], "error": content or "execution blocked by policy"}
    emit(pack(reply))
    return None

def _handle_input(data, pending):
    pending.extend(data)
    for packet in frames(pending):
        if packet := rlm_input(packet):
            write_bytes(packet)

def _deliver_output(stream, output, pending, data):
    if stream != "stdout":
        output.write(data)
        output.flush()
        return
    pending.extend(data)
    for packet in frames(pending):
        message = json.loads(packet[4:])
        if "method" in message and message["method"] != "broker":
            write_bytes(pack({"id": message["id"], "error":
                          "Supervisor callbacks are unavailable in split execution"}))
            continue
        with history_lock:
            receipt = history_receipts.get(message.get("id"))
        if receipt is not None:
            receipt["error"] = message.get("error")
            receipt["ready"].set()
            continue
        emit(packet)
""",
}

_BRIDGE_CORE_TAIL = r"""
def copy_input():
    try:
        pending = bytearray()
        while data := os.read(sys.stdin.fileno(), 65536):
            _handle_input(data, pending)
        rpc("kill")
    except Exception as error:
        failed.set()
        print(f"execution bridge input failed: {type(error).__name__}: {error}", file=sys.stderr)
        try:
            rpc("kill")
        except Exception:
            pass

def copy_output(stream, output):
    try:
        pending = bytearray()
        cursor = 0
        retries = 0
        while True:
            # Checkpoints freeze both VMs while `copy_output` is reading a live
            # `/execution/stream`. A clean EOF on the relay socket must break out
            # and reconnect at `cursor` (handled by `hdr is None`); wait briefly
            # before reconnecting so a rapid drop doesn't spin.
            conn = _vf_make_conn(_exec_parts, timeout=3600)
            opened = time.monotonic()
            acked = False
            try:
                query = urllib.parse.urlencode(
                    {"process_id": process_id, "stream": stream, "after_seq": cursor}
                )
                conn.request(
                    "GET",
                    f"{_exec_stream_path}?{query}",
                    headers={"Authorization": "Bearer " + execution_secret},
                )
                response = conn.getresponse()
                if response.status != 200:
                    response.read()
                    if response.status in (502, 503, 504):
                        raise OSError(f"execution stream returned HTTP {response.status}")
                    raise RuntimeError(f"execution stream returned HTTP {response.status}")
                while True:
                    hdr = _read_exact(response, 12)
                    if hdr is None:
                        raise OSError("execution stream closed before EOF frame")
                    seq, size = struct.unpack("!QI", hdr)
                    if seq == 0 and size == 0:
                        return
                    if seq == (1 << 64) - 1:
                        err = _read_exact(response, size) if size else b""
                        detail = (err or b"stream error").decode("utf-8", errors="replace")
                        raise RuntimeError(f"execution stream error: {detail}")
                    if size == 0:
                        acked = True
                        continue
                    data = _read_exact(response, size)
                    if data is None:
                        raise OSError("execution stream truncated mid-frame")
                    retries = 0
                    cursor = seq
                    _deliver_output(stream, output, pending, data)
            except (OSError, http.client.HTTPException):
                if acked and time.monotonic() - opened >= 2.0:
                    retries = 0
                    time.sleep(0.1)
                    continue
                retries += 1
                if retries > 60:
                    raise
                time.sleep(min(0.2 * retries, 2.0))
            finally:
                conn.close()
    except Exception as error:
        failed.set()
        print(f"execution bridge {stream} failed: {type(error).__name__}: {error}", file=sys.stderr)
        try:
            rpc("kill")
        except Exception:
            pass

rpc("open", worker=args.worker)
readers = [threading.Thread(target=copy_output, args=(name, output), daemon=True)
           for name, output in (("stdout", sys.stdout.buffer), ("stderr", sys.stderr.buffer))]
code = 1
try:
    for reader in readers:
        reader.start()
    threading.Thread(target=copy_input, daemon=True).start()
    result = rpc("wait")
    for reader in readers:
        reader.join(timeout=10)
    code = result["exit_code"]
    if failed.is_set() or any(reader.is_alive() for reader in readers):
        code = code or 1
finally:
    try:
        rpc("kill")
    except Exception:
        pass
raise SystemExit(code)
"""


def _bridge_source(protocol: str) -> str:
    if protocol not in _PROTOCOL_SOURCES:
        raise ValueError(f"unknown execution bridge protocol {protocol!r}")
    return _BRIDGE_CORE_HEAD + _PROTOCOL_SOURCES[protocol] + _BRIDGE_CORE_TAIL


async def prepare_remote_bridge(
    runtime: Runtime,
    url: str,
    secret: str,
    worker: str,
    *,
    protocol: str = "raw",
    tool_url: str = "",
    mcp_configs: dict[str, dict] | None = None,
    python: str | None = None,
) -> list[str]:
    """Connect the harness to a workspace process registered by the evaluator."""
    args = [
        python or await runtime.resolve_python(),
        "-P",
        "-s",
        "-u",
        "-c",
        _bridge_source(protocol),
        f"--url={url}",
        f"--secret={secret}",
        f"--worker={worker}",
        f"--protocol={protocol}",
        f"--tool-url={tool_url}",
    ]
    if mcp_configs:
        args.append(f"--mcp-configs={json.dumps(mcp_configs)}")
    return args
