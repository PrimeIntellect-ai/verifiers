"""The stdio relay must preserve packets across a freeze and restrict callbacks."""

import json
import struct
import sys
from unittest.mock import AsyncMock

import httpx
import pytest

from verifiers.v1.harnesses.utils.execution_bridge import Bridge, _pack
from verifiers.v1.runtimes.session_client import SessionClient


@pytest.mark.parametrize(
    ("url", "use_proxy"),
    [("http://host/session", False), ("https://shared/session", True)],
)
async def test_worker_retry_keeps_its_input_sequence(url, use_proxy):
    sent = []

    def write(request):
        assert request.url.path == "/session/execution"
        assert request.headers["authorization"] == "Bearer token"
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            raise httpx.ReadError("lost reply")
        return httpx.Response(200, json={})

    async with SessionClient(
        url, "token", transport=httpx.MockTransport(write)
    ) as client:
        assert client.trust_env is use_proxy
        bridge = Bridge(client, "raw", {})
        await bridge.write(b"run once")
        await bridge.write(b"next")
    first, retry, following = sent
    assert first == retry and first["seq"] == 1
    assert following["seq"] == 2


async def test_reconnect_after_partial_packet():
    cursors = []
    reply = _pack({"id": 1, "result": "ok"})

    def stream(request):
        cursors.append(request.url.params["after_seq"])
        second = struct.pack("!QI", 2, len(reply) - 5) + reply[5:]
        if len(cursors) == 1:
            data = struct.pack("!QI", 1, 5) + reply[:5] + second[:-1]
        else:
            data = second + bytes(12)
        return httpx.Response(200, content=data)

    async with SessionClient(
        "http://session", "k", transport=httpx.MockTransport(stream)
    ) as client:
        bridge = Bridge(client, "codex", {})
        bridge.emit = AsyncMock()
        await bridge.stdout()
        assert cursors == ["0", "1"]
        bridge.emit.assert_awaited_once_with(reply)


async def test_denied_rlm_tool_only_advances_history():
    bridge = Bridge(AsyncMock(), "rlm", {})
    bridge.client.tool = AsyncMock(
        return_value={"action": "deny", "message": {"content": "blocked"}}
    )
    bridge.emit = AsyncMock()
    params = {"name": "ipython", "args": {"code": "print(1)"}, "history": ["prev"]}
    call = {"id": 7, "method": "tool", "params": params}

    async def worker(packet):
        message = json.loads(packet[4:])
        assert message["method"] == "history" and message["params"] == ["prev"]
        bridge.history[message["id"]].set_result(None)

    bridge.write = worker
    await bridge.rlm_input(_pack(call, True), call)
    assert not bridge.history
    reply = json.loads(bridge.emit.await_args.args[0][4:])
    assert reply["id"] == 7 and reply["result"]["output"] == "blocked"


@pytest.mark.parametrize("kind", ["mcp.config", "agent.message"])
async def test_prime_kernel_cannot_call_supervisor(kind):
    bridge = Bridge(AsyncMock(), "prime", {"tools": {"secret": "token"}})
    bridge.write = AsyncMock()
    await bridge.prime_reply({"id": 1, "data": {"type": kind, "server": "tools"}})
    packet = bridge.write.await_args.args[0]
    assert json.loads(packet)["data"]["status"] == "error"
    assert b"callbacks are unavailable" in packet and b"token" not in packet


async def test_prime_import_probe_uses_workspace_even_with_closed_stdin(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["bridge", "config", "-P", "-s", "-c", "import rlm"]
    )
    bridge = Bridge(AsyncMock(), "prime", {})
    bridge.rpc = AsyncMock(return_value={"exit_code": 1})
    bridge.write = AsyncMock()
    assert await bridge.run("prime_agent") == 1
    bridge.rpc.assert_any_await("open", worker="prime_probe")
    bridge.write.assert_awaited_once_with(b"import rlm\n")


async def test_worker_wait_outlasts_read_timeouts(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["bridge", "config", "-P", "-s", "-c", "import rlm"]
    )
    timeouts = 5

    def handle(request):
        nonlocal timeouts
        if json.loads(request.content)["operation"] == "wait" and timeouts:
            timeouts -= 1
            raise httpx.ReadTimeout("worker still running")
        return httpx.Response(200, json={"exit_code": 3})

    async with SessionClient(
        "http://session", "k", transport=httpx.MockTransport(handle)
    ) as client:
        assert await Bridge(client, "prime", {}).run("prime_agent") == 3
    assert not timeouts
