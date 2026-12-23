"""Exercise the trusted harness clients against disposable workspace processes."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.errors import HarnessError
from verifiers.v1.harnesses.bash import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.utils.chat_tools import run_bash
from verifiers.v1.harnesses.utils.core import ChatRequest, execute_tool
from verifiers.v1.harnesses.utils.process_proxy import relay_exec
from verifiers.v1.runtimes.session_client import SessionClient


def block_first(request: vf.Request) -> vf.Request | None:
    tool = request.messages[-1]
    if isinstance(tool, vf.ToolMessage) and tool.tool_call_id == "first":
        tool.content = "blocked"
        return request
    return None


@pytest.mark.parametrize("name", ["bash", "browser"])
async def test_chat_executes_only_approved_enabled_calls(workspace_session, name):
    session, env = workspace_session
    if name == "bash":
        harness = BashHarness(BashHarnessConfig(edit=False))
        await harness.setup_worker(env.bridge)
        args = {"command": "echo ran >> log; cat log"}
    else:
        from verifiers.v1.harnesses.browser_use import (
            BrowserUseHarness,
            BrowserUseHarnessConfig,
        )

        harness = BrowserUseHarness(BrowserUseHarnessConfig())
        # One fresh worker per call. Only its input and output protocol matter here.
        script = (
            'import json; print(json.loads(input())); open("log", "a").write("ran\\n")'
        )
        env.bridge.register("browser", [sys.executable, "-c", script], {})
        args = {"code": "first line\nsecond line"}
    session.bind_hooks(vf.Task(env.data), harness)
    session.request_interceptors.append(block_first)
    calls = [
        vf.ToolCall(id=i, name=name, arguments=json.dumps(args))
        for i in ("first", "second")
    ]
    turn = graph.prepare_turn(env.trace, [vf.UserMessage(content="go")])
    node = turn.commit(
        vf.Response(
            id="1",
            created=0,
            model="test",
            message=vf.AssistantMessage(tool_calls=calls),
            finish_reason="tool_calls",
        )
    )
    await session.gate_tool_calls(node)
    request = ChatRequest(env.base_url, env.secret, "test", [], [name], {}, None, None)
    async with SessionClient(env.base_url, env.secret) as client:

        async def execute(call):
            return (
                await execute_tool(
                    client, request, SimpleNamespace(id=call.id, function=call), {}, {}
                )
            )["content"]

        # Retrying the gate must never run the command.
        assert await client.tool("second", name, args) == {"action": "allow"}
        assert await execute(calls[0]) == "blocked"
        assert await execute(calls[1]) == (
            "ran\n" if name == "bash" else args["code"] + "\n"
        )
        request.tools.clear()
        assert "unknown tool" in await execute(calls[1])
        with pytest.raises(HarnessError, match="unsampled"):
            await session.decide_tool("missing", name, {})
    assert await env.workspace.read("log") == b"ran\n"
    assert not env.bridge.workers


async def test_retry_after_lost_worker_ack_executes_once(workspace_session):
    _, env = workspace_session
    await env.bridge.register_process_worker()
    pending = {"open", "write", "release"}

    async def lose_first_ack(response):
        if response.request.url.path == "/execution":
            operation = json.loads(response.request.content)["operation"]
            if operation in pending:
                response.raise_for_status()
                pending.remove(operation)
                raise httpx.ReadError("lost acknowledgement")

    async with SessionClient(env.base_url, env.secret) as client:
        client.event_hooks["response"].append(lose_first_ack)
        assert (
            await run_bash(client, {"command": "echo once >> log; cat log"}) == "once\n"
        )
    assert not pending and not env.bridge.workers
    assert await env.workspace.read("log") == b"once\n"


@pytest.mark.parametrize("phase", ["request", "response"])
async def test_cancel_during_open_releases_the_worker(workspace_session, phase):
    session, env = workspace_session
    await env.bridge.register_process_worker()
    opening = asyncio.get_running_loop().create_future()

    async def hold_open(event):
        request = event if phase == "request" else event.request
        body = json.loads(request.content)
        if body["operation"] == "open":
            opening.set_result(body)
            await asyncio.Future()

    async with SessionClient(env.base_url, env.secret) as client:
        client.event_hooks[phase].append(hold_open)
        task = asyncio.create_task(run_bash(client, {"command": "echo never"}))
        launch = await asyncio.wait_for(opening, 5)
        assert bool(env.bridge.workers) == (phase == "response")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not env.bridge.workers and session.error is None
    with pytest.raises(HarnessError, match="already released"):
        await env.bridge.handle(launch)


async def test_native_launch_inherits_workspace_cwd_without_a_mount(
    workspace_session, monkeypatch
):
    _, env = workspace_session
    await env.bridge.register_process_worker()
    await env.workspace.write("marker", b"in workspace")
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.chdir(env.harness.temp_path())
    metadata = json.dumps([None, {}, str(Path.cwd())])
    async with SessionClient(env.base_url, env.secret) as client:
        rc = await relay_exec(
            client,
            Path(env.workspace.temp_path()),
            [metadata, "/bin/sh", "sh", "-c", "cat marker > result"],
        )
    assert rc == 0
    assert await env.workspace.read("result") == b"in workspace"
