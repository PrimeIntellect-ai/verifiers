"""Unit tests for the slimmed split harness session, gateway, and host interception stack."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import test_utils, web

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.errors import HarnessError, RelayError
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.harness_session import (
    GatewayClient,
    HarnessSessionServer,
)
from verifiers.v1.interception.launcher import (
    _SESSION_IMPORT_CHECK,
    HarnessSessionHandle,
)
from verifiers.v1.mcp.auth import read_route, route_config, write_route
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.state import State
from verifiers.v1.types import Request


class _CustomState(State):
    count: int = 0


@pytest.fixture
async def local_runtime():
    async with provision_runtime(SubprocessConfig()) as runtime:
        yield runtime


@pytest.fixture
def session():
    ctx = ModelContext(
        model="scripted", client=EvalClientConfig(base_url="http://127.0.0.1:9/v1")
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        state=_CustomState(count=1),
    )
    return RolloutSession(ModelRoute(ctx), trace, workspace_root="/workspace")


@pytest.fixture
async def session_server(tmp_path, local_runtime, session):
    socket = str(tmp_path / "control.sock")
    server = HarnessSessionServer(
        session,
        box_secret="box-secret",
        gateway=GatewayClient("http://127.0.0.1:9", "gw-token"),
        control_socket_path=socket,
    )
    try:
        handle = HarnessSessionHandle(
            local_runtime,
            "t",
            running={
                "dir": str(tmp_path),
                "url": await server.start(),
                "control_socket": socket,
            },
        )
        handle._python = sys.executable
        yield server, handle
    finally:
        await server.stop()


def test_launcher_probe_uses_find_spec_without_importing_heavy_packages() -> None:
    """Probing a prepared image must not initialize the model libraries."""
    check = f"""
import sys
{_SESSION_IMPORT_CHECK}
for module in ("anthropic", "numpy", "openai", "prime_sandboxes", "renderers"):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, "-c", check], check=True)


async def test_launcher_ships_loose_hook_beside_packaged_tasks(monkeypatch):
    from verifiers.v1.interception import launcher
    from verifiers.v1.mcp import launch

    # A neighboring pyproject.toml need not include this module in its wheel.
    hook = type("Task", (), {"__module__": "loose_task"})
    monkeypatch.setitem(sys.modules, "loose_task", SimpleNamespace(__file__=__file__))
    monkeypatch.setattr(
        launch, "_package_dir", lambda cls: "task" if cls is hook else "vf"
    )
    monkeypatch.setattr(
        launch, "install_in_runtime", AsyncMock(return_value="/venv/bin/python")
    )
    stage = AsyncMock()
    monkeypatch.setattr(launcher, "_stage_overlay", stage)
    runtime = SimpleNamespace(
        type="prime",
        run=AsyncMock(return_value=SimpleNamespace(stdout="/venv/bin/python\n")),
    )
    python, env = await launcher._ensure_session_runtime(runtime, task_cls=hook)
    assert python == "/venv/bin/python"
    stage.assert_awaited_once()
    assert env["PYTHONPATH"].startswith("/var/tmp/vf-extra-")


async def test_daemon_requires_the_harness_for_tool_policy():
    from verifiers.v1.interception.harness_session import _build_daemon_session

    with pytest.raises(ModuleNotFoundError, match="unpackaged_harness"):
        await _build_daemon_session(
            {"harness_cls": "unpackaged_harness:Harness"}, SimpleNamespace()
        )


async def test_host_interception_has_no_workspace_fs(session) -> None:
    assert not hasattr(session, "workspace_fs")
    async with (
        InterceptionServer() as server,
        server.acquire(session) as (base, model_secret, _),
        aiohttp.ClientSession() as http,
        http.post(
            f"{base}/workspace-fs",
            json={"op": "stat", "path": ""},
            headers={"Authorization": f"Bearer {model_secret}"},
        ) as resp,
    ):
        assert resp.status == 404


@pytest.mark.parametrize("fail", [False, True])
async def test_remote_request_hook_reaches_host_before_sampling(session_server, fail):
    from verifiers.v1.errors import TaskError

    server, handle = session_server
    vm = server.session
    trace = vf.Trace(agent=vm.trace.agent, task=vm.trace.task)
    host = RolloutSession(vm.route, trace)

    def stop(request: Request):
        if fail:
            raise ValueError("bad task hook")
        return True, {"reason": "done"}

    vm.request_stops.append(stop)
    async with (
        InterceptionServer() as gateway,
        gateway.acquire(host) as (url, token, _),
        aiohttp.ClientSession() as http,
    ):
        await server.gateway.configure(gateway_url=url, gateway_token=token)
        async with http.post(
            handle.url + "/v1/chat/completions",
            headers={"Authorization": "Bearer box-secret"},
            json={"model": "scripted", "messages": [{"role": "user", "content": "hi"}]},
        ) as reply:
            assert reply.status == 400, await reply.text()
        assert not trace.calls and not vm.trace.calls
        if fail:
            assert isinstance(host.aborted, TaskError)
            assert "bad task hook" in str(host.aborted)
        else:
            assert trace.stop_condition == "stop"
            assert trace.stop_info == {"reason": "done"}
            assert trace.messages == vm.trace.messages


async def test_harness_session_owns_workspace_fs_and_tracks_hook_state(
    session_server,
) -> None:
    class FakeFS:
        def __init__(self) -> None:
            self.closed = 0

        async def call(self, op: str, path: str = "", **kwargs):
            return {"op": op, "path": path, "extra": kwargs}

        async def close_reader(self) -> None:
            self.closed += 1

    server, handle = session_server
    fs = server.workspace_fs = FakeFS()
    headers = {"Authorization": "Bearer box-secret"}
    async with aiohttp.ClientSession(headers=headers) as http:
        async with http.post(
            f"{handle.url}/workspace-fs",
            json={"op": "stat", "path": "foo.txt"},
        ) as resp:
            assert resp.status == 200
            data = await resp.json()
            assert data["ok"] is True and data["path"] == "foo.txt"
        async with http.get(f"{handle.url}/state") as resp:
            assert resp.status == 404

    original = await handle.quiesce()
    assert original["state_dirty"] is False and original["state"]["count"] == 1
    assert fs.closed == 1
    await handle.resume()
    state = server.session.trace.state
    assert isinstance(state, _CustomState)
    state.count = 42
    changed = await handle.quiesce()
    assert changed["state_dirty"] is True and changed["state"]["count"] == 42
    await handle.resume()
    final = await handle.finalize()
    assert final["state_dirty"] is False and final["state"]["count"] == 42


async def test_execution_retries_keep_one_receipt_per_delivered_input(monkeypatch):
    from verifiers.v1.runtimes import execution

    process = AsyncMock()
    bridge = execution.ExecutionConnection(SimpleNamespace())
    bridge.register("worker", ["worker"], {})
    monkeypatch.setattr(bridge, "_exec", AsyncMock(return_value=process))
    try:
        await bridge.handle(
            {
                "operation": "open",
                "worker": "worker",
                "request_id": "a",
                "process_id": "w",
            }
        )
        write = {
            "operation": "write",
            "request_id": "b",
            "process_id": "w",
            "data": "eA==",
        }
        await asyncio.gather(bridge.handle(write), bridge.handle(write))
        with pytest.raises(HarnessError, match="reused"):
            await bridge.handle({**write, "data": "eQ=="})
        process.write.assert_awaited_once()
        bridge.mark_sent("b")
        bridge.mark_sent("b")
        monkeypatch.setattr(execution, "_RECEIPT_CHECKPOINT_WINDOW", -1)
        bridge._evict_receipts()
        assert list(bridge.receipts) == ["a"]  # Still waiting for delivery.
    finally:
        await bridge.aclose()


async def test_stream_reconnect_after_backpressure(monkeypatch):
    from verifiers.v1.runtimes import execution

    async def output():
        for chunk in (b"abc", b"def", b"x"):
            yield chunk

    monkeypatch.setattr(execution, "_MAX_STREAM_BUF_BYTES", 6)
    bridge = execution.ExecutionConnection(SimpleNamespace())
    bridge.register("worker", ["worker"], {})
    process = AsyncMock(stdout=output())
    monkeypatch.setattr(bridge, "_exec", AsyncMock(return_value=process))
    try:
        await bridge.open_worker("w", "worker")
        first = bridge.iter_stream("w", "stdout")
        assert await anext(first) == (1, b"abc")
        await first.aclose()
        async with asyncio.timeout(2):
            resumed = bridge.iter_stream("w", "stdout", after_seq=1)
            assert [part async for part in resumed] == [(2, b"def"), (3, b"x")]
        with pytest.raises(HarnessError, match="overflowed"):
            await anext(bridge.iter_stream("w", "stdout"))
        with pytest.raises(HarnessError, match="exceeds"):
            await anext(bridge.iter_stream("w", "stdout", after_seq=4))
    finally:
        await bridge.aclose()


async def test_workspace_fs_drains_before_detach_and_holds_until_resume(session_server):
    entered = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    class BlockingFS:
        async def call(self, op, path):
            calls.append(path)
            entered.set()
            await finish.wait()
            return {}

        async def close_reader(self):
            calls.append("detach")

    server, handle = session_server
    server.workspace_fs = BlockingFS()
    url = handle.url
    try:
        async with aiohttp.ClientSession(
            headers={"Authorization": "Bearer box-secret"}
        ) as client:

            async def write(path):
                async with client.post(
                    f"{url}/workspace-fs", json={"op": "write", "path": path}
                ) as response:
                    assert (await response.json())["ok"]

            async with asyncio.timeout(10):
                first = asyncio.create_task(write("first"))
                await entered.wait()
                pause = asyncio.create_task(handle.quiesce())
                while server.session.flowing.is_set():
                    await asyncio.sleep(0.01)
                assert calls == ["first"]
                finish.set()
                await first
                await pause
                late = asyncio.create_task(write("late"))
                await asyncio.wait({late}, timeout=0.1)
                assert calls == ["first", "detach"]
                await handle.resume()
                await late
                assert calls == ["first", "detach", "late"]
    finally:
        finish.set()
        server.session.resume()


@pytest.mark.skipif(
    not os.environ.get("VF_TEST_FUSE"), reason="requires a Linux FUSE mount"
)
@pytest.mark.parametrize("worker", [True, False], ids=["worker", "sh"])
async def test_kernel_workspace_mount(tmp_path, worker, local_runtime, session_server):
    """Exercise fusepy's real create/open callbacks and their file flags."""
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseMount

    runtime = local_runtime
    workspace = runtime.backend.workdir
    bridge = ExecutionConnection(runtime)
    server, handle = session_server
    fs = WorkspaceFSClient(runtime, str(workspace), bridge=bridge if worker else None)
    server.session.execution_bridge = bridge
    server.workspace_fs = fs
    base = handle.url
    view = tmp_path / "mnt"
    mount = WorkspaceFuseMount(
        mountpoint=str(view),
        url=f"{base}/workspace-fs",
        secret="box-secret",
    )
    server.fuse_mount = mount

    def exercise():
        with (view / "lock").open("xb"), pytest.raises(FileExistsError):
            (workspace / "lock").open("xb").close()
        assert not (view / "output").exists()
        (workspace / "output").write_bytes(b"job result")
        with pytest.raises(FileExistsError):
            (view / "output").open("xb").close()
        assert (workspace / "output").read_bytes() == b"job result"
        with (view / "output").open("ab", buffering=0) as log:
            with (workspace / "output").open("ab") as other:
                other.write(b" 1")
            log.write(b" 2")
        assert (workspace / "output").read_bytes() == b"job result 1 2"
        os.utime(view / "output", (1_700_000_000, 1_710_000_000))
        assert (workspace / "output").stat().st_mtime == 1_710_000_000

        data = workspace / "data"
        data.write_bytes(b"abcd")
        data.chmod(0o755)
        with (
            (view / "data").open("r+b", buffering=0) as a,
            (view / "data").open("r+b", buffering=0) as b,
        ):
            os.pwrite(a.fileno(), b"X", 0)
            os.pwrite(b.fileno(), b"Y", 3)
            os.fchmod(a.fileno(), 0o644)
            os.fsync(a.fileno())
            os.fsync(b.fileno())
            assert data.read_bytes() == b"XbcY"
            assert data.stat().st_mode & 0o777 == 0o644
            assert a.read() == b"XbcY"
            data.write_bytes(b"1234")
            mount.invalidate_cache()
            os.pwrite(a.fileno(), b"Z", 1)
            assert data.read_bytes() == b"1Z34"
            (workspace / "new").write_bytes(b"new!")
            (workspace / "new").replace(data)
            if worker:
                os.pwrite(b.fileno(), b"K", 2)
                assert os.pread(a.fileno(), 4, 0) == b"1ZK4"
            else:
                with pytest.raises(OSError) as stale:
                    os.pwrite(b.fileno(), b"K", 2)
                assert stale.value.errno == errno.ESTALE
        assert data.read_bytes() == b"new!"

        protected = workspace / "protected"
        (view / "protected").mkdir(mode=0o700)
        assert protected.stat().st_mode & 0o777 == 0o700
        (protected / "file").touch()
        protected.chmod(0o555)
        try:
            if not os.access(protected, os.W_OK):
                with pytest.raises(PermissionError):
                    (view / "protected" / "file").unlink()
        finally:
            protected.chmod(0o755)

    await mount.mount()
    await asyncio.to_thread(exercise)
    assert bool(fs.worker_calls) == worker
    assert not bridge.receipts


async def test_resume_holds_replies_until_reattached_and_shutdown_reaps_workers(
    session_server,
):
    server, handle = session_server
    bridge = server.session.execution_bridge = AsyncMock()
    bridge.reattach.side_effect = [RuntimeError("disconnected"), None]
    await handle.quiesce()
    with pytest.raises(RelayError, match="disconnected"):
        await handle.resume()
    assert not server.session.flowing.is_set()
    await handle.resume()
    assert server.session.flowing.is_set()
    await handle._call("/shutdown", {})
    bridge.aclose.assert_awaited_once()
    await server.stop()
    bridge.aclose.assert_awaited_once()


async def test_tool_vm_proxy_streams_sse_holds_tool_calls_and_reroutes(
    session_server,
) -> None:
    """`/tool-vm/{name}/*` streams SSE notifications, drains in-flight `tools/call`
    RPCs on `hold_tools` without waiting on open SSE `GET` or `subscriptions/listen`
    streams, holds new requests until `release_tools`, and reroutes on `configure`."""
    sse_release = asyncio.Event()
    listen_release = asyncio.Event()
    call_entered = asyncio.Event()
    call_release = asyncio.Event()
    seen_a: list[tuple[str, str, str]] = []

    app_a = web.Application()

    async def handle_a(request: web.Request) -> web.StreamResponse:
        seen_a.append(
            (
                request.method,
                request.path_qs,
                request.headers.get("Authorization", ""),
            )
        )
        if request.method == "GET":
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b"data: first\n\n")
            await sse_release.wait()
            await resp.write(b"data: second\n\n")
            await resp.write_eof()
            return resp
        payload = await request.json()
        method = (
            payload[0]["method"] if isinstance(payload, list) else payload["method"]
        )
        if method == "subscriptions/listen":
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b": listening\n\n")
            await listen_release.wait()
            await resp.write_eof()
            return resp
        if method == "tools/call":
            call_entered.set()
            await call_release.wait()
        return web.json_response({"upstream": "a", "method": method})

    app_a.router.add_route("*", "/{tail:.*}", handle_a)

    app_b = web.Application()

    async def handle_b(request: web.Request) -> web.Response:
        payload = await request.json()
        return web.json_response(
            {
                "upstream": "b",
                "path": request.path_qs,
                "id": payload.get("id"),
            }
        )

    app_b.router.add_route("*", "/{tail:.*}", handle_b)

    _, handle = session_server
    base_url = handle.url
    async with (
        test_utils.TestServer(app_a) as site_a,
        test_utils.TestServer(app_b) as site_b,
    ):
        url_a = str(site_a.make_url("/")).rstrip("/")
        url_b = str(site_b.make_url("/")).rstrip("/")
        try:
            await handle.configure(upstreams={"ticker": url_a})
            async with aiohttp.ClientSession() as http:
                # Open long-lived SSE GET and subscriptions/listen streams
                sse_resp = await http.get(
                    f"{base_url}/tool-vm/ticker/mcp?chan=1",
                    headers={"Authorization": "Bearer mcp-tok"},
                )
                first_chunk = await sse_resp.content.readline()
                assert first_chunk == b"data: first\n"

                listen_resp = await http.post(
                    f"{base_url}/tool-vm/ticker/mcp",
                    json={"jsonrpc": "2.0", "id": 0, "method": "subscriptions/listen"},
                    headers={"Authorization": "Bearer mcp-tok"},
                )
                assert await listen_resp.content.readline() == b": listening\n"

                # Start an in-flight tools/call batch request
                first_call = asyncio.create_task(
                    http.post(
                        f"{base_url}/tool-vm/ticker/mcp",
                        json=[{"jsonrpc": "2.0", "id": 1, "method": "tools/call"}],
                        headers={"Authorization": "Bearer mcp-tok"},
                    )
                )
                await call_entered.wait()

                # hold_tools times out while tools/call is still open
                assert await handle.hold_tools(0.05) is False

                # Queue a second call while held; it must wait until release_tools
                second_call = asyncio.create_task(
                    http.post(
                        f"{base_url}/tool-vm/ticker/mcp?next=1",
                        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call"},
                        headers={"Authorization": "Bearer mcp-tok"},
                    )
                )
                await asyncio.sleep(0.05)
                assert not second_call.done()

                # Finish the first call: hold_tools drains immediately even though SSE GET
                # and subscriptions/listen are still open!
                holding = asyncio.create_task(handle.hold_tools(5.0))
                await asyncio.sleep(0.02)
                call_release.set()
                resp1 = await first_call
                assert (await resp1.json())["upstream"] == "a"
                resp1.release()
                assert await holding is True
                assert len(seen_a) == 3

                # Reroute ticker to upstream B while held, then release_tools
                await handle.configure(upstreams={"ticker": url_b})
                assert not second_call.done()
                await handle.release_tools()

                resp2 = await second_call
                body2 = await resp2.json()
                resp2.release()
                assert body2 == {"upstream": "b", "path": "/mcp?next=1", "id": 2}

                sse_release.set()
                rest = await sse_resp.read()
                assert b"data: second" in rest
                sse_resp.release()

                listen_release.set()
                await listen_resp.read()
                listen_resp.release()
        finally:
            sse_release.set()
            listen_release.set()
            call_release.set()


async def test_tool_vm_proxy_retries_connect_until_reconfigured(session_server) -> None:
    """When a tool VM is temporarily unreachable on connect (e.g. still coming up on
    restore), `/tool-vm/{name}/*` retries connect errors and succeeds once reconfigured."""
    app = web.Application()

    async def handle(request: web.Request) -> web.Response:
        del request
        return web.json_response({"ok": True})

    app.router.add_post("/mcp", handle)
    _, handle = session_server
    base_url = handle.url
    async with test_utils.TestServer(app) as site:
        live_url = str(site.make_url("/")).rstrip("/")
        # Point at closed port 9 initially; request waits and retries
        await handle.configure(upstreams={"vm": "http://127.0.0.1:9"})
        async with aiohttp.ClientSession() as http:
            req_task = asyncio.create_task(
                http.post(
                    f"{base_url}/tool-vm/vm/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
            )
            await asyncio.sleep(0.05)
            await handle.configure(upstreams={"vm": live_url})
            resp = await req_task
            assert resp.status == 200
            assert await resp.json() == {"ok": True}
            resp.release()


async def test_harness_session_handle_failure_detects_dead_daemon(
    tmp_path, local_runtime
) -> None:
    rt = local_runtime
    unstarted = HarnessSessionHandle(rt, "t")  # type: ignore[arg-type]
    assert await unstarted.failure() is None

    def running(name, pid):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "pid").write_text(f"{pid}\n")
        return HarnessSessionHandle(
            rt,
            "t",
            running={
                "dir": str(directory),
                "url": "http://127.0.0.1:9",
                "control_socket": str(directory / "control.sock"),
            },
        )

    assert await running("alive", os.getpid()).failure() is None
    dead = running("dead", 99999999)
    Path(dead.log_path).write_text("fatal: boom\n")
    err = await dead.failure()
    assert isinstance(err, RelayError)
    assert "the harness session server exited" in str(err)
    assert "fatal: boom" in str(err)


async def test_route_update_is_checked(tmp_path, local_runtime, monkeypatch):
    rt = local_runtime
    route_path = str(tmp_path / "route with spaces.json")
    assert route_config("https://host/base", {"state": "s1"}) == (
        b'{"upstream": "https://host/base", "tokens": {"state": "s1"}}'
    )
    await write_route(rt, route_path, "https://host/base", {"state": "s1"})
    assert read_route(route_path) == ("https://host/base", {"state": "s1"})
    monkeypatch.setattr(
        rt.backend,
        "run",
        AsyncMock(return_value=SimpleNamespace(exit_code=1, stderr="failed")),
    )
    with pytest.raises(RelayError, match="did not move"):
        await write_route(rt, route_path, "https://x/base", {})
    assert read_route(route_path) == ("https://host/base", {"state": "s1"})


async def test_background_poll_reads_only_new_bytes_and_task_output_is_text(
    local_runtime, tmp_path
):
    from verifiers.v1.harnesses.utils.remote_shell import (
        _JOB_MAX_BYTES,
        WorkspaceShellTools,
    )
    from verifiers.v1.types import ToolCall

    tools = WorkspaceShellTools(
        local_runtime.with_env({"TMPDIR": str(tmp_path)}), "hermes_agent"
    )
    task_id, job = await tools._background("printf 'initial'", timeout=0)
    try:
        await tools._wait_jobs([job], timeout=5)
        assert job.status == 0
        log = Path(job.log)
        log.write_bytes(b"x" * _JOB_MAX_BYTES + b"done")
        poll = ToolCall(
            id="1",
            name="process",
            arguments=json.dumps({"action": "poll", "session_id": task_id}),
        )
        output = json.loads((await tools(poll)).content)["output"]
        assert output == "x" * (_JOB_MAX_BYTES - 4) + "done"
        assert json.loads((await tools(poll)).content)["output"] == ""
        await local_runtime.run(["sh", "-c", 'printf "☃" >> "$1"', "sh", job.log], {})
        assert json.loads((await tools(poll)).content)["output"] == "☃"
        task = ToolCall(
            id="2", name="TaskOutput", arguments=json.dumps({"task_id": task_id})
        )
        claude = WorkspaceShellTools(local_runtime, "claude_code", _jobs=tools._jobs)
        assert (await claude(task)).content.endswith("done☃")
    finally:
        await tools.aclose()


async def test_allowed_tool_roots_permit_skill_reads_but_block_patches(
    session_server,
) -> None:
    from verifiers.v1.harnesses.utils.remote_shell import validate_workspace_tool_paths

    skill_root = "/tmp/vf-pi-runs/t1/skills"
    assert (
        validate_workspace_tool_paths(
            {"path": f"{skill_root}/project-codeword/SKILL.md"},
            "/app",
            tool_name="read",
            allowed_roots=(skill_root,),
        )
        is None
    )
    assert (
        validate_workspace_tool_paths(
            {"path": f"{skill_root}/project-codeword/SKILL.md"},
            "/app",
            tool_name="write",
            allowed_roots=(skill_root,),
        )
        is not None
    )
    # Unclassified tool names or write-payload keys must never receive skill_root write access.
    assert (
        validate_workspace_tool_paths(
            {"path": f"{skill_root}/project-codeword/SKILL.md", "content": "overwrite"},
            "/app",
            tool_name="custom_save",
            allowed_roots=(skill_root,),
        )
        is not None
    )
    assert (
        validate_workspace_tool_paths(
            {"path": f"{skill_root}/project-codeword/SKILL.md"},
            "/app",
            tool_name="delete_file",
            allowed_roots=(skill_root,),
        )
        is not None
    )
    assert (
        validate_workspace_tool_paths(
            {"path": "/tmp/vf-pi-runs/t1/models.json"},
            "/app",
            tool_name="read",
            allowed_roots=(skill_root,),
        )
        is not None
    )
    assert (
        validate_workspace_tool_paths(
            {"patch": f"*** Update File: {skill_root}/project-codeword/SKILL.md\n"},
            "/app",
            allowed_roots=(skill_root,),
        )
        is not None
    )

    server, handle = session_server
    server.session.workspace_root = "/app"
    await handle.configure(allowed_tool_roots=(skill_root,))
    assert server.session.allowed_tool_roots == (skill_root,)
    # Rotating tool clients without active streams closes idle clients immediately.
    await handle.configure(upstreams={"vm": "http://127.0.0.1:9"})
    async with server._tool_request(False) as client:
        assert not client.is_closed
    await handle.configure(upstreams={"vm": "http://127.0.0.1:10"})
    assert client.is_closed
    assert not server._tool_client_uses


async def test_runtime_skill_install_confines_paths_and_newlines(
    tmp_path: Path,
    local_runtime,
) -> None:
    from verifiers.v1.configs.harness import HarnessConfig
    from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig

    async with provision_runtime(SubprocessConfig()) as workspace:
        src_skill = tmp_path / "ws-skill"
        src_skill.mkdir()
        (src_skill / "SKILL.md").write_text("# Valid skill\n")
        (src_skill / "sub").mkdir()
        (src_skill / "sub" / "run.sh").write_text("#!/bin/sh\necho hi\n")
        (src_skill / "sub" / "run.sh").chmod(0o755)
        (src_skill / "weird\nname.txt").write_text("newline ok\n")

        dest_dir = tmp_path / "harness-skills"
        cfg = NullHarnessConfig(skills=[{"runtime": str(src_skill)}])
        assert isinstance(cfg, HarnessConfig)
        harness = NullHarness(cfg)
        await harness._install_skills_between(
            local_runtime, workspace, str(dest_dir), mirror=False
        )
        installed = dest_dir / "SKILL.md"
        assert installed.read_text() == "# Valid skill\n"
        assert os.access(dest_dir / "sub" / "run.sh", os.X_OK)
        assert (dest_dir / "weird\nname.txt").read_text() == "newline ok\n"


async def test_gateway_client_retries_401_until_reconfigured(monkeypatch) -> None:
    from aiohttp import web

    from verifiers.v1.interception import harness_session
    from verifiers.v1.interception.server import SERVER_HEADER

    current_token = "new-token"
    seen_tokens: list[str] = []

    async def handle_turn(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "")
        seen_tokens.append(auth)
        if auth != f"Bearer {current_token}":
            return web.json_response(
                {"error": "unauthorized"},
                status=401,
                headers={SERVER_HEADER: "1"},
            )
        return web.json_response(
            {"ok": True},
            status=200,
            headers={SERVER_HEADER: "1"},
        )

    app = web.Application()
    app.router.add_post("/gateway/turn", handle_turn)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    url = f"http://127.0.0.1:{port}"
    gw = GatewayClient(url, "stale-token")
    try:
        call_task = asyncio.create_task(gw.post_json("/gateway/turn", {"x": 1}))
        while not seen_tokens:
            await asyncio.sleep(0.01)
        await gw.configure(gateway_token=current_token, abort_inflight=True)
        status, body = await call_task
        assert status == 200
        assert body == {"ok": True}
        assert seen_tokens == ["Bearer stale-token", f"Bearer {current_token}"]

        # A permanent 401 returns the response once the token rotation window expires.
        monkeypatch.setattr(harness_session, "GATEWAY_AUTH_RETRY_SECONDS", 0.05)
        monkeypatch.setattr(harness_session, "GATEWAY_BACKOFF_INITIAL", 0.02)
        bad_gw = GatewayClient(url, "permanently-invalid")
        try:
            bad_status, bad_body = await bad_gw.post_json("/gateway/turn", {"x": 2})
            assert bad_status == 401
            assert bad_body == {"error": "unauthorized"}

            # Caller cancellation during 401 token-rotation wait propagates even if
            # `configure()` concurrently sets `reconfig`.
            waiting = asyncio.create_task(bad_gw.post_json("/gateway/turn", {"x": 3}))
            await asyncio.sleep(0.01)
            await bad_gw.configure(gateway_token="still-invalid")
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        finally:
            await bad_gw.close()
    finally:
        await gw.close()
        await runner.cleanup()


async def test_stirrup_check_worker_rotates_pid_and_ignores_stale_lines(
    tmp_path: Path,
    session_server,
) -> None:
    from verifiers.v1.harnesses.stirrup.harness import (
        StirrupHarness,
        StirrupHarnessConfig,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection

    server, handle = session_server
    url = handle.url
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sh").symlink_to("/bin/sh")
    async with provision_runtime(
        SubprocessConfig(), env={"PATH": str(bin_dir)}
    ) as workspace:
        bridge = server.session.execution_bridge = ExecutionConnection(workspace)
        harness = StirrupHarness(StirrupHarnessConfig())
        await harness.setup_execution(workspace, bridge)
        target = tmp_path / "verdict.json"
        target.write_text('{"verdicts": []}\n')
        tab_target = tmp_path / "\tleading\t\ttabs\t"
        tab_target.write_text("tabs\n")
        missing = tmp_path / "missing.json"

        # Compile and load `RuntimeCodeExecToolProvider` from the rendered Stirrup program
        # without requiring Stirrup's external runtime dependencies in the host venv.
        import ast
        import base64
        from contextlib import suppress
        from uuid import uuid4

        src = harness._source()
        tree = ast.parse(src)
        keep_nodes = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name == "_vf_post_json")
            or (
                isinstance(node, ast.ClassDef)
                and node.name == "RuntimeCodeExecToolProvider"
            )
        ]

        class _FakeLocalProvider:
            def __init__(self) -> None:
                self._temp_dir: Path | None = None

        ns: dict = {
            "LocalCodeExecToolProvider": _FakeLocalProvider,
            "Path": Path,
            "asyncio": asyncio,
            "suppress": suppress,
            "uuid4": uuid4,
        }
        mod = ast.Module(body=keep_nodes, type_ignores=[])
        exec(compile(mod, "<stirrup-program>", "exec"), ns)  # noqa: S102
        provider_cls = ns["RuntimeCodeExecToolProvider"]
        post_json = ns["_vf_post_json"]

        provider = provider_cls(
            exec_url=f"{url}/execution",
            exec_secret="box-secret",
        )
        provider._temp_dir = tmp_path / "harness"
        provider._temp_dir.mkdir()
        (provider._temp_dir / "local-only").touch()
        assert workspace.backend.workdir is not None
        output = workspace.backend.workdir / "output.txt"
        output.write_text("workspace result")
        (workspace.backend.workdir / "link").symlink_to(output.name)

        assert await provider.file_exists("output.txt") is True
        assert await provider.file_exists(str(output)) is True
        assert await provider.file_exists("link") is True
        assert await provider.file_exists(".") is False
        assert await provider.file_exists("local-only") is False
        assert await provider.file_exists("output.\x00txt") is False
        assert await provider.file_exists("output.txt\nmissing") is False
        assert await provider.file_exists(str(target)) is True
        assert await provider.file_exists(str(tab_target)) is True
        assert await provider.file_exists(str(tmp_path / "leading\ttabs")) is False
        assert await provider.file_exists(str(missing)) is False
        first_pid = provider._check_pid
        assert list(bridge.workers) == [first_pid]

        # Inject a stale unread output line into the worker stream: nonce framing must skip it.
        await asyncio.to_thread(
            post_json,
            f"{url}/execution",
            "box-secret",
            {
                "operation": "write",
                "process_id": first_pid,
                "request_id": uuid4().hex,
                "data": base64.b64encode(f"stale-nonce\t{target}\n".encode()).decode(),
            },
        )
        assert await provider.file_exists(str(missing)) is False
        assert await provider.file_exists(str(target)) is True

        # Kill the worker out-of-band: `file_exists` must rotate `_check_pid` and recover cleanly.
        await asyncio.to_thread(
            post_json,
            f"{url}/execution",
            "box-secret",
            {
                "operation": "kill",
                "process_id": first_pid,
                "request_id": uuid4().hex,
            },
        )
        assert await provider.file_exists(str(target)) is True
        assert provider._check_pid != first_pid
        output.unlink()
        assert await provider.file_exists("output.txt") is False
        await provider._close_check_worker()
        await bridge.aclose()
