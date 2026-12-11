"""Unit tests for the slimmed split harness session, gateway, and host interception stack."""

from __future__ import annotations

import asyncio
import errno
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.errors import RelayError
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.harness_session import (
    GatewayClient,
    HarnessSessionServer,
)
from verifiers.v1.interception.launcher import (
    _DIRECT_LAN_CHECK,
    _SESSION_IMPORT_CHECK,
    HarnessSessionHandle,
)
from verifiers.v1.mcp.auth import read_route, route_config, write_route
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.state import State


class _CustomState(State):
    count: int = 0


def test_launcher_probe_uses_find_spec_without_importing_heavy_packages() -> None:
    """`_SESSION_IMPORT_CHECK` and `_DIRECT_LAN_CHECK` must verify availability via
    `importlib.util.find_spec` without importing heavy modules like `anthropic`,
    `openai`, `numpy`, or `renderers`."""
    check = (
        "import sys\nsys.modules['fuse'] = None\n"
        f"{_SESSION_IMPORT_CHECK}\n{_DIRECT_LAN_CHECK}\n"
        "for heavy in ('anthropic', 'numpy', 'openai', 'renderers'):\n"
        "    assert heavy not in sys.modules, f'{heavy} was imported'\n"
    )
    subprocess.run([sys.executable, "-c", check], check=True)


async def test_host_interception_rejects_removed_workspace_fs_route_and_header() -> (
    None
):
    """Host `InterceptionServer` no longer serves `/workspace-fs`, and `RolloutSession`
    holds no host-side `workspace_fs` attribute."""
    async with InterceptionServer() as server:
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(
                ModelContext(
                    model="scripted",
                    client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
                )
            ),
            trace,
        )
        assert not hasattr(session, "workspace_fs")
        model_secret, _ = server.register(session)
        try:
            async with (
                aiohttp.ClientSession() as http,
                http.post(
                    f"{server.base_url}/workspace-fs",
                    json={"op": "stat", "path": ""},
                    headers={"Authorization": f"Bearer {model_secret}"},
                ) as resp,
            ):
                assert resp.status == 404
        finally:
            server.unregister(model_secret, _)


async def test_harness_session_server_owns_workspace_fs_and_tracks_hook_state_dirty(
    tmp_path,
) -> None:
    """`HarnessSessionServer` serves `/workspace-fs` from `self.workspace_fs`, does not
    expose `/state`, and tracks hook mutations to `trace.state` across quiesce/finalize."""

    class FakeFS:
        def __init__(self) -> None:
            self.closed = 0

        async def call(self, op: str, path: str = "", **kwargs):
            return {"op": op, "path": path, "extra": kwargs}

        async def close_reader(self) -> None:
            self.closed += 1

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        state=_CustomState(count=1),
    )
    session = RolloutSession(
        ModelRoute(
            ModelContext(
                model="scripted",
                client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
            )
        ),
        trace,
        workspace_root="/workspace",
    )
    gw = GatewayClient("http://127.0.0.1:9", "gw-token")
    fs = FakeFS()
    sock_path = str(tmp_path / "control.sock")
    server = HarnessSessionServer(
        session,
        box_secret="box-secret",
        gateway=gw,
        control_socket_path=sock_path,
        workspace_fs=fs,
    )
    base_url = await server.start()
    try:
        headers = {"Authorization": "Bearer box-secret"}
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{base_url}/workspace-fs",
                json={"op": "stat", "path": "foo.txt"},
                headers=headers,
            ) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["ok"] is True and data["path"] == "foo.txt"

            async with http.get(f"{base_url}/state", headers=headers) as resp:
                assert resp.status == 404

        connector = aiohttp.UnixConnector(path=sock_path)
        async with aiohttp.ClientSession(connector=connector) as ctrl:
            # Unmodified state -> state_dirty is False
            async with ctrl.post("http://localhost/quiesce", json={}) as resp:
                q1 = await resp.json()
                assert q1["state_dirty"] is False
                assert q1["state"]["count"] == 1
            assert fs.closed == 1
            await ctrl.post("http://localhost/resume", json={})

            # Hook mutates session.trace.state -> state_dirty becomes True once, then resets
            assert isinstance(session.trace.state, _CustomState)
            session.trace.state.count = 42
            async with ctrl.post("http://localhost/quiesce", json={}) as resp:
                q2 = await resp.json()
                assert q2["state_dirty"] is True
                assert q2["state"]["count"] == 42
            await ctrl.post("http://localhost/resume", json={})

            # Finalize with no further mutation -> state_dirty is False
            async with ctrl.post("http://localhost/finalize", json={}) as resp:
                fin = await resp.json()
                assert fin["state_dirty"] is False
                assert fin["state"]["count"] == 42
    finally:
        await server.stop()


def _make_session_server(
    tmp_path,
) -> tuple[HarnessSessionServer, str, HarnessSessionHandle]:
    class LocalRuntime:
        type = "subprocess"

        async def run(self, argv, env):
            proc = await asyncio.create_subprocess_exec(
                *argv,
                env={**os.environ, **env},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            return SimpleNamespace(
                exit_code=proc.returncode or 0,
                stdout=stdout.decode(),
                stderr=stderr.decode(),
            )

        async def write(self, path: str, data: bytes) -> None:
            await asyncio.to_thread(Path(path).write_bytes, data)

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    session = RolloutSession(
        ModelRoute(
            ModelContext(
                model="scripted",
                client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
            )
        ),
        trace,
    )
    sock_path = str(tmp_path / "control.sock")
    server = HarnessSessionServer(
        session,
        box_secret="box-secret",
        gateway=GatewayClient("http://127.0.0.1:9", "gw-token"),
        control_socket_path=sock_path,
    )
    handle = HarnessSessionHandle(
        LocalRuntime(),  # type: ignore[arg-type]
        "t",
        running={"dir": str(tmp_path), "url": "", "control_socket": sock_path},
    )
    handle._python = sys.executable
    return server, sock_path, handle


async def test_workspace_fs_drains_before_detach_and_holds_until_resume(tmp_path):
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

    server, _, handle = _make_session_server(tmp_path)
    server.workspace_fs = BlockingFS()
    url = await server.start()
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
        await server.stop()


async def test_failed_reattach_leaves_session_held(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    server, _, handle = _make_session_server(tmp_path)
    await server.start()
    try:
        await handle.quiesce()
        reattach = AsyncMock(side_effect=OSError("worker unavailable"))
        server.session.execution_bridge = SimpleNamespace(reattach=reattach)
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "sleep", AsyncMock())
            with pytest.raises(RelayError, match="worker unavailable"):
                await handle.resume()
        assert not server.session.flowing.is_set()
        reattach.side_effect = None
        await handle.resume()
        assert server.session.flowing.is_set()
    finally:
        await server.stop()


@pytest.mark.skipif(
    not os.environ.get("VF_TEST_FUSE"), reason="requires a Linux FUSE mount"
)
@pytest.mark.parametrize("worker", [True, False], ids=["worker", "sh"])
async def test_kernel_workspace_mount(tmp_path, worker):
    """Exercise fusepy's real create/open callbacks and their file flags."""
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseMount

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    workspace = backend.workdir
    assert workspace is not None
    runtime = backend.bind()
    bridge = ExecutionConnection(runtime)
    server, _, _ = _make_session_server(tmp_path)
    fs = WorkspaceFSClient(runtime, str(workspace), bridge=bridge if worker else None)
    server.session.execution_bridge = bridge
    server.workspace_fs = fs
    base = await server.start()
    view = tmp_path / "mnt"
    mount = WorkspaceFuseMount(
        remote_root=str(workspace),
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

    try:
        await mount.mount()
        await asyncio.to_thread(exercise)
        assert bool(fs.worker_calls) == worker
        assert not bridge.receipts
    finally:
        await mount.unmount()
        await server.stop()
        await fs.close_reader()
        await bridge.aclose()
        await backend.stop()


async def test_tool_vm_proxy_streams_sse_holds_tool_calls_and_reroutes(
    tmp_path,
) -> None:
    """`/tool-vm/{name}/*` streams SSE notifications, drains in-flight `tools/call`
    RPCs on `hold_tools` without waiting on open SSE `GET` or `subscriptions/listen`
    streams, holds new requests until `release_tools`, and reroutes on `configure_tools`."""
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

    runner_a = web.AppRunner(app_a)
    runner_b = web.AppRunner(app_b)
    await runner_a.setup()
    await runner_b.setup()
    site_a = web.TCPSite(runner_a, "127.0.0.1", 0)
    site_b = web.TCPSite(runner_b, "127.0.0.1", 0)
    await site_a.start()
    await site_b.start()
    url_a = f"http://127.0.0.1:{site_a._server.sockets[0].getsockname()[1]}"
    url_b = f"http://127.0.0.1:{site_b._server.sockets[0].getsockname()[1]}"

    server, _sock_path, handle = _make_session_server(tmp_path)
    base_url = await server.start()
    handle.url = base_url

    try:
        await handle.configure_tools({"ticker": url_a})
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
            await handle.configure_tools({"ticker": url_b})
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
        await server.stop()
        await runner_a.cleanup()
        await runner_b.cleanup()


async def test_tool_vm_proxy_retries_connect_until_reconfigured(tmp_path) -> None:
    """When a tool VM is temporarily unreachable on connect (e.g. still coming up on
    restore), `/tool-vm/{name}/*` retries connect errors and succeeds once reconfigured."""
    app = web.Application()

    async def handle(request: web.Request) -> web.Response:
        del request
        return web.json_response({"ok": True})

    app.router.add_post("/mcp", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    live_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    server, _sock_path, handle = _make_session_server(tmp_path)
    base_url = await server.start()
    handle.url = base_url

    try:
        # Point at closed port 9 initially; request waits and retries
        await handle.configure_tools({"vm": "http://127.0.0.1:9"})
        async with aiohttp.ClientSession() as http:
            req_task = asyncio.create_task(
                http.post(
                    f"{base_url}/tool-vm/vm/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
            )
            await asyncio.sleep(0.05)
            await handle.configure_tools({"vm": live_url})
            resp = await req_task
            assert resp.status == 200
            assert await resp.json() == {"ok": True}
            resp.release()
    finally:
        await server.stop()
        await runner.cleanup()


async def test_harness_session_handle_failure_detects_dead_daemon(tmp_path) -> None:
    """`HarnessSessionHandle.failure()` returns `None` while the daemon PID is alive or
    before start, and `RelayError` with the log tail when the daemon exited."""

    class LocalRuntime:
        type = "subprocess"

        async def run(self, argv, env):
            proc = await asyncio.create_subprocess_exec(
                *argv,
                env={**os.environ, **env},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            return SimpleNamespace(
                exit_code=proc.returncode or 0,
                stdout=stdout.decode(),
                stderr=stderr.decode(),
            )

        async def write(self, path: str, data: bytes) -> None:
            await asyncio.to_thread(Path(path).write_bytes, data)

    rt = LocalRuntime()
    unstarted = HarnessSessionHandle(rt, "t")  # type: ignore[arg-type]
    assert await unstarted.failure() is None

    alive_dir = tmp_path / "alive"
    alive_dir.mkdir()
    (alive_dir / "pid").write_text(f"{os.getpid()}\n")
    alive = HarnessSessionHandle(
        rt,  # type: ignore[arg-type]
        "t",
        running={
            "dir": str(alive_dir),
            "url": "http://127.0.0.1:9",
            "control_socket": str(alive_dir / "control.sock"),
        },
    )
    assert await alive.failure() is None

    dead_dir = tmp_path / "dead"
    dead_dir.mkdir()
    (dead_dir / "pid").write_text("99999999\n")
    (dead_dir / "session.log").write_text("fatal: boom\n")
    dead = HarnessSessionHandle(
        rt,  # type: ignore[arg-type]
        "t",
        running={
            "dir": str(dead_dir),
            "url": "http://127.0.0.1:9",
            "control_socket": str(dead_dir / "control.sock"),
        },
    )
    err = await dead.failure()
    assert isinstance(err, RelayError)
    assert "the harness session server exited" in str(err)
    assert "fatal: boom" in str(err)

    route_path = str(tmp_path / "route.json")
    assert route_config("https://host/base", {"state": "s1"}) == (
        b'{"upstream": "https://host/base", "tokens": {"state": "s1"}}'
    )
    await write_route(rt, route_path, "https://host/base", {"state": "s1"})  # type: ignore[arg-type]
    assert read_route(route_path) == ("https://host/base", {"state": "s1"})
    with pytest.raises(RelayError, match="did not move"):
        await write_route(rt, route_path, "https://x/base", {}, then="false")  # type: ignore[arg-type]


async def test_allowed_tool_roots_permit_skill_reads_but_block_patches(
    tmp_path: Path,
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

    server, _sock_path, handle = _make_session_server(tmp_path)
    server.session.workspace_root = "/app"
    await server.start()
    try:
        await handle.configure(allowed_tool_roots=(skill_root,))
        assert server.session.allowed_tool_roots == (skill_root,)
        # Rotating tool clients without active streams closes idle clients immediately.
        await handle.configure_tools({"vm": "http://127.0.0.1:9"})
        await handle.configure_tools({"vm": "http://127.0.0.1:10"})
        assert len(server._tool_clients) == 1
    finally:
        await server.stop()


async def test_runtime_skill_install_confines_paths_and_newlines(
    tmp_path: Path,
) -> None:
    from verifiers.v1.configs.harness import HarnessConfig
    from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )

    ws_backend = SubprocessBackend(SubprocessConfig())
    h_backend = SubprocessBackend(SubprocessConfig())
    await ws_backend.start()
    await h_backend.start()
    try:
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
            h_backend.bind(), ws_backend.bind(), str(dest_dir), mirror=False
        )
        installed = dest_dir / "SKILL.md"
        assert installed.read_text() == "# Valid skill\n"
        assert os.access(dest_dir / "sub" / "run.sh", os.X_OK)
        assert (dest_dir / "weird\nname.txt").read_text() == "newline ok\n"
    finally:
        await ws_backend.stop()
        await h_backend.stop()


async def test_gateway_client_retries_401_until_reconfigured() -> None:
    from aiohttp import web

    from verifiers.v1.interception.harness_session import GatewayClient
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
    gw = GatewayClient(
        f"http://127.0.0.1:{port}",
        "stale-token",
        retry_seconds=5.0,
        backoff_initial=2.0,
    )
    try:
        call_task = asyncio.create_task(gw.post_json("/gateway/turn", {"x": 1}))
        while not seen_tokens:
            await asyncio.sleep(0.01)
        await gw.configure(gateway_token=current_token, abort_inflight=True)
        status, body = await call_task
        assert status == 200
        assert body == {"ok": True}
        assert seen_tokens == ["Bearer stale-token", f"Bearer {current_token}"]

        # A permanent 401 surfaces `(401, data)` once `auth_retry_seconds` expires
        # instead of retrying for `retry_seconds` and raising `ConnectionError`.
        bad_gw = GatewayClient(
            f"http://127.0.0.1:{port}",
            "permanently-invalid",
            retry_seconds=60.0,
            auth_retry_seconds=0.05,
            backoff_initial=0.02,
        )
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
) -> None:
    from verifiers.v1.harnesses.stirrup.harness import (
        StirrupHarness,
        StirrupHarnessConfig,
    )
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection

    # The check worker needs only sh, not Python or an installed Stirrup runtime.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sh").symlink_to("/bin/sh")
    ws_backend = SubprocessBackend(SubprocessConfig())
    await ws_backend.start()
    server, _sock, _handle = _make_session_server(tmp_path)
    bridge = ExecutionConnection(ws_backend.bind(env={"PATH": str(bin_dir)}))
    harness = StirrupHarness(StirrupHarnessConfig())
    await harness.setup_execution(ws_backend.bind(), bridge)
    server.session.execution_bridge = bridge
    url = await server.start()
    try:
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
        assert ws_backend.workdir is not None
        output = ws_backend.workdir / "output.txt"
        output.write_text("workspace result")
        (ws_backend.workdir / "link").symlink_to(output.name)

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
    finally:
        await bridge.aclose()
        await server.stop()
        await ws_backend.stop()
