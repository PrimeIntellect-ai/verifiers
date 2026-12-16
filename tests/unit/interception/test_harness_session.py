"""Unit tests for the slimmed split harness session, gateway, and host interception stack."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sys
from contextlib import asynccontextmanager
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
    HarnessSessionHandle,
    SessionRoutes,
)
from verifiers.v1.mcp.auth import read_route, route_config, write_route
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.runtimes.fuse_mount import (
    WorkspaceFSClient,
    WorkspaceFuseMount,
    _FuseClient,
)
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.state import State
from verifiers.v1.types import Request


def routes(**upstreams) -> SessionRoutes:
    return SessionRoutes(
        gateway_url="http://127.0.0.1:9",
        gateway_token="gw-token",
        workspace_auth={},
        upstreams=upstreams,
    )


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
async def session_server(tmp_path, local_runtime, session, unused_tcp_port):
    # The absolute workspace cache path can exceed the Unix socket length limit.
    handle = HarnessSessionHandle(local_runtime.with_env({"TMPDIR": str(tmp_path)}))
    server = HarnessSessionServer(
        session,
        box_secret="box-secret",
        gateway=GatewayClient("http://127.0.0.1:9", "gw-token"),
        control_socket_path=handle.control_socket,
        upstreams={},
    )
    try:
        await server.start(unused_tcp_port)
        handle.url = f"http://127.0.0.1:{unused_tcp_port}"
        yield server, handle
    finally:
        await server.stop()


async def test_launcher_stages_sources_but_no_task_state_without_hooks(
    local_runtime, tmp_path, session, monkeypatch
):
    from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
    from verifiers.v1.interception import launcher

    start = AsyncMock()
    monkeypatch.setattr(launcher, "start_control", start)
    handle = HarnessSessionHandle(local_runtime.with_env({"TMPDIR": str(tmp_path)}))
    session.trace.state.artifacts["binary"] = b"\xff"
    await handle.start(
        routes=routes(),
        bridge=vf.ExecutionConnection(local_runtime),
        harness=NullHarness(NullHarnessConfig(id="null")),
        task=vf.Task(session.trace.task.data),
        session=session,
    )
    assert start.call_args.kwargs["ready"] == handle.control_socket
    root = Path(handle.dir)
    boot = json.loads((root / "boot.json").read_bytes())
    assert boot["box_secret"] == handle.secret
    assert not {"state", "task_cls", "task_data", "task_config"} & boot.keys()
    assert root.stat().st_mode & 0o777 == 0o700
    _, command, env = start.call_args.args
    assert command[0] == "python3"
    source = Path(env["PYTHONPATH"]) / "verifiers/v1"
    assert (source / "interception/launcher.py").read_bytes() == Path(
        launcher.__file__
    ).read_bytes()
    assert (source / "harnesses/utils/gate_client.mjs").is_file()
    assert not list(root.glob("*.tgz"))


async def test_launcher_ships_loose_hook_beside_packaged_tasks(
    monkeypatch, local_runtime, tmp_path
):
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
    python, env = await launcher._ensure_session_runtime(
        local_runtime, str(tmp_path), task_cls=hook
    )
    assert python == "/venv/bin/python"
    source = Path(env["PYTHONPATH"])
    assert (source / "loose_task.py").read_bytes() == Path(__file__).read_bytes()
    assert not (source / "verifiers").exists()

    # Even a full wheel that needs no overlay must get a private session directory.
    hook.__module__ = "packaged.task"
    with pytest.raises(RelayError, match="private harness session directory"):
        await launcher._ensure_session_runtime(
            local_runtime, str(source / "loose_task.py"), task_cls=hook
        )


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
        server.acquire(session) as slot,
        aiohttp.ClientSession() as http,
        http.post(
            f"{server.base_url}/workspace-fs",
            json={"op": "stat", "path": ""},
            headers={"Authorization": f"Bearer {slot.model_secret}"},
        ) as resp,
    ):
        assert resp.status == 404


async def test_daemon_relays_token_counts_with_the_resolved_model(
    session_server, monkeypatch
):
    server, handle = session_server
    ctx = ModelContext(model="", client=server.session.ctx.client)
    host = RolloutSession(
        ModelRoute(ctx), server.session.trace, workspace_auth_provider=AsyncMock()
    )
    path = "/v1beta/models/scripted:countTokens"
    async with (
        InterceptionServer() as gateway,
        gateway.acquire(host) as slot,
        aiohttp.ClientSession(headers={"x-goog-api-key": "box-secret"}) as http,
    ):
        server.gateway.reconnect(
            gateway_url=gateway.base_url, gateway_token=slot.model_secret
        )
        relay = AsyncMock(return_value={"totalTokens": 12})
        monkeypatch.setattr(gateway._client(ctx.client), "relay_aux", relay)
        async with http.post(handle.url + path, json={"contents": []}) as reply:
            assert await reply.json() == {"totalTokens": 12}
        assert relay.await_args.args[1] == path
        assert "x-goog-api-key" not in relay.await_args.kwargs["headers"]
        assert not host.trace.calls


async def test_judge_replay_keeps_evidence_out_of_the_trace(
    session_server, monkeypatch
):
    server, _ = session_server
    vm = server.session
    trace = vf.Trace(agent=vm.trace.agent, task=vm.trace.task)
    host = RolloutSession(vm.route, trace, workspace_auth_provider=AsyncMock())
    client = AsyncMock()
    monkeypatch.setattr(
        "verifiers.v1.judges.decision.build_async_openai", lambda _: client
    )
    post = client.__aenter__.return_value.post
    post.return_value = {
        "answers": {"grade": {"score": 1}},
        "usage": {"inputTokens": 7},
        "state": {"artifact": "private"},
    }

    send = server.gateway._post

    async def replay(*args):
        first, retry = await asyncio.gather(send(*args), send(*args))
        assert first == retry and "private" not in str(first)
        return retry

    monkeypatch.setattr(server.gateway, "_post", replay)
    async with (
        InterceptionServer() as gateway,
        gateway.acquire(host) as slot,
    ):
        server.gateway.reconnect(
            gateway_url=gateway.base_url, gateway_token=slot.model_secret
        )
        result = await vf.DecisionJudge().evaluate(
            trace=vm.trace, images=["private"], trace_state={}, artifact="private"
        )
    assert result.parsed == 1
    post.assert_awaited_once()
    for t in (trace, vm.trace):
        (record,) = t.info["judge_calls"]
        assert "private" not in str(record)
        assert record["request"]["image_count"] == 1
        assert [u.prompt_tokens for u in t.extra_usage] == [7]


@pytest.mark.parametrize("configured", [False, True])
async def test_gateway_judge_only_reaches_task_endpoints(
    session_server, monkeypatch, configured
):
    from openai.types.chat import ChatCompletion

    from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig

    server, _ = session_server
    vm = server.session
    trace = vf.Trace(agent=vm.trace.agent, task=vm.trace.task)
    host = RolloutSession(vm.route, trace, workspace_auth_provider=AsyncMock())
    config = vf.ReferenceJudgeConfig(
        base_url="http://judge.invalid/v1",
        api_key_var="OPENAI_API_KEY",
        headers_from_env={"X-Secret": "HOME"},
    )
    if configured:
        task = vf.Task(vm.trace.task.data, vf.TaskConfig(judges=[config]))
        host.bind_hooks(task, NullHarness(NullHarnessConfig(id="null")))
    client = AsyncMock()
    monkeypatch.setattr("verifiers.v1.judge.build_async_openai", lambda _: client)
    create = client.__aenter__.return_value.chat.completions.create
    create.return_value = ChatCompletion.model_validate(
        {
            "id": "c",
            "created": 0,
            "model": config.model,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "yes"},
                }
            ],
        }
    )
    async with (
        InterceptionServer() as gateway,
        gateway.acquire(host) as slot,
    ):
        server.gateway.reconnect(
            gateway_url=gateway.base_url, gateway_token=slot.model_secret
        )
        if configured:
            assert (await vf.Judge(config).complete("q")).text == "yes"
        else:
            with pytest.raises(RuntimeError, match="not in the task config"):
                await vf.Judge(config).complete("q")
    assert create.await_count == int(configured)


async def test_only_the_daemon_can_call_the_host_gateway(session):
    async with (
        InterceptionServer() as server,
        server.acquire(session) as slot,
        aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {slot.model_secret}"}
        ) as http,
    ):
        async with http.post(
            f"{server.base_url}/gateway/stop", json={"condition": "unexpected"}
        ) as response:
            assert response.status == 401
            assert not session.trace.stop_condition
        session.workspace_auth_provider = AsyncMock(return_value={"id": "workspace"})
        async with http.post(
            f"{server.base_url}/gateway/workspace-auth", json={}
        ) as response:
            assert await response.json() == {"id": "workspace"}
        async with http.get(f"{server.base_url}/execution/stream") as response:
            assert response.status == 401


@pytest.mark.parametrize("fail", [False, True])
async def test_remote_request_hook_reaches_host_before_sampling(session_server, fail):
    from verifiers.v1.errors import TaskError

    server, handle = session_server
    vm = server.session
    trace = vf.Trace(agent=vm.trace.agent, task=vm.trace.task)
    host = RolloutSession(vm.route, trace, workspace_auth_provider=AsyncMock())

    def stop(request: Request):
        if fail:
            raise ValueError("bad task hook")
        return True, {"reason": "done"}

    vm.request_stops.append(stop)
    async with (
        InterceptionServer() as gateway,
        gateway.acquire(host) as slot,
        aiohttp.ClientSession() as http,
    ):
        server.gateway.reconnect(
            gateway_url=gateway.base_url, gateway_token=slot.model_secret
        )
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


@pytest.fixture
def attach_fs(session_server, request):
    server, _ = session_server

    async def connect(fs):
        mount = server.fuse_mount = WorkspaceFuseMount(
            server.session, fs, mountpoint="/workspace"
        )
        path = await mount.listen()
        assert not path.parent.stat().st_mode & 0o077
        client = _FuseClient(path)
        request.addfinalizer(client.close)
        return client

    return connect


async def test_harness_session_owns_workspace_fs_and_tracks_hook_state(
    session_server,
    attach_fs,
) -> None:
    class FakeFS:
        def __init__(self) -> None:
            self.closed = 0

        async def request(self, op: str, path: str = "", **kwargs):
            return json.dumps(
                {"ok": True, "op": op, "path": path, "extra": kwargs}
            ).encode()

        async def close_reader(self) -> None:
            self.closed += 1

    server, handle = session_server
    fs = FakeFS()
    client = await attach_fs(fs)
    headers = {"Authorization": "Bearer box-secret"}
    name = os.fsdecode(b"raw-\xff.txt")
    data = await asyncio.to_thread(client.call, "stat", name)
    assert data["path"] == name
    async with aiohttp.ClientSession(headers=headers) as http:
        async with http.post(f"{handle.url}/workspace-fs") as resp:
            assert resp.status == 404
        async with http.get(f"{handle.url}/state") as resp:
            assert resp.status == 404

    original = await handle.quiesce()
    assert "state" not in original
    assert fs.closed == 1
    await handle.resume()
    state = server.session.trace.state
    assert isinstance(state, _CustomState)
    state.count = 42
    changed = await handle.quiesce()
    assert changed["state"]["count"] == 42
    await handle.resume()
    final = await handle.finalize()
    assert "state" not in final


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker process groups")
@pytest.mark.parametrize("keep_detached", [True, False])
async def test_worker_cleanup_respects_detached_grading_jobs(
    local_runtime, keep_detached
):
    bridge = vf.ExecutionConnection(local_runtime)
    bridge.register(
        "tool", ["sh", "-c", 'printf %s "$VF_EXEC_ID"'], {}, keep_detached=keep_detached
    )
    await bridge.open_worker("1", "tool")
    marker = b"".join([data async for _, data in bridge.iter_stream("1", "stdout")])
    # Start the detached job here so the test can reap it even on failure.
    job = await asyncio.create_subprocess_exec(
        "sleep", "30", env={"VF_EXEC_ID": marker.decode()}, start_new_session=True
    )
    try:
        await bridge.aclose()
        if keep_detached:
            assert job.returncode is None
        else:
            assert await asyncio.wait_for(job.wait(), 2) < 0
    finally:
        if job.returncode is None:
            job.kill()
        await job.wait()


async def test_worker_command_relays_output_and_exit(session_server, local_runtime):
    from verifiers.v1.harnesses.utils.launch import worker_command

    server, handle = session_server
    env = SimpleNamespace(
        harness=local_runtime, base_url=handle.url, secret="box-secret"
    )
    async with provision_runtime(SubprocessConfig()) as workspace:
        bridge = server.session.execution_bridge = vf.ExecutionConnection(workspace)
        bridge.register("example", ["sh", "-c", "printf hello; exit 7"], {})
        command = await worker_command(env, "example", protocol="raw")
        assert "box-secret" not in " ".join(command)
        pipe = asyncio.subprocess.PIPE
        process = await asyncio.create_subprocess_exec(
            *command, stdin=pipe, stdout=pipe, stderr=pipe
        )
        try:
            async with asyncio.timeout(15):
                assert await process.wait() == 7
                assert await process.stdout.read() == b"hello"
                assert not await process.stderr.read()
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
            await bridge.aclose()


@pytest.mark.skipif(
    sys.platform != "linux" or os.uname().machine != "x86_64",
    reason="Linux x86-64 exec supervisor",
)
async def test_supervised_exec_uses_workspace_once(
    session_server, local_runtime, tmp_path
):
    from verifiers.v1.harnesses.utils.launch import stage_supervisor

    server, handle = session_server
    bridge = server.session.execution_bridge = vf.ExecutionConnection(local_runtime)
    await bridge.register_process_worker()
    env = SimpleNamespace(
        harness=local_runtime,
        workspace=SimpleNamespace(info=SimpleNamespace(workdir=str(tmp_path))),
        agent_dir=str(tmp_path / "private"),
        base_url=handle.url,
        secret="box-secret",
    )
    # The gate and ordinary command use the same interpreter. Only the exact
    # hook invocation stays local.
    gate = ["/bin/sh", "-c", 'test "$HARNESS_ONLY" = yes && test -z "$VF_EXEC_ID"']
    script = r"""
import os, subprocess, sys
subprocess.run(sys.argv[1:], check=True)
with open('file', 'rb') as source:
    fd = source.fileno()
    source.seek(2)
    program = '''
        test -n "$VF_EXEC_ID" && test -z "$HARNESS_ONLY" || exit 9
        echo "$1" >> count
        cat
        cat "$0" >&2
        exit 23
    '''
    result = subprocess.run(['custom-name', '-c', program, f'/proc/self/fd/{fd}', 'once'],
        executable='/bin/sh', input=b'hello\x00\xff', pass_fds=(fd,))
    assert result.returncode == 23, result
subprocess.run(['/bin/sh', '-c', 'test -n "$VF_EXEC_ID" && ! read line'], check=True)
assert sys.stdin.readline() == 'control\n'
# Keep stdin open while waiting for output, as interactive tools do.
with subprocess.Popen(['cat'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
    for line in (b'first\n', b'second\n'):
        child.stdin.write(line)
        child.stdin.flush()
        assert child.stdout.readline() == line

# An interactive harness submits a single long command to its terminal. Only
# the workspace terminal may process input, echo bytes or translate newlines.
import termios
master, slave = os.openpty()
original = termios.tcgetattr(slave)
shell = '''
    stty raw -echo
    printf 'ready\\n'
    test "$(head -c 8192 | wc -c)" = 8192 || exit 1
    printf '%s:%s:%s:%s:%s\\n' "$TERM" "$PAGER" "$GIT_PAGER" "$PROMPT_COMMAND" "${HARNESS_ONLY-unset}"
'''
settings = dict(os.environ, TERM='dumb', PAGER='cat', GIT_PAGER='cat', PROMPT_COMMAND='echo ready')
with subprocess.Popen(['/bin/sh', '-c', shell], stdin=slave, stdout=slave, stderr=slave,
                      env=settings) as child, os.fdopen(master, 'rb', buffering=0) as tty:
    assert tty.readline() == b'ready\n'
    assert os.write(master, b'x' * 8192) == 8192
    assert tty.readline() == b'dumb:cat:cat:echo ready:unset\n'
    assert child.wait(timeout=5) == 0
    assert termios.tcgetattr(slave) == original
os.close(slave)
"""
    (tmp_path / "file").write_bytes(b"workspace-content")
    command = await stage_supervisor(
        env,
        [sys.executable, "-I", "-c", script, *gate],
        [("root", gate[0], gate, "gate")],
    )
    pipe = asyncio.subprocess.PIPE
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=tmp_path,
        env={"HARNESS_ONLY": "yes"},
        stdin=pipe,
        stdout=pipe,
        stderr=pipe,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(b"control\n"), 15)
        assert process.returncode == 0, err
        assert out == b"hello\x00\xff" and err == b"workspace-content"
        assert (tmp_path / "count").read_bytes() == b"once\n"
        assert not bridge.workers
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await bridge.aclose()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux descriptor transport")
async def test_process_replays_open_file_not_replaced_path(
    session_server, local_runtime, tmp_path
):
    from verifiers.v1.harnesses.utils.process_proxy import run_process, workspace_file
    from verifiers.v1.runtimes.session_client import SessionClient

    server, handle = session_server
    bridge = server.session.execution_bridge = vf.ExecutionConnection(local_runtime)
    await bridge.register_process_worker()
    path = tmp_path / "input"
    output = tmp_path / "output"
    data = bytes(range(256)) * 1500
    path.write_bytes(data)
    async with SessionClient(handle.url, "box-secret") as client:
        with path.open("r+b") as writable, pytest.raises(ValueError, match="read-only"):
            workspace_file(writable.fileno(), tmp_path)
        with path.open("rb") as source:
            source.seek(7)
            with pytest.raises(ValueError, match="workspace file"):
                workspace_file(source.fileno(), tmp_path / "elsewhere")
            path.unlink()
            path.write_bytes(b"replacement")
            status, files = await run_process(
                client,
                {
                    "argv": [
                        sys.executable,
                        "-I",
                        "-c",
                        f"import os; open('output/copy','wb').write(os.read({source.fileno()}, 400000))",
                        f"/proc/self/fd/{source.fileno()}",
                    ],
                    "cwd": str(tmp_path),
                    "output_dir": str(output),
                },
                root=tmp_path,
            )
            assert source.tell() == 7
    assert status == 0 and files == {"copy": data[7:]}
    assert not output.exists()
    assert not bridge.workers


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process worker")
@pytest.mark.parametrize("status", [0, 7])
async def test_shared_output_prefix(session_server, local_runtime, tmp_path, status):
    from verifiers.v1.harnesses.utils.process_proxy import run_with_output_prefix
    from verifiers.v1.runtimes.session_client import SessionClient

    server, handle = session_server
    bridge = server.session.execution_bridge = vf.ExecutionConnection(local_runtime)
    await bridge.register_process_worker()
    async with SessionClient(handle.url, "box-secret") as client:
        result = await run_with_output_prefix(
            client,
            tmp_path,
            [
                sys.executable,
                "-I",
                "-c",
                """
import os, sys
prefix = sys.argv[-1]
open(prefix + '.bin', 'wb').write(b'abc')
os.symlink('/etc/hosts', prefix + '.link')
sys.exit(int(sys.argv[1]))
""",
                str(status),
            ],
            "result",
        )
    assert result == (status, {} if status else {"result.bin": b"abc"})
    assert not list(tmp_path.glob(".vf-output-*"))
    assert not bridge.workers


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process worker")
async def test_process_exit_wins_over_late_stdin(session_server, local_runtime):
    from verifiers.v1.harnesses.utils.execution_bridge import Bridge
    from verifiers.v1.harnesses.utils.process_proxy import _events
    from verifiers.v1.runtimes.session_client import SessionClient

    server, handle = session_server
    connection = server.session.execution_bridge = vf.ExecutionConnection(local_runtime)
    await connection.register_process_worker()
    async with SessionClient(handle.url, "box-secret") as client:
        bridge = Bridge(client, "raw", {})
        await bridge.rpc("open", worker="process")
        try:
            await bridge.write(b'{"argv":["sh","-c","exit 17"],"cwd":"/"}\n')
            assert await bridge.rpc("wait") == {"exit_code": 0}
            # The parent can close its pipe after the worker has exited but
            # before the relay has received the command's final frame.
            await bridge.write(b'{"eof":true}\n')
            assert [event async for event in _events(bridge)] == [{"exit": 17}]
            assert server.session.error is None
        finally:
            await bridge.rpc("release")


async def test_execution_retries_replay_only_the_latest_acknowledgement(monkeypatch):
    from verifiers.v1.runtimes import execution

    process = AsyncMock()
    bridge = execution.ExecutionConnection(SimpleNamespace())
    bridge.register("worker", ["worker"], {})
    monkeypatch.setattr(bridge, "exec_worker", AsyncMock(return_value=process))
    try:
        start = {"operation": "open", "worker": "worker", "process_id": "w"}
        await asyncio.gather(bridge.handle(start), bridge.handle(start))
        bridge.exec_worker.assert_awaited_once()
        write = {"operation": "write", "seq": 1, "process_id": "w", "data": "eA=="}
        await asyncio.gather(bridge.handle(write), bridge.handle(write))
        process.write.assert_awaited_once()
        for update in ({"data": "eQ=="}, {"seq": 3}, {"seq": None}):
            with pytest.raises(HarnessError, match="sequence"):
                await bridge.handle({**write, **update})
        await bridge.handle({**write, "seq": 2})
        with pytest.raises(HarnessError, match="sequence"):
            await bridge.handle(write)
        assert [call.args for call in process.write.await_args_list] == [
            (b"x",),
            (b"x",),
        ]
        # A transport failure can leave delivery uncertain. Replay its error too.
        process.write.side_effect = BrokenPipeError()
        for _ in range(2):
            with pytest.raises(BrokenPipeError):
                await bridge.handle({**write, "seq": 3})
        assert process.write.await_count == 3
        release = {"operation": "release", "process_id": "w"}
        await asyncio.gather(bridge.handle(release), bridge.handle(release))
        assert not bridge.workers
        with pytest.raises(HarnessError, match="already released"):
            await bridge.handle(start)
        bridge.exec_worker.assert_awaited_once()
    finally:
        await bridge.aclose()


async def test_stream_reconnect_after_backpressure(monkeypatch):
    from verifiers.v1.runtimes import execution

    pulled = []

    async def output():
        for chunk in (b"abc", b"def", b"x"):
            pulled.append(chunk)
            yield chunk

    monkeypatch.setattr(execution, "_MAX_STREAM_BUF_BYTES", 6)
    bridge = execution.ExecutionConnection(SimpleNamespace())
    bridge.register("worker", ["worker"], {})
    process = AsyncMock(stdout=output())
    monkeypatch.setattr(bridge, "exec_worker", AsyncMock(return_value=process))
    try:
        await bridge.open_worker("w", "worker")
        first = bridge.iter_stream("w", "stdout")
        assert await anext(first) == (1, b"abc")
        await first.aclose()
        assert pulled == [b"abc"]
        async with asyncio.timeout(2):
            resumed = bridge.iter_stream("w", "stdout", after_seq=1)
            assert [part async for part in resumed] == [(2, b"def"), (3, b"x")]
        with pytest.raises(HarnessError, match="overflowed"):
            await anext(bridge.iter_stream("w", "stdout"))
        with pytest.raises(HarnessError, match="exceeds"):
            await anext(bridge.iter_stream("w", "stdout", after_seq=4))
    finally:
        await bridge.aclose()


async def test_stream_waits_for_reattach_during_pending_read(monkeypatch):
    waiting = asyncio.Event()

    async def original():
        yield b"one"
        waiting.set()
        await asyncio.Future()

    async def restored():
        yield b"two"

    bridge = vf.ExecutionConnection(SimpleNamespace())
    process = AsyncMock(stdout=original())
    monkeypatch.setattr(bridge, "exec_worker", AsyncMock(return_value=process))
    try:
        async with asyncio.timeout(3):
            await bridge.open_worker("w", "worker")
            stream = bridge.iter_stream("w", "stdout")
            assert await anext(stream) == (1, b"one")
            pending = asyncio.create_task(anext(stream))
            await waiting.wait()
            await bridge.detach_streams()
            assert not pending.done()
            process.stdout = restored()
            await bridge.reattach()
            assert await pending == (2, b"two")
            assert await anext(stream, None) is None
    finally:
        await bridge.aclose()


async def test_workspace_fs_drains_before_detach_and_holds_until_resume(
    session_server, attach_fs
):
    entered = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    class BlockingFS:
        async def request(self, op, path, **kwargs):
            calls.append(path)
            entered.set()
            await finish.wait()
            return b'{"ok":true}'

        async def close_reader(self):
            calls.append("detach")

    server, handle = session_server
    client = await attach_fs(BlockingFS())

    async def write(path):
        assert await asyncio.to_thread(client.call, "write", path) == {}

    try:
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


async def test_another_hold_before_dispatch_keeps_the_request_waiting(session):
    session.hold()
    pending = asyncio.create_task(session.flowing.wait())
    await asyncio.sleep(0)
    session.resume()
    session.hold()
    await asyncio.sleep(0)
    assert not pending.done()
    session.resume()
    await pending


async def test_resume_cannot_overtake_a_delayed_detach(session_server):
    server, _ = session_server
    bridge = server.session.execution_bridge = AsyncMock()
    started = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    async def detach():
        started.set()
        await finish.wait()
        calls.append("detach")

    bridge.detach_streams.side_effect = detach
    bridge.reattach.side_effect = lambda: calls.append("reattach")
    async with asyncio.timeout(2):
        pause = asyncio.create_task(server.control_quiesce(None))
        await started.wait()
        # The host always resumes after a lost quiesce reply.
        request = SimpleNamespace(json=AsyncMock(return_value={}))
        resume = asyncio.create_task(server.control_resume(request))
        await asyncio.sleep(0)
        finish.set()
        await asyncio.gather(pause, resume)
    assert calls == ["detach", "reattach"]
    assert server.session.flowing.is_set()


async def test_disconnected_tool_cannot_be_snapshotted_mid_command(session):
    call = vf.ToolCall(id="detached", name="bash", arguments="{}")
    running, finish = asyncio.Event(), asyncio.Event()

    async def execute(*args):
        assert not running.is_set()
        running.set()
        await finish.wait()
        return {"action": "result"}

    async def request():
        with session.committing():
            return await session._tool_once(0, call, execute)

    first = asyncio.create_task(request())
    async with asyncio.timeout(2):
        await running.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        session.hold()
        try:
            assert not await session.wait_settled()
        finally:
            session.resume()
            finish.set()
        assert await request() == {"action": "result"}
        assert await session.wait_settled()


async def test_stalled_worker_skips_checkpoint_without_cancelling_command(
    session_server, monkeypatch, attach_fs
):
    from verifiers.v1.runtimes.execution import ExecutionConnection

    server, handle = session_server
    bridge = server.session.execution_bridge = ExecutionConnection(SimpleNamespace())
    fs = AsyncMock()
    await attach_fs(fs)
    resume = asyncio.Event()

    async def write():
        await resume.wait()
        return {}

    pending = bridge._mutate(write())
    monkeypatch.setattr("verifiers.v1.session._SETTLE_SECONDS", 0.05)
    async with asyncio.timeout(3):
        assert await handle.quiesce() == {"settled": False}
        assert server.session.flowing.is_set()
        assert not pending.done()
        fs.close_reader.assert_not_awaited()
        resume.set()
        await pending
        assert (await handle.quiesce())["settled"]
        fs.close_reader.assert_awaited_once()
        await handle.resume()


async def test_close_during_snapshot_reclaims_descriptor(
    local_runtime, session_server, monkeypatch, attach_fs
):
    from verifiers.v1.runtimes.execution import ExecutionConnection

    server, _ = session_server
    root = local_runtime.backend.workdir
    (root / "open").touch()
    bridge = ExecutionConnection(local_runtime)
    server.session.execution_bridge = bridge
    fs = WorkspaceFSClient(bridge, str(root))
    client = await attach_fs(fs)
    opened = await asyncio.to_thread(
        client.call, "open", "open", flags=os.O_RDONLY, mode=0
    )
    with monkeypatch.context() as patch:
        patch.setattr("verifiers.v1.runtimes.fuse_mount.FUSE_OP_TIMEOUT", 0.05)
        server.session.hold()
        result = await asyncio.to_thread(client.call, "release", **opened)
        server.session.resume()
    # Linux sends release once. Losing it leaks a descriptor on every checkpoint.
    with pytest.raises(OSError) as closed:
        await asyncio.to_thread(client.call, "fstat", **opened)
    assert closed.value.errno == errno.EBADF
    assert result == {}


async def test_checkpoint_delays_reads_without_extending_write_deadlines(
    session_server, monkeypatch, attach_fs
):
    _, handle = session_server
    fs = AsyncMock()
    fs.request.return_value = b'{"ok":true,"size":42}'
    client = await attach_fs(fs)
    monkeypatch.setattr("verifiers.v1.runtimes.fuse_mount.FUSE_OP_TIMEOUT", 0.05)
    await handle.quiesce()
    read = asyncio.create_task(asyncio.to_thread(client.call, "stat", "file"))
    try:
        with pytest.raises(OSError) as exc:
            await asyncio.to_thread(client.call, "unlink", "file")
        assert exc.value.errno == errno.ETIMEDOUT
        await asyncio.sleep(0.1)
        fs.request.assert_not_awaited()
    finally:
        await handle.resume()
    assert await read == {"size": 42}
    fs.request.assert_awaited_once_with("stat", path="file")


@pytest.mark.skipif(
    not os.environ.get("VF_TEST_FUSE"), reason="requires a Linux FUSE mount"
)
async def test_kernel_workspace_mount(tmp_path, local_runtime, session_server):
    """Exercise fusepy's real create/open callbacks and their file flags."""
    from verifiers.v1.runtimes.execution import ExecutionConnection

    runtime = local_runtime
    workspace = runtime.backend.workdir
    bridge = ExecutionConnection(runtime)
    server, _ = session_server
    fs = WorkspaceFSClient(bridge, str(workspace))
    server.session.execution_bridge = bridge
    view = tmp_path / "mnt"
    mount = WorkspaceFuseMount(server.session, fs, mountpoint=str(view))
    server.fuse_mount = mount

    def exercise():
        assert view.stat().st_mode == workspace.stat().st_mode
        assert os.statvfs(view).f_blocks == os.statvfs(workspace).f_blocks
        # A job can change a directory between shell calls. A confirmed
        # lookup or a failed open must correct an older listing.
        assert "job" not in os.listdir(view)
        (workspace / "job").touch()
        assert (view / "job").exists()
        assert "job" in os.listdir(view)
        (workspace / "job").unlink()
        with pytest.raises(FileNotFoundError):
            (view / "job").read_bytes()
        assert not (view / "job").exists()
        assert "job" not in os.listdir(view)
        # One non-UTF-8 name must not make the whole directory unreadable.
        name = os.fsdecode(b"raw-\xff.txt")
        (workspace / name).write_bytes(b"raw")
        assert (view / name).exists()
        assert name in os.listdir(view)
        assert (view / name).read_bytes() == b"raw"
        os.mkfifo(workspace / "pipe")
        # O_NONBLOCK makes a regression fail rather than hang the test.
        with pytest.raises(OSError) as pipe:
            os.open(view / "pipe", os.O_RDONLY | os.O_NONBLOCK)
        assert pipe.value.errno == errno.EINVAL
        with (view / "lock").open("xb"), pytest.raises(FileExistsError):
            (workspace / "lock").open("xb").close()
        (workspace / "dangling").symlink_to("missing")
        with pytest.raises(FileExistsError):
            (view / "dangling").open("xb").close()
        assert not (workspace / "missing").exists()
        (workspace / "alias").symlink_to(".")
        (workspace / "indirect").symlink_to("alias/../other")
        with pytest.raises(PermissionError):
            os.readlink(view / "indirect")
        (view / "sub").mkdir()
        (view / "sub" / "relative").symlink_to("../lock")
        assert (view / "sub" / "relative").samefile(view / "lock")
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
            os.pwrite(b.fileno(), b"K", 2)
            assert os.pread(a.fileno(), 4, 0) == b"1ZK4"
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
    assert not bridge.workers[fs._worker_id].streams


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


async def test_shutdown_reaps_workers_even_when_workspace_tool_cleanup_hangs(
    session_server, monkeypatch
):
    server, handle = session_server
    bridge = server.session.execution_bridge = AsyncMock()
    tools = server.session.remote_tool_handler = AsyncMock()
    stalled = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang():
        try:
            await stalled.wait()
        finally:
            cancelled.set()

    tools.aclose.side_effect = hang
    monkeypatch.setattr("verifiers.v1.interception.harness_session._REAP_SECONDS", 0.1)
    try:
        async with asyncio.timeout(2):
            await handle._call("/shutdown", {})
            await cancelled.wait()
            bridge.aclose.assert_awaited_once()
    finally:
        stalled.set()


@asynccontextmanager
async def upstream(handler):
    async with test_utils.RawTestServer(handler) as site:
        yield str(site.make_url("/")).rstrip("/")


async def test_shared_host_tool_uses_its_rollouts_fixed_state_route(
    session, local_runtime
):
    from verifiers.v1.mcp import SharedToolServer

    async def tool(request):
        assert request.headers["Authorization"] == "Bearer tool-secret"
        return web.json_response(dict(request.query))

    async with (
        upstream(tool) as url,
        InterceptionServer() as server,
        server.acquire(session) as slot,
        aiohttp.ClientSession() as http,
    ):
        shared = SharedToolServer(
            vf.MCPEndpoint(f"{url}/mcp", "tool-secret"), local_runtime, "state-secret"
        )
        harness = SimpleNamespace(is_local=False)
        auth = {"Authorization": "Bearer tool-secret"}
        async with shared.connect(harness, slot, session.trace.id) as endpoint:
            assert "?" not in endpoint.url
            async with http.get(endpoint.url) as response:
                assert response.status == 401
            async with http.get(
                endpoint.url, headers=auth, params={"vf_state_route": "other"}
            ) as response:
                query = await response.json()
            assert query["vf_state_url"] == f"http://127.0.0.1:{server.port}/state"
            assert query["vf_state_route"] == session.trace.id
            assert query["vf_state_signature"]
        async with http.get(endpoint.url, headers=auth) as response:
            assert response.status == 401


async def test_resume_replays_interrupted_turn_once(session_server):
    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def turn(request):
        seen.append(
            (request.headers["Authorization"], request.headers["Idempotency-Key"])
        )
        if len(seen) == 1:
            started.set()
            await release.wait()
        return web.json_response({"ok": True})

    server, handle = session_server
    async with upstream(turn) as url, asyncio.timeout(5):
        server.gateway.reconnect(gateway_url=url)
        try:
            pending = asyncio.create_task(
                server.gateway.post_json("/gateway/turn", {}, idempotency_key="turn-7")
            )
            await started.wait()
            updated = routes()
            updated.update(gateway_url=url, gateway_token="fresh")
            await handle.resume(updated)
            assert await pending == (200, {"ok": True})
            assert seen == [("Bearer gw-token", "turn-7"), ("Bearer fresh", "turn-7")]
        finally:
            release.set()


async def test_tool_vm_proxy_streams_sse_holds_tool_calls_and_reroutes(
    session_server, monkeypatch
):
    """A checkpoint waits for tools/call, never the GET or subscriptions/listen streams."""
    release_streams, entered, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    seen = []

    async def first(request):
        seen.append((request.raw_path, request.headers.get("Authorization")))
        method = request.method
        if method == "POST":
            payload = await request.json()
            method = (payload[0] if isinstance(payload, list) else payload)["method"]
        if method == "tools/call":
            entered.set()
            await finish.wait()
            return web.json_response({"upstream": "a"})
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        await stream.write(f"data: {method}\n\n".encode())
        await release_streams.wait()
        await stream.write(b"data: second\n\n")
        return stream

    async def second(request):
        body = await request.json()
        return web.json_response({"path": request.raw_path, "id": body["id"]})

    server, handle = session_server
    url = f"{handle.url}/tool-vm/ticker/mcp"
    auth = "Bearer mcp-tok"
    async with (
        upstream(first) as url_a,
        upstream(second) as url_b,
        aiohttp.ClientSession(headers={"Authorization": auth}) as http,
        asyncio.timeout(10),
    ):
        await handle.resume(routes(ticker=url_a))
        try:
            events = await http.get(f"{url}?chan=1")
            listen = await http.post(
                url, json={"jsonrpc": "2.0", "id": 0, "method": "subscriptions/listen"}
            )
            assert await events.content.readline() == b"data: GET\n"
            assert await listen.content.readline() == b"data: subscriptions/listen\n"

            rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
            active = asyncio.create_task(http.post(url, json=[rpc]))
            await entered.wait()
            with monkeypatch.context() as busy:
                busy.setattr("verifiers.v1.session._SETTLE_SECONDS", 0.05)
                assert not (await handle.quiesce())["settled"]
            assert server.session.flowing.is_set()
            holding = asyncio.create_task(handle.quiesce())
            while server.session.flowing.is_set():
                await asyncio.sleep(0.001)
            queued = asyncio.create_task(
                http.post(f"{url}/a%2Fb?next=1", json={**rpc, "id": 2})
            )
            assert not (await asyncio.wait({queued, holding}, timeout=0.05))[0]
            finish.set()
            assert await (await active).json() == {"upstream": "a"}
            assert (await holding)["settled"]
            assert seen == [("/mcp?chan=1", auth), ("/mcp", auth), ("/mcp", auth)]

            assert not queued.done()
            await handle.resume(routes(ticker=url_b))
            assert await (await queued).json() == {"path": "/mcp/a%2Fb?next=1", "id": 2}
            release_streams.set()
            for stream in (events, listen):
                assert b"data: second" in await stream.read()
        finally:
            release_streams.set()
            finish.set()


async def test_caller_disconnect_does_not_hide_an_active_mcp_call(
    session_server, monkeypatch
):
    server, handle = session_server
    monkeypatch.setattr("verifiers.v1.session._SETTLE_SECONDS", 0.5)
    finish = asyncio.Event()

    async def tool(request):
        reply = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await reply.prepare(request)
        await reply.write(b": working\n\n")
        await asyncio.sleep(0.05)
        await reply.write(b": still working\n\n")
        await finish.wait()
        return reply

    async with (
        upstream(tool) as live,
        aiohttp.ClientSession() as http,
        asyncio.timeout(5),
    ):
        await handle.resume(routes(vm=live))
        try:
            async with http.post(
                f"{handle.url}/tool-vm/vm/mcp", json={"method": "tools/call"}
            ) as reply:
                assert await reply.content.readline() == b": working\n"
            assert not (await handle.quiesce())["settled"]
        finally:
            finish.set()
        await server.session.settled.wait()
        assert (await handle.quiesce())["settled"]
        await handle.resume()


async def test_tool_vm_proxy_retries_only_before_sending_and_drops_idle_sockets(
    session_server,
):
    peers = []

    async def tool(request):
        peers.append(request.transport)
        if len(peers) == 3:
            request.transport.close()
        return web.json_response({"ok": True})

    _, handle = session_server
    url = f"{handle.url}/tool-vm/vm/mcp"
    rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
    async with (
        upstream(tool) as live,
        aiohttp.ClientSession() as http,
        asyncio.timeout(5),
    ):
        assert (await http.get(url)).status == 404
        await handle.resume(routes(vm="http://127.0.0.1:9"))
        pending = asyncio.create_task(http.post(url, json=rpc))
        await asyncio.wait({pending}, timeout=0.05)
        assert not pending.done()
        await handle.resume(routes(vm=live))
        assert await (await pending).json() == {"ok": True}
        assert (await http.post(url, json=rpc)).status == 200
        assert peers[0] is not peers[1]
        assert (await http.post(url, json=rpc)).status == 502
        assert len(peers) == 3  # Dropping an accepted call must not run it again.


async def test_harness_session_handle_failure_detects_dead_daemon(
    local_runtime,
) -> None:
    dead = HarnessSessionHandle(local_runtime)
    assert await dead.finalize() == {}
    assert await dead.failure() is None
    dead._connected.set()
    Path(dead.dir).mkdir()
    Path(dead.pid_path).write_text(str(os.getpid()))
    assert await dead.failure() is None
    Path(dead.pid_path).write_text("99999999")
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


async def test_background_status_batches_and_ignores_blocking_pipes(
    local_runtime, tmp_path, monkeypatch
):
    from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools, _Job

    tools = WorkspaceShellTools(local_runtime, "hermes_agent")
    jobs = [_Job(str(tmp_path / "log"), "", str(tmp_path / str(i))) for i in range(3)]
    Path(jobs[0].exit_file).write_text("0\n")
    Path(jobs[2].exit_file).write_text("7\n")
    run = AsyncMock(wraps=local_runtime.backend.run)
    monkeypatch.setattr(local_runtime.backend, "run", run)
    await tools._wait_jobs(jobs)
    run.assert_awaited_once()
    assert [job.status for job in jobs] == [0, None, 7]

    job = jobs[1]
    Path(job.log).write_bytes(b"before\0after")
    run.reset_mock()
    assert await tools._poll_jobs([job], read="poll") == "before\0after"
    run.assert_awaited_once()
    Path(job.log).unlink()
    os.mkfifo(job.log)
    async with asyncio.timeout(2):
        assert await tools._poll_jobs([job], read="tail") == ""
        os.mkfifo(job.exit_file)
        with pytest.raises(ValueError, match="job status"):
            await tools._wait_jobs([job], timeout=None)


async def test_early_stop_survives_disconnect(local_runtime, tmp_path, monkeypatch):
    from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools, _Shell

    start = local_runtime.backend.run_background
    delayed = AsyncMock()
    monkeypatch.setattr(local_runtime.backend, "run_background", delayed)
    tools = WorkspaceShellTools(
        local_runtime.with_env({"TMPDIR": str(tmp_path)}), "openclaw"
    )
    hook = tmp_path / "env"
    hook.write_text("echo startup hook ran; exit 21")
    _, job = await tools._background(
        _Shell(command="exit 42", env={"BASH_ENV": str(hook)}), timeout=0
    )
    # The provider accepted the job but hasn't started its runner. Disconnect
    # after sending the stop and before receiving the runner's exit status.
    with monkeypatch.context() as patch:
        patch.setattr(
            tools, "_wait_jobs", AsyncMock(side_effect=asyncio.CancelledError)
        )
        with pytest.raises(asyncio.CancelledError):
            await tools._kill_job(job)
    assert job.status is None
    await start(*delayed.await_args.args)
    await tools._wait_jobs([job], timeout=3)
    assert job.status == 143
    with pytest.raises(ProcessLookupError):
        os.kill(int(Path(job.pid_file).read_text()), 0)


async def test_background_poll_reads_only_new_bytes_and_task_output_is_text(
    local_runtime, tmp_path
):
    from verifiers.v1.harnesses.utils.compaction import (
        TOOL_OUTPUT_MAX_BYTES,
        bound_tool_message,
    )
    from verifiers.v1.harnesses.utils.remote_shell import (
        _JOB_MAX_BYTES,
        WorkspaceShellTools,
        _Shell,
    )
    from verifiers.v1.types import ToolCall

    tools = WorkspaceShellTools(
        local_runtime.with_env({"TMPDIR": str(tmp_path)}), "hermes_agent"
    )
    task_id, job = await tools._background(
        _Shell(command='printf %s "$MODE"', env={"MODE": "initial"}), timeout=30
    )
    try:
        await tools._wait_jobs([job], timeout=5)
        assert job.status == 0
        log = Path(job.log)
        assert log.read_text() == "initial"
        log.write_bytes(b"x" * _JOB_MAX_BYTES + b"done")
        poll = ToolCall(
            id="1",
            name="process",
            arguments=json.dumps({"action": "poll", "session_id": task_id}),
        )
        result = bound_tool_message((await tools(poll)).model_dump())["content"]
        assert len(result.encode()) <= TOOL_OUTPUT_MAX_BYTES
        assert json.loads(result)["output"] == "x" * (_JOB_MAX_BYTES - 4) + "done"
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
    tmp_path,
) -> None:
    from verifiers.v1.harnesses.utils.remote_shell import validate_workspace_tool_paths

    check_volume = AsyncMock(return_value=False)
    reason = await validate_workspace_tool_paths(
        {"path": "pipe", "patch": "*** Update File: second"},
        "/app",
        check_volume=check_volume,
    )
    assert reason and "named pipes" in reason
    check_volume.assert_awaited_once_with({"/app/pipe": "/app", "/app/second": "/app"})

    # Check a parent traversal against the resolved location, even if
    # normalizing the submitted path looks like a workspace file.
    (tmp_path / "here").symlink_to(".")
    assert await validate_workspace_tool_paths(
        {"filePath": "here/../private"}, str(tmp_path)
    )
    assert not await validate_workspace_tool_paths(
        {"filePath": "here/task"}, str(tmp_path)
    )

    skill_root = "/tmp/vf-pi-runs/t1/skills"
    skill = f"{skill_root}/project-codeword/SKILL.md"

    async def validate(tool, **arguments):
        return await validate_workspace_tool_paths(
            arguments, "/app", tool_name=tool, allowed_roots=(skill_root,)
        )

    assert await validate("read", path=skill) is None
    assert await validate("read_file", Path=skill) is None
    for name in ("write", "delete_file"):
        assert await validate(name, path=skill)
    for name in ("read", "custom_save"):
        assert await validate(name, path=skill, content="overwrite")
    assert await validate("read_file", Path=skill, Content="overwrite")
    assert await validate("write_file", Path=skill)
    assert await validate("read", path="/tmp/vf-pi-runs/t1/models.json")
    assert await validate("read_file", Path="/tmp/outside.txt")
    assert await validate("read", path="~/private")
    assert await validate("read", path="work", FilePath="/tmp/outside.txt")
    assert await validate("apply_patch", patch=f"*** Update File: {skill}\n")
    for patch in (
        f"***Add File: {skill}",
        f"*** Move File: work -> {skill}",
        f"***Move File: {skill} -> work",
        f"*** Move to: {skill}",
        f"*** Update File: work\n *** Move to: {skill}",
        f"*** Add File: work\n+text\n *** Delete File: {skill}",
        f"*** Update File: work\n@@\n ***\n*** Delete File: {skill}",
        "*** Move File: work",
        "*** Update File: work\n*** Unknown: other",
        "no path",
    ):
        assert await validate("apply_patch", patch=patch)
    assert not await validate(
        "apply_patch",
        patch="*** Begin Patch\n***Move File: first -> second\n*** End Patch",
    )
    # An update hunk can contain a Markdown divider or literal patch examples.
    patch = (
        "*** Begin Patch\n*** Update File: guide.md\n@@\n ***\n"
        f" *** Delete File: {skill}\n *** Move to: {skill}\n"
        "-before\n+after\n*** End Patch"
    )
    assert not await validate("apply_patch", input=patch)
    assert not await validate("patch", patchText=patch.replace("\n@@", ""))

    server, handle = session_server
    server.session.workspace_root = "/app"
    await handle.configure(allowed_tool_roots=(skill_root,))
    assert server.session.allowed_tool_roots == (skill_root,)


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

        (src_skill / "sub" / "SKILL.md").symlink_to("../SKILL.md")
        (src_skill / "loop").symlink_to(".")
        (src_skill / "cycle").symlink_to("cycle")
        (src_skill / "broken").symlink_to("missing/../SKILL.md")
        (tmp_path / "private").write_text("out of scope")
        (src_skill / "outside").symlink_to("../private")
        dest_dir = src_skill / "harness-skills"
        cfg = NullHarnessConfig(skills=[{"runtime": str(src_skill)}])
        assert isinstance(cfg, HarnessConfig)
        harness = NullHarness(cfg)
        env = SimpleNamespace(harness=local_runtime, workspace=workspace)
        for _ in range(2):
            await harness.install_skills(env, str(dest_dir))
        assert {p.name for p in dest_dir.iterdir()} == {
            "SKILL.md",
            "sub",
            "weird\nname.txt",
        }
        assert (dest_dir / "sub" / "SKILL.md").read_text() == "# Valid skill\n"
        installed = dest_dir / "SKILL.md"
        assert installed.read_text() == "# Valid skill\n"
        assert os.access(dest_dir / "sub" / "run.sh", os.X_OK)
        assert (dest_dir / "weird\nname.txt").read_text() == "newline ok\n"


async def test_gateway_client_retries_401_until_reconfigured(
    session_server, monkeypatch
):
    from verifiers.v1.interception import harness_session
    from verifiers.v1.interception.server import SERVER_HEADER

    seen, arrived = [], asyncio.Event()

    async def turn(request):
        seen.append(request.headers["Authorization"])
        arrived.set()
        ok = seen[-1] == "Bearer new"
        return web.json_response(
            {"ok": ok}, status=200 if ok else 401, headers={SERVER_HEADER: "1"}
        )

    server, _ = session_server
    gateway = server.gateway
    async with upstream(turn) as url, asyncio.timeout(5):
        gateway.reconnect(gateway_url=url, gateway_token="stale")
        call = asyncio.create_task(gateway.post_json("/gateway/turn", {}))
        await arrived.wait()
        gateway.reconnect(gateway_token="new")
        assert await call == (200, {"ok": True})
        assert seen == ["Bearer stale", "Bearer new"]

        # Expire permanent failures and propagate caller cancellation during rotation.
        monkeypatch.setattr(harness_session, "GATEWAY_AUTH_RETRY_SECONDS", 0.05)
        monkeypatch.setattr(harness_session, "GATEWAY_BACKOFF_INITIAL", 0.02)
        gateway.reconnect(gateway_token="invalid")
        assert await gateway.post_json("/gateway/turn", {}) == (401, {"ok": False})
        arrived.clear()
        waiting = asyncio.create_task(gateway.post_json("/gateway/turn", {}))
        await arrived.wait()
        gateway.reconnect(gateway_token="still-invalid")
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
