"""Bash's edit is a gated workspace operation, never a harness filesystem edit."""

import asyncio
import json
import shutil
from types import SimpleNamespace

import httpx
import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.harnesses.bash import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.utils.compaction import (
    TOOL_OUTPUT_MAX_BYTES,
    bound_tool_message,
)
from verifiers.v1.harnesses.utils.core import gate_tool_call
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools, run_shell
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.session import RolloutSession


@pytest.fixture
async def workspace(tmp_path):
    # No Python (or even Bash) in the workspace PATH.
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("sh", "readlink", "base64"):
        (tools / name).symlink_to(shutil.which(name))
    async with provision_runtime(SubprocessConfig(), env={"PATH": str(tools)}) as rt:
        # Docker and Prime publish their working directory on the runtime info.
        rt.backend.info = rt.info.model_copy(update={"workdir": rt.info.id})
        yield rt


async def test_failed_cwd_stops_the_whole_script(workspace):
    result = await run_shell(
        workspace, "true; printf misplaced > output", {}, shell="sh", cwd="missing"
    )
    assert result.exit_code != 0
    assert not (workspace.backend.workdir / "output").exists()


async def test_working_directory_recovers_after_a_job_moves_it():
    async with provision_runtime(SubprocessConfig()) as rt:
        tools = WorkspaceShellTools(rt, "deepseek")
        root = rt.backend.workdir
        (root / "job").mkdir()

        async def cd(path):
            call = vf.ToolCall(
                id="cd", name="working_directory", arguments=json.dumps({"cd": path})
            )
            return (await tools(call)).content

        assert await cd("job") == str(root / "job")
        (root / "job").rename(root / "renamed")
        assert await cd(str(root)) == str(root)


async def test_large_shell_script_gets_eof_and_keeps_both_ends_of_output(workspace):
    command = "#" + "x" * 70000 + "\nread line && exit 91\n"
    async with asyncio.timeout(5):
        result = await run_shell(
            workspace,
            command
            + "printf 'out%080000dend' 1; printf 'err%080000dend' 2 >&2; exit 7",
            {},
            shell="sh",
        )
    assert result.exit_code == 7
    for stream, prefix in ((result.stdout, "out"), (result.stderr, "err")):
        assert stream.startswith(prefix) and stream.endswith("end")
        assert "truncated" in stream
        assert len(stream) <= TOOL_OUTPUT_MAX_BYTES


@pytest.mark.parametrize(
    ("harness", "name", "status", "output"),
    [
        ("mini_swe_agent", "bash", "returncode", "stdout"),
        ("openclaw", "exec", "exitCode", "output"),
    ],
)
async def test_noisy_shell_preserves_structured_exit_code(
    harness, name, status, output
):
    async with provision_runtime(SubprocessConfig()) as rt:
        handler = WorkspaceShellTools(rt, harness)
        script = "printf 'head%080000dtail' 1; exit 7"
        call = vf.ToolCall(
            id="test", name=name, arguments=json.dumps({"command": script})
        )
        message = bound_tool_message((await handler(call)).model_dump())
    result = json.loads(message["content"])
    assert result[status] == 7
    assert result[output].startswith("head") and result[output].endswith("tail")


def edit(path="note", old="before", new="after", call_id="edit-1"):
    return vf.ToolCall(
        id=call_id,
        name="edit",
        arguments=json.dumps({"path": path, "old_str": old, "new_str": new}),
    )


async def test_edit_uses_workspace_and_respects_gate(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "note"
    local.write_text("before")
    await workspace.write("note", b"before\n")
    harness = BashHarness(BashHarnessConfig())
    data = vf.TaskData(prompt="go")
    handler = await harness.remote_tools(workspace, data)
    assert handler.native_tools == {"bash", "edit"}

    def policy(request: vf.Request):
        probe = request.messages[-1]
        if isinstance(probe, vf.ToolMessage) and probe.tool_call_id == "blocked":
            probe.content = "Blocked by policy"
            return request

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        gates_tools=True,
        request_interceptors=[policy],
        remote_tool_handler=handler,
    )
    blocked, allowed = edit(call_id="blocked"), edit()
    turn = graph.prepare_turn(
        trace, [vf.UserMessage(content="go")], dialect="chat_completions"
    )
    node = turn.commit(
        vf.Response(
            id="",
            created=0,
            model="test",
            finish_reason="tool_calls",
            message=vf.AssistantMessage(tool_calls=[blocked, allowed]),
        )
    )
    await session.gate_tool_calls(node, "chat_completions")
    async with (
        InterceptionServer() as server,
        server.acquire(session) as (base, key, _),
        httpx.AsyncClient() as client,
    ):

        async def gate(call):
            return await gate_tool_call(
                client, f"{base}/tool", key, SimpleNamespace(id=call.id, function=call)
            )

        denied = await gate(blocked)
        assert denied["action"] == "deny"
        assert denied["message"]["content"] == "Blocked by policy"
        assert await workspace.read("note") == b"before\n"
        result = await gate(allowed)
        assert result["action"] == "result"
        assert result["message"]["content"] == "Edited note"
        assert await gate(allowed) == result
    assert await workspace.read("note") == b"after\n"
    assert local.read_text() == "before"


async def test_edit_confines_paths_and_follows_in_workspace_symlinks(
    workspace, tmp_path
):
    handler = await BashHarness(BashHarnessConfig()).remote_tools(
        workspace, vf.TaskData()
    )
    root = workspace.backend.workdir
    outside = tmp_path / "other"
    outside.write_text("before")
    (root / "escape").symlink_to(outside)
    (root / "dir").symlink_to(tmp_path)
    for path in [str(outside), "../other", "escape", "dir/other", "."]:
        assert "access denied" in (await handler(edit(path))).content
    assert outside.read_text() == "before"

    name = "it's a $(bad) file"
    (root / name).symlink_to("note")
    await workspace.write("note", b"a\r\nb\r\n")
    replacement = "'$(bad)'\nλ" * 10000
    result = await handler(edit(str(root / name), "a\nb", replacement))
    assert result.content == f"Edited {root / name}"
    assert (root / name).is_symlink()
    assert await workspace.read("note") == (replacement + "\n").encode()


async def test_edit_refuses_to_clobber_a_replacement(workspace, monkeypatch):
    handler = await BashHarness(BashHarnessConfig()).remote_tools(
        workspace, vf.TaskData()
    )
    await workspace.write("note", b"before\n")
    await workspace.write("replacement", b"before\r\n")
    root = workspace.backend.workdir
    run = workspace.backend.run

    async def replace_before_write(*args, **kwargs):
        (root / "replacement").replace(root / "note")
        return await run(*args, **kwargs)

    monkeypatch.setattr(workspace.backend, "run", replace_before_write)
    assert "changed since it was read" in (await handler(edit())).content
    assert await workspace.read("note") == b"before\r\n"


async def test_edit_rejects_a_truncated_base64_tail(workspace, monkeypatch):
    handler = await BashHarness(BashHarnessConfig()).remote_tools(
        workspace, vf.TaskData()
    )
    monkeypatch.setattr("verifiers.v1.runtimes.base.OUTPUT_TAIL_BYTES", 16)
    data = b"prefix-to-preserve before"
    await workspace.write("note", data)
    assert "too large" in (await handler(edit())).content
    assert await workspace.read("note") == data
    await workspace.write("note", b"before")
    assert (await handler(edit())).content == "Edited note"


async def test_edit_failures_leave_file_untouched(workspace):
    handler = await BashHarness(BashHarnessConfig()).remote_tools(
        workspace, vf.TaskData()
    )
    await workspace.write("note", b"before before")
    for call, error in [
        (edit("missing"), "not found"),
        (edit(old=""), "non-empty string"),
        (edit(old="absent"), "found 0"),
        (edit(), "found 2"),
        (edit(new=42), "invalid arguments"),
    ]:
        assert error in (await handler(call)).content
    assert await workspace.read("note") == b"before before"


@pytest.mark.parametrize(
    "config", [BashHarnessConfig(edit=False), BashHarnessConfig(disabled_tools=["ed*"])]
)
async def test_disabled_edit_cannot_write(workspace, config):
    await workspace.write("note", b"before")
    handler = await BashHarness(config).remote_tools(workspace, vf.TaskData())
    if not config.edit:
        assert handler.native_tools == {"bash"}
    assert (await handler(edit())).content.startswith("error:")
    assert await workspace.read("note") == b"before"
