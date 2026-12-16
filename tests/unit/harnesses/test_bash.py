"""Bash executes in the workspace and edits only through its gated mount."""

import asyncio
import json
import os
import shutil
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.harnesses.bash import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.utils.compaction import (
    TOOL_OUTPUT_MAX_BYTES,
    bound_tool_message,
)
from verifiers.v1.harnesses.utils.core import edit_file, execute_tool
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools, run_shell
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.runtimes.session_client import SessionClient
from verifiers.v1.session import RolloutSession


@pytest.fixture
async def workspace(tmp_path):
    # No Python (or even Bash) in the workspace PATH.
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "sh").symlink_to(shutil.which("sh"))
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


async def test_workspace_shell_contracts():
    async with provision_runtime(SubprocessConfig()) as rt:

        async def run(harness, command, **options):
            return await WorkspaceShellTools(rt, harness)(
                vf.ToolCall(
                    id="tool",
                    name="bash",
                    arguments=json.dumps({"command": command, **options}),
                )
            )

        assert (
            "working_directory" not in WorkspaceShellTools(rt, "deepseek").native_tools
        )
        reply = await run("mini_swe_agent", 'echo "$PAGER:$MANPAGER:$PIP_PROGRESS_BAR"')
        assert json.loads(reply.content)["output"].strip() == "cat:cat:off"
        reply = await run("bash", 'printf %s "$MODE"', env={"MODE": "test"})
        assert reply.content == "test"


async def test_bash_tool_uses_configured_timeout():
    async with provision_runtime(SubprocessConfig()) as rt:
        harness = BashHarness(BashHarnessConfig(tool_timeout=0.2))
        handler = harness.remote_tools(vf.ExecutionConnection(rt))
        call = vf.ToolCall(
            id="call", name="bash", arguments=json.dumps({"command": "sleep 5"})
        )
        async with asyncio.timeout(3):
            reply = await handler(call)
    assert "timed out after 0.2 seconds" in reply.content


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


async def test_shell_returns_while_a_background_writer_keeps_its_pipes():
    async with provision_runtime(SubprocessConfig()) as rt:
        root = rt.backend.workdir
        # The job needs the next call to proceed. A closed pipe loses its output
        # to SIGPIPE, and an unattended one blocks once the buffer fills.
        command = """
        echo foreground
        (while [ ! -e go ]; do sleep .02; done
         head -c 300000 /dev/zero && touch done) 2>/dev/null &
        exit 7
        """
        try:
            async with asyncio.timeout(3):
                result = await run_shell(rt, command, {"SHELLOPTS": "errexit"})
        finally:
            (root / "go").touch()
        assert result.stdout == "foreground\n"
        assert result.exit_code == 7
        assert "still running" in result.stderr
        async with asyncio.timeout(3):
            while not (root / "done").exists():
                await asyncio.sleep(0.02)

        result = await run_shell(rt, "echo hello > >(sleep .1; cat)", {})
        assert result.stdout == "hello\n" and not result.stderr
        result = await run_shell(rt, "(sleep .6; echo late) & wait; echo done", {})
        assert result.stdout == "late\ndone\n" and not result.stderr


@pytest.mark.parametrize(
    ("harness", "name", "status"),
    [
        ("mini_swe_agent", "bash", "returncode"),
        ("openclaw", "exec", "exitCode"),
    ],
)
async def test_noisy_shell_preserves_structured_exit_code(harness, name, status):
    async with provision_runtime(SubprocessConfig()) as rt:
        handler = WorkspaceShellTools(rt, harness)
        script = "printf 'head%080000dtail' 1; exit 7"
        call = vf.ToolCall(
            id="test", name=name, arguments=json.dumps({"command": script})
        )
        message = bound_tool_message((await handler(call)).model_dump())
    result = json.loads(message["content"])
    assert result[status] == 7
    assert result["output"].startswith("head") and result["output"].endswith("tail")


async def test_mini_shell_merges_stderr_and_reports_timeouts():
    async with provision_runtime(SubprocessConfig()) as rt:
        tools = WorkspaceShellTools(rt, "mini_swe_agent", timeout=0.1)

        async def execute(command, **options):
            call = vf.ToolCall(
                id="call",
                name="bash",
                arguments=json.dumps({"command": command, **options}),
            )
            return json.loads((await tools(call)).content)

        result = await execute(
            'printf %s "$CHECK"; printf %s "-err-" >&2; printf end; exit 7',
            env={"CHECK": "start"},
            timeout=2,
        )
        assert result["output"] == "start-err-end" and result["returncode"] == 7
        timeout = await execute("sleep 5")
        assert timeout["returncode"] == -1 and "timed out" in timeout["exception_info"]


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
    handler = harness.remote_tools(vf.ExecutionConnection(workspace))
    assert handler.native_tools == {"bash"}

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
        workspace_root=workspace.info.workdir,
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
        server.acquire(session) as slot,
        SessionClient(server.base_url, slot.model_secret) as client,
    ):
        args = SimpleNamespace(
            edit_root=workspace.info.workdir,
        )

        async def run(call):
            return await execute_tool(
                client, args, SimpleNamespace(id=call.id, function=call), {}, {}
            )

        assert (await run(blocked))["content"] == "Blocked by policy"
        assert await workspace.read("note") == b"before\n"
        assert (await run(allowed))["content"] == "Edited note"
    assert await workspace.read("note") == b"after\n"
    assert local.read_text() == "before"


def apply_edit(root, path="note", old="before", new="after"):
    return edit_file(str(root), {"path": path, "old_str": old, "new_str": new})


def test_edit_confines_paths_and_follows_in_workspace_symlinks(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "other"
    outside.write_text("before")
    (root / "escape").symlink_to(outside)
    (root / "dir").symlink_to(tmp_path)
    os.mkfifo(root / "pipe")
    for path in [str(outside), "../other", "escape", "dir/other", ".", "pipe"]:
        assert "access denied" in apply_edit(root, path)
    assert outside.read_text() == "before"

    name = "it's a $(bad) file"
    (root / name).symlink_to("note")
    (root / "note").write_bytes(b"a\r\nb\r\n")
    replacement = "'$(bad)'\nλ" * 10000
    assert (
        apply_edit(root, str(root / name), "a\nb", replacement)
        == f"Edited {root / name}"
    )
    assert (root / name).is_symlink()
    assert (root / "note").read_bytes() == (replacement + "\n").encode()


@pytest.mark.parametrize("replace", [False, True])
def test_edit_rechecks_contents_and_identity(tmp_path, monkeypatch, replace):
    note = tmp_path / "note"
    note.write_bytes(b"before\n")
    other = tmp_path / "replacement"
    other.write_bytes(b"before\r\n")
    samefile = os.path.samefile

    def change_before_write(fd, target):
        if replace:
            other.replace(note)
        else:
            note.write_bytes(other.read_bytes())
        return samefile(fd, target)

    monkeypatch.setattr(os.path, "samefile", change_before_write)
    assert "changed since it was read" in apply_edit(tmp_path)
    assert note.read_bytes() == b"before\r\n"


def test_edit_limits_input(tmp_path, monkeypatch):
    monkeypatch.setattr("verifiers.v1.harnesses.utils.core.EDIT_LIMIT", 6)
    target = tmp_path / "note"
    data = b"prefix-to-preserve before"
    target.write_bytes(data)
    assert "too large" in apply_edit(tmp_path)
    assert target.read_bytes() == data
    target.write_bytes(b"before")
    assert apply_edit(tmp_path) == "Edited note"
    assert target.read_bytes() == b"after"


def test_edit_failures_leave_file_untouched(tmp_path):
    target = tmp_path / "note"
    target.write_text("before before")
    for kwargs, error in [
        ({"path": "missing"}, "not found"),
        ({"old": ""}, "non-empty string"),
        ({"old": "absent"}, "found 0"),
        ({}, "found 2"),
        ({"new": 42}, "invalid arguments"),
    ]:
        assert error in apply_edit(tmp_path, **kwargs)
    assert target.read_text() == "before before"


@pytest.mark.parametrize(
    "config", [BashHarnessConfig(edit=False), BashHarnessConfig(disabled_tools=["ed*"])]
)
async def test_disabled_edit_cannot_write(workspace, config):
    await workspace.write("note", b"before")
    harness = BashHarness(config)
    handler = harness.remote_tools(vf.ExecutionConnection(workspace))
    assert not harness.needs_workspace_fs
    assert "edit" not in harness._chat_options()[1]
    assert handler.native_tools == {"bash"}
    assert (await handler(edit())).content.startswith("error:")
    assert await workspace.read("note") == b"before"
