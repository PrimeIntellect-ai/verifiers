"""Structured tool execution provenance (`Trace.tool_executions` and `POST /tool/result`)."""

import argparse
import asyncio
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import httpx
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.delta import DeltaStreamer, EpisodeAssembly
from verifiers.v1.grading import _copy_trace_for_grading
from verifiers.v1.graph import MessageNode
from verifiers.v1.harnesses.utils import core
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.trace import Checkpoint, TimeSpan, ToolExecution, TraceTask
from verifiers.v1.types import AssistantMessage, ToolCall, UserMessage

PROGRAM = {"__name__": "chat_program"}
exec(  # noqa: S102 - the bundled program is this repo's own code
    compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), PROGRAM
)


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("VALUE = 1\n")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def _make_trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )


def _completion_with_tool_calls(
    calls: list[tuple[str, str, dict]],
) -> ChatCompletion:
    tool_calls = [
        ChatCompletionMessageToolCall(
            id=call_id,
            type="function",
            function=Function(name=name, arguments=json.dumps(arguments)),
        )
        for call_id, name, arguments in calls
    ]
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=0,
        model="test-model",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant", content=None, tool_calls=tool_calls
                ),
            )
        ],
    )


def _final_completion(text: str = "done") -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-final",
        object="chat.completion",
        created=0,
        model="test-model",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=text),
            )
        ],
    )


class _ScriptedCompactor:
    def __init__(self, completions: list[ChatCompletion]) -> None:
        self._completions = list(completions)
        self.enabled = False
        self.threshold = None

    async def complete(self, messages: list[dict]):
        return self._completions.pop(0), messages

    def reached(self, completion, tool_result_tokens: int) -> bool:
        return False


def test_workspace_revision_tracks_clean_dirty_and_non_git(tmp_path: Path) -> None:
    assert core.workspace_revision(tmp_path) is None

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    rev_clean = core.workspace_revision(repo)
    assert rev_clean is not None and rev_clean.startswith("git:")
    assert core.workspace_revision(repo) == rev_clean

    # Modifying a tracked file changes the revision immediately.
    (repo / "app.py").write_text("VALUE = 2\n")
    rev_dirty = core.workspace_revision(repo)
    assert rev_dirty is not None and rev_dirty != rev_clean

    # Reverting restores the exact clean fingerprint.
    (repo / "app.py").write_text("VALUE = 1\n")
    assert core.workspace_revision(repo) == rev_clean

    # Creating an untracked file also changes the revision.
    (repo / "extra.txt").write_text("hello\n")
    rev_untracked = core.workspace_revision(repo)
    assert rev_untracked is not None and rev_untracked != rev_clean


def test_run_bash_detailed_captures_exit_timeout_detached_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    text_ok, meta_ok = PROGRAM["_run_bash_detailed"]("printf 'ok\\n'")
    assert text_ok == "ok\n"
    assert PROGRAM["run_bash"]("printf 'ok\\n'") == "ok\n"
    assert meta_ok["status"] == "ok"
    assert meta_ok["exit_code"] == 0
    assert meta_ok["timed_out"] is False
    assert meta_ok["detached_jobs"] is False
    assert meta_ok["output_bytes"] == 3
    assert meta_ok["truncated"] is False
    assert meta_ok["workspace_revision"].startswith("git:")

    text_err, meta_err = PROGRAM["_run_bash_detailed"]("echo fail >&2; exit 7")
    assert text_err == "fail\n"
    assert meta_err["status"] == "error"
    assert meta_err["exit_code"] == 7
    assert meta_err["timed_out"] is False

    # Timeout reports status='timeout' and timed_out=True while keeping model text unchanged.
    old_timeout = PROGRAM["BASH_TIMEOUT"]
    try:
        PROGRAM["BASH_TIMEOUT"] = 0.15
        text_to, meta_to = PROGRAM["_run_bash_detailed"]("sleep 5")
    finally:
        PROGRAM["BASH_TIMEOUT"] = old_timeout
    assert text_to.startswith("error: ")
    assert meta_to["status"] == "timeout"
    assert meta_to["timed_out"] is True

    # Detached background job holding stdout reports detached_jobs=True.
    text_bg, meta_bg = PROGRAM["_run_bash_detailed"]("sleep 0.9 &")
    assert PROGRAM["BACKGROUND_NOTE"] in text_bg
    assert meta_bg["detached_jobs"] is True
    assert meta_bg["exit_code"] == 0

    # Oversized output sets truncated=True and records full raw byte count.
    big_bytes = PROGRAM["TOOL_OUTPUT_MAX_BYTES"] + 1024
    text_big, meta_big = PROGRAM["_run_bash_detailed"](
        f"head -c {big_bytes} /dev/zero | tr '\\0' a"
    )
    assert "bash output truncated" in text_big
    assert meta_big["truncated"] is True
    assert meta_big["output_bytes"] == big_bytes


def test_run_edit_detailed_records_sha256_and_revision_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    rev_before = core.workspace_revision(tmp_path)
    text, meta = core._run_edit_detailed("app.py", "VALUE = 1", "VALUE = 42")
    assert text == "Edited app.py"
    assert meta["status"] == "ok"
    assert meta["path"] == str(tmp_path / "app.py")
    assert meta["file_sha256"] == hashlib.sha256(b"VALUE = 42\n").hexdigest()
    assert meta["workspace_revision"] != rev_before

    # Failed edit records status='error' and no sha256 without altering model error text.
    err_text, err_meta = core._run_edit_detailed("app.py", "MISSING", "X")
    assert "must appear exactly once" in err_text
    assert err_meta["status"] == "error"
    assert err_meta["file_sha256"] is None


async def test_interception_server_tool_result_endpoint_and_chat_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    async with InterceptionServer() as server:
        trace = _make_trace()
        trace.nodes.append(MessageNode(parent=None, message=UserMessage(content="run")))
        trace.nodes.append(
            MessageNode(
                parent=0,
                message=AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_bash_ok",
                            name="bash",
                            arguments='{"command": "echo hi"}',
                        ),
                        ToolCall(
                            id="call_edit_1",
                            name="edit",
                            arguments='{"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 9"}',
                        ),
                        ToolCall(
                            id="call_bash_fail",
                            name="bash",
                            arguments='{"command": "exit 3"}',
                        ),
                    ],
                ),
            )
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
        model_secret, _state_secret = server.register(session)

        # Auth and payload validation checks.
        async with httpx.AsyncClient() as client:
            unauth = await client.post(
                f"{server.base_url}/tool/result",
                json={"tool_call_id": "x", "tool": "bash"},
                headers={"Authorization": "Bearer wrong"},
            )
            assert unauth.status_code == 401

            bad = await client.post(
                f"{server.base_url}/tool/result",
                content=b"not-json",
                headers={"Authorization": f"Bearer {model_secret}"},
            )
            assert bad.status_code == 400

            # Run the real chat loop against our live InterceptionServer /tool/result.
            args = argparse.Namespace(
                base_url=f"{server.base_url}/v1",
                api_key=model_secret,
                tool_interception_url="",
                bash=True,
                edit=True,
                search=False,
                serper_key="",
                search_block=[],
            )
            compactor = _ScriptedCompactor(
                [
                    _completion_with_tool_calls(
                        [
                            ("call_bash_ok", "bash", {"command": "echo hi"}),
                            (
                                "call_edit_1",
                                "edit",
                                {
                                    "path": "app.py",
                                    "old_str": "VALUE = 1",
                                    "new_str": "VALUE = 9",
                                },
                            ),
                            ("call_bash_fail", "bash", {"command": "exit 3"}),
                        ]
                    ),
                    _final_completion("all done"),
                ]
            )
            messages: list[dict] = [{"role": "user", "content": "run"}]
            await PROGRAM["run_chat_loop"](args, compactor, messages, {}, {}, client)

        # ToolMessage.content seen by the model is completely unchanged.
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert [m["content"] for m in tool_msgs] == ["hi\n", "Edited app.py", ""]

        # Structured provenance was recorded out-of-band and linked to assistant node 1.
        assert len(trace.tool_executions) == 3
        first, edit_exec, third = trace.tool_executions
        assert first.tool_call_id == "call_bash_ok"
        assert first.node == 1
        assert first.status == "ok"
        assert first.exit_code == 0

        assert edit_exec.tool_call_id == "call_edit_1"
        assert edit_exec.node == 1
        assert edit_exec.status == "ok"
        assert edit_exec.file_sha256 == hashlib.sha256(b"VALUE = 9\n").hexdigest()
        assert edit_exec.workspace_revision != first.workspace_revision

        assert third.tool_call_id == "call_bash_fail"
        assert third.node == 1
        assert third.status == "error"
        assert third.exit_code == 3
        assert third.workspace_revision == edit_exec.workspace_revision


async def test_report_tool_execution_is_best_effort() -> None:
    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        # Must never raise even when the reporting endpoint is unreachable.
        await core.report_tool_execution(
            client,
            "http://127.0.0.1:1/tool/result",
            "secret",
            {"tool_call_id": "c1", "tool": "bash", "status": "ok"},
        )


async def test_tool_executions_delta_rewind_and_grading_copy() -> None:
    trace = _make_trace()
    trace.nodes.append(MessageNode(parent=None, message=UserMessage(content="u0")))
    trace.nodes.append(MessageNode(parent=0, message=AssistantMessage(content="a1")))

    sent: list[dict] = []

    async def send(delta: dict) -> None:
        sent.append(copy.deepcopy(delta))

    traces = [trace]
    async with DeltaStreamer(lambda: traces, send) as streamer:
        streamer.watch(trace)
        exec1 = ToolExecution(
            tool_call_id="c1",
            tool="bash",
            node=1,
            status="ok",
            exit_code=0,
            time=TimeSpan(start=1.0, end=1.2),
        )
        trace.tool_executions.append(exec1)
        trace.notify()
        for _ in range(3):
            await asyncio.sleep(0)

        # Checkpoint after node 1 (with 1 tool execution).
        ckpt = Checkpoint(
            id="ckpt-1",
            node=1,
            snapshots={},
            session={
                "state": {},
                "info": {},
                "rewrites": (0, 0),
                "tool_executions": len(trace.tool_executions),
            },
        )
        trace.checkpoints.append(ckpt)

        trace.nodes.append(
            MessageNode(parent=1, message=AssistantMessage(content="a2"))
        )
        exec2 = ToolExecution(
            tool_call_id="c2",
            tool="bash",
            node=2,
            status="error",
            exit_code=1,
            time=TimeSpan(start=2.0, end=2.5),
        )
        trace.tool_executions.append(exec2)
        trace.notify()
        for _ in range(3):
            await asyncio.sleep(0)

    assembly = EpisodeAssembly()
    for delta in sent:
        assembly.apply(delta)
    reassembled = assembly.traces[trace.id]
    assert len(reassembled["tool_executions"]) == 2
    assert reassembled["tool_executions"][0]["exit_code"] == 0
    assert reassembled["tool_executions"][1]["exit_code"] == 1

    # Grading copy isolates tool_executions list.
    copied = _copy_trace_for_grading(trace)
    assert len(copied.tool_executions) == 2
    copied.tool_executions.clear()
    assert len(trace.tool_executions) == 2

    # Rewind truncates tool_executions past the checkpoint.
    trace.rewind(ckpt)
    assert len(trace.tool_executions) == 1
    assert trace.tool_executions[0].tool_call_id == "c1"
    assert trace.tool_executions[0].node == 1
