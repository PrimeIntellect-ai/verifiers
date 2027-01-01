"""Opt-in Bash execution diagnostics (`Trace.tool_executions` and `POST /tool/result`)."""

import argparse
import asyncio
import copy
import json
import logging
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
from verifiers.v1.harnesses.bash.harness import BashHarnessConfig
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


def test_bash_harness_record_tool_executions_is_opt_in() -> None:
    assert BashHarnessConfig().record_tool_executions is False
    assert BashHarnessConfig(record_tool_executions=True).record_tool_executions is True


def test_run_bash_detailed_captures_exit_timeout_held_pipes_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    text_ok, meta_ok = PROGRAM["_run_bash_detailed"]("printf 'ok\\n'")
    assert text_ok == "ok\n"
    assert PROGRAM["run_bash"]("printf 'ok\\n'") == "ok\n"
    assert meta_ok["status"] == "ok"
    assert meta_ok["exit_code"] == 0
    assert meta_ok["timed_out"] is False
    assert meta_ok["held_pipes"] is False
    assert meta_ok["output_bytes"] == 3
    assert meta_ok["truncated"] is False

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

    # Detached background job holding stdout reports held_pipes=True.
    text_bg, meta_bg = PROGRAM["_run_bash_detailed"]("sleep 0.9 &")
    assert PROGRAM["BACKGROUND_NOTE"] in text_bg
    assert meta_bg["held_pipes"] is True
    assert meta_bg["exit_code"] == 0

    # Oversized output sets truncated=True and records full raw byte count.
    big_bytes = PROGRAM["TOOL_OUTPUT_MAX_BYTES"] + 1024
    text_big, meta_big = PROGRAM["_run_bash_detailed"](
        f"head -c {big_bytes} /dev/zero | tr '\\0' a"
    )
    assert "bash output truncated" in text_big
    assert meta_big["truncated"] is True
    assert meta_big["output_bytes"] == big_bytes


async def test_interception_server_tool_result_validation_dedup_and_multimodal_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
                            id="call_mcp_img",
                            name="screenshot",
                            arguments="{}",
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
        result_url = f"{server.base_url}/tool/result"

        async with httpx.AsyncClient() as client:
            unauth = await client.post(
                result_url,
                json={"tool_call_id": "x", "tool": "bash"},
                headers={"Authorization": "Bearer wrong"},
            )
            assert unauth.status_code == 401

            bad = await client.post(
                result_url,
                content=b"not-json",
                headers={"Authorization": f"Bearer {model_secret}"},
            )
            assert bad.status_code == 400

            empty_id = await client.post(
                result_url,
                json={"tool_call_id": "", "tool": "bash"},
                headers={"Authorization": f"Bearer {model_secret}"},
            )
            assert empty_id.status_code == 400

            # Server ignores spoofed caller node and resolves node=1 from Trace.nodes,
            # and deduplicates repeated deliveries of (node, tool_call_id).
            spoofed = await client.post(
                result_url,
                json={
                    "tool_call_id": "call_bash_ok",
                    "tool": "bash",
                    "node": 999,
                    "status": "ok",
                    "exit_code": 0,
                },
                headers={"Authorization": f"Bearer {model_secret}"},
            )
            assert spoofed.status_code == 200
            assert trace.tool_executions[0].node == 1

            dup = await client.post(
                result_url,
                json={
                    "tool_call_id": "call_bash_ok",
                    "tool": "bash",
                    "status": "ok",
                    "exit_code": 0,
                },
                headers={"Authorization": f"Bearer {model_secret}"},
            )
            assert dup.status_code == 200
            assert dup.json()["duplicate"] is True
            assert len(trace.tool_executions) == 1

            # Clear pre-seeded record and run the bundled chat loop with BOTH bash
            # and a multimodal MCP tool returning list[dict] image content.
            trace.tool_executions.clear()

            image_blocks = [
                {"type": "text", "text": "captured"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ]

            async def fake_call_mcp(servers, dispatch, name, tool_args):
                return image_blocks

            old_call_mcp = PROGRAM["call_mcp"]
            PROGRAM["call_mcp"] = fake_call_mcp
            try:
                args = argparse.Namespace(
                    base_url=f"{server.base_url}/v1",
                    api_key=model_secret,
                    tool_interception_url="",
                    tool_result_url=result_url,
                    bash=True,
                    edit=False,
                    search=False,
                    serper_key="",
                    search_block=[],
                )
                compactor = _ScriptedCompactor(
                    [
                        _completion_with_tool_calls(
                            [
                                ("call_bash_ok", "bash", {"command": "echo hi"}),
                                ("call_mcp_img", "screenshot", {}),
                                ("call_bash_fail", "bash", {"command": "exit 3"}),
                            ]
                        ),
                        _final_completion("all done"),
                    ]
                )
                messages: list[dict] = [{"role": "user", "content": "run"}]
                await PROGRAM["run_chat_loop"](
                    args,
                    compactor,
                    messages,
                    {"screenshot": ("srv", "screenshot")},
                    {},
                    client,
                )
            finally:
                PROGRAM["call_mcp"] = old_call_mcp

        # ToolMessage.content (including multimodal MCP image blocks) is untouched.
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert tool_msgs[0]["content"] == "hi\n"
        assert tool_msgs[1]["content"] == image_blocks
        assert tool_msgs[2]["content"] == ""

        # Only Bash executions are reported out-of-band, linked to assistant node 1.
        assert len(trace.tool_executions) == 2
        first, second = trace.tool_executions
        assert first.tool_call_id == "call_bash_ok"
        assert first.node == 1
        assert first.status == "ok"
        assert first.exit_code == 0

        assert second.tool_call_id == "call_bash_fail"
        assert second.node == 1
        assert second.status == "error"
        assert second.exit_code == 3


async def test_report_tool_execution_logs_failures_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"}, request=request)

    with caplog.at_level(logging.WARNING):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(fail_handler)
        ) as client:
            await core.report_tool_execution(
                client,
                "http://127.0.0.1:1/tool/result",
                "secret",
                {"tool_call_id": "c1", "tool": "bash", "status": "ok"},
            )
    assert any("status=500" in rec.message for rec in caplog.records)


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

    copied = _copy_trace_for_grading(trace)
    assert len(copied.tool_executions) == 2
    copied.tool_executions.clear()
    assert len(trace.tool_executions) == 2

    trace.rewind(ckpt)
    assert len(trace.tool_executions) == 1
    assert trace.tool_executions[0].tool_call_id == "c1"
    assert trace.tool_executions[0].node == 1
