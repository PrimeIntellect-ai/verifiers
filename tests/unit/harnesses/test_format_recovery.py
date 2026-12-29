"""Opt-in nonfatal format recovery in bundled chat programs."""

import argparse
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from pydantic import ValidationError

from verifiers.v1.harnesses.bash.harness import BashHarnessConfig
from verifiers.v1.harnesses.null.harness import NullHarnessConfig
from verifiers.v1.harnesses.utils import core
from verifiers.v1.harnesses.utils.compaction import (
    Compactor,
    compactable,
    estimated_tokens,
)
from verifiers.v1.harnesses.utils.core import format_recovery_message, run_chat_loop
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE


def _completion_with(message: ChatCompletionMessage):
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(choices=[choice], usage=usage)


def test_format_recovery_message_precision():
    # Normal prose (including discussing XML tags in code/docs) never triggers.
    assert (
        format_recovery_message(
            ChatCompletionMessage(role="assistant", content="Fixed `<tool_call>` bug."),
            has_tools=True,
        )
        is None
    )
    # Valid structured tool calls never trigger.
    structured = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageToolCall(
                id="c1",
                type="function",
                function=Function(name="bash", arguments='{"command": "ls"}'),
            )
        ],
    )
    assert format_recovery_message(structured, has_tools=True) is None

    # Empty / whitespace-only turns trigger.
    empty_msg = ChatCompletionMessage(role="assistant", content="   ")
    assert "empty" in (format_recovery_message(empty_msg, has_tools=True) or "")
    assert "empty" in (format_recovery_message(empty_msg, has_tools=False) or "")

    # Leaked unparsed tool-call blocks trigger only when tools are enabled.
    for leaked in (
        'Let me run <tool_call>{"name": "bash"}</tool_call>',
        "<|tool_call|>bash",
        "<function=bash>ls</function>",
    ):
        msg = ChatCompletionMessage(role="assistant", content=leaked)
        assert "structured tool-calling" in (
            format_recovery_message(msg, has_tools=True) or ""
        )
        assert format_recovery_message(msg, has_tools=False) is None


async def test_run_chat_loop_nonfatal_recovery_respects_budget(monkeypatch):
    monkeypatch.setattr(core, "estimated_tokens", estimated_tokens, raising=False)
    monkeypatch.setattr(core, "compactable", compactable, raising=False)

    def _run_with_budget(budget: int, scripted: list[ChatCompletionMessage]):
        replies = iter(_completion_with(msg) for msg in scripted)

        class _FakeCompactor(Compactor):
            async def complete(self, messages):
                return next(replies), messages

        compactor = _FakeCompactor(
            client=None,
            model="test-model",
            tools=[{"type": "function", "function": {"name": "bash"}}],
            enabled=False,
            threshold=None,
            attempts=1,
        )
        args = argparse.Namespace(
            tool_interception_url="",
            bash=False,
            edit=False,
            search=False,
            max_format_retries=budget,
        )
        messages = [{"role": "user", "content": "fix tests"}]
        return run_chat_loop(args, compactor, messages, {}, {}, None), messages

    # Default budget=0 terminates immediately on empty reply (legacy behavior).
    coro, msgs_zero = _run_with_budget(
        0,
        [
            ChatCompletionMessage(role="assistant", content=""),
            ChatCompletionMessage(role="assistant", content="should not be reached"),
        ],
    )
    await coro
    assert [m["role"] for m in msgs_zero] == ["user", "assistant"]

    # Budget=1 recovers from leaked tool-call markup, keeps the bad assistant node in history,
    # and finishes cleanly on the recovered answer.
    coro, msgs_one = _run_with_budget(
        1,
        [
            ChatCompletionMessage(
                role="assistant", content='<tool_call>{"name":"bash"}</tool_call>'
            ),
            ChatCompletionMessage(role="assistant", content="All tests pass."),
        ],
    )
    await coro
    assert [m["role"] for m in msgs_one] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert msgs_one[1]["content"] == '<tool_call>{"name":"bash"}</tool_call>'
    assert "structured tool-calling" in msgs_one[2]["content"]
    assert msgs_one[3]["content"] == "All tests pass."

    # A second consecutive format error after exhausting budget=1 terminates cleanly.
    coro, msgs_exhausted = _run_with_budget(
        1,
        [
            ChatCompletionMessage(role="assistant", content=""),
            ChatCompletionMessage(role="assistant", content="   "),
            ChatCompletionMessage(role="assistant", content="never reached"),
        ],
    )
    await coro
    assert [m["role"] for m in msgs_exhausted] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_harness_configs_and_bundled_program():
    assert BashHarnessConfig().max_format_retries == 0
    assert NullHarnessConfig().max_format_retries == 0
    assert BashHarnessConfig(max_format_retries=2).max_format_retries == 2
    with pytest.raises(ValidationError):
        BashHarnessConfig(max_format_retries=-1)

    program: dict = {"__name__": "chat_program"}
    exec(  # noqa: S102
        compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), program
    )
    assert callable(program["format_recovery_message"])
