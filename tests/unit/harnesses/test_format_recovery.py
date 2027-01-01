"""Opt-in recovery for empty normal-stop replies in the bundled chat loop."""

import argparse

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

from verifiers.v1.harnesses.bash.harness import BashHarnessConfig
from verifiers.v1.harnesses.null.harness import NullHarnessConfig
from verifiers.v1.harnesses.utils.compaction import CompactionFormatViolation
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE

PROGRAM = {"__name__": "chat_program"}
exec(  # noqa: S102 - the bundled program is this repo's own code
    compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), PROGRAM
)


def _choice(
    content: str | None,
    *,
    finish_reason: str = "stop",
    refusal: str | None = None,
) -> Choice:
    return Choice(
        index=0,
        finish_reason=finish_reason,  # type: ignore[arg-type]
        message=ChatCompletionMessage(
            role="assistant", content=content, refusal=refusal
        ),
    )


def _completion(
    content: str | None,
    *,
    finish_reason: str = "stop",
    refusal: str | None = None,
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=0,
        model="test-model",
        choices=[_choice(content, finish_reason=finish_reason, refusal=refusal)],
    )


class _ScriptedCompactor:
    def __init__(
        self,
        completions: list[ChatCompletion],
        *,
        tools: list[dict] | None = None,
        always_reached: bool = False,
    ) -> None:
        self._completions = list(completions)
        self.tools = tools or []
        self.enabled = always_reached
        self.threshold = 1 if always_reached else None
        self.always_reached = always_reached
        self.compacted = 0

    async def complete(self, messages: list[dict]):
        return self._completions.pop(0), messages

    def reached(self, completion, tool_result_tokens: int) -> bool:
        return self.always_reached

    async def compact(self, messages: list[dict]) -> list[dict]:
        self.compacted += 1
        return messages


def _args(max_format_retries: int) -> argparse.Namespace:
    return argparse.Namespace(
        base_url="http://127.0.0.1:9/v1",
        api_key="test",
        tool_interception_url="",
        bash=True,
        edit=False,
        search=False,
        serper_key="",
        search_block=[],
        max_format_retries=max_format_retries,
    )


def test_harness_configs_default_max_format_retries_to_zero() -> None:
    assert BashHarnessConfig().max_format_retries == 0
    assert NullHarnessConfig().max_format_retries == 0


def test_format_recovery_message_triggers_only_on_empty_normal_stop() -> None:
    fn = PROGRAM["format_recovery_message"]
    assert fn(_choice(""), has_tools=True) is not None
    assert fn(_choice("   \n\t "), has_tools=False) is not None
    assert fn(_choice(None), has_tools=True) is not None

    # Must NOT nudge length cutoffs, refusals, or prose containing literal tool-call tags.
    assert fn(_choice("", finish_reason="length"), has_tools=True) is None
    assert fn(_choice("", finish_reason="content_filter"), has_tools=True) is None
    assert fn(_choice("", refusal="I cannot comply."), has_tools=True) is None
    assert (
        fn(_choice('Example: <tool_call>{"name": "bash"}</tool_call>'), has_tools=True)
        is None
    )
    assert fn(_choice("Final answer"), has_tools=True) is None


async def test_default_zero_retries_returns_without_nudging() -> None:
    compactor = _ScriptedCompactor([_completion("")], tools=[{"type": "function"}])
    messages = [{"role": "user", "content": "solve"}]
    await PROGRAM["run_chat_loop"](_args(0), compactor, messages, {}, {}, None)
    assert [m["role"] for m in messages] == ["user", "assistant"]


async def test_empty_normal_stop_recovers_without_being_compacted_away() -> None:
    compactor = _ScriptedCompactor(
        [_completion(""), _completion("recovered answer")],
        tools=[{"type": "function"}],
        always_reached=True,
    )
    messages = [{"role": "user", "content": "solve"}]
    await PROGRAM["run_chat_loop"](_args(2), compactor, messages, {}, {}, None)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert "empty" in messages[2]["content"].lower()
    assert messages[3]["content"] == "recovered answer"
    # Recovery nudge must not be immediately compacted away before the model sees it.
    assert compactor.compacted == 0


@pytest.mark.parametrize(
    ("finish_reason", "refusal", "content"),
    [
        ("length", None, ""),
        ("stop", "Refused.", ""),
        ("stop", None, 'Docs: `<tool_call>{"name": "bash"}</tool_call>`'),
    ],
)
async def test_non_empty_or_non_stop_replies_are_not_nudged(
    finish_reason: str, refusal: str | None, content: str
) -> None:
    compactor = _ScriptedCompactor(
        [_completion(content, finish_reason=finish_reason, refusal=refusal)],
        tools=[{"type": "function"}],
    )
    messages = [{"role": "user", "content": "solve"}]
    await PROGRAM["run_chat_loop"](_args(2), compactor, messages, {}, {}, None)
    assert [m["role"] for m in messages] == ["user", "assistant"]


async def test_retry_exhaustion_raises_format_violation() -> None:
    compactor = _ScriptedCompactor(
        [_completion(""), _completion("   ")],
        tools=[{"type": "function"}],
    )
    messages = [{"role": "user", "content": "solve"}]
    with pytest.raises(PROGRAM["CompactionFormatViolation"], match="empty reply"):
        await PROGRAM["run_chat_loop"](_args(1), compactor, messages, {}, {}, None)
    # Also ensure the bundled exception matches CompactionFormatViolation exit semantics.
    assert issubclass(CompactionFormatViolation, Exception)
