"""When a tool result makes the bundled chat program compact its context."""

import argparse
from types import SimpleNamespace

import pytest

from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE

IMAGE = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64," + "A" * 400_000},
}


def completion(program, *, tool_call: bool):
    calls = [
        program["ChatCompletionMessageToolCall"](
            id="call",
            type="function",
            function=program["Function"](name="tool", arguments="{}"),
        )
    ]
    message = program["ChatCompletionMessage"](
        role="assistant",
        content=None if tool_call else "done",
        tool_calls=calls if tool_call else None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1_000, completion_tokens=10),
    )


@pytest.mark.parametrize(
    "result, compacts",
    [
        ([IMAGE], False),
        ([{"type": "text", "text": "a screenshot"}, IMAGE], False),
        # Many images, and long text next to one, still count.
        ([IMAGE] * 10, True),
        ([{"type": "text", "text": "x" * 40_000}, IMAGE], True),
        ("x" * 1_000, False),
    ],
)
async def test_tool_result_compacts_by_its_token_cost(result, compacts):
    program = {"__name__": "chat_program"}
    exec(  # noqa: S102 - the bundled program is this repo's own code
        compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), program
    )
    checkpoints = []

    async def chat(client, model, messages, tools, *, tool_choice=None):
        if tool_choice == "none":
            checkpoints.append(messages)
            return completion(program, tool_call=False)
        turns.append(messages)
        return completion(program, tool_call=len(turns) == 1)

    async def call_mcp(servers, dispatch, name, arguments):
        return result

    turns = []
    program |= {"chat": chat, "call_mcp": call_mcp}
    compactor = program["Compactor"](None, "model", [], True, 10_000, 1)
    await program["run_chat_loop"](
        argparse.Namespace(tool_interception_url=""),
        compactor,
        [{"role": "user", "content": "task"}],
        {"tool": ("server", "tool")},
        {},
        None,
    )
    assert len(turns) == 2
    assert bool(checkpoints) == compacts
