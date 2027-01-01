"""Scoring tests for `AlphabetSortTask` across direct and tool-calling traces."""

from alphabet_sort.taskset import (
    AlphabetSortTask,
    AlphabetSortTaskConfig,
    AlphabetSortTaskData,
)

import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def _make_task(
    user_turns: list[str],
    ground_truths: list[list[str]],
) -> AlphabetSortTask:
    data = AlphabetSortTaskData(
        prompt=None,
        info={
            "user_turns": user_turns,
            "ground_truths": ground_truths,
            "num_turns": len(user_turns),
        },
    )
    return AlphabetSortTask(data, AlphabetSortTaskConfig())


def _make_trace(
    task: AlphabetSortTask,
    messages: list[tuple[Message, bool]],
) -> vf.Trace:
    nodes = [
        MessageNode(
            parent=None if i == 0 else i - 1,
            message=message,
            sampled=sampled,
        )
        for i, (message, sampled) in enumerate(messages)
    ]
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="AlphabetSortTask", data=task.data),
        nodes=nodes,
    )


async def test_direct_correct_answer() -> None:
    user_turns = [
        "Sort these names in alphabetical order by FIRST name: BobJones, AliceSmith"
    ]
    task = _make_task(user_turns, [["AliceSmith", "BobJones"]])
    trace = _make_trace(
        task,
        [
            (UserMessage(content=user_turns[0]), False),
            (
                AssistantMessage(
                    content="<alphabetical_sorted>\nAliceSmith\nBobJones\n</alphabetical_sorted>"
                ),
                True,
            ),
        ],
    )

    await task.score(trace)

    assert trace.reward == 1.0
    assert task.passed(trace)


async def test_tool_call_only_before_correct_answer() -> None:
    user_turns = [
        "Sort these names in alphabetical order by FIRST name: BobJones, AliceSmith"
    ]
    task = _make_task(user_turns, [["AliceSmith", "BobJones"]])
    trace = _make_trace(
        task,
        [
            (UserMessage(content=user_turns[0]), False),
            (
                AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="python",
                            arguments="{\"code\": \"sorted(['BobJones', 'AliceSmith'])\"}",
                        )
                    ],
                ),
                True,
            ),
            (
                ToolMessage(
                    tool_call_id="call_1",
                    name="python",
                    content="['AliceSmith', 'BobJones']",
                ),
                False,
            ),
            (
                AssistantMessage(
                    content="<alphabetical_sorted>\nAliceSmith\nBobJones\n</alphabetical_sorted>"
                ),
                True,
            ),
        ],
    )

    await task.score(trace)

    assert trace.reward == 1.0
    assert task.passed(trace)


async def test_two_turns_with_tool_calls_before_each_answer() -> None:
    user_turns = [
        "Sort these names in alphabetical order by FIRST name: BobJones, AliceSmith",
        "Now sort ALL of these names alphabetically by FIRST name: CharlieBrown",
    ]
    ground_truths = [
        ["AliceSmith", "BobJones"],
        ["AliceSmith", "BobJones", "CharlieBrown // new name!"],
    ]
    task = _make_task(user_turns, ground_truths)
    trace = _make_trace(
        task,
        [
            (UserMessage(content=user_turns[0]), False),
            (
                AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(id="call_1", name="python", arguments='{"turn": 1}')
                    ],
                ),
                True,
            ),
            (
                ToolMessage(
                    tool_call_id="call_1",
                    name="python",
                    content="AliceSmith\nBobJones",
                ),
                False,
            ),
            (
                AssistantMessage(
                    content="<alphabetical_sorted>\nAliceSmith\nBobJones\n</alphabetical_sorted>"
                ),
                True,
            ),
            (UserMessage(content=user_turns[1]), False),
            (
                AssistantMessage(
                    content="",
                    tool_calls=[
                        ToolCall(id="call_2", name="python", arguments='{"turn": 2}')
                    ],
                ),
                True,
            ),
            (
                ToolMessage(
                    tool_call_id="call_2",
                    name="python",
                    content="AliceSmith\nBobJones\nCharlieBrown // new name!",
                ),
                False,
            ),
            (
                AssistantMessage(
                    content=(
                        "<combined_alphabetical_sorted>\n"
                        "AliceSmith\n"
                        "BobJones\n"
                        "CharlieBrown // new name!\n"
                        "</combined_alphabetical_sorted>"
                    )
                ),
                True,
            ),
        ],
    )

    await task.score(trace)

    assert trace.reward == 1.0
    assert task.passed(trace)


async def test_text_preamble_and_tool_call_then_correct_answer() -> None:
    user_turns = [
        "Sort these names in alphabetical order by FIRST name: BobJones, AliceSmith"
    ]
    task = _make_task(user_turns, [["AliceSmith", "BobJones"]])
    trace = _make_trace(
        task,
        [
            (UserMessage(content=user_turns[0]), False),
            (
                AssistantMessage(
                    content="Let me sort these names using a tool.",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="python",
                            arguments="{\"code\": \"sorted(['BobJones', 'AliceSmith'])\"}",
                        )
                    ],
                ),
                True,
            ),
            (
                ToolMessage(
                    tool_call_id="call_1",
                    name="python",
                    content="['AliceSmith', 'BobJones']",
                ),
                False,
            ),
            (
                AssistantMessage(
                    content="<alphabetical_sorted>\nAliceSmith\nBobJones\n</alphabetical_sorted>"
                ),
                True,
            ),
        ],
    )

    await task.score(trace)

    assert trace.reward == 1.0
    assert task.passed(trace)
