"""NeMo Gym trace-to-Responses conversion across provider dialects and null request params."""

from collections.abc import Callable

from openai.types.responses import Response as OpenAIResponse

import verifiers.v1 as vf
from verifiers.v1.dialects.gemini_interactions import (
    fold_assistant as fold_gemini_interactions_assistant,
)
from verifiers.v1.dialects.responses import (
    OpenAIResponse as PermissiveResponsesWire,
)
from verifiers.v1.dialects.responses import (
    response_from_wire,
)
from verifiers.v1.tasksets.nemo_gym.response import trace_to_nemo_response
from verifiers.v1.trace import MessageNode
from verifiers.v1.types import ToolMessage, UserMessage


def _build_trace(*nodes: MessageNode) -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(
            type="Task", data=vf.TaskData(name="nemo_gym:0", prompt="Weather?")
        ),
        nodes=list(nodes),
    )


def test_gemini_interactions_provider_state_reconstructs_responses_items() -> None:
    assistant = fold_gemini_interactions_assistant(
        [
            {"type": "model_output", "content": "Checking both cities."},
            {
                "type": "function_call",
                "id": "fc_1",
                "name": "mcp__nemo__get_weather",
                "arguments": {"city": "Paris"},
                "signature": "sig_1",
            },
            {
                "type": "function_call",
                "id": "fc_2",
                "name": "mcp__nemo__get_weather",
                "arguments": {"city": "Tokyo"},
            },
        ]
    )
    single_turn = _build_trace(
        MessageNode(
            parent=None, message=UserMessage(content="Weather?"), sampled=False
        ),
        MessageNode(parent=0, message=assistant, sampled=True),
    )

    single_payload = trace_to_nemo_response(single_turn, {}, tool_names={"get_weather"})
    assert [item["type"] for item in single_payload["output"]] == [
        "message",
        "function_call",
        "function_call",
    ]
    validated = OpenAIResponse.model_validate(single_payload)
    assert validated.output[1].type == "function_call"
    assert validated.output[1].call_id == "fc_1"
    assert validated.output[1].name == "get_weather"
    assert validated.output[1].arguments == '{"city": "Paris"}'
    assert validated.output[2].type == "function_call"
    assert validated.output[2].call_id == "fc_2"
    assert validated.output[2].name == "get_weather"
    assert validated.output[2].arguments == '{"city": "Tokyo"}'

    multi_turn = _build_trace(
        MessageNode(
            parent=None, message=UserMessage(content="Weather?"), sampled=False
        ),
        MessageNode(parent=0, message=assistant, sampled=True),
        MessageNode(
            parent=1,
            message=ToolMessage(
                tool_call_id="fc_1", name="mcp__nemo__get_weather", content="18C"
            ),
            sampled=False,
        ),
        MessageNode(
            parent=2,
            message=ToolMessage(
                tool_call_id="fc_2", name="mcp__nemo__get_weather", content="22C"
            ),
            sampled=False,
        ),
    )
    multi_payload = trace_to_nemo_response(multi_turn, {}, tool_names={"get_weather"})
    assert [
        (item["type"], item.get("call_id")) for item in multi_payload["output"]
    ] == [
        ("message", None),
        ("function_call", "fc_1"),
        ("function_call", "fc_2"),
        ("function_call_output", "fc_1"),
        ("function_call_output", "fc_2"),
    ]


def test_non_responses_reasoning_provider_state_reconstructs_full_turn(
    make_full_trace: Callable[[], vf.Trace],
) -> None:
    payload = trace_to_nemo_response(make_full_trace(), {}, tool_names={"search"})
    assert [item["type"] for item in payload["output"]] == [
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert payload["output"][0]["summary"] == [
        {"type": "summary_text", "text": "SECRET REASONING"}
    ]
    assert payload["output"][2] == {
        "type": "function_call",
        "call_id": "1",
        "name": "search",
        "arguments": '{"q": "france"}',
    }


def test_native_responses_provider_state_preserved_verbatim() -> None:
    native_output = [
        {
            "id": "rs_native_1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "plan"}],
            "encrypted_content": "enc_xyz",
        },
        {
            "id": "msg_native_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "Calling tools.", "annotations": []}
            ],
        },
        {
            "id": "fc_item_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "mcp__gym__lookup",
            "arguments": '{"id": 7}',
            "status": "completed",
        },
        {
            "id": "ctc_item_1",
            "type": "custom_tool_call",
            "call_id": "call_2",
            "name": "sql_exec",
            "input": "SELECT 1;",
        },
    ]
    parsed = response_from_wire(
        PermissiveResponsesWire.model_validate(
            {
                "id": "resp_1",
                "created_at": 100,
                "model": "gpt-5",
                "status": "completed",
                "output": native_output,
            }
        )
    )
    trace = _build_trace(
        MessageNode(parent=None, message=UserMessage(content="Go"), sampled=False),
        MessageNode(parent=0, message=parsed.message, sampled=True),
    )

    payload = trace_to_nemo_response(trace, {"model": "gpt-5"}, tool_names={"lookup"})
    validated = OpenAIResponse.model_validate(payload)
    assert payload["output"][0]["encrypted_content"] == "enc_xyz"
    assert payload["output"][1]["id"] == "msg_native_1"
    assert payload["output"][2]["name"] == "lookup"
    assert payload["output"][3]["input"] == "SELECT 1;"
    assert len(validated.output) == 4


def test_null_responses_create_params_coalesce_to_valid_defaults() -> None:
    assistant = response_from_wire(
        PermissiveResponsesWire.model_validate(
            {
                "id": "resp_2",
                "created_at": 100,
                "model": "gpt-5",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_2",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "Done.", "annotations": []}
                        ],
                    }
                ],
            }
        )
    ).message
    trace = _build_trace(
        MessageNode(parent=None, message=UserMessage(content="Hi"), sampled=False),
        MessageNode(parent=0, message=assistant, sampled=True),
    )

    null_payload = trace_to_nemo_response(
        trace,
        {
            "model": None,
            "parallel_tool_calls": None,
            "tool_choice": None,
            "tools": None,
        },
        tool_names=set(),
    )
    validated = OpenAIResponse.model_validate(null_payload)
    assert validated.model == "verifiers"
    assert validated.parallel_tool_calls is True
    assert validated.tool_choice == "auto"
    assert validated.tools == []

    disabled_parallel = trace_to_nemo_response(
        trace, {"parallel_tool_calls": False}, tool_names=set()
    )
    assert OpenAIResponse.model_validate(disabled_parallel).parallel_tool_calls is False
