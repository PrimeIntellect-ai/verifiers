"""Convert Verifiers traces to NeMo Gym Responses objects."""

import json
from collections.abc import Collection
from typing import Any

from verifiers.v1.trace import Trace
from verifiers.v1.types import AssistantMessage, ToolMessage


def _is_responses_output_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    kind = item.get("type")
    if kind == "reasoning":
        return isinstance(item.get("id"), str) and isinstance(item.get("summary"), list)
    if kind == "message":
        return (
            isinstance(item.get("id"), str)
            and item.get("role") == "assistant"
            and isinstance(item.get("status"), str)
            and isinstance(item.get("content"), list)
        )
    if kind == "function_call":
        return (
            isinstance(item.get("call_id"), str)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("arguments"), str)
        )
    if kind == "custom_tool_call":
        return (
            isinstance(item.get("call_id"), str)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("input"), str)
        )
    return False


def _is_responses_output(message: AssistantMessage) -> bool:
    items = message.provider_state
    if not items or not all(_is_responses_output_item(item) for item in items):
        return False
    state_calls = [
        (
            item["call_id"],
            "custom" if item["type"] == "custom_tool_call" else "function",
        )
        for item in items
        if item["type"] in {"function_call", "custom_tool_call"}
    ]
    message_calls = [(call.id, call.type) for call in message.tool_calls or []]
    return (
        state_calls == message_calls
        and (not message.content or any(item["type"] == "message" for item in items))
        and (
            not message.reasoning_content
            or any(item["type"] == "reasoning" for item in items)
        )
    )


def trace_to_nemo_response(
    trace: Trace,
    responses_create_params: dict[str, Any],
    tool_names: Collection[str],
) -> dict[str, Any]:
    """Convert the one completed V1 branch into a Gym Responses object."""

    branches = trace.branches
    if len(branches) != 1:
        raise ValueError(
            f"NeMo Gym scoring requires exactly one trace branch, got {len(branches)}"
        )

    output: list[dict[str, Any]] = []
    call_types: dict[str, str] = {}
    started = False

    for node in branches[0].nodes:
        message = node.message
        if isinstance(message, AssistantMessage) and node.sampled:
            started = True
            call_types.update((call.id, call.type) for call in message.tool_calls or [])
            if message.provider_state and _is_responses_output(message):
                output.extend(message.provider_state)
                continue
            if message.reasoning_content:
                output.append(
                    {
                        "id": f"rs_{trace.id}_{len(output)}",
                        "type": "reasoning",
                        "summary": [
                            {"type": "summary_text", "text": message.reasoning_content}
                        ],
                    }
                )
            if message.content:
                output.append(
                    {
                        "id": f"msg_{trace.id}_{len(output)}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": message.content,
                                "annotations": [],
                            }
                        ],
                    }
                )
            output.extend(
                {
                    "type": "custom_tool_call"
                    if call.type == "custom"
                    else "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    **({"namespace": call.namespace} if call.namespace else {}),
                    ("input" if call.type == "custom" else "arguments"): call.arguments,
                }
                for call in message.tool_calls or []
            )
        elif started and isinstance(message, ToolMessage):
            content = (
                message.content
                if isinstance(message.content, str)
                else json.dumps(
                    [part.model_dump(mode="json") for part in message.content]
                )
            )
            output.append(
                {
                    "type": "custom_tool_call_output"
                    if call_types.get(message.tool_call_id) == "custom"
                    else "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": content,
                }
            )

    known_names = sorted(tool_names, key=len, reverse=True)
    for index, item in enumerate(output):
        name = item.get("name")
        if item.get("type") != "function_call" or not isinstance(name, str):
            continue
        if name in tool_names:
            continue
        if name.startswith("mcp__"):
            for tool_name in known_names:
                if name.endswith(f"__{tool_name}"):
                    output[index] = item | {"name": tool_name}
                    break

    parallel_tool_calls = responses_create_params.get("parallel_tool_calls")
    tool_choice = responses_create_params.get("tool_choice")
    return {
        "id": f"resp_{trace.id}",
        "created_at": branches[0].nodes[-1].timestamp,
        "model": str(responses_create_params.get("model") or "verifiers"),
        "object": "response",
        "output": output,
        "parallel_tool_calls": True
        if parallel_tool_calls is None
        else parallel_tool_calls,
        "tool_choice": "auto" if tool_choice is None else tool_choice,
        "tools": responses_create_params.get("tools") or [],
        "status": "completed",
    }
