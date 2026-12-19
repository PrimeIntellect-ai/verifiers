"""The Google Gemini Interactions dialect.

Request parsing walks `input` (string, content blocks, or chronological `Step` items) and
folds each run of model-side steps (`thought`, `model_output`, `function_call`, server tool
steps) into one typed assistant message; response parsing reads `steps` of an `Interaction`.
Relay-only: the eval client forwards the program's native JSON to `/v1beta/interactions`
(auth is `x-goog-api-key`) and this dialect parses a copy for the trace. Server-side
statefulness (`previous_interaction_id`) is not emulated — the endpoint owns it.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects.base import (
    CAPABILITY_NOTICE,
    Dialect,
    RawRequest,
    RequestFilter,
    StreamParser,
    parse_sse_event,
)
from verifiers.v1.errors import ProviderError, model_error
from verifiers.v1.types import (
    AssistantMessage,
    ContentPart,
    FinishReason,
    ImageUrlContentPart,
    ImageUrlSource,
    Messages,
    Request,
    Response,
    SystemMessage,
    TextContentPart,
    Tool,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

# Interactions HTTP status <-> snake_case error code.
ERROR_CODES = {
    400: "invalid_request",
    401: "authentication",
    402: "payment_required",
    403: "permission_denied",
    404: "not_found",
    409: "aborted",
    416: "out_of_range",
    429: "rate_limit_exceeded",
    499: "cancelled",
    500: "api_error",
    501: "unimplemented",
    503: "service_unavailable",
    504: "deadline_exceeded",
}
ERROR_STATUSES = {
    **{code: status for status, code in ERROR_CODES.items()},
    "failed_precondition": 400,
    "parameter_unknown": 400,
    "model_not_found": 404,
    "already_exists": 409,
    "quota_exceeded": 429,
    "too_many_requests": 429,
    "gateway_timeout": 504,
    "internal_error": 500,
}

# Byte markers for the terminal SSE event, in compact and spaced JSON.
_TERMINAL_MARKERS = (
    b'"event_type":"interaction.completed"',
    b'"event_type": "interaction.completed"',
)
_SAMPLING_CONFIG_KEYS = frozenset(
    {"temperature", "top_p", "max_output_tokens", "thinking_level"}
)
_CONTENT_TYPES = frozenset({"text", "image", "audio", "video", "document"})
_MODEL_STEP_TYPES = frozenset(
    {
        "model_output",
        "thought",
        "function_call",
        "google_search_call",
        "google_search_result",
        "google_maps_call",
        "google_maps_result",
        "code_execution_call",
        "code_execution_result",
        "url_context_call",
        "url_context_result",
        "file_search_call",
        "file_search_result",
        "mcp_server_tool_call",
        "mcp_server_tool_result",
        "processing_call",
        "processing_result",
    }
)
_SAFE_STEP_TYPES = frozenset(
    {"user_input", "model_output", "thought", "function_call", "function_result"}
)
_TURN_ROLES = frozenset({"user", "model", "assistant"})
_CLIENT_TOOL_TYPES = frozenset({"function"})


def _is_turn(value: dict[str, Any]) -> bool:
    return (
        "type" not in value and value.get("role") in _TURN_ROLES and "content" in value
    )


def _error_code(status_code: int) -> str:
    return ERROR_CODES.get(
        status_code, "api_error" if status_code >= 500 else "invalid_request"
    )


def _parse_created(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value:
        try:
            return int(datetime.fromisoformat(value).timestamp())
        except ValueError:
            return 0
    return 0


class GeminiInteractionUsage(BaseModel):
    model_config = ConfigDict(extra="allow")

    total_input_tokens: int | None = None
    total_cached_tokens: int | None = None
    total_output_tokens: int | None = None
    total_thought_tokens: int | None = None
    total_tool_use_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None


class GeminiInteraction(BaseModel):
    """Permissive parse-only view of an Interactions resource."""

    model_config = ConfigDict(extra="allow")

    id: str = ""
    status: str | None = None
    model: str | None = None
    agent: str | None = None
    created: str | int | None = None
    steps: list[dict[str, Any]] | None = None
    usage: GeminiInteractionUsage | None = None
    errors: list[dict[str, Any]] | None = None


def _is_content_block(value: object) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(kind := value.get("type"), str)
        and kind in _CONTENT_TYPES
    )


def parse_content(content: object) -> str | list[ContentPart]:
    """Interactions content (string, single Content dict, or list of Content dicts) ->
    typed content parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if _is_content_block(content):
            blocks: list[dict] = [content]
        else:
            return json.dumps(content)
    elif isinstance(content, list):
        if (
            len(content) == 1
            and isinstance(content[0], dict)
            and content[0].get("type") == "text"
        ):
            text = content[0].get("text", "")
            return text if isinstance(text, str) else ""
        blocks = [block for block in content if isinstance(block, dict)]
    else:
        return json.dumps(content)
    parts: list[ContentPart] = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            text = block.get("text", "")
            parts.append(TextContentPart(text=text if isinstance(text, str) else ""))
        elif kind == "image":
            uri = block.get("uri")
            if isinstance(uri, str) and uri:
                url = uri
            else:
                url = (
                    f"data:{block.get('mime_type', '')};base64,{block.get('data', '')}"
                )
            parts.append(ImageUrlContentPart(image_url=ImageUrlSource(url=url)))
    return parts


def content_to_wire(content: str | list[ContentPart]) -> str | list[dict]:
    """Typed text/image content in Interactions' native request shape."""
    if isinstance(content, str):
        return content
    blocks: list[dict] = []
    for part in content:
        if isinstance(part, TextContentPart):
            blocks.append({"type": "text", "text": part.text})
            continue
        metadata, separator, data = part.image_url.url.partition(",")
        if separator and metadata.startswith("data:") and metadata.endswith(";base64"):
            blocks.append(
                {
                    "type": "image",
                    "mime_type": metadata[5:-7],
                    "data": data,
                }
            )
        else:
            blocks.append({"type": "image", "uri": part.image_url.url})
    return blocks


def _append_interactions_notice(steps: list, *, blocked_urls: list[str]) -> list[dict]:
    """Explain a policy-driven omission in the earliest `user_input` step."""
    notice = CAPABILITY_NOTICE
    if blocked_urls:
        notice += "\nBlocked URLs: " + ", ".join(
            json.dumps(url) for url in dict.fromkeys(blocked_urls)
        )
        notice += "\nCircumventing this block is forbidden."
    part = {"type": "text", "text": notice}
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("type") != "user_input" and not (
            _is_turn(step) and step.get("role") == "user"
        ):
            continue
        content = step.get("content")
        if isinstance(content, list):
            step["content"] = [*content, part]
        elif isinstance(content, str):
            step["content"] = f"{content}\n\n{notice}" if content else notice
        else:
            step["content"] = [part]
        return steps
    steps.append({"type": "user_input", "content": [part]})
    return steps


class GeminiInteractionsRequestFilter(RequestFilter):
    def tool(self, value, path: str) -> dict | None:
        if (
            isinstance(value, dict)
            and isinstance(kind := value.get("type"), str)
            and kind in _CLIENT_TOOL_TYPES
        ):
            return value
        self.capabilities.append(f"{path}.type")
        return None

    def blocked_part(self, value: dict, path: str) -> str | None:
        kind = value.get("type")
        if kind == "text":
            return None
        if kind in ("image", "audio", "video", "document"):
            if "uri" in value and value["uri"] is not None:
                if self.blocked_url(value.get("uri")):
                    return f"{path}.uri"
            elif not isinstance(value.get("data"), str):
                return f"{path}.data"
            return None
        if kind in ("user_input", "model_output") or _is_turn(value):
            return self.blocked(value.get("content"), f"{path}.content")
        if kind == "thought":
            return self.blocked(value.get("summary"), f"{path}.summary")
        if kind == "function_call":
            return None
        if kind == "function_result":
            result = value.get("result")
            if isinstance(result, list):
                return self.blocked(result, f"{path}.result")
            if _is_content_block(result):
                return self.blocked(result, f"{path}.result")
            return None
        return f"{path}.type"


def _arguments_str(arguments: object) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments or {})


def fold_assistant(steps: list[dict] | None) -> AssistantMessage:
    """Model-side Interactions steps -> one typed assistant message."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    state: list[dict] = []
    for step in steps or []:
        if not isinstance(step, dict):
            continue
        kind = step.get("type")
        if kind == "model_output":
            raw = step.get("content")
            if isinstance(raw, str):
                content.append(raw)
            elif isinstance(raw, list):
                for part in raw:
                    if isinstance(part, dict) and part.get("type") == "text":
                        content.append(part.get("text", ""))
        elif kind == "thought":
            state.append(step)
            summary = step.get("summary")
            if isinstance(summary, str) and summary:
                reasoning.append(summary)
            elif isinstance(summary, list):
                for part in summary:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and (text := part.get("text"))
                    ):
                        reasoning.append(text)
        elif kind == "function_call":
            if step.get("signature") is not None:
                state.append(step)
            calls.append(
                ToolCall(
                    id=step.get("id", ""),
                    name=step.get("name", ""),
                    arguments=_arguments_str(step.get("arguments")),
                )
            )
        else:
            state.append(step)
    return AssistantMessage(
        content="".join(content) or None,
        reasoning_content="\n".join(reasoning) or None,
        tool_calls=calls or None,
        provider_state=state or None,
    )


def _is_step_list(items: list) -> bool:
    return any(
        isinstance(item, dict)
        and (
            (
                isinstance(kind := item.get("type"), str)
                and kind in (_SAFE_STEP_TYPES | _MODEL_STEP_TYPES)
            )
            or "role" in item
        )
        for item in items
    )


def _step_from_turn_or_step(item: dict) -> list[dict]:
    """Normalize a Turn (`{role, content}`) or native Step into Step-shaped dicts."""
    if "type" in item:
        return [item]
    role = item.get("role")
    content = item.get("content")
    if role == "model" or role == "assistant":
        if isinstance(content, list) and _is_step_list(content):
            return content
        parts = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        return [{"type": "model_output", "content": parts or []}]
    return [{"type": "user_input", "content": content}]


def _is_model_step(step: dict) -> bool:
    kind = step.get("type")
    if not isinstance(kind, str):
        return False
    if kind in ("user_input", "function_result"):
        return False
    return kind in _MODEL_STEP_TYPES or kind not in _CONTENT_TYPES


def parse_messages(body: dict) -> Messages:
    """The request's `system_instruction` + `input` -> typed messages."""
    prompt: Messages = []
    if system := body.get("system_instruction"):
        prompt.append(SystemMessage(content=parse_content(system)))
    raw_input = body.get("input")
    if raw_input is None:
        return prompt
    if isinstance(raw_input, str):
        prompt.append(UserMessage(content=raw_input))
        return prompt
    if isinstance(raw_input, dict):
        if _is_content_block(raw_input):
            prompt.append(UserMessage(content=parse_content(raw_input)))
            return prompt
        items = [raw_input]
    elif isinstance(raw_input, list):
        if raw_input and not _is_step_list(raw_input):
            prompt.append(UserMessage(content=parse_content(raw_input)))
            return prompt
        items = raw_input
    else:
        return prompt

    run: list[dict] = []
    for raw_item in items:
        if not isinstance(raw_item, dict):
            continue
        for step in _step_from_turn_or_step(raw_item):
            if _is_model_step(step):
                run.append(step)
                continue
            if run:
                prompt.append(fold_assistant(run))
                run = []
            if step.get("type") == "function_result":
                result = step.get("result")
                prompt.append(
                    ToolMessage(
                        tool_call_id=step.get("call_id", ""),
                        name=step.get("name"),
                        content=parse_content(result),
                    )
                )
            else:
                prompt.append(UserMessage(content=parse_content(step.get("content"))))
    if run:
        prompt.append(fold_assistant(run))
    return prompt


def response_from_wire(interaction: GeminiInteraction) -> Response:
    """A Gemini `Interaction` -> a vf `Response`."""
    status = interaction.status
    if status not in (
        None,
        "completed",
        "requires_action",
        "incomplete",
        "requires_continuation",
    ):
        errors = interaction.errors or []
        first = errors[0] if errors and isinstance(errors[0], dict) else {}
        code = first.get("code")
        message = first.get("message")
        detail = ": ".join(str(v) for v in (status, code, message) if v)
        status_code = ERROR_STATUSES.get(code, 502) if isinstance(code, str) else 502
        raise model_error(
            f"upstream Interactions request did not complete: {detail}",
            status_code=status_code,
        )
    message = fold_assistant(interaction.steps)
    finish: FinishReason = (
        "length"
        if status in ("incomplete", "requires_continuation")
        else (
            "tool_calls"
            if status == "requires_action" or message.tool_calls
            else "stop"
        )
    )
    usage = None
    if interaction.usage is not None:
        u = interaction.usage
        total_in = (u.total_input_tokens or 0) + (u.total_tool_use_tokens or 0)
        cached = u.total_cached_tokens
        thoughts = u.total_thought_tokens
        # Interactions reports total_output_tokens excluding thought tokens and
        # total_input_tokens including cached tokens; vf keeps prompt/cached disjoint
        # and reasoning as a subset of completion tokens.
        completion = (u.total_output_tokens or 0) + (thoughts or 0)
        usage = Usage(
            prompt_tokens=max(0, total_in - (cached or 0)),
            completion_tokens=completion,
            cached_input_tokens=cached,
            reasoning_tokens=thoughts,
            cost=u.cost,
        )
    return Response(
        id=interaction.id,
        created=_parse_created(interaction.created),
        model=interaction.model or interaction.agent or "",
        message=message,
        finish_reason=finish,
        usage=usage,
    )


@dataclass
class GeminiInteractionsStreamParser(StreamParser):
    """Incrementally assemble Gemini Interactions SSE events without retaining bytes."""

    interaction: dict[str, Any] = field(default_factory=dict)
    steps: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Ordered content blocks for `model_output` steps: each entry is either a list of
    # text fragments (joined on finish) or a non-text content dict (image/audio/document).
    content_blocks: dict[int, list[list[str] | dict[str, Any]]] = field(
        default_factory=dict
    )
    thought_parts: dict[int, list[str]] = field(default_factory=dict)
    arg_parts: dict[int, list[str]] = field(default_factory=dict)

    def _append_text(self, index: int, text: str) -> None:
        blocks = self.content_blocks.setdefault(index, [])
        if blocks and isinstance(blocks[-1], list):
            blocks[-1].append(text)
        else:
            blocks.append([text])

    def feed(self, raw: bytes) -> None:
        event = parse_sse_event(raw)
        if event is None:
            return
        kind = event.get("event_type")
        if kind == "error":
            detail = event.get("error") or {}
            code = detail.get("code") if isinstance(detail, dict) else None
            status = ERROR_STATUSES.get(code, 502) if isinstance(code, str) else 502
            raise ProviderError(json.dumps(event), status_code=status)
        if kind == "interaction.created":
            self.interaction.update(event.get("interaction") or {})
        elif kind == "interaction.status_update":
            if event.get("interaction_id") and not self.interaction.get("id"):
                self.interaction["id"] = event["interaction_id"]
            if event.get("status"):
                self.interaction["status"] = event["status"]
            if event.get("continuation_token") is not None:
                self.interaction["continuation_token"] = event["continuation_token"]
            if event.get("usage"):
                self.interaction["usage"] = event["usage"]
        elif kind == "step.start":
            index = event["index"]
            step = dict(event.get("step") or {})
            self.steps[index] = step
            if step.get("type") == "model_output":
                self.content_blocks.pop(index, None)
                for part in step.get("content") or []:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        self._append_text(index, str(part.get("text", "")))
                    else:
                        self.content_blocks.setdefault(index, []).append(dict(part))
            elif step.get("type") == "thought":
                initial = [
                    p.get("text", "")
                    for p in step.get("summary") or []
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                if initial:
                    self.thought_parts[index] = initial
        elif kind == "step.delta":
            index = event["index"]
            delta = event.get("delta") or {}
            delta_type = delta.get("type")
            step = self.steps.setdefault(index, {})
            if delta_type == "text":
                self._append_text(index, str(delta.get("text", "")))
            elif delta_type == "thought_summary":
                content = delta.get("content")
                text = (
                    content.get("text", "")
                    if isinstance(content, dict)
                    else content or ""
                )
                if text:
                    self.thought_parts.setdefault(index, []).append(text)
            elif delta_type == "thought_signature":
                if "signature" in delta:
                    step["signature"] = delta["signature"]
            elif delta_type == "arguments_delta":
                self.arg_parts.setdefault(index, []).append(delta.get("arguments", ""))
            elif delta_type in ("image", "audio", "document"):
                self.content_blocks.setdefault(index, []).append(dict(delta))
            elif isinstance(delta_type, str) and delta_type != "text_annotation_delta":
                for key, value in delta.items():
                    if key != "type" and value is not None:
                        step[key] = value
            metadata = event.get("metadata")
            if isinstance(metadata, dict) and metadata.get("total_usage"):
                self.interaction["usage"] = metadata["total_usage"]
        elif kind == "step.stop":
            if event.get("usage"):
                self.interaction["usage"] = event["usage"]
        elif kind == "interaction.completed":
            completed = event.get("interaction") or {}
            for key, value in completed.items():
                if value is not None:
                    self.interaction[key] = value

    def finish(self) -> Response:
        assembled: list[dict[str, Any]] = []
        for index in sorted(self.steps):
            step = dict(self.steps[index])
            kind = step.get("type")
            if index in self.content_blocks:
                step["content"] = [
                    {"type": "text", "text": "".join(block)}
                    if isinstance(block, list)
                    else block
                    for block in self.content_blocks[index]
                ]
            if index in self.thought_parts:
                step["summary"] = [
                    {"type": "text", "text": "".join(self.thought_parts[index])}
                ]
            if index in self.arg_parts:
                raw_args = "".join(self.arg_parts[index])
                try:
                    step["arguments"] = json.loads(raw_args) if raw_args else {}
                except ValueError:
                    step["arguments"] = raw_args
            elif kind == "function_call" and "arguments" not in step:
                step["arguments"] = {}
            assembled.append(step)
        if assembled or "steps" not in self.interaction:
            self.interaction["steps"] = assembled
        response = response_from_wire(
            GeminiInteraction.model_validate(self.interaction)
        )
        response.raw = self.interaction
        return response


class GeminiInteractionsDialect(Dialect[GeminiInteraction]):
    name = "gemini_interactions"
    sampling_fields = frozenset(
        {
            "temperature",
            "top_p",
            "max_output_tokens",
            "seed",
            "stop_sequences",
            "thinking_level",
            "thinking_summaries",
            "tool_choice",
            "service_tier",
            "response_format",
            "response_mime_type",
            "generation_config",
        }
    )
    routes = (
        "/v1beta/interactions",
        "/v1/interactions",
        "/v1/v1beta/interactions",
        "/v1/v1/interactions",
        "/interactions",
    )
    upstream_path = "/v1beta/interactions"
    response_type = GeminiInteraction

    def auth_headers(self, api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def secret(self, headers: Mapping[str, str]) -> str:
        return headers.get("x-goog-api-key") or super().secret(headers)

    def is_terminal_event(self, chunk: bytes) -> bool:
        return any(marker in chunk for marker in _TERMINAL_MARKERS)

    def error_body(self, message: str, *, status_code: int = 400) -> dict:
        return {"error": {"code": _error_code(status_code), "message": message}}

    def stream_error(self, error: dict, *, status_code: int | None = None) -> bytes:
        detail = dict(error.get("error") or {})
        if status_code is not None:
            detail["code"] = _error_code(status_code)
        payload = {"event_type": "error", "error": detail}
        return b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n"

    def mediate_external_capabilities(
        self, body: RawRequest, policy: NetworkPolicyConfig
    ) -> tuple[RawRequest, list[str]]:
        mediated = body
        request_filter = GeminiInteractionsRequestFilter(policy)
        capabilities = request_filter.capabilities

        for field_name in (
            "previous_interaction_id",
            "agent",
            "agent_config",
            "background",
            "environment",
            "environment_id",
            "webhook_config",
        ):
            if mediated.pop(field_name, None) is not None:
                capabilities.append(field_name)

        if (
            request_filter.content(mediated, "system_instruction", "system_instruction")
            and not mediated["system_instruction"]
        ):
            mediated.pop("system_instruction")

        raw_input = mediated.get("input")
        if isinstance(raw_input, list):
            if _is_step_list(raw_input):
                safe_steps = []
                for index, step in enumerate(raw_input):
                    step_path = f"input[{index}]"
                    if not isinstance(step, dict):
                        safe_steps.append(step)
                        continue
                    kind = step.get("type")
                    if (
                        kind in ("user_input", "model_output") or _is_turn(step)
                    ) and isinstance(step.get("content"), list):
                        if blocked := request_filter.blocked(
                            {**step, "content": []}, step_path
                        ):
                            capabilities.append(blocked)
                        else:
                            request_filter.content(
                                step, "content", f"{step_path}.content"
                            )
                            safe_steps.append(step)
                    elif kind == "function_result" and isinstance(
                        step.get("result"), list
                    ):
                        if blocked := request_filter.blocked(
                            {**step, "result": []}, step_path
                        ):
                            capabilities.append(blocked)
                        else:
                            request_filter.content(
                                step, "result", f"{step_path}.result"
                            )
                            safe_steps.append(step)
                    elif blocked := request_filter.blocked(step, step_path):
                        capabilities.append(blocked)
                    else:
                        safe_steps.append(step)
                mediated["input"] = safe_steps
            else:
                request_filter.content(mediated, "input", "input")
        elif isinstance(raw_input, dict) and (
            blocked := request_filter.blocked(raw_input, "input")
        ):
            capabilities.append(blocked)
            mediated["input"] = []

        tools = request_filter.tools(mediated.get("tools"))
        if "tools" in mediated:
            mediated["tools"] = tools

        gen_config = mediated.get("generation_config")
        if isinstance(gen_config, dict) and "tool_choice" in gen_config:
            choice = gen_config.get("tool_choice")
            valid_choice = choice is None or (
                isinstance(choice, str)
                and (
                    choice == "none"
                    or (bool(tools) and choice in ("auto", "any", "validated"))
                )
            )
            if isinstance(choice, dict):
                allowed = choice.get("allowed_tools")
                if isinstance(allowed, dict):
                    mode = allowed.get("mode")
                    names = allowed.get("tools")
                    tool_names = {t.get("name") for t in tools}
                    valid_choice = (
                        mode in ("auto", "any", "none", "validated")
                        and isinstance(names, list)
                        and all(name in tool_names for name in names)
                        and (mode == "none" or bool(tools))
                    )
            if not valid_choice:
                capabilities.append("generation_config.tool_choice")
                gen_config.pop("tool_choice", None)

        if not capabilities:
            return mediated, capabilities

        steps = mediated.get("input")
        if isinstance(steps, str):
            steps = [{"type": "user_input", "content": steps}]
        elif isinstance(steps, dict):
            steps = (
                [{"type": "user_input", "content": [steps]}]
                if _is_content_block(steps)
                else [steps]
            )
        elif isinstance(steps, list) and steps and not _is_step_list(steps):
            steps = [{"type": "user_input", "content": steps}]
        elif not isinstance(steps, list):
            steps = []
        mediated["input"] = _append_interactions_notice(
            steps, blocked_urls=request_filter.blocked_urls
        )
        return mediated, capabilities

    def parse_request(self, body: RawRequest) -> Request:
        native_tools = body.get("tools") or []
        if not isinstance(native_tools, list) or any(
            not isinstance(tool, dict) for tool in native_tools
        ):
            raise ValueError("tools must be an array of objects")
        tools = []
        for tool in native_tools:
            if tool.get("type") == "mcp_server":
                tool = {
                    k: v
                    for k, v in tool.items()
                    if k.lower() not in ("authorization", "headers")
                }
            tools.append(
                Tool.model_validate(
                    tool
                    | {
                        "type": tool.get("type") or "function",
                        "name": tool.get("name") or tool.get("type") or "function",
                        "description": tool.get("description") or "",
                        "parameters": tool.get("parameters") or {},
                    }
                )
            )
        return Request(messages=parse_messages(body), tools=tools or None)

    def parse_sampling(self, body: RawRequest) -> SamplingConfig:
        settings: dict[str, Any] = {
            k: v
            for k, v in body.items()
            if k in self.sampling_fields and k != "generation_config"
        }
        if isinstance(config := body.get("generation_config"), dict):
            for key, value in config.items():
                if key == "max_output_tokens":
                    settings["max_tokens"] = value
                elif key == "thinking_level":
                    settings["reasoning_effort"] = value
                else:
                    settings[key] = value
        return SamplingConfig.model_validate(settings)

    def parse_response(self, response: GeminiInteraction) -> Response:
        return response_from_wire(response)

    def rewrite_request(self, body: dict, before: Request, after: Request) -> None:
        original = [
            m for m in before.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        rewritten = [
            m for m in after.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        if original == rewritten:
            return
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            replacement = content_to_wire(rewritten[0].content)
            body["input"] = replacement
            return
        if _is_content_block(raw_input):
            body["input"] = content_to_wire(rewritten[0].content)
            return
        if isinstance(raw_input, list) and not _is_step_list(raw_input):
            body["input"] = content_to_wire(rewritten[0].content)
            return

        targets: list[dict] = []
        items = [raw_input] if isinstance(raw_input, dict) else (raw_input or [])
        for item in items:
            if not isinstance(item, dict):
                continue
            if "type" in item:
                if item.get("type") in ("user_input", "function_result"):
                    targets.append(item)
            elif item.get("role") not in ("model", "assistant"):
                targets.append(item)

        for target, old, new in zip(targets, original, rewritten, strict=True):
            if old == new:
                continue
            replacement = content_to_wire(new.content)
            if target.get("type") == "function_result":
                if isinstance(replacement, str):
                    target["result"] = [{"type": "text", "text": replacement}]
                else:
                    target["result"] = replacement
            else:
                if isinstance(target.get("content"), list) and isinstance(
                    replacement, str
                ):
                    target["content"] = [{"type": "text", "text": replacement}]
                else:
                    target["content"] = replacement

    def rewrite_response(self, raw: dict, text: str) -> None:
        raw["steps"] = [
            {"type": "model_output", "content": [{"type": "text", "text": text}]}
        ]
        raw["status"] = "completed"
        raw.pop("errors", None)
        raw.pop("continuation_token", None)

    def stream_events(self, raw: dict) -> list[bytes]:
        def event(kind: str, payload: dict) -> bytes:
            return f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode()

        text = ""
        for step in raw.get("steps") or []:
            if isinstance(step, dict) and step.get("type") == "model_output":
                for part in step.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text += part.get("text", "")
        meta = {k: v for k, v in raw.items() if k not in ("steps", "usage")}
        created = {**meta, "status": "in_progress", "object": "interaction"}
        completed = {
            **meta,
            "status": raw.get("status") or "completed",
            "object": "interaction",
            **({"usage": raw["usage"]} if raw.get("usage") is not None else {}),
        }
        return [
            event(
                "interaction.created",
                {"event_type": "interaction.created", "interaction": created},
            ),
            event(
                "step.start",
                {
                    "event_type": "step.start",
                    "index": 0,
                    "step": {"type": "model_output"},
                },
            ),
            event(
                "step.delta",
                {
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {"type": "text", "text": text},
                },
            ),
            event("step.stop", {"event_type": "step.stop", "index": 0}),
            event(
                "interaction.completed",
                {"event_type": "interaction.completed", "interaction": completed},
            ),
            b"event: done\ndata: [DONE]\n\n",
        ]

    def stream_parser(self) -> StreamParser:
        return GeminiInteractionsStreamParser()

    def apply_overrides(
        self,
        body: RawRequest,
        model: str,
        sampling: SamplingConfig,
        *,
        authoritative: bool = True,
    ) -> RawRequest:
        s = sampling.model_dump(exclude_none=True)
        max_tokens = s.pop("max_tokens", None)
        reasoning_effort = s.pop("reasoning_effort", None)
        temperature = s.pop("temperature", None)
        top_p = s.pop("top_p", None)
        sampling_gen_config = s.pop("generation_config", None)
        service_tier = s.pop("service_tier", None)
        response_format = s.pop("response_format", None)
        response_mime_type = s.pop("response_mime_type", None)

        gen_config = dict(body.get("generation_config") or {})
        if authoritative:
            for key in _SAMPLING_CONFIG_KEYS:
                gen_config.pop(key, None)
        if isinstance(sampling_gen_config, dict):
            gen_config.update(sampling_gen_config)
        # Forward remaining sampling extras (seed, stop_sequences, thinking_summaries, etc.)
        # into `generation_config`.
        gen_config.update(s)
        if temperature is not None:
            gen_config["temperature"] = temperature
        if top_p is not None:
            gen_config["top_p"] = top_p
        if max_tokens is not None:
            gen_config["max_output_tokens"] = max_tokens
        if reasoning_effort is not None and reasoning_effort.lower() != "none":
            gen_config["thinking_level"] = reasoning_effort

        overrides: dict[str, Any] = {"model": model}
        if gen_config:
            overrides["generation_config"] = gen_config
        if service_tier is not None:
            overrides["service_tier"] = service_tier
        if response_format is not None:
            overrides["response_format"] = response_format
        if response_mime_type is not None:
            overrides["response_mime_type"] = response_mime_type

        steered = {k: v for k, v in body.items() if k not in overrides}
        if not gen_config:
            steered.pop("generation_config", None)
        return {**steered, **overrides}
