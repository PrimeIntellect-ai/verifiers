"""The OpenAI Responses dialect (codex and friends).

Request parsing walks the `input` items, folding each run of assistant-side items (reasoning /
assistant message / function or custom tool call) into one typed assistant message; response
parsing reads the `output` items. Relay-only: the eval client forwards the program's bytes to a
`/responses` endpoint and this dialect parses a copy for the trace. Server-side statefulness
(`previous_response_id`) is not emulated — the endpoint owns it.
"""

import json
import re
from collections import deque

from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)
from pydantic import BaseModel, ConfigDict

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects.base import (
    OPENAI_REASONING_PREFIXES,
    Dialect,
    RawRequest,
    RequestFilter,
    StreamParser,
    append_user_notice,
    parse_sse_event,
    provider_domains,
    terminal_sse_payload,
)
from verifiers.v1.errors import model_error
from verifiers.v1.types import (
    AssistantMessage,
    ContentPart,
    FinishReason,
    ImageUrlContentPart,
    ImageUrlSource,
    MessageContent,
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

# The placeholder response a committed stream's keepalives carry until its turn is ready:
# schema-valid, so strictly validating clients accept the events that carry it.
_KEEPALIVE_RESPONSE = {
    "id": "resp_keepalive",
    "object": "response",
    "created_at": 0,
    "model": "",
    "status": "in_progress",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}

FINAL_EVENTS = ("response.completed", "response.incomplete", "response.failed")
_TERMINAL_MARKERS = tuple(event.encode() for event in FINAL_EVENTS)
# Sampling knobs the eval owns, in this format's shape (Responses uses `max_output_tokens`).
_SAMPLING_KEYS = frozenset({"temperature", "top_p", "max_output_tokens", "max_tokens"})
# Client tools return calls to the harness; every other type may execute at the provider.
_CLIENT_TOOL_TYPES = (
    "function",
    "custom",
    "local_shell",
    "apply_patch",
    "computer",
    "computer_use_preview",
)
_WEB_SEARCH_TOOL_TYPE = re.compile(r"web_search(?:_\d{4}_\d{2}_\d{2})?").fullmatch
_SAFE_INPUT_TYPES = (
    "input_text",
    "input_file",
    "input_image",
    "computer_screenshot",
    "output_text",
    "refusal",
    "computer_call",
    "function_call",
    "custom_tool_call",
    "reasoning",
    "compaction",
    "tool_search_call",
    "local_shell_call",
    "local_shell_call_output",
    "shell_call",
    "shell_call_output",
    "apply_patch_call",
    "apply_patch_call_output",
    "compaction_trigger",
)
TEXT_TOOL_OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output")
_NATIVE_CALL_TYPES = (
    "local_shell_call",
    "apply_patch_call",
    "shell_call",
    "computer_call",
)
_TOOL_OUTPUT_TYPES = (
    *TEXT_TOOL_OUTPUT_TYPES,
    *(f"{kind}_output" for kind in _NATIVE_CALL_TYPES),
)
BLANK_PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVR42mNk+M/wHwAF/gL+Xw4AAAAASUVORK5CYII="
)


class ProviderUsageInputTokensDetails(InputTokensDetails):
    """Permissive input token details: OpenAI-compatible providers may omit fields
    the pinned SDK declares required (e.g. ``cache_write_tokens``)."""

    cache_write_tokens: int | None = None
    cached_tokens: int | None = None


class ProviderUsageOutputTokensDetails(OutputTokensDetails):
    """Permissive output token details: providers may omit ``reasoning_tokens``."""

    reasoning_tokens: int | None = None


class ProviderUsage(ResponseUsage):
    """Responses usage with optional detail objects for OpenAI-compatible providers."""

    input_tokens_details: ProviderUsageInputTokensDetails | None = None
    output_tokens_details: ProviderUsageOutputTokensDetails | None = None


class OpenAIResponse(BaseModel):
    """Permissive parse-only view of a Responses object: `extra='allow'` keeps it a plain dict
    for the trace (read via `model_dump`), so a strict SDK model can't crash the rollout on a
    provider/SDK enum skew (e.g. a value the pinned `openai` rejects)."""

    model_config = ConfigDict(extra="allow")
    usage: ProviderUsage | None = None


def parse_content(content) -> str | list[ContentPart]:
    if isinstance(content, str):
        return content
    parts: list[ContentPart] = []
    for part in content or []:
        kind = part.get("type")
        if kind in ("input_text", "output_text"):
            parts.append(TextContentPart(text=part.get("text", "")))
        elif kind == "input_image":
            parts.append(
                ImageUrlContentPart(
                    image_url=ImageUrlSource(url=part.get("image_url", ""))
                )
            )
    return parts


def _encode_content(content: MessageContent) -> str | list[dict]:
    if isinstance(content, str):
        return content
    return [
        {"type": "input_text", "text": part.text}
        if isinstance(part, TextContentPart)
        else {"type": "input_image", "image_url": part.image_url.url}
        for part in content
    ]


def _rewrite_content(
    raw: str | list[dict] | None, old: MessageContent, new: MessageContent
) -> str | list[dict]:
    """Patch visible parts in place in the wire layout, retaining native attachments."""
    if not isinstance(raw, list) or not isinstance(old, list):
        return _encode_content(new)
    if (
        isinstance(new, list)
        and len(old) == len(new)
        and all(type(a) is type(b) for a, b in zip(old, new))
    ):
        updated = raw.copy()
        positions = (
            i
            for i, part in enumerate(raw)
            if part.get("type") in ("input_text", "output_text", "input_image")
        )
        for pos, before, after in zip(positions, old, new, strict=True):
            if before == after:
                continue
            original = raw[pos]
            if isinstance(after, TextContentPart):
                updated[pos] = {**original, "text": after.text}
            elif original.get("file_id"):
                raise ValueError(
                    "cannot change a file-backed image through an image URL"
                )
            else:
                updated[pos] = {**original, "image_url": after.image_url.url}
        return updated
    if raw != _encode_content(old):
        raise ValueError(
            "cannot change the layout of content with native Responses fields"
        )
    return _encode_content(new)


def _tool_result(item: dict) -> ToolMessage:
    kind = item["type"]
    output = item.get("output")
    name = None
    content: MessageContent
    if kind in TEXT_TOOL_OUTPUT_TYPES:
        content = (
            parse_content(output)
            if isinstance(output, (str, list))
            else json.dumps(output)
        )
    else:
        name = kind.removesuffix("_call_output")
        # Native shell chunks include exit status and stderr. Keep the full structured
        # result visible to hooks, including file-backed computer screenshots.
        if (
            kind == "computer_call_output"
            and isinstance(output, dict)
            and output.get("image_url")
        ):
            content = [
                ImageUrlContentPart(image_url=ImageUrlSource(url=output["image_url"]))
            ]
        elif isinstance(output, str):
            content = output
        else:
            content = json.dumps(output, sort_keys=True) if output is not None else ""
    return ToolMessage(
        tool_call_id=item.get("call_id") or item.get("id") or "",
        name=name,
        content=content,
    )


def _rewrite_output(
    item: dict, old: MessageContent, new: MessageContent
) -> str | list[dict] | dict:
    kind = item["type"]
    raw = item.get("output")
    if kind in TEXT_TOOL_OUTPUT_TYPES:
        return _rewrite_content(raw, old, new)
    if kind == "computer_call_output":
        if (
            isinstance(raw, dict)
            and raw.get("image_url")
            and not raw.get("file_id")
            and isinstance(new, list)
            and len(new) == 1
            and isinstance(new[0], ImageUrlContentPart)
        ):
            return {**raw, "image_url": new[0].image_url.url}
        raise ValueError("a computer result needs one screenshot with an image URL")
    if not isinstance(new, str):
        raise TypeError(f"{kind} requires text")
    if kind != "shell_call_output":
        return new
    return edited_shell_output(raw, new)


def edited_shell_output(raw: object, new: str) -> list[dict]:
    """Validate a Responses shell edit against its original output chunks."""
    edited = json.loads(new)
    if (
        not isinstance(edited, list)
        or not isinstance(raw, list)
        or len(edited) != len(raw)
    ):
        raise ValueError("a shell result must keep its output chunks")
    updated = []
    for original, replacement in zip(raw, edited):
        if not isinstance(replacement, dict) or not isinstance(original, dict):
            raise TypeError("expected a shell output chunk")
        fields = {
            key: value
            for key, value in replacement.items()
            if key in ("stdout", "stderr")
        }
        if not all(
            isinstance(value, str) for value in fields.values()
        ) or replacement != {**original, **fields}:
            raise ValueError("only shell stdout and stderr may change")
        updated.append({**original, **fields})
    return updated


class ResponsesRequestFilter(RequestFilter):
    def tool(self, tool, path: str) -> dict | None:
        if not isinstance(tool, dict):
            self.capabilities.append(path)
            return None
        kind = tool.get("type")
        if isinstance(kind, str) and _WEB_SEARCH_TOOL_TYPE(kind):
            filter_key = "blocked_domains" if self.policy.block else "allowed_domains"
            filters = tool.get("filters")
            if filters is None:
                filters = {}
            if isinstance(filters, dict):
                domains = provider_domains(self.policy, filters.get(filter_key))
                if domains and len(domains) <= 100:
                    return {**tool, "filters": {**filters, filter_key: domains}}
        if kind == "namespace":
            nested = self.tools(tool.get("tools"), f"{path}.tools")
            return {**tool, "tools": nested} if nested else None
        environment = tool.get("environment")
        if (
            kind in _CLIENT_TOOL_TYPES
            or kind == "tool_search"
            and tool.get("execution") == "client"
            or kind == "shell"
            and isinstance(environment, dict)
            and environment.get("type") == "local"
        ):
            return tool
        self.capabilities.append(f"{path}.type")
        return None

    def blocked_part(self, value: dict, path: str) -> str | None:
        kind = value.get("type")
        if kind in ("input_file", "input_image", "computer_screenshot"):
            if value.get("file_id"):
                return f"{path}.file_id"
            url_field = "file_url" if kind == "input_file" else "image_url"
            if kind != "input_file" or url_field in value:
                if self.blocked_url(value.get(url_field)):
                    return f"{path}.{url_field}"
                if (
                    kind == "input_file"
                    and value.get("file_data") is not None
                    and self.blocked_file_data(value["file_data"])
                ):
                    return f"{path}.file_data"
            elif self.blocked_file_data(value.get("file_data")):
                return f"{path}.file_data"

        if (
            kind == "reasoning"
            and value.get("id")
            and not value.get("encrypted_content")
        ):
            return f"{path}.id"
        if kind == "item_reference" or kind is None and set(value) == {"id"}:
            return f"{path}.id"

        if kind == "tool_search_call" and value.get("execution") != "client":
            return f"{path}.execution"
        if kind == "shell_call":
            environment = value.get("environment")
            if not (
                isinstance(environment, dict) and environment.get("type") == "local"
            ):
                return f"{path}.environment"
        if kind in ("additional_tools", "tool_search_output"):
            if kind == "tool_search_output" and value.get("execution") != "client":
                return f"{path}.execution"
            # Nested tool lists are atomic: report only their first omission.
            probe = ResponsesRequestFilter(self.policy)
            probe.tools(value.get("tools"), f"{path}.tools")
            return next(iter(probe.capabilities), None)

        if kind in ("computer_call_output", *TEXT_TOOL_OUTPUT_TYPES):
            return self.blocked(value.get("output"), f"{path}.output")
        if kind in (None, "message") and "role" in value and "content" in value:
            return self.blocked(value["content"], f"{path}.content")
        return None if kind in _SAFE_INPUT_TYPES else f"{path}.type"


def fold_assistant(items: list[dict] | None) -> AssistantMessage:
    """Assistant-side Responses items -> one typed assistant message."""
    content = ""
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    for item in items or []:
        kind = item.get("type")
        if kind == "reasoning":
            reasoning += [s.get("text", "") for s in item.get("summary") or []]
            reasoning += [c.get("text", "") for c in item.get("content") or []]
        elif kind in ("function_call", "custom_tool_call"):
            calls.append(
                ToolCall(
                    id=item.get("call_id", ""),
                    type="custom" if kind == "custom_tool_call" else "function",
                    name=item.get("name", ""),
                    namespace=item.get("namespace"),
                    arguments=item.get("arguments", item.get("input", "")),
                )
            )
        elif kind in _NATIVE_CALL_TYPES:
            action = item.get("actions") or item.get("action") or item.get("operation")
            calls.append(
                ToolCall(
                    id=item.get("call_id") or item.get("id") or "",
                    type="custom",
                    name=kind.removesuffix("_call"),
                    arguments=json.dumps(action, sort_keys=True),
                )
            )
        else:
            raw = item.get("content")
            content += (
                raw
                if isinstance(raw, str)
                else "".join(
                    p.get("text", "")
                    for p in raw or []
                    if p.get("type") in ("input_text", "output_text")
                )
            )
    return AssistantMessage(
        content=content or None,
        reasoning_content="\n".join(r for r in reasoning if r) or None,
        tool_calls=calls or None,
        provider_state=items,
    )


def response_from_wire(response: OpenAIResponse) -> Response:
    """An OpenAI Responses object -> a vf `Response` (its `output` items folded into one
    assistant message)."""
    # Copy the output snapshot without traversing echoed tools or request settings.
    data = response.model_dump(
        include={"id", "created_at", "model", "status", "error", "output"}
    )
    status = data.get("status")
    if status not in (None, "completed", "incomplete"):
        error = data.get("error") or {}
        code = error.get("code") if isinstance(error, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        detail = ": ".join(str(value) for value in (status, code, message) if value)
        status_code = (
            429
            if code in ("rate_limit_exceeded", "rate_limit_error")
            else 400
            if code in ("invalid_prompt", "context_length_exceeded")
            else 502
        )
        raise model_error(
            f"upstream Responses request did not complete: {detail}",
            status_code=status_code,
        )
    message = fold_assistant(data.get("output"))
    finish: FinishReason = (
        "length"
        if data.get("status") == "incomplete"
        else ("tool_calls" if message.tool_calls else "stop")
    )
    usage = None
    if response.usage:
        provider_usage = response.usage
        input_details = provider_usage.input_tokens_details
        output_details = provider_usage.output_tokens_details
        cached = input_details.cached_tokens if input_details else None
        # Responses input_tokens includes cache hits; vf keeps the buckets disjoint.
        usage = Usage(
            prompt_tokens=provider_usage.input_tokens - (cached or 0),
            completion_tokens=provider_usage.output_tokens,
            cached_input_tokens=cached,
            reasoning_tokens=output_details.reasoning_tokens
            if output_details
            else None,
            cost=getattr(provider_usage, "cost", None),
        )
    return Response(
        id=data.get("id", ""),
        created=data.get("created_at", 0),
        model=data.get("model", ""),
        message=message,
        finish_reason=finish,
        usage=usage,
    )


class ResponsesStreamParser(StreamParser):
    """Retain only the complete terminal response event and trailing DONE event."""

    def __init__(self) -> None:
        self.events: deque[bytes] = deque(maxlen=2)
        self.feed = self.events.append
        self.terminal_events: tuple[bytes, ...] | None = None

    def on_done(self) -> None:
        # Freeze the terminal tail before later relay chunks can evict it.
        self.terminal_events = tuple(self.events)

    def finish(self) -> Response:
        events = self.terminal_events or self.events
        for raw in reversed(events):
            event = parse_sse_event(raw)
            if event and event.get("type") in FINAL_EVENTS:
                response = response_from_wire(
                    OpenAIResponse.model_validate(event["response"])
                )
                response.raw = event["response"]
                return response
        raise ValueError("Responses stream ended without a terminal event")


class ResponsesDialect(Dialect[OpenAIResponse]):
    name = "responses"
    sampling_fields = frozenset(
        {
            "temperature",
            "top_p",
            "max_output_tokens",
            "max_tool_calls",
            "reasoning",
            "service_tier",
            "text",
            "tool_choice",
            "parallel_tool_calls",
            "top_logprobs",
            "truncation",
        }
    )
    routes = ("/v1/responses", "/responses")
    upstream_path = "/responses"
    response_type = OpenAIResponse

    def mediate_external_capabilities(
        self, body: RawRequest, policy: NetworkPolicyConfig
    ) -> tuple[RawRequest, list[str]]:
        mediated = body
        request_filter = ResponsesRequestFilter(policy)
        capabilities = request_filter.capabilities

        for field in ("previous_response_id", "conversation", "prompt", "plugins"):
            if mediated.pop(field, None) is not None:
                capabilities.append(field)

        raw_input = mediated.get("input")
        if isinstance(raw_input, list):
            safe_input = []
            for item_index, item in enumerate(raw_input):
                item_path = f"input[{item_index}]"
                if not isinstance(item, dict):
                    safe_input.append(item)
                    continue
                kind = item.get("type")
                if (
                    kind == "reasoning"
                    and not item.get("encrypted_content")
                    and isinstance(content := item.get("content"), list)
                    and content
                    and all(
                        isinstance(part, dict)
                        and part.get("type") == "reasoning_text"
                        and isinstance(part.get("text"), str)
                        for part in content
                    )
                    and any(part["text"] for part in content)
                ):
                    # Inline reasoning needs no provider-side history lookup.
                    item.pop("id", None)
                if kind in ("additional_tools", "tool_search_output"):
                    if blocked := request_filter.blocked(
                        {**item, "tools": []}, item_path
                    ):
                        capabilities.append(blocked)
                        continue
                    item["tools"] = request_filter.tools(
                        item.get("tools"), f"{item_path}.tools"
                    )
                    if kind == "tool_search_output" or item["tools"]:
                        safe_input.append(item)
                    continue
                content_field = None
                if kind in TEXT_TOOL_OUTPUT_TYPES:
                    content_field = "output"
                elif kind in (None, "message") and "content" in item:
                    content_field = "content"

                if content_field:
                    request_filter.content(
                        item, content_field, f"{item_path}.{content_field}"
                    )

                scan = {**item, content_field: []} if content_field else item
                blocked = request_filter.blocked(scan, item_path)
                if blocked is None:
                    safe_input.append(item)
                else:
                    capabilities.append(blocked)
                    if kind == "computer_call_output" and blocked.startswith(
                        f"{item_path}.output"
                    ):
                        item["output"] = {
                            "type": "computer_screenshot",
                            "image_url": BLANK_PNG,
                        }
                        safe_input.append(item)
            mediated["input"] = safe_input
        elif blocked := request_filter.blocked(raw_input, "input"):
            capabilities.append(blocked)
            mediated["input"] = []

        tools = request_filter.tools(mediated.get("tools"))
        if "tools" in mediated:
            mediated["tools"] = tools
            if not tools:
                mediated.pop("tool_choice", None)

        choice = mediated.get("tool_choice")
        valid_choice = choice is None or (
            isinstance(choice, str) and choice in ("none", "auto", "required")
        )
        if isinstance(choice, dict):
            kind = choice.get("type")
            valid_choice = any(
                tool.get("type") == kind
                and ("name" not in choice or tool.get("name") == choice["name"])
                for tool in tools
            )
            if kind == "allowed_tools":
                # Tool-choice validation reports the choice as one capability.
                choice_filter = ResponsesRequestFilter(policy)
                choice_tools = choice_filter.tools(
                    choice.get("tools"), "tool_choice.tools"
                )
                valid_choice = not choice_filter.capabilities
                mediated["tool_choice"] = {**choice, "tools": choice_tools}
        if not valid_choice:
            capabilities.append("tool_choice")
            mediated.pop("tool_choice")

        if not capabilities:
            return mediated, capabilities

        input_items = mediated.get("input")
        if not isinstance(input_items, list):
            input_items = (
                []
                if input_items is None
                else [{"role": "user", "content": input_items}]
            )
        append_user_notice(
            input_items,
            blocked_urls=request_filter.blocked_urls,
            text_type="input_text",
            message_type="message",
        )
        mediated["input"] = input_items
        return mediated, capabilities

    def is_terminal_event(self, chunk: bytes) -> bool:
        # A Responses client (e.g. codex) ends its turn on `response.completed`, before the
        # trailing `[DONE]`, so the turn-ending event is the final event, not the sentinel.
        return (
            terminal_sse_payload(chunk, _TERMINAL_MARKERS).get("type") in FINAL_EVENTS
        )

    def parse_sampling(self, body: RawRequest) -> SamplingConfig:
        settings = {k: v for k, v in body.items() if k in self.sampling_fields}
        # Lift `reasoning.effort` onto the typed knob; keep any other reasoning keys
        # (e.g. `summary`) as the wire sent them.
        if isinstance(reasoning := settings.get("reasoning"), dict):
            reasoning = dict(reasoning)
            if reasoning.get("effort"):
                settings["reasoning_effort"] = reasoning.pop("effort")
            if reasoning:
                settings["reasoning"] = reasoning
            else:
                settings.pop("reasoning")
        if "max_output_tokens" in settings:
            settings["max_tokens"] = settings.pop("max_output_tokens")
        return SamplingConfig.model_validate(settings)

    def parse_request(self, body: RawRequest) -> Request:
        prompt: Messages = []
        if instructions := body.get("instructions"):
            prompt.append(SystemMessage(content=instructions))
        raw = body.get("input")
        items = (
            [{"role": "user", "content": raw}] if isinstance(raw, str) else raw or []
        )
        run: list[dict] = []  # the current run of assistant-side items
        for item in items:
            role = item.get("role")
            assistant = (
                role == "assistant"
                or role is None
                and not (item.get("type") or "").endswith(("_output", "_response"))
            )
            if run and not assistant:
                prompt.append(fold_assistant(run))
                run = []
            if assistant:
                run.append(item)
            elif item.get("type") in _TOOL_OUTPUT_TYPES:
                prompt.append(_tool_result(item))
            elif item.get("role") in ("system", "developer"):
                prompt.append(SystemMessage(content=parse_content(item.get("content"))))
            else:
                prompt.append(UserMessage(content=parse_content(item.get("content"))))
        if run:
            prompt.append(fold_assistant(run))
        tools = []
        declarations = []
        for item in items:
            if item.get("type") in ("additional_tools", "tool_search_output"):
                declarations.extend(item.get("tools") or [])
        # Current declarations take precedence over definitions replayed in history.
        declarations.extend(body.get("tools") or [])
        for group in declarations:
            namespace = group["name"] if group.get("type") == "namespace" else None
            for tool in group["tools"] if namespace else [group]:
                if tool.get("type") == "mcp":
                    # Connection credentials belong in the native request, not the trace.
                    tool = {
                        key: value
                        for key, value in tool.items()
                        if key.lower() not in ("authorization", "headers")
                    }
                tools.append(
                    Tool.model_validate(
                        tool
                        | {
                            "name": tool.get("name")
                            or tool.get("server_label")
                            or tool.get("type"),
                            "namespace": namespace,
                            "description": tool.get("description") or "",
                            "parameters": tool.get("parameters") or {},
                        }
                    )
                )
        tools = list({(t.namespace, t.name, t.type): t for t in tools}.values())
        return Request(messages=prompt, tools=tools or None)

    def parse_response(self, response: OpenAIResponse) -> Response:
        return response_from_wire(response)

    def rewrite_request(self, body: dict, before: Request, after: Request) -> None:
        original = [
            m for m in before.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        rewritten = [
            m for m in after.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        items = body.get("input")
        if isinstance(items, str):
            if original != rewritten:
                content = _encode_content(rewritten[0].content)
                body["input"] = (
                    content
                    if isinstance(content, str)
                    else [{"role": "user", "content": content}]
                )
            return

        targets = []
        for item in items or []:
            role = item.get("role")
            kind = item.get("type") or ""
            assistant = role == "assistant" or (
                role is None and not kind.endswith(("_output", "_response"))
            )
            if assistant or role in ("system", "developer"):
                continue
            targets.append(item)
        # Validate every edit before changing the caller's request.
        updates = []
        for item, old, new in zip(targets, original, rewritten, strict=True):
            if old == new:
                continue
            if isinstance(new, ToolMessage):
                output = _rewrite_output(item, old.content, new.content)
                updates.append((item, "output", output))
            else:
                content = _rewrite_content(
                    item.get("content"), old.content, new.content
                )
                updates.append((item, "content", content))
        for item, key, replacement in updates:
            item[key] = replacement

    def rewrite_response(self, raw: dict, text: str) -> None:
        original = next(
            (
                item
                for item in raw.get("output") or []
                if isinstance(item, dict) and item.get("type") == "message"
            ),
            {},
        )
        raw["output"] = [
            {
                "type": "message",
                "id": original.get("id") or "msg_intercepted",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
        raw.update(status="completed", error=None, incomplete_details=None)
        raw.pop("required_action", None)
        if "output_text" in raw:
            raw["output_text"] = text

    def stream_keepalive(self, first: bool) -> bytes:
        # Codex's idle timer resets only on data events (it drops comments), and the OpenAI
        # SDK's stream helper rejects any event before `response.created`: open with a
        # placeholder `response.created`, then repeat `response.in_progress`. The turn's own
        # `response.created` follows and supersedes it; clients take the turn's id and final
        # state from its own events, and its sequence numbers restart at 0.
        kind = "response.created" if first else "response.in_progress"
        payload = {"type": kind, "sequence_number": 0, "response": _KEEPALIVE_RESPONSE}
        return f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode()

    def stream_error(self, error: dict, *, status_code: int | None = None) -> bytes:
        # `response.failed` is what Responses clients (codex) act on; the `error` key is what
        # the OpenAI SDK raises on.
        message = error["error"]["message"]
        failed = {
            **_KEEPALIVE_RESPONSE,
            "status": "failed",
            "error": {"code": "server_error", "message": message},
        }
        payload = {
            "type": "response.failed",
            "sequence_number": 0,
            "response": failed,
            **error,
        }
        return f"event: response.failed\ndata: {json.dumps(payload)}\n\n".encode()

    def stream_events(self, raw: dict) -> list[bytes]:
        item = raw["output"][0]
        part = item["content"][0]
        common = {"output_index": 0, "item_id": item["id"], "content_index": 0}
        logprobs = part.get("logprobs") or []
        head = {
            **raw,
            "status": "in_progress",
            "output": [],
            "completed_at": None,
        }
        events = [
            ("response.created", {"response": head}),
            (
                "response.output_item.added",
                {"output_index": 0, "item": {**item, "content": []}},
            ),
            (
                "response.content_part.added",
                {**common, "part": {**part, "text": ""}},
            ),
            # `logprobs` is required on both text events; carry the part's own.
            (
                "response.output_text.delta",
                {**common, "delta": part["text"], "logprobs": logprobs},
            ),
            (
                "response.output_text.done",
                {**common, "text": part["text"], "logprobs": logprobs},
            ),
            ("response.content_part.done", {**common, "part": part}),
            ("response.output_item.done", {"output_index": 0, "item": item}),
            ("response.completed", {"response": raw}),
        ]
        return [
            *(
                f"data: {json.dumps({'type': kind, 'sequence_number': i, **data})}\n\n".encode()
                for i, (kind, data) in enumerate(events)
            ),
            b"data: [DONE]\n\n",
        ]

    def stream_parser(self) -> StreamParser:
        return ResponsesStreamParser()

    def apply_overrides(
        self,
        body: RawRequest,
        model: str,
        sampling: SamplingConfig,
        *,
        authoritative: bool = True,
    ) -> RawRequest:
        # Preserve native fields except `model` + `sampling`, mapped to the Responses shape
        # (`max_tokens` -> `max_output_tokens`).
        s = sampling.model_dump(exclude_none=True)
        max_tokens = s.pop("max_tokens", None)
        reasoning_effort = s.pop("reasoning_effort", None)
        sampling_reasoning = s.pop("reasoning", None)
        name = model.rsplit("/", 1)[-1]
        reasoning_model = (
            authoritative
            and name.startswith(OPENAI_REASONING_PREFIXES)
            and "-chat" not in name
            and ("/" not in model or model.startswith("openai/"))
        )
        overrides: dict = {**s, "model": model}
        if reasoning_model:
            # Preserve opaque reasoning state so it can be replayed on the next turn.
            include = list(overrides.get("include") or body.get("include") or [])
            if "reasoning.encrypted_content" not in include:
                include.append("reasoning.encrypted_content")
            overrides["include"] = include
        if max_tokens is not None:
            overrides["max_output_tokens"] = max_tokens
        reasoning = {
            **({"summary": "auto"} if reasoning_model else {}),
            **dict(body.get("reasoning") or {}),
            **dict(sampling_reasoning or {}),
        }
        if reasoning_effort is not None:
            reasoning["effort"] = reasoning_effort
        if reasoning:
            overrides["reasoning"] = reasoning
        drop = (
            _SAMPLING_KEYS
            if authoritative
            else (
                {"max_tokens", "max_output_tokens"}
                if "max_output_tokens" in overrides
                else set()
            )
        )
        steered = {
            k: v for k, v in body.items() if k not in drop and k not in overrides
        }
        return {**steered, **overrides}
