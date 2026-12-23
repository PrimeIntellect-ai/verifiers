"""The Google Gemini `generateContent` dialect (Antigravity CLI, Pi, Kimi Code, Gemini CLI).

Request parsing maps `systemInstruction` + `contents` (`user` / `model` turns with `parts`)
onto typed messages; response parsing reads `candidates[0].content.parts` and `usageMetadata`.
Relay-only: the eval client forwards native JSON to
`/v1beta/models/{model}:generateContent` or `:streamGenerateContent?alt=sse` (auth is
`x-goog-api-key`) and this dialect parses a copy for the trace. `:countTokens` is relayed
as native JSON (an `aux_route`), never recorded.
"""

import json
import re
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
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
    terminal_sse_payload,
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

# Gemini generateContent finishReason -> vf finish_reason.
FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "CONTINUATION": "length",
}
# HTTP status <-> Google RPC status string.
RPC_STATUSES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    402: "RESOURCE_EXHAUSTED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    409: "ABORTED",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}
RPC_STATUS_CODES = {
    "INVALID_ARGUMENT": 400,
    "FAILED_PRECONDITION": 400,
    "UNAUTHENTICATED": 401,
    "PERMISSION_DENIED": 403,
    "NOT_FOUND": 404,
    "ABORTED": 409,
    "RESOURCE_EXHAUSTED": 429,
    "CANCELLED": 499,
    "INTERNAL": 500,
    "UNIMPLEMENTED": 501,
    "UNAVAILABLE": 503,
    "DEADLINE_EXCEEDED": 504,
}
_TERMINAL_FINISH_REASONS = (
    "STOP",
    "MAX_TOKENS",
    "CONTINUATION",
    "SAFETY",
    "RECITATION",
    "LANGUAGE",
    "OTHER",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "MALFORMED_FUNCTION_CALL",
    "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS",
    "MISSING_THOUGHT_SIGNATURE",
    "MALFORMED_RESPONSE",
)
_SAMPLING_CONFIG_KEYS = frozenset(
    {
        "temperature",
        "topP",
        "top_p",
        "maxOutputTokens",
        "max_output_tokens",
    }
)
_THINKING_MODE_KEYS = (
    "thinkingLevel",
    "thinking_level",
    "thinkingBudget",
    "thinking_budget",
)


def _alias_map(pairs: tuple[tuple[str, str], ...]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for camel, snake in pairs:
        aliases[camel] = snake
        aliases[snake] = camel
    return aliases


_GEN_CONFIG_ALIASES = _alias_map(
    (
        ("topP", "top_p"),
        ("topK", "top_k"),
        ("maxOutputTokens", "max_output_tokens"),
        ("candidateCount", "candidate_count"),
        ("stopSequences", "stop_sequences"),
        ("presencePenalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty"),
        ("responseMimeType", "response_mime_type"),
        ("responseSchema", "response_schema"),
        ("responseJsonSchema", "response_json_schema"),
        ("responseLogprobs", "response_logprobs"),
        ("responseModalities", "response_modalities"),
        ("mediaResolution", "media_resolution"),
        ("speechConfig", "speech_config"),
        ("imageConfig", "image_config"),
    )
)
_THINKING_CONFIG_ALIASES = _alias_map(
    (
        ("thinkingLevel", "thinking_level"),
        ("thinkingBudget", "thinking_budget"),
        ("includeThoughts", "include_thoughts"),
    )
)


def _update_aliased(
    target: dict[str, Any],
    overlay: Mapping[str, Any],
    aliases: Mapping[str, str],
) -> None:
    for key, value in overlay.items():
        if alias := aliases.get(key):
            target.pop(alias, None)
        target[key] = value


# Only `functionDeclarations` executes client-side; every other Tool field (googleSearch,
# urlContext, codeExecution, googleMaps, fileSearch, mcpServers, computerUse, ...) runs
# outside runtime egress controls.
_CLIENT_TOOL_FIELDS = frozenset({"functionDeclarations", "function_declarations"})
_SAFE_PART_KEYS = frozenset(
    {
        "text",
        "thought",
        "thoughtSignature",
        "thought_signature",
        "inlineData",
        "inline_data",
        "fileData",
        "file_data",
        "functionCall",
        "function_call",
        "functionResponse",
        "function_response",
        "videoMetadata",
        "video_metadata",
        "mediaResolution",
        "media_resolution",
    }
)
_MODEL_PATH_RE = re.compile(r"/models/(.+):[^/:]+$")


def _rpc_status(status_code: int) -> str:
    return RPC_STATUSES.get(
        status_code, "INTERNAL" if status_code >= 500 else "INVALID_ARGUMENT"
    )


def _get(mapping: Mapping[Any, Any], camel: str, snake: str, default: Any = None):
    if camel in mapping:
        return mapping[camel]
    return mapping.get(snake, default)


def _pop(mapping: dict[str, Any], camel: str, snake: str) -> Any:
    camel_value = mapping.pop(camel, None)
    snake_value = mapping.pop(snake, None)
    return camel_value if camel_value is not None else snake_value


def _strip_models_prefix(model: str) -> str:
    return model.removeprefix("models/")


class GeminiUsageMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    promptTokenCount: int | None = None
    cachedContentTokenCount: int | None = None
    candidatesTokenCount: int | None = None
    toolUsePromptTokenCount: int | None = None
    thoughtsTokenCount: int | None = None
    totalTokenCount: int | None = None
    cost: float | None = None


class GenerateContentResponse(BaseModel):
    """Permissive parse-only view of a Gemini `GenerateContentResponse`."""

    model_config = ConfigDict(extra="allow")

    candidates: list[dict[str, Any]] | None = None
    promptFeedback: dict[str, Any] | None = None
    usageMetadata: GeminiUsageMetadata | None = None
    modelVersion: str | None = None
    responseId: str | None = None


def parse_parts(parts: object) -> str | list[ContentPart]:
    """Gemini `parts` array (text + inlineData/fileData images) -> typed content parts."""
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ""
    if (
        len(parts) == 1
        and isinstance(parts[0], dict)
        and "text" in parts[0]
        and not parts[0].get("thought")
    ):
        text = parts[0].get("text", "")
        return text if isinstance(text, str) else ""
    parsed: list[ContentPart] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "text" in part and not part.get("thought"):
            text = part.get("text", "")
            parsed.append(TextContentPart(text=text if isinstance(text, str) else ""))
        elif inline := _get(part, "inlineData", "inline_data"):
            if isinstance(inline, dict):
                mime = _get(inline, "mimeType", "mime_type", "")
                data = inline.get("data", "")
                if str(mime).startswith("image/"):
                    parsed.append(
                        ImageUrlContentPart(
                            image_url=ImageUrlSource(url=f"data:{mime};base64,{data}")
                        )
                    )
        elif file_data := _get(part, "fileData", "file_data"):
            if isinstance(file_data, dict):
                uri = _get(file_data, "fileUri", "file_uri", "")
                mime = _get(file_data, "mimeType", "mime_type", "")
                if uri and (not mime or str(mime).startswith("image/")):
                    parsed.append(
                        ImageUrlContentPart(image_url=ImageUrlSource(url=str(uri)))
                    )
    if len(parsed) == 1 and isinstance(parsed[0], TextContentPart):
        return parsed[0].text
    return parsed


def parts_to_wire(content: str | list[ContentPart]) -> list[dict[str, Any]]:
    """Typed text/image content -> Gemini `parts` list."""
    if isinstance(content, str):
        return [{"text": content}]
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, TextContentPart):
            parts.append({"text": part.text})
            continue
        metadata, separator, data = part.image_url.url.partition(",")
        if separator and metadata.startswith("data:") and metadata.endswith(";base64"):
            parts.append(
                {
                    "inlineData": {
                        "mimeType": metadata[5:-7],
                        "data": data,
                    }
                }
            )
        else:
            parts.append({"fileData": {"fileUri": part.image_url.url}})
    return parts


def _parse_function_response(fn_resp: dict[str, Any]) -> str | list[ContentPart]:
    """Decode a Gemini `functionResponse` payload (+ optional multimodal `parts`)."""
    response = fn_resp.get("response")
    text: str | None = None
    if isinstance(response, dict):
        if len(response) == 1:
            sole = next(iter(response.values()))
            text = sole if isinstance(sole, str) else json.dumps(response)
        elif set(response) == {"name", "content"} and isinstance(
            response["content"], str
        ):
            text = response["content"]
        else:
            text = json.dumps(response)
    elif isinstance(response, str):
        text = response
    elif response is not None:
        text = json.dumps(response)

    nested_parts = fn_resp.get("parts")
    if isinstance(nested_parts, list) and nested_parts:
        media: list[ContentPart] = []
        if text:
            media.append(TextContentPart(text=text))
        parsed_nested = parse_parts(nested_parts)
        if isinstance(parsed_nested, str):
            if parsed_nested:
                media.append(TextContentPart(text=parsed_nested))
        else:
            media.extend(parsed_nested)
        return media
    return text or ""


def _rewrite_function_response(
    fn_resp: dict[str, Any], content: str | list[ContentPart]
) -> None:
    if isinstance(content, str):
        fn_resp["response"] = {"output": content}
        fn_resp.pop("parts", None)
        return
    texts = [p.text for p in content if isinstance(p, TextContentPart)]
    media = parts_to_wire([p for p in content if not isinstance(p, TextContentPart)])
    fn_resp["response"] = {"output": "\n".join(texts)}
    if media:
        fn_resp["parts"] = media
    else:
        fn_resp.pop("parts", None)


def _fold_model_parts(parts: list[dict[str, Any]] | None) -> AssistantMessage:
    """Gemini `model` turn parts -> one typed `AssistantMessage`."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    state: list[dict[str, Any]] = []
    for index, part in enumerate(parts or []):
        if not isinstance(part, dict):
            continue
        thought_sig = _get(part, "thoughtSignature", "thought_signature")
        if part.get("thought"):
            if text := part.get("text"):
                reasoning.append(text)
            state.append(part)
            continue
        if "text" in part:
            content.append(part.get("text") or "")
            if thought_sig is not None:
                state.append({"thoughtSignature": thought_sig})
            continue
        if fn_call := _get(part, "functionCall", "function_call"):
            if isinstance(fn_call, dict):
                call_id = fn_call.get("id") or f"{fn_call.get('name', 'call')}_{index}"
                calls.append(
                    ToolCall(
                        id=str(call_id),
                        name=str(fn_call.get("name") or ""),
                        arguments=json.dumps(fn_call.get("args") or {}),
                    )
                )
            if thought_sig is not None:
                state.append(part)
            continue
        state.append(part)
    return AssistantMessage(
        content="".join(content) or None,
        reasoning_content="".join(reasoning) or None,
        tool_calls=calls or None,
        provider_state=state or None,
    )


def parse_messages(body: dict[str, Any]) -> Messages:
    """`systemInstruction` + `contents` -> typed vf messages."""
    prompt: Messages = []
    system = _get(body, "systemInstruction", "system_instruction")
    if isinstance(system, dict):
        sys_content = parse_parts(system.get("parts"))
        if sys_content:
            prompt.append(SystemMessage(content=sys_content))
    elif isinstance(system, str) and system:
        prompt.append(SystemMessage(content=system))

    # Responses without an id match outstanding calls of the same name in order.
    pending_ids: dict[str, deque[str]] = defaultdict(deque)
    for content_obj in body.get("contents") or []:
        if not isinstance(content_obj, dict):
            continue
        role = content_obj.get("role") or "user"
        parts = content_obj.get("parts") or []
        if role == "model":
            msg = _fold_model_parts(parts)
            for call in msg.tool_calls or []:
                pending_ids[call.name].append(call.id)
            prompt.append(msg)
            continue

        rest: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            fn_resp = _get(part, "functionResponse", "function_response")
            if isinstance(fn_resp, dict):
                name = fn_resp.get("name")
                call_id = fn_resp.get("id")
                if isinstance(name, str) and pending_ids.get(name):
                    if call_id:
                        call_id_str = str(call_id)
                        if call_id_str in pending_ids[name]:
                            pending_ids[name].remove(call_id_str)
                    else:
                        call_id = pending_ids[name].popleft()
                prompt.append(
                    ToolMessage(
                        tool_call_id=str(call_id or ""),
                        name=name if isinstance(name, str) else None,
                        content=_parse_function_response(fn_resp),
                    )
                )
            else:
                rest.append(part)
        if rest:
            prompt.append(UserMessage(content=parse_parts(rest)))
    return prompt


def _append_generate_content_notice(
    contents: list, *, blocked_urls: list[str]
) -> list[dict[str, Any]]:
    notice = CAPABILITY_NOTICE
    if blocked_urls:
        notice += "\nBlocked URLs: " + ", ".join(
            json.dumps(url) for url in dict.fromkeys(blocked_urls)
        )
        notice += "\nCircumventing this block is forbidden."
    part = {"text": notice}
    for item in contents:
        if not isinstance(item, dict) or item.get("role", "user") != "user":
            continue
        parts = item.get("parts")
        if isinstance(parts, list):
            item["parts"] = [*parts, part]
        else:
            item["parts"] = [part]
        return contents
    contents.append({"role": "user", "parts": [part]})
    return contents


class GeminiGenerateContentRequestFilter(RequestFilter):
    def tool(self, value, path: str) -> dict | None:
        if not isinstance(value, dict):
            self.capabilities.append(path)
            return None
        kept = {}
        for key, item in value.items():
            if key in _CLIENT_TOOL_FIELDS:
                kept[key] = item
            else:
                self.capabilities.append(f"{path}.{key}")
        return kept or None

    def blocked_part(self, value: dict, path: str) -> str | None:
        unknown = [key for key in value if key not in _SAFE_PART_KEYS]
        if unknown:
            return f"{path}.{unknown[0]}"
        for key in ("fileData", "file_data"):
            if key not in value or value[key] is None:
                continue
            file_data = value[key]
            if not isinstance(file_data, dict):
                return f"{path}.fileData"
            uris = [
                file_data[uri_key]
                for uri_key in ("fileUri", "file_uri")
                if uri_key in file_data and file_data[uri_key] is not None
            ]
            if not uris or any(self.blocked_url(uri) for uri in uris):
                return f"{path}.fileData.fileUri"
        for key in ("functionResponse", "function_response"):
            fn_resp = value.get(key)
            if (
                isinstance(fn_resp, dict)
                and isinstance(fn_resp.get("parts"), list)
                and (
                    blocked := self.blocked(
                        fn_resp["parts"], f"{path}.functionResponse.parts"
                    )
                )
            ):
                return blocked
        return None


def response_from_wire(resp: GenerateContentResponse) -> Response:
    """A Gemini `GenerateContentResponse` -> a vf `Response`."""
    candidates = resp.candidates or []
    if not candidates:
        feedback = resp.promptFeedback or {}
        reason = _get(feedback, "blockReason", "block_reason")
        if reason:
            raise model_error(
                f"upstream generateContent blocked prompt: {reason}",
                status_code=400,
            )
        message = AssistantMessage()
        finish: FinishReason = None
    else:
        candidate = candidates[0]
        content_obj = candidate.get("content") or {}
        parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
        message = _fold_model_parts(parts)
        raw_finish = _get(candidate, "finishReason", "finish_reason")
        if raw_finish == "STOP" and message.tool_calls:
            finish = "tool_calls"
        else:
            finish = FINISH_REASONS.get(str(raw_finish or ""))
            if finish is None and message.tool_calls and not raw_finish:
                finish = "tool_calls"

    usage = None
    if resp.usageMetadata is not None:
        u = resp.usageMetadata
        total_in = (u.promptTokenCount or 0) + (u.toolUsePromptTokenCount or 0)
        cached = u.cachedContentTokenCount
        thoughts = u.thoughtsTokenCount
        # generateContent reports promptTokenCount inclusive of cachedContentTokenCount
        # and candidatesTokenCount exclusive of thoughtsTokenCount.
        completion = (u.candidatesTokenCount or 0) + (thoughts or 0)
        usage = Usage(
            prompt_tokens=max(0, total_in - (cached or 0)),
            completion_tokens=completion,
            cached_input_tokens=cached,
            reasoning_tokens=thoughts,
            cost=u.cost,
        )
    return Response(
        id=resp.responseId or "",
        created=0,
        model=resp.modelVersion or "",
        message=message,
        finish_reason=finish,
        usage=usage,
    )


@dataclass
class GeminiGenerateContentStreamParser(StreamParser):
    """Incrementally assemble `streamGenerateContent?alt=sse` response chunks."""

    parts: list[dict[str, Any]] = field(default_factory=list)
    saw_candidate: bool = False
    finish_reason: str | None = None
    prompt_feedback: dict[str, Any] | None = None
    usage_metadata: dict[str, Any] | None = None
    model_version: str = ""
    response_id: str = ""
    candidate_extra: dict[str, Any] = field(default_factory=dict)

    def feed(self, raw: bytes) -> None:
        chunk = parse_sse_event(raw)
        if chunk is None:
            return
        if error := chunk.get("error"):
            code = error.get("code") if isinstance(error, dict) else None
            rpc_status = error.get("status") if isinstance(error, dict) else None
            status = (
                code
                if isinstance(code, int)
                else RPC_STATUS_CODES.get(str(rpc_status or ""), 502)
            )
            raise ProviderError(json.dumps(chunk), status_code=status)
        if resp_id := chunk.get("responseId"):
            self.response_id = self.response_id or str(resp_id)
        if model := chunk.get("modelVersion"):
            self.model_version = str(model)
        if feedback := chunk.get("promptFeedback"):
            self.prompt_feedback = feedback
        if usage := chunk.get("usageMetadata"):
            self.usage_metadata = usage
        candidates = chunk.get("candidates") or []
        if not candidates:
            return
        self.saw_candidate = True
        candidate = candidates[0]
        if finish := candidate.get("finishReason"):
            self.finish_reason = str(finish)
        for key in ("index", "safetyRatings", "groundingMetadata", "continuationToken"):
            if key in candidate:
                self.candidate_extra[key] = candidate[key]
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            self._append_part(part)

    def _append_part(self, part: dict[str, Any]) -> None:
        # Merge adjacent plain text or thought text deltas while preserving
        # thoughtSignature transitions and discrete functionCall parts.
        if (
            "text" in part
            and len(part) <= 3
            and self.parts
            and "text" in self.parts[-1]
            and bool(self.parts[-1].get("thought")) == bool(part.get("thought"))
            and "functionCall" not in self.parts[-1]
            and "functionCall" not in part
        ):
            prev = self.parts[-1]
            prev_sig = _get(prev, "thoughtSignature", "thought_signature")
            part_sig = _get(part, "thoughtSignature", "thought_signature")
            if prev_sig is None or part_sig is None or prev_sig == part_sig:
                prev["text"] = f"{prev.get('text', '')}{part.get('text', '')}"
                if part_sig is not None:
                    prev["thoughtSignature"] = part_sig
                return
        self.parts.append(dict(part))

    def finish(self) -> Response:
        if self.saw_candidate:
            candidate: dict[str, Any] = {
                **self.candidate_extra,
                "content": {"role": "model", "parts": self.parts},
            }
            if self.finish_reason is not None:
                candidate["finishReason"] = self.finish_reason
            candidates: list[dict[str, Any]] = [candidate]
        else:
            candidates = []
        raw: dict[str, Any] = {"candidates": candidates}
        if self.prompt_feedback is not None:
            raw["promptFeedback"] = self.prompt_feedback
        if self.usage_metadata is not None:
            raw["usageMetadata"] = self.usage_metadata
        if self.model_version:
            raw["modelVersion"] = self.model_version
        if self.response_id:
            raw["responseId"] = self.response_id
        response = response_from_wire(GenerateContentResponse.model_validate(raw))
        response.raw = raw
        return response


class GeminiGenerateContentDialect(Dialect[GenerateContentResponse]):
    name = "gemini_generate_content"
    sampling_fields = frozenset(
        {
            "temperature",
            "topP",
            "top_p",
            "topK",
            "top_k",
            "maxOutputTokens",
            "max_output_tokens",
            "candidateCount",
            "candidate_count",
            "stopSequences",
            "stop_sequences",
            "seed",
            "presencePenalty",
            "presence_penalty",
            "frequencyPenalty",
            "frequency_penalty",
            "responseMimeType",
            "response_mime_type",
            "responseSchema",
            "response_schema",
            "responseJsonSchema",
            "response_json_schema",
            "thinkingConfig",
            "thinking_config",
            "generationConfig",
            "generation_config",
            "toolConfig",
            "tool_config",
        }
    )
    routes = (
        "/v1beta/models/{model:.+}:generateContent",
        "/v1beta/models/{model:.+}:streamGenerateContent",
        "/v1/models/{model:.+}:generateContent",
        "/v1/models/{model:.+}:streamGenerateContent",
        "/v1/v1beta/models/{model:.+}:generateContent",
        "/v1/v1beta/models/{model:.+}:streamGenerateContent",
        "/models/{model:.+}:generateContent",
        "/models/{model:.+}:streamGenerateContent",
    )
    aux_routes = (
        "/v1beta/models/{model:.+}:countTokens",
        "/v1/models/{model:.+}:countTokens",
        "/v1/v1beta/models/{model:.+}:countTokens",
        "/models/{model:.+}:countTokens",
    )
    upstream_path = "/v1beta/models/{model}:generateContent"
    response_type = GenerateContentResponse

    def auth_headers(self, api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def secret(self, headers: Mapping[str, str]) -> str:
        return headers.get("x-goog-api-key") or super().secret(headers)

    def request_model(self, request: Any, body: RawRequest) -> str | None:
        match_info = getattr(request, "match_info", None)
        if match_info and (model := match_info.get("model")):
            return _strip_models_prefix(str(model))
        path = getattr(request, "path", "")
        if match := _MODEL_PATH_RE.search(str(path)):
            return _strip_models_prefix(match.group(1))
        return super().request_model(request, body)

    def streaming(self, body: RawRequest, path: str = "") -> bool:
        return ":streamGenerateContent" in path or bool(body.get("stream"))

    def resolve_upstream_path(
        self, model: str, *, streaming: bool = False, route: str | None = None
    ) -> str:
        name = _strip_models_prefix(model)
        if route is not None:
            action = route.rsplit(":", 1)[-1]
            return f"/v1beta/models/{name}:{action}"
        if streaming:
            return f"/v1beta/models/{name}:streamGenerateContent?alt=sse"
        return f"/v1beta/models/{name}:generateContent"

    def prepare_upstream_body(self, body: RawRequest) -> RawRequest:
        # `model` rides in the URL path for generateContent; Google rejects unknown top-level
        # fields like `model` in the JSON body.
        if "model" not in body:
            return body
        return {k: v for k, v in body.items() if k != "model"}

    def is_terminal_event(self, chunk: bytes) -> bool:
        event = terminal_sse_payload(chunk, (b"finishReason", b"blockReason"))
        feedback = event.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            return True
        candidates = event.get("candidates")
        return isinstance(candidates, list) and any(
            isinstance(candidate, dict)
            and candidate.get("finishReason") in _TERMINAL_FINISH_REASONS
            for candidate in candidates
        )

    def error_body(self, message: str, *, status_code: int = 400) -> dict:
        return {
            "error": {
                "code": status_code,
                "message": message,
                "status": _rpc_status(status_code),
            }
        }

    def stream_keepalive(self, first: bool) -> bytes:
        # go-genai (Antigravity CLI) splits SSE on `\n` with `bytes.Cut(line, ":")` and
        # ignores blank/comment lines only when terminated with `\n\n`, whereas a lone
        # comment line without `\n\n` or a bare `\n` can trip its chunk parser.
        return b": keepalive\n\n"

    def stream_error(self, error: dict, *, status_code: int | None = None) -> bytes:
        detail = dict(error.get("error") or {})
        if status_code is not None:
            detail["code"] = status_code
            detail["status"] = _rpc_status(status_code)
        return b"data: " + json.dumps({"error": detail}).encode() + b"\n\n"

    def mediate_external_capabilities(
        self, body: RawRequest, policy: NetworkPolicyConfig
    ) -> tuple[RawRequest, list[str]]:
        mediated = body
        request_filter = GeminiGenerateContentRequestFilter(policy)
        capabilities = request_filter.capabilities

        for key in ("cachedContent", "cached_content"):
            if mediated.pop(key, None) is not None:
                capabilities.append(key)

        for sys_key in ("systemInstruction", "system_instruction"):
            system = mediated.get(sys_key)
            if isinstance(system, dict) and isinstance(system.get("parts"), list):
                request_filter.content(system, "parts", f"{sys_key}.parts")

        for idx, item in enumerate(mediated.get("contents") or []):
            if isinstance(item, dict) and isinstance(item.get("parts"), list):
                request_filter.content(item, "parts", f"contents[{idx}].parts")

        tools = request_filter.tools(mediated.get("tools"))
        if "tools" in mediated:
            mediated["tools"] = tools

        allowed_names = {
            decl.get("name")
            for tool in tools
            for decl in (
                _get(tool, "functionDeclarations", "function_declarations") or []
            )
            if isinstance(decl, dict) and decl.get("name")
        }
        for cfg_key in ("toolConfig", "tool_config"):
            tool_cfg = mediated.get(cfg_key)
            if not isinstance(tool_cfg, dict):
                continue
            for fc_key in ("functionCallingConfig", "function_calling_config"):
                fc = tool_cfg.get(fc_key)
                if not isinstance(fc, dict):
                    continue
                mode = str(fc.get("mode") or "AUTO").upper()
                names = _get(fc, "allowedFunctionNames", "allowed_function_names")
                valid = mode == "NONE" or (
                    bool(allowed_names)
                    and (
                        names is None
                        or (
                            isinstance(names, list)
                            and all(name in allowed_names for name in names)
                        )
                    )
                )
                if not valid:
                    capabilities.append(f"{cfg_key}.{fc_key}")
                    tool_cfg.pop(fc_key, None)

        if capabilities:
            mediated["contents"] = _append_generate_content_notice(
                mediated.setdefault("contents", []),
                blocked_urls=request_filter.blocked_urls,
            )
        return mediated, capabilities

    def parse_request(self, body: RawRequest) -> Request:
        native_tools = body.get("tools") or []
        if not isinstance(native_tools, list) or any(
            not isinstance(tool, dict) for tool in native_tools
        ):
            raise ValueError("tools must be an array of objects")
        tools: list[Tool] = []
        for entry in native_tools:
            decls = _get(entry, "functionDeclarations", "function_declarations")
            if isinstance(decls, list):
                for decl in decls:
                    if not isinstance(decl, dict):
                        continue
                    params = (
                        _get(decl, "parametersJsonSchema", "parameters_json_schema")
                        or decl.get("parameters")
                        or {}
                    )
                    tools.append(
                        Tool.model_validate(
                            decl
                            | {
                                "type": "function",
                                "name": decl.get("name") or "function",
                                "description": decl.get("description") or "",
                                "parameters": params
                                if isinstance(params, dict)
                                else {},
                            }
                        )
                    )
            for key, value in entry.items():
                if key in _CLIENT_TOOL_FIELDS:
                    continue
                extra = dict(value) if isinstance(value, dict) else {}
                if key in ("mcpServers", "mcp_servers"):
                    extra = {
                        k: v
                        for k, v in extra.items()
                        if k.lower() not in ("authorization", "headers")
                    }
                tools.append(
                    Tool.model_validate(
                        extra | {"type": key, "name": extra.get("name") or key}
                    )
                )
        return Request(messages=parse_messages(body), tools=tools or None)

    def parse_sampling(self, body: RawRequest) -> SamplingConfig:
        settings: dict[str, Any] = {}
        gen_cfg = _get(body, "generationConfig", "generation_config")
        if isinstance(gen_cfg, dict):
            for key, value in gen_cfg.items():
                if key in ("maxOutputTokens", "max_output_tokens"):
                    settings["max_tokens"] = value
                elif key in ("topP", "top_p"):
                    settings["top_p"] = value
                elif key in ("topK", "top_k"):
                    settings["top_k"] = value
                elif key in ("stopSequences", "stop_sequences"):
                    settings["stop_sequences"] = value
                elif key in ("thinkingConfig", "thinking_config") and isinstance(
                    value, dict
                ):
                    tc = dict(value)
                    level = tc.pop("thinkingLevel", None) or tc.pop(
                        "thinking_level", None
                    )
                    if isinstance(level, str) and level:
                        settings["reasoning_effort"] = level.lower()
                    if tc:
                        settings["thinkingConfig"] = tc
                else:
                    settings[key] = value
        if (tool_cfg := _get(body, "toolConfig", "tool_config")) is not None:
            settings["toolConfig"] = tool_cfg
        return SamplingConfig.model_validate(settings)

    def parse_response(self, response: GenerateContentResponse) -> Response:
        return response_from_wire(response)

    def rewrite_request(self, body: dict, before: Request, after: Request) -> None:
        original = [
            m for m in before.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        rewritten = [
            m for m in after.messages if isinstance(m, (UserMessage, ToolMessage))
        ]
        targets: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
        for native in body.get("contents") or []:
            if not isinstance(native, dict) or native.get("role") == "model":
                continue
            parts = native.get("parts") or []
            fn_parts = [
                p
                for p in parts
                if isinstance(p, dict)
                and isinstance(_get(p, "functionResponse", "function_response"), dict)
            ]
            targets.extend((native, part) for part in fn_parts)
            if any(
                isinstance(p, dict)
                and not isinstance(
                    _get(p, "functionResponse", "function_response"), dict
                )
                for p in parts
            ):
                targets.append((native, None))

        for (native, fn_part), old, new in zip(
            targets, original, rewritten, strict=True
        ):
            if old == new:
                continue
            if fn_part is not None:
                fn_resp = _get(fn_part, "functionResponse", "function_response")
                assert isinstance(fn_resp, dict)
                _rewrite_function_response(fn_resp, new.content)
                continue
            replacement = parts_to_wire(new.content)
            updated = []
            inserted = False
            for current in native.get("parts") or []:
                if isinstance(current, dict) and isinstance(
                    _get(current, "functionResponse", "function_response"), dict
                ):
                    updated.append(current)
                elif not inserted:
                    updated.extend(replacement)
                    inserted = True
            native["parts"] = updated

    def rewrite_response(self, raw: dict, text: str) -> None:
        raw["candidates"] = [
            {
                "index": 0,
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ]
        raw.pop("promptFeedback", None)

    def stream_events(self, raw: dict) -> list[bytes]:
        return [b"data: " + json.dumps(raw).encode() + b"\n\n"]

    def stream_parser(self) -> StreamParser:
        return GeminiGenerateContentStreamParser()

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
        top_k = s.pop("top_k", None)
        stop_sequences = s.pop("stop_sequences", None)
        sampling_gen_config = _pop(s, "generationConfig", "generation_config")
        sampling_thinking = _pop(s, "thinkingConfig", "thinking_config")
        tool_config = _pop(s, "toolConfig", "tool_config")

        gen_config = dict(_get(body, "generationConfig", "generation_config") or {})
        thinking = dict(_get(gen_config, "thinkingConfig", "thinking_config") or {})
        if authoritative:
            for key in _SAMPLING_CONFIG_KEYS:
                gen_config.pop(key, None)
            for key in _THINKING_MODE_KEYS:
                thinking.pop(key, None)

        def merge_thinking(overlay: dict[str, Any]) -> None:
            if any(key in overlay for key in _THINKING_MODE_KEYS):
                for key in _THINKING_MODE_KEYS:
                    thinking.pop(key, None)
            _update_aliased(thinking, overlay, _THINKING_CONFIG_ALIASES)

        if isinstance(sampling_gen_config, dict):
            sampling_nested_thinking = _get(
                sampling_gen_config, "thinkingConfig", "thinking_config"
            )
            _update_aliased(
                gen_config,
                {
                    k: v
                    for k, v in sampling_gen_config.items()
                    if k not in ("thinkingConfig", "thinking_config")
                },
                _GEN_CONFIG_ALIASES,
            )
            if isinstance(sampling_nested_thinking, dict):
                merge_thinking(sampling_nested_thinking)
        _update_aliased(gen_config, s, _GEN_CONFIG_ALIASES)
        if temperature is not None:
            gen_config["temperature"] = temperature
        if top_p is not None:
            gen_config.pop("top_p", None)
            gen_config["topP"] = top_p
        if top_k is not None:
            gen_config.pop("top_k", None)
            gen_config["topK"] = top_k
        if stop_sequences is not None:
            gen_config.pop("stop_sequences", None)
            gen_config["stopSequences"] = stop_sequences
        if max_tokens is not None:
            gen_config.pop("max_output_tokens", None)
            gen_config["maxOutputTokens"] = max_tokens

        if isinstance(sampling_thinking, dict):
            merge_thinking(sampling_thinking)
        if reasoning_effort is not None and reasoning_effort.lower() != "none":
            merge_thinking({"thinkingLevel": reasoning_effort.upper()})
        if thinking:
            gen_config.pop("thinking_config", None)
            gen_config["thinkingConfig"] = thinking
        elif authoritative:
            gen_config.pop("thinkingConfig", None)
            gen_config.pop("thinking_config", None)

        overrides: dict[str, Any] = {"model": model}
        if gen_config:
            overrides["generationConfig"] = gen_config
        if tool_config is not None:
            overrides["toolConfig"] = tool_config

        drop = {"generationConfig", "generation_config"}
        if tool_config is not None:
            drop |= {"toolConfig", "tool_config"}
        steered = {
            k: v for k, v in body.items() if k not in drop and k not in overrides
        }
        return {**steered, **overrides}
