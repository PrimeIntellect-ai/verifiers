"""Chat Completions deltas shared by the evaluator and the standalone chat program."""

import time
from io import StringIO

CLIENT_TOOL_TYPES = ("function", "custom")


def _merge(fields: dict, delta: dict) -> None:
    """Buffer text, extend lists and recurse into provider-specific objects in linear time."""
    for key, value in delta.items():
        current = fields.get(key)
        if isinstance(value, str):
            if not isinstance(current, StringIO):
                fields[key] = StringIO()
                if isinstance(current, str):
                    fields[key].write(current)
                current = fields[key]
            current.write(value)
        elif isinstance(value, dict):
            if not isinstance(current, dict):
                current = fields[key] = {}
            _merge(current, value)
        elif isinstance(value, list):
            if not isinstance(current, list):
                current = fields[key] = []
            current.extend(value)
        elif value is not None:
            fields[key] = value


def _build(fields: dict) -> dict:
    result = fields.copy()
    for key, value in fields.items():
        if isinstance(value, StringIO):
            result[key] = value.getvalue()
        elif isinstance(value, dict):
            result[key] = _build(value)
    return result


class ChatMessage:
    def __init__(self) -> None:
        self.fields: dict = {"role": "assistant", "content": None}
        self.tools: dict[int, dict] = {}
        self.details: list[dict] = []

    def add(self, delta: dict, *, trace: bool = False) -> None:
        delta = delta.copy()
        role = delta.pop("role", None)
        if role and not trace:
            self.fields["role"] = role
        for detail in delta.pop("reasoning_details", None) or ():
            self._reasoning(detail)
        for tool in delta.pop("tool_calls", None) or ():
            parts = tool.copy()
            slot = self.tools.setdefault(parts.pop("index", 0), {})
            # A provider may repeat the full ID on every token. The SDK also
            # accepts fragmented IDs, which the chat program joins.
            if call_id := parts.pop("id", None):
                if trace or "id" not in slot:
                    slot["id"] = call_id
                else:
                    existing_id = slot["id"]
                    if isinstance(existing_id, StringIO):
                        existing_id = existing_id.getvalue()
                    if call_id != existing_id:
                        _merge(slot, {"id": call_id})
            kind = parts.pop("type", None) or next(
                (k for k in CLIENT_TOOL_TYPES if parts.get(k) is not None),
                slot.get("type"),
            )
            if kind in CLIENT_TOOL_TYPES:
                slot["type"] = kind
                native = parts[kind] = (parts.get(kind) or {}).copy()
                if namespace := native.pop("namespace", None):
                    slot.setdefault(kind, {})["namespace"] = namespace
            if trace:
                if kind not in CLIENT_TOOL_TYPES:
                    continue
                field = "input" if kind == "custom" else "arguments"
                parts = {kind: {key: parts[kind].get(key) for key in ("name", field)}}
            _merge(slot, parts)
        if trace:
            keys = ("content", "refusal", "reasoning_content", "reasoning")
            delta = {key: delta[key] for key in keys if key in delta}
        _merge(self.fields, delta)

    def _reasoning(self, detail: dict) -> None:
        previous = self.details[-1] if self.details else {}
        kind = detail.get("type")
        field = {"reasoning.summary": "summary", "reasoning.text": "text"}.get(kind)
        identity = ("id", "index", "format")
        if (
            not field
            or kind != previous.get("type")
            or any(
                previous.get(key) is not None
                and detail.get(key) is not None
                and previous[key] != detail[key]
                for key in identity
            )
        ):
            self.details.append(detail.copy())
            return
        _merge(previous, {field: detail.get(field) or ""})
        for key in (*identity, "signature"):
            if previous.get(key) is None and detail.get(key) is not None:
                previous[key] = detail[key]

    def build(self) -> dict:
        message = _build(self.fields)
        if self.details:
            message["reasoning_details"] = [_build(detail) for detail in self.details]
        calls = []
        for _, slot in sorted(self.tools.items()):
            kind = slot.get("type")
            if kind not in CLIENT_TOOL_TYPES:
                continue
            call = _build(slot)
            call.setdefault("id", "")
            native = call.setdefault(kind, {})
            native.setdefault("name", "")
            native.setdefault("input" if kind == "custom" else "arguments", "")
            calls.append(call)
        if calls:
            message["tool_calls"] = calls
        if function := message.get("function_call"):
            function.setdefault("name", "")
            function.setdefault("arguments", "")
        return message


class ChatStream:
    """Assemble choice zero for the evaluator's trace without retaining SSE bytes."""

    def __init__(self) -> None:
        self.message = ChatMessage()
        self.head: dict | None = None
        self.usage: dict | None = None
        self.finish_reason: str | None = None

    def add(self, chunk: dict) -> None:
        if self.head is None:
            self.head = chunk
        self.usage = chunk.get("usage") or self.usage
        for choice in chunk.get("choices") or ():
            if choice.get("index", 0) == 0:
                self.finish_reason = choice.get("finish_reason") or self.finish_reason
                self.message.add(choice.get("delta") or {}, trace=True)

    def completion(self) -> dict:
        head = self.head or {}
        return {
            "id": head.get("id", "vf-intercept"),
            "object": "chat.completion",
            "created": head.get("created", int(time.time())),
            "model": head.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": self.message.build(),
                    "finish_reason": self.finish_reason or "stop",
                }
            ],
            "usage": self.usage,
        }
