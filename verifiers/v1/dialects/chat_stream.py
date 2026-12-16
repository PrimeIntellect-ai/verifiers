"""Assemble the first Chat Completions choice in the evaluator and chat program."""

import time

# Client tools return calls to the harness. Other tools may run at the provider.
CLIENT_TOOL_TYPES = ("function", "custom")


class ChatStream:
    def __init__(self) -> None:
        self.head: dict | None = None
        self.message_parts: dict[str, list[str]] = {}
        self.tool_calls: dict[int, dict] = {}
        self.tool_inputs: dict[int, list[str]] = {}
        self.reasoning_details: list[dict] = []
        self.reasoning_detail_parts: dict[int, tuple[str, list[str]]] = {}
        self.finish_reason: str | None = None
        self.usage: dict | None = None

    def add(self, chunk: dict) -> None:
        if self.head is None:
            self.head = chunk
        self.usage = chunk.get("usage") or self.usage
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            delta = choice.get("delta") or {}
            for key in ("content", "refusal", "reasoning_content", "reasoning"):
                if delta.get(key) is not None:
                    self.message_parts.setdefault(key, []).append(delta[key])
            for detail in delta.get("reasoning_details") or []:
                self._reasoning(detail)
            for tool in delta.get("tool_calls") or []:
                self._tool(tool)

    def _reasoning(self, detail: dict) -> None:
        previous = self.reasoning_details[-1] if self.reasoning_details else {}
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
            self.reasoning_details.append(detail.copy())
            return
        parts = self.reasoning_detail_parts.setdefault(
            len(self.reasoning_details) - 1, (field, [previous.get(field) or ""])
        )[1]
        parts.append(detail.get(field) or "")
        for key in (*identity, "signature"):
            if previous.get(key) is None and detail.get(key) is not None:
                previous[key] = detail[key]

    def _tool(self, tool: dict) -> None:
        index = tool.get("index", 0)
        slot = self.tool_calls.setdefault(index, {})
        slot["id"] = tool.get("id") or slot.get("id", "")
        kind = tool.get("type") or next(
            (key for key in CLIENT_TOOL_TYPES if tool.get(key) is not None),
            slot.get("type"),
        )
        if kind not in CLIENT_TOOL_TYPES:
            return
        slot["type"] = kind
        native = slot.setdefault(kind, {"name": ""})
        delta = tool.get(kind) or {}
        native["name"] += delta.get("name") or ""
        if delta.get("namespace"):
            native["namespace"] = delta["namespace"]
        field = "input" if kind == "custom" else "arguments"
        self.tool_inputs.setdefault(index, []).append(delta.get(field) or "")

    def completion(self) -> dict:
        message: dict = {"role": "assistant", "content": None}
        message.update(
            (key, "".join(parts)) for key, parts in self.message_parts.items()
        )
        for index, (content_field, parts) in self.reasoning_detail_parts.items():
            self.reasoning_details[index][content_field] = "".join(parts)
        if self.tool_inputs:
            calls = []
            for index, parts in sorted(self.tool_inputs.items()):
                call = self.tool_calls[index]
                kind = call["type"]
                field = "input" if kind == "custom" else "arguments"
                call[kind][field] = "".join(parts)
                calls.append(call)
            message["tool_calls"] = calls
        if self.reasoning_details:
            message["reasoning_details"] = self.reasoning_details
        head = self.head or {}
        return {
            "id": head.get("id", "vf-intercept"),
            "object": "chat.completion",
            "created": head.get("created", int(time.time())),
            "model": head.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": self.finish_reason or "stop",
                }
            ],
            "usage": self.usage,
        }
