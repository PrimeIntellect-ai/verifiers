"""Reasoning details shared by the Chat Completions parser and bundled harness."""

_CONTENT_FIELDS = {"reasoning.summary": "summary", "reasoning.text": "text"}


def continuation_field(previous: dict, detail: dict) -> str | None:
    """Missing identifiers can continue a block, but conflicting identifiers start one."""
    kind = detail.get("type")
    field = _CONTENT_FIELDS.get(kind)
    if field is None or kind != previous.get("type"):
        return None
    for key in ("id", "index", "format"):
        before = previous.get(key)
        after = detail.get(key)
        if before is not None and after is not None and before != after:
            return None
    return field
