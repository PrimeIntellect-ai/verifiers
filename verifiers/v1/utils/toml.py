"""Minimal TOML 1.0 serializer for writing harness configuration files."""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$", re.ASCII)
_BASIC_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _format_string(value: str) -> str:
    out = ['"']
    for ch in value:
        escaped = _BASIC_ESCAPES.get(ch)
        if escaped is not None:
            out.append(escaped)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _format_key(key: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"TOML keys must be strings, got {type(key).__name__}")
    if _BARE_KEY_RE.fullmatch(key):
        return key
    return _format_string(key)


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, Decimal):
        if value.is_nan():
            return "nan"
        if value.is_infinite():
            return "-inf" if value.is_signed() else "inf"
        return str(value)
    if isinstance(value, str):
        return _format_string(value)
    if isinstance(value, datetime.datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, datetime.time):
        if value.tzinfo is not None:
            raise ValueError("TOML does not support timezone-aware times")
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        entries = ", ".join(
            f"{_format_key(k)} = {_format_value(v)}" for k, v in value.items()
        )
        return "{" + (f" {entries} " if entries else "") + "}"
    raise TypeError(f"Object of type {type(value).__name__} is not TOML serializable")


def _is_array_of_tables(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(isinstance(item, Mapping) for item in value)
    )


def _write_table(
    table: Mapping[str, Any],
    header: tuple[str, ...],
    chunks: list[str],
    *,
    is_array_item: bool = False,
) -> None:
    scalars: list[tuple[str, Any]] = []
    subtables: list[tuple[str, Mapping[str, Any]]] = []
    aot_entries: list[
        tuple[str, list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...]]
    ] = []

    for key, value in table.items():
        if isinstance(value, Mapping):
            subtables.append((key, value))
        elif _is_array_of_tables(value):
            aot_entries.append((key, value))
        else:
            scalars.append((key, value))

    lines: list[str] = []
    if is_array_item:
        lines.append(f"[[{'.'.join(_format_key(part) for part in header)}]]")
    elif header and (scalars or not (subtables or aot_entries)):
        lines.append(f"[{'.'.join(_format_key(part) for part in header)}]")

    for key, value in scalars:
        lines.append(f"{_format_key(key)} = {_format_value(value)}")

    if lines:
        chunks.append("\n".join(lines) + "\n")

    for key, subtable in subtables:
        _write_table(subtable, (*header, key), chunks)

    for key, items in aot_entries:
        item_header = (*header, key)
        for item in items:
            _write_table(item, item_header, chunks, is_array_item=True)


def dumps(data: Mapping[str, Any]) -> str:
    """Serialize a mapping to a TOML 1.0 string."""
    if not isinstance(data, Mapping):
        raise TypeError(
            f"TOML document root must be a mapping, got {type(data).__name__}"
        )
    chunks: list[str] = []
    _write_table(data, (), chunks)
    return "\n".join(chunks)
