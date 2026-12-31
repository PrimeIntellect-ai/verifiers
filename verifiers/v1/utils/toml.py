"""Write the TOML subset used by the Codex and Kimi Code harnesses."""

import json
from collections.abc import Iterator, Mapping


def _entries(table: Mapping[str, object]) -> Iterator[str]:
    for key, value in table.items():
        if not isinstance(key, str):
            raise TypeError("TOML keys must be strings")
        yield f"{_value(key)} = {_value(value)}"


def _value(value: object) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(_entries(value)) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_value, value)) + "]"
    if isinstance(value, (str, bool, int, float)):
        # JSON scalars work in TOML if we avoid surrogate pairs and escape DEL.
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
            "\x7f", r"\u007f"
        )
    raise TypeError(f"Unsupported TOML value: {type(value).__name__}")


def dumps(data: Mapping[str, object]) -> str:
    """Write one assignment per key, using inline tables for nested mappings."""
    return "".join(f"{entry}\n" for entry in _entries(data))
