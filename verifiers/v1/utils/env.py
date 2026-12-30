"""Resolve process environment templates without persisting host values."""

import os
import re
from collections.abc import Mapping

_TEMPLATE = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")


def env_references(values: Mapping[str, str]) -> set[str]:
    """Names that resolve_env would look up, without reading the host environment."""
    return {
        match[1] for value in values.values() if (match := _TEMPLATE.fullmatch(value))
    }


def resolve_env(values: Mapping[str, str]) -> dict[str, str]:
    """Expand whole-value ${VAR} or ${VAR:-default} templates, as Harbor does.

    Defaults apply to absent host variables; an explicitly empty value stays empty.
    Other strings are literals. Call only when binding a process environment.
    """
    resolved = {}
    for key, value in values.items():
        match = _TEMPLATE.fullmatch(value)
        if match is None:
            resolved[key] = value
            continue
        name, default = match.groups()
        if name in os.environ:
            resolved[key] = os.environ[name]
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(
                f"Environment variable '{name}' not found in host environment"
            )
    return resolved


_REFERENCE = re.compile(
    r"\$(?:\$|([a-zA-Z_]\w*)|\{([a-zA-Z_]\w*)(:?[-+?]|\})|\{)", re.ASCII
)


def expand(text: str, env: Mapping[str, str], *, keep_unset: bool = False) -> str:
    """Expand Compose variable references without re-parsing inserted values."""
    if "$" not in text:
        return text
    parts = []
    pos = 0
    while match := _REFERENCE.search(text, pos):
        parts.append(text[pos : match.start()])
        pos = match.end()
        plain, braced, op = match.groups()
        key = plain or braced
        if key is None:
            if match[0] == "${":
                raise ValueError("Invalid variable reference")
            parts.append("$")
            continue
        value = env.get(key)
        if op and op != "}":
            # A default can itself contain substitutions. Evaluate only the chosen branch.
            start, depth = pos, 1
            while depth and pos < len(text):
                depth += (text[pos] == "{") - (text[pos] == "}")
                pos += 1
            if depth:
                raise ValueError(f"Unclosed variable reference for {key}")
            word = text[start : pos - 1]
            missing = value is None or (op.startswith(":") and not value)
            if op.endswith("+"):
                value = "" if missing else expand(word, env, keep_unset=keep_unset)
            elif missing:
                value = expand(word, env, keep_unset=keep_unset)
                if op.endswith("?"):
                    raise ValueError(
                        f"{key}: {value or 'required variable is missing'}"
                    )
        if value is None:
            value = match[0] if keep_unset else ""
        parts.append(value)
    return "".join(parts) + text[pos:]
