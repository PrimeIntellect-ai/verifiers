"""Private credentials for framework-managed MCP endpoints."""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class MCPEndpoint:
    """One MCP server URL plus its optional framework-minted bearer credential."""

    url: str
    secret: str = field(default="", repr=False)
    harness_local: bool = False

    def with_url(self, url: str) -> MCPEndpoint:
        return replace(self, url=url)


def authorized(headers: Mapping[str, str], secret: str) -> bool:
    """Accept exactly the bearer minted for this managed server."""
    value = headers.get("authorization") or headers.get("Authorization") or ""
    return bool(secret) and hmac.compare_digest(
        value.encode(), f"Bearer {secret}".encode()
    )
