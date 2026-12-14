"""Private credentials for framework-managed MCP endpoints."""

from __future__ import annotations

import hmac
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from verifiers.v1.errors import RelayError

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime


@dataclass(frozen=True)
class MCPEndpoint:
    """One MCP server URL plus its optional framework-minted bearer credential."""

    url: str
    secret: str = field(default="", repr=False)
    harness_local: bool = False

    def with_url(self, url: str) -> MCPEndpoint:
        return replace(self, url=url)


def authorized(headers: Iterable[tuple[bytes, bytes]], secret: str) -> bool:
    """Require exactly one bearer credential, even with mixed case header names."""
    credentials = [value for name, value in headers if name.lower() == b"authorization"]
    return (
        bool(secret)
        and len(credentials) == 1
        and hmac.compare_digest(credentials[0], f"Bearer {secret}".encode())
    )


def route_config(upstream: str, tokens: dict[str, str]) -> bytes:
    """Where a process in a VM reaches the host: the upstream base URL, and named
    tokens for it."""
    return json.dumps({"upstream": upstream, "tokens": tokens}).encode()


def read_route(path: str) -> tuple[str, dict[str, str]]:
    """The upstream and tokens of a route config (`route_config`)."""
    with open(path) as f:
        route = json.load(f)
    return route["upstream"], route["tokens"]


async def write_route(
    runtime: Runtime,
    path: str,
    upstream: str,
    tokens: dict[str, str],
) -> None:
    """Publish a tool server's updated route atomically after the evaluator moves."""
    staged = f"{path}.next"
    await runtime.write(staged, route_config(upstream, tokens))
    result = await runtime.run(["mv", "--", staged, path], {})
    if result.exit_code:
        raise RelayError(
            f"the route at {path} did not move: {result.stderr.strip()[-500:]}"
        )
