"""Private credentials for framework-managed MCP endpoints."""

from __future__ import annotations

import hmac
import json
import shlex
from collections.abc import Mapping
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


def authorized(headers: Mapping[str, str], secret: str) -> bool:
    """Accept exactly the bearer minted for this managed server."""
    value = headers.get("authorization") or headers.get("Authorization") or ""
    return bool(secret) and hmac.compare_digest(
        value.encode(), f"Bearer {secret}".encode()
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
    *,
    then: str = "",
) -> None:
    """Move whatever in `runtime` reads the route config at `path` to `upstream`, as
    after the host moved: a tool server that reads it on each call. Written whole, then
    moved, so a reader never sees a partial config; `then` runs after the move in the
    same call."""
    staged = f"{path}.next"
    await runtime.write(staged, route_config(upstream, tokens))
    move = f"mv {shlex.quote(staged)} {shlex.quote(path)}"
    result = await runtime.run(["sh", "-c", f"{move} && {then}" if then else move], {})
    if result.exit_code:
        raise RelayError(
            f"the route at {path} did not move: {result.stderr.strip()[-500:]}"
        )
