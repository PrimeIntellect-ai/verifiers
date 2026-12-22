"""Expose NeMo Gym resource tools through Verifiers MCP."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import httpx
from pydantic import Field

from verifiers.v1.clients.base import shared_httpx
from verifiers.v1.harnesses.utils.mcp import mcp_client
from verifiers.v1.mcp import SharedToolsetConfig, Toolset
from verifiers.v1.state import State

if TYPE_CHECKING:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.types import CallToolResult, Tool


class NeMoGymState(State):
    """Per-rollout session data shared by task hooks and the shared tool server."""

    resources_url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    request_timeout: float = 60.0
    cookies: dict[str, str] = Field(default_factory=dict)
    mcp_url: str | None = None
    mcp_headers: dict[str, str] = Field(default_factory=dict)
    direct_tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool_names: list[str] = Field(default_factory=list)

    async def post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> httpx.Response:
        """Use this rollout's headers, cookies and timeout even on shared connections."""
        async with (
            nullcontext(client) if client is not None else httpx.AsyncClient() as http
        ):
            request = http.build_request(
                "POST",
                f"{self.resources_url}/{path}",
                headers=self.headers,
                cookies=self.cookies,
                timeout=self.request_timeout,
                json=body,
            )
            return await http.send(request)

    def mcp_spec(self) -> dict[str, Any]:
        return {
            "url": self.mcp_url,
            "headers": self.mcp_headers,
            "timeout": self.request_timeout,
            "connect_timeout": self.request_timeout,
        }


class NeMoGymToolset(Toolset[SharedToolsetConfig, NeMoGymState]):
    """Bridge rollout-specific Gym tools into the standard V1 MCP boundary."""

    TOOL_PREFIX = None
    _http: httpx.AsyncClient | None = None

    async def setup(self) -> None:
        # The shared server serves many sessions. Task setup and verification
        # run outside it and continue to own their one-off clients.
        self._http = shared_httpx(self._exit_stack, timeout=self.state.request_timeout)

    def register(self, mcp: MCPServer) -> None:
        # MCPServer's protocol handlers call these public methods, so replacing them keeps the
        # dynamic, rollout-specific catalog without registering a fake static tool schema.
        server = cast(Any, mcp)
        server.list_tools = self._with_state(self.list_tools)
        server.call_tool = self._with_state(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        if self.state.mcp_url is not None:
            async with mcp_client(self.state.mcp_spec()) as client:
                tools = (await client.list_tools()).tools
        else:
            from mcp.types import Tool

            tools = [
                Tool(
                    name=spec["name"],
                    description=spec.get("description") or None,
                    input_schema=spec.get("parameters") or {},
                )
                for spec in self.state.direct_tools.values()
            ]
        self.state.tool_names = [tool.name for tool in tools]
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Context | None = None,
    ) -> CallToolResult:
        if self.state.mcp_url is not None:
            async with mcp_client(self.state.mcp_spec()) as client:
                return await client.call_tool(name, arguments)

        if name not in self.state.direct_tools:
            raise ValueError(f"unknown NeMo Gym tool: {name}")

        from mcp.types import CallToolResult, TextContent

        response = await self.state.post(name, arguments, client=self._http)
        return CallToolResult(
            content=[TextContent(type="text", text=response.text)],
            is_error=not response.is_success,
        )


if __name__ == "__main__":
    NeMoGymToolset.run()
