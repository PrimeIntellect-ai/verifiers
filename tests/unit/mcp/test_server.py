"""`Toolset.register()` preserves deferred parameter schemas and explicit decorator signatures
when tools are defined under `from __future__ import annotations`."""

from __future__ import annotations

import functools
import inspect
from typing import Literal

from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel

import verifiers.v1 as vf


class _Config(vf.ToolsetConfig):
    pass


class _State(vf.State):
    pass


class _Payload(BaseModel):
    score: int


def _accept_str_count(fn):
    @functools.wraps(fn)
    async def wrapper(self, count: str) -> str:
        return await fn(self, int(count))

    wrapper.__signature__ = inspect.Signature(
        [
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter(
                "count", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=str
            ),
        ],
        return_annotation=str,
    )
    return wrapper


class _Pep563Toolset(vf.Toolset[_Config, _State]):
    TOOL_PREFIX = None

    @vf.tool
    async def decide(
        self,
        action: Literal["accept", "refuse"],
        payload: _Payload,
        ctx: Context,
    ) -> str:
        assert ctx is not None
        return f"{action}:{payload.score}"


class _DecoratedToolset(vf.Toolset[_Config, _State]):
    TOOL_PREFIX = None

    @vf.tool
    @_accept_str_count
    async def echo(self, count: int) -> str:
        return str(count * 2)


async def test_toolset_with_pep563_annotations_registers_and_calls_tools():
    mcp = MCPServer("pep563")
    _Pep563Toolset(_Config()).register(mcp)

    tools = {tool.name: tool for tool in await mcp.list_tools()}
    decide = tools["decide"]
    assert decide.input_schema["properties"]["action"]["enum"] == ["accept", "refuse"]
    assert "payload" in decide.input_schema["properties"]
    assert "ctx" not in decide.input_schema["properties"]

    result = await mcp.call_tool(
        "decide", {"action": "accept", "payload": {"score": 7}}
    )
    assert result.content[0].text == "accept:7"


async def test_toolset_preserves_explicit_decorator_signature():
    mcp = MCPServer("decorated")
    _DecoratedToolset(_Config()).register(mcp)

    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert tools["echo"].input_schema["properties"]["count"]["type"] == "string"
    assert "self" not in tools["echo"].input_schema["properties"]

    result = await mcp.call_tool("echo", {"count": "7"})
    assert result.content[0].text == "14"
