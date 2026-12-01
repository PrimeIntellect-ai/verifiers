"""Run approved workspace tools on the evaluator against the bound workspace."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from verifiers.v1.harnesses.utils.compaction import bound_tool_message
from verifiers.v1.runtimes import Runtime
from verifiers.v1.types import ToolCall, ToolMessage


@dataclass(frozen=True)
class RemoteToolsSpec:
    factory: Callable
    kwargs: dict = field(default_factory=dict)
    defer_until_gate: bool = False
    native_tools: frozenset[str] | None = None


class SandboxTools:
    def __init__(self, workspace: Runtime, spec: RemoteToolsSpec):
        self.spec = spec
        self.defer_until_gate = spec.defer_until_gate
        self.native_tools = spec.native_tools
        self._adapter = spec.factory(workspace, **spec.kwargs)

    async def __call__(self, call: ToolCall) -> ToolMessage:
        result = await self._adapter(call)
        return ToolMessage.model_validate(
            bound_tool_message(result.model_dump(exclude_none=True))
        )

    async def detach(self) -> dict[str, Any] | None:
        fn = getattr(self._adapter, "detach", None)
        return await fn() if fn is not None else None

    async def reattach(self) -> None:
        if fn := getattr(self._adapter, "reattach", None):
            await fn()

    async def restore(self, data: dict[str, Any]) -> None:
        if fn := getattr(self._adapter, "restore", None):
            await fn(data)

    async def aclose(self) -> None:
        if close := getattr(self._adapter, "aclose", None):
            await close()
