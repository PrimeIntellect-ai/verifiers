from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import TYPE_CHECKING, ClassVar

from pydantic import Field, model_validator
from pydantic_config import BaseConfig

from verifiers.v1.mcp.auth import MCPEndpoint
from verifiers.v1.mcp.server import ConfigT, ServerBase
from verifiers.v1.runtimes import RuntimeConfig, SubprocessConfig
from verifiers.v1.state import StateT
from verifiers.v1.utils.decorators import discover_decorated

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from verifiers.v1.runtimes import Runtime
    from verifiers.v1.runtimes.deployment import ExecutionConnection


class ToolsetTimeoutConfig(BaseConfig):
    """Timeouts (in seconds) for a launched tool server; `None` waits indefinitely."""

    startup: float | None = Field(600.0, gt=0)
    """Time to start serving, including `setup()`, such as to build an index."""


class BaseToolsetConfig(BaseConfig):
    """Runtime and connection settings for per-task and shared tool servers."""

    runtime: RuntimeConfig = SubprocessConfig()
    """Where the server runs: the evaluator by default."""
    url: str | None = None
    timeout: ToolsetTimeoutConfig = ToolsetTimeoutConfig()


class ToolsetConfig(BaseToolsetConfig):
    """A per-task tool server. A Prime `runtime` beside a Prime workspace without a task
    service spec is a VM of the server's own that joins the workspace over the rollout's
    private network, under its own egress policy."""

    service: str | None = None
    """Run the server in a named native Prime service VM. The harness reaches it
    over the deployment's private network, using its LAN hostname."""

    @model_validator(mode="after")
    def _one_placement(self):
        if self.service is None:
            return self
        if self.url:
            raise ValueError(
                "a tool server placed in a service cannot use a remote URL"
            )
        # The service is the server's runtime; another one, or its policy, would go unused.
        if not isinstance(self.runtime, SubprocessConfig):
            raise ValueError(  # noqa: TRY004 - Pydantic validators must raise ValueError
                "a tool server placed in a service runs in that service and "
                f"takes no runtime of its own (got {self.runtime.type})"
            )
        return self


class SharedToolsetConfig(BaseToolsetConfig):
    pass


class Toolset(ServerBase[ConfigT, StateT]):
    CHECKPOINTABLE: ClassVar[bool] = False
    """Whether this tool server survives rollout memory snapshots without a dedicated VM."""

    @property
    def checkpointable(self) -> bool:
        return self.CHECKPOINTABLE

    @asynccontextmanager
    async def serve(self, runtime: Runtime, **kwargs) -> AsyncIterator[MCPEndpoint]:
        """Connect a rollout to this server; task-format adapters own their transport."""
        from verifiers.v1.mcp.launch import serve

        if self.config.url:
            yield MCPEndpoint(runtime.host_url(self.config.url))
        else:
            async with serve(self, runtime, **kwargs) as endpoint:
                yield endpoint

    def register(self, mcp: MCPServer) -> None:
        for fn in discover_decorated(self, "tool"):
            mcp.add_tool(
                self._with_state(fn),
                name=getattr(fn, "tool_name", None) or fn.__name__,
                description=(fn.__doc__ or "").strip() or None,
            )


class WorkspaceToolset(Toolset[ConfigT, StateT]):
    """A task-local MCP server whose declared command runs in the workspace."""

    CHECKPOINTABLE: ClassVar[bool] = True

    def serve_workspace(
        self,
        harness: Runtime,
        connection: ExecutionConnection,
        endpoint: str,
        secret: str,
        *,
        hosts: Mapping[str, str] | None = None,
    ) -> AbstractAsyncContextManager[MCPEndpoint]:
        raise NotImplementedError
