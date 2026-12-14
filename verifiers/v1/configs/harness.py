"""The harness plugin's config: which program plays a seat, and its knobs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import ConfigDict, Field, FiniteFloat
from pydantic_config import BaseConfig

if TYPE_CHECKING:
    from verifiers.v1.mcp.auth import MCPEndpoint

ID = str
"""Plugin id: the name of an installed package exporting the plugin."""

DialectName = Literal[
    "chat_completions",
    "responses",
    "anthropic_messages",
    "gemini_interactions",
    "gemini_generate_content",
]
"""A model API wire format: a `Dialect.name`, and the values of the harness `dialect`
setting."""

PinnedVersion = Annotated[str, Field(pattern=r"^[A-Za-z0-9._+-]+$")]
"""A release/tag a harness pins its program install to."""


SkillSource = Path | Annotated[dict[Literal["runtime"], str], Field(min_length=1)]


def skill_destination(skill: SkillSource, dest: str) -> str:
    """Runtime roots merge into `dest`; host folders keep their resolved name."""
    return dest if isinstance(skill, dict) else f"{dest}/{skill.resolve().name}"


class HarnessConfig(BaseConfig):
    id: ID = "bash"
    """Installed harness package, set through the seat's
    `--env.<role>.harness.id` (`--env.agent.harness.id` on the single-agent env)."""
    env: dict[str, str] = Field(default_factory=dict)
    """Extra program variables; harness-owned variables take precedence."""
    forward_env: list[str] = Field(default_factory=list)
    """Host variables to forward without writing secrets into config; explicit `env` wins."""
    mcp_header_env: dict[str, dict[str, str]] = Field(default_factory=dict)
    """External MCP headers by server name: values are read from host env vars."""

    def resolve_mcp_headers(
        self, servers: Mapping[str, str | MCPEndpoint]
    ) -> dict[str, dict[str, str]]:
        from verifiers.v1.mcp.auth import MCPEndpoint

        resolved = {}
        for name, headers in self.mcp_header_env.items():
            if name not in servers:
                continue
            resolved[name] = {}
            for header, variable in headers.items():
                value = os.environ.get(variable)
                if not value:
                    raise ValueError(
                        f"MCP header environment variable {variable!r} is missing"
                    )
                resolved[name][header] = value
        for name, endpoint in servers.items():
            if isinstance(endpoint, MCPEndpoint) and endpoint.secret:
                # Managed endpoints always use their launcher-minted credential.
                headers = resolved.setdefault(name, {})
                for key in list(headers):
                    if key.lower() == "authorization":
                        del headers[key]
                headers["Authorization"] = f"Bearer {endpoint.secret}"
        return resolved

    def mcp_servers(
        self, servers: Mapping[str, MCPEndpoint], **options: Any
    ) -> dict[str, dict[str, Any]]:
        """HTTP server entries with per-rollout credentials and client options."""
        headers = self.resolve_mcp_headers(servers)
        return {
            name: {**options, "url": ep.url, "headers": headers.get(name, {})}
            for name, ep in servers.items()
        }

    tool_timeout: FiniteFloat = Field(600.0, gt=0)
    """Seconds a single MCP tool call may take; raise it for tools that boot a VM."""
    disabled_tools: list[str] | None = None
    dialect: DialectName | Literal["auto"] = "auto"
    """Model API wire format the program speaks. `auto` lets the program pick, e.g. from
    the model. Each harness narrows this to the formats it can select."""
    skills: list[SkillSource] = Field(default_factory=list)
    """Host skill folders or `{runtime: path}` roots of skills inside the runtime.
    Sources are installed in order; later files override matching earlier files.
    Only harnesses with native skill support (`SUPPORTS_SKILLS`) accept them."""

    @property
    def name(self) -> str:
        return self.id

    @property
    def resolved_env(self) -> dict[str, str]:
        forwarded = {k: os.environ[k] for k in self.forward_env if k in os.environ}
        return {**forwarded, **self.env}


class WireHarnessConfig(HarnessConfig):
    """Wire form that preserves harness-specific knobs without importing the harness."""

    model_config = ConfigDict(extra="allow")
