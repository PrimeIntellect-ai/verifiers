"""Run Hermes Agent against interception through its native ACP server."""

import json
import shlex
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import require_prebaked
from verifiers.v1.harnesses.utils.remote_runtime import REMOTE_TOOL_CLIENT_SOURCE
from verifiers.v1.harnesses.utils.remote_shell import shell_tool_names
from verifiers.v1.harnesses.utils.replay import strip_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message

PROGRAM_SOURCE = (
    (Path(__file__).resolve().parent / "program.py")
    .read_text()
    .replace("# REMOTE_TOOL_CLIENT", REMOTE_TOOL_CLIENT_SOURCE)
)
HERMES_DIR = "/var/tmp/vf-hermes-agent-{version}"


class HermesAgentHarnessConfig(HarnessConfig):
    version: PinnedVersion = "v0.23.2"
    """Hermes Agent Git release tag to install, pinned for reproducibility."""
    use_bundled_skill: bool = False
    """Enable optional bundled skills; Hermes always includes its own operating manual."""
    # Over Responses it replays an earlier turn without its reasoning.
    dialect: Literal["chat_completions", "anthropic_messages", "auto"] = "auto"
    """`auto` lets Hermes pick the transport from the model name on eval clients, and
    chat completions on others."""


class HermesAgentHarness(ACPHarness[HermesAgentHarnessConfig]):
    HARNESS_TARGET = "hermes-agent"
    NEEDS_WORKSPACE_FS = True
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    # Hermes strips stored assistant text and pads missing reasoning with " " on
    # routes requiring reasoning replay. Recheck on version bumps:
    # https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/chat_completion_helpers.py#L1563
    # https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/message_sanitization.py#L1007
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return strip_text(message)

    async def setup(self, runtime: Runtime) -> None:
        directory = HERMES_DIR.format(version=self.config.version)
        await require_prebaked(
            runtime,
            check=(
                f"test -f {shlex.quote(f'{directory}/.ready')} && "
                f"test -x {shlex.quote(f'{directory}/.venv/bin/python')}"
            ),
            label="Hermes Agent",
            version=self.config.version,
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError("Hermes Agent ACP does not support disabling tools")

        home = f"/tmp/vf-hermes/{trace.id}"
        # Keep interception routing separate from vendor names that Hermes may resolve
        # to built-in cloud providers instead of the configured endpoint.
        model = {
            "provider": "openai",
            "default": ctx.model,
            **(
                {"max_tokens": ctx.sampling.max_tokens}
                if ctx.sampling.max_tokens is not None
                else {}
            ),
        }
        provider = {
            "api": endpoint,
            "api_key": secret,
            "discover_models": False,
        }
        if self.config.dialect != "auto":
            provider["transport"] = self.config.dialect
        elif ctx.client.type == "eval":
            provider["transport"] = "${HERMES_INTERCEPT_TRANSPORT}"
        mcp_headers = self.config.resolve_mcp_headers(env.mcp)
        config = {
            "model": model,
            # The ACP client already approves tool requests. Avoid routing Hermes'
            # redundant smart-approval model calls through interception as turns.
            "approvals": {"mode": "off"},
            # Session titles are UI metadata, not part of the agent conversation.
            "auxiliary": {"title_generation": {"enabled": False}},
            # Keep MCP and built-in tools eager on the wire so sampled tool names
            # match the execution gate directly instead of wrapping in `tool_call`.
            "tools": {"tool_search": {"enabled": "off"}},
            "providers": {"openai": provider},
            # The gateway owns MCP connections and snapshots tools before the first turn.
            "mcp_discovery_timeout": self.config.tool_timeout,
            "mcp_servers": {
                name: {
                    "url": ep.url,
                    "headers": mcp_headers.get(name, {}),
                    "timeout": self.config.tool_timeout,
                }
                for name, ep in env.mcp.items()
            },
        }
        await env.harness.write(f"{home}/config.yaml", json.dumps(config).encode())
        if not self.config.use_bundled_skill:
            await env.harness.write(f"{home}/.no-bundled-skills", b"")
        await self.install_skills(env, f"{home}/skills")

        process_env = {
            **self.config.resolved_env,
            "HERMES_HOME": home,
            "HERMES_INFERENCE_MODEL": ctx.model,
            "VF_TOOL_GATE_URL": env.gate_url,
            "VF_TOOL_GATE_SECRET": secret,
            "VF_NATIVE_TOOLS": json.dumps(sorted(shell_tool_names("hermes_agent"))),
        }
        system_prompt, prompt = self.resolve_prompt(data)
        return ACPConfig(
            env=process_env,
            command=[
                f"{HERMES_DIR.format(version=self.config.version)}/.venv/bin/python",
                "-P",  # Keep task files from shadowing installed Hermes modules.
                "-c",
                PROGRAM_SOURCE,
            ],
            prompt=prompt,
            system_prompt=system_prompt,
            mcp={},
        )
