"""Run OpenCode 2's native ACP server against interception."""

import json
from pathlib import Path

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import ensure_installed
from verifiers.v1.harnesses.utils.remote import native_tool_names
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message, ToolCall

OPENCODE_DIR = "/var/tmp/vf-opencode"
STATE_ROOT = "/tmp/vf-opencode-runs"
KEY_VAR = "VF_OPENCODE_API_KEY"
HERE = Path(__file__).resolve().parent
MCP_READY = (HERE / "mcp-ready.js").read_bytes()
GATE_CLIENT = (HERE.parent / "utils" / "gate_client.mjs").read_bytes()
TOOL_GATE = (HERE / "gate.js").read_bytes()
UNSIGNED_THINKING = (HERE / "unsigned-thinking.js").read_bytes()

INSTALL = r"""
set -e
npm install --prefix "$AGENT_OPENCODE_DIR" --no-audit --no-fund --omit=dev \
    "@opencode/cli@$AGENT_OPENCODE_VERSION" >/dev/null
"""


class OpenCodeHarnessConfig(HarnessConfig):
    version: PinnedVersion = "2.3.2"
    """OpenCode 2 release to install, pinned for reproducibility."""
    dialect: DialectName = "chat_completions"
    disabled_tools: list[str] | None = None
    """OpenCode permission actions to deny, such as shell, read, or edit."""


class OpenCodeHarness(ACPHarness[OpenCodeHarnessConfig]):
    HARNESS_TARGET = "opencode"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def can_gate_tool(self, call: ToolCall) -> bool:
        # OpenCode builds its Code Mode wrapper after registry transforms.
        return call.name != "execute"

    def check_tool_call(self, call: ToolCall, *, intercepted: bool) -> None:
        if call.name == "execute":
            raise HarnessError(
                "OpenCode Code Mode (`execute`) is unavailable in split execution"
            )

    # OpenCode drops whitespace-only assistant text on replay over Anthropic messages.
    # Recheck on version bumps:
    # https://github.com/anomalyco/opencode/blob/v2.3.2/packages/ai/src/protocols/anthropic-messages.ts#L909
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        if dialect == "anthropic_messages":
            return drop_blank_text(message)
        return message

    async def setup(self, runtime: Runtime) -> None:
        directory = f"{OPENCODE_DIR}/{self.config.version}"
        await ensure_installed(
            runtime,
            directory=directory,
            ready=f"[ -x {directory}/node_modules/.bin/opencode ]",
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_OPENCODE_DIR": directory,
                "AGENT_OPENCODE_VERSION": self.config.version,
            },
            label="OpenCode",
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
        root = f"{STATE_ROOT}/{trace.id}"
        config_dir = f"{root}/config/opencode"
        await self.install_skills(env, f"{config_dir}/skills")
        system_prompt, prompt = self.resolve_prompt(data)
        if system_prompt:
            await env.harness.write(f"{config_dir}/AGENTS.md", system_prompt.encode())

        package = {
            "chat_completions": "openai-compatible",
            "responses": "openai-compatible/responses",
            "anthropic_messages": "anthropic-compatible",
            "gemini_interactions": "google/interactions",
            "gemini_generate_content": "google",
        }[self.config.dialect]
        base_url = (
            endpoint.removesuffix("/v1")
            if self.config.dialect in ("gemini_interactions", "gemini_generate_content")
            else endpoint
        )
        permissions = [
            {"action": "*", "resource": "*", "effect": "allow"},
            *(
                {"action": tool, "resource": "*", "effect": "deny"}
                for tool in self.config.disabled_tools or []
            ),
        ]
        # OpenCode drops thinking blocks with an empty signature on replay over
        # Anthropic messages unless the model opts out of requiring one, and its
        # config schema strips that option. Non-Claude models behind interception
        # (e.g. DeepSeek) return unsigned thinking. Recheck on version bumps:
        # https://github.com/anomalyco/opencode/blob/v2.3.2/packages/ai/src/protocols/anthropic-messages.ts#L922-L927
        thinking_dir = f"{root}/unsigned-thinking"
        await env.harness.write(f"{thinking_dir}/index.js", UNSIGNED_THINKING)
        plugins: list[dict] = [
            {
                "package": thinking_dir,
                "options": {"provider": "intercept", "model": "model"},
            }
        ]
        if env.mcp:
            plugin_dir = f"{root}/mcp-ready"
            await env.harness.write(f"{plugin_dir}/index.js", MCP_READY)
            plugins.append(
                {
                    "package": plugin_dir,
                    "options": {
                        "servers": list(env.mcp),
                        "timeout": int(self.config.tool_timeout * 1000),
                    },
                }
            )
        gate_dir = f"{root}/config/tool-gate"
        ready_file = f"{gate_dir}/ready"
        await env.harness.write(f"{gate_dir}/gate-client.mjs", GATE_CLIENT)
        await env.harness.write(f"{gate_dir}/index.js", TOOL_GATE)
        permissions.append({"action": "execute", "resource": "*", "effect": "deny"})
        plugins.append(
            {
                "package": gate_dir,
                "options": {
                    "url": env.gate_url,
                    "secret": secret,
                    "nativeTools": sorted(
                        native_tool_names("opencode", fuse_mounted=env.fuse_mounted)
                    ),
                    "readyFile": ready_file,
                },
            }
        )
        settings = {
            "model": "intercept/model",
            "providers": {
                "intercept": {
                    "env": [KEY_VAR],
                    "package": f"@opencode/ai/providers/{package}",
                    "settings": {"baseURL": base_url},
                    "models": {"model": {"modelID": ctx.model}},
                }
            },
            "default_agent": "build",
            # Auxiliary title/summary model calls must not become rollout turns.
            "agents": {"title": {"disabled": True}, "summary": {"disabled": True}},
            "permissions": permissions,
            "update": "disable",
            "share": "disabled",
            "snapshots": False,
            "plugins": plugins,
        }
        return ACPConfig(
            command=[
                f"{OPENCODE_DIR}/{self.config.version}/node_modules/.bin/opencode",
                "acp",
            ],
            env={
                **self.config.resolved_env,
                KEY_VAR: secret,
                "XDG_CONFIG_HOME": f"{root}/config",
                "XDG_DATA_HOME": f"{root}/data",
                "XDG_CACHE_HOME": f"{root}/cache",
                "XDG_STATE_HOME": f"{root}/state",
                "OPENCODE_CONFIG_DIR": config_dir,
                "OPENCODE_CONFIG_CONTENT": json.dumps(settings),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
            },
            prompt=prompt,
            ready_file=ready_file,
        )
