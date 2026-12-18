"""Run OpenCode 2's native ACP server against interception."""

import asyncio
import json
from pathlib import Path

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    SyscallProxyConfig,
    local_exec,
    stage_node_gate,
)
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.types import Message, ToolCall

OPENCODE_DIR = "/var/tmp/vf-opencode"
KEY_VAR = "VF_OPENCODE_API_KEY"
HERE = Path(__file__).resolve().parent
MCP_READY = (HERE / "mcp-ready.js").read_bytes()
UNSIGNED_THINKING = (HERE / "unsigned-thinking.js").read_bytes()


class OpenCodeHarnessConfig(SyscallProxyConfig):
    version: PinnedVersion = "2.3.2"
    """OpenCode 2 release used by the harness image."""
    dialect: DialectName = "chat_completions"
    disabled_tools: list[str] | None = None
    """OpenCode permission actions to deny, such as shell, read, or edit."""


class OpenCodeHarness(MountedACPHarness[OpenCodeHarnessConfig]):
    HARNESS_TARGET = "opencode"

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

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        root = env.agent_dir
        config_dir = f"{root}/config/opencode"
        await self.install_skills(env, f"{config_dir}/skills")
        system_prompt, prompt = self.resolve_prompt(env.data)

        package = {
            "chat_completions": "openai-compatible",
            "responses": "openai-compatible/responses",
            "anthropic_messages": "anthropic-compatible",
            "gemini_interactions": "google/interactions",
            "gemini_generate_content": "google",
        }[self.config.dialect]
        base_url = (
            env.base_url if self.config.dialect.startswith("gemini_") else env.endpoint
        )
        permissions = [{"action": "*", "resource": "*", "effect": "allow"}]
        for tool in [*(self.config.disabled_tools or ()), "execute"]:
            permissions.append({"action": tool, "resource": "*", "effect": "deny"})
        gate_dir = f"{root}/config/tool-gate"
        # OpenCode drops thinking blocks with an empty signature on replay over
        # Anthropic messages unless the model opts out of requiring one, and its
        # config schema strips that option. Non-Claude models behind interception
        # (e.g. DeepSeek) return unsigned thinking. Recheck on version bumps:
        # https://github.com/anomalyco/opencode/blob/v2.3.2/packages/ai/src/protocols/anthropic-messages.ts#L922-L927
        thinking_dir = f"{root}/unsigned-thinking"
        writes = [
            env.harness.write(f"{thinking_dir}/index.js", UNSIGNED_THINKING),
            stage_node_gate(env, gate_dir, HERE / "gate.js", shell=self.HARNESS_TARGET),
        ]
        if system_prompt:
            writes.append(
                env.harness.write(f"{config_dir}/AGENTS.md", system_prompt.encode())
            )
        thinking = {"provider": "intercept", "model": "model"}
        plugins: list[dict] = [{"package": thinking_dir, "options": thinking}]
        if env.mcp:
            plugin_dir = f"{root}/mcp-ready"
            writes.append(env.harness.write(f"{plugin_dir}/index.js", MCP_READY))
            timeout = int(self.config.tool_timeout * 1000)
            ready = {"servers": list(env.mcp), "timeout": timeout}
            plugins.append({"package": plugin_dir, "options": ready})
        await asyncio.gather(*writes)
        plugins.append({"package": gate_dir})
        provider = {
            "env": [KEY_VAR],
            "package": f"@opencode/ai/providers/{package}",
            "settings": {"baseURL": base_url},
            "models": {"model": {"modelID": env.ctx.model}},
        }
        settings = {
            "model": "intercept/model",
            "providers": {"intercept": provider},
            "default_agent": "build",
            # Auxiliary title/summary model calls must not become rollout turns.
            "agents": {"title": {"disabled": True}, "summary": {"disabled": True}},
            "permissions": permissions,
            "update": "disable",
            "share": "disabled",
            "snapshots": False,
            "plugins": plugins,
        }
        modules = f"{OPENCODE_DIR}/{self.config.version}/node_modules"
        server = f"{modules}/@opencode/cli/bin/opencode.exe"
        pty = f"{root}/cache/opencode/bin/opencode-pty/0.6.0-3a781ac5ff8bc189/opencode-pty"
        return await self._acp(
            env,
            [f"{modules}/.bin/opencode", "acp"],
            {
                KEY_VAR: env.secret,
                "XDG_CONFIG_HOME": f"{root}/config",
                "XDG_DATA_HOME": f"{root}/data",
                "XDG_CACHE_HOME": f"{root}/cache",
                "XDG_STATE_HOME": f"{root}/state",
                "OPENCODE_CONFIG_DIR": config_dir,
                "OPENCODE_CONFIG_CONTENT": json.dumps(settings),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
            },
            local_exec("root", "server", server, "serve", "--stdio", "--port", "0"),
            local_exec("server", "pty", pty, "daemon", "--runtime-dir", prefix=True),
            prompt=prompt,
            ready_file=f"{gate_dir}/ready",
        )
